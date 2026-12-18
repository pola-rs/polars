//! Contains operators to filter arrays such as [`filter`].
mod boolean;
mod primitive;
mod scalar;

#[cfg(all(target_arch = "x86_64", feature = "simd"))]
mod avx512;

pub use boolean::filter_boolean_kernel;
use polars_arrow::array::builder::{ArrayBuilder, ShareStrategy, make_builder};
use polars_arrow::array::{
    Array, BinaryViewArray, BooleanArray, PrimitiveArray, StructArray, Utf8ViewArray,
    new_empty_array,
};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::bitmap::utils::SlicesIterator;
use polars_arrow::with_match_primitive_type_full;
pub use primitive::{filter_values, filter_values_into};

pub fn filter(array: &dyn Array, mask: &BooleanArray) -> Box<dyn Array> {
    assert_eq!(array.len(), mask.len());

    // Treat null mask values as false.
    if let Some(validities) = mask.validity() {
        let combined_mask = mask.values() & validities;
        filter_with_bitmap(array, &combined_mask)
    } else {
        filter_with_bitmap(array, mask.values())
    }
}

pub fn filter_with_bitmap(array: &dyn Array, mask: &Bitmap) -> Box<dyn Array> {
    // Many filters involve filtering values in a subsection of the array. When we trim the leading
    // and trailing filtered items, we can close in on those items and not have to perform and
    // thinking about those. The overhead for when there are no leading or trailing filtered values
    // is very minimal: only a clone of the mask and the array.
    //
    // This also allows dispatching to the fast paths way, way, way more often.
    let full_len = array.len();
    let mut mask = mask.clone();
    let leading_zeros = mask.take_leading_zeros();
    mask.take_trailing_zeros();
    let array = array.sliced(leading_zeros, mask.len());

    let mask = &mask;
    let array = array.as_ref();

    // Fast-path: completely empty or completely full mask.
    let false_count = mask.unset_bits();
    if false_count == mask.len() {
        return new_empty_array(array.dtype().clone());
    }
    if false_count == 0 {
        if mask.len() * 2 >= full_len {
            return array.to_boxed();
        }
        // A short run is copied, so that it doesn't keep the whole array alive. String data
        // stays shared, as in the other cases.
        let mut builder = make_builder(array.dtype());
        builder.subslice_extend(array, 0, array.len(), ShareStrategy::Always);
        return builder.freeze();
    }

    use polars_arrow::datatypes::PhysicalType::*;
    match array.dtype().to_physical_type() {
        Primitive(primitive) => with_match_primitive_type_full!(primitive, |$T| {
            let array: &PrimitiveArray<$T> = array.as_any().downcast_ref().unwrap();
            let (values, validity) = primitive::filter_values_and_validity::<$T>(array.values(), array.validity(), mask);
            PrimitiveArray::<$T>::new(array.dtype().clone(), values.into(), validity).boxed()
        }),
        Boolean => {
            let array = array.as_any().downcast_ref::<BooleanArray>().unwrap();
            let (values, validity) =
                boolean::filter_bitmap_and_validity(array.values(), array.validity(), mask);
            BooleanArray::new(array.dtype().clone(), values, validity).boxed()
        },
        BinaryView => {
            let array = array.as_any().downcast_ref::<BinaryViewArray>().unwrap();
            let views = array.views();
            let validity = array.validity();
            let (views, validity) = primitive::filter_values_and_validity(views, validity, mask);
            unsafe {
                BinaryViewArray::new_unchecked_unknown_md(
                    array.dtype().clone(),
                    views.into(),
                    array.data_buffers().clone(),
                    validity,
                    Some(array.total_buffer_len()),
                )
            }
            .boxed()
        },
        Utf8View => {
            let array = array.as_any().downcast_ref::<Utf8ViewArray>().unwrap();
            let views = array.views();
            let validity = array.validity();
            let (views, validity) = primitive::filter_values_and_validity(views, validity, mask);
            unsafe {
                Utf8ViewArray::new_unchecked_unknown_md(
                    array.dtype().clone(),
                    views.into(),
                    array.data_buffers().clone(),
                    validity,
                    Some(array.total_buffer_len()),
                )
            }
            .boxed()
        },
        Struct => {
            // Filter the children and the validity directly. The generic path below copies run by
            // run, which is very slow for masks with many runs. `array` is already sliced, so its
            // children and validity start at its offset.
            let array = array.as_any().downcast_ref::<StructArray>().unwrap();
            let values: Vec<Box<dyn Array>> = array
                .values()
                .iter()
                .map(|child| filter_with_bitmap(child.as_ref(), mask))
                .collect();
            let validity = array
                .validity()
                .map(|v| boolean::filter_boolean_kernel(v, mask))
                .filter(|v| v.unset_bits() > 0);
            // With no fields the length can't come from a child.
            StructArray::new(array.dtype().clone(), mask.set_bits(), values, validity).boxed()
        },
        _ => {
            let iter = SlicesIterator::new(mask);
            let mut mutable = make_builder(array.dtype());
            mutable.reserve(iter.slots());
            iter.for_each(|(start, len)| {
                mutable.subslice_extend(array, start, len, ShareStrategy::Always)
            });
            mutable.freeze()
        },
    }
}

#[cfg(test)]
mod tests {
    use polars_arrow::array::builder::{ArrayBuilder, ShareStrategy, make_builder};
    use polars_arrow::array::{
        Array, BooleanArray, Int64Array, ListArray, MutableBinaryViewArray, PrimitiveArray,
        StructArray, Utf8ViewArray,
    };
    use polars_arrow::bitmap::Bitmap;
    use polars_arrow::bitmap::utils::SlicesIterator;
    use polars_arrow::datatypes::{ArrowDataType, ExtensionType, Field, TimeUnit};
    use polars_arrow::offset::OffsetsBuffer;
    use rand::prelude::*;

    use super::filter_with_bitmap;

    /// The generic run-by-run path, as reference.
    fn reference(array: &dyn Array, mask: &Bitmap) -> Box<dyn Array> {
        let mut builder = make_builder(array.dtype());
        for (start, len) in SlicesIterator::new(mask) {
            builder.subslice_extend(array, start, len, ShareStrategy::Always);
        }
        builder.freeze()
    }

    fn check(array: &dyn Array, rng: &mut StdRng) {
        let n = array.len();
        let mut masks = vec![Bitmap::new_zeroed(n), Bitmap::new_with_value(true, n)];
        for p in [0.05, 0.5, 0.95] {
            masks.push((0..n).map(|_| rng.random_bool(p)).collect());
        }
        // Runs, with leading and trailing zeros.
        masks.push(
            (0..n)
                .map(|i| (n / 4..n * 3 / 4).contains(&i) && i % 7 < 5)
                .collect(),
        );
        for mask in &masks {
            let out = filter_with_bitmap(array, mask);
            let expected = reference(array, mask);
            assert_eq!(out.len(), mask.set_bits());
            assert_eq!(out.dtype(), array.dtype());
            assert_eq!(out.to_boxed().as_ref(), expected.as_ref());
        }
    }

    fn ints(n: usize, rng: &mut StdRng, nulls: bool) -> Int64Array {
        (0..n)
            .map(|i| (!nulls || rng.random_bool(0.8)).then_some(i as i64))
            .collect()
    }

    fn strings(n: usize, rng: &mut StdRng) -> Utf8ViewArray {
        let mut m = MutableBinaryViewArray::<str>::new();
        for i in 0..n {
            if rng.random_bool(0.2) {
                m.push_null();
            } else {
                m.push_value(format!("some longer string value {i}"));
            }
        }
        m.into()
    }

    fn rand_validity(n: usize, rng: &mut StdRng) -> Option<Bitmap> {
        Some((0..n).map(|_| rng.random_bool(0.7)).collect())
    }

    fn struct_of(children: Vec<Box<dyn Array>>, validity: Option<Bitmap>) -> StructArray {
        let fields = children
            .iter()
            .enumerate()
            .map(|(i, c)| Field::new(format!("f{i}").into(), c.dtype().clone(), true))
            .collect();
        let n = children.first().map_or(0, |c| c.len());
        StructArray::new(ArrowDataType::Struct(fields), n, children, validity)
    }

    #[test]
    fn test_filter_struct() {
        let mut rng = StdRng::seed_from_u64(1);
        for n in [0, 1, 7, 100, 1000] {
            let list = {
                let values = ints(2 * n, &mut rng, true);
                let offsets: Vec<i64> = (0..=n as i64).map(|i| 2 * i).collect();
                ListArray::<i64>::new(
                    ListArray::<i64>::default_datatype(ArrowDataType::Int64),
                    OffsetsBuffer::try_from(offsets).unwrap(),
                    values.boxed(),
                    rand_validity(n, &mut rng),
                )
            };
            let bools: BooleanArray = (0..n).map(|_| Some(rng.random_bool(0.5))).collect();
            let inner = struct_of(
                vec![
                    ints(n, &mut rng, true).boxed(),
                    strings(n, &mut rng).boxed(),
                ],
                rand_validity(n, &mut rng),
            );
            let outer = struct_of(
                vec![
                    inner.boxed(),
                    list.boxed(),
                    bools.boxed(),
                    ints(n, &mut rng, false).boxed(),
                ],
                rand_validity(n, &mut rng),
            );
            check(&outer, &mut rng);

            // Logical dtypes must be kept, flat and as struct children.
            let ts = PrimitiveArray::<i64>::new(
                ArrowDataType::Timestamp(TimeUnit::Microsecond, None),
                (0..n as i64).collect::<Vec<_>>().into(),
                rand_validity(n, &mut rng),
            );
            let dec = PrimitiveArray::<i128>::new(
                ArrowDataType::Decimal(10, 2),
                (0..n as i128).collect::<Vec<_>>().into(),
                None,
            );
            let ext = |inner| {
                ArrowDataType::Extension(Box::new(ExtensionType {
                    name: "x".into(),
                    inner,
                    metadata: None,
                }))
            };
            let ext_int = ints(n, &mut rng, true).to(ext(ArrowDataType::Int64));
            let s = strings(n, &mut rng);
            let ext_str = unsafe {
                Utf8ViewArray::new_unchecked_unknown_md(
                    ext(ArrowDataType::Utf8View),
                    s.views().clone(),
                    s.data_buffers().clone(),
                    s.validity().cloned(),
                    None,
                )
            };
            check(&ts, &mut rng);
            check(&ext_str, &mut rng);
            let logical = struct_of(
                vec![ts.boxed(), dec.boxed(), ext_int.boxed(), ext_str.boxed()],
                rand_validity(n, &mut rng),
            );
            check(&logical, &mut rng);

            // Without validity.
            let plain = struct_of(vec![ints(n, &mut rng, true).boxed()], None);
            check(&plain, &mut rng);

            // Zero fields.
            let empty = StructArray::new(
                ArrowDataType::Struct(vec![]),
                n,
                vec![],
                rand_validity(n, &mut rng),
            );
            check(&empty, &mut rng);
            let empty = StructArray::new(ArrowDataType::Struct(vec![]), n, vec![], None);
            check(&empty, &mut rng);

            // Sliced.
            if n >= 7 {
                let sliced = outer.clone().sliced(3, n - 5);
                check(&sliced, &mut rng);
                let sliced = outer.sliced(1, n / 2);
                check(&sliced, &mut rng);
            }
        }
    }
}
