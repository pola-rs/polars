use polars_arrow::array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, FixedSizeBinaryArray, PrimitiveArray,
    StaticArray, Utf8Array, Utf8ViewArray,
};
use polars_arrow::bitmap::utils::{BitmapIter, ZipValidity};
use polars_arrow::datatypes::PhysicalType;
use polars_arrow::with_match_primitive_type_full;
use polars_utils::total_ord::TotalHash;

use crate::hyperloglogplus::HyperLogLog;

/// Get an estimate for the *cardinality* of the array (i.e. the number of unique values)
///
/// This is not currently implemented for nested types.
pub fn estimate_cardinality(array: &dyn Array) -> usize {
    if array.is_empty() {
        return 0;
    }

    if array.null_count() == array.len() {
        return 1;
    }

    use PhysicalType as PT;
    let any = array.as_any();
    match array.dtype().to_physical_type() {
        PT::Null => 1,

        PT::Boolean => {
            let mut cardinality = 0;

            let array = any.downcast_ref::<BooleanArray>().unwrap();

            cardinality += usize::from(array.has_nulls());

            if let Some(unset_bits) = array.values().lazy_unset_bits() {
                cardinality += 1 + usize::from(unset_bits != array.len());
            } else {
                cardinality += 2;
            }

            cardinality
        },

        PT::Primitive(primitive_type) => with_match_primitive_type_full!(primitive_type, |$T| {
            let array = any.downcast_ref::<PrimitiveArray<$T>>().unwrap();
            estimate(StaticArray::iter(array))
        }),
        PT::FixedSizeBinary => estimate(any.downcast_ref::<FixedSizeBinaryArray>().unwrap().iter()),
        PT::Binary => estimate(any.downcast_ref::<BinaryArray<i32>>().unwrap().iter()),
        PT::LargeBinary => estimate(any.downcast_ref::<BinaryArray<i64>>().unwrap().iter()),
        PT::Utf8 => estimate(
            any.downcast_ref::<Utf8Array<i32>>()
                .unwrap()
                .to_binary()
                .iter(),
        ),
        PT::LargeUtf8 => estimate(
            any.downcast_ref::<Utf8Array<i64>>()
                .unwrap()
                .to_binary()
                .iter(),
        ),
        PT::BinaryView => estimate(any.downcast_ref::<BinaryViewArray>().unwrap().iter()),
        PT::Utf8View => estimate(
            any.downcast_ref::<Utf8ViewArray>()
                .unwrap()
                .to_binview()
                .iter(),
        ),
        PT::List => unimplemented!(),
        PT::FixedSizeList => unimplemented!(),
        PT::LargeList => unimplemented!(),
        PT::Struct => unimplemented!(),
        PT::Union | PT::LargeUnion => unimplemented!(),
        PT::Map => unimplemented!(),
        PT::Dictionary(_) => unimplemented!(),
    }
}

fn estimate<T: TotalHash + Default>(
    values: ZipValidity<T, impl Iterator<Item = T>, BitmapIter<'_>>,
) -> usize {
    let mut hll = HyperLogLog::new();
    match values {
        ZipValidity::Required(values) => hll.extend(values),
        ZipValidity::Optional(values) => hll.extend(values.map(Option::unwrap_or_default)),
    }
    hll.count()
}
