use std::marker::PhantomData;

use polars_core::chunked_array::ops::approx_n_unique::SketchHash;
use polars_core::with_match_physical_numeric_polars_type;
use polars_utils::cardinality_sketch::CardinalitySketch;

use super::*;

#[derive(Clone, Copy)]
enum Output {
    Estimate,
    #[cfg(all(feature = "dtype-array", feature = "dtype-u8"))]
    State,
}

/// Returns the estimated number of distinct values per group, including null.
pub fn new_approx_n_unique_reduction(dtype: DataType) -> PolarsResult<Box<dyn GroupedReduction>> {
    new_reduction(dtype, Output::Estimate)
}

/// Returns one `Array(UInt8, 256)` per group for merging with [`CardinalitySketch::from_state`].
#[cfg(all(feature = "dtype-array", feature = "dtype-u8"))]
pub fn new_approx_n_unique_state_reduction(
    dtype: DataType,
) -> PolarsResult<Box<dyn GroupedReduction>> {
    new_reduction(dtype, Output::State)
}

fn new_reduction(dtype: DataType, output: Output) -> PolarsResult<Box<dyn GroupedReduction>> {
    // TODO: Move the error checks up and make this function infallible
    use ApproxNUniqueReducer as R;
    use DataType::*;
    use VecGroupedReduction as VGR;
    Ok(match &dtype {
        Boolean | Null => Box::new(VGR::new(dtype, R::<BooleanType>::new(output))),
        _ if dtype.is_primitive_numeric() || dtype.is_temporal() => {
            with_match_physical_numeric_polars_type!(dtype.to_physical(), |$T| {
                Box::new(VGR::new(dtype, R::<$T>::new(output)))
            })
        },
        String => Box::new(VGR::new(dtype, R::<StringType>::new(output))),
        Binary => Box::new(VGR::new(dtype, R::<BinaryType>::new(output))),
        #[cfg(feature = "dtype-decimal")]
        Decimal(_, _) => Box::new(VGR::new(dtype, R::<Int128Type>::new(output))),
        #[cfg(feature = "dtype-categorical")]
        Categorical(..) | Enum(..) => {
            let physical = dtype.cat_physical()?;
            // `cast_series` materializes the physical codes as a Series.
            #[cfg(not(feature = "dtype-u8"))]
            polars_ensure!(
                physical != CategoricalPhysical::U8,
                InvalidOperation: "`approx_n_unique` on {dtype} requires feature `dtype-u8`"
            );
            #[cfg(not(feature = "dtype-u16"))]
            polars_ensure!(
                physical != CategoricalPhysical::U16,
                InvalidOperation: "`approx_n_unique` on {dtype} requires feature `dtype-u16`"
            );
            with_match_categorical_physical_type!(physical, |$C| {
                type Physical = <$C as PolarsCategoricalType>::PolarsPhysical;
                if let Categorical(_, mapping) = &dtype {
                    let reducer = R::<Physical, _> {
                        hasher: mapping.clone(),
                        output,
                        marker: PhantomData,
                    };
                    Box::new(VGR::new(dtype, reducer))
                } else {
                    Box::new(VGR::new(dtype, R::<Physical>::new(output)))
                }
            })
        },
        _ => {
            polars_bail!(InvalidOperation: "`approx_n_unique` operation not supported for dtype `{dtype}`")
        },
    })
}

#[derive(Clone)]
struct ApproxNUniqueReducer<T, H = PlFixedStateQuality> {
    hasher: H,
    output: Output,
    marker: PhantomData<T>,
}

impl<T> ApproxNUniqueReducer<T> {
    fn new(output: Output) -> Self {
        Self {
            hasher: PlFixedStateQuality::default(),
            output,
            marker: PhantomData,
        }
    }
}

impl<T, H> Reducer for ApproxNUniqueReducer<T, H>
where
    T: PolarsPhysicalType + Clone,
    H: for<'a> SketchHash<T::Physical<'a>> + Clone + Send + Sync + 'static,
{
    type Dtype = T;
    type Value = CardinalitySketch;

    #[inline(always)]
    fn init(&self) -> Self::Value {
        CardinalitySketch::new()
    }

    fn cast_series<'a>(&self, s: &'a Series) -> Cow<'a, Series> {
        // A Null column is read as boolean nulls.
        if s.dtype().is_null() {
            Cow::Owned(s.cast(&DataType::Boolean).unwrap())
        } else {
            s.to_physical_repr()
        }
    }

    #[inline(always)]
    fn combine(&self, a: &mut Self::Value, b: &Self::Value) {
        a.combine(b);
    }

    #[inline(always)]
    fn reduce_one(
        &self,
        a: &mut Self::Value,
        b: Option<<Self::Dtype as PolarsDataType>::Physical<'_>>,
        _seq_id: u64,
    ) {
        a.insert(self.hasher.sketch_hash(b));
    }

    fn reduce_ca(&self, v: &mut Self::Value, ca: &ChunkedArray<Self::Dtype>, _seq_id: u64) {
        for val in ca.iter() {
            v.insert(self.hasher.sketch_hash(val));
        }
    }

    fn finish(
        &self,
        v: Vec<Self::Value>,
        m: Option<Bitmap>,
        _dtype: &DataType,
    ) -> PolarsResult<Series> {
        assert!(m.is_none());
        Ok(match self.output {
            Output::Estimate => {
                let ca: IdxCa = v
                    .into_iter()
                    .map(|sketch| sketch.estimate().min(IdxSize::MAX as usize) as IdxSize)
                    .collect_ca(PlSmallStr::EMPTY);
                ca.into_series()
            },
            #[cfg(all(feature = "dtype-array", feature = "dtype-u8"))]
            Output::State => {
                let states: Vec<_> = v.into_iter().map(CardinalitySketch::into_state).collect();
                let len = states.len();
                let values = PrimitiveArray::from_vec(states.into_flattened());
                ArrayChunked::from_aligned_values(
                    PlSmallStr::EMPTY,
                    &DataType::UInt8,
                    CardinalitySketch::NUM_BUCKETS,
                    vec![values.boxed()],
                    len,
                )
                .into_series()
            },
        })
    }
}
