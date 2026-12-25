use std::borrow::Cow;

use num_traits::{AsPrimitive, Zero};
use polars_arrow::array::PrimitiveArray;
#[cfg(feature = "dtype-decimal")]
use polars_compute::decimal::{DEC128_MAX_PREC, dec128_fits};
use polars_compute::float_sum::FloatSum;
use polars_core::error::constants::LENGTH_LIMIT_MSG;
use polars_core::prelude::sum_output_dtype;
use polars_core::with_match_physical_integer_polars_type;
use polars_utils::index::{idxsize_to_u64, idxsize_try_from};

use super::*;

/// With `null_on_empty`, groups without any non-null value give a missing value instead of zero.
pub fn new_sum_reduction(
    dtype: DataType,
    null_on_empty: bool,
) -> PolarsResult<Box<dyn GroupedReduction>> {
    // TODO: Move the error checks up and make this function infallible
    use DataType::*;

    fn new_reduction<R: Reducer + 'static>(
        dtype: DataType,
        reducer: R,
        null_on_empty: bool,
    ) -> Box<dyn GroupedReduction> {
        if null_on_empty {
            Box::new(VecMaskGroupedReduction::new(dtype, reducer))
        } else {
            Box::new(VecGroupedReduction::new(dtype, reducer))
        }
    }

    Ok(match dtype {
        Boolean => new_reduction(dtype, BoolSumReducer, null_on_empty),
        #[cfg(feature = "dtype-f16")]
        Float16 => new_reduction(
            dtype,
            FloatSumReducer::<Float16Type>(PhantomData),
            null_on_empty,
        ),
        Float32 => new_reduction(
            dtype,
            FloatSumReducer::<Float32Type>(PhantomData),
            null_on_empty,
        ),
        Float64 => new_reduction(
            dtype,
            FloatSumReducer::<Float64Type>(PhantomData),
            null_on_empty,
        ),
        _ if dtype.is_integer() => {
            with_match_physical_integer_polars_type!(dtype.to_physical(), |$T| {
                new_reduction(dtype, NumSumReducer::<$T>(PhantomData), null_on_empty)
            })
        },
        #[cfg(feature = "dtype-decimal")]
        Decimal(_, _) => new_reduction(dtype, DecimalSumReducer, null_on_empty),
        Duration(_) => new_reduction(
            dtype,
            NumSumReducer::<Int64Type>(PhantomData),
            null_on_empty,
        ),
        Null => Box::new(super::NullGroupedReduction::new(Scalar::null(
            DataType::Null,
        ))),
        String => {
            polars_bail!(
                op = "`sum`",
                DataType::String,
                hint = "you may mean to call `str.join` or `list.join`"
            );
        },
        _ => polars_bail!(op = "`sum`", dtype),
    })
}

struct NumSumReducer<T>(PhantomData<T>);
impl<T> Clone for NumSumReducer<T> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<T> Reducer for NumSumReducer<T>
where
    T: PolarsNumericType,
    <T as PolarsNumericType>::Native: SumCast,
{
    type Dtype = T;
    type Value = <T::Native as SumCast>::Sum;
    const ORDER_INDEPENDENT: bool = true;

    #[inline(always)]
    fn init(&self) -> Self::Value {
        Zero::zero()
    }

    fn cast_series<'a>(&self, s: &'a Series) -> Cow<'a, Series> {
        s.to_physical_repr()
    }

    #[inline(always)]
    fn combine(&self, a: &mut Self::Value, b: &Self::Value) {
        *a += *b;
    }

    #[inline(always)]
    fn reduce_one(&self, a: &mut Self::Value, b: Option<T::Native>, _seq_id: u64) {
        *a += b.map(Into::into).unwrap_or(Zero::zero());
    }

    fn reduce_ca(&self, v: &mut Self::Value, ca: &ChunkedArray<Self::Dtype>, _seq_id: u64) {
        for arr in ca.downcast_iter() {
            if arr.has_nulls() {
                for x in arr.iter() {
                    *v += x.copied().map(Into::into).unwrap_or(Zero::zero());
                }
            } else {
                for x in arr.values_iter().copied() {
                    *v += x.into();
                }
            }
        }
    }

    fn finish(
        &self,
        v: Vec<Self::Value>,
        m: Option<Bitmap>,
        dtype: &DataType,
    ) -> PolarsResult<Series> {
        let arr = Box::new(PrimitiveArray::from_vec(v).with_validity(m));
        Ok(unsafe {
            Series::from_chunks_and_dtype_unchecked(
                PlSmallStr::EMPTY,
                vec![arr],
                &sum_output_dtype(dtype),
            )
        })
    }
}

/// Sums float values in f64, rounding to the input type on `finish()`.
struct FloatSumReducer<T>(PhantomData<T>);
impl<T> Clone for FloatSumReducer<T> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<T> Reducer for FloatSumReducer<T>
where
    T: PolarsNumericType,
    T::Native: FloatSum<f64> + AsPrimitive<f64>,
    f64: AsPrimitive<T::Native>,
    ChunkedArray<T>: ChunkAgg<T::Native>,
{
    type Dtype = T;
    type Value = f64;
    const ORDER_INDEPENDENT: bool = true;

    #[inline(always)]
    fn init(&self) -> Self::Value {
        0.0
    }

    #[inline(always)]
    fn combine(&self, a: &mut Self::Value, b: &Self::Value) {
        *a += *b;
    }

    #[inline(always)]
    fn reduce_one(&self, a: &mut Self::Value, b: Option<T::Native>, _seq_id: u64) {
        *a += b.map_or(0.0, |x| x.as_());
    }

    fn reduce_ca(&self, v: &mut Self::Value, ca: &ChunkedArray<Self::Dtype>, _seq_id: u64) {
        *v += ChunkAgg::_sum_as_f64(ca);
    }

    #[inline(always)]
    unsafe fn reduce_range(
        &self,
        v: &mut Self::Value,
        arr: &PrimitiveArray<T::Native>,
        start: usize,
        len: usize,
        _seq_id: u64,
    ) -> bool {
        let (sum, num_valid) = unsafe { float_sum_range(arr, start, len) };
        *v += sum;
        num_valid > 0
    }

    fn finish(
        &self,
        v: Vec<Self::Value>,
        m: Option<Bitmap>,
        dtype: &DataType,
    ) -> PolarsResult<Series> {
        let v: Vec<T::Native> = v.into_iter().map(|x| x.as_()).collect();
        let arr = Box::new(PrimitiveArray::from_vec(v).with_validity(m));
        Ok(unsafe { Series::from_chunks_and_dtype_unchecked(PlSmallStr::EMPTY, vec![arr], dtype) })
    }
}

/// Sums Decimal128 values with overflow checking. `i128::MIN` marks a group
/// whose sum overflowed i128. Whether a sum fits 38 digits is only checked on
/// `finish()`, which raises a `ComputeError` if it doesn't.
#[cfg(feature = "dtype-decimal")]
const DECIMAL_SUM_OVERFLOW: i128 = i128::MIN;

/// Tests the sentinel on the high word only, which no valid decimal has.
#[cfg(feature = "dtype-decimal")]
#[inline(always)]
fn is_sum_overflow(x: i128) -> bool {
    (x >> 64) as i64 == i64::MIN
}

#[cfg(feature = "dtype-decimal")]
#[derive(Clone)]
struct DecimalSumReducer;

#[cfg(feature = "dtype-decimal")]
#[inline(always)]
fn add(a: i128, b: i128) -> i128 {
    a.checked_add(b).unwrap_or(DECIMAL_SUM_OVERFLOW)
}

#[cfg(feature = "dtype-decimal")]
impl Reducer for DecimalSumReducer {
    type Dtype = Int128Type;
    type Value = i128;
    const ORDER_INDEPENDENT: bool = true;

    #[inline(always)]
    fn init(&self) -> Self::Value {
        0
    }

    fn cast_series<'a>(&self, s: &'a Series) -> Cow<'a, Series> {
        s.to_physical_repr()
    }

    #[inline(always)]
    fn combine(&self, a: &mut Self::Value, b: &Self::Value) {
        *a = if is_sum_overflow(*a) || is_sum_overflow(*b) {
            DECIMAL_SUM_OVERFLOW
        } else {
            add(*a, *b)
        };
    }

    #[inline(always)]
    fn reduce_one(&self, a: &mut Self::Value, b: Option<i128>, _seq_id: u64) {
        if !is_sum_overflow(*a) {
            *a = add(*a, b.unwrap_or(0));
        }
    }

    fn reduce_ca(&self, v: &mut Self::Value, ca: &ChunkedArray<Self::Dtype>, _seq_id: u64) {
        if is_sum_overflow(*v) {
            return;
        }
        for arr in ca.downcast_iter() {
            let sum = match arr.validity().filter(|_| arr.has_nulls()) {
                Some(validity) => arr
                    .values()
                    .iter()
                    .zip(validity)
                    .try_fold(*v, |acc, (&x, valid)| {
                        acc.checked_add(if valid { x } else { 0 })
                    }),
                None => arr
                    .values()
                    .iter()
                    .try_fold(*v, |acc, &x| acc.checked_add(x)),
            };
            match sum {
                Some(sum) => *v = sum,
                None => {
                    *v = DECIMAL_SUM_OVERFLOW;
                    return;
                },
            }
        }
    }

    fn finish(
        &self,
        v: Vec<Self::Value>,
        m: Option<Bitmap>,
        dtype: &DataType,
    ) -> PolarsResult<Series> {
        polars_ensure!(
            v.iter().all(|x| dec128_fits(*x, DEC128_MAX_PREC)),
            ComputeError: "overflow in decimal addition in sum"
        );
        let arr = Box::new(PrimitiveArray::from_vec(v).with_validity(m));
        Ok(unsafe {
            Series::from_chunks_and_dtype_unchecked(
                PlSmallStr::EMPTY,
                vec![arr],
                &sum_output_dtype(dtype),
            )
        })
    }
}

/// Reduces as u64. Converts to IdxSize on `finish()`, raising bigidx error if the
/// result doesn't fit into the configured `IdxSize`.
#[derive(Default)]
pub struct IdxTypeCheckedSumReducer(PhantomData<(IdxType, UInt64Type)>);

impl IdxTypeCheckedSumReducer {
    pub fn new_grouped_reduction() -> VecGroupedReduction<Self> {
        VecGroupedReduction::new(DataType::IDX_DTYPE, Self::default())
    }
}

impl Clone for IdxTypeCheckedSumReducer {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl Reducer for IdxTypeCheckedSumReducer {
    type Dtype = IdxType;
    type Value = <<UInt64Type as PolarsNumericType>::Native as SumCast>::Sum;

    #[inline(always)]
    fn init(&self) -> Self::Value {
        Zero::zero()
    }

    fn cast_series<'a>(&self, s: &'a Series) -> Cow<'a, Series> {
        s.to_physical_repr()
    }

    #[inline(always)]
    fn combine(&self, a: &mut Self::Value, b: &Self::Value) {
        *a += *b;
    }

    #[inline(always)]
    fn reduce_one(
        &self,
        a: &mut Self::Value,
        b: Option<<Self::Dtype as PolarsNumericType>::Native>,
        _seq_id: u64,
    ) {
        *a += b.map(idxsize_to_u64).unwrap_or(0);
    }

    fn reduce_ca(&self, v: &mut Self::Value, ca: &ChunkedArray<Self::Dtype>, _seq_id: u64) {
        for arr in ca.downcast_iter() {
            if arr.has_nulls() {
                for x in arr.iter() {
                    *v += x.copied().map(idxsize_to_u64).unwrap_or(0);
                }
            } else {
                for x in arr.values_iter().copied() {
                    *v += idxsize_to_u64(x);
                }
            }
        }
    }

    fn finish(
        &self,
        v: Vec<Self::Value>,
        m: Option<Bitmap>,
        dtype: &DataType,
    ) -> PolarsResult<Series> {
        assert!(m.is_none());

        let len = v.len();
        let v: Vec<IdxSize> = v
            .into_iter()
            .filter_map(|x| idxsize_try_from(x).ok())
            .collect();

        polars_ensure!(
            v.len() == len,
            ComputeError:
            LENGTH_LIMIT_MSG
        );

        let arr = PrimitiveArray::from_vec(v);

        Ok(unsafe {
            Series::from_chunks_and_dtype_unchecked(
                PlSmallStr::EMPTY,
                vec![Box::new(arr)],
                &sum_output_dtype(dtype),
            )
        })
    }
}

#[derive(Clone)]
struct BoolSumReducer;

impl Reducer for BoolSumReducer {
    type Dtype = BooleanType;
    type Value = IdxSize;

    #[inline(always)]
    fn init(&self) -> Self::Value {
        0
    }

    #[inline(always)]
    fn combine(&self, a: &mut Self::Value, b: &Self::Value) {
        *a += *b;
    }

    #[inline(always)]
    fn reduce_one(&self, a: &mut Self::Value, b: Option<bool>, _seq_id: u64) {
        *a += b.unwrap_or(false) as IdxSize;
    }

    fn reduce_ca(&self, v: &mut Self::Value, ca: &ChunkedArray<Self::Dtype>, _seq_id: u64) {
        *v += ca.sum().unwrap_or(0) as IdxSize;
    }

    fn finish(
        &self,
        v: Vec<Self::Value>,
        m: Option<Bitmap>,
        dtype: &DataType,
    ) -> PolarsResult<Series> {
        assert!(dtype == &DataType::Boolean);
        let arr = PrimitiveArray::from_vec(v).with_validity(m);
        Ok(IdxCa::with_chunk(PlSmallStr::EMPTY, arr).into_series())
    }
}
