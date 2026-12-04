use std::borrow::Cow;

use num_traits::{NumCast, Zero};
use polars_arrow::array::PrimitiveArray;
use polars_arrow::bitmap::bitmask::BitMask;
#[cfg(feature = "dtype-decimal")]
use polars_compute::decimal::{DEC128_MAX_PREC, dec128_fits};
use polars_compute::float_sum::FloatSum;
use polars_compute::sum::{WrappingAdd, WrappingSum, wrapping_sum_with_mask_upcast};
use polars_core::error::constants::LENGTH_LIMIT_MSG;
use polars_core::prelude::sum_output_dtype;
use polars_core::with_match_physical_numeric_polars_type;
use polars_utils::float::IsFloat;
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
        Float32 => new_reduction(
            dtype,
            NarrowFloatSumReducer::<Float32Type>(PhantomData),
            null_on_empty,
        ),
        #[cfg(feature = "dtype-f16")]
        Float16 => new_reduction(
            dtype,
            NarrowFloatSumReducer::<Float16Type>(PhantomData),
            null_on_empty,
        ),
        _ if dtype.is_primitive_numeric() => {
            with_match_physical_numeric_polars_type!(dtype.to_physical(), |$T| {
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
    <T as PolarsNumericType>::Native: SumCast + FloatSum<f64> + WrappingSum,
    <T::Native as SumCast>::Sum: WrappingAdd,
    ChunkedArray<T>: ChunkAgg<T::Native>,
{
    type Dtype = T;
    type Value = <T::Native as SumCast>::Sum;
    const ORDER_INDEPENDENT: bool = true;
    const ONE_RUN_FOR_FLOATS: bool = true;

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
        if T::Native::is_float() {
            *v += ChunkAgg::sum(ca).map(Into::into).unwrap_or(Zero::zero());
        } else {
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
    }

    #[inline(always)]
    unsafe fn reduce_range(
        &self,
        v: &mut Self::Value,
        arr: &PrimitiveArray<T::Native>,
        start: usize,
        len: usize,
        seq_id: u64,
    ) -> bool {
        if !T::Native::is_f64() {
            if T::Native::is_float() || !arr.has_nulls() {
                return unsafe { reduce_range_per_row(self, v, arr, start, len, seq_id) };
            }
            // Integers with nulls: the masked kernels on the slices, not a check of every row
            // and no array clone per run.
            let validity = arr.validity().unwrap();
            // SAFETY: the rows are in bounds.
            let vals = unsafe { arr.values().get_unchecked(start..start + len) };
            let mask = unsafe { BitMask::from_bitmap(validity).sliced_unchecked(start, len) };
            let sum: <T::Native as SumCast>::Sum =
                if std::any::TypeId::of::<T::Native>() == std::any::TypeId::of::<Self::Value>() {
                    WrappingSum::wrapping_sum_with_validity(vals, &mask).into()
                } else {
                    wrapping_sum_with_mask_upcast(vals, &mask)
                };
            *v += sum;
            return mask.set_bits() > 0;
        }
        let (sum, num_valid) = unsafe { float_sum_range(arr, start, len) };
        *v += <Self::Value as NumCast>::from(sum).unwrap();
        num_valid > 0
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

/// Sums Float32 and Float16 values into a Float32 state: each run is summed with the blocked
/// float kernel, then added to the state, and Float16 is only rounded when finishing.
struct NarrowFloatSumReducer<T>(PhantomData<T>);
impl<T> Clone for NarrowFloatSumReducer<T> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<T> Reducer for NarrowFloatSumReducer<T>
where
    T: PolarsNumericType,
    T::Native: FloatSum<f32> + Into<f32> + From<f32>,
{
    type Dtype = T;
    type Value = f32;
    const ORDER_INDEPENDENT: bool = true;
    const ONE_RUN: bool = true;

    #[inline(always)]
    fn init(&self) -> Self::Value {
        0.0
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
        *a += b.map(Into::into).unwrap_or(0.0);
    }

    fn reduce_ca(&self, v: &mut Self::Value, ca: &ChunkedArray<Self::Dtype>, _seq_id: u64) {
        for arr in ca.downcast_iter() {
            // SAFETY: the whole array is in bounds.
            *v += unsafe { float_sum_range_as::<T::Native, f32>(arr, 0, arr.len()) }.0;
        }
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
        let (sum, num_valid) = unsafe { float_sum_range_as::<T::Native, f32>(arr, start, len) };
        *v += sum;
        num_valid > 0
    }

    fn finish(
        &self,
        v: Vec<Self::Value>,
        m: Option<Bitmap>,
        dtype: &DataType,
    ) -> PolarsResult<Series> {
        let v: Vec<T::Native> = v.into_iter().map(<T::Native as From<f32>>::from).collect();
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

/// A Decimal128 sum as a wrapping i128 and the net number of times it wrapped around. The sum is
/// exact if the wrap count is zero, whatever the order of the additions. Whether a sum fits 38
/// digits is only checked on `finish()`, which raises a `ComputeError` if it doesn't.
#[cfg(feature = "dtype-decimal")]
#[derive(Clone, Copy)]
struct DecimalSum {
    sum: i128,
    wraps: i64,
}

#[cfg(feature = "dtype-decimal")]
impl DecimalSum {
    #[inline(always)]
    fn add(&mut self, x: i128) {
        let (sum, wrapped) = self.sum.overflowing_add(x);
        self.sum = sum;
        if wrapped {
            self.wraps += if x > 0 { 1 } else { -1 };
        }
    }
}

#[cfg(feature = "dtype-decimal")]
#[derive(Clone)]
struct DecimalSumReducer;

#[cfg(feature = "dtype-decimal")]
impl Reducer for DecimalSumReducer {
    type Dtype = Int128Type;
    type Value = DecimalSum;
    const ORDER_INDEPENDENT: bool = true;

    #[inline(always)]
    fn init(&self) -> Self::Value {
        DecimalSum { sum: 0, wraps: 0 }
    }

    fn cast_series<'a>(&self, s: &'a Series) -> Cow<'a, Series> {
        s.to_physical_repr()
    }

    #[inline(always)]
    fn combine(&self, a: &mut Self::Value, b: &Self::Value) {
        a.wraps += b.wraps;
        a.add(b.sum);
    }

    #[inline(always)]
    fn reduce_one(&self, a: &mut Self::Value, b: Option<i128>, _seq_id: u64) {
        a.add(b.unwrap_or(0));
    }

    fn reduce_ca(&self, v: &mut Self::Value, ca: &ChunkedArray<Self::Dtype>, _seq_id: u64) {
        for arr in ca.downcast_iter() {
            match arr.validity().filter(|_| arr.has_nulls()) {
                Some(validity) => {
                    for (&x, valid) in arr.values().iter().zip(validity) {
                        v.add(if valid { x } else { 0 });
                    }
                },
                None => {
                    for &x in arr.values().iter() {
                        v.add(x);
                    }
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
            v.iter()
                .all(|x| x.wraps == 0 && dec128_fits(x.sum, DEC128_MAX_PREC)),
            ComputeError: "overflow in decimal addition in sum"
        );
        let v: Vec<i128> = v.into_iter().map(|x| x.sum).collect();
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
