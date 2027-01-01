use num_traits::Zero;
/// Functionality shared between list and array arithmetic implementations.
use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::compute::concatenate::concatenate;
use polars_arrow::compute::utils::combine_validities_and;
use polars_compute::arithmetic::ArithmeticKernel;
use polars_compute::arithmetic::pl_num::PlNumArithmetic;
use polars_compute::comparisons::TotalEqKernel;
use polars_error::PolarsResult;
use polars_utils::float::IsFloat;

use super::*;
use crate::series::ChunkedArray;
use crate::utils::try_get_supertype;

macro_rules! with_match_pl_num_arith {
    ($op:expr, $swapped:expr, | $_:tt $OP:tt | $($body:tt)* ) => ({
        macro_rules! __with_func__ {( $_ $OP:tt ) => ( $($body)* )}

        match $op {
            NumericOp::Add => __with_func__! { (PlNumArithmetic::wrapping_add) },
            NumericOp::Sub => {
                if $swapped {
                    __with_func__! { (|b, a| PlNumArithmetic::wrapping_sub(a, b)) }
                } else {
                    __with_func__! { (PlNumArithmetic::wrapping_sub) }
                }
            },
            NumericOp::Mul => __with_func__! { (PlNumArithmetic::wrapping_mul) },
            NumericOp::Div => {
                if $swapped {
                    __with_func__! { (|b, a| scalar_division(a, b, PlNumArithmetic::legacy_div)) }
                } else {
                    __with_func__! { (|a, b| scalar_division(a, b, PlNumArithmetic::legacy_div)) }
                }
            },
            NumericOp::Rem => {
                if $swapped {
                    __with_func__! { (|b, a| scalar_division(a, b, PlNumArithmetic::wrapping_mod)) }
                } else {
                    __with_func__! { (|a, b| scalar_division(a, b, PlNumArithmetic::wrapping_mod)) }
                }
            },
            NumericOp::FloorDiv => {
                if $swapped {
                    __with_func__! { (|b, a| scalar_division(a, b, PlNumArithmetic::wrapping_floor_div)) }
                } else {
                    __with_func__! { (|a, b| scalar_division(a, b, PlNumArithmetic::wrapping_floor_div)) }
                }
            },
            NumericOp::TruncDiv => {
                if $swapped {
                    __with_func__! { (|b, a| scalar_division(a, b, PlNumArithmetic::wrapping_trunc_div)) }
                } else {
                    __with_func__! { (|a, b| scalar_division(a, b, PlNumArithmetic::wrapping_trunc_div)) }
                }
            },
        }
    })
}

#[derive(Debug, Clone)]
pub(super) enum NumericOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    FloorDiv,
    TruncDiv,
}

impl NumericOp {
    pub(super) fn name(&self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Sub => "sub",
            Self::Mul => "mul",
            Self::Div => "div",
            Self::Rem => "rem",
            Self::FloorDiv => "floor_div",
            Self::TruncDiv => "trunc_div",
        }
    }

    pub(super) fn try_get_leaf_supertype(
        &self,
        prim_dtype_lhs: &DataType,
        prim_dtype_rhs: &DataType,
    ) -> PolarsResult<DataType> {
        let dtype = try_get_supertype(prim_dtype_lhs, prim_dtype_rhs)?;

        Ok(if matches!(self, Self::Div) {
            if dtype.is_float() {
                dtype
            } else {
                DataType::Float64
            }
        } else if prim_dtype_lhs == &DataType::Boolean && prim_dtype_rhs == &DataType::Boolean {
            return Ok(IDX_DTYPE);
        } else {
            dtype
        })
    }

    /// For operations that perform divisions on integers, sets the validity to NULL on rows where
    /// the denominator is 0.
    pub(super) fn prepare_numeric_op_side_validities(
        &self,
        lhs: &mut Box<dyn Array>,
        rhs: &mut Box<dyn Array>,
        prim_dtype: &DataType,
        swapped: bool,
    ) {
        if prim_dtype.is_float() {
            return;
        }
        match self {
            Self::Div | Self::Rem | Self::FloorDiv | Self::TruncDiv => {
                let target = if swapped { lhs } else { rhs };
                let ne_0 = with_match_physical_integer_polars_type!(prim_dtype, |$T| {
                    as_primitive::<$T>(target.as_ref()).tot_ne_kernel_broadcast(&Zero::zero())
                });
                let validity = combine_validities_and(target.validity(), Some(&ne_0));
                *target = target.with_validity(validity);
            },
            _ => {},
        }
    }

    /// Applies this operation to the values of `lhs` and `rhs` at every range of `ranges`, and
    /// returns an array aligned to `lhs` without a validity. Values outside of the ranges are
    /// unspecified.
    ///
    /// # Safety
    /// The ranges must be in bounds of `lhs` and `rhs`, and both arrays must be of type
    /// `prim_dtype`.
    pub(super) unsafe fn apply_ranges(
        &self,
        lhs: &dyn Array,
        rhs: &dyn Array,
        prim_dtype: &DataType,
        swapped: bool,
        ranges: impl Iterator<Item = LeafRange>,
    ) -> Box<dyn Array> {
        let mut ranges = ranges;
        let next_ranges: NextRanges = &mut |out| merge_ranges(&mut ranges, out);
        unsafe { self.apply_range_batches(lhs, rhs, prim_dtype, swapped, next_ranges) }
    }

    unsafe fn apply_range_batches(
        &self,
        lhs: &dyn Array,
        rhs: &dyn Array,
        prim_dtype: &DataType,
        swapped: bool,
        next_ranges: NextRanges,
    ) -> Box<dyn Array> {
        with_match_physical_numeric_polars_type!(prim_dtype, |$T| {
            let output_len = lhs.len();
            let lhs = as_primitive::<$T>(lhs).values().as_ptr();
            let rhs = as_primitive::<$T>(rhs).values().as_ptr();
            let mut out = Vec::with_capacity(output_len);
            let out_ptr = out.as_mut_ptr();
            for_each_batch(next_ranges, &mut |ranges| unsafe {
                self.apply_range_batch(ranges, lhs, rhs, out_ptr, swapped)
            });
            unsafe { out.set_len(output_len) };
            Box::new(PrimitiveArray::<<$T as PolarsNumericType>::Native>::from_vec(out))
        })
    }

    /// Applies this operation to the values of every row of `lhs` and the value of `rhs` at that
    /// row, and returns an array aligned to `lhs` without a validity. Values outside of the rows
    /// are unspecified.
    ///
    /// # Safety
    /// The offsets must be in bounds of `lhs`, `rhs` must have a value for every row, and both
    /// arrays must be of type `prim_dtype`.
    #[cfg(feature = "list_arithmetic")]
    pub(super) unsafe fn apply_row_values(
        &self,
        lhs: &dyn Array,
        rhs: &dyn Array,
        prim_dtype: &DataType,
        swapped: bool,
        offsets: &[i64],
    ) -> Box<dyn Array> {
        with_match_physical_numeric_polars_type!(prim_dtype, |$T| {
            let output_len = lhs.len();
            let lhs = as_primitive::<$T>(lhs).values().as_ptr();
            let rhs = as_primitive::<$T>(rhs).values().as_ptr();
            let mut out = Vec::with_capacity(output_len);
            unsafe {
                self.apply_row_values_impl(offsets, lhs, rhs, out.as_mut_ptr(), swapped);
                out.set_len(output_len);
            }
            Box::new(PrimitiveArray::<<$T as PolarsNumericType>::Native>::from_vec(out))
        })
    }

    /// Like [`apply_row_values`](Self::apply_row_values), but writes to `lhs`.
    ///
    /// # Panics
    /// Panics if the values of `lhs` are shared.
    ///
    /// # Safety
    /// See [`apply_row_values`](Self::apply_row_values).
    #[cfg(feature = "list_arithmetic")]
    pub(super) unsafe fn apply_row_values_in_place(
        &self,
        lhs: &mut dyn Array,
        rhs: &dyn Array,
        prim_dtype: &DataType,
        swapped: bool,
        offsets: &[i64],
    ) {
        with_match_physical_numeric_polars_type!(prim_dtype, |$T| {
            let lhs = lhs
                .as_any_mut()
                .downcast_mut::<PrimitiveArray<<$T as PolarsNumericType>::Native>>()
                .unwrap();
            let lhs = lhs.get_mut_values().unwrap().as_mut_ptr();
            let rhs = as_primitive::<$T>(rhs).values().as_ptr();
            unsafe { self.apply_row_values_in_place_impl(offsets, lhs, rhs, swapped) };
        })
    }

    /// Applies this operation to `width` values of `lhs` and the value of `rhs` for every row of
    /// `rhs`. A row starts `lhs_step` values after the previous one in `lhs`.
    ///
    /// # Safety
    /// The rows must be in bounds of `lhs`, and both arrays must be of type `prim_dtype`.
    #[cfg(feature = "array_arithmetic")]
    pub(super) unsafe fn apply_fixed_width_row_values(
        &self,
        lhs: &dyn Array,
        rhs: &dyn Array,
        prim_dtype: &DataType,
        swapped: bool,
        lhs_step: usize,
        width: usize,
    ) -> Box<dyn Array> {
        with_match_physical_numeric_polars_type!(prim_dtype, |$T| {
            let output_len = rhs.len() * width;
            let lhs = as_primitive::<$T>(lhs).values().as_ptr();
            let rhs = as_primitive::<$T>(rhs).values().as_slice();
            let mut out = Vec::with_capacity(output_len);
            unsafe {
                self.apply_fixed_width_row_values_impl(
                    lhs, rhs, out.as_mut_ptr(), swapped, lhs_step, width,
                );
                out.set_len(output_len);
            }
            Box::new(PrimitiveArray::<<$T as PolarsNumericType>::Native>::from_vec(out))
        })
    }

    unsafe fn apply_range_batch<T: PlNumArithmetic + IsFloat>(
        &self,
        ranges: &[LeafRange],
        lhs: *const T,
        rhs: *const T,
        out: *mut T,
        swapped: bool,
    ) {
        self.assert_supports::<T>();
        with_match_pl_num_arith!(self, swapped, |$OP| unsafe {
            for range in ranges {
                let (lhs, rhs) = (lhs.add(range.lhs), rhs.add(range.rhs));
                let out = out.add(range.lhs);
                for i in 0..range.len {
                    out.add(i).write($OP(*lhs.add(i), *rhs.add(i)));
                }
            }
        })
    }

    #[cfg(feature = "list_arithmetic")]
    unsafe fn apply_row_values_impl<T: PlNumArithmetic + IsFloat>(
        &self,
        offsets: &[i64],
        lhs: *const T,
        rhs: *const T,
        out: *mut T,
        swapped: bool,
    ) {
        self.assert_supports::<T>();
        with_match_pl_num_arith!(self, swapped, |$OP| unsafe {
            for (row, range) in offsets.windows(2).enumerate() {
                let (start, end) = (range[0] as usize, range[1] as usize);
                let r = *rhs.add(row);
                for_each_in_row(end - start, |i| {
                    out.add(start + i).write($OP(*lhs.add(start + i), r))
                });
            }
        })
    }

    #[cfg(feature = "list_arithmetic")]
    unsafe fn apply_row_values_in_place_impl<T: PlNumArithmetic + IsFloat>(
        &self,
        offsets: &[i64],
        values: *mut T,
        rhs: *const T,
        swapped: bool,
    ) {
        self.assert_supports::<T>();
        with_match_pl_num_arith!(self, swapped, |$OP| unsafe {
            for (row, range) in offsets.windows(2).enumerate() {
                let (start, end) = (range[0] as usize, range[1] as usize);
                let r = *rhs.add(row);
                for_each_in_row(end - start, |i| {
                    let v = values.add(start + i);
                    v.write($OP(*v, r))
                });
            }
        })
    }

    #[cfg(feature = "array_arithmetic")]
    unsafe fn apply_fixed_width_row_values_impl<T: PlNumArithmetic + IsFloat>(
        &self,
        lhs: *const T,
        rhs: &[T],
        out: *mut T,
        swapped: bool,
        lhs_step: usize,
        width: usize,
    ) {
        self.assert_supports::<T>();
        with_match_pl_num_arith!(self, swapped, |$OP| unsafe {
            for (row, &r) in rhs.iter().enumerate() {
                let (lhs, out) = (lhs.add(row * lhs_step), out.add(row * width));
                for_each_in_row(width, |i| out.add(i).write($OP(*lhs.add(i), r)));
            }
        })
    }

    /// The leaf supertype of a division is a float, so no integer division is compiled.
    #[inline(always)]
    fn assert_supports<T: IsFloat>(&self) {
        assert!(T::is_float() || !matches!(self, Self::Div));
    }

    /// # Panics
    /// Panics if:
    /// * lhs.len() != rhs.len()
    /// * dtype is not numeric.
    pub(super) fn apply_series(&self, lhs: &Series, rhs: &Series) -> Box<dyn Array> {
        assert_eq!(lhs.len(), rhs.len());
        debug_assert_eq!(lhs.dtype(), rhs.dtype());

        let lhs = lhs.rechunk();
        let rhs = rhs.rechunk();

        with_match_physical_numeric_polars_type!(lhs.dtype(), |$T| {
            let lhs: &ChunkedArray<$T> = lhs.as_ref().as_ref().as_ref();
            let rhs: &ChunkedArray<$T> = rhs.as_ref().as_ref().as_ref();

            let lhs = lhs.downcast_get(0).unwrap();
            let rhs = rhs.downcast_get(0).unwrap();

            Box::new(self.apply_arithmetic_kernel::<$T>(lhs.clone(), rhs.clone()))
        })
    }

    fn apply_arithmetic_kernel<T: PolarsNumericType>(
        &self,
        lhs: PrimitiveArray<T::Native>,
        rhs: PrimitiveArray<T::Native>,
    ) -> PrimitiveArray<T::Native> {
        match self {
            Self::Add => ArithmeticKernel::wrapping_add(lhs, rhs),
            Self::Sub => ArithmeticKernel::wrapping_sub(lhs, rhs),
            Self::Mul => ArithmeticKernel::wrapping_mul(lhs, rhs),
            Self::Div => ArithmeticKernel::legacy_div(lhs, rhs),
            Self::Rem => ArithmeticKernel::wrapping_mod(lhs, rhs),
            Self::FloorDiv => ArithmeticKernel::wrapping_floor_div(lhs, rhs),
            Self::TruncDiv => ArithmeticKernel::wrapping_trunc_div(lhs, rhs),
        }
    }

    /// [`apply_array_to_scalar`](Self::apply_array_to_scalar) with the first value of `rhs`.
    pub(super) fn apply_array_to_first_value(
        &self,
        lhs: Box<dyn Array>,
        rhs: &dyn Array,
        prim_dtype: &DataType,
        swapped: bool,
    ) -> Box<dyn Array> {
        with_match_physical_numeric_polars_type!(prim_dtype, |$T| {
            let arr_lhs = as_primitive::<$T>(lhs.as_ref()).clone();
            drop(lhs);
            let r = as_primitive::<$T>(rhs).values()[0];
            Box::new(self.apply_array_to_scalar::<$T>(arr_lhs, r, swapped))
        })
    }

    /// For list<->primitive where the primitive is broadcasted, we can dispatch to
    /// `ArithmeticKernel`, which can have optimized codepaths for when one side is
    /// a scalar.
    fn apply_array_to_scalar<T: PolarsNumericType>(
        &self,
        arr_lhs: PrimitiveArray<T::Native>,
        r: T::Native,
        swapped: bool,
    ) -> PrimitiveArray<T::Native> {
        match self {
            Self::Add => ArithmeticKernel::wrapping_add_scalar(arr_lhs, r),
            Self::Sub => {
                if swapped {
                    ArithmeticKernel::wrapping_sub_scalar_lhs(r, arr_lhs)
                } else {
                    ArithmeticKernel::wrapping_sub_scalar(arr_lhs, r)
                }
            },
            Self::Mul => ArithmeticKernel::wrapping_mul_scalar(arr_lhs, r),
            Self::Div => {
                if swapped {
                    ArithmeticKernel::legacy_div_scalar_lhs(r, arr_lhs)
                } else {
                    ArithmeticKernel::legacy_div_scalar(arr_lhs, r)
                }
            },
            Self::Rem => {
                if swapped {
                    ArithmeticKernel::wrapping_mod_scalar_lhs(r, arr_lhs)
                } else {
                    ArithmeticKernel::wrapping_mod_scalar(arr_lhs, r)
                }
            },
            Self::FloorDiv => {
                if swapped {
                    ArithmeticKernel::wrapping_floor_div_scalar_lhs(r, arr_lhs)
                } else {
                    ArithmeticKernel::wrapping_floor_div_scalar(arr_lhs, r)
                }
            },
            Self::TruncDiv => {
                if swapped {
                    ArithmeticKernel::wrapping_trunc_div_scalar_lhs(r, arr_lhs)
                } else {
                    ArithmeticKernel::wrapping_trunc_div_scalar(arr_lhs, r)
                }
            },
        }
    }
}

/// A range of leaf values, by its start in both inputs. The output is aligned to the left side.
#[derive(Clone, Copy)]
pub(super) struct LeafRange {
    pub(super) lhs: usize,
    pub(super) rhs: usize,
    pub(super) len: usize,
}

const RANGES_PER_BATCH: usize = 256;

/// Appends the next ranges, or none at the end.
type NextRanges<'a> = &'a mut dyn FnMut(&mut Vec<LeafRange>);

/// Moves ranges to `out` until it is full, as one range if they are adjacent on both sides.
#[inline]
fn merge_ranges(ranges: &mut impl Iterator<Item = LeafRange>, out: &mut Vec<LeafRange>) {
    let Some(mut merged) = ranges.next() else {
        return;
    };
    while out.len() + 1 < RANGES_PER_BATCH
        && let Some(range) = ranges.next()
    {
        if (merged.lhs + merged.len == range.lhs) & (merged.rhs + merged.len == range.rhs) {
            merged.len += range.len;
        } else {
            out.push(merged);
            merged = range;
        }
    }
    out.push(merged);
}

fn for_each_batch(next_ranges: NextRanges, func: &mut dyn FnMut(&[LeafRange])) {
    let mut ranges = Vec::with_capacity(RANGES_PER_BATCH);
    loop {
        next_ranges(&mut ranges);
        if ranges.is_empty() {
            return;
        }
        func(&ranges);
        ranges.clear();
    }
}

/// Calls `func` for every index of a row of `len` values. Short rows use a scalar loop, as the setup
/// of a vectorized loop costs more than it saves.
#[inline(always)]
fn for_each_in_row(len: usize, func: impl Fn(usize)) {
    if len < 8 {
        for i in 0..len {
            prevent_vectorization();
            func(i);
        }
    } else {
        for i in 0..len {
            func(i);
        }
    }
}

/// There are no vector instructions for integer division, and vectorizing a loop around it makes
/// it slower.
#[inline(always)]
fn scalar_division<T: IsFloat>(a: T, b: T, div: impl Fn(T, T) -> T) -> T {
    if !T::is_float() {
        prevent_vectorization();
    }
    div(a, b)
}

#[inline(always)]
fn prevent_vectorization() {
    std::hint::black_box(());
}

/// Repeats `width` values of `arr` from `start`, at most `max_repeats` times, such that short rows
/// form longer ranges. Returns the array, the start of the values and the number of repeats.
pub(super) fn repeat_row(
    arr: &dyn Array,
    start: usize,
    width: usize,
    max_repeats: usize,
) -> (Box<dyn Array>, usize, usize) {
    const MIN_VALUES: usize = 1024;

    let repeats = (MIN_VALUES / width.max(1)).clamp(1, max_repeats.max(1));
    if width == 0 || repeats == 1 {
        return (arr.to_boxed(), start, 1);
    }
    let row = arr.sliced(start, width);
    let rows = vec![row.as_ref(); repeats];
    (concatenate(&rows).unwrap(), 0, repeats)
}

fn as_primitive<T: PolarsNumericType>(arr: &dyn Array) -> &PrimitiveArray<T::Native> {
    arr.as_any().downcast_ref().unwrap()
}

#[derive(Debug)]
pub(super) enum BinaryOpApplyType {
    ListToList,
    ListToPrimitive,
    PrimitiveToList,
}

#[derive(Debug)]
pub(super) enum Broadcast {
    Left,
    Right,
    #[allow(clippy::enum_variant_names)]
    NoBroadcast,
}
