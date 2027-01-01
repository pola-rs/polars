mod default;
mod groups;
use std::borrow::Cow;
use std::cmp::Ordering;

use default::*;
pub use groups::AsofJoinBy;
use num_traits::NumCast;
use polars_core::prelude::*;
use polars_defs::join::AsofStrategy;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::slice_enum::Slice;
use polars_utils::total_ord::TotalOrd;

use super::{_finish_join, build_tables, build_tables_from_arrays, par_map_collect};
use crate::frame::IntoDf;
use crate::series::SeriesMethods;

#[inline]
fn ge_allow_eq<T: TotalOrd>(l: &T, r: &T, allow_eq: bool) -> bool {
    match l.tot_cmp(r) {
        Ordering::Equal => allow_eq,
        Ordering::Greater => true,
        Ordering::Less => false,
    }
}

#[inline]
fn lt_allow_eq<T: TotalOrd>(l: &T, r: &T, allow_eq: bool) -> bool {
    match l.tot_cmp(r) {
        Ordering::Equal => allow_eq,
        Ordering::Less => true,
        Ordering::Greater => false,
    }
}

/// Scale a logical numeric tolerance to the physical units of a decimal join key.
#[cfg(feature = "dtype-decimal")]
fn scale_asof_tolerance_to_physical(
    key_dtype: &DataType,
    tolerance: Option<AnyValue<'static>>,
) -> PolarsResult<Option<AnyValue<'static>>> {
    use polars_compute::decimal::POW10_I128;

    let Some(tol) = tolerance else {
        return Ok(None);
    };
    let DataType::Decimal(_, scale) = key_dtype else {
        return Ok(Some(tol));
    };
    // The planner stores integer-key tolerance as an unsigned physical distance.
    if matches!(tol, AnyValue::UInt64(_)) {
        return Ok(Some(tol));
    }
    if let AnyValue::Decimal(v, _, tol_scale) = tol {
        if tol_scale == *scale {
            return Ok(Some(AnyValue::Int128(v)));
        }
    }
    let factor = POW10_I128[*scale] as u128;
    if factor == 1 {
        return Ok(Some(tol));
    }
    if let Some(v) = tol.extract::<f64>() {
        let scaled = v * factor as f64;
        return Ok(Some(AnyValue::Int128(scaled as i128)));
    }
    let distance = match tol.extract::<i128>() {
        Some(v) => v.unsigned_abs(),
        None => tol.try_extract::<u128>()?,
    };
    let scaled = distance.saturating_mul(factor);
    let out = if scaled <= u64::MAX as u128 {
        AnyValue::UInt64(scaled as u64)
    } else {
        AnyValue::UInt128(scaled)
    };
    Ok(Some(out))
}

#[cfg(not(feature = "dtype-decimal"))]
fn scale_asof_tolerance_to_physical(
    _: &DataType,
    tolerance: Option<AnyValue<'static>>,
) -> PolarsResult<Option<AnyValue<'static>>> {
    Ok(tolerance)
}

/// The largest key distance a match may have. For integer keys this is the size of the
/// tolerance, capped at the largest distance two keys can have; the planner stores the tolerance
/// in this form.
fn abs_tolerance<T: NumericNative>(tolerance: &AnyValue) -> PolarsResult<T::Abs> {
    if T::is_float() {
        return Ok(tolerance.try_extract::<T>()?.abs_diff(T::zero()));
    }
    let distance = match tolerance.extract::<i128>() {
        Some(v) => v.unsigned_abs(),
        None => tolerance.try_extract::<u128>()?,
    };
    Ok(NumCast::from(distance).unwrap_or_else(T::max_abs_diff))
}

trait AsofJoinState<T> {
    fn next<F: FnMut(IdxSize) -> Option<T>>(
        &mut self,
        left_val: &T,
        right: F,
        n_right: IdxSize,
    ) -> Option<IdxSize>;

    fn new(allow_eq: bool) -> Self;
}

struct AsofJoinForwardState {
    scan_offset: IdxSize,
    allow_eq: bool,
}

impl<T: TotalOrd> AsofJoinState<T> for AsofJoinForwardState {
    fn new(allow_eq: bool) -> Self {
        AsofJoinForwardState {
            scan_offset: Default::default(),
            allow_eq,
        }
    }
    #[inline]
    fn next<F: FnMut(IdxSize) -> Option<T>>(
        &mut self,
        left_val: &T,
        mut right: F,
        n_right: IdxSize,
    ) -> Option<IdxSize> {
        while (self.scan_offset) < n_right {
            if let Some(right_val) = right(self.scan_offset) {
                if ge_allow_eq(&right_val, left_val, self.allow_eq) {
                    return Some(self.scan_offset);
                }
            }
            self.scan_offset += 1;
        }
        None
    }
}

struct AsofJoinBackwardState {
    // best_bound is the greatest right index <= left_val.
    best_bound: Option<IdxSize>,
    scan_offset: IdxSize,
    allow_eq: bool,
}

impl<T: TotalOrd> AsofJoinState<T> for AsofJoinBackwardState {
    fn new(allow_eq: bool) -> Self {
        AsofJoinBackwardState {
            scan_offset: Default::default(),
            best_bound: Default::default(),
            allow_eq,
        }
    }
    #[inline]
    fn next<F: FnMut(IdxSize) -> Option<T>>(
        &mut self,
        left_val: &T,
        mut right: F,
        n_right: IdxSize,
    ) -> Option<IdxSize> {
        while self.scan_offset < n_right {
            if let Some(right_val) = right(self.scan_offset) {
                if lt_allow_eq(&right_val, left_val, self.allow_eq) {
                    self.best_bound = Some(self.scan_offset);
                } else {
                    break;
                }
            }
            self.scan_offset += 1;
        }
        self.best_bound
    }
}

struct AsofJoinNearestState {
    /// The last value that is strictly smaller than the current
    /// left value.
    strictly_smaller: NullableIdxSize,
    /// If `allow_eq == false`: the first value strictly greater than the
    /// current left value.
    /// If `allow_eq == true`: the last value of the first chunk of equal
    /// values that are strictly greater than the current left value.
    upper_candidate: IdxSize,
    /// The end of the null values that follow `upper_candidate`.
    upper_nulls_end: IdxSize,
    /// The last non-null value that is <= the current left value.
    last_non_null_lower: NullableIdxSize,
    allow_eq: bool,
}

impl<T: NumericNative> AsofJoinState<T> for AsofJoinNearestState {
    fn new(allow_eq: bool) -> Self {
        AsofJoinNearestState {
            strictly_smaller: NullableIdxSize::null(),
            upper_candidate: 0,
            upper_nulls_end: 0,
            last_non_null_lower: NullableIdxSize::null(),
            allow_eq,
        }
    }
    #[inline]
    fn next<F: FnMut(IdxSize) -> Option<T>>(
        &mut self,
        left_val: &T,
        mut right: F,
        n_right: IdxSize,
    ) -> Option<IdxSize> {
        // Skipping ahead to the first value greater than left_val. This is
        // cheaper than computing differences.
        while self.upper_candidate < n_right {
            let Some(scan_right_val) = right(self.upper_candidate) else {
                self.upper_candidate += 1;
                continue;
            };
            if scan_right_val.tot_gt(left_val) {
                break;
            }
            self.last_non_null_lower = self.upper_candidate.into();
            self.upper_candidate += 1;
        }

        if self.allow_eq
            && let Some(idx) = self.last_non_null_lower.to_opt()
            && right(idx).is_some_and(|val| val.tot_eq(left_val))
        {
            return Some(idx);
        }

        // It is possible there are later elements equal to our
        // scan, so keep going on. There can be nulls in between.
        if self.upper_candidate < n_right
            && let Some(upper) = right(self.upper_candidate)
        {
            let mut cursor = self.upper_nulls_end.max(self.upper_candidate + 1);
            while cursor < n_right {
                let val = right(cursor);
                if val.is_some_and(|val| val.tot_eq(&upper)) {
                    self.upper_candidate = cursor;
                } else if val.is_some() {
                    break;
                }
                cursor += 1;
            }
            self.upper_nulls_end = cursor;
        }

        let mut cursor = self.strictly_smaller.to_opt().unwrap_or(0);
        while cursor < self.upper_candidate {
            let Some(scan_right_val) = right(cursor) else {
                cursor += 1;
                continue;
            };
            if scan_right_val.tot_ge(left_val) {
                break;
            }
            self.strictly_smaller = cursor.into();
            cursor += 1;
        }

        let mut right_get = |idx: IdxSize| (idx < n_right).then(|| right(idx)).flatten();
        let strictly_smaller = self.strictly_smaller.to_opt();
        let lower = strictly_smaller.and_then(&mut right_get);
        let upper = right_get(self.upper_candidate);
        match (lower, upper) {
            (None, None) => None,
            (Some(_), None) => strictly_smaller,
            (None, Some(_)) => Some(self.upper_candidate),
            (Some(lo), Some(hi)) => {
                let lo_diff = left_val.abs_diff(lo);
                let hi_diff = left_val.abs_diff(hi);
                if hi_diff <= lo_diff {
                    Some(self.upper_candidate)
                } else {
                    strictly_smaller
                }
            },
        }
    }
}

pub fn _check_asof_columns(
    a: &Series,
    b: &Series,
    has_tolerance: bool,
    check_sortedness: bool,
    by_groups_present: bool,
) -> PolarsResult<()> {
    let dtype_a = a.dtype();
    let dtype_b = b.dtype();
    if has_tolerance {
        polars_ensure!(
            dtype_a.to_physical().is_primitive_numeric() && dtype_b.to_physical().is_primitive_numeric(),
            InvalidOperation:
            "asof join with tolerance is only supported on numeric/temporal keys, got left: `{}`, right: `{}`", dtype_a, dtype_b
        );
    } else {
        polars_ensure!(
            dtype_a.to_physical().is_primitive() && dtype_b.to_physical().is_primitive(),
            InvalidOperation:
            "asof join is only supported on primitive key types, got left: `{}`, right: `{}`", dtype_a, dtype_b
        );
    }
    polars_ensure!(
        dtype_a == dtype_b,
        ComputeError: "mismatching key dtypes in asof-join: `{}` and `{}`",
        a.dtype(), b.dtype()
    );
    if check_sortedness {
        if by_groups_present {
            polars_warn!("Sortedness of columns cannot be checked when 'by' groups provided");
        } else {
            a.ensure_sorted_arg("asof_join")?;
            b.ensure_sorted_arg("asof_join")?;
        }
    }
    Ok(())
}

/// Converts an asof join key to the representation it is compared on.
/// Categoricals are ordered lexically, so they are compared as strings.
pub fn _asof_key_to_physical(s: &Series) -> PolarsResult<Series> {
    if s.dtype().is_categorical() {
        s.cast(&DataType::String)
    } else {
        Ok(s.to_physical_repr().into_owned())
    }
}

pub trait AsofJoin: IntoDf {
    #[doc(hidden)]
    #[allow(clippy::too_many_arguments)]
    fn _join_asof(
        &self,
        other: &DataFrame,
        left_key: &Series,
        right_key: &Series,
        strategy: AsofStrategy,
        tolerance: Option<AnyValue<'static>>,
        suffix: Option<PlSmallStr>,
        slice: Option<Slice>,
        coalesce: bool,
        allow_eq: bool,
        check_sortedness: bool,
    ) -> PolarsResult<DataFrame> {
        let self_df = self.to_df();

        _check_asof_columns(
            left_key,
            right_key,
            tolerance.is_some(),
            check_sortedness,
            false,
        )?;
        let tolerance = scale_asof_tolerance_to_physical(left_key.dtype(), tolerance)?;
        let left_key = _asof_key_to_physical(left_key)?;
        let right_key = _asof_key_to_physical(right_key)?;

        let mut take_idx =
            _join_asof_dispatch(&left_key, &right_key, strategy, tolerance, allow_eq)?;

        try_raise_polars_abort();

        // Drop right join column.
        let other = if coalesce && left_key.name() == right_key.name() {
            Cow::Owned(other.drop(right_key.name())?)
        } else {
            Cow::Borrowed(other)
        };

        let mut left = self_df.clone();
        if let Some(slice) = slice {
            left = left.slice(slice);
            take_idx = take_idx.slice(slice);
        }

        // SAFETY: join tuples are in bounds.
        let right_df = unsafe { other.take_unchecked(&take_idx) };

        _finish_join(left, right_df, suffix)
    }
}

pub fn _join_asof_dispatch(
    left_key: &Series,
    right_key: &Series,
    strategy: AsofStrategy,
    tolerance: Option<AnyValue<'static>>,
    allow_eq: bool,
) -> PolarsResult<IdxCa> {
    let take_idx = match left_key.dtype() {
        DataType::Int8 | DataType::UInt8 | DataType::Int16 | DataType::UInt16 => {
            let left_key = left_key.cast(&DataType::Int32).unwrap();
            let right_key = right_key.cast(&DataType::Int32).unwrap();
            let ca = left_key.i32().unwrap();
            join_asof_numeric(ca, &right_key, strategy, tolerance, allow_eq)
        },
        DataType::Int32 => {
            let ca = left_key.i32().unwrap();
            join_asof_numeric(ca, right_key, strategy, tolerance, allow_eq)
        },
        DataType::Int64 => {
            let ca = left_key.i64().unwrap();
            join_asof_numeric(ca, right_key, strategy, tolerance, allow_eq)
        },
        #[cfg(feature = "dtype-i128")]
        DataType::Int128 => {
            let ca = left_key.i128().unwrap();
            join_asof_numeric(ca, right_key, strategy, tolerance, allow_eq)
        },
        DataType::UInt32 => {
            let ca = left_key.u32().unwrap();
            join_asof_numeric(ca, right_key, strategy, tolerance, allow_eq)
        },
        DataType::UInt64 => {
            let ca = left_key.u64().unwrap();
            join_asof_numeric(ca, right_key, strategy, tolerance, allow_eq)
        },
        #[cfg(feature = "dtype-u128")]
        DataType::UInt128 => {
            let ca = left_key.u128().unwrap();
            join_asof_numeric(ca, right_key, strategy, tolerance, allow_eq)
        },
        #[cfg(feature = "dtype-f16")]
        DataType::Float16 => {
            let ca = left_key.f16().unwrap();
            join_asof_numeric(ca, right_key, strategy, tolerance, allow_eq)
        },
        DataType::Float32 => {
            let ca = left_key.f32().unwrap();
            join_asof_numeric(ca, right_key, strategy, tolerance, allow_eq)
        },
        DataType::Float64 => {
            let ca = left_key.f64().unwrap();
            join_asof_numeric(ca, right_key, strategy, tolerance, allow_eq)
        },
        DataType::Boolean => {
            let ca = left_key.bool().unwrap();
            join_asof::<BooleanType>(ca, right_key, strategy, allow_eq)
        },
        DataType::Binary => {
            let ca = left_key.binary().unwrap();
            join_asof::<BinaryType>(ca, right_key, strategy, allow_eq)
        },
        DataType::String => {
            let ca = left_key.str().unwrap();
            let right_binary = right_key.cast(&DataType::Binary).unwrap();
            join_asof::<BinaryType>(&ca.as_binary(), &right_binary, strategy, allow_eq)
        },
        dt => polars_bail!(opq = asof_join, dt),
    }?;
    Ok(take_idx)
}

impl AsofJoin for DataFrame {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_abs_tolerance() {
        // The same rule as the planner, so raw and planned tolerances give the same distance.
        assert_eq!(
            abs_tolerance::<i32>(&AnyValue::Int64(1 << 40)).unwrap(),
            u32::MAX
        );
        assert_eq!(abs_tolerance::<u32>(&AnyValue::Int32(-1)).unwrap(), 1);
        assert_eq!(abs_tolerance::<i32>(&AnyValue::Float64(-2.7)).unwrap(), 2);
        assert_eq!(
            abs_tolerance::<i64>(&AnyValue::Int64(i64::MIN)).unwrap(),
            1 << 63
        );
        assert_eq!(
            abs_tolerance::<i64>(&AnyValue::UInt64(1 << 63)).unwrap(),
            1 << 63
        );
        assert_eq!(abs_tolerance::<f64>(&AnyValue::Float64(-2.5)).unwrap(), 2.5);
    }

    #[cfg(feature = "dtype-decimal")]
    #[test]
    fn test_join_asof_decimal_tolerance_scaled() -> PolarsResult<()> {
        use polars_compute::decimal::i128_to_dec128;
        use polars_core::series::IsSorted;
        use polars_defs::join::AsofStrategy;

        let prec = 10;
        let scale = 2;
        let price = |v: i128| {
            Int128Chunked::from_iter_values(
                PlSmallStr::from_static("price"),
                std::iter::once(i128_to_dec128(v, prec, scale).unwrap()),
            )
            .into_decimal_unchecked(prec, scale)
            .into_series()
        };

        let mut left_price = price(100);
        let mut right_price = price(99);
        left_price.set_sorted_flag(IsSorted::Ascending);
        right_price.set_sorted_flag(IsSorted::Ascending);

        let left = DataFrame::new(1, vec![left_price.into()])?;
        let right = DataFrame::new(
            1,
            vec![right_price.into(), Series::new("v".into(), [1i32]).into()],
        )?;

        let out = left._join_asof(
            &right,
            left.column("price")?.as_materialized_series(),
            right.column("price")?.as_materialized_series(),
            AsofStrategy::Backward,
            Some(AnyValue::Int32(5)),
            None,
            None,
            true,
            true,
            false,
        )?;
        assert_eq!(out.column("v")?.get(0)?.extract::<i32>(), Some(1));
        Ok(())
    }
}
