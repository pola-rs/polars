use num_traits::{AsPrimitive, PrimInt};
use polars_core::prelude::arity::unary_elementwise;
use polars_core::prelude::*;
use polars_core::utils::handle_casting_failures;
use polars_core::{with_match_physical_float_polars_type, with_match_physical_integer_polars_type};
use polars_defs::expr::RoundMode;
use polars_utils::broadcast::broadcast_len;
use polars_utils::float16::pf16;

use crate::series::clip_max;
use crate::series::ops::SeriesSealed;

/// The precision of a rounded `Decimal(precision, _)`: rounding away from zero can carry
/// into one more integer digit.
#[cfg(feature = "dtype-decimal")]
fn rounded_decimal_precision(precision: usize) -> usize {
    (precision + 1).min(polars_compute::decimal::DEC128_MAX_PREC)
}

/// Wraps rounded decimal values, raising if a carry doesn't fit the widened precision
/// (only possible at the maximum precision).
#[cfg(feature = "dtype-decimal")]
fn rounded_decimal(
    values: Int128Chunked,
    precision: usize,
    scale: usize,
    op: &str,
) -> PolarsResult<Series> {
    let precision = rounded_decimal_precision(precision);
    if precision == polars_compute::decimal::DEC128_MAX_PREC
        && values
            .iter()
            .flatten()
            .any(|v| !polars_compute::decimal::dec128_fits(v, precision))
    {
        polars_bail!(
            ComputeError: "overflow in decimal {op}: result doesn't fit Decimal({precision}, {scale})"
        );
    }
    Ok(values
        .into_decimal_unchecked(precision, scale)
        .into_series())
}

/// Rounds `s` so that a cast to `dtype` gives the value of a SQL `CAST`. Decimals round half
/// away from zero. Floats round half to even into an integer, and half away from zero into a
/// decimal. Nested values round by element. The precision of a decimal is left for the cast to
/// check. A float that doesn't fit the decimal type raises if `strict`, else it becomes null.
pub fn round_for_cast(s: &Series, dtype: &DataType, strict: bool) -> PolarsResult<Series> {
    let Some(rounded) = s.dtype().round_for_cast_dtype(dtype) else {
        return Ok(s.clone());
    };
    match (&rounded, dtype) {
        #[cfg(feature = "dtype-decimal")]
        (DataType::Decimal(precision, scale), _) if s.dtype().is_decimal() => {
            let ca = s.decimal()?;
            let excess = ca.scale() - scale;
            let values = ca.physical().apply_values(|v| {
                polars_compute::decimal::div_128_pow10_round_half_away(v, excess)
            });
            Ok(values
                .into_decimal_unchecked(*precision, *scale)
                .into_series())
        },
        #[cfg(feature = "dtype-decimal")]
        (_, DataType::Decimal(precision, scale)) => {
            let values = s.cast(&DataType::Float64)?;
            let rounded: Int128Chunked = unary_elementwise(values.f64()?, |v| {
                polars_compute::decimal::f64_to_dec128_round_half_away(v?, *precision, *scale)
            });
            let rounded = rounded
                .into_decimal_unchecked(*precision, *scale)
                .into_series();
            if strict && rounded.null_count() != s.null_count() {
                handle_casting_failures(s, &rounded)?;
            }
            Ok(rounded)
        },
        (_, dtype) if dtype.is_integer() => s.round(0, RoundMode::HalfToEven),
        (_, DataType::List(inner)) => {
            let s = match s.dtype() {
                #[cfg(feature = "dtype-array")]
                DataType::Array(from, _) => s.cast(&DataType::List(from.clone()))?,
                #[cfg(feature = "dtype-map")]
                DataType::Map(..) => s.map()?.storage().clone(),
                _ => s.clone(),
            };
            // Only round the values that the lists hold.
            let s = s.trim_lists_to_normalized_offsets().unwrap_or(s);
            let s = s.propagate_nulls().unwrap_or(s);
            Ok(s.list()?
                .apply_to_inner(&|s| round_for_cast(&s, inner, strict))?
                .into_series())
        },
        #[cfg(feature = "dtype-array")]
        (_, DataType::Array(inner, _)) => {
            let s = s.propagate_nulls().unwrap_or_else(|| s.clone());
            Ok(s.array()?
                .apply_to_inner(&|s| round_for_cast(&s, inner, strict))?
                .into_series())
        },
        #[cfg(feature = "dtype-struct")]
        (_, DataType::Struct(fields)) => {
            let s = s.propagate_nulls().unwrap_or_else(|| s.clone());
            Ok(s.struct_()?
                .try_apply_fields(|s| match fields.get(s.name()) {
                    Some(dtype) => round_for_cast(s, dtype, strict),
                    None => Ok(s.clone()),
                })?
                .into_series())
        },
        #[cfg(feature = "dtype-map")]
        (DataType::Map(..), DataType::Map(..)) => {
            let to = dtype.map_storage_dtype().unwrap();
            let storage = round_for_cast(s.map()?.storage(), &to, strict)?;
            Ok(MapChunked::try_from_storage(rounded, storage)?.into_series())
        },
        #[cfg(feature = "dtype-map")]
        (_, DataType::Map(..)) => round_for_cast(s, &dtype.map_storage_dtype().unwrap(), strict),
        _ => polars_bail!(opq = round_for_cast, s.dtype()),
    }
}

/// No number changes when it is rounded to this many decimals: the smallest `f64` with a 17th
/// digit is above `1e-341`.
const MAX_DECIMALS: i64 = 341;

/// Rounds each value to the integer number of decimals at the same row, null for a null number.
/// Either input can have length 1.
pub fn round_to(s: &Series, decimals: &Series, mode: RoundMode) -> PolarsResult<Series> {
    let decimals = match decimals.dtype() {
        DataType::UInt64 | DataType::UInt128 | DataType::Int128 => {
            let max = Series::new(PlSmallStr::EMPTY, [MAX_DECIMALS]);
            clip_max(decimals, &max)?.strict_cast(&DataType::Int64)?
        },
        _ => decimals.strict_cast(&DataType::Int64)?,
    };
    let decimals = decimals.i64()?;
    let len = broadcast_len([s.len(), decimals.len()])?;
    let dtype = match s.dtype() {
        #[cfg(feature = "dtype-decimal")]
        DataType::Decimal(precision, scale) => {
            DataType::Decimal(rounded_decimal_precision(*precision), *scale)
        },
        dtype => dtype.clone(),
    };
    let round = |s: &Series, decimals: Option<i64>| {
        let Some(decimals) = decimals else {
            return Ok(Series::full_null(s.name().clone(), s.len(), &dtype));
        };
        polars_ensure!(
            decimals >= 0,
            InvalidOperation: "rounding to a negative number of decimals ({}) is not supported", decimals
        );
        s.round(u32::try_from(decimals).unwrap_or(u32::MAX), mode)?
            .cast(&dtype)
    };
    if len == 0 {
        return Ok(Series::new_empty(s.name().clone(), &dtype));
    }
    if decimals.len() == 1 {
        return round(s, decimals.get(0));
    }

    let mut rows_by_decimals = PlIndexMap::<Option<i64>, Vec<IdxSize>>::default();
    for (row, decimals) in decimals.iter().enumerate() {
        rows_by_decimals
            .entry(decimals.map(|n| n.min(MAX_DECIMALS)))
            .or_default()
            .push(row as IdxSize);
    }
    let s = if s.len() == 1 {
        s.new_from_index(0, len)
    } else {
        s.clone()
    };
    let mut rounded = Series::new_empty(s.name().clone(), &dtype);
    let mut position = vec![0 as IdxSize; len];
    for (decimals, rows) in rows_by_decimals {
        for (i, row) in rows.iter().enumerate() {
            position[*row as usize] = (rounded.len() + i) as IdxSize;
        }
        // SAFETY: the rows are in bounds.
        let values = unsafe { s.take_slice_unchecked(&rows) };
        rounded.append(&round(&values, decimals)?)?;
    }
    // SAFETY: each row has a position in `rounded`.
    Ok(unsafe { rounded.take_slice_unchecked(&position) })
}

/// Rounds an integer half away from zero to `digits` significant digits, returning `None`
/// if the result doesn't fit `T`.
fn int_round_sig_figs<T: PrimInt>(v: T, digits: u32) -> Option<T> {
    let n = if let Some(abs) = v.to_i64().map(i64::unsigned_abs).or(v.to_u64()) {
        (abs | 1).ilog10() + 1
    } else {
        let abs = v.to_i128().map(i128::unsigned_abs).or(v.to_u128()).unwrap();
        abs.ilog10() + 1
    };
    if n <= digits {
        return Some(v);
    }
    // 10^(n - 1) <= |v|, and it is never equal to |T::MIN|, so the multiplier fits in T.
    let multiplier = T::from(10).unwrap().pow(n - digits);

    let neg = v < T::zero();
    let rem = v % multiplier;
    let truncated = v - rem;
    let rem_abs = if neg { T::zero() - rem } else { rem };
    if rem_abs < multiplier / (T::one() + T::one()) {
        Some(truncated)
    } else if neg {
        truncated.checked_sub(&multiplier)
    } else {
        truncated.checked_add(&multiplier)
    }
}

/// Apply the given rounding operation across f16/f32/f64 types.
fn apply_float_rounding(
    s: &Series,
    decimals: u32,
    f32_op: fn(f32) -> f32,
    f64_op: fn(f64) -> f64,
) -> Option<PolarsResult<Series>> {
    #[cfg(feature = "dtype-f16")]
    if let Ok(ca) = s.f16() {
        return Some(if decimals == 0 {
            let s = ca
                .apply_values(|val| f32_op(f32::from(val)).into())
                .into_series();
            Ok(s)
        } else if decimals >= 11 {
            // More precise than smallest denormal.
            Ok(s.clone())
        } else {
            let multiplier = 10.0_f32.powi(decimals as i32);
            let s = ca
                .apply_values(|val| {
                    let val_f32: f32 = val.into();
                    let ret: pf16 = (f32_op(val_f32 * multiplier) / multiplier).into();
                    if ret.is_finite() {
                        ret
                    } else {
                        // We return the original value which is correct both for overflows and non-finite inputs.
                        val
                    }
                })
                .into_series();
            Ok(s)
        });
    }
    if let Ok(ca) = s.f32() {
        return Some(if decimals == 0 {
            let s = ca.apply_values(f32_op).into_series();
            Ok(s)
        } else if decimals >= 47 {
            // More precise than smallest denormal.
            Ok(s.clone())
        } else {
            // Note we do the computation on f64 floats to not lose precision
            // when the computation is done, we cast to f32
            let multiplier = 10.0_f64.powi(decimals as i32);
            let s = ca
                .apply_values(|val| {
                    let ret = (f64_op(val as f64 * multiplier) / multiplier) as f32;
                    if ret.is_finite() {
                        ret
                    } else {
                        // We return the original value which is correct both for overflows and non-finite inputs.
                        val
                    }
                })
                .into_series();
            Ok(s)
        });
    }
    if let Ok(ca) = s.f64() {
        return Some(if decimals == 0 {
            let s = ca.apply_values(f64_op).into_series();
            Ok(s)
        } else if decimals >= 326 {
            // More precise than smallest denormal.
            Ok(s.clone())
        } else if decimals >= 300 {
            // We're getting into unrepresentable territory for the multiplier
            // here, split up the 10^n multiplier into 2^n and 5^n.
            let mul2 = libm::scalbn(1.0, decimals as i32);
            let invmul2 = 1.0 / mul2; // Still exact for any valid value of decimals.
            let mul5 = 5.0_f64.powi(decimals as i32);
            let s = ca
                .apply_values(|val| {
                    let ret = f64_op(val * mul2 * mul5) / mul5 * invmul2;
                    if ret.is_finite() {
                        ret
                    } else {
                        // We return the original value which is correct both for overflows and non-finite inputs.
                        val
                    }
                })
                .into_series();
            Ok(s)
        } else {
            let multiplier = 10.0_f64.powi(decimals as i32);
            let s = ca
                .apply_values(|val| {
                    let ret = f64_op(val * multiplier) / multiplier;
                    if ret.is_finite() { ret } else { val }
                })
                .into_series();
            Ok(s)
        });
    }
    None
}

pub trait RoundSeries: SeriesSealed {
    /// Round underlying floating point array to the given number of decimals.
    fn round(&self, decimals: u32, mode: RoundMode) -> PolarsResult<Series> {
        let s = self.as_series();

        #[allow(clippy::type_complexity)]
        let (f32_op, f64_op): (fn(f32) -> f32, fn(f64) -> f64) = match mode {
            RoundMode::HalfToEven => (f32::round_ties_even, f64::round_ties_even),
            RoundMode::HalfAwayFromZero => (f32::round, f64::round),
            RoundMode::ToZero => (f32::trunc, f64::trunc),
        };

        if let Some(result) = apply_float_rounding(s, decimals, f32_op, f64_op) {
            return result;
        }
        #[cfg(feature = "dtype-decimal")]
        if let Some(ca) = s.try_decimal() {
            let scale = ca.scale() as u32;
            if scale <= decimals {
                return Ok(ca.clone().into_series());
            }

            let decimal_delta = scale - decimals;
            let multiplier = 10i128.pow(decimal_delta);
            let threshold = multiplier / 2;

            let res = match mode {
                RoundMode::HalfToEven => ca.physical().apply_values(|v| {
                    // Compares the remainder with half the multiplier without doubling
                    // either, which could overflow i128 at scale 38.
                    let rem = v % multiplier;
                    let r = rem.unsigned_abs();
                    let rest = multiplier as u128 - r;
                    let odd = (v / multiplier) % 2 != 0;
                    let round_away = r > rest || (r == rest && odd);
                    let round_offset = if round_away {
                        if v < 0 { -multiplier } else { multiplier }
                    } else {
                        0
                    };
                    // The value of a null can overflow.
                    (v - rem).wrapping_add(round_offset)
                }),
                RoundMode::HalfAwayFromZero => ca.physical().apply_values(|v| {
                    let rem = v % multiplier;
                    let round_offset = if rem.abs() >= threshold {
                        if v < 0 { -multiplier } else { multiplier }
                    } else {
                        0
                    };
                    // The value of a null can overflow.
                    (v - rem).wrapping_add(round_offset)
                }),
                RoundMode::ToZero => {
                    let res = ca.physical().apply_values(|v| v - (v % multiplier));
                    return Ok(res
                        .into_decimal_unchecked(ca.precision(), scale as usize)
                        .into_series());
                },
            };
            return rounded_decimal(res, ca.precision(), scale as usize, "rounding");
        }

        let op = match mode {
            RoundMode::ToZero => "truncation ('to_zero')",
            RoundMode::HalfToEven => "rounding ('half_to_even')",
            RoundMode::HalfAwayFromZero => "rounding ('half_away_from_zero')",
        };
        polars_ensure!(
            s.dtype().is_integer(),
            op = op,
            got = s.dtype(),
            expected = "numeric"
        );
        Ok(s.clone())
    }

    /// Round to the given number of significant digits.
    fn round_sig_figs(&self, digits: i32) -> PolarsResult<Series> {
        let s = self.as_series();
        polars_ensure!(
            digits >= 1,
            InvalidOperation: "digits must be an integer >= 1, got {}", digits
        );

        #[cfg(feature = "dtype-decimal")]
        if let Some(ca) = s.try_decimal() {
            let precision = ca.precision();
            let scale = ca.scale() as u32;

            let s = ca.physical().apply_values(|v| {
                if v == 0 {
                    return 0;
                }

                let mut magnitude = v.abs().ilog10();
                let magnitude_mult = 10i128.pow(magnitude); // @Q? It might be better to do this with a
                // LUT.
                if v.abs() > magnitude_mult {
                    magnitude += 1;
                }
                let decimals = magnitude.saturating_sub(digits as u32);
                let multiplier = 10i128.pow(decimals); // @Q? It might be better to do this with a
                // LUT.
                let threshold = multiplier / 2;

                // We use rounding=ROUND_HALF_EVEN
                let rem = v % multiplier;
                let is_v_floor_even = decimals <= scale && ((v - rem) / multiplier) % 2 == 0;
                let threshold = threshold + i128::from(is_v_floor_even);
                // An exact value doesn't round, even when the threshold is 0.
                let round_offset = if rem != 0 && rem.abs() >= threshold {
                    multiplier
                } else {
                    0
                };
                let round_offset = if v < 0 { -round_offset } else { round_offset };
                v - rem + round_offset
            });

            return rounded_decimal(s, precision, scale as usize, "rounding");
        }

        polars_ensure!(
            s.dtype().is_primitive_numeric(),
            opq = round_sig_figs,
            got = s.dtype(),
            expected = "numeric"
        );
        if s.dtype().is_integer() {
            with_match_physical_integer_polars_type!(s.dtype(), |$T| {
                let ca: &ChunkedArray<$T> = s.as_ref().as_ref().as_ref();
                let out = ca.apply(|opt_v| opt_v.and_then(|v| int_round_sig_figs(v, digits as u32)));
                return Ok(out.into_series());
            });
        }
        with_match_physical_float_polars_type!(s.dtype(), |$T| {
            let ca: &ChunkedArray<$T> = s.as_ref().as_ref().as_ref();
            let s = ca.apply_values(|value| {
                let value = AsPrimitive::<f64>::as_(value);
                if value == 0.0 {
                    return AsPrimitive::<<$T as PolarsNumericType>::Native>::as_(value);
                }
                // To deal with very large/small numbers we split up 10^n in 5^n and 2^n.
                // The scaling by 2^n is almost always lossless.
                let exp = digits - 1 - value.abs().log10().floor() as i32;
                let pow5 = 5.0_f64.powi(exp);
                let scaled = libm::scalbn(value, exp) * pow5;
                let descaled = libm::scalbn(scaled.round() / pow5, -exp);
                AsPrimitive::<<$T as PolarsNumericType>::Native>::as_(
                    if descaled.is_finite() { descaled } else { value }
                )
            }).into_series();
            return Ok(s);
        });
    }

    /// Truncate underlying floating point array toward zero to the given number of decimals.
    fn truncate(&self, decimals: u32) -> PolarsResult<Series> {
        // Note: we make `truncate` available as its own function for discoverability
        // as this is how it is commonly known in other libraries/languages.
        self.round(decimals, RoundMode::ToZero)
    }

    /// Floor underlying floating point array to the lowest integers smaller or equal to the float value.
    fn floor(&self) -> PolarsResult<Series> {
        let s = self.as_series();

        if let Ok(ca) = s.f32() {
            let s = ca.apply_values(|val| val.floor()).into_series();
            return Ok(s);
        }
        if let Ok(ca) = s.f64() {
            let s = ca.apply_values(|val| val.floor()).into_series();
            return Ok(s);
        }
        #[cfg(feature = "dtype-decimal")]
        if let Some(ca) = s.try_decimal() {
            let precision = ca.precision();
            let scale = ca.scale() as u32;
            if scale == 0 {
                return Ok(ca.clone().into_series());
            }

            let decimal_delta = scale;
            let multiplier = 10i128.pow(decimal_delta);

            let ca = ca.physical().apply_values(|v| {
                let rem = v % multiplier;
                let round_offset = if v < 0 { multiplier + rem } else { rem };
                let round_offset = if rem == 0 { 0 } else { round_offset };
                v - round_offset
            });

            return rounded_decimal(ca, precision, scale as usize, "floor");
        }

        polars_ensure!(
            s.dtype().is_primitive_numeric(),
            opq = floor,
            got = s.dtype(),
            expected = "numeric"
        );
        Ok(s.clone())
    }

    /// Ceil underlying floating point array to the highest integers smaller or equal to the float value.
    fn ceil(&self) -> PolarsResult<Series> {
        let s = self.as_series();

        if let Ok(ca) = s.f32() {
            let s = ca.apply_values(|val| val.ceil()).into_series();
            return Ok(s);
        }
        if let Ok(ca) = s.f64() {
            let s = ca.apply_values(|val| val.ceil()).into_series();
            return Ok(s);
        }
        #[cfg(feature = "dtype-decimal")]
        if let Some(ca) = s.try_decimal() {
            let precision = ca.precision();
            let scale = ca.scale() as u32;
            if scale == 0 {
                return Ok(ca.clone().into_series());
            }

            let decimal_delta = scale;
            let multiplier = 10i128.pow(decimal_delta);

            let ca = ca.physical().apply_values(|v| {
                let rem = v % multiplier;
                let round_offset = if v < 0 { -rem } else { multiplier - rem };
                let round_offset = if rem == 0 { 0 } else { round_offset };
                v + round_offset
            });

            return rounded_decimal(ca, precision, scale as usize, "ceil");
        }

        polars_ensure!(
            s.dtype().is_primitive_numeric(),
            opq = ceil,
            got = s.dtype(),
            expected = "numeric"
        );
        Ok(s.clone())
    }
}

impl RoundSeries for Series {}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_round_series() {
        let series = Series::new("a".into(), &[1.003, 2.23222, 3.4352]);
        let out = series.round(2, RoundMode::default()).unwrap();
        let ca = out.f64().unwrap();
        assert_eq!(ca.get(0), Some(1.0));
    }
}
