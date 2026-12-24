//! Execution of already bound numeric inputs. No frontend or promotion rules here.

use polars_core::prelude::arity::broadcast_try_binary_elementwise;
use polars_core::prelude::*;
use polars_plan::dsl::Operator;

use crate::expressions::apply_operator;

pub(super) fn evaluate(
    inputs: &mut [Column],
    op: Operator,
    output: &DataType,
) -> PolarsResult<Column> {
    let [left, right] = inputs else {
        polars_bail!(InvalidOperation: "expected two arithmetic inputs")
    };
    if output.is_float() && matches!(op, Operator::Plus | Operator::Minus | Operator::Multiply) {
        return apply_operator(left, right, op);
    }
    left.try_apply_broadcasting_binary_elementwise(right, |l, r| {
        #[cfg(feature = "dtype-decimal")]
        if l.dtype().is_decimal() || r.dtype().is_decimal() {
            return decimal::evaluate(l, r, op, output);
        }
        polars_ensure!(l.dtype() == output && r.dtype() == output, SchemaMismatch:
            "expected two {output} inputs, got {} and {}", l.dtype(), r.dtype());
        match output {
            DataType::Float32 => Ok(float(l.f32()?, r.f32()?, op)?.into_series()),
            DataType::Float64 => Ok(float(l.f64()?, r.f64()?, op)?.into_series()),
            dt if dt.is_signed_integer() => {
                polars_core::with_match_physical_integer_polars_type!(dt, |$T| {
                    let a: &ChunkedArray<$T> = l.as_ref().as_ref().as_ref();
                    let b: &ChunkedArray<$T> = r.as_ref().as_ref().as_ref();
                    Ok(integer(a, b, op)?.into_series())
                })
            },
            _ => polars_bail!(InvalidOperation: "unsupported checked arithmetic on {output}"),
        }
    })
}

fn zero_divisor(op: Operator) -> PolarsError {
    match op {
        Operator::Modulus => polars_err!(ComputeError: "REMAINDER_BY_ZERO"),
        _ => polars_err!(ComputeError: "DIVIDE_BY_ZERO"),
    }
}

fn integer<T>(
    left: &ChunkedArray<T>,
    right: &ChunkedArray<T>,
    op: Operator,
) -> PolarsResult<ChunkedArray<T>>
where
    T: PolarsIntegerType,
    T::Native: num_traits::PrimInt + num_traits::CheckedRem,
{
    use num_traits::{CheckedAdd, CheckedDiv, CheckedMul, CheckedRem, CheckedSub, Zero};

    broadcast_try_binary_elementwise(left, right, |a, b| {
        let (Some(a), Some(b)) = (a, b) else {
            return Ok(None);
        };
        let result = match op {
            Operator::Plus => a.checked_add(&b),
            Operator::Minus => a.checked_sub(&b),
            Operator::Multiply => a.checked_mul(&b),
            Operator::TruncDivide | Operator::Modulus if b.is_zero() => {
                return Err(zero_divisor(op));
            },
            Operator::TruncDivide => a.checked_div(&b),
            // MIN % -1 is zero even though the quotient would overflow.
            Operator::Modulus => Some(a.checked_rem(&b).unwrap_or_else(T::Native::zero)),
            _ => polars_bail!(InvalidOperation: "unsupported checked integer operator {op}"),
        };
        result.map(Some).ok_or_else(|| {
            if size_of::<T::Native>() < 4 {
                polars_err!(ComputeError: "BINARY_ARITHMETIC_OVERFLOW: {op}")
            } else {
                polars_err!(ComputeError: "ARITHMETIC_OVERFLOW: {op}")
            }
        })
    })
}

fn float<T>(
    left: &ChunkedArray<T>,
    right: &ChunkedArray<T>,
    op: Operator,
) -> PolarsResult<ChunkedArray<T>>
where
    T: PolarsFloatType,
    T::Native: num_traits::Float,
{
    use num_traits::Zero;

    broadcast_try_binary_elementwise(left, right, |a, b| {
        let (Some(a), Some(b)) = (a, b) else {
            return Ok(None);
        };
        if b.is_zero() {
            return Err(zero_divisor(op));
        }
        Ok(Some(match op {
            Operator::TrueDivide => a / b,
            Operator::Modulus => a % b,
            _ => polars_bail!(InvalidOperation: "unsupported checked float operator {op}"),
        }))
    })
}

#[cfg(feature = "dtype-decimal")]
mod decimal {
    use num_bigint::BigInt;
    use num_traits::{Signed, ToPrimitive};
    use polars_compute::arithmetic::DivRounding;
    use polars_compute::decimal::{
        dec128_add_scaled, dec128_fits, dec128_int_div_scaled, dec128_mul_scaled,
        dec128_rem_scaled, dec128_sub_scaled, dec128_verify_prec_scale,
    };
    use polars_core::series::arithmetic::coerce_lhs_rhs_numeric_op;

    use super::*;

    pub(super) fn evaluate(
        left: &Series,
        right: &Series,
        op: Operator,
        output: &DataType,
    ) -> PolarsResult<Series> {
        let (l, r) = coerce_lhs_rhs_numeric_op(left, right)?;
        let (l, r) = (l.decimal()?, r.decimal()?);
        let (sl, sr) = (l.scale(), r.scale());
        let overflow =
            || polars_err!(ComputeError: "NUMERIC_VALUE_OUT_OF_RANGE.WITH_SUGGESTION: {output}");
        if op == Operator::TruncDivide {
            let values: Int64Chunked =
                broadcast_try_binary_elementwise(l.physical(), r.physical(), |a, b| {
                    let (Some(a), Some(b)) = (a, b) else {
                        return Ok(None);
                    };
                    if b == 0 {
                        return Err(zero_divisor(op));
                    }
                    // Decimal DIV narrows the integral quotient like Java BigDecimal.longValue().
                    let q = dec128_int_div_scaled(a, sl, b, sr, 0, DivRounding::Trunc)
                        .ok_or_else(overflow)?;
                    Ok(Some(q as i64))
                })?;
            return Ok(values.into_series());
        }
        let DataType::Decimal(precision, scale) = *output else {
            polars_bail!(InvalidOperation: "unsupported decimal output {output}")
        };
        dec128_verify_prec_scale(precision, scale)?;
        let values: Int128Chunked =
            broadcast_try_binary_elementwise(l.physical(), r.physical(), |a, b| {
                let (Some(a), Some(b)) = (a, b) else {
                    return Ok(None);
                };
                if b == 0 && matches!(op, Operator::TrueDivide | Operator::Modulus) {
                    return Err(zero_divisor(op));
                }
                let value = match op {
                    Operator::Plus if scale >= sl.max(sr) => dec128_add_scaled(a, sl, b, sr, scale),
                    Operator::Minus if scale >= sl.max(sr) => {
                        dec128_sub_scaled(a, sl, b, sr, scale)
                    },
                    Operator::Multiply if scale == sl + sr => {
                        dec128_mul_scaled(a, sl, b, sr, scale)
                    },
                    Operator::Modulus => dec128_rem_scaled(a, sl, b, sr, scale, DivRounding::Trunc),
                    _ => rounded(op, a, sl, b, sr, scale),
                };
                value
                    .filter(|&x| dec128_fits(x, precision))
                    .map(Some)
                    .ok_or_else(overflow)
            })?;
        Ok(values
            .into_decimal_unchecked(precision, scale)
            .into_series())
    }

    // The existing scaled kernels round ties to even. Use an exact ratio when rounding
    // is required, including division where a scaled numerator can exceed 256 bits.
    fn rounded(op: Operator, a: i128, sl: usize, b: i128, sr: usize, scale: usize) -> Option<i128> {
        let pow = |n: usize| BigInt::from(10).pow(n as u32);
        let (a, b) = (BigInt::from(a), BigInt::from(b));
        let (n, d) = match op {
            Operator::Plus | Operator::Minus => {
                let s = sl.max(sr);
                let a = a * pow(s - sl);
                let b = b * pow(s - sr);
                (
                    if op == Operator::Plus { a + b } else { a - b },
                    pow(s - scale),
                )
            },
            Operator::Multiply => (a * b, pow(sl + sr - scale)),
            Operator::TrueDivide if scale + sr >= sl => (a * pow(scale + sr - sl), b),
            Operator::TrueDivide => (a, b * pow(sl - scale - sr)),
            _ => return None,
        };
        let magnitude = (n.abs() + d.abs() / 2u8) / d.abs();
        let value = magnitude.to_i128()?;
        Some(if n.sign() == d.sign() { value } else { -value })
    }
}
