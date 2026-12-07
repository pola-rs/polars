use polars_core::prelude::{DataType, IDX_DTYPE};
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported};
use polars_utils::total_ord::TotalEq;

use super::integer_literals::int_bounds;
use crate::dsl::Expr;
use crate::plans::{DynLiteralValue, LiteralValue};

pub(super) fn bind_float_literal(needle: &Expr, receiver: Option<&DataType>) -> Option<DataType> {
    let Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Float(value))) =
        super::float_literals::unaliased(needle)
    else {
        return None;
    };
    // Narrow only when lookup equality is unchanged, including for NaN.
    match receiver? {
        DataType::Float32 if value.tot_eq(&f64::from(*value as f32)) => Some(DataType::Float32),
        DataType::Float64 => Some(DataType::Float64),
        _ => None,
    }
}

pub(super) fn infer(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    let [haystack, needle] = inputs else {
        return Err(malformed("expected a haystack and a needle"));
    };
    let Operand::Typed(dt) = haystack else {
        return Err(unsupported("index_of needs a typed receiver").operand(0));
    };
    if !covered_receiver(dt) {
        return Err(
            unsupported("index_of receiver dtype is outside the covered domain").operand(0),
        );
    }

    match needle {
        Operand::IntLiteral(v) => {
            if !dt.is_numeric() {
                return Err(
                    unsupported("integer needle for nonnumeric index_of receiver").operand(1),
                );
            }
            if !literal_fits(dt, *v) {
                return Err(
                    invalid("integer needle cannot cast losslessly to receiver dtype").operand(1),
                );
            }
        },
        Operand::Typed(needle) => {
            if !needle.is_null() && needle != dt {
                check_typed_pair(dt, needle)?;
            }
        },
    }
    // Dtype admission does not prove that the argument is scalar or that any row matches it.
    Ok(IDX_DTYPE)
}

fn covered_receiver(dt: &DataType) -> bool {
    use DataType::*;

    dt.is_numeric()
        || dt.is_temporal()
        || dt.is_nested()
        || dt.is_categorical()
        || dt.is_enum()
        || matches!(dt, Boolean | Binary | BinaryOffset | String | Null)
}

fn literal_fits(target: &DataType, value: i128) -> bool {
    if let Some((lo, hi)) = int_bounds(target) {
        return value >= lo && (value < 0 || value as u128 <= hi);
    }
    integral_magnitude_limit(target).is_some_and(|limit| value.unsigned_abs() < limit)
}

fn integral_magnitude_limit(target: &DataType) -> Option<u128> {
    use DataType::*;

    Some(match target {
        // The literal cast contract uses the open range where adjacent integers are representable.
        Float16 => 1 << 11,
        Float32 => 1 << 24,
        Float64 => 1 << 53,
        Decimal(precision, scale) => 10u128.pow((precision - scale) as u32),
        _ => return None,
    })
}

fn check_typed_pair(target: &DataType, needle: &DataType) -> Result<(), Diagnostic> {
    use DataType::*;

    let gap = || unsupported("index_of comparison requires unmodeled coercion").operand(1);
    let fits = match (int_bounds(target), int_bounds(needle)) {
        (Some((to_lo, to_hi)), Some((lo, hi))) => to_lo <= lo && hi <= to_hi,
        (None, Some((lo, hi))) => {
            let limit = integral_magnitude_limit(target).ok_or_else(gap)?;
            if matches!(target, Decimal(..)) && matches!(needle, UInt128) {
                return Err(gap());
            }
            lo.unsigned_abs() < limit && hi < limit
        },
        (Some(_), None) if needle.is_float() || needle.is_decimal() || needle.is_string() => false,
        (None, None) => match (target, needle) {
            (Float64, Float32) => true,
            (Float32, Float64) => false,
            #[cfg(feature = "dtype-f16")]
            (Float32 | Float64, Float16) => true,
            #[cfg(feature = "dtype-f16")]
            (Float16, Float32 | Float64) => false,
            _ => return Err(gap()),
        },
        _ => return Err(gap()),
    };
    if fits {
        Ok(())
    } else {
        Err(invalid("needle dtype cannot cast losslessly to receiver dtype").operand(1))
    }
}
