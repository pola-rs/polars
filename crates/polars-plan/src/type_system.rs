//! Experimental rules for logical dtypes, independent of planner coercion.

use polars_core::prelude::*;
use polars_core::utils::{get_numeric_upcast_supertype_lossless, get_supertype};

use crate::dsl::Operator;
#[cfg(feature = "dtype-decimal")]
use crate::dsl::SqlBinaryOp;

pub mod consumer;
pub mod literals;
pub mod shadow;

#[derive(Clone, Copy, PartialEq)]
pub enum Personality {
    Native,
    Sql,
    SparkAnsi,
}

pub enum Resolution<T = DataType> {
    Typed(T),
    Invalid(PolarsError),
    Unsupported(&'static str),
}

pub fn resolve_arithmetic(
    language: Personality,
    op: Operator,
    left: &DataType,
    right: &DataType,
) -> Resolution {
    use DataType::*;
    use Operator::*;
    use Personality::*;

    if !matches!(
        op,
        Plus | Minus | Multiply | TrueDivide | Modulus | TruncDivide
    ) && !(op == FloorDivide && language == Native)
    {
        return Resolution::Unsupported("operator not covered by this language");
    }
    for dt in [left, right] {
        // is_integer also accepts weak literals, which have no declared width.
        if dt.is_unknown()
            || !(dt.is_integer() || dt.is_decimal() || matches!(dt, Float32 | Float64))
        {
            return Resolution::Unsupported("expected concrete numeric operands");
        }
        if language == SparkAnsi && (dt.is_unsigned_integer() || *dt == Int128) {
            return Resolution::Unsupported("no corresponding Spark integer type");
        }
        #[cfg(feature = "dtype-decimal")]
        if let Decimal(p, s) = dt
            && let Err(err) = polars_compute::decimal::dec128_verify_prec_scale(*p, *s)
        {
            return Resolution::Invalid(err);
        }
    }

    let approximate = left.is_float() || right.is_float();
    #[cfg(feature = "dtype-decimal")]
    if (left.is_decimal() || right.is_decimal()) && !approximate {
        if language == SparkAnsi {
            return Resolution::Typed(spark_decimal(op, left, right));
        }
        let scale = |dt: &DataType| match dt {
            Decimal(_, s) => *s,
            _ => 0,
        };
        let (a, b) = (scale(left), scale(right));
        let scale = match (language, op) {
            (Sql, Multiply) => match SqlBinaryOp::decimal_mul_scale(a, b) {
                Ok(scale) => scale,
                Err(err) => return Resolution::Invalid(err),
            },
            (Sql, TrueDivide) => SqlBinaryOp::decimal_div_scale(a),
            (Sql, TruncDivide) => 0,
            _ => a.max(b),
        };
        return Resolution::Typed(Decimal(polars_compute::decimal::DEC128_MAX_PREC, scale));
    }

    if op == TruncDivide && language != Native {
        if language == SparkAnsi && approximate {
            return Resolution::Invalid(polars_err!(InvalidOperation:
                "DATATYPE_MISMATCH: DIV requires integer or decimal operands"));
        }
        return Resolution::Typed(Int64);
    }
    if language == SparkAnsi && (approximate || op == TrueDivide) {
        return Resolution::Typed(
            if op != TrueDivide && left == &Float32 && right == &Float32 {
                Float32
            } else {
                Float64
            },
        );
    }
    if (op == TrueDivide && !approximate) || left.is_decimal() || right.is_decimal() {
        return Resolution::Typed(Float64);
    }

    let common = if left == right {
        Some(left.clone())
    } else if left.is_signed_integer() && right.is_signed_integer() {
        get_numeric_upcast_supertype_lossless(left, right)
    } else {
        get_supertype(left, right)
    };
    match common {
        Some(dtype) => Resolution::Typed(dtype),
        None => Resolution::Unsupported("no common primitive type"),
    }
}

/// Spark ANSI with `spark.sql.decimalOperations.allowPrecisionLoss=true`.
#[cfg(feature = "dtype-decimal")]
fn spark_decimal(op: Operator, left: &DataType, right: &DataType) -> DataType {
    use DataType::*;
    use Operator::*;
    use polars_compute::decimal::DEC128_MAX_PREC;

    let exact = |dt: &DataType| match dt {
        Decimal(p, s) => (*p, *s),
        Int8 => (3, 0),
        Int16 => (5, 0),
        Int32 => (10, 0),
        Int64 => (20, 0),
        _ => unreachable!(),
    };
    let (p, s) = exact(left);
    let (q, t) = exact(right);
    let (whole, scale) = match op {
        Plus | Minus => ((p - s).max(q - t) + 1, s.max(t)),
        Multiply => (p - s + q - t + 1, s + t),
        TrueDivide => (p - s + t, 6.max(s + q + 1)),
        Modulus => ((p - s).min(q - t), s.max(t)),
        TruncDivide => return Int64,
        _ => unreachable!(),
    };
    if whole + scale <= DEC128_MAX_PREC {
        Decimal(whole + scale, scale)
    } else {
        // Prefer integral digits, but keep at least six fractional digits if available.
        Decimal(
            DEC128_MAX_PREC,
            DEC128_MAX_PREC.saturating_sub(whole).max(scale.min(6)),
        )
    }
}
