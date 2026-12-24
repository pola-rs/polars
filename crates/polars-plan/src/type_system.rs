//! Experimental rules for logical dtypes, independent of planner coercion.

use polars_core::prelude::*;
use polars_core::utils::{get_numeric_upcast_supertype_lossless, get_supertype};

use self::computation::{Arithmetic, Computation, Conversion};
#[cfg(feature = "dtype-decimal")]
use crate::dsl::DecimalArithOp;
use crate::dsl::{Operator, SqlBinaryOp, TruncArithOp};
use crate::plans::ArithmeticPolicy;

pub mod computation;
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
    match resolve_computation(language, op, left, right) {
        Resolution::Typed(plan) => Resolution::Typed(plan.dtype().clone()),
        Resolution::Invalid(err) => Resolution::Invalid(err),
        Resolution::Unsupported(why) => Resolution::Unsupported(why),
    }
}

pub fn resolve_computation(
    language: Personality,
    op: Operator,
    left: &DataType,
    right: &DataType,
) -> Resolution<Computation> {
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

    let inputs = [left, right];
    let approximate = left.is_float() || right.is_float();
    #[cfg(feature = "dtype-decimal")]
    if (left.is_decimal() || right.is_decimal()) && !approximate {
        return decimal_computation(language, op, inputs);
    }

    if language == SparkAnsi && op == TruncDivide && approximate {
        return Resolution::Invalid(polars_err!(InvalidOperation:
            "DATATYPE_MISMATCH: DIV requires integer or decimal operands"));
    }

    let computed = if language == SparkAnsi && op == TruncDivide {
        Int64
    } else if language == SparkAnsi && (approximate || op == TrueDivide) {
        if op != TrueDivide && left == &Float32 && right == &Float32 {
            Float32
        } else {
            Float64
        }
    } else if (op == TrueDivide && !approximate) || left.is_decimal() || right.is_decimal() {
        Float64
    } else {
        let common = if left == right {
            Some(left.clone())
        } else if left.is_signed_integer() && right.is_signed_integer() {
            get_numeric_upcast_supertype_lossless(left, right)
        } else {
            get_supertype(left, right)
        };
        let Some(common) = common else {
            return Resolution::Unsupported("no common primitive type");
        };
        common
    };
    if language == Sql && op == TruncDivide {
        let plan = Computation::aligned(
            inputs,
            Arithmetic::Trunc(TruncArithOp::IntDiv),
            SqlBinaryOp::int_div_input(computed),
        );
        return Resolution::Typed(plan.cast_output(&Int64));
    }
    let operation = match (language, op) {
        (SparkAnsi, _) => Arithmetic::WithPolicy(op, ArithmeticPolicy::Raise),
        (Sql, Modulus) => Arithmetic::Trunc(TruncArithOp::Rem),
        (_, Plus | Minus | Multiply) if computed.is_integer() => {
            Arithmetic::WithPolicy(op, ArithmeticPolicy::Wrap)
        },
        _ => Arithmetic::Binary(op),
    };
    Resolution::Typed(Computation::aligned(inputs, operation, computed))
}

#[cfg(feature = "dtype-decimal")]
fn decimal_computation(
    language: Personality,
    op: Operator,
    inputs: [&DataType; 2],
) -> Resolution<Computation> {
    use DataType::*;
    use Operator::*;
    use Personality::*;
    use polars_compute::decimal::DEC128_MAX_PREC;

    // A common decimal would erase the original scales; Spark also needs each integer's width.
    let [left, right] = inputs.map(|dt| match dt {
        Decimal(p, s) => (*p, *s),
        _ if language != SparkAnsi => (DEC128_MAX_PREC, 0),
        Int8 => (3, 0),
        Int16 => (5, 0),
        Int32 => (10, 0),
        Int64 => (20, 0),
        _ => unreachable!(),
    });
    let (a, b) = (left.1, right.1);
    let computed = if language == SparkAnsi {
        spark_decimal(op, left, right)
    } else {
        let scale = match (language, op) {
            (Sql, Multiply) => match SqlBinaryOp::decimal_mul_scale(a, b) {
                Ok(scale) => scale,
                Err(err) => return Resolution::Invalid(err),
            },
            (Sql, TrueDivide) => SqlBinaryOp::decimal_div_scale(a),
            (Sql, TruncDivide) => 0,
            _ => a.max(b),
        };
        Decimal(DEC128_MAX_PREC, scale)
    };
    let operation = match (language, op) {
        (SparkAnsi, _) => Arithmetic::WithPolicy(op, ArithmeticPolicy::Raise),
        (Sql, Modulus) => Arithmetic::Trunc(TruncArithOp::Rem),
        (Sql, TruncDivide) => Arithmetic::Trunc(TruncArithOp::IntDiv),
        (_, Multiply | TrueDivide) => Arithmetic::Decimal {
            op: if op == Multiply {
                DecimalArithOp::Mul
            } else {
                DecimalArithOp::Div
            },
            guard_errors: language == Sql,
        },
        _ => Arithmetic::Binary(op),
    };
    Resolution::Typed(Computation {
        inputs: [
            Conversion::numeric(inputs[0], &Decimal(left.0, a)),
            Conversion::numeric(inputs[1], &Decimal(right.0, b)),
        ],
        operation,
        computed,
        output: Conversion::Identity,
    })
}

/// Spark ANSI with `spark.sql.decimalOperations.allowPrecisionLoss=true`.
#[cfg(feature = "dtype-decimal")]
fn spark_decimal(op: Operator, (p, s): (usize, usize), (q, t): (usize, usize)) -> DataType {
    use DataType::*;
    use Operator::*;
    use polars_compute::decimal::DEC128_MAX_PREC;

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
