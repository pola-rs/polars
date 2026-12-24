//! Bind only immediate arithmetic operands, before optimizer folding.

use polars_core::prelude::*;
use polars_core::utils::{get_supertype, materialize_dyn_int};

use super::{Personality, Resolution, resolve_arithmetic};
use crate::dsl::Operator;
use crate::plans::{DynLiteralValue, LiteralValue};

pub enum Operand {
    Typed(DataType),
    Int(i128),
    Float(f64),
    #[cfg(feature = "dtype-decimal")]
    SqlDecimal(DataType),
}

pub enum Binding {
    Weak(DynLiteralValue),
    Concrete {
        left: DataType,
        right: DataType,
        output: DataType,
    },
}

impl Operand {
    pub fn literal(language: Personality, value: &LiteralValue) -> Option<Self> {
        match (language, value) {
            (_, LiteralValue::Dyn(DynLiteralValue::Int(i))) => Some(Self::Int(*i)),
            (_, LiteralValue::Dyn(DynLiteralValue::Float(f))) => Some(Self::Float(*f)),
            #[cfg(feature = "dtype-decimal")]
            (Personality::Sql, LiteralValue::Scalar(s)) if s.dtype().is_decimal() => {
                // The exact mantissa stays on the original scalar until a conversion is selected.
                Some(Self::SqlDecimal(s.dtype().clone()))
            },
            (_, LiteralValue::Scalar(s)) => Some(Self::Typed(s.dtype().clone())),
            _ => None,
        }
    }

    fn declared(&self) -> Option<&DataType> {
        match self {
            Self::Typed(dt) => Some(dt),
            #[cfg(feature = "dtype-decimal")]
            Self::SqlDecimal(dt) => Some(dt),
            _ => None,
        }
    }

    fn bind_to(&self, peer: &Self) -> PolarsResult<DataType> {
        use DataType::*;
        let other = peer.declared();
        Ok(match self {
            Self::Typed(dt) => dt.clone(),
            #[cfg(feature = "dtype-decimal")]
            Self::SqlDecimal(decimal) => match other {
                Some(dt @ (Float32 | Float64)) => dt.clone(),
                _ => decimal.clone(),
            },
            Self::Int(i) => match other {
                Some(dt @ (Float32 | Float64)) => dt.clone(),
                Some(dt) if dt.is_integer() => {
                    let Some(dtype) = get_supertype(dt, &Unknown(UnknownKind::Int(*i))) else {
                        polars_bail!(InvalidOperation: "cannot bind weak integer {i} with {dt}")
                    };
                    dtype
                },
                #[cfg(feature = "dtype-decimal")]
                Some(Decimal(..)) => {
                    use polars_compute::decimal::{DEC128_MAX_PREC, dec128_fits};
                    polars_ensure!(dec128_fits(*i, DEC128_MAX_PREC), InvalidOperation:
                        "weak integer {i} exceeds decimal precision {DEC128_MAX_PREC}");
                    Decimal(DEC128_MAX_PREC, 0)
                },
                _ => materialize_dyn_int(*i).dtype(),
            },
            Self::Float(_) => match other {
                Some(Float32) => Float32,
                _ => Float64,
            },
        })
    }
}

/// Only these operations on two weak numbers produce another weak value.
fn weak_result(op: Operator, left: &Operand, right: &Operand) -> PolarsResult<DynLiteralValue> {
    use Operand::*;
    use Operator::*;
    let (l, r) = match (left, right) {
        (Int(l), Int(r)) => {
            let result = match op {
                Plus => l.checked_add(*r),
                Minus => l.checked_sub(*r),
                Multiply => l.checked_mul(*r),
                _ => unreachable!(),
            };
            let Some(i) = result else {
                polars_bail!(InvalidOperation: "weak integer result of {l} {op} {r} exceeds Int128")
            };
            return Ok(DynLiteralValue::Int(i));
        },
        (Float(l), Float(r)) => (*l, *r),
        (Int(l), Float(r)) => (*l as f64, *r),
        (Float(l), Int(r)) => (*l, *r as f64),
        _ => unreachable!(),
    };
    Ok(DynLiteralValue::Float(match op {
        Plus => l + r,
        Minus => l - r,
        Multiply => l * r,
        _ => unreachable!(),
    }))
}

pub fn bind_arithmetic(
    language: Personality,
    op: Operator,
    left: &Operand,
    right: &Operand,
) -> Resolution<Binding> {
    use Resolution::*;
    if language == Personality::SparkAnsi
        && (left.declared().is_none() || right.declared().is_none())
    {
        return Unsupported("expected concrete Spark operands");
    }
    if language == Personality::Native
        && matches!(op, Operator::Plus | Operator::Minus | Operator::Multiply)
        && left.declared().is_none()
        && right.declared().is_none()
    {
        return match weak_result(op, left, right) {
            Ok(value) => Typed(Binding::Weak(value)),
            Err(err) => Invalid(err),
        };
    }
    let (left, right) = match (left.bind_to(right), right.bind_to(left)) {
        (Ok(l), Ok(r)) => (l, r),
        (Err(err), _) | (_, Err(err)) => return Invalid(err),
    };
    match resolve_arithmetic(language, op, &left, &right) {
        Typed(output) => Typed(Binding::Concrete {
            left,
            right,
            output,
        }),
        Invalid(err) => Invalid(err),
        Unsupported(why) => Unsupported(why),
    }
}
