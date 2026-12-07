use polars_core::prelude::DataType;
use polars_core::utils::get_numeric_upcast_supertype_lossless;
use polars_dtype_spec::{Diagnostic, Operand, unsupported};
#[cfg(feature = "cov")]
use polars_dtype_spec::{invalid, malformed};
#[cfg(feature = "cov")]
use serde_json::{Value, json};

#[cfg(feature = "cov")]
use crate::dsl::CorrelationMethod;
use crate::dsl::Operator;

/// Resolve concrete primitive pairs without changing literal or logical dtype rules.
pub(super) fn primitive_pair(
    op: Operator,
    lhs: &DataType,
    rhs: &DataType,
) -> Option<Result<DataType, Diagnostic>> {
    use Operator::*;

    if lhs.is_unknown()
        || rhs.is_unknown()
        || !lhs.is_primitive_numeric()
        || !rhs.is_primitive_numeric()
    {
        return None;
    }
    if !op.is_comparison()
        && !matches!(
            op,
            Plus | Minus | Multiply | RustDivide | TrueDivide | FloorDivide | TruncDivide | Modulus
        )
    {
        return None;
    }
    if matches!(op, TruncDivide) && !cfg!(feature = "round_series") {
        return Some(Err(unsupported("truncating division needs round_series")));
    }
    if op.is_comparison() && lhs.is_integer() != rhs.is_integer() {
        return Some(Ok(DataType::Boolean));
    }

    // True division intentionally produces a floating result even when a wide
    // integer cannot be represented exactly as Float64.
    let approximate = matches!(op, TrueDivide);
    let result = primitive_domain(lhs, rhs, approximate)
        .ok_or_else(|| unsupported("no covered lossless domain for these numeric inputs"));
    Some(result.map(|dtype| {
        if op.is_comparison() {
            DataType::Boolean
        } else if approximate && dtype.is_integer() {
            DataType::Float64
        } else {
            dtype
        }
    }))
}

fn primitive_domain(a: &DataType, b: &DataType, approximate: bool) -> Option<DataType> {
    use DataType::*;

    if a == b {
        return Some(a.clone());
    }
    if a.is_integer() == b.is_integer() {
        return get_numeric_upcast_supertype_lossless(a, b)
            .filter(|dtype| cfg!(feature = "dtype-i128") || dtype != &Int128);
    }

    let (float, integer) = if a.is_float() { (a, b) } else { (b, a) };
    match (float, integer) {
        (Float16, Int8 | UInt8) => Some(Float16),
        (Float16 | Float32, Int8 | UInt8 | Int16 | UInt16) => Some(Float32),
        (_, Int8 | UInt8 | Int16 | UInt16 | Int32 | UInt32) => Some(Float64),
        _ if approximate => Some(Float64),
        _ => None,
    }
}

#[cfg(feature = "cov")]
pub(super) fn correlation(
    method: &CorrelationMethod,
    inputs: &[Operand],
) -> Result<DataType, Diagnostic> {
    let [a, b] = inputs else {
        return Err(malformed("correlation requires two operands"));
    };
    let (Operand::Typed(a), Operand::Typed(b)) = (a, b) else {
        return Err(unsupported(
            "correlation of original integer literals is not covered",
        ));
    };
    for (i, dtype) in [a, b].into_iter().enumerate() {
        if dtype.is_decimal() || dtype.is_bool() || dtype.is_null() {
            return Err(
                unsupported("correlation outside the primitive numeric contract").operand(i),
            );
        }
        if !dtype.is_primitive_numeric() {
            return Err(invalid("correlation requires two numeric operands").operand(i));
        }
    }
    let dtype = primitive_domain(a, b, true)
        .ok_or_else(|| unsupported("no covered common integer domain for correlation"))?;
    let output = if dtype.is_float() {
        dtype
    } else {
        DataType::Float64
    };
    match method {
        CorrelationMethod::Pearson | CorrelationMethod::Covariance(_) => Ok(output),
        #[cfg(all(feature = "rank", feature = "propagate_nans"))]
        CorrelationMethod::SpearmanRank(_) => Ok(output),
    }
}

#[cfg(feature = "cov")]
pub(super) fn correlation_parameters(method: &CorrelationMethod) -> Value {
    match method {
        CorrelationMethod::Pearson => json!({}),
        CorrelationMethod::Covariance(ddof) => json!({"ddof": ddof}),
        #[cfg(all(feature = "rank", feature = "propagate_nans"))]
        CorrelationMethod::SpearmanRank(propagate_nans) => {
            json!({"propagate_nans": propagate_nans})
        },
    }
}
