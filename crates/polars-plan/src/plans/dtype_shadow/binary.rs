use polars_core::prelude::DataType;
use polars_dtype_spec::{Diagnostic, Operand, Operation, malformed, resolve, unsupported};

use crate::prelude::*;

pub(super) fn infer(
    op: Operator,
    inputs: &[Operand],
    original: [&Expr; 2],
) -> Result<DataType, Diagnostic> {
    let [left, right] = inputs else {
        return Err(malformed("binary operator requires two operands"));
    };
    if let Some(result) = super::integer_literals::infer(op, inputs, original) {
        return result;
    }
    if let Some(result) = super::domain_comparison::infer(op, inputs) {
        return result;
    }
    if let Some(result) = super::temporal_comparison::infer(op, inputs) {
        return result;
    }
    if let (Operand::Typed(a), Operand::Typed(b)) = (left, right)
        && op.is_comparison()
        && ((a.is_decimal() && (b.is_integer() || b.is_decimal()))
            || (b.is_decimal() && a.is_integer()))
    {
        // An integer need not be representable as a Decimal to have an exact ordering.
        return Ok(DataType::Boolean);
    }
    if let (Operand::Typed(a), Operand::Typed(b)) = (left, right)
        && let Some(result) = super::numeric_pairs::primitive_pair(op, a, b)
    {
        return result;
    }
    let same = match (left, right) {
        (Operand::Typed(a), Operand::Typed(b)) if a == b => Some(a),
        _ => None,
    };
    let number = same.filter(|dt| dt.is_primitive_numeric());
    let comparison = same.is_some_and(|dt| {
        dt.is_primitive_numeric() || matches!(dt, DataType::Boolean | DataType::String)
    });
    let gap = || unsupported("binary operand combination outside covered domain");
    use Operator::*;
    match op {
        Eq if !comparison => resolve(Operation::Equal, inputs),
        Eq | EqValidity | NotEq | NotEqValidity | Lt | LtEq | Gt | GtEq => {
            comparison.then_some(DataType::Boolean).ok_or_else(gap)
        },
        Plus if number.is_none() => resolve(Operation::Add, inputs),
        Minus if number.is_none() => resolve(Operation::Subtract, inputs),
        Plus | Minus | Multiply | FloorDivide | Modulus => number.cloned().ok_or_else(gap),
        TrueDivide => match number {
            Some(dt) if dt.is_integer() => Ok(DataType::Float64),
            Some(dt) => Ok(dt.clone()),
            None => resolve(Operation::TrueDivide, inputs),
        },
        And | Or | Xor => same
            .filter(|dt| dt.is_integer() || dt.is_bool())
            .cloned()
            .ok_or_else(gap),
        LogicalAnd | LogicalOr => same.filter(|dt| dt.is_bool()).cloned().ok_or_else(gap),
        RustDivide | TruncDivide => Err(unsupported("no independent division rule yet")),
    }
}
