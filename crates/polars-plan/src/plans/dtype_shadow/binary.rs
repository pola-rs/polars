use std::sync::Arc;

use polars_core::prelude::{DataType, Schema};
use polars_dtype_spec::{Diagnostic, Operand, Operation, malformed, resolve, unsupported};
use serde_json::json;

use super::name_binding::{MAX_METADATA, bound_metadata};
use super::{Binding, Node, call};
use crate::constants::{POLARS_ELEMENT, POLARS_STRUCTFIELDS, get_literal_name};
use crate::prelude::*;

pub(super) fn select_root(expr: &Expr, schema: &Schema) -> Option<Node> {
    let Expr::BinaryExpr { left, op, right } = expr else {
        return None;
    };
    let first = |expr: &Expr| {
        matches!(expr, Expr::Selector(Selector::ByIndex { indices, strict: true })
            if indices.as_ref() == [0])
    };
    let (index, peer) = if first(left) {
        (0, right.as_ref())
    } else if first(right) {
        (1, left.as_ref())
    } else {
        return None;
    };

    // Native expansion treats index zero as Element before dropping reserved fields.
    if schema.contains(POLARS_ELEMENT) || schema.contains(POLARS_STRUCTFIELDS) {
        return None;
    }
    let (name, dtype) = schema.get_at_index(0)?;
    let mut budget = MAX_METADATA.checked_sub(name.len())?;
    bound_metadata(dtype, 0, &mut budget)?;

    let peer_dtype = match peer {
        Expr::Column(name) => {
            budget = budget.checked_sub(name.len())?;
            Some(schema.get(name)?)
        },
        Expr::Literal(LiteralValue::Scalar(scalar)) => {
            budget = budget.checked_sub(get_literal_name().len())?;
            Some(scalar.dtype())
        },
        Expr::Literal(LiteralValue::Series(series)) => {
            budget = budget.checked_sub(series.name().len())?;
            Some(series.dtype())
        },
        Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(_) | DynLiteralValue::Float(_))) => {
            // Enough for the full decimal spelling of an i128 or f64.
            budget.checked_sub(get_literal_name().len() + 512)?;
            None
        },
        _ => return None,
    };
    if let Some(dtype) = peer_dtype {
        bound_metadata(dtype, 0, &mut budget)?;
    }

    let column = Arc::new(Expr::Column(name.clone()));
    let (left, right) = if index == 0 {
        (column, right.clone())
    } else {
        (left.clone(), column)
    };
    let bound = Expr::BinaryExpr {
        left,
        op: *op,
        right,
    };
    let mut node = call(&bound, Binding::Frame(schema), 0)?;
    node.description["inputs"][index]["selector"] =
        json!({"kind": "ByIndex", "indices": [0], "strict": true});
    Some(node)
}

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
