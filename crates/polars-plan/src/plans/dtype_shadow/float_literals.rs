use polars_core::prelude::DataType;

use crate::dsl::{Expr, Operator};
use crate::plans::{DynLiteralValue, LiteralValue};

pub(super) fn bind(
    op: Operator,
    left: &Expr,
    right: &Expr,
    left_dtype: Option<&DataType>,
    right_dtype: Option<&DataType>,
) -> Option<(usize, DataType)> {
    if !matches!(
        op,
        Operator::Plus | Operator::Minus | Operator::Multiply | Operator::TrueDivide
    ) {
        return None;
    }

    let left = unaliased(left);
    let right = unaliased(right);
    let (value, peer, peer_dtype, index) = match (literal(left), literal(right)) {
        (Some(value), None) => (value, right, right_dtype, 0),
        (None, Some(value)) => (value, left, left_dtype, 1),
        (None, None) | (Some(_), Some(_)) => return None,
    };
    if !value.is_finite() || !matches!(peer, Expr::Column(_)) {
        return None;
    }

    // Narrow only when the literal can adopt its column's precision unchanged.
    match peer_dtype {
        Some(DataType::Float32) if f64::from(value as f32) == value => {
            Some((index, DataType::Float32))
        },
        Some(DataType::Float64) => Some((index, DataType::Float64)),
        _ => None,
    }
}

pub(super) fn unaliased(mut expr: &Expr) -> &Expr {
    for _ in 0..8 {
        let Expr::Alias(input, _) = expr else {
            break;
        };
        expr = input;
    }
    expr
}

fn literal(expr: &Expr) -> Option<f64> {
    if let Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Float(value))) = expr {
        Some(*value)
    } else {
        None
    }
}
