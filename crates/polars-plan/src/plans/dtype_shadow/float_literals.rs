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

    let (index, value) = literal_with_bound_peer(left, right)?;
    if !value.is_finite() {
        return None;
    }

    // Narrow only when the literal can adopt its peer's precision unchanged.
    match [right_dtype, left_dtype][index] {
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

pub(super) fn literal_with_bound_peer(left: &Expr, right: &Expr) -> Option<(usize, f64)> {
    use DynLiteralValue::Float;
    use Expr::Literal;
    use LiteralValue::Dyn;

    let (index, value, peer) = match (unaliased(left), unaliased(right)) {
        (Literal(Dyn(Float(v))), peer) => (0, *v, peer),
        (peer, Literal(Dyn(Float(v)))) => (1, *v, peer),
        _ => return None,
    };
    match peer {
        Expr::Column(_) | Expr::Element => Some((index, value)),
        #[cfg(feature = "dtype-struct")]
        Expr::Field(names) if names.len() == 1 => Some((index, value)),
        _ => None,
    }
}
