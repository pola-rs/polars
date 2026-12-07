use crate::dsl::{Expr, FunctionExpr, Operator};
use crate::plans::{DynLiteralValue, LiteralValue};

pub(super) fn is_unmaterialized_literal_result(expr: &Expr) -> bool {
    match expr {
        Expr::BinaryExpr {
            left,
            op: Operator::FloorDivide | Operator::Modulus,
            right,
        } => [left, right].into_iter().all(|arg| {
            matches!(
                super::float_literals::unaliased(arg),
                Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(_)))
            )
        }),
        Expr::Sort { expr, .. }
        | Expr::SortBy { expr, .. }
        | Expr::Gather { expr, .. }
        | Expr::Filter { input: expr, .. }
        | Expr::Slice { input: expr, .. }
        | Expr::Explode { input: expr, .. } => is_original_integer(expr),
        Expr::Function {
            function: FunctionExpr::Reverse,
            input,
        } => matches!(input.as_slice(), [receiver] if is_original_integer(receiver)),
        #[cfg(feature = "abs")]
        Expr::Function {
            function: FunctionExpr::Abs,
            input,
        } => matches!(
            input.as_slice(),
            [Expr::Literal(LiteralValue::Dyn(
                DynLiteralValue::Int(_) | DynLiteralValue::Float(_)
            ))]
        ),
        _ => false,
    }
}

fn is_original_integer(mut expr: &Expr) -> bool {
    for _ in 0..super::MAX_CHILD_DEPTH {
        let Some(inner) = super::naming::inner(expr) else {
            break;
        };
        expr = inner;
    }
    matches!(
        expr,
        Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(_)))
    )
}
