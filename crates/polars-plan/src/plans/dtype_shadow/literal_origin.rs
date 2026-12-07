#[cfg(feature = "abs")]
use crate::dsl::FunctionExpr;
use crate::dsl::{Expr, Operator};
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
