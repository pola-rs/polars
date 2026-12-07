use crate::dsl::Expr;
#[cfg(feature = "abs")]
use crate::dsl::FunctionExpr;
#[cfg(feature = "abs")]
use crate::plans::{DynLiteralValue, LiteralValue};

pub(super) fn is_unmaterialized_literal_result(expr: &Expr) -> bool {
    match expr {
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
