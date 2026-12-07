use crate::dsl::{Expr, FunctionExpr};

pub(super) fn path(mut expr: &Expr) -> Option<String> {
    while let Expr::Alias(input, _) = expr {
        expr = input;
    }

    match expr {
        Expr::Agg(agg) => Some(format!("Expr.Agg.{}", <&str>::from(agg))),
        Expr::BinaryExpr { op, .. } => Some(format!("Expr.BinaryExpr.{}", <&str>::from(op))),
        Expr::Function { function, .. } => {
            use FunctionExpr as F;

            let leaf = match function {
                #[cfg(feature = "range")]
                F::Range(f) => <&str>::from(f),
                #[cfg(feature = "bitwise")]
                F::Bitwise(f) => super::bitwise::source_variant(f),
                #[cfg(feature = "trigonometry")]
                F::Trigonometry(f) => <&str>::from(f),
                #[cfg(feature = "trigonometry")]
                F::Atan2 => return Some(format!("Expr.Function.{}", <&str>::from(function))),
                F::Pow(f) => <&str>::from(f),
                #[cfg(feature = "business")]
                F::Business(f) => <&str>::from(f),
                #[cfg(feature = "dtype-categorical")]
                F::Categorical(f) => <&str>::from(f),
                #[cfg(feature = "rolling_window")]
                F::RollingExpr {
                    function: crate::dsl::RollingFunction::Map(_),
                    ..
                } => return None,
                #[cfg(feature = "rolling_window")]
                F::RollingExpr { function: f, .. } => <&str>::from(f),
                #[cfg(feature = "rolling_window_by")]
                F::RollingExprBy { function_by: f, .. } => <&str>::from(f),
                F::Boolean(inner) => <&str>::from(inner),
                #[cfg(feature = "strings")]
                F::StringExpr(inner) => <&str>::from(inner),
                #[cfg(feature = "temporal")]
                F::TemporalExpr(inner) => <&str>::from(inner),
                #[cfg(feature = "dtype-array")]
                F::ArrayExpr(inner) => <&str>::from(inner),
                F::BinaryExpr(inner) => <&str>::from(inner),
                // This variant wraps another operation selector.
                #[cfg(feature = "list_sets")]
                F::ListExpr(crate::dsl::ListFunction::SetOperation(_)) => return None,
                F::ListExpr(inner) => <&str>::from(inner),
                #[cfg(feature = "dtype-map")]
                F::MapExpr(inner) => <&str>::from(inner),
                #[cfg(feature = "dtype-struct")]
                F::StructExpr(
                    crate::dsl::StructFunction::SelectFields(_)
                    | crate::dsl::StructFunction::MapFieldNames(_),
                ) => return None,
                #[cfg(feature = "dtype-struct")]
                F::StructExpr(inner) => <&str>::from(inner),
                #[cfg(feature = "cov")]
                F::Correlation { method } => <&str>::from(method),
                F::Coalesce => return Some(format!("Expr.Function.{}", <&str>::from(function))),
                _ => return None,
            };
            Some(format!("Expr.Function.{}.{}", <&str>::from(function), leaf))
        },
        _ => None,
    }
}
