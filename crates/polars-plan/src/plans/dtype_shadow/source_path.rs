use crate::dsl::{Expr, FunctionExpr};

pub(super) fn path(mut expr: &Expr) -> Option<String> {
    while let Expr::Alias(input, _) = expr {
        expr = input;
    }

    match expr {
        Expr::DataTypeFunction(f) => {
            use crate::dsl::DataTypeFunction::*;
            let path = format!("Expr.DataTypeFunction.{}", <&str>::from(f));
            Some(match f {
                Array(_, inner) => format!("{path}.{}", <&str>::from(inner)),
                Struct(_, inner) => format!("{path}.{}", <&str>::from(inner)),
                _ => path,
            })
        },
        Expr::Over { .. } => Some("Expr.Over".into()),
        #[cfg(feature = "dynamic_group_by")]
        Expr::Rolling { .. } => Some("Expr.Rolling".into()),
        Expr::Eval { variant, .. } => Some(format!("Expr.Eval.{}", <&str>::from(variant))),
        #[cfg(feature = "dtype-struct")]
        Expr::StructEval { variant, .. } => {
            Some(format!("Expr.StructEval.{}", <&str>::from(variant)))
        },
        Expr::Cast { .. }
        | Expr::Ternary { .. }
        | Expr::Sort { .. }
        | Expr::SortBy { .. }
        | Expr::Gather { .. }
        | Expr::Filter { .. }
        | Expr::Slice { .. }
        | Expr::Explode { .. }
        | Expr::Len => Some(format!("Expr.{}", <&str>::from(expr))),
        Expr::Agg(agg) => Some(format!("Expr.Agg.{}", <&str>::from(agg))),
        Expr::BinaryExpr { op, .. } => Some(format!("Expr.BinaryExpr.{}", <&str>::from(op))),
        Expr::Function { function, .. } => {
            use FunctionExpr as F;

            let leaf = match function {
                #[cfg(feature = "cutqcut")]
                F::Bin(options) => {
                    use crate::dsl::{BinMethod, DslIntervalSpec};
                    match &options.method {
                        BinMethod::Intervals {
                            spec: DslIntervalSpec::Breaks(_),
                            ..
                        } => "Intervals.Breaks",
                        BinMethod::Intervals {
                            spec: DslIntervalSpec::Count(_),
                            ..
                        } => "Intervals.Count",
                        BinMethod::Quantiles { .. } => "Quantiles",
                        BinMethod::Ranks { .. } => "Ranks",
                    }
                },
                F::FillNullWithStrategy(strategy) => {
                    use polars_core::prelude::FillNullStrategy::*;
                    match strategy {
                        Forward(_) => "Forward",
                        Backward(_) => "Backward",
                        Mean => "Mean",
                        Max => "Max",
                        Min => "Min",
                        One => "One",
                        Zero => "Zero",
                    }
                },
                #[cfg(feature = "dtype-decimal")]
                F::DecimalArith { op, .. } => <&str>::from(op),
                F::TruncArith(op) => <&str>::from(op),
                #[cfg(feature = "random")]
                F::Random { method, .. } => match method {
                    crate::dsl::RandomMethod::Shuffle => "Shuffle",
                    crate::dsl::RandomMethod::Sample { .. } => "Sample",
                },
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
                #[cfg(feature = "list_sets")]
                F::ListExpr(crate::dsl::ListFunction::SetOperation(op)) => {
                    use polars_defs::expr::SetOperation::*;
                    match op {
                        Intersection => "SetOperation.Intersection",
                        Union => "SetOperation.Union",
                        Difference => "SetOperation.Difference",
                        SymmetricDifference => "SetOperation.SymmetricDifference",
                    }
                },
                F::ListExpr(inner) => <&str>::from(inner),
                #[cfg(feature = "dtype-map")]
                F::MapExpr(inner) => <&str>::from(inner),
                #[cfg(feature = "dtype-struct")]
                F::StructExpr(crate::dsl::StructFunction::MapFieldNames(_)) => return None,
                #[cfg(feature = "dtype-struct")]
                F::StructExpr(inner) => <&str>::from(inner),
                #[cfg(feature = "cov")]
                F::Correlation { method } => <&str>::from(method),
                // Only reached for a captured root. All remaining observed standalone functions
                // are direct leaves; the inventory join rejects a wrapper or excluded path.
                F::Sql(_) => return None,
                _ => return Some(format!("Expr.Function.{}", <&str>::from(function))),
            };
            Some(format!("Expr.Function.{}.{}", <&str>::from(function), leaf))
        },
        _ => None,
    }
}
