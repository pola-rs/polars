use polars_core::prelude::DataType;
use polars_error::{PolarsResult, polars_bail, polars_ensure};
use polars_lazy::prelude::{Expr, NULL, len, lit, when};
use polars_utils::format_pl_smallstr;
use spark_connect_proto::Expression;
use spark_connect_proto::expression::ExprType;
use spark_connect_proto::expression::literal::LiteralType;

use super::builtin_name;
use crate::expr::{ExprContext, reads_column, unalias};

impl ExprContext {
    pub(crate) fn aggregate(&self, expr: &Expression) -> PolarsResult<Expr> {
        let (expr, alias) = unalias(expr)?;
        let Some(ExprType::UnresolvedFunction(func)) = &expr.expr_type else {
            polars_bail!(InvalidOperation: "expected a Spark aggregate function")
        };
        let name = builtin_name(func)?;
        let [arg] = func.arguments.as_slice() else {
            polars_bail!(InvalidOperation: "expected one argument for Spark aggregate `{name}`")
        };
        if name == "count" {
            let count_rows = match &arg.expr_type {
                Some(ExprType::UnresolvedStar(star)) => {
                    star.unparsed_target.is_none() && star.plan_id.is_none()
                },
                Some(ExprType::Literal(lit)) => {
                    matches!(lit.literal_type, Some(LiteralType::Integer(1)))
                },
                _ => false,
            };
            if count_rows {
                return Ok(len()
                    .strict_cast(DataType::Int64)
                    .alias(alias.unwrap_or("count(1)")));
            }
        }
        let arg = self.scalar(arg)?;
        polars_ensure!(reads_column(&arg), InvalidOperation: "Spark aggregate `{name}` requires a column argument");
        let output = match (alias, &arg) {
            (Some(alias), _) => alias.into(),
            (None, Expr::Column(column)) => format_pl_smallstr!("{name}({column})"),
            _ => {
                polars_bail!(InvalidOperation: "computed Spark aggregates require an explicit alias")
            },
        };
        let agg = match name {
            "count" => arg.count().strict_cast(DataType::Int64),
            // Spark returns NULL, rather than zero, for empty and all-null inputs.
            "sum" => when(arg.clone().count().gt(lit(0)))
                .then(arg.sum())
                .otherwise(lit(NULL)),
            "avg" | "mean" => arg.mean(),
            "min" => arg.min(),
            "max" => arg.max(),
            _ => polars_bail!(InvalidOperation: "unsupported Spark aggregate `{name}`"),
        };
        Ok(agg.alias(output))
    }
}
