use polars_error::PolarsResult;
use polars_lazy::prelude::{Expr, LazyFrame};
use polars_plan::utils::expr_output_name;
use spark_connect_proto::Project;

use super::from_spark_relation;
use crate::expr::{ExprContext, reads_column};
use crate::required;

pub(super) fn project(project: &Project) -> PolarsResult<LazyFrame> {
    let input = required(project.input.as_deref(), "project.input")?;
    let exprs = ExprContext::new(input).projection(&project.expressions)?;
    let lf = from_spark_relation(input)?;
    if exprs.iter().any(reads_column) {
        return Ok(lf.select(exprs));
    }
    // Polars selects one row for scalar expressions; Spark preserves the input height.
    let columns = exprs
        .iter()
        .map(|expr| expr_output_name(expr).map(Expr::Column))
        .collect::<PolarsResult<Vec<_>>>()?;
    Ok(lf.with_columns(exprs).select(columns))
}
