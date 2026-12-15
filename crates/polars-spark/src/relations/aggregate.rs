use polars_error::{PolarsResult, polars_ensure};
use polars_lazy::prelude::LazyFrame;
use spark_connect_proto::Aggregate;
use spark_connect_proto::aggregate::GroupType;

use super::from_spark_relation;
use crate::expr::ExprContext;
use crate::required;

pub(super) fn aggregate(agg: &Aggregate) -> PolarsResult<LazyFrame> {
    polars_ensure!(
        agg.group_type() == GroupType::Groupby && agg.pivot.is_none() && agg.grouping_sets.is_empty(),
        InvalidOperation: "only ordinary Spark groupBy aggregates are supported"
    );
    let input = required(agg.input.as_deref(), "aggregate.input")?;
    let ctx = ExprContext::new(input);
    let aggs = agg
        .aggregate_expressions
        .iter()
        .map(|e| ctx.aggregate(e))
        .collect::<PolarsResult<Vec<_>>>()?;
    polars_ensure!(!aggs.is_empty(), InvalidOperation: "expected at least one Spark aggregate");
    let lf = from_spark_relation(input)?;
    if agg.grouping_expressions.is_empty() {
        Ok(lf.select(aggs))
    } else {
        Ok(lf
            .group_by(ctx.projection(&agg.grouping_expressions)?)
            .agg(aggs))
    }
}
