mod aggregate;
mod projection;
mod source;

use polars_core::prelude::IdxSize;
use polars_error::{PolarsResult, polars_bail, polars_err};
use polars_lazy::prelude::LazyFrame;
use spark_connect_proto::Relation;
use spark_connect_proto::relation::RelType;

use crate::expr::ExprContext;
use crate::required;

/// Translate a decoded Spark Connect relation into a lazy query.
pub fn from_spark_relation(relation: &Relation) -> PolarsResult<LazyFrame> {
    match required(relation.rel_type.as_ref(), "relation.rel_type")? {
        RelType::Read(read) => source::scan(read),
        RelType::Range(range) => source::range(range),
        RelType::Project(project) => projection::project(project),
        RelType::Aggregate(agg) => aggregate::aggregate(agg),
        RelType::Filter(filter) => {
            let input = required(filter.input.as_deref(), "filter.input")?;
            let condition = required(filter.condition.as_ref(), "filter.condition")?;
            let predicate = ExprContext::new(input).scalar(condition)?;
            Ok(from_spark_relation(input)?.filter(predicate))
        },
        RelType::Limit(limit) => {
            let input = required(limit.input.as_deref(), "limit.input")?;
            let n = IdxSize::try_from(limit.limit).map_err(
                |_| polars_err!(InvalidOperation: "negative Spark limit: {}", limit.limit),
            )?;
            Ok(from_spark_relation(input)?.limit(n))
        },
        _ => polars_bail!(InvalidOperation: "unsupported Spark Connect relation"),
    }
}
