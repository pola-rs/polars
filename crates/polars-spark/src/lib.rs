//! Translate a subset of Spark Connect logical plans into Polars lazy queries.
//!
//! This experimental frontend uses Polars type coercion and arithmetic, not
//! Spark's session or ANSI settings. Only translate trusted plans: Parquet
//! sources can read files accessible to the caller.

mod expr;
mod functions;
mod relations;

use polars_error::{PolarsResult, polars_bail, polars_err};
use polars_lazy::prelude::LazyFrame;
use prost::Message;
use spark_connect_proto::Plan;
use spark_connect_proto::plan::OpType;

pub use self::relations::from_spark_relation;

fn required<T>(value: Option<T>, field: &str) -> PolarsResult<T> {
    value.ok_or_else(|| polars_err!(InvalidOperation: "missing Spark Connect field: {field}"))
}

/// Decode an uncompressed Spark Connect `Plan` and translate its root without executing it.
pub fn from_spark_plan(bytes: &[u8]) -> PolarsResult<LazyFrame> {
    let plan = Plan::decode(bytes)
        .map_err(|e| polars_err!(InvalidOperation: "cannot decode Spark Connect plan: {e}"))?;
    match required(plan.op_type, "plan.op_type")? {
        OpType::Root(root) => from_spark_relation(&root),
        OpType::Command(_) => polars_bail!(InvalidOperation: "Spark commands are not queries"),
        OpType::CompressedOperation(_) => {
            polars_bail!(InvalidOperation: "expected an uncompressed Spark Connect plan")
        },
    }
}
