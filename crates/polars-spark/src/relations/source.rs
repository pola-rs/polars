use polars_core::prelude::{DataFrame, DataType};
use polars_error::{PolarsResult, polars_bail, polars_ensure};
use polars_lazy::prelude::{IntoLazy, LazyFrame, int_range};
use polars_plan::plans::typed_lit;
use polars_utils::pl_path::PlRefPath;
use spark_connect_proto::read::ReadType;
use spark_connect_proto::{Range, Read};

use crate::required;

pub(super) fn range(range: &Range) -> PolarsResult<LazyFrame> {
    polars_ensure!(range.step != 0, InvalidOperation: "Spark range step cannot be zero");
    polars_ensure!(
        range.num_partitions.is_none_or(|n| n > 0),
        InvalidOperation: "Spark range partition count must be positive"
    );
    let ids = int_range(
        typed_lit(range.start.unwrap_or_default()),
        typed_lit(range.end),
        range.step,
        DataType::Int64,
    );
    Ok(DataFrame::empty().lazy().select([ids.alias("id")]))
}

pub(super) fn scan(read: &Read) -> PolarsResult<LazyFrame> {
    let ReadType::DataSource(source) = required(read.read_type.as_ref(), "read.read_type")? else {
        polars_bail!(InvalidOperation: "Spark catalog reads are not supported")
    };
    polars_ensure!(
        !read.is_streaming && source.source_name.is_none(),
        InvalidOperation: "Spark streaming reads are not supported"
    );
    polars_ensure!(
        source.format.as_ref().is_some_and(|s| s.eq_ignore_ascii_case("parquet")),
        InvalidOperation: "expected an explicit Spark Parquet source"
    );
    polars_ensure!(
        source.options.is_empty() && source.schema.as_deref().is_none_or(str::is_empty) && source.predicates.is_empty(),
        InvalidOperation: "Spark Parquet options, explicit schemas and predicates are not supported"
    );
    polars_ensure!(
        !source.paths.is_empty() && source.paths.iter().all(|p| !p.is_empty()),
        InvalidOperation: "expected non-empty Spark Parquet paths"
    );
    let paths = source
        .paths
        .iter()
        .map(|p| PlRefPath::new(p.as_str()))
        .collect();
    LazyFrame::scan_parquet_files(paths, Default::default())
}
