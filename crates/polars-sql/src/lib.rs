//! Polars SQL
//! This crate provides a SQL interface for Polars DataFrames
#![deny(missing_docs)]
mod action;
mod attach;
mod attached;
mod binder;
mod catalog;
#[cfg(feature = "iceberg-rest")]
mod catalogs_file;
mod context;
mod copy;
mod datetime_template;
mod dyn_visit;
pub mod function_registry;
mod functions;
mod group_context;
mod grouping_sets;
mod iceberg_alter;
mod join_keys;
#[cfg(feature = "json")]
mod json_text;
pub mod keywords;
mod lambda;
mod lateral;
mod literal_folding;
mod location;
mod macros;
mod params;
mod pivot;
mod positional_join;
mod resolver;
mod secrets;
mod show;
mod sql_expr;
mod sql_visitors;
mod subquery;
mod subquery_group_by;
mod subquery_outer_select;
mod subquery_pull_up;
mod table_function_args;
mod table_functions;
mod time_travel;
mod time_zones;
mod types;
mod window_frames;

pub use action::{CatalogAction, ContextChange, SqlAction, TableContents};
pub use catalog::{
    CallArg, CatalogAlter, CatalogNamespace, CatalogPartitionField, CatalogRead, CatalogRefKind,
    CatalogRefMode, CatalogRefSuffix, CatalogSortField, CatalogStatement, CatalogTable,
    MergeClausePlan, MergePlan, MergeSourcePlan, PartitionEntry, PartitionLiteral,
    PartitionOverwrite,
};
pub use context::{SQLContext, extract_table_identifiers};
pub use copy::CopyToStdout;
pub use params::QueryParams;
pub use resolver::register_sql_resolver;
pub use secrets::may_hold_secret;
pub use show::ShowPattern;
pub use sql_expr::{sql_expr, sql_expr_with_default_credential_provider};
pub use table_functions::enable_read_iceberg;
pub use time_travel::VersionSpec;

polars_utils::define_unique_column_name!("SQL");

/// The column `name`. Unlike the DSL `col`, a name such as `*` or `^a$` is read as the column
/// of that name, not as a selector: a SQL identifier only names a column.
pub(crate) fn col(name: impl Into<polars_utils::pl_str::PlSmallStr>) -> polars_plan::dsl::Expr {
    polars_plan::dsl::Expr::Column(name.into())
}

/// The field `name` of the struct `expr`, read by name like [`col`].
pub(crate) fn struct_field(
    expr: polars_plan::dsl::Expr,
    name: impl Into<polars_utils::pl_str::PlSmallStr>,
) -> polars_plan::dsl::Expr {
    use polars_plan::dsl::FunctionExpr;
    use polars_plan::dsl::function_expr::StructFunction;
    expr.map_unary(FunctionExpr::StructExpr(StructFunction::FieldByName(
        name.into(),
    )))
}
