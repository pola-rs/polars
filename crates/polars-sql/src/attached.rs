//! Metadata tables and `SHOW` for catalogs attached with `ATTACH`.
use std::any::Any;
use std::sync::Arc;

use polars_catalog::{Catalog, TableBinding, TableIdent};
use polars_core::prelude::*;
use polars_lazy::frame::{LazyFrame, ScanArgsAnonymous};
use polars_lazy::prelude::{IntoLazy, col, lit};
use polars_plan::dsl::TableFormat;
use polars_plan::plans::{AnonymousScan, AnonymousScanArgs};

use crate::catalog::CatalogNamespace;
use crate::show::ShowPattern;

/// Not supported yet: these need the manifests.
const MANIFEST_TABLES: [&str; 10] = [
    "all_data_files",
    "all_delete_files",
    "all_files",
    "all_manifests",
    "data_files",
    "delete_files",
    "entries",
    "files",
    "manifests",
    "partitions",
];

/// `<table>$<kind>`, as in Python.
pub(crate) struct MetadataTableName<'a> {
    pub table: &'a str,
    pub kind: String,
    pub schema: Arc<Schema>,
}

/// `None` if `name` has no `$`. Does not check that the table exists.
pub(crate) fn parse_metadata_table<'a>(
    catalog: &str,
    name: &'a str,
) -> PolarsResult<Option<MetadataTableName<'a>>> {
    let Some((table, kind)) = name.rsplit_once('$') else {
        return Ok(None);
    };
    let kind = kind.to_lowercase();
    let schema = match TableFormat::Iceberg.metadata_table_schema(&kind) {
        Some(schema) if !table.is_empty() => schema,
        _ if MANIFEST_TABLES.contains(&kind.as_str()) => polars_bail!(
            SQLInterface: "metadata table '{}' of catalog '{}' is not supported yet; attached catalogs have snapshots, history, refs and metadata_log_entries",
            kind, catalog
        ),
        _ => polars_bail!(
            SQLInterface: "catalog '{}' has no metadata table such as '{}'; attached catalogs have snapshots, history, refs and metadata_log_entries",
            catalog, name
        ),
    };
    Ok(Some(MetadataTableName {
        table,
        kind,
        schema: Arc::new(schema),
    }))
}

struct MetadataTableScan {
    binding: Arc<TableBinding>,
    /// With the name of the catalog.
    name: String,
    kind: String,
    schema: Arc<Schema>,
}

impl AnonymousScan for MetadataTableScan {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn schema(&self, _infer_schema_length: Option<usize>) -> PolarsResult<Arc<Schema>> {
        Ok(self.schema.clone())
    }

    fn allows_projection_pushdown(&self) -> bool {
        true
    }

    fn scan(&self, args: AnonymousScanArgs) -> PolarsResult<DataFrame> {
        let name_table =
            |e: PolarsError| e.wrap_msg(|msg| format!("catalog table '{}': {msg}", self.name));
        let table = self.binding.pin().map_err(name_table)?;
        let mut df = (TableFormat::Iceberg)
            .metadata_table(&table, &self.kind)
            .map_err(name_table)?;
        // The optimizer leaves the limit and the projection to the scan.
        if let Some(n_rows) = args.n_rows {
            df = df.head(Some(n_rows));
        }
        if let Some(columns) = args.with_columns {
            df = DataFrame::new(
                df.height(),
                (columns.iter())
                    .map(|name| df.column(name).cloned())
                    .collect::<PolarsResult<_>>()?,
            )?;
        }
        Ok(df)
    }
}

/// `name` starts with that of the catalog.
pub(crate) fn metadata_table_scan(
    binding: Arc<TableBinding>,
    name: String,
    MetadataTableName { kind, schema, .. }: MetadataTableName,
) -> PolarsResult<LazyFrame> {
    let scan = MetadataTableScan {
        binding,
        name,
        kind,
        schema: schema.clone(),
    };
    LazyFrame::anonymous_scan(
        Arc::new(scan),
        ScanArgsAnonymous {
            schema: Some(schema),
            name: "iceberg metadata table",
            ..Default::default()
        },
    )
}

/// `name` is `namespace` as written.
pub(crate) fn show_tables(
    catalog: &dyn Catalog,
    name: &str,
    namespace: &CatalogNamespace,
    pattern: Option<&ShowPattern>,
) -> PolarsResult<LazyFrame> {
    let parent = parts(&namespace.namespace);
    let Some(tables) = catalog
        .list_tables(&parent)
        .map_err(|e| listing_error(e, namespace))?
    else {
        return Err(missing_namespace(name, namespace));
    };
    let mut names = Vec::with_capacity(tables.len());
    for TableIdent {
        namespace: listed,
        name,
    } in tables
    {
        polars_ensure!(
            listed == parent,
            SQLInterface: "catalog '{}' listed table '{}', which is not directly in namespace '{}'",
            namespace.catalog, display(&listed, Some(&name)), namespace.namespace.join(".")
        );
        names.push(name);
    }
    names.sort();
    let df = df!("name" => names.iter().map(|n| n.as_str()).collect::<Vec<_>>())?;
    Ok(filter(df, "name", pattern))
}

pub(crate) fn show_schemas(
    parents: Vec<(&dyn Catalog, &CatalogNamespace)>,
    current: Option<&CatalogNamespace>,
    pattern: Option<&ShowPattern>,
) -> PolarsResult<LazyFrame> {
    let mut rows: Vec<(String, String, bool)> = Vec::new();
    for (catalog, parent) in parents {
        let parent_parts = parts(&parent.namespace);
        let Some(children) = catalog
            .list_namespaces(&parent_parts)
            .map_err(|e| listing_error(e, parent))?
        else {
            let name = display(&parent_parts, None);
            return Err(missing_namespace(
                &format!("{}.{name}", parent.catalog),
                parent,
            ));
        };
        for child in children {
            let Some((last, _)) = child.split_last().filter(|(_, b)| *b == parent_parts) else {
                let where_ = match parent.namespace.is_empty() {
                    true => "its root".to_string(),
                    false => format!("namespace '{}'", parent.namespace.join(".")),
                };
                polars_bail!(
                    SQLInterface: "catalog '{}' listed schema '{}', which is not directly in {}",
                    parent.catalog, display(&child, None), where_
                );
            };
            let mut full: Vec<String> = parent.namespace.clone();
            full.push(last.to_string());
            let is_current =
                current.is_some_and(|c| c.catalog == parent.catalog && c.namespace == full);
            rows.push((parent.catalog.clone(), last.to_string(), is_current));
        }
    }
    rows.sort();
    let df = df!(
        "database_name" => rows.iter().map(|r| r.0.as_str()).collect::<Vec<_>>(),
        "schema_name" => rows.iter().map(|r| r.1.as_str()).collect::<Vec<_>>(),
        "current" => rows.iter().map(|r| r.2).collect::<Vec<_>>(),
    )?;
    Ok(filter(df, "schema_name", pattern))
}

fn parts(namespace: &[String]) -> Vec<PlSmallStr> {
    namespace.iter().map(|p| PlSmallStr::from_str(p)).collect()
}

fn display(namespace: &[PlSmallStr], name: Option<&PlSmallStr>) -> String {
    let parts: Vec<&str> = namespace.iter().chain(name).map(|p| p.as_str()).collect();
    parts.join(".")
}

fn filter(df: DataFrame, column: &str, pattern: Option<&ShowPattern>) -> LazyFrame {
    match pattern {
        None => df.lazy(),
        Some(pattern) => (df.lazy()).filter(col(column).str().contains(lit(pattern.regex()), true)),
    }
}

fn missing_namespace(name: &str, namespace: &CatalogNamespace) -> PolarsError {
    polars_err!(
        SQLInterface: "schema '{}' does not exist: catalog '{}' has no namespace '{}'; catalog identifiers are case-sensitive",
        name, namespace.catalog, namespace.namespace.join(".")
    )
}

fn listing_error(e: PolarsError, namespace: &CatalogNamespace) -> PolarsError {
    e.wrap_msg(|msg| format!("catalog '{}': {msg}", namespace.catalog))
}
