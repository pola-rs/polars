//! Scan of a table whose format is implemented outside of this crate. The table is opened when DSL
//! becomes IR, and the scan is planned by the optimizer.
use std::fmt;
use std::sync::{Arc, OnceLock};

use polars_catalog::{AttemptCell, PinnedTable, TableBinding};
use polars_core::error::{PolarsError, PolarsResult, polars_ensure, polars_err};
use polars_core::frame::DataFrame;
use polars_core::schema::Schema;
use polars_io::cloud::{CloudOptions, DefaultCredentialProvider};
use polars_utils::arena::{Arena, Node};
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;

use crate::dsl::DslPlan;
use crate::plans::AExpr;

#[derive(Clone, Copy, Debug, PartialEq, Eq, strum_macros::IntoStaticStr)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum TableFormat {
    Iceberg,
}

/// Which state of a table a scan reads, if not the current one.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum TableVersion {
    /// A snapshot by its ID.
    Snapshot(i64),
    /// A branch or tag by its name.
    Ref(String),
    /// The state current on the main branch at this time, in microseconds since the epoch.
    Timestamp(i64),
}

#[derive(Clone, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct TableOpenOptions {
    pub cloud_options: Option<CloudOptions>,
    /// For the files of a table without `cloud_options`. `None`: the store builder finds the
    /// credentials.
    #[cfg_attr(feature = "serde", serde(default))]
    pub default_credential_provider: Option<DefaultCredentialProvider>,
}

/// An opened table. It never changes.
pub trait TableScanProvider: Send + Sync {
    fn schema(&self) -> Arc<Schema>;

    /// Whether a scan may have tight statistics, to answer aggregates from.
    fn has_tight_statistics(&self) -> bool;

    /// Called for each scan of the table in a query, also if it reuses an earlier plan.
    fn on_scan(&self) -> PolarsResult<()> {
        Ok(())
    }

    /// Plans a scan. Blocking.
    fn plan(&self, request: &ScanRequest) -> PolarsResult<ScanResponse>;
}

/// What a query needs of a table. A provider may use it to read less; the engine still applies it.
pub struct ScanRequest<'a> {
    /// Only the first rows are needed, counted after deletes. No filter comes before them.
    pub limit: Option<usize>,
    /// All columns if `None`.
    pub projection: Option<&'a [PlSmallStr]>,
    /// The filter, or a part of it, as [`PruningFilterFn`] gives it. Never with a limit. A provider
    /// may weaken or drop it, never strengthen it, and plans only from the table and this text.
    pub filter: Option<&'a str>,
    /// The columns of the filter, to return statistics for.
    pub filter_columns: Option<&'a [PlSmallStr]>,
    /// Other columns to return statistics for.
    pub statistics_columns: Option<&'a [PlSmallStr]>,
}

pub struct ScanResponse {
    /// A [`DslPlan::Scan`] with at least the columns of the projection.
    pub scan: DslPlan,
}

/// Opens a table at the version if given, else at its current one. Blocking.
pub type OpenTableFn = fn(
    &PinnedTable,
    Option<&TableVersion>,
    &TableOpenOptions,
) -> PolarsResult<Arc<dyn TableScanProvider>>;

/// A filter over columns of the schema as unbound text in the format's standard meaning. It holds
/// for every row that the filter keeps, and may hold for more. Equal texts mean the same for a
/// table. `None` if no part can be translated. No IO.
pub type PruningFilterFn = fn(Node, &Arena<AExpr>, &Schema) -> Option<String>;

/// A metadata table, such as `snapshots`, of a table whose metadata is loaded; `None` if the format
/// does not have it. No IO.
pub type MetadataTableFn = fn(&PinnedTable, &str) -> PolarsResult<Option<DataFrame>>;

/// As [`MetadataTableFn`], for the columns.
pub type MetadataTableSchemaFn = fn(&str) -> Option<Schema>;

/// What a table format implements outside of this crate.
pub struct TableFormatFns {
    pub open: OpenTableFn,
    pub pruning_filter: PruningFilterFn,
    pub metadata_table: MetadataTableFn,
    pub metadata_table_schema: MetadataTableSchemaFn,
}

static ICEBERG: OnceLock<TableFormatFns> = OnceLock::new();

impl TableFormat {
    fn fns(self) -> &'static OnceLock<TableFormatFns> {
        match self {
            Self::Iceberg => &ICEBERG,
        }
    }

    /// Returns `false` if the functions were set already, which are kept.
    #[must_use]
    pub fn set_fns(self, fns: TableFormatFns) -> bool {
        self.fns().set(fns).is_ok()
    }

    pub fn can_open(self) -> bool {
        self.fns().get().is_some()
    }

    /// `None` if the format has no metadata table `name`, or this process cannot read the format.
    pub fn metadata_table_schema(self, name: &str) -> Option<Schema> {
        (self.fns().get()?.metadata_table_schema)(name)
    }

    /// The metadata of `table` must be loaded.
    pub fn metadata_table(self, table: &PinnedTable, name: &str) -> PolarsResult<DataFrame> {
        let format: &str = self.into();
        let fns = (self.fns().get()).ok_or_else(
            || polars_err!(ComputeError: "this process cannot read {format} metadata tables"),
        )?;
        (fns.metadata_table)(table, name)?.ok_or_else(
            || polars_err!(ComputeError: "{format} tables have no metadata table '{name}'"),
        )
    }

    pub(crate) fn pruning_filter(
        self,
        filter: Node,
        arena: &Arena<AExpr>,
        schema: &Schema,
    ) -> Option<String> {
        (self.fns().get()?.pruning_filter)(filter, arena, schema)
    }
}

/// A table in a plan. It is opened once, and again if the plan is deserialized.
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct TableDataset {
    format: TableFormat,
    #[cfg_attr(feature = "dsl-schema", schemars(with = "TableSourceSchema"))]
    source: TableSource,
    version: Option<TableVersion>,
    options: TableOpenOptions,
    /// The bytes of the metadata file of a path, shared with the other versions of the path.
    #[cfg_attr(any(feature = "serde", feature = "dsl-schema"), serde(skip))]
    metadata: Arc<OnceLock<bytes::Bytes>>,
    #[cfg_attr(any(feature = "serde", feature = "dsl-schema"), serde(skip))]
    opened: AttemptCell<Arc<dyn TableScanProvider>>,
}

/// Where a table comes from.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum TableSource {
    /// The table metadata file.
    Path(PlRefPath),
    /// A table of a catalog.
    #[cfg_attr(
        feature = "serde",
        serde(skip_deserializing, serialize_with = "refuse_catalog_scan")
    )]
    Catalog {
        binding: Arc<TableBinding>,
        /// The name in SQL, with that of the catalog.
        name: PlRefPath,
    },
}

/// The serialized forms of [`TableSource`].
#[cfg(feature = "dsl-schema")]
#[derive(schemars::JsonSchema)]
#[schemars(rename = "TableSource")]
#[allow(dead_code)]
enum TableSourceSchema {
    Path(PlRefPath),
}

#[cfg(feature = "serde")]
fn refuse_catalog_scan<S: serde::Serializer>(
    _binding: &Arc<TableBinding>,
    name: &PlRefPath,
    _serializer: S,
) -> Result<S::Ok, S::Error> {
    Err(serde::ser::Error::custom(format!(
        "plans that read catalog table '{name}' cannot be serialized yet"
    )))
}

impl TableDataset {
    pub fn iceberg(
        metadata_location: PlRefPath,
        version: Option<TableVersion>,
        options: TableOpenOptions,
    ) -> Self {
        Self {
            format: TableFormat::Iceberg,
            source: TableSource::Path(metadata_location),
            version,
            options,
            metadata: Default::default(),
            opened: Default::default(),
        }
    }

    /// A table of a catalog, read as `name`. All datasets of `binding` read one state of it.
    pub fn catalog(
        format: TableFormat,
        binding: Arc<TableBinding>,
        name: PlRefPath,
        version: Option<TableVersion>,
        options: TableOpenOptions,
    ) -> Self {
        Self {
            format,
            source: TableSource::Catalog { binding, name },
            version,
            options,
            metadata: Default::default(),
            opened: Default::default(),
        }
    }

    /// The table of `other` at `version`, from the metadata file that `other` reads.
    pub fn at(other: &TableDataset, version: TableVersion) -> Self {
        Self {
            format: other.format,
            source: other.source.clone(),
            version: Some(version),
            options: other.options.clone(),
            metadata: other.metadata.clone(),
            opened: Default::default(),
        }
    }

    pub fn format(&self) -> TableFormat {
        self.format
    }

    /// The metadata file, or the name of a catalog table. Known without IO.
    pub fn path(&self) -> &PlRefPath {
        match &self.source {
            TableSource::Path(path) => path,
            TableSource::Catalog { name, .. } => name,
        }
    }

    /// The table, if it is open.
    pub(crate) fn opened(&self) -> Option<Arc<dyn TableScanProvider>> {
        self.opened.get()
    }

    /// Opens the table, unless it is open. Calls that wait for another one share its error; the
    /// next call tries again. Blocking.
    pub fn open(&self) -> PolarsResult<Arc<dyn TableScanProvider>> {
        self.opened.get_or_try_init(|| self.open_impl())
    }

    fn open_impl(&self) -> PolarsResult<Arc<dyn TableScanProvider>> {
        let format: &str = self.format.into();
        let fns = self.format.fns().get().ok_or_else(
            || polars_err!(ComputeError: "this process cannot read {format} tables: {}", self.path()),
        )?;
        let table = match &self.source {
            TableSource::Path(path) => PinnedTable::Iceberg {
                metadata_location: path.clone(),
                has_location: true,
                from_catalog: false,
                metadata: self.metadata.clone(),
                cloud_options: None,
                storage_hint: None,
            },
            TableSource::Catalog { binding, .. } => {
                binding.pin().map_err(|e| self.name_table(e))?
            },
        };
        (fns.open)(&table, self.version.as_ref(), &self.options).map_err(|e| self.name_table(e))
    }

    /// `e` with the name of the catalog table in front.
    fn name_table(&self, e: PolarsError) -> PolarsError {
        match &self.source {
            TableSource::Path(_) => e,
            TableSource::Catalog { name, .. } => {
                e.wrap_msg(|msg| format!("catalog table '{name}': {msg}"))
            },
        }
    }

    /// `expected` is the schema that the query was planned with.
    pub(crate) fn plan(
        &self,
        request: &ScanRequest,
        expected: Option<&Schema>,
    ) -> PolarsResult<ScanResponse> {
        let provider = self.open()?;
        let schema = provider.schema();
        // The table was opened again if the IR was deserialized.
        polars_ensure!(
            expected.is_none_or(|expected| expected == schema.as_ref()),
            SchemaMismatch:
            "the schema of the table changed since the query was planned: {}", self.path()
        );
        provider.plan(request).map_err(|e| self.name_table(e))
    }
}

impl fmt::Debug for TableDataset {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TableDataset")
            .field("format", &self.format)
            .field("path", self.path())
            .field("version", &self.version)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use polars_core::prelude::*;

    use super::*;

    struct Table;

    impl TableScanProvider for Table {
        fn schema(&self) -> Arc<Schema> {
            let fields = [("a", DataType::Int64), ("b", DataType::String)];
            Arc::new(
                fields
                    .map(|(name, dtype)| (name.into(), dtype))
                    .into_iter()
                    .collect(),
            )
        }

        fn has_tight_statistics(&self) -> bool {
            false
        }

        fn plan(&self, _request: &ScanRequest) -> PolarsResult<ScanResponse> {
            polars_bail!(ComputeError: "planned")
        }
    }

    #[test]
    fn open_and_plan() {
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        assert!(TableFormat::Iceberg.set_fns(TableFormatFns {
            open: |_, _, _| match CALLS.fetch_add(1, Ordering::Relaxed) {
                0 => polars_bail!(ComputeError: "no access"),
                _ => Ok(Arc::new(Table)),
            },
            pruning_filter: |_, _, _| None,
            metadata_table: |_, _| Ok(None),
            metadata_table_schema: |_| None,
        }));
        let table = TableDataset::iceberg(
            PlRefPath::new("s3://b/t"),
            None,
            TableOpenOptions::default(),
        );

        // A failed open is tried again, a successful one is kept.
        assert!(table.open().is_err());
        let provider = table.open().unwrap();
        assert!(Arc::ptr_eq(&provider, &table.open().unwrap()));
        assert_eq!(CALLS.load(Ordering::Relaxed), 2);

        let request = ScanRequest {
            limit: None,
            projection: None,
            filter: None,
            filter_columns: None,
            statistics_columns: None,
        };
        let error = |expected: &Schema| match table.plan(&request, Some(expected)) {
            Ok(_) => unreachable!(),
            Err(e) => e.to_string(),
        };
        let schema = provider.schema();
        assert!(error(&schema).contains("planned"));
        // The same columns in another order.
        let mut reordered = schema.as_ref().clone();
        reordered.sort_by_key(|name, _| std::cmp::Reverse(name.clone()));
        assert!(error(&reordered).contains("the schema of the table changed"));
    }
}
