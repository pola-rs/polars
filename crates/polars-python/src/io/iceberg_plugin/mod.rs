//! Python bindings of `polars_iceberg_host`, the host side of the Iceberg I/O plugin.
//!
//! `IcebergScanResolver` (Python) obtains the capsule of the newest plugin ID shared with
//! [`SUPPORTED_IDS`] and calls [`_iceberg_plugin_scan`], or opens a [`PyIcebergTable`]. Dispatch
//! is by exact capsule name; any other name is refused.
mod named_catalog;

use std::sync::Arc;

use polars::prelude::{CastColumnsPolicy, CloudScheme, Schema, TableVersion};
use polars_error::{PolarsResult, polars_bail, polars_err};
use polars_iceberg_host::metadata_cache::{MetadataFileCache, ScopedMetadataCache};
use polars_iceberg_host::{
    HostError, IcebergTable, MetadataFile, PLUGIN_NAME, Planner, SUPPORTED_IDS, ScanOptions,
    ScanSettings, StorageOptions,
};
use polars_io::cloud::CloudOptions;
use polars_io_ext_ffi::{PluginId, iceberg_v1, iceberg_v2};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{IntoPyDict, PyBytes, PyCapsule, PyCapsuleMethods, PyDict};

pub use self::named_catalog::PyIcebergCatalogTable;
pub(crate) use self::named_catalog::register_find_address;
use crate::dataframe::PyDataFrame;
use crate::error::PyPolarsErr;
use crate::io::cloud_options::OptPyCloudOptions;
use crate::lazyframe::PyLazyFrame;
use crate::prelude::Wrap;
use crate::utils::EnterPolarsExt;

impl From<HostError> for PyPolarsErr {
    fn from(e: HostError) -> Self {
        match e {
            HostError::InvalidInput(msg) => Self::Python(PyValueError::new_err(msg)),
            HostError::NotImplemented(msg) => Self::Python(PyNotImplementedError::new_err(msg)),
            HostError::Polars(e) => Self::Polars(e),
        }
    }
}

fn dispatch(capsule: &Bound<'_, PyCapsule>) -> PolarsResult<Planner> {
    // SAFETY: Plugin capsule names are static; the name is only used during this call.
    let name = capsule
        .name()
        .map_err(|e| polars_err!(ComputeError: "invalid {PLUGIN_NAME} capsule: {e}"))?
        .map(|n| unsafe { n.as_cstr() }.to_owned());

    let id = name
        .as_deref()
        .and_then(PluginId::from_name)
        .filter(|id| SUPPORTED_IDS.contains(id));

    let pointer = |id: PluginId| {
        capsule
            .pointer_checked(Some(id.name()))
            .map_err(|e| polars_err!(ComputeError: "invalid {PLUGIN_NAME} capsule: {e}"))
    };
    match id {
        Some(id @ PluginId::IcebergV1) => {
            let ptr = pointer(id)?;
            // SAFETY: A capsule with this name points to a static `iceberg_v1::Plugin`, and plugin
            // extension modules are never unloaded.
            Ok(Planner::V1(unsafe {
                &*(ptr.as_ptr() as *const iceberg_v1::Plugin)
            }))
        },
        Some(id @ PluginId::IcebergV2) => {
            let ptr = pointer(id)?;
            // SAFETY: As for `iceberg_v1`.
            Ok(Planner::V2(unsafe {
                &*(ptr.as_ptr() as *const iceberg_v2::Plugin)
            }))
        },
        None => polars_bail!(
            ComputeError:
            "unsupported {PLUGIN_NAME} plugin ID {}; this Polars supports {:?}",
            name.map_or_else(|| "<none>".to_owned(), |n| format!("{:?}", n.to_string_lossy())),
            SUPPORTED_IDS.iter().map(|id| id.as_str()).collect::<Vec<_>>()
        ),
    }
}

fn capsule_of<'a, 'py>(capsule: &'a Bound<'py, PyAny>) -> PyResult<&'a Bound<'py, PyCapsule>> {
    capsule.cast::<PyCapsule>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "{PLUGIN_NAME}: expected a PyCapsule, got {}",
            capsule
                .get_type()
                .name()
                .map_or_else(|_| "<unknown>".to_owned(), |n| n.to_string())
        ))
    })
}

/// Lets SQL read attached Iceberg catalogs. The first read loads the plugin.
pub(crate) fn register_table_open() {
    let _ = polars_plan::dsl::TableFormat::Iceberg.set_fns(polars_plan::dsl::TableFormatFns {
        open: |table, version, options| {
            polars_iceberg_host::open_table(v2_plugin()?, table, version, options, record_read)
        },
        pruning_filter: polars_iceberg_host::pruning_filter,
        metadata_table: |table, name| polars_iceberg_host::metadata_table(table, name, record_read),
        metadata_table_schema: polars_iceberg_host::metadata_table_schema,
    });
}

/// Records the scan of an attached table, as Python does for the tables it reads.
fn record_read(table_uuid: &str) -> PolarsResult<()> {
    polars_utils::python_stack::attach(|py| {
        py.import("polars.io.iceberg._dataset")
            .and_then(|module| module.call_method1("_record_native_read", (table_uuid,)))
            .map(|_| ())
            .map_err(|e| polars_err!(ComputeError: "{}", e))
    })
}

/// The `iceberg.v2` plugin of the installed `polars_iceberg`, kept after it loads.
fn v2_plugin() -> PolarsResult<&'static iceberg_v2::Plugin> {
    static PLUGIN: std::sync::OnceLock<&'static iceberg_v2::Plugin> = std::sync::OnceLock::new();
    if let Some(plugin) = PLUGIN.get() {
        return Ok(plugin);
    }
    let id = PluginId::IcebergV2.as_str();
    let load = |py: Python<'_>| -> PyResult<_> {
        let capsule = py
            .import("polars.io.iceberg._plugin")?
            .getattr("_plugin_capsule")?
            .call1((vec![id],))?;
        Ok(dispatch(capsule_of(&capsule)?).map_err(PyPolarsErr::from)?)
    };
    let planner = polars_utils::python_stack::attach(|py| {
        load(py).map_err(|e| polars_err!(ComputeError: "{}", e))
    })?;
    match planner {
        Planner::V2(plugin) => Ok(PLUGIN.get_or_init(|| plugin)),
        Planner::V1(_) => unreachable!("the capsule of an iceberg.v2 ID"),
    }
}

/// Testing only: the `files` rows of an `iceberg.v2` plan of the snapshot, unfiltered or with
/// `row_filter`, with the deletes as the plugin lists them.
#[pyfunction]
#[pyo3(signature = (capsule, *, metadata_location, snapshot_id, row_filter, filter_columns))]
pub fn _iceberg_plugin_files_for_testing(
    py: Python<'_>,
    capsule: &Bound<'_, PyAny>,
    metadata_location: String,
    snapshot_id: Option<i64>,
    row_filter: Option<String>,
    filter_columns: Option<Vec<String>>,
) -> PyResult<PyDataFrame> {
    let Planner::V2(plugin) = dispatch(capsule_of(capsule)?).map_err(PyPolarsErr::from)? else {
        return Err(PyValueError::new_err("expected an iceberg.v2 capsule"));
    };
    let request = iceberg_v2::Request {
        v1: iceberg_v1::Request {
            metadata_location,
            snapshot_id,
            row_filter,
            filter_columns,
            max_threads: Some(polars_config::config().max_threads() as u64),
            ..Default::default()
        },
        schema_id: None,
    };
    let files = py.enter_polars(move || {
        polars_iceberg_host::files_for_testing(plugin, &request, StorageOptions::Given(None))
    })?;
    Ok(files.into())
}

/// Workaround for reused column names (#30689): the IDs of the affected fields, and why.
#[pyfunction]
pub fn _iceberg_reused_name(
    mapping: &str,
    schemas: Vec<String>,
    read_schema: &str,
) -> Option<(Vec<i64>, String)> {
    let schemas = schemas.iter().map(|s| s.as_str());
    polars_iceberg_host::find_reused_names(mapping, schemas, Some(read_schema))
        .map(|reused| (reused.field_ids().collect(), reused.to_string()))
}

/// As `polars_iceberg_host::LineageColumns`.
#[derive(Clone, Copy, FromPyObject)]
#[pyo3(from_item_all)]
pub struct LineageColumns {
    pub row_id: bool,
    pub last_updated_sequence_number: bool,
}

impl From<LineageColumns> for polars_iceberg_host::LineageColumns {
    fn from(columns: LineageColumns) -> Self {
        Self {
            row_id: columns.row_id,
            last_updated_sequence_number: columns.last_updated_sequence_number,
        }
    }
}

/// Plan an Iceberg scan with the plugin and return it as a parquet scan.
///
/// The keyword arguments up to `testing_fail` are the `iceberg.v1` request (see
/// `polars_io_ext_ffi::iceberg_v1::Request`); `max_threads` is set by the host. `schema_id` is
/// the one field `iceberg.v2` adds; `iceberg.v1` refuses it as not implemented. Immutable metadata
/// files are read through `metadata_cache` when `metadata_cache_scope` is given.
#[pyfunction]
#[pyo3(signature = (
    capsule, *, metadata_location, snapshot_id, from_snapshot_id_exclusive,
    to_snapshot_id_inclusive, projection, filter_columns, statistics_columns, row_filter, limit,
    use_metadata_statistics, fast_deletion_count, verbose, testing_fail,
    source_url, storage_options, credential_provider, cast_options,
    metadata_cache, metadata_cache_scope, name_mapping=None, schema_id=None, row_lineage=None
))]
#[allow(clippy::too_many_arguments)]
pub fn _iceberg_plugin_scan(
    py: Python<'_>,
    capsule: &Bound<'_, PyAny>,
    metadata_location: String,
    snapshot_id: Option<i64>,
    from_snapshot_id_exclusive: Option<i64>,
    to_snapshot_id_inclusive: Option<i64>,
    projection: Option<Vec<String>>,
    filter_columns: Option<Vec<String>>,
    statistics_columns: Option<Vec<String>>,
    row_filter: Option<String>,
    limit: Option<u64>,
    use_metadata_statistics: bool,
    fast_deletion_count: bool,
    verbose: bool,
    testing_fail: Option<String>,
    source_url: &str,
    storage_options: OptPyCloudOptions,
    credential_provider: Option<Py<PyAny>>,
    cast_options: Wrap<CastColumnsPolicy>,
    metadata_cache: Option<PyRef<'_, PyIcebergMetadataFileCache>>,
    metadata_cache_scope: Option<String>,
    name_mapping: Option<std::collections::HashMap<u32, Vec<String>>>,
    schema_id: Option<i32>,
    row_lineage: Option<LineageColumns>,
) -> PyResult<PyLazyFrame> {
    let planner = dispatch(capsule_of(capsule)?).map_err(PyPolarsErr::from)?;
    let row_lineage = row_lineage.map(Into::into);
    // Before the cloud options: their errors have no fallback to PyIceberg.
    planner
        .check_supported(schema_id, row_lineage)
        .map_err(PyPolarsErr::from)?;

    let cloud_options = storage_options
        .extract_opt_cloud_options(CloudScheme::from_path(source_url), credential_provider)?;
    let cast_columns_policy = cast_options.0;
    let metadata_cache = scoped_cache(metadata_cache, metadata_cache_scope);

    let request = iceberg_v2::Request {
        v1: iceberg_v1::Request {
            metadata_location,
            snapshot_id,
            from_snapshot_id_exclusive,
            to_snapshot_id_inclusive,
            projection,
            filter_columns,
            statistics_columns,
            row_filter,
            limit,
            max_threads: Some(polars_config::config().max_threads() as u64),
            use_metadata_statistics,
            fast_deletion_count,
            verbose,
            testing_fail,
        },
        schema_id,
    };
    let name_mapping = name_mapping.map(|names| {
        names
            .into_iter()
            .map(|(id, n)| (id, n.into_iter().map(Into::into).collect()))
            .collect()
    });

    let options = ScanOptions {
        storage: StorageOptions::Given(cloud_options.map(Arc::new)),
        metadata_cache,
        cast_columns_policy,
        metadata_file: None,
        name_mapping,
        row_lineage,
    };
    let dsl = py.enter_polars(move || polars_iceberg_host::scan(planner, &request, options))?;

    Ok(polars::prelude::LazyFrame::from(dsl).into())
}

/// Metadata files are cached only for a scan whose storage configuration has a scope.
fn scoped_cache(
    cache: Option<PyRef<'_, PyIcebergMetadataFileCache>>,
    scope: Option<String>,
) -> Option<ScopedMetadataCache> {
    cache.zip(scope).map(|(cache, scope)| ScopedMetadataCache {
        cache: cache.0.clone(),
        scope,
        stats: Default::default(),
    })
}

/// Opens a snapshot read with a schema, or a version.
fn open(
    py: Python<'_>,
    capsule: &Bound<'_, PyAny>,
    file: MetadataFile,
    (snapshot_id, schema_id, version): (Option<i64>, Option<i32>, Option<TableVersion>),
    options: Option<CloudOptions>,
    cache: Option<ScopedMetadataCache>,
) -> PyResult<IcebergTable> {
    let Planner::V2(plugin) = dispatch(capsule_of(capsule)?).map_err(PyPolarsErr::from)? else {
        return Err(PyValueError::new_err("expected an iceberg.v2 capsule"));
    };
    let storage = StorageOptions::Given(options.map(Arc::new));
    py.enter_polars(move || match version {
        Some(version) => IcebergTable::open_version(plugin, file, Some(&version), storage, cache),
        None => IcebergTable::open(plugin, file, snapshot_id, schema_id, storage, cache),
    })
}

/// An Iceberg table loaded from its metadata file without PyIceberg.
#[pyclass(frozen)]
pub struct PyIcebergTable {
    table: IcebergTable,
    /// Of its files. A catalog may give no location of the metadata.
    scheme: Option<CloudScheme>,
    /// The storage keys of a catalog. They replace the arguments of the methods.
    cloud_options: Option<CloudOptions>,
}

impl PyIcebergTable {
    fn cloud_options(
        &self,
        storage_options: OptPyCloudOptions,
        credential_provider: Option<Py<PyAny>>,
    ) -> PyResult<Option<CloudOptions>> {
        if self.cloud_options.is_some() {
            return Ok(self.cloud_options.clone());
        }
        storage_options.extract_opt_cloud_options(self.scheme, credential_provider)
    }
}

#[pymethods]
impl PyIcebergTable {
    /// `timestamp` is in microseconds since the epoch. Raises `NotImplementedError` if PyIceberg
    /// has to load the table.
    #[new]
    #[pyo3(signature = (
        capsule, *, metadata_location, snapshot_id, schema_id, r#ref, timestamp,
        storage_options, credential_provider, metadata_cache, metadata_cache_scope
    ))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        capsule: &Bound<'_, PyAny>,
        metadata_location: String,
        snapshot_id: Option<i64>,
        schema_id: Option<i32>,
        r#ref: Option<String>,
        timestamp: Option<i64>,
        storage_options: OptPyCloudOptions,
        credential_provider: Option<Py<PyAny>>,
        metadata_cache: Option<PyRef<'_, PyIcebergMetadataFileCache>>,
        metadata_cache_scope: Option<String>,
    ) -> PyResult<Self> {
        let scheme = CloudScheme::from_path(&metadata_location);
        let cloud_options =
            storage_options.extract_opt_cloud_options(scheme, credential_provider)?;
        let cache = scoped_cache(metadata_cache, metadata_cache_scope);
        let file = MetadataFile::new(metadata_location);
        let version = (r#ref.map(TableVersion::Ref)).or(timestamp.map(TableVersion::Timestamp));
        let pin = (snapshot_id, schema_id, version);
        Ok(Self {
            table: open(py, capsule, file, pin, cloud_options, cache)?,
            scheme,
            cloud_options: None,
        })
    }

    /// The table as `catalog_table` has it. The storage arguments are for a catalog that gave no
    /// credentials.
    #[staticmethod]
    #[pyo3(signature = (
        capsule, catalog_table, *, snapshot_id, schema_id, r#ref, timestamp, storage_options,
        credential_provider, metadata_cache, metadata_cache_scope
    ))]
    #[allow(clippy::too_many_arguments)]
    fn of_catalog(
        py: Python<'_>,
        capsule: &Bound<'_, PyAny>,
        catalog_table: PyRef<'_, PyIcebergCatalogTable>,
        snapshot_id: Option<i64>,
        schema_id: Option<i32>,
        r#ref: Option<String>,
        timestamp: Option<i64>,
        storage_options: OptPyCloudOptions,
        credential_provider: Option<Py<PyAny>>,
        metadata_cache: Option<PyRef<'_, PyIcebergMetadataFileCache>>,
        metadata_cache_scope: Option<String>,
    ) -> PyResult<Self> {
        let scheme = CloudScheme::from_path(catalog_table.location());
        let vended = catalog_table.cloud_options();
        let cloud_options = match &vended {
            Some(_) => vended.clone(),
            None => storage_options.extract_opt_cloud_options(scheme, credential_provider)?,
        };
        let cache = scoped_cache(metadata_cache, metadata_cache_scope);
        let file = catalog_table.metadata_file();
        let version = (r#ref.map(TableVersion::Ref)).or(timestamp.map(TableVersion::Timestamp));
        let pin = (snapshot_id, schema_id, version);
        Ok(Self {
            table: open(py, capsule, file, pin, cloud_options, cache)?,
            scheme,
            cloud_options: vended,
        })
    }

    fn schema(&self) -> Wrap<Schema> {
        Wrap((**self.table.schema()).clone())
    }

    fn current_schema(&self) -> Option<&str> {
        self.table.current_schema()
    }

    fn snapshot_id(&self) -> Option<i64> {
        self.table.snapshot_id()
    }

    fn schema_id(&self) -> Option<i32> {
        self.table.schema_id()
    }

    fn properties<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        self.table.properties().into_py_dict(py)
    }

    fn metadata_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, self.table.metadata_bytes())
    }

    fn format_version(&self) -> u8 {
        self.table.format_version()
    }

    #[pyo3(signature = (
        *, from_snapshot_id_exclusive, to_snapshot_id_inclusive, limit, projection,
        filter_columns, statistics_columns, row_filter, use_metadata_statistics,
        fast_deletion_count, row_lineage, testing_fail, storage_options, credential_provider,
        metadata_cache, metadata_cache_scope
    ))]
    #[allow(clippy::too_many_arguments)]
    fn scan(
        &self,
        py: Python<'_>,
        from_snapshot_id_exclusive: Option<i64>,
        to_snapshot_id_inclusive: Option<i64>,
        limit: Option<u64>,
        projection: Option<Vec<String>>,
        filter_columns: Option<Vec<String>>,
        statistics_columns: Option<Vec<String>>,
        row_filter: Option<String>,
        use_metadata_statistics: bool,
        fast_deletion_count: bool,
        row_lineage: Option<LineageColumns>,
        testing_fail: Option<String>,
        storage_options: OptPyCloudOptions,
        credential_provider: Option<Py<PyAny>>,
        metadata_cache: Option<PyRef<'_, PyIcebergMetadataFileCache>>,
        metadata_cache_scope: Option<String>,
    ) -> PyResult<PyLazyFrame> {
        let cloud_options = self.cloud_options(storage_options, credential_provider)?;
        let storage = StorageOptions::Given(cloud_options.map(Arc::new));
        let cache = scoped_cache(metadata_cache, metadata_cache_scope);
        let request = iceberg_v1::Request {
            from_snapshot_id_exclusive,
            to_snapshot_id_inclusive,
            limit,
            projection,
            filter_columns,
            statistics_columns,
            row_filter,
            fast_deletion_count,
            testing_fail,
            ..Default::default()
        };
        let settings = ScanSettings {
            row_lineage: row_lineage.map(Into::into),
            skip_metadata_statistics: !use_metadata_statistics,
        };
        let dsl = py.enter_polars(|| self.table.scan(request, settings, storage, cache))?;
        Ok(polars::prelude::LazyFrame::from(dsl).into())
    }
}

/// Handle to a [`MetadataFileCache`], owned by Python's `IcebergMetadataFileCache`.
#[pyclass(frozen)]
pub struct PyIcebergMetadataFileCache(pub Arc<MetadataFileCache>);

#[pymethods]
impl PyIcebergMetadataFileCache {
    #[new]
    fn new(max_bytes: u64) -> Self {
        Self(Arc::new(MetadataFileCache::new(max_bytes)))
    }

    #[getter]
    fn total_bytes(&self) -> u64 {
        self.0.total_bytes()
    }

    fn __len__(&self) -> usize {
        self.0.num_entries()
    }
}
