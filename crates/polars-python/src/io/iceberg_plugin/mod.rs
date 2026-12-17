//! Host side of the Iceberg I/O plugin (`polars_iceberg`), see `polars_io_ext_ffi`.
//!
//! `IcebergScanResolver` (Python) obtains the capsule of the newest plugin ID shared with
//! [`SUPPORTED_IDS`] and calls [`_iceberg_plugin_scan`]. Dispatch is by exact capsule name; any
//! other name is refused.
mod convert;
pub(super) mod host;
pub mod metadata_cache;
mod v1;
mod v2;

use polars::prelude::{CastColumnsPolicy, CloudScheme};
use polars_error::{PolarsResult, polars_bail, polars_err};
use polars_io_ext_ffi::{PluginId, iceberg_v1, iceberg_v2};
use pyo3::exceptions::PyNotImplementedError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyCapsuleMethods};

use self::metadata_cache::{PyIcebergMetadataFileCache, ScopedMetadataCache};
use crate::dataframe::PyDataFrame;
use crate::error::PyPolarsErr;
use crate::io::cloud_options::OptPyCloudOptions;
use crate::lazyframe::PyLazyFrame;
use crate::prelude::Wrap;
use crate::utils::EnterPolarsExt;

/// Iceberg plugin IDs this Polars can call, oldest first. Removing an ID drops support for
/// plugins that only provide it.
pub const SUPPORTED_IDS: &[PluginId] = &[PluginId::IcebergV1, PluginId::IcebergV2];

/// Python distribution name of the plugin, for error messages.
const PLUGIN_NAME: &str = "polars_iceberg";

enum Dispatch {
    V1(&'static iceberg_v1::Plugin),
    V2(&'static iceberg_v2::Plugin),
}

fn dispatch(capsule: &Bound<'_, PyCapsule>) -> PolarsResult<Dispatch> {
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
            Ok(Dispatch::V1(unsafe {
                &*(ptr.as_ptr() as *const iceberg_v1::Plugin)
            }))
        },
        Some(id @ PluginId::IcebergV2) => {
            let ptr = pointer(id)?;
            // SAFETY: As for `iceberg_v1`.
            Ok(Dispatch::V2(unsafe {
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
    let Dispatch::V2(plugin) = dispatch(capsule_of(capsule)?).map_err(PyPolarsErr::from)? else {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "expected an iceberg.v2 capsule",
        ));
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
    let files =
        py.enter_polars(move || v2::files_for_testing(plugin, PLUGIN_NAME, &request, None))?;
    Ok(files.into())
}

/// Row lineage columns an Iceberg scan reads.
#[derive(Clone, Copy, FromPyObject)]
#[pyo3(from_item_all)]
pub struct LineageColumns {
    pub row_id: bool,
    pub last_updated_sequence_number: bool,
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
    let dispatch = dispatch(capsule_of(capsule)?).map_err(PyPolarsErr::from)?;
    if matches!(dispatch, Dispatch::V1(_)) && row_lineage.is_some() {
        return Err(PyNotImplementedError::new_err(
            "Iceberg row lineage requires plugin contract iceberg.v2",
        ));
    }
    if matches!(dispatch, Dispatch::V1(_)) && schema_id.is_some() {
        return Err(PyNotImplementedError::new_err(
            "iceberg: unsupported: a snapshot read with another schema than its own",
        ));
    }

    let cloud_options = storage_options
        .extract_opt_cloud_options(CloudScheme::from_path(source_url), credential_provider)?;
    let cast_columns_policy = cast_options.0;
    // Metadata files are cached only for a scan whose storage configuration has a scope.
    let metadata_cache = metadata_cache
        .zip(metadata_cache_scope)
        .map(|(cache, scope)| ScopedMetadataCache {
            cache: cache.0.clone(),
            scope,
            stats: Default::default(),
        });

    let request = iceberg_v1::Request {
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
    };
    let name_mapping = name_mapping.map(|names| {
        names
            .into_iter()
            .map(|(id, n)| (id, n.into_iter().map(Into::into).collect()))
            .collect()
    });

    let dsl = py.enter_polars(move || match dispatch {
        Dispatch::V1(plugin) => v1::scan(
            plugin,
            PLUGIN_NAME,
            &request,
            cloud_options,
            metadata_cache,
            cast_columns_policy,
            name_mapping,
        ),
        Dispatch::V2(plugin) => v2::scan(
            plugin,
            PLUGIN_NAME,
            &iceberg_v2::Request {
                v1: request,
                schema_id,
            },
            row_lineage,
            cloud_options,
            metadata_cache,
            cast_columns_policy,
            name_mapping,
        ),
    })?;

    Ok(polars::prelude::LazyFrame::from(dsl).into())
}
