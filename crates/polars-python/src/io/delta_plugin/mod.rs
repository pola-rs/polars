//! Host side of the Delta I/O plugin (`polars_delta`), contract `delta.v1` of `polars_io_ext_ffi`.
//!
//! The plugin is found through the registry by its package name, like the generic contracts
//! (`io::io_plugin::install_locator`): `polars_delta` is imported, its `_polars_io_plugin_ids`
//! checked and the capsule of `delta.v1` taken from `_capsule`. A dataset opens its table once
//! ([`_delta_plugin_plan`]) and keeps the file list; later it only decodes deletion vectors
//! ([`_delta_plugin_dv_masks`]).
mod host;

use std::collections::HashMap;

use polars::prelude::{DataFrame, Schema};
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};
use polars_io_ext_ffi::delta_v1::{
    self, DvDescriptor, MAX_DV_MASK_ROWS, OutputHeader, Request, SnapshotHandle,
};
use polars_io_ext_ffi::registry;
use pyo3::exceptions::{PyImportError, PyNotImplementedError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::conversion::Wrap;
use crate::dataframe::PyDataFrame;
use crate::io::iceberg_plugin::v1::convert::import_struct_stream;
use crate::io::iceberg_plugin::v1::ffi_to_polars_err;
use crate::io::iceberg_plugin::v1::host::IoErrorKinds;
use crate::utils::EnterPolarsExt;

/// Python package of the plugin.
const PLUGIN_NAME: &str = "polars_delta";

/// A planned table snapshot of the plugin, kept by the dataset for the deletion vector reads
/// (the plugin's own handle, see `polars_io_ext_ffi::delta_v1`). Released when dropped.
#[pyclass(frozen, name = "PyDeltaSnapshot", module = "polars")]
pub struct PyDeltaSnapshot {
    plugin: &'static delta_v1::Plugin,
    handle: SnapshotHandle,
    // The error log the snapshot's storage objects write to.
    io_error_kinds: IoErrorKinds,
}

impl Drop for PyDeltaSnapshot {
    fn drop(&mut self) {
        // SAFETY: the handle came from this plugin's `plan` and is released once, here.
        unsafe { (self.plugin.snapshot_release)(self.handle) }
    }
}

/// Open a table with the plugin. Blocks; must be called without the GIL.
fn plan(
    plugin: &'static delta_v1::Plugin,
    request: &Request,
    io_error_kinds: IoErrorKinds,
) -> PolarsResultT<(OutputHeader, Schema, DataFrame, PyDeltaSnapshot)> {
    let t0 = std::time::Instant::now();
    let host = host::host(&io_error_kinds);

    // SAFETY: `host` and `io_error_kinds` outlive the call.
    let output = request
        .with_ffi(|request| unsafe { (plugin.plan)(&host, request) })
        .into_result()
        .map_err(|e| to_polars_err(e, &io_error_kinds))?;

    let snapshot = PyDeltaSnapshot {
        plugin,
        handle: output.snapshot,
        io_error_kinds,
    };
    let t_plugin = t0.elapsed();
    let header = OutputHeader::from_ffi(&output.header);
    let schema = polars_io::io_plugin_ffi::import_struct_schema(output.schema, PLUGIN_NAME)?;
    let files = import_struct_stream(output.files)?.ok_or_else(
        || polars_error::polars_err!(ComputeError: "{PLUGIN_NAME}: the file list has no columns"),
    )?;
    if request.verbose {
        eprintln!(
            "delta host: plugin plan() call {:.1} ms, schema + stream import to a DataFrame {:.1} ms",
            t_plugin.as_secs_f64() * 1e3,
            (t0.elapsed() - t_plugin).as_secs_f64() * 1e3,
        );
    }
    Ok((header, schema, files, snapshot))
}

type PolarsResultT<T> = polars_error::PolarsResult<T>;

/// `(header, schema, files, snapshot)` as Python sees them.
type PlanResult<'py> = (
    Bound<'py, PyDict>,
    Wrap<Schema>,
    PyDataFrame,
    PyDeltaSnapshot,
);

fn to_polars_err(e: FfiError, io_error_kinds: &IoErrorKinds) -> polars_error::PolarsError {
    if e.kind() == FfiErrorKind::INVALID_OPERATION {
        // Kernel cannot read the table: the caller falls back to the deltalake route.
        return PyNotImplementedError::new_err(format!("{PLUGIN_NAME}: {}", e.message())).into();
    }
    let io_kind = io_error_kinds.kind_of(&e.message());
    ffi_to_polars_err(e, PLUGIN_NAME, io_kind)
}

fn plugin() -> PyResult<&'static delta_v1::Plugin> {
    crate::io::io_plugin::install_locator();
    // SAFETY: the plugin ID fixes the struct type.
    unsafe { registry::lookup::<delta_v1::Plugin>(PLUGIN_NAME, delta_v1::ID) }
        .map_err(PyImportError::new_err)
}

/// Open a Delta table with the `polars_delta` plugin, once. Returns `(header, schema, files,
/// snapshot)`:
/// * `header`: dict with `version: int`, `min_reader_version: int`, `reader_features:
///   list[str] | None` and `partition_columns: list[str]`.
/// * `schema`: dict of column name to data type, the logical table schema.
/// * `files`: DataFrame with a row per file, with the statistics of the table's indexed columns
///   and the deletion vector descriptors (see `polars_io_ext_ffi::delta_v1`).
/// * `snapshot`: the opened snapshot, to pass to `_delta_plugin_dv_masks`; released when dropped.
///
/// At most one of `version` and `timestamp_ms` is given.
///
/// Raises `ImportError` if the plugin is missing or incompatible, `NotImplementedError` if
/// Kernel cannot read the table (fall back to deltalake), `ValueError` for invalid parameters.
#[pyfunction]
#[pyo3(signature = (*, table_uri, version, timestamp_ms, storage_options, verbose))]
pub fn _delta_plugin_plan<'py>(
    py: Python<'py>,
    table_uri: String,
    version: Option<i64>,
    timestamp_ms: Option<i64>,
    storage_options: Option<HashMap<String, String>>,
    verbose: bool,
) -> PyResult<PlanResult<'py>> {
    let plugin = plugin()?;
    let request = Request {
        table_uri,
        version,
        timestamp_ms,
        storage_options: storage_options.unwrap_or_default().into_iter().collect(),
        verbose,
    };
    let (header, schema, files, snapshot) = py
        .enter_polars(move || plan(plugin, &request, IoErrorKinds::default()))
        .map_err(PyErr::from)?;

    let dict = PyDict::new(py);
    dict.set_item("version", header.version)?;
    dict.set_item("min_reader_version", header.min_reader_version)?;
    dict.set_item("reader_features", header.reader_features)?;
    dict.set_item("partition_columns", header.partition_columns)?;
    Ok((dict, Wrap(schema), PyDataFrame::new(files), snapshot))
}

/// The descriptors of `df` (columns `storage_type`, `path_or_inline_dv`, `offset`,
/// `size_in_bytes`, `cardinality`, `num_records`), one per row.
fn descriptors_of(df: &DataFrame) -> PolarsResultT<Vec<DvDescriptor>> {
    let strs = |name: &str| df.column(name)?.as_materialized_series().str().cloned();
    let (kinds, paths) = (strs("storage_type")?, strs("path_or_inline_dv")?);
    let col = |name: &str| df.column(name).map(|c| c.as_materialized_series().clone());
    let (offsets, sizes) = (col("offset")?, col("size_in_bytes")?);
    let (cardinalities, rows) = (col("cardinality")?, col("num_records")?);
    let (offsets, sizes) = (offsets.i32()?, sizes.i32()?);
    let (cardinalities, rows) = (cardinalities.i64()?, rows.i64()?);
    let missing =
        || polars_error::polars_err!(ComputeError: "{PLUGIN_NAME}: a null deletion vector field");
    (0..df.height())
        .map(|i| {
            // The plugin refuses these too; a bad count never gets as far as an allocation.
            let num_records = rows.get(i).ok_or_else(missing)?;
            if !(0..=MAX_DV_MASK_ROWS).contains(&num_records) {
                return Err(polars_error::polars_err!(
                    ComputeError: "{PLUGIN_NAME}: numRecords {num_records} of a file with a \
                    deletion vector is outside 0..={MAX_DV_MASK_ROWS}"
                ));
            }
            Ok(DvDescriptor {
                storage_type: kinds.get(i).ok_or_else(missing)?.to_string(),
                path_or_inline_dv: paths.get(i).ok_or_else(missing)?.to_string(),
                offset: offsets.get(i),
                size_in_bytes: sizes.get(i).ok_or_else(missing)?,
                cardinality: cardinalities.get(i).ok_or_else(missing)?,
                num_records,
            })
        })
        .collect()
}

/// Decode deletion vectors with the plugin: the DataFrame `descriptors` (columns as
/// [`descriptors_of`]) gives one keep mask per row, in a DataFrame with the column
/// `selection_vector` (`List(Boolean)`), through the storage of `snapshot`.
#[pyfunction]
pub fn _delta_plugin_dv_masks<'py>(
    py: Python<'py>,
    snapshot: PyRef<'py, PyDeltaSnapshot>,
    descriptors: PyDataFrame,
) -> PyResult<PyDataFrame> {
    // The snapshot's own plugin: the handle belongs to it.
    let plugin = snapshot.plugin;
    let handle = snapshot.handle;
    let io_error_kinds = snapshot.io_error_kinds.clone();
    // The caller's reference keeps the snapshot alive during the call.
    let masks = py
        .enter_polars(move || {
            let descriptors = descriptors_of(&descriptors.df.read())?;
            let host = host::host(&io_error_kinds);
            // SAFETY: `host`, the handle and the descriptors outlive the call.
            let stream = DvDescriptor::with_ffi(&descriptors, |d| unsafe {
                (plugin.dv_masks)(&host, handle, d)
            })
            .into_result()
            .map_err(|e| to_polars_err(e, &io_error_kinds))?;
            import_struct_stream(stream)?.ok_or_else(|| {
                polars_error::polars_err!(ComputeError: "{PLUGIN_NAME}: no deletion vector masks")
            })
        })
        .map_err(PyErr::from)?;
    drop(snapshot);
    Ok(PyDataFrame::new(masks))
}
