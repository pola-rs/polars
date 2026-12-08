//! Host side of the Delta I/O plugin (`polars_delta`), contract `delta.v1` of `polars_io_ext_ffi`.
//!
//! The plugin is found through the registry by its package name, like the generic contracts
//! (`io::io_plugin::install_locator`): `polars_delta` is imported, its `_polars_io_plugin_ids`
//! checked and the capsule of `delta.v1` taken from `_capsule`. Nothing calls it yet.
mod host;

use std::collections::HashMap;

use polars::prelude::{DataFrame, Schema};
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};
use polars_io_ext_ffi::delta_v1::{self, OutputHeader, Request, SnapshotHandle};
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

/// A planned table snapshot of the plugin, kept by the dataset between its schema and its scan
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

/// Plan a Delta scan with the plugin. Blocks; must be called without the GIL. With a snapshot,
/// plans at it (and with the error log of its storage).
fn plan(
    plugin: &'static delta_v1::Plugin,
    request: &Request,
    io_error_kinds: IoErrorKinds,
) -> PolarsResultT<(OutputHeader, Schema, Option<DataFrame>, PyDeltaSnapshot)> {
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
    // A schema-only request has no stream (released from the start).
    let files = if output.files.release.is_none() {
        None
    } else {
        import_struct_stream(output.files)?
    };
    if request.verbose {
        eprintln!(
            "delta host: plugin plan() call {:.1} ms, schema + stream import to a DataFrame {:.1} ms{}",
            t_plugin.as_secs_f64() * 1e3,
            (t0.elapsed() - t_plugin).as_secs_f64() * 1e3,
            if request.schema_only {
                " (schema only)"
            } else {
                ""
            },
        );
    }
    Ok((header, schema, files, snapshot))
}

type PolarsResultT<T> = polars_error::PolarsResult<T>;

/// `(header, schema, files, snapshot)` as Python sees them.
type PlanResult<'py> = (
    Bound<'py, PyDict>,
    Wrap<Schema>,
    Option<PyDataFrame>,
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

/// Plan a Delta scan with the `polars_delta` plugin. Returns `(header, schema, files)`:
/// * `header`: dict with `version: int`, `min_reader_version: int`, `reader_features:
///   list[str] | None` and `partition_columns: list[str]`.
/// * `schema`: dict of column name to data type, the logical table schema.
/// * `files`: DataFrame with a row per file (see `polars_io_ext_ffi::delta_v1`), `None` if
///   `schema_only`.
/// * `snapshot`: the planned snapshot, to pass back as `snapshot` (same version) so that the
///   plugin does not open it again; released when dropped.
///
/// Raises `ImportError` if the plugin is missing or incompatible, `NotImplementedError` if
/// Kernel cannot read the table (fall back to deltalake), `ValueError` for invalid parameters.
#[pyfunction]
#[pyo3(signature = (*, table_uri, version, storage_options, stats_columns, schema_only, verbose, snapshot=None))]
pub fn _delta_plugin_plan<'py>(
    py: Python<'py>,
    table_uri: String,
    version: Option<i64>,
    storage_options: Option<HashMap<String, String>>,
    stats_columns: Vec<String>,
    schema_only: bool,
    verbose: bool,
    snapshot: Option<PyRef<'py, PyDeltaSnapshot>>,
) -> PyResult<PlanResult<'py>> {
    crate::io::io_plugin::install_locator();
    // SAFETY: the plugin ID fixes the struct type.
    let plugin = unsafe { registry::lookup::<delta_v1::Plugin>(PLUGIN_NAME, delta_v1::ID) }
        .map_err(PyImportError::new_err)?;

    let request = Request {
        table_uri,
        version,
        storage_options: storage_options.unwrap_or_default().into_iter().collect(),
        stats_columns,
        snapshot: snapshot.as_ref().map(|s| s.handle),
        schema_only,
        verbose,
    };
    let io_error_kinds = snapshot
        .as_ref()
        .map(|s| s.io_error_kinds.clone())
        .unwrap_or_default();
    // The caller's reference keeps the snapshot alive during the call.
    let (header, schema, files, snapshot) = py
        .enter_polars(move || plan(plugin, &request, io_error_kinds))
        .map_err(PyErr::from)?;

    let dict = PyDict::new(py);
    dict.set_item("version", header.version)?;
    dict.set_item("min_reader_version", header.min_reader_version)?;
    dict.set_item("reader_features", header.reader_features)?;
    dict.set_item("partition_columns", header.partition_columns)?;
    Ok((dict, Wrap(schema), files.map(PyDataFrame::new), snapshot))
}
