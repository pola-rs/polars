//! Python extension module `polars_iceberg`. It only exposes the plugin contract as a PyCapsule;
//! Polars calls it directly without going through Python.
//!
//! The handshake (`_polars_io_plugin_ids`, `_capsule(id)`) is shared by all Polars I/O plugins
//! and never changes (see `polars_io_ext_ffi`).
use std::ptr::NonNull;

use polars_io_ext_ffi::PluginId;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyTuple};

/// Plugin IDs exported by this build, oldest first.
const PLUGIN_IDS: &[PluginId] = PluginId::ALL;

/// Returns the PyCapsule of the contract with the given plugin ID.
#[pyfunction]
fn _capsule<'py>(py: Python<'py>, id: &str) -> PyResult<Bound<'py, PyCapsule>> {
    let Some(plugin_id) = PluginId::from_id_str(id).filter(|id| PLUGIN_IDS.contains(id)) else {
        return Err(PyValueError::new_err(format!(
            "{} does not provide plugin ID {id:?}",
            crate::PACKAGE_NAME
        )));
    };
    let plugin: NonNull<std::ffi::c_void> = match plugin_id {
        PluginId::IcebergV1 => NonNull::from(&crate::iceberg::PLUGIN_V1).cast(),
        PluginId::IcebergV2 => NonNull::from(&crate::iceberg::PLUGIN_V2).cast(),
    };
    // SAFETY: The struct is a static; the extension module is never unloaded.
    unsafe { PyCapsule::new_with_pointer(py, plugin, plugin_id.name()) }
}

/// The module name must match `module-name` of the wheel (see `pyproject.toml`).
#[pymodule]
fn polars_iceberg(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // The commit the release workflow built from, to compare with the sources Polars is
    // released from. Empty outside of a release build.
    m.add(
        "__build_commit__",
        option_env!("POLARS_ICEBERG_BUILD_COMMIT").unwrap_or(""),
    )?;
    m.add(
        "_polars_io_plugin_ids",
        PyTuple::new(m.py(), PLUGIN_IDS.iter().map(|id| id.as_str()))?,
    )?;
    m.add_function(wrap_pyfunction!(_capsule, m)?)?;
    Ok(())
}
