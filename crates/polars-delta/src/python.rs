//! Python extension module `polars_delta`. It only exposes the plugin contract as a PyCapsule;
//! Polars calls it directly without going through Python.
//!
//! The handshake (`_polars_io_plugin_ids`, `_capsule(id)`) is shared by all Polars I/O plugins
//! and never changes (see `polars_io_ext_ffi`); the host finds this package by name and checks
//! the IDs it lists, as `delta_v1` has no `PluginId` variant.
use std::ffi::CStr;
use std::ptr::NonNull;

use polars_io_ext_ffi::delta_v1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyCapsule, PyTuple};

/// Plugin IDs exported by this build.
const PLUGIN_IDS: &[&CStr] = &[delta_v1::ID];

/// Returns the PyCapsule of the contract with the given plugin ID.
#[pyfunction]
fn _capsule<'py>(py: Python<'py>, id: &str) -> PyResult<Bound<'py, PyCapsule>> {
    let Some(name) = PLUGIN_IDS.iter().find(|i| i.to_bytes() == id.as_bytes()) else {
        return Err(PyValueError::new_err(format!(
            "{} does not provide plugin ID {id:?}",
            crate::PACKAGE_NAME
        )));
    };
    let plugin: NonNull<std::ffi::c_void> = NonNull::from(&crate::delta::PLUGIN_V1).cast();
    // SAFETY: The struct is a static; the extension module is never unloaded.
    unsafe { PyCapsule::new_with_pointer(py, plugin, name) }
}

/// The module name must match `module-name` of the wheel (see `pyproject.toml`).
#[pymodule]
fn polars_delta(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // The commit the release workflow built from; empty outside of a release build.
    m.add(
        "__build_commit__",
        option_env!("POLARS_DELTA_BUILD_COMMIT").unwrap_or(""),
    )?;
    m.add(
        "_polars_io_plugin_ids",
        PyTuple::new(m.py(), PLUGIN_IDS.iter().map(|id| id.to_str().unwrap()))?,
    )?;
    m.add_function(wrap_pyfunction!(_capsule, m)?)?;
    Ok(())
}
