mod frame;
mod series;

pub use frame::*;
pub use series::*;

#[cfg(feature = "dtype-shadow")]
#[pyo3::pyfunction]
pub fn _dtype_shadow_start() -> pyo3::PyResult<()> {
    polars_plan::plans::dtype_shadow::start()
        .then_some(())
        .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("dtype shadow already active"))
}

#[cfg(feature = "dtype-shadow")]
#[pyo3::pyfunction]
pub fn _dtype_shadow_finish() -> pyo3::PyResult<String> {
    polars_plan::plans::dtype_shadow::finish()
        .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("dtype shadow not active"))
}
