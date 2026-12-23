use polars_core::prelude::Field;
use polars_plan::type_system::{Personality, Resolution, consumer, resolve_mul, shadow};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::conversion::Wrap;
use crate::error::PyPolarsErr;
use crate::{PyDataType, PySchema};

fn outcome(py: Python<'_>, resolution: Resolution) -> PyResult<(&'static str, Bound<'_, PyAny>)> {
    Ok(match resolution {
        Resolution::Typed(dtype) => ("Typed", Wrap(dtype).into_pyobject(py)?),
        Resolution::Invalid(err) => ("Invalid", err.to_string().into_pyobject(py)?.into_any()),
        Resolution::Unsupported(reason) => ("Unsupported", reason.into_pyobject(py)?.into_any()),
    })
}

#[pyfunction]
pub fn _resolve_mul<'py>(
    py: Python<'py>,
    language: &str,
    left: PyDataType,
    right: PyDataType,
) -> PyResult<(&'static str, Bound<'py, PyAny>)> {
    let language = match language {
        "native" => Personality::Native,
        "sql" => Personality::Sql,
        _ => return Err(PyValueError::new_err("expected 'native' or 'sql'")),
    };
    outcome(py, resolve_mul(language, &left.0, &right.0))
}

#[pyfunction]
#[pyo3(signature = (call, *, trace=false))]
pub fn _with_mul_consumer<'py>(
    call: &Bound<'py, PyAny>,
    trace: bool,
) -> PyResult<(Bound<'py, PyAny>, Vec<&'static str>)> {
    let (result, events) = consumer::run(trace, || call.call0());
    Ok((result?, events))
}

type PyTrace<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyList>,
    Vec<(&'static str, PySchema)>,
);

#[pyfunction]
pub fn _trace_native_mul<'py>(
    py: Python<'py>,
    collect: &Bound<'py, PyAny>,
) -> PyResult<PyTrace<'py>> {
    let (result, trace) = shadow::observe(|| collect.call0());
    let result = result?;
    let calls = PyList::empty(py);
    let column =
        |f: Field| -> PyResult<_> { Ok((f.name.to_string(), Wrap(f.dtype).into_pyobject(py)?)) };
    for call in trace.products {
        calls.append((
            call.output.as_str(),
            call.left.map(column).transpose()?,
            call.right.map(column).transpose()?,
            outcome(py, call.resolution)?,
        ))?;
    }
    let optimized = trace
        .optimized
        .into_iter()
        .map(|(engine, fields)| Ok((engine, Wrap(fields.map_err(PyPolarsErr::from)?))))
        .collect::<PyResult<_>>()?;
    Ok((result, calls, optimized))
}
