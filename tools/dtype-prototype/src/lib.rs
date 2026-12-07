mod resolver;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyInt;
use pyo3_polars::types::PyDataType;
use resolver::{NotTyped, Operand, Operation};

#[pyfunction(signature = (operation, inputs, *, width=None))]
fn resolve(
    operation: &str,
    inputs: Vec<Bound<'_, PyAny>>,
    width: Option<usize>,
) -> PyResult<(&'static str, Option<PyDataType>, Option<&'static str>)> {
    let op = match (operation, width) {
        ("list.to_array", Some(width)) => Operation::ListToArray { width },
        ("list.to_array", None) => return Err(PyValueError::new_err("width is required")),
        (_, Some(_)) => return Err(PyValueError::new_err("unexpected width")),
        ("arr.dot", None) => Operation::ArrayDot,
        ("concat_arr", None) => Operation::ConcatArray,
        ("cov", None) => Operation::Covariance,
        ("truediv", None) => Operation::TrueDivide,
        ("concat_list", None) => Operation::ConcatList,
        _ => return Ok(("unsupported", None, Some("operation outside the prototype"))),
    };
    let mut operands = Vec::with_capacity(inputs.len());
    for input in inputs {
        if input.is_exact_instance_of::<PyInt>() {
            operands.push(Operand::IntLiteral(input.extract()?));
            continue;
        }
        let dtype = match input.extract::<PyDataType>() {
            Ok(dt) => dt,
            Err(err) if err.is_instance_of::<PyTypeError>(input.py()) => {
                if input
                    .py()
                    .import("polars.datatypes")?
                    .getattr("is_polars_dtype")?
                    .call1((&input,))?
                    .is_truthy()?
                {
                    return Ok(("unsupported", None, Some("dtype outside the test bridge")));
                }
                return Err(err);
            },
            Err(err) => return Err(err),
        };
        // PyDataType supplies defaults for bare List/Array, even inside another dtype.
        if !input.call_method1("is_", (dtype.clone(),))?.is_truthy()? {
            return Ok((
                "unsupported",
                None,
                Some("dtype does not round-trip exactly"),
            ));
        }
        operands.push(Operand::Typed(dtype.0));
    }
    Ok(match resolver::resolve(op, &operands) {
        Ok(dtype) => ("typed", Some(PyDataType(dtype)), None),
        Err(NotTyped::Invalid(reason)) => ("invalid", None, Some(reason)),
        Err(NotTyped::Unsupported(reason)) => ("unsupported", None, Some(reason)),
    })
}

#[pymodule]
fn _dtype_prototype(module: &Bound<PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(resolve, module)?)?;
    Ok(())
}
