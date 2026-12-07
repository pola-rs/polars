mod resolver;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyInt;
use pyo3_polars::types::PyDataType;
use resolver::{NotTyped, Operand, Operation};

fn exact_dtype(input: &Bound<'_, PyAny>) -> PyResult<Option<PyDataType>> {
    let dtype = match input.extract::<PyDataType>() {
        Ok(dt) => dt,
        Err(err) if err.is_instance_of::<PyTypeError>(input.py()) => {
            if input
                .py()
                .import("polars.datatypes")?
                .getattr("is_polars_dtype")?
                .call1((input,))?
                .is_truthy()?
            {
                return Ok(None);
            }
            return Err(err);
        },
        Err(err) => return Err(err),
    };
    // PyDataType supplies defaults for bare List/Array, even inside another dtype.
    Ok(input
        .call_method1("is_", (dtype.clone(),))?
        .is_truthy()?
        .then_some(dtype))
}

#[pyfunction(signature = (operation, inputs, *, width=None, field=None, target=None, strict=None))]
fn resolve(
    operation: &str,
    inputs: Vec<Bound<'_, PyAny>>,
    width: Option<usize>,
    field: Option<String>,
    target: Option<&Bound<'_, PyAny>>,
    strict: Option<bool>,
) -> PyResult<(&'static str, Option<PyDataType>, Option<&'static str>)> {
    let op = match (width, field, target, strict) {
        (Some(width), None, None, None) if operation == "list.to_array" => {
            Operation::ListToArray { width }
        },
        (None, Some(name), None, None) if operation == "struct.field" => Operation::Field(name),
        (None, None, Some(target), strict) if operation == "cast" => {
            let Some(target) = exact_dtype(target)? else {
                return Ok(("unsupported", None, Some("unrepresentable cast target")));
            };
            Operation::Cast {
                target: target.0,
                strict: strict.unwrap_or(true),
            }
        },
        (None, None, None, None) => match operation {
            "list.to_array" => return Err(PyValueError::new_err("width is required")),
            "struct.field" | "cast" => {
                return Err(PyValueError::new_err("missing static parameter"));
            },
            "arr.dot" => Operation::ArrayDot,
            "concat_arr" => Operation::ConcatArray,
            "cov" => Operation::Covariance,
            "truediv" => Operation::TrueDivide,
            "concat_list" => Operation::ConcatList,
            "list.contains" => Operation::ListContains,
            _ => return Ok(("unsupported", None, Some("operation outside the prototype"))),
        },
        _ => return Err(PyValueError::new_err("unexpected static parameters")),
    };
    let mut operands = Vec::with_capacity(inputs.len());
    for input in inputs {
        if input.is_exact_instance_of::<PyInt>() {
            operands.push(Operand::IntLiteral(input.extract()?));
            continue;
        }
        let Some(dtype) = exact_dtype(&input)? else {
            return Ok(("unsupported", None, Some("unrepresentable input dtype")));
        };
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
