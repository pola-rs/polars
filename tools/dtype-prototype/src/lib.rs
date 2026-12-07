use std::fmt::Display;

use polars_dtype_spec::{DiagnosticKind, Operand, Operation};
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyInt;
use pyo3_polars::types::PyDataType;

// PyDataType cannot retain the path when an integer parameter fails extraction.
fn diagnose_numeric_metadata(
    dtype: &Bound<'_, PyAny>,
    types: &Bound<'_, PyModule>,
    path: &str,
) -> PyResult<()> {
    let array = dtype.is_instance(&types.getattr("Array")?)?;
    if array || dtype.is_instance(&types.getattr("List")?)? {
        if array && dtype.getattr("size")?.extract::<usize>().is_err() {
            return Err(PyValueError::new_err(format!(
                "{path}: invalid array width"
            )));
        }
        diagnose_numeric_metadata(&dtype.getattr("inner")?, types, &format!("{path}.element"))?;
    } else if dtype.is_instance(&types.getattr("Struct")?)? {
        for field in dtype.getattr("fields")?.try_iter()? {
            let field = field?;
            let name = field.getattr("name")?.extract::<String>()?;
            diagnose_numeric_metadata(
                &field.getattr("dtype")?,
                types,
                &format!("{path}.field[{name:?}]"),
            )?;
        }
    } else if dtype.is_instance(&types.getattr("Decimal")?)?
        && dtype.extract::<PyDataType>().is_err()
    {
        return Err(PyValueError::new_err(format!(
            "{path}: invalid decimal precision or scale"
        )));
    }
    Ok(())
}

fn exact_dtype(input: &Bound<'_, PyAny>, path: impl Display) -> PyResult<Option<PyDataType>> {
    let dtype = match input.extract::<PyDataType>() {
        Ok(dt) => dt,
        Err(err)
            if err.is_instance_of::<PyTypeError>(input.py())
                || err.is_instance_of::<PyOverflowError>(input.py()) =>
        {
            let types = input.py().import("polars.datatypes")?;
            if types
                .getattr("is_polars_dtype")?
                .call1((input,))?
                .is_truthy()?
            {
                diagnose_numeric_metadata(input, &types, &path.to_string())?;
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
) -> PyResult<(&'static str, Option<PyDataType>, Option<String>)> {
    let op = match (width, field, target, strict) {
        (Some(width), None, None, None) if operation == "list.to_array" => {
            Operation::ListToArray { width }
        },
        (None, Some(name), None, None) if operation == "struct.field" => Operation::Field(name),
        (None, None, Some(target), strict) if operation == "cast" => {
            // A malformed call must not depend on whether its target can be decoded.
            if inputs.len() != 1 {
                return Err(PyValueError::new_err("wrong number of operands"));
            }
            let Some(target) = exact_dtype(target, "target")? else {
                return Ok((
                    "unsupported",
                    None,
                    Some("target: unrepresentable dtype".into()),
                ));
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
            "add" => Operation::Add,
            "list.get" => Operation::ListGet,
            "concat_arr" => Operation::ConcatArray,
            "cov" => Operation::Covariance,
            "truediv" => Operation::TrueDivide,
            "concat_list" => Operation::ConcatList,
            "list.contains" => Operation::ListContains,
            _ => {
                return Ok((
                    "unsupported",
                    None,
                    Some("operation outside the prototype".into()),
                ));
            },
        },
        _ => return Err(PyValueError::new_err("unexpected static parameters")),
    };
    op.check_arity(inputs.len())
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let mut operands = Vec::with_capacity(inputs.len());
    for (index, input) in inputs.into_iter().enumerate() {
        if input.is_exact_instance_of::<PyInt>() {
            operands.push(Operand::IntLiteral(input.extract()?));
            continue;
        }
        let Some(dtype) = exact_dtype(&input, format_args!("operand[{index}]"))? else {
            return Ok((
                "unsupported",
                None,
                Some(format!("operand[{index}]: unrepresentable dtype")),
            ));
        };
        operands.push(Operand::Typed(dtype.0));
    }
    Ok(match polars_dtype_spec::resolve(op, &operands) {
        Ok(dtype) => ("typed", Some(PyDataType(dtype)), None),
        Err(err) => match err.kind {
            DiagnosticKind::Invalid => ("invalid", None, Some(err.to_string())),
            DiagnosticKind::Unsupported => ("unsupported", None, Some(err.to_string())),
            DiagnosticKind::Malformed => return Err(PyValueError::new_err(err.to_string())),
            DiagnosticKind::Internal => return Err(PyRuntimeError::new_err(err.to_string())),
        },
    })
}

#[pymodule]
fn _dtype_prototype(module: &Bound<PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(resolve, module)?)?;
    Ok(())
}
