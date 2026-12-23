use std::fmt::Display;

use polars_core::prelude::{DataType, FrozenCategories, Schema};
use polars_dtype_spec::{DiagnosticKind, Operand, Operation};
use pyo3::exceptions::{PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyInt;
use pyo3_polars::types::PyDataType;

fn exact_dtype(input: &Bound<'_, PyAny>, path: impl Display) -> PyResult<Option<PyDataType>> {
    let types = input.py().import("polars.datatypes")?;
    let class = input.get_type();
    let name = class.qualname()?;
    // Decode containers here so every child passes the same checks before plugin conversion.
    let kind = name.to_str()?;
    if matches!(kind, "List" | "Array" | "Struct" | "Enum" | "Categorical")
        && !class.is(&types.getattr(kind)?)
    {
        return Err(PyTypeError::new_err(format!(
            "{path}: expected Polars {kind} dtype"
        )));
    }
    match kind {
        "Enum" => {
            let labels = input.getattr("categories")?;
            if !labels.is_instance(&input.py().import("polars")?.getattr("Series")?)?
                || !labels.getattr("dtype")?.eq(types.getattr("String")?)?
            {
                return Err(PyValueError::new_err(format!(
                    "{path}: expected a String series of enum labels"
                )));
            }
            let labels = labels
                .call_method0("to_list")?
                .extract::<Vec<String>>()
                .map_err(|_| {
                    PyValueError::new_err(format!("{path}: enum labels must be non-null strings"))
                })?;
            let categories = FrozenCategories::new(labels.iter().map(String::as_str))
                .map_err(|err| PyValueError::new_err(format!("{path}: {err}")))?;
            return Ok(Some(PyDataType(DataType::from_frozen_categories(
                categories,
            ))));
        },
        "List" | "Array" => {
            let width =
                if kind == "Array" {
                    Some(input.getattr("size")?.extract::<usize>().map_err(|_| {
                        PyValueError::new_err(format!("{path}: invalid array width"))
                    })?)
                } else {
                    None
                };
            let inner = exact_dtype(&input.getattr("inner")?, format_args!("{path}.element"))?;
            return Ok(inner.map(|dt| {
                PyDataType(match width {
                    Some(n) => DataType::Array(Box::new(dt.0), n),
                    None => DataType::List(Box::new(dt.0)),
                })
            }));
        },
        "Struct" => {
            let mut fields = Schema::default();
            let mut concrete = true;
            for field in input.getattr("fields")?.try_iter()? {
                let field = field?;
                let name = field.getattr("name")?.extract::<String>()?;
                let Some(dt) = exact_dtype(
                    &field.getattr("dtype")?,
                    format_args!("{path}.field[{name:?}]"),
                )?
                else {
                    concrete = false;
                    continue;
                };
                fields.try_insert(name.as_str().into(), dt.0).map_err(|_| {
                    PyValueError::new_err(format!("{path}.field[{name:?}]: duplicate struct field"))
                })?;
            }
            return Ok(concrete.then(|| PyDataType(DataType::Struct(fields.into()))));
        },
        "Categorical"
            if !input
                .getattr("categories")?
                .is_instance(&types.getattr("Categories")?)? =>
        {
            return Err(PyValueError::new_err(format!(
                "{path}: expected Polars Categories"
            )));
        },
        _ => {},
    }
    if input.is(&types.getattr("Enum")?) {
        return Ok(None);
    }
    let dtype = match input.extract::<PyDataType>() {
        Ok(dt) => dt,
        Err(err)
            if err.is_instance_of::<PyTypeError>(input.py())
                || err.is_instance_of::<PyOverflowError>(input.py()) =>
        {
            if input.is_instance(&types.getattr("Decimal")?)? {
                return Err(PyValueError::new_err(format!(
                    "{path}: invalid decimal precision or scale"
                )));
            }
            if types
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
    // PyDataType supplies defaults for bare dtype classes.
    Ok(input
        .call_method1("is_", (dtype.clone(),))?
        .is_truthy()?
        .then_some(dtype))
}

// PyDataType has no Map conversion in this snapshot.
fn map_receiver(input: &Bound<'_, PyAny>) -> PyResult<Option<PyDataType>> {
    if !input.is_instance(&input.py().import("polars.datatypes")?.getattr("Map")?)? {
        return exact_dtype(input, "operand[0]");
    }
    let Some(key) = exact_dtype(&input.getattr("key")?, "operand[0].key")? else {
        return Ok(None);
    };
    let value = exact_dtype(&input.getattr("value")?, "operand[0].value")?;
    // If the whole Map cannot reach native validation, still check its known key.
    if value.is_none() && key.0.is_known() && !key.0.is_valid_map_key() {
        return Err(PyValueError::new_err(
            "operand[0].key: invalid map key dtype",
        ));
    }
    Ok(value.map(|v| PyDataType(DataType::Map(Box::new(key.0), Box::new(v.0)))))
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
            "sub" => Operation::Subtract,
            "eq" => Operation::Equal,
            "coalesce" => Operation::Coalesce,
            "map.get" => Operation::MapGet,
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
        let dtype = if matches!(op, Operation::MapGet) && index == 0 {
            map_receiver(&input)?
        } else {
            exact_dtype(&input, format_args!("operand[{index}]"))?
        };
        let Some(dtype) = dtype else {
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
