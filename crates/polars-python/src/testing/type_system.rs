use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::{DataType, Field};
use polars_plan::dsl::{Expr, FunctionExpr, Operator};
use polars_plan::plans::{ArithmeticPolicy, DynLiteralValue};
use polars_plan::type_system::computation::{Arithmetic, Conversion};
use polars_plan::type_system::literals::{Binding, Operand, bind_operands};
use polars_plan::type_system::{
    Personality, Resolution, consumer, resolve_arithmetic, resolve_computation, shadow,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyList;

use crate::conversion::Wrap;
use crate::error::PyPolarsErr;
use crate::{PyDataType, PyExpr, PySchema};

fn outcome(py: Python<'_>, resolution: Resolution) -> PyResult<(&'static str, Bound<'_, PyAny>)> {
    Ok(match resolution {
        Resolution::Typed(dtype) => ("Typed", Wrap(dtype).into_pyobject(py)?),
        Resolution::Invalid(err) => ("Invalid", err.to_string().into_pyobject(py)?.into_any()),
        Resolution::Unsupported(reason) => ("Unsupported", reason.into_pyobject(py)?.into_any()),
    })
}

fn operator(name: &str) -> PyResult<Operator> {
    Ok(match name {
        "add" => Operator::Plus,
        "sub" => Operator::Minus,
        "mul" => Operator::Multiply,
        "div" => Operator::TrueDivide,
        "rem" => Operator::Modulus,
        "int_div" => Operator::TruncDivide,
        "floor_div" => Operator::FloorDivide,
        _ => return Err(PyValueError::new_err("unknown arithmetic operator")),
    })
}

#[pyfunction]
pub fn _spark_ansi_arithmetic(op: &str, left: PyExpr, right: PyExpr) -> PyResult<PyExpr> {
    Ok(left
        .inner
        .map_binary(FunctionExpr::SparkAnsi(operator(op)?), right.inner)
        .into())
}

fn personality(language: &str) -> PyResult<Personality> {
    Ok(match language {
        "native" => Personality::Native,
        "sql" => Personality::Sql,
        "spark" => Personality::SparkAnsi,
        _ => return Err(PyValueError::new_err("expected 'native', 'sql' or 'spark'")),
    })
}

#[pyfunction]
pub fn _resolve_arithmetic<'py>(
    py: Python<'py>,
    language: &str,
    op: &str,
    left: PyDataType,
    right: PyDataType,
) -> PyResult<(&'static str, Bound<'py, PyAny>)> {
    outcome(
        py,
        resolve_arithmetic(personality(language)?, operator(op)?, &left.0, &right.0),
    )
}

#[pyfunction]
pub fn _arithmetic_plan<'py>(
    py: Python<'py>,
    language: &str,
    op: &str,
    left: PyDataType,
    right: PyDataType,
) -> PyResult<Bound<'py, PyAny>> {
    let plan = match resolve_computation(personality(language)?, operator(op)?, &left.0, &right.0) {
        Resolution::Typed(plan) => plan,
        Resolution::Invalid(err) => return Err(PyPolarsErr::from(err).into()),
        Resolution::Unsupported(why) => return Err(PyValueError::new_err(why)),
    };
    let ([l, r], operation, computed, output) = plan.into_parts();
    let name = match operation {
        Arithmetic::Binary(_) => "binary",
        Arithmetic::WithPolicy(_, ArithmeticPolicy::Wrap) => "wrap",
        Arithmetic::WithPolicy(_, ArithmeticPolicy::Raise) => "raise",
        Arithmetic::Trunc(op) => op.name(),
        Arithmetic::Decimal { op, .. } => op.name(),
    };
    Ok((
        (conversion(l), conversion(r)),
        name,
        Wrap(computed),
        conversion(output),
    )
        .into_pyobject(py)?
        .into_any())
}

type PyConversion = Option<(&'static str, Wrap<DataType>)>;

fn conversion(step: Conversion) -> PyConversion {
    let (mode, dtype) = match step {
        Conversion::Identity => return None,
        Conversion::Widen(dt) => ("widen", dt),
        Conversion::Cast(dt, CastOptions::Strict) => ("strict", dt),
        Conversion::Cast(dt, CastOptions::NonStrict) => ("non_strict", dt),
        Conversion::Cast(dt, CastOptions::Overflowing) => ("overflowing", dt),
    };
    Some((mode, Wrap(dtype)))
}

#[pyfunction]
pub fn _bind_arithmetic<'py>(
    py: Python<'py>,
    language: &str,
    op: &str,
    left: PyExpr,
    right: PyExpr,
) -> PyResult<(&'static str, Bound<'py, PyAny>)> {
    let language = personality(language)?;
    let literal = |expr: PyExpr| {
        if let Expr::Literal(lv) = expr.inner
            && let Some(operand) = Operand::literal(language, &lv)
        {
            return Ok(operand);
        }
        Err(PyValueError::new_err("expected a scalar literal"))
    };
    let op = operator(op)?;
    Ok(
        match bind_operands(language, op, &literal(left)?, &literal(right)?) {
            Resolution::Typed(Binding::Concrete { left, right }) => {
                let output = match resolve_arithmetic(language, op, &left, &right) {
                    Resolution::Typed(dtype) => dtype,
                    other => return outcome(py, other),
                };
                (
                    "Typed",
                    (Wrap(left), Wrap(right), Wrap(output))
                        .into_pyobject(py)?
                        .into_any(),
                )
            },
            Resolution::Typed(Binding::Weak(value)) => (
                "Weak",
                match value {
                    DynLiteralValue::Int(i) => i.into_pyobject(py)?.into_any(),
                    DynLiteralValue::Float(f) => f.into_pyobject(py)?.into_any(),
                    _ => unreachable!(),
                },
            ),
            Resolution::Invalid(err) => return outcome(py, Resolution::Invalid(err)),
            Resolution::Unsupported(why) => return outcome(py, Resolution::Unsupported(why)),
        },
    )
}

#[pyfunction]
#[pyo3(signature = (call, *, trace=false))]
pub fn _with_arithmetic_consumer<'py>(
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
