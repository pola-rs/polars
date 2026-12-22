use std::fmt::{Debug, Formatter};

use polars::prelude::PolarsError;
use polars_error::PolarsErrorKind;
use pyo3::create_exception;
use pyo3::exceptions::{
    PyAssertionError, PyException, PyIOError, PyIndexError, PyRuntimeError, PyValueError,
};
use pyo3::prelude::*;
use thiserror::Error;

#[derive(Error)]
pub enum PyPolarsErr {
    #[error(transparent)]
    Polars(#[from] PolarsError),
    #[error("{0}")]
    Other(String),
}

impl std::convert::From<PyPolarsErr> for PyErr {
    fn from(err: PyPolarsErr) -> PyErr {
        fn convert(err: PolarsError) -> PyErr {
            if let Some(original) = err.py_err() {
                return Python::attach(|py| original.clone_ref(py));
            }
            use PolarsErrorKind as K;
            let message = err.report();
            match err.reported_kind() {
                K::AssertionError => PyAssertionError::new_err(message),
                K::ComputeError => ComputeError::new_err(message),
                K::NoData => NoDataError::new_err(message),
                K::ShapeMismatch => ShapeError::new_err(message),
                K::SchemaMismatch => SchemaError::new_err(message),
                K::IO(_) => PyIOError::new_err(message),
                K::OutOfBounds => PyIndexError::new_err(message),
                K::InvalidOperation => PyValueError::new_err(message),
                K::Duplicate => DuplicateError::new_err(message),
                K::ColumnNotFound => ColumnNotFound::new_err(message),
                K::SchemaFieldNotFound => SchemaFieldNotFound::new_err(message),
                K::StructFieldNotFound => StructFieldNotFound::new_err(message),
                K::StringCacheMismatch => StringCacheMismatchError::new_err(message),
                K::SQLInterface => SQLInterface::new_err(message),
                K::SQLSyntax => SQLSyntax::new_err(message),
            }
        }

        use PyPolarsErr::*;
        match err {
            Polars(err) => convert(err),
            _ => PyRuntimeError::new_err(format!("{err:?}")),
        }
    }
}

impl Debug for PyPolarsErr {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        use PyPolarsErr::*;
        match self {
            Polars(err) => write!(f, "{err:?}"),
            Other(err) => write!(f, "BindingsError: {err:?}"),
        }
    }
}

create_exception!(exceptions, AssertionError, PyException);
create_exception!(exceptions, ColumnNotFound, PyException);
create_exception!(exceptions, SchemaFieldNotFound, PyException);
create_exception!(exceptions, StructFieldNotFound, PyException);
create_exception!(exceptions, ComputeError, PyException);
create_exception!(exceptions, NoDataError, PyException);
create_exception!(exceptions, ShapeError, PyException);
create_exception!(exceptions, SchemaError, PyException);
create_exception!(exceptions, DuplicateError, PyException);
create_exception!(exceptions, StringCacheMismatchError, PyException);
create_exception!(exceptions, SQLInterface, PyException);
create_exception!(exceptions, SQLSyntax, PyException);
