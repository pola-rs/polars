use std::error::Error;
use std::fmt::{Debug, Display, Formatter};
use std::io::ErrorKind;

use polars::prelude::PolarsError;
use polars_error::{PolarsErrorKind, PolarsWarning};
use polars_utils::python_stack::attach;
use pyo3::exceptions::{
    PyAssertionError, PyBaseException, PyConnectionAbortedError, PyConnectionError,
    PyConnectionRefusedError, PyConnectionResetError, PyDeprecationWarning, PyFileExistsError,
    PyFileNotFoundError, PyIOError, PyPermissionError, PyRuntimeError, PyTimeoutError,
    PyUserWarning,
};
use pyo3::prelude::*;
use pyo3::pyclass::PyClassGuardError;
use pyo3::{PyTypeInfo, intern};

use crate::Wrap;
use crate::exceptions::{
    CategoricalRemappingWarning, ColumnNotFoundError, ComputeError, DuplicateError,
    InvalidOperationError, MapWithoutReturnDtypeWarning, NoDataError, OutOfBoundsError,
    PolarsError as PolarsPyError, SQLInterfaceError, SQLSyntaxError, SchemaError,
    SchemaFieldNotFoundError, ShapeError, StringCacheMismatchError, StructFieldNotFoundError,
};

pub enum PyPolarsErr {
    Polars(PolarsError),
    Python(PyErr),
    Other(String),
}

impl Error for PyPolarsErr {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Polars(err) => Some(err),
            Self::Python(err) => Some(err),
            Self::Other(_) => None,
        }
    }
}

impl std::fmt::Display for PyPolarsErr {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Polars(err) => Display::fmt(err, f),
            Self::Python(err) => Display::fmt(err, f),
            Self::Other(err) => write!(f, "{err}"),
        }
    }
}

impl From<PolarsError> for PyPolarsErr {
    fn from(err: PolarsError) -> Self {
        PyPolarsErr::Polars(err)
    }
}

impl From<PyErr> for PyPolarsErr {
    fn from(err: PyErr) -> Self {
        PyPolarsErr::Python(err)
    }
}

impl<'a, 'py> From<PyClassGuardError<'a, 'py>> for PyPolarsErr {
    fn from(err: PyClassGuardError) -> Self {
        PyPolarsErr::from(PyErr::from(err))
    }
}

impl From<PyPolarsErr> for PyErr {
    fn from(err: PyPolarsErr) -> PyErr {
        match err {
            PyPolarsErr::Polars(err) => attach(|py| polars_err_to_py(py, &err)),
            PyPolarsErr::Python(err) => err,
            err => PyRuntimeError::new_err(format!("{err:?}")),
        }
    }
}

/// `err` as a Python exception.
///
/// The class follows the kind of `err`, and the message joins the messages of its Polars layers.
/// The errors of other libraries that caused it are its `__cause__` chain.
///
/// If a Python exception caused `err`, that same exception is returned instead. So is the
/// exception of a Polars error inside an error of another library, e.g. an error of a credential
/// provider inside one of the object store. The messages above it are then added as one note.
///
/// [`PolarsError::notes`] are added as notes in both cases.
fn polars_err_to_py(py: Python<'_>, err: &PolarsError) -> PyErr {
    to_noted_exception(py, err, &new_exception)
}

/// As the conversion of [`PyPolarsErr`], with class `T` instead of the one of the error's kind.
pub(crate) fn polars_err_as<T: PyTypeInfo>(err: PolarsError) -> PyErr {
    attach(|py| to_noted_exception(py, &err, &|_, message| PyErr::new::<T, _>(message)))
}

type NewException<'a> = &'a dyn Fn(PolarsErrorKind, String) -> PyErr;

fn to_noted_exception(py: Python<'_>, err: &PolarsError, new: NewException<'_>) -> PyErr {
    let mut notes = Vec::new();
    let py_err = to_exception(py, err, new, &mut notes);
    notes.extend(err.notes());
    if !notes.is_empty() {
        add_notes(py_err.value(py), notes);
    }
    py_err
}

/// The exception of [`polars_err_to_py`] without notes, made with `new`. Messages of `err` that
/// are not in the exception are added to `notes`.
fn to_exception(
    py: Python<'_>,
    err: &PolarsError,
    new: NewException<'_>,
    notes: &mut Vec<String>,
) -> PyErr {
    let original = match err.nested() {
        Some(nested) => Some(to_exception(py, nested, new, notes)),
        None => err.py_err().map(|original| original.clone_ref(py)),
    };
    match original {
        Some(original) => {
            let mut messages: Vec<_> = err.layers().map(|layer| layer.to_string()).collect();
            // The root adds nothing if it wraps the Python exception directly.
            if messages
                .last()
                .is_some_and(|root| *root == original.to_string())
            {
                messages.pop();
            }
            if !messages.is_empty() {
                notes.push(messages.join(": "));
            }
            original
        },
        None => {
            let py_err = new(err.kind(), err.layers_message());
            if let Some(cause) = cause_to_py(py, &err.foreign_causes()) {
                py_err.set_cause(py, Some(cause));
            }
            py_err
        },
    }
}

/// The first of `causes` as an exception, with the others as its chain of causes.
fn cause_to_py(py: Python<'_>, causes: &[&(dyn Error + 'static)]) -> Option<PyErr> {
    let (cause, causes) = causes.split_first()?;
    let message = cause.to_string();
    let py_err = match cause.downcast_ref::<std::io::Error>() {
        Some(error) => new_io_exception(error.kind(), message),
        None => PolarsPyError::new_err(message),
    };
    if let Some(cause) = cause_to_py(py, causes) {
        py_err.set_cause(py, Some(cause));
    }
    Some(py_err)
}

/// Adds the notes that `exception` doesn't have: it can be converted more than once.
fn add_notes(exception: &Bound<'_, PyBaseException>, notes: Vec<String>) {
    let py = exception.py();
    let present: Vec<String> = exception
        .getattr(intern!(py, "__notes__"))
        .and_then(|notes| notes.extract())
        .unwrap_or_default();
    for note in notes {
        // Python prints notes without a blank line between them.
        let note = format!("\n{note}");
        if !present.contains(&note) {
            // The error itself matters more than a failure to annotate it.
            let _ = exception.call_method1(intern!(py, "add_note"), (note,));
        }
    }
}

fn new_exception(kind: PolarsErrorKind, message: String) -> PyErr {
    use PolarsErrorKind as K;
    match kind {
        K::AssertionError => PyAssertionError::new_err(message),
        K::ColumnNotFound => ColumnNotFoundError::new_err(message),
        K::ComputeError => ComputeError::new_err(message),
        K::Duplicate => DuplicateError::new_err(message),
        K::InvalidOperation => InvalidOperationError::new_err(message),
        K::IO(kind) => new_io_exception(kind, message),
        K::NoData => NoDataError::new_err(message),
        K::OutOfBounds => OutOfBoundsError::new_err(message),
        K::SQLInterface => SQLInterfaceError::new_err(message),
        K::SQLSyntax => SQLSyntaxError::new_err(message),
        K::SchemaFieldNotFound => SchemaFieldNotFoundError::new_err(message),
        K::SchemaMismatch => SchemaError::new_err(message),
        K::ShapeMismatch => ShapeError::new_err(message),
        K::StringCacheMismatch => StringCacheMismatchError::new_err(message),
        K::StructFieldNotFound => StructFieldNotFoundError::new_err(message),
    }
}

fn new_io_exception(kind: ErrorKind, message: String) -> PyErr {
    match kind {
        ErrorKind::NotFound => PyFileNotFoundError::new_err(message),
        ErrorKind::PermissionDenied => PyPermissionError::new_err(message),
        ErrorKind::AlreadyExists => PyFileExistsError::new_err(message),
        ErrorKind::ConnectionRefused => PyConnectionRefusedError::new_err(message),
        ErrorKind::ConnectionReset => PyConnectionResetError::new_err(message),
        ErrorKind::ConnectionAborted => PyConnectionAbortedError::new_err(message),
        ErrorKind::TimedOut => PyTimeoutError::new_err(message),
        ErrorKind::NotConnected | ErrorKind::HostUnreachable | ErrorKind::NetworkUnreachable => {
            PyConnectionError::new_err(message)
        },
        _ => PyIOError::new_err(message),
    }
}

impl Debug for PyPolarsErr {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        use PyPolarsErr::*;
        match self {
            Polars(err) => write!(f, "{err:?}"),
            Python(err) => write!(f, "{err:?}"),
            Other(err) => write!(f, "BindingsError: {err:?}"),
        }
    }
}

#[macro_export]
macro_rules! raise_err(
    ($msg:expr, $err:ident) => {{
        Err(polars_error::polars_err!($err: $msg)).map_err(PyPolarsErr::from)?;
        unreachable!()
    }}
);

impl<'py> IntoPyObject<'py> for Wrap<PolarsWarning> {
    type Target = PyAny;
    type Output = Bound<'py, Self::Target>;
    type Error = std::convert::Infallible;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        match self.0 {
            PolarsWarning::CategoricalRemappingWarning => {
                Ok(CategoricalRemappingWarning::type_object(py).into_any())
            },
            PolarsWarning::MapWithoutReturnDtypeWarning => {
                Ok(MapWithoutReturnDtypeWarning::type_object(py).into_any())
            },
            PolarsWarning::UserWarning => Ok(PyUserWarning::type_object(py).into_any()),
            PolarsWarning::Deprecation => Ok(PyDeprecationWarning::type_object(py).into_any()),
        }
    }
}
