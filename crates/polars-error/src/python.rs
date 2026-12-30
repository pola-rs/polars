use std::error::Error;
use std::fmt::{self, Debug, Display, Formatter};

use pyo3::PyErr;
use pyo3::pyclass::PyClassGuardError;

use crate::python_stack::attach;
use crate::{PolarsError, PolarsErrorKind};

/// A Python exception that can also be shown on a stack of `stacker`, see [`crate::python_stack`].
struct PyException(PyErr);

impl Debug for PyException {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        attach(|_| Debug::fmt(&self.0, f))
    }
}

impl Display for PyException {
    fn fmt(&self, f: &mut Formatter<'_>) -> fmt::Result {
        attach(|_| Display::fmt(&self.0, f))
    }
}

impl Error for PyException {}

impl From<PyErr> for PolarsError {
    #[track_caller]
    fn from(value: PyErr) -> Self {
        PolarsError::from_error(PolarsErrorKind::ComputeError, PyException(value))
    }
}

impl PolarsError {
    /// The Python exception that this error wraps, directly or through other errors.
    pub fn py_err(&self) -> Option<&PyErr> {
        self.find_cause()
            .map(|PyException(error)| error)
            // Errors of other libraries can hold the exception itself.
            .or_else(|| self.find_cause())
    }
}

impl<'a, 'py> From<PyClassGuardError<'a, 'py>> for PolarsError {
    fn from(err: PyClassGuardError) -> Self {
        PolarsError::from(PyErr::from(err))
    }
}

impl<'a, 'py> From<pyo3::CastError<'a, 'py>> for PolarsError {
    fn from(err: pyo3::CastError) -> Self {
        PolarsError::from(PyErr::from(err))
    }
}
