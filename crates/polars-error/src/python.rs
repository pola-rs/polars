use pyo3::exceptions::{PyBaseException, PyRuntimeError, PyTypeError};
use pyo3::pyclass::PyClassGuardError;
use pyo3::types::{PyAnyMethods, PyList, PyListMethods, PyString, PyStringMethods, PyTypeMethods};
use pyo3::{Bound, PyAny, PyErr, PyResult, Python};

use crate::PolarsError;

pub struct PyErrWrap(pub PyErr);

impl From<PyErr> for PolarsError {
    fn from(value: PyErr) -> Self {
        PolarsError::Python {
            error: PyErrWrap(value),
        }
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

impl Clone for PyErrWrap {
    fn clone(&self) -> Self {
        Python::attach(|py| Self(self.0.clone_ref(py)))
    }
}

impl std::fmt::Debug for PyErrWrap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Debug::fmt(&self.0, f)
    }
}

impl std::fmt::Display for PyErrWrap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        Python::attach(|py| {
            let value = self.0.value(py);
            let wrapped = value
                .getattr(WRAPPED_MSG)
                .and_then(|m| m.extract::<String>());
            match (wrapped, value.get_type().qualname()) {
                (Ok(msg), Ok(name)) => write!(f, "{name}: {msg}"),
                _ => std::fmt::Display::fmt(&self.0, f),
            }
        })
    }
}

/// Attribute with the message `map_msg` gave an exception that it could not rebuild.
/// Python's `str()` of such an exception is still its own message.
const WRAPPED_MSG: &str = "_polars_wrapped_msg";

impl PyErrWrap {
    /// See [`PolarsError::wrap_msg`] and [`PolarsError::redact_msg`].
    pub(crate) fn map_msg<F: FnOnce(&str) -> String>(&self, func: F, redact: bool) -> Self {
        Python::attach(|py| {
            let value = self.0.value(py);
            let shown = match value.str() {
                Ok(s) => s.to_string_lossy().into_owned(),
                Err(_) => "<exception str() failed>".to_string(),
            };
            let wrapped: Option<String> = value.getattr(WRAPPED_MSG).and_then(|m| m.extract()).ok();
            let original = wrapped.as_deref().unwrap_or(&shown);
            let msg = func(original);
            if msg == original {
                return Self(self.0.clone_ref(py));
            }
            // What a message has that Python's `str()` of the exception doesn't show.
            let note = |m: &str| {
                m.strip_prefix(shown.as_str())
                    .unwrap_or(m)
                    .trim()
                    .to_string()
            };

            let build = |rebuild: bool| -> PyResult<Bound<'_, PyAny>> {
                let cls = value.get_type();
                let out = if rebuild {
                    cls.call1((msg.as_str(),))?
                } else {
                    // A copy made without the constructor. The original is not changed: it
                    // is shared with every clone of this error, and can be raised again.
                    let out = cls.call_method1("__new__", (&cls,))?;
                    out.setattr("args", value.getattr("args")?)?;
                    out.getattr("__dict__")?
                        .call_method1("update", (value.getattr("__dict__")?,))?;
                    out
                };
                out.cast::<PyBaseException>()?;
                // `cls(msg)` can succeed without `msg` being the message: `KeyError` shows
                // its repr.
                let expected = if rebuild { &msg } else { &shown };
                if out.str()?.to_string_lossy() != expected.as_str() {
                    return Err(PyTypeError::new_err("the message is not kept"));
                }
                out.setattr("__traceback__", value.getattr("__traceback__")?)?;
                if redact {
                    return Ok(out);
                }
                for attr in ["__cause__", "__context__", "__suppress_context__"] {
                    let v = value.getattr(attr)?;
                    // `raise e from e` makes an exception its own cause: as the cause of
                    // `out`, the same error would be shown twice.
                    if !v.is(value) {
                        out.setattr(attr, v)?;
                    }
                }
                let mut notes: Vec<Bound<'_, PyAny>> = match value.getattr("__notes__") {
                    Ok(notes) => notes.cast::<PyList>()?.iter().collect(),
                    Err(_) => vec![],
                };
                if !rebuild {
                    // The note of an earlier call is in `msg` too.
                    if let Some(wrapped) = &wrapped
                        && let Some(last) = notes.last()
                        && last.eq(note(wrapped))?
                    {
                        notes.pop();
                    }
                    let note = note(&msg);
                    if !note.is_empty() {
                        notes.push(PyString::new(py, &note).into_any());
                    }
                    out.setattr(WRAPPED_MSG, msg.as_str())?;
                }
                if !notes.is_empty() || value.hasattr("__notes__")? {
                    out.setattr("__notes__", PyList::new(py, notes)?)?;
                }
                Ok(out)
            };

            // `cls(msg)` fails for exceptions whose constructor takes other arguments, like
            // botocore's. A copy with a note keeps their type and attributes.
            let mut out = match wrapped {
                None => build(true).ok(),
                Some(_) => None,
            };
            if out.is_none() && !redact {
                out = build(false).ok();
            }
            Self(match out {
                Some(out) => PyErr::from_value(out),
                None => {
                    let out = PyRuntimeError::new_err(msg);
                    // Nothing of the original may be raised if it had secrets removed.
                    if redact {
                        out.set_traceback(py, self.0.traceback(py));
                    } else {
                        out.set_cause(py, Some(self.0.clone_ref(py)));
                    }
                    out
                },
            })
        })
    }
}

impl std::ops::Deref for PyErrWrap {
    type Target = PyErr;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for PyErrWrap {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
