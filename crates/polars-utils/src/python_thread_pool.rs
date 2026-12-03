use std::cell::RefCell;

use pyo3::call::PyCallArgs;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyAnyMethods as _, PyDict};
use pyo3::{Bound, IntoPyObject, Py, PyAny, PyResult, Python};

#[derive(IntoPyObject, Debug)]
pub struct PyThreadPool(
    /// polars._utils.threading.PyThreadPool
    Py<PyAny>,
);

impl<'py> IntoPyObject<'py> for &'py PyThreadPool {
    type Output = <&'py Py<PyAny> as IntoPyObject<'py>>::Output;
    type Target = <&'py Py<PyAny> as IntoPyObject<'py>>::Target;
    type Error = <&'py Py<PyAny> as IntoPyObject<'py>>::Error;

    fn into_pyobject(self, py: Python<'py>) -> Result<Self::Output, Self::Error> {
        IntoPyObject::into_pyobject(&self.0, py)
    }
}

impl PyThreadPool {
    pub fn new(num_threads: usize) -> Self {
        return Python::attach(|py| {
            Self(
                py_scan_resolve_threadpool_cls(py)
                    .bind(py)
                    .call1((num_threads,))
                    .map(|x| x.unbind())
                    .unwrap(),
            )
        });

        fn py_scan_resolve_threadpool_cls(py: Python<'_>) -> &'static Py<PyAny> {
            static CLS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

            CLS.get_or_init(py, || {
                py.import("polars._utils.threading")
                    .unwrap()
                    .getattr("PyThreadPool")
                    .unwrap()
                    .unbind()
            })
        }
    }

    pub fn new_unbounded() -> Self {
        Self::new(usize::MAX)
    }

    pub fn new_scan_resolve_thread_pool() -> Self {
        use std::num::NonZeroUsize;

        let num_threads: usize =
            std::env::var("POLARS_PYTHON_SCAN_RESOLVE_THREADS").map_or(128, |x| {
                x.parse::<NonZeroUsize>()
                    .unwrap_or_else(|_| {
                        panic!("invalid value for POLARS_PYTHON_SCAN_RESOLVE_THREADS: {x}")
                    })
                    .get()
            });

        if polars_config::config().verbose() {
            eprintln!("python scan_resolve_threadpool threads: {num_threads}")
        }

        Self::new(num_threads)
    }

    pub fn spawn_call<'a>(
        &self,
        py: Python<'a>,
        function: &Py<PyAny>,
        args: impl PyCallArgs<'a>,
        kwargs: Option<&Bound<'a, PyDict>>,
    ) -> PyResult<Py<PyAny>> {
        static CLS: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

        CLS.get_or_init(py, || {
            py.import("polars._utils.threading")
                .unwrap()
                .getattr("FnPoolWrap")
                .unwrap()
                .unbind()
        })
        .call1(py, (function, self))?
        .call(py, args, kwargs)
    }
}

thread_local! {
    /// The context a query started on another thread was started in, while this thread runs it.
    static ENTERED_CONTEXT: RefCell<Option<Py<PyAny>>> = const { RefCell::new(None) };
}

/// The Python `contextvars` context of the caller of a query.
///
/// Work that Polars moves to its own threads loses the caller's context variables. A
/// resolver called there runs in the context captured on the caller's thread instead (see
/// [`bind_caller_context`]), so the caller's variables, such as the one that keys its warnings,
/// are visible to it.
pub struct CallerContext(Py<PyAny>);

impl CallerContext {
    /// Capture the context of the calling thread (or the one it entered).
    pub fn capture(py: Python<'_>) -> PyResult<Self> {
        if let Some(ctx) = ENTERED_CONTEXT.with_borrow(|c| c.as_ref().map(|c| c.clone_ref(py))) {
            return Ok(Self(ctx));
        }
        Ok(Self(
            py.import("contextvars")?
                .call_method0("copy_context")?
                .unbind(),
        ))
    }

    /// Make [`bind_caller_context`] on this thread use this context until the guard drops.
    pub fn enter(&self, py: Python<'_>) -> CallerContextGuard {
        CallerContextGuard(ENTERED_CONTEXT.replace(Some(self.0.clone_ref(py))))
    }
}

pub struct CallerContextGuard(Option<Py<PyAny>>);

impl Drop for CallerContextGuard {
    fn drop(&mut self) {
        ENTERED_CONTEXT.set(self.0.take());
    }
}

/// Bind `function` to a copy of the caller's context, to be called on any thread.
///
/// Call this on the caller's thread (or one that entered its context), not on the worker.
pub fn bind_caller_context(py: Python<'_>, function: Py<PyAny>) -> PyResult<Py<PyAny>> {
    static BIND: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

    let bind = BIND.get_or_try_init(py, || {
        py.import("polars._utils.threading")?
            .getattr("bind_context")
            .map(Bound::unbind)
    })?;
    let ctx = ENTERED_CONTEXT.with_borrow(|c| c.as_ref().map(|c| c.clone_ref(py)));
    bind.call1(py, (function, ctx))
}

/// Run the Python hooks registered for after the resolvers of a plan ran, on this thread.
///
/// An error stops planning, hence the query.
pub fn run_post_resolve_hooks() -> pyo3::PyResult<()> {
    static RUN: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

    Python::attach(|py| {
        RUN.get_or_try_init(py, || {
            py.import("polars._utils.threading")?
                .getattr("run_post_resolve_hooks")
                .map(Bound::unbind)
        })?
        .call0(py)
        .map(drop)
    })
}
