use std::cell::RefCell;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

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
    static ENTERED_CONTEXT: RefCell<Option<Arc<Py<PyAny>>>> = const { RefCell::new(None) };
}

/// Runs `f` as a Python query entry of its own: the context it binds its resolvers to is the
/// one active in Python then, also an empty one, not the context entered by a Polars worker
/// that this thread is running a callback of.
pub fn without_entered_context<T>(f: impl FnOnce() -> T) -> T {
    struct Restore(Option<Arc<Py<PyAny>>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ENTERED_CONTEXT.set(self.0.take());
        }
    }
    let _restore = Restore(ENTERED_CONTEXT.take());
    f()
}

#[derive(Default)]
struct ContextHolds {
    /// Workers running with the context entered.
    entered: AtomicUsize,
    /// Of those, the ones waiting on output that nobody has consumed.
    blocked: AtomicUsize,
}

/// The Python `contextvars` context of the caller of a query.
///
/// Work that Polars moves to its own threads loses the caller's context variables. A
/// resolver called there runs in the context captured on the caller's thread instead (see
/// [`bind_caller_context`]), so the caller's variables, such as the one that keys its warnings,
/// are visible to it.
///
/// Clones share the context. While no worker runs with it (or all of them wait on output), the
/// holder that exposes the query to Python must report it to the garbage collector with
/// [`Self::visible_to_gc`]: the context can hold a variable that points back to the query.
#[derive(Clone)]
pub struct CallerContext {
    context: Arc<Py<PyAny>>,
    holds: Arc<ContextHolds>,
}

impl CallerContext {
    /// Capture the context active on the calling thread, also when it is empty.
    pub fn capture(py: Python<'_>) -> PyResult<Self> {
        let own = py.import("contextvars")?.call_method0("copy_context")?;
        Ok(Self {
            context: Arc::new(own.unbind()),
            holds: Arc::default(),
        })
    }

    /// Make [`bind_caller_context`] on this thread use this context until the guard drops.
    ///
    /// Does not take the GIL: a caller may poll this query's results while holding it.
    pub fn enter(&self) -> CallerContextGuard {
        self.holds.entered.fetch_add(1, Ordering::AcqRel);
        CallerContextGuard {
            previous: ENTERED_CONTEXT.replace(Some(self.context.clone())),
            holds: self.holds.clone(),
        }
    }

    /// Count a worker that is about to run with this context, before it is spawned.
    ///
    /// The garbage collector decides from [`Self::visible_to_gc`] with the GIL held, so a count
    /// that makes the context invisible (a running worker holds it) must change with the GIL
    /// held too: else the context can be reported visible when a collection counts the
    /// references (so it is judged unreachable) and invisible when it looks for what is
    /// reachable, and be cleared while the query is alive. Call this on the thread that spawns
    /// the worker, which takes the GIL for an instant; enter the context on the worker with
    /// [`Reservation::enter`].
    pub fn reserve(&self) -> Reservation {
        // Without an interpreter (it is shutting down) nothing collects.
        if Python::try_attach(|_| self.holds.entered.fetch_add(1, Ordering::AcqRel)).is_none() {
            self.holds.entered.fetch_add(1, Ordering::AcqRel);
        }
        Reservation {
            context: self.context.clone(),
            holds: self.holds.clone(),
            entered: false,
        }
    }

    /// Marks a worker that runs with the context entered as waiting on output nobody has
    /// consumed, until the guard drops: the query is then no more reachable through it.
    pub fn blocked(&self) -> BlockedContextGuard {
        self.holds.blocked.fetch_add(1, Ordering::AcqRel);
        BlockedContextGuard(self.holds.clone())
    }

    /// The context, if no worker is running with it: to be visited by the `__traverse__` of the
    /// Python object that owns this query. Else it is held by a running thread, which the
    /// garbage collector must not be told about.
    pub fn visible_to_gc(&self) -> Option<&Py<PyAny>> {
        let blocked = self.holds.blocked.load(Ordering::Acquire);
        (self.holds.entered.load(Ordering::Acquire) <= blocked).then_some(&*self.context)
    }
}

pub struct CallerContextGuard {
    previous: Option<Arc<Py<PyAny>>>,
    holds: Arc<ContextHolds>,
}

impl Drop for CallerContextGuard {
    fn drop(&mut self) {
        ENTERED_CONTEXT.set(self.previous.take());
        self.holds.entered.fetch_sub(1, Ordering::AcqRel);
    }
}

/// A worker's count in [`CallerContext::reserve`], until it enters the context.
pub struct Reservation {
    context: Arc<Py<PyAny>>,
    holds: Arc<ContextHolds>,
    entered: bool,
}

impl Reservation {
    /// Make [`bind_caller_context`] on this (the worker's) thread use the context until the
    /// guard drops.
    pub fn enter(mut self) -> CallerContextGuard {
        self.entered = true;
        CallerContextGuard {
            previous: ENTERED_CONTEXT.replace(Some(self.context.clone())),
            holds: self.holds.clone(),
        }
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        // Never entered: the worker did not run (the count only makes the context visible).
        if !self.entered {
            self.holds.entered.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

pub struct BlockedContextGuard(Arc<ContextHolds>);

impl Drop for BlockedContextGuard {
    fn drop(&mut self) {
        // The worker holds the context again: see [`CallerContext::reserve`] for the GIL.
        if Python::try_attach(|_| self.0.blocked.fetch_sub(1, Ordering::AcqRel)).is_none() {
            self.0.blocked.fetch_sub(1, Ordering::AcqRel);
        }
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
