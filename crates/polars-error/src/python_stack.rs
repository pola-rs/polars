//! Calls into Python from a stack that `stacker` switched to.
//!
//! Python 3.14 compares the stack pointer with the stack that the thread started on. On another
//! stack it can postpone the destruction of all objects, so that a file or pipe stays open
//! (<https://github.com/python/cpython/issues/157519>).
use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

use pyo3::ffi::{
    PyGILState_Ensure, PyGILState_Release, PyGILState_STATE, PyThreadState, PyThreadState_Get,
};
use pyo3::prelude::*;

/// Python code gets a new stack if less than this is left.
const MIN_STACK: usize = 256 << 10;
const NEW_STACK: usize = 4 << 20;
/// Kept from Python, for a guard page and the estimate of the end of the stack.
const RESERVED: usize = 64 << 10;
/// Two estimates of the end of one stack differ less than this.
const TOLERANCE: usize = 4 << 10;

/// Functions that not every version of Python has.
#[derive(Clone, Copy)]
struct StackProtection {
    is_finalizing: unsafe extern "C" fn() -> c_int,
    state: unsafe extern "C" fn() -> *mut PyThreadState,
    attached_state: unsafe extern "C" fn() -> *mut PyThreadState,
    set: unsafe extern "C" fn(*mut PyThreadState, *mut c_void, usize) -> c_int,
    reset: unsafe extern "C" fn(*mut PyThreadState),
}

static FUNCTIONS: OnceLock<StackProtection> = OnceLock::new();

/// The lower end of a stack, and the size that is left.
type Bounds = (usize, usize);

/// The stack on which Python called Polars. Python knows it.
#[derive(Clone, Copy)]
enum Caller {
    /// The lower end, as `stacker` sees it.
    EndsAt(usize),
    /// Another library made the stack, as Ray does. It lies below that of the thread.
    Foreign,
}

thread_local! {
    /// What Python was told last on this thread.
    static TOLD: Cell<Option<Bounds>> = const { Cell::new(None) };

    static CALLER: Cell<Option<Caller>> = const { Cell::new(None) };
}

/// Finds the functions of this Python. Call it when Polars is imported.
pub fn init(py: Python<'_>) -> PyResult<()> {
    // Their signatures may change in a later version. Python 3.14.0 does not have them.
    let version = py.version_info();
    if version < (3, 14, 1) || version >= (3, 16) {
        return Ok(());
    }
    let ctypes = py.import("ctypes")?;
    let address = |name| -> PyResult<usize> {
        let function = ctypes.getattr("pythonapi")?.getattr(name)?;
        let pointer = ctypes.call_method1("cast", (function, ctypes.getattr("c_void_p")?))?;
        pointer.getattr("value")?.extract()
    };
    let is_finalizing = address("Py_IsFinalizing")?;
    let state = address("PyGILState_GetThisThreadState")?;
    let attached_state = address("PyThreadState_GetUnchecked")?;
    let set = address("PyUnstable_ThreadState_SetStackProtection")?;
    let reset = address("PyUnstable_ThreadState_ResetStackProtection")?;
    // SAFETY: the signatures in `cpython/pystate.h`.
    let functions = unsafe {
        StackProtection {
            is_finalizing: std::mem::transmute::<usize, unsafe extern "C" fn() -> _>(is_finalizing),
            state: std::mem::transmute::<usize, unsafe extern "C" fn() -> _>(state),
            attached_state: std::mem::transmute::<usize, unsafe extern "C" fn() -> _>(
                attached_state,
            ),
            set: std::mem::transmute::<usize, unsafe extern "C" fn(_, _, _) -> _>(set),
            reset: std::mem::transmute::<usize, unsafe extern "C" fn(_)>(reset),
        }
    };
    _ = FUNCTIONS.set(functions);
    Ok(())
}

/// Not inlined, as the position in a large frame can be far from the stack pointer.
#[inline(never)]
fn current_bounds() -> Option<Bounds> {
    let position = 0u8;
    let position = &raw const position as usize;
    let end = position.checked_sub(stacker::remaining_stack()?)?;
    Some((end, position - end))
}

/// Whether Python knows the stack that ends at `end`.
fn is_known(end: usize) -> bool {
    let known = match (TOLD.get(), CALLER.get()) {
        (Some((told, _)), _) => told,
        (None, Some(Caller::EndsAt(caller))) => caller,
        _ => return false,
    };
    known.abs_diff(end) < TOLERANCE
}

/// Keeps the thread attached, without the code that PyO3 runs when it attaches.
struct Attached(PyGILState_STATE);

impl Attached {
    fn new() -> Self {
        // SAFETY: Python is initialized.
        Self(unsafe { PyGILState_Ensure() })
    }
}

impl Drop for Attached {
    fn drop(&mut self) {
        // SAFETY: the matching call is in `new`.
        unsafe { PyGILState_Release(self.0) }
    }
}

/// While it lives, Python knows the current stack. Only for an attached thread.
struct Protected {
    functions: StackProtection,
    previous: Option<Bounds>,
    is_new_state: bool,
}

impl Protected {
    fn new(functions: StackProtection, bounds: Bounds, is_new_state: bool) -> Self {
        let protected = Self {
            functions,
            previous: TOLD.get(),
            is_new_state,
        };
        protected.tell(bounds);
        protected
    }

    fn tell(&self, (end, size): Bounds) {
        TOLD.set(Some((end, size)));
        let start = (end + RESERVED) as *mut c_void;
        let size = size.max(MIN_STACK);
        // SAFETY: the thread is attached. An error is only possible for a smaller size.
        let result = unsafe { (self.functions.set)(PyThreadState_Get(), start, size) };
        debug_assert_eq!(result, 0);
    }
}

impl Drop for Protected {
    fn drop(&mut self) {
        if self.is_new_state {
            // See `NewState`.
        } else if let Some(bounds) = self.previous {
            self.tell(bounds);
        } else {
            TOLD.set(None);
            // SAFETY: the thread is attached.
            unsafe { (self.functions.reset)(PyThreadState_Get()) }
        }
    }
}

/// For a thread that Python did not start. Its state is destroyed when it detaches, which can run
/// Python code. So Python keeps the current stack until then.
struct NewState;

impl Drop for NewState {
    fn drop(&mut self) {
        TOLD.set(None);
    }
}

/// Whether the current stack lies below that of the thread, and is not of `stacker`.
fn is_foreign_stack() -> bool {
    // With musl, the main thread can grow below the end that `stacker` found.
    cfg!(not(target_env = "musl")) && stacker::remaining_stack() == Some(0)
}

/// Runs Polars code for Python. Notes the stack before `stacker` switches to another one.
pub fn enter<R>(f: impl FnOnce() -> R) -> R {
    struct Leave(Option<Caller>);

    impl Drop for Leave {
        fn drop(&mut self) {
            CALLER.set(self.0);
        }
    }

    let previous = CALLER.get();
    let _leave = Leave(previous);
    if is_foreign_stack() {
        CALLER.set(Some(Caller::Foreign));
    } else if previous.is_none() {
        CALLER.set(current_bounds().map(|(end, _)| Caller::EndsAt(end)));
    }
    f()
}

/// As [`Py::clone_ref`]. An attached thread destroys no objects here, so the stack does not matter.
pub fn clone_ref<T>(object: &Py<T>) -> Py<T> {
    let is_attached = FUNCTIONS.get().is_some_and(|functions| {
        // SAFETY: Python is initialized, as there is an object.
        !unsafe { (functions.attached_state)() }.is_null()
    });
    if is_attached {
        // SAFETY: checked above.
        object.clone_ref(unsafe { Python::assume_attached() })
    } else {
        attach(|py| object.clone_ref(py))
    }
}

/// As [`Python::attach`], also if the thread is on a stack of `stacker`.
pub fn attach<R>(f: impl for<'py> FnOnce(Python<'py>) -> R) -> R {
    let mut f = Some(f);
    let mut out = None;
    attach_dyn(&mut |py| out = Some((f.take().unwrap())(py)));
    out.unwrap()
}

/// Calls `f` exactly once.
#[expect(clippy::disallowed_methods)]
fn attach_dyn(f: &mut dyn FnMut(Python<'_>)) {
    let Some(&functions) = FUNCTIONS.get() else {
        return Python::attach(f);
    };
    // Python has no function to read the bounds, so those of another library could not be restored.
    if matches!(CALLER.get(), Some(Caller::Foreign)) || is_foreign_stack() {
        return Python::attach(f);
    }
    stacker::maybe_grow(MIN_STACK, NEW_STACK, || {
        // SAFETY: Python was initialized.
        let is_finalizing = || unsafe { (functions.is_finalizing)() } != 0;
        let bounds = match current_bounds() {
            Some(bounds) if !is_known(bounds.0) && !is_finalizing() => bounds,
            _ => return Python::attach(f),
        };
        // SAFETY: Python is initialized.
        let is_new = unsafe { (functions.state)() }.is_null();
        let _new_state = is_new.then(|| NewState);
        let _attached = Attached::new();
        // PyO3 destroys objects when it attaches, so Python has to know the stack before.
        let _protected = Protected::new(functions, bounds, is_new);
        Python::attach(f)
    })
}
