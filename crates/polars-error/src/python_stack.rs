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
/// Space at the bottom of the stack kept from Python.
const RESERVED: usize = 64 << 10;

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

/// The start and size passed to Python.
type Bounds = (usize, usize);

thread_local! {
    /// What Python was told last on this thread.
    static TOLD: Cell<Option<Bounds>> = const { Cell::new(None) };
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

    fn tell(&self, (start, size): Bounds) {
        TOLD.set(Some((start, size)));
        let start = start as *mut c_void;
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
#[expect(clippy::disallowed_methods)]
pub fn attach<R>(f: impl for<'py> FnOnce(Python<'py>) -> R) -> R {
    let Some(&functions) = FUNCTIONS.get() else {
        return Python::attach(f);
    };
    let Some(red_zone) = policy::red_zone() else {
        return Python::attach(f);
    };
    stacker::maybe_grow(red_zone, NEW_STACK, || {
        let Some(bounds) = policy::bounds_to_install() else {
            return Python::attach(f);
        };
        // SAFETY: Python was initialized.
        if unsafe { (functions.is_finalizing)() } != 0 {
            return Python::attach(f);
        }
        // SAFETY: Python is initialized.
        let is_new = unsafe { (functions.state)() }.is_null();
        let _new_state = is_new.then(|| NewState);
        let _attached = Attached::new();
        // PyO3 destroys objects when it attaches, so Python has to know the stack before.
        let _protected = Protected::new(functions, bounds, is_new);
        Python::attach(f)
    })
}

pub use policy::enter;

#[cfg(all(not(miri), any(windows, all(target_os = "linux", target_env = "gnu"))))]
mod policy {
    use stacker::StackOrigin;

    use super::{Bounds, MIN_STACK, RESERVED, TOLD};

    /// Runs Polars code for Python.
    pub fn enter<R>(f: impl FnOnce() -> R) -> R {
        f()
    }

    pub(super) fn red_zone() -> Option<usize> {
        match stacker::stack_origin() {
            // Python cannot report the bounds that would have to be restored.
            StackOrigin::Unknown => None,
            StackOrigin::Grown { low, high } if high - low < MIN_STACK + RESERVED => {
                Some(MIN_STACK + RESERVED)
            },
            _ => Some(MIN_STACK),
        }
    }

    pub(super) fn bounds_to_install() -> Option<Bounds> {
        let StackOrigin::Grown { low, high } = stacker::stack_origin() else {
            return None;
        };
        let start = low + RESERVED;
        let size = high.checked_sub(start).filter(|&size| size >= MIN_STACK)?;
        let bounds = (start, size);
        (TOLD.get() != Some(bounds)).then_some(bounds)
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use crate::python_stack::NEW_STACK;

        #[test]
        fn selects_bounds_for_grown_stacks() {
            assert_eq!(stacker::stack_origin(), StackOrigin::Native);
            assert_eq!(red_zone(), Some(MIN_STACK));
            assert_eq!(bounds_to_install(), None);

            stacker::grow(288 << 10, || {
                let origin = stacker::stack_origin();
                let StackOrigin::Grown { low, high } = origin else {
                    panic!("expected stacker to report the current grown stack");
                };
                // Page rounding and Windows stack reservations can change the usable size.
                let needs_growth = high - low < MIN_STACK + RESERVED;
                let check_nested_stack = || {
                    let StackOrigin::Grown {
                        low: active_low,
                        high: active_high,
                    } = stacker::stack_origin()
                    else {
                        panic!("expected stacker to report the active grown stack");
                    };
                    assert_ne!(active_low, low);
                    assert_eq!(red_zone(), Some(MIN_STACK));
                    assert_eq!(
                        bounds_to_install(),
                        Some((active_low + RESERVED, active_high - active_low - RESERVED))
                    );
                };

                if needs_growth {
                    assert_eq!(red_zone(), Some(MIN_STACK + RESERVED));
                    assert_eq!(bounds_to_install(), None);
                    stacker::maybe_grow(red_zone().unwrap(), NEW_STACK, check_nested_stack);
                } else {
                    assert_eq!(red_zone(), Some(MIN_STACK));
                    assert_eq!(
                        bounds_to_install(),
                        Some((low + RESERVED, high - low - RESERVED))
                    );
                    stacker::grow(NEW_STACK, check_nested_stack);
                }
                assert_eq!(stacker::stack_origin(), origin);
            });

            assert_eq!(stacker::stack_origin(), StackOrigin::Native);
            assert_eq!(bounds_to_install(), None);
        }
    }
}

#[cfg(not(all(not(miri), any(windows, all(target_os = "linux", target_env = "gnu")))))]
mod policy {
    use std::cell::Cell;

    use super::{Bounds, MIN_STACK, RESERVED, TOLD};

    /// Two estimates of the end of one stack differ less than this.
    const TOLERANCE: usize = 4 << 10;

    /// The stack on which Python called Polars. Python knows it.
    #[derive(Clone, Copy)]
    enum Caller {
        /// The lower end, as `stacker` sees it.
        EndsAt(usize),
        /// Another library made the stack, as Ray does. It lies below that of the thread.
        Foreign,
    }

    thread_local! {
        static CALLER: Cell<Option<Caller>> = const { Cell::new(None) };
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
            (Some((start, _)), _) => start - RESERVED,
            (None, Some(Caller::EndsAt(caller))) => caller,
            _ => return false,
        };
        known.abs_diff(end) < TOLERANCE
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

    pub(super) fn red_zone() -> Option<usize> {
        // Python has no function to read the bounds, so those of another library could not be restored.
        if matches!(CALLER.get(), Some(Caller::Foreign)) || is_foreign_stack() {
            return None;
        }
        Some(MIN_STACK)
    }

    pub(super) fn bounds_to_install() -> Option<Bounds> {
        let (end, size) = current_bounds()?;
        (!is_known(end)).then(|| (end + RESERVED, size.max(MIN_STACK)))
    }
}
