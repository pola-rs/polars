use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::any::Any;
use std::fmt;
use std::mem::{ManuallyDrop, MaybeUninit};
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};

use crate::FfiSafe;

/// The result of a call that may have panicked. Wrap the body of an `extern "C"` function in
/// [`FfiUnwind::catch`], and call [`FfiUnwind::unwrap`] on its result on the other side.
///
/// If `panic` is null, `value` holds the result. Otherwise `value` is uninitialized, and `panic` is
/// 1 for an opaque panic, whose payload is not a string (2 and 3 are reserved), or points to a
/// `Panic` followed by its message, `len` bytes of UTF-8. `drop(panic)` frees the `Panic` and may
/// be called from any thread. Bit 0 of `flags` marks a new panic: one not reported yet, for example
/// from C, which the receiver raises as a new panic instead of continuing the unwind. The other
/// bits are 0.
#[must_use]
#[repr(C)]
pub struct FfiUnwind<T: FfiSafe> {
    panic: *mut Panic,
    value: MaybeUninit<T>,
}

#[repr(C)]
struct Panic {
    drop: unsafe extern "C" fn(*mut Panic),
    len: u64,
    flags: u64,
}

const NEW_PANIC: u64 = 1;

const OPAQUE_PANIC: *mut Panic = std::ptr::without_provenance_mut(1);

/// Values of `panic` up to this one are not pointers.
const MAX_SENTINEL: usize = 3;

fn panic_layout(len: usize) -> Layout {
    let message = Layout::array::<u8>(len).unwrap();
    Layout::new::<Panic>().extend(message).unwrap().0
}

fn alloc_panic(message: &str, new: bool) -> *mut Panic {
    let layout = panic_layout(message.len());
    unsafe {
        let panic = alloc(layout).cast::<Panic>();
        if panic.is_null() {
            handle_alloc_error(layout);
        }
        panic.write(Panic {
            drop: drop_panic,
            len: u64::try_from(message.len()).unwrap(),
            flags: if new { NEW_PANIC } else { 0 },
        });
        let bytes = panic.add(1).cast::<u8>();
        bytes.copy_from_nonoverlapping(message.as_ptr(), message.len());
        panic
    }
}

unsafe extern "C" fn drop_panic(panic: *mut Panic) {
    unsafe {
        let len = usize::try_from((*panic).len).unwrap();
        dealloc(panic.cast(), panic_layout(len));
    }
}

// A `Panic` is plain data that may be freed from any thread.
unsafe impl<T: FfiSafe + Send> Send for FfiUnwind<T> {}
unsafe impl<T: FfiSafe + Sync> Sync for FfiUnwind<T> {}
unsafe impl<T: FfiSafe> FfiSafe for FfiUnwind<T> {}

impl<T: FfiSafe> FfiUnwind<T> {
    /// Calls `f`, catching a panic.
    pub fn catch(f: impl FnOnce() -> T) -> Self {
        match catch_unwind(AssertUnwindSafe(f)) {
            Ok(value) => Self::ok(value),
            Err(payload) => Self::from_panic(payload),
        }
    }

    pub fn ok(value: T) -> Self {
        Self {
            panic: std::ptr::null_mut(),
            value: MaybeUninit::new(value),
        }
    }

    /// A panic caught with [`catch_unwind`], which the other side continues. Its message is the
    /// payload if that is a string.
    pub fn from_panic(payload: Box<dyn Any + Send>) -> Self {
        let message = match payload.downcast_ref::<String>() {
            Some(message) => Some(message.as_str()),
            None => payload.downcast_ref::<&'static str>().copied(),
        };
        Self {
            panic: message.map_or(OPAQUE_PANIC, |message| alloc_panic(message, false)),
            value: MaybeUninit::uninit(),
        }
    }

    /// A new panic with the given message, which the other side raises.
    pub fn new_panic(message: &str) -> Self {
        Self {
            panic: alloc_panic(message, true),
            value: MaybeUninit::uninit(),
        }
    }

    /// The value, or the panic's message and whether the panic is new, if it has a message.
    fn as_result(&self) -> Result<&T, Option<(&str, bool)>> {
        if self.panic.is_null() {
            Ok(unsafe { self.value.assume_init_ref() })
        } else if self.panic.addr() <= MAX_SENTINEL {
            Err(None)
        } else {
            unsafe {
                let len = usize::try_from((*self.panic).len).unwrap();
                let bytes = std::slice::from_raw_parts(self.panic.add(1).cast::<u8>(), len);
                let message = std::str::from_utf8_unchecked(bytes);
                Err(Some((message, ((*self.panic).flags & NEW_PANIC) != 0)))
            }
        }
    }

    /// Returns the value, or the panic's message if it has one.
    pub fn into_result(self) -> Result<T, Option<String>> {
        match self.as_result() {
            Ok(_) => Ok(unsafe { ManuallyDrop::new(self).value.assume_init_read() }),
            Err(panic) => Err(panic.map(|(message, _)| String::from(message))),
        }
    }

    /// Returns the value, or raises the panic on this side.
    #[track_caller]
    pub fn unwrap(self) -> T {
        match self.as_result() {
            Ok(_) => unsafe { ManuallyDrop::new(self).value.assume_init_read() },
            Err(Some((message, true))) => panic!("{message}"),
            Err(Some((message, false))) => resume_unwind(Box::new(String::from(message))),
            Err(None) => resume_unwind(Box::new(
                "a panic with a payload that is not a string crossed an FFI boundary",
            )),
        }
    }
}

impl<T: FfiSafe> Drop for FfiUnwind<T> {
    fn drop(&mut self) {
        if self.panic.is_null() {
            unsafe { self.value.assume_init_drop() }
        } else if self.panic.addr() > MAX_SENTINEL {
            unsafe { ((*self.panic).drop)(self.panic) }
        }
    }
}

impl<T: FfiSafe + fmt::Debug> fmt::Debug for FfiUnwind<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.as_result() {
            Ok(value) => f.debug_tuple("Ok").field(value).finish(),
            Err(Some((message, false))) => f.debug_tuple("Panic").field(&message).finish(),
            Err(Some((message, true))) => f.debug_tuple("NewPanic").field(&message).finish(),
            Err(None) => f.write_str("OpaquePanic"),
        }
    }
}
