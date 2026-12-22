use std::cell::UnsafeCell;
use std::mem::ManuallyDrop;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::{AcqRel, Acquire, Release};
use std::task::{RawWaker, RawWakerVTable, Waker};

/// A `Waker` that can be passed across an FFI boundary.
///
/// `data` and `rust_vtable` are the parts of the `RawWaker` it was created from. The functions in
/// `ffi_vtable` are defined by the library that created it. Each takes `(data, rust_vtable)` and
/// does what the `Waker` method with the same name does: `clone` returns a new `FfiWaker`, and
/// `wake` and `drop` consume this one. They may be called from any thread, at the same time. Two
/// wakers with the same `data` and `rust_vtable` must wake the same task.
#[repr(C)]
pub struct FfiWaker {
    data: *const (),
    rust_vtable: *const (),
    ffi_vtable: &'static FfiWakerVTable,
}

#[repr(C)]
struct FfiWakerVTable {
    clone: unsafe extern "C" fn(data: *const (), rust_vtable: *const ()) -> FfiWaker,
    wake: unsafe extern "C" fn(data: *const (), rust_vtable: *const ()),
    wake_by_ref: unsafe extern "C" fn(data: *const (), rust_vtable: *const ()),
    drop: unsafe extern "C" fn(data: *const (), rust_vtable: *const ()),
}

// Wakers are Send + Sync.
unsafe impl Send for FfiWaker {}
unsafe impl Sync for FfiWaker {}

impl From<Waker> for FfiWaker {
    fn from(waker: Waker) -> Self {
        let waker = ManuallyDrop::new(waker);
        unsafe { Self::from_parts(&waker) }
    }
}

impl FfiWaker {
    pub fn with_borrowed<R>(waker: &Waker, f: impl FnOnce(&FfiWaker) -> R) -> R {
        f(&ManuallyDrop::new(unsafe { Self::from_parts(waker) }))
    }

    /// # Safety
    /// The result shares ownership with `waker`: only one of the two may be dropped or woken by
    /// value.
    unsafe fn from_parts(waker: &Waker) -> Self {
        Self {
            data: waker.data(),
            rust_vtable: (waker.vtable() as *const RawWakerVTable).cast(),
            ffi_vtable: &LOCAL_VTABLE,
        }
    }

    pub fn will_wake(&self, other: &Self) -> bool {
        self.data == other.data && self.rust_vtable == other.rust_vtable
    }

    pub fn wake(self) {
        let this = ManuallyDrop::new(self);
        unsafe { (this.ffi_vtable.wake)(this.data, this.rust_vtable) }
    }

    pub fn wake_by_ref(&self) {
        unsafe { (self.ffi_vtable.wake_by_ref)(self.data, self.rust_vtable) }
    }
}

impl Clone for FfiWaker {
    fn clone(&self) -> Self {
        unsafe { (self.ffi_vtable.clone)(self.data, self.rust_vtable) }
    }
}

impl Drop for FfiWaker {
    fn drop(&mut self) {
        unsafe { (self.ffi_vtable.drop)(self.data, self.rust_vtable) }
    }
}

/// The functions behind every `FfiWaker` created by this copy of the crate.
static LOCAL_VTABLE: FfiWakerVTable = FfiWakerVTable {
    clone: local_clone,
    wake: local_wake,
    wake_by_ref: local_wake_by_ref,
    drop: local_drop,
};

unsafe fn local_waker(data: *const (), rust_vtable: *const ()) -> Waker {
    unsafe { Waker::from_raw(RawWaker::new(data, &*rust_vtable.cast::<RawWakerVTable>())) }
}

unsafe extern "C" fn local_clone(data: *const (), rust_vtable: *const ()) -> FfiWaker {
    let waker = ManuallyDrop::new(unsafe { local_waker(data, rust_vtable) });
    FfiWaker::from(Waker::clone(&waker))
}

unsafe extern "C" fn local_wake(data: *const (), rust_vtable: *const ()) {
    unsafe { local_waker(data, rust_vtable) }.wake()
}

unsafe extern "C" fn local_wake_by_ref(data: *const (), rust_vtable: *const ()) {
    ManuallyDrop::new(unsafe { local_waker(data, rust_vtable) }).wake_by_ref()
}

unsafe extern "C" fn local_drop(data: *const (), rust_vtable: *const ()) {
    drop(unsafe { local_waker(data, rust_vtable) })
}

/// Similar to `atomic_waker::AtomicWaker`, storing an `FfiWaker`. Note that
/// AtomicFfiWaker itself isn't FFI-safe.
pub struct AtomicFfiWaker {
    state: AtomicUsize,
    waker: UnsafeCell<Option<FfiWaker>>,
}

const WAITING: usize = 0;
const REGISTERING: usize = 0b01;
const WAKING: usize = 0b10;

// `waker` is only accessed by the thread that moved `state` away from `WAITING`.
unsafe impl Sync for AtomicFfiWaker {}

impl AtomicFfiWaker {
    pub const fn new() -> Self {
        Self {
            state: AtomicUsize::new(WAITING),
            waker: UnsafeCell::new(None),
        }
    }

    /// Must not be called concurrently with itself.
    pub fn register(&self, waker: &FfiWaker) {
        match self
            .state
            .compare_exchange(WAITING, REGISTERING, Acquire, Acquire)
            .unwrap_or_else(|state| state)
        {
            WAITING => unsafe {
                match &*self.waker.get() {
                    Some(old) if old.will_wake(waker) => {},
                    _ => *self.waker.get() = Some(waker.clone()),
                }
                if let Err(state) =
                    self.state
                        .compare_exchange(REGISTERING, WAITING, AcqRel, Acquire)
                {
                    // A concurrent `take` left its wake to us.
                    debug_assert_eq!(state, REGISTERING | WAKING);
                    let waker = (*self.waker.get()).take().unwrap();
                    self.state.swap(WAITING, AcqRel);
                    waker.wake();
                }
            },
            // The previous waker is being woken: wake the new one instead of storing it, so the
            // poller polls again and registers anew.
            WAKING => waker.wake_by_ref(),
            // A concurrent `register`: memory safe, but one of the two wakers is lost.
            state => debug_assert!(state == REGISTERING || state == REGISTERING | WAKING),
        }
    }

    pub fn wake(&self) {
        if let Some(waker) = self.take() {
            waker.wake();
        }
    }

    pub fn take(&self) -> Option<FfiWaker> {
        match self.state.fetch_or(WAKING, AcqRel) {
            WAITING => {
                let waker = unsafe { (*self.waker.get()).take() };
                let state = self.state.swap(WAITING, Release);
                debug_assert_eq!(state, WAKING);
                waker
            },
            // A concurrent `register` or `take` handles the wake.
            _ => None,
        }
    }
}
