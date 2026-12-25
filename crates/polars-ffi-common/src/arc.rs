use std::alloc::{Layout, alloc, dealloc, handle_alloc_error};
use std::fmt;
use std::num::NonZero;
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
use std::sync::atomic::{AtomicU64, fence};

use crate::FfiSafe;

/// An `Arc<T>` that can be passed across an FFI boundary.
///
/// `ptr` points to the value, which is preceded by an `ArcHeader`.
#[repr(transparent)]
pub struct FfiArc<T: FfiSafe> {
    ptr: NonNull<T>,
}

/// A `Weak<T>` for an [`FfiArc`], laid out like it. A `ptr` with all bits set is an `FfiWeak` without
/// a value, from [`FfiWeak::new`].
#[repr(transparent)]
pub struct FfiWeak<T: FfiSafe> {
    ptr: NonNull<T>,
}

/// Stored immediately before the value. Both sides update the counts directly, as `Arc` does.
/// `strong` is split in three:
/// - Bits 0 to 47 count the `FfiArc`s. Either side aborts if this count exceeds 2^47.
/// - Bits 48 to 61 are reserved for counting unique references to parts of the value. An `FfiWeak`
///   cannot upgrade while any is set.
/// - Bits 62 and 63 are reserved for flags, which may only carry information that is safe to
///   ignore. Updating the counts never changes them.
///
/// Whoever brings bits 0 to 61 of `strong` to zero drops the value. `weak` counts the `FfiWeak`s,
/// plus one that is released after the value is dropped. To check that an `FfiArc` is the only
/// reference, `weak` is briefly changed from 1 to `u64::MAX`, and new `FfiWeak`s wait while it is.
#[repr(C)]
struct ArcHeader {
    strong: AtomicU64,
    weak: AtomicU64,
    /// Frees the allocation once the weak count reaches 0. It only deallocates: it never reads or
    /// drops the value, which may also have been moved out or never initialized. Defined by the
    /// library that created the value, and may be called from any thread.
    free: unsafe extern "C" fn(value: *mut ()),
}

const MAX_WEAK: u64 = u64::MAX >> 1;
const MAX_SHARED: u64 = 1 << 47;
const SHARED_MASK: u64 = (1 << 48) - 1;
const FLAGS_MASK: u64 = 0b11 << 62;
const UNIQUE_MASK: u64 = !(SHARED_MASK | FLAGS_MASK);
const WEAK_LOCKED: u64 = u64::MAX;

// Like `Arc<T>` and `Weak<T>`.
unsafe impl<T: FfiSafe + Send + Sync> Send for FfiArc<T> {}
unsafe impl<T: FfiSafe + Send + Sync> Sync for FfiArc<T> {}
unsafe impl<T: FfiSafe> FfiSafe for FfiArc<T> {}
unsafe impl<T: FfiSafe + Send + Sync> Send for FfiWeak<T> {}
unsafe impl<T: FfiSafe + Send + Sync> Sync for FfiWeak<T> {}
unsafe impl<T: FfiSafe> FfiSafe for FfiWeak<T> {}
// `None` is a null pointer, as for `Option<NonNull<T>>`.
unsafe impl<T: FfiSafe> FfiSafe for Option<FfiArc<T>> {}
unsafe impl<T: FfiSafe> FfiSafe for Option<FfiWeak<T>> {}

/// The layout of the allocation, and the offset of the value in it.
fn allocation_layout<T>() -> (Layout, usize) {
    let (layout, offset) = Layout::new::<ArcHeader>()
        .extend(Layout::new::<T>())
        .unwrap();
    (layout.pad_to_align(), offset)
}

fn header<T>(ptr: &NonNull<T>) -> &ArcHeader {
    unsafe { &*ptr.as_ptr().cast::<ArcHeader>().sub(1) }
}

unsafe extern "C" fn free_allocation<T>(value: *mut ()) {
    let (layout, offset) = allocation_layout::<T>();
    unsafe { dealloc(value.cast::<u8>().sub(offset), layout) }
}

impl<T: FfiSafe> FfiArc<T> {
    pub fn new(value: T) -> Self {
        let (layout, offset) = allocation_layout::<T>();
        unsafe {
            let allocation = alloc(layout);
            if allocation.is_null() {
                handle_alloc_error(layout);
            }
            let ptr = allocation.add(offset).cast::<T>();
            ptr.cast::<ArcHeader>().sub(1).write(ArcHeader {
                strong: AtomicU64::new(1),
                weak: AtomicU64::new(1),
                free: free_allocation::<T>,
            });
            ptr.write(value);
            Self {
                ptr: NonNull::new_unchecked(ptr),
            }
        }
    }

    pub fn downgrade(this: &Self) -> FfiWeak<T> {
        let weak = &header(&this.ptr).weak;
        let mut count = weak.load(Relaxed);
        loop {
            if count == WEAK_LOCKED {
                std::hint::spin_loop();
                count = weak.load(Relaxed);
                continue;
            }
            if count > MAX_WEAK {
                std::process::abort();
            }
            match weak.compare_exchange_weak(count, count + 1, Acquire, Relaxed) {
                Ok(_) => return FfiWeak { ptr: this.ptr },
                Err(current) => count = current,
            }
        }
    }

    /// Returns a mutable reference to the value if no other `FfiArc` or `FfiWeak` points to it.
    pub fn get_mut(this: &mut Self) -> Option<&mut T> {
        let header = header(&this.ptr);
        // Locks out new `FfiWeak`s while checking that this is the only `FfiArc`.
        header
            .weak
            .compare_exchange(1, WEAK_LOCKED, Acquire, Relaxed)
            .ok()?;
        let unique = (header.strong.load(Acquire) & !FLAGS_MASK) == 1;
        header.weak.store(1, Release);
        unique.then(|| unsafe { &mut *this.ptr.as_ptr() })
    }
}

impl<T: FfiSafe> FfiWeak<T> {
    /// An `FfiWeak` that never upgrades, without allocating.
    pub const fn new() -> Self {
        Self {
            ptr: NonNull::without_provenance(NonZero::<usize>::MAX),
        }
    }

    fn header(&self) -> Option<&ArcHeader> {
        (self.ptr.addr() != NonZero::<usize>::MAX).then(|| header(&self.ptr))
    }

    /// Returns `None` if there is no value, or while parts of it are uniquely referenced.
    pub fn upgrade(&self) -> Option<FfiArc<T>> {
        let strong = &self.header()?.strong;
        let mut count = strong.load(Relaxed);
        loop {
            let shared = count & SHARED_MASK;
            if shared == 0 || (count & UNIQUE_MASK) != 0 {
                return None;
            }
            if shared > MAX_SHARED {
                std::process::abort();
            }
            match strong.compare_exchange_weak(count, count + 1, Acquire, Relaxed) {
                Ok(_) => return Some(FfiArc { ptr: self.ptr }),
                Err(current) => count = current,
            }
        }
    }
}

impl<T: FfiSafe> Clone for FfiArc<T> {
    fn clone(&self) -> Self {
        if (header(&self.ptr).strong.fetch_add(1, Relaxed) & SHARED_MASK) > MAX_SHARED {
            std::process::abort();
        }
        Self { ptr: self.ptr }
    }
}

impl<T: FfiSafe> Clone for FfiWeak<T> {
    fn clone(&self) -> Self {
        if let Some(header) = self.header() {
            if header.weak.fetch_add(1, Relaxed) > MAX_WEAK {
                std::process::abort();
            }
        }
        Self { ptr: self.ptr }
    }
}

impl<T: FfiSafe> Drop for FfiArc<T> {
    fn drop(&mut self) {
        let header = header(&self.ptr);
        if (header.strong.fetch_sub(1, Release) & !FLAGS_MASK) != 1 {
            return;
        }
        fence(Acquire);
        // Releases the weak reference held by the `FfiArc`s, also if dropping the value panics.
        let _weak = FfiWeak { ptr: self.ptr };
        unsafe { self.ptr.as_ptr().drop_in_place() }
    }
}

impl<T: FfiSafe> Drop for FfiWeak<T> {
    fn drop(&mut self) {
        let Some(header) = self.header() else {
            return;
        };
        if header.weak.fetch_sub(1, Release) != 1 {
            return;
        }
        fence(Acquire);
        unsafe { (header.free)(self.ptr.as_ptr().cast()) }
    }
}

impl<T: FfiSafe> Default for FfiWeak<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: FfiSafe> Deref for FfiArc<T> {
    type Target = T;

    fn deref(&self) -> &T {
        unsafe { self.ptr.as_ref() }
    }
}

impl<T: FfiSafe + fmt::Debug> fmt::Debug for FfiArc<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}
