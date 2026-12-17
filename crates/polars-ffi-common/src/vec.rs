use std::alloc::Layout;
use std::fmt;
use std::mem::{DropGuard, ManuallyDrop};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use crate::FfiSafe;

/// A `Vec<T>` that can be passed across an FFI boundary.
///
/// `ptr` is non-null and aligned, and the first `len` of its `capacity` elements are initialized.
/// `realloc(vec, capacity)` resizes the buffer to exactly `capacity` using the allocator that
/// created it, freeing it at 0. It never drops elements, may be called from any thread, and
/// returns 0 on success, or non-zero with `vec` unchanged on failure or if `capacity < len`.
#[repr(C)]
pub struct FfiVec<T: FfiSafe> {
    ptr: NonNull<T>,
    len: u64,
    capacity: u64,
    realloc: unsafe extern "C" fn(vec: *mut FfiVec<T>, capacity: u64) -> u8,
}

unsafe impl<T: FfiSafe + Send> Send for FfiVec<T> {}
unsafe impl<T: FfiSafe + Sync> Sync for FfiVec<T> {}
unsafe impl<T: FfiSafe> FfiSafe for FfiVec<T> {}

impl<T: FfiSafe> FfiVec<T> {
    pub fn new() -> Self {
        Self::from(Vec::new())
    }

    /// Moves the elements into a `Vec` allocated by this side, reusing the buffer if this side
    /// allocated it.
    pub fn into_vec(mut self) -> Vec<T> {
        let local: unsafe extern "C" fn(*mut FfiVec<T>, u64) -> u8 = realloc_vec::<T>;
        if std::ptr::fn_addr_eq(self.realloc, local) {
            let this = ManuallyDrop::new(self);
            let capacity = usize::try_from(this.capacity).unwrap();
            return unsafe { Vec::from_raw_parts(this.ptr.as_ptr(), this.len(), capacity) };
        }
        let len = self.len();
        let mut vec = Vec::<T>::with_capacity(len);
        unsafe {
            vec.as_mut_ptr()
                .copy_from_nonoverlapping(self.ptr.as_ptr(), len);
            vec.set_len(len);
        }
        self.len = 0;
        vec
    }
}

impl<T: FfiSafe> From<Vec<T>> for FfiVec<T> {
    fn from(vec: Vec<T>) -> Self {
        let (ptr, len, capacity) = vec.into_raw_parts();
        Self {
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            len: u64::try_from(len).unwrap(),
            capacity: u64::try_from(capacity).unwrap(),
            realloc: realloc_vec::<T>,
        }
    }
}

unsafe extern "C" fn realloc_vec<T: FfiSafe>(vec: *mut FfiVec<T>, capacity: u64) -> u8 {
    let vec = unsafe { &mut *vec };
    let Ok(new_capacity) = usize::try_from(capacity) else {
        return 1;
    };
    let Ok(new_layout) = Layout::array::<T>(new_capacity) else {
        return 1;
    };
    if new_capacity < vec.len() {
        return 1;
    }
    let old_layout = Layout::array::<T>(usize::try_from(vec.capacity).unwrap()).unwrap();
    let old_ptr = vec.ptr.as_ptr().cast::<u8>();
    let new_ptr = unsafe {
        if new_layout.size() == 0 {
            if old_layout.size() != 0 {
                std::alloc::dealloc(old_ptr, old_layout);
            }
            NonNull::<T>::dangling().as_ptr().cast::<u8>()
        } else if old_layout.size() == 0 {
            std::alloc::alloc(new_layout)
        } else {
            std::alloc::realloc(old_ptr, old_layout, new_layout.size())
        }
    };
    let Some(new_ptr) = NonNull::new(new_ptr) else {
        return 1;
    };
    vec.ptr = new_ptr.cast();
    vec.capacity = capacity;
    0
}

impl<T: FfiSafe> Drop for FfiVec<T> {
    fn drop(&mut self) {
        let elements: *mut [T] = &mut **self;
        self.len = 0;
        // Frees the buffer, also if dropping an element panics.
        let _free = DropGuard::new(self, |this| unsafe {
            (this.realloc)(this, 0);
        });
        unsafe { elements.drop_in_place() }
    }
}

impl<T: FfiSafe> Deref for FfiVec<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), usize::try_from(self.len).unwrap()) }
    }
}

impl<T: FfiSafe> DerefMut for FfiVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr(), usize::try_from(self.len).unwrap())
        }
    }
}

impl<T: FfiSafe> Default for FfiVec<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: FfiSafe + Clone> Clone for FfiVec<T> {
    fn clone(&self) -> Self {
        Self::from(self.to_vec())
    }
}

impl<T: FfiSafe + fmt::Debug> fmt::Debug for FfiVec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}
