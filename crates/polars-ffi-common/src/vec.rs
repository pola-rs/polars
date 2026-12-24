use std::alloc::Layout;
use std::fmt;
use std::mem::{DropGuard, ManuallyDrop};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use crate::FfiSafe;
use crate::alloc::{FfiAlloc, GLOBAL_ALLOC};

/// A `Vec<T>` that can be passed across an FFI boundary.
///
/// `ptr` is non-null and aligned, and the first `len` of its `capacity` elements are initialized.
/// `alloc` is defined by the library that created the buffer. If `capacity * size_of::<T>()` is not
/// 0, `ptr` is an allocation of that many bytes aligned to `align_of::<T>()`, made with `alloc`;
/// otherwise nothing is allocated.
#[repr(C)]
pub struct FfiVec<T: FfiSafe> {
    ptr: NonNull<T>,
    len: usize,
    capacity: usize,
    alloc: &'static FfiAlloc,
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
        if uses_global_alloc(&self) {
            let this = ManuallyDrop::new(self);
            return unsafe { Vec::from_raw_parts(this.ptr.as_ptr(), this.len, this.capacity) };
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

/// Whether this library allocated the buffer of `vec`, so that `into_vec` can reuse it.
pub fn uses_global_alloc<T: FfiSafe>(vec: &FfiVec<T>) -> bool {
    std::ptr::eq(vec.alloc, &GLOBAL_ALLOC)
}

impl<T: FfiSafe> From<Vec<T>> for FfiVec<T> {
    fn from(vec: Vec<T>) -> Self {
        let (ptr, len, capacity) = vec.into_raw_parts();
        Self {
            ptr: unsafe { NonNull::new_unchecked(ptr) },
            len,
            capacity,
            alloc: &GLOBAL_ALLOC,
        }
    }
}

impl<T: FfiSafe> Drop for FfiVec<T> {
    fn drop(&mut self) {
        let elements: *mut [T] = &mut **self;
        self.len = 0;
        // Frees the buffer, also if dropping an element panics.
        let _dealloc = DropGuard::new(self, |this| {
            let layout = Layout::array::<T>(this.capacity).unwrap();
            if layout.size() != 0 {
                let ptr = this.ptr.as_ptr().cast();
                unsafe { (this.alloc.dealloc)(ptr, layout.size(), layout.align()) }
            }
        });
        unsafe { elements.drop_in_place() }
    }
}

impl<T: FfiSafe> Deref for FfiVec<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: FfiSafe> DerefMut for FfiVec<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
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
