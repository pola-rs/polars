use std::fmt;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

use crate::FfiSafe;

/// A `&'a [T]` that can be passed across an FFI boundary.
#[repr(C)]
pub struct FfiSlice<'a, T: FfiSafe> {
    ptr: NonNull<T>,
    len: u64,
    _borrow: PhantomData<&'a [T]>,
}

/// A `&'a mut [T]` that can be passed across an FFI boundary.
#[repr(C)]
pub struct FfiSliceMut<'a, T: FfiSafe> {
    ptr: NonNull<T>,
    len: u64,
    _borrow: PhantomData<&'a mut [T]>,
}

// The same as for `&[T]` and `&mut [T]`.
unsafe impl<T: FfiSafe + Sync> Send for FfiSlice<'_, T> {}
unsafe impl<T: FfiSafe + Sync> Sync for FfiSlice<'_, T> {}
unsafe impl<T: FfiSafe + Send> Send for FfiSliceMut<'_, T> {}
unsafe impl<T: FfiSafe + Sync> Sync for FfiSliceMut<'_, T> {}

unsafe impl<T: FfiSafe> FfiSafe for FfiSlice<'_, T> {}
unsafe impl<T: FfiSafe> FfiSafe for FfiSliceMut<'_, T> {}

impl<'a, T: FfiSafe> From<&'a [T]> for FfiSlice<'a, T> {
    fn from(slice: &'a [T]) -> Self {
        Self {
            ptr: NonNull::from(slice).cast(),
            len: u64::try_from(slice.len()).unwrap(),
            _borrow: PhantomData,
        }
    }
}

impl<'a, T: FfiSafe> From<FfiSlice<'a, T>> for &'a [T] {
    fn from(slice: FfiSlice<'a, T>) -> Self {
        unsafe {
            std::slice::from_raw_parts(slice.ptr.as_ptr(), usize::try_from(slice.len).unwrap())
        }
    }
}

impl<'a, T: FfiSafe> From<&'a mut [T]> for FfiSliceMut<'a, T> {
    fn from(slice: &'a mut [T]) -> Self {
        Self {
            len: u64::try_from(slice.len()).unwrap(),
            ptr: NonNull::from(slice).cast(),
            _borrow: PhantomData,
        }
    }
}

impl<'a, T: FfiSafe> From<FfiSliceMut<'a, T>> for &'a mut [T] {
    fn from(slice: FfiSliceMut<'a, T>) -> Self {
        unsafe {
            std::slice::from_raw_parts_mut(slice.ptr.as_ptr(), usize::try_from(slice.len).unwrap())
        }
    }
}

impl<T: FfiSafe> Default for FfiSlice<'_, T> {
    fn default() -> Self {
        Self::from(<&[T]>::default())
    }
}

impl<T: FfiSafe> Default for FfiSliceMut<'_, T> {
    fn default() -> Self {
        Self::from(<&mut [T]>::default())
    }
}

impl<T: FfiSafe> Clone for FfiSlice<'_, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: FfiSafe> Copy for FfiSlice<'_, T> {}

impl<T: FfiSafe> Deref for FfiSlice<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        <&[T]>::from(*self)
    }
}

impl<T: FfiSafe> Deref for FfiSliceMut<'_, T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), usize::try_from(self.len).unwrap()) }
    }
}

impl<T: FfiSafe> DerefMut for FfiSliceMut<'_, T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe {
            std::slice::from_raw_parts_mut(self.ptr.as_ptr(), usize::try_from(self.len).unwrap())
        }
    }
}

impl<T: FfiSafe + fmt::Debug> fmt::Debug for FfiSlice<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}

impl<T: FfiSafe + fmt::Debug> fmt::Debug for FfiSliceMut<'_, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}
