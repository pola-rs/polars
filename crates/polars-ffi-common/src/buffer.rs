use std::cell::UnsafeCell;
use std::fmt;
use std::marker::PhantomData;
use std::mem::MaybeUninit;
use std::ops::{Deref, RangeBounds};
use std::ptr::NonNull;

use crate::FfiSafe;
use crate::arc::FfiArc;
use crate::unwind::FfiUnwind;
use crate::vec::{FfiVec, uses_global_alloc};

/// A shared, read-only slice of `T` that can be passed across an FFI boundary.
///
/// `ptr` is non-null and aligned, and points to `len` initialized elements that stay valid while
/// `storage` is alive, or forever if it is null. `storage` is shared by the clones of a buffer.
#[repr(C)]
pub struct FfiBuffer<T: FfiSafe> {
    ptr: NonNull<T>,
    len: usize,
    storage: Option<FfiArc<Storage<T>>>,
}

/// Owns the elements of the buffers sharing it.
///
/// If `vtable` is null, `data` holds an `FfiVec<T>`, which any library may drop or take. Otherwise
/// `vtable` and `data` are defined by the library that created the storage, and dropping the
/// storage calls `vtable.drop`.
#[repr(C)]
struct Storage<T: FfiSafe> {
    vtable: Option<NonNull<StorageVTable>>,
    data: UnsafeCell<MaybeUninit<StorageData>>,
    _elements: PhantomData<T>,
}

/// Only read one field at a time through a raw pointer, never through a reference: another
/// library's vtable can be shorter or longer than this struct.
#[repr(C)]
struct StorageVTable {
    /// The number of functions, so that new ones can be added at the end later.
    len: u64,
    /// Drops `data`, and returns a panic from its destructor. Called once, when the last reference
    /// to the storage is dropped, and may be called from any thread.
    drop: unsafe extern "C" fn(data: *mut ()) -> FfiUnwind<()>,
}

/// Large enough for an `FfiVec<T>`.
type StorageData = [u64; 4];

// Like `Arc<[T]>`.
unsafe impl<T: FfiSafe + Send + Sync> Send for FfiBuffer<T> {}
unsafe impl<T: FfiSafe + Send + Sync> Sync for FfiBuffer<T> {}
unsafe impl<T: FfiSafe> FfiSafe for FfiBuffer<T> {}
unsafe impl<T: FfiSafe> FfiSafe for Storage<T> {}

impl<T: FfiSafe> FfiBuffer<T> {
    /// Moves `owner` into a new `Storage`, then takes the slice from it there, since the slice of an
    /// owner can point into the owner itself.
    fn with_storage<S>(
        owner: S,
        vtable: Option<&'static StorageVTable>,
        slice: impl FnOnce(&S) -> &[T],
    ) -> Self {
        assert!(fits_inline::<S>());
        let mut data = MaybeUninit::<StorageData>::uninit();
        unsafe { data.as_mut_ptr().cast::<S>().write(owner) };
        let storage = FfiArc::new(Storage {
            vtable: vtable.map(NonNull::from),
            data: UnsafeCell::new(data),
            _elements: PhantomData,
        });
        let slice = slice(unsafe { &*storage.data.get().cast::<S>() });
        Self {
            ptr: NonNull::from(slice).cast(),
            len: slice.len(),
            storage: Some(storage),
        }
    }

    /// Wraps the slice of `owner` without copying it.
    pub fn from_owner<O: AsRef<[T]> + Send + 'static>(owner: O) -> Self {
        if fits_inline::<O>() {
            Self::with_storage(owner, Some(owner_vtable::<O>()), |owner| owner.as_ref())
        } else {
            let vtable = owner_vtable::<Box<O>>();
            Self::with_storage(Box::new(owner), Some(vtable), |owner| (**owner).as_ref())
        }
    }

    pub fn from_vec(vec: Vec<T>) -> Self {
        Self::with_storage(FfiVec::from(vec), None, |vec| vec)
    }

    pub fn from_static(slice: &'static [T]) -> Self {
        Self {
            ptr: NonNull::from(slice).cast(),
            len: slice.len(),
            storage: None,
        }
    }

    /// Returns the elements in `range`, sharing the storage of this buffer.
    ///
    /// # Panics
    /// Panics if the range is out of bounds.
    #[must_use]
    pub fn sliced<R: RangeBounds<usize>>(mut self, range: R) -> Self {
        self.slice_in_place(range);
        self
    }

    /// Slices this buffer to `range`.
    ///
    /// # Panics
    /// Panics if the range is out of bounds.
    pub fn slice_in_place<R: RangeBounds<usize>>(&mut self, range: R) {
        let range = (range.start_bound().cloned(), range.end_bound().cloned());
        let slice = NonNull::from(&self[range]);
        self.ptr = slice.cast();
        self.len = slice.len();
    }

    /// Returns the elements as a `Vec` without copying them, if possible. This can only succeed if
    /// this library created the buffer with `from_vec`, nothing else shares the storage, and the
    /// buffer was not sliced from the front.
    pub fn into_vec(mut self) -> Result<Vec<T>, Self> {
        self.take_vec().ok_or(self)
    }

    /// Takes the `Vec` out of the storage for `into_vec`.
    fn take_vec(&mut self) -> Option<Vec<T>> {
        let storage = self.storage.as_mut()?;
        // Checked before `get_mut`, whose `&mut` would invalidate `ptr` if it points into `data`.
        if storage.vtable.is_some() {
            return None;
        }
        let storage = FfiArc::get_mut(storage)?;
        let vec = unsafe { &mut *storage.data.get_mut().as_mut_ptr().cast::<FfiVec<T>>() };
        if !uses_global_alloc(vec) || vec.as_ptr() != self.ptr.as_ptr() {
            return None;
        }
        let mut vec = std::mem::take(vec).into_vec();
        vec.truncate(self.len);
        Some(vec)
    }
}

impl<T: FfiSafe + Clone> FfiBuffer<T> {
    /// Returns the elements as a `Vec`, copying them if `into_vec` cannot take them.
    pub fn to_vec(self) -> Vec<T> {
        self.into_vec().unwrap_or_else(|buffer| buffer[..].to_vec())
    }
}

/// Whether an `S` can be stored in `data`.
const fn fits_inline<S>() -> bool {
    size_of::<S>() <= size_of::<StorageData>() && align_of::<S>() <= align_of::<StorageData>()
}

fn owner_vtable<S>() -> &'static StorageVTable {
    const {
        &StorageVTable {
            len: 1,
            drop: drop_data::<S>,
        }
    }
}

unsafe extern "C" fn drop_data<S>(data: *mut ()) -> FfiUnwind<()> {
    FfiUnwind::catch(|| unsafe { data.cast::<S>().drop_in_place() })
}

impl<T: FfiSafe> Drop for Storage<T> {
    fn drop(&mut self) {
        let data = self.data.get_mut().as_mut_ptr();
        match self.vtable {
            None => unsafe { data.cast::<FfiVec<T>>().drop_in_place() },
            Some(vtable) => unsafe { ((*vtable.as_ptr()).drop)(data.cast()) }.unwrap(),
        }
    }
}

impl<T: FfiSafe> Clone for FfiBuffer<T> {
    fn clone(&self) -> Self {
        Self {
            ptr: self.ptr,
            len: self.len,
            storage: self.storage.clone(),
        }
    }
}

impl<T: FfiSafe> Deref for FfiBuffer<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl<T: FfiSafe> AsRef<[T]> for FfiBuffer<T> {
    fn as_ref(&self) -> &[T] {
        self
    }
}

impl<T: FfiSafe> Default for FfiBuffer<T> {
    fn default() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            storage: None,
        }
    }
}

impl<T: FfiSafe + fmt::Debug> fmt::Debug for FfiBuffer<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        (**self).fmt(f)
    }
}
