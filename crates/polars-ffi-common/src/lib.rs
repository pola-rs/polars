//! Types shared by the FFI contracts of Polars. Nothing in this crate depends on Polars.
//!
//! The layout and meaning of a released type never change: a different layout is a new type.
//! Contracts that use these types rely on this.

mod alloc;
mod arc;
mod buffer;
mod future;
mod option;
mod result;
mod slice;
mod string;
mod unwind;
mod vec;
mod waker;

use std::mem::{ManuallyDrop, MaybeUninit};
use std::num::NonZero;
use std::ptr::NonNull;
use std::sync::atomic::{
    AtomicBool, AtomicI8, AtomicI16, AtomicI32, AtomicI64, AtomicPtr, AtomicU8, AtomicU16,
    AtomicU32, AtomicU64,
};

pub use arc::{FfiArc, FfiWeak};
pub use buffer::FfiBuffer;
pub use future::FfiFuture;
pub use option::FfiOption;
pub use result::FfiResult;
pub use slice::{FfiSlice, FfiSliceMut};
pub use string::{FfiStr, FfiString};
pub use unwind::FfiUnwind;
pub use vec::FfiVec;

/// Marker trait indicating a type is FFI-safe.
///
/// # Safety
///
/// The type must have a stable representation, and be correct to drop on either side of the
/// boundary: plain data, or a type that frees its resources through callbacks of the side that
/// created it.
pub unsafe trait FfiSafe {}

// Primitives.
unsafe impl FfiSafe for () {}
unsafe impl FfiSafe for bool {}
unsafe impl FfiSafe for char {}
unsafe impl FfiSafe for u8 {}
unsafe impl FfiSafe for u16 {}
unsafe impl FfiSafe for u32 {}
unsafe impl FfiSafe for u64 {}
unsafe impl FfiSafe for u128 {}
unsafe impl FfiSafe for usize {}
unsafe impl FfiSafe for i8 {}
unsafe impl FfiSafe for i16 {}
unsafe impl FfiSafe for i32 {}
unsafe impl FfiSafe for i64 {}
unsafe impl FfiSafe for i128 {}
unsafe impl FfiSafe for f32 {}
unsafe impl FfiSafe for f64 {}
unsafe impl FfiSafe for NonZero<u8> {}
unsafe impl FfiSafe for NonZero<u16> {}
unsafe impl FfiSafe for NonZero<u32> {}
unsafe impl FfiSafe for NonZero<u64> {}
unsafe impl FfiSafe for NonZero<u128> {}
unsafe impl FfiSafe for NonZero<i8> {}
unsafe impl FfiSafe for NonZero<i16> {}
unsafe impl FfiSafe for NonZero<i32> {}
unsafe impl FfiSafe for NonZero<i64> {}
unsafe impl FfiSafe for NonZero<i128> {}

// Atomics.
unsafe impl FfiSafe for AtomicBool {}
unsafe impl FfiSafe for AtomicU8 {}
unsafe impl FfiSafe for AtomicU16 {}
unsafe impl FfiSafe for AtomicU32 {}
unsafe impl FfiSafe for AtomicU64 {}
unsafe impl FfiSafe for AtomicI8 {}
unsafe impl FfiSafe for AtomicI16 {}
unsafe impl FfiSafe for AtomicI32 {}
unsafe impl FfiSafe for AtomicI64 {}

// Types that are FFI-safe if `T` is.
unsafe impl<T: FfiSafe, const N: usize> FfiSafe for [T; N] {}
unsafe impl<T: FfiSafe> FfiSafe for &T {}
unsafe impl<T: FfiSafe> FfiSafe for &mut T {}
unsafe impl<T: FfiSafe> FfiSafe for Option<&T> {}
unsafe impl<T: FfiSafe> FfiSafe for Option<&mut T> {}
unsafe impl<T: FfiSafe> FfiSafe for *const T {}
unsafe impl<T: FfiSafe> FfiSafe for *mut T {}
unsafe impl<T: FfiSafe> FfiSafe for NonNull<T> {}
unsafe impl<T: FfiSafe> FfiSafe for Option<NonNull<T>> {}
unsafe impl<T: FfiSafe> FfiSafe for AtomicPtr<T> {}
unsafe impl<T: FfiSafe> FfiSafe for MaybeUninit<T> {}
unsafe impl<T: FfiSafe> FfiSafe for ManuallyDrop<T> {}
