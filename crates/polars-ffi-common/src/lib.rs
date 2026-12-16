//! Types shared by the FFI contracts of Polars. Nothing in this crate depends on Polars.
//!
//! The layout and meaning of a released type never change: a different layout is a new type.
//! Contracts that use these types rely on this.

mod future;
mod option;
mod result;
mod slice;
mod string;
mod unwind;
mod vec;
mod waker;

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

unsafe impl FfiSafe for () {}
unsafe impl FfiSafe for bool {}
unsafe impl FfiSafe for u8 {}
unsafe impl FfiSafe for u16 {}
unsafe impl FfiSafe for u32 {}
unsafe impl FfiSafe for u64 {}
unsafe impl FfiSafe for u128 {}
unsafe impl FfiSafe for i8 {}
unsafe impl FfiSafe for i16 {}
unsafe impl FfiSafe for i32 {}
unsafe impl FfiSafe for i64 {}
unsafe impl FfiSafe for i128 {}
unsafe impl FfiSafe for f32 {}
unsafe impl FfiSafe for f64 {}
unsafe impl<T: FfiSafe, const N: usize> FfiSafe for [T; N] {}
unsafe impl<T: FfiSafe> FfiSafe for &T {}
unsafe impl<T: FfiSafe> FfiSafe for &mut T {}
