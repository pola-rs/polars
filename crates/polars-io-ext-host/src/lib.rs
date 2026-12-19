//! Host utilities for Polars I/O plugins.

#[cfg(feature = "delta")]
pub mod delta;
mod error;
mod ffi;
mod path;
#[cfg(feature = "table-storage")]
pub mod storage;

pub use error::{IoErrorKinds, polars_to_ffi_err};
pub use ffi::{guard_future, host_log, ready, spawn_io, str_arg};
pub use path::object_path;
