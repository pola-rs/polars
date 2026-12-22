//! Host utilities for Polars I/O plugins.

#[cfg(feature = "delta")]
pub mod delta;
mod error;
mod ffi;
mod path;
#[cfg(feature = "table-storage")]
pub mod storage;

pub use error::{IoErrorKinds, polars_to_ffi_err};
pub use ffi::{guard_future, host_log, is_local_url, ready, spawn_io, spawn_io_for, str_arg};
pub use path::object_path;
