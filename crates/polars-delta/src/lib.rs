//! Native Delta Lake scan planning plugin for Polars.
//!
//! The snapshot planner in [`delta`] uses Kernel over the host storage of
//! `polars.io_plugin.delta.v2`.

use std::any::Any;
use std::panic::AssertUnwindSafe;

use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};

pub mod delta;

#[cfg(feature = "python")]
pub mod python;

/// Python module name used in plugin errors.
pub const PACKAGE_NAME: &str = "polars_delta";

/// Convert a panic to an error before it reaches an FFI boundary.
pub(crate) fn catch_panic<T>(f: impl FnOnce() -> Result<T, FfiError>) -> Result<T, FfiError> {
    std::panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|payload| {
        Err(FfiError::new(
            FfiErrorKind::PANIC,
            format!("{PACKAGE_NAME} panicked: {}", panic_message(&*payload)),
        ))
    })
}

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s
    } else {
        "<non-string panic payload>"
    }
}
