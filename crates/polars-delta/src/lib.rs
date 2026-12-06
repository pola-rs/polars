//! Delta Lake deletion-vector decoding.

pub mod codec;
#[cfg(feature = "ffi")]
pub mod ffi;
#[cfg(feature = "python")]
pub mod python;

/// Run an FFI entry point, turning a panic into an `FfiError` instead of unwinding across the ABI.
#[cfg(feature = "ffi")]
pub fn catch_panic<T>(
    what: &'static str,
    f: impl FnOnce() -> Result<T, polars_io_ext_ffi::common::FfiError>,
) -> Result<T, polars_io_ext_ffi::common::FfiError> {
    use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};

    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|_| {
        Err(FfiError::new(
            FfiErrorKind::PANIC,
            format!("polars_delta panicked in {what}"),
        ))
    })
}
