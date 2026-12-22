//! Helpers for the plugin side of the contracts: handles, errors, panics and Arrow schemas.
use std::any::Any;
use std::ffi::c_void;
use std::panic::AssertUnwindSafe;
use std::sync::Arc;

use polars_arrow::datatypes::{ArrowDataType, Field as ArrowField};
use polars_arrow::ffi as arrow_ffi;
use polars_core::prelude::*;
use polars_error::{PolarsError, PolarsErrorKind, PolarsResult, polars_bail};
use polars_io_ext_ffi::common::{ArrowSchema, FfiError, FfiErrorKind, FfiResult};

use crate::PACKAGE_NAME;

/// A handle is an `Arc<T>` turned into a raw pointer: one reference per handle.
pub fn into_handle<T>(value: Arc<T>) -> *const c_void {
    Arc::into_raw(value) as *const c_void
}

/// # Safety
/// `ptr` must be a live handle of type `T`.
pub unsafe fn borrow_handle<'a, T>(ptr: *const c_void) -> &'a T {
    unsafe { &*(ptr as *const T) }
}

/// A new reference.
///
/// # Safety
/// `ptr` must be a live handle of type `T`.
pub unsafe fn clone_handle<T>(ptr: *const c_void) -> *const c_void {
    unsafe { Arc::increment_strong_count(ptr as *const T) };
    ptr
}

/// # Safety
/// `ptr` must be a live handle of type `T`, which is not used afterwards.
pub unsafe fn release_handle<T>(ptr: *const c_void) {
    drop(unsafe { Arc::from_raw(ptr as *const T) });
}

/// The kind of a Polars error, and its text. The text is the message of the error and of its
/// causes, followed by the notes.
pub fn to_ffi_error(e: &PolarsError) -> FfiError {
    use PolarsErrorKind as K;
    let kind = match e.reported_kind() {
        K::ColumnNotFound => FfiErrorKind::COLUMN_NOT_FOUND,
        K::ComputeError => FfiErrorKind::COMPUTE,
        K::InvalidOperation => FfiErrorKind::INVALID_OPERATION,
        K::SchemaMismatch => FfiErrorKind::SCHEMA_MISMATCH,
        K::ShapeMismatch => FfiErrorKind::SHAPE_MISMATCH,
        K::NoData => FfiErrorKind::NO_DATA,
        K::OutOfBounds => FfiErrorKind::OUT_OF_BOUNDS,
        K::Duplicate => FfiErrorKind::DUPLICATE,
        K::SQLInterface => FfiErrorKind::SQL_INTERFACE,
        K::SQLSyntax => FfiErrorKind::SQL_SYNTAX,
        K::IO(_) => FfiErrorKind::IO,
        _ => FfiErrorKind::OTHER,
    };
    FfiError::new(kind, e.report())
}

/// The plugin's Polars has a config of its own: follow the host's settings, which Polars'
/// Python `Config` keeps in environment variables.
pub fn sync_config() {
    polars_config::config().reload_env_var("POLARS_VERBOSE");
}

/// Runs a contract function: errors and panics become an [`FfiError`]. Unwinding across
/// `extern "C"` is undefined behavior.
pub fn ffi_call<T>(f: impl FnOnce() -> PolarsResult<T>) -> FfiResult<T> {
    match std::panic::catch_unwind(AssertUnwindSafe(|| {
        sync_config();
        f()
    })) {
        Ok(Ok(v)) => FfiResult::Ok(v),
        Ok(Err(e)) => FfiResult::Err(to_ffi_error(&e)),
        Err(payload) => FfiResult::Err(FfiError::new(
            FfiErrorKind::PANIC,
            format!("{PACKAGE_NAME} panicked: {}", panic_message(&*payload)),
        )),
    }
}

/// [`ffi_call`] for functions that can't fail: a panic aborts the process.
pub fn ffi_call_infallible<T>(f: impl FnOnce() -> T) -> T {
    match std::panic::catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            eprintln!("{PACKAGE_NAME} panicked: {}", panic_message(&*payload));
            std::process::abort()
        },
    }
}

pub fn panic_message(payload: &(dyn Any + Send)) -> &str {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s
    } else {
        "<non-string panic payload>"
    }
}

/// The Arrow fields of a schema.
pub fn arrow_fields(schema: &Schema) -> Vec<ArrowField> {
    schema
        .iter_fields()
        .map(|f| f.to_arrow(CompatLevel::newest()))
        .collect()
}

/// A schema as an Arrow struct schema.
pub fn export_schema(schema: &Schema) -> ArrowSchema {
    let field = ArrowField::new(
        PlSmallStr::EMPTY,
        ArrowDataType::Struct(arrow_fields(schema)),
        false,
    );
    // SAFETY: the contract's struct has the C data interface layout.
    unsafe { ArrowSchema::transmute_from(arrow_ffi::export_field_to_c(&field)) }
}

/// The fields of an Arrow struct field as a schema.
pub fn struct_field_to_schema(field: &ArrowField) -> PolarsResult<Schema> {
    let ArrowDataType::Struct(fields) = field.dtype() else {
        polars_bail!(ComputeError: "expected an Arrow struct schema, got {:?}", field.dtype());
    };
    Schema::try_from_iter_check_duplicates(fields.iter().map(Field::try_from))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffi_error_has_kind_and_report() {
        let error = polars_err!(ColumnNotFound: "x")
            .context("outer")
            .with_hint("h");
        let ffi = to_ffi_error(&error);
        assert_eq!(ffi.kind(), FfiErrorKind::COLUMN_NOT_FOUND);
        assert_eq!(ffi.message(), "outer: x\n\nHint: h");
    }

    #[test]
    fn ffi_error_of_nested_error() {
        let nested = polars_err!(NoData: "no token").with_hint("log in");
        let error = PolarsError::from_error(
            PolarsErrorKind::ComputeError,
            std::io::Error::other(std::io::Error::other(nested)),
        );
        let ffi = to_ffi_error(&error);
        assert_eq!(ffi.kind(), FfiErrorKind::NO_DATA);
        assert_eq!(ffi.message(), "no token\n\nHint: log in");
    }
}
