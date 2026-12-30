//! Host side of the generic I/O plugin contracts of `polars_io_ext_ffi`:
//! `polars.io_plugin.file_reader.v1` (see `crate::external_reader::ffi`) and
//! `polars.io_plugin.lazyframe_resolver.v1` (the `Ffi` DSL resolver of `polars-plan`).
//!
//! Plugins are found by Python package name through `polars_io_ext_ffi::registry`, whose locator
//! the Python bindings install.
use polars_arrow::datatypes::ArrowDataType;
use polars_arrow::ffi;
use polars_core::prelude::*;
use polars_error::{
    PolarsError, PolarsErrorKind, PolarsResult, polars_bail, polars_ensure, polars_err,
};
pub use polars_io_ext_ffi::common::{ArrowSchema, FfiError, FfiErrorKind};
#[cfg(feature = "io_plugin_ffi")]
use polars_io_ext_ffi::{file_reader_v1, lazyframe_resolver_v1, registry};

/// The `file_reader.v1` contract of `package`.
#[cfg(feature = "io_plugin_ffi")]
pub fn file_reader_v1(package: &str) -> PolarsResult<&'static file_reader_v1::Plugin> {
    // SAFETY: the plugin ID fixes the struct type.
    unsafe { registry::lookup(package, file_reader_v1::ID) }
        .map_err(|e| polars_err!(ComputeError: "{e}"))
}

/// The `lazyframe_resolver.v1` contract of `package`.
#[cfg(feature = "io_plugin_ffi")]
pub fn lazyframe_resolver_v1(
    package: &str,
) -> PolarsResult<&'static lazyframe_resolver_v1::Plugin> {
    // SAFETY: the plugin ID fixes the struct type.
    unsafe { registry::lookup(package, lazyframe_resolver_v1::ID) }
        .map_err(|e| polars_err!(ComputeError: "{e}"))
}

/// A plugin error as a Polars error of the same kind. Plugin errors of other kinds are compute
/// errors that name the plugin.
///
/// `INVALID_INPUT` is a Python `ValueError` with the plugin's message, as the contract promises
/// (an invalid operation error without the Python bindings).
pub fn ffi_err_to_polars(e: FfiError, package: &str) -> PolarsError {
    let msg = e.message();
    let kind = match e.kind() {
        FfiErrorKind::COLUMN_NOT_FOUND => PolarsErrorKind::ColumnNotFound,
        FfiErrorKind::COMPUTE => PolarsErrorKind::ComputeError,
        FfiErrorKind::INVALID_OPERATION => PolarsErrorKind::InvalidOperation,
        #[cfg(feature = "python")]
        FfiErrorKind::INVALID_INPUT => {
            return pyo3::exceptions::PyValueError::new_err(msg.to_string()).into();
        },
        #[cfg(not(feature = "python"))]
        FfiErrorKind::INVALID_INPUT => PolarsErrorKind::InvalidOperation,
        FfiErrorKind::SCHEMA_MISMATCH => PolarsErrorKind::SchemaMismatch,
        FfiErrorKind::SHAPE_MISMATCH => PolarsErrorKind::ShapeMismatch,
        FfiErrorKind::NO_DATA => PolarsErrorKind::NoData,
        FfiErrorKind::OUT_OF_BOUNDS => PolarsErrorKind::OutOfBounds,
        FfiErrorKind::DUPLICATE => PolarsErrorKind::Duplicate,
        FfiErrorKind::SQL_INTERFACE => PolarsErrorKind::SQLInterface,
        FfiErrorKind::SQL_SYNTAX => PolarsErrorKind::SQLSyntax,
        FfiErrorKind::IO => return std::io::Error::other(msg).into(),
        kind => return polars_err!(ComputeError: "{package} ({}): {msg}", kind.name()),
    };
    PolarsError::new(kind, msg.to_string())
}

/// Imports an Arrow struct schema from a plugin as a schema.
pub fn import_struct_schema(schema: ArrowSchema, package: &str) -> PolarsResult<Schema> {
    polars_ensure!(
        !schema.is_released(),
        ComputeError: "{package} returned a released schema"
    );
    // SAFETY: the contract's struct has the C data interface layout.
    let schema: ffi::ArrowSchema = unsafe { schema.transmute_into() };
    let field = unsafe { ffi::import_field_from_c(&schema)? };
    let ArrowDataType::Struct(fields) = field.dtype else {
        polars_bail!(
            ComputeError:
            "{package} returned a non-struct schema: {:?}", field.dtype
        )
    };
    Schema::try_from_iter_check_duplicates(fields.iter().map(Field::try_from))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plugin_error_keeps_kind() {
        for (ffi, kind) in [
            (
                FfiErrorKind::COLUMN_NOT_FOUND,
                PolarsErrorKind::ColumnNotFound,
            ),
            (FfiErrorKind::COMPUTE, PolarsErrorKind::ComputeError),
            (
                FfiErrorKind::INVALID_OPERATION,
                PolarsErrorKind::InvalidOperation,
            ),
            (
                FfiErrorKind::SCHEMA_MISMATCH,
                PolarsErrorKind::SchemaMismatch,
            ),
            (FfiErrorKind::SHAPE_MISMATCH, PolarsErrorKind::ShapeMismatch),
            (FfiErrorKind::NO_DATA, PolarsErrorKind::NoData),
            (FfiErrorKind::OUT_OF_BOUNDS, PolarsErrorKind::OutOfBounds),
            (FfiErrorKind::DUPLICATE, PolarsErrorKind::Duplicate),
            (FfiErrorKind::SQL_INTERFACE, PolarsErrorKind::SQLInterface),
            (FfiErrorKind::SQL_SYNTAX, PolarsErrorKind::SQLSyntax),
            (
                FfiErrorKind::IO,
                PolarsErrorKind::IO(std::io::ErrorKind::Other),
            ),
        ] {
            let error = ffi_err_to_polars(FfiError::new(ffi, "x".to_string()), "plugin");
            assert_eq!((error.kind(), error.to_string().as_str()), (kind, "x"));
        }
        let error = ffi_err_to_polars(
            FfiError::new(FfiErrorKind::OTHER, "x".to_string()),
            "plugin",
        );
        assert_eq!(error.kind(), PolarsErrorKind::ComputeError);
        assert!(error.to_string().starts_with("plugin ("), "{error}");
    }
}
