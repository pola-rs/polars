//! Map Kernel's errors to the contract's error kinds.
use std::error::Error;

use delta_kernel::KernelError;
use delta_kernel::arrow::error::ArrowError;
use delta_kernel::history_manager::error::LogHistoryError;
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};

pub(super) fn from_kernel(context: &str, error: KernelError) -> FfiError {
    FfiError::new(kind(&error), format!("delta: {context}: {error}"))
}

pub(super) fn missing_version(error: &KernelError) -> Option<u64> {
    match error {
        KernelError::Backtraced { source, .. } => missing_version(source),
        KernelError::MissingVersion(version) | KernelError::UnpublishedVersion(version) => {
            Some(*version)
        },
        _ => None,
    }
}

fn storage_kind(error: &object_store::Error) -> FfiErrorKind {
    match error {
        object_store::Error::NotFound { .. } => FfiErrorKind::NOT_FOUND,
        object_store::Error::Generic { store: "host", .. } => FfiErrorKind::IO,
        _ => FfiErrorKind::OTHER,
    }
}

fn kind(error: &KernelError) -> FfiErrorKind {
    match error {
        KernelError::Backtraced { source, .. } => kind(source),
        KernelError::MissingVersion(_)
        | KernelError::UnpublishedVersion(_)
        | KernelError::EmptyLog
        | KernelError::FileNotFound(_) => FfiErrorKind::NOT_FOUND,
        KernelError::InvalidTableLocation(message) if message.contains("does not exist") => {
            FfiErrorKind::NOT_FOUND
        },
        KernelError::ObjectStore(error) => storage_kind(error),
        // The Parquet reader wraps storage failures as external errors.
        KernelError::Parquet(error) => std::iter::successors(error.source(), |&e| e.source())
            .find_map(|e| e.downcast_ref::<object_store::Error>())
            .map_or(FfiErrorKind::OTHER, storage_kind),
        KernelError::MissingProtocol
        | KernelError::MissingMetadata
        | KernelError::MissingMetadataAndProtocol
        | KernelError::Arrow(ArrowError::JsonError(_))
        | KernelError::MalformedJson(_) => FfiErrorKind::INVALID_ARGUMENT,
        KernelError::LogHistory(err) => match err.as_ref() {
            LogHistoryError::Internal {
                source: Some(source),
                ..
            } => kind(source),
            _ => FfiErrorKind::INVALID_OPERATION,
        },
        KernelError::Unsupported(_)
        | KernelError::InvalidProtocol(_)
        | KernelError::InvalidLogSegment(_)
        | KernelError::InvalidColumnMappingMode(_)
        | KernelError::Schema(_) => FfiErrorKind::INVALID_OPERATION,
        _ => FfiErrorKind::OTHER,
    }
}
