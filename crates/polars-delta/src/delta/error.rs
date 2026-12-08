//! Errors returned to the host. They cross the ABI as `FfiError`, whose kind selects the Python
//! exception type raised by Polars.
use delta_kernel::KernelError;
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};

/// Map a Kernel error. Kernel refusing the table (an unsupported feature, a malformed log) is
/// `INVALID_OPERATION`, on which the caller falls back to the deltalake route; a missing table
/// or version is `NOT_FOUND` or `INVALID_INPUT`; the rest propagate as `OTHER`.
pub fn from_kernel(context: &str, e: KernelError) -> FfiError {
    let mut inner = &e;
    while let KernelError::Backtraced { source, .. } = inner {
        inner = source;
    }
    let kind = match inner {
        KernelError::MissingVersion(_) | KernelError::UnpublishedVersion(_) => {
            FfiErrorKind::INVALID_INPUT
        },
        KernelError::FileNotFound(_) | KernelError::EmptyLog => FfiErrorKind::NOT_FOUND,
        // Kernel checks that a local table folder exists.
        KernelError::InvalidTableLocation(m) if m.contains("does not exist") => {
            FfiErrorKind::NOT_FOUND
        },
        KernelError::Unsupported(_)
        | KernelError::InvalidProtocol(_)
        | KernelError::MissingProtocol
        | KernelError::MissingMetadata
        | KernelError::MissingMetadataAndProtocol
        | KernelError::InvalidLogSegment(_)
        | KernelError::InvalidColumnMappingMode(_)
        | KernelError::Schema(_)
        | KernelError::ChangeDataFeedUnsupported(_) => FfiErrorKind::INVALID_OPERATION,
        _ => FfiErrorKind::OTHER,
    };
    FfiError::new(kind, format!("delta: {context}: {e}"))
}

pub fn invalid_input(msg: impl Into<String>) -> FfiError {
    FfiError::new(FfiErrorKind::INVALID_INPUT, msg.into())
}
