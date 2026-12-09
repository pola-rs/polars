//! Errors returned to the host. They cross the ABI as `FfiError`, whose kind selects the Python
//! exception type raised by Polars.
use delta_kernel::KernelError;
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};

/// Map a Kernel error. Kernel refusing the table (an unsupported feature, a malformed log) is
/// `INVALID_OPERATION`, on which the caller falls back to the deltalake route; a missing table
/// or version is `NOT_FOUND` or `INVALID_INPUT`; a host storage failure is `IO`; the rest propagate as `OTHER`.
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
        // A failure of the host's storage (`HostStore` reports its errors as `Generic` of store
        // "host", with the host's message): `IO`, so that the host finds the kind of its own
        // error by that message (a `PermissionError` stays one).
        KernelError::ObjectStore(object_store::Error::Generic { store: "host", .. }) => {
            FfiErrorKind::IO
        },
        // A deletion vector that does not decode (bad base85, magic, CRC or bitmap): the table
        // is corrupt, which no other route reads either.
        KernelError::DeletionVector(_) => FfiErrorKind::INVALID_ARGUMENT,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_storage_error_is_io() {
        let host = object_store::Error::Generic {
            store: "host",
            source: "io: permission denied".into(),
        };
        let e = from_kernel("cannot read", KernelError::from(host));
        assert_eq!(e.kind(), FfiErrorKind::IO);
        assert!(e.message().contains("permission denied"), "{}", e.message());
        // Another store's error is not the host's.
        let other = object_store::Error::Generic {
            store: "elsewhere",
            source: "x".into(),
        };
        assert_eq!(
            from_kernel("cannot read", KernelError::from(other)).kind(),
            FfiErrorKind::OTHER
        );
    }
}
