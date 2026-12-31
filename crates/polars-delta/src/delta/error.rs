//! Map Kernel's errors to the contract's error kinds.
use std::error::Error;
use std::fmt;

use delta_kernel::arrow::error::ArrowError;
use delta_kernel::history_manager::error::LogHistoryError;
use delta_kernel::{KernelError, KernelResult};
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};

#[derive(Clone, Debug)]
pub(super) enum RefusedRead {
    HttpQuery,
    CrossOrigin,
    Host(String),
}

impl fmt::Display for RefusedRead {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::HttpQuery => "HTTP(S) URLs with a query are unsupported for Delta storage",
            Self::CrossOrigin => "Delta storage cannot read a file outside the table's URL origin",
            Self::Host(message) => message,
        })
    }
}

impl Error for RefusedRead {}

pub(super) fn from_kernel(context: &str, error: KernelError) -> FfiError {
    let kind = if catalog_required_or_read_refused(&error) {
        FfiErrorKind::INVALID_ARGUMENT
    } else {
        kind(&error)
    };
    FfiError::new(kind, format!("delta: {context}: {error}"))
}

pub(super) fn missing_protocol_or_metadata(error: &KernelError) -> bool {
    match error {
        KernelError::Backtraced { source, .. } => missing_protocol_or_metadata(source),
        KernelError::MissingProtocol
        | KernelError::MissingMetadata
        | KernelError::MissingMetadataAndProtocol => true,
        _ => false,
    }
}

pub(super) fn no_recreatable_commit(error: &KernelError) -> bool {
    match error {
        KernelError::Backtraced { source, .. } => no_recreatable_commit(source),
        KernelError::LogHistory(error) => matches!(
            error.as_ref(),
            LogHistoryError::NoRecreatableCommit { .. } | LogHistoryError::NoCommitsFound { .. },
        ),
        _ => false,
    }
}

fn storage_kind(error: &object_store::Error) -> FfiErrorKind {
    match error {
        object_store::Error::NotFound { .. } => FfiErrorKind::NOT_FOUND,
        object_store::Error::Generic { store: "host", .. } => FfiErrorKind::IO,
        _ => FfiErrorKind::OTHER,
    }
}

// Kernel can recover from a storage error (for example by replaying the log when a
// checksum read fails). Make a refusal terminal even if Kernel discarded it.
pub(super) fn with_read_refusal<T>(
    result: KernelResult<T>,
    refusal: Option<&RefusedRead>,
) -> KernelResult<T> {
    if let Some(refusal) = refusal {
        // Preserve the context if Kernel already returned a terminal error.
        if !result.as_ref().is_err_and(catalog_required_or_read_refused) {
            return Err(KernelError::generic_err(refusal.clone()));
        }
    }
    result
}

pub(super) fn catalog_required_or_read_refused(error: &KernelError) -> bool {
    let mut cause: Option<&(dyn Error + 'static)> = Some(error);
    while let Some(error) = cause {
        if error.is::<RefusedRead>() {
            return true;
        }
        // Log history can expose its boxed Kernel error directly as the source.
        let kernel = error
            .downcast_ref::<KernelError>()
            .or_else(|| error.downcast_ref::<Box<KernelError>>().map(Box::as_ref));
        cause = match kernel {
            Some(KernelError::MaxCatalogVersion(_)) => return true,
            // Kernel's ObjectStore variant does not expose its inner error as a source.
            Some(KernelError::ObjectStore(storage)) => Some(storage),
            _ => error.source(),
        };
    }
    false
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
        | KernelError::InvalidProtocol(_)
        | KernelError::InvalidLogSegment(_)
        | KernelError::InvalidColumnMappingMode(_)
        | KernelError::Arrow(ArrowError::JsonError(_))
        | KernelError::MalformedJson(_) => FfiErrorKind::INVALID_ARGUMENT,
        KernelError::LogHistory(err) => match err.as_ref() {
            LogHistoryError::Internal {
                source: Some(source),
                ..
            } => kind(source),
            LogHistoryError::TimestampOutOfRange { .. }
            | LogHistoryError::NoCommitsFound { .. } => FfiErrorKind::NOT_IMPLEMENTED,
            _ => FfiErrorKind::OTHER,
        },
        KernelError::Unsupported(_) => FfiErrorKind::NOT_IMPLEMENTED,
        // Kernel wraps an unsupported type in the same variant as malformed schemas.
        KernelError::Schema(message)
            if message.starts_with("Unsupported Delta table type:")
                || message.starts_with("Table schema is too deeply nested:") =>
        {
            FfiErrorKind::NOT_IMPLEMENTED
        },
        KernelError::Schema(_) => FfiErrorKind::INVALID_ARGUMENT,
        _ => FfiErrorKind::OTHER,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_protocol_and_wrapped_refusal_are_final() {
        assert_eq!(
            kind(&KernelError::invalid_protocol(
                "invalid minimum reader version"
            )),
            FfiErrorKind::INVALID_ARGUMENT,
        );
        for source in [
            KernelError::generic_err(RefusedRead::CrossOrigin),
            KernelError::ObjectStore(object_store::Error::Generic {
                store: "host",
                source: Box::new(RefusedRead::Host("commit read refused".to_owned())),
            }),
            KernelError::MaxCatalogVersion("catalog version required".to_owned()),
        ] {
            let wrapped = LogHistoryError::Internal {
                context: "cannot read commit",
                source: Some(Box::new(source)),
            }
            .into();
            let error = from_kernel("cannot resolve snapshot timestamp", wrapped);
            assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT, "{error:?}");
        }
        assert_eq!(
            from_kernel(
                "cannot open snapshot",
                KernelError::unsupported("reader feature")
            )
            .kind(),
            FfiErrorKind::NOT_IMPLEMENTED,
        );
    }
}
