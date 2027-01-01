use std::sync::{Arc, Mutex};

use polars_error::PolarsError;
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};

type RecordedError = (String, Option<std::io::ErrorKind>);

/// Kinds of the IO errors of a plugin call's storage operations, by message. The contract only
/// distinguishes `NOT_FOUND` and `IO`; this restores e.g. `PermissionDenied` when the plugin
/// fails with one of them. Entries without an I/O kind are confinement refusals.
#[derive(Clone, Default)]
pub struct IoErrorKinds(Arc<Mutex<Vec<RecordedError>>>);

#[cfg(feature = "delta")]
#[derive(Debug)]
struct StorageRefusal(String);

#[cfg(feature = "delta")]
impl std::fmt::Display for StorageRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

#[cfg(feature = "delta")]
impl std::error::Error for StorageRefusal {}

#[cfg(feature = "delta")]
pub(crate) fn storage_refusal(message: String) -> PolarsError {
    std::io::Error::other(StorageRefusal(message)).into()
}

#[cfg(feature = "delta")]
pub(crate) fn storage_refusal_message(error: &PolarsError) -> Option<&str> {
    let PolarsError::IO { error, .. } = error else {
        return None;
    };
    error
        .get_ref()
        .and_then(|source| source.downcast_ref::<StorageRefusal>())
        .map(|refusal| refusal.0.as_str())
}

impl IoErrorKinds {
    /// The kind of the storage error a plugin error message was made from: the plugin adds
    /// context around the message.
    pub fn kind_of(&self, plugin_msg: &str) -> Option<std::io::ErrorKind> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .filter(|(msg, kind)| kind.is_some() && plugin_msg.contains(msg.as_str()))
            .max_by_key(|(msg, _)| msg.len())
            .and_then(|(_, kind)| *kind)
    }

    #[cfg(feature = "delta")]
    pub(crate) fn refusal(&self) -> Option<String> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .find(|(_, kind)| kind.is_none())
            .map(|(message, _)| message.clone())
    }

    pub fn to_ffi_err(&self, e: PolarsError) -> FfiError {
        #[cfg(feature = "delta")]
        if let Some(message) = storage_refusal_message(&e) {
            self.0.lock().unwrap().push((message.to_owned(), None));
            return FfiError::new(FfiErrorKind::INVALID_ARGUMENT, message.to_owned());
        }
        let e = polars_to_ffi_err_kind(e);
        if let Some(kind) = e.1 {
            self.0
                .lock()
                .unwrap()
                .push((e.0.message().to_string(), Some(kind)));
        }
        e.0
    }
}

pub fn polars_to_ffi_err(e: PolarsError) -> FfiError {
    polars_to_ffi_err_kind(e).0
}

/// Also returns the kind of an IO error.
fn polars_to_ffi_err_kind(e: PolarsError) -> (FfiError, Option<std::io::ErrorKind>) {
    let mut inner = &e;
    while let PolarsError::Attached { error, .. } = inner {
        inner = error;
    }
    let io_kind = match inner {
        PolarsError::IO { error, .. } => Some(error.kind()),
        _ => None,
    };
    let kind = match io_kind {
        Some(std::io::ErrorKind::NotFound) => FfiErrorKind::NOT_FOUND,
        Some(_) => FfiErrorKind::IO,
        None => FfiErrorKind::OTHER,
    };
    (FfiError::new(kind, e.to_string()), io_kind)
}
