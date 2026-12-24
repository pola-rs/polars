use polars_error::{PolarsError, polars_err};

/// Why a scan could not be planned. The messages are final: they are reported as they are.
#[derive(Debug)]
pub enum HostError {
    /// Invalid user input, e.g. an unknown snapshot ID. A `ValueError` in Python.
    InvalidInput(String),
    /// As `InvalidInput`, for an older metadata file that could not be read.
    UnreadableVersion(String),
    /// A table feature that the plugin or this host does not support. A `NotImplementedError` in
    /// Python, on which `IcebergScanResolver` falls back to PyIceberg unless the plugin is
    /// required.
    NotImplemented(String),
    Polars(PolarsError),
}

impl HostError {
    /// For callers without the exception types of Python.
    pub(crate) fn into_polars(self) -> PolarsError {
        match self {
            Self::InvalidInput(msg) | Self::UnreadableVersion(msg) | Self::NotImplemented(msg) => {
                polars_err!(InvalidOperation: "{msg}")
            },
            Self::Polars(e) => e,
        }
    }
}

impl From<PolarsError> for HostError {
    fn from(e: PolarsError) -> Self {
        Self::Polars(e)
    }
}

pub type HostResult<T> = Result<T, HostError>;
