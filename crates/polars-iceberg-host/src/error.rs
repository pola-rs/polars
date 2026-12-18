use polars_error::PolarsError;

/// Why a scan could not be planned. The messages are final: they are reported as they are.
#[derive(Debug)]
pub enum HostError {
    /// Invalid user input, e.g. an unknown snapshot ID. A `ValueError` in Python.
    InvalidInput(String),
    /// A table feature that the plugin or this host does not support. A `NotImplementedError` in
    /// Python, on which `IcebergScanResolver` falls back to PyIceberg unless the plugin is
    /// required.
    NotImplemented(String),
    Polars(PolarsError),
}

impl From<PolarsError> for HostError {
    fn from(e: PolarsError) -> Self {
        Self::Polars(e)
    }
}

pub type HostResult<T> = Result<T, HostError>;
