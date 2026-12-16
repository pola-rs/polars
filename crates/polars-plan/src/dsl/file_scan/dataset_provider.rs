#[cfg(feature = "python")]
use std::sync::Arc;

use polars_core::error::PolarsResult;
use polars_utils::pl_str::PlSmallStr;

#[cfg(feature = "python")]
use super::python_dataset::PythonDatasetProvider;

/// The table behind a dataset scan. The optimizer asks it for the files to read.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum DatasetProvider {
    #[cfg(feature = "python")]
    Python(Arc<PythonDatasetProvider>),
}

impl DatasetProvider {
    pub fn name(&self) -> PlSmallStr {
        match *self {
            #[cfg(feature = "python")]
            Self::Python(ref provider) => provider.name(),
        }
    }

    /// Whether the expansion may have tight statistics, to answer aggregates from.
    pub fn has_tight_statistics(&self) -> PolarsResult<bool> {
        match *self {
            #[cfg(feature = "python")]
            Self::Python(ref provider) => provider.has_tight_statistics(),
        }
    }

    /// Address of the provider, to compare and hash scans by.
    pub(crate) fn as_ptr(&self) -> usize {
        match *self {
            #[cfg(feature = "python")]
            Self::Python(ref provider) => Arc::as_ptr(provider) as usize,
        }
    }
}
