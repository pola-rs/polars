use std::sync::Arc;

use polars_core::error::PolarsResult;
use polars_utils::pl_str::PlSmallStr;

#[cfg(feature = "python")]
use super::python_dataset::PythonDatasetProvider;
use super::table_dataset::TableDataset;

/// The table behind a dataset scan. The optimizer asks it for the files to read.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum Dataset {
    #[cfg(feature = "python")]
    Python(Arc<PythonDatasetProvider>),
    Table(Arc<TableDataset>),
}

impl Dataset {
    pub fn name(&self) -> PlSmallStr {
        match self {
            #[cfg(feature = "python")]
            Self::Python(provider) => provider.name(),
            Self::Table(table) => PlSmallStr::from_static(table.format().into()),
        }
    }

    /// The kind of scan in a printed plan.
    pub(crate) fn scan_name(&self) -> &'static str {
        match self {
            #[cfg(feature = "python")]
            Self::Python(_) => "PythonDataset",
            Self::Table(table) => table.format().into(),
        }
    }

    /// Whether the expansion may have tight statistics, to answer aggregates from.
    pub fn has_tight_statistics(&self) -> PolarsResult<bool> {
        match self {
            #[cfg(feature = "python")]
            Self::Python(provider) => provider.has_tight_statistics(),
            // Not open if the IR was deserialized.
            Self::Table(table) => Ok(table
                .opened()
                .is_some_and(|provider| provider.has_tight_statistics())),
        }
    }

    /// Address of the dataset, to compare and hash scans by.
    pub(crate) fn as_ptr(&self) -> usize {
        match self {
            #[cfg(feature = "python")]
            Self::Python(provider) => Arc::as_ptr(provider) as usize,
            Self::Table(table) => Arc::as_ptr(table) as usize,
        }
    }
}
