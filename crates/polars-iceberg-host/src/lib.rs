//! Host side of the Iceberg I/O plugin (`polars_iceberg`), see `polars_io_ext_ffi`.
//!
//! [`scan`] plans an Iceberg scan with the plugin and returns it as a parquet scan. [`open_table`]
//! opens a table for the dataset scans of `polars_plan`, and [`IcebergTable`] one for Python.
#![cfg(feature = "parquet")]

mod convert;
mod error;
#[cfg(feature = "filter")]
mod filter;
mod host;
pub mod metadata_cache;
mod metadata_tables;
mod name_mapping;
mod reused_name;
mod table;
mod v1;
mod v2;
mod version;

use std::borrow::Cow;
use std::sync::Arc;

use polars_error::PolarsResult;
use polars_io::cloud::{CloudOptions, CloudType, DefaultCredentialProvider};
use polars_io_ext_ffi::{PluginId, iceberg_v1, iceberg_v2};
use polars_plan::dsl::{CastColumnsPolicy, DslPlan};
use polars_utils::pl_path::PlRefPath;

pub use self::error::{HostError, HostResult};
#[cfg(feature = "filter")]
pub use self::filter::pruning_filter;
pub use self::host::MetadataFile;
use self::metadata_cache::ScopedMetadataCache;
pub use self::metadata_tables::{metadata_table, metadata_table_schema};
pub use self::name_mapping::FieldNames;
pub use self::reused_name::{ReusedNames, find_reused_names};
pub use self::table::{IcebergTable, ScanSettings, open_table};
pub use self::v2::files_for_testing;

/// Iceberg plugin IDs this Polars can call, oldest first. Removing an ID drops support for
/// plugins that only provide it.
pub const SUPPORTED_IDS: &[PluginId] = &[PluginId::IcebergV1, PluginId::IcebergV2];

/// Python distribution name of the plugin, for error messages.
pub const PLUGIN_NAME: &str = "polars_iceberg";

/// The entry point of a plugin, by contract.
#[derive(Clone, Copy)]
pub enum Planner {
    V1(&'static iceberg_v1::Plugin),
    V2(&'static iceberg_v2::Plugin),
}

impl Planner {
    /// Refuse what the contract cannot express.
    pub fn check_supported(
        self,
        schema_id: Option<i32>,
        row_lineage: Option<LineageColumns>,
    ) -> HostResult<()> {
        if matches!(self, Self::V1(_)) && row_lineage.is_some() {
            return Err(HostError::NotImplemented(
                "Iceberg row lineage requires plugin contract iceberg.v2".to_owned(),
            ));
        }
        if matches!(self, Self::V1(_)) && schema_id.is_some() {
            return Err(HostError::NotImplemented(
                "iceberg: unsupported: a snapshot read with another schema than its own".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Row lineage columns an Iceberg scan reads.
#[derive(Clone, Copy)]
pub struct LineageColumns {
    pub row_id: bool,
    pub last_updated_sequence_number: bool,
}

/// Storage options and credential provider, for the metadata and the data files.
#[derive(Clone)]
pub enum StorageOptions {
    Given(Option<Arc<CloudOptions>>),
    /// As a scan of the files that names no provider.
    Default(DefaultCredentialProvider),
}

impl StorageOptions {
    fn for_paths<'a>(
        &self,
        paths: impl Iterator<Item = &'a PlRefPath> + Clone,
    ) -> PolarsResult<Option<Cow<'_, CloudOptions>>> {
        match self {
            Self::Given(options) => Ok(options.as_deref().map(Cow::Borrowed)),
            Self::Default(provider) => {
                // The table chooses its paths, so it may not send the token of `hf://` elsewhere.
                let paths = paths.filter(|path| {
                    use CloudType::{Aws, Azure, Gcp};
                    let cloud = path.scheme().map(CloudType::from_cloud_scheme);
                    matches!(cloud, Some(Aws | Azure | Gcp))
                });
                Ok(provider.cloud_options_of_all(paths)?.map(Cow::Owned))
            },
        }
    }
}

/// What a scan needs besides the request sent to the plugin.
pub struct ScanOptions {
    pub storage: StorageOptions,
    /// Cache through which immutable metadata files are read.
    pub metadata_cache: Option<ScopedMetadataCache>,
    pub cast_columns_policy: CastColumnsPolicy,
    /// The table metadata file, if it is read or kept by the caller.
    pub metadata_file: Option<Arc<MetadataFile>>,
    /// `None` if the table has none or an invalid one.
    pub name_mapping: Option<FieldNames>,
    pub row_lineage: Option<LineageColumns>,
}

/// Plan the scan with the plugin. Blocking: it reads the table metadata. Python callers must
/// release the GIL.
pub fn scan(
    planner: Planner,
    request: &iceberg_v2::Request,
    options: ScanOptions,
) -> HostResult<DslPlan> {
    planner.check_supported(request.schema_id, options.row_lineage)?;
    match planner {
        Planner::V1(plugin) => v1::scan(plugin, &request.v1, options),
        Planner::V2(plugin) => v2::scan(plugin, request, options),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_options_of_paths() {
        let has_options = |paths: &[&str]| {
            let paths: Vec<_> = paths.iter().map(|path| PlRefPath::new(*path)).collect();
            let storage = StorageOptions::Default(DefaultCredentialProvider::Auto);
            storage.for_paths(paths.iter()).unwrap().is_some()
        };
        assert!(!has_options(&["s3://b/f", "gs://b/f"]));
        assert!(!has_options(&["hf://datasets/a/b/f", "https://h/f"]));
        assert!(!has_options(&["https://b.s3.eu-west-1.amazonaws.com/f"]));
    }
}
