//! Scan of a table given by the path of its metadata file, for callers without a catalog.
use std::sync::{Arc, LazyLock};

use polars_error::{PolarsResult, polars_err};
use polars_io_ext_ffi::{iceberg_v1, iceberg_v2};
use polars_plan::dsl::{CastColumnsPolicy, DslPlan, ExtraColumnsPolicy, MissingColumnsPolicy};

use crate::metadata_cache::{MetadataFileCache, ScopedMetadataCache};
use crate::{HostError, NameMapping, Planner, ScanOptions, scan};

/// As `ScanCastOptions._default_iceberg()` in Python.
const CAST_COLUMNS_POLICY: CastColumnsPolicy = CastColumnsPolicy {
    integer_upcast: true,
    integer_to_float_cast: false,
    float_upcast: true,
    float_downcast: true,
    datetime_nanoseconds_downcast: true,
    datetime_microseconds_downcast: false,
    datetime_milliseconds_upcast: true,
    datetime_microseconds_upcast: false,
    datetime_convert_timezone: true,
    null_upcast: true,
    categorical_to_string: true,
    missing_struct_fields: MissingColumnsPolicy::Insert,
    extra_struct_fields: ExtraColumnsPolicy::Ignore,
};

/// The size of the metadata file cache in MiB, as for the cache of Python Polars.
const CACHE_SIZE_VAR: &str = "POLARS_ICEBERG_METADATA_FILE_CACHE_MB";
const DEFAULT_CACHE_SIZE_MB: u64 = 64;

/// The metadata files read by [`scan_metadata_file`] in this process.
static METADATA_CACHE: LazyLock<Result<Arc<MetadataFileCache>, String>> = LazyLock::new(|| {
    let size_mb = match std::env::var_os(CACHE_SIZE_VAR) {
        None => DEFAULT_CACHE_SIZE_MB,
        Some(value) => value.to_str().and_then(|v| v.parse().ok()).ok_or_else(|| {
            format!(
                "invalid value for {CACHE_SIZE_VAR}: {value:?}, expected a non-negative number of MiB"
            )
        })?,
    };
    Ok(Arc::new(MetadataFileCache::new(size_mb << 20)))
});

/// Plan a scan of the current snapshot of the table with its metadata file at
/// `metadata_location`, an absolute path or a URL. Cloud credentials come from the environment.
/// Blocking.
pub fn scan_metadata_file(planner: Planner, metadata_location: &str) -> PolarsResult<DslPlan> {
    let metadata_cache = METADATA_CACHE
        .as_ref()
        .map_err(|msg| polars_err!(ComputeError: "{msg}"))?;

    let config = polars_config::config();
    let request = iceberg_v2::Request {
        v1: iceberg_v1::Request {
            metadata_location: metadata_location.to_owned(),
            max_threads: Some(config.max_threads() as u64),
            use_metadata_statistics: true,
            verbose: config.verbose(),
            ..Default::default()
        },
        schema_id: None,
    };
    let options = ScanOptions {
        cloud_options: None,
        metadata_cache: Some(ScopedMetadataCache {
            cache: metadata_cache.clone(),
            scope: "environment".to_owned(),
            stats: Default::default(),
        }),
        cast_columns_policy: CAST_COLUMNS_POLICY,
        name_mapping: NameMapping::FromMetadata,
        row_lineage: None,
    };
    scan(planner, &request, options).map_err(HostError::into_polars)
}
