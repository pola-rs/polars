//! Tables opened from their metadata file, for the dataset scans of `polars_plan`.
use std::sync::{Arc, LazyLock};

use polars_core::schema::Schema;
use polars_error::{PolarsResult, polars_err};
use polars_io::cloud::CloudOptions;
use polars_io_ext_ffi::{iceberg_v1, iceberg_v2};
use polars_plan::dsl::{
    CastColumnsPolicy, ExtraColumnsPolicy, MissingColumnsPolicy, PinnedTable, ScanRequest,
    ScanResponse, TableOpenOptions, TableScanProvider,
};
use polars_utils::pl_str::PlSmallStr;

use crate::metadata_cache::{MetadataFileCache, ScopedMetadataCache};
use crate::{HostError, MetadataFile, NameMapping, ScanOptions, v2};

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

/// In MiB, as in Python.
const CACHE_SIZE_VAR: &str = "POLARS_ICEBERG_METADATA_FILE_CACHE_MB";
const DEFAULT_CACHE_SIZE_MB: u64 = 64;

/// For tables opened with credentials from the environment.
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

/// The current snapshot of an Iceberg table.
struct IcebergTable {
    plugin: &'static iceberg_v2::Plugin,
    metadata_file: Arc<MetadataFile>,
    schema: Arc<Schema>,
    cloud_options: Option<CloudOptions>,
    metadata_cache: Option<Arc<MetadataFileCache>>,
    /// `false` with a name mapping: the statistics of files without field IDs can be another
    /// column's (#30689).
    use_filter: bool,
    /// `false` if a column got the name of another one (#30689).
    use_statistics: bool,
}

/// Opens an Iceberg table. Its scans use the metadata file as it was read here. Blocking.
pub fn open_table(
    plugin: &'static iceberg_v2::Plugin,
    table: &PinnedTable,
    options: &TableOpenOptions,
) -> PolarsResult<Arc<dyn TableScanProvider>> {
    let PinnedTable::Iceberg { metadata_location } = table;
    let cloud_options = options.cloud_options.clone();
    // Files read with given options are not cached: other options may not give access.
    let metadata_cache = match &cloud_options {
        None => Some(
            METADATA_CACHE
                .as_ref()
                .map_err(|msg| polars_err!(ComputeError: "{msg}"))?
                .clone(),
        ),
        Some(_) => None,
    };
    let metadata_file = Arc::new(MetadataFile::new(metadata_location.to_string()));
    let schema = v2::schema(
        plugin,
        request(&metadata_file),
        cloud_options.clone(),
        metadata_cache.as_ref().map(scoped),
        metadata_file.clone(),
    )
    .map_err(|e| {
        let e = e.into_polars();
        // Such as the directory of the table.
        if metadata_location.as_str().contains(".metadata.json") {
            e
        } else {
            e.with_hint(
                "give the path of a table metadata file, such as 't/metadata/v2.metadata.json'",
            )
        }
    })?;
    let use_filter = !crate::name_mapping::may_have_name_mapping(&metadata_file);
    let use_statistics = use_filter || !crate::name_mapping::may_have_reused_names(&metadata_file);
    Ok(Arc::new(IcebergTable {
        plugin,
        use_filter,
        use_statistics,
        metadata_file,
        schema: Arc::new(schema),
        cloud_options,
        metadata_cache,
    }))
}

fn request(metadata_file: &MetadataFile) -> iceberg_v2::Request {
    let config = polars_config::config();
    iceberg_v2::Request {
        v1: iceberg_v1::Request {
            metadata_location: metadata_file.location().to_owned(),
            max_threads: Some(config.max_threads() as u64),
            use_metadata_statistics: true,
            verbose: config.verbose(),
            ..Default::default()
        },
        schema_id: None,
    }
}

fn scoped(cache: &Arc<MetadataFileCache>) -> ScopedMetadataCache {
    ScopedMetadataCache {
        cache: cache.clone(),
        scope: "environment".to_owned(),
        stats: Default::default(),
    }
}

impl TableScanProvider for IcebergTable {
    fn schema(&self) -> Arc<Schema> {
        self.schema.clone()
    }

    fn has_tight_statistics(&self) -> bool {
        true
    }

    fn plan(&self, request: &ScanRequest) -> PolarsResult<ScanResponse> {
        let names = |columns: Option<&[PlSmallStr]>| {
            columns.map(|columns| columns.iter().map(|name| name.to_string()).collect())
        };
        let mut plugin_request = self::request(&self.metadata_file);
        plugin_request.v1.use_metadata_statistics = self.use_statistics;
        plugin_request.v1.limit = request.limit.map(|limit| limit as u64);
        plugin_request.v1.projection = names(request.projection);
        plugin_request.v1.filter_columns = names(request.filter_columns);
        plugin_request.v1.statistics_columns = names(request.statistics_columns);
        plugin_request.v1.row_filter =
            (request.filter.filter(|_| self.use_filter)).map(str::to_owned);
        let options = ScanOptions {
            cloud_options: self.cloud_options.clone(),
            metadata_cache: self.metadata_cache.as_ref().map(scoped),
            cast_columns_policy: CAST_COLUMNS_POLICY,
            name_mapping: NameMapping::FromMetadata(self.metadata_file.clone()),
            row_lineage: None,
        };
        let scan =
            v2::scan(self.plugin, &plugin_request, options).map_err(HostError::into_polars)?;
        Ok(ScanResponse { scan })
    }
}
