//! Tables opened from their metadata file, for the dataset scans of `polars_plan`.
use std::sync::{Arc, LazyLock};

use polars_catalog::PinnedTable;
use polars_core::schema::Schema;
use polars_error::{PolarsError, PolarsResult, polars_err};
use polars_io::cloud::DefaultCredentialProvider;
use polars_io_ext_ffi::{iceberg_v1, iceberg_v2};
use polars_plan::dsl::{
    CastColumnsPolicy, DslPlan, ExtraColumnsPolicy, MissingColumnsPolicy, ScanRequest,
    ScanResponse, TableOpenOptions, TableScanProvider, TableVersion,
};
use polars_utils::pl_str::PlSmallStr;

use crate::host::read_metadata_file;
use crate::metadata_cache::{MetadataFileCache, ScopedMetadataCache};
use crate::name_mapping::TableMetadata;
use crate::reused_name::Untrusted;
use crate::version::{self, Pin};
use crate::{
    FieldNames, HostError, HostResult, LineageColumns, MetadataFile, ScanOptions, StorageOptions,
    v2,
};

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

/// What [`IcebergTable::scan`] plans beyond its request.
#[derive(Clone, Default)]
pub struct ScanSettings {
    pub row_lineage: Option<LineageColumns>,
    /// Plan without file statistics and row counts from metadata.
    pub skip_metadata_statistics: bool,
}

/// An Iceberg table at a snapshot. It keeps the metadata file as it was read.
pub struct IcebergTable {
    plugin: &'static iceberg_v2::Plugin,
    metadata_file: Arc<MetadataFile>,
    metadata: TableMetadata,
    name_mapping: Option<FieldNames>,
    /// Workaround for reused column names (#30689).
    untrusted: Option<Untrusted>,
    /// `None`: the current one.
    snapshot_id: Option<i64>,
    /// The schema the snapshot is read with. `None`: its own.
    schema_id: Option<i32>,
    schema: Arc<Schema>,
}

impl IcebergTable {
    /// Reads the metadata file, for `snapshot_id` read with `schema_id` (`None`: the current
    /// snapshot, its own schema). [`HostError::NotImplemented`] if another reader has to open the
    /// table. Blocking.
    pub fn open(
        plugin: &'static iceberg_v2::Plugin,
        metadata_location: String,
        snapshot_id: Option<i64>,
        schema_id: Option<i32>,
        storage: StorageOptions,
        metadata_cache: Option<ScopedMetadataCache>,
    ) -> HostResult<Self> {
        let metadata_file = Arc::new(MetadataFile::new(metadata_location));
        let pin = Pin {
            snapshot_id,
            schema_id,
        };
        Self::with_pin(plugin, metadata_file, None, pin, storage, metadata_cache)
    }

    /// As [`Self::open`], for `version` (`None`: the current one) of `metadata_file`.
    pub fn open_version(
        plugin: &'static iceberg_v2::Plugin,
        metadata_file: MetadataFile,
        version: Option<&TableVersion>,
        storage: StorageOptions,
        metadata_cache: Option<ScopedMetadataCache>,
    ) -> HostResult<Self> {
        let metadata_file = Arc::new(metadata_file);
        let Some(version) = version else {
            let pin = Pin::default();
            return Self::with_pin(plugin, metadata_file, None, pin, storage, metadata_cache);
        };
        read_metadata_file(&metadata_file, storage.clone(), metadata_cache.clone())?;
        // A view is refused before its version is looked up.
        let metadata = TableMetadata::read(&metadata_file)?;
        let pin = version::pin(&metadata, version)?;
        Self::with_pin(
            plugin,
            metadata_file,
            Some(metadata),
            pin,
            storage,
            metadata_cache,
        )
    }

    /// `metadata`: as parsed from `metadata_file`, if it was read.
    fn with_pin(
        plugin: &'static iceberg_v2::Plugin,
        metadata_file: Arc<MetadataFile>,
        metadata: Option<TableMetadata>,
        Pin {
            snapshot_id,
            schema_id,
        }: Pin,
        storage: StorageOptions,
        metadata_cache: Option<ScopedMetadataCache>,
    ) -> HostResult<Self> {
        let schema = v2::schema(
            plugin,
            request(&metadata_file, snapshot_id, schema_id),
            storage,
            metadata_cache,
            metadata_file.clone(),
        )?;
        let metadata = match metadata {
            Some(metadata) => metadata,
            None => TableMetadata::read(&metadata_file)?,
        };
        // PyIceberg reads such a table without the mapping.
        let name_mapping = (metadata.name_mapping())
            .map_err(|e| HostError::NotImplemented(format!("{e}: {}", metadata_file.location())))?;
        let untrusted = metadata
            .untrusted(schema_id.or(metadata.current_schema_id.filter(|_| snapshot_id.is_none())));
        Ok(Self {
            plugin,
            metadata_file,
            metadata,
            name_mapping,
            untrusted,
            snapshot_id,
            schema_id,
            schema: Arc::new(schema),
        })
    }

    pub fn schema(&self) -> &Arc<Schema> {
        &self.schema
    }

    /// The table's current schema with its field IDs, as JSON. `None` in a table of format version 1
    /// that has no list of schemas.
    pub fn current_schema(&self) -> Option<&str> {
        self.metadata.current_schema()
    }

    /// The snapshot read, `None` for the current one.
    pub fn snapshot_id(&self) -> Option<i64> {
        self.snapshot_id
    }

    /// The schema the snapshot is read with, `None` for its own.
    pub fn schema_id(&self) -> Option<i32> {
        self.schema_id
    }

    /// The table properties that are text.
    pub fn properties(&self) -> impl Iterator<Item = (&str, &str)> {
        (self.metadata.properties.iter().flatten())
            .filter_map(|(k, v)| Some((k.as_str(), v.as_str()?)))
    }

    pub fn metadata_location(&self) -> &str {
        self.metadata_file.location()
    }

    pub fn metadata_bytes(&self) -> &[u8] {
        self.metadata_file.bytes().expect("read by `open`")
    }

    pub fn format_version(&self) -> u8 {
        self.metadata.format_version.unwrap_or(1)
    }

    /// Plans a scan. The location, snapshot, threads, verbosity and `use_metadata_statistics` in
    /// `request` are ignored. Blocking.
    pub fn scan(
        &self,
        request: iceberg_v1::Request,
        settings: ScanSettings,
        storage: StorageOptions,
        metadata_cache: Option<ScopedMetadataCache>,
    ) -> HostResult<DslPlan> {
        let is_incremental = request.from_snapshot_id_exclusive.is_some()
            || request.to_snapshot_id_inclusive.is_some();
        if is_incremental && self.snapshot_id.is_some() {
            return Err(HostError::InvalidInput(
                "cannot combine `snapshot_id` with `from_snapshot_id_exclusive` or \
                `to_snapshot_id_inclusive`"
                    .to_owned(),
            ));
        }
        let mut plugin_request =
            self::request(&self.metadata_file, self.snapshot_id, self.schema_id);
        let v1 = &mut plugin_request.v1;
        v1.limit = request.limit;
        v1.projection = request.projection;
        v1.testing_fail = request.testing_fail;
        v1.from_snapshot_id_exclusive = request.from_snapshot_id_exclusive;
        v1.to_snapshot_id_inclusive = request.to_snapshot_id_inclusive;
        v1.use_metadata_statistics = !settings.skip_metadata_statistics;
        v1.fast_deletion_count = request.fast_deletion_count;
        v1.row_filter = request.row_filter;
        v1.filter_columns = request.filter_columns;
        v1.statistics_columns = request.statistics_columns;
        if let Some(untrusted) = &self.untrusted {
            untrusted.remove_from(v1);
        }
        let options = ScanOptions {
            storage,
            metadata_cache,
            cast_columns_policy: CAST_COLUMNS_POLICY,
            metadata_file: Some(self.metadata_file.clone()),
            name_mapping: self.name_mapping.clone(),
            row_lineage: settings.row_lineage,
        };
        v2::scan(self.plugin, &plugin_request, options)
    }
}

/// A table with the storage options and cache of its scans.
struct OpenTable {
    table: IcebergTable,
    storage: StorageOptions,
    metadata_cache: Option<ScopedMetadataCache>,
    storage_hint: Option<&'static str>,
    on_scan: OnScanFn,
}

/// Called with the UUID of a table for each scan of it.
pub type OnScanFn = fn(&str) -> PolarsResult<()>;

/// Opens an Iceberg table at `version`, else at its current state. Blocking.
pub fn open_table(
    plugin: &'static iceberg_v2::Plugin,
    table: &PinnedTable,
    version: Option<&TableVersion>,
    options: &TableOpenOptions,
    on_scan: OnScanFn,
) -> PolarsResult<Arc<dyn TableScanProvider>> {
    let PinnedTable::Iceberg {
        metadata_location,
        metadata,
        cloud_options,
        storage_hint,
    } = table;
    let storage_hint = *storage_hint;
    // Such as the directory of the table.
    let may_be_directory =
        metadata.get().is_none() && !metadata_location.as_str().contains(".metadata.json");
    // Those of the catalog win over the default.
    let cloud_options = (options.cloud_options.as_ref()).or(cloud_options.as_ref());
    let storage = match (cloud_options, options.default_credential_provider) {
        (Some(cloud_options), _) => StorageOptions::Given(Some(Arc::new(cloud_options.clone()))),
        (None, None | Some(DefaultCredentialProvider::Disabled)) => StorageOptions::Given(None),
        (None, Some(provider @ DefaultCredentialProvider::Auto)) => {
            StorageOptions::Default(provider)
        },
    };
    // Files read with given options are not cached: other options may not give access.
    let scope = match &storage {
        StorageOptions::Given(None) => Some("environment"),
        StorageOptions::Default(_) => Some("auto"),
        StorageOptions::Given(Some(_)) => None,
    };
    let metadata_cache = match scope {
        Some(scope) => Some(ScopedMetadataCache {
            cache: METADATA_CACHE
                .as_ref()
                .map_err(|msg| polars_err!(ComputeError: "{msg}"))?
                .clone(),
            scope: scope.to_owned(),
            stats: Default::default(),
        }),
        None => None,
    };
    let table = IcebergTable::open_version(
        plugin,
        MetadataFile::with_bytes(metadata_location.to_string(), metadata.clone()),
        version,
        storage.clone(),
        metadata_cache.clone(),
    )
    .map_err(|e| {
        let e = with_storage_hint(e.into_polars(), storage_hint);
        match may_be_directory {
            true => e.with_hint(
                "give the path of a table metadata file, such as 't/metadata/v2.metadata.json'",
            ),
            false => e,
        }
    })?;
    Ok(Arc::new(OpenTable {
        table,
        storage,
        metadata_cache,
        storage_hint,
        on_scan,
    }))
}

/// Adds `hint` to an error of the storage, unless the plugin did.
fn with_storage_hint(e: PolarsError, hint: Option<&'static str>) -> PolarsError {
    match hint {
        Some(hint) if matches!(e, PolarsError::IO { .. }) && !e.to_string().contains(hint) => {
            e.with_hint(hint)
        },
        _ => e,
    }
}

fn request(
    metadata_file: &MetadataFile,
    snapshot_id: Option<i64>,
    schema_id: Option<i32>,
) -> iceberg_v2::Request {
    let config = polars_config::config();
    iceberg_v2::Request {
        v1: iceberg_v1::Request {
            metadata_location: metadata_file.location().to_owned(),
            snapshot_id,
            max_threads: Some(config.max_threads() as u64),
            use_metadata_statistics: true,
            verbose: config.verbose(),
            ..Default::default()
        },
        schema_id,
    }
}

/// An HTTP(S) URL without its query and fragment, which may hold a signature. Another location is
/// unchanged: its path can contain `?`.
fn without_query(location: &str) -> &str {
    let is_http = (location.split_once("://"))
        .is_some_and(|(s, _)| s.eq_ignore_ascii_case("http") || s.eq_ignore_ascii_case("https"));
    match location.find(['?', '#']) {
        Some(end) if is_http => &location[..end],
        _ => location,
    }
}

impl TableScanProvider for OpenTable {
    fn schema(&self) -> Arc<Schema> {
        self.table.schema.clone()
    }

    fn has_tight_statistics(&self) -> bool {
        true
    }

    fn on_scan(&self) -> PolarsResult<()> {
        // A table of format version 1 can have none.
        match &self.table.metadata.table_uuid {
            Some(table_uuid) => (self.on_scan)(table_uuid),
            None => Ok(()),
        }
    }

    fn plan(&self, request: &ScanRequest) -> PolarsResult<ScanResponse> {
        let names = |columns: Option<&[PlSmallStr]>| {
            columns.map(|columns| columns.iter().map(|name| name.to_string()).collect())
        };
        let plugin_request = iceberg_v1::Request {
            limit: request.limit.map(|limit| limit as u64),
            projection: names(request.projection),
            filter_columns: names(request.filter_columns),
            statistics_columns: names(request.statistics_columns),
            row_filter: request.filter.map(str::to_owned),
            ..Default::default()
        };
        let metadata_cache = (self.metadata_cache.clone()).map(|cache| ScopedMetadataCache {
            stats: Default::default(),
            ..cache
        });
        let scan = (self.table)
            .scan(
                plugin_request,
                ScanSettings::default(),
                self.storage.clone(),
                metadata_cache,
            )
            .map_err(|e| with_storage_hint(e.into_polars(), self.storage_hint))?;
        if polars_config::config().verbose() {
            // As `IcebergScanResolver` in Python.
            eprintln!(
                "iceberg: {}: load: plugin, plan: plugin, read: native",
                without_query(self.table.metadata_location())
            );
        }
        Ok(ScanResponse { scan })
    }
}
