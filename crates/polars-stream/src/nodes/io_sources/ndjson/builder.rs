use std::sync::Arc;

use polars_async::executor::TaskMetricAggregator;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::config;
use polars_core::schema::SchemaRef;
#[cfg(feature = "json")]
use polars_error::PolarsResult;
use polars_io::cloud::CloudOptions;
use polars_io::cloud::concurrency_config::FetchConfig;
#[cfg(feature = "json")]
use polars_io::metrics::IOMetrics;
use polars_io::utils::byte_source::FileReadContext;
use polars_plan::dsl::{ExtraColumnsPolicy, NDJsonReadOptions, ScanSource};
#[cfg(feature = "json")]
use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;

use super::{DynByteSourceBuilder, FileReader, NDJsonFileReader};
use crate::nodes::io_sources::multi_scan::reader_interface::builder::FileReaderBuilder;
use crate::nodes::io_sources::multi_scan::reader_interface::capabilities::ReaderCapabilities;
use crate::nodes::io_sources::ndjson::chunk_reader::ChunkReaderBuilder;
use crate::nodes::io_sources::shared::file_init::{CLOUD_PRE_INIT_LIMIT, prefetch_limits};

pub struct NDJsonReaderBuilder {
    pub options: Arc<NDJsonReadOptions>,
    /// The full file schema.
    pub file_schema: SchemaRef,
    /// Applies to keys at every level. Taken from the scan, since row-count reads pass defaults.
    pub extra_columns_policy: ExtraColumnsPolicy,
    pub prefetch_limit: RelaxedCell<usize>,
    pub local_prefetch_limit: RelaxedCell<usize>,
    pub prefetch_semaphore: std::sync::OnceLock<Arc<tokio::sync::Semaphore>>,
    pub shared_prefetch_wait_group_slot: Arc<std::sync::Mutex<Option<WaitGroup>>>,
    /// Read-ahead carried across the scan's files, see `ChunkPrefetchSync::progressive_carry`.
    pub progressive_carry: Arc<std::sync::atomic::AtomicUsize>,
    /// Batches sent by the scan's sliced reads, see `NDJsonFileReader::slice_ramp_batches`.
    pub slice_ramp_batches: Arc<std::sync::atomic::AtomicUsize>,
    pub io_metrics: std::sync::OnceLock<Arc<IOMetrics>>,
    pub task_metrics: std::sync::OnceLock<Arc<TaskMetricAggregator>>,
    /// Shared with every file in the scan. Only relevant for `DynByteSourceBuilder::FilePread`.
    pub file_read_context: std::sync::OnceLock<FileReadContext>,
}

impl std::fmt::Debug for NDJsonReaderBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NDJsonReaderBuilder")
            .field("ignore_errors", &self.options.ignore_errors)
            .field("prefetch_limit", &self.prefetch_limit)
            .field("local_prefetch_limit", &self.local_prefetch_limit)
            .field("prefetch_semaphore", &self.prefetch_semaphore)
            .field("file_read_context", &self.file_read_context)
            .finish()
    }
}

pub fn ndjson_reader_capabilities() -> ReaderCapabilities {
    use ReaderCapabilities as RC;

    RC::ROW_INDEX | RC::PRE_SLICE | RC::NEGATIVE_PRE_SLICE
}

#[cfg(feature = "json")]
impl FileReaderBuilder for NDJsonReaderBuilder {
    fn reader_name(&self) -> PolarsResult<PlSmallStr> {
        Ok(PlSmallStr::from_static("ndjson"))
    }

    fn reader_capabilities(&self) -> PolarsResult<ReaderCapabilities> {
        Ok(ndjson_reader_capabilities())
    }

    fn set_execution_state(&self, execution_state: &crate::execute::StreamingExecutionState) {
        if let Some(task_metrics) = execution_state.task_metrics.clone() {
            self.task_metrics.set(task_metrics).ok().unwrap();
        }

        // The maximum number of chunks actively being prefetched at any given point in time.
        let (prefetch_limit, local_prefetch_limit) = prefetch_limits(
            "POLARS_NDJSON_CHUNK_PREFETCH_LIMIT",
            execution_state.num_pipelines,
        );

        self.prefetch_limit.store(prefetch_limit);
        self.local_prefetch_limit.store(local_prefetch_limit);

        if config::verbose() {
            eprintln!(
                "[NDJsonReaderBuilder]: prefetch_limit: {prefetch_limit}, \
                local_prefetch_limit: {local_prefetch_limit}"
            );
        }

        self.prefetch_semaphore
            .set(Arc::new(tokio::sync::Semaphore::new(prefetch_limit)))
            .unwrap()
    }

    fn set_io_metrics(&self, io_metrics: Arc<IOMetrics>) {
        self.io_metrics.set(io_metrics).ok().unwrap()
    }

    fn preferred_remote_pre_init(&self) -> Option<usize> {
        Some(CLOUD_PRE_INIT_LIMIT)
    }

    fn build_file_reader(
        &self,
        source: ScanSource,
        cloud_options: Option<Arc<CloudOptions>>,
        _scan_source_idx: usize,
    ) -> PolarsResult<Box<dyn FileReader>> {
        use crate::metrics::OptIOMetrics;
        use crate::nodes::io_sources::shared::file_init::ChunkPrefetchSync;

        let scan_source = source;
        let chunk_reader_builder = ChunkReaderBuilder::NDJson {
            ignore_errors: self.options.ignore_errors,
            file_schema: self.file_schema.clone(),
            raise_on_extra_keys: matches!(self.extra_columns_policy, ExtraColumnsPolicy::Raise),
            source: match &scan_source {
                ScanSource::Path(path) => Some(strip_url_secrets(path)),
                ScanSource::File(_) | ScanSource::Buffer(_) => None,
            },
        };
        let verbose = config::verbose();

        let byte_source_builder =
            if scan_source.is_cloud_url() || polars_config::config().force_async() {
                DynByteSourceBuilder::ObjectStore(FetchConfig::streaming())
            } else if scan_source.is_buffer() {
                DynByteSourceBuilder::Mmap
            } else {
                let read_context = self
                    .file_read_context
                    .get_or_init(|| FileReadContext::from_config("NDJsonReaderBuilder"));
                DynByteSourceBuilder::FilePread(read_context.clone())
            };

        let reader = NDJsonFileReader {
            scan_source,
            cloud_options,
            chunk_reader_builder,
            count_rows_fn: polars_io::ndjson::count_rows,
            verbose,
            byte_source_builder,
            chunk_prefetch_sync: ChunkPrefetchSync {
                prefetch_limit: self.prefetch_limit.load(),
                local_prefetch_limit: self.local_prefetch_limit.load(),
                prefetch_semaphore: Arc::clone(self.prefetch_semaphore.get().unwrap()),
                shared_prefetch_wait_group_slot: Arc::clone(&self.shared_prefetch_wait_group_slot),
                progressive_carry: Arc::clone(&self.progressive_carry),
                prev_all_spawned: None,
                current_all_spawned: None,
            },
            init_data: None,
            io_metrics: OptIOMetrics(self.io_metrics.get().cloned()),
            task_metrics: self.task_metrics.get().cloned(),
            slice_ramp_batches: Arc::clone(&self.slice_ramp_batches),
        };

        Ok(Box::new(reader) as _)
    }
}

/// `path` without the query, fragment or HTTP credentials of a URL, for error messages.
#[cfg(feature = "json")]
fn strip_url_secrets(path: &polars_utils::pl_path::PlPath) -> PlSmallStr {
    use polars_utils::pl_path::CloudScheme;

    let Some(scheme) = path.scheme() else {
        return path.as_str().into();
    };
    let rest = path.strip_scheme();
    let prefix = &path.as_str()[..path.as_str().len() - rest.len()];
    let rest = rest.split(['?', '#']).next().unwrap_or_default();
    let (authority, tail) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    // Elsewhere (e.g. `abfss://container@account`), the part before `@` isn't a credential.
    let authority = match authority.rsplit_once('@') {
        Some((_, host)) if matches!(scheme, CloudScheme::Http | CloudScheme::Https) => host,
        _ => authority,
    };
    polars_utils::format_pl_smallstr!("{prefix}{authority}{tail}")
}
