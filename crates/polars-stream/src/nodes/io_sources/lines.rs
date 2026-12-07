use std::sync::Arc;

use polars_async::executor::TaskMetricAggregator;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::config;
use polars_error::PolarsResult;
use polars_io::cloud::CloudOptions;
use polars_io::cloud::concurrency_config::FetchConfig;
use polars_io::metrics::IOMetrics;
use polars_io::utils::byte_source::{DynByteSourceBuilder, FileReadContext};
use polars_plan::dsl::ScanSource;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;

use crate::nodes::io_sources::multi_scan::reader_interface::FileReader;
use crate::nodes::io_sources::multi_scan::reader_interface::builder::FileReaderBuilder;
use crate::nodes::io_sources::multi_scan::reader_interface::capabilities::ReaderCapabilities;
use crate::nodes::io_sources::ndjson::NDJsonFileReader;
use crate::nodes::io_sources::ndjson::builder::ndjson_reader_capabilities;
use crate::nodes::io_sources::ndjson::chunk_reader::ChunkReaderBuilder;
use crate::nodes::io_sources::shared::file_init::{CLOUD_PRE_INIT_LIMIT, prefetch_limits};

pub struct LineReaderBuilder {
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
    pub file_read_context: std::sync::OnceLock<FileReadContext>,
}

impl std::fmt::Debug for LineReaderBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LineReaderBuilder")
            .field("prefetch_limit", &self.prefetch_limit)
            .field("local_prefetch_limit", &self.local_prefetch_limit)
            .field("prefetch_semaphore", &self.prefetch_semaphore)
            .field("file_read_context", &self.file_read_context)
            .finish()
    }
}

impl FileReaderBuilder for LineReaderBuilder {
    fn reader_name(&self) -> PolarsResult<PlSmallStr> {
        Ok(PlSmallStr::from_static("line"))
    }

    fn reader_capabilities(&self) -> PolarsResult<ReaderCapabilities> {
        Ok(ndjson_reader_capabilities())
    }

    fn set_execution_state(&self, execution_state: &crate::execute::StreamingExecutionState) {
        if let Some(task_metrics) = execution_state.task_metrics.clone() {
            self.task_metrics.set(task_metrics).ok().unwrap();
        }

        // The maximum number of chunks actively being prefetched at any point in time.
        let (prefetch_limit, local_prefetch_limit) = prefetch_limits(
            "POLARS_LINES_CHUNK_PREFETCH_LIMIT",
            execution_state.num_pipelines,
        );

        self.prefetch_limit.store(prefetch_limit);
        self.local_prefetch_limit.store(local_prefetch_limit);

        if config::verbose() {
            eprintln!(
                "[LineReaderBuilder]: prefetch_limit: {prefetch_limit}, \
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
        let chunk_reader_builder = ChunkReaderBuilder::Lines;
        let verbose = config::verbose();

        // Note: Rows are split from a copy of each batch (see `ChunkReader::Lines`), so the output
        // keeps neither the chunks that `pread` returns nor file-backed pages alive.
        let byte_source_builder =
            if scan_source.is_cloud_url() || polars_config::config().force_async() {
                DynByteSourceBuilder::ObjectStore(FetchConfig::streaming())
            } else if scan_source.is_buffer() {
                DynByteSourceBuilder::Mmap
            } else {
                let read_context = self
                    .file_read_context
                    .get_or_init(|| FileReadContext::from_config("LineReaderBuilder"));
                DynByteSourceBuilder::FilePread(read_context.clone())
            };

        // Leverage the existing NDJson code path and line counting functionality.
        let reader = NDJsonFileReader {
            scan_source,
            cloud_options,
            chunk_reader_builder,
            count_rows_fn: polars_io::scan_lines::count_lines,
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
