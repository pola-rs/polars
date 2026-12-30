use std::num::NonZeroUsize;
use std::sync::Arc;

use polars_arrow::io::ipc::read::FileMetadata;
use polars_async::executor::TaskMetricAggregator;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::config;
use polars_core::schema::Schema;
#[cfg(feature = "ipc")]
use polars_error::PolarsResult;
use polars_io::cloud::CloudOptions;
use polars_io::cloud::concurrency_config::FetchConfig;
use polars_io::configs::cloud_footer_read_size;
use polars_io::ipc::IpcScanOptions;
use polars_plan::dsl::{ScanFieldSelection, ScanSource};
#[cfg(feature = "ipc")]
use polars_utils::pl_str::PlSmallStr;

use super::super::shared::pipeline_budget::{ActiveScan, PipelineBudget, env_nonzero_usize};
use super::{DynByteSourceBuilder, IpcFileReader};
#[cfg(feature = "ipc")]
use crate::metrics::IOMetrics;
use crate::nodes::io_sources::multi_scan::reader_interface::FileReader;
use crate::nodes::io_sources::multi_scan::reader_interface::builder::FileReaderBuilder;
use crate::nodes::io_sources::multi_scan::reader_interface::capabilities::ReaderCapabilities;

pub struct IpcReaderBuilder {
    pub first_metadata: Option<Arc<FileMetadata>>,
    pub options: Arc<IpcScanOptions>,
    /// Bytes to read from the end of a file in the first request for its footer. `None` uses
    /// `POLARS_CLOUD_FOOTER_READ_SIZE`.
    pub footer_read_size: Option<NonZeroUsize>,
    /// Struct fields to read of the columns not read whole.
    pub field_selection: Option<Arc<ScanFieldSelection>>,
    /// The full schema of the scan, set with `field_selection`. The pruned struct columns are
    /// checked against it as if read whole, so that the cast policies raise as they would then.
    pub scan_schema: Option<Arc<Schema>>,
    pub pipeline_budget: std::sync::OnceLock<PipelineBudget>,
    pub shared_prefetch_wait_group_slot: Arc<std::sync::Mutex<Option<WaitGroup>>>,
    pub io_metrics: std::sync::OnceLock<Arc<IOMetrics>>,
    pub task_metrics: std::sync::OnceLock<Arc<TaskMetricAggregator>>,
}

impl std::fmt::Debug for IpcReaderBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IpcBuilder")
            .field("first_metadata", &self.first_metadata)
            .field("options", &self.options)
            .field("footer_read_size", &self.footer_read_size)
            .field("field_selection", &self.field_selection)
            .field("scan_schema", &self.scan_schema)
            .field("pipeline_budget", &self.pipeline_budget)
            .finish()
    }
}

#[cfg(feature = "ipc")]
impl FileReaderBuilder for IpcReaderBuilder {
    fn reader_name(&self) -> PolarsResult<PlSmallStr> {
        Ok(PlSmallStr::from_static("ipc"))
    }

    fn reader_capabilities(&self) -> PolarsResult<ReaderCapabilities> {
        use ReaderCapabilities as RC;

        let mut capabilities = RC::ROW_INDEX | RC::PRE_SLICE | RC::UNORDERED_FILES;
        // The reader only uses a predicate to skip whole record batches by the footer
        // statistics. It does not filter rows within the record batches it reads, hence partial.
        if self.options.use_footer_statistics {
            capabilities |= RC::PARTIAL_FILTER;
        }
        Ok(capabilities)
    }

    fn set_execution_state(&self, execution_state: &crate::execute::StreamingExecutionState) {
        if let Some(task_metrics) = execution_state.task_metrics.clone() {
            self.task_metrics.set(task_metrics).ok().unwrap();
        }

        let pipeline_budget = PipelineBudget::new(
            env_nonzero_usize("POLARS_RECORD_BATCH_PREFETCH_SIZE"),
            env_nonzero_usize("POLARS_RECORD_BATCH_PREFETCH_KBYTES_BUDGET"),
            execution_state.num_pipelines,
        );

        if config::verbose() {
            eprintln!("[IpcReaderBuilder]: {}", pipeline_budget.describe_limits());
        }

        self.pipeline_budget.set(pipeline_budget).unwrap()
    }

    fn active_scan(&self) -> Option<ActiveScan> {
        self.pipeline_budget.get().map(PipelineBudget::active_scan)
    }

    fn set_io_metrics(&self, io_metrics: Arc<IOMetrics>) {
        self.io_metrics.set(io_metrics).ok().unwrap()
    }

    fn build_file_reader(
        &self,
        source: ScanSource,
        cloud_options: Option<Arc<CloudOptions>>,
        scan_source_idx: usize,
    ) -> PolarsResult<Box<dyn FileReader>> {
        use crate::metrics::OptIOMetrics;
        use crate::nodes::io_sources::ipc::RecordBatchPrefetchSync;

        let scan_source = source;
        let config = self.options.clone();
        let verbose = config::verbose();

        let metadata = if scan_source_idx == 0 {
            self.first_metadata.clone()
        } else {
            None
        };

        let byte_source_builder =
            if scan_source.is_cloud_url() || polars_config::config().force_async() {
                DynByteSourceBuilder::ObjectStore(FetchConfig::random_access())
            } else {
                DynByteSourceBuilder::Mmap
            };

        let pipeline_budget = self
            .pipeline_budget
            .get()
            .expect("set_execution_state must be called before build_file_reader")
            .clone();

        let reader = IpcFileReader {
            scan_source,
            cloud_options,
            config,
            footer_read_size: self
                .footer_read_size
                .map_or_else(cloud_footer_read_size, NonZeroUsize::get),
            field_selection: self.field_selection.clone(),
            scan_schema: self.scan_schema.clone(),
            metadata,
            byte_source_builder,
            record_batch_prefetch_sync: RecordBatchPrefetchSync {
                pipeline_budget,
                shared_prefetch_wait_group_slot: Arc::clone(&self.shared_prefetch_wait_group_slot),
                prev_all_spawned: None,
                current_all_spawned: None,
            },
            io_metrics: OptIOMetrics(self.io_metrics.get().cloned()),
            task_metrics: self.task_metrics.get().cloned(),
            verbose,
            init_data: None,
            checked: self.options.checked,
        };

        Ok(Box::new(reader) as Box<dyn FileReader>)
    }
}
