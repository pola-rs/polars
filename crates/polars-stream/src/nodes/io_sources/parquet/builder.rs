use std::sync::Arc;

use polars_async::executor::TaskMetricAggregator;
use polars_async::primitives::wait_group::WaitGroup;
use polars_buffer::Buffer;
use polars_core::config;
use polars_core::schema::SchemaRef;
use polars_error::PolarsResult;
use polars_io::cloud::CloudOptions;
use polars_io::cloud::concurrency_config::FetchConfig;
use polars_io::prelude::{FileMetadata, ParallelStrategy, ParquetOptions};
use polars_io::utils::byte_source::{DynByteSourceBuilder, FileReadContext};
use polars_plan::dsl::{ColumnMapping, ScanFieldSelection, ScanSource};
use polars_utils::pl_str::PlSmallStr;

use super::super::shared::pipeline_budget::{ActiveScan, PipelineBudget, env_nonzero_usize};
use super::{FileReader, ParquetFileReader};
use crate::metrics::{IOMetrics, OptIOMetrics};
use crate::nodes::io_sources::multi_scan::reader_interface::builder::FileReaderBuilder;
use crate::nodes::io_sources::multi_scan::reader_interface::capabilities::ReaderCapabilities;

#[derive(Clone)]
pub struct ParquetReaderBuilder {
    pub first_metadata: Option<Arc<FileMetadata>>,
    pub bytes_per_source: Option<Buffer<u64>>,
    pub options: Arc<ParquetOptions>,
    /// The scan's column mapping (a mapped table's files name columns differently).
    pub column_mapping: Option<Arc<ColumnMapping>>,
    /// Struct fields to read of the columns not read whole.
    pub field_selection: Option<Arc<ScanFieldSelection>>,
    /// The full schema of the scan, set with `field_selection` or `prune_to_scan_schema`. The
    /// pruned struct columns are checked against it as if read whole, so that the cast policies
    /// raise as they would then.
    pub scan_schema: Option<SchemaRef>,
    /// Extra struct fields are ignored (`ScanCastOptions(extra_struct_fields="ignore")`): read
    /// only the struct fields of the dtypes in `scan_schema`, e.g. of a `schema=` that leaves some
    /// out.
    pub prune_to_scan_schema: bool,
    pub pipeline_budget: std::sync::OnceLock<PipelineBudget>,
    pub shared_prefetch_wait_group_slot: Arc<std::sync::Mutex<Option<WaitGroup>>>,
    /// Shared with every file in the scan. Only relevant for `DynByteSourceBuilder::FilePread`.
    pub file_read_context: std::sync::OnceLock<FileReadContext>,
    pub io_metrics: std::sync::OnceLock<Arc<IOMetrics>>,
    pub task_metrics: std::sync::OnceLock<Arc<TaskMetricAggregator>>,
}

impl std::fmt::Debug for ParquetReaderBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ParquetReaderBuilder")
            .field("first_metadata", &self.first_metadata)
            .field("bytes_per_source", &self.bytes_per_source)
            .field("options", &self.options)
            .field("column_mapping", &self.column_mapping)
            .field("field_selection", &self.field_selection)
            .field("scan_schema", &self.scan_schema)
            .field("prune_to_scan_schema", &self.prune_to_scan_schema)
            .field("pipeline_budget", &self.pipeline_budget)
            .field("read_context", &self.file_read_context)
            .finish()
    }
}

impl FileReaderBuilder for ParquetReaderBuilder {
    fn reader_name(&self) -> PolarsResult<PlSmallStr> {
        Ok(PlSmallStr::from_static("parquet"))
    }

    fn reader_capabilities(&self) -> PolarsResult<ReaderCapabilities> {
        use ReaderCapabilities as RC;

        let mut capabilities = RC::ROW_INDEX
            | RC::PRE_SLICE
            | RC::NEGATIVE_PRE_SLICE
            | RC::PARTIAL_FILTER
            | RC::MAPPED_COLUMN_PROJECTION
            | RC::UNORDERED_FILES;

        if matches!(
            self.options.parallel,
            ParallelStrategy::Auto | ParallelStrategy::Prefiltered
        ) {
            capabilities |= RC::FULL_FILTER;
        }

        Ok(capabilities)
    }

    fn set_execution_state(&self, execution_state: &crate::execute::StreamingExecutionState) {
        if let Some(task_metrics) = execution_state.task_metrics.clone() {
            let _ = self.task_metrics.set(task_metrics);
        }

        // Bound the number of fetches in the pipeline.
        // Together with `prefetch_kbytes_limit`; binds first for small row groups.
        let pipeline_budget = PipelineBudget::new(
            env_nonzero_usize("POLARS_ROW_GROUP_PREFETCH_SIZE"),
            env_nonzero_usize("POLARS_ROW_GROUP_PREFETCH_KBYTES_BUDGET"),
            execution_state.num_pipelines,
        );

        if config::verbose() {
            eprintln!(
                "[ParquetReaderBuilder]: {}",
                pipeline_budget.describe_limits()
            );
        }

        self.pipeline_budget.set(pipeline_budget).unwrap()
    }

    fn active_scan(&self) -> Option<ActiveScan> {
        self.pipeline_budget.get().map(PipelineBudget::active_scan)
    }

    fn set_io_metrics(&self, io_metrics: Arc<IOMetrics>) {
        let _ = self.io_metrics.set(io_metrics);
    }

    fn build_file_reader(
        &self,
        source: ScanSource,
        cloud_options: Option<Arc<CloudOptions>>,
        scan_source_idx: usize,
    ) -> PolarsResult<Box<dyn FileReader>> {
        use crate::nodes::io_sources::parquet::RowGroupPrefetchSync;

        let scan_source = source;
        let config = self.options.clone();
        let verbose = config::verbose();

        let byte_source_builder =
            if scan_source.is_cloud_url() || polars_config::config().force_async() {
                DynByteSourceBuilder::ObjectStore(FetchConfig::random_access())
            } else if scan_source.is_buffer() {
                DynByteSourceBuilder::Mmap
            } else {
                let read_context = self
                    .file_read_context
                    .get_or_init(|| FileReadContext::from_config("ParquetReaderBuilder"));
                DynByteSourceBuilder::FilePread(read_context.clone())
            };

        let pipeline_budget = self
            .pipeline_budget
            .get()
            .expect("set_execution_state must be called before build_file_reader")
            .clone();

        let reader = ParquetFileReader {
            scan_source,
            cloud_options,
            config,
            column_mapping: self.column_mapping.clone(),
            field_selection: self.field_selection.clone(),
            scan_schema: self.scan_schema.clone(),
            prune_to_scan_schema: self.prune_to_scan_schema,
            metadata: if scan_source_idx == 0 {
                self.first_metadata.clone()
            } else {
                None
            },
            file_size: self
                .bytes_per_source
                .as_ref()
                .and_then(|sizes| usize::try_from(sizes[scan_source_idx]).ok()),
            byte_source_builder,
            row_group_prefetch_sync: RowGroupPrefetchSync {
                pipeline_budget,
                shared_prefetch_wait_group_slot: Arc::clone(&self.shared_prefetch_wait_group_slot),
                prev_all_spawned: None,
                current_all_spawned: None,
            },
            io_metrics: OptIOMetrics(self.io_metrics.get().cloned()),
            task_metrics: self.task_metrics.get().cloned(),
            verbose,

            init_data: None,
        };

        Ok(Box::new(reader) as Box<dyn FileReader>)
    }
}
