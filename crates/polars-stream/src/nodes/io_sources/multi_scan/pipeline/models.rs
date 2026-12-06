//! Structures for holding data.
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use components::row_deletions::ExternalFilterMask;
use polars_async::executor::{AbortOnDropHandle, TaskMetricAggregator};
use polars_async::primitives::connector;
use polars_async::primitives::wait_group::WaitToken;
use polars_core::prelude::PlHashMap;
use polars_core::schema::SchemaRef;
use polars_error::PolarsResult;
use polars_io::RowIndex;
use polars_plan::dsl::{CastColumnsPolicy, ExtraColumnsPolicy, MissingColumnsPolicy, ScanSource};
use polars_plan::plans::hive::HivePartitionsDf;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::row_counter::RowCounter;
use polars_utils::slice_enum::Slice;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::nodes::io_sources::multi_scan::components;
use crate::nodes::io_sources::multi_scan::components::bridge::{BridgeRecvPort, BridgeState};
use crate::nodes::io_sources::multi_scan::components::equality_keys::EqualityProbeRead;
use crate::nodes::io_sources::multi_scan::components::forbid_extra_columns::ForbidExtraColumns;
use crate::nodes::io_sources::multi_scan::components::physical_slice::PhysicalSlice;
use crate::nodes::io_sources::multi_scan::components::predicate::Predicate;
use crate::nodes::io_sources::multi_scan::components::projection::builder::ProjectionBuilder;
use crate::nodes::io_sources::multi_scan::pipeline::tasks::post_apply_extra_ops::PostApplyExtraOps;
use crate::nodes::io_sources::multi_scan::reader_interface::capabilities::ReaderCapabilities;
use crate::nodes::io_sources::multi_scan::reader_interface::{
    FetchStrategy, FileReader, FileReaderCallbacks,
};
use crate::pipe::PortSender;

pub struct InitializedPipelineState {
    pub task_handle: AbortOnDropHandle<PolarsResult<()>>,
    pub phase_channel_tx: connector::Sender<(PortSender, WaitToken)>,
    pub bridge_state: Arc<Mutex<BridgeState>>,
}

/// Anything aside from reading columns from the file. E.g. row_index, slice, predicate etc.
///
/// Note that hive partition columns are tracked separately.
#[derive(Debug, Default, Clone)]
pub struct ExtraOperations {
    // Note: These fields are ordered according to when they (should be) applied.
    pub row_index: Option<RowIndex>,
    /// Index of the row index column in the final output.
    pub row_index_col_idx: usize,
    pub pre_slice: Option<Slice>,
    pub include_file_paths: Option<PlSmallStr>,
    /// Index of the file path column in the final output.
    pub file_path_col_idx: usize,
    pub predicate: Option<Predicate>,
}

impl ExtraOperations {
    pub(super) fn has_row_index_or_slice(&self) -> bool {
        self.row_index.is_some() || self.pre_slice.is_some()
    }
}

pub struct ResolvedSliceInfo {
    /// In the negative slice case this can be a non-zero starting position.
    pub scan_source_idx: usize,
    /// In the negative slice case this will hold a row index with the offset adjusted.
    pub row_index: Option<RowIndex>,
    /// Resolved positive slice.
    pub pre_slice: Option<Slice>,
    /// If we resolved a negative slice we keep the initialized readers here (with a limit). For
    /// Parquet this can save a duplicate metadata fetch/decode.
    ///
    /// This will be in-order - i.e. `pop_front()` corresponds to the next reader.
    ///
    /// `Option(scan_source_idx, Deque(file_reader, n_rows))`
    #[expect(clippy::type_complexity)]
    pub initialized_readers: Option<(usize, VecDeque<(Box<dyn FileReader>, RowCounter)>)>,
    pub row_deletions: PlHashMap<usize, ExternalFilterMask>,
}

/// Constant over the file list.
#[derive(Clone)]
pub(super) struct StartReaderArgsConstant {
    pub(super) hive_parts: Option<Arc<HivePartitionsDf>>,
    pub(super) final_output_schema: SchemaRef,
    /// See `MultiScanConfig::output_schema_after_predicate`.
    pub(super) output_schema_after_predicate: Option<SchemaRef>,
    pub(super) reader_capabilities: ReaderCapabilities,
    pub(super) file_projection_builder: ProjectionBuilder,
    pub(super) cast_columns_policy: CastColumnsPolicy,
    pub(super) extra_columns_policy: ExtraColumnsPolicy,
    pub(super) missing_columns_policy: MissingColumnsPolicy,
    pub(super) forbid_extra_columns: Option<ForbidExtraColumns>,
    pub(super) num_pipelines: usize,
    pub(super) disable_morsel_split: bool,
    pub(super) maintain_order: bool,
    pub(super) ordered_files: bool,
    /// Precomputed last-morsel split factor; see `BeginReadArgs::last_morsel_pipelines`.
    pub(super) last_morsel_pipelines: usize,
    pub(super) verbose: bool,
    pub(super) task_metrics: Option<Arc<TaskMetricAggregator>>,
}

pub(super) struct StartReaderArgsPerFile {
    pub(super) scan_source: ScanSource,
    pub(super) scan_source_idx: usize,
    pub(super) reader: Box<dyn FileReader>,
    pub(super) pre_slice_this_file: Option<PhysicalSlice>,
    pub(super) extra_ops_this_file: ExtraOperations,
    pub(super) callbacks: FileReaderCallbacks,
    pub(super) external_filter_mask: Option<ExternalFilterMask>,
    pub(super) equality_probe: Option<EqualityProbeRead>,
    /// Number of files that can be read at the same time as this file.
    pub(super) max_concurrent_scans: usize,
    pub(super) fetch_strategy: FetchStrategy,
}

/// Files are emitted in the order their morsels are ready: readers run concurrently, bounded by
/// `reader_slots`, and their morsels merge through a channel of `merge_capacity`.
#[derive(Clone)]
pub(super) struct UnorderedFiles {
    pub(super) reader_slots: Arc<Semaphore>,
    pub(super) merge_capacity: usize,
}

/// Limits the bytes of local, uncompressed files that are read at the same time.
#[derive(Clone)]
pub(super) struct ReadBytesLimit {
    /// One permit per KiB, as permits are counted in `u32`.
    permits: Arc<Semaphore>,
    max_permits: u32,
}

impl ReadBytesLimit {
    pub(super) fn new(max_bytes: usize) -> Self {
        let max_permits = u32::try_from(max_bytes.div_ceil(1024))
            .unwrap_or(u32::MAX)
            .max(1);
        Self {
            permits: Arc::new(Semaphore::new(max_permits as usize)),
            max_permits,
        }
    }

    fn permits_for(&self, bytes: usize) -> u32 {
        u32::try_from(bytes.div_ceil(1024))
            .unwrap_or(u32::MAX)
            .clamp(1, self.max_permits)
    }

    /// Waits until `bytes` can be read. A file larger than the limit waits for the full limit.
    pub(super) async fn acquire(&self, bytes: usize) -> OwnedSemaphorePermit {
        self.permits
            .clone()
            .acquire_many_owned(self.permits_for(bytes))
            .await
            .unwrap()
    }

    /// Number of files of `bytes` that fit in the limit at the same time.
    pub(super) fn max_files(&self, bytes: usize) -> usize {
        (self.max_permits / self.permits_for(bytes)) as usize
    }
}

/// A reader that has been started but not yet attached to the bridge.
pub(super) struct StartedReader {
    pub(super) handle: AbortOnDropHandle<PolarsResult<StartedReaderState>>,
    /// Dropped once attached; the starter waits on it with a single concurrent scan.
    pub(super) wait_token: WaitToken,
    /// Held until the reader is done when files are emitted unordered.
    pub(super) slot: Option<OwnedSemaphorePermit>,
    /// Held until the reader is done, for readers with a `local_read_size`.
    pub(super) read_bytes: Option<OwnedSemaphorePermit>,
}

/// State for a reader that has been started.
pub(super) struct StartedReaderState {
    pub(super) output: StartedReaderOutput,
    pub(super) reader_handle: AbortOnDropHandle<PolarsResult<()>>,
}

pub(super) enum StartedReaderOutput {
    Bridge {
        bridge_recv_port: BridgeRecvPort,
        post_apply_pipeline_handle: Option<AbortOnDropHandle<PolarsResult<()>>>,
    },
    /// The attach loop submits this file's work to the ordered pool.
    Pool(PostApplyExtraOps),
}
