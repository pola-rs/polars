use std::io::Cursor;
use std::ops::Range;
use std::sync::Arc;

use async_trait::async_trait;
use futures::future::Either;
use futures::stream::FuturesUnordered;
use futures::{FutureExt, StreamExt};
use polars_arrow::io::ipc::read::{Dictionaries, read_dictionary_block};
use polars_async::executor::{self, JoinHandle, TaskMetricAggregator, TaskPriority};
use polars_async::primitives::wait_group::{WaitGroup, WaitToken};
use polars_buffer::Buffer;
use polars_config::config;
use polars_core::prelude::{ArrowDataType, ArrowSchema, DataType};
use polars_core::runtime::ASYNC;
use polars_core::schema::Schema;
use polars_core::utils::polars_arrow::io::ipc::read::{
    BlockReader, FileMetadata, ProjectionInfo, prepare_projection, read_file_metadata,
};
use polars_error::constants::LENGTH_LIMIT_MSG;
use polars_error::{ErrString, PolarsError, PolarsResult, polars_err, polars_warn};
use polars_io::cloud::CloudOptions;
use polars_io::ipc::IpcScanOptions;
use polars_io::ipc::pl_ipc_metadata::{POLARS_IPC_METADATA_KEY, PlIpcMetadata};
use polars_io::utils::byte_source::{
    BufferByteSource, ByteSource, DynByteSource, DynByteSourceBuilder,
};
use polars_plan::dsl::{MissingColumnsPolicy, ScanFieldSelection, ScanSource};
use polars_utils::IdxSize;
use polars_utils::bool::UnsafeBool;
use polars_utils::mem::prefetch::get_memory_prefetch_func;
use polars_utils::scratch_vec::ScratchVec;
use polars_utils::slice_enum::Slice;
use record_batch_data_fetch::RecordBatchDataFetcher;
use record_batch_decode::RecordBatchDecoder;
use tokio::sync::Semaphore;

use super::multi_scan::reader_interface::BeginReadArgs;
use super::multi_scan::reader_interface::output::FileReaderOutputRecv;
use crate::metrics::OptIOMetrics;
use crate::morsel::{Morsel, MorselSeq, SourceToken, get_ideal_morsel_size};
use crate::nodes::io_sources::ipc::metadata::read_ipc_metadata_bytes;
use crate::nodes::io_sources::multi_scan::components::column_selector::ColumnSelector;
use crate::nodes::io_sources::multi_scan::components::column_selector::builder::ColumnSelectorBuilder;
use crate::nodes::io_sources::multi_scan::reader_interface::output::FileReaderOutputSend;
use crate::nodes::io_sources::multi_scan::reader_interface::{
    FileReader, FileReaderCallbacks, calc_row_position_after_slice,
};
use crate::nodes::io_sources::shared::morsels::split_to_morsels;
use crate::nodes::io_sources::shared::pipeline_budget::PipelineBudget;
use crate::utils::tokio_handle_ext::AbortOnDropHandle;

pub mod builder;
mod metadata;
mod record_batch_data_fetch;
mod record_batch_decode;
mod statistics;

const ROW_COUNT_OVERFLOW_ERR: PolarsError = PolarsError::ComputeError(ErrString::new_static(
    "\
IPC file produces more than 2^32 rows; \
consider compiling with polars-bigidx feature (pip install polars[rt64])",
));

struct IpcFileReader {
    scan_source: ScanSource,
    cloud_options: Option<Arc<CloudOptions>>,
    config: Arc<IpcScanOptions>,
    /// Bytes to read from the end of the file in the first request for its footer.
    footer_read_size: usize,
    /// Struct fields to read of the columns not read whole.
    field_selection: Option<Arc<ScanFieldSelection>>,
    /// The full schema of the scan, set with `field_selection`.
    scan_schema: Option<Arc<Schema>>,
    metadata: Option<Arc<FileMetadata>>,
    byte_source_builder: DynByteSourceBuilder,
    record_batch_prefetch_sync: RecordBatchPrefetchSync,
    io_metrics: OptIOMetrics,
    task_metrics: Option<Arc<TaskMetricAggregator>>,
    verbose: bool,
    init_data: Option<InitializedState>,
    checked: UnsafeBool,
}

struct RecordBatchPrefetchSync {
    /// Request throttling, by count and by memory.
    pipeline_budget: PipelineBudget,
    shared_prefetch_wait_group_slot: Arc<std::sync::Mutex<Option<WaitGroup>>>,

    /// Waits for the previous reader to finish spawning prefetches.
    prev_all_spawned: Option<WaitGroup>,
    /// Dropped once the current reader has finished spawning prefetches.
    current_all_spawned: Option<WaitToken>,
}

#[derive(Clone)]
struct InitializedState {
    file_metadata: Arc<FileMetadata>,
    file_pl_metadata: Option<Arc<PlIpcMetadata>>,
    byte_source: Arc<DynByteSource>,
    dictionaries: Arc<Option<Dictionaries>>,
}

#[async_trait]
impl FileReader for IpcFileReader {
    async fn initialize(&mut self) -> PolarsResult<()> {
        if self.init_data.is_some() {
            return Ok(());
        }

        let verbose = self.verbose;
        let scan_source = self.scan_source.clone();
        let byte_source_builder = self.byte_source_builder.clone();
        let cloud_options = self.cloud_options.clone();
        let io_metrics = self.io_metrics.clone();

        let byte_source = ASYNC
            .spawn(async move {
                scan_source
                    .as_scan_source_ref()
                    .to_dyn_byte_source(
                        &byte_source_builder,
                        cloud_options.as_deref(),
                        io_metrics.0,
                    )
                    .await
            })
            .await
            .unwrap()?;

        let mut byte_source = Arc::new(byte_source);

        let file_metadata = if let Some(v) = self.metadata.clone() {
            v
        } else {
            let (metadata_bytes, opt_full_bytes) = {
                let byte_source = byte_source.clone();
                let footer_read_size = self.footer_read_size;

                ASYNC
                    .spawn(async move {
                        read_ipc_metadata_bytes(&byte_source, footer_read_size, verbose).await
                    })
                    .await
                    .unwrap()?
            };

            if let Some(full_bytes) = opt_full_bytes {
                byte_source = Arc::new(DynByteSource::Buffer(BufferByteSource(full_bytes)));
            }

            Arc::new(read_file_metadata(&mut std::io::Cursor::new(
                metadata_bytes,
            ))?)
        };

        let dictionaries = {
            let byte_source_async = byte_source.clone();
            let metadata_async = file_metadata.clone();
            let checked = self.checked;
            let dictionaries = ASYNC
                .spawn(async move {
                    read_dictionaries(&byte_source_async, metadata_async, verbose, checked).await
                })
                .await
                .unwrap()?;
            Arc::new(Some(dictionaries))
        };

        let file_pl_metadata = PlIpcMetadata::from_ipc_footer(&file_metadata).map(Arc::new);

        if file_pl_metadata.is_none()
            && file_metadata
                .custom_metadata
                .as_ref()
                .is_some_and(|md| md.contains_key(POLARS_IPC_METADATA_KEY))
        {
            polars_warn!(
                "ignoring unusable Polars metadata in IPC file, \
                reading row counts from the record batches instead"
            );
        }

        self.init_data = Some(InitializedState {
            file_metadata,
            byte_source,
            dictionaries,
            file_pl_metadata,
        });

        Ok(())
    }

    fn prepare_read(&mut self) -> PolarsResult<()> {
        let wait_group_this_reader = WaitGroup::default();
        let prefetch_all_spawned_token = wait_group_this_reader.token();

        let prev_wait_group: Option<WaitGroup> = self
            .record_batch_prefetch_sync
            .shared_prefetch_wait_group_slot
            .try_lock()
            .unwrap()
            .replace(wait_group_this_reader);

        self.record_batch_prefetch_sync.prev_all_spawned = prev_wait_group;
        self.record_batch_prefetch_sync.current_all_spawned = Some(prefetch_all_spawned_token);

        Ok(())
    }

    /// Zero for a file without rows in a scan that uses footer statistics, `None` otherwise.
    ///
    /// The scan skips a file without rows. Such a scan gets a predicate, so it would otherwise
    /// check the casts of the file up front, which a read without a predicate does not.
    async fn fast_n_rows_in_file(&mut self) -> PolarsResult<Option<IdxSize>> {
        if !self.config.use_footer_statistics {
            return Ok(None);
        }
        let data = self.init_data.as_ref().unwrap();
        let has_rows = match &data.file_pl_metadata {
            Some(md) => md.num_rows().is_some_and(|n| n > 0),
            None => !data.file_metadata.blocks.is_empty(),
        };
        Ok((!has_rows).then_some(0))
    }

    async fn file_schema(&mut self) -> PolarsResult<Arc<Schema>> {
        let file_schema = &self.init_data.as_ref().unwrap().file_metadata.schema;
        Ok(ReadDtypes::new(file_schema, self.field_selection.as_deref())?.file_schema(file_schema))
    }

    fn begin_read(
        &mut self,
        args: BeginReadArgs,
    ) -> PolarsResult<(FileReaderOutputRecv, JoinHandle<PolarsResult<()>>)> {
        let verbose = self.verbose;

        // Initialize.
        let InitializedState {
            file_metadata,
            file_pl_metadata,
            byte_source,
            dictionaries,
        } = self.init_data.clone().unwrap();

        let BeginReadArgs {
            projection,
            row_index,
            pre_slice: pre_slice_arg,
            predicate,
            drop_columns_after_predicate: _,
            cast_columns_policy,
            extra_columns_policy: _,
            missing_columns_policy: _,
            num_pipelines,
            disable_morsel_split,
            maintain_order,
            last_morsel_pipelines,
            fetch_strategy: _,
            callbacks:
                FileReaderCallbacks {
                    file_schema_tx,
                    mut n_rows_in_file_tx,
                    mut row_position_on_end_tx,
                },
        } = args;

        debug_assert!(!matches!(pre_slice_arg, Some(Slice::Negative { .. })));

        // With a predicate, the projection can cast columns or name columns missing from the file.
        // The file columns are read as they are, and the multi-scan casts and inserts afterwards.
        let projected_schema = projection
            .get_plain_pre_projection()
            .projected_schema()
            .clone();

        let read_dtypes = ReadDtypes::new(&file_metadata.schema, self.field_selection.as_deref())?;
        let pruned_dtypes = read_dtypes.pruned.clone();

        // Check the cast policies on the pruned columns as if they were read whole, so that e.g. a
        // struct field missing from the file raises as it does without the pruning. Read whole,
        // the check runs on the file's first non-empty morsel, so the error is raised there too:
        // a file without rows does not raise.
        let mut cast_policy_err: Option<PolarsError> = None;
        if let (Some(field_selection), Some(scan_schema)) =
            (self.field_selection.as_deref(), &self.scan_schema)
        {
            for name in field_selection.0.keys() {
                let (Some(idx), Some(scan_dtype)) =
                    (file_metadata.schema.index_of(name), scan_schema.get(name))
                else {
                    continue;
                };
                if !projected_schema.contains(name) {
                    continue;
                }
                if let Err(err) = (ColumnSelectorBuilder {
                    cast_columns_policy: cast_columns_policy.clone(),
                    missing_columns_policy: MissingColumnsPolicy::Raise,
                })
                .attach_transforms(
                    ColumnSelector::Position(0),
                    &read_dtypes.full[idx],
                    scan_dtype,
                    name,
                ) {
                    cast_policy_err = Some(err);
                    break;
                }
            }
        }

        // Handle callbacks that are ready now.
        if let Some(file_schema_tx) = file_schema_tx {
            _ = file_schema_tx.send(read_dtypes.file_schema(&file_metadata.schema));
        }

        // Avoid materializing projection info if we are projecting all the columns of this file.
        let projection_indices: Option<Arc<[usize]>> = if let Some(first_mismatch_idx) =
            (0..usize::min(file_metadata.schema.len(), projected_schema.len())).find(|&i| {
                file_metadata.schema.get_at_index(i).unwrap().0
                    != projected_schema.get_at_index(i).unwrap().0
            }) {
            Some(
                (0..first_mismatch_idx)
                    .chain(
                        (first_mismatch_idx..projected_schema.len()).filter_map(|i| {
                            file_metadata
                                .schema
                                .index_of(projected_schema.get_at_index(i).unwrap().0)
                        }),
                    )
                    .collect(),
            )
        } else if file_metadata.schema.len() > projected_schema.len() {
            // Names match up to projected schema len.
            Some((0..projected_schema.len()).collect())
        } else {
            // Name order matches up to `file_metadata.schema.len()`, we are projecting all columns
            // in this file.
            None
        };

        // Unstable.
        let read_statistics_flags = self.config.record_batch_statistics;

        if verbose {
            eprintln!(
                "[IpcFileReader]: \
                project: {} / {}, \
                pre_slice: {:?}, \
                read_record_batch_statistics_flags: {}, \
                maintain_order: {}\
                ",
                projection_indices
                    .as_ref()
                    .map_or(file_metadata.schema.len(), |x| x.len()),
                file_metadata.schema.len(),
                pre_slice_arg,
                read_statistics_flags,
                maintain_order,
            )
        }

        let projection_info: Option<ProjectionInfo> = projection_indices
            .as_deref()
            .map(|indices| prepare_projection(&file_metadata.schema, indices.to_vec()));
        let projection_info = Arc::new(projection_info);

        let schema = projection_info.as_ref().as_ref().map_or(
            file_metadata.schema.as_ref(),
            |ProjectionInfo { schema, .. }| schema,
        );
        let pl_schema = Arc::new(
            schema
                .iter()
                .map(|(n, f)| {
                    let dtype = match file_metadata.schema.index_of(n) {
                        Some(idx) => read_dtypes.decoded_dtype(idx).clone(),
                        None => DataType::from_arrow_field(f)?,
                    };
                    Ok((n.clone(), dtype))
                })
                .collect::<PolarsResult<Schema>>()?,
        );

        // Prepare parameters for Prefetch
        let memory_prefetch_func = get_memory_prefetch_func(verbose);

        // Ordered scans hold completed fetches behind the head of line.
        self.record_batch_prefetch_sync.pipeline_budget.begin_file(
            byte_source.window_inflight_budget().is_some(),
            maintain_order,
        );

        let record_batch_prefetch_size = self
            .record_batch_prefetch_sync
            .pipeline_budget
            .count_limit()
            .min(file_metadata.blocks.len())
            .max(1);

        let ideal_morsel_size = get_ideal_morsel_size();

        if verbose {
            eprintln!(
                "[IpcFileReader]: num_pipelines: {num_pipelines}, record_batch_prefetch_size: {record_batch_prefetch_size}, ideal_morsel_size: {ideal_morsel_size}"
            );
            eprintln!(
                "[IpcFileReader]: record batch count: {:?}",
                file_metadata.blocks.len()
            );
        }

        // Record batches to skip by the statistics in the footer. A mask exists only if the footer
        // has row counts, so the row index and the slice still count the rows of skipped batches.
        let skip_mask = match (
            predicate
                .as_ref()
                .map(|p| &p.scan_io_predicate)
                .and_then(|p| Some((p.skip_batch_predicate.as_deref()?, &p.live_columns))),
            file_pl_metadata.as_deref(),
        ) {
            (Some((sbp, live_columns)), Some(pl_metadata)) => statistics::record_batch_skip_mask(
                sbp,
                live_columns,
                pl_metadata,
                &file_metadata.schema,
                &projection,
                row_index.as_ref(),
            )?,
            _ => None,
        };

        if verbose && predicate.is_some() {
            let num_batches = file_metadata.blocks.len();
            eprintln!(
                "[IpcFileReader]: Predicate pushdown: reading {} / {} record batches",
                skip_mask.as_ref().map_or(num_batches, |m| m.unset_bits()),
                num_batches,
            );
        }

        // Record batch lengths are needed before fetching: from the footer or an explicit metadata pass.
        let need_row_offsets_up_front = pre_slice_arg.is_some()
            || n_rows_in_file_tx.is_some()
            || row_position_on_end_tx.is_some();

        // Otherwise a row index counts offsets in arrival order, so fetches must arrive in order.
        let fetches_in_order =
            row_index.is_some() && file_pl_metadata.is_none() && !need_row_offsets_up_front;

        let record_batch_decoder = Arc::new(RecordBatchDecoder {
            file_metadata: file_metadata.clone(),
            pl_schema,
            projection_info,
            pruned_dtypes,
            narrowed_dtypes: read_dtypes.narrowed.clone(),
            dictionaries: dictionaries.clone(),
            row_index,
            read_statistics_flags,
            checked: self.checked,
        });

        // Set up channels.
        let (prefetch_send, mut prefetch_recv) =
            tokio::sync::mpsc::channel(record_batch_prefetch_size);

        // Unordered decodes are bounded by their own slots, so its channel stays shallow.
        let (decode_send, mut decode_recv) =
            tokio::sync::mpsc::channel(if maintain_order { num_pipelines } else { 1 });
        let (mut morsel_send, morsel_recv) = FileReaderOutputSend::new_serial();

        let pipeline_budget = self.record_batch_prefetch_sync.pipeline_budget.clone();

        let rb_prefetch_prev_all_spawned =
            Option::take(&mut self.record_batch_prefetch_sync.prev_all_spawned);
        let rb_prefetch_current_all_spawned =
            Option::take(&mut self.record_batch_prefetch_sync.current_all_spawned);

        // Task: Prefetch.
        let byte_source = byte_source.clone();
        let mut base_rb_metadata_fetch_count: u64 = 0;

        let prefetch_task = AbortOnDropHandle(ASYNC.spawn(async move {
            let record_batch_cum_len = if let Some(file_pl_metadata) = file_pl_metadata {
                struct CumLenWrap(Arc<PlIpcMetadata>);

                impl AsRef<[IdxSize]> for CumLenWrap {
                    fn as_ref(&self) -> &[IdxSize] {
                        self.0.record_batch_cum_len.as_slice()
                    }
                }

                Some(Buffer::from_owner(CumLenWrap(file_pl_metadata)))
            } else if need_row_offsets_up_front {
                let mut metadata_ranges: Vec<Range<usize>> = file_metadata
                    .blocks
                    .iter()
                    .map(|block| {
                        block.offset as usize
                            ..block.offset as usize + block.meta_data_length as usize
                    })
                    .collect();

                base_rb_metadata_fetch_count += metadata_ranges.len() as u64;

                if config().verbose() {
                    eprintln!(
                        "[IpcFileReader]: Read all record batch metadata (num_batches: {})",
                        metadata_ranges.len()
                    )
                }

                let record_batch_metadata_map = byte_source
                    .get_ranges(metadata_ranges.as_mut_slice())
                    .await?;

                let mut message_scratch = ScratchVec::default();

                Some(
                    file_metadata
                        .blocks
                        .iter()
                        .map(|block| {
                            let fetched_bytes = record_batch_metadata_map
                                .get(&(block.offset as usize))
                                .unwrap();

                            let mut reader =
                                BlockReader::new(Cursor::new(fetched_bytes.as_slice()));
                            reader
                                .record_batch_num_rows(message_scratch.get())?
                                .try_into()
                                .map_err(|_| polars_err!(ComputeError: LENGTH_LIMIT_MSG))
                        })
                        .scan(0, |offset: &mut IdxSize, v: PolarsResult<IdxSize>| {
                            Some(v.and_then(|num_rows_this_batch| {
                                *offset = offset
                                    .checked_add(num_rows_this_batch)
                                    .ok_or_else(|| polars_err!(ComputeError: LENGTH_LIMIT_MSG))?;

                                Ok(*offset)
                            }))
                        })
                        .collect::<PolarsResult<_>>()?,
                )
            } else {
                None
            };

            if let Some(record_batch_cum_len) = record_batch_cum_len.as_deref() {
                let n_rows_in_file = record_batch_cum_len.last().copied().unwrap_or(0);

                if let Some(n_rows_in_file_tx) = n_rows_in_file_tx.take() {
                    _ = n_rows_in_file_tx.send(n_rows_in_file);
                }

                if let Some(row_position_on_end_tx) = row_position_on_end_tx.take() {
                    _ = row_position_on_end_tx
                        .send(calc_row_position_after_slice(n_rows_in_file, pre_slice_arg));
                }
            }

            let record_batch_data_fetcher = RecordBatchDataFetcher {
                file_metadata,
                record_batch_cum_len,

                byte_source,
                memory_prefetch_func,

                subset_projection_idxs: projection_indices,
                pre_slice: pre_slice_arg,
                skip_mask,

                prefetch_send,
                base_rb_metadata_fetch_count,

                pipeline_budget,
                rb_prefetch_current_all_spawned,
            };

            if let Some(rb_prefetch_prev_all_spawned) = rb_prefetch_prev_all_spawned {
                rb_prefetch_prev_all_spawned.wait().await;
            }

            record_batch_data_fetcher.run().await
        }));

        let task_metrics = self.task_metrics.clone();

        // Receives fetched record batches and synchronizes row position, then calls decode.
        let decode_dispatch_task = if maintain_order {
            AbortOnDropHandle(ASYNC.spawn(async move {
                let metrics = task_metrics.as_deref();
                let mut next_row_offset: IdxSize = 0;

                while let Some((prefetch_task, permit)) = prefetch_recv.recv().await {
                    let mut record_batch_data = prefetch_task.await.unwrap()?;

                    // Known up front, else counted in arrival order.
                    let row_offset = *record_batch_data.row_offset.get_or_insert(next_row_offset);
                    next_row_offset = row_offset
                        .checked_add(record_batch_data.num_rows)
                        .ok_or(ROW_COUNT_OVERFLOW_ERR)?;

                    let record_batch_decoder = record_batch_decoder.clone();
                    let decode_fut = executor::spawn(TaskPriority::High, metrics, async move {
                        record_batch_decoder
                            .record_batch_data_to_df(record_batch_data)
                            .await
                    });
                    if decode_send
                        .send((Either::Left(decode_fut), permit))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }

                PolarsResult::Ok(())
            }))
        } else {
            // Decode in fetch completion order; each decode hands off its own result.
            AbortOnDropHandle(ASYNC.spawn(async move {
                let metrics = task_metrics.as_deref();
                let fetches = futures::stream::poll_fn(move |cx| prefetch_recv.poll_recv(cx)).map(
                    |(prefetch_task, permit)| async move { (prefetch_task.await.unwrap(), permit) },
                );
                let mut fetches = if fetches_in_order {
                    fetches.buffered(record_batch_prefetch_size).left_stream()
                } else {
                    fetches
                        .buffer_unordered(record_batch_prefetch_size)
                        .right_stream()
                };

                let mut next_row_offset: IdxSize = 0;

                // At most one decode per pipeline, plus one ahead.
                let decode_slots = Arc::new(Semaphore::new(num_pipelines + 1));
                let mut decode_handles = FuturesUnordered::new();

                loop {
                    let (record_batch_data, permit) = tokio::select! {
                        biased;

                        // Distributor is gone; dropping the handles cancels running decodes.
                        _ = decode_send.closed() => return Ok(()),

                        v = fetches.next() => match v {
                            Some(v) => v,
                            None => break,
                        },
                    };
                    let mut record_batch_data = record_batch_data?;

                    // Known up front, else counted in arrival order.
                    let row_offset = *record_batch_data.row_offset.get_or_insert(next_row_offset);
                    next_row_offset = row_offset
                        .checked_add(record_batch_data.num_rows)
                        .ok_or(ROW_COUNT_OVERFLOW_ERR)?;

                    // Backpressure: blocks the fetch drain until a slot frees.
                    let slot = decode_slots.clone().acquire_owned().await.unwrap();

                    // Keep the set bounded; panics surface on drain.
                    while let Some(Some(())) = decode_handles.next().now_or_never() {}

                    let record_batch_decoder = record_batch_decoder.clone();
                    let decode_send = decode_send.clone();

                    decode_handles.push(executor::AbortOnDropHandle::new(executor::spawn(
                        TaskPriority::High,
                        metrics,
                        async move {
                            let df = record_batch_decoder
                                .record_batch_data_to_df(record_batch_data)
                                .await;

                            if !matches!(&df, Ok(df) if df.height() == 0) {
                                let fut = Either::Right(std::future::ready(df));
                                let _ = decode_send.send((fut, permit)).await;
                            }
                            drop(slot);
                        },
                    )));
                }

                drop(decode_send);
                while decode_handles.next().await.is_some() {}
                PolarsResult::Ok(())
            }))
        };

        let task_metrics = self.task_metrics.as_deref();

        // Task: Distributor.
        // Distributes morsels across pipelines. This does not perform any CPU or I/O bound work -
        // it is purely a dispatch loop. Run on the computational executor to reduce context switches.
        //
        // `last_morsel_pipelines` is precomputed at the multi-scan layer so the split budget is
        // shared across files in the scan.
        let distribute_task = executor::spawn(TaskPriority::High, task_metrics, async move {
            let mut morsel_seq = MorselSeq::default();
            // Note: We don't use this (it is handled by the bridge). But morsels require a source token.
            let source_token = SourceToken::new();

            // Decode first non-empty morsel.
            let mut next = None;
            loop {
                let Some((decode_fut, permit)) = decode_recv.recv().await else {
                    break;
                };
                let df = decode_fut.await?;
                if df.height() == 0 {
                    continue;
                }
                if let Some(err) = cast_policy_err.take() {
                    return Err(err);
                }

                if disable_morsel_split {
                    if morsel_send
                        .send_morsel(Morsel::new_unregistered(
                            df,
                            morsel_seq,
                            source_token.clone(),
                        ))
                        .await
                        .is_err()
                    {
                        return Ok(());
                    }
                    drop(permit);
                    morsel_seq = morsel_seq.successor();
                    continue;
                }

                next = Some((df, permit));
                break;
            }

            while let Some((df, permit)) = next.take() {
                // Try to decode the next non-empty morsel first, so we know
                // whether the df is the last morsel.

                // Important: Drop this before awaiting the next one, or could
                // deadlock if the permit limit is 1.
                drop(permit);
                loop {
                    let Some((decode_fut, permit)) = decode_recv.recv().await else {
                        break;
                    };
                    let next_df = decode_fut.await?;
                    if next_df.height() == 0 {
                        continue;
                    }
                    next = Some((next_df, permit));
                    break;
                }

                for df in split_to_morsels(
                    &df,
                    ideal_morsel_size,
                    next.is_none(),
                    last_morsel_pipelines,
                ) {
                    if morsel_send
                        .send_morsel(Morsel::new_unregistered(
                            df,
                            morsel_seq,
                            source_token.clone(),
                        ))
                        .await
                        .is_err()
                    {
                        return Ok(());
                    }
                    morsel_seq = morsel_seq.successor();
                }
            }
            PolarsResult::Ok(())
        });

        // Orchestration.
        let join_task = ASYNC.spawn(async move {
            prefetch_task.await.unwrap()?;
            decode_dispatch_task.await.unwrap()?;
            distribute_task.await?;
            Ok(())
        });

        let handle = AbortOnDropHandle(join_task);

        Ok((
            morsel_recv,
            executor::spawn(TaskPriority::Low, task_metrics, async move {
                handle.await.unwrap()
            }),
        ))
    }
}

/// The dtypes the columns of a file are read as, given the struct fields selected.
struct ReadDtypes {
    /// The struct columns of which only some fields are read, with the dtypes to read them as.
    pruned: Option<Arc<[Option<ArrowDataType>]>>,
    /// The dtype of each column of the file, read whole.
    full: Vec<DataType>,
    /// The dtype each column of the file is decoded as: a pruned struct column with only the
    /// fields read.
    decoded: Vec<DataType>,
    /// Columns that `pruned` does not prune (e.g. dictionary-encoded structs, maps) are read
    /// whole and narrowed after decoding, to the dtypes here.
    narrowed: Option<Arc<Schema>>,
}

impl ReadDtypes {
    /// `file_schema` is the schema of the file. `field_selection` holds the struct fields read of
    /// the columns not read whole.
    fn new(
        file_schema: &ArrowSchema,
        field_selection: Option<&ScanFieldSelection>,
    ) -> PolarsResult<Self> {
        let pruned = field_selection
            .and_then(|field_selection| resolve_pruned_dtypes(file_schema, field_selection));
        let full = file_schema
            .iter_values()
            .map(DataType::from_arrow_field)
            .collect::<PolarsResult<Vec<_>>>()?;
        let decoded = match pruned.as_deref() {
            None => full.clone(),
            Some(pruned) => file_schema
                .iter_values()
                .zip(pruned)
                .zip(&full)
                .map(|((field, pruned), full)| match pruned {
                    Some(dtype) => DataType::from_arrow_field(&field.with_dtype(dtype.clone())),
                    None => Ok(full.clone()),
                })
                .collect::<PolarsResult<Vec<_>>>()?,
        };
        let narrowed = field_selection
            .map(|field_selection| {
                field_selection
                    .0
                    .iter()
                    .filter_map(|(name, selection)| {
                        let idx = file_schema.index_of(name)?;
                        let dtype = selection.prune_dtype(&full[idx]);
                        (dtype != decoded[idx]).then(|| (name.clone(), dtype))
                    })
                    .collect::<Schema>()
            })
            .filter(|schema| !schema.is_empty())
            .map(Arc::new);
        Ok(Self {
            pruned,
            full,
            decoded,
            narrowed,
        })
    }

    /// The dtype the column at `idx` of the file is decoded as.
    fn decoded_dtype(&self, idx: usize) -> &DataType {
        &self.decoded[idx]
    }

    /// The schema of the file as read, with the pruned and narrowed dtypes.
    fn file_schema(&self, file_schema: &ArrowSchema) -> Arc<Schema> {
        Arc::new(
            file_schema
                .iter_names()
                .enumerate()
                .map(|(idx, name)| {
                    let dtype = self
                        .narrowed
                        .as_deref()
                        .and_then(|narrowed| narrowed.get(name).cloned())
                        .unwrap_or_else(|| self.decoded[idx].clone());
                    (name.clone(), dtype)
                })
                .collect(),
        )
    }
}

/// The dtypes to read the struct columns of `schema` as of which `field_selection` selects only
/// some fields, indexed like `schema`; `None` if there are none.
fn resolve_pruned_dtypes(
    schema: &ArrowSchema,
    field_selection: &ScanFieldSelection,
) -> Option<Arc<[Option<ArrowDataType>]>> {
    let mut out: Vec<Option<ArrowDataType>> = vec![None; schema.len()];
    let mut any_pruned = false;

    for (name, selection) in field_selection.0.iter() {
        let Some((idx, _, field)) = schema.get_full(name) else {
            continue;
        };
        let dtype = selection.prune_arrow_dtype(&field.dtype);
        if dtype != field.dtype {
            out[idx] = Some(dtype);
            any_pruned = true;
        }
    }

    any_pruned.then(|| out.into())
}

async fn read_dictionaries(
    byte_source: &DynByteSource,
    file_metadata: Arc<FileMetadata>,
    verbose: bool,
    checked: UnsafeBool,
) -> PolarsResult<Dictionaries> {
    let blocks = if let Some(blocks) = &file_metadata.dictionaries {
        blocks
    } else {
        return Ok(Dictionaries::default());
    };

    if verbose {
        eprintln!("[IpcFileReader]: reading dictionaries ({:?})", blocks.len());
    }

    let mut dictionaries = Dictionaries::default();

    let mut message_scratch = Vec::new();
    let mut dictionary_scratch = Vec::new();

    for block in blocks {
        let range = block.offset as usize
            ..block.offset as usize + block.meta_data_length as usize + block.body_length as usize;
        let bytes = byte_source.get_range(range).await?;

        let mut reader = BlockReader::new(Cursor::new(bytes.as_ref()));

        read_dictionary_block(
            &mut reader.reader,
            file_metadata.as_ref(),
            block,
            true,
            &mut dictionaries,
            &mut message_scratch,
            &mut dictionary_scratch,
            checked,
        )?;
    }

    Ok(dictionaries)
}
