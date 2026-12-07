pub mod builder;

use std::cmp::Reverse;
use std::io::Cursor;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use async_trait::async_trait;
use line_batch_processor::{LineBatchProcessor, LineBatchProcessorOutputPort};
use negative_slice_pass::MorselStreamReverser;
use polars_async::executor::{AbortOnDropHandle, TaskMetricAggregator, spawn};
use polars_async::primitives::distributor_channel::distributor_channel;
use polars_async::primitives::linearizer::Linearizer;
use polars_async::primitives::oneshot_channel;
use polars_core::runtime::ASYNC;
use polars_error::{PolarsResult, polars_bail, polars_err};
use polars_io::cloud::CloudOptions;
use polars_io::metrics::OptIOMetrics;
use polars_io::utils::byte_source::{DynByteSource, DynByteSourceBuilder};
use polars_io::utils::stream_buf_reader::{ReaderSource, StreamBufReader};
use polars_plan::dsl::ScanSource;
use polars_utils::IdxSize;
use polars_utils::mem::prefetch::get_memory_prefetch_func;
use polars_utils::priority::Priority;
use polars_utils::slice_enum::Slice;
use row_index_limit_pass::ApplyRowIndexOrLimit;

use super::multi_scan::reader_interface::output::FileReaderOutputRecv;
use super::multi_scan::reader_interface::{
    BeginReadArgs, FetchStrategy, FileReader, FileReaderCallbacks,
};
use super::shared::chunk_data_fetch::{ChunkDataFetcher, RAMP_UP_START};
use super::shared::file_init::{ChunkPrefetchSync, InitializedState};
use crate::morsel::SourceToken;
use crate::nodes::compute_node_prelude::*;
use crate::nodes::io_sources::multi_scan::reader_interface::Projection;
use crate::nodes::io_sources::multi_scan::reader_interface::output::FileReaderOutputSend;
use crate::nodes::io_sources::ndjson::chunk_reader::ChunkReaderBuilder;
use crate::nodes::io_sources::ndjson::line_batch_distributor::{RowSkipper, SliceRamp};
use crate::nodes::{MorselSeq, TaskPriority};
use crate::utils::tokio_handle_ext;
pub(super) mod chunk_reader;
mod line_batch_distributor;
mod line_batch_processor;
mod negative_slice_pass;
mod row_index_limit_pass;

/// Batches a worker holds before its first rows leave the reader: one queued, one parsing and
/// two in the linearizer.
const BATCHES_HELD_PER_WORKER: usize = 4;

pub struct NDJsonFileReader {
    pub scan_source: ScanSource,
    pub cloud_options: Option<Arc<CloudOptions>>,
    pub chunk_reader_builder: ChunkReaderBuilder,
    pub count_rows_fn: fn(&[u8]) -> usize,
    pub verbose: bool,
    pub byte_source_builder: DynByteSourceBuilder,
    pub chunk_prefetch_sync: ChunkPrefetchSync,
    pub init_data: Option<InitializedState>,
    pub io_metrics: OptIOMetrics,
    pub task_metrics: Option<Arc<TaskMetricAggregator>>,
    /// Batches sent by the scan's sliced reads, see [`SliceRamp`].
    pub slice_ramp_batches: Arc<AtomicUsize>,
}

#[async_trait]
impl FileReader for NDJsonFileReader {
    async fn initialize(&mut self) -> PolarsResult<()> {
        if self.init_data.is_some() {
            return Ok(());
        }

        let mut init_data = InitializedState::initialize(
            self.scan_source.clone(),
            self.byte_source_builder.clone(),
            self.cloud_options.clone(),
            self.io_metrics.clone(),
        )
        .await?;

        // A pipe, device or procfs file has no size to `pread`: memory-map the open file, which
        // raises for those. Opening the path again would wait for a pipe's writer.
        if init_data.file_size == 0
            && let DynByteSource::File(file) = init_data.byte_source.as_ref()
            && matches!(self.chunk_reader_builder, ChunkReaderBuilder::NDJson { .. })
        {
            let open_file = ScanSource::File(file.file().clone());
            self.byte_source_builder = DynByteSourceBuilder::Mmap;
            init_data = InitializedState::initialize(
                open_file,
                self.byte_source_builder.clone(),
                self.cloud_options.clone(),
                self.io_metrics.clone(),
            )
            .await?;
        }

        self.init_data = Some(init_data);

        Ok(())
    }

    fn prepare_read(&mut self) -> PolarsResult<()> {
        self.chunk_prefetch_sync
            .prepare_read(self.init_data.as_ref().unwrap());
        Ok(())
    }

    fn local_read_size(&self) -> Option<usize> {
        self.init_data.as_ref()?.local_read_size()
    }

    fn begin_read(
        &mut self,
        args: BeginReadArgs,
    ) -> PolarsResult<(FileReaderOutputRecv, JoinHandle<PolarsResult<()>>)> {
        let verbose = self.verbose;

        // Initialize.
        let InitializedState {
            file_size,
            compression,
            byte_source,
            prefix,
        } = self.init_data.clone().unwrap();

        let BeginReadArgs {
            projection: Projection::Plain(projected_schema),
            mut row_index,
            pre_slice,

            num_pipelines,
            disable_morsel_split: _,
            maintain_order: _,
            last_morsel_pipelines: _,
            fetch_strategy,
            callbacks:
                FileReaderCallbacks {
                    file_schema_tx,
                    n_rows_in_file_tx,
                    row_position_on_end_tx,
                },

            predicate: None,
            drop_columns_after_predicate: _,
            cast_columns_policy: _,
            extra_columns_policy: _,
            missing_columns_policy: _,
        } = args
        else {
            panic!("unsupported args: {:?}", args)
        };

        let is_empty_slice = pre_slice.as_ref().is_some_and(|x| x.is_empty());
        // Only a row count passes an empty slice, and it reads the whole file.
        debug_assert!(!is_empty_slice || fetch_strategy == FetchStrategy::Eager);
        let is_negative_slice = matches!(pre_slice, Some(Slice::Negative { .. }));

        // There are two byte sourcing strategies `ReaderSource`: (a) async parallel prefetch using a
        // streaming pipeline, or (b) an in-memory buffer, only to be used for uncompressed data
        // that is in memory or memory-mapped, or fully fetched during initialization (small cloud
        // files).
        // The `use_async_prefetch` flag controls the optional pipeline startup behavior.
        let use_async_prefetch = self.init_data.as_ref().unwrap().uses_async_prefetch();
        // Uncompressed local and in-memory input is sliced without copying; cloud reads copy.
        let zero_copy = compression.is_none() && !byte_source.is_cloud();
        // A negative slice of a local file is fetched from the end of the file.
        let reverse_fetch = is_negative_slice && zero_copy && use_async_prefetch;

        // NDJSON: We just use the projected schema - the parser will automatically append NULL if
        // the field is not found.
        //
        // TODO
        // We currently always use the projected dtype, but this may cause
        // issues e.g. with temporal types. This can be improved to better choose
        // between the 2 dtypes.
        let schema = projected_schema;

        if let Some(tx) = file_schema_tx {
            _ = tx.send(schema.clone())
        }

        // Note: This is right-to-left for negative slice (i.e. the offset is the position from
        // the end where the slice stops).
        //
        // array: [_ _ _ _ _]
        // slice: [    _ _  ]
        // in:    offset_from_end: 3, len: 2
        // out:   offset 1, len 2 (right-to-left)
        let offset_len_rtl = pre_slice.and_then(|slice| match slice {
            Slice::Negative {
                offset_from_end,
                len,
            } => {
                let len = usize::min(len, offset_from_end);
                Some((offset_from_end - len, len))
            },
            _ => None,
        });

        let (total_row_count_tx, total_row_count_rx) = if is_negative_slice && row_index.is_some() {
            let (tx, rx) = oneshot_channel::channel();
            (Some(tx), Some(rx))
        } else {
            (None, None)
        };

        let needs_total_row_count = total_row_count_tx.is_some()
            || n_rows_in_file_tx.is_some()
            || (row_position_on_end_tx.is_some()
                && matches!(pre_slice, Some(Slice::Negative { .. })));

        if verbose {
            eprintln!(
                "[NDJsonFileReader]: \
                project: {}, \
                pre_slice: {:?}, \
                row_index: {:?}, \
                is_negative_slice: {}, \
                use_async_prefetch: {}, \
                concurrency_strategy: {:?}, \
                chunk_size: {:?}",
                schema.len(),
                pre_slice,
                row_index,
                is_negative_slice,
                use_async_prefetch,
                self.byte_source_builder.concurrency_strategy(),
                self.byte_source_builder.chunk_size()
            );
        }

        // Rows before the offset of a positive slice are skipped by the line batch distributor.
        let limit = pre_slice.and_then(|x| x.len());
        // A slice that may end early starts with small batches, to read little beyond its rows.
        // A count of all rows reads everything.
        let slice_ramp =
            ((is_negative_slice || limit.is_some()) && !needs_total_row_count).then(|| SliceRamp {
                batches_sent: Arc::clone(&self.slice_ramp_batches),
                batches_per_round: BATCHES_HELD_PER_WORKER * num_pipelines,
            });
        let needs_ordered_output = is_negative_slice || limit.is_some() || row_index.is_some();

        // Note: This counts from the end of file for negative slice.
        let n_rows_to_skip = match (pre_slice, offset_len_rtl) {
            (_, Some((offset, _))) => offset,
            (Some(slice), None) => slice.positive_offset(),
            (None, None) => 0,
        };

        let (opt_linearizer, mut linearizer_inserters) = if needs_ordered_output {
            let (a, b) =
                Linearizer::<Priority<Reverse<MorselSeq>, DataFrame>>::new(num_pipelines, 1);
            (Some(a), b)
        } else {
            (None, vec![])
        };

        let output_to_linearizer = opt_linearizer.is_some();
        let mut output_port = None;

        let task_metrics = self.task_metrics.as_deref();
        let opt_post_process_handle = if is_negative_slice {
            let offset_len_rtl = offset_len_rtl.unwrap();

            if verbose {
                eprintln!("[NDJsonFileReader]: Initialize morsel stream reverser");
            }

            let (morsel_senders, rx) = FileReaderOutputSend::new_parallel(num_pipelines);
            output_port = Some(rx);

            Some(AbortOnDropHandle::new(spawn(
                TaskPriority::High,
                task_metrics,
                MorselStreamReverser {
                    morsel_receiver: opt_linearizer.unwrap(),
                    morsel_senders,
                    offset_len_rtl,
                    // The correct row index offset can only be known after total row count is
                    // available. This is handled by the MorselStreamReverser.
                    row_index: row_index.take().map(|x| (x, total_row_count_rx.unwrap())),
                    verbose,
                    task_metrics: self.task_metrics.clone(),
                }
                .run(),
            )))
        } else if needs_ordered_output {
            let mut row_index = row_index.take();

            if verbose {
                eprintln!("[NDJsonFileReader]: Initialize ApplyRowIndexOrLimit");
            }

            if let Some(ri) = row_index.as_mut() {
                // Update the row index offset according to the slice start.
                let Some(v) = ri.offset.checked_add(n_rows_to_skip as IdxSize) else {
                    let offset = ri.offset;

                    polars_bail!(
                        ComputeError:
                        "row_index with offset {} overflows at {} rows",
                        offset, n_rows_to_skip
                    )
                };
                ri.offset = v;
            }

            let (morsel_tx, rx) = FileReaderOutputSend::new_serial();
            output_port = Some(rx);

            let task = ApplyRowIndexOrLimit {
                morsel_receiver: opt_linearizer.unwrap(),
                morsel_tx,
                // Note: The line batch distributor handles skipping lines until the offset,
                // we only need to handle the limit here.
                limit,
                row_index,
                verbose,
            };

            if is_empty_slice {
                None
            } else {
                Some(AbortOnDropHandle::new(spawn(
                    TaskPriority::High,
                    task_metrics,
                    task.run(),
                )))
            }
        } else {
            None
        };

        let chunk_reader = self
            .chunk_reader_builder
            .build(schema, pre_slice.is_some(), zero_copy);

        let (line_batch_distribute_tx, line_batch_distribute_receivers) =
            distributor_channel(num_pipelines, 1);

        let mut morsel_senders = if !output_to_linearizer {
            let (senders, outp) = FileReaderOutputSend::new_parallel(num_pipelines);
            assert!(output_port.is_none());
            output_port = Some(outp);
            senders
        } else {
            vec![]
        };

        // Initialize in reverse as we want to manually pop from either the linearizer or the phase receivers depending
        // on if we have negative slice.
        let line_batch_processor_handles = line_batch_distribute_receivers
            .into_iter()
            .enumerate()
            .rev()
            .map(|(worker_idx, line_batch_rx)| {
                let chunk_reader = chunk_reader.clone();
                let count_rows_fn = self.count_rows_fn;
                // Note: We don't use this (it is handled by the bridge). But morsels require a source token.
                let source_token = SourceToken::new();

                AbortOnDropHandle::new(spawn(
                    TaskPriority::Low,
                    task_metrics,
                    LineBatchProcessor {
                        worker_idx,

                        chunk_reader,
                        count_rows_fn,

                        line_batch_rx,
                        output_port: if is_empty_slice {
                            LineBatchProcessorOutputPort::Closed
                        } else if output_to_linearizer {
                            LineBatchProcessorOutputPort::Linearize {
                                tx: linearizer_inserters.pop().unwrap(),
                            }
                        } else {
                            LineBatchProcessorOutputPort::Direct {
                                tx: morsel_senders.pop().unwrap(),
                                source_token,
                            }
                        },
                        needs_total_row_count,

                        // Only log from the last worker to prevent flooding output.
                        verbose: verbose && worker_idx == num_pipelines - 1,
                    }
                    .run(),
                ))
            })
            .collect::<Vec<_>>();

        let row_skipper = RowSkipper {
            cfg_n_rows_to_skip: n_rows_to_skip,
            n_rows_skipped: 0,
            is_line: self.chunk_reader_builder.is_line_fn(),
            reverse: is_negative_slice,
        };

        // Unify the two source options (an in-memory buffer, or streaming async with transparent
        // decompression), into one unified reader source.
        let reader_source = if use_async_prefetch {
            // Prepare parameters for Prefetch task.
            // TODO REFACTOR: use get_streaming_chunk_size()
            const DEFAULT_NDJSON_CHUNK_SIZE: usize = 32 * 1024 * 1024;
            let memory_prefetch_func = get_memory_prefetch_func(verbose);
            let chunk_size = std::env::var("POLARS_NDJSON_CHUNK_SIZE")
                .map(|x| {
                    x.parse::<NonZeroUsize>()
                        .unwrap_or_else(|_| {
                            panic!("invalid value for POLARS_NDJSON_CHUNK_SIZE: {x}")
                        })
                        .get()
                })
                .unwrap_or(DEFAULT_NDJSON_CHUNK_SIZE);

            // A growing window has more reads than chunks: its smallest read bounds the count.
            let prefetch_limit = self
                .chunk_prefetch_sync
                .prefetch_limit
                .min(file_size.div_ceil(chunk_size.min(RAMP_UP_START)))
                .max(1);

            let (prefetch_send, prefetch_recv) = tokio::sync::mpsc::channel(prefetch_limit);

            // Task: Prefetch.
            // Initiate parallel downloads of raw data chunks.
            let byte_source = byte_source.clone();
            let prefetch_task = {
                let prefetch_semaphore = Arc::clone(&self.chunk_prefetch_sync.prefetch_semaphore);
                let prefetch_prev_all_spawned =
                    Option::take(&mut self.chunk_prefetch_sync.prev_all_spawned);
                let prefetch_current_all_spawned =
                    Option::take(&mut self.chunk_prefetch_sync.current_all_spawned);
                let local_prefetch_limit = self.chunk_prefetch_sync.local_prefetch_limit;
                let progressive_carry = Arc::clone(&self.chunk_prefetch_sync.progressive_carry);

                tokio_handle_ext::AbortOnDropHandle(ASYNC.spawn(async move {
                    let mut chunk_data_fetcher = ChunkDataFetcher {
                        memory_prefetch_func,
                        byte_source,
                        file_size,
                        chunk_size,
                        prefix,
                        prefetch_send,
                        prefetch_semaphore,
                        prefetch_current_all_spawned,
                        strategy: fetch_strategy,
                        local_prefetch_limit,
                        ramp_local_reads: true,
                        progressive_carry,
                        reverse: reverse_fetch,
                    };

                    if let Some(prefetch_prev_all_spawned) = prefetch_prev_all_spawned {
                        prefetch_prev_all_spawned.wait().await;
                    }

                    chunk_data_fetcher.run().await?;

                    Ok(())
                }))
            };

            let stream_buf_reader = StreamBufReader::new(prefetch_recv, prefetch_task);
            ReaderSource::Streaming(stream_buf_reader)
        } else {
            let DynByteSource::Buffer(buffer) = byte_source.as_ref() else {
                unreachable!()
            };

            ReaderSource::Memory(Cursor::new(buffer.0.clone()))
        };

        const ASSUMED_COMPRESSION_RATIO: usize = 4;
        let uncompressed_file_size_hint = Some(match compression {
            Some(_) => file_size * ASSUMED_COMPRESSION_RATIO,
            None => file_size,
        });

        let line_batch_distributor_task_handle = AbortOnDropHandle::new(spawn(
            TaskPriority::Low,
            task_metrics,
            line_batch_distributor::LineBatchDistributor {
                reader: reader_source,
                reverse: is_negative_slice,
                row_skipper,
                line_batch_distribute_tx,
                compression,
                uncompressed_file_size_hint,
                use_async_prefetch,
                zero_copy,
                slice_ramp,
                verbose,
            }
            .run(),
        ));

        // Task. Finishing handle.
        let finishing_handle = spawn(TaskPriority::Low, task_metrics, async move {
            // Number of rows skipped by the line batch distributor.
            let n_rows_skipped: usize = line_batch_distributor_task_handle.await?;

            // Number of rows processed by the line batch processors.
            let mut n_rows_processed: usize = 0;

            if verbose {
                eprintln!("[NDJsonFileReader]: line batch distributor handle returned");
            }

            for handle in line_batch_processor_handles {
                n_rows_processed = n_rows_processed.saturating_add(handle.await?);
            }

            let total_row_count =
                needs_total_row_count.then_some(n_rows_skipped.saturating_add(n_rows_processed));

            if verbose {
                eprintln!("[NDJsonFileReader]: line batch processor handles returned");
            }

            if let Some(row_position_on_end_tx) = row_position_on_end_tx {
                let n = match pre_slice {
                    None => n_rows_skipped.saturating_add(n_rows_processed),

                    Some(Slice::Positive { offset, len }) => n_rows_skipped
                        .saturating_add(n_rows_processed)
                        .min(offset.saturating_add(len)),

                    Some(Slice::PositiveUnbounded { .. }) => {
                        n_rows_skipped.saturating_add(n_rows_processed)
                    },

                    Some(Slice::Negative { .. }) => {
                        total_row_count.unwrap().saturating_sub(n_rows_skipped)
                    },
                };

                let n = IdxSize::try_from(n)
                    .map_err(|_| polars_err!(bigidx, ctx = "ndjson file", size = n))?;

                _ = row_position_on_end_tx.send(n);
            }

            if let Some(tx) = total_row_count_tx {
                let total_row_count = total_row_count.unwrap();

                if verbose {
                    eprintln!(
                        "[NDJsonFileReader]: \
                        send total row count: {total_row_count}"
                    )
                }
                _ = tx.send(total_row_count);
            }

            if let Some(n_rows_in_file_tx) = n_rows_in_file_tx {
                let total_row_count = total_row_count.unwrap();

                if verbose {
                    eprintln!("[NDJsonFileReader]: send n_rows_in_file: {total_row_count}");
                }

                let num_rows = total_row_count;
                let num_rows = IdxSize::try_from(num_rows)
                    .map_err(|_| polars_err!(bigidx, ctx = "ndjson file", size = num_rows))?;
                _ = n_rows_in_file_tx.send(num_rows);
            }

            if let Some(handle) = opt_post_process_handle {
                handle.await?;
            }

            if verbose {
                eprintln!("[NDJsonFileReader]: returning");
            }

            Ok(())
        });

        Ok((output_port.unwrap(), finishing_handle))
    }
}
