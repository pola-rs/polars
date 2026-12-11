use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use polars_arrow::array::builder::ShareStrategy;
use polars_arrow::bitmap::iterator::TrueIdxIter;
use polars_async::executor::TaskMetricAggregator;
use polars_async::parallel::for_each_parallel;
use polars_core::frame::builder::DataFrameBuilder;
use polars_core::prelude::*;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_expr::groups::{Grouper, new_hash_grouper};
use polars_expr::hash_keys::{HashKeys, KeyEncoder};
use polars_utils::IdxSize;
use polars_utils::hashing::HashPartitioner;
use polars_utils::slice_enum::Slice;

use super::compute_node_prelude::*;
use super::in_memory_source::InMemorySourceNode;
use crate::hash_shuffle::split::{NullRows, SplitRows, rows_or_all, split};
use crate::morsel::get_ideal_morsel_size;

/// The number of rows the node receives before it inserts them, and the number of superseded rows
/// below which compacting is not worthwhile, in ideal morsels.
const SLACK_MORSELS: usize = 32;

/// A node which keeps the last row of each key, in the order of those rows.
pub enum UniqueLastNode {
    Sink(Box<UniqueLastSink>),
    Source(InMemorySourceNode),
    Done,
}

pub struct UniqueLastSink {
    schema: Arc<Schema>,
    intake: Intake,
    /// The morsels each pipeline received since they were last inserted.
    pending: Vec<Vec<PendingMorsel>>,
    partitions: Vec<Partition>,
    /// The rows whose keys are in the partitions, in the order they arrived.
    frames: Vec<DataFrame>,
    num_buffered_rows: usize,
    /// The slice of the output to keep.
    slice: Option<Slice>,
}

/// What the pipelines share while they receive.
struct Intake {
    key_encoder: KeyEncoder,
    random_state: PlRandomState,
    partitioner: HashPartitioner,
    num_pending_rows: AtomicUsize,
    slack_rows: usize,
}

struct PendingMorsel {
    seq: MorselSeq,
    df: DataFrame,
    hash_keys: HashKeys,
    /// The rows of each partition, unless there is only one partition.
    rows: Option<SplitRows>,
}

/// The keys of one hash partition.
struct Partition {
    grouper: Box<dyn Grouper>,
    /// The position in the buffer of the last row of each group.
    last_rows: Vec<usize>,
    group_idxs: Vec<IdxSize>,
}

impl Partition {
    /// # Safety
    /// The `idxs` must be ascending and in bounds of the keys.
    unsafe fn insert(&mut self, hash_keys: &HashKeys, idxs: &[IdxSize], offset: usize) {
        self.group_idxs.clear();
        unsafe {
            self.grouper
                .insert_keys_subset(hash_keys, idxs, Some(&mut self.group_idxs));
        }
        self.last_rows.resize(self.grouper.num_groups() as usize, 0);
        for (group, idx) in self.group_idxs.iter().zip(idxs) {
            // SAFETY: groups are below `num_groups`.
            unsafe {
                *self.last_rows.get_unchecked_mut(*group as usize) = offset + *idx as usize;
            }
        }
    }
}

/// A bitmap of the buffered rows that are the last of their group.
struct LiveRows {
    /// Whole words, with at least one bit past the last row.
    bytes: Vec<u8>,
    num_live_before_word: Vec<usize>,
}

impl LiveRows {
    fn new(
        partitions: &[Partition],
        num_rows: usize,
        task_metrics: Option<&TaskMetricAggregator>,
    ) -> PolarsResult<Self> {
        // Partitions share bytes, so they set their bits atomically.
        let bytes = (0..(num_rows / 64 + 1) * 8)
            .map(|_| AtomicU8::new(0))
            .collect::<Vec<_>>();
        let bytes_ref = &bytes;
        for_each_parallel(partitions, task_metrics, &|partition| async move {
            for row in &partition.last_rows {
                bytes_ref[row / 8].fetch_or(1 << (row % 8), Ordering::Relaxed);
            }
            Ok(())
        })?;
        let bytes = bytes
            .into_iter()
            .map(AtomicU8::into_inner)
            .collect::<Vec<_>>();

        let mut num_live = 0;
        let num_live_before_word = bytes
            .chunks_exact(8)
            .map(|word| {
                let before = num_live;
                num_live += u64::from_le_bytes(word.try_into().unwrap()).count_ones() as usize;
                before
            })
            .collect();
        Ok(Self {
            bytes,
            num_live_before_word,
        })
    }

    /// The number of live rows before `row`.
    fn num_live_before(&self, row: usize) -> usize {
        let word_idx = row / 64;
        let word = u64::from_le_bytes(self.bytes[8 * word_idx..][..8].try_into().unwrap());
        let live_before_in_word = word & ((1 << (row % 64)) - 1);
        self.num_live_before_word[word_idx] + live_before_in_word.count_ones() as usize
    }
}

/// The part of `num_rows` rows from `start` that is in `kept`, relative to `start`.
fn kept_part(kept: &Range<usize>, start: usize, num_rows: usize) -> Range<usize> {
    let end = start + num_rows;
    kept.start.clamp(start, end) - start..kept.end.clamp(start, end) - start
}

impl UniqueLastNode {
    pub fn new(
        schema: Arc<Schema>,
        keys: &[PlSmallStr],
        slice: Option<Slice>,
        num_pipelines: usize,
    ) -> PolarsResult<Self> {
        let key_encoder = KeyEncoder::new(Arc::new(schema.try_project(keys)?), true, &[]);
        let partitions = (0..num_pipelines)
            .map(|_| Partition {
                grouper: new_hash_grouper(&key_encoder),
                last_rows: Vec::new(),
                group_idxs: Vec::new(),
            })
            .collect();
        Ok(Self::Sink(Box::new(UniqueLastSink {
            schema,
            intake: Intake {
                key_encoder,
                random_state: PlRandomState::default(),
                partitioner: HashPartitioner::new(num_pipelines, 0),
                num_pending_rows: AtomicUsize::new(0),
                slack_rows: SLACK_MORSELS * get_ideal_morsel_size(),
            },
            pending: (0..num_pipelines).map(|_| Vec::new()).collect(),
            partitions,
            frames: Vec::new(),
            num_buffered_rows: 0,
            slice,
        })))
    }
}

impl Intake {
    /// Hashes the morsels of one pipeline and keeps them in `pending`, ending the phase once
    /// enough rows are pending.
    async fn receive(
        &self,
        mut recv: PortReceiver,
        pending: &mut Vec<PendingMorsel>,
    ) -> PolarsResult<()> {
        while let Ok(morsel) = recv.recv().await {
            // An empty morsel would stay pending without counting towards the slack.
            if morsel.height() == 0 {
                continue;
            }

            let num_pending_rows = self
                .num_pending_rows
                .fetch_add(morsel.height(), Ordering::Relaxed);
            if num_pending_rows + morsel.height() >= self.slack_rows {
                morsel.source_token().stop();
            }

            let seq = morsel.seq();
            let df = morsel.into_df().await;
            let key_df = df.select(self.key_encoder.schema().iter_names())?;
            let hash_keys = self
                .key_encoder
                .hash_keys(&key_df, self.random_state.clone(), true);
            let rows = split(
                &hash_keys,
                None,
                &self.partitioner,
                NullRows::FirstPartition,
            );
            pending.push(PendingMorsel {
                seq,
                df,
                hash_keys,
                rows,
            });
        }
        Ok(())
    }
}

impl UniqueLastSink {
    fn num_groups(&self) -> usize {
        self.partitions.iter().map(|p| p.last_rows.len()).sum()
    }

    /// Moves the pending morsels to the buffer in the order they arrived and inserts their keys.
    fn insert_pending(&mut self, task_metrics: Option<&TaskMetricAggregator>) -> PolarsResult<()> {
        let mut pending = self
            .pending
            .iter_mut()
            .flat_map(|pending| pending.drain(..))
            .collect::<Vec<_>>();
        if pending.is_empty() {
            return Ok(());
        }
        *self.intake.num_pending_rows.get_mut() = 0;
        // Morsels with the same sequence number come from one pipeline, and the sort keeps them
        // in the order that pipeline received them.
        pending.sort_by_key(|morsel| morsel.seq);

        let num_buffered_rows = self.num_buffered_rows;
        let pending_ref = &pending;
        let partitions = self.partitions.iter_mut().enumerate();
        for_each_parallel(partitions, task_metrics, &|(p, partition)| async move {
            let mut all_rows = Vec::new();
            let mut offset = num_buffered_rows;
            for morsel in pending_ref {
                let rows = morsel.rows.as_ref().map(|rows| rows.partition(p));
                let rows = rows_or_all(rows, &mut all_rows, morsel.df.height());
                // SAFETY: the rows of a partition are ascending rows of the keys.
                unsafe { partition.insert(&morsel.hash_keys, rows, offset) };
                offset += morsel.df.height();
            }
            Ok(())
        })?;
        for mut morsel in pending {
            self.num_buffered_rows += morsel.df.height();
            // Compacting gathers from frames of single chunks.
            self.frames.extend(morsel.df.split_chunks());
        }
        Ok(())
    }

    /// Drops the buffered rows that are not the last of their group, if there are enough of them
    /// or if the input is done, in which case it also drops the rows outside of the slice.
    fn compact(
        &mut self,
        input_done: bool,
        task_metrics: Option<&TaskMetricAggregator>,
    ) -> PolarsResult<()> {
        let num_groups = self.num_groups();
        let num_superseded = self.num_buffered_rows - num_groups;
        let min_superseded = if input_done {
            1
        } else {
            // Copying the live rows is amortized by the superseded rows it frees.
            num_groups.max(self.intake.slack_rows)
        };
        // The live rows to keep, by their position among the live rows.
        let kept = &match self.slice {
            Some(slice) if input_done => slice.resolve(num_groups),
            _ => 0..num_groups,
        };
        if num_superseded < min_superseded && kept.len() == num_groups {
            return Ok(());
        }

        let live = &LiveRows::new(&self.partitions, self.num_buffered_rows, task_metrics)?;
        let num_tasks = self.partitions.len();
        if input_done {
            // Gathering needs the most memory, and the keys are not needed after it.
            self.partitions.clear();
        } else {
            // A row moves to the number of live rows before it.
            for_each_parallel(
                &mut self.partitions,
                task_metrics,
                &|partition| async move {
                    for row in &mut partition.last_rows {
                        *row = live.num_live_before(*row);
                    }
                    Ok(())
                },
            )?;
        }

        // A task gathers a run of frames into one frame, which bounds the number of frames.
        let rows_per_task = self.num_buffered_rows.div_ceil(num_tasks);
        let mut runs: Vec<(usize, Vec<DataFrame>)> = Vec::new();
        let mut offset = 0;
        for frame in self.frames.drain(..) {
            if offset >= runs.len() * rows_per_task {
                runs.push((offset, Vec::new()));
            }
            offset += frame.height();
            runs.last_mut().unwrap().1.push(frame);
        }
        // Shared buffers keep superseded rows alive. The output may do that, but the buffered rows
        // must not take more memory than their copy.
        let share = if input_done {
            ShareStrategy::Always
        } else {
            ShareStrategy::IfNotLarger
        };
        let mut frames = vec![DataFrame::empty(); runs.len()];
        let schema = &self.schema;
        let runs = runs.into_iter().zip(&mut frames);
        for_each_parallel(runs, task_metrics, &|((start, frames), out)| async move {
            let end = start + frames.iter().map(|frame| frame.height()).sum::<usize>();
            let mut builder = DataFrameBuilder::new(schema.clone());
            let mut num_live_before = live.num_live_before(start);
            let num_live = live.num_live_before(end) - num_live_before;
            builder.reserve(kept_part(kept, num_live_before, num_live).len());
            let mut offset = start;
            let mut idxs = Vec::new();
            for frame in frames {
                idxs.clear();
                idxs.extend(
                    TrueIdxIter::new(&live.bytes, offset, frame.height()).map(|idx| idx as IdxSize),
                );
                offset += frame.height();
                let kept_idxs = &idxs[kept_part(kept, num_live_before, idxs.len())];
                num_live_before += idxs.len();
                // SAFETY: the indices are below the height of the frame.
                unsafe { builder.gather_extend(&frame, kept_idxs, share) };
            }
            *out = builder.freeze();
            Ok(())
        })?;
        self.frames
            .extend(frames.into_iter().filter(|frame| frame.height() > 0));
        self.num_buffered_rows = kept.len();
        Ok(())
    }

    fn finish(&mut self) -> DataFrame {
        if self.frames.is_empty() {
            DataFrame::empty_with_schema(&self.schema)
        } else {
            accumulate_dataframes_vertical_unchecked(std::mem::take(&mut self.frames))
        }
    }
}

impl ComputeNode for UniqueLastNode {
    fn name(&self) -> &str {
        "unique-last"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);

        if send[0] == PortState::Done {
            *self = Self::Done;
        }

        if let Self::Sink(sink) = self {
            let input_done = recv[0] == PortState::Done;
            sink.insert_pending(state.task_metrics())?;
            sink.compact(input_done, state.task_metrics())?;
            if input_done {
                let df = sink.finish();
                *self = Self::Source(InMemorySourceNode::new(Arc::new(df), MorselSeq::default()));
            }
        }

        match self {
            Self::Sink(_) => {
                recv[0] = PortState::Ready;
                send[0] = PortState::Blocked;
            },
            Self::Source(source) => {
                recv[0] = PortState::Done;
                source.update_state(&mut [], send, state)?;
            },
            Self::Done => {
                recv[0] = PortState::Done;
                send[0] = PortState::Done;
            },
        }
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match self {
            Self::Sink(_) => NodeMemoryUsage::Accumulating,
            Self::Source(source) => source.memory_usage(),
            Self::Done => NodeMemoryUsage::Bounded,
        }
    }

    fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv_ports: &mut [Option<RecvPort<'_>>],
        send_ports: &mut [Option<SendPort<'_>>],
        state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        match self {
            Self::Sink(sink) => {
                assert!(send_ports[0].is_none());
                let receivers = recv_ports[0].take().unwrap().parallel();
                assert!(receivers.len() == sink.pending.len());
                let intake = &sink.intake;
                for (recv, pending) in receivers.into_iter().zip(&mut sink.pending) {
                    let task = intake.receive(recv, pending);
                    join_handles.push(scope.spawn_task(TaskPriority::High, task));
                }
            },
            Self::Source(source) => source.spawn(scope, &mut [], send_ports, state, join_handles),
            Self::Done => unreachable!(),
        }
    }
}
