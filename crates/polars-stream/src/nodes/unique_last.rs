use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use polars_arrow::array::builder::ShareStrategy;
use polars_arrow::bitmap::iterator::TrueIdxIter;
use polars_async::ASYNC;
use polars_async::primitives::opt_spawned_future::parallelize_first_to_local;
use polars_core::frame::builder::DataFrameBuilder;
use polars_core::prelude::*;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_expr::groups::{Grouper, new_hash_grouper};
use polars_expr::hash_keys::{HashKeys, KeyEncoder};
use polars_utils::IdxSize;
use polars_utils::hashing::HashPartitioner;

use super::compute_node_prelude::*;
use super::in_memory_source::InMemorySourceNode;
use crate::morsel::get_ideal_morsel_size;

/// The number of superseded rows below which compacting is not worthwhile, in ideal morsels.
const MIN_COMPACT_MORSELS: usize = 64;

/// The morsel height below which spawning a task per partition costs more than it saves.
const MIN_PARALLEL_INSERT_ROWS: usize = 1 << 14;

/// A node which keeps the last row of each key, in the order of those rows.
pub enum UniqueLastNode {
    Sink(Box<UniqueLastSink>),
    Source(InMemorySourceNode),
    Done,
}

pub struct UniqueLastSink {
    schema: Arc<Schema>,
    key_encoder: KeyEncoder,
    random_state: PlRandomState,
    partitioner: HashPartitioner,
    partitions: Vec<Partition>,
    /// The rows of the morsel being pushed that belong to each partition.
    partition_idxs: Vec<Vec<IdxSize>>,
    /// The buffered rows in the order they arrived.
    frames: Vec<DataFrame>,
    num_buffered_rows: usize,
    min_compact_rows: usize,
}

/// The keys of one hash partition.
struct Partition {
    grouper: Box<dyn Grouper>,
    /// The position in the buffer of the last row of each group.
    last_rows: Vec<u64>,
    group_idxs: Vec<IdxSize>,
}

impl Partition {
    /// # Safety
    /// The `idxs` must be ascending and in bounds of the keys.
    #[allow(clippy::unnecessary_cast)]
    unsafe fn insert(&mut self, hash_keys: &HashKeys, idxs: &[IdxSize], offset: u64) {
        self.group_idxs.clear();
        unsafe {
            self.grouper
                .insert_keys_subset(hash_keys, idxs, Some(&mut self.group_idxs));
        }
        self.last_rows.resize(self.grouper.num_groups() as usize, 0);
        for (group, idx) in self.group_idxs.iter().zip(idxs) {
            // SAFETY: groups are below `num_groups`.
            unsafe {
                *self.last_rows.get_unchecked_mut(*group as usize) = offset + *idx as u64;
            }
        }
    }
}

/// A bitmap of the buffered rows that are the last of their group.
struct LiveRows {
    /// Whole words, with at least one bit past the last row.
    bytes: Vec<u8>,
    num_live_before_word: Vec<u64>,
}

impl LiveRows {
    fn new(bytes: Vec<u8>) -> Self {
        let mut num_live = 0;
        let num_live_before_word = bytes
            .chunks_exact(8)
            .map(|word| {
                let before = num_live;
                num_live += u64::from_le_bytes(word.try_into().unwrap()).count_ones() as u64;
                before
            })
            .collect();
        Self {
            bytes,
            num_live_before_word,
        }
    }

    /// The number of live rows before `row`.
    fn num_live_before(&self, row: u64) -> u64 {
        let word_idx = (row / 64) as usize;
        let word = u64::from_le_bytes(self.bytes[8 * word_idx..][..8].try_into().unwrap());
        let live_before_in_word = word & ((1 << (row % 64)) - 1);
        self.num_live_before_word[word_idx] + live_before_in_word.count_ones() as u64
    }
}

impl UniqueLastNode {
    pub fn new(
        schema: Arc<Schema>,
        keys: &[PlSmallStr],
        num_partitions: usize,
    ) -> PolarsResult<Self> {
        let key_encoder = KeyEncoder::new(Arc::new(schema.try_project(keys)?), true, &[]);
        let partitions = (0..num_partitions)
            .map(|_| Partition {
                grouper: new_hash_grouper(&key_encoder),
                last_rows: Vec::new(),
                group_idxs: Vec::new(),
            })
            .collect();
        Ok(Self::Sink(Box::new(UniqueLastSink {
            schema,
            key_encoder,
            random_state: PlRandomState::default(),
            partitioner: HashPartitioner::new(num_partitions, 0),
            partitions,
            partition_idxs: vec![Vec::new(); num_partitions],
            frames: Vec::new(),
            num_buffered_rows: 0,
            min_compact_rows: MIN_COMPACT_MORSELS * get_ideal_morsel_size(),
        })))
    }
}

impl UniqueLastSink {
    fn num_groups(&self) -> usize {
        self.partitions.iter().map(|p| p.last_rows.len()).sum()
    }

    async fn push(&mut self, mut df: DataFrame) {
        if df.height() == 0 {
            return;
        }

        let key_df = df.select(self.key_encoder.schema().iter_names()).unwrap();
        let hash_keys = self
            .key_encoder
            .hash_keys(&key_df, self.random_state.clone(), true);
        hash_keys.gen_idxs_per_partition(
            &self.partitioner,
            &mut self.partition_idxs,
            &mut [],
            None,
            true,
        );
        let offset = self.num_buffered_rows as u64;
        if df.height() < MIN_PARALLEL_INSERT_ROWS {
            for (partition, idxs) in self.partitions.iter_mut().zip(&mut self.partition_idxs) {
                // SAFETY: the partitioner yields ascending rows of the keys.
                unsafe { partition.insert(&hash_keys, idxs, offset) };
                idxs.clear();
            }
        } else {
            let hash_keys = Arc::new(hash_keys);
            let tasks = self
                .partitions
                .drain(..)
                .zip(self.partition_idxs.drain(..))
                .map(|(mut partition, mut idxs)| {
                    let hash_keys = hash_keys.clone();
                    async move {
                        // SAFETY: the partitioner yields ascending rows of the keys.
                        unsafe { partition.insert(&hash_keys, &idxs, offset) };
                        idxs.clear();
                        (partition, idxs)
                    }
                });
            for task in parallelize_first_to_local(TaskPriority::High, None, tasks) {
                let (partition, idxs) = task.await;
                self.partitions.push(partition);
                self.partition_idxs.push(idxs);
            }
        }
        self.num_buffered_rows += df.height();
        // Compacting gathers from frames of single chunks.
        self.frames.extend(df.split_chunks());

        let live = self.num_groups();
        let superseded = self.num_buffered_rows - live;
        // Copying the live rows is amortized by the superseded rows it frees.
        if superseded >= live.max(self.min_compact_rows) {
            self.compact().await;
        }
    }

    /// Drops the buffered rows that are not the last of their group.
    async fn compact(&mut self) {
        let num_partitions = self.partitions.len();

        // Partitions share bytes, so they set their bits atomically.
        let live = (0..(self.num_buffered_rows / 64 + 1) * 8)
            .map(|_| AtomicU8::new(0))
            .collect::<Vec<_>>();
        let live = Arc::new(live);
        let tasks = self.partitions.drain(..).map(|partition| {
            let live = live.clone();
            async move {
                for row in &partition.last_rows {
                    live[(row / 8) as usize].fetch_or(1 << (row % 8), Ordering::Relaxed);
                }
                partition
            }
        });
        for task in parallelize_first_to_local(TaskPriority::High, None, tasks) {
            self.partitions.push(task.await);
        }
        let live = live.iter().map(|byte| byte.load(Ordering::Relaxed));
        let live = Arc::new(LiveRows::new(live.collect()));

        // A row moves to the number of live rows before it.
        let tasks = self.partitions.drain(..).map(|mut partition| {
            let live = live.clone();
            async move {
                for row in &mut partition.last_rows {
                    *row = live.num_live_before(*row);
                }
                partition
            }
        });
        let remap_tasks = parallelize_first_to_local(TaskPriority::High, None, tasks);

        // Each task gathers a run of frames into one frame.
        let rows_per_task = self.num_buffered_rows.div_ceil(num_partitions);
        let mut runs: Vec<(usize, Vec<DataFrame>)> = Vec::new();
        let mut offset = 0;
        let mut run_rows = rows_per_task;
        for frame in self.frames.drain(..) {
            if run_rows >= rows_per_task {
                runs.push((offset, Vec::new()));
                run_rows = 0;
            }
            run_rows += frame.height();
            offset += frame.height();
            runs.last_mut().unwrap().1.push(frame);
        }
        let tasks = runs.into_iter().map(|(start, frames)| {
            let live = live.clone();
            let schema = self.schema.clone();
            async move {
                let end = start + frames.iter().map(|frame| frame.height()).sum::<usize>();
                let num_live =
                    live.num_live_before(end as u64) - live.num_live_before(start as u64);
                let mut builder = DataFrameBuilder::new(schema);
                builder.reserve(num_live as usize);
                let mut offset = start;
                let mut idxs = Vec::new();
                for frame in frames {
                    idxs.clear();
                    idxs.extend(
                        TrueIdxIter::new(&live.bytes, offset, frame.height())
                            .map(|idx| idx as IdxSize),
                    );
                    offset += frame.height();
                    // SAFETY: the indices are below the height of the frame.
                    unsafe { builder.gather_extend(&frame, &idxs, ShareStrategy::Never) };
                }
                builder.freeze()
            }
        });
        let gather_tasks = parallelize_first_to_local(TaskPriority::High, None, tasks);

        for task in remap_tasks {
            self.partitions.push(task.await);
        }
        for task in gather_tasks {
            let frame = task.await;
            if frame.height() > 0 {
                self.frames.push(frame);
            }
        }
        self.num_buffered_rows = self.num_groups();
    }

    async fn finish(&mut self) -> DataFrame {
        if self.num_buffered_rows > self.num_groups() {
            self.compact().await;
        }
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

        if let Self::Sink(sink) = self
            && recv[0] == PortState::Done
        {
            let df = ASYNC.block_in_place_on(sink.finish());
            *self = Self::Source(InMemorySourceNode::new(Arc::new(df), MorselSeq::default()));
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
                let mut recv = recv_ports[0].take().unwrap().serial();
                join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                    while let Ok(morsel) = recv.recv().await {
                        sink.push(morsel.into_df().await).await;
                    }
                    Ok(())
                }));
            },
            Self::Source(source) => source.spawn(scope, &mut [], send_ports, state, join_handles),
            Self::Done => unreachable!(),
        }
    }
}
