use std::cmp::Reverse;
use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use futures::future::BoxFuture;
use polars_async::parallel::for_each_parallel;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::config;
use polars_ooc::{MemoryGrant, MemoryReservation, MostRecentSpillContext, memory_manager};

use super::tuning::JoinTuning;
use crate::hash_shuffle::frame_with_keys::FrameWithKeys;
use crate::hash_shuffle::store::StoredPartition;
use crate::hash_shuffle::writer::PartitionedWriter;
use crate::morsel::{SourceToken, get_ideal_morsel_size};
use crate::nodes::compute_node_prelude::*;

/// One hash partition: its stored frames, build frames as input 0 and probe frames as input 1,
/// and its table while it is in memory.
pub struct JoinPartition<T> {
    pub stored: StoredPartition,
    pub table: Option<T>,
    /// The estimated memory of its table, in bytes.
    pub table_bytes: u64,
    /// The estimated keys of a table that is not built yet, and the memory of the slots it starts
    /// with, in bytes.
    pub keys: u64,
    pub slots_bytes: u64,
}

impl<T> JoinPartition<T> {
    /// The estimated memory of its table beyond its stored build frames, in bytes.
    pub fn net_table_bytes(&self) -> u64 {
        self.table_bytes.saturating_sub(self.stored.input_size(0))
    }
}

/// One kind of per-partition join table, for the join flush: how a table is built from the build
/// frames of a partition, consumes its probe frames, and what is output afterwards.
pub trait FlushTable: Send + Sync {
    type Params: Sync;
    type Builder: Send;
    type Table: Send;
    /// The output buffers of one flush task.
    type Output: Send;

    /// The name of the join, for verbose output.
    fn name(&self) -> &'static str;

    fn new_output(&self, params: &Self::Params) -> Self::Output;

    /// Starts building the table of partition `index`, with an estimated `keys` keys.
    fn builder(&self, index: usize, keys: u64, params: &Self::Params) -> Self::Builder;

    fn add_build_frame(
        &self,
        builder: &mut Self::Builder,
        frame: &FrameWithKeys,
        params: &Self::Params,
    );

    fn finish(&self, builder: Self::Builder) -> Self::Table;

    /// Consumes the rows of the probe frame `frame` from `offset` on, until they are all consumed
    /// or the output is full, and returns a full output. `None`: the frame is consumed and its
    /// rows are gathered, so `out` no longer refers to it. The columns of `frame` must be single
    /// chunks.
    fn probe<'a>(
        &'a self,
        table: &'a mut Self::Table,
        frame: &'a FrameWithKeys,
        offset: &'a mut usize,
        out: &'a mut Self::Output,
        params: &'a Self::Params,
        state: &'a ExecutionState,
    ) -> BoxFuture<'a, PolarsResult<Option<DataFrame>>>;

    /// The output left once all probe frames are consumed.
    fn take_output(&self, out: &mut Self::Output, params: &Self::Params) -> Option<DataFrame>;

    /// Whether rows of a table are output once its probe frames are consumed.
    fn emits_table(&self, params: &Self::Params) -> bool;

    /// The next rows of `table` to output from `offset` on, or `None` once all are output.
    fn emit_table(
        &self,
        table: &mut Self::Table,
        offset: &mut usize,
        out: &mut Self::Output,
        params: &Self::Params,
    ) -> Option<DataFrame>;

    /// Whether the rows of the build side, or else the probe side, of a partition without rows of
    /// the other side are output.
    fn emits_lone_rows(&self, build_side: bool, params: &Self::Params) -> bool;

    /// The output of rows `df` of the build side, or else the probe side, that met no rows of the
    /// other side.
    fn lone_rows_output(&self, df: DataFrame, build_side: bool, params: &Self::Params)
    -> DataFrame;
}

/// What the flush takes over once the probe input ends.
pub struct FlushInput<P: FlushTable> {
    pub kind: P,
    pub partitions: Vec<JoinPartition<P::Table>>,
    /// One per pipeline, with the probe rows of the stored partitions.
    pub writers: Vec<PartitionedWriter>,
    /// The build rows with a null key, if they are output.
    pub null_build_rows: Option<StoredPartition>,
    pub grant: MemoryGrant,
    pub max_seq_sent: MorselSeq,
}

/// Where the build rows of one partition go: into a table, or into stored frames.
pub enum BuildTarget<B> {
    Table(B),
    Stored(StoredPartition),
}

/// The memory grant of a join's tables and the partitions of its build side.
pub struct BuildPlan {
    pub grant: MemoryGrant,
    pub wanted_grant_bytes: u64,
    /// The estimated memory of the tables if they are all in memory, in bytes.
    pub table_bytes: u64,
    pub num_partitions: usize,
    /// Whether the partitions are stored, as their tables don't fit in the grant.
    pub stores_partitions: bool,
    pub spill_ctx: MostRecentSpillContext,
}

impl BuildPlan {
    /// Takes the memory grant for tables with `table_rows` rows, which take `tables_bytes(n)`
    /// bytes if there are `n`. Joins that can't store partitions keep all their tables in memory,
    /// so they ask for all of it.
    pub fn new(
        tables_bytes: impl Fn(usize) -> u64,
        table_rows: u64,
        can_store: bool,
        spill_ctx: MostRecentSpillContext,
        tuning: &JoinTuning,
        state: &StreamingExecutionState,
    ) -> Self {
        let num_tables =
            tuning.num_in_memory_tables(table_rows, tables_bytes(1), state.num_pipelines);
        let table_bytes = tables_bytes(num_tables);
        let wanted_grant_bytes = if can_store {
            table_bytes.min(tuning.max_grant_bytes())
        } else {
            table_bytes
        };
        let grant = MemoryGrant::take(wanted_grant_bytes, tuning.max_grant_fraction);
        let stored_partitions = if can_store {
            tuning.num_partitions(table_bytes, grant.bytes(), state.num_pipelines)
        } else {
            None
        };
        Self {
            grant,
            wanted_grant_bytes,
            table_bytes,
            num_partitions: stored_partitions.unwrap_or(num_tables),
            stores_partitions: stored_partitions.is_some(),
            spill_ctx,
        }
    }

    /// The target of each partition, with `new_table` making the table of a partition by index.
    /// With `null_frames`, the rows without a hash are stored after the last partition. Tables take
    /// `net_bytes` bytes beyond the frames they are built from, of which `new_table` allocates
    /// `slots_bytes` bytes in all. The reservation is for the rest.
    pub fn targets<B>(
        &self,
        null_frames: bool,
        net_bytes: u64,
        slots_bytes: u64,
        mut new_table: impl FnMut(usize) -> B,
    ) -> (Vec<BuildTarget<B>>, Option<MemoryReservation>) {
        let mut reservation = (!self.stores_partitions)
            .then(|| memory_manager().reserve_blocking(net_bytes.max(slots_bytes)));
        let targets = (0..self.num_partitions + usize::from(null_frames))
            .map(|index| {
                if !self.stores_partitions && index < self.num_partitions {
                    BuildTarget::Table(new_table(index))
                } else {
                    BuildTarget::Stored(StoredPartition::new(index, 2, self.spill_ctx.clone()))
                }
            })
            .collect();
        if let Some(reservation) = &mut reservation {
            reservation.shrink_to(net_bytes.saturating_sub(slots_bytes));
        }
        (targets, reservation)
    }

    /// Builds the tables of the smallest stored partitions that fit in the grant. Returns the
    /// number of partitions in memory, and one writer per pipeline for the probe rows of the
    /// stored partitions, or none if all are in memory.
    pub fn build_in_memory<P: FlushTable>(
        &self,
        partitions: &mut [JoinPartition<P::Table>],
        kind: &P,
        params: &P::Params,
        tuning: &JoinTuning,
        state: &StreamingExecutionState,
    ) -> PolarsResult<(usize, Vec<PartitionedWriter>)> {
        let num_in_memory = if self.stores_partitions {
            build_smallest_tables(partitions, kind, params, tuning, self.grant.bytes(), state)?
        } else {
            self.num_partitions
        };
        let num_stored = self.num_partitions - num_in_memory;
        let writers = if num_stored > 0 {
            let frame_bytes = tuning.writer_frame_bytes(state.num_pipelines, num_stored);
            (0..state.num_pipelines)
                .map(|_| {
                    PartitionedWriter::new(self.num_partitions, frame_bytes, self.spill_ctx.clone())
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok((num_in_memory, writers))
    }
}

/// Builds the tables of the stored partitions with the smallest tables in parallel: as many as fit
/// in `grant_bytes`, or as forced. Returns how many.
fn build_smallest_tables<P: FlushTable>(
    partitions: &mut [JoinPartition<P::Table>],
    kind: &P,
    params: &P::Params,
    tuning: &JoinTuning,
    grant_bytes: u64,
    state: &StreamingExecutionState,
) -> PolarsResult<usize> {
    let mut by_size: Vec<&mut JoinPartition<P::Table>> = partitions.iter_mut().collect();
    by_size.sort_by_key(|p| p.table_bytes);
    let sizes: Vec<u64> = by_size.iter().map(|p| p.table_bytes).collect();
    let num_in_memory = tuning.num_in_memory_partitions(&sizes, grant_bytes);
    by_size.truncate(num_in_memory);

    for_each_parallel(by_size, state.task_metrics(), &|p| async move {
        let (mut builder, _reservation) = start_table(kind, p, params).await;
        while let Some((_, frame)) = p.stored.pop_frame() {
            let frame = frame.load().await;
            kind.add_build_frame(&mut builder, &frame, params);
            memory_manager().spill().await;
        }
        p.table = Some(kind.finish(builder));
        Ok(())
    })?;
    Ok(num_in_memory)
}

/// Starts building the table of a stored partition. The reservation is for what it allocates while
/// the build frames are added.
fn start_table<'a, P: FlushTable>(
    kind: &'a P,
    partition: &JoinPartition<P::Table>,
    params: &'a P::Params,
) -> impl Future<Output = (P::Builder, MemoryReservation)> + Send + use<'a, P> {
    let (index, keys) = (partition.stored.index(), partition.keys);
    let (net_bytes, slots_bytes) = (partition.net_table_bytes(), partition.slots_bytes);
    async move {
        let mut reservation = memory_manager().reserve(net_bytes.max(slots_bytes)).await;
        let builder = kind.builder(index, keys, params);
        reservation.shrink_to(net_bytes.saturating_sub(slots_bytes));
        (builder, reservation)
    }
}

/// The work of one flush task, kept across execution phases.
enum TaskState<P: FlushTable> {
    Idle,
    /// The table of a stored partition being built from its build frames. Its `bytes` are
    /// admitted.
    Building {
        stored: StoredPartition,
        builder: P::Builder,
        bytes: u64,
        _reservation: MemoryReservation,
    },
    /// The table of a stored partition consuming its probe frames, from row `offset` of `frame`
    /// on.
    Probing {
        stored: StoredPartition,
        table: P::Table,
        frame: Option<Box<FrameWithKeys>>,
        offset: usize,
        bytes: u64,
    },
    /// A table whose probe frames are consumed, outputting its rows from `offset` on.
    EmitTable {
        table: P::Table,
        offset: usize,
        bytes: u64,
    },
    /// The frames of one side of a partition, without rows of the other side, being sent from row
    /// `offset` of `frame` on.
    EmitFrames {
        stored: StoredPartition,
        build_side: bool,
        frame: Option<DataFrame>,
        offset: usize,
    },
}

/// One flush task: its work and the output it gathers.
struct Task<P: FlushTable> {
    state: TaskState<P>,
    out: P::Output,
}

/// Work taken from the queue.
enum Work<P: FlushTable> {
    Ready(TaskState<P>),
    /// A stored partition, admitted.
    Stored(JoinPartition<P::Table>),
}

/// The work left and the memory of the admitted tables, shared by the flush tasks.
struct Queue<P: FlushTable> {
    /// Work that needs no admission: tables already in memory first, then frames to send.
    ready: VecDeque<TaskState<P>>,
    /// Stored partitions, largest table first.
    stored: VecDeque<JoinPartition<P::Table>>,
    /// The bytes of the tables in memory or being built.
    admitted: u64,
}

impl<P: FlushTable> Queue<P> {
    /// Takes ready work, or else the largest stored partition if its table fits in `grant_bytes`
    /// next to the admitted tables, or if no table is admitted.
    fn take(&mut self, grant_bytes: u64) -> Option<Work<P>> {
        if let Some(state) = self.ready.pop_front() {
            return Some(Work::Ready(state));
        }
        let bytes = self.stored.front()?.table_bytes;
        if self.admitted > 0 && self.admitted + bytes > grant_bytes {
            return None;
        }
        self.admitted += bytes;
        Some(Work::Stored(self.stored.pop_front().unwrap()))
    }
}

/// What the flush tasks share.
struct Shared<P: FlushTable> {
    queue: Mutex<Queue<P>>,
    /// Shrunk to the remaining bytes.
    grant: MemoryGrant,
    /// The bytes of the tables not yet freed, including those not yet built.
    remaining: AtomicU64,
    kind: P,
    next_seq: AtomicU64,
    /// Set when a task failed, so that the others stop.
    failed: AtomicBool,
}

/// Emits what is left once the probe input ends, across execution phases: the rows output from
/// the tables in memory, the build rows with a null key, and the join of each stored partition,
/// whose tables are built as the memory grant allows. Each task works on one item at a time, keeps
/// it in its state when a phase ends, and resumes it first. A task that finds no work it can start
/// ends its phase: waiting would keep its output port open, which holds back a downstream node
/// that receives the morsels in order.
pub struct FlushState<P: FlushTable> {
    shared: Shared<P>,
    /// Task i alone touches `tasks[i]`.
    tasks: Vec<Task<P>>,
}

impl<P: FlushTable> FlushState<P> {
    pub fn new(
        input: FlushInput<P>,
        params: &P::Params,
        state: &StreamingExecutionState,
    ) -> PolarsResult<Self> {
        let FlushInput {
            kind,
            mut partitions,
            writers,
            null_build_rows,
            grant,
            max_seq_sent,
        } = input;
        let emits_table = kind.emits_table(params);
        let lone_build_rows = kind.emits_lone_rows(true, params);
        let lone_probe_rows = kind.emits_lone_rows(false, params);

        for writer in writers {
            for (p, frames) in partitions.iter_mut().zip(writer.finish()) {
                p.stored.append(1, frames);
            }
        }

        let mut tables = VecDeque::new();
        let mut frames = VecDeque::new();
        let mut stored = Vec::new();
        let mut to_free = Vec::new();
        let mut table_bytes = 0;
        let (mut probe_rows, mut probe_bytes) = (0, 0);
        for mut partition in partitions {
            if let Some(in_memory) = partition.table.take() {
                if emits_table {
                    table_bytes += partition.table_bytes;
                    tables.push_back(TaskState::EmitTable {
                        table: in_memory,
                        offset: 0,
                        bytes: partition.table_bytes,
                    });
                } else {
                    to_free.push(in_memory);
                }
                continue;
            }

            probe_rows += partition.stored.num_rows(1);
            probe_bytes += partition.stored.input_size(1);
            let has_build_rows = partition.stored.num_rows(0) > 0;
            let has_probe_rows = partition.stored.num_rows(1) > 0;
            if has_build_rows && has_probe_rows {
                stored.push(partition);
            } else if (has_build_rows && lone_build_rows) || (has_probe_rows && lone_probe_rows) {
                frames.push_back(TaskState::EmitFrames {
                    stored: partition.stored,
                    build_side: has_build_rows,
                    frame: None,
                    offset: 0,
                });
            }
        }
        if let Some(partition) = null_build_rows
            && partition.num_rows(0) > 0
        {
            frames.push_back(TaskState::EmitFrames {
                stored: partition,
                build_side: true,
                frame: None,
                offset: 0,
            });
        }
        if !stored.is_empty() && config::verbose() {
            eprintln!(
                "[{}]: flushing {} stored partitions with {probe_rows} probe rows ({probe_bytes} bytes)",
                kind.name(),
                stored.len()
            );
        }

        for_each_parallel(to_free, state.task_metrics(), &|table| async move {
            drop(table);
            Ok(())
        })?;

        stored.sort_by_key(|p| Reverse(p.table_bytes));
        let remaining = table_bytes + stored.iter().map(|p| p.table_bytes).sum::<u64>();
        grant.shrink_to(remaining);
        tables.append(&mut frames);
        let queue = Queue {
            ready: tables,
            stored: stored.into(),
            admitted: table_bytes,
        };

        let tasks = (0..state.num_pipelines)
            .map(|_| Task {
                state: TaskState::Idle,
                out: kind.new_output(params),
            })
            .collect();
        let shared = Shared {
            queue: Mutex::new(queue),
            grant,
            remaining: AtomicU64::new(remaining),
            kind,
            next_seq: AtomicU64::new(max_seq_sent.successor().to_u64()),
            failed: AtomicBool::new(false),
        };
        Ok(Self { shared, tasks })
    }

    pub fn is_finished(&self) -> bool {
        let queue = self.shared.queue.lock().unwrap();
        queue.ready.is_empty()
            && queue.stored.is_empty()
            && self
                .tasks
                .iter()
                .all(|task| matches!(task.state, TaskState::Idle))
    }

    /// One task per sender.
    pub fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        senders: Vec<PortSender>,
        params: &'env P::Params,
        state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert_eq!(senders.len(), self.tasks.len());
        let num_resumed = self
            .tasks
            .iter()
            .filter(|task| !matches!(task.state, TaskState::Idle))
            .count();
        if num_resumed > 0 && config::verbose() {
            eprintln!(
                "[{}]: resuming {num_resumed} partly flushed partitions",
                self.shared.kind.name()
            );
        }
        let Self { shared, tasks } = self;
        let shared = &*shared;
        let source_token = SourceToken::new();
        for (send, task) in senders.into_iter().zip(tasks.iter_mut()) {
            let source_token = source_token.clone();
            join_handles.push(scope.spawn_task(TaskPriority::Low, async move {
                let result = shared.run(task, send, &source_token, params, state).await;
                if result.is_err() {
                    shared.failed.store(true, Ordering::Relaxed);
                }
                result
            }));
        }
    }
}

impl<P: FlushTable> Shared<P> {
    /// Releases the bytes of a freed table.
    fn release(&self, bytes: u64) {
        self.queue.lock().unwrap().admitted -= bytes;
        let remaining = self.remaining.fetch_sub(bytes, Ordering::Relaxed) - bytes;
        self.grant.shrink_to(remaining);
    }

    /// Takes the next work that can start into `task`. Returns `false` if there is none.
    async fn take_work(&self, task: &mut Task<P>, params: &P::Params) -> bool {
        let work = self.queue.lock().unwrap().take(self.grant.bytes());
        match work {
            Some(Work::Ready(state)) => task.state = state,
            Some(Work::Stored(partition)) => {
                let (builder, reservation) = start_table(&self.kind, &partition, params).await;
                task.state = TaskState::Building {
                    builder,
                    stored: partition.stored,
                    bytes: partition.table_bytes,
                    _reservation: reservation,
                };
            },
            None => return false,
        }
        true
    }

    /// Works on `task` until no work it can start is left, a stop is requested or another task
    /// failed.
    async fn run(
        &self,
        task: &mut Task<P>,
        mut send: PortSender,
        source_token: &SourceToken,
        params: &P::Params,
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        let wait_group = WaitGroup::default();
        let morsel_size = get_ideal_morsel_size().max(1);
        loop {
            if source_token.stop_requested() || self.failed.load(Ordering::Relaxed) {
                return Ok(());
            }

            let mut output = None;
            match &mut task.state {
                TaskState::Idle => {
                    if !self.take_work(task, params).await {
                        return Ok(());
                    }
                    continue;
                },
                TaskState::Building {
                    stored, builder, ..
                } => match stored.pop_frame() {
                    Some((0, frame)) => {
                        let frame = frame.load().await;
                        self.kind.add_build_frame(builder, &frame, params);
                    },
                    next => {
                        let frame = match next {
                            Some((_, frame)) => Some(Box::new(frame.load().await)),
                            None => None,
                        };
                        let TaskState::Building {
                            stored,
                            builder,
                            bytes,
                            ..
                        } = core::mem::replace(&mut task.state, TaskState::Idle)
                        else {
                            unreachable!()
                        };
                        task.state = TaskState::Probing {
                            stored,
                            table: self.kind.finish(builder),
                            frame,
                            offset: 0,
                            bytes,
                        };
                    },
                },
                TaskState::Probing {
                    stored,
                    table,
                    frame,
                    offset,
                    bytes,
                } => {
                    if let Some(f) = frame {
                        let exec_state = &state.in_memory_exec_state;
                        output = self
                            .kind
                            .probe(table, f, offset, &mut task.out, params, exec_state)
                            .await?;
                        if output.is_none() {
                            *frame = None;
                            *offset = 0;
                            if let Some((_, next)) = stored.pop_frame() {
                                *frame = Some(Box::new(next.load().await));
                            }
                        }
                    } else if let Some(df) = self.kind.take_output(&mut task.out, params) {
                        output = Some(df);
                    } else if self.kind.emits_table(params) {
                        let TaskState::Probing { table, bytes, .. } =
                            core::mem::replace(&mut task.state, TaskState::Idle)
                        else {
                            unreachable!()
                        };
                        task.state = TaskState::EmitTable {
                            table,
                            offset: 0,
                            bytes,
                        };
                    } else {
                        let bytes = *bytes;
                        task.state = TaskState::Idle;
                        self.release(bytes);
                    }
                },
                TaskState::EmitTable {
                    table,
                    offset,
                    bytes,
                } => {
                    output = self.kind.emit_table(table, offset, &mut task.out, params);
                    if output.is_none() {
                        let bytes = *bytes;
                        task.state = TaskState::Idle;
                        self.release(bytes);
                    }
                },
                TaskState::EmitFrames {
                    stored,
                    build_side,
                    frame,
                    offset,
                } => {
                    if let Some(df) = frame
                        && *offset < df.height()
                    {
                        let df = df.slice((*offset, morsel_size));
                        *offset += df.height();
                        output = Some(self.kind.lone_rows_output(df, *build_side, params));
                    } else if let Some((_, next)) = stored.pop_frame() {
                        *frame = Some(next.load().await.frame);
                        *offset = 0;
                    } else {
                        task.state = TaskState::Idle;
                    }
                },
            }

            if let Some(df) = output {
                let seq = MorselSeq::new(self.next_seq.fetch_add(1, Ordering::Relaxed));
                let mut morsel = Morsel::new_unregistered(df, seq, source_token.clone());
                morsel.set_consume_token(wait_group.token());
                if send.send(morsel).await.is_err() {
                    return Ok(());
                }
                wait_group.wait().await;
            }
            memory_manager().spill().await;
        }
    }
}
