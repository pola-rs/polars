use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use futures::FutureExt;
use polars_arrow::array::builder::ShareStrategy;
use polars_core::config;
use polars_core::frame::builder::DataFrameBuilder;
use polars_core::schema::Schema;
use polars_expr::idx_table::{DenseIdxTable, IdxTable};
use polars_ooc::{MostRecentSpillContext, memory_manager};
use polars_utils::IdxSize;
use polars_utils::cardinality_sketch::CardinalitySketch;
use polars_utils::hashing::HashPartitioner;

use super::flush::EquiFlushTable;
use super::probe::{ProbePartitions, ProbeState, ProbeTable};
use super::{EquiJoinParams, select_keys_with_columns, select_payload};
use crate::hash_shuffle::batches::{
    BuildPartition, build_from_batches, make_batches, make_ordered_batches,
};
use crate::hash_shuffle::frame_with_keys::{FrameWithKeys, SpillFrameWithKeys};
use crate::hash_shuffle::split::{NullRows, rows_or_all};
use crate::hash_shuffle::store::StoredPartition;
use crate::nodes::compute_node_prelude::*;
use crate::nodes::joins::BufferedStream;
use crate::nodes::joins::flush::{BuildPlan, BuildTarget, JoinPartition};
use crate::nodes::joins::key_bits::KeyBounds;
use crate::nodes::joins::runtime_filter::KeyFilterBuilder;
use crate::nodes::joins::tuning::{BuildStats, JoinTuning};
use crate::nodes::joins::utils::reserved_keys;

/// Build keys in a range that needs a dense table up to this size get one however few there are.
const MIN_DENSE_TABLE_BYTES: u64 = 256 * 1024;

#[derive(Default)]
pub struct LocalBuilder {
    // The morsels seen by this builder, with their hashed keys.
    frames: Vec<(MorselSeq, SpillFrameWithKeys)>,

    // A cardinality sketch of the keys seen by this builder.
    sketch: CardinalitySketch,

    // The rows and bytes seen by this builder.
    stats: BuildStats,

    // The range of the keys seen by this builder.
    key_bounds: KeyBounds,

    // The key of each runtime filter seen by this builder.
    key_filters: Vec<KeyFilterBuilder>,
}

/// The hash table and payload of one partition while they are built.
pub struct PartitionBuilder {
    index: usize,
    table: Box<dyn IdxTable>,
    payload: DataFrameBuilder,
    // Position of each payload row in the full build input, if tracked.
    row_positions: Vec<u64>,
    all_rows: Vec<IdxSize>,
}

impl PartitionBuilder {
    /// `table` must be empty. Reserves room in it for the `reserved_keys` of `estimated_keys`.
    pub fn new(
        index: usize,
        mut table: Box<dyn IdxTable>,
        payload_schema: Arc<Schema>,
        estimated_keys: usize,
    ) -> Self {
        table.reserve(reserved_keys(estimated_keys));
        Self {
            index,
            table,
            payload: DataFrameBuilder::new(payload_schema),
            row_positions: Vec::new(),
            all_rows: Vec::new(),
        }
    }

    /// Inserts the rows `rows` of `frame`, or all its rows. If `first_row` is given, the position
    /// of the first row of `frame` in the full build input, the positions of the rows are kept.
    pub fn add_rows(
        &mut self,
        frame: &FrameWithKeys,
        rows: Option<&[IdxSize]>,
        track_unmatchable: bool,
        first_row: Option<u64>,
    ) {
        let keys = &frame.keys;
        let rows = rows_or_all(rows, &mut self.all_rows, keys.len());
        if rows.is_empty() {
            return;
        }
        unsafe {
            self.table.insert_keys_subset(keys, rows, track_unmatchable);
            self.payload
                .gather_extend(&frame.frame, rows, ShareStrategy::Never);
        }
        if let Some(first_row) = first_row {
            #[allow(clippy::unnecessary_cast)] // Necessary when IdxSize = u64.
            self.row_positions
                .extend(rows.iter().map(|i| first_row + *i as u64));
        }
    }

    pub fn finish(self) -> ProbeTable {
        ProbeTable {
            hash_table: self.table,
            payload: self.payload.freeze(),
            row_positions: self.row_positions,
        }
    }
}

pub struct BuildState {
    pub local_builders: Vec<LocalBuilder>,
    sampled_probe_morsels: BufferedStream,
}

impl BuildState {
    pub fn new(
        num_pipelines: usize,
        params: &EquiJoinParams,
        sampled_probe_morsels: BufferedStream,
    ) -> Self {
        let local_builders = (0..num_pipelines)
            .map(|_| LocalBuilder {
                key_filters: if params.publishes_runtime_filters() {
                    params.runtime_filters.new_builders()
                } else {
                    Vec::new()
                },
                ..Default::default()
            })
            .collect();
        Self {
            local_builders,
            sampled_probe_morsels,
        }
    }

    pub async fn sink(
        mut recv: PortReceiver,
        local: &mut LocalBuilder,
        params: &EquiJoinParams,
        state: &StreamingExecutionState,
        spill_ctx: &MostRecentSpillContext,
    ) -> PolarsResult<()> {
        let (key_selectors, payload_selector);
        if params.left_is_build.unwrap() {
            payload_selector = &params.left_payload_select;
            key_selectors = &params.left_key_selectors;
        } else {
            payload_selector = &params.right_payload_select;
            key_selectors = &params.right_key_selectors;
        };

        let publishes_runtime_filters = params.publishes_runtime_filters();
        while let Ok(morsel) = recv.recv().await {
            // Compute hashed keys and payload.
            let df = morsel.df().await;
            let (hash_keys, keys) =
                select_keys_with_columns(&df, key_selectors, params, &state.in_memory_exec_state)
                    .await?;
            if publishes_runtime_filters {
                params
                    .runtime_filters
                    .extend(&keys, &mut local.key_filters)?;
            }
            let payload = select_payload(df.clone(), payload_selector);

            hash_keys.sketch_cardinality(&mut local.sketch);
            local.key_bounds.extend(&hash_keys);
            let frame = FrameWithKeys {
                frame: payload,
                keys: hash_keys,
                mask: None,
            };
            local.stats.add_frame(&frame);
            let frame = SpillFrameWithKeys::new(frame, spill_ctx).await;
            local.frames.push((morsel.seq(), frame));
        }
        Ok(())
    }

    /// Whether no row was built, sampled morsels included.
    pub fn is_empty(&self) -> bool {
        self.local_builders
            .iter()
            .all(|b| b.frames.iter().all(|(_, f)| f.num_rows() == 0))
    }

    /// Hand every build key to the runtime filters. Filters set from a sample
    /// keep their value, whichever side is built; filters of a side that was
    /// not built get a predicate that skips nothing.
    pub fn publish_runtime_filters(&mut self, params: &mut EquiJoinParams) {
        if !params.publishes_runtime_filters() {
            params.runtime_filters.publish_nothing();
            return;
        }
        let locals = self
            .local_builders
            .iter_mut()
            .map(|l| std::mem::take(&mut l.key_filters));
        params.runtime_filters.publish_merged(locals);
    }

    /// Takes the memory grant and builds the hash table and payload of every partition, loading
    /// the stored frames one batch at a time. Unordered joins whose tables do not fit in the grant
    /// store the partitions instead, and build the tables of the smallest that fit right away.
    pub fn finalize(
        &mut self,
        params: &EquiJoinParams,
        table: &dyn IdxTable,
        tuning: &JoinTuning,
        state: &StreamingExecutionState,
    ) -> PolarsResult<ProbeState> {
        let left_is_build = params.left_is_build.unwrap();
        let track_unmatchable = params.emit_unmatched_build();
        let payload_schema = params.payload_schema(left_is_build);
        let unordered = !params.preserve_order_probe;

        let mut sketch = CardinalitySketch::new();
        let mut frames = Vec::new();
        let mut stats = BuildStats::default();
        let mut key_bounds = KeyBounds::default();
        for local in &mut self.local_builders {
            sketch.combine(&local.sketch);
            frames.append(&mut local.frames);
            stats.add(&local.stats);
            key_bounds.merge(&local.key_bounds);
        }
        stats.estimated_keys = sketch.estimate() as u64;
        stats.slot_bytes = table.slot_bytes();

        // Rows without a hash (null keys) never match. Ordered joins keep them in the tables to
        // emit them as unmatched rows in order; unordered joins keep them as frames of their own.
        let null_rows_in_tables = !unordered && track_unmatchable;
        let null_frames = unordered && track_unmatchable && !params.args.nulls_equal;
        let nulls = if null_frames {
            NullRows::Separate
        } else if null_rows_in_tables {
            NullRows::FirstPartition
        } else {
            NullRows::Skip
        };

        let table_rows = stats.table_rows(null_rows_in_tables);
        let dense_range = key_bounds.range().filter(|(_, width)| {
            let max_bytes = stats
                .all_key_tables_bytes(state.num_pipelines)
                .max(MIN_DENSE_TABLE_BYTES);
            table_rows <= DenseIdxTable::MAX_ROWS as u64
                && DenseIdxTable::slots_bytes(*width) <= max_bytes
        });
        let tracks_positions = params.preserve_order_build && track_unmatchable;
        let position_bytes = u64::from(tracks_positions) * table_rows * size_of::<u64>() as u64;
        let row_bytes = stats.table_row_bytes(table_rows) + position_bytes;
        let spill_ctx =
            state.spill_context("equi-join-partition".into(), MostRecentSpillContext::new);
        let new_plan = |tables_bytes: &dyn Fn(usize) -> u64| {
            let spill_ctx = spill_ctx.clone();
            BuildPlan::new(
                tables_bytes,
                table_rows,
                unordered,
                spill_ctx,
                tuning,
                state,
            )
        };
        // A dense table must fit in the grant as a whole. Otherwise hash tables are used, as they
        // can be stored in partitions.
        let dense = dense_range.and_then(|(min, width)| {
            let dense_bytes = row_bytes + DenseIdxTable::slots_bytes(width);
            let plan = new_plan(&|_| dense_bytes);
            let fits = plan.grant.bytes() >= dense_bytes && !plan.stores_partitions;
            fits.then_some((min, width, plan))
        });
        // The slots of a dense table are allocated here.
        let (dense_table, plan) = match dense {
            Some((min, width, plan)) => {
                let slots_bytes = DenseIdxTable::slots_bytes(width);
                let reservation = memory_manager().reserve_blocking(slots_bytes);
                let dense_table = DenseIdxTable::new(min, width);
                drop(reservation);
                (Some(dense_table), plan)
            },
            None => {
                let plan = new_plan(&|num_tables| {
                    stats.all_tables_bytes(null_rows_in_tables, num_tables) + position_bytes
                });
                (None, plan)
            },
        };
        let (num_partitions, table_bytes) = (plan.num_partitions, plan.table_bytes);
        let partitioner = HashPartitioner::new(num_partitions, 0);
        let table_keys = stats.keys_per_table(num_partitions);
        let (unallocated_bytes, slots_bytes) = if dense_table.is_some() {
            (row_bytes, 0)
        } else {
            (
                table_bytes,
                num_partitions as u64 * stats.slots_bytes(table_keys),
            )
        };

        let num_frames = frames.len();
        let mut first_rows = Vec::new();
        if params.preserve_order_build {
            // Morsels can share a sequence number, so ties keep the order of pipelines and arrival.
            frames.sort_by_key(|(seq, _)| *seq);
            if track_unmatchable {
                let mut next_row = 0;
                for (_, frame) in &frames {
                    first_rows.push(next_row);
                    next_row += frame.num_rows() as u64;
                }
            }
        }
        let frames = frames.into_iter().map(|(_, f)| (0, f)).collect();
        let batch_bytes = tuning.batch_bytes();
        let batches = if params.preserve_order_build {
            make_ordered_batches(frames, batch_bytes)
        } else {
            make_batches(frames, batch_bytes)
        };
        let num_batches = batches.len();

        // The rows take the place of the frames they are copied from.
        let net_bytes = unallocated_bytes.saturating_sub(stats.row_bytes(table_rows));
        let (mut targets, reservation) =
            plan.targets(null_frames, net_bytes, slots_bytes, |index| {
                let table = match &dense_table {
                    // SAFETY: each key is inserted in and probed from the table of its partition.
                    Some(dense) => Box::new(unsafe { dense.new_partition() }),
                    None => table.new_empty(),
                };
                PartitionBuilder::new(index, table, payload_schema.clone(), table_keys as usize)
            });

        let add_batch: &BuildPartition<'_, BuildTarget<PartitionBuilder>> = &|target, batch, _| {
            match target {
                BuildTarget::Stored(stored) => stored.write_batch(batch),
                BuildTarget::Table(p) if params.preserve_order_build => {
                    for frame in batch {
                        let rows = frame.partition_rows(p.index);
                        let first_row = first_rows.get(frame.index).copied();
                        p.add_rows(&frame.frame, rows, track_unmatchable, first_row);
                    }
                },
                BuildTarget::Table(p) => {
                    // Partitions start at different frames, so that tasks don't read the same
                    // frame at the same time.
                    let start = p.index * batch.len() / num_partitions;
                    for i in 0..batch.len() {
                        let frame = &batch[(start + i) % batch.len()];
                        let rows = frame.partition_rows(p.index);
                        p.add_rows(&frame.frame, rows, track_unmatchable, None);
                    }
                },
            }
            async { Ok(()) }.boxed()
        };
        build_from_batches(batches, &partitioner, &mut targets, nulls, add_batch, state)?;
        drop(reservation);

        let null_build_rows = null_frames.then(|| match targets.pop() {
            Some(BuildTarget::Stored(stored)) => stored,
            _ => unreachable!(),
        });
        let mut partitions: Vec<JoinPartition<ProbeTable>> = targets
            .into_iter()
            .map(|target| match target {
                BuildTarget::Table(builder) => {
                    let stored = StoredPartition::new(builder.index, 2, plan.spill_ctx.clone());
                    let table = builder.finish();
                    let share = table.payload.height() as f64 / table_rows.max(1) as f64;
                    JoinPartition {
                        stored,
                        table: Some(table),
                        table_bytes: (table_bytes as f64 * share) as u64,
                        keys: 0,
                        slots_bytes: 0,
                    }
                },
                BuildTarget::Stored(stored) => {
                    let rows = stored.num_rows(0);
                    let keys = stats.partition_keys(num_partitions, rows);
                    JoinPartition {
                        table_bytes: stats.table_bytes(keys, rows, stored.input_size(0)),
                        stored,
                        table: None,
                        keys,
                        slots_bytes: stats.slots_bytes(keys),
                    }
                },
            })
            .collect();

        let flush_table = EquiFlushTable {
            table: table.new_empty(),
        };
        let (num_in_memory, writers) =
            plan.build_in_memory(&mut partitions, &flush_table, params, tuning, state)?;
        if config::verbose() {
            eprintln!(
                "[equi-join]: building {num_partitions} partitions ({num_in_memory} in memory) from {} rows ({} bytes, {} estimated keys) in {num_frames} frames, {num_batches} batches, {table_bytes} estimated table bytes, memory grant of {} bytes ({} wanted), dense: {}",
                stats.rows,
                stats.bytes,
                stats.estimated_keys,
                plan.grant.bytes(),
                plan.wanted_grant_bytes,
                dense_table.is_some(),
            );
        }
        Ok(ProbeState {
            partitions: ProbePartitions {
                partitions,
                partitioner,
                unordered_morsel_seq: AtomicU64::new(0),
            },
            writers,
            null_build_rows,
            flush_table: Some(flush_table),
            grant: Some(plan.grant),
            max_seq_sent: MorselSeq::default(),
            sampled_probe_morsels: core::mem::take(&mut self.sampled_probe_morsels),
        })
    }
}
