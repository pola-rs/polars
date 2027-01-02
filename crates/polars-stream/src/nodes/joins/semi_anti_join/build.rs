use futures::FutureExt;
use polars_arrow::array::builder::ShareStrategy;
use polars_arrow::bitmap::MutableBitmap;
use polars_core::config;
use polars_core::frame::builder::DataFrameBuilder;
use polars_core::prelude::*;
use polars_expr::groups::Grouper;
use polars_ooc::MostRecentSpillContext;
use polars_utils::IdxSize;
use polars_utils::cardinality_sketch::CardinalitySketch;
use polars_utils::hashing::HashPartitioner;

use super::dense::DenseJoin;
use super::flush::SemiAntiFlushTable;
use super::probe::{ProbeState, SemiAntiTable};
use super::{SemiAntiJoinParams, hash_keys};
use crate::hash_shuffle::batches::{BuildPartition, build_from_batches, make_batches};
use crate::hash_shuffle::frame_with_keys::{FrameWithKeys, SpillFrameWithKeys};
use crate::hash_shuffle::split::{NullRows, rows_or_all};
use crate::hash_shuffle::store::StoredPartition;
use crate::nodes::compute_node_prelude::*;
use crate::nodes::joins::flush::{BuildPlan, BuildTarget, JoinPartition};
use crate::nodes::joins::key_bits::KeyBounds;
use crate::nodes::joins::runtime_filter::KeyFilterBuilder;
use crate::nodes::joins::tuning::{BuildStats, JoinTuning};
use crate::nodes::joins::utils::reserved_keys;
use crate::nodes::joins::{BufferedStream, select_key_columns};

#[derive(Default)]
pub struct LocalBuilder {
    // The morsels seen by this builder, with their hashed keys. The frames hold the output rows
    // when the left side is built, and no columns otherwise.
    frames: Vec<SpillFrameWithKeys>,

    // A cardinality sketch of the keys seen by this builder.
    sketch: CardinalitySketch,

    // The rows and bytes seen by this builder.
    stats: BuildStats,

    // The range of the keys seen by this builder.
    key_bounds: KeyBounds,

    // The key of each runtime filter seen by this builder.
    key_filters: Vec<KeyFilterBuilder>,
}

/// The groups of one partition while they are built, and for a built left side its rows and the
/// group of each row.
pub struct GroupTableBuilder {
    index: usize,
    grouper: Box<dyn Grouper>,
    rows: Option<DataFrameBuilder>,
    group_idxs: Vec<IdxSize>,
    all_rows: Vec<IdxSize>,
}

impl GroupTableBuilder {
    /// Reserves room for the `reserved_keys` of `estimated_keys`. The rows are kept if `schema` is
    /// given.
    pub fn new(
        index: usize,
        grouper: &dyn Grouper,
        schema: Option<Arc<Schema>>,
        estimated_keys: usize,
    ) -> Self {
        let mut grouper = grouper.new_empty();
        grouper.reserve(reserved_keys(estimated_keys));
        Self {
            index,
            grouper,
            rows: schema.map(DataFrameBuilder::new),
            group_idxs: Vec::new(),
            all_rows: Vec::new(),
        }
    }

    /// Inserts the rows `rows` of `frame`, or all its rows.
    pub fn add_rows(&mut self, frame: &FrameWithKeys, rows: Option<&[IdxSize]>) {
        let keys = &frame.keys;
        let rows = rows_or_all(rows, &mut self.all_rows, keys.len());
        if rows.is_empty() {
            return;
        }
        unsafe {
            if let Some(builder) = &mut self.rows {
                self.grouper
                    .insert_keys_subset(keys, rows, Some(&mut self.group_idxs));
                builder.gather_extend(&frame.frame, rows, ShareStrategy::Never);
            } else {
                self.grouper.insert_keys_subset(keys, rows, None);
            }
        }
    }

    pub fn finish(self) -> SemiAntiTable {
        let marks = if self.rows.is_some() {
            MutableBitmap::from_len_zeroed(self.grouper.num_groups() as usize)
        } else {
            MutableBitmap::new()
        };
        SemiAntiTable {
            grouper: self.grouper,
            rows: self.rows.map_or_else(DataFrame::empty, |b| b.freeze()),
            group_idxs: self.group_idxs,
            marks,
        }
    }
}

/// What the build side became.
#[allow(clippy::large_enum_variant)]
pub enum BuiltJoin {
    Tables(ProbeState),
    Dense(DenseJoin),
}

pub struct BuildState {
    pub local_builders: Vec<LocalBuilder>,
    sampled_probe_morsels: BufferedStream,
}

impl BuildState {
    pub fn new(
        num_pipelines: usize,
        params: &SemiAntiJoinParams,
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
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
        spill_ctx: &MostRecentSpillContext,
    ) -> PolarsResult<()> {
        let key_selectors = if params.left_is_build() {
            &params.left_key_selectors
        } else {
            &params.right_key_selectors
        };

        let publishes_runtime_filters = params.publishes_runtime_filters();
        while let Ok(morsel) = recv.recv().await {
            let df = morsel.df().await;
            let keys = select_key_columns(&df, key_selectors, &state.in_memory_exec_state).await?;
            if publishes_runtime_filters {
                params
                    .runtime_filters
                    .extend(&keys, &mut local.key_filters)?;
            }
            let hash_keys = hash_keys(&keys, params, params.nulls_equal)?;
            let payload = if params.left_is_build() {
                df.select(params.output_schema.iter_names())?
            } else {
                DataFrame::empty_with_height(df.height())
            };

            hash_keys.sketch_cardinality(&mut local.sketch);
            local.key_bounds.extend(&hash_keys);
            let frame = FrameWithKeys {
                frame: payload,
                keys: hash_keys,
                mask: None,
            };
            local.stats.add_frame(&frame);
            local
                .frames
                .push(SpillFrameWithKeys::new(frame, spill_ctx).await);
        }
        Ok(())
    }

    /// Whether no key was built, sampled morsels included.
    pub fn is_empty(&self) -> bool {
        self.local_builders
            .iter()
            .all(|b| b.frames.iter().all(|f| f.num_rows() == 0))
    }

    /// Hand every build key to the runtime filters; filters of a side that was
    /// not built get a predicate that skips nothing.
    pub fn publish_runtime_filters(&mut self, params: &SemiAntiJoinParams) {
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

    /// Takes the memory grant and builds the groups of every partition, and for a built left side
    /// its rows, loading the stored frames one batch at a time. Unordered joins that output rows
    /// and whose tables do not fit in the grant store the partitions instead, and build the tables
    /// of the smallest that fit right away. A bitmap takes the place of the tables if the keys lie
    /// in a small range.
    pub fn finalize(
        &mut self,
        params: &SemiAntiJoinParams,
        grouper: &dyn Grouper,
        tuning: &JoinTuning,
        state: &StreamingExecutionState,
    ) -> PolarsResult<BuiltJoin> {
        let left_is_build = params.left_is_build();
        let can_store = params.can_store_partitions();

        let mut sketch = CardinalitySketch::new();
        let mut frames = Vec::new();
        let mut stats = BuildStats::default();
        let mut key_bounds = KeyBounds::default();
        for local in &mut self.local_builders {
            sketch.combine(&local.sketch);
            key_bounds.merge(&local.key_bounds);
            frames.append(&mut local.frames);
            stats.add(&local.stats);
        }
        stats.estimated_keys = sketch.estimate() as u64;
        stats.slot_bytes = grouper.slot_bytes();

        let key_table_bytes = stats.key_table_bytes(stats.estimated_keys);
        if let Some(mut dense) = DenseJoin::try_new(
            &mut frames,
            &key_bounds,
            key_table_bytes,
            params,
            tuning,
            state,
        )? {
            dense.sampled_probe_morsels = core::mem::take(&mut self.sampled_probe_morsels);
            return Ok(BuiltJoin::Dense(dense));
        }

        // Left rows without a hash (null keys when nulls aren't equal) never match, so an anti
        // join keeps them as frames of their own to output.
        let null_frames = params.emits_unmatched_build() && !params.nulls_equal;
        let nulls = if null_frames {
            NullRows::Separate
        } else {
            NullRows::Skip
        };

        // A table of a built left side keeps its rows, one of a built right side only its keys.
        let table_rows = stats.table_rows(false);
        let tables_bytes = |num_tables| {
            if left_is_build {
                stats.all_tables_bytes(false, num_tables)
            } else {
                stats.all_key_tables_bytes(num_tables)
            }
        };
        let spill_ctx = state.spill_context(
            "semi-anti-join-partition".into(),
            MostRecentSpillContext::new,
        );
        let plan = BuildPlan::new(
            tables_bytes,
            table_rows,
            can_store,
            spill_ctx,
            tuning,
            state,
        );
        let (num_partitions, table_bytes) = (plan.num_partitions, plan.table_bytes);
        let partitioner = HashPartitioner::new(num_partitions, 0);
        let table_keys = stats.keys_per_table(num_partitions);

        let num_frames = frames.len();
        let frames = frames.into_iter().map(|f| (0, f)).collect();
        let batches = make_batches(frames, tuning.batch_bytes());
        let num_batches = batches.len();

        let schema = left_is_build.then(|| params.output_schema.clone());
        // The rows take the place of the frames they are copied from.
        let net_bytes = table_bytes.saturating_sub(stats.row_bytes(table_rows));
        let slots_bytes = num_partitions as u64 * stats.slots_bytes(table_keys);
        let (mut targets, reservation) =
            plan.targets(null_frames, net_bytes, slots_bytes, |index| {
                GroupTableBuilder::new(index, grouper, schema.clone(), table_keys as usize)
            });

        let add_batch: &BuildPartition<'_, BuildTarget<GroupTableBuilder>> = &|target, batch, _| {
            match target {
                BuildTarget::Stored(stored) => stored.write_batch(batch),
                BuildTarget::Table(p) => {
                    for frame in batch {
                        p.add_rows(&frame.frame, frame.partition_rows(p.index));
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
        let mut partitions: Vec<JoinPartition<SemiAntiTable>> = targets
            .into_iter()
            .map(|target| match target {
                BuildTarget::Table(builder) => {
                    let stored = StoredPartition::new(builder.index, 2, plan.spill_ctx.clone());
                    let table = builder.finish();
                    // Only read for a built left side, whose table keeps its rows.
                    let share = table.rows.height() as f64 / table_rows.max(1) as f64;
                    JoinPartition {
                        stored,
                        table: Some(table),
                        table_bytes: (table_bytes as f64 * share) as u64,
                        keys: 0,
                        slots_bytes: 0,
                    }
                },
                BuildTarget::Stored(stored) => {
                    let (rows, bytes) = (stored.num_rows(0), stored.input_size(0));
                    let keys = stats.partition_keys(num_partitions, rows);
                    let table_bytes = if left_is_build {
                        stats.table_bytes(keys, rows, bytes)
                    } else {
                        stats.key_table_bytes(keys)
                    };
                    JoinPartition {
                        stored,
                        table: None,
                        table_bytes,
                        keys,
                        slots_bytes: stats.slots_bytes(keys),
                    }
                },
            })
            .collect();

        let flush_table = SemiAntiFlushTable {
            grouper: grouper.new_empty(),
        };
        let (num_in_memory, writers) =
            plan.build_in_memory(&mut partitions, &flush_table, params, tuning, state)?;
        if config::verbose() {
            eprintln!(
                "[semi-anti-join]: building {num_partitions} partitions ({num_in_memory} in memory) from {} rows ({} bytes, {} estimated keys) in {num_frames} frames, {num_batches} batches, {table_bytes} estimated table bytes, memory grant of {} bytes ({} wanted)",
                stats.rows,
                stats.bytes,
                stats.estimated_keys,
                plan.grant.bytes(),
                plan.wanted_grant_bytes,
            );
        }
        let marks_per_pipeline = if left_is_build {
            (0..state.num_pipelines)
                .map(|_| {
                    partitions
                        .iter()
                        .map(|p| match &p.table {
                            Some(t) => {
                                MutableBitmap::from_len_zeroed(t.grouper.num_groups() as usize)
                            },
                            None => MutableBitmap::new(),
                        })
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        // Ordered joins and `is_in` probe the groupers of all partitions at once, and so do
        // unordered joins with several partitions, all in memory. Their tables keep an empty
        // grouper.
        let groupers = if !can_store {
            partitions
                .drain(..)
                .map(|p| p.table.unwrap().grouper)
                .collect()
        } else if writers.is_empty() && partitions.len() > 1 {
            partitions
                .iter_mut()
                .map(|p| {
                    let table = p.table.as_mut().unwrap();
                    let empty = table.grouper.new_empty();
                    core::mem::replace(&mut table.grouper, empty)
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(BuiltJoin::Tables(ProbeState {
            partitions,
            groupers,
            partitioner,
            marks_per_pipeline,
            writers,
            null_build_rows,
            flush_table: Some(flush_table),
            grant: Some(plan.grant),
            max_seq_sent: MorselSeq::default(),
            sampled_probe_morsels: core::mem::take(&mut self.sampled_probe_morsels),
        }))
    }
}
