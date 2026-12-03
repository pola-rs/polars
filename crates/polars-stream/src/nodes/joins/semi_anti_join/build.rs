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

use super::probe::{BuildPayload, ProbeState};
use super::{SemiAntiJoinParams, hash_keys};
use crate::hash_shuffle::batches::{BuildPartition, build_from_batches, make_batches};
use crate::hash_shuffle::frame_with_keys::{FrameWithKeys, SpillFrameWithKeys};
use crate::hash_shuffle::split::{NullRows, rows_or_all};
use crate::nodes::compute_node_prelude::*;
use crate::nodes::joins::runtime_filter::KeyFilterBuilder;
use crate::nodes::joins::tuning::BuildStats;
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

    // The key of each runtime filter seen by this builder.
    key_filters: Vec<KeyFilterBuilder>,
}

/// The groups of one partition while they are built, and for a built left side its rows and the
/// group of each row.
struct GroupTableBuilder {
    index: usize,
    grouper: Box<dyn Grouper>,
    rows: Option<DataFrameBuilder>,
    group_idxs: Vec<IdxSize>,
    all_rows: Vec<IdxSize>,
}

impl GroupTableBuilder {
    /// Reserves room for a quarter more keys than `estimated_keys`. The rows are kept if `schema`
    /// is given.
    fn new(
        index: usize,
        grouper: &dyn Grouper,
        schema: Option<SchemaRef>,
        estimated_keys: usize,
    ) -> Self {
        let mut grouper = grouper.new_empty();
        grouper.reserve(estimated_keys * 5 / 4);
        Self {
            index,
            grouper,
            rows: schema.map(DataFrameBuilder::new),
            group_idxs: Vec::new(),
            all_rows: Vec::new(),
        }
    }

    /// Inserts the rows `rows` of `frame`, or all its rows.
    fn add_rows(&mut self, frame: &FrameWithKeys, rows: Option<&[IdxSize]>) {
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

    fn finish(self) -> (Box<dyn Grouper>, BuildPayload) {
        let payload = BuildPayload {
            rows: self.rows.map_or_else(DataFrame::empty, |b| b.freeze()),
            group_idxs: self.group_idxs,
        };
        (self.grouper, payload)
    }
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
            let hash_keys = hash_keys(
                &keys,
                params,
                params.null_is_valid_when_built(params.left_is_build()),
            )?;
            let payload = if params.left_is_build() {
                df.select(params.output_schema.iter_names())?
            } else {
                DataFrame::empty_with_height(df.height())
            };

            hash_keys.sketch_cardinality(&mut local.sketch);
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

    /// Builds the groups of every partition, and for a built left side its rows, loading the
    /// stored frames one batch of about `batch_bytes` at a time.
    pub fn finalize(
        &mut self,
        params: &SemiAntiJoinParams,
        grouper: &dyn Grouper,
        batch_bytes: usize,
        state: &StreamingExecutionState,
    ) -> PolarsResult<ProbeState> {
        let left_is_build = params.left_is_build();

        let mut sketch = CardinalitySketch::new();
        let mut frames = Vec::new();
        let mut stats = BuildStats::default();
        for local in &mut self.local_builders {
            sketch.combine(&local.sketch);
            frames.append(&mut local.frames);
            stats.add(&local.stats);
        }
        stats.estimated_keys = sketch.estimate() as u64;

        let num_partitions = state.num_pipelines;
        let partitioner = HashPartitioner::new(num_partitions, 0);
        let partition_keys = sketch.estimate() / num_partitions;
        let schema = left_is_build.then(|| params.output_schema.clone());
        let mut partitions: Vec<GroupTableBuilder> = (0..num_partitions)
            .map(|index| GroupTableBuilder::new(index, grouper, schema.clone(), partition_keys))
            .collect();

        let num_frames = frames.len();
        let batches = make_batches(frames.into_iter().map(|f| (0, f)).collect(), batch_bytes);
        if config::verbose() {
            eprintln!(
                "[semi-anti-join]: building {num_partitions} partitions from {} rows ({} bytes, {} estimated keys) in {num_frames} frames, {} batches",
                stats.rows,
                stats.bytes,
                stats.estimated_keys,
                batches.len()
            );
        }

        let add_batch: &BuildPartition<'_, GroupTableBuilder> = &|p, batch, _| {
            // Partitions start at different frames, so that tasks don't read the same frame at
            // the same time.
            let start = p.index * batch.len() / num_partitions;
            for i in 0..batch.len() {
                let frame = &batch[(start + i) % batch.len()];
                p.add_rows(&frame.frame, frame.partition_rows(p.index));
            }
            async { Ok(()) }.boxed()
        };
        build_from_batches(
            batches,
            &partitioner,
            &mut partitions,
            NullRows::Skip,
            add_batch,
            state,
        )?;

        let (grouper_per_partition, payload_per_partition): (Vec<_>, Vec<_>) =
            partitions.into_iter().map(|p| p.finish()).unzip();
        let marks_per_pipeline = if left_is_build {
            (0..self.local_builders.len())
                .map(|_| {
                    grouper_per_partition
                        .iter()
                        .map(|g| MutableBitmap::from_len_zeroed(g.num_groups() as usize))
                        .collect()
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(ProbeState {
            grouper_per_partition,
            payload_per_partition,
            marks_per_pipeline,
            sampled_probe_morsels: core::mem::take(&mut self.sampled_probe_morsels),
        })
    }
}
