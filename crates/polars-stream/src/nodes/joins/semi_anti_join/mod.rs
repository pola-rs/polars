mod build;
mod dense;
mod flush;
mod probe;

use std::sync::Arc;

use polars_async::executor;
use polars_core::config;
use polars_core::prelude::*;
use polars_core::runtime::ASYNC;
use polars_core::schema::Schema;
use polars_defs::join::{JoinArgs, JoinBuildSide, JoinType, MaintainOrderJoin};
use polars_expr::groups::{Grouper, new_hash_grouper};
use polars_expr::hash_keys::{HashKeys, KeyEncoder};
use polars_ooc::MostRecentSpillContext;
use polars_plan::plans::options::RuntimeFilter;
use polars_utils::IdxSize;
use polars_utils::itertools::Itertools;
use polars_utils::relaxed_cell::RelaxedCell;

use self::build::{BuildState, BuiltJoin};
use self::dense::{DenseJoin, DenseOutput};
use self::flush::SemiAntiFlushTable;
use self::probe::ProbeState;
use super::flush::FlushState;
use super::runtime_filter::RuntimeFilters;
use super::tuning::JoinTuning;
use super::utils::{JoinSampleStats, LEFT_BUILD_MARGIN, UNIQUE_BUILD_MARGIN};
use super::{
    BufferedStream, LOPSIDED_ESTIMATE_FACTOR, LOPSIDED_SAMPLE_FACTOR, build_side_left, sample_sink,
    select_key_columns,
};
use crate::expression::StreamExpr;
use crate::metrics::NodeMetricsRegistry;
use crate::nodes::compute_node_prelude::*;

fn hash_keys(
    keys: &DataFrame,
    params: &SemiAntiJoinParams,
    null_is_valid: bool,
) -> PolarsResult<HashKeys> {
    params
        .key_encoder
        .try_hash_keys(keys, params.random_state.clone(), null_is_valid)
}

async fn select_keys(
    df: &DataFrame,
    key_selectors: &[StreamExpr],
    params: &SemiAntiJoinParams,
    null_is_valid: bool,
    state: &ExecutionState,
) -> PolarsResult<HashKeys> {
    let keys = select_key_columns(df, key_selectors, state).await?;
    hash_keys(&keys, params, null_is_valid)
}

struct SemiAntiJoinParams {
    key_encoder: KeyEncoder,
    left_is_build: Option<bool>,
    left_key_selectors: Vec<StreamExpr>,
    right_key_selectors: Vec<StreamExpr>,
    output_schema: Arc<Schema>,
    nulls_equal: bool,
    is_anti: bool,
    return_bool: bool,
    preserve_order: bool,
    build_side: Option<JoinBuildSide>,
    // Key filters for the scans below the planned probe side, set once from
    // the build of the planned build side.
    runtime_filters: RuntimeFilters,
    random_state: PlRandomState,
    sample_limit: usize,
    /// See `JoinOptionsIR::estimated_rows`.
    estimated_rows: Option<[u64; 2]>,
}

impl SemiAntiJoinParams {
    fn left_is_build(&self) -> bool {
        self.left_is_build.unwrap()
    }

    /// The side the plan asked to build from, if any.
    fn planned_build_left(&self) -> Option<bool> {
        build_side_left(self.build_side.as_ref())
    }

    /// Whether the build keys go to the runtime filters: the filters exist,
    /// were not set from a sample, and describe the side being built.
    fn publishes_runtime_filters(&self) -> bool {
        !self.runtime_filters.is_empty()
            && !self.runtime_filters.is_set()
            && self.left_is_build == self.planned_build_left()
    }

    /// Whether the built rows that no probe row matches are the output.
    fn emits_unmatched_build(&self) -> bool {
        self.is_anti && self.left_is_build()
    }

    /// Whether the rows with a null key are kept when the given side is built:
    /// when nulls are valid keys, and for the left side of an anti join, whose
    /// rows without a match are all output.
    fn null_is_valid_when_built(&self, left: bool) -> bool {
        self.nulls_equal || (self.is_anti && left)
    }

    /// Whether partitions can be stored and flushed: for an unordered join
    /// that outputs rows.
    fn can_store_partitions(&self) -> bool {
        !self.return_bool && !self.preserve_order
    }

    /// Whether the join outputs nothing when no build rows came in.
    fn empty_build_gives_empty_output(&self) -> bool {
        !self.return_bool && (!self.is_anti || self.left_is_build())
    }
}

pub struct SemiAntiJoinNode {
    state: SemiAntiJoinState,
    params: SemiAntiJoinParams,
    grouper: Box<dyn Grouper>,
    spill_ctx: MostRecentSpillContext,
    tuning: JoinTuning,
}

impl SemiAntiJoinNode {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        key_encoder: KeyEncoder,
        output_schema: Arc<Schema>,
        left_key_selectors: Vec<StreamExpr>,
        right_key_selectors: Vec<StreamExpr>,
        runtime_filters: Vec<RuntimeFilter>,
        estimated_rows: Option<[u64; 2]>,
        args: JoinArgs,
        return_bool: bool,
        num_pipelines: usize,
        metrics: &NodeMetricsRegistry,
    ) -> PolarsResult<Self> {
        let sample_limit: usize = polars_config::config()
            .join_sample_limit()
            .try_into()
            .unwrap();
        let is_anti = args.how == JoinType::Anti;

        // Only an unordered join that outputs rows can be built from the left side.
        let left_is_build = if return_bool || args.maintain_order != MaintainOrderJoin::None {
            Some(false)
        } else {
            match args.build_side {
                Some(JoinBuildSide::ForceLeft) => Some(true),
                Some(JoinBuildSide::ForceRight) => Some(false),
                Some(JoinBuildSide::PreferLeft | JoinBuildSide::PreferRight) | None => {
                    if sample_limit == 0 {
                        Some(args.build_side == Some(JoinBuildSide::PreferLeft))
                    } else {
                        None
                    }
                },
            }
        };

        // A filter is only published for the side the plan named. The keys of
        // both sides have the same dtypes.
        debug_assert!(runtime_filters.is_empty() || args.build_side.is_some());
        let grouper = new_hash_grouper(&key_encoder);
        let runtime_filters = RuntimeFilters::new(runtime_filters, key_encoder.schema());
        let params = SemiAntiJoinParams {
            key_encoder,
            left_is_build,
            left_key_selectors,
            right_key_selectors,
            output_schema,
            random_state: PlRandomState::default(),
            nulls_equal: args.nulls_equal,
            return_bool,
            is_anti,
            preserve_order: args.maintain_order != MaintainOrderJoin::None,
            build_side: args.build_side,
            runtime_filters,
            sample_limit,
            estimated_rows,
        };
        let state = if left_is_build.is_some() {
            SemiAntiJoinState::Build(BuildState::new(
                num_pipelines,
                &params,
                BufferedStream::default(),
            ))
        } else {
            // A forced side never samples, so this names a preferred one.
            let only_side = if params.runtime_filters.is_empty() {
                None
            } else {
                params.planned_build_left()
            };
            let spill_ctx =
                metrics.spill_context("semi-anti-join-sample".into(), MostRecentSpillContext::new);
            SemiAntiJoinState::Sample(SampleState::new(only_side, spill_ctx))
        };

        Ok(Self {
            state,
            params,
            grouper,
            spill_ctx: metrics.spill_context("semi-anti-join".into(), MostRecentSpillContext::new),
            tuning: JoinTuning::from_env(),
        })
    }
}

#[allow(clippy::large_enum_variant)]
enum SemiAntiJoinState {
    Sample(SampleState),
    Build(BuildState),
    Probe(ProbeState),
    DenseProbe(DenseJoin),
    DenseOutput(DenseOutput),
    Flush(FlushState<SemiAntiFlushTable>),
    Done,
}

struct SampleState {
    left: Vec<Morsel>,
    left_len: usize,
    right: Vec<Morsel>,
    right_len: usize,
    /// The number of rows each side may sample.
    limits: [Arc<RelaxedCell<usize>>; 2],
    /// The only side being read: the preferred build side of a join with runtime
    /// filters, until it ends or reaches the sample limit. A side that ends is
    /// complete, so its keys are published before the other side is read.
    only_side: Option<bool>,
    /// Keeps the sampled morsels spillable.
    spill_ctx: MostRecentSpillContext,
}

impl SampleState {
    fn new(only_side: Option<bool>, spill_ctx: MostRecentSpillContext) -> Self {
        Self {
            left: Vec::new(),
            left_len: 0,
            right: Vec::new(),
            right_len: 0,
            limits: Default::default(),
            only_side,
            spill_ctx,
        }
    }

    fn len(&self, left: bool) -> usize {
        if left { self.left_len } else { self.right_len }
    }

    /// Whether a side is being read.
    fn is_open(&self, left: bool) -> bool {
        self.only_side.is_none_or(|only| only == left)
    }

    fn try_transition_to_build(
        &mut self,
        recv: &[PortState],
        params: &mut SemiAntiJoinParams,
        state: &StreamingExecutionState,
        spill_ctx: &MostRecentSpillContext,
    ) -> PolarsResult<Option<BuildState>> {
        if let Some(left) = self.only_side {
            let idx = if left { 0 } else { 1 };
            let len = self.len(left);
            if len >= params.sample_limit {
                if config::verbose() {
                    eprintln!("preferred build side reached the sample limit, sampling both sides");
                }
            } else if recv[idx] == PortState::Done {
                if config::verbose() {
                    eprintln!("preferred build side done with {len} rows, publishing its keys");
                }
                self.publish_runtime_filters(left, params, state)?;
                // Nothing can match an empty side; the other side is never read.
                if len == 0 {
                    return Ok(Some(self.start_build(left, params, state, spill_ctx)?));
                }
            } else {
                return Ok(None);
            }
            self.only_side = None;
        }

        let left_saturated = self.left_len >= params.sample_limit;
        let right_saturated = self.right_len >= params.sample_limit;
        let left_done = recv[0] == PortState::Done || left_saturated;
        let right_done = recv[1] == PortState::Done || right_saturated;
        // With a hint, a left side that reached the sample limit is only built
        // when it is preferred, so sampling stops there. Without one, the right
        // side is sampled to the limit too, for its keys to be compared.
        let prefer_left = params.build_side == Some(JoinBuildSide::PreferLeft);
        let stop_sampling = (left_done && right_done)
            || (left_saturated && params.build_side.is_some() && !prefer_left)
            || (left_done && self.right_len >= LOPSIDED_SAMPLE_FACTOR * self.left_len)
            || (right_done && self.left_len >= LOPSIDED_SAMPLE_FACTOR * self.right_len);
        if !stop_sampling {
            return Ok(None);
        }

        if config::verbose() {
            eprintln!(
                "choosing semi/anti-join build side, sample lengths are: {} vs. {}",
                self.left_len, self.right_len
            );
        }

        // Building the left side also keeps all of its rows. A complete left
        // side is built when the right side is still being read, as that side
        // could be arbitrarily big. When both are complete, the left side is
        // only built when its estimated bytes are no more than the key bytes
        // of the right side. When neither is, the plan's row estimates and the
        // keys of both samples decide.
        let left_complete = recv[0] == PortState::Done;
        let right_complete = recv[1] == PortState::Done;
        let left_is_build = match (left_complete, right_complete) {
            (false, false) if params.build_side.is_none() => {
                self.incomplete_sides_favor_left(params, state)?
            },
            (false, _) => right_saturated && left_saturated && prefer_left,
            (true, false) => true,
            (true, true) => {
                let (left_bytes, right_bytes) =
                    self.build_bytes(self.left_len, self.right_len, params, state)?;
                left_bytes <= right_bytes
            },
        };

        if config::verbose() {
            eprintln!(
                "semi/anti-join build side chosen: {}",
                if left_is_build { "left" } else { "right" }
            );
        }

        Ok(Some(self.start_build(
            left_is_build,
            params,
            state,
            spill_ctx,
        )?))
    }

    /// Whether to build the left side when neither side is complete. A side has at
    /// least the rows sampled from it, which overrides an estimate the sample
    /// already exceeds. When the estimates make one side much smaller in rows,
    /// the left side is built if it is the smaller one and its retained bytes are
    /// no more than those of the right side. Otherwise the left side is only
    /// built when the right side references its unique keys and building it
    /// retains fewer bytes. Without estimates, such a right side is taken as
    /// `UNIQUE_BUILD_MARGIN` times longer than the left side.
    fn incomplete_sides_favor_left(
        &self,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<bool> {
        let estimated_rows = params.estimated_rows.map(|[left_estimate, right_estimate]| {
            let left_rows = usize::try_from(left_estimate)
                .unwrap_or(usize::MAX)
                .max(self.left_len);
            let right_rows = usize::try_from(right_estimate)
                .unwrap_or(usize::MAX)
                .max(self.right_len);
            if config::verbose() {
                eprintln!(
                    "semi/anti-join sides are incomplete, estimated rows are: {left_rows} vs. {right_rows}"
                );
            }
            (left_rows, right_rows)
        });
        if let Some((left_rows, right_rows)) = estimated_rows {
            let lopsided = |small: usize, large: usize| {
                small
                    .checked_mul(LOPSIDED_ESTIMATE_FACTOR)
                    .is_some_and(|rows| rows <= large)
            };
            if lopsided(left_rows, right_rows) {
                let (left_bytes, right_bytes) =
                    self.build_bytes(left_rows, right_rows, params, state)?;
                return Ok(left_bytes <= right_bytes);
            }
            if lopsided(right_rows, left_rows) {
                return Ok(false);
            }
        }

        // A null key that can't match references nothing, so the keys are
        // compared with the validity of a probe.
        let left_keys = self.sample_stats(true, true, params.nulls_equal, params, state)?;
        let right = self.sample_stats(false, true, params.nulls_equal, params, state)?;
        let references = right.references_unique(&left_keys);
        if config::verbose() {
            eprintln!(
                "semi/anti-join sample keys are: left min_hash_key_ratio={:?}, right ref_key_ratio={:?}, right references left: {references}",
                left_keys.min_hash_key_ratio, right.ref_key_ratio
            );
        }
        if !references {
            return Ok(false);
        }

        let built_null_is_valid = params.null_is_valid_when_built(true);
        let left = if built_null_is_valid == params.nulls_equal {
            left_keys
        } else {
            self.sample_stats(true, false, built_null_is_valid, params, state)?
        };
        let (left_rows, right_rows) = estimated_rows.unwrap_or_else(|| {
            let rows = params.sample_limit;
            (rows, (rows as f64 * UNIQUE_BUILD_MARGIN) as usize)
        });
        let left_bytes = left.all_keys_build_bytes(left_rows)
            + left_rows as f64 * (left.row_width + size_of::<IdxSize>() as f64);
        let right_bytes = right.all_keys_build_bytes(right_rows);
        if config::verbose() {
            eprintln!(
                "estimated build bytes are: {left_bytes:.0} (left, {left_rows} rows) vs. {right_bytes:.0} (right, {right_rows} rows)"
            );
        }
        Ok(left_bytes * LEFT_BUILD_MARGIN < right_bytes)
    }

    /// The bytes retained when building `left_rows` rows of the left side
    /// (keys and rows) or `right_rows` rows of the right side (keys), from the
    /// samples of both sides.
    fn build_bytes(
        &self,
        left_rows: usize,
        right_rows: usize,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<(f64, f64)> {
        let left = self.sample_stats(
            true,
            false,
            params.null_is_valid_when_built(true),
            params,
            state,
        )?;
        let right = self.sample_stats(
            false,
            false,
            params.null_is_valid_when_built(false),
            params,
            state,
        )?;
        let left_bytes = left.all_rows_build_bytes(left_rows);
        let right_bytes = right.distinct_keys_build_bytes(right_rows);
        if config::verbose() {
            eprintln!(
                "estimated retained bytes are: {left_bytes:.0} (left, keys and rows) vs. {right_bytes:.0} (right, keys)"
            );
        }
        Ok((left_bytes, right_bytes))
    }

    /// The statistics of one side's sample, with null keys valid or not.
    fn sample_stats(
        &self,
        left: bool,
        with_min_hash: bool,
        null_is_valid: bool,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<JoinSampleStats> {
        let (morsels, key_selectors) = if left {
            (&self.left, &params.left_key_selectors)
        } else {
            (&self.right, &params.right_key_selectors)
        };
        JoinSampleStats::from_sample(
            morsels,
            key_selectors,
            None,
            with_min_hash,
            &params.key_encoder,
            null_is_valid,
            &params.random_state,
            params.sample_limit,
            &state.in_memory_exec_state,
        )
    }

    /// Hand the keys of a completely sampled side to the runtime filters.
    fn publish_runtime_filters(
        &self,
        left: bool,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        let (morsels, key_selectors) = if left {
            (&self.left, &params.left_key_selectors)
        } else {
            (&self.right, &params.right_key_selectors)
        };
        params.runtime_filters.publish_from_sample(
            morsels,
            key_selectors,
            &state.in_memory_exec_state,
        )
    }

    /// Start building from `left_is_build`, feeding it the morsels sampled from
    /// that side; the other side's samples are probed first later.
    fn start_build(
        &mut self,
        left_is_build: bool,
        params: &mut SemiAntiJoinParams,
        state: &StreamingExecutionState,
        spill_ctx: &MostRecentSpillContext,
    ) -> PolarsResult<BuildState> {
        params.left_is_build = Some(left_is_build);
        let mut sampled_build_morsels = BufferedStream::new(
            "semi-anti-join-left-sample".into(),
            core::mem::take(&mut self.left),
            MorselSeq::default(),
            state,
        );
        let mut sampled_probe_morsels = BufferedStream::new(
            "semi-anti-join-right-sample".into(),
            core::mem::take(&mut self.right),
            MorselSeq::default(),
            state,
        );
        if !left_is_build {
            core::mem::swap(&mut sampled_build_morsels, &mut sampled_probe_morsels);
        }

        let mut build_state = BuildState::new(state.num_pipelines, params, sampled_probe_morsels);

        // Simulate the sample build morsels flowing into the build side.
        if !sampled_build_morsels.is_empty() {
            executor::task_scope(state.task_metrics(), |scope| {
                let mut join_handles = Vec::new();
                let receivers = sampled_build_morsels
                    .reinsert(state.num_pipelines, None, scope, &mut join_handles)
                    .unwrap();

                for (local_builder, recv) in build_state.local_builders.iter_mut().zip(receivers) {
                    join_handles.push(scope.spawn_task(
                        TaskPriority::High,
                        BuildState::sink(recv, local_builder, params, state, spill_ctx),
                    ));
                }

                ASYNC.block_in_place_on(async move {
                    for handle in join_handles {
                        handle.await?;
                    }
                    PolarsResult::Ok(())
                })
            })?;
        }

        Ok(build_state)
    }
}

impl ComputeNode for SemiAntiJoinNode {
    fn name(&self) -> &str {
        match (self.params.return_bool, self.params.is_anti) {
            (false, false) => "semi-join",
            (false, true) => "anti-join",
            (true, false) => "is-in",
            (true, true) => "is-not-in",
        }
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 2 && send.len() == 1);

        // If the output doesn't want any more data, transition to being done.
        if send[0] == PortState::Done {
            self.state = SemiAntiJoinState::Done;
        }

        // If we are sampling and both sides are done/filled, transition to building.
        if let SemiAntiJoinState::Sample(sample_state) = &mut self.state {
            if let Some(build_state) = sample_state.try_transition_to_build(
                recv,
                &mut self.params,
                state,
                &self.spill_ctx,
            )? {
                self.state = SemiAntiJoinState::Build(build_state);
            }
        }

        let build_idx = if self.params.left_is_build == Some(true) {
            0
        } else {
            1
        };
        let probe_idx = 1 - build_idx;

        // If we are building and the build input is done, transition to probing,
        // or finish without reading the probe side when nothing can come out.
        if let SemiAntiJoinState::Build(build_state) = &mut self.state {
            if recv[build_idx] == PortState::Done {
                build_state.publish_runtime_filters(&self.params);
                if self.params.empty_build_gives_empty_output() && build_state.is_empty() {
                    self.state = SemiAntiJoinState::Done;
                } else {
                    let built =
                        build_state.finalize(&self.params, &*self.grouper, &self.tuning, state)?;
                    self.state = match built {
                        // Null keys that can't match get no group, so the build side can be
                        // empty now.
                        BuiltJoin::Tables(probe_state)
                            if self.params.empty_build_gives_empty_output()
                                && probe_state.is_empty() =>
                        {
                            SemiAntiJoinState::Done
                        },
                        BuiltJoin::Tables(mut probe_state) => {
                            if self.params.left_is_build() {
                                probe_state.mark_sampled(&self.params, state)?;
                            }
                            SemiAntiJoinState::Probe(probe_state)
                        },
                        BuiltJoin::Dense(mut dense) => {
                            if self.params.left_is_build() {
                                dense.mark_sampled(&self.params, state)?;
                            }
                            SemiAntiJoinState::DenseProbe(dense)
                        },
                    };
                }
            }
        }

        let builds = matches!(
            &self.state,
            SemiAntiJoinState::Sample(_) | SemiAntiJoinState::Build(_)
        );
        let probed = !builds && recv[probe_idx] == PortState::Done;
        if probed || matches!(&self.state, SemiAntiJoinState::Done) {
            self.params.runtime_filters.release();
        }

        // If we are probing and the probe input is done, flush the partitions: emit the matched
        // (or for an anti join unmatched) build rows if we built the left side, and join the
        // stored partitions. Ordered joins and `is_in` are done.
        if let SemiAntiJoinState::Probe(probe_state) = &mut self.state {
            let samples_consumed = probe_state.sampled_probe_morsels.is_empty();
            if samples_consumed && recv[probe_idx] == PortState::Done {
                if self.params.can_store_partitions() {
                    if self.params.left_is_build() {
                        probe_state.merge_marks();
                    }
                    let flush = FlushState::new(probe_state.flush_input(), &self.params, state)?;
                    self.state = SemiAntiJoinState::Flush(flush);
                } else {
                    self.state = SemiAntiJoinState::Done;
                }
            }
        }

        if let SemiAntiJoinState::DenseProbe(dense) = &mut self.state {
            if dense.sampled_probe_morsels.is_empty() && recv[probe_idx] == PortState::Done {
                self.state = if self.params.left_is_build() {
                    SemiAntiJoinState::DenseOutput(dense.take_left_rows())
                } else {
                    SemiAntiJoinState::Done
                };
            }
        }

        if let SemiAntiJoinState::DenseOutput(output) = &self.state {
            if output.is_finished() {
                self.state = SemiAntiJoinState::Done;
            }
        }

        // Finally, check if we are done flushing.
        if let SemiAntiJoinState::Flush(flush) = &self.state {
            if flush.is_finished() {
                self.state = SemiAntiJoinState::Done;
            }
        }

        match &mut self.state {
            SemiAntiJoinState::Sample(sample_state) => {
                send[0] = PortState::Blocked;
                for (idx, left) in [(0, true), (1, false)] {
                    // While both sides are sampled, sampling stops once a side has
                    // `LOPSIDED_SAMPLE_FACTOR` times the rows of the other, done, side.
                    let lopsided =
                        sample_state.only_side.is_none() && recv[1 - idx] == PortState::Done;
                    let limit = if lopsided {
                        let lopsided_limit = sample_state
                            .len(!left)
                            .saturating_mul(LOPSIDED_SAMPLE_FACTOR);
                        self.params.sample_limit.min(lopsided_limit)
                    } else {
                        self.params.sample_limit
                    };
                    sample_state.limits[idx].store(limit);
                    if recv[idx] == PortState::Done {
                        continue;
                    }
                    let open = sample_state.is_open(left);
                    recv[idx] = if open && sample_state.len(left) < limit {
                        PortState::Ready
                    } else {
                        PortState::Blocked
                    };
                }
            },
            SemiAntiJoinState::Build(_) => {
                send[0] = PortState::Blocked;
                if recv[build_idx] != PortState::Done {
                    recv[build_idx] = PortState::Ready;
                }
                if recv[probe_idx] != PortState::Done {
                    recv[probe_idx] = PortState::Blocked;
                }
            },
            SemiAntiJoinState::Probe(ProbeState {
                sampled_probe_morsels,
                ..
            })
            | SemiAntiJoinState::DenseProbe(DenseJoin {
                sampled_probe_morsels,
                ..
            }) => {
                if self.params.left_is_build() {
                    // Nothing is sent until the whole right side was probed.
                    send[0] = PortState::Blocked;
                    if recv[probe_idx] != PortState::Done {
                        recv[probe_idx] = PortState::Ready;
                    }
                } else if recv[probe_idx] != PortState::Done {
                    core::mem::swap(&mut send[0], &mut recv[probe_idx]);
                } else {
                    let samples_consumed = sampled_probe_morsels.is_empty();
                    send[0] = if samples_consumed {
                        PortState::Done
                    } else {
                        PortState::Ready
                    };
                }
                recv[build_idx] = PortState::Done;
            },
            SemiAntiJoinState::Flush(_) | SemiAntiJoinState::DenseOutput(_) => {
                send[0] = PortState::Ready;
                recv[build_idx] = PortState::Done;
                recv[probe_idx] = PortState::Done;
            },
            SemiAntiJoinState::Done => {
                send[0] = PortState::Done;
                recv[0] = PortState::Done;
                recv[1] = PortState::Done;
            },
        }
        Ok(())
    }

    fn memory_usage(&self) -> NodeMemoryUsage {
        match self.state {
            SemiAntiJoinState::Sample(_) => NodeMemoryUsage::WillAccumulate,
            SemiAntiJoinState::Build(_) => NodeMemoryUsage::Accumulating,
            SemiAntiJoinState::Probe(_) | SemiAntiJoinState::DenseProbe(_) => {
                NodeMemoryUsage::HoldingUntilDone
            },
            SemiAntiJoinState::Flush(_) | SemiAntiJoinState::DenseOutput(_) => {
                NodeMemoryUsage::Draining
            },
            SemiAntiJoinState::Done => NodeMemoryUsage::Bounded,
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
        assert!(recv_ports.len() == 2);
        assert!(send_ports.len() == 1);

        let build_idx = if self.params.left_is_build == Some(true) {
            0
        } else {
            1
        };
        let probe_idx = 1 - build_idx;

        match &mut self.state {
            SemiAntiJoinState::Sample(sample_state) => {
                assert!(send_ports[0].is_none());
                if let Some(left_recv) = recv_ports[0].take() {
                    join_handles.push(scope.spawn_task(
                        TaskPriority::High,
                        sample_sink(
                            left_recv.serial(),
                            &mut sample_state.left,
                            &mut sample_state.left_len,
                            sample_state.limits[0].clone(),
                            sample_state.limits[1].clone(),
                            &sample_state.spill_ctx,
                        ),
                    ));
                }
                if let Some(right_recv) = recv_ports[1].take() {
                    join_handles.push(scope.spawn_task(
                        TaskPriority::High,
                        sample_sink(
                            right_recv.serial(),
                            &mut sample_state.right,
                            &mut sample_state.right_len,
                            sample_state.limits[1].clone(),
                            sample_state.limits[0].clone(),
                            &sample_state.spill_ctx,
                        ),
                    ));
                }
            },
            SemiAntiJoinState::Build(build_state) => {
                assert!(send_ports[0].is_none());
                assert!(recv_ports[probe_idx].is_none());
                let receivers = recv_ports[build_idx].take().unwrap().parallel();

                for (local_builder, recv) in build_state.local_builders.iter_mut().zip(receivers) {
                    join_handles.push(scope.spawn_task(
                        TaskPriority::High,
                        BuildState::sink(recv, local_builder, &self.params, state, &self.spill_ctx),
                    ));
                }
            },
            SemiAntiJoinState::Probe(probe_state) => {
                assert!(recv_ports[build_idx].is_none());
                let ProbeState {
                    partitions,
                    groupers,
                    partitioner,
                    marks_per_pipeline,
                    writers,
                    max_seq_sent,
                    sampled_probe_morsels,
                    ..
                } = probe_state;
                let receivers = sampled_probe_morsels
                    .reinsert(
                        state.num_pipelines,
                        recv_ports[probe_idx].take(),
                        scope,
                        join_handles,
                    )
                    .unwrap();

                let (partitions, groupers, partitioner) = (&*partitions, &*groupers, &*partitioner);
                let mut writers = writers.iter_mut();
                if self.params.left_is_build() {
                    assert!(send_ports[0].is_none());
                    for (marks, recv) in marks_per_pipeline.iter_mut().zip(receivers) {
                        join_handles.push(scope.spawn_task(
                            TaskPriority::High,
                            ProbeState::partition_and_mark(
                                recv,
                                partitions,
                                groupers,
                                marks,
                                partitioner,
                                writers.next(),
                                &self.params,
                                state,
                            ),
                        ));
                    }
                } else if self.params.can_store_partitions() {
                    let senders = send_ports[0].take().unwrap().parallel();
                    let probe_tasks = receivers
                        .into_iter()
                        .zip(senders)
                        .map(|(recv, send)| {
                            scope.spawn_task(
                                TaskPriority::High,
                                ProbeState::partition_and_probe(
                                    recv,
                                    send,
                                    partitions,
                                    groupers,
                                    partitioner,
                                    writers.next(),
                                    &self.params,
                                    state,
                                ),
                            )
                        })
                        .collect_vec();
                    join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                        for probe_task in probe_tasks {
                            *max_seq_sent = (*max_seq_sent).max(probe_task.await?);
                        }
                        Ok(())
                    }));
                } else {
                    let senders = send_ports[0].take().unwrap().parallel();
                    for (recv, send) in receivers.into_iter().zip(senders) {
                        join_handles.push(scope.spawn_task(
                            TaskPriority::High,
                            ProbeState::partition_and_probe_in_order(
                                recv,
                                send,
                                groupers,
                                partitioner,
                                &self.params,
                                state,
                            ),
                        ));
                    }
                }
            },
            SemiAntiJoinState::DenseProbe(dense) => {
                assert!(recv_ports[build_idx].is_none());
                dense.spawn(
                    scope,
                    recv_ports[probe_idx].take(),
                    send_ports[0].take(),
                    &self.params,
                    state,
                    join_handles,
                );
            },
            SemiAntiJoinState::DenseOutput(output) => {
                assert!(recv_ports[build_idx].is_none());
                assert!(recv_ports[probe_idx].is_none());
                let senders = send_ports[0].take().unwrap().parallel();
                output.spawn(scope, senders, &self.params, join_handles);
            },
            SemiAntiJoinState::Flush(flush) => {
                assert!(recv_ports[build_idx].is_none());
                assert!(recv_ports[probe_idx].is_none());
                let senders = send_ports[0].take().unwrap().parallel();
                flush.spawn(scope, senders, &self.params, state, join_handles);
            },
            SemiAntiJoinState::Done => unreachable!(),
        }
    }
}
