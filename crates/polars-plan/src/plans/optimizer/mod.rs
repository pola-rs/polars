use polars_core::prelude::*;
use polars_error::feature_gated;

use crate::plans::optimizer::parquet_metadata_prune::prune_parquet_metadata;
use crate::plans::optimizer::projection_pushdown::projection_pushdown;
use crate::prelude::*;

mod delay_rechunk;

mod cluster_with_columns;
mod collapse_and_project;
mod collect_members;
#[cfg(feature = "cse")]
pub mod cse;
#[cfg(feature = "merge_sorted")]
mod flatten_merge_sorted;
mod flatten_union;
#[cfg(feature = "fused")]
mod fused;
mod join_build_side;
mod join_order;
mod join_predicate_fusion;
mod join_pushthrough;
mod join_runtime_filter;
mod join_utils;
pub(crate) use join_utils::ExprOrigin;
#[cfg(feature = "python")]
mod aggregate_from_statistics;
pub mod call_dsl_resolvers;
mod expand_datasets;
mod extract_window;
pub use expand_datasets::attach_dataset_scan_statistics;
#[cfg(feature = "python")]
pub use expand_datasets::{ExpandedPythonScan, PyScanResolveThreadPool};
pub use extract_window::is_scalar_window_reduction;
mod collapse_sort;
pub mod deep_copy;
mod filter_constraint;
mod ir_traversal;
mod parquet_metadata_prune;
mod predicate_pushdown;
mod projection_pushdown;
mod recursive_caches;
mod repeated_keys;
mod simplify_expr;
pub mod simplify_ordering;
mod slice_pushdown_expr;
mod slice_pushdown_lp;
mod sortedness;
mod stack_opt;
mod window_top_one;

use collapse_and_project::SimpleProjectionAndCollapse;
use delay_rechunk::DelayRechunk;
pub use expand_datasets::ExpandedDataset;
use polars_core::config::verbose;
pub use predicate_pushdown::{
    DynamicPred, DynamicPredWeakRef, PredicateExpr, PredicatePushDown, TrivialPredicateExpr,
    new_dynamic_pred,
};
pub use simplify_expr::{SimplifyBooleanRule, SimplifyExprRule};
use slice_pushdown_lp::SlicePushDown;
pub use sortedness::{
    AExprSorted, IRPlanSorted, IRSorted, are_keys_sorted_any, expr_is_sorted, is_sorted,
};
pub use stack_opt::{
    OptimizationRule, OptimizeExprContext, StackOptimizer, passes_on_filter_predicate,
};

#[cfg(feature = "merge_sorted")]
use self::flatten_merge_sorted::FlattenMergeSortedRule;
use self::flatten_union::FlattenUnionRule;
pub use crate::frame::{AllowedOptimizations, OptFlags};
pub use crate::plans::conversion::type_coercion::TypeCoercionRule;
#[cfg(feature = "cse")]
use crate::plans::optimizer::cse::CommonSubExprOptimizer;
#[cfg(feature = "cse")]
use crate::plans::visitor::*;
use crate::prelude::optimizer::collect_members::MemberCollector;

pub trait Optimize {
    fn optimize(&self, logical_plan: DslPlan) -> PolarsResult<DslPlan>;
}

// arbitrary constant to reduce reallocation.
const HASHMAP_SIZE: usize = 16;

pub(crate) fn init_hashmap<K, V>(max_len: Option<usize>) -> PlIndexMap<K, V> {
    PlIndexMap::with_capacity(std::cmp::min(max_len.unwrap_or(HASHMAP_SIZE), HASHMAP_SIZE))
}

pub(crate) fn init_indexmap<K, V>(max_len: Option<usize>) -> PlIndexMap<K, V> {
    PlIndexMap::with_capacity(std::cmp::min(max_len.unwrap_or(HASHMAP_SIZE), HASHMAP_SIZE))
}

pub(crate) fn pushdown_maintain_errors() -> bool {
    std::env::var("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS").as_deref() == Ok("1")
}

/// Joins two hive partition key frames on the given key columns.
pub type HiveJoinFn = fn(&DataFrame, &DataFrame, &str, &str, JoinArgs) -> PolarsResult<DataFrame>;

/// Applies the scan predicate of a scan IR node to that node.
pub type ApplyScanPredicateFn = fn(Node, &mut Arena<IR>, &mut Arena<AExpr>) -> PolarsResult<()>;

/// Functions the optimizer needs from the execution layer, injected by the caller so that
/// polars-plan does not depend on the crates implementing them.
#[derive(Clone, Copy)]
pub struct ExecutionHooks {
    pub apply_scan_predicate_to_scan_ir: ApplyScanPredicateFn,
    pub hive_join: HiveJoinFn,
}

/// A resolver can return a recursive query. The passes after the resolvers then need what the
/// earlier ones got: the streaming engine mode, and the recursive handling of caches.
fn refresh_recursive(
    root: Node,
    ir_arena: &Arena<IR>,
    expr_arena: &Arena<AExpr>,
    has_recursive: &mut bool,
    opt_flags: &mut OptFlags,
) {
    if *has_recursive {
        return;
    }
    let mut members = MemberCollector::new();
    members.collect(root, ir_arena, expr_arena, false);
    if members.has_recursive {
        *has_recursive = true;
        *opt_flags |= OptFlags::STREAMING;
        *opt_flags &= !OptFlags::GPU;
    }
}

#[recursive::recursive]
pub fn optimize(
    mut root: Node,
    mut opt_flags: OptFlags,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    scratch: &mut Vec<Node>,
    hooks: ExecutionHooks,
) -> PolarsResult<Node> {
    #[allow(dead_code)]
    let verbose = verbose();

    // Gradually fill the rules passed to the optimizer
    let opt = StackOptimizer {};
    let mut rules: Vec<Box<dyn OptimizationRule>> = Vec::with_capacity(8);

    #[allow(unused_assignments)]
    let mut comm_subplan_elim = false;
    // Don't run optimizations that don't make sense on a single node.
    // This keeps eager execution more snappy.
    #[cfg(feature = "cse")]
    {
        comm_subplan_elim = opt_flags.contains(OptFlags::COMM_SUBPLAN_ELIM);
    }

    #[cfg(feature = "cse")]
    let comm_subexpr_elim = opt_flags.contains(OptFlags::COMM_SUBEXPR_ELIM);
    #[cfg(not(feature = "cse"))]
    let comm_subexpr_elim = false;

    // Note: This can be in opt_flags in the future if needed.
    let pushdown_maintain_errors = pushdown_maintain_errors();

    // During debug we check if the optimizations have not modified the final schema.
    #[cfg(debug_assertions)]
    let prev_schema = ir_arena.get(root).schema(ir_arena).into_owned();

    let mut _opt_members: &mut Option<MemberCollector> = &mut None;

    macro_rules! get_or_init_members {
        () => {
            _get_or_init_members(_opt_members, root, ir_arena, expr_arena, comm_subplan_elim)
        };
    }

    // A recursive query runs on the streaming engine, and some optimizations depend on the
    // engine.
    let mut has_recursive = get_or_init_members!().has_recursive;
    if has_recursive {
        opt_flags |= OptFlags::STREAMING;
        opt_flags &= !OptFlags::GPU;
    }

    // Run before slice pushdown
    if opt_flags.simplify_expr() {
        #[cfg(feature = "fused")]
        rules.push(Box::new(fused::FusedArithmetic {}));
    }

    #[cfg(feature = "cse")]
    let mut run_set_cache_states = false;

    if comm_subplan_elim {
        feature_gated!("cse", {
            let members = get_or_init_members!();
            if ((members.has_sink_multiple || members.has_joins || members.has_unions)
                && members.has_duplicate_scans())
                || members.has_cse_equivalent_resolvers()
            {
                if verbose {
                    eprintln!("found multiple sources; run comm_subplan_elim")
                }

                run_set_cache_states = cse::cspe::common_subplan_elimination(
                    root,
                    ir_arena,
                    expr_arena,
                    polars_config::config().allow_nested_cspe(),
                    !opt_flags.streaming(),
                );
            }
        });
    };

    // Caches block predicate pushdown. A recursive query keeps caches that have one reader in
    // its step, so their inputs must be optimized by the cache pass.
    #[cfg(feature = "cse")]
    if has_recursive {
        run_set_cache_states = true;
    }

    let mut repeat_slice_pd_after_filter_pd = false;

    if opt_flags.slice_pushdown() {
        let mut slice_pushdown_opt = SlicePushDown::new();
        let ir = slice_pushdown_opt.optimize(root, ir_arena, expr_arena)?;

        ir_arena.replace(root, ir);

        repeat_slice_pd_after_filter_pd = slice_pushdown_opt.slice_node_in_optimized_plan;
    }

    // Should be run before projection pushdown.
    // This allows columns only needed for filters to be dropped early.
    if opt_flags.predicate_pushdown() {
        let mut predicate_pushdown_opt = PredicatePushDown::new(
            pushdown_maintain_errors,
            opt_flags.streaming(),
            opt_flags.partition_hive(),
            hooks,
        );
        let ir = ir_arena.take(root);
        let ir = predicate_pushdown_opt.optimize(ir, ir_arena, expr_arena)?;
        ir_arena.replace(root, ir);
    }

    #[cfg(feature = "cse")]
    if run_set_cache_states {
        cse::set_cache_states(
            root,
            ir_arena,
            expr_arena,
            scratch,
            verbose,
            pushdown_maintain_errors,
            opt_flags.streaming(),
            opt_flags.partition_hive(),
            opt_flags.row_estimate(),
            has_recursive,
            hooks,
        )?;
    }

    // Must run before projection pushdown, as that can insert simple-projections between the sorts
    // on unused columns. Repeated keys are removed first, so that the sort rewrites only see the
    // keys that matter.
    let mut sort_rules: Vec<Box<dyn OptimizationRule>> = Vec::new();
    if opt_flags.simplify_expr() {
        sort_rules.push(Box::new(repeated_keys::RemoveRepeatedKeys {}));
    }
    if opt_flags.contains(OptFlags::SORT_COLLAPSE) {
        sort_rules.push(Box::new(collapse_sort::CollapseSort {}));
    }
    if !sort_rules.is_empty() {
        root = opt.optimize_loop(&mut sort_rules, expr_arena, ir_arena, root)?;
    }

    // Gives the dataset scans the statistics that the join passes need.
    #[cfg(feature = "python")]
    if opt_flags.join_order() && get_or_init_members!().has_joins {
        expand_datasets::expand_datasets_early(
            root,
            ir_arena,
            expr_arena,
            expand_datasets::EarlyExpansion::ForJoinOrder,
        )?;
    }

    // The resolvers under a join that opt in are called now, so that join ordering sees the
    // statistics of their plans. The filters and slice are already pushed into them; the
    // projection is not, so they are resolved with all columns, and the projection pushdown
    // that follows prunes the resolved plan.
    if opt_flags.join_order()
        && get_or_init_members!().has_joins
        && !get_or_init_members!()
            .seen_dsl_resolvers
            .as_ref()
            .is_some_and(|x| x.is_empty())
    {
        let early = call_dsl_resolvers::resolvers_before_join_order(root, ir_arena)?;
        if !early.is_empty() {
            call_dsl_resolvers::call_dsl_resolvers(
                root,
                ir_arena,
                expr_arena,
                opt_flags,
                hooks,
                Some(&early),
            )?;
            refresh_recursive(
                root,
                ir_arena,
                expr_arena,
                &mut has_recursive,
                &mut opt_flags,
            );
        }
    }

    // Needs the filters that predicate pushdown places on the scans, and must come
    // before projection pushdown so projections follow the final join order.
    if opt_flags.join_order() && get_or_init_members!().has_preserving_join {
        root = join_pushthrough::push_through_outer_joins(root, ir_arena, expr_arena);
    }
    if opt_flags.join_order() && get_or_init_members!().has_joins {
        root = join_order::join_order(root, ir_arena, expr_arena)?;
    }

    // After join ordering, and before projection pushdown drops what only the fused predicate
    // reads.
    if opt_flags.predicate_pushdown() && get_or_init_members!().has_joins {
        join_predicate_fusion::fuse_predicates(root, ir_arena, expr_arena)?;
    }

    if opt_flags.projection_pushdown() {
        projection_pushdown(root, ir_arena, expr_arena, has_recursive, !opt_flags.gpu());
    }

    if opt_flags.fast_projection() {
        rules.push(Box::new(SimpleProjectionAndCollapse::new(
            opt_flags.eager(),
        )));
    }

    if !opt_flags.eager() {
        rules.push(Box::new(DelayRechunk::new()));
    }

    // This optimization removes branches, so we must do it when type coercion
    // is completed.
    if opt_flags.simplify_expr() {
        // FilterConstraintRule turns an impossible filter like `a > 5 AND a < 3`
        // into `false`. It runs before SimplifyBooleanRule so that, in the same
        // pass, SimplifyBooleanRule can use that `false` to collapse the whole
        // filter into an empty scan.
        rules.push(Box::new(filter_constraint::FilterConstraintRule {
            maintain_errors: pushdown_maintain_errors,
        }));
        rules.push(Box::new(SimplifyBooleanRule {
            maintain_errors: pushdown_maintain_errors,
        }));
    }

    if !opt_flags.eager() {
        #[cfg(feature = "merge_sorted")]
        rules.push(Box::new(FlattenMergeSortedRule::new()));
        rules.push(Box::new(FlattenUnionRule {}));
    }

    root = opt.optimize_loop(&mut rules, expr_arena, ir_arena, root)?;

    if repeat_slice_pd_after_filter_pd {
        let mut slice_pushdown_opt = SlicePushDown::new();
        let ir = slice_pushdown_opt.optimize(root, ir_arena, expr_arena)?;

        ir_arena.replace(root, ir);
    }

    // Runs after the pushdowns, and before CSE pulls the aggregates out of their select.
    #[cfg(feature = "python")]
    if !opt_flags.eager() && opt_flags.projection_pushdown() {
        aggregate_from_statistics::aggregate_from_statistics(root, ir_arena, expr_arena)?;
    }

    // Needs the final join order and the pushed-down projections.
    if opt_flags.contains(OptFlags::ROW_ESTIMATE) && get_or_init_members!().has_joins {
        join_build_side::set_join_build_sides(root, ir_arena, expr_arena);
        if opt_flags.streaming() {
            join_runtime_filter::attach_join_runtime_filters(root, ir_arena, expr_arena, false);
        }
    }

    if opt_flags.cluster_with_columns() && get_or_init_members!().with_columns_count > 1 {
        cluster_with_columns::optimize(root, ir_arena, expr_arena)
    }

    // A resolver's plan is only available once the resolvers are called, and the passes
    // that follow them (late projection pushdown) must not see a plan that CSE has rewritten.
    // So with resolvers, CSE runs after them.
    let has_dsl_resolvers = match &get_or_init_members!().seen_dsl_resolvers {
        Some(resolvers) => !resolvers.is_empty(),
        // None records that equivalent resolver nodes were seen.
        None => true,
    };

    // This one should run (nearly) last as this modifies the projections
    #[cfg(feature = "cse")]
    if comm_subexpr_elim && !has_dsl_resolvers {
        root = common_subexpr_elim(root, ir_arena, expr_arena, &opt_flags)?;
    }

    let has_windows = opt_flags.streaming()
        && !opt_flags.gpu()
        && extract_window::extract_windows(root, ir_arena, expr_arena);

    if opt_flags.contains(OptFlags::CHECK_ORDER_OBSERVE) {
        match ir_arena.get(root) {
            IR::SinkMultiple { inputs } => {
                let inputs = inputs.clone();
                let mut roots = inputs.clone();
                for root in &mut roots {
                    if !matches!(ir_arena.get(*root), IR::Sink { .. }) {
                        *root = ir_arena.add(IR::Sink {
                            input: *root,
                            payload: SinkTypeIR::Memory,
                        });
                    }
                }
                simplify_ordering::simplify_and_fetch_orderings(&roots, ir_arena, expr_arena);
                // The pass may have unlinked the input of a temporary sink.
                let new_inputs = roots
                    .iter()
                    .zip(inputs)
                    .map(|(&tmp_top, input)| match ir_arena.get(tmp_top) {
                        IR::Sink {
                            input: new_input, ..
                        } if tmp_top != input => *new_input,
                        _ => input,
                    })
                    .collect();
                let IR::SinkMultiple { inputs } = ir_arena.get_mut(root) else {
                    unreachable!()
                };
                *inputs = new_inputs;
            },
            ir => {
                let mut tmp_top = root;
                if !matches!(ir, IR::Sink { .. }) {
                    tmp_top = ir_arena.add(IR::Sink {
                        input: root,
                        payload: SinkTypeIR::Memory,
                    });
                }
                simplify_ordering::simplify_and_fetch_orderings(&[tmp_top], ir_arena, expr_arena);
                // The pass may have unlinked the input of the temporary sink.
                if tmp_top != root {
                    let IR::Sink { input, .. } = ir_arena.get(tmp_top) else {
                        unreachable!()
                    };
                    root = *input;
                }
            },
        }
    }

    if has_windows {
        window_top_one::rewrite_top_one_windows(
            root,
            ir_arena,
            expr_arena,
            pushdown_maintain_errors,
        );
    }

    expand_datasets::expand_datasets(
        root,
        ir_arena,
        expr_arena,
        opt_flags.predicate_pushdown() && !pushdown_maintain_errors,
        hooks.apply_scan_predicate_to_scan_ir,
    )?;

    call_dsl_resolvers::call_dsl_resolvers(root, ir_arena, expr_arena, opt_flags, hooks, None)?;

    if has_dsl_resolvers {
        refresh_recursive(
            root,
            ir_arena,
            expr_arena,
            &mut has_recursive,
            &mut opt_flags,
        );
    }

    // Resolver scans are available only now. Attach filters solely to joins
    // containing them; existing runtime filters and cache boundaries are retained.
    if opt_flags.contains(OptFlags::ROW_ESTIMATE)
        && opt_flags.streaming()
        && get_or_init_members!().has_joins
        && has_dsl_resolvers
    {
        join_runtime_filter::attach_join_runtime_filters(root, ir_arena, expr_arena, true);
    }

    // Nested field selections were opaque to the first projection pass. Resolved
    // resolver nodes are transparent to the existing pass, including its cache
    // coordination and schema refresh. Run after late runtime filters so their
    // residual predicates retain every required column.
    if has_dsl_resolvers && opt_flags.projection_pushdown() {
        projection_pushdown(root, ir_arena, expr_arena, has_recursive, !opt_flags.gpu());
    }

    #[cfg(feature = "cse")]
    if comm_subexpr_elim && has_dsl_resolvers {
        root = common_subexpr_elim(root, ir_arena, expr_arena, &opt_flags)?;
    }

    // Needs the final plan, with the predicates that are set while the query runs.
    if has_recursive {
        recursive_caches::cache_round_independent_parts(root, ir_arena, expr_arena);
    }

    prune_parquet_metadata(root, ir_arena, expr_arena);

    // During debug we check if the optimizations have not modified the final schema.
    #[cfg(debug_assertions)]
    {
        // only check by names because we may supercast types.
        let prev_names = prev_schema.iter_names().collect::<Vec<_>>();
        let new_schema = ir_arena.get(root).schema(ir_arena);
        let optimized_names = new_schema.iter_names().collect::<Vec<_>>();

        if optimized_names != prev_names {
            panic!(
                "{optimized_names:?} != {prev_names:?}; plan: {}",
                IRPlanRef {
                    lp_top: root,
                    lp_arena: ir_arena,
                    expr_arena,
                }
                .display()
            );
        }
    };

    Ok(root)
}

#[cfg(feature = "cse")]
fn common_subexpr_elim(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    opt_flags: &OptFlags,
) -> PolarsResult<Node> {
    let mut optimizer = CommonSubExprOptimizer::new(
        opt_flags.contains(OptFlags::STREAMING) | opt_flags.contains(OptFlags::GPU),
    );
    let ir_node = IRNode::new_mutate(root);

    try_with_ir_arena(ir_arena, expr_arena, |arena| {
        let rewritten = ir_node.rewrite(&mut optimizer, arena)?;
        Ok(rewritten.node())
    })
}

fn _get_or_init_members<'a>(
    opt_members: &'a mut Option<MemberCollector>,
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    comm_subplan_elim: bool,
) -> &'a mut MemberCollector {
    opt_members.get_or_insert_with(|| {
        let mut members = MemberCollector::new();
        members.collect(root, ir_arena, expr_arena, comm_subplan_elim);

        members
    })
}
