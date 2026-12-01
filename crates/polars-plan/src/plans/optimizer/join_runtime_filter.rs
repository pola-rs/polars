//! Let a hash join tell the parquet scan under its probe side which keys the build
//! side holds.
//!
//! A join whose one side is known to be much smaller than a scan under its other
//! side gets that side forced as build side; one whose side is only estimated to be
//! much smaller gets it preferred. Every probe key that
//! reads a parquet scan column unchanged gets a dynamic predicate on that scan. The
//! join publishes the range of its build keys once the build is done. The scan
//! skips the row groups outside the range and drops the rows outside it. When the
//! build keys are estimated to be a small share of the scan's distinct keys the
//! join also publishes a bloom filter over them, which the scan probes per row
//! instead. The scan stops checking rows once the filter keeps most of them.
//!
//! A forced join blocks its probe input until the build is done, so its range is
//! always published before the scan opens. A preferred join with a filter reads its
//! preferred side first; when that side ends under the sample limit its range is
//! published before the other side is read, and the sample then decides which side
//! to build. When it reaches the limit both sides are sampled and the filter is
//! only set if the preferred side is built. Either way the result is exact, only
//! the pruning is lost. A predicate is only carried across joins that read their
//! sides in this order.
//!
//! A key is followed into every input of a union, and each scan it reaches gets
//! the predicate; they share the one filter the join publishes.
//!
//! Only a scan that skips batches by their statistics can use the range, so a plan
//! without one is left alone, and a join is only given a build side once a key
//! reached one.
//!
//! Reading the build side first costs the overlap of the two sides. When the scans a
//! join's probe keys reach read fewer than `join_runtime_filter_min_probe_rows` rows
//! together, skipping saves too little to make up for it, so the join gets no filter.
//!
//! A semi join publishes from either side and an anti join from its left side
//! only, as the rows of its right side that match no left key change nothing. A
//! semi join may prefer its right side on an estimate; a left side is only built
//! when forced, as building it keeps its rows. It is not forced when the right keys
//! are known to be much fewer than its estimated rows, as a right build keeps only
//! those.

use std::sync::Arc;

use polars_core::prelude::{PlIndexMap, PlIndexSet};
use polars_defs::join::JoinBuildSide;
use polars_utils::arena::{Arena, Node};
use polars_utils::idx_vec::UnitVec;
use polars_utils::pl_str::PlSmallStr;

use super::join_build_side::{LOPSIDED_FACTOR, side_stats};
use super::predicate_pushdown::utils::{map_column_references, push_past};
use super::pushdown_maintain_errors;
use crate::dsl::{FileScanIR, ScanFlags};
use crate::plans::aexpr::deep_clone_ae;
use crate::plans::aexpr::predicates::supports_runtime_range;
use crate::plans::optimizer::predicate_pushdown::{DynamicPred, new_dynamic_pred};
use crate::plans::options::{MAX_BUILD_PROBE_DISTINCT_RATIO, RuntimeFilter};
use crate::plans::schema::join_right_output_names;
use crate::plans::stats::{StatsCache, node_stats_with_cache, sliced};
use crate::plans::{
    AExpr, ExprIR, IR, JoinOptionsIR, JoinTypeOptionsIR, NodeStats, Operator, into_column,
    is_inherently_nondeterministic,
};
use crate::prelude::{JoinType, MaintainOrderJoin};
use crate::utils::has_aexpr;

pub(super) fn attach_join_runtime_filters(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    resolved_resolver_only: bool,
) {
    if !polars_config::config().join_runtime_filters() {
        return;
    }
    // Inputs before their join, so a join lower in a probe chain is forced before
    // an outer one tries to carry a predicate through it.
    let mut joins = Vec::new();
    let mut has_pruning_scan = false;
    let mut visited = PlIndexSet::default();
    let mut resolver_subtrees = PlIndexSet::default();
    let mut stack = vec![(root, false)];
    while let Some((node, exit)) = stack.pop() {
        let ir = ir_arena.get(node);
        let mut inputs = UnitVec::new();
        ir.copy_inputs(&mut inputs);
        if !exit {
            if !visited.insert(node) {
                continue;
            }
            stack.push((node, true));
            stack.extend(inputs.iter().rev().map(|&input| (input, false)));
            continue;
        }
        let has_resolver = matches!(
            ir,
            IR::Resolver {
                resolved_ir: Some(_),
                ..
            }
        ) || inputs.iter().any(|input| resolver_subtrees.contains(input));
        if has_resolver {
            resolver_subtrees.insert(node);
        }
        match ir {
            IR::Join { .. } if !resolved_resolver_only || has_resolver => joins.push(node),
            IR::Scan { scan_type, .. } => has_pruning_scan |= skips_batches(scan_type),
            _ => {},
        }
    }
    if !has_pruning_scan {
        return;
    }
    let mut scratch = UnitVec::new();
    let mut stats = StatsCache::default();
    for node in joins {
        process_join(node, ir_arena, expr_arena, &mut scratch, &mut stats);
    }
}

fn process_join(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    scratch: &mut UnitVec<Node>,
    stats: &mut StatsCache,
) {
    let IR::Join {
        input_left,
        input_right,
        options,
        ..
    } = ir_arena.get(node)
    else {
        return;
    };
    let (input_left, input_right) = (*input_left, *input_right);
    if !options.runtime_filters.is_empty()
        || !is_eligible_join(options, expr_arena)
        || matches!(
            options.args.build_side,
            Some(JoinBuildSide::ForceLeft | JoinBuildSide::ForceRight)
        )
    {
        return;
    }
    let JoinTypeOptionsIR::Equi { on, .. } = &options.options else {
        return;
    };
    let on = on.clone();
    let Some((left_stats, _)) = side_stats(input_left, ir_arena, expr_arena, stats) else {
        return;
    };
    let Some((right_stats, _)) = side_stats(input_right, ir_arena, expr_arena, stats) else {
        return;
    };

    // A bounded side before an estimated one, the smaller of two alike; the first
    // whose range prunes a scan much larger than itself is taken.
    // Try the right side first when candidates rank equally.
    let mut sides = build_candidates(false, &right_stats);
    sides.extend(build_candidates(true, &left_stats));
    let how = &options.args.how;
    if how.is_semi() || how.is_anti() {
        let right_distinct = on.iter().try_fold(1.0, |acc, (_, right_key)| {
            let name = into_column(right_key.node(), expr_arena)?;
            Some(acc * right_stats.key_distinct_estimate(name)?)
        });
        sides.retain(|s| {
            if s.left {
                s.forced
                    && right_distinct.is_none_or(|d| d * LOPSIDED_FACTOR >= left_stats.filtered)
            } else {
                how.is_semi()
            }
        });
    }
    sides.sort_by(|a, b| b.forced.cmp(&a.forced).then(a.rows.total_cmp(&b.rows)));

    // A side is traced once, as a forced and a preferred candidate share the trace.
    let mut traced: [Option<(Vec<TracedKey>, f64)>; 2] = [None, None];
    let chosen = sides.into_iter().find_map(|side| {
        let (filters, probe_rows) = traced[side.left as usize].get_or_insert_with(|| {
            let probe_input = if side.left { input_right } else { input_left };
            let probe_keys: Vec<Option<PlSmallStr>> = on
                .iter()
                .map(|(left_key, right_key)| {
                    let key = if side.left { right_key } else { left_key };
                    into_column(key.node(), expr_arena).cloned()
                })
                .collect();
            let filters = trace_probe_keys(probe_input, probe_keys, ir_arena, expr_arena, scratch);
            let other = if side.left { &right_stats } else { &left_stats };
            // A scan reached by several keys is read once.
            let scans: PlIndexSet<Node> = filters
                .iter()
                .flat_map(|f| f.origins.keys().copied())
                .collect();
            let mut probe_rows = other.filtered;
            // Skipping saves reading, so what counts is the rows the scans read.
            let mut scan_rows = 0.0;
            for scan in scans {
                let Some(scan_stats) = node_stats_with_cache(scan, ir_arena, expr_arena, stats)
                else {
                    continue;
                };
                let IR::Scan {
                    unified_scan_args, ..
                } = ir_arena.get(scan)
                else {
                    unreachable!()
                };
                probe_rows = probe_rows.max(scan_stats.filtered);
                scan_rows += unified_scan_args
                    .pre_slice
                    .map_or(scan_stats.unfiltered, |slice| {
                        sliced(scan_stats.unfiltered, slice)
                    });
            }
            let min_probe_rows = polars_config::config().join_runtime_filter_min_probe_rows();
            let filters = if scan_rows >= min_probe_rows as f64 {
                filters
            } else {
                Vec::new()
            };
            (filters, probe_rows)
        });
        (!filters.is_empty() && *probe_rows >= LOPSIDED_FACTOR * side.rows).then_some(side)
    });
    let Some(BuildCandidate { left, forced, rows }) = chosen else {
        return;
    };
    let (filters, _) = traced[left as usize].take().unwrap();
    let build_stats = if left { &left_stats } else { &right_stats };

    let mut runtime_filters = Vec::with_capacity(filters.len());
    for TracedKey {
        key_idx,
        pred,
        origins,
    } in filters
    {
        // The key's distinct count is that of the unfiltered side.
        let build_key = &on[key_idx];
        let build_key = if left { &build_key.0 } else { &build_key.1 };
        let kept = (build_stats.filtered / build_stats.unfiltered).min(1.0);
        let build_distinct = into_column(build_key.node(), expr_arena)
            .and_then(|name| build_stats.key_distinct_estimate(name))
            .map_or(rows, |ndv| (ndv * kept).min(rows));
        let mut bloom_probes = BloomProbes::None;
        for (scan, predicate) in origins {
            let scan_key = column_name(&predicate, expr_arena).clone();
            let probe_distinct = side_stats(scan, ir_arena, expr_arena, stats)
                .and_then(|(scan_stats, _)| scan_stats.key_distinct_estimate(&scan_key));
            let bloom = !probe_distinct
                .is_some_and(|probe| build_distinct > probe * MAX_BUILD_PROBE_DISTINCT_RATIO);
            if polars_config::config().verbose() {
                eprintln!(
                    "runtime filter on {scan_key}: {build_distinct:.0} distinct build keys of {rows:.0} rows, {probe_distinct:?} distinct probe keys, bloom: {bloom}"
                );
            }
            if bloom {
                bloom_probes.add(probe_distinct);
            }
            attach_to_scan(scan, predicate, ir_arena, expr_arena);
        }
        runtime_filters.push(RuntimeFilter {
            key_idx,
            pred,
            bloom_keys: (!matches!(bloom_probes, BloomProbes::None))
                .then_some(build_distinct.ceil() as usize),
            probe_distinct: match bloom_probes {
                BloomProbes::Distinct(d) => Some(d.ceil() as usize),
                _ => None,
            },
        });
    }
    let IR::Join { options, .. } = ir_arena.get_mut(node) else {
        unreachable!()
    };
    let options = Arc::make_mut(options);
    options.args.build_side = Some(match (left, forced) {
        (true, true) => JoinBuildSide::ForceLeft,
        (false, true) => JoinBuildSide::ForceRight,
        (true, false) => JoinBuildSide::PreferLeft,
        (false, false) => JoinBuildSide::PreferRight,
    });
    options.runtime_filters = runtime_filters;
}

/// The scans of one key that probe its bloom filter per row.
///
/// The join drops the bloom filter at run time when its keys turn out too many
/// for the probe side's distinct keys. It is kept while it prunes any scan well,
/// so that check uses the scan with the most distinct keys, and none when one of
/// them has an unknown count.
#[derive(Clone, Copy, Debug, PartialEq)]
enum BloomProbes {
    /// No scan probes it: it is not built.
    None,
    /// A scan whose distinct keys are unknown probes it.
    UnknownDistinct,
    /// The most distinct keys of any scan that probes it.
    Distinct(f64),
}

impl BloomProbes {
    /// Add a scan probing with `distinct` keys, if known.
    fn add(&mut self, distinct: Option<f64>) {
        *self = match (*self, distinct) {
            (Self::UnknownDistinct, _) | (_, None) => Self::UnknownDistinct,
            (Self::None, Some(d)) => Self::Distinct(d),
            (Self::Distinct(a), Some(d)) => Self::Distinct(a.max(d)),
        };
    }
}

/// A side of the join that could be built from.
struct BuildCandidate {
    left: bool,
    /// Its bound when forced, else its estimate.
    rows: f64,
    forced: bool,
}

/// The ways a filtered side may be built from: forced when it has a bound, and
/// preferred on its estimate.
fn build_candidates(left: bool, stats: &NodeStats) -> Vec<BuildCandidate> {
    if stats.filtered >= stats.unfiltered {
        return Vec::new();
    }
    let forced = stats.max_rows().map(|rows| BuildCandidate {
        left,
        rows,
        forced: true,
    });
    let preferred = BuildCandidate {
        left,
        rows: stats.filtered,
        forced: false,
    };
    forced.into_iter().chain([preferred]).collect()
}

/// A probe key that reached one or more scans.
struct TracedKey {
    key_idx: usize,
    pred: DynamicPred,
    /// Each scan with the predicate to put on it.
    origins: PlIndexMap<Node, ExprIR>,
}

/// The probe keys whose column reaches a scan that can skip batches, each with the
/// predicates to put on those scans.
fn trace_probe_keys(
    probe_input: Node,
    probe_keys: Vec<Option<PlSmallStr>>,
    ir_arena: &Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    scratch: &mut UnitVec<Node>,
) -> Vec<TracedKey> {
    let probe_schema = ir_arena.get(probe_input).schema(ir_arena).into_owned();
    let mut traced = Vec::new();
    for (key_idx, name) in probe_keys.into_iter().enumerate() {
        let Some(name) = name else { continue };
        if !probe_schema.get(&name).is_some_and(supports_runtime_range) {
            continue;
        }
        let column = expr_arena.add(AExpr::Column(name));
        let (dyn_node, pred) = new_dynamic_pred(column, expr_arena, None);
        let predicate = ExprIR::from_node(dyn_node, expr_arena);
        let origins = scan_origins(probe_input, predicate, ir_arena, expr_arena, scratch);
        if !origins.is_empty() {
            traced.push(TracedKey {
                key_idx,
                pred,
                origins,
            });
        }
    }
    traced
}

/// Whether the join may publish a filter or be crossed by one: an inner, semi or
/// anti equi join the streaming engine can run as a hash join that blocks its
/// probe side until the build is done. Sorted inputs may still make it a merge
/// join, which drops the filter. A key that may evaluate differently each time
/// gives no filter, as the join evaluates it again when it builds.
fn is_eligible_join(options: &JoinOptionsIR, expr_arena: &Arena<AExpr>) -> bool {
    let args = &options.args;
    let JoinTypeOptionsIR::Equi { on, .. } = &options.options else {
        return false;
    };
    !on.is_empty()
        && on.iter().all(|(left, right)| {
            !is_inherently_nondeterministic(left.node(), expr_arena)
                && !is_inherently_nondeterministic(right.node(), expr_arena)
        })
        && (args.how == JoinType::Inner || args.how.is_semi_anti())
        && args.maintain_order == MaintainOrderJoin::None
        && !args.nulls_equal
        && args.slice.is_none()
        && !args.validation.needs_checks()
}

/// The scans whose column `predicate` reads, following the column down from `node`
/// through nodes a predicate may be pushed past and into every input of a union,
/// each with its own copy of `predicate` rewritten to the scan's column name.
///
/// Besides the checks static predicate pushdown makes, a window function anywhere
/// on the path is a barrier: it is lowered to a group-by that reads the scan on
/// its own, before the forced join above has built.
fn scan_origins(
    node: Node,
    predicate: ExprIR,
    ir_arena: &Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    scratch: &mut UnitVec<Node>,
) -> PlIndexMap<Node, ExprIR> {
    let has_window = |exprs: &[ExprIR], expr_arena: &Arena<AExpr>| {
        exprs
            .iter()
            .any(|e| has_aexpr(e.node(), expr_arena, |ae| matches!(ae, AExpr::Over { .. })))
    };
    let maintain_errors = pushdown_maintain_errors();
    let mut origins = PlIndexMap::default();
    let mut paths = vec![(node, predicate)];
    'paths: while let Some((mut node, mut predicate)) = paths.pop() {
        loop {
            match ir_arena.get(node) {
                IR::Scan { scan_type, .. } => {
                    if skips_batches(scan_type) {
                        origins.entry(node).or_insert(predicate);
                    }
                    continue 'paths;
                },
                IR::Resolver {
                    resolved_ir: Some(input),
                    ..
                } => node = *input,
                IR::Filter {
                    predicate: filter, ..
                } if has_window(std::slice::from_ref(filter), expr_arena) => continue 'paths,
                IR::Select { expr, .. } | IR::HStack { exprs: expr, .. }
                    if has_window(expr, expr_arena) =>
                {
                    continue 'paths;
                },
                IR::SimpleProjection { .. }
                | IR::Filter { .. }
                | IR::Select { .. }
                | IR::HStack { .. } => {
                    match push_past(
                        node,
                        &mut predicate,
                        ir_arena,
                        expr_arena,
                        scratch,
                        maintain_errors,
                    ) {
                        Ok(Some(input)) => node = input,
                        _ => continue 'paths,
                    }
                },
                // A slice over the union would take other rows once some are pruned.
                IR::Union { inputs, options } if options.slice.is_none() => {
                    // Each input rewrites its own expression nodes; the filter they
                    // refer to stays the one the join publishes.
                    for &input in inputs.iter().rev() {
                        let copy = deep_clone_ae(predicate.node(), expr_arena);
                        paths.push((input, ExprIR::from_node(copy, expr_arena)));
                    }
                    continue 'paths;
                },
                IR::Join {
                    input_left,
                    input_right,
                    options,
                    ..
                } => {
                    // A preferred side is only read first when the join carries runtime
                    // filters; an ordinary preference samples both sides at once.
                    let sequential = !options.runtime_filters.is_empty();
                    let probe_left = match options.args.build_side {
                        Some(JoinBuildSide::ForceRight) => true,
                        Some(JoinBuildSide::ForceLeft) => false,
                        Some(JoinBuildSide::PreferRight) if sequential => true,
                        Some(JoinBuildSide::PreferLeft) if sequential => false,
                        _ => continue 'paths,
                    };
                    if !is_eligible_join(options, expr_arena) {
                        continue 'paths;
                    }
                    let name = column_name(&predicate, expr_arena).clone();
                    let schema_left = ir_arena.get(*input_left).schema(ir_arena);
                    let schema_right = ir_arena.get(*input_right).schema(ir_arena);
                    // A semi or anti join outputs the left columns only.
                    let from_right = if options.args.how.is_semi_anti() {
                        None
                    } else {
                        let Ok(names) =
                            join_right_output_names(&schema_left, &schema_right, options)
                        else {
                            continue 'paths;
                        };
                        names
                            .iter()
                            .position(|output| output.as_ref() == Some(&name))
                    };
                    match from_right {
                        Some(idx) if !probe_left => {
                            let Some((input_name, _)) = schema_right.get_at_index(idx) else {
                                continue 'paths;
                            };
                            let input_name = input_name.clone();
                            if input_name != name {
                                let mut renames = PlIndexMap::default();
                                renames.insert(name, input_name);
                                map_column_references(&mut predicate, expr_arena, &renames);
                            }
                            node = *input_right;
                        },
                        None if probe_left && schema_left.contains(&name) => node = *input_left,
                        _ => continue 'paths,
                    }
                },
                _ => continue 'paths,
            }
        }
    }
    origins
}

fn skips_batches(scan_type: &FileScanIR) -> bool {
    scan_type
        .flags()
        .contains(ScanFlags::SKIPS_BATCHES_BY_STATISTICS)
}

fn column_name<'a>(predicate: &ExprIR, expr_arena: &'a Arena<AExpr>) -> &'a PlSmallStr {
    let AExpr::Function { input, .. } = expr_arena.get(predicate.node()) else {
        unreachable!()
    };
    into_column(input[0].node(), expr_arena).unwrap()
}

fn attach_to_scan(
    scan: Node,
    predicate: ExprIR,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
) {
    let IR::Scan {
        predicate: existing,
        predicate_file_skip_applied,
        ..
    } = ir_arena.get_mut(scan)
    else {
        unreachable!()
    };
    // Late resolver attachment preserves static source pruning, but the new
    // runtime predicate must still reach the reader even if the static predicate
    // was completely satisfied by file pruning.
    let mut predicate_fully_applied = false;
    if let Some(skip) = predicate_file_skip_applied.as_mut() {
        predicate_fully_applied = skip.no_residual_predicate;
        skip.no_residual_predicate = false;
    }
    *existing = Some(match existing.take() {
        None => predicate,
        // File pruning already applied the existing predicate to every surviving file, and its
        // columns (e.g. hive parts) may be projected out of the scan: reviving it would bind it
        // to a schema without them. Replace it with the runtime predicate.
        Some(_) if predicate_fully_applied => predicate,
        Some(existing) => {
            let node = expr_arena.add(AExpr::BinaryExpr {
                left: existing.node(),
                op: Operator::And,
                right: predicate.node(),
            });
            ExprIR::from_node(node, expr_arena)
        },
    });
}

#[cfg(test)]
mod tests {
    use super::BloomProbes;

    #[cfg(feature = "csv")]
    fn scan_with_skip(
        no_residual_predicate: bool,
        ir_arena: &mut polars_utils::arena::Arena<crate::plans::IR>,
        expr_arena: &mut polars_utils::arena::Arena<crate::plans::AExpr>,
    ) -> (polars_utils::arena::Node, polars_utils::arena::Node) {
        use std::sync::Arc;

        use polars_core::prelude::Schema;

        use crate::dsl::{FileScanIR, PredicateFileSkip, ScanSources, UnifiedScanArgs};
        use crate::plans::{AExprBuilder, ExprIR, FileInfo, IR, ScanStats};

        let existing = AExprBuilder::col("part", expr_arena).node();
        let scan = ir_arena.add(IR::Scan {
            sources: ScanSources::default(),
            file_info: FileInfo::new(Arc::new(Schema::default()), None, ScanStats::default()),
            hive_parts: None,
            predicate: Some(ExprIR::from_node(existing, expr_arena)),
            predicate_file_skip_applied: Some(PredicateFileSkip {
                no_residual_predicate,
                original_len: 1,
            }),
            output_schema: None,
            scan_type: Box::new(FileScanIR::Csv {
                options: Arc::new(Default::default()),
            }),
            unified_scan_args: Box::new(UnifiedScanArgs::default()),
            maintain_order: true,
        });
        (scan, existing)
    }

    #[cfg(feature = "csv")]
    #[test]
    fn attach_replaces_fully_applied_scan_predicate() {
        use polars_utils::arena::Arena;

        use super::attach_to_scan;
        use crate::plans::{AExpr, AExprBuilder, ExprIR, IR, Operator};

        for no_residual_predicate in [true, false] {
            let mut ir_arena = Arena::new();
            let mut expr_arena = Arena::new();
            let (scan, existing) =
                scan_with_skip(no_residual_predicate, &mut ir_arena, &mut expr_arena);
            let runtime = AExprBuilder::col("k", &mut expr_arena).node();
            attach_to_scan(
                scan,
                ExprIR::from_node(runtime, &expr_arena),
                &mut ir_arena,
                &mut expr_arena,
            );
            let IR::Scan {
                predicate,
                predicate_file_skip_applied,
                ..
            } = ir_arena.get(scan)
            else {
                unreachable!()
            };
            let skip = predicate_file_skip_applied.as_ref().unwrap();
            assert!(!skip.no_residual_predicate);
            assert_eq!(skip.original_len, 1);
            let node = predicate.as_ref().unwrap().node();
            if no_residual_predicate {
                // The pruned predicate's columns may be gone from the scan: not revived.
                assert_eq!(node, runtime);
            } else {
                let AExpr::BinaryExpr { left, op, right } = expr_arena.get(node) else {
                    panic!("expected the existing predicate ANDed with the runtime one")
                };
                assert_eq!((*left, *op, *right), (existing, Operator::And, runtime));
            }
        }
    }

    fn probes(scans: &[Option<f64>]) -> BloomProbes {
        let mut probes = BloomProbes::None;
        for &distinct in scans {
            probes.add(distinct);
        }
        probes
    }

    #[test]
    fn bloom_probes_keep_the_widest_scan() {
        assert_eq!(probes(&[]), BloomProbes::None);
        assert_eq!(probes(&[Some(10.0)]), BloomProbes::Distinct(10.0));
        assert_eq!(
            probes(&[Some(10.0), Some(30.0), Some(20.0)]),
            BloomProbes::Distinct(30.0)
        );
    }

    #[test]
    fn bloom_probes_with_an_unknown_scan_are_unknown() {
        assert_eq!(probes(&[None]), BloomProbes::UnknownDistinct);
        assert_eq!(
            probes(&[Some(10.0), None, Some(30.0)]),
            BloomProbes::UnknownDistinct
        );
        assert_eq!(probes(&[None, Some(30.0)]), BloomProbes::UnknownDistinct);
    }
}
