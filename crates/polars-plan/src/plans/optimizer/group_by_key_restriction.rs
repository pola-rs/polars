//! Keeping only the groups a join will use, before they are formed.
//!
//! `S ⋈ GroupBy(R, K)` equals `S ⋈ GroupBy(R ⋉ S, K)` when every join key on the
//! grouped side is a grouping column: the join drops the groups whose keys have no
//! match in `S`, and the semi join drops exactly the rows of those groups. The other
//! groups are formed from the same rows as before, so every aggregate is unchanged.
//! `S` is computed once and shared through a cache. The same holds for a left, semi or
//! anti join of `S` with the groups.
//!
//! The semi join is pushed on through the joins in `R`. The estimate of what it keeps may
//! be wrong, so it is only added when the most rows `S` can have are far fewer than `R` is
//! estimated to have. It then costs a probe of a small table.

use std::sync::Arc;

use polars_core::prelude::{PlIndexMap, PlIndexSet};
use polars_utils::arena::{Arena, Node};
use polars_utils::pl_str::PlSmallStr;
use polars_utils::unique_id::UniqueId;

use super::join_build_side::LOPSIDED_FACTOR;
use super::join_pushthrough::{all_conjuncts_pushable, pushable, pushdown_semi_anti_with};
use crate::plans::iterator::ArenaExprIter;
use crate::plans::stats::{StatsCache, node_stats_with_cache};
use crate::plans::{
    AExpr, AExprBuilder, ExprIR, ExprPushdownGroup, IR, IRAggExpr, JoinOptionsIR,
    JoinTypeOptionsIR, is_inherently_nondeterministic, is_scalar_ae,
};
use crate::prelude::{JoinArgs, JoinType};

/// Largest share of the grouped rows the semi join may be estimated to keep.
const MAX_KEPT_FRACTION: f64 = 0.5;

/// How many nodes read each cache.
type CacheUses = PlIndexMap<UniqueId, usize>;

/// Rewrite every join over a group-by throughout the plan, in place.
pub(super) fn restrict_grouped_join_inputs(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    maintain_errors: bool,
) {
    let mut stats = StatsCache::default();
    let mut seen = PlIndexSet::default();
    let mut joins = Vec::new();
    let mut cache_uses = CacheUses::default();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        if matches!(ir_arena.get(node), IR::Join { .. }) {
            joins.push(node);
        }
        for input in ir_arena.get(node).get_inputs() {
            if let IR::Cache { id, .. } = ir_arena.get(input) {
                *cache_uses.entry(*id).or_default() += 1;
            }
            stack.push(input);
        }
    }
    // Every restriction reads `S` twice, so one inside `S` would double the paths through the
    // plan again.
    let mut shared = PlIndexSet::default();
    for join in joins {
        if shared.contains(&join) {
            continue;
        }
        let s = restrict(
            join,
            ir_arena,
            expr_arena,
            &cache_uses,
            &mut stats,
            maintain_errors,
        );
        let mut stack = Vec::from_iter(s);
        while let Some(node) = stack.pop() {
            if shared.insert(node) {
                ir_arena.get(node).copy_inputs(&mut stack);
            }
        }
    }
}

/// Elementwise, fallible or not: an expression whose result for a row does not
/// depend on the other rows.
fn elementwise(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    let mut group = ExprPushdownGroup::Pushable;
    group.update_with_expr_rec(expr_arena.get(node), expr_arena, None);
    !group.blocks_pushdown(false)
}

/// Whether an aggregate gives the same value for any order of the rows of a group.
fn ignores_order(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    use IRAggExpr as A;
    is_scalar_ae(node, expr_arena)
        && expr_arena.iter(node).all(|(_, ae)| match ae {
            AExpr::Agg(agg) => matches!(
                agg,
                A::Min { .. }
                    | A::Max { .. }
                    | A::Median(_)
                    | A::NUnique(_)
                    | A::Mean(_)
                    | A::Sum { .. }
                    | A::Count { .. }
                    | A::Std(..)
                    | A::Var(..)
            ),
            AExpr::Len | AExpr::Column(_) => true,
            AExpr::Literal(value) => value.is_scalar(),
            AExpr::BinaryExpr { .. } | AExpr::Cast { .. } | AExpr::Ternary { .. } => true,
            AExpr::Function { options, .. } => options.is_elementwise(),
            _ => false,
        })
}

fn may_raise(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    expr_arena.iter(node).any(|(_, ae)| {
        matches!(ae, AExpr::AnonymousFunction { .. })
            || ae.is_fallible_top_level_ignoring_overflow(expr_arena)
    })
}

/// Whether `node` is in the subtree under `root`.
fn depends_on(root: Node, node: Node, ir_arena: &Arena<IR>) -> bool {
    let mut seen = PlIndexSet::default();
    let mut stack = vec![root];
    while let Some(current) = stack.pop() {
        if current == node {
            return true;
        }
        if seen.insert(current) {
            stack.extend(ir_arena.get(current).get_inputs());
        }
    }
    false
}

/// The grouped side of a join that passed every check but cost.
struct Grouped {
    group_by: Node,
    /// The nodes between the join and the group-by, top down.
    chain: Vec<Node>,
    /// The join keys of this side, as columns of the group-by input.
    keys: Vec<PlSmallStr>,
}

/// Replace `keys` by the columns that `sources` has for them. `None` if one is not a plain
/// column there.
fn keys_through(
    keys: &mut [PlSmallStr],
    sources: &PlIndexMap<PlSmallStr, Option<PlSmallStr>>,
) -> Option<()> {
    for key in keys {
        *key = sources.get(key)?.clone()?;
    }
    Some(())
}

/// The output name and, for a plain column, the column each expression reads.
fn column_sources(
    exprs: &[ExprIR],
    expr_arena: &Arena<AExpr>,
) -> PlIndexMap<PlSmallStr, Option<PlSmallStr>> {
    exprs
        .iter()
        .map(|e| {
            let source = match expr_arena.get(e.node()) {
                AExpr::Column(column) => Some(column.clone()),
                _ => None,
            };
            (e.output_name().clone(), source)
        })
        .collect()
}

/// Match `T(GroupBy(R, K))` at `side`, where `T` is a chain of projections and
/// filters that are elementwise and infallible, and map `join_keys` through `T` and
/// the grouping keys to columns of `R`.
fn grouped_side(
    side: Node,
    join_keys: &[ExprIR],
    ir_arena: &Arena<IR>,
    expr_arena: &Arena<AExpr>,
    cache_uses: &CacheUses,
    maintain_errors: bool,
) -> Option<Grouped> {
    // Any other expression may tell apart values that are equal as grouping keys.
    let mut keys = join_keys
        .iter()
        .map(|key| key.plain_column(expr_arena).cloned())
        .collect::<Option<Vec<_>>>()?;
    let mut chain = Vec::new();
    let mut below = side;
    let group_by = loop {
        let ir = ir_arena.get(below);
        match ir {
            IR::SimpleProjection { .. } => {},
            IR::Cache { id, .. } if cache_uses.get(id) == Some(&1) => {},
            IR::Filter { predicate, .. } if all_conjuncts_pushable(predicate, expr_arena) => {},
            IR::Select { expr, .. } if expr.iter().all(|e| pushable(e.node(), expr_arena)) => {
                keys_through(&mut keys, &column_sources(expr, expr_arena))?;
            },
            IR::HStack { input, exprs, .. }
                if exprs.iter().all(|e| pushable(e.node(), expr_arena)) =>
            {
                let mut sources = column_sources(exprs, expr_arena);
                for name in ir_arena.get(*input).schema(ir_arena).iter_names() {
                    sources
                        .entry(name.clone())
                        .or_insert_with(|| Some(name.clone()));
                }
                keys_through(&mut keys, &sources)?;
            },
            IR::GroupBy { .. } => break below,
            _ => return None,
        }
        chain.push(below);
        below = ir.get_inputs()[0];
    };
    let IR::GroupBy {
        input,
        keys: group_keys,
        aggs,
        maintain_order,
        options,
        apply,
        ..
    } = ir_arena.get(group_by)
    else {
        unreachable!()
    };
    // The same cases predicate pushdown leaves alone, an order of rows that a semi join
    // below would not keep, and grouping keys that change with the rows it drops.
    if apply.is_some()
        || options.is_rolling()
        || options.is_dynamic()
        || options.slice.is_some()
        || *maintain_order
        || group_keys.is_empty()
        || !group_keys
            .iter()
            .all(|key| elementwise(key.node(), expr_arena))
        || !aggs.iter().all(|agg| ignores_order(agg.node(), expr_arena))
        || (maintain_errors
            && !group_keys
                .iter()
                .all(|key| pushable(key.node(), expr_arena)))
        || (maintain_errors && aggs.iter().any(|agg| may_raise(agg.node(), expr_arena)))
    {
        return None;
    }
    let input_schema = ir_arena.get(*input).schema(ir_arena);
    let mut sources = column_sources(group_keys, expr_arena);
    for source in sources.values_mut() {
        *source = source.take().filter(|column| input_schema.contains(column));
    }
    keys_through(&mut keys, &sources)?;
    Some(Grouped {
        group_by,
        chain,
        keys,
    })
}

/// Rewrite the join at `join` if one side is a group-by whose input the other
/// side is estimated to narrow enough, and return the other side.
fn restrict(
    join: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    cache_uses: &CacheUses,
    stats: &mut StatsCache,
    maintain_errors: bool,
) -> Option<Node> {
    let IR::Join {
        input_left,
        input_right,
        options,
        ..
    } = ir_arena.get(join)
    else {
        return None;
    };
    let JoinTypeOptionsIR::Equi { on, .. } = &options.options else {
        return None;
    };
    // Validation must see every group, including those the semi join would drop,
    // and both joins must compute the same keys.
    let how = &options.args.how;
    if !(matches!(how, JoinType::Inner | JoinType::Left) || how.is_semi_anti())
        || options.args.slice.is_some()
        || options.args.validation.needs_checks()
        || on.is_empty()
        || on.iter().any(|(left, right)| {
            is_inherently_nondeterministic(left.node(), expr_arena)
                || is_inherently_nondeterministic(right.node(), expr_arena)
        })
    {
        return None;
    }
    let only_right = !matches!(how, JoinType::Inner);
    let (input_left, input_right, options) = (*input_left, *input_right, options.clone());
    let (left_keys, right_keys): (Vec<ExprIR>, Vec<ExprIR>) = on.iter().cloned().unzip();

    // The grouped side and the other, with the other side's keys.
    let sides = [
        (true, input_right, input_left, &right_keys, &left_keys),
        (false, input_left, input_right, &left_keys, &right_keys),
    ];
    for (grouped_is_right, grouped, s, grouped_keys, s_keys) in sides {
        // The other joins output the rows of their left side without a match.
        if only_right && !grouped_is_right {
            continue;
        }
        let Some(matched) = grouped_side(
            grouped,
            grouped_keys,
            ir_arena,
            expr_arena,
            cache_uses,
            maintain_errors,
        ) else {
            continue;
        };
        let IR::GroupBy { input: r, .. } = ir_arena.get(matched.group_by) else {
            unreachable!()
        };
        let r = *r;
        // Already restricted by this join, or the other side is built from these
        // groups.
        let restricted = matches!(
            ir_arena.get(r),
            IR::Join { input_right, options, .. }
                if *input_right == s && matches!(options.args.how, JoinType::Semi)
        );
        if restricted || depends_on(s, matched.group_by, ir_arena) {
            continue;
        }
        let on = matched
            .keys
            .iter()
            .map(|name| AExprBuilder::col(name.clone(), expr_arena).expr_ir(name.clone()))
            .zip(s_keys.iter().cloned())
            .collect::<Vec<_>>();
        let semi_ir = |s: Node, ir_arena: &Arena<IR>| IR::Join {
            input_left: r,
            input_right: s,
            schema: ir_arena.get(r).schema(ir_arena).into_owned(),
            options: Arc::new(JoinOptionsIR {
                allow_parallel: options.allow_parallel,
                force_parallel: options.force_parallel,
                args: JoinArgs {
                    how: JoinType::Semi,
                    nulls_equal: options.args.nulls_equal,
                    ..JoinArgs::default()
                },
                options: JoinTypeOptionsIR::Equi {
                    on: on.clone(),
                    fused_predicate: None,
                },
                runtime_filters: Vec::new(),
                estimated_rows: None,
            }),
        };

        let semi = ir_arena.add(semi_ir(s, ir_arena));
        let before = node_stats_with_cache(r, ir_arena, expr_arena, stats);
        let after = node_stats_with_cache(semi, ir_arena, expr_arena, stats);
        let s_stats = node_stats_with_cache(s, ir_arena, expr_arena, stats);
        // The candidate was the last node added; its id will be reused.
        ir_arena.pop();
        stats.remove(&semi);
        let (Some(before), Some(after), Some(s_stats)) = (before, after, s_stats) else {
            continue;
        };
        if polars_core::config::verbose() {
            eprintln!(
                "group-by key restriction: estimated {:.0} grouped rows, {:.0} kept, {:.0} key rows",
                before.filtered, after.filtered, s_stats.filtered
            );
        }
        if after.filtered > before.filtered * MAX_KEPT_FRACTION
            || s_stats
                .max_rows()
                .is_none_or(|rows| rows * LOPSIDED_FACTOR > before.filtered)
        {
            continue;
        }
        let shared = match ir_arena.get(s) {
            IR::Cache { .. } => s,
            _ => ir_arena.add(IR::Cache {
                input: s,
                id: UniqueId::new(),
            }),
        };
        let semi = ir_arena.add(semi_ir(shared, ir_arena));
        let mut root = pushdown_semi_anti_with(semi, ir_arena, expr_arena, stats, maintain_errors);
        for &step in std::iter::once(&matched.group_by).chain(matched.chain.iter().rev()) {
            let mut ir = ir_arena.get(step).clone();
            for slot in ir.inputs_mut() {
                *slot = root;
            }
            root = ir_arena.add(ir);
        }
        let (input_left, input_right) = if grouped_is_right {
            (shared, root)
        } else {
            (root, shared)
        };
        ir_arena.replace_with(join, |ir| {
            let IR::Join { schema, .. } = ir else {
                unreachable!()
            };
            IR::Join {
                input_left,
                input_right,
                schema,
                options,
            }
        });
        return Some(shared);
    }
    None
}
