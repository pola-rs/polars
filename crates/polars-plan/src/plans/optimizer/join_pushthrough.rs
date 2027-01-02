//! Moving inner joins below the preserved side of a left/semi/anti join, pushing a
//! semi/anti join down to the side of an inner or cross join that holds its keys (or to
//! the preserved side of a left join), and turning the
//! `LEFT JOIN … WHERE right_key IS NULL` idiom into an anti join.
//!
//! `(A ⟕ B) ⋈ C` equals `(A ⋈ C) ⟕ B` when every key of the inner join comes from
//! `A`: the null-extended rows of the left join are exactly the `A` rows without a
//! match, whichever side of the inner join they meet.
//!
//! `(A ⋈ B) ⋉ S` equals `(A ⋉ S) ⋈ B` when every key of the semi join comes from
//! `A`: a semi/anti join keeps a subset of its left rows by their own values, which
//! the inner join neither changes nor depends on. The two rewrites are inverses;
//! whichever join narrows `A` more goes first. The same holds for `A × B`.
//!
//! The last rewrite is an identity: the filter keeps only the unmatched rows, on
//! which every column from `B` is null.

use std::sync::Arc;

use polars_core::prelude::PlIndexMap;
use polars_core::schema::Schema;
use polars_utils::arena::{Arena, Node};
use polars_utils::idx_vec::UnitVec;
use polars_utils::pl_str::PlSmallStr;
use recursive::recursive;

use super::join_utils::{plain_inner_equi_join, unconstrained};
use crate::plans::iterator::ArenaExprIter;
use crate::plans::schema::det_join_schema;
#[cfg(feature = "semi_anti_join")]
use crate::plans::schema::join_right_output_names;
use crate::plans::stats::{SharedKeyColumns, StatsCache, node_stats_with_cache};
use crate::plans::{
    AExpr, ExprIR, ExprPushdownGroup, IR, JoinOptionsIR, JoinTypeOptionsIR, MintermIter,
};
#[cfg(feature = "semi_anti_join")]
use crate::plans::{
    IRBooleanFunction, IRFunctionExpr, LiteralValue, OutputName, ProjectionOptions,
};
use crate::prelude::JoinType;
use crate::utils::check_input_node;

/// Rewrite throughout the plan, returning the new root.
pub(super) fn push_through_outer_joins(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    #[cfg_attr(not(feature = "semi_anti_join"), expect(unused_variables))] maintain_errors: bool,
) -> Node {
    // The anti rewrite must not run first, or the inner join above sees an `HStack`
    // where it looks for the filter.
    let key_columns = SharedKeyColumns::default();
    let root = run_pass(root, ir_arena, expr_arena, &|node, ir_arena, expr_arena| {
        push_inner_through(node, ir_arena, expr_arena, &key_columns)
    });
    #[cfg(feature = "semi_anti_join")]
    let root = run_pass(root, ir_arena, expr_arena, &|node, ir_arena, expr_arena| {
        pushdown_semi_anti(node, ir_arena, expr_arena, &key_columns, maintain_errors)
    });
    #[cfg(feature = "semi_anti_join")]
    let root = run_pass(root, ir_arena, expr_arena, &|node, ir_arena, expr_arena| {
        filter_to_anti(node, ir_arena, expr_arena, &key_columns, maintain_errors)
    });
    root
}

type Rule<'a> = &'a dyn Fn(Node, &mut Arena<IR>, &mut Arena<AExpr>) -> Node;

fn run_pass(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    rule: Rule,
) -> Node {
    // A cached subtree can be reached from several parents; rewriting it once per
    // parent would give caches that share an id but not a plan.
    let mut rewritten = PlIndexMap::default();
    rewrite(root, ir_arena, expr_arena, &mut rewritten, rule)
}

/// Bottom-up: rewrite the inputs, then apply `rule` at this node.
#[recursive]
fn rewrite(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    rewritten: &mut PlIndexMap<Node, Node>,
    rule: Rule,
) -> Node {
    if let Some(&done) = rewritten.get(&node) {
        return done;
    }
    // A filter over a join is one pattern; rewrite below the join so the rule sees
    // both together.
    let step = match ir_arena.get(node) {
        IR::Filter { input, .. } if matches!(ir_arena.get(*input), IR::Join { .. }) => *input,
        _ => node,
    };
    let children = ir_arena.get(step).get_inputs();
    let mut new_children = UnitVec::with_capacity(children.len());
    for child in children {
        new_children.push(rewrite(child, ir_arena, expr_arena, rewritten, rule));
    }
    for (slot, new) in ir_arena.get_mut(step).inputs_mut().zip(new_children) {
        *slot = new;
    }
    let new_node = rule(node, ir_arena, expr_arena);
    rewritten.insert(node, new_node);
    new_node
}

/// A left/semi/anti join an inner join may move below.
fn preserving_outer(options: &JoinOptionsIR) -> bool {
    let how = &options.args.how;
    (matches!(how, JoinType::Left) || how.is_semi_anti())
        // An inner join below reorders the preserved side, and `1:m` would check
        // `A ⋈ C` for uniqueness instead of `A`.
        && unconstrained(&options.args)
        && matches!(&options.options, JoinTypeOptionsIR::Equi { fused_predicate: None, .. })
}

/// Elementwise and infallible: the rows an expression sees change, so one that
/// could raise on a row must not move. A user function is opaque, so it is taken to
/// be able to.
fn pushable(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    let mut group = ExprPushdownGroup::Pushable;
    group.update_with_expr_rec(expr_arena.get(node), expr_arena, None);
    matches!(group, ExprPushdownGroup::Pushable)
        && !expr_arena
            .iter(node)
            .any(|(_, ae)| matches!(ae, AExpr::AnonymousFunction { .. }))
}

/// The column of a join key that can be evaluated on fewer rows: a column under any
/// number of casts that cannot raise.
fn safe_key_column<'a>(key: &ExprIR, expr_arena: &'a Arena<AExpr>) -> Option<&'a PlSmallStr> {
    if !pushable(key.node(), expr_arena) {
        return None;
    }
    let mut node = key.node();
    loop {
        match expr_arena.get(node) {
            AExpr::Column(name) => return Some(name),
            AExpr::Cast { expr, .. } => node = *expr,
            _ => return None,
        }
    }
}

/// A join key that can be evaluated on fewer rows.
fn safe_key(key: &ExprIR, expr_arena: &Arena<AExpr>) -> bool {
    matches!(expr_arena.get(key.node()), AExpr::Literal(_))
        || safe_key_column(key, expr_arena).is_some()
}

fn all_conjuncts_pushable(predicate: &ExprIR, expr_arena: &Arena<AExpr>) -> bool {
    MintermIter::new(predicate.node(), expr_arena).all(|node| pushable(node, expr_arena))
}

/// A filter that a semi/anti join may pass below: elementwise, and with
/// `maintain_errors` also infallible, as it sees fewer rows afterwards.
#[cfg(feature = "semi_anti_join")]
fn may_pass_filter(predicate: &ExprIR, expr_arena: &Arena<AExpr>, maintain_errors: bool) -> bool {
    if maintain_errors {
        return all_conjuncts_pushable(predicate, expr_arena);
    }
    MintermIter::new(predicate.node(), expr_arena).all(|node| {
        let mut group = ExprPushdownGroup::Pushable;
        group.update_with_expr_rec(expr_arena.get(node), expr_arena, None);
        !group.blocks_pushdown(false)
    })
}

fn same_columns(a: &Schema, b: &Schema) -> bool {
    a.len() == b.len() && a.iter().all(|(name, dtype)| b.get(name) == Some(dtype))
}

/// `Inner(F?(Outer(A, B)), C)` becomes `Restore(F?(Outer(Inner(A, C), B)))`.
///
/// A filter directly above the inner join comes along onto the innermost inner join
/// it can read from, so predicate fusion still sees it.
fn push_inner_through(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    key_columns: &SharedKeyColumns,
) -> Node {
    let (join, filter) = match ir_arena.get(node) {
        IR::Filter { input, predicate } if matches!(ir_arena.get(*input), IR::Join { .. }) => {
            let movable = all_conjuncts_pushable(predicate, expr_arena);
            (*input, Some((predicate.clone(), movable)))
        },
        IR::Join { .. } => (node, None),
        _ => return node,
    };
    let carried = match &filter {
        Some((predicate, true)) => Some(predicate.clone()),
        _ => None,
    };

    let mut stats = StatsCache::with_key_columns(key_columns);
    let Some(pushed) = try_push(join, carried, ir_arena, expr_arena, &mut stats) else {
        return node;
    };
    // A filter that found no inner join to sit on would lose its fusion with this
    // one, which is worth more than the push.
    if pushed.unplaced_filter.is_some() {
        return node;
    }
    // A filter that could not move stays where it was.
    match filter {
        Some((predicate, false)) => ir_arena.add(IR::Filter {
            input: pushed.root,
            predicate,
        }),
        _ => pushed.root,
    }
}

struct PushResult {
    root: Node,
    /// The travelling filter, if no inner join could take it.
    unplaced_filter: Option<ExprIR>,
}

/// The parts of an `Inner(F?(Outer(A, B)), C)` that passed every check but cost.
struct Candidate {
    a: Node,
    b: Node,
    c: Node,
    outer: Node,
    /// The filter between the joins.
    between: Option<ExprIR>,
    inner_options: Arc<JoinOptionsIR>,
    outer_options: Arc<JoinOptionsIR>,
    inner_schema: Arc<Schema>,
    outer_schema: Arc<Schema>,
    output_schema: Arc<Schema>,
    drops_columns: bool,
}

/// Match the pattern at `join` and check that the rewrite keeps the schema and the
/// error behaviour.
fn candidate(join: Node, ir_arena: &Arena<IR>, expr_arena: &Arena<AExpr>) -> Option<Candidate> {
    let IR::Join {
        input_left,
        input_right: c,
        schema: output_schema,
        options: inner_options,
    } = ir_arena.get(join)
    else {
        return None;
    };
    if !plain_inner_equi_join(inner_options) {
        return None;
    }
    let c = *c;

    // A projection that only selects columns hides nothing; the rewrite selects the
    // same columns at the end.
    let mut below = *input_left;
    let mut drops_columns = false;
    loop {
        let (input, width) = match ir_arena.get(below) {
            IR::SimpleProjection { input, columns } => {
                let input_schema = ir_arena.get(*input).schema(ir_arena);
                if !columns.iter_names().all(|name| input_schema.contains(name)) {
                    break;
                }
                (*input, columns.len())
            },
            IR::Select { input, expr, .. }
                if expr.iter().all(|e| e.plain_column(expr_arena).is_some()) =>
            {
                (*input, expr.len())
            },
            _ => break,
        };
        drops_columns |= width != ir_arena.get(input).schema(ir_arena).len();
        below = input;
    }
    // Look through the filter that keeps the outer join's own predicate, if any. It
    // will see fewer rows afterwards, so it must not be one that can raise.
    let (outer, between) = match ir_arena.get(below) {
        IR::Filter { input, predicate } if all_conjuncts_pushable(predicate, expr_arena) => {
            (*input, Some(predicate.clone()))
        },
        IR::Filter { .. } => return None,
        _ => (below, None),
    };
    let IR::Join {
        input_left: a,
        input_right: b,
        options: outer_options,
        ..
    } = ir_arena.get(outer)
    else {
        return None;
    };
    if !preserving_outer(outer_options) {
        return None;
    }
    let (a, b) = (*a, *b);
    // The outer join's own keys are evaluated on fewer rows too.
    if !outer_options
        .options
        .left_on()
        .all(|key| safe_key(key, expr_arena))
    {
        return None;
    }

    let a_schema = ir_arena.get(a).schema(ir_arena).into_owned();
    let b_schema = ir_arena.get(b).schema(ir_arena).into_owned();
    let c_schema = ir_arena.get(c).schema(ir_arena).into_owned();

    // The preserved side's columns come first and are never suffixed, so a column
    // name found in `A` is `A`'s column. A key is then evaluated on `A`'s rows alone.
    let keys_from_a = inner_options
        .options
        .left_on()
        .all(|key| safe_key_column(key, expr_arena).is_some_and(|name| a_schema.contains(name)));
    if !keys_from_a {
        return None;
    }
    // `C` is suffixed against `A ∪ B` before and against `A` after. A key that
    // coalescing folds away is never suffixed.
    let coalesced = |options: &JoinOptionsIR| -> Vec<PlSmallStr> {
        if !options.args.should_coalesce() {
            return Vec::new();
        }
        options
            .options
            .right_on()
            .map(|key| key.output_name().clone())
            .collect()
    };
    let (c_coalesced, b_coalesced) = (coalesced(inner_options), coalesced(outer_options));
    // A dropped column is no longer there to suffix `C` against, so with one `C` may
    // not share a name with either side.
    let collides = c_schema
        .iter_names()
        .filter(|name| !c_coalesced.contains(name))
        .any(|name| {
            (b_schema.contains(name) && !b_coalesced.contains(name))
                || (drops_columns && (a_schema.contains(name) || b_schema.contains(name)))
        });
    if collides {
        return None;
    }

    // A schema that cannot be built (a suffix collision, say) means no rewrite, not
    // an error.
    let inner_schema = det_join_schema(&a_schema, &c_schema, inner_options).ok()?;
    let outer_schema = det_join_schema(&inner_schema, &b_schema, outer_options).ok()?;
    let keeps_columns = if drops_columns {
        output_schema
            .iter()
            .all(|(name, dtype)| outer_schema.get(name) == Some(dtype))
    } else {
        same_columns(&outer_schema, output_schema)
    };
    if !keeps_columns {
        return None;
    }

    Some(Candidate {
        a,
        b,
        c,
        outer,
        between,
        inner_options: inner_options.clone(),
        outer_options: outer_options.clone(),
        inner_schema,
        outer_schema,
        output_schema: output_schema.clone(),
        drops_columns,
    })
}

/// Rewrite the inner join at `join` if it matches and pays.
///
/// `stats` is shared down the recursion: every candidate is priced against subtrees
/// its parent already walked, and nothing already in the arena changes here.
fn try_push(
    join: Node,
    top_filter: Option<ExprIR>,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    stats: &mut StatsCache,
) -> Option<PushResult> {
    let Candidate {
        a,
        b,
        c,
        outer,
        between,
        inner_options,
        outer_options,
        inner_schema,
        outer_schema,
        output_schema,
        drops_columns,
    } = candidate(join, ir_arena, expr_arena)?;

    let inner = ir_arena.add(IR::Join {
        input_left: a,
        input_right: c,
        schema: inner_schema.clone(),
        options: inner_options,
    });

    // Worth it only when `A ⋈ C` is no larger than the outer join's output. The
    // filter between the joins is not priced: the estimator does not know how many
    // rows go unmatched.
    let before = node_stats_with_cache(outer, ir_arena, expr_arena, stats);
    let after = node_stats_with_cache(inner, ir_arena, expr_arena, stats);
    let worth_it = match (before, after) {
        (Some(before), Some(after)) => after.filtered <= before.filtered,
        _ => false,
    };
    if !worth_it {
        // The candidate was the last node added; its id will be reused.
        ir_arena.pop();
        stats.remove(&inner);
        return None;
    }

    // `A` may itself be an outer join to move below; the top filter goes with it. A
    // filter that can sit on this inner join but not deeper stays here, and the
    // deeper push is forgone: keeping it fused is worth more.
    let placeable_here = |predicate: &ExprIR, expr_arena: &Arena<AExpr>| {
        check_input_node(predicate.node(), &inner_schema, expr_arena)
            && (!drops_columns || check_input_node(predicate.node(), &output_schema, expr_arena))
    };
    let deeper = try_push(inner, top_filter.clone(), ir_arena, expr_arena, stats);
    let (inner, unplaced) = match deeper {
        Some(PushResult {
            root,
            unplaced_filter: None,
        }) => (root, None),
        Some(PushResult {
            root,
            unplaced_filter: Some(predicate),
        }) if !placeable_here(&predicate, expr_arena) => (root, Some(predicate)),
        _ => (inner, top_filter),
    };
    let (inner, unplaced_filter) = match unplaced {
        Some(predicate) if placeable_here(&predicate, expr_arena) => {
            let filtered = ir_arena.add(IR::Filter {
                input: inner,
                predicate,
            });
            (filtered, None)
        },
        unplaced => (inner, unplaced),
    };

    let outer = ir_arena.add(IR::Join {
        input_left: inner,
        input_right: b,
        schema: outer_schema.clone(),
        options: outer_options,
    });
    let mut root = outer;
    if let Some(predicate) = between {
        root = ir_arena.add(IR::Filter {
            input: root,
            predicate,
        });
    }
    if outer_schema != output_schema {
        root = ir_arena.add(IR::SimpleProjection {
            input: root,
            columns: output_schema,
        });
    }
    Some(PushResult {
        root,
        unplaced_filter,
    })
}

/// `Semi(T(Inner(A, B)), S)` becomes `T(Inner(Semi(A, S), B))` (or the mirror into
/// `B`), where `T` is a chain of simple projections, elementwise filters and added
/// constant columns. The pushed join is pushed on through whatever joins it lands on.
///
/// The inverse of [`push_inner_through`]. Both price the same two subplans, so for a
/// semi/anti join they undo each other only on a tie.
#[cfg(feature = "semi_anti_join")]
fn pushdown_semi_anti(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    key_columns: &SharedKeyColumns,
    maintain_errors: bool,
) -> Node {
    let mut stats = StatsCache::with_key_columns(key_columns);
    pushdown_semi_anti_with(node, ir_arena, expr_arena, &mut stats, maintain_errors)
}

#[cfg(feature = "semi_anti_join")]
fn pushdown_semi_anti_with(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    stats: &mut StatsCache,
    maintain_errors: bool,
) -> Node {
    // The driver hands a filter over a join in as one node.
    if let IR::Filter { input, predicate } = ir_arena.get(node) {
        let (input, predicate) = (*input, predicate.clone());
        let pushed = pushdown_semi_anti_with(input, ir_arena, expr_arena, stats, maintain_errors);
        if pushed == input {
            return node;
        }
        return ir_arena.add(IR::Filter {
            input: pushed,
            predicate,
        });
    }
    let Some(candidate) = pushdown_candidate(node, ir_arena, expr_arena, maintain_errors) else {
        return node;
    };
    let pushed = ir_arena.add(candidate.pushed_join(ir_arena));
    if !pushdown_pays(&candidate, pushed, ir_arena, expr_arena, stats) {
        // The candidate is the last node added, so its id is reused.
        debug_assert_eq!(pushed.0, ir_arena.len() - 1);
        ir_arena.pop();
        stats.remove(&pushed);
        return node;
    }
    let pushed = pushdown_semi_anti_with(pushed, ir_arena, expr_arena, stats, maintain_errors);
    candidate.rebuild(pushed, ir_arena)
}

/// A left join on keys alone. `(A ⟕ B) ⋉ S` equals `(A ⋉ S) ⟕ B` when every key of
/// the semi join comes from `A`, as the left join keeps each `A` row with its values.
#[cfg(feature = "semi_anti_join")]
fn plain_left_equi_join(options: &JoinOptionsIR) -> bool {
    matches!(options.args.how, JoinType::Left)
        && unconstrained(&options.args)
        && matches!(&options.options, JoinTypeOptionsIR::Equi { on, .. } if !on.is_empty())
}

/// A cross join without a predicate.
#[cfg(feature = "semi_anti_join")]
fn plain_cross_join(options: &JoinOptionsIR) -> bool {
    matches!(options.args.how, JoinType::Cross)
        && unconstrained(&options.args)
        && matches!(&options.options, JoinTypeOptionsIR::Equi { on, fused_predicate: None } if on.is_empty())
}

/// A literal under any number of casts that cannot raise.
#[cfg(feature = "semi_anti_join")]
fn is_constant(expr: &ExprIR, expr_arena: &Arena<AExpr>) -> bool {
    let mut node = expr.node();
    while let AExpr::Cast { expr, .. } = expr_arena.get(node) {
        node = *expr;
    }
    matches!(expr_arena.get(node), AExpr::Literal(lv) if lv.is_scalar())
        && pushable(expr.node(), expr_arena)
}

/// The parts of a `Semi(T(Inner(A, B)), S)` (or `Left` or `Cross` in place of `Inner`)
/// that passed every check but cost.
#[cfg(feature = "semi_anti_join")]
struct PushdownCandidate {
    /// The side of the inner join holding the semi join's keys, and the other.
    side: Node,
    other: Node,
    side_is_left: bool,
    s: Node,
    inner: Node,
    inner_schema: Arc<Schema>,
    inner_options: Arc<JoinOptionsIR>,
    /// The semi join's options, keyed by the side's own column names.
    side_options: Arc<JoinOptionsIR>,
    /// `T`, top down.
    chain: Vec<Node>,
}

/// Match the pattern at the semi/anti join `node`, and find which side of the inner
/// join below it holds every key.
#[cfg(feature = "semi_anti_join")]
fn pushdown_candidate(
    node: Node,
    ir_arena: &Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    maintain_errors: bool,
) -> Option<PushdownCandidate> {
    let IR::Join {
        input_left,
        input_right: s,
        options,
        ..
    } = ir_arena.get(node)
    else {
        return None;
    };
    let JoinTypeOptionsIR::Equi {
        on,
        fused_predicate: None,
    } = &options.options
    else {
        return None;
    };
    if !options.args.how.is_semi_anti() || !unconstrained(&options.args) || on.is_empty() {
        return None;
    }
    let keys = on
        .iter()
        .map(|(left_key, _)| left_key.plain_column(expr_arena).cloned())
        .collect::<Option<Vec<PlSmallStr>>>()?;
    let (s, options) = (*s, options.clone());

    // The nodes between the semi join and the inner join, top down.
    let mut chain = Vec::new();
    let mut below = *input_left;
    let inner = loop {
        match ir_arena.get(below) {
            IR::SimpleProjection { input, .. } => {
                chain.push(below);
                below = *input;
            },
            IR::Filter { input, predicate }
                if may_pass_filter(predicate, expr_arena, maintain_errors) =>
            {
                chain.push(below);
                below = *input;
            },
            // Constant columns, such as those `filter_to_anti` re-adds.
            IR::HStack { input, exprs, .. }
                if exprs
                    .iter()
                    .all(|e| is_constant(e, expr_arena) && !keys.contains(e.output_name())) =>
            {
                chain.push(below);
                below = *input;
            },
            IR::Join {
                options: inner_options,
                ..
            } if plain_inner_equi_join(inner_options)
                || plain_left_equi_join(inner_options)
                || plain_cross_join(inner_options) =>
            {
                break below;
            },
            _ => return None,
        }
    };
    let IR::Join {
        input_left: a,
        input_right: b,
        schema: inner_schema,
        options: inner_options,
    } = ir_arena.get(inner)
    else {
        unreachable!()
    };
    let (a, b, inner_schema, inner_options) = (*a, *b, inner_schema.clone(), inner_options.clone());
    let a_schema = ir_arena.get(a).schema(ir_arena);
    let b_schema = ir_arena.get(b).schema(ir_arena);

    // `A`'s columns keep their names through the join; a `B` column may be renamed
    // or coalesced away. A left join keeps every `A` row, so only `A` can take the
    // semi join.
    let (side, other, side_is_left, side_keys) = if keys.iter().all(|name| a_schema.contains(name))
    {
        (a, b, true, keys)
    } else if matches!(inner_options.args.how, JoinType::Left) {
        return None;
    } else {
        let b_output_names = join_right_output_names(&a_schema, &b_schema, &inner_options).ok()?;
        let b_column = |name: &PlSmallStr| -> Option<PlSmallStr> {
            b_schema
                .iter_names()
                .zip(&b_output_names)
                .find(|(_, output_name)| output_name.as_ref() == Some(name))
                .map(|(column, _)| column.clone())
        };
        let columns = keys.iter().map(b_column).collect::<Option<Vec<_>>>()?;
        (b, a, false, columns)
    };
    // The join's keys on `side` will be evaluated on fewer rows, so they must not be
    // ones that can raise.
    let side_keys_safe = if side_is_left {
        inner_options
            .options
            .left_on()
            .all(|key| safe_key(key, expr_arena))
    } else {
        inner_options
            .options
            .right_on()
            .all(|key| safe_key(key, expr_arena))
    };
    if !side_keys_safe {
        return None;
    }

    let mut side_options = (*options).clone();
    if let JoinTypeOptionsIR::Equi { on, .. } = &mut side_options.options {
        for ((left_key, _), name) in on.iter_mut().zip(side_keys) {
            if left_key.output_name() != &name {
                let column = expr_arena.add(AExpr::Column(name.clone()));
                *left_key = ExprIR::new(column, OutputName::ColumnLhs(name));
            }
        }
    }
    Some(PushdownCandidate {
        side,
        other,
        side_is_left,
        s,
        inner,
        inner_schema,
        inner_options,
        side_options: Arc::new(side_options),
        chain,
    })
}

#[cfg(feature = "semi_anti_join")]
impl PushdownCandidate {
    /// The semi join on its side alone.
    fn pushed_join(&self, ir_arena: &Arena<IR>) -> IR {
        IR::Join {
            input_left: self.side,
            input_right: self.s,
            schema: ir_arena.get(self.side).schema(ir_arena).into_owned(),
            options: self.side_options.clone(),
        }
    }

    /// The inner join over `pushed` in place of its side, and `T` over that.
    fn rebuild(self, pushed: Node, ir_arena: &mut Arena<IR>) -> Node {
        let (input_left, input_right) = if self.side_is_left {
            (pushed, self.other)
        } else {
            (self.other, pushed)
        };
        let mut root = ir_arena.add(IR::Join {
            input_left,
            input_right,
            schema: self.inner_schema,
            options: self.inner_options,
        });
        for &step in self.chain.iter().rev() {
            let mut ir = ir_arena.get(step).clone();
            for slot in ir.inputs_mut() {
                *slot = root;
            }
            root = ir_arena.add(ir);
        }
        root
    }
}

/// Whether the semi join narrows its side to fewer rows than reach it now, after any
/// filters in between.
///
/// A join that probes no more rows pushed than it does now costs nothing extra whatever
/// its right side keeps. Otherwise a semi join is priced at the bound on its right
/// side's rows, and stays put without one: an estimate of that side that is too low
/// would push down a join that keeps most rows. An anti join stays put when nothing is
/// known about its keys, as it may keep every row.
///
/// A cross join repeats every row of the side, so unless a filter drops some of them
/// again, the semi join never probes more rows pushed than it does now.
#[cfg(feature = "semi_anti_join")]
fn pushdown_pays(
    candidate: &PushdownCandidate,
    pushed: Node,
    ir_arena: &Arena<IR>,
    expr_arena: &Arena<AExpr>,
    stats: &mut StatsCache,
) -> bool {
    let is_cross = matches!(
        ir_arena.get(candidate.inner),
        IR::Join { options, .. } if options.args.how.is_cross()
    );
    let is_filtered = candidate
        .chain
        .iter()
        .any(|&step| matches!(ir_arena.get(step), IR::Filter { .. }));
    if is_cross && !is_filtered {
        return true;
    }

    let probed = candidate.chain.first().copied().unwrap_or(candidate.inner);
    let before = node_stats_with_cache(probed, ir_arena, expr_arena, stats);
    let after = node_stats_with_cache(pushed, ir_arena, expr_arena, stats);
    let side = node_stats_with_cache(candidate.side, ir_arena, expr_arena, stats);
    let right = node_stats_with_cache(candidate.s, ir_arena, expr_arena, stats);
    let (Some(before), Some(after), Some(side), Some(right)) = (before, after, side, right) else {
        return false;
    };
    if side.filtered <= before.filtered {
        return true;
    }
    let mut after = after.filtered;
    if matches!(candidate.side_options.args.how, JoinType::Semi) {
        let Some(bound) = right.max_rows() else {
            return false;
        };
        if bound > right.filtered {
            after = (after * bound / right.filtered).min(side.filtered);
        }
    } else {
        let JoinTypeOptionsIR::Equi { on, .. } = &candidate.side_options.options else {
            unreachable!()
        };
        let can_estimate = on.iter().all(|(left_key, right_key)| {
            left_key.plain_column(expr_arena).is_some_and(|name| {
                side.can_estimate_unmatched(name, &right, right_key.plain_column(expr_arena))
            })
        });
        if !can_estimate {
            return false;
        }
    }
    after < before.filtered
}

/// `Filter(is_null(rk) ∧ …)(Left(A, B))` becomes `Anti(A, B)` with `B`'s columns
/// re-added as nulls. Projection pushdown drops those that nothing reads. The anti join
/// is then pushed down like any other.
#[cfg(feature = "semi_anti_join")]
fn filter_to_anti(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    key_columns: &SharedKeyColumns,
    maintain_errors: bool,
) -> Node {
    let IR::Filter { input, predicate } = ir_arena.get(node) else {
        return node;
    };
    let IR::Join {
        input_left,
        input_right,
        schema,
        options,
    } = ir_arena.get(*input)
    else {
        return node;
    };
    let args = &options.args;
    let JoinTypeOptionsIR::Equi {
        on,
        fused_predicate: None,
    } = &options.options
    else {
        return node;
    };
    // With coalescing the right key is gone; with `nulls_equal` a matched row can
    // carry a null key.
    if !matches!(args.how, JoinType::Left)
        || !unconstrained(args)
        || args.nulls_equal
        || args.should_coalesce()
        || on.is_empty()
    {
        return node;
    }
    let (a, b) = (*input_left, *input_right);
    let a_schema = ir_arena.get(a).schema(ir_arena).into_owned();

    // A matched row always has a non-null right key, provided the key is the
    // column itself: an expression could map null to a value.
    let right_key_names: Vec<PlSmallStr> = on
        .iter()
        .filter_map(|(_, right_key)| {
            let mut expr = right_key.node();
            while let AExpr::Cast { expr: inner, .. } = expr_arena.get(expr) {
                expr = *inner;
            }
            let AExpr::Column(name) = expr_arena.get(expr) else {
                return None;
            };
            Some(if a_schema.contains(name) {
                polars_utils::format_pl_smallstr!("{}{}", name, args.suffix())
            } else {
                name.clone()
            })
        })
        .collect();
    let is_null_of_right_key = |conjunct: Node| match expr_arena.get(conjunct) {
        AExpr::Function {
            input,
            function: IRFunctionExpr::Boolean(IRBooleanFunction::IsNull),
            ..
        } => match expr_arena.get(input[0].node()) {
            AExpr::Column(name) => right_key_names.contains(name),
            _ => false,
        },
        _ => false,
    };
    if !MintermIter::new(predicate.node(), expr_arena).all(is_null_of_right_key) {
        return node;
    }

    let mut anti_options = (**options).clone();
    anti_options.args.how = JoinType::Anti;
    let schema = schema.clone();
    let anti = ir_arena.add(IR::Join {
        input_left: a,
        input_right: b,
        schema: a_schema.clone(),
        options: Arc::new(anti_options),
    });
    let anti = pushdown_semi_anti(anti, ir_arena, expr_arena, key_columns, maintain_errors);
    let exprs: Vec<ExprIR> = schema
        .iter()
        .skip(a_schema.len())
        .map(|(name, dtype)| {
            let null = expr_arena.add(AExpr::Literal(LiteralValue::untyped_null()));
            let cast = expr_arena.add(AExpr::Cast {
                expr: null,
                dtype: dtype.clone(),
                options: Default::default(),
            });
            ExprIR::new(cast, OutputName::Alias(name.clone()))
        })
        .collect();
    if exprs.is_empty() {
        return anti;
    }
    ir_arena.add(IR::HStack {
        input: anti,
        exprs,
        schema,
        options: ProjectionOptions {
            run_parallel: false,
            duplicate_check: false,
            should_broadcast: true,
            maintain_dataframe_height: true,
        },
    })
}
