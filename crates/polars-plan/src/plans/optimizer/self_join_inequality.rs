//! Finding the keys with more than one value without pairing their rows.
//!
//! `π_K(A ⋈ A)` on `K` and `l.a != r.a` holds the keys of `A` with two values of `a`. When
//! nothing above it depends on how often a key is in there, such as on the right of a semi
//! join, those are the groups of `A` by `K` with `min(a) != max(a)`.

use std::sync::Arc;

use polars_core::prelude::{DataType, PlIndexMap, PlIndexSet, UniqueKeepStrategy};
use polars_utils::arena::{Arena, Node};
use polars_utils::pl_str::PlSmallStr;
use polars_utils::unique_id::UniqueId;

use super::join_utils::{join_right_output_to_input, unconstrained};
use crate::dsl::Operator;
use crate::plans::ir::CanonicalIRMap;
use crate::plans::options::GroupbyOptionsIR;
use crate::plans::{
    AExpr, AExprBuilder, ExprIR, IR, IRAggExpr, IRBuilder, JoinOptionsIR, JoinTypeOptionsIR,
    OutputName, into_column, is_elementwise_rec, is_inherently_nondeterministic,
};
use crate::prelude::JoinType;
use crate::utils::aexpr_to_leaf_names_iter;

const MIN_NAME: PlSmallStr = PlSmallStr::from_static("__POLARS_SELF_JOIN_MIN");
const MAX_NAME: PlSmallStr = PlSmallStr::from_static("__POLARS_SELF_JOIN_MAX");

/// Rewrite throughout the plan, in place.
pub(super) fn rewrite_self_joins(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
) {
    let projections = set_projections(root, ir_arena, expr_arena);
    if projections.is_empty() {
        return;
    }
    let mut canonical = CanonicalIRMap::new();
    for projection in projections {
        rewrite(projection, ir_arena, expr_arena, &mut canonical);
    }
}

/// The projections over a join with a fused predicate whose output is only read as a set of
/// rows.
fn set_projections(root: Node, ir_arena: &Arena<IR>, expr_arena: &Arena<AExpr>) -> Vec<Node> {
    let mut nodes = PlIndexSet::default();
    let mut caches: PlIndexMap<UniqueId, Vec<Node>> = PlIndexMap::default();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if !nodes.insert(node) {
            continue;
        }
        let ir = ir_arena.get(node);
        if let IR::Cache { input, id } = ir {
            caches.entry(*id).or_default().push(*input);
        }
        ir.copy_inputs(&mut stack);
    }
    nodes.retain(|node| {
        matches!(
            ir_arena.get(*node),
            IR::SimpleProjection { input, .. } | IR::Select { input, .. }
                if has_fused_predicate(ir_arena.get(*input))
        )
    });
    if nodes.is_empty() {
        return Vec::new();
    }

    // A node is exact if a reader depends on more than which rows it has: on how often or in
    // which order they occur, or on how often an expression is evaluated.
    let mut exact = PlIndexSet::default();
    let mut seen = PlIndexSet::default();
    let mut seen_caches = PlIndexSet::default();
    let mut stack = vec![(root, true)];
    while let Some((node, needs_rows)) = stack.pop() {
        if !seen.insert((node, needs_rows)) {
            continue;
        }
        if needs_rows {
            exact.insert(node);
        }
        let ir = ir_arena.get(node);
        match ir {
            // All readers of a cache get the same rows.
            IR::Cache { id, .. } => {
                if seen_caches.insert((*id, needs_rows)) {
                    stack.extend(caches[id].iter().map(|input| (*input, needs_rows)));
                }
            },
            IR::Join {
                input_left,
                input_right,
                options,
                ..
            } if options.args.how.is_semi_anti() => {
                let is_random = !per_row(join_exprs(options), expr_arena);
                let needs_rows = needs_rows || is_random || options.args.slice.is_some();
                stack.push((*input_left, needs_rows));
                stack.push((*input_right, is_random));
            },
            _ => {
                let needs_rows = reads_rows(ir, needs_rows, expr_arena);
                stack.extend(ir.get_inputs().into_iter().map(|input| (input, needs_rows)));
            },
        }
    }
    nodes.retain(|node| {
        !exact.contains(node) && !reads_rows(ir_arena.get(*node), false, expr_arena)
    });
    nodes.into_iter().collect()
}

fn has_fused_predicate(ir: &IR) -> bool {
    matches!(ir, IR::Join { options, .. } if matches!(
        &options.options,
        JoinTypeOptionsIR::Equi { fused_predicate: Some(_), .. }
    ))
}

/// Whether the expressions give the same value for a row wherever and however often they are
/// evaluated.
fn per_row<'a>(exprs: impl IntoIterator<Item = &'a ExprIR>, expr_arena: &Arena<AExpr>) -> bool {
    exprs.into_iter().all(|e| {
        is_elementwise_rec(e.node(), expr_arena)
            && !is_inherently_nondeterministic(e.node(), expr_arena)
    })
}

/// The keys and predicates of a join.
fn join_exprs(options: &JoinOptionsIR) -> Vec<&ExprIR> {
    match &options.options {
        JoinTypeOptionsIR::Equi {
            on,
            fused_predicate,
        } => on
            .iter()
            .flat_map(|(left, right)| [left, right])
            .chain(fused_predicate)
            .collect(),
        _ => Vec::new(),
    }
}

/// Whether the output of `ir` as a set of rows depends on more than which rows its input has,
/// or `needs_rows` and its output does.
fn reads_rows(ir: &IR, needs_rows: bool, expr_arena: &Arena<AExpr>) -> bool {
    match ir {
        IR::Distinct { options, .. } => {
            options.keep_strategy != UniqueKeepStrategy::Any
                || options.maintain_order
                || options.slice.is_some()
        },
        _ if needs_rows => true,
        IR::SimpleProjection { .. } => false,
        IR::Union { options, .. } => options.slice.is_some(),
        IR::Filter { predicate, .. } => !per_row([predicate], expr_arena),
        IR::Select { expr, .. } | IR::HStack { exprs: expr, .. } => !per_row(expr, expr_arena),
        IR::Join { options, .. } => {
            !matches!(options.args.how, JoinType::Inner)
                || !unconstrained(&options.args)
                || !matches!(options.options, JoinTypeOptionsIR::Equi { .. })
                || !per_row(join_exprs(options), expr_arena)
        },
        _ => true,
    }
}

/// Whether two values are equal exactly if they are both the smallest and the largest.
fn has_exact_extremes(dtype: &DataType) -> bool {
    dtype.is_integer()
        || dtype.is_decimal()
        || dtype.is_temporal()
        || dtype.is_bool()
        || dtype.is_string()
}

fn below_projections(mut node: Node, ir_arena: &Arena<IR>) -> Node {
    while let IR::SimpleProjection { input, .. } = ir_arena.get(node) {
        node = *input;
    }
    node
}

/// The scan `other` with its columns in the order of the scan `node`, if both read the same
/// columns.
fn with_projection_of(node: Node, other: Node, ir_arena: &Arena<IR>) -> Option<IR> {
    let ir = ir_arena.get(node);
    let mut other = ir_arena.get(other).clone();
    let schema = ir.schema(ir_arena);
    let other_schema = other.schema(ir_arena).into_owned();
    if schema.len() != other_schema.len()
        || !schema.iter_names().all(|name| other_schema.contains(name))
    {
        return None;
    }
    match (ir, &mut other) {
        (
            IR::DataFrameScan { output_schema, .. },
            IR::DataFrameScan {
                output_schema: other_schema,
                ..
            },
        ) => other_schema.clone_from(output_schema),
        (
            IR::Scan {
                output_schema,
                unified_scan_args,
                ..
            },
            IR::Scan {
                output_schema: other_schema,
                unified_scan_args: other_args,
                ..
            },
        ) => {
            other_schema.clone_from(output_schema);
            other_args
                .projection
                .clone_from(&unified_scan_args.projection);
        },
        _ => return None,
    }
    Some(other)
}

/// Replace the join that `projection` reads, if it is a self-join that only asks for two
/// different values.
fn rewrite(
    projection: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    canonical: &mut CanonicalIRMap,
) -> Option<()> {
    let (join, columns): (Node, Vec<PlSmallStr>) = match ir_arena.get(projection) {
        IR::SimpleProjection { input, columns } => {
            (*input, columns.iter_names().cloned().collect())
        },
        IR::Select { input, expr, .. } => {
            let names = expr
                .iter()
                .flat_map(|e| aexpr_to_leaf_names_iter(e.node(), expr_arena));
            (*input, names.cloned().collect())
        },
        _ => unreachable!(),
    };
    let IR::Join {
        input_left,
        input_right,
        options,
        ..
    } = ir_arena.get(join)
    else {
        unreachable!()
    };
    let (left, right) = (*input_left, *input_right);
    let JoinTypeOptionsIR::Equi {
        on,
        fused_predicate: Some(predicate),
    } = &options.options
    else {
        unreachable!()
    };
    if !matches!(options.args.how, JoinType::Inner)
        || !unconstrained(&options.args)
        || options.args.nulls_equal
    {
        return None;
    }

    let keys = on
        .iter()
        .map(|(left_key, right_key)| {
            let left_key = into_column(left_key.node(), expr_arena)?;
            let right_key = into_column(right_key.node(), expr_arena)?;
            (left_key == right_key).then(|| left_key.clone())
        })
        .collect::<Option<PlIndexSet<PlSmallStr>>>()?;
    // Grouping makes one key of 0.0 and -0.0.
    let schema = ir_arena.get(left).schema(ir_arena);
    let is_exact = |name: &PlSmallStr| {
        let dtype = schema.get(name).map(|dtype| dtype.to_storage());
        dtype.is_some_and(|dtype| !dtype.is_float() && !dtype.is_nested())
    };
    if columns.is_empty()
        || !columns.iter().all(|name| keys.contains(name))
        || !keys.iter().all(is_exact)
    {
        return None;
    }

    let AExpr::BinaryExpr {
        left: a,
        op: Operator::NotEq,
        right: b,
    } = expr_arena.get(predicate.node())
    else {
        return None;
    };
    let a = into_column(*a, expr_arena)?;
    let b = into_column(*b, expr_arena)?;
    let schema_left = ir_arena.get(left).schema(ir_arena).into_owned();
    let schema_right = ir_arena.get(right).schema(ir_arena).into_owned();
    let right_names = join_right_output_to_input(&schema_left, &schema_right, options).ok()?;
    let (value, other) = if schema_left.contains(a) {
        (a, b)
    } else {
        (b, a)
    };
    if right_names.get(other) != Some(value)
        || !has_exact_extremes(schema_left.get(value)?)
        || keys.contains(value)
    {
        return None;
    }
    let value = value.clone();

    let (rows, other_rows) = (
        below_projections(left, ir_arena),
        below_projections(right, ir_arena),
    );
    let id = canonical.resolve(rows, ir_arena, expr_arena);
    let other_id = match with_projection_of(rows, other_rows, ir_arena) {
        Some(scan) => {
            let scan = ir_arena.add(scan);
            canonical.resolve(scan, ir_arena, expr_arena)
        },
        None => canonical.resolve(other_rows, ir_arena, expr_arena),
    };
    if id != other_id || canonical.is_nondeterministic_excluding_udfs(id) {
        return None;
    }

    let value = AExprBuilder::col(value, expr_arena).node();
    let min = expr_arena.add(AExpr::Agg(IRAggExpr::Min {
        input: value,
        propagate_nans: false,
        propagate_nulls: false,
    }));
    let max = expr_arena.add(AExpr::Agg(IRAggExpr::Max {
        input: value,
        propagate_nans: false,
        propagate_nulls: false,
    }));
    let aggs = vec![
        ExprIR::new(min, OutputName::Alias(MIN_NAME)),
        ExprIR::new(max, OutputName::Alias(MAX_NAME)),
    ];
    let group_keys = keys
        .iter()
        .map(|name| AExprBuilder::col(name.clone(), expr_arena).expr_ir(name.clone()))
        .collect();
    // A null key matches nothing.
    let mut keep = AExprBuilder::col(MIN_NAME, expr_arena)
        .not_eq(AExprBuilder::col(MAX_NAME, expr_arena), expr_arena);
    for name in keys {
        let is_valid = AExprBuilder::col(name, expr_arena).is_not_null(expr_arena);
        keep = keep.and(is_valid, expr_arena);
    }
    let keep = ExprIR::from_node(keep.node(), expr_arena);

    let groups = IRBuilder::new(left, expr_arena, ir_arena)
        .group_by(
            group_keys,
            aggs,
            None,
            false,
            Arc::new(GroupbyOptionsIR::default()),
        )
        .ok()?
        .node();
    let filtered = ir_arena.add(IR::Filter {
        input: groups,
        predicate: keep,
    });
    let (IR::SimpleProjection { input, .. } | IR::Select { input, .. }) =
        ir_arena.get_mut(projection)
    else {
        unreachable!()
    };
    *input = filtered;
    Some(())
}
