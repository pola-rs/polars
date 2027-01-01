//! Uses a filter on the row number or rank of a window to keep fewer rows.
//!
//! A filter that keeps the first row number of each partition is rewritten into a group-by that
//! picks that row.
//!
//! ```text
//! FILTER col(rn) == 1                         FILTER col(rn) == 1
//!   SELECT [a, col(tmp) as rn]                  SELECT [a, col(tmp) as rn]
//!     WINDOW PARTITION BY [g] ORDER BY k:   →     SELECT [g, k, a, 1 as tmp]
//!       [(int_range(len()) + 1).over(..)            GROUP BY [g]: [k.sort_by(k).first(), a.sort_by(k).first()]
//!        as tmp]                                      input
//!       input
//! ```
//!
//! The filter may also be a conjunction, or a column computed by such a predicate below it, as
//! `QUALIFY` gives. Only done if the window may reorder its output and may pick any of the rows
//! with equal order keys, as the group-by does.
//!
//! For other upper bounds on a row number or rank the window gets a [`WindowTopK`], with which it
//! drops the rows that are not needed before it stores them.

use polars_core::chunked_array::cast::CastOptions;
use polars_core::scalar::Scalar;
use polars_utils::arena::{Arena, Node};

use super::simplify_expr::lower_sort_reads;
use crate::plans::*;
use crate::unique_column_name;

pub(super) fn apply_window_bounds(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    maintain_errors: bool,
) {
    let mut visited = PlIndexSet::new();
    let mut stack = vec![root];
    let mut found = Vec::new();
    while let Some(node) = stack.pop() {
        if !visited.insert(node) {
            continue;
        }
        let ir = ir_arena.get(node);
        if let IR::Filter { input, predicate } = ir {
            let mut conjuncts = Conjuncts::default();
            if conjuncts
                .add(predicate.node(), expr_arena, maintain_errors)
                .is_some()
                && let Some(found_window) =
                    find_window(*input, conjuncts, ir_arena, expr_arena, maintain_errors)
            {
                found.push(found_window);
            }
        }
        ir.copy_inputs(&mut stack);
    }

    for window in found {
        if rewrite_top_one(&window, ir_arena, expr_arena).is_none() {
            set_top_k(&window, ir_arena, expr_arena);
        }
    }
}

/// Whether `node` computes every row on its own, so that it gives the same result on fewer rows.
/// With `maintain_errors`, only columns, literals and comparisons are allowed, as these cannot fail.
fn is_rowwise(node: Node, expr_arena: &Arena<AExpr>, maintain_errors: bool) -> bool {
    if maintain_errors {
        return expr_arena.iter(node).all(|(_, e)| match e {
            AExpr::Column(_) => true,
            AExpr::Literal(lv) => lv.is_scalar(),
            AExpr::BinaryExpr { op, .. } => {
                op.is_comparison_or_bitwise()
                    || matches!(op, Operator::LogicalAnd | Operator::LogicalOr)
            },
            _ => false,
        });
    }
    let mut group = ExprPushdownGroup::Pushable;
    !group
        .update_with_expr_rec(expr_arena.get(node), expr_arena, None)
        .blocks_pushdown(maintain_errors)
}

/// The parts of a predicate that are joined by AND.
#[derive(Default)]
struct Conjuncts {
    /// The largest value kept per column.
    bounds: PlIndexMap<PlSmallStr, i128>,
    /// Boolean columns that must be true.
    columns: PlIndexSet<PlSmallStr>,
}

impl Conjuncts {
    /// Adds the parts of `node`. Returns `None` if a part is not rowwise.
    fn add(&mut self, node: Node, expr_arena: &Arena<AExpr>, maintain_errors: bool) -> Option<()> {
        if let AExpr::BinaryExpr {
            left,
            op: Operator::And | Operator::LogicalAnd,
            right,
        } = expr_arena.get(node)
        {
            self.add(*left, expr_arena, maintain_errors)?;
            return self.add(*right, expr_arena, maintain_errors);
        }
        if !is_rowwise(node, expr_arena, maintain_errors) {
            return None;
        }
        match expr_arena.get(node) {
            AExpr::Column(name) => {
                self.columns.insert(name.clone());
            },
            _ => {
                if let Some((name, bound)) = upper_bound(node, expr_arena) {
                    self.add_bound(name, bound);
                }
            },
        }
        Some(())
    }

    fn add_bound(&mut self, name: PlSmallStr, bound: i128) {
        self.bounds
            .entry(name)
            .and_modify(|b| *b = (*b).min(bound))
            .or_insert(bound);
    }
}

/// The column and the largest value kept by a predicate `col(name) {==, <=, <} lit`.
fn upper_bound(predicate: Node, expr_arena: &Arena<AExpr>) -> Option<(PlSmallStr, i128)> {
    let AExpr::BinaryExpr { left, op, right } = expr_arena.get(predicate) else {
        return None;
    };
    let (name, op, value) = match (expr_arena.get(*left), expr_arena.get(*right)) {
        (AExpr::Column(name), AExpr::Literal(lv)) => (name, *op, lv),
        (AExpr::Literal(lv), AExpr::Column(name)) => (name, op.swap_operands()?, lv),
        _ => return None,
    };
    let value = i128::from(int_literal(value)?);
    let bound = match op {
        Operator::Eq | Operator::EqValidity | Operator::LtEq => value,
        Operator::Lt => value - 1,
        _ => return None,
    };
    Some((name.clone(), bound))
}

/// The column and the literal of `col(name)` or `col(name) + lit`, for a small literal that is not
/// negative.
fn column_with_offset(node: Node, expr_arena: &Arena<AExpr>) -> Option<(&PlSmallStr, i64)> {
    match expr_arena.get(node) {
        AExpr::Column(name) => Some((name, 0)),
        AExpr::BinaryExpr {
            left,
            op: Operator::Plus,
            right,
        } => match (expr_arena.get(*left), expr_arena.get(*right)) {
            (AExpr::Column(name), AExpr::Literal(lv))
            | (AExpr::Literal(lv), AExpr::Column(name)) => {
                let offset = int_literal(lv)?;
                (0..=i64::from(i32::MAX))
                    .contains(&offset)
                    .then_some((name, offset))
            },
            _ => None,
        },
        _ => None,
    }
}

fn int_literal(lv: &LiteralValue) -> Option<i64> {
    (lv.is_scalar() && lv.get_datatype().is_integer())
        .then(|| lv.extract_i64().ok())
        .flatten()
}

/// A window with a single expression, and what the rewrite needs to know about it.
struct FoundWindow {
    node: Node,
    name: PlSmallStr,
    /// The largest value that is kept.
    bound: i128,
    /// The window output columns that are read above it, if known.
    live: Option<PlIndexSet<PlSmallStr>>,
}

/// Follows the bounds of a filter down to the window that computes one of them, through
/// projections that are rowwise.
fn find_window(
    mut node: Node,
    conjuncts: Conjuncts,
    ir_arena: &Arena<IR>,
    expr_arena: &Arena<AExpr>,
    maintain_errors: bool,
) -> Option<FoundWindow> {
    let Conjuncts {
        mut bounds,
        mut columns,
    } = conjuncts;
    let mut live: Option<PlIndexSet<PlSmallStr>> = None;
    loop {
        match ir_arena.get(node) {
            IR::Window { exprs, .. } => {
                let [e] = exprs.as_slice() else {
                    return None;
                };
                let bound = *bounds.get(e.output_name())?;
                return Some(FoundWindow {
                    node,
                    name: e.output_name().clone(),
                    bound,
                    live,
                });
            },
            IR::SimpleProjection {
                input,
                columns: projected,
            } => {
                live.get_or_insert_with(|| projected.iter_names().cloned().collect());
                node = *input;
            },
            IR::Select {
                input, expr: exprs, ..
            }
            | IR::HStack { input, exprs, .. } => {
                let is_select = matches!(ir_arena.get(node), IR::Select { .. });
                if !exprs
                    .iter()
                    .all(|e| is_rowwise(e.node(), expr_arena, maintain_errors))
                {
                    return None;
                }
                let defining = |name: &PlSmallStr| exprs.iter().find(|e| e.output_name() == name);

                let mut below = Conjuncts::default();
                for (name, bound) in bounds.drain(..) {
                    match defining(&name) {
                        Some(e) => {
                            if let Some((c, offset)) = column_with_offset(e.node(), expr_arena) {
                                below.add_bound(c.clone(), bound - i128::from(offset));
                            }
                        },
                        None if is_select => {},
                        None => below.add_bound(name, bound),
                    }
                }
                for name in columns.drain(..) {
                    match defining(&name) {
                        Some(e) => {
                            let mut definition = Conjuncts::default();
                            if definition
                                .add(e.node(), expr_arena, maintain_errors)
                                .is_some()
                            {
                                for (c, bound) in definition.bounds {
                                    below.add_bound(c, bound);
                                }
                                below.columns.extend(definition.columns);
                            }
                        },
                        None if is_select => {},
                        None => {
                            below.columns.insert(name);
                        },
                    }
                }
                bounds = below.bounds;
                columns = below.columns;

                let is_live =
                    |e: &&ExprIR| live.as_ref().is_none_or(|l| l.contains(e.output_name()));
                let read = exprs
                    .iter()
                    .filter(is_live)
                    .flat_map(|e| aexpr_to_leaf_names_iter(e.node(), expr_arena))
                    .cloned()
                    .collect::<Vec<_>>();
                live = if is_select {
                    Some(read.into_iter().collect())
                } else {
                    live.map(|mut l| {
                        for e in exprs {
                            l.swap_remove(e.output_name());
                        }
                        l.extend(read);
                        l
                    })
                };
                node = *input;
            },
            _ => return None,
        }
    }
}

/// Whether a dtype has a value per row that `int_range(0, len())` cannot overflow.
#[cfg(feature = "range")]
fn is_wide_index(dtype: &DataType) -> bool {
    matches!(dtype, DataType::Int64 | DataType::UInt64) || dtype == &IDX_DTYPE
}

/// The first row number of `int_range(0, len())` or `int_range(0, len()) + 1`.
fn first_row_number(node: Node, expr_arena: &Arena<AExpr>) -> Option<i64> {
    let is_one = |node: Node| matches!(expr_arena.get(node), AExpr::Literal(lv) if int_literal(lv) == Some(1));
    match expr_arena.get(node) {
        AExpr::BinaryExpr {
            left,
            op: Operator::Plus,
            right,
        } => {
            let range = match (is_one(*left), is_one(*right)) {
                (false, true) => *left,
                (true, false) => *right,
                _ => return None,
            };
            is_row_index(range, expr_arena).then_some(1)
        },
        _ => is_row_index(node, expr_arena).then_some(0),
    }
}

/// Whether `node` is `int_range(0, len())`.
#[cfg(feature = "range")]
fn is_row_index(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    let AExpr::Function {
        input,
        function: IRFunctionExpr::Range(IRRangeFunction::IntRange { step: 1, dtype }),
        ..
    } = expr_arena.get(node)
    else {
        return false;
    };
    let [start, end] = input.as_slice() else {
        return false;
    };
    if !is_wide_index(dtype)
        || !matches!(expr_arena.get(start.node()), AExpr::Literal(lv) if int_literal(lv) == Some(0))
    {
        return false;
    }
    match expr_arena.get(end.node()) {
        AExpr::Len => true,
        AExpr::Cast { expr, dtype, .. } => {
            is_wide_index(dtype) && matches!(expr_arena.get(*expr), AExpr::Len)
        },
        _ => false,
    }
}

#[cfg(not(feature = "range"))]
fn is_row_index(_node: Node, _expr_arena: &Arena<AExpr>) -> bool {
    false
}

/// Whether rows of a group have the same value in a key of this dtype, so that the key of the
/// group is the key of every row.
fn equal_keys_are_identical(dtype: &DataType) -> bool {
    dtype.is_integer()
        || dtype.is_bool()
        || dtype.is_string()
        || dtype.is_binary()
        || dtype.is_temporal()
        || dtype.is_decimal()
        || dtype.is_categorical()
        || dtype.is_enum()
}

fn rewrite_top_one(
    window: &FoundWindow,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
) -> Option<()> {
    let FoundWindow {
        node,
        name,
        bound,
        live,
    } = window;
    let IR::Window {
        input,
        partition_by,
        order_by: Some((order_by, sort_options)),
        exprs,
        schema,
        maintain_order: false,
        ordered_eval: false,
        ..
    } = ir_arena.get(*node)
    else {
        return None;
    };
    if partition_by.is_empty() {
        return None;
    }
    let AExpr::Over {
        function,
        mapping: WindowMapping::GroupsToRows,
        ..
    } = expr_arena.get(exprs[0].node())
    else {
        return None;
    };
    let first = first_row_number(*function, expr_arena)?;
    if *bound != i128::from(first) {
        return None;
    }

    let input = *input;
    let partition_by = partition_by.clone();
    let order_by = order_by.clone();
    let sort_options = SortMultipleOptions {
        maintain_order: false,
        ..sort_options.clone()
    };
    let output_schema = schema.clone();
    let input_schema = ir_arena.get(input).schema(ir_arena).into_owned();

    let by = order_by
        .iter()
        .map(|c| expr_arena.add(AExpr::Column(c.clone())))
        .collect::<Vec<_>>();
    let mut keys = Vec::new();
    let mut aggs = Vec::new();
    for (column, dtype) in input_schema.iter() {
        let is_key = partition_by.contains(column);
        if is_key {
            let key = expr_arena.add(AExpr::Column(column.clone()));
            if equal_keys_are_identical(dtype) {
                keys.push(ExprIR::new(key, OutputName::ColumnLhs(column.clone())));
                continue;
            }
            keys.push(ExprIR::new(key, OutputName::Alias(unique_column_name())));
        } else if live.as_ref().is_some_and(|l| !l.contains(column)) {
            continue;
        }
        let expr = expr_arena.add(AExpr::Column(column.clone()));
        let sort_by = expr_arena.add(AExpr::SortBy {
            expr,
            by: by.clone(),
            sort_options: sort_options.clone(),
        });
        let first = expr_arena.add(AExpr::Agg(IRAggExpr::First(sort_by)));
        let lowered = lower_sort_reads(first, expr_arena, &input_schema)?;
        let lowered = expr_arena.add(lowered);
        aggs.push(ExprIR::new(lowered, OutputName::Alias(column.clone())));
    }

    let projection = output_schema
        .iter()
        .map(|(column, dtype)| {
            let value = if column == name {
                let first = expr_arena.add(AExpr::Literal(LiteralValue::Scalar(Scalar::new(
                    DataType::Int64,
                    AnyValue::Int64(first),
                ))));
                AExpr::Cast {
                    expr: first,
                    dtype: dtype.clone(),
                    options: CastOptions::Strict,
                }
            } else if partition_by.contains(column)
                || aggs.iter().any(|a| a.output_name() == column)
            {
                AExpr::Column(column.clone())
            } else {
                AExpr::Literal(LiteralValue::Scalar(Scalar::null(dtype.clone())))
            };
            ExprIR::new(expr_arena.add(value), OutputName::Alias(column.clone()))
        })
        .collect();

    let new = IRBuilder::new(input, expr_arena, ir_arena)
        .group_by(keys, aggs, None, false, Default::default())
        .ok()?
        .project(projection, ProjectionOptions::default())
        .build();
    ir_arena.replace(*node, new);
    Some(())
}

/// The most rows per partition for which a window drops rows early.
const MAX_TOP_K: i128 = 1024;

/// Sets the [`WindowTopK`] of a window that computes a row number or rank.
fn set_top_k(
    window: &FoundWindow,
    ir_arena: &mut Arena<IR>,
    expr_arena: &Arena<AExpr>,
) -> Option<()> {
    let IR::Window {
        partition_by,
        order_by,
        exprs,
        schema,
        top_k,
        ..
    } = ir_arena.get_mut(window.node)
    else {
        return None;
    };
    if partition_by.is_empty() {
        return None;
    }
    let AExpr::Over {
        function,
        mapping: WindowMapping::GroupsToRows,
        ..
    } = expr_arena.get(exprs[0].node())
    else {
        return None;
    };
    *top_k = if let Some(first) = first_row_number(*function, expr_arena) {
        let (order_by, options) = order_by.clone().unwrap_or_default();
        Some(WindowTopK {
            k: top_k_rows(window.bound - i128::from(first) + 1)?,
            method: TopKMethod::RowNumber,
            order_by,
            descending: options.descending,
            nulls_last: options.nulls_last,
        })
    } else {
        rank_top_k(*function, window.bound, schema, expr_arena)
    };
    Some(())
}

fn top_k_rows(k: i128) -> Option<IdxSize> {
    (1..=MAX_TOP_K).contains(&k).then_some(k as IdxSize)
}

#[cfg(feature = "rank")]
fn rank_top_k(
    node: Node,
    bound: i128,
    schema: &Schema,
    expr_arena: &Arena<AExpr>,
) -> Option<WindowTopK> {
    let rank = find_rank(node, expr_arena)?;
    // The sort of these keys does not keep the order of ties, which then depends on the other rows.
    let dtype = schema.get(rank.column)?.to_storage();
    if rank.is_ordinal && (dtype.is_nested() || matches!(dtype, DataType::BinaryOffset)) {
        return None;
    }
    Some(WindowTopK {
        k: top_k_rows(bound)?,
        method: rank.method,
        order_by: vec![rank.column.clone()],
        descending: vec![rank.descending],
        nulls_last: vec![false],
    })
}

#[cfg(not(feature = "rank"))]
fn rank_top_k(
    _node: Node,
    _bound: i128,
    _schema: &Schema,
    _expr_arena: &Arena<AExpr>,
) -> Option<WindowTopK> {
    None
}

#[cfg(feature = "rank")]
struct RankOfColumn<'a> {
    column: &'a PlSmallStr,
    method: TopKMethod,
    is_ordinal: bool,
    descending: bool,
}

/// The rank that `node` computes. The value of a row that is not null must be at least its rank,
/// and must not change if rows after it in the order are dropped. The value of a null row may
/// depend on the number of other rows, but only such that it stays above `k` as long as `k` of
/// them are left.
///
/// These are the forms that SQL uses to place nulls first or last:
///
/// ```text
/// (rank(x) + null_count(x)).fill_null(1)        (rank(x) + (null_count(x) > 0)).fill_null(1)
/// rank(x).fill_null(count(x) + 1)               rank(x).fill_null(max(rank(x)).fill_null(0) + 1)
/// ```
///
/// The last one is only for a dense rank.
#[cfg(feature = "rank")]
fn find_rank(node: Node, expr_arena: &Arena<AExpr>) -> Option<RankOfColumn<'_>> {
    use polars_defs::expr::{RankMethod, RankOptions};

    match expr_arena.get(strip_index_casts(node, expr_arena)) {
        AExpr::Function {
            input,
            function:
                IRFunctionExpr::Rank {
                    options: RankOptions { method, descending },
                    ..
                },
            ..
        } => {
            let is_ordinal = matches!(method, RankMethod::Ordinal);
            let method = match method {
                RankMethod::Min | RankMethod::Max | RankMethod::Ordinal => TopKMethod::Rank,
                RankMethod::Dense => TopKMethod::DenseRank,
                _ => return None,
            };
            let AExpr::Column(column) = expr_arena.get(input[0].node()) else {
                return None;
            };
            Some(RankOfColumn {
                column,
                method,
                is_ordinal,
                descending: *descending,
            })
        },
        AExpr::Function {
            input,
            function: IRFunctionExpr::FillNull,
            ..
        } => {
            let [values, fill] = input.as_slice() else {
                return None;
            };
            if let AExpr::BinaryExpr {
                left,
                op: Operator::Plus,
                right,
            } = expr_arena.get(strip_index_casts(values.node(), expr_arena))
            {
                let rank = find_rank(*left, expr_arena)?;
                let is_literal = matches!(expr_arena.get(fill.node()), AExpr::Literal(lv) if int_literal(lv).is_some());
                return (is_literal && is_null_offset(*right, rank.column, expr_arena))
                    .then_some(rank);
            }
            let rank = find_rank(values.node(), expr_arena)?;
            is_rank_after_all(fill.node(), &rank, expr_arena).then_some(rank)
        },
        _ => None,
    }
}

/// Skips casts to a type that holds every rank.
#[cfg(feature = "rank")]
fn strip_index_casts(mut node: Node, expr_arena: &Arena<AExpr>) -> Node {
    while let AExpr::Cast { expr, dtype, .. } = expr_arena.get(node)
        && (matches!(dtype, DataType::Int64 | DataType::UInt64) || dtype == &IDX_DTYPE)
    {
        node = *expr;
    }
    node
}

/// Whether `node` is `null_count(column)` or `null_count(column) > 0`.
#[cfg(feature = "rank")]
fn is_null_offset(node: Node, column: &PlSmallStr, expr_arena: &Arena<AExpr>) -> bool {
    match expr_arena.get(strip_index_casts(node, expr_arena)) {
        AExpr::BinaryExpr {
            left,
            op: Operator::Gt,
            right,
        } => {
            matches!(expr_arena.get(*right), AExpr::Literal(lv) if int_literal(lv) == Some(0))
                && is_null_offset(*left, column, expr_arena)
        },
        AExpr::Function {
            input,
            function: IRFunctionExpr::NullCount,
            ..
        } => matches!(expr_arena.get(input[0].node()), AExpr::Column(c) if c == column),
        _ => false,
    }
}

/// Whether `node` is the rank after all rows that are not null: `count(column) + 1`, or
/// `max(rank).fill_null(0) + 1` for a dense rank.
#[cfg(feature = "rank")]
fn is_rank_after_all(node: Node, rank: &RankOfColumn<'_>, expr_arena: &Arena<AExpr>) -> bool {
    let literal = |node: Node| match expr_arena.get(node) {
        AExpr::Literal(lv) => int_literal(lv),
        _ => None,
    };
    let AExpr::BinaryExpr {
        left,
        op: Operator::Plus,
        right,
    } = expr_arena.get(node)
    else {
        return false;
    };
    if literal(*right) != Some(1) {
        return false;
    }
    match expr_arena.get(strip_index_casts(*left, expr_arena)) {
        AExpr::Agg(IRAggExpr::Count {
            input,
            include_nulls: false,
        }) => matches!(expr_arena.get(*input), AExpr::Column(c) if c == rank.column),
        AExpr::Function {
            input,
            function: IRFunctionExpr::FillNull,
            ..
        } if rank.method == TopKMethod::DenseRank => {
            let [max, zero] = input.as_slice() else {
                return false;
            };
            let AExpr::Agg(IRAggExpr::Max { input, .. }) = expr_arena.get(max.node()) else {
                return false;
            };
            literal(zero.node()) == Some(0)
                && find_rank(*input, expr_arena).is_some_and(|r| {
                    r.column == rank.column
                        && r.method == rank.method
                        && r.descending == rank.descending
                })
        },
        _ => false,
    }
}
