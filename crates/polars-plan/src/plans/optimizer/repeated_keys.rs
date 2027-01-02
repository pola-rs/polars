use std::hash::Hash;

use polars_core::prelude::*;
use polars_utils::arena::{Arena, Node};

use crate::plans::{AExpr, CanonicalExprMap};
use crate::prelude::*;

/// Removes keys that repeat an earlier key from operations whose result does not change when a
/// key is repeated, such as sorting, `unique` and window partitions.
pub(super) fn remove_repeated_keys(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
) {
    let mut seen = PlIndexSet::new();
    let mut plans = vec![root];
    let mut exprs: Vec<Node> = Vec::new();
    while let Some(node) = plans.pop() {
        if !seen.insert(node) {
            continue;
        }

        // Parents come before their children, so going backwards compares final keys.
        exprs.clear();
        exprs.extend(ir_arena.get(node).exprs().map(|e| e.node()));
        let mut i = 0;
        while i < exprs.len() {
            expr_arena.get(exprs[i]).children_rev(&mut exprs);
            i += 1;
        }
        for expr in exprs.iter().rev() {
            remove_repeated_expr_keys(*expr, expr_arena);
        }

        remove_repeated_node_keys(node, ir_arena, expr_arena);
        ir_arena.get(node).copy_inputs(&mut plans);
    }
}

/// Removes repeated keys from a sort, a `unique` or an as-of join.
fn remove_repeated_node_keys(node: Node, ir_arena: &mut Arena<IR>, expr_arena: &Arena<AExpr>) {
    match ir_arena.get_mut(node) {
        IR::Sort {
            by_column,
            sort_options,
            ..
        } => {
            if let Some(keep) =
                first_expr_occurrences(by_column.iter().map(|e| e.node()), expr_arena)
            {
                retain_sort_keys(by_column, sort_options, &keep);
            }
        },
        IR::Distinct { options, .. } => {
            if let Some(subset) = &mut options.subset
                && let Some(keep) = first_occurrences(subset.iter().map(Some))
            {
                *subset = gather(subset, &keep).into();
            }
        },
        #[cfg(feature = "asof_join")]
        IR::Join { options, .. } => {
            if let JoinType::AsOf(asof) = &options.args.how
                && let (Some(left_by), Some(right_by)) = (&asof.left_by, &asof.right_by)
                && let Some(keep) = first_occurrences(left_by.iter().zip(right_by).map(Some))
            {
                let mut asof = asof.clone();
                asof.left_by = Some(gather(left_by, &keep));
                asof.right_by = Some(gather(right_by, &keep));
                Arc::make_mut(options).args.how = JoinType::AsOf(asof);
            }
        },
        _ => {},
    }
}

/// Removes repeated keys from `sort_by`, `top_k_by` and windows.
fn remove_repeated_expr_keys(node: Node, expr_arena: &mut Arena<AExpr>) {
    match expr_arena.get(node) {
        AExpr::SortBy { by, .. } => {
            if let Some(keep) = first_expr_occurrences(by.iter().copied(), expr_arena)
                && let AExpr::SortBy {
                    by, sort_options, ..
                } = expr_arena.get_mut(node)
            {
                retain_sort_keys(by, sort_options, &keep);
            }
        },
        #[cfg(feature = "top_k")]
        AExpr::Function {
            input,
            function: IRFunctionExpr::TopKBy { .. },
            ..
        } => {
            // The inputs are the values, `k` and then the keys.
            if let Some(keep) =
                first_expr_occurrences(input.iter().skip(2).map(|e| e.node()), expr_arena)
                && let AExpr::Function {
                    input,
                    function: IRFunctionExpr::TopKBy { descending },
                    ..
                } = expr_arena.get_mut(node)
            {
                let keys = input.split_off(2);
                *descending = gather(descending, &keep);
                input.extend(gather(&keys, &keep));
            }
        },
        AExpr::Over { partition_by, .. } => {
            if let Some(keep) = first_expr_occurrences(partition_by.iter().copied(), expr_arena)
                && let AExpr::Over { partition_by, .. } = expr_arena.get_mut(node)
            {
                *partition_by = gather(partition_by, &keep);
            }
            while let AExpr::Over {
                order_by: Some((key, options)),
                ..
            } = expr_arena.get(node)
                && let Some(new_order_by) =
                    retain_row_encode_keys(*key, *options, expr_arena, |keys, arena| {
                        first_expr_occurrences(keys.iter().map(|e| e.node()), arena)
                    })
                && let AExpr::Over { order_by, .. } = expr_arena.get_mut(node)
            {
                *order_by = Some(new_order_by);
            }
        },
        _ => {},
    }
}

/// Keeps the keys of an ordered row encoding, which is how a window combines several `order_by`
/// keys, at the positions `select` returns. `None` if nothing changes.
pub(super) fn retain_row_encode_keys(
    node: Node,
    options: SortOptions,
    expr_arena: &mut Arena<AExpr>,
    select: impl FnOnce(&[ExprIR], &Arena<AExpr>) -> Option<Vec<usize>>,
) -> Option<(Node, SortOptions)> {
    let mut encode = expr_arena.get(node).clone();
    let AExpr::Function {
        input,
        function:
            IRFunctionExpr::RowEncode {
                dtypes,
                variant:
                    RowEncodingVariant::Ordered {
                        descending,
                        nulls_last,
                    },
                output: RowEncodingOutputType::AlwaysBinaryOffset,
                encode_nulls: None,
                propagate_nulls,
            },
        ..
    } = &mut encode
    else {
        return None;
    };
    let keep = select(input, expr_arena).filter(|keep| !keep.is_empty())?;
    *input = gather(input, &keep);
    *dtypes = gather(dtypes, &keep);
    for flags in [&mut *descending, &mut *nulls_last].into_iter().flatten() {
        *flags = gather(flags, &keep);
    }

    // Without null propagation a single key sorts the same as its row encoding.
    if let [key] = &input[..]
        && !*propagate_nulls
    {
        let flag = |flags: &Option<Vec<bool>>| flags.as_ref().is_some_and(|f| f[0]);
        let options = SortOptions {
            descending: flag(descending) ^ options.descending,
            nulls_last: flag(nulls_last) ^ options.descending,
            ..options
        };
        return Some((key.node(), options));
    }
    Some((expr_arena.add(encode), options))
}

pub(super) fn retain_sort_keys<T: Clone>(
    by: &mut Vec<T>,
    options: &mut SortMultipleOptions,
    keep: &[usize],
) {
    *by = gather(by, keep);
    options.descending = gather(&options.descending, keep);
    options.nulls_last = gather(&options.nulls_last, keep);
}

/// Like [`first_occurrences`] for expressions. Non-deterministic expressions are never repeats.
pub(super) fn first_expr_occurrences(
    nodes: impl ExactSizeIterator<Item = Node>,
    expr_arena: &Arena<AExpr>,
) -> Option<Vec<usize>> {
    if nodes.len() < 2 {
        return None;
    }
    let mut map = CanonicalExprMap::new();
    first_occurrences(nodes.map(|node| {
        let id = map.resolve(node, expr_arena);
        (!map.is_nondeterministic(id)).then_some(id)
    }))
}

/// Returns the positions of the keys that do not repeat an earlier key, or `None` if no key
/// repeats. `None` keys are never repeats.
fn first_occurrences<K: Hash + Eq>(
    keys: impl IntoIterator<Item = Option<K>>,
) -> Option<Vec<usize>> {
    let mut seen = PlIndexSet::new();
    let mut num_keys = 0;
    let keep: Vec<usize> = keys
        .into_iter()
        .enumerate()
        .inspect(|_| num_keys += 1)
        .filter_map(|(i, key)| key.is_none_or(|key| seen.insert(key)).then_some(i))
        .collect();
    (keep.len() < num_keys).then_some(keep)
}

fn gather<T: Clone>(values: &[T], keep: &[usize]) -> Vec<T> {
    keep.iter().map(|&i| values[i].clone()).collect()
}
