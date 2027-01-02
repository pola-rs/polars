//! Grouping by an integer code in place of the columns of a small join input.
//!
//! In `GroupBy(R ⋈ D, K)` with keys `K_D ⊆ K` that come from `D`, every value of `K_D` is one
//! of the distinct rows `M` of `D` on `K_D`. Those are numbered, `D` gets the number in place of
//! the keys, and the groups get the keys back from `M`:
//!
//! ```text
//! GroupBy(R ⋈ (D ⋈ M), K \ K_D ∪ {code}) ⋈ M
//! ```
//!
//! `R ⋈ D` then gathers, hashes and compares one integer per row instead of `K_D`. This is only
//! done when `K_D` has strings and `D` is known to be much smaller than `R` before its filters,
//! so that the joins with `M` cost little next to reading `R`.

use std::sync::Arc;

use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::{DataType, IDX_DTYPE, PlIndexMap, PlIndexSet, UniqueKeepStrategy};
use polars_core::schema::Schema;
use polars_defs::join::{JoinBuildSide, JoinValidation};
use polars_utils::arena::{Arena, Node};
use polars_utils::format_pl_smallstr;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::unique_id::UniqueId;
use recursive::recursive;

use super::join_build_side::LOPSIDED_FACTOR;
use super::join_utils::join_right_output_to_input;
#[cfg(feature = "strings")]
use crate::plans::IRStringFunction;
use crate::plans::iterator::ArenaExprIter;
use crate::plans::options::{DistinctOptionsIR, GroupbyOptionsIR};
use crate::plans::schema::det_join_schema;
use crate::plans::stats::{SharedKeyColumns, StatsCache, node_stats_with_cache};
use crate::plans::{
    AExpr, AExprBuilder, ExprIR, IR, IRBuilder, IRFunctionExpr, JoinOptionsIR, JoinTypeOptionsIR,
    Operator, OutputName, ToFieldContext, aexpr_to_leaf_names_iter, is_elementwise_rec,
};
use crate::prelude::{JoinArgs, JoinType, MaintainOrderJoin};

/// Estimated rows before any filter below which a group-by is left alone.
const MIN_ROWS: f64 = 200_000.0;

/// Most rows of the small input per estimated row of the group-by. The estimate is mostly too
/// low after a few filters, and the joins with the codes are cheap.
const MAX_ROWS_PER_GROUPED_ROW: f64 = 2.0;

/// Nodes of the expression of a key above which it is left alone. Every projection on the way
/// down may multiply them.
const MAX_KEY_NODES: usize = 64;

/// How many nodes read each cache.
type CacheUses = PlIndexMap<UniqueId, usize>;

/// Rewrite every group-by throughout the plan, in place.
pub(super) fn group_by_codes(root: Node, ir_arena: &mut Arena<IR>, expr_arena: &mut Arena<AExpr>) {
    let mut seen = PlIndexSet::default();
    let mut cache_uses = CacheUses::default();
    let mut group_bys = Vec::new();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if !seen.insert(node) {
            continue;
        }
        if matches!(ir_arena.get(node), IR::GroupBy { .. }) {
            group_bys.push(node);
        }
        for input in ir_arena.get(node).get_inputs() {
            if let IR::Cache { id, .. } = ir_arena.get(input) {
                *cache_uses.entry(*id).or_default() += 1;
            }
            stack.push(input);
        }
    }

    let key_columns = SharedKeyColumns::default();
    let mut n_codes = 0;
    // The dimension is read more than once, so a rewrite inside of it would multiply the paths
    // through the plan again.
    let mut shared = PlIndexSet::default();
    for mut node in group_bys {
        if shared.contains(&node) {
            continue;
        }
        while let Some((group_by, dimension)) = encode(
            node,
            ir_arena,
            expr_arena,
            &cache_uses,
            &key_columns,
            n_codes,
        ) {
            node = group_by;
            n_codes += 1;
            stack.push(dimension);
            while let Some(node) = stack.pop() {
                if shared.insert(node) {
                    ir_arena.get(node).copy_inputs(&mut stack);
                }
            }
        }
    }
}

/// A grouping key as an expression on the columns of some node below the group-by.
#[derive(Clone, Copy)]
struct Key {
    /// Its position in the keys of the group-by.
    idx: usize,
    expr: Node,
    is_string: bool,
}

/// A node on the path from a group-by down to a [`Dimension`].
#[derive(Clone, Copy)]
struct Step {
    node: Node,
    /// The input of a join that the path follows.
    is_left: bool,
}

/// A small join input that some of the keys come from.
struct Dimension {
    node: Node,
    keys: Vec<Key>,
    /// Top down.
    path: Vec<Step>,
}

/// Rewrite the group-by at `node` for one input that it takes strings from, and return the new
/// group-by and that input.
fn encode(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    cache_uses: &CacheUses,
    key_columns: &SharedKeyColumns,
    n_codes: usize,
) -> Option<(Node, Node)> {
    let IR::GroupBy {
        input,
        keys,
        aggs,
        schema,
        maintain_order: false,
        options,
        apply: None,
    } = ir_arena.get(node)
    else {
        return None;
    };
    if options.is_rolling() || options.is_dynamic() || options.slice.is_some() {
        return None;
    }
    let (input, keys, aggs, schema) = (*input, keys.clone(), aggs.clone(), schema.clone());

    let input_schema = ir_arena.get(input).schema(ir_arena);
    let traced = keys
        .iter()
        .enumerate()
        .filter_map(|(idx, key)| {
            let dtype = schema.get(key.output_name())?;
            (is_movable(key.node(), &input_schema, expr_arena) && is_encodable(&dtype.to_storage()))
                .then(|| Key {
                    idx,
                    expr: key.node(),
                    is_string: dtype.is_string(),
                })
        })
        .collect::<Vec<_>>();
    if !traced.iter().any(|key| key.is_string) {
        return None;
    }
    let mut stats = StatsCache::with_key_columns(key_columns);
    let rows = node_stats_with_cache(input, ir_arena, expr_arena, &mut stats)?;
    if rows.unfiltered < MIN_ROWS {
        return None;
    }
    let mut finder = DimensionFinder {
        max_rows: (rows.unfiltered / LOPSIDED_FACTOR).min(rows.filtered * MAX_ROWS_PER_GROUPED_ROW),
        ir_arena,
        expr_arena,
        cache_uses,
        stats,
        path: Vec::new(),
    };
    let Dimension {
        node: dimension,
        keys: dimension_keys,
        path,
    } = finder.find(input, traced)?;

    let code = format_pl_smallstr!("__POLARS_GROUP_CODE_{n_codes}");
    let is_encoded = |idx: usize| dimension_keys.iter().any(|key| key.idx == idx);
    let other_keys = keys
        .iter()
        .enumerate()
        .filter(|(idx, _)| !is_encoded(*idx))
        .map(|(_, key)| key.clone());
    let mut new_keys = other_keys.collect::<Vec<_>>();
    let needed = new_keys
        .iter()
        .chain(&aggs)
        .flat_map(|e| aexpr_to_leaf_names_iter(e.node(), expr_arena).cloned())
        .collect();
    let needed = needed_columns(needed, &path, ir_arena, expr_arena)?;

    // Number the distinct keys.
    let cached = ir_arena.add(IR::Cache {
        input: dimension,
        id: UniqueId::new(),
    });
    let named = dimension_keys
        .iter()
        .map(|key| {
            let name = keys[key.idx].output_name().clone();
            ExprIR::new(key.expr, OutputName::Alias(name))
        })
        .collect::<Vec<_>>();
    let key_names = named.iter().map(|e| e.output_name().clone());
    let key_names = key_names.collect::<Vec<_>>();
    let distinct = IRBuilder::new(cached, expr_arena, ir_arena)
        .project(named.clone(), Default::default())
        .node();
    let distinct = ir_arena.add(IR::Distinct {
        input: distinct,
        options: DistinctOptionsIR {
            subset: None,
            maintain_order: false,
            keep_strategy: UniqueKeepStrategy::Any,
            slice: None,
        },
    });
    let numbered = IRBuilder::new(distinct, expr_arena, ir_arena)
        .row_index(code.clone(), None)
        .node();
    let numbered = ir_arena.add(IR::Cache {
        input: numbered,
        id: UniqueId::new(),
    });

    // Replace the keys in the dimension and on the path up to the group-by.
    let on = named
        .into_iter()
        .zip(&key_names)
        .map(|(e, name)| (e, column(name, expr_arena)))
        .collect();
    let coded = IRBuilder::new(dimension_reader(cached, ir_arena), expr_arena, ir_arena)
        .join(numbered, join_options(on, true))
        .node();
    let coded = project_with_code(coded, dimension, needed.last().unwrap(), &code, ir_arena)?;
    let input = rebuild_path(coded, &path, &needed, &code, ir_arena, expr_arena)?;

    new_keys.push(column(&code, expr_arena));
    let group_by = IRBuilder::new(input, expr_arena, ir_arena)
        .group_by(
            new_keys,
            aggs,
            None,
            false,
            Arc::new(GroupbyOptionsIR::default()),
        )
        .ok()?
        .node();
    let on = vec![(column(&code, expr_arena), column(&code, expr_arena))];
    let decoded = IRBuilder::new(group_by, expr_arena, ir_arena)
        .join(numbered, join_options(on, false))
        .node();
    ir_arena.replace(
        node,
        IR::SimpleProjection {
            input: decoded,
            columns: schema,
        },
    );
    Some((group_by, dimension))
}

fn column(name: &PlSmallStr, expr_arena: &mut Arena<AExpr>) -> ExprIR {
    AExprBuilder::col(name.clone(), expr_arena).expr_ir(name.clone())
}

/// Each reader of a cache has its own node.
fn dimension_reader(cache: Node, ir_arena: &mut Arena<IR>) -> Node {
    let cache = ir_arena.get(cache).clone();
    ir_arena.add(cache)
}

/// An inner join that builds from the right.
fn join_options(on: Vec<(ExprIR, ExprIR)>, nulls_equal: bool) -> Arc<JoinOptionsIR> {
    Arc::new(JoinOptionsIR {
        allow_parallel: true,
        force_parallel: false,
        args: JoinArgs {
            how: JoinType::Inner,
            nulls_equal,
            build_side: Some(JoinBuildSide::ForceRight),
            ..JoinArgs::default()
        },
        options: JoinTypeOptionsIR::Equi {
            on,
            fused_predicate: None,
        },
        runtime_filters: Vec::new(),
        estimated_rows: None,
    })
}

/// Whether equal values of the dtype can't be told apart, and a join can compare them.
fn is_encodable(dtype: &DataType) -> bool {
    !dtype.is_float() && !dtype.is_nested() && !dtype.is_object()
}

/// Whether the expression can be evaluated on the same rows in another order.
fn reads_one_row(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    is_elementwise_rec(node, expr_arena)
        && !expr_arena.iter(node).any(|(_, ae)| {
            matches!(
                ae,
                AExpr::Function {
                    function: IRFunctionExpr::SetSortedFlag(_),
                    ..
                }
            )
        })
}

/// Whether `ae` gives the same value for a row wherever it is evaluated, and can't raise on the
/// values of any row.
fn is_infallible(ae: &AExpr, schema: &Schema, expr_arena: &Arena<AExpr>) -> bool {
    let ctx = ToFieldContext::new(expr_arena, schema);
    let dtype = |node: Node| {
        let dtype = expr_arena.get(node).to_dtype(&ctx).ok()?;
        dtype.materialize_unknown(false).ok()
    };
    let is_numeric = |node: Node| dtype(node).is_some_and(|dt| dt.is_primitive_numeric());
    let is_string = |node: Node| dtype(node).is_some_and(|dt| dt.is_string());

    match ae {
        AExpr::Column(_) => true,
        AExpr::Literal(lv) => lv.is_scalar(),
        AExpr::Cast {
            expr,
            dtype,
            options: CastOptions::NonStrict,
        } => is_numeric(*expr) && (dtype.is_primitive_numeric() || dtype.is_string()),
        AExpr::BinaryExpr { left, op, right } => match op {
            Operator::Plus if is_string(*left) => is_string(*right),
            Operator::Plus | Operator::Minus | Operator::Multiply => {
                is_numeric(*left) && is_numeric(*right)
            },
            _ => false,
        },
        AExpr::Function {
            input,
            function: IRFunctionExpr::FillNull,
            ..
        } => {
            let first = dtype(input[0].node());
            first.is_some() && first == dtype(input[1].node())
        },
        #[cfg(feature = "strings")]
        AExpr::Function {
            input,
            function: IRFunctionExpr::StringExpr(function),
            ..
        } => match function {
            IRStringFunction::Lowercase | IRStringFunction::Uppercase => true,
            #[cfg(feature = "concat_str")]
            IRStringFunction::ConcatHorizontal { .. } => input
                .iter()
                .all(|e| is_string(e.node()) || is_numeric(e.node())),
            // A negative length raises.
            IRStringFunction::Slice
            | IRStringFunction::Head
            | IRStringFunction::Tail
            | IRStringFunction::StripChars
            | IRStringFunction::StripCharsStart
            | IRStringFunction::StripCharsEnd => input[1..]
                .iter()
                .all(|e| matches!(expr_arena.get(e.node()), AExpr::Literal(_))),
            _ => false,
        },
        _ => false,
    }
}

/// Whether the expression can be evaluated on rows that are dropped later and as the key of a
/// join, and is small enough to be copied. The `schema` is the one of its columns.
fn is_movable(node: Node, schema: &Schema, expr_arena: &Arena<AExpr>) -> bool {
    expr_arena.iter(node).nth(MAX_KEY_NODES).is_none()
        && expr_arena
            .iter(node)
            .all(|(_, ae)| is_infallible(ae, schema, expr_arena))
        && aexpr_to_leaf_names_iter(node, expr_arena).next().is_some()
}

/// `node` with every column in `columns` replaced by its expression.
#[recursive]
fn inline_columns(
    node: Node,
    columns: &PlIndexMap<PlSmallStr, Node>,
    expr_arena: &mut Arena<AExpr>,
) -> Node {
    if let AExpr::Column(name) = expr_arena.get(node) {
        return columns.get(name).copied().unwrap_or(node);
    }
    let mut inputs = Vec::new();
    expr_arena.get(node).inputs_rev(&mut inputs);
    inputs.reverse();
    let new_inputs = inputs
        .iter()
        .map(|input| inline_columns(*input, columns, expr_arena))
        .collect::<Vec<_>>();
    if new_inputs == inputs {
        return node;
    }
    let ae = expr_arena.get(node).clone().replace_inputs(&new_inputs);
    expr_arena.add(ae)
}

/// A join that gives a row for each pair of matches, or only drops rows of its left side.
fn is_step(options: &JoinOptionsIR, expr_arena: &Arena<AExpr>) -> bool {
    let args = &options.args;
    matches!(options.options, JoinTypeOptionsIR::Equi { .. })
        && (matches!(args.how, JoinType::Inner | JoinType::Left | JoinType::Cross)
            || args.how.is_semi_anti())
        && args.slice.is_none()
        && args.maintain_order == MaintainOrderJoin::None
        && matches!(args.validation, JoinValidation::ManyToMany)
        && options
            .options
            .exprs()
            .all(|e| reads_one_row(e.node(), expr_arena))
}

struct DimensionFinder<'a> {
    max_rows: f64,
    ir_arena: &'a Arena<IR>,
    expr_arena: &'a mut Arena<AExpr>,
    cache_uses: &'a CacheUses,
    stats: StatsCache,
    path: Vec<Step>,
}

impl DimensionFinder<'_> {
    /// The highest node under `node` that is small enough and that a string in `keys` is
    /// computed from. The join with the codes changes the order of its rows, so no expression
    /// above it may read other rows.
    #[recursive]
    fn find(&mut self, node: Node, mut keys: Vec<Key>) -> Option<Dimension> {
        let schema = self.ir_arena.get(node).schema(self.ir_arena);
        keys.retain(|key| is_movable(key.expr, &schema, self.expr_arena));
        if !keys.iter().any(|key| key.is_string) {
            return None;
        }
        let stats = node_stats_with_cache(node, self.ir_arena, self.expr_arena, &mut self.stats);
        let below_join = self
            .path
            .iter()
            .any(|step| matches!(self.ir_arena.get(step.node), IR::Join { .. }));
        if below_join
            && stats
                .and_then(|stats| stats.max_rows())
                .is_some_and(|rows| rows <= self.max_rows)
        {
            return Some(Dimension {
                node,
                keys,
                path: self.path.clone(),
            });
        }

        let (input, keys) = match self.ir_arena.get(node) {
            IR::Cache { input, id } if self.cache_uses.get(id) == Some(&1) => (*input, keys),
            IR::SimpleProjection { input, .. } => (*input, keys),
            IR::Filter { input, predicate } if reads_one_row(predicate.node(), self.expr_arena) => {
                (*input, keys)
            },
            IR::Select { input, expr, .. }
            | IR::HStack {
                input, exprs: expr, ..
            } if expr
                .iter()
                .all(|e| reads_one_row(e.node(), self.expr_arena)) =>
            {
                let definitions = expr
                    .iter()
                    .map(|e| (e.output_name().clone(), e.node()))
                    .collect();
                for key in &mut keys {
                    key.expr = inline_columns(key.expr, &definitions, self.expr_arena);
                }
                (*input, keys)
            },
            IR::Join {
                input_left,
                input_right,
                options,
                ..
            } if is_step(options, self.expr_arena) => {
                let schema_left = self.ir_arena.get(*input_left).schema(self.ir_arena);
                let schema_right = self.ir_arena.get(*input_right).schema(self.ir_arena);
                let mut left_keys = keys.clone();
                left_keys.retain(|key| {
                    aexpr_to_leaf_names_iter(key.expr, self.expr_arena)
                        .all(|name| schema_left.contains(name))
                });
                if let Some(found) = self.find_below(node, *input_left, true, left_keys) {
                    return Some(found);
                }
                if !matches!(options.args.how, JoinType::Inner | JoinType::Cross) {
                    return None;
                }
                let right_names =
                    join_right_output_to_input(&schema_left, &schema_right, options).ok()?;
                let mut right_keys = keys;
                right_keys.retain(|key| {
                    aexpr_to_leaf_names_iter(key.expr, self.expr_arena)
                        .all(|name| right_names.contains_key(name))
                });
                let definitions = right_names
                    .into_iter()
                    .map(|(output, input)| (output, self.expr_arena.add(AExpr::Column(input))))
                    .collect();
                for key in &mut right_keys {
                    key.expr = inline_columns(key.expr, &definitions, self.expr_arena);
                }
                return self.find_below(node, *input_right, false, right_keys);
            },
            _ => return None,
        };
        self.find_below(node, input, true, keys)
    }

    fn find_below(
        &mut self,
        node: Node,
        input: Node,
        is_left: bool,
        keys: Vec<Key>,
    ) -> Option<Dimension> {
        self.path.push(Step { node, is_left });
        let found = self.find(input, keys);
        self.path.pop();
        found
    }
}

type Names = PlIndexSet<PlSmallStr>;

/// The columns that are read of the output of each step, and last those of the dimension.
fn needed_columns(
    needed: Names,
    path: &[Step],
    ir_arena: &Arena<IR>,
    expr_arena: &Arena<AExpr>,
) -> Option<Vec<Names>> {
    let leaves = |node: Node| aexpr_to_leaf_names_iter(node, expr_arena).cloned();
    let mut all = vec![needed];
    for step in path {
        let needed = all.last().unwrap();
        let below = match ir_arena.get(step.node) {
            IR::Cache { .. } | IR::SimpleProjection { .. } => needed.clone(),
            IR::Filter { predicate, .. } => {
                let mut below = needed.clone();
                below.extend(leaves(predicate.node()));
                below
            },
            IR::Select { expr, .. } => expr
                .iter()
                .filter(|e| needed.contains(e.output_name()))
                .flat_map(|e| leaves(e.node()))
                .collect(),
            IR::HStack { exprs, .. } => {
                let mut below = needed.clone();
                below.retain(|name| !exprs.iter().any(|e| e.output_name() == name));
                let used = exprs.iter().filter(|e| needed.contains(e.output_name()));
                below.extend(used.flat_map(|e| leaves(e.node())));
                below
            },
            IR::Join {
                input_left,
                input_right,
                options,
                ..
            } => {
                let JoinTypeOptionsIR::Equi {
                    on,
                    fused_predicate,
                } = &options.options
                else {
                    unreachable!()
                };
                let mut output = needed.clone();
                if let Some(predicate) = fused_predicate {
                    output.extend(leaves(predicate.node()));
                }
                let schema_left = ir_arena.get(*input_left).schema(ir_arena);
                let schema_right = ir_arena.get(*input_right).schema(ir_arena);
                let mut below: Names = if step.is_left {
                    output.retain(|name| schema_left.contains(name));
                    output
                } else {
                    let names =
                        join_right_output_to_input(&schema_left, &schema_right, options).ok()?;
                    output
                        .iter()
                        .filter_map(|name| names.get(name).cloned())
                        .collect()
                };
                let keys = on.iter().map(|(l, r)| if step.is_left { l } else { r });
                below.extend(keys.flat_map(|key| leaves(key.node())));
                below
            },
            _ => unreachable!(),
        };
        all.push(below);
    }
    Some(all)
}

/// The columns in `needed` in the order `original` has them, and the code.
fn project_with_code(
    input: Node,
    original: Node,
    needed: &Names,
    code: &PlSmallStr,
    ir_arena: &mut Arena<IR>,
) -> Option<Node> {
    let original = ir_arena.get(original).schema(ir_arena).into_owned();
    let mut columns: Schema = original
        .iter()
        .filter(|(name, _)| needed.contains(*name))
        .map(|(name, dtype)| (name.clone(), dtype.clone()))
        .collect();
    columns.with_column(code.clone(), IDX_DTYPE);
    Some(ir_arena.add(IR::SimpleProjection {
        input,
        columns: Arc::new(columns),
    }))
}

/// The steps of `path` over `input`, which has the code in place of the columns that are not
/// needed. `None` if a column that is read gets another name, as a column of the other side of a
/// join may when the one it shares its name with is gone.
fn rebuild_path(
    mut input: Node,
    path: &[Step],
    needed: &[Names],
    code: &PlSmallStr,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
) -> Option<Node> {
    for (step, needed) in path.iter().zip(needed).rev() {
        let is_needed = |e: &ExprIR| needed.contains(e.output_name());
        let mut read = needed.clone();
        input = match ir_arena.get(step.node).clone() {
            IR::Cache { .. } => input,
            IR::SimpleProjection { .. } => {
                project_with_code(input, step.node, needed, code, ir_arena)?
            },
            IR::Filter { predicate, .. } => ir_arena.add(IR::Filter { input, predicate }),
            IR::Select {
                mut expr, options, ..
            } => {
                expr.retain(is_needed);
                expr.push(column(code, expr_arena));
                IRBuilder::new(input, expr_arena, ir_arena)
                    .project(expr, options)
                    .node()
            },
            IR::HStack {
                mut exprs, options, ..
            } => {
                exprs.retain(is_needed);
                IRBuilder::new(input, expr_arena, ir_arena)
                    .with_columns(exprs, options)
                    .node()
            },
            IR::Join {
                input_left,
                input_right,
                options,
                ..
            } => {
                let (input_left, input_right) = if step.is_left {
                    (input, input_right)
                } else {
                    (input_left, input)
                };
                let schema_left = ir_arena.get(input_left).schema(ir_arena).into_owned();
                let schema_right = ir_arena.get(input_right).schema(ir_arena).into_owned();
                let schema = det_join_schema(&schema_left, &schema_right, &options).ok()?;
                if let JoinTypeOptionsIR::Equi {
                    fused_predicate: Some(predicate),
                    ..
                } = &options.options
                {
                    read.extend(aexpr_to_leaf_names_iter(predicate.node(), expr_arena).cloned());
                }
                ir_arena.add(IR::Join {
                    input_left,
                    input_right,
                    schema,
                    options,
                })
            },
            _ => unreachable!(),
        };
        let schema = ir_arena.get(input).schema(ir_arena);
        let original = ir_arena.get(step.node).schema(ir_arena);
        if !schema.contains(code)
            || !read
                .iter()
                .all(|name| schema.get(name).is_some() && schema.get(name) == original.get(name))
        {
            return None;
        }
    }
    Some(input)
}
