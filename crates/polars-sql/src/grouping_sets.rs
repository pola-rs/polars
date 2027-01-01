//! `GROUP BY GROUPING SETS / ROLLUP / CUBE` lowered to a `UNION ALL` of ordinary
//! aggregations over one shared input, plus the `GROUPING()` metadata that goes with it.
use std::cmp::Reverse;
use std::sync::Arc;

use polars_core::prelude::*;
use polars_lazy::prelude::*;
use polars_plan::plans::typed_lit;
use polars_plan::plans::visitor::{RewriteRecursion, RewritingVisitor, TreeWalker};
use polars_plan::utils::has_expr;
use polars_utils::aliases::PlIndexSet;
use polars_utils::format_pl_smallstr;
use sqlparser::ast::Expr as SQLExpr;

use crate::context::strip_outer_alias;
use crate::subquery::is_elementwise_over;
use crate::{col, unique_column_name};

/// Cap on the number of grouping sets a single `GROUP BY` may expand to.
const MAX_GROUPING_SETS: usize = 4096;

/// Widest `GROUPING()` call whose bits fit an `Int64`.
pub(crate) const MAX_GROUPING_ARGS: usize = 63;

const PLACEHOLDER_PREFIX: &str = "__POLARS_GROUPING_";

/// Whether `name` is the placeholder column of a `GROUPING()` call.
pub(crate) fn is_grouping_placeholder(name: &str) -> bool {
    name.starts_with(PLACEHOLDER_PREFIX)
}

const GLOBAL_COUNT_COL: &str = "__POLARS_GSET_COUNT";

/// A `GROUPING(...)` call parsed in the current query block.
///
/// Its arguments are bound to the grouping keys once the `GROUP BY` clause is
/// known; until then the call is a reference to `placeholder`.
#[derive(Clone)]
pub(crate) struct GroupingCall {
    pub args: Vec<SQLExpr>,
    pub placeholder: PlSmallStr,
}

pub(crate) fn new_placeholder() -> PlSmallStr {
    format_pl_smallstr!("{}{}", PLACEHOLDER_PREFIX, unique_column_name())
}

/// Whether `expr` refers to any of the given `GROUPING()` placeholders.
pub(crate) fn contains_grouping_placeholder<'a>(
    expr: &Expr,
    placeholders: impl Iterator<Item = &'a PlSmallStr>,
) -> bool {
    let placeholders: Vec<&PlSmallStr> = placeholders.collect();
    has_expr(
        expr,
        |e| matches!(e, Expr::Column(name) if placeholders.contains(&name)),
    )
}

/// The `GROUP BY` items of a query with grouping sets, expanded into the distinct
/// key expressions they reference and the sets, given as indices into those keys.
pub(crate) struct ExpandedGroupBy {
    pub keys: Vec<SQLExpr>,
    pub sets: Vec<Vec<usize>>,
}

/// The alternative key lists a single `GROUP BY` item contributes, or `None` for a
/// plain expression (which every grouping set then includes).
fn grouping_item_alternatives(item: &SQLExpr) -> PolarsResult<Option<Vec<Vec<SQLExpr>>>> {
    let flatten =
        |groups: &[Vec<SQLExpr>]| -> Vec<SQLExpr> { groups.iter().flatten().cloned().collect() };
    Ok(Some(match item {
        // ROLLUP(a, b, c) => (a,b,c), (a,b), (a), ()
        SQLExpr::Rollup(groups) => (0..=groups.len())
            .rev()
            .map(|n| flatten(&groups[..n]))
            .collect(),
        // CUBE(a, b, c) => every subset of (a, b, c)
        SQLExpr::Cube(groups) => {
            let n = groups.len();
            polars_ensure!(
                n < usize::BITS as usize && (1usize << n) <= MAX_GROUPING_SETS,
                SQLInterface: "CUBE with {} grouping expressions exceeds the {} grouping set limit", n, MAX_GROUPING_SETS
            );
            (0..(1usize << n))
                .rev()
                .map(|mask| {
                    (0..n)
                        .filter(|i| (mask >> i) & 1 == 1)
                        .flat_map(|i| groups[i].iter().cloned())
                        .collect()
                })
                .collect()
        },
        SQLExpr::GroupingSets(sets) => sets.clone(),
        // `GROUP BY ()`
        SQLExpr::Tuple(items) if items.is_empty() => vec![vec![]],
        _ => return Ok(None),
    }))
}

/// Expand a `GROUP BY` item list; `None` when it holds no grouping-set construct
/// and can be grouped directly. Multiple items combine as a Cartesian product.
pub(crate) fn expand_grouping_sets(items: &[SQLExpr]) -> PolarsResult<Option<ExpandedGroupBy>> {
    let alternatives = items
        .iter()
        .map(grouping_item_alternatives)
        .collect::<PolarsResult<Vec<_>>>()?;
    if alternatives.iter().all(Option::is_none) {
        return Ok(None);
    }

    let mut keys: PlIndexSet<SQLExpr> = PlIndexSet::default();
    let mut sets: Vec<Vec<usize>> = vec![Vec::new()];
    for (item, alts) in items.iter().zip(alternatives) {
        let alts = alts.unwrap_or_else(|| vec![vec![item.clone()]]);
        let n_expanded = sets
            .len()
            .checked_mul(alts.len())
            .filter(|n| *n <= MAX_GROUPING_SETS);
        let Some(n_expanded) = n_expanded else {
            polars_bail!(SQLInterface: "GROUP BY expands to more than {} grouping sets", MAX_GROUPING_SETS);
        };
        let mut expanded = Vec::with_capacity(n_expanded);
        for base in &sets {
            for alt in &alts {
                let mut set = base.clone();
                for e in alt {
                    let (idx, _) = keys.insert_full(e.clone());
                    if !set.contains(&idx) {
                        set.push(idx);
                    }
                }
                expanded.push(set);
            }
        }
        sets = expanded;
    }
    Ok(Some(ExpandedGroupBy {
        keys: keys.into_iter().collect(),
        sets,
    }))
}

/// Merge keys that resolved to the same expression, remapping the sets onto the
/// canonical key list.
pub(crate) fn canonicalize_keys(
    resolved: Vec<Expr>,
    sets: Vec<Vec<usize>>,
) -> (Vec<Expr>, Vec<Vec<usize>>) {
    let mut keys: Vec<Expr> = Vec::with_capacity(resolved.len());
    let mut stripped: Vec<Expr> = Vec::with_capacity(resolved.len());
    let mut remap = Vec::with_capacity(resolved.len());
    for key in resolved {
        let s = strip_outer_alias(&key);
        let idx = stripped.iter().position(|k| *k == s).unwrap_or_else(|| {
            keys.push(key);
            stripped.push(s);
            keys.len() - 1
        });
        remap.push(idx);
    }
    let sets = sets
        .into_iter()
        .map(|set| {
            let mut out: Vec<usize> = Vec::with_capacity(set.len());
            for i in set {
                if !out.contains(&remap[i]) {
                    out.push(remap[i]);
                }
            }
            out
        })
        .collect();
    (keys, sets)
}

/// Everything the aggregation stage needs to know about a grouping-sets query.
pub(crate) struct GroupingSets {
    /// Canonical key expressions, as handed to `group_by`.
    keys: Vec<Expr>,
    /// The keys without their output alias, for matching by expression.
    stripped_keys: Vec<Expr>,
    /// One entry per grouping-set occurrence, holding the active canonical keys.
    sets: Vec<Vec<usize>>,
    /// Each `GROUPING()` placeholder with the canonical keys of its arguments.
    calls: Vec<(PlSmallStr, Vec<usize>)>,
}

impl GroupingSets {
    /// Bind every parsed `GROUPING()` call to the canonical keys.
    pub(crate) fn new(
        keys: Vec<Expr>,
        sets: Vec<Vec<usize>>,
        calls: &[GroupingCall],
        resolved_args: Vec<Vec<Expr>>,
    ) -> PolarsResult<Self> {
        let stripped_keys: Vec<Expr> = keys.iter().map(strip_outer_alias).collect();
        let calls = calls
            .iter()
            .zip(resolved_args)
            .map(|(call, args)| {
                let indices = args
                    .iter()
                    .zip(&call.args)
                    .map(|(arg, sql_arg)| {
                        let arg = strip_outer_alias(arg);
                        stripped_keys.iter().position(|k| *k == arg).ok_or_else(|| {
                            polars_err!(SQLSyntax: "GROUPING() argument '{}' does not appear in the GROUP BY clause", sql_arg)
                        })
                    })
                    .collect::<PolarsResult<Vec<_>>>()?;
                Ok((call.placeholder.clone(), indices))
            })
            .collect::<PolarsResult<Vec<_>>>()?;
        Ok(Self {
            keys,
            stripped_keys,
            sets,
            calls,
        })
    }

    pub(crate) fn placeholders(&self) -> impl Iterator<Item = &PlSmallStr> {
        self.calls.iter().map(|(name, _)| name)
    }

    pub(crate) fn contains_placeholder(&self, expr: &Expr) -> bool {
        contains_grouping_placeholder(expr, self.placeholders())
    }

    /// The computed and renamed keys, each with the name of the column that holds its grouped
    /// values.
    pub(crate) fn stored_keys(&self, key_schema: &Schema) -> Vec<(Expr, PlSmallStr)> {
        self.stripped_keys
            .iter()
            .zip(key_schema.iter_names())
            .filter(|(key, name)| !matches!(key, Expr::Column(column) if column == *name))
            .map(|(key, name)| (key.clone(), name.clone()))
            .collect()
    }

    /// Whether a set omits a key, which is NULL in its rows.
    pub(crate) fn omits_keys(&self) -> bool {
        self.sets.iter().any(|set| set.len() < self.keys.len())
    }

    /// The keys that are input columns, each with the name of the column that holds its grouped
    /// values.
    pub(crate) fn column_keys<'a>(
        &'a self,
        key_schema: &'a Schema,
    ) -> impl Iterator<Item = (&'a PlSmallStr, &'a PlSmallStr)> {
        self.stripped_keys
            .iter()
            .zip(key_schema.iter_names())
            .filter_map(|(mut key, name)| {
                // A SELECT alias of a column that has the name of another one is a nested alias.
                while let Expr::Alias(inner, _) = key {
                    key = inner;
                }
                match key {
                    Expr::Column(column) => Some((column, name)),
                    _ => None,
                }
            })
    }

    /// Whether `expr` is a key.
    pub(crate) fn is_key(&self, expr: &Expr) -> bool {
        self.stripped_keys.contains(expr)
    }

    /// The `GROUPING()` bits of a call within one set: an argument the set omits
    /// contributes a set bit, the last argument being the least significant.
    fn call_value(set: &[usize], args: &[usize]) -> i64 {
        args.iter()
            .fold(0i64, |acc, i| (acc << 1) | i64::from(!set.contains(i)))
    }

    /// The sets by falling number of keys, each with the set its rows can be aggregated from: the
    /// smallest earlier one that has all its keys.
    fn cascade(&self) -> Vec<(usize, Option<usize>)> {
        let mut order: Vec<usize> = (0..self.sets.len()).collect();
        order.sort_by_key(|i| Reverse(self.sets[*i].len()));
        (0..order.len())
            .map(|at| {
                let set = &self.sets[order[at]];
                let parents = order[..at].iter().copied();
                let parent = parents
                    .filter(|p| set.iter().all(|key| self.sets[*p].contains(key)))
                    .min_by_key(|p| self.sets[*p].len());
                (order[at], parent)
            })
            .collect()
    }

    /// Run the ordinary aggregation once per grouping set over one shared input and
    /// concatenate the branches onto a common schema of canonical keys (NULL where a
    /// set omits them), aggregate outputs and `GROUPING()` values. A set is aggregated from the
    /// rows of a larger one if the aggregates can be, unless `having` filters on the keys, as such
    /// a filter is pushed down to the input of each set.
    pub(crate) fn aggregate(
        &self,
        lf: LazyFrame,
        schema: &Schema,
        key_schema: &Schema,
        aggs: &[Expr],
        agg_names: &[PlSmallStr],
        having: Option<&Expr>,
    ) -> PolarsResult<LazyFrame> {
        // Compute non-column keys once, before the input is shared.
        let mut prepared = Vec::new();
        let group_keys: Vec<Expr> = self
            .keys
            .iter()
            .zip(&self.stripped_keys)
            .zip(key_schema.iter_names())
            .map(|((key, inner), name)| {
                if matches!(inner, Expr::Column(_)) {
                    key.clone()
                } else {
                    let hidden = unique_column_name();
                    prepared.push(inner.clone().alias(hidden.clone()));
                    col(hidden).alias(name.clone())
                }
            })
            .collect();
        let lf = if prepared.is_empty() {
            lf
        } else {
            lf.with_columns(prepared)
        };

        // With neither keys nor aggregates only a row count can carry the height.
        let need_count = key_schema.is_empty() && agg_names.is_empty();

        let mut cascade = self.cascade();
        let filters_keys = having.is_some_and(|having| {
            has_expr(
                having,
                |e| matches!(e, Expr::Column(name) if key_schema.contains(name)),
            )
        });
        let steps = if !filters_keys && cascade.iter().any(|(_, parent)| parent.is_some()) {
            AggregateSteps::new(aggs, agg_names, schema)
        } else {
            None
        };
        if steps.is_none() {
            cascade = (0..self.sets.len()).map(|i| (i, None)).collect();
        }
        let (first, last) = match &steps {
            Some(steps) => (steps.partial.as_slice(), steps.finish.as_slice()),
            None => (aggs, [].as_slice()),
        };
        let num_from_input = cascade.iter().filter(|(_, p)| p.is_none()).count();
        let shared = if num_from_input > 1 { lf.cache() } else { lf };

        let mut grouped: Vec<Option<LazyFrame>> = vec![None; self.sets.len()];
        for (i, parent) in &cascade {
            let set = &self.sets[*i];
            let (input, aggs) = match parent {
                Some(parent) => (
                    grouped[*parent].clone().unwrap(),
                    steps.as_ref().unwrap().merge.as_slice(),
                ),
                None => (shared.clone(), first),
            };
            let frame = if set.is_empty() {
                let mut global_aggs = aggs.to_vec();
                if global_aggs.is_empty() {
                    global_aggs.push(len().alias(GLOBAL_COUNT_COL));
                }
                input.select(global_aggs)
            } else {
                let keys: Vec<Expr> = set
                    .iter()
                    .map(|&k| match parent {
                        Some(_) => col(key_schema.get_at_index(k).unwrap().0.clone()),
                        None => group_keys[k].clone(),
                    })
                    .collect();
                input.group_by(keys).agg(aggs)
            };
            let is_parent = cascade.iter().any(|(_, parent)| *parent == Some(*i));
            grouped[*i] = Some(if is_parent { frame.cache() } else { frame });
        }

        let branches = self
            .sets
            .iter()
            .zip(grouped)
            .map(|(set, branch)| {
                let branch = branch.unwrap();
                let mut out: Vec<Expr> =
                    Vec::with_capacity(key_schema.len() + agg_names.len() + self.calls.len() + 1);
                for (i, (name, dtype)) in key_schema.iter().enumerate() {
                    out.push(if set.contains(&i) {
                        col(name.clone())
                    } else {
                        Scalar::null(dtype.clone()).lit().alias(name.clone())
                    });
                }
                if steps.is_some() {
                    out.extend_from_slice(last);
                } else {
                    out.extend(agg_names.iter().map(|n| col(n.clone())));
                }
                out.extend(self.calls.iter().map(|(placeholder, args)| {
                    typed_lit(Self::call_value(set, args)).alias(placeholder.clone())
                }));
                if need_count {
                    out.push(col(GLOBAL_COUNT_COL));
                }
                branch.select(out)
            })
            .collect::<Vec<_>>();

        if branches.len() == 1 {
            Ok(branches.into_iter().next().unwrap())
        } else {
            concat(
                branches,
                UnionArgs {
                    maintain_order: false,
                    ..Default::default()
                },
            )
        }
    }
}

/// Aggregates split into steps, so that the groups of fewer keys can be computed from the groups
/// of more keys.
struct AggregateSteps {
    /// Aggregates of the input rows.
    partial: Vec<Expr>,
    /// The same aggregates from those of smaller groups.
    merge: Vec<Expr>,
    /// The original aggregates from the partial ones.
    finish: Vec<Expr>,
}

impl AggregateSteps {
    /// `None` if an aggregate can't be split, or only with another result.
    fn new(aggs: &[Expr], names: &[PlSmallStr], schema: &Schema) -> Option<Self> {
        let mut splitter = AggregateSplitter {
            schema,
            partials: Vec::new(),
            merge: Vec::new(),
        };
        let finish = aggs
            .iter()
            .zip(names)
            .map(|(agg, name)| {
                let finish = agg.clone().rewrite(&mut splitter, &mut ()).ok()?;
                Some(strip_outer_alias(&finish).alias(name.clone()))
            })
            .collect::<Option<Vec<_>>>()?;
        let partial: Vec<Expr> = splitter
            .partials
            .into_iter()
            .map(|(expr, name)| expr.alias(name))
            .collect();
        let partial_schema = partial
            .iter()
            .map(|e| e.to_field(schema))
            .collect::<PolarsResult<Schema>>()
            .ok()?;
        let same_dtype = |a: &Expr, a_schema, b: &Expr, b_schema| {
            let dtype = |e: &Expr, schema| e.to_field(schema).ok().map(|f| f.dtype);
            dtype(a, a_schema).is_some_and(|a| dtype(b, b_schema) == Some(a))
        };
        let merge = splitter.merge;
        let merges = partial.iter().zip(&merge);
        let splits = merges
            .into_iter()
            .all(|(a, b)| same_dtype(a, schema, b, &partial_schema))
            && aggs.iter().zip(&finish).all(|(agg, finish)| {
                is_elementwise_over(finish, &partial_schema)
                    && same_dtype(agg, schema, finish, &partial_schema)
            });
        splits.then_some(Self {
            partial,
            merge,
            finish,
        })
    }
}

/// Replaces each aggregate in an expression by what it is in terms of the partial aggregates.
struct AggregateSplitter<'a> {
    schema: &'a Schema,
    partials: Vec<(Expr, PlSmallStr)>,
    merge: Vec<Expr>,
}

impl AggregateSplitter<'_> {
    /// The column of the partial aggregate `expr`, which `merge` merges.
    fn partial(&mut self, expr: Expr, merge: impl Fn(Expr) -> Expr) -> Expr {
        // Literals 0.0 and -0.0 are equal.
        let has_float = has_expr(&expr, |e| {
            matches!(e, Expr::Literal(lv) if {
                let dtype = lv.get_datatype();
                dtype.is_float() || dtype.is_nested()
            })
        });
        if let Some((_, name)) = self.partials.iter().find(|(e, _)| *e == expr)
            && !has_float
        {
            return col(name.clone());
        }
        let name = unique_column_name();
        self.merge
            .push(merge(col(name.clone())).alias(name.clone()));
        self.partials.push((expr, name.clone()));
        col(name)
    }

    /// A count, which is wider until the end so that the sums of counts don't wrap.
    fn count(&mut self, count: Expr) -> Expr {
        self.partial(count.cast(DataType::Int64), Expr::sum)
    }

    /// Whether `expr` compares the number of rows or values with a literal.
    fn is_count_comparison(&self, expr: &Expr) -> bool {
        let Expr::BinaryExpr { left, op, right } = expr else {
            return false;
        };
        let is_count = match left.as_ref() {
            Expr::Len => true,
            Expr::Agg(AggExpr::Count { input, .. }) => self.reads_column(input),
            _ => false,
        };
        is_count && op.is_comparison() && matches!(right.as_ref(), Expr::Literal(_))
    }

    /// Whether `expr` has a value per input row that depends on the row.
    fn reads_column(&self, expr: &Expr) -> bool {
        self.reads_rows(expr) && has_expr(expr, |e| matches!(e, Expr::Column(_)))
    }

    /// Whether `expr` has a value per input row, or per row that a filter keeps.
    fn reads_rows(&self, expr: &Expr) -> bool {
        match expr {
            Expr::Filter { input, by } => {
                is_elementwise_over(input, self.schema) && is_elementwise_over(by, self.schema)
            },
            expr => is_elementwise_over(expr, self.schema),
        }
    }

    fn split(&mut self, agg: &Expr) -> Option<Expr> {
        let Expr::Agg(
            AggExpr::Sum(input)
            | AggExpr::Mean(input)
            | AggExpr::Min { input, .. }
            | AggExpr::Max { input, .. }
            | AggExpr::Count { input, .. },
        ) = agg
        else {
            return matches!(agg, Expr::Len).then(|| self.count(len()).strict_cast(IDX_DTYPE));
        };
        if !self.reads_rows(input) {
            return None;
        }
        if !self.reads_column(input) {
            // A constant is aggregated as one value, whatever the rows of the group.
            return match agg {
                Expr::Agg(AggExpr::Sum(_) | AggExpr::Min { .. } | AggExpr::Max { .. }) => {
                    let dtype = agg.to_field(self.schema).ok()?.dtype;
                    // The sum of -0.0 is 0.0.
                    if matches!(agg, Expr::Agg(AggExpr::Sum(_))) && dtype.is_float() {
                        return None;
                    }
                    Some(input.as_ref().clone().cast(dtype))
                },
                _ => None,
            };
        }
        Some(match agg {
            Expr::Agg(AggExpr::Min { .. }) => self.partial(agg.clone(), Expr::min),
            Expr::Agg(AggExpr::Max { .. }) => self.partial(agg.clone(), Expr::max),
            Expr::Agg(AggExpr::Mean(_)) => {
                let values = input.as_ref().clone();
                let values = match values.to_field(self.schema).ok()?.dtype() {
                    DataType::Float64 => values,
                    DataType::Int8
                    | DataType::Int16
                    | DataType::Int32
                    | DataType::Int64
                    | DataType::UInt8
                    | DataType::UInt16
                    | DataType::UInt32
                    | DataType::UInt64
                    | DataType::Float32 => values.cast(DataType::Float64),
                    _ => return None,
                };
                let dtype = agg.to_field(self.schema).ok()?.dtype;
                let count = self.count(input.as_ref().clone().count());
                let sum = self.partial(values.sum(), Expr::sum);
                let mean = sum / count.clone().cast(DataType::Float64);
                when(count.gt(lit(0)))
                    .then(mean.cast(dtype.clone()))
                    .otherwise(Scalar::null(dtype).lit())
            },
            Expr::Agg(AggExpr::Count { .. }) => self.count(agg.clone()).strict_cast(IDX_DTYPE),
            Expr::Agg(AggExpr::Sum(_)) => match agg.to_field(self.schema).ok()?.dtype {
                _ if input.to_field(self.schema).ok()?.dtype.is_bool() => {
                    self.count(agg.clone()).strict_cast(IDX_DTYPE)
                },
                // The sum of every step would round.
                dtype @ (DataType::Float16 | DataType::Float32) => {
                    let values = input.as_ref().clone().cast(DataType::Float64);
                    self.partial(values.sum(), Expr::sum).cast(dtype)
                },
                _ => self.partial(agg.clone(), Expr::sum),
            },
            _ => self.partial(agg.clone(), Expr::sum),
        })
    }
}

impl RewritingVisitor for AggregateSplitter<'_> {
    type Node = Expr;
    type Arena = ();

    fn pre_visit(&mut self, node: &Expr, _: &mut ()) -> PolarsResult<RewriteRecursion> {
        Ok(match node {
            Expr::Agg(_) | Expr::Len => RewriteRecursion::MutateAndStop,
            node if self.is_count_comparison(node) => RewriteRecursion::MutateAndStop,
            _ => RewriteRecursion::NoMutateAndContinue,
        })
    }

    fn mutate(&mut self, node: Expr, _: &mut ()) -> PolarsResult<Expr> {
        if let Expr::BinaryExpr { left, op, right } = node {
            let count = self.count(Arc::unwrap_or_clone(left));
            return Ok(binary_expr(count, op, Arc::unwrap_or_clone(right)));
        }
        self.split(&node)
            .ok_or_else(|| polars_err!(ComputeError: "the aggregate can't be split"))
    }
}

/// Point computed group keys in a post-aggregation expression at the columns holding
/// their grouped values. A key is matched as a whole before its children are visited,
/// and aggregate arguments keep reading the original input.
pub(crate) fn bind_stored_keys(expr: Expr, keys: &[(Expr, PlSmallStr)]) -> Expr {
    struct Binder<'a> {
        keys: &'a [(Expr, PlSmallStr)],
    }
    impl RewritingVisitor for Binder<'_> {
        type Node = Expr;
        type Arena = ();

        fn pre_visit(&mut self, node: &Expr, _: &mut ()) -> PolarsResult<RewriteRecursion> {
            Ok(match node {
                Expr::Agg(_) | Expr::Len => RewriteRecursion::Stop,
                _ if self.keys.iter().any(|(k, _)| k == node) => RewriteRecursion::MutateAndStop,
                _ => RewriteRecursion::NoMutateAndContinue,
            })
        }

        fn mutate(&mut self, node: Expr, _: &mut ()) -> PolarsResult<Expr> {
            let (_, name) = self.keys.iter().find(|(k, _)| *k == node).unwrap();
            Ok(col(name.clone()))
        }
    }
    if keys.is_empty() {
        return expr;
    }
    expr.rewrite(&mut Binder { keys }, &mut ()).unwrap()
}
