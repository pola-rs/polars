//! This module creates predicates that can skip record batches of rows based on statistics about
//! that record batch.

use std::borrow::Cow;

#[cfg(feature = "is_in")]
use polars_core::prelude::Series;
use polars_core::prelude::{AnyValue, DataType, Scalar};
use polars_core::schema::Schema;
use polars_utils::aliases::PlIndexMap;
use polars_utils::arena::{Arena, Node};
use polars_utils::format_pl_smallstr;
use polars_utils::pl_str::PlSmallStr;

#[cfg(feature = "dtype-struct")]
use super::super::IRStructFunction;
use super::super::evaluate::constant_evaluate;
use super::super::{AExpr, IRBooleanFunction, IRFunctionExpr, LiteralValue, Operator};
use crate::plans::aexpr::builder::IntoAExprBuilder;
use crate::plans::expr_ir::ExprIR;
#[cfg(feature = "is_in")]
use crate::plans::predicates::try_extract_is_in_haystack;
use crate::plans::{
    AExprBuilder, OrderKeeping, ToFieldContext, aexpr_to_leaf_names_iter, is_scalar_ae,
    is_single_literal_ae, null_unless, order_keeping_column, rename_columns,
};

/// A resolved reference to a (possibly nested) statistics target: a top-level column,
/// optionally followed by a struct-field path.
///
/// The skip-batch statistics frame carries `<col>_min` / `<col>_max` / `<col>_nc` columns
/// whose shape mirrors the data column. A struct field `s.a` is therefore read out of the
/// struct-typed statistics column as `col("s_min").struct.field("a")` (and likewise for
/// `_max` / `_nc`), letting the existing scalar handlers prune on an individual field even
/// when sibling fields vary.
#[derive(Clone)]
struct StatTarget {
    col: PlSmallStr,
    /// Field path into a struct column, outermost first. Empty for a whole column.
    #[cfg_attr(not(feature = "dtype-struct"), allow(dead_code))]
    path: Vec<PlSmallStr>,
    /// An order-keeping expression of `col` to take the statistics of instead, and its dtype.
    order_keeping: Option<(Node, OrderKeeping, DataType)>,
}

impl StatTarget {
    /// Build the `<col>_<suffix>` statistics accessor, indexing into the struct field path.
    fn stat(&self, suffix: &str, arena: &mut Arena<AExpr>) -> AExprBuilder {
        #[allow(unused_mut)]
        let mut b = AExprBuilder::new_from_node(
            arena.add(AExpr::Column(format_pl_smallstr!("{}_{suffix}", self.col))),
        );
        #[cfg(feature = "dtype-struct")]
        {
            for field in &self.path {
                b = struct_field(b, field.clone(), arena);
            }
        }
        b
    }

    fn min(&self, arena: &mut Arena<AExpr>) -> AExprBuilder {
        self.min_or_max(true, arena)
    }
    fn max(&self, arena: &mut Arena<AExpr>) -> AExprBuilder {
        self.min_or_max(false, arena)
    }
    fn min_or_max(&self, min: bool, arena: &mut Arena<AExpr>) -> AExprBuilder {
        let Some((expr, order_keeping, dtype)) = &self.order_keeping else {
            return self.stat(if min { "min" } else { "max" }, arena);
        };
        let suffix = if min == order_keeping.increasing {
            "min"
        } else {
            "max"
        };
        let stat_names = PlIndexMap::from_iter([(
            self.col.clone(),
            format_pl_smallstr!("{}_{suffix}", self.col),
        )]);
        let bound = rename_columns(*expr, arena, &stat_names);
        // The expression keeps the order of the values between `min` and `max` only if it overflows
        // for neither. Otherwise the bound is null, which leaves it unknown.
        let [col_min, col_max] = ["min", "max"]
            .map(|suffix| arena.add(AExpr::Column(format_pl_smallstr!("{}_{suffix}", self.col))));
        let Some(in_range) = order_keeping.in_safe_range(col_min, col_max, arena) else {
            return AExprBuilder::new_from_node(bound);
        };
        AExprBuilder::new_from_node(null_unless(in_range, bound, dtype, arena))
    }
    fn null_count(&self, arena: &mut Arena<AExpr>) -> AExprBuilder {
        self.stat("nc", arena)
    }
    fn nan_count(&self, arena: &mut Arena<AExpr>) -> AExprBuilder {
        self.stat("nan", arena)
    }
}

#[cfg(feature = "dtype-struct")]
fn struct_field(base: AExprBuilder, name: PlSmallStr, arena: &mut Arena<AExpr>) -> AExprBuilder {
    AExprBuilder::function(
        vec![ExprIR::from_node(base.node(), arena)],
        IRFunctionExpr::StructExpr(IRStructFunction::FieldByName(name)),
        arena,
    )
}

/// Resolve a `col(..)`, chained `col(..).struct.field(..)` or order-keeping expression of a
/// column to a [`StatTarget`]. Returns `None` for anything else.
fn resolve_stat_target(e: Node, arena: &Arena<AExpr>, schema: &Schema) -> Option<StatTarget> {
    match arena.get(e) {
        AExpr::Column(c) => Some(StatTarget {
            col: c.clone(),
            path: Vec::new(),
            order_keeping: None,
        }),
        #[cfg(feature = "dtype-struct")]
        AExpr::Function {
            input,
            function: IRFunctionExpr::StructExpr(IRStructFunction::FieldByName(name)),
            ..
        } if input.len() == 1 => {
            let mut inner = resolve_stat_target(input[0].node(), arena, schema)?;
            inner.path.push(name.clone());
            Some(inner)
        },
        _ => {
            let order_keeping = order_keeping_column(e, arena, schema)?;
            let dtype = arena
                .get(e)
                .to_dtype(&ToFieldContext::new(arena, schema))
                .ok()?;
            Some(StatTarget {
                col: order_keeping.column.clone(),
                path: Vec::new(),
                order_keeping: Some((e, order_keeping, dtype)),
            })
        },
    }
}

/// The leaf dtype a [`StatTarget`] points at, walking the struct-field path through `schema`.
fn target_leaf_dtype<'a>(target: &StatTarget, schema: &'a Schema) -> Option<&'a DataType> {
    #[allow(unused_mut)]
    let mut dtype = schema.get(&target.col)?;
    #[cfg(feature = "dtype-struct")]
    {
        for field in &target.path {
            let DataType::Struct(fields) = dtype else {
                return None;
            };
            dtype = fields.get(field)?;
        }
    }
    Some(dtype)
}

/// Collect every scalar leaf reachable from `base` under a struct `dtype`. Used to express
/// whole-struct null tests as a conjunction over the per-field null counts.
#[cfg(feature = "dtype-struct")]
fn struct_leaf_targets(base: &StatTarget, dtype: &DataType, out: &mut Vec<StatTarget>) {
    match dtype {
        DataType::Struct(fields) => {
            for f in fields.iter_field_refs() {
                let mut child = base.clone();
                child.path.push(f.name().clone());
                struct_leaf_targets(&child, f.dtype(), out);
            }
        },
        _ => out.push(base.clone()),
    }
}

/// Like `get_binary_expr_col_and_lv`, but resolving the column side to a [`StatTarget`] so a
/// `struct.field(..)` comparison is recognised too.
#[allow(clippy::type_complexity)]
fn get_binary_expr_target_and_lv<'a>(
    left: Node,
    right: Node,
    arena: &'a Arena<AExpr>,
    schema: &Schema,
) -> Option<((StatTarget, Node), (Option<Cow<'a, LiteralValue>>, Node))> {
    match (
        resolve_stat_target(left, arena, schema),
        resolve_stat_target(right, arena, schema),
        constant_evaluate(left, arena, schema, 0),
        constant_evaluate(right, arena, schema, 0),
    ) {
        (Some(target), _, _, Some(lv)) => Some(((target, left), (lv, right))),
        (_, Some(target), Some(lv), _) => Some(((target, right), (lv, left))),
        _ => None,
    }
}

/// Return a new boolean expression determines whether a batch can be skipped based on min, max and
/// null count statistics.
///
/// This is conservative and may return `None` or `false` when an expression is not yet supported.
///
/// To evaluate, the expression it is given all the original column appended with `_min` and
/// `_max`. The `min` or `max` cannot be null and when they are null it is assumed they are not
/// known.
pub fn aexpr_to_skip_batch_predicate(
    e: Node,
    expr_arena: &mut Arena<AExpr>,
    schema: &Schema,
) -> Option<Node> {
    aexpr_to_skip_batch_predicate_rec(e, expr_arena, schema, 0)
}

/// Whether min/max statistics are usable for the given dtype, operator, and literal.
///
/// Rejects nested, null, and categorical types. For floats, Parquet stats exclude NaN
/// but data may contain it. Since NaN is largest under TotalOrd, `col < x` is safe
/// (NaN never matches) and so is `col > NaN` (nothing matches), but `col > x` and
/// `col >= x` match NaN, so the caller only skips a batch whose `nan_count` is 0.
fn can_use_min_max_stats(
    dtype: &DataType,
    op: Option<&Operator>,
    lv: Option<&LiteralValue>,
) -> bool {
    if dtype.is_nested() || dtype.is_null() || dtype.is_categorical() {
        return false;
    }

    if !dtype.is_float() {
        return true;
    }

    let lv_is_nan = lv.is_some_and(|lv| lv.is_nan());

    use Operator as O;
    match op {
        Some(O::Lt | O::LtEq) => true,
        None | Some(O::Eq | O::EqValidity) => !lv_is_nan && lv.is_some(),
        Some(O::Gt | O::GtEq) => true,
        _ => false,
    }
}

/// Whether a runtime key range may skip batches of a column with this dtype.
///
/// The range is compared against the batch's min/max with polars' ordering, so the
/// type must be one whose parquet statistics are ordered the same way. Floats are out
/// because the statistics leave out NaN; 128-bit integers because their statistics
/// are byte-wise.
pub(crate) fn supports_runtime_range(dtype: &DataType) -> bool {
    use DataType as D;
    match dtype {
        D::Boolean
        | D::UInt8
        | D::UInt16
        | D::UInt32
        | D::UInt64
        | D::Int8
        | D::Int16
        | D::Int32
        | D::Int64
        | D::String
        | D::Binary
        | D::Date
        | D::Datetime(..)
        | D::Duration(_)
        | D::Time => true,
        #[cfg(feature = "dtype-decimal")]
        D::Decimal(..) => true,
        _ => false,
    }
}

fn is_stat_defined(
    expr: impl IntoAExprBuilder,
    dtype: &DataType,
    arena: &mut Arena<AExpr>,
) -> AExprBuilder {
    let expr = expr.into_aexpr_builder();
    let mut result = expr.is_not_null(arena);
    if dtype.is_float() {
        let is_not_nan = expr.is_not_nan(arena);
        result = result.and(is_not_nan, arena);
    }
    result
}

/// `AND_i (min > Bi || max < Bi)` over the non-null `needles` Bi, or `None` if there are too
/// many needles to compare one by one and they cannot be searched instead.
#[cfg(feature = "is_in")]
fn no_needle_in_range(
    needles: Series,
    dtype: &DataType,
    min: AExprBuilder,
    max: AExprBuilder,
    min_is_defined: AExprBuilder,
    max_is_defined: AExprBuilder,
    arena: &mut Arena<AExpr>,
) -> Option<AExprBuilder> {
    const LIST_ITEM_LIMIT: usize = 100;

    #[cfg(feature = "search_sorted")]
    // Float needles are free of NaN, which their statistics leave out.
    if !needles.is_empty() && (supports_runtime_range(dtype) || dtype.is_float()) {
        use polars_core::prelude::SortOptions;

        use crate::dsl::SpecialEq;
        use crate::prelude::SearchSortedSide;

        let needles = needles.sort(SortOptions::default()).ok()?;

        // `below` and `above` skip when only one statistic is known.
        let last = AExprBuilder::lit_scalar(needles.last(), arena);
        let first = AExprBuilder::lit_scalar(needles.first(), arena);
        let below = min_is_defined.and(min.gt(last, arena), arena);
        let above = max_is_defined.and(max.lt(first, arena), arena);

        // No needle lies in [min, max] iff as many needles are below min as are up to max.
        let needles = AExprBuilder::lit(LiteralValue::Series(SpecialEq::new(needles)), arena);
        let mut search = |stat: AExprBuilder, side| {
            let input = vec![needles.expr_ir_unnamed(), stat.expr_ir_unnamed()];
            let function = IRFunctionExpr::SearchSorted {
                side,
                descending: false,
                returns_scalar: false,
            };
            AExprBuilder::function(input, function, arena)
        };
        let below_min = search(min, SearchSortedSide::Left);
        let up_to_max = search(max, SearchSortedSide::Right);
        let between = min_is_defined
            .and(max_is_defined, arena)
            .and(below_min.eq(up_to_max, arena), arena);

        return Some(below.or(above, arena).or(between, arena));
    }

    if needles.len() > LIST_ITEM_LIMIT {
        return None;
    }

    // Per-element AND. Empty list folds to `true` (AND identity); `is_in([])` is unconditionally
    // false.
    let init = AExprBuilder::lit_scalar(Scalar::from(true), arena);
    Some(needles.iter().fold(init, |acc, av| {
        let scalar = Scalar::new(dtype.clone(), av.into_static());
        let bi = AExprBuilder::lit_scalar(scalar, arena);
        let below = min_is_defined.and(min.gt(bi, arena), arena);
        let above = max_is_defined.and(max.lt(bi, arena), arena);
        acc.and(below.or(above, arena), arena)
    }))
}

#[recursive::recursive]
fn aexpr_to_skip_batch_predicate_rec(
    e: Node,
    arena: &mut Arena<AExpr>,
    schema: &Schema,
    depth: usize,
) -> Option<Node> {
    use Operator as O;

    macro_rules! rec {
        ($node:expr) => {{ aexpr_to_skip_batch_predicate_rec($node, arena, schema, depth + 1) }};
    }
    macro_rules! lv_cases {
        (
            $lv:expr, $lv_node:expr,
            null: $null_case:expr,
            not_null: $non_null_case:expr $(,)?
        ) => {{
            if let Some(lv) = $lv {
                if lv.is_null() {
                    $null_case
                } else {
                    $non_null_case
                }
            } else {
                let lv_node = AExprBuilder::new_from_node($lv_node);

                let lv_is_null = lv_node.has_nulls(arena);
                let lv_not_null = lv_node.has_no_nulls(arena);

                let null_case = lv_is_null.and($null_case, arena);
                let non_null_case = lv_not_null.and($non_null_case, arena);

                null_case.or(non_null_case, arena).node()
            }
        }};
    }
    macro_rules! col {
        (len) => {{ col!(PlSmallStr::from_static("len")) }};
        ($name:expr) => {{ AExprBuilder::new_from_node(arena.add(AExpr::Column($name))) }};
        (min: $name:expr) => {{ col!(format_pl_smallstr!("{}_min", $name)) }};
        (max: $name:expr) => {{ col!(format_pl_smallstr!("{}_max", $name)) }};
        (null_count: $name:expr) => {{ col!(format_pl_smallstr!("{}_nc", $name)) }};
    }
    macro_rules! lv {
        ($lv:expr) => {{ AExprBuilder::lit_scalar(Scalar::from($lv), arena) }};
        (idx: $lv:expr) => {{ AExprBuilder::lit_scalar(Scalar::new_idxsize($lv), arena) }};
    }

    let specialized = (|| {
        if let Some(Some(lv)) = constant_evaluate(e, arena, schema, 0) {
            if let Some(av) = lv.to_any_value() {
                return match av {
                    AnyValue::Null => Some(lv!(true).node()),
                    AnyValue::Boolean(b) => Some(lv!(!b).node()),
                    _ => None,
                };
            }
        }

        match arena.get(e) {
            AExpr::Element | AExpr::EvalColumn(_) => None,
            #[cfg(feature = "dtype-union")]
            AExpr::UnionMatchInput(_) => None,
            AExpr::Explode { .. } => None,
            AExpr::Column(_) => None,
            #[cfg(feature = "dtype-struct")]
            AExpr::StructField(_) => None,
            AExpr::Literal(_) => None,
            AExpr::BinaryExpr { left, op, right } => {
                let left = *left;
                let right = *right;

                match op {
                    O::Eq | O::EqValidity => {
                        let ((target, _), (lv, lv_node)) =
                            get_binary_expr_target_and_lv(left, right, arena, schema)?;
                        let dtype = target_leaf_dtype(&target, schema)?;

                        if !can_use_min_max_stats(dtype, Some(op), lv.as_deref()) {
                            return None;
                        }

                        let op = *op;

                        // col(A) == B -> {
                        //     null_count(A) == 0                              , if B.is_null(),
                        //     null_count(A) == LEN || min(A) > B || max(A) < B, if B.is_not_null(),
                        // }

                        Some(lv_cases!(
                            lv, lv_node,
                            null: {
                                if matches!(op, O::Eq) {
                                    lv!(false).node()
                                } else {
                                    let col_nc = target.null_count(arena);
                                    let idx_zero = lv!(idx: 0);
                                    col_nc.eq(idx_zero, arena).node()
                                }
                            },
                            not_null: {
                                let col_min = target.min(arena);
                                let col_max = target.max(arena);

                                let min_is_defined = is_stat_defined(col_min.node(), dtype, arena);
                                let max_is_defined = is_stat_defined(col_max.node(), dtype, arena);

                                let min_gt = col_min.gt(lv_node, arena);
                                let min_gt = min_gt.and(min_is_defined, arena);

                                let max_lt = col_max.lt(lv_node, arena);
                                let max_lt = max_lt.and(max_is_defined, arena);

                                let col_nc = target.null_count(arena);
                                let len = col!(len);
                                let all_nulls = col_nc.eq(len, arena);

                                all_nulls.or(min_gt, arena).or(max_lt, arena).node()
                            }
                        ))
                    },
                    O::NotEq | O::NotEqValidity => {
                        let ((target, _), (lv, lv_node)) =
                            get_binary_expr_target_and_lv(left, right, arena, schema)?;
                        let dtype = target_leaf_dtype(&target, schema)?;

                        if !can_use_min_max_stats(dtype, Some(op), lv.as_deref()) {
                            return None;
                        }

                        let op = *op;

                        // col(A) != B -> {
                        //     null_count(A) == LEN                            , if B.is_null(),
                        //     null_count(A) == 0 && min(A) == B && max(A) == B, if B.is_not_null(),
                        // }

                        Some(lv_cases!(
                            lv, lv_node,
                            null: {
                                if matches!(op, O::NotEq) {
                                    lv!(false).node()
                                } else {
                                    let col_nc = target.null_count(arena);
                                    let len = col!(len);
                                    col_nc.eq(len, arena).node()
                                }
                            },
                            not_null: {
                                let col_min = target.min(arena);
                                let col_max = target.max(arena);
                                let min_eq = col_min.eq(lv_node, arena);
                                let max_eq = col_max.eq(lv_node, arena);

                                let col_nc = target.null_count(arena);
                                let idx_zero = lv!(idx: 0);
                                let no_nulls = col_nc.eq(idx_zero, arena);

                                no_nulls.and(min_eq, arena).and(max_eq, arena).node()
                            }
                        ))
                    },
                    O::Lt | O::Gt | O::LtEq | O::GtEq => {
                        let ((target, col_node), (lv, lv_node)) =
                            get_binary_expr_target_and_lv(left, right, arena, schema)?;
                        let dtype = target_leaf_dtype(&target, schema)?;
                        let col_is_left = col_node == left;

                        let effective_op = if col_is_left {
                            *op
                        } else {
                            op.swap_operands().unwrap()
                        };
                        if !can_use_min_max_stats(dtype, Some(&effective_op), lv.as_deref()) {
                            return None;
                        }

                        let op = *op;
                        // `col > NaN` matches nothing, every other float `>`/`>=` may match NaN.
                        let nan_may_match = match effective_op {
                            O::GtEq => true,
                            O::Gt => !lv.as_deref().is_some_and(|lv| lv.is_nan()),
                            _ => false,
                        };
                        let lv_may_be_null = lv.is_none_or(|lv| lv.is_null());

                        // If B is null, this is always true.
                        //
                        // col(A) < B       ~       B > col(A)  ->
                        //     null_count(A) == LEN || min(A) >= B
                        //
                        // col(A) > B       ~       B < col(A)  ->
                        //     null_count(A) == LEN || max(A) <= B
                        //
                        // col(A) <= B      ~       B >= col(A) ->
                        //     null_count(A) == LEN || min(A) > B
                        //
                        // col(A) >= B      ~       B <= col(A) ->
                        //     null_count(A) == LEN || max(A) < B

                        let stat = match (op, col_is_left) {
                            (O::Lt | O::LtEq, true) | (O::Gt | O::GtEq, false) => target.min(arena),
                            (O::Lt | O::LtEq, false) | (O::Gt | O::GtEq, true) => target.max(arena),
                            _ => unreachable!(),
                        };
                        let cmp_op = match (op, col_is_left) {
                            (O::Lt, true) | (O::Gt, false) => O::GtEq,
                            (O::Lt, false) | (O::Gt, true) => O::LtEq,

                            (O::LtEq, true) | (O::GtEq, false) => O::Gt,
                            (O::LtEq, false) | (O::GtEq, true) => O::Lt,

                            _ => unreachable!(),
                        };

                        let stat_is_defined = is_stat_defined(stat, dtype, arena);
                        let cmp_op = stat.binary_op(lv_node, cmp_op, arena);
                        let mut expr = stat_is_defined.and(cmp_op, arena);

                        // NaN is largest under TotalOrd but excluded from `max`: only skip if
                        // `nan_count` is 0. A missing `nan_count` is null and never skips.
                        if dtype.is_float() && nan_may_match {
                            let col_nan = target.nan_count(arena);
                            let no_nans = col_nan.eq(lv!(idx: 0), arena);
                            expr = expr.and(no_nans, arena);
                        }

                        if lv_may_be_null {
                            let has_nulls = lv_node.into_aexpr_builder().has_nulls(arena);
                            expr = has_nulls.or(expr, arena);
                        }
                        Some(expr.node())
                    },

                    O::And | O::LogicalAnd => match (rec!(left), rec!(right)) {
                        (Some(left), Some(right)) => {
                            Some(AExprBuilder::new_from_node(left).or(right, arena).node())
                        },
                        (Some(n), None) | (None, Some(n)) => Some(n),
                        (None, None) => None,
                    },
                    O::Or | O::LogicalOr => {
                        let left = rec!(left)?;
                        let right = rec!(right)?;
                        Some(AExprBuilder::new_from_node(left).and(right, arena).node())
                    },

                    O::Plus
                    | O::Minus
                    | O::Multiply
                    | O::RustDivide
                    | O::TrueDivide
                    | O::FloorDivide
                    | O::TruncDivide
                    | O::Modulus
                    | O::Xor => None,
                }
            },
            AExpr::Cast { .. } => None,
            AExpr::Sort { .. } => None,
            AExpr::Gather { .. } => None,
            AExpr::SortBy { .. } => None,
            AExpr::Filter { .. } => None,
            AExpr::Agg(..) | AExpr::AnonymousAgg { .. } => None,
            AExpr::Ternary { .. } => None,
            AExpr::AnonymousFunction { .. } => None,
            AExpr::Eval { .. } => None,
            #[cfg(feature = "dtype-struct")]
            AExpr::StructEval { .. } => None,
            #[cfg(feature = "dtype-union")]
            AExpr::UnionMatch { .. } => None,
            AExpr::Function {
                input, function, ..
            } => match function {
                IRFunctionExpr::Boolean(f) => match f {
                    #[cfg(feature = "is_in")]
                    IRBooleanFunction::IsIn { nulls_equal, .. } => {
                        if !is_scalar_ae(input[1].node(), arena)
                            && !is_single_literal_ae(input[1].node(), arena)
                        {
                            return None;
                        }

                        let nulls_equal = *nulls_equal;
                        let lv_node = input[1].node();
                        match (
                            resolve_stat_target(input[0].node(), arena, schema),
                            constant_evaluate(lv_node, arena, schema, 0),
                        ) {
                            (Some(target), Some(_)) if target.order_keeping.is_none() => {
                                use polars_core::prelude::ExplodeOptions;

                                let dtype = target_leaf_dtype(&target, schema)?;
                                // Floats are checked for NaN needles below.
                                let is_float = dtype.is_float();
                                if !is_float && !can_use_min_max_stats(dtype, None, None) {
                                    return None;
                                }
                                if !function.membership_compares_in_needle_dtype(
                                    dtype,
                                    input[1].dtype(schema, arena).ok()?,
                                ) {
                                    return None;
                                }

                                // col(A).is_in([B1, ..., Bn]) -> {
                                //     min(A) == max(A) && null_count(A) == 0 && !min(A).is_in(lv),
                                //     (!lv.has_nulls() || null_count(A) == 0) &&
                                //         (null_count(A) == LEN ||
                                //             AND_i (min(A) > Bi || max(A) < Bi)) , if literal*,
                                //         (null_count(A) == LEN ||
                                //             min(A) > max(lv) || max(A) < min(lv)) , otherwise,
                                // }
                                // * Of searchable dtype, or N <= LIMIT (see `no_needle_in_range`).
                                // Branch 1 mirrors the generic min==max fallback for const-col rgs.
                                // `min(A) > X` / `max(A) < X` elide an `is_defined(stat) &&` guard.
                                // Helper drops haystack nulls; the `(!lv.has_nulls() || null_count(A)
                                // == 0)` gate is applied only when needed: per-case under
                                // nulls_equal=true in the literal path (when a null was dropped),
                                // and conditionally in the fallback path.
                                let values = try_extract_is_in_haystack(
                                    lv_node,
                                    arena,
                                    schema,
                                    dtype,
                                    usize::MAX,
                                );

                                // Float statistics leave out NaN, so they cannot rule out a NaN
                                // needle. Without one, NaN rows never match.
                                if is_float {
                                    let nan_free = values.as_ref().is_some_and(|(s, _)| {
                                        s.is_nan().is_ok_and(|is_nan| !is_nan.any())
                                    });
                                    if !nan_free {
                                        return None;
                                    }
                                }

                                let lv_node = lv_node.into_aexpr_builder();
                                let lv_node_exploded = lv_node.explode(
                                    arena,
                                    ExplodeOptions {
                                        empty_as_null: false,
                                        keep_nulls: true,
                                    },
                                );

                                let col_min = target.min(arena);
                                let col_max = target.max(arena);
                                let min_is_defined = is_stat_defined(col_min, dtype, arena);
                                let max_is_defined = is_stat_defined(col_max, dtype, arena);

                                // all_nulls disjunct skips row groups whose column is entirely
                                // null in this group. Sound for both paths; the per-case
                                // null_count(A) == 0 guards suppress skip when haystack and column
                                // both have nulls under nulls_equal=true.
                                let col_nc = target.null_count(arena);
                                let len = col!(len);
                                let idx_zero = lv!(idx: 0);
                                let all_nulls = col_nc.eq(len, arena);
                                let col_has_no_nulls = col_nc.eq(idx_zero, arena);

                                let min_max_not_in = if let Some((values, had_nulls)) = values
                                    && let Some(inner) = no_needle_in_range(
                                        values,
                                        dtype,
                                        col_min,
                                        col_max,
                                        min_is_defined,
                                        max_is_defined,
                                        arena,
                                    ) {
                                    // The helper has dropped any haystack nulls; the per-case
                                    // `null_count(A) == 0` guard below handles the
                                    // column-has-nulls × haystack-has-null interaction under
                                    // nulls_equal=true.
                                    let expr = all_nulls.or(inner, arena);
                                    if had_nulls && nulls_equal {
                                        expr.and(col_has_no_nulls, arena)
                                    } else {
                                        expr
                                    }
                                } else {
                                    let lv_min = lv_node_exploded.min(arena);
                                    let lv_max = lv_node_exploded.max(arena);
                                    let below =
                                        min_is_defined.and(col_min.gt(lv_max, arena), arena);
                                    let above =
                                        max_is_defined.and(col_max.lt(lv_min, arena), arena);
                                    let inner = below.or(above, arena);
                                    let expr = all_nulls.or(inner, arena);

                                    if nulls_equal {
                                        let lv_has_not_nulls = lv_node_exploded.has_no_nulls(arena);
                                        let null_case =
                                            lv_has_not_nulls.or(col_has_no_nulls, arena);
                                        null_case.and(expr, arena)
                                    } else {
                                        expr
                                    }
                                };

                                let min_is_max = col_min.eq(col_max, arena); // Eq so that (None == None) == None
                                // A writer that lets a leading NaN into the statistics leaves
                                // min(A) == max(A) == NaN whatever the other values are.
                                let min_is_max = if is_float {
                                    min_is_max.and(min_is_defined, arena)
                                } else {
                                    min_is_max
                                };

                                // The above case does always cover the fallback path. Since there
                                // is code that relies on the `min==max` always filtering normally,
                                // we add it here.
                                let exact_not_in =
                                    col_min.is_in(lv_node, nulls_equal, arena).not(arena);
                                let exact_not_in = min_is_max
                                    .and(col_has_no_nulls, arena)
                                    .and(exact_not_in, arena);

                                Some(exact_not_in.or(min_max_not_in, arena).node())
                            },
                            _ => None,
                        }
                    },
                    IRBooleanFunction::Not => {
                        let target = resolve_stat_target(input[0].node(), arena, schema)?;
                        let dtype = target_leaf_dtype(&target, schema)?;
                        if !matches!(dtype, DataType::Boolean) {
                            return None;
                        }

                        let col_nc = target.null_count(arena);
                        let len = col!(len);
                        let col_min = target.min(arena);
                        let col_min_is_true = col_min.eq(lv!(true), arena);
                        let min_is_defined = is_stat_defined(col_min, dtype, arena);

                        // col(A).Not() ->
                        //     null_count(A) == LEN || min(A) == True
                        let all_null = col_nc.eq(len, arena);
                        let min = min_is_defined.and(col_min_is_true, arena);

                        Some(all_null.or(min, arena).node())
                    },
                    IRBooleanFunction::IsNull => {
                        let target = resolve_stat_target(input[0].node(), arena, schema)?;

                        // col(A).is_null() -> null_count(A) == 0
                        //
                        // For a struct target the row-level null count is unrecoverable from
                        // per-field counts. But a null struct nulls *every* field, so a single
                        // field that is never null proves no struct row is null either
                        // (null_count(field) bounds the struct null count from above). Skip when
                        // *any* per-field `null_count == 0`: the disjunction over the leaves.
                        #[cfg(feature = "dtype-struct")]
                        {
                            let dtype = target_leaf_dtype(&target, schema)?;
                            if matches!(dtype, DataType::Struct(_)) {
                                let mut leaves = Vec::new();
                                struct_leaf_targets(&target, dtype, &mut leaves);
                                let mut acc: Option<AExprBuilder> = None;
                                for leaf in &leaves {
                                    let leaf_nc = leaf.null_count(arena);
                                    let idx_zero = lv!(idx: 0);
                                    let term = leaf_nc.eq(idx_zero, arena);
                                    acc = Some(match acc {
                                        Some(acc) => acc.or(term, arena),
                                        None => term,
                                    });
                                }
                                // Empty struct: no leaves to reason about -> cannot skip.
                                return acc.map(|acc| acc.node());
                            }
                        }

                        let col_nc = target.null_count(arena);
                        let idx_zero = lv!(idx: 0);
                        Some(col_nc.eq(idx_zero, arena).node())
                    },
                    IRBooleanFunction::IsNotNull => {
                        let target = resolve_stat_target(input[0].node(), arena, schema)?;

                        // A struct row with null *fields* is still a non-null *struct*, and the
                        // struct's row-level null count is unrecoverable from per-field counts, so
                        // whole-struct is_not_null cannot be pruned. A scalar struct *field* is
                        // fine: its per-field null count is exact.
                        #[cfg(feature = "dtype-struct")]
                        {
                            let dtype = target_leaf_dtype(&target, schema)?;
                            if matches!(dtype, DataType::Struct(_)) {
                                return None;
                            }
                        }

                        // col(A).is_not_null() -> null_count(A) == LEN
                        let col_nc = target.null_count(arena);
                        let len = col!(len);
                        Some(col_nc.eq(len, arena).node())
                    },
                    #[cfg(feature = "is_between")]
                    IRBooleanFunction::IsBetween { closed } => {
                        let target = resolve_stat_target(input[0].node(), arena, schema)?;
                        let dtype = target_leaf_dtype(&target, schema)?;

                        // col(A).is_between(X, Y) ->
                        //     null_count(A) == LEN ||
                        //         min(A) >(=) Y ||
                        //         max(A) <(=) X

                        let left_node = input[1].node();
                        let right_node = input[2].node();

                        let left_lv = constant_evaluate(left_node, arena, schema, 0)?;
                        let right_lv = constant_evaluate(right_node, arena, schema, 0)?;

                        if !can_use_min_max_stats(dtype, None, left_lv.as_deref())
                            || !can_use_min_max_stats(dtype, None, right_lv.as_deref())
                        {
                            return None;
                        }

                        let closed = *closed;

                        let lhs_no_nulls = left_node.into_aexpr_builder().has_no_nulls(arena);
                        let rhs_no_nulls = right_node.into_aexpr_builder().has_no_nulls(arena);

                        let col_min = target.min(arena);
                        let col_max = target.max(arena);

                        use polars_defs::expr::ClosedInterval;
                        let (left, right) = match closed {
                            ClosedInterval::Both => (O::Lt, O::Gt),
                            ClosedInterval::Left => (O::Lt, O::GtEq),
                            ClosedInterval::Right => (O::LtEq, O::Gt),
                            ClosedInterval::None => (O::LtEq, O::GtEq),
                        };

                        let left = col_max.binary_op(left_node, left, arena);
                        let right = col_min.binary_op(right_node, right, arena);

                        let min_is_defined = is_stat_defined(col_min, dtype, arena);
                        let max_is_defined = is_stat_defined(col_max, dtype, arena);

                        let left = max_is_defined.and(left, arena);
                        let right = min_is_defined.and(right, arena);

                        let interval = left.or(right, arena);
                        Some(
                            lhs_no_nulls
                                .and(rhs_no_nulls, arena)
                                .and(interval, arena)
                                .node(),
                        )
                    },
                    _ => None,
                },
                IRFunctionExpr::DynamicPred { pred, .. } => {
                    let target = resolve_stat_target(input[0].node(), arena, schema)?;
                    let dtype = target_leaf_dtype(&target, schema)?;
                    if !supports_runtime_range(dtype) {
                        return None;
                    }
                    let function = IRFunctionExpr::DynamicSkipBatch { pred: pred.clone() };
                    let options = function.function_options();
                    let input = [
                        target.min(arena),
                        target.max(arena),
                        target.null_count(arena),
                    ]
                    .into_iter()
                    .map(|b| ExprIR::from_node(b.node(), arena))
                    .collect();
                    Some(arena.add(AExpr::Function {
                        input,
                        function,
                        options,
                    }))
                },
                _ => None,
            },
            #[cfg(feature = "dynamic_group_by")]
            AExpr::Rolling { .. } => None,
            AExpr::Over { .. } => None,
            AExpr::Slice { .. } => None,
            AExpr::Len => None,
        }
    })();

    if let Some(specialized) = specialized {
        return Some(specialized);
    }

    // If we don't have a specialized implementation we can check if the whole block is constant
    // and fill that value in. This is especially useful when filtering hive partitions which are
    // filtered using this expression and which set their min == max.
    //
    // Essentially, what this does is
    //     E -> all(col(A_min) == col(A_max) & col(A_nc) == 0 for A in LIVE(E)) & ~(E)

    let live_columns = PlIndexMap::from_iter(aexpr_to_leaf_names_iter(e, arena).map(|col| {
        let min_name = format_pl_smallstr!("{col}_min");
        (col.clone(), min_name)
    }));

    // We cannot do proper equalities for these. For floats, min/max stats exclude
    // NaN, so substituting col=min doesn't account for hidden NaN values. Nested columns
    // (e.g. structs) carry struct-shaped stats that cannot be substituted as a whole; their
    // individual fields are handled by the specialized per-field handlers above.
    if live_columns.iter().any(|(c, _)| {
        schema
            .get(c)
            .is_none_or(|dt| dt.is_categorical() || dt.is_float() || dt.is_nested())
    }) {
        return None;
    }

    // Rename all uses of column names with the min value.
    let expr = rename_columns(e, arena, &live_columns);
    let mut expr = expr.into_aexpr_builder().not(arena);
    for col in live_columns.keys() {
        let col_min = col!(min: col);
        let col_max = col!(max: col);
        let col_nc = col!(null_count: col);

        let min_is_max = col_min.eq(col_max, arena); // Eq so that (None == None) == None
        let idx_zero = lv!(idx: 0);
        let has_no_nulls = col_nc.eq(idx_zero, arena);

        expr = min_is_max.and(has_no_nulls, arena).and(expr, arena);
    }
    Some(expr.node())
}
