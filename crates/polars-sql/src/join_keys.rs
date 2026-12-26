//! Join keys and `join_where` predicates over operands of different dtypes, which a SQL
//! comparison compares in a common type but the engine join only upcasts losslessly.
use polars_core::prelude::*;
use polars_core::utils::{get_numeric_upcast_supertype_lossless, try_get_supertype};
use polars_lazy::prelude::*;
use polars_plan::plans::{
    AExpr, ExprToIRContext, ToFieldContext, align_operand_time_zones, align_time_zones,
    cast_time_zone, cast_time_zone_node, node_to_expr, to_expr_ir,
};
use polars_utils::arena::{Arena, Node};

use crate::context::is_row_wise;
use crate::sql_expr::is_decimal_literal_valued;
use crate::unique_column_name;

/// Computes the non-column keys of each pair whose names repeat (`literal`, `b` twice from
/// `r.b = 2 AND r.b = 3`), which a join refuses, as columns. Returns the added columns.
pub(crate) fn distinct_key_names(
    left: &mut LazyFrame,
    right: &mut LazyFrame,
    left_on: &mut [Expr],
    right_on: &mut [Expr],
    left_schema: &Schema,
    right_schema: &Schema,
) -> Vec<PlSmallStr> {
    let mut added = Vec::new();
    if left_on.len() < 2 {
        return added;
    }
    // Selectors have no name yet.
    let names: Vec<_> = left_on
        .iter()
        .zip(right_on.iter())
        .map(|(l, r)| {
            Some((
                l.clone().meta().output_name().ok()?,
                r.clone().meta().output_name().ok()?,
            ))
        })
        .collect();
    let mut counts: PlHashMap<_, usize> = PlHashMap::with_capacity(names.len());
    for pair in names.iter().flatten() {
        *counts.entry(pair).or_default() += 1;
    }
    for ((l, r), pair) in left_on.iter_mut().zip(right_on.iter_mut()).zip(&names) {
        if pair.as_ref().is_none_or(|pair| counts[pair] < 2) {
            continue;
        }
        for (key, frame, schema) in [(l, &mut *left, left_schema), (r, &mut *right, right_schema)] {
            // The join rejects a key that is not elementwise.
            if !matches!(key, Expr::Column(_)) && is_row_wise(key, schema).unwrap_or(false) {
                let name = unique_column_name();
                *frame = frame.clone().with_column(key.clone().alias(name.clone()));
                *key = col(name.clone());
                added.push(name);
            }
        }
    }
    added
}

/// `l` and `r` cast to the type a SQL comparison of them uses, for a key pair that the
/// engine join doesn't cast itself. `merging` allows casts that map distinct values to one
/// key, such as integers and floats to a float. `None` when no cast is needed or none is
/// known.
pub(crate) fn sql_join_key_pair(
    l: Expr,
    l_dtype: &DataType,
    r: Expr,
    r_dtype: &DataType,
    merging: bool,
) -> Option<(Expr, Expr)> {
    use DataType::*;
    // A key of untyped literals, such as `CASE .. THEN 0 ELSE 1 END`, is not typed for the
    // join: both keys take the type a comparison of them resolves to.
    if (matches!(l_dtype, Unknown(_)) || matches!(r_dtype, Unknown(_)))
        && let Ok(dtype) = try_get_supertype(l_dtype, r_dtype)
        && let Ok(dtype) = dtype.materialize_unknown(true)
        && (dtype.is_primitive_numeric() || dtype.is_decimal())
    {
        return Some((l.cast(dtype.clone()), r.cast(dtype)));
    }
    // The join computes a key that isn't a column, which gives an untyped literal its type.
    let l_dtype = &l_dtype.clone().materialize_unknown(true).ok()?;
    let r_dtype = &r_dtype.clone().materialize_unknown(true).ok()?;
    if l_dtype == r_dtype || get_numeric_upcast_supertype_lossless(l_dtype, r_dtype).is_some() {
        return None;
    }
    if let Some(aligned) = align_time_zones(&[l_dtype.clone(), r_dtype.clone()]) {
        let (l, r) = (
            cast_time_zone(l, l_dtype, &aligned[0]),
            cast_time_zone(r, r_dtype, &aligned[1]),
        );
        let pair = sql_join_key_pair(l.clone(), &aligned[0], r.clone(), &aligned[1], merging);
        return Some(pair.unwrap_or((l, r)));
    }
    // A decimal compares exactly with another decimal or an integer at the larger scale.
    let decimal = |scale: usize| {
        let dtype = Decimal(polars_compute::decimal::DEC128_MAX_PREC, scale);
        Some((
            l.clone().strict_cast(dtype.clone()),
            r.clone().strict_cast(dtype),
        ))
    };
    let both = |dtype: DataType| Some((l.clone().cast(dtype.clone()), r.clone().cast(dtype)));
    match (l_dtype, r_dtype) {
        (Decimal(_, l_scale), Decimal(_, r_scale)) => decimal(*l_scale.max(r_scale)),
        (Decimal(_, scale), dtype) | (dtype, Decimal(_, scale)) if dtype.is_integer() => {
            decimal(*scale)
        },
        (Null, dtype) => Some((l.cast(dtype.clone()), r)),
        (dtype, Null) => Some((l, r.cast(dtype.clone()))),
        // A date compares as a timestamp at midnight.
        (Date, Datetime(..)) | (Datetime(..), Date) => {
            both(try_get_supertype(l_dtype, r_dtype).ok()?)
        },
        _ if !merging => None,
        // Temporal values of different time units compare in the coarser unit.
        (Datetime(..), Datetime(..)) | (Duration(_), Duration(_)) => {
            both(try_get_supertype(l_dtype, r_dtype).ok()?)
        },
        // A decimal literal takes the float's type, as in a SQL comparison.
        (Decimal(..), dtype) if dtype.is_float() && is_decimal_literal_valued(&l) => {
            Some((l.cast(dtype.clone()), r))
        },
        (dtype, Decimal(..)) if dtype.is_float() && is_decimal_literal_valued(&r) => {
            Some((l, r.cast(dtype.clone())))
        },
        (Decimal(..), dtype) | (dtype, Decimal(..)) if dtype.is_float() => both(Float64),
        _ if l_dtype.is_primitive_numeric() && r_dtype.is_primitive_numeric() => {
            both(try_get_supertype(l_dtype, r_dtype).ok()?)
        },
        _ => None,
    }
}

/// `predicate` with each comparison of a left and a right operand that `join_where`
/// rejects cast to their supertype: a primitive numeric pair without a lossless upcast,
/// such as an integer and a float, or a Null and a primitive numeric operand. Timestamps are
/// cast to one time zone in any comparison. Columns `left_schema` has are left ones;
/// `joined_schema` holds both inputs as `join_where` resolves them. The predicate
/// itself when nothing is cast.
pub(crate) fn sql_join_where_predicate(
    predicate: Expr,
    left_schema: &Schema,
    joined_schema: &Schema,
) -> Expr {
    // `join_where` checks the lowered predicate, where SQL arithmetic has become binary
    // expressions or functions.
    let mut arena = Arena::new();
    let mut ctx = ExprToIRContext::new(&mut arena, joined_schema);
    let Ok(ir) = to_expr_ir(&predicate, &mut ctx) else {
        return predicate;
    };
    let mut casts = Vec::new();
    if comparison_casts(ir.node(), left_schema, joined_schema, &arena, &mut casts).is_err()
        || casts.is_empty()
    {
        return predicate;
    }
    for (node, from, to) in casts {
        let input = arena.duplicate(node);
        let cast = cast_time_zone_node(input, &from, &to, &mut arena);
        let cast = arena.get(cast).clone();
        arena.replace(node, cast);
    }
    node_to_expr(ir.node(), &arena)
}

/// Which join inputs an expression reads.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Origin {
    None,
    Left,
    Right,
    Both,
}

impl Origin {
    fn union(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, o) | (o, Self::None) => o,
            (a, b) if a == b => a,
            _ => Self::Both,
        }
    }
}

// The walk of the `join_where` dtype check (`build_upcast_node_list` in polars-plan),
// recording the operands of the comparisons it rejects with the dtype to cast them to.
fn comparison_casts(
    node: Node,
    left_schema: &Schema,
    joined_schema: &Schema,
    arena: &Arena<AExpr>,
    casts: &mut Vec<(Node, DataType, DataType)>,
) -> PolarsResult<Origin> {
    Ok(match arena.get(node) {
        AExpr::Column(name) if left_schema.contains(name) => Origin::Left,
        AExpr::Column(_) => Origin::Right,
        AExpr::Cast { expr, .. } => {
            comparison_casts(*expr, left_schema, joined_schema, arena, casts)?
        },
        AExpr::BinaryExpr { left, op, right } => {
            let (left, op, right) = (*left, *op, *right);
            let left_origin = comparison_casts(left, left_schema, joined_schema, arena, casts)?;
            let right_origin = comparison_casts(right, left_schema, joined_schema, arena, casts)?;
            if op.is_comparison() {
                let ctx = ToFieldContext::new(arena, joined_schema);
                let left_dtype = arena.get(left).to_dtype(&ctx)?;
                let right_dtype = arena.get(right).to_dtype(&ctx)?;
                let zones = align_operand_time_zones(
                    &left_dtype,
                    &right_dtype,
                    left_origin == Origin::None,
                    right_origin == Origin::None,
                );
                if let Some((left_to, right_to)) = zones {
                    casts.extend((left_to != left_dtype).then_some((left, left_dtype, left_to)));
                    casts.extend((right_to != right_dtype).then_some((
                        right,
                        right_dtype,
                        right_to,
                    )));
                    return Ok(left_origin.union(right_origin));
                }
                if !matches!(
                    (left_origin, right_origin),
                    (Origin::Left, Origin::Right) | (Origin::Right, Origin::Left)
                ) {
                    return Ok(left_origin.union(right_origin));
                }
                // Only the rejected pairs a SQL comparison compares numerically.
                let numeric_or_null = |dt: &DataType| dt.is_primitive_numeric() || dt.is_null();
                let rejected = left_dtype != right_dtype
                    && numeric_or_null(&left_dtype)
                    && numeric_or_null(&right_dtype)
                    && get_numeric_upcast_supertype_lossless(&left_dtype, &right_dtype).is_none();
                if rejected {
                    let dtype = try_get_supertype(&left_dtype, &right_dtype)?;
                    if dtype != left_dtype {
                        casts.push((left, left_dtype, dtype.clone()));
                    }
                    if dtype != right_dtype {
                        casts.push((right, right_dtype, dtype));
                    }
                }
            }
            left_origin.union(right_origin)
        },
        _ => Origin::None,
    })
}
