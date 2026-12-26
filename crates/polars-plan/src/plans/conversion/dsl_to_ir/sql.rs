//! Lowering of [`SqlFunction`]s, once the operand dtypes are known.

use polars_core::utils::try_get_supertype;

use super::*;
use crate::plans::{AExprBuilder, align_operand_time_zones, align_time_zones};
use crate::utils::aexpr_to_leaf_names_iter;

pub(super) fn lower_sql_function(
    function: SqlFunction,
    mut e: Vec<ExprIR>,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<Node> {
    match function {
        SqlFunction::Binary(op) => lower_binary(op, e, ctx),
        #[cfg(feature = "is_in")]
        SqlFunction::IsIn { nulls_equal } => {
            let needle = e[0].dtype(ctx.schema, ctx.arena)?.clone();
            if let Some(element) = e[1].dtype(ctx.schema, ctx.arena)?.inner_dtype().cloned() {
                adapt_decimal_literal(&mut e[0], &element, ctx)?;
            }
            adapt_literal_list(&mut e[1], &needle, ctx)?;
            align_membership(&mut e, 0, 1, ctx)?;
            compare_as_supertype(&mut e, ctx)?;
            let function = IRFunctionExpr::Boolean(IRBooleanFunction::IsIn {
                nulls_equal,
                needle_cast: None,
            });
            Ok(AExprBuilder::function(e, function, ctx.arena).node())
        },
        SqlFunction::ToFloat => {
            let mut input = e.pop().unwrap();
            if input.dtype(ctx.schema, ctx.arena)?.is_decimal() {
                cast_to(&mut input, &DataType::Float64, ctx)?;
            }
            Ok(input.node())
        },
        #[cfg(feature = "round_series")]
        SqlFunction::Round { decimals } => {
            let mode = if e[0].dtype(ctx.schema, ctx.arena)?.is_decimal() {
                RoundMode::HalfAwayFromZero
            } else {
                RoundMode::default()
            };
            let function = IRFunctionExpr::Round { decimals, mode };
            Ok(AExprBuilder::function(e, function, ctx.arena).node())
        },
        #[cfg(feature = "is_in")]
        SqlFunction::ArrayContains => {
            align_membership(&mut e, 1, 0, ctx)?;
            let function = IRFunctionExpr::ListExpr(IRListFunction::Contains {
                nulls_equal: true,
                needle_cast: None,
            });
            Ok(AExprBuilder::function(e, function, ctx.arena).node())
        },
        #[cfg(feature = "dtype-map")]
        SqlFunction::MapGet => {
            if let DataType::Map(key, _) = e[0].dtype(ctx.schema, ctx.arena)?.clone() {
                let dtype =
                    crate::plans::with_time_zones_of(e[1].dtype(ctx.schema, ctx.arena)?, &key);
                cast_time_zone_to(&mut e[1], &dtype, ctx)?;
            }
            let function = IRFunctionExpr::MapExpr(IRMapFunction::Get { needle_cast: None });
            Ok(AExprBuilder::function(e, function, ctx.arena).node())
        },
        SqlFunction::AlignTimeZone => {
            align_values(&mut e, 1, ctx)?;
            Ok(e[0].node())
        },
        SqlFunction::Coalesce { read_strings } => {
            if read_strings {
                read_timestamp_strings(&mut e, 1, ctx)?;
            }
            align_values(&mut e, 1, ctx)?;
            Ok(AExprBuilder::function(e, IRFunctionExpr::Coalesce, ctx.arena).node())
        },
        SqlFunction::Greatest { read_strings } => {
            if read_strings {
                read_timestamp_strings(&mut e, 1, ctx)?;
            }
            align_values(&mut e, 1, ctx)?;
            Ok(AExprBuilder::function(e, IRFunctionExpr::MaxHorizontal, ctx.arena).node())
        },
        SqlFunction::Least { read_strings } => {
            if read_strings {
                read_timestamp_strings(&mut e, 1, ctx)?;
            }
            align_values(&mut e, 1, ctx)?;
            Ok(AExprBuilder::function(e, IRFunctionExpr::MinHorizontal, ctx.arena).node())
        },
        SqlFunction::Case { read_strings } => {
            if read_strings {
                read_timestamp_strings(&mut e, 2, ctx)?;
            }
            align_values(&mut e, 2, ctx)?;
            let mut otherwise = e.pop().unwrap().node();
            for branch in e.chunks_exact(2).rev() {
                otherwise = ctx.arena.add(AExpr::Ternary {
                    predicate: branch[1].node(),
                    truthy: branch[0].node(),
                    falsy: otherwise,
                });
            }
            Ok(otherwise)
        },
        SqlFunction::List => {
            align_values(&mut e, 1, ctx)?;
            let function = IRFunctionExpr::ListExpr(IRListFunction::Concat);
            Ok(AExprBuilder::function(e, function, ctx.arena).node())
        },
    }
}

/// Casts every `step`th expression of `e` to the time zone the values share, see
/// [`align_time_zones`].
fn align_values(e: &mut [ExprIR], step: usize, ctx: &mut ExprToIRContext) -> PolarsResult<()> {
    let dtypes = e
        .iter()
        .step_by(step)
        .map(|e| Ok(e.dtype(ctx.schema, ctx.arena)?.clone()))
        .collect::<PolarsResult<Vec<_>>>()?;
    if let Some(aligned) = align_time_zones(&dtypes) {
        for (e, dtype) in e.iter_mut().step_by(step).zip(&aligned) {
            cast_time_zone_to(e, dtype, ctx)?;
        }
    }
    Ok(())
}

/// Reads the string literals among every `step`th expression of `e`, which are ISO timestamps, as
/// the type that the timestamps among the others share. Next to text they stay as they are.
fn read_timestamp_strings(
    e: &mut [ExprIR],
    step: usize,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<()> {
    #[cfg(all(feature = "strings", feature = "temporal"))]
    {
        let mut dtypes = Vec::with_capacity(e.len());
        for e in e.iter().step_by(step) {
            let dtype = e.dtype(ctx.schema, ctx.arena)?;
            if dtype.is_date() || dtype.is_datetime() {
                dtypes.push(dtype.clone());
            } else if dtype.is_string() && string_literal(e, ctx.arena).is_none() {
                return Ok(());
            }
        }
        let dtypes = align_time_zones(&dtypes).unwrap_or(dtypes);
        let shared = dtypes
            .into_iter()
            .map(Ok)
            .reduce(|l, r| try_get_supertype(&l?, &r?));
        let Some(dtype @ DataType::Datetime(_, _)) = shared.transpose()? else {
            return Ok(());
        };
        for e in e.iter_mut().step_by(step) {
            let Some(text) = string_literal(e, ctx.arena).filter(|text| text.is_ascii()) else {
                continue;
            };
            let text = match text.split_at_checked(10) {
                Some((date, "")) => format!("{date}T00:00:00"),
                Some((date, time)) => {
                    // A timestamp without a time zone ignores the UTC offset.
                    let end = match &dtype {
                        DataType::Datetime(_, None) => time.find(['Z', '+', '-']),
                        _ => None,
                    };
                    format!("{date}T{}", &time[1..end.unwrap_or(time.len())])
                },
                None => continue,
            };
            let mut literal = |text: PlSmallStr| {
                let literal = AExpr::Literal(Scalar::from(text).into());
                ExprIR::from_node(ctx.arena.add(literal), ctx.arena)
            };
            let input = vec![literal(text.into()), literal("latest".into())];
            let function = IRFunctionExpr::StringExpr(IRStringFunction::Strptime(
                dtype.clone(),
                StrptimeOptions::default(),
            ));
            let node = AExprBuilder::function(input, function, ctx.arena).node();
            *e = ExprIR::new(node, e.output_name_inner().clone());
        }
        Ok(())
    }
    #[cfg(not(all(feature = "strings", feature = "temporal")))]
    {
        let _ = (e, step, ctx);
        Ok(())
    }
}

#[cfg(all(feature = "strings", feature = "temporal"))]
fn string_literal<'a>(e: &ExprIR, arena: &'a Arena<AExpr>) -> Option<&'a str> {
    match arena.get(e.node()) {
        AExpr::Literal(lv) => lv.extract_str(),
        _ => None,
    }
}

/// The time zones of two operands, see [`align_operand_time_zones`].
fn align_operands(
    left: &ExprIR,
    left_dtype: &DataType,
    right: &ExprIR,
    right_dtype: &DataType,
    ctx: &ExprToIRContext,
) -> Option<(DataType, DataType)> {
    let is_constant = |e: &ExprIR| {
        aexpr_to_leaf_names_iter(e.node(), ctx.arena)
            .next()
            .is_none()
    };
    if left_dtype == right_dtype {
        return None;
    }
    align_operand_time_zones(
        left_dtype,
        right_dtype,
        is_constant(left),
        is_constant(right),
    )
}

/// Casts the needle and the elements of a membership test to one time zone, given their
/// positions in `e`. A column that isn't a list, as in `x = ANY(y)`, holds the elements itself.
#[cfg(feature = "is_in")]
fn align_membership(
    e: &mut [ExprIR],
    needle: usize,
    container: usize,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<()> {
    let needle_dtype = e[needle].dtype(ctx.schema, ctx.arena)?.clone();
    let container_dtype = e[container].dtype(ctx.schema, ctx.arena)?.clone();
    let element = container_dtype.inner_dtype().unwrap_or(&container_dtype);
    let Some((needle_dtype, element)) =
        align_operands(&e[needle], &needle_dtype, &e[container], element, ctx)
    else {
        return Ok(());
    };
    let container_dtype = match &container_dtype {
        DataType::List(_) => DataType::List(Box::new(element)),
        #[cfg(feature = "dtype-array")]
        DataType::Array(_, width) => DataType::Array(Box::new(element), *width),
        _ => element,
    };
    cast_time_zone_to(&mut e[needle], &needle_dtype, ctx)?;
    cast_time_zone_to(&mut e[container], &container_dtype, ctx)
}

/// [`cast_time_zone`](crate::plans::cast_time_zone) of an [`ExprIR`].
fn cast_time_zone_to(
    e: &mut ExprIR,
    dtype: &DataType,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<()> {
    if e.dtype(ctx.schema, ctx.arena)? != dtype {
        let node = ctx.arena.add(AExpr::Cast {
            expr: e.node(),
            dtype: dtype.clone(),
            options: CastOptions::NonStrict,
        });
        *e = ExprIR::new(node, e.output_name_inner().clone());
    }
    Ok(())
}

fn lower_binary(
    op: SqlBinaryOp,
    mut e: Vec<ExprIR>,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<Node> {
    let left = e[0].dtype(ctx.schema, ctx.arena)?.clone();
    let right = e[1].dtype(ctx.schema, ctx.arena)?.clone();
    adapt_decimal_literal(&mut e[0], &right, ctx)?;
    adapt_decimal_literal(&mut e[1], &left, ctx)?;
    if (op.is_comparison() || op == SqlBinaryOp::Minus)
        && let Some((left, right)) = align_operands(&e[0], &left, &e[1], &right, ctx)
    {
        cast_time_zone_to(&mut e[0], &left, ctx)?;
        cast_time_zone_to(&mut e[1], &right, ctx)?;
    }

    let operator = match op {
        SqlBinaryOp::Plus => Operator::Plus,
        SqlBinaryOp::Minus => Operator::Minus,
        SqlBinaryOp::Eq => Operator::Eq,
        SqlBinaryOp::EqMissing => Operator::EqValidity,
        SqlBinaryOp::Lt => Operator::Lt,
        SqlBinaryOp::LtEq => Operator::LtEq,
        SqlBinaryOp::Gt => Operator::Gt,
        SqlBinaryOp::GtEq => Operator::GtEq,
        SqlBinaryOp::Mul | SqlBinaryOp::Div => {
            if let Some(function) = decimal_arith(op, &e, ctx)? {
                return Ok(AExprBuilder::function(e, function, ctx.arena).node());
            }
            if op == SqlBinaryOp::Mul {
                Operator::Multiply
            } else {
                Operator::TrueDivide
            }
        },
        SqlBinaryOp::Rem | SqlBinaryOp::IntDiv => {
            if let Some(node) = trunc_arith(op, &mut e, ctx)? {
                return Ok(node);
            }
            if op == SqlBinaryOp::Rem {
                Operator::Modulus
            } else {
                Operator::FloorDivide
            }
        },
    };
    Ok(ctx.arena.add(AExpr::BinaryExpr {
        left: e[0].node(),
        op: operator,
        right: e[1].node(),
    }))
}

/// Whether `node` only takes literal values: a literal, or a `CASE` of them.
fn is_literal_valued(node: Node, arena: &Arena<AExpr>) -> bool {
    match arena.get(node) {
        AExpr::Literal(_) => true,
        AExpr::Ternary { truthy, falsy, .. } => {
            is_literal_valued(*truthy, arena) && is_literal_valued(*falsy, arena)
        },
        _ => false,
    }
}

/// A literal-valued decimal operand (see [`is_literal_valued`]) combined with a float takes
/// the float's type, as a float literal would. Decimal columns keep the usual supertype.
fn adapt_decimal_literal(
    e: &mut ExprIR,
    other: &DataType,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<()> {
    if !other.is_float() {
        return Ok(());
    }
    let target = match e.dtype(ctx.schema, ctx.arena)? {
        #[cfg(feature = "dtype-decimal")]
        DataType::Decimal(_, _) => other.clone(),
        _ => return Ok(()),
    };
    if is_literal_valued(e.node(), ctx.arena) {
        cast_to(e, &target, ctx)?;
    }
    Ok(())
}

/// A literal `IN` list of SQL numbers, such as `(1, 2.5)`, holds integers or decimals. Tested
/// against a float, it takes the float's type, as each literal would with `=`.
#[cfg(feature = "is_in")]
fn adapt_literal_list(
    e: &mut ExprIR,
    needle: &DataType,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<()> {
    if !needle.is_float() {
        return Ok(());
    }
    let DataType::List(inner) = e.dtype(ctx.schema, ctx.arena)? else {
        return Ok(());
    };
    if (inner.is_integer() || inner.is_decimal()) && is_literal_valued(e.node(), ctx.arena) {
        cast_to(e, &DataType::List(Box::new(needle.clone())), ctx)?;
    }
    Ok(())
}

/// `is_in` does not compare a float with an integer or decimal, a date with a datetime, or
/// nested values with other inner types. For these pairs, cast the needle and the elements to
/// their supertype, as `=` would. Nested values are only cast when they have the same shape
/// (see [`same_shape`]); other nested pairs still raise. The casts are strict: the SQL `IN`
/// null check looks at the values before the cast, so a cast must not add a null.
#[cfg(feature = "is_in")]
fn compare_as_supertype(e: &mut [ExprIR], ctx: &mut ExprToIRContext) -> PolarsResult<()> {
    let needle = e[0].dtype(ctx.schema, ctx.arena)?.clone();
    let container = e[1].dtype(ctx.schema, ctx.arena)?.clone();
    let Some(element) = container.inner_dtype() else {
        return Ok(());
    };
    let is_float =
        |dt: &DataType| dt.is_float() || matches!(dt, DataType::Unknown(UnknownKind::Float));
    let is_exact = |dt: &DataType| {
        dt.is_integer() || dt.is_decimal() || matches!(dt, DataType::Unknown(UnknownKind::Int(_)))
    };
    let compare = (is_float(&needle) && is_exact(element))
        || (is_exact(&needle) && is_float(element))
        || matches!(
            (&needle, element),
            (DataType::Date, DataType::Datetime(_, _)) | (DataType::Datetime(_, _), DataType::Date)
        )
        || (&needle != element && needle.is_nested() && same_shape(&needle, element));
    if !compare {
        return Ok(());
    }
    let Ok(dtype) = try_get_supertype(&needle, element) else {
        return Ok(());
    };
    let dtype = dtype.materialize_unknown(true)?;
    let container_dtype = match &container {
        DataType::List(_) => DataType::List(Box::new(dtype.clone())),
        #[cfg(feature = "dtype-array")]
        DataType::Array(_, width) => DataType::Array(Box::new(dtype.clone()), *width),
        _ => return Ok(()),
    };
    cast_to(&mut e[0], &dtype, ctx)?;
    cast_to(&mut e[1], &container_dtype, ctx)
}

/// Whether `a` and `b` nest the same way: a List in a List, an Array in an Array of the same
/// width and Structs with the same field names in the same order. Other nested types, such as
/// a Map, never match. Casts between other shapes can change values, e.g. a supertype of
/// Structs with other names holds the fields of both, filled with nulls.
#[cfg(feature = "is_in")]
fn same_shape(a: &DataType, b: &DataType) -> bool {
    match (a, b) {
        (DataType::List(a), DataType::List(b)) => same_shape(a, b),
        #[cfg(feature = "dtype-array")]
        (DataType::Array(a, a_width), DataType::Array(b, b_width)) => {
            a_width == b_width && same_shape(a, b)
        },
        #[cfg(feature = "dtype-struct")]
        (DataType::Struct(a), DataType::Struct(b)) => {
            a.len() == b.len()
                && a.iter_field_refs()
                    .zip(b.iter_field_refs())
                    .all(|(a, b)| a.name() == b.name() && same_shape(a.dtype(), b.dtype()))
        },
        _ => !a.is_nested() && !b.is_nested(),
    }
}

fn cast_to(e: &mut ExprIR, dtype: &DataType, ctx: &mut ExprToIRContext) -> PolarsResult<()> {
    if e.dtype(ctx.schema, ctx.arena)? != dtype {
        let node = ctx.arena.add(AExpr::Cast {
            expr: e.node(),
            dtype: dtype.clone(),
            options: CastOptions::Strict,
        });
        *e = ExprIR::new(node, e.output_name_inner().clone());
    }
    Ok(())
}

/// SQL `%` and `DIV` of numerics truncate toward zero. The operands are cast to their
/// supertype, or with a decimal, integers to `Decimal(38, 0)`. `DIV` gives the quotient as
/// `Decimal(38, 0)` for decimals and `Int64` otherwise, raising if it doesn't fit. `None`
/// for non-numeric operands.
fn trunc_arith(
    op: SqlBinaryOp,
    e: &mut [ExprIR],
    ctx: &mut ExprToIRContext,
) -> PolarsResult<Option<Node>> {
    let numeric = |dt: &DataType| {
        dt.is_primitive_numeric()
            || dt.is_decimal()
            || matches!(
                dt,
                DataType::Unknown(UnknownKind::Int(_) | UnknownKind::Float)
            )
    };
    let left = e[0].dtype(ctx.schema, ctx.arena)?.clone();
    let right = e[1].dtype(ctx.schema, ctx.arena)?.clone();
    if !(numeric(&left) && numeric(&right)) {
        return Ok(None);
    }
    let is_float =
        |dt: &DataType| dt.is_float() || matches!(dt, DataType::Unknown(UnknownKind::Float));
    // A float with a decimal is approximate, as for the other operators.
    let decimal =
        (left.is_decimal() || right.is_decimal()) && !(is_float(&left) || is_float(&right));
    #[cfg(feature = "dtype-decimal")]
    if decimal {
        let int_decimal = DataType::Decimal(polars_compute::decimal::DEC128_MAX_PREC, 0);
        for (i, dt) in [&left, &right].into_iter().enumerate() {
            if !dt.is_decimal() {
                cast_to(&mut e[i], &int_decimal, ctx)?;
            }
        }
    }
    let trunc_op = if op == SqlBinaryOp::Rem {
        TruncArithOp::Rem
    } else {
        TruncArithOp::IntDiv
    };
    if !decimal {
        let mut supertype = try_get_supertype(&left, &right)?.materialize_unknown(true)?;
        // The Int64 quotient of narrower integers can exceed their type: -128 DIV -1.
        if trunc_op == TruncArithOp::IntDiv
            && supertype.is_integer()
            && !matches!(
                supertype,
                DataType::Int64 | DataType::UInt64 | DataType::Int128 | DataType::UInt128
            )
        {
            supertype = DataType::Int64;
        }
        for x in e.iter_mut() {
            cast_to(x, &supertype, ctx)?;
        }
    }
    let node =
        AExprBuilder::function(e.to_vec(), IRFunctionExpr::TruncArith(trunc_op), ctx.arena).node();
    // An exact quotient is Decimal(38, 0), as in PostgreSQL; others are Int64.
    if trunc_op == TruncArithOp::Rem || decimal {
        return Ok(Some(node));
    }
    Ok(Some(ctx.arena.add(AExpr::Cast {
        expr: node,
        dtype: DataType::Int64,
        options: CastOptions::Strict,
    })))
}

/// SQL `*` and `/` of exact numerics (decimal or integer, at least one decimal), instead of
/// the `max(s1, s2)` scale of the expression API. `*` keeps scale `s1 + s2` as the SQL standard
/// requires. `/` uses Snowflake's scale `max(s1, min(s1 + 6, 12))`, which depends only on the
/// scales, since Polars widens most decimal results to precision 38. `None` for ordinary
/// arithmetic.
fn decimal_arith(
    op: SqlBinaryOp,
    e: &[ExprIR],
    ctx: &mut ExprToIRContext,
) -> PolarsResult<Option<IRFunctionExpr>> {
    #[cfg(feature = "dtype-decimal")]
    {
        let exact_scale = |dt: &DataType| match dt {
            DataType::Decimal(_, s) => Some((*s, true)),
            dt if dt.is_integer() || matches!(dt, DataType::Unknown(UnknownKind::Int(_))) => {
                Some((0, false))
            },
            _ => None,
        };
        let left = exact_scale(e[0].dtype(ctx.schema, ctx.arena)?);
        let right = exact_scale(e[1].dtype(ctx.schema, ctx.arena)?);
        let (Some((s1, dec1)), Some((s2, dec2))) = (left, right) else {
            return Ok(None);
        };
        if !(dec1 || dec2) {
            return Ok(None);
        }
        let max_prec = polars_compute::decimal::DEC128_MAX_PREC;
        let (op, scale) = match op {
            SqlBinaryOp::Mul => {
                let scale = s1 + s2;
                polars_ensure!(
                    scale <= max_prec,
                    InvalidOperation: "numeric value out of range: multiplication result scale {} exceeds {}",
                    scale, max_prec
                );
                (DecimalArithOp::Mul, scale)
            },
            SqlBinaryOp::Div => (DecimalArithOp::Div, s1.max((s1 + 6).min(12))),
            _ => unreachable!(),
        };
        Ok(Some(IRFunctionExpr::DecimalArith { op, scale }))
    }
    #[cfg(not(feature = "dtype-decimal"))]
    {
        let _ = (op, e, ctx);
        Ok(None)
    }
}
