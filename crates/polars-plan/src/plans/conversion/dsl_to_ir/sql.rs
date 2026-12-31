//! Lowering of [`SqlFunction`]s, once the operand dtypes are known.

use polars_core::utils::try_get_supertype;

use super::*;
use crate::plans::{AExprBuilder, align_operand_time_zones, align_time_zones};
#[cfg(all(feature = "strings", feature = "temporal", feature = "timezones"))]
use crate::plans::{common_temporal_dtype, iso_temporal_string, try_parse_temporal_strings};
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
            #[cfg(all(feature = "strings", feature = "temporal", feature = "timezones"))]
            if let Some(list) = read_literal_list(&e[1], &needle, ctx) {
                e[1] = list;
            }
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
        SqlFunction::NullIf => {
            read_temporal_strings(&mut e, 1, ctx)?;
            let value = e[0].node();
            let predicate = lower_binary(SqlBinaryOp::Eq, e, ctx)?;
            let null = ctx.arena.add(AExpr::Literal(LiteralValue::untyped_null()));
            Ok(ctx.arena.add(AExpr::Ternary {
                predicate,
                truthy: null,
                falsy: value,
            }))
        },
        SqlFunction::AlignTimeZone => {
            align_values(&mut e, 1, ctx)?;
            Ok(e[0].node())
        },
        SqlFunction::Coalesce => {
            read_temporal_strings(&mut e, 1, ctx)?;
            align_values(&mut e, 1, ctx)?;
            Ok(AExprBuilder::function(e, IRFunctionExpr::Coalesce, ctx.arena).node())
        },
        SqlFunction::Greatest => {
            read_temporal_strings(&mut e, 1, ctx)?;
            align_values(&mut e, 1, ctx)?;
            Ok(AExprBuilder::function(e, IRFunctionExpr::MaxHorizontal, ctx.arena).node())
        },
        SqlFunction::Least => {
            read_temporal_strings(&mut e, 1, ctx)?;
            align_values(&mut e, 1, ctx)?;
            Ok(AExprBuilder::function(e, IRFunctionExpr::MinHorizontal, ctx.arena).node())
        },
        SqlFunction::Case => {
            read_temporal_strings(&mut e, 2, ctx)?;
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

/// Reads the ISO string literals among every `step`th expression of `e` as the type that the
/// others share, see [`common_temporal_dtype`]. If one does not read, all stay as they are.
#[cfg(all(feature = "strings", feature = "temporal", feature = "timezones"))]
fn read_temporal_strings(
    e: &mut [ExprIR],
    step: usize,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<()> {
    let mut dtypes = Vec::with_capacity(e.len());
    let mut strings = Vec::new();
    for (i, e) in e.iter().enumerate().step_by(step) {
        match ctx.arena.get(e.node()) {
            AExpr::Literal(lv) if let Some(text) = lv.extract_str() => {
                strings.push((i, text.to_string()))
            },
            _ => dtypes.push(e.dtype(ctx.schema, ctx.arena)?.clone()),
        }
    }
    if strings.is_empty() {
        return Ok(());
    }
    let Some(dtype) = common_temporal_dtype(&dtypes) else {
        return Ok(());
    };
    let Some(strings) = strings
        .into_iter()
        .map(|(i, text)| Some((i, iso_temporal_string(&text, &dtype)?)))
        .collect::<Option<Vec<_>>>()
    else {
        return Ok(());
    };
    let mut nodes = Vec::with_capacity(strings.len());
    for (i, text) in strings {
        let ca = StringChunked::from_slice(PlSmallStr::EMPTY, &[text.as_str()]);
        let node = if let Some(value) = try_parse_temporal_strings(&ca, &dtype) {
            let value = Scalar::new(dtype.clone(), value.get(0)?.into_static());
            ctx.arena.add(AExpr::Literal(value.into()))
        } else if let DataType::Datetime(_, zone) = &dtype
            && let dtype = DataType::Datetime(TimeUnit::Milliseconds, zone.clone())
            && try_parse_temporal_strings(&ca, &dtype).is_some()
        {
            // The timestamp is out of the range of the time unit.
            return Ok(());
        } else {
            // A string that does not parse, such as '2020-02-30', fails when the query runs.
            let parse =
                lit(text)
                    .str()
                    .strptime(dtype.clone(), StrptimeOptions::default(), lit("latest"));
            to_expr_ir(&parse, ctx)?.node()
        };
        nodes.push((i, node));
    }
    for (i, node) in nodes {
        e[i] = ExprIR::new(node, e[i].output_name_inner().clone());
    }
    Ok(())
}

#[cfg(not(all(feature = "strings", feature = "temporal", feature = "timezones")))]
fn read_temporal_strings(
    _e: &mut [ExprIR],
    _step: usize,
    _ctx: &mut ExprToIRContext,
) -> PolarsResult<()> {
    Ok(())
}

/// The literal list `e` with its strings read as values of the type of `needle`, if that is
/// temporal. `None` if one does not read.
#[cfg(all(
    feature = "is_in",
    feature = "strings",
    feature = "temporal",
    feature = "timezones"
))]
fn read_literal_list(e: &ExprIR, needle: &DataType, ctx: &mut ExprToIRContext) -> Option<ExprIR> {
    let AExpr::Literal(LiteralValue::Scalar(scalar)) = ctx.arena.get(e.node()) else {
        return None;
    };
    let AnyValue::List(values) = scalar.value() else {
        return None;
    };
    if !matches!(
        needle,
        DataType::Date | DataType::Time | DataType::Datetime(_, _)
    ) {
        return None;
    }
    let values = try_parse_temporal_strings(values.str().ok()?, needle)?;
    let list = Scalar::new(
        DataType::List(Box::new(needle.clone())),
        AnyValue::List(values),
    );
    let node = ctx.arena.add(AExpr::Literal(list.into()));
    Some(ExprIR::new(node, e.output_name_inner().clone()))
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
    if op.is_comparison() || op == SqlBinaryOp::Minus {
        read_temporal_strings(&mut e, 1, ctx)?;
    }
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

/// SQL `*` and `/` of exact numerics (decimal or integer, at least one decimal), with the
/// scale of [`DecimalArithOp::sql_scale`] instead of the `max(s1, s2)` of the expression API.
/// `None` for ordinary arithmetic.
fn decimal_arith(
    op: SqlBinaryOp,
    e: &[ExprIR],
    ctx: &mut ExprToIRContext,
) -> PolarsResult<Option<IRFunctionExpr>> {
    #[cfg(feature = "dtype-decimal")]
    {
        let max_prec = polars_compute::decimal::DEC128_MAX_PREC;
        let prec_scale = |dt: &DataType| match dt {
            DataType::Decimal(p, s) => Some((*p, *s)),
            dt if dt.is_integer() => Some((max_prec, 0)),
            _ => None,
        };
        let left = e[0].dtype(ctx.schema, ctx.arena)?;
        let right = e[1].dtype(ctx.schema, ctx.arena)?;
        if !(left.is_decimal() || right.is_decimal()) {
            return Ok(None);
        }
        let (Some(left), Some(right)) = (prec_scale(left), prec_scale(right)) else {
            return Ok(None);
        };
        let op = match op {
            SqlBinaryOp::Mul => DecimalArithOp::Mul,
            SqlBinaryOp::Div => DecimalArithOp::Div,
            _ => unreachable!(),
        };
        let scale = op.sql_scale(left, right, || reads_quotient(e, ctx));
        // Without the plan, a column can be a quotient whose products have fewer decimals.
        polars_ensure!(
            scale <= max_prec || ctx.input.is_none(),
            InvalidOperation: "numeric value out of range: multiplication result scale {} exceeds {}",
            scale, max_prec
        );
        let scale = scale.min(max_prec);
        Ok(Some(IRFunctionExpr::DecimalArith { op, scale }))
    }
    #[cfg(not(feature = "dtype-decimal"))]
    {
        let _ = (op, e, ctx);
        Ok(None)
    }
}

/// Whether the value of any of `exprs` is computed from an SQL decimal quotient, also one that an
/// earlier plan node computes.
#[cfg(feature = "dtype-decimal")]
fn reads_quotient(exprs: &[ExprIR], ctx: &ExprToIRContext) -> bool {
    let plan_node = ctx.input.map(|(node, _)| node);
    let mut stack: Vec<_> = exprs.iter().map(|e| (e.node(), plan_node)).collect();
    let mut columns = Vec::new();
    let mut seen = PlIndexSet::new();
    let mut inputs = Vec::new();
    while let Some((node, plan_node)) = stack.pop() {
        match ctx.arena.get(node) {
            AExpr::Function {
                function:
                    IRFunctionExpr::DecimalArith {
                        op: DecimalArithOp::Div,
                        ..
                    },
                ..
            } => return true,
            AExpr::Column(name) => columns.extend(plan_node.map(|n| (n, name.clone()))),
            // The other inputs only select or order the values.
            AExpr::Ternary { truthy, falsy, .. } => inputs.extend([*truthy, *falsy]),
            AExpr::Filter { input: value, .. }
            | AExpr::Slice { input: value, .. }
            | AExpr::Gather { expr: value, .. }
            | AExpr::SortBy { expr: value, .. }
            | AExpr::Over {
                function: value, ..
            } => inputs.push(*value),
            ae => ae.children_rev(&mut inputs),
        }
        stack.extend(inputs.drain(..).map(|n| (n, plan_node)));

        let Some((_, lp_arena)) = ctx.input else {
            continue;
        };
        while let Some((plan_node, name)) = columns.pop() {
            if !seen.insert((plan_node, name.clone())) {
                continue;
            }
            let ir = lp_arena.get(plan_node);
            let computed = match ir {
                IR::Select { input, expr, .. } => Some((*input, expr.as_slice(), [].as_slice())),
                IR::HStack { input, exprs, .. } | IR::Window { input, exprs, .. } => {
                    Some((*input, exprs.as_slice(), [].as_slice()))
                },
                IR::GroupBy {
                    input, keys, aggs, ..
                } => Some((*input, keys.as_slice(), aggs.as_slice())),
                _ => None,
            };
            if let Some((input, a, b)) = computed
                && let Some(e) = a.iter().chain(b).find(|e| *e.output_name() == name)
            {
                stack.push((e.node(), Some(input)));
                continue;
            }
            let has_column = |node: Node, name: &str| {
                let schema = lp_arena.get(node).schema(lp_arena);
                schema.contains(name)
            };
            if let IR::Join {
                input_left,
                input_right,
                schema,
                options,
            } = ir
            {
                let suffix = options.args.suffix();
                let in_left = has_column(*input_left, &name);
                if in_left {
                    columns.push((*input_left, name.clone()));
                }
                if has_column(*input_right, &name) {
                    // Without a suffixed column, `name` holds the values of both sides.
                    if !in_left || !schema.contains(&format_pl_smallstr!("{name}{suffix}")) {
                        columns.push((*input_right, name));
                    }
                } else if !in_left && let Some(name) = name.strip_suffix(suffix.as_str()) {
                    columns.push((*input_right, name.into()));
                }
                continue;
            }
            for input in ir.inputs() {
                if has_column(input, &name) {
                    columns.push((input, name.clone()));
                }
            }
        }
    }
    false
}
