//! Timestamps of different time zones that meet in one operation. Where the types are known they
//! are cast here, else the operation is resolved during lowering (see [`SqlFunction`]).
use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::*;
use polars_lazy::prelude::*;
use polars_plan::dsl::{AggExpr, FunctionExpr, SqlBinaryOp, SqlFunction};
use polars_plan::plans::{
    align_operand_time_zones, align_time_zones, cast_time_zone, holds_timestamp,
};
use polars_plan::utils::{expr_to_leaf_column_names_iter, has_expr};

use crate::types::strip_utc_offset;

/// The types of values that meet.
enum Meeting {
    /// No time zones to align.
    Aligned,
    /// The type of each value; `Null` for one that takes any type.
    Known(Vec<DataType>),
    /// Values of unknown type may be timestamps of different time zones.
    Unknown,
}

/// Whether a value of type `dtype`, next to others, says that none of them is a timestamp.
fn excludes_timestamps(dtype: &DataType) -> bool {
    match dtype {
        DataType::Null | DataType::Date | DataType::Datetime(_, _) | DataType::Unknown(_) => false,
        // Structs with other fields may have a common type.
        DataType::Struct(_) => false,
        #[cfg(feature = "dtype-map")]
        DataType::Map(key, value) => excludes_timestamps(key) && excludes_timestamps(value),
        dtype => dtype.inner_dtype().is_none_or(excludes_timestamps),
    }
}

/// Whether `dtype` is neither a timestamp nor text, which timestamps next to it become. Nested
/// types may hold text.
fn rules_out_timestamps(dtype: &DataType) -> bool {
    excludes_timestamps(dtype) && !dtype.is_string() && !dtype.is_nested()
}

/// Whether `expr`, whose type may be unknown, takes its values from UTC timestamps in it.
pub(crate) fn gives_utc(expr: &Expr) -> bool {
    let is_utc = |dtype: &DataType| matches!(dtype, DataType::Datetime(_, Some(zone)) if *zone == TimeZone::UTC);
    match expr {
        Expr::Literal(lv) => is_utc(&lv.get_datatype()),
        Expr::Cast { dtype, .. } => dtype.as_literal().is_some_and(is_utc),
        Expr::BinaryExpr { left, op, right } => match op {
            Operator::Plus => gives_utc(left) || gives_utc(right),
            Operator::Minus => gives_utc(left),
            _ => false,
        },
        Expr::Ternary { truthy, falsy, .. } => gives_utc(truthy) || gives_utc(falsy),
        Expr::Over { function, .. } => gives_utc(function),
        Expr::Agg(
            AggExpr::Min { input, .. }
            | AggExpr::Max { input, .. }
            | AggExpr::First(input)
            | AggExpr::Last(input),
        ) => gives_utc(input),
        Expr::Function { input, function } => match function {
            FunctionExpr::Sql(SqlFunction::Binary(SqlBinaryOp::Minus)) | FunctionExpr::Shift => {
                gives_utc(&input[0])
            },
            // The results of the branches, without their conditions.
            FunctionExpr::Sql(SqlFunction::Case) => input.iter().step_by(2).any(gives_utc),
            FunctionExpr::Sql(
                SqlFunction::Binary(SqlBinaryOp::Plus)
                | SqlFunction::Coalesce
                | SqlFunction::Greatest
                | SqlFunction::Least,
            )
            | FunctionExpr::Coalesce
            | FunctionExpr::ShiftAndFill => input.iter().any(gives_utc),
            _ => false,
        },
        _ => false,
    }
}

fn meeting_types(
    values: &[&Expr],
    mut dtype_of: impl FnMut(&Expr) -> PolarsResult<Option<DataType>>,
) -> PolarsResult<Meeting> {
    // Literals are typed first, as they need no schema.
    for value in values {
        if let Expr::Literal(lv) = value
            && lv.extract_str().is_none()
            && (matches!(lv, LiteralValue::Dyn(_)) || rules_out_timestamps(&lv.get_datatype()))
        {
            return Ok(Meeting::Aligned);
        }
    }
    let mut dtypes = Vec::with_capacity(values.len());
    let (mut n_timestamps, mut n_unknown) = (0, 0);
    let mut excluded = false;
    let (mut has_string, mut has_offset) = (false, false);
    let (mut has_utc, mut has_other_zone) = (false, false);
    for value in values {
        let dtype = match value {
            // A string literal takes the type of the other values.
            Expr::Literal(lv) if let Some(s) = lv.extract_str() => {
                has_string = true;
                has_offset |= strip_utc_offset(s) != s;
                Some(DataType::Null)
            },
            Expr::Literal(lv) => Some(lv.get_datatype()),
            Expr::Cast { dtype, .. } if let Some(dtype) = dtype.as_literal() => Some(dtype.clone()),
            value => dtype_of(value)?,
        };
        match dtype {
            Some(dtype) if holds_timestamp(&dtype) => {
                n_timestamps += 1;
                if let DataType::Datetime(_, Some(zone)) = &dtype {
                    has_utc |= *zone == TimeZone::UTC;
                    has_other_zone |= *zone != TimeZone::UTC;
                }
                dtypes.push(dtype);
            },
            Some(DataType::Unknown(UnknownKind::Any)) | None => {
                has_utc |= gives_utc(value);
                // A selector may stand for several values.
                let is_selector = has_expr(value, |e| matches!(e, Expr::Selector(_)));
                n_unknown += 1 + usize::from(is_selector);
                dtypes.push(DataType::Null);
            },
            Some(dtype) if excludes_timestamps(&dtype) || dtype.is_unknown() => {
                if n_timestamps == 0 && rules_out_timestamps(&dtype) {
                    return Ok(Meeting::Aligned);
                }
                excluded = true;
                dtypes.push(dtype);
            },
            Some(dtype) => dtypes.push(dtype),
        }
    }
    Ok(match (n_timestamps, n_unknown) {
        (0 | 1, 0) | (0, 1) => Meeting::Aligned,
        (_, 0) => Meeting::Known(dtypes),
        _ if excluded => Meeting::Aligned,
        // A string is read in the time zone of the timestamps that are known, which must then
        // be that of the result.
        _ if !has_utc && (has_offset || (has_string && has_other_zone)) => Meeting::Aligned,
        _ => Meeting::Unknown,
    })
}

/// Casts `values`, which take one type, to the time zone they share (see [`align_time_zones`]).
/// Returns whether that is left to the lowering, as some of their types are unknown.
pub(crate) fn align_values(
    values: &mut [Expr],
    dtype_of: impl FnMut(&Expr) -> PolarsResult<Option<DataType>>,
) -> PolarsResult<bool> {
    let dtypes = match meeting_types(&values.iter().collect::<Vec<_>>(), dtype_of)? {
        Meeting::Aligned => return Ok(false),
        Meeting::Unknown => return Ok(true),
        Meeting::Known(dtypes) => dtypes,
    };
    if let Some(aligned) = align_time_zones(&dtypes) {
        for ((value, from), to) in values.iter_mut().zip(&dtypes).zip(&aligned) {
            *value = cast_value(std::mem::take(value), from, to)?;
        }
    }
    Ok(false)
}

/// [`align_values`] for the operands of a comparison or a subtraction (see
/// [`align_operand_time_zones`]).
pub(crate) fn align_operands(
    left: &mut Expr,
    right: &mut Expr,
    dtype_of: impl FnMut(&Expr) -> PolarsResult<Option<DataType>>,
) -> PolarsResult<bool> {
    let dtypes = match meeting_types(&[left, right], dtype_of)? {
        Meeting::Aligned => return Ok(false),
        Meeting::Unknown => return Ok(true),
        Meeting::Known(dtypes) => dtypes,
    };
    let is_constant = |e: &Expr| expr_to_leaf_column_names_iter(e).next().is_none();
    if dtypes[0] != dtypes[1]
        && let Some((left_to, right_to)) = align_operand_time_zones(
            &dtypes[0],
            &dtypes[1],
            is_constant(left),
            is_constant(right),
        )
    {
        *left = cast_value(std::mem::take(left), &dtypes[0], &left_to)?;
        *right = cast_value(std::mem::take(right), &dtypes[1], &right_to)?;
    }
    Ok(false)
}

/// [`align_values`] for two arguments of a function without a lowering of its own, each given
/// and returned with its type.
pub(crate) fn align_typed_pair(
    (left, left_dtype): (Expr, Option<DataType>),
    (right, right_dtype): (Expr, Option<DataType>),
) -> PolarsResult<[(Expr, Option<DataType>); 2]> {
    let may_be_timestamp = |dtype: &Option<DataType>| dtype.as_ref().is_none_or(holds_timestamp);
    match (left_dtype, right_dtype) {
        (Some(l), Some(r)) => {
            let Some(aligned) = align_time_zones(&[l.clone(), r.clone()]) else {
                return Ok([(left, Some(l)), (right, Some(r))]);
            };
            let [l_to, r_to] = <[DataType; 2]>::try_from(aligned).unwrap();
            Ok([
                (cast_value(left, &l, &l_to)?, Some(l_to)),
                (cast_value(right, &r, &r_to)?, Some(r_to)),
            ])
        },
        (l, r) if may_be_timestamp(&l) && may_be_timestamp(&r) => {
            let align = |e: &Expr, other: &Expr| {
                e.clone()
                    .map_binary(FunctionExpr::Sql(SqlFunction::AlignTimeZone), other.clone())
            };
            Ok([(align(&left, &right), l), (align(&right, &left), r)])
        },
        (l, r) => Ok([(left, l), (right, r)]),
    }
}

/// [`cast_time_zone`], of the value itself for a literal.
fn cast_value(value: Expr, from: &DataType, to: &DataType) -> PolarsResult<Expr> {
    Ok(match value {
        value if from == to => value,
        Expr::Literal(LiteralValue::Scalar(scalar)) if scalar.dtype().is_datetime() => {
            lit(scalar.cast_with_options(to, CastOptions::NonStrict)?)
        },
        value => cast_time_zone(value, from, to),
    })
}

/// An array and a value that may be in it, in one time zone. `element` is the type of the
/// elements of the array.
pub(crate) fn align_membership(
    (element, array): (&DataType, Expr),
    (dtype, value): (&DataType, Expr),
) -> [Expr; 2] {
    let is_constant = |e: &Expr| expr_to_leaf_column_names_iter(e).next().is_none();
    let aligned =
        align_operand_time_zones(element, dtype, is_constant(&array), is_constant(&value));
    let Some((element_to, to)) = aligned else {
        return [array, value];
    };
    let list = |dtype: &DataType| DataType::List(Box::new(dtype.clone()));
    [
        cast_time_zone(array, &list(element), &list(&element_to)),
        cast_time_zone(value, dtype, &to),
    ]
}

/// `values` as a `CASE` over `conditions`, the last value being that of `ELSE`, resolved during
/// lowering.
pub(crate) fn deferred_case(conditions: Vec<Expr>, mut values: Vec<Expr>) -> Expr {
    let otherwise = values.pop().unwrap();
    let mut input: Vec<Expr> = values
        .into_iter()
        .zip(conditions)
        .flat_map(|(value, condition)| [value, condition])
        .collect();
    input.push(otherwise);
    Expr::n_ary(FunctionExpr::Sql(SqlFunction::Case), input)
}

/// Casts the columns of `frames` that hold timestamps of different time zones, matching the
/// columns by `columns`: for each result column its name and type in each frame, if it is there.
/// `align` gives the types to cast to, if any.
pub(crate) fn align_frames(
    frames: Vec<LazyFrame>,
    columns: impl IntoIterator<Item = Vec<Option<(PlSmallStr, DataType)>>>,
    align: impl Fn(&[DataType]) -> Option<Vec<DataType>>,
) -> Vec<LazyFrame> {
    let mut casts: Vec<Vec<Expr>> = vec![Vec::new(); frames.len()];
    for column in columns {
        let dtypes: Vec<DataType> = column
            .iter()
            .map(|c| {
                c.as_ref()
                    .map_or(DataType::Null, |(_, dtype)| dtype.clone())
            })
            .collect();
        let Some(aligned) = align(&dtypes) else {
            continue;
        };
        for (i, (column, to)) in column.into_iter().zip(&aligned).enumerate() {
            if let Some((name, from)) = column
                && from != *to
            {
                casts[i].push(cast_time_zone(col(name.clone()), &from, to).alias(name));
            }
        }
    }
    frames
        .into_iter()
        .zip(casts)
        .map(|(lf, casts)| match casts.is_empty() {
            true => lf,
            false => lf.with_columns(casts),
        })
        .collect()
}
