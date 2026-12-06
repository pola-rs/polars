use std::fmt::Write;

use polars_core::datatypes::AnyValue;
#[cfg(feature = "dtype-datetime")]
use polars_core::prelude::TimeZone;
use polars_core::prelude::{ChunkCompareEq, DataType, ExplodeOptions, NamedFrom, Schema, TimeUnit};
use polars_core::series::Series;
use polars_utils::pl_str::PlSmallStr;
use pyo3::prelude::*;
#[cfg(feature = "dtype-date")]
use pyo3::types::PyDate;
#[cfg(feature = "is_in")]
use pyo3::types::PyList;

use crate::prelude::*;

// Don't convert more than this amount of items to Python objects.
const LIST_ITEM_LIMIT: usize = 100;

#[cfg(feature = "is_in")]
pub(crate) enum IsInHaystack {
    Empty, // fast path for when haystack is empty; returns False
    Series(Series),
}

#[cfg(feature = "is_in")]
pub(crate) fn needle_isin_haystack(
    function: &IRFunctionExpr,
    needle: &DataType,
    lv: &LiteralValue,
    nulls_equal: bool,
    list_limit: Option<usize>,
) -> Option<IsInHaystack> {
    let haystack = lv.get_datatype();
    // Otherwise pyarrow would compare by its own coercion rules.
    if !haystack.is_list() || !function.membership_compares_in_needle_dtype(needle, &haystack) {
        return None;
    }

    // A null haystack gives null for every row, which `isin` can't express.
    let mut haystack_series = if let LiteralValue::Series(s) = lv
        && s.dtype().is_list()
        && s.len() == 1
        && s.null_count() == 0
    {
        s.explode(ExplodeOptions {
            empty_as_null: false,
            keep_nulls: false,
        })
        .ok()?
    } else if let Some(AnyValue::List(s)) = lv.to_any_value() {
        s
    } else {
        return None;
    };

    if !nulls_equal {
        haystack_series = haystack_series.drop_nulls();
    }
    // PyArrow's `isin` distinguishes `-0.0` from `0.0`, Polars does not.
    if haystack_series.dtype().is_float() && haystack_series.equal(0.0f64).ok()?.any() {
        let zeros = Series::new(PlSmallStr::EMPTY, [0.0f64, -0.0])
            .cast(haystack_series.dtype())
            .ok()?;
        haystack_series.append(&zeros).ok()?;
    }

    if list_limit.is_some_and(|limit| haystack_series.len() > limit) {
        return None;
    }
    if haystack_series.is_empty() {
        return Some(IsInHaystack::Empty);
    }
    // PyArrow has no `is_in` kernel for half floats. Checked after the empty list,
    // which needs no kernel.
    if matches!(needle, DataType::Float16) {
        return None;
    }
    Some(IsInHaystack::Series(haystack_series))
}

#[cfg(feature = "dtype-datetime")]
fn to_py_datetime(v: i64, tu: &TimeUnit, tz: Option<&TimeZone>) -> String {
    // note: `to_py_datetime` and the `Datetime`
    // dtype have to be in-scope on the python side
    match tz {
        None => format!("to_py_datetime({},'{}')", v, tu.to_ascii()),
        Some(tz) => format!("to_py_datetime({},'{}','{}')", v, tu.to_ascii(), tz),
    }
}

fn sanitize(name: &str) -> Option<&str> {
    if name.chars().all(|c| match c {
        ' ' => true,
        '-' => true,
        '_' => true,
        c => c.is_alphanumeric(),
    }) {
        Some(name)
    } else {
        None
    }
}

/// `AnyValue::dtype`, which panics for categorical values (their mapping is not
/// a data type).
fn any_value_dtype(av: &AnyValue<'_>) -> Option<DataType> {
    match av {
        #[cfg(feature = "dtype-categorical")]
        AnyValue::Categorical(..)
        | AnyValue::CategoricalOwned(..)
        | AnyValue::Enum(..)
        | AnyValue::EnumOwned(..) => None,
        av => Some(av.dtype()),
    }
}

/// `pl.col('a').struct.field('b')` -> `["a", "b"]`. `None` if not a plain
/// column rooting a `.struct.field(...)` chain.
#[cfg(feature = "dtype-struct")]
fn struct_field_path(node: Node, expr_arena: &Arena<AExpr>) -> Option<Vec<PlSmallStr>> {
    match expr_arena.get(node) {
        AExpr::Column(name) => Some(vec![name.clone()]),
        AExpr::Function {
            function: IRFunctionExpr::StructExpr(IRStructFunction::FieldByName(field_name)),
            input,
            ..
        } => {
            let mut path = struct_field_path(input.first()?.node(), expr_arena)?;
            path.push(field_name.clone());
            Some(path)
        },
        _ => None,
    }
}

/// Render a flat `Series` as a Python list literal, e.g. `[1,2,3]`.
///
/// Returns `None` for values we cannot faithfully (or safely) write out as
/// source text.
fn series_to_pyarrow_list(s: &Series) -> Option<String> {
    let mut list_repr = String::with_capacity(s.len() * 5);
    list_repr.push('[');
    for av in s.iter() {
        match av {
            AnyValue::Null => list_repr.push_str("None,"),
            AnyValue::Boolean(v) => {
                let s = if v { "True" } else { "False" };
                write!(list_repr, "{s},").unwrap();
            },
            #[cfg(feature = "dtype-datetime")]
            AnyValue::Datetime(v, tu, tz) => {
                let dtm = to_py_datetime(v, &tu, tz);
                write!(list_repr, "{dtm},").unwrap();
            },
            #[cfg(feature = "dtype-date")]
            AnyValue::Date(v) => {
                write!(list_repr, "to_py_date({v}),").unwrap();
            },
            AnyValue::String(s) => {
                let _ = sanitize(s)?;
                write!(list_repr, "{av},").unwrap();
            },
            // Hard to sanitize
            AnyValue::Binary(_) | AnyValue::List(_) => return None,
            #[cfg(feature = "dtype-array")]
            AnyValue::Array(_, _) => return None,
            #[cfg(feature = "dtype-struct")]
            AnyValue::Struct(_, _, _) => return None,
            // The `Display` impls round (floats to ~6 significant digits,
            // decimals through `f64` on the Python side), so a value in the
            // list would no longer match itself.
            #[cfg(feature = "dtype-decimal")]
            AnyValue::Decimal(_, _, _) => return None,
            av if any_value_dtype(&av).is_some_and(|dt| dt.is_float()) => {
                // Same rendering as a scalar literal; NaN and inf have no
                // Python literal.
                let v = av.extract::<f64>()?;
                if !v.is_finite() {
                    return None;
                }
                // `Debug` keeps the float a Python float literal (`1.0`, `1e20`).
                write!(list_repr, "{v:?},").unwrap();
            },
            av if any_value_dtype(&av).is_some_and(|dt| dt.is_integer()) => {
                // Not `{av}`: `AnyValue`'s `Display` inserts the configured
                // thousands separator (`1,000`).
                let v = av.extract::<i128>()?;
                write!(list_repr, "{v},").unwrap();
            },
            _ => return None,
        }
    }
    // pop last comma
    list_repr.pop();
    list_repr.push(']');
    Some(list_repr)
}

// Build an eval-able / AST-walker-compatible string predicate (e.g.
// `pa.compute.field('x') > pa.compute.scalar(1)`). Used by the iceberg and
// delta paths which feed the string into Python (delta `eval`s it,
// iceberg walks it via `try_convert_pyarrow_predicate`).
//
// `schema` is the scan output schema, used to resolve column dtypes so that
// only arithmetic provably equivalent to Polars' is lowered (see
// [`is_float64_arithmetic`]).
pub fn predicate_to_pa(
    predicate: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
) -> Option<String> {
    to_pa(predicate, expr_arena, schema, Some(LIST_ITEM_LIMIT))
}

/// [`predicate_to_pa`] with `is_in` lists of up to `list_limit` values (`None`: any length).
pub fn predicate_to_pa_with_list_limit(
    predicate: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    list_limit: Option<usize>,
) -> Option<String> {
    to_pa(predicate, expr_arena, schema, list_limit)
}

fn to_pa(
    predicate: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    list_limit: Option<usize>,
) -> Option<String> {
    match expr_arena.get(predicate) {
        AExpr::BinaryExpr { left, right, op } => match op {
            Operator::EqValidity | Operator::NotEqValidity => {
                validity_comparison_to_pa(*left, *right, *op, expr_arena, schema, list_limit)
            },
            Operator::Xor => {
                let (lhs, rhs) =
                    boolean_operands_to_pa(*left, *right, expr_arena, schema, list_limit)?;

                Some(format!("(({lhs} | {rhs}) & ~({lhs} & {rhs}))"))
            },
            op => {
                let symbol = binary_op_symbol(op)?;
                reject_inexact_arithmetic(*left, *right, *op, expr_arena, schema)?;

                if let Some(exact) = nan_exact_comparison(*left, *right, *op, expr_arena, schema) {
                    let pa = |n| to_pa(n, expr_arena, schema, list_limit);
                    return Some(match exact {
                        NanExact::OrNan(x, op, c) => {
                            let (x, c) = (pa(x)?, pa(c)?);
                            format!("(({x} {} {c}) | ({x}).is_nan())", binary_op_symbol(&op)?)
                        },
                        NanExact::IsNan(x) => format!("({}).is_nan()", pa(x)?),
                        NanExact::NotNan(x) => format!("~({}).is_nan()", pa(x)?),
                        NanExact::Const(x, value) => {
                            let x = pa(x)?;
                            let join = if value { "|" } else { "&" };
                            format!("(({x}).is_nan() {join} ~({x}).is_nan())")
                        },
                    });
                }

                if op.is_comparison()
                    && !comparison_is_exact(*left, *right, Some(*op), expr_arena, schema)
                {
                    return None;
                }
                // `&` and `|` are bitwise on integers, which PyArrow's Boolean kernels reject.
                if matches!(op, Operator::And | Operator::Or)
                    && !(is_boolean_dtype(*left, expr_arena, schema)
                        && is_boolean_dtype(*right, expr_arena, schema))
                {
                    return None;
                }

                let mut lhs = to_pa(*left, expr_arena, schema, list_limit)?;
                let rhs = to_pa(*right, expr_arena, schema, list_limit)?;

                if op.is_arithmetic() {
                    // PyArrow expressions define no reflected arithmetic operators, so a
                    // bare Python literal on the left raises `TypeError` instead of
                    // building an expression. (Comparisons are fine: Python falls back
                    // to the reflected comparison on the right-hand expression.)
                    if matches!(expr_arena.get(*left), AExpr::Literal(_))
                        && !lhs.starts_with("pa.compute.")
                    {
                        lhs = format!("pa.compute.scalar({lhs})");
                    }
                }

                Some(format!("({lhs} {symbol} {rhs})"))
            },
        },
        AExpr::Column(name) => {
            let name = sanitize(name)?;
            Some(format!("pa.compute.field('{name}')"))
        },
        // Only meaningful as the haystack of an `is_in`, which formats it itself.
        AExpr::Literal(LiteralValue::Series(_)) => None,
        AExpr::Literal(lv) => {
            let av = lv.to_any_value()?;
            let dtype = any_value_dtype(&av)?;
            match av.as_borrowed() {
                AnyValue::String(s) => {
                    let s = sanitize(s)?;
                    Some(format!("'{s}'"))
                },
                AnyValue::Boolean(val) => {
                    if val {
                        Some("pa.compute.scalar(True)".to_string())
                    } else {
                        Some("pa.compute.scalar(False)".to_string())
                    }
                },
                #[cfg(feature = "dtype-date")]
                AnyValue::Date(v) => Some(format!("to_py_date({v})")),
                #[cfg(feature = "dtype-datetime")]
                AnyValue::Datetime(v, tu, tz) => Some(to_py_datetime(v, &tu, tz)),
                AnyValue::Binary(_) | AnyValue::List(_) => None,
                #[cfg(feature = "dtype-array")]
                AnyValue::Array(_, _) => None,
                #[cfg(feature = "dtype-struct")]
                AnyValue::Struct(_, _, _) => None,
                av => {
                    if dtype.is_float() {
                        let val = av.extract::<f64>()?;
                        // `inf` is not a Python literal (NaN is special-cased by
                        // the consumers as a comparison operand).
                        if val.is_infinite() {
                            return None;
                        }
                        // `Debug` keeps the float a Python float literal (`1.0`, `1e20`).
                        Some(format!("{val:?}"))
                    } else if dtype.is_integer() {
                        let val = av.extract::<i64>()?;
                        Some(format!("{val}"))
                    } else {
                        None
                    }
                },
            }
        },
        #[cfg(feature = "is_in")]
        AExpr::Function {
            function:
                function @ IRFunctionExpr::Boolean(IRBooleanFunction::IsIn { nulls_equal, .. }),
            input,
            ..
        } => {
            let col = to_pa(input.first()?.node(), expr_arena, schema, list_limit)?;

            let AExpr::Literal(lv) = expr_arena.get(input.get(1)?.node()) else {
                return None;
            };
            let needle = input[0].dtype(schema, expr_arena).ok()?;
            match needle_isin_haystack(function, needle, lv, *nulls_equal, list_limit)? {
                IsInHaystack::Empty => Some("pa.compute.scalar(False)".to_string()),
                IsInHaystack::Series(s) => {
                    let values = series_to_pyarrow_list(&s)?;
                    Some(format!("({col}).isin({values})"))
                },
            }
        },
        #[cfg(feature = "is_between")]
        AExpr::Function {
            function: IRFunctionExpr::Boolean(IRBooleanFunction::IsBetween { closed }),
            input,
            ..
        } => {
            if !matches!(expr_arena.get(input.first()?.node()), AExpr::Column(_)) {
                None
            } else {
                let col = to_pa(input.first()?.node(), expr_arena, schema, list_limit)?;
                let left_cmp_op = match closed {
                    ClosedInterval::None | ClosedInterval::Right => Operator::Gt,
                    ClosedInterval::Both | ClosedInterval::Left => Operator::GtEq,
                };
                let right_cmp_op = match closed {
                    ClosedInterval::None | ClosedInterval::Left => Operator::Lt,
                    ClosedInterval::Both | ClosedInterval::Right => Operator::LtEq,
                };

                let (lower, upper) = (input.get(1)?.node(), input.get(2)?.node());
                let col_node = input.first()?.node();
                // Same rule as the `PyArrow` expression path (a NaN bound has no literal).
                if !(comparison_is_exact(col_node, lower, None, expr_arena, schema)
                    && comparison_is_exact(col_node, upper, None, expr_arena, schema))
                {
                    return None;
                }
                let lower = to_pa(lower, expr_arena, schema, list_limit)?;
                let upper = to_pa(upper, expr_arena, schema, list_limit)?;

                Some(format!(
                    "(({col} {left_cmp_op} {lower}) & ({col} {right_cmp_op} {upper}))"
                ))
            }
        },
        #[cfg(feature = "strings")]
        AExpr::Function {
            function: IRFunctionExpr::StringExpr(IRStringFunction::StartsWith),
            input,
            ..
        } => {
            let col = to_pa(input.first()?.node(), expr_arena, schema, list_limit)?;
            let AExpr::Literal(lv) = expr_arena.get(input.get(1)?.node()) else {
                return None;
            };
            let prefix = sanitize(lv.extract_str()?)?;
            Some(format!("pa.compute.starts_with({col}, pattern='{prefix}')"))
        },
        #[cfg(feature = "dtype-struct")]
        AExpr::Function {
            function: IRFunctionExpr::StructExpr(IRStructFunction::FieldByName(_)),
            ..
        } => {
            let path = struct_field_path(predicate, expr_arena)?;
            let quoted = path
                .iter()
                .map(|name| Some(format!("'{}'", sanitize(name)?)))
                .collect::<Option<Vec<_>>>()?;
            Some(format!("pa.compute.field({})", quoted.join(", ")))
        },
        AExpr::Function {
            function, input, ..
        } => {
            let input = input.first()?;
            if matches!(
                function, // note: only applies to primitive (non-decimal) numeric types
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNan | IRBooleanFunction::IsNotNan)
            ) {
                let dtype = input.dtype(schema, expr_arena).ok()?;
                if !dtype.is_primitive_numeric() && !dtype.is_null() {
                    return None;
                }
            }
            // `Not` is also the bitwise complement of an integer.
            if matches!(function, IRFunctionExpr::Boolean(IRBooleanFunction::Not))
                && !is_boolean_dtype(input.node(), expr_arena, schema)
            {
                return None;
            }
            let input = to_pa(input.node(), expr_arena, schema, list_limit)?;

            match function {
                IRFunctionExpr::Boolean(IRBooleanFunction::Not) => Some(format!("~({input})")),
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNull) => {
                    Some(format!("({input}).is_null()"))
                },
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNotNull) => {
                    Some(format!("~({input}).is_null()"))
                },
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNan) => {
                    Some(format!("({input}).is_nan()"))
                },
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNotNan) => {
                    Some(format!("~({input}).is_nan()"))
                },
                _ => None,
            }
        },
        _ => None,
    }
}

/// Lower `eq_missing` / `ne_missing` against a literal, where the null handling
/// can be spelled out with `is_null`. `None` for any other operands.
fn validity_comparison_to_pa(
    left: Node,
    right: Node,
    op: Operator,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    list_limit: Option<usize>,
) -> Option<String> {
    // The column is repeated in the output, so restrict this to plain columns.
    let (column, literal, lv) = match (expr_arena.get(left), expr_arena.get(right)) {
        (AExpr::Column(_), AExpr::Literal(lv)) => (left, right, lv),
        (AExpr::Literal(lv), AExpr::Column(_)) => (right, left, lv),
        _ => return None,
    };

    let eq = matches!(op, Operator::EqValidity);
    let column = to_pa(column, expr_arena, schema, list_limit)?;

    Some(if lv.is_null() {
        if eq {
            format!("({column}).is_null()")
        } else {
            format!("~({column}).is_null()")
        }
    } else {
        let literal = to_pa(literal, expr_arena, schema, list_limit)?;

        // A null column value is not equal to a non-null literal, whereas the
        // plain comparison would evaluate to null.
        if eq {
            format!("(({column} == {literal}) & ~({column}).is_null())")
        } else {
            format!("(({column} != {literal}) | ({column}).is_null())")
        }
    })
}

/// Lower both operands of a boolean-only operator, or `None` if either is not
/// known to be boolean.
fn boolean_operands_to_pa(
    left: Node,
    right: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    list_limit: Option<usize>,
) -> Option<(String, String)> {
    if !(returns_boolean(left, expr_arena) && returns_boolean(right, expr_arena)) {
        return None;
    }

    Some((
        to_pa(left, expr_arena, schema, list_limit)?,
        to_pa(right, expr_arena, schema, list_limit)?,
    ))
}

/// Whether the expression is known to be boolean without consulting the schema.
/// `^`, `&` and `|` are bitwise operations on integers, which PyArrow
/// expressions have no equivalent for.
fn returns_boolean(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    match expr_arena.get(node) {
        AExpr::BinaryExpr { left, right, op } => {
            op.is_comparison()
                || (op.is_bitwise()
                    && returns_boolean(*left, expr_arena)
                    && returns_boolean(*right, expr_arena))
        },
        AExpr::Literal(lv) => matches!(lv.get_datatype(), DataType::Boolean),
        AExpr::Function {
            function: IRFunctionExpr::Boolean(IRBooleanFunction::Not),
            input,
            ..
        } => {
            // `Not` is also the bitwise negation.
            input
                .first()
                .is_some_and(|e| returns_boolean(e.node(), expr_arena))
        },
        AExpr::Function {
            function: IRFunctionExpr::Boolean(_),
            ..
        } => true,
        _ => false,
    }
}

/// Whether `left op right` is `Float64` arithmetic that PyArrow's checked
/// kernels evaluate exactly like Polars, so the minterm containing it can be
/// pushed down without an engine-side residual.
///
/// Only `+`, `-` and `*` with (transitively) `Float64` operands qualify:
///
/// * Integer arithmetic is excluded: Polars wraps on overflow where PyArrow's
///   `*_checked` kernels raise.
/// * `TrueDivide` is excluded: Polars yields `inf`/`NaN` on division by zero
///   where PyArrow raises, and matching Polars' float-division output dtype
///   would need a dividend cast that loses precision (`Float32`) or errors on
///   large integers.
/// * Anything but plain numeric operands (temporal, string, boolean, decimal,
///   casts, ...) is excluded.
fn is_float64_arithmetic(
    left: Node,
    right: Node,
    op: Operator,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
) -> bool {
    if !matches!(op, Operator::Plus | Operator::Minus | Operator::Multiply) {
        return false;
    }

    fn operand_dtype(node: Node, expr_arena: &Arena<AExpr>, schema: &Schema) -> Option<DataType> {
        match expr_arena.get(node) {
            AExpr::Column(name) => schema.get(name).cloned(),
            AExpr::Literal(lv) => Some(lv.get_datatype()),
            AExpr::BinaryExpr { left, right, op }
                if is_float64_arithmetic(*left, *right, *op, expr_arena, schema) =>
            {
                Some(DataType::Float64)
            },
            _ => None,
        }
    }

    let (Some(left_dtype), Some(right_dtype)) = (
        operand_dtype(left, expr_arena, schema),
        operand_dtype(right, expr_arena, schema),
    ) else {
        return false;
    };

    // Both sides must be plain floats or integers, and at least one side must
    // already be `Float64` so the result is `Float64` rather than an integer
    // (wrapping) or `Float32` (different rounding) type.
    (left_dtype.is_float() || left_dtype.is_integer())
        && (right_dtype.is_float() || right_dtype.is_integer())
        && (matches!(left_dtype, DataType::Float64) || matches!(right_dtype, DataType::Float64))
}

/// The dtype of the expression at `node`, `None` if it cannot be determined.
fn expr_dtype(node: Node, expr_arena: &Arena<AExpr>, schema: &Schema) -> Option<DataType> {
    expr_arena
        .get(node)
        .to_dtype(&ToFieldContext::new(expr_arena, schema))
        .ok()
}

/// Whether `node` is a literal that is neither NaN nor null.
fn is_non_nan_literal(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    match expr_arena.get(node) {
        AExpr::Literal(LiteralValue::Series(_)) => false,
        AExpr::Literal(lv) => match lv.to_any_value() {
            Some(AnyValue::Float32(v)) => !v.is_nan(),
            Some(AnyValue::Float64(v)) => !v.is_nan(),
            // A null bound makes the comparison null in Polars for NaN, and false in
            // PyArrow once `&`ed with the other half of a range.
            Some(AnyValue::Null) | None => false,
            Some(_) => true,
        },
        _ => false,
    }
}

/// A float comparison of `x` with a literal, written so that PyArrow gives Polars' value for
/// every row, including NaN (the largest value, equal to itself) and null (stays null).
enum NanExact {
    /// `(x op c) | x.is_nan()`, for `op` being `>` or `>=` and `c` not NaN.
    OrNan(Node, Operator, Node),
    /// `x.is_nan()`.
    IsNan(Node),
    /// `~x.is_nan()`.
    NotNan(Node),
    /// A constant for every non-null `x`.
    Const(Node, bool),
}

/// The [`NanExact`] form of the comparison `left op right`, `None` where PyArrow's plain
/// comparison is already exact or [`comparison_is_exact`] declines it. Only a float
/// column-like operand against a literal is rewritten.
fn nan_exact_comparison(
    left: Node,
    right: Node,
    op: Operator,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
) -> Option<NanExact> {
    let is_literal = |n: Node| matches!(expr_arena.get(n), AExpr::Literal(lv) if !matches!(lv, LiteralValue::Series(_)));
    // Normalise to `x op lit`.
    let (x, lit, op) = match (is_literal(left), is_literal(right)) {
        (false, true) => (left, right, op),
        (true, false) => (right, left, op.swap_operands()?),
        _ => return None,
    };
    if !matches!(
        expr_dtype(x, expr_arena, schema)?,
        DataType::Float32 | DataType::Float64
    ) {
        return None;
    }
    let AExpr::Literal(lv) = expr_arena.get(lit) else {
        return None;
    };
    let is_nan = match lv.to_any_value()? {
        AnyValue::Float32(v) => v.is_nan(),
        AnyValue::Float64(v) => v.is_nan(),
        AnyValue::Null => return None,
        _ => false,
    };
    Some(match (is_nan, op) {
        (false, Operator::Gt | Operator::GtEq) => NanExact::OrNan(x, op, lit),
        (true, Operator::Eq | Operator::GtEq) => NanExact::IsNan(x),
        (true, Operator::NotEq | Operator::Lt) => NanExact::NotNan(x),
        (true, Operator::Gt) => NanExact::Const(x, false),
        (true, Operator::LtEq) => NanExact::Const(x, true),
        _ => return None,
    })
}

/// Whether PyArrow compares `left` with `right` like Polars. Not when:
/// * either is a float, unless the other side is a non-NaN literal and the
///   comparison is `X < c`, `X <= c`, `X == c` or `X != c` (or its mirror
///   image). Polars orders NaN above all values and equal to itself; PyArrow's
///   comparisons never match it, so only `>` and `>=` differ in result; those, and
///   comparisons with a NaN literal, are rewritten by [`nan_exact_comparison`]
///   before this is asked.
///   `op` is `None` for the bounds of `is_between`, whose other half is always
///   `<`/`<=`, which gives false for NaN in both engines;
/// * both are datetimes of different zones, which Polars rejects;
/// * either is nested (list, array, struct): PyArrow has no comparison kernel for it;
/// * either is an Enum or Categorical and the comparison is an ordering: Polars orders by
///   the category order, PyArrow by the strings. Equality is the same in both.
fn comparison_is_exact(
    left: Node,
    right: Node,
    op: Option<Operator>,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
) -> bool {
    match (
        expr_dtype(left, expr_arena, schema),
        expr_dtype(right, expr_arena, schema),
    ) {
        (Some(l), Some(r)) => {
            if l.is_nested() || r.is_nested() {
                return false;
            }
            let ordered = !matches!(op, Some(Operator::Eq | Operator::NotEq));
            if ordered && (l.is_enum() || l.is_categorical() || r.is_enum() || r.is_categorical()) {
                return false;
            }
            // PyArrow has no Float16 comparison kernels.
            if matches!(l, DataType::Float16) || matches!(r, DataType::Float16) {
                return false;
            }
            if l.is_float() || r.is_float() {
                // Whether the non-literal operand `X` is on the left.
                let x_left = if is_non_nan_literal(right, expr_arena) {
                    true
                } else if is_non_nan_literal(left, expr_arena) {
                    false
                } else {
                    return false;
                };
                return match op {
                    None => x_left,
                    Some(Operator::Eq | Operator::NotEq) => true,
                    Some(Operator::Lt | Operator::LtEq) => x_left,
                    Some(Operator::Gt | Operator::GtEq) => !x_left,
                    Some(_) => false,
                };
            }
            #[cfg(feature = "dtype-datetime")]
            if let (DataType::Datetime(_, l_tz), DataType::Datetime(_, r_tz)) = (&l, &r) {
                return l_tz == r_tz;
            }
            true
        },
        _ => false,
    }
}

fn is_boolean_dtype(node: Node, expr_arena: &Arena<AExpr>, schema: &Schema) -> bool {
    matches!(
        expr_dtype(node, expr_arena, schema),
        Some(DataType::Boolean)
    )
}

/// `None` if `op` is arithmetic that PyArrow may evaluate differently than
/// Polars, `Some(())` otherwise (including for non-arithmetic operators).
/// Shared by both lowering paths so they cannot diverge on what is safe to
/// push (see [`is_float64_arithmetic`]).
fn reject_inexact_arithmetic(
    left: Node,
    right: Node,
    op: Operator,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
) -> Option<()> {
    if op.is_arithmetic() && !is_float64_arithmetic(left, right, op, expr_arena, schema) {
        None
    } else {
        Some(())
    }
}

/// The Python operator reproducing `op` on a PyArrow expression, or `None` when
/// PyArrow has no equivalent. Mirrors [`binary_op_method`].
///
/// The arithmetic operators map onto PyArrow's *checked* kernels; this is
/// exact only for the `Float64` cases admitted by [`is_float64_arithmetic`].
fn binary_op_symbol(op: &Operator) -> Option<&'static str> {
    Some(match op {
        Operator::Eq => "==",
        Operator::NotEq => "!=",
        Operator::Lt => "<",
        Operator::LtEq => "<=",
        Operator::Gt => ">",
        Operator::GtEq => ">=",
        Operator::And | Operator::LogicalAnd => "&",
        Operator::Or | Operator::LogicalOr => "|",
        Operator::Plus => "+",
        Operator::Minus => "-",
        Operator::Multiply => "*",
        _ => return None,
    })
}

fn binary_op_method(op: &Operator) -> Option<&'static str> {
    Some(match op {
        Operator::Eq => "__eq__",
        Operator::NotEq => "__ne__",
        Operator::Lt => "__lt__",
        Operator::LtEq => "__le__",
        Operator::Gt => "__gt__",
        Operator::GtEq => "__ge__",
        Operator::And | Operator::LogicalAnd => "__and__",
        Operator::Or | Operator::LogicalOr => "__or__",
        Operator::Plus => "__add__",
        Operator::Minus => "__sub__",
        Operator::Multiply => "__mul__",
        _ => return None,
    })
}

#[cfg(feature = "dtype-datetime")]
fn pyarrow_timestamp_type<'py>(
    pa: &Bound<'py, PyModule>,
    unit: TimeUnit,
    zone: Option<&TimeZone>,
) -> Option<Bound<'py, PyAny>> {
    pa.call_method1("timestamp", (unit.to_ascii(), zone.map(|tz| tz.as_str())))
        .ok()
}

// The main engine of converting AnyValue to a python object
fn anyvalue_to_py<'py>(py: Python<'py>, av: AnyValue<'_>) -> Option<Bound<'py, PyAny>> {
    use pyo3::IntoPyObjectExt;

    let dtype = any_value_dtype(&av)?;
    match av.as_borrowed() {
        AnyValue::Null => Some(py.None().into_bound(py)),
        AnyValue::Boolean(v) => v.into_bound_py_any(py).ok(),
        AnyValue::String(s) => s.into_pyobject(py).ok().map(|b| b.into_any()),
        #[cfg(feature = "dtype-date")]
        AnyValue::Date(days) => {
            use chrono::Datelike;
            let date = chrono::NaiveDate::from_ymd_opt(1970, 1, 1)?
                .checked_add_signed(chrono::Duration::days(days as i64))?;
            PyDate::new(py, date.year(), date.month() as u8, date.day() as u8)
                .ok()
                .map(|b| b.into_any())
        },
        #[cfg(feature = "dtype-datetime")]
        AnyValue::Datetime(value, time_unit, time_zone) => {
            // Use the physical epoch count so Arrow gets the exact instant and dtype.
            let pa = py.import("pyarrow").ok()?;
            let dtype = pyarrow_timestamp_type(&pa, time_unit, time_zone)?;
            pa.call_method1("scalar", (value, dtype)).ok()
        },
        // TODO: Worth supporting?
        AnyValue::Binary(_) | AnyValue::List(_) => None,
        #[cfg(feature = "dtype-array")]
        AnyValue::Array(_, _) => None,
        #[cfg(feature = "dtype-struct")]
        AnyValue::Struct(_, _, _) => None,
        av => {
            if dtype.is_float() {
                // TODO: Opportunity to downcast
                let v = av.extract::<f64>()?;
                v.into_bound_py_any(py).ok()
            } else if dtype.is_integer() {
                let v = av.extract::<i64>()?;
                v.into_bound_py_any(py).ok()
            } else {
                None
            }
        },
    }
}

#[cfg(feature = "is_in")]
fn series_to_pyarrow_isin<'py>(
    py: Python<'py>,
    needle: &Bound<'py, PyAny>,
    haystack: &Series,
    needle_is_float: bool,
    nulls_equal: bool,
) -> Option<Bound<'py, PyAny>> {
    #[cfg(feature = "dtype-datetime")]
    if let DataType::Datetime(unit, zone) = haystack.dtype() {
        let pa = py.import("pyarrow").ok()?;
        let dtype = pyarrow_timestamp_type(&pa, *unit, zone.as_ref())?;
        let values: Vec<Option<i64>> = haystack.datetime().ok()?.physical().iter().collect();
        let values = pa.call_method1("array", (values, &dtype)).ok()?;
        return needle.call_method1("isin", (values,)).ok();
    }

    // Polars' membership matches every NaN, PyArrow's `isin` only one of the same
    // bit pattern: test for NaN apart from the other values.
    let mut has_nan = false;
    let mut items: Vec<Bound<'py, PyAny>> = Vec::with_capacity(haystack.len());
    for av in haystack.iter() {
        if av.is_nan() {
            has_nan = true;
            continue;
        }
        items.push(anyvalue_to_py(py, av)?);
    }
    if !has_nan {
        return needle
            .call_method1("isin", (PyList::new(py, &items).ok()?,))
            .ok();
    }
    // `is_nan` is only defined on floats. With `nulls_equal` a null would have to
    // match itself, which readers applying SQL null semantics (Lance) get wrong.
    if !needle_is_float || nulls_equal {
        return None;
    }
    let is_nan = needle.call_method0("is_nan").ok()?;
    if items.is_empty() {
        return Some(is_nan);
    }
    // Kleene `or`: a null needle stays null unless `isin` matched it as a value.
    needle
        .call_method1("isin", (PyList::new(py, &items).ok()?,))
        .ok()?
        .call_method1("__or__", (is_nan,))
        .ok()
}

// Convert an AExpr predicate to a pyarrow expression using python.
//
// `schema` is the scan output schema, used to resolve column dtypes so that
// only arithmetic provably equivalent to Polars' is lowered (see
// [`is_float64_arithmetic`]).
pub fn aexpr_to_pyarrow<'py>(
    py: Python<'py>,
    pc: &Bound<'py, PyAny>,
    predicate: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
) -> Option<Bound<'py, PyAny>> {
    aexpr_to_pyarrow_with_timestamp_ms_fields(py, pc, predicate, expr_arena, schema, &[])
}

/// Lower a predicate using the fields known to be native Arrow timestamp[ms].
pub fn aexpr_to_pyarrow_with_timestamp_ms_fields<'py>(
    py: Python<'py>,
    pc: &Bound<'py, PyAny>,
    predicate: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    arrow_timestamp_ms_fields: &[PlSmallStr],
) -> Option<Bound<'py, PyAny>> {
    aexpr_to_pyarrow_impl(
        py,
        pc,
        predicate,
        expr_arena,
        schema,
        arrow_timestamp_ms_fields,
        true,
    )
}

// `null_as_false` is set when a null result filters out the row just like
// `false` does, so the conversion may give `false` where Polars gives null.
fn aexpr_to_pyarrow_impl<'py>(
    py: Python<'py>,
    pc: &Bound<'py, PyAny>,
    node: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    arrow_timestamp_ms_fields: &[PlSmallStr],
    null_as_false: bool,
) -> Option<Bound<'py, PyAny>> {
    let convert_with_null_policy = |node, null_as_false| {
        aexpr_to_pyarrow_impl(
            py,
            pc,
            node,
            expr_arena,
            schema,
            arrow_timestamp_ms_fields,
            null_as_false,
        )
    };
    let convert = |node| convert_with_null_policy(node, false);
    let is_native_millisecond_field = |node| matches!(expr_arena.get(node), AExpr::Column(name) if arrow_timestamp_ms_fields.contains(name));
    // PyArrow has no kernels comparing an extension type to its storage type.
    let is_extension_column = |node| {
        matches!(
            expr_arena.get(node),
            AExpr::Column(name)
                if matches!(schema.get(name), Some(DataType::Extension(..)))
        )
    };
    let is_comparable = |node| {
        // Arrow date64 and timestamp[s] both import as Datetime(ms). Arrow
        // can compare the original values differently or overflow scaling seconds.
        !is_extension_column(node)
            && (!matches!(
                expr_arena.get(node),
                AExpr::Column(name)
                    if matches!(schema.get(name), Some(DataType::Datetime(TimeUnit::Milliseconds, _)))
            ) || is_native_millisecond_field(node))
    };
    match expr_arena.get(node) {
        AExpr::BinaryExpr { left, right, op } => {
            if matches!(op, Operator::Xor) {
                if !(returns_boolean(*left, expr_arena) && returns_boolean(*right, expr_arena)) {
                    return None;
                }

                let l = convert(*left)?;
                let r = convert(*right)?;
                let any = l.call_method1("__or__", (&r,)).ok()?;
                let both = l
                    .call_method1("__and__", (&r,))
                    .ok()?
                    .call_method0("__invert__")
                    .ok()?;

                return any.call_method1("__and__", (both,)).ok();
            }

            let method = binary_op_method(op)?;
            if op.is_comparison() && !(is_comparable(*left) && is_comparable(*right)) {
                return None;
            }
            reject_inexact_arithmetic(*left, *right, *op, expr_arena, schema)?;
            if let Some(exact) = nan_exact_comparison(*left, *right, *op, expr_arena, schema) {
                let call = |x: Bound<'py, PyAny>, m: &str, a: Option<Bound<'py, PyAny>>| match a {
                    Some(a) => x.call_method1(m, (a,)).ok(),
                    None => x.call_method0(m).ok(),
                };
                let is_nan = |x: Node| call(convert(x)?, "is_nan", None);
                return match exact {
                    NanExact::OrNan(x, op, c) => {
                        let cmp = call(convert(x)?, binary_op_method(&op)?, Some(convert(c)?))?;
                        call(cmp, "__or__", Some(is_nan(x)?))
                    },
                    NanExact::IsNan(x) => is_nan(x),
                    NanExact::NotNan(x) => call(is_nan(x)?, "__invert__", None),
                    NanExact::Const(x, value) => {
                        let (a, b) = (is_nan(x)?, call(is_nan(x)?, "__invert__", None)?);
                        call(a, if value { "__or__" } else { "__and__" }, Some(b))
                    },
                };
            }
            if op.is_comparison()
                && !comparison_is_exact(*left, *right, Some(*op), expr_arena, schema)
            {
                return None;
            }
            // `&` and `|` are bitwise on integers, which PyArrow's Boolean kernels reject.
            if matches!(op, Operator::And | Operator::Or)
                && !(is_boolean_dtype(*left, expr_arena, schema)
                    && is_boolean_dtype(*right, expr_arena, schema))
            {
                return None;
            }

            // Under Kleene logic a null operand of `&` or `|` gives the same
            // filter result as a `false` one.
            let operand_null_as_false = null_as_false
                && matches!(
                    op,
                    Operator::And | Operator::Or | Operator::LogicalAnd | Operator::LogicalOr
                );
            let l = convert_with_null_policy(*left, operand_null_as_false)?;
            let r = convert_with_null_policy(*right, operand_null_as_false)?;
            l.call_method1(method, (r,)).ok()
        },
        AExpr::Column(name) => pc.call_method1("field", (name,)).ok(),
        AExpr::Literal(LiteralValue::Series(_)) => None,
        AExpr::Literal(lv) => {
            let av = lv.to_any_value()?;
            let val = anyvalue_to_py(py, av)?;
            pc.call_method1("scalar", (val,)).ok()
        },
        #[cfg(feature = "is_in")]
        AExpr::Function {
            function:
                function @ IRFunctionExpr::Boolean(IRBooleanFunction::IsIn { nulls_equal, .. }),
            input,
            ..
        } => {
            let needle_node = input.first()?.node();
            if is_extension_column(needle_node) {
                return None;
            }
            let col = convert(needle_node)?;
            let rhs_node = input.get(1)?.node();

            let AExpr::Literal(lv) = expr_arena.get(rhs_node) else {
                return None;
            };
            let needle = input[0].dtype(schema, expr_arena).ok()?;
            let isin = match needle_isin_haystack(
                function,
                needle,
                lv,
                *nulls_equal,
                Some(LIST_ITEM_LIMIT),
            )? {
                IsInHaystack::Empty => pc.call_method1("scalar", (false,)).ok()?,
                IsInHaystack::Series(s) => {
                    if matches!(needle, DataType::Datetime(TimeUnit::Milliseconds, _))
                        && !is_native_millisecond_field(needle_node)
                    {
                        return None;
                    }
                    series_to_pyarrow_isin(py, &col, &s, needle.is_float(), *nulls_equal)?
                },
            };
            // PyArrow's `isin` gives `false` for a null needle, Polars gives null.
            // Plain `isin` is kept where possible, as readers such as Lance only
            // use their indices for that form.
            if *nulls_equal || null_as_false {
                return Some(isin);
            }

            let pa = py.import("pyarrow").ok()?;
            let null_bool = pa
                .call_method1("scalar", (py.None(), pa.call_method0("bool_").ok()?))
                .ok()?;
            let is_null = col.call_method0("is_null").ok()?;
            pc.call_method1("if_else", (is_null, null_bool, isin)).ok()
        },
        #[cfg(feature = "is_between")]
        AExpr::Function {
            function: IRFunctionExpr::Boolean(IRBooleanFunction::IsBetween { closed }),
            input,
            ..
        } => {
            if !matches!(expr_arena.get(input.first()?.node()), AExpr::Column(_))
                || !input.iter().all(|expr| is_comparable(expr.node()))
            {
                return None;
            }
            let col = convert(input.first()?.node())?;
            let left_method = match closed {
                ClosedInterval::None | ClosedInterval::Right => "__gt__",
                ClosedInterval::Both | ClosedInterval::Left => "__ge__",
            };
            let right_method = match closed {
                ClosedInterval::None | ClosedInterval::Left => "__lt__",
                ClosedInterval::Both | ClosedInterval::Right => "__le__",
            };

            let (lower, upper) = (input.get(1)?.node(), input.get(2)?.node());
            let col_node = input.first()?.node();
            if !(comparison_is_exact(col_node, lower, None, expr_arena, schema)
                && comparison_is_exact(col_node, upper, None, expr_arena, schema))
            {
                return None;
            }
            let lower = convert(lower)?;
            let upper = convert(upper)?;

            let lower_cmp = col.call_method1(left_method, (lower,)).ok()?;
            let upper_cmp = col.call_method1(right_method, (upper,)).ok()?;
            lower_cmp.call_method1("__and__", (upper_cmp,)).ok()
        },
        AExpr::Function {
            function, input, ..
        } => {
            let input = input.first()?;
            if matches!(
                function, // note: only applies to primitive (non-decimal) numeric types
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNan | IRBooleanFunction::IsNotNan)
            ) {
                let dtype = input.dtype(schema, expr_arena).ok()?;
                if !dtype.is_primitive_numeric() && !dtype.is_null() {
                    return None;
                }
            }
            // `Not` is also the bitwise complement of an integer.
            if matches!(function, IRFunctionExpr::Boolean(IRBooleanFunction::Not))
                && !is_boolean_dtype(input.node(), expr_arena, schema)
            {
                return None;
            }
            let input = convert(input.node())?;

            match function {
                IRFunctionExpr::Boolean(IRBooleanFunction::Not) => {
                    // ~ operator
                    input.call_method0("__invert__").ok()
                },
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNull) => {
                    input.call_method0("is_null").ok()
                },
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNotNull) => input
                    .call_method0("is_null")
                    .ok()?
                    .call_method0("__invert__")
                    .ok(),
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNan) => {
                    input.call_method0("is_nan").ok()
                },
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNotNan) => input
                    .call_method0("is_nan")
                    .ok()?
                    .call_method0("__invert__")
                    .ok(),
                _ => None,
            }
        },
        _ => None,
    }
}
