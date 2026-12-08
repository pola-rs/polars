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

/// A timestamp as a typed scalar: a Python datetime has microsecond precision and years 1 to
/// 9999 only, which `to_py_datetime` raises for.
#[cfg(feature = "dtype-datetime")]
fn to_pa_timestamp(v: i64, tu: &TimeUnit, tz: Option<&TimeZone>) -> String {
    match tz {
        None => format!("pa.scalar({v}, pa.timestamp('{}'))", tu.to_ascii()),
        Some(tz) => format!("pa.scalar({v}, pa.timestamp('{}', '{tz}'))", tu.to_ascii()),
    }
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
fn series_to_pyarrow_list(s: &Series, exact: bool) -> Option<String> {
    // The nanoseconds of a timestamp are kept by an array of the type.
    #[cfg(feature = "dtype-datetime")]
    if exact && let DataType::Datetime(unit, tz) = s.dtype() {
        let values = s
            .datetime()
            .ok()?
            .physical()
            .iter()
            .map(|v| v.map_or_else(|| "None".to_string(), |v| v.to_string()))
            .collect::<Vec<_>>()
            .join(",");
        let tz = tz.as_ref().map_or(String::new(), |tz| format!(", '{tz}'"));
        let unit = unit.to_ascii();
        return Some(format!("pa.array([{values}], pa.timestamp('{unit}'{tz}))"));
    }
    #[cfg(feature = "dtype-date")]
    if exact && matches!(s.dtype(), DataType::Date) {
        let values = s
            .date()
            .ok()?
            .physical()
            .iter()
            .map(|v| v.map_or_else(|| "None".to_string(), |v| v.to_string()))
            .collect::<Vec<_>>()
            .join(",");
        return Some(format!("pa.array([{values}], pa.date32())"));
    }
    let _ = exact;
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

/// Who reads a string predicate, which decides how float tests and NaN are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaTarget {
    /// Evaluated as a PyArrow expression (Delta, user resolvers). Only what the [`Allowlist`]
    /// admits is written, as for the PyArrow-object converter.
    PyArrow,
    /// Walked by Iceberg's AST converter, which prunes by NaN counts and handles NaN itself
    /// (`is_nan`, NaN literals): rendered as it always was.
    Iceberg,
}

/// [`PaTarget`] as the recursion carries it.
#[derive(Clone, Copy)]
enum Dialect {
    Iceberg,
    /// `and_or_only`: every ancestor up to the predicate root is `&` or `|`.
    PyArrow {
        and_or_only: bool,
    },
}

impl From<PaTarget> for Dialect {
    fn from(target: PaTarget) -> Self {
        match target {
            PaTarget::PyArrow => Dialect::PyArrow { and_or_only: true },
            PaTarget::Iceberg => Dialect::Iceberg,
        }
    }
}

impl Dialect {
    /// The dialect for the operands of a node that is `&`/`|` (`and_or`) or anything else.
    fn operands(self, and_or: bool) -> Self {
        match self {
            Dialect::PyArrow { and_or_only } => Dialect::PyArrow {
                and_or_only: and_or_only && and_or,
            },
            Dialect::Iceberg => Dialect::Iceberg,
        }
    }

    /// Whether a null result may be written as `false`: the rows are filtered out alike.
    #[cfg_attr(not(feature = "is_in"), allow(dead_code))]
    fn null_as_false(self) -> bool {
        matches!(self, Dialect::PyArrow { and_or_only: true })
    }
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
    target: PaTarget,
) -> Option<String> {
    predicate_to_pa_with_list_limit(predicate, expr_arena, schema, Some(LIST_ITEM_LIMIT), target)
}

/// [`predicate_to_pa`] with `is_in` lists of up to `list_limit` values (`None`: any length).
pub fn predicate_to_pa_with_list_limit(
    predicate: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    list_limit: Option<usize>,
    target: PaTarget,
) -> Option<String> {
    if matches!(target, PaTarget::PyArrow)
        && !Allowlist::new(expr_arena, schema, false, None, &[], list_limit, true)
            .allows(predicate, true)
    {
        return None;
    }
    to_pa(predicate, expr_arena, schema, list_limit, target.into())
}

/// [`to_pa`] of an operand of a comparison with `other`. For PyArrow, an integer literal
/// compared with a `UInt64` column is a `UInt64` scalar: Arrow compares it with an `Int64` one
/// as `Int64` and fails for a value beyond that.
fn to_pa_beside(
    node: Node,
    other: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    list_limit: Option<usize>,
    dialect: Dialect,
) -> Option<String> {
    if matches!(dialect, Dialect::PyArrow { .. })
        && is_uint64(other, expr_arena, schema)
        && let AExpr::Literal(lv) = expr_arena.get(node)
        && let Some(av) = lv.to_any_value()
        && any_value_dtype(&av).is_some_and(|dtype| dtype.is_integer())
    {
        return Some(format!("pa.scalar({}, pa.uint64())", av.extract::<u64>()?));
    }
    to_pa(node, expr_arena, schema, list_limit, dialect)
}

fn to_pa(
    predicate: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    list_limit: Option<usize>,
    dialect: Dialect,
) -> Option<String> {
    #[cfg_attr(not(feature = "is_in"), allow(unused_variables))]
    let node_dialect = dialect;
    // Operands of anything but `&` and `|` are no longer below `&`/`|` alone.
    let and_or_dialect = dialect.operands(true);
    let dialect = dialect.operands(false);
    match expr_arena.get(predicate) {
        AExpr::BinaryExpr { left, right, op } => match op {
            Operator::EqValidity | Operator::NotEqValidity => validity_comparison_to_pa(
                *left, *right, *op, expr_arena, schema, list_limit, dialect,
            ),
            Operator::Xor => {
                let (lhs, rhs) =
                    boolean_operands_to_pa(*left, *right, expr_arena, schema, list_limit, dialect)?;

                Some(format!("(({lhs} | {rhs}) & ~({lhs} & {rhs}))"))
            },
            op => {
                let symbol = binary_op_symbol(op)?;
                if op.is_comparison()
                    && (is_float16_column(*left, expr_arena, schema)
                        || is_float16_column(*right, expr_arena, schema))
                {
                    return None;
                }
                reject_inexact_arithmetic(*left, *right, *op, expr_arena, schema)?;

                let operand_dialect = if matches!(
                    op,
                    Operator::And | Operator::Or | Operator::LogicalAnd | Operator::LogicalOr
                ) {
                    and_or_dialect
                } else {
                    dialect
                };
                let mut lhs = to_pa_beside(
                    *left,
                    *right,
                    expr_arena,
                    schema,
                    list_limit,
                    operand_dialect,
                )?;
                let rhs = to_pa_beside(
                    *right,
                    *left,
                    expr_arena,
                    schema,
                    list_limit,
                    operand_dialect,
                )?;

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
                AnyValue::Date(v) => Some(if matches!(dialect, Dialect::PyArrow { .. }) {
                    format!("pa.scalar({v}, pa.date32())")
                } else {
                    format!("to_py_date({v})")
                }),
                #[cfg(feature = "dtype-datetime")]
                AnyValue::Datetime(v, tu, tz) => {
                    Some(if matches!(dialect, Dialect::PyArrow { .. }) {
                        to_pa_timestamp(v, &tu, tz)
                    } else {
                        to_py_datetime(v, &tu, tz)
                    })
                },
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
            let col = to_pa(
                input.first()?.node(),
                expr_arena,
                schema,
                list_limit,
                dialect,
            )?;

            let AExpr::Literal(lv) = expr_arena.get(input.get(1)?.node()) else {
                return None;
            };
            let needle = input[0].dtype(schema, expr_arena).ok()?;
            // Iceberg does not match the strings of a `Categorical` or `Enum`, as before.
            let needle = match node_dialect {
                Dialect::PyArrow { .. } => membership_dtype(needle),
                Dialect::Iceberg => needle.clone(),
            };
            let isin = match needle_isin_haystack(function, &needle, lv, *nulls_equal, list_limit)?
            {
                IsInHaystack::Empty => "pa.compute.scalar(False)".to_string(),
                IsInHaystack::Series(s) => {
                    let values = series_to_pyarrow_list(
                        &s,
                        matches!(node_dialect, Dialect::PyArrow { .. }),
                    )?;
                    format!("({col}).isin({values})")
                },
            };
            // `isin` gives `false` for a null needle, Polars null: told apart only where the
            // result is not taken as `false` anyway.
            if matches!(node_dialect, Dialect::PyArrow { .. })
                && !*nulls_equal
                && !node_dialect.null_as_false()
            {
                return Some(format!(
                    "pa.compute.if_else(({col}).is_null(), pa.scalar(None, pa.bool_()), {isin})"
                ));
            }
            Some(isin)
        },
        #[cfg(feature = "is_between")]
        AExpr::Function {
            function: IRFunctionExpr::Boolean(IRBooleanFunction::IsBetween { closed }),
            input,
            ..
        } => {
            if !matches!(expr_arena.get(input.first()?.node()), AExpr::Column(_))
                || is_float16_column(input.first()?.node(), expr_arena, schema)
            {
                None
            } else {
                let col = to_pa(
                    input.first()?.node(),
                    expr_arena,
                    schema,
                    list_limit,
                    dialect,
                )?;
                let left_cmp_op = match closed {
                    ClosedInterval::None | ClosedInterval::Right => Operator::Gt,
                    ClosedInterval::Both | ClosedInterval::Left => Operator::GtEq,
                };
                let right_cmp_op = match closed {
                    ClosedInterval::None | ClosedInterval::Left => Operator::Lt,
                    ClosedInterval::Both | ClosedInterval::Right => Operator::LtEq,
                };

                let lower = to_pa_beside(
                    input.get(1)?.node(),
                    input.first()?.node(),
                    expr_arena,
                    schema,
                    list_limit,
                    dialect,
                )?;
                let upper = to_pa_beside(
                    input.get(2)?.node(),
                    input.first()?.node(),
                    expr_arena,
                    schema,
                    list_limit,
                    dialect,
                )?;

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
            let col = to_pa(
                input.first()?.node(),
                expr_arena,
                schema,
                list_limit,
                dialect,
            )?;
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
            // Only Iceberg gets here with NaN: it prunes by NaN value counts, not by min/max
            // statistics that ignore NaN.
            if matches!(
                function, // note: only applies to primitive (non-decimal) numeric types
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNan | IRBooleanFunction::IsNotNan)
            ) {
                let dtype = input.dtype(schema, expr_arena).ok()?;
                if !dtype.is_primitive_numeric() && !dtype.is_null() {
                    return None;
                }
            }
            let input = to_pa(input.node(), expr_arena, schema, list_limit, dialect)?;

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
    dialect: Dialect,
) -> Option<String> {
    // The column is repeated in the output, so restrict this to plain columns.
    let (column, literal, lv) = match (expr_arena.get(left), expr_arena.get(right)) {
        (AExpr::Column(_), AExpr::Literal(lv)) => (left, right, lv),
        (AExpr::Literal(lv), AExpr::Column(_)) => (right, left, lv),
        _ => return None,
    };

    let eq = matches!(op, Operator::EqValidity);
    let column_node = column;
    let column = to_pa(column, expr_arena, schema, list_limit, dialect)?;

    Some(if lv.is_null() {
        if eq {
            format!("({column}).is_null()")
        } else {
            format!("~({column}).is_null()")
        }
    } else {
        let literal = to_pa_beside(
            literal,
            column_node,
            expr_arena,
            schema,
            list_limit,
            dialect,
        )?;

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
    dialect: Dialect,
) -> Option<(String, String)> {
    if !(returns_boolean(left, expr_arena) && returns_boolean(right, expr_arena)) {
        return None;
    }

    Some((
        to_pa(left, expr_arena, schema, list_limit, dialect)?,
        to_pa(right, expr_arena, schema, list_limit, dialect)?,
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
#[expect(
    dead_code,
    reason = "used by the exactness checks of the predicate translation"
)]
fn expr_dtype(node: Node, expr_arena: &Arena<AExpr>, schema: &Schema) -> Option<DataType> {
    expr_arena
        .get(node)
        .to_dtype(&ToFieldContext::new(expr_arena, schema))
        .ok()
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

/// Whether the instant is representable in nanoseconds. Lance converts every timestamp
/// predicate to nanoseconds and overflows outside this range, silently matching other
/// rows. Only applied for Lance (`lance_semantics`).
#[cfg(feature = "dtype-datetime")]
fn fits_in_nanoseconds(value: i64, unit: TimeUnit) -> bool {
    match unit {
        TimeUnit::Nanoseconds => true,
        TimeUnit::Microseconds => value.checked_mul(1_000).is_some(),
        TimeUnit::Milliseconds => value.checked_mul(1_000_000).is_some(),
    }
}

// The main engine of converting AnyValue to a python object
fn anyvalue_to_py<'py>(
    py: Python<'py>,
    av: AnyValue<'_>,
    #[cfg_attr(not(feature = "dtype-datetime"), allow(unused_variables))] lance_semantics: bool,
) -> Option<Bound<'py, PyAny>> {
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
            if lance_semantics && !fits_in_nanoseconds(value, time_unit) {
                return None;
            }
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

/// Whether the expression is a half float column. PyArrow has no kernels comparing
/// one to a wider float.
fn is_float16_column(node: Node, expr_arena: &Arena<AExpr>, schema: &Schema) -> bool {
    matches!(
        expr_arena.get(node),
        AExpr::Column(name) if matches!(schema.get(name), Some(DataType::Float16))
    )
}

#[cfg(feature = "is_in")]
fn series_to_pyarrow_isin<'py>(
    py: Python<'py>,
    needle: &Bound<'py, PyAny>,
    haystack: &Series,
    lance_semantics: bool,
) -> Option<Bound<'py, PyAny>> {
    #[cfg(feature = "dtype-datetime")]
    if let DataType::Datetime(unit, zone) = haystack.dtype() {
        let pa = py.import("pyarrow").ok()?;
        let dtype = pyarrow_timestamp_type(&pa, *unit, zone.as_ref())?;
        let mut values: Vec<Option<i64>> = haystack.datetime().ok()?.physical().iter().collect();
        let mut dtype = dtype;
        if lance_semantics {
            if values
                .iter()
                .flatten()
                .any(|v| !fits_in_nanoseconds(*v, *unit))
            {
                return None;
            }
            // Lance cannot turn a nanosecond literal into a filter, and drops its index
            // for it, but takes the same whole-microsecond instants as microseconds.
            if *unit == TimeUnit::Nanoseconds && values.iter().flatten().all(|v| v % 1000 == 0) {
                for v in values.iter_mut().flatten() {
                    *v /= 1000;
                }
                dtype = pyarrow_timestamp_type(&pa, TimeUnit::Microseconds, zone.as_ref())?;
            }
        }
        let values = pa.call_method1("array", (values, &dtype)).ok()?;
        return needle.call_method1("isin", (values,)).ok();
    }

    // Polars' membership matches every NaN, PyArrow's `isin` only one of the same
    // bit pattern, and neither `is_nan` nor Parquet row group pruning (which
    // ignores NaN in the statistics) can stand in: keep NaN lists in Polars.
    let mut items: Vec<Bound<'py, PyAny>> = Vec::with_capacity(haystack.len());
    for av in haystack.iter() {
        if av.is_nan() {
            return None;
        }
        items.push(anyvalue_to_py(py, av, lance_semantics)?);
    }
    needle
        .call_method1("isin", (PyList::new(py, &items).ok()?,))
        .ok()
}

/// The dtype whose values a membership list holds: a `Categorical` or `Enum` is matched by its
/// strings.
fn membership_dtype(dtype: &DataType) -> DataType {
    #[cfg(feature = "dtype-categorical")]
    if matches!(dtype, DataType::Categorical(..) | DataType::Enum(..)) {
        return DataType::String;
    }
    dtype.clone()
}

/// Whether the node is a column or struct field of dtype `UInt64`.
fn is_uint64(node: Node, expr_arena: &Arena<AExpr>, schema: &Schema) -> bool {
    match expr_arena.get(node) {
        AExpr::Column(name) => schema.get(name) == Some(&DataType::UInt64),
        #[cfg(feature = "dtype-struct")]
        AExpr::Function {
            function: IRFunctionExpr::StructExpr(IRStructFunction::FieldByName(_)),
            ..
        } => expr_arena
            .get(node)
            .to_dtype(&ToFieldContext::new(expr_arena, schema))
            .is_ok_and(|dtype| dtype == DataType::UInt64),
        _ => false,
    }
}

/// The class of values an operand holds, for the dtypes a predicate may be pushed on.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Int,
    /// `Float32` and `Float64` only, and only in the tests listed at [`Allowlist`].
    Float,
    Boolean,
    String,
    /// `Categorical` and `Enum`: Arrow evaluates the comparison with a string on the
    /// dictionary, which is `==`, `!=` and `is_in` only (the order of categories is not the
    /// order of strings).
    Categorical,
    Date,
    Datetime,
}

fn kind_of(dtype: &DataType) -> Option<Kind> {
    Some(match dtype {
        DataType::Int8
        | DataType::Int16
        | DataType::Int32
        | DataType::Int64
        | DataType::UInt8
        | DataType::UInt16
        | DataType::UInt32
        | DataType::UInt64 => Kind::Int,
        DataType::Float32 | DataType::Float64 => Kind::Float,
        DataType::Boolean => Kind::Boolean,
        DataType::String => Kind::String,
        #[cfg(feature = "dtype-categorical")]
        DataType::Categorical(..) | DataType::Enum(..) => Kind::Categorical,
        DataType::Date => Kind::Date,
        DataType::Datetime(..) => Kind::Datetime,
        _ => return None,
    })
}

/// A literal operand.
struct Lit {
    dtype: DataType,
    is_null: bool,
    /// NaN or infinite.
    non_finite: bool,
    /// An integer that is a `u64` (not negative).
    fits_u64: bool,
}

/// The predicates pushed to PyArrow (the object converter, [`aexpr_to_pyarrow`], and the
/// string form of [`PaTarget::PyArrow`]): a node is pushed only if it is in this grammar, and
/// everything else stays in Polars, which gives the same rows. Both converters ask this one
/// checker, so they cannot differ on what is pushed.
///
/// PyArrow prunes Parquet row groups by min/max statistics, which ignore NaN, and takes a
/// row group whose non-NaN values satisfy a test to satisfy it entirely, and PyArrow and
/// Lance differ from Polars for nulls in places a negation shows. Hence:
///
/// * `&` and `|` anywhere. `~` only over a node that is exact when negated: the checks below
///   that need "every ancestor is `&` or `|`" (`and_or_only`) are false below a `~`.
/// * An operand is a column or a chain of struct fields (`FieldByName`) of an integer,
///   `Boolean`, `String`, `Date`, `Datetime` or (restricted below) `Float32`/`Float64` dtype
///   (`is_null` takes any dtype but nested and extension ones),
///   a literal of the same kind on the other side (or, but for floats, a second operand of the
///   same dtype), or a `Categorical`/`Enum` operand and a string literal. Float16, Decimal,
///   Time, Duration, Binary, nested and extension dtypes, casts, arithmetic, functions, Xor, and
///   a comparison of tests stay in Polars.
/// * `==`, `!=`, `<`, `<=`, `>`, `>=` (`==`, `!=` for `Boolean`), `eq_missing` and
///   `ne_missing` against a literal (for non-floats), `is_in` and `is_between` of an operand
///   and literals, `is_null`, `is_not_null`, and a `Boolean` operand itself. A `Categorical`
///   or `Enum` operand only with `==`, `!=` and `is_in` of strings. Only the string form of
///   PyArrow also has `starts_with` of a `String` operand and a literal.
/// * Integer literals beside a `UInt64` operand must be non-negative, and are written as
///   `UInt64` scalars (an `is_in` list holds values up to `i64::MAX`). The string form writes
///   timestamps and dates as typed scalars and arrays, as Python datetimes have a smaller
///   range and precision.
/// * Float tests (`==`, `<`, `<=`, `is_in`, `is_between` of a `Float32`/`Float64` operand)
///   only if `and_or_only`, against finite literals; `is_in` lists without NaN. Not `>` and
///   `>=` (NaN is greater than all in Polars, false in Arrow) or `!=`.
/// * An `is_in` list with a null and `nulls_equal` stays in Polars; for Lance a `nulls_equal`
///   `is_in` needs `and_or_only` (its `IN` gives null for a null needle, Polars `false`).
#[cfg_attr(not(feature = "is_in"), allow(dead_code))]
pub(crate) struct Allowlist<'a> {
    expr_arena: &'a Arena<AExpr>,
    schema: &'a Schema,
    /// Lance semantics, see [`aexpr_to_pyarrow_with_native_temporal_fields`].
    lance: bool,
    /// The columns known to be natively typed Arrow date32 or timestamp[ms/us/ns]: other
    /// temporal columns are not pushed (see [`aexpr_to_pyarrow_with_native_temporal_fields`]).
    /// `None` if that is not known: every temporal column is.
    native_temporal_fields: Option<&'a [PlSmallStr]>,
    /// The columns whose Arrow type is an extension type, which PyArrow has no kernels for
    /// comparing with the storage type.
    extension_fields: &'a [PlSmallStr],
    list_limit: Option<usize>,
    /// Whether `starts_with` of a string operand and a literal is pushed: it is written by the
    /// string form only.
    starts_with: bool,
}

impl<'a> Allowlist<'a> {
    pub(crate) fn new(
        expr_arena: &'a Arena<AExpr>,
        schema: &'a Schema,
        lance: bool,
        native_temporal_fields: Option<&'a [PlSmallStr]>,
        extension_fields: &'a [PlSmallStr],
        list_limit: Option<usize>,
        starts_with: bool,
    ) -> Self {
        Self {
            expr_arena,
            schema,
            lance,
            native_temporal_fields,
            extension_fields,
            list_limit,
            starts_with,
        }
    }

    /// Whether the predicate node may be pushed. `and_or_only`: every ancestor is `&` or `|`.
    #[cfg_attr(not(feature = "is_in"), allow(unused_variables))]
    pub(crate) fn allows(&self, node: Node, and_or_only: bool) -> bool {
        match self.expr_arena.get(node) {
            AExpr::BinaryExpr { left, right, op } => match op {
                Operator::And | Operator::Or | Operator::LogicalAnd | Operator::LogicalOr => {
                    self.allows(*left, and_or_only) && self.allows(*right, and_or_only)
                },
                Operator::Eq
                | Operator::NotEq
                | Operator::Lt
                | Operator::LtEq
                | Operator::Gt
                | Operator::GtEq => self.comparison(*left, *right, *op, and_or_only),
                Operator::EqValidity | Operator::NotEqValidity => {
                    self.validity_comparison(*left, *right)
                },
                _ => false,
            },
            AExpr::Function {
                function: function_expr @ IRFunctionExpr::Boolean(function),
                input,
                ..
            } => match (function, input.as_slice()) {
                (IRBooleanFunction::Not, [input]) => self.allows(input.node(), false),
                (IRBooleanFunction::IsNull | IRBooleanFunction::IsNotNull, [input]) => {
                    self.nullable_operand(input.node())
                },
                #[cfg(feature = "is_in")]
                (IRBooleanFunction::IsIn { nulls_equal, .. }, [needle, haystack]) => self.is_in(
                    function_expr,
                    needle.node(),
                    haystack.node(),
                    *nulls_equal,
                    and_or_only,
                ),
                #[cfg(feature = "is_between")]
                (IRBooleanFunction::IsBetween { .. }, [input, lower, upper]) => {
                    self.is_between(input.node(), lower.node(), upper.node(), and_or_only)
                },
                _ => false,
            },
            #[cfg(feature = "strings")]
            AExpr::Function {
                function: IRFunctionExpr::StringExpr(IRStringFunction::StartsWith),
                input,
                ..
            } => match input.as_slice() {
                [operand, prefix] => {
                    self.starts_with
                        && self
                            .operand(operand.node())
                            .is_some_and(|(_, kind)| kind == Kind::String)
                        && self
                            .literal(prefix.node())
                            .is_some_and(|lit| !lit.is_null && lit.dtype == DataType::String)
                },
                _ => false,
            },
            // A boolean operand as a predicate.
            _ => self
                .operand(node)
                .is_some_and(|(_, kind)| kind == Kind::Boolean),
        }
    }

    /// The root column of an operand and its dtype.
    fn operand_dtype(&self, node: Node) -> Option<(&'a PlSmallStr, bool, DataType)> {
        let (root, nested) = self.operand_root(node)?;
        if self.extension_fields.contains(root) {
            return None;
        }
        let dtype = if nested {
            self.expr_arena
                .get(node)
                .to_dtype(&ToFieldContext::new(self.expr_arena, self.schema))
                .ok()?
        } else {
            self.schema.get(root)?.clone()
        };
        Some((root, nested, dtype))
    }

    /// Whether `is_null` can be asked of the operand: which values are null does not
    /// depend on the dtype, but for a nested one or an extension type.
    fn nullable_operand(&self, node: Node) -> bool {
        self.operand_dtype(node)
            .is_some_and(|(_, _, dtype)| !dtype.is_nested() && !dtype.is_extension())
    }

    /// The dtype and kind of a column or struct field operand.
    fn operand(&self, node: Node) -> Option<(DataType, Kind)> {
        let (root, nested, dtype) = self.operand_dtype(node)?;
        let kind = kind_of(&dtype)?;
        // Other temporal fields of a scan may be stored as a type Arrow compares
        // differently (date64, timestamp[s]), and there is no telling for a struct field.
        if matches!(kind, Kind::Date | Kind::Datetime)
            && (nested
                || self
                    .native_temporal_fields
                    .is_some_and(|f| !f.contains(root)))
        {
            return None;
        }
        Some((dtype, kind))
    }

    /// The root column of a column or struct field operand, and whether it is nested.
    fn operand_root(&self, node: Node) -> Option<(&'a PlSmallStr, bool)> {
        match self.expr_arena.get(node) {
            AExpr::Column(name) => Some((name, false)),
            #[cfg(feature = "dtype-struct")]
            AExpr::Function {
                function: IRFunctionExpr::StructExpr(IRStructFunction::FieldByName(_)),
                input,
                ..
            } => Some((self.operand_root(input.first()?.node())?.0, true)),
            _ => None,
        }
    }

    fn literal(&self, node: Node) -> Option<Lit> {
        let AExpr::Literal(lv) = self.expr_arena.get(node) else {
            return None;
        };
        if matches!(lv, LiteralValue::Series(_)) {
            return None;
        }
        let av = lv.to_any_value()?;
        if matches!(av, AnyValue::Null) {
            return Some(Lit {
                dtype: DataType::Null,
                is_null: true,
                non_finite: false,
                fits_u64: false,
            });
        }
        let dtype = any_value_dtype(&av)?;
        let fits_u64 = dtype.is_integer() && av.extract::<u64>().is_some();
        let non_finite = dtype.is_float() && av.extract::<f64>().is_none_or(|v| !v.is_finite());
        Some(Lit {
            is_null: false,
            non_finite,
            fits_u64,
            dtype,
        })
    }

    /// A non-null literal that compares with an operand of this dtype as itself.
    fn comparable(kind: Kind, dtype: &DataType, lit: &Lit) -> bool {
        if lit.is_null {
            return false;
        }
        match kind {
            // Arrow compares a `UInt64` with an `Int64` as `Int64`, and fails for values beyond it:
            // the literal is written as a `UInt64` (see `is_uint64`).
            Kind::Int => lit.dtype.is_integer() && (*dtype != DataType::UInt64 || lit.fits_u64),
            Kind::Float => (lit.dtype.is_float() || lit.dtype.is_integer()) && !lit.non_finite,
            Kind::Boolean => lit.dtype == DataType::Boolean,
            Kind::String | Kind::Categorical => lit.dtype == DataType::String,
            Kind::Date => lit.dtype == DataType::Date,
            Kind::Datetime => lit.dtype == *dtype,
        }
    }

    /// The operand and the literal compared with it, whichever side they are on.
    fn operand_and_literal(&self, left: Node, right: Node) -> Option<((DataType, Kind), Lit)> {
        match (self.operand(left), self.operand(right)) {
            (Some(operand), None) => Some((operand, self.literal(right)?)),
            (None, Some(operand)) => Some((operand, self.literal(left)?)),
            _ => None,
        }
    }

    fn comparison(&self, left: Node, right: Node, op: Operator, and_or_only: bool) -> bool {
        // Two operands of the same dtype.
        if let (Some((l_dtype, l_kind)), Some((r_dtype, _))) =
            (self.operand(left), self.operand(right))
        {
            return l_dtype == r_dtype
                && !matches!(l_kind, Kind::Float | Kind::Categorical)
                && (l_kind != Kind::Boolean || matches!(op, Operator::Eq | Operator::NotEq));
        }
        let Some(((dtype, kind), lit)) = self.operand_and_literal(left, right) else {
            return false;
        };
        // As the operand is on the left.
        let op = if self.literal(left).is_some() {
            match op {
                Operator::Lt => Operator::Gt,
                Operator::LtEq => Operator::GtEq,
                Operator::Gt => Operator::Lt,
                Operator::GtEq => Operator::LtEq,
                op => op,
            }
        } else {
            op
        };
        Self::comparable(kind, &dtype, &lit)
            && match kind {
                Kind::Boolean | Kind::Categorical => matches!(op, Operator::Eq | Operator::NotEq),
                // `!=` is the negation of `==`, and NaN is greater than every number in Polars
                // where Arrow's `>` and `>=` are false for it.
                Kind::Float => {
                    and_or_only && matches!(op, Operator::Eq | Operator::Lt | Operator::LtEq)
                },
                _ => true,
            }
    }

    fn validity_comparison(&self, left: Node, right: Node) -> bool {
        let Some(((dtype, kind), lit)) = self.operand_and_literal(left, right) else {
            return false;
        };
        !matches!(kind, Kind::Float | Kind::Categorical)
            && (lit.is_null || Self::comparable(kind, &dtype, &lit))
    }

    #[cfg(feature = "is_in")]
    fn is_in(
        &self,
        function: &IRFunctionExpr,
        needle: Node,
        haystack: Node,
        nulls_equal: bool,
        and_or_only: bool,
    ) -> bool {
        let Some((dtype, kind)) = self.operand(needle) else {
            return false;
        };
        let AExpr::Literal(lv) = self.expr_arena.get(haystack) else {
            return false;
        };
        let Some(haystack) = needle_isin_haystack(
            function,
            &membership_dtype(&dtype),
            lv,
            nulls_equal,
            self.list_limit,
        ) else {
            return false;
        };
        let IsInHaystack::Series(haystack) = haystack else {
            // The empty list is `false` (or null).
            return true;
        };
        // A null in the list, matched by `nulls_equal` only, has no Arrow type of the
        // column's (a list of nulls only is an Arrow null array), and Lance's `IN` never
        // matches one.
        if nulls_equal && haystack.null_count() > 0 {
            return false;
        }
        // Lance's `IN` gives null for a null needle where `nulls_equal` gives `false`.
        if self.lance && nulls_equal && !and_or_only {
            return false;
        }
        // Written as a Python list of `int64`, which Arrow casts to the column's type.
        if dtype == DataType::UInt64
            && haystack
                .iter()
                .any(|av| !av.is_null() && av.extract::<i64>().is_none())
        {
            return false;
        }
        if kind == Kind::Float {
            return and_or_only
                && haystack.iter().all(|av| {
                    !av.is_null() && !av.is_nan() && av.extract::<f64>().is_some_and(f64::is_finite)
                });
        }
        true
    }

    #[cfg(feature = "is_between")]
    fn is_between(&self, input: Node, lower: Node, upper: Node, and_or_only: bool) -> bool {
        let Some((dtype, kind)) = self.operand(input) else {
            return false;
        };
        (and_or_only || kind != Kind::Float)
            && !matches!(kind, Kind::Boolean | Kind::Categorical)
            && [lower, upper].into_iter().all(|bound| {
                self.literal(bound)
                    .is_some_and(|lit| Self::comparable(kind, &dtype, &lit))
            })
    }
}

// Convert an AExpr predicate to a pyarrow expression using python.
//
// `schema` is the scan output schema, used to resolve column dtypes.
pub fn aexpr_to_pyarrow<'py>(
    py: Python<'py>,
    pc: &Bound<'py, PyAny>,
    predicate: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
) -> Option<Bound<'py, PyAny>> {
    aexpr_to_pyarrow_with_native_temporal_fields(
        py,
        pc,
        predicate,
        expr_arena,
        schema,
        &[],
        &[],
        false,
    )
}

/// Lower a predicate the [`Allowlist`] admits, given the fields known to be natively typed
/// Arrow timestamp[ms/us/ns] or date32 (other temporal fields stay in Polars, as does any use
/// of a field whose Arrow type is an extension type).
///
/// `lance_semantics` is set for Lance, which differs from PyArrow: it converts timestamp
/// literals to nanoseconds, so zoned literals beyond that range stay in Polars and zoned
/// `is_in` lists of whole microseconds are given in microseconds, the only form it can use
/// its index for; and its `IN` list never matches a null (see [`Allowlist`]).
#[allow(clippy::too_many_arguments)]
pub fn aexpr_to_pyarrow_with_native_temporal_fields<'py>(
    py: Python<'py>,
    pc: &Bound<'py, PyAny>,
    predicate: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    arrow_native_temporal_fields: &[PlSmallStr],
    arrow_extension_fields: &[PlSmallStr],
    lance_semantics: bool,
) -> Option<Bound<'py, PyAny>> {
    Allowlist::new(
        expr_arena,
        schema,
        lance_semantics,
        Some(arrow_native_temporal_fields),
        arrow_extension_fields,
        Some(LIST_ITEM_LIMIT),
        false,
    )
    .allows(predicate, true)
    .then_some(())?;
    aexpr_to_pyarrow_impl(py, pc, predicate, expr_arena, schema, lance_semantics, true)
}

/// Writes a node the [`Allowlist`] admitted. `and_or_only`: every ancestor is `&` or `|`,
/// so a null result filters out the row just like `false` does and the conversion may give
/// `false` where Polars gives null.
fn aexpr_to_pyarrow_impl<'py>(
    py: Python<'py>,
    pc: &Bound<'py, PyAny>,
    node: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    lance_semantics: bool,
    and_or_only: bool,
) -> Option<Bound<'py, PyAny>> {
    let convert_below = |node, and_or_only| {
        aexpr_to_pyarrow_impl(
            py,
            pc,
            node,
            expr_arena,
            schema,
            lance_semantics,
            and_or_only,
        )
    };
    let convert = |node| convert_below(node, false);
    // An integer literal compared with a `UInt64` column is a `UInt64` scalar: Arrow compares
    // it with an `Int64` one as `Int64` and fails for a value beyond that.
    let convert_beside = |node, other, and_or_only| {
        if is_uint64(other, expr_arena, schema)
            && let AExpr::Literal(lv) = expr_arena.get(node)
            && let Some(av) = lv.to_any_value()
            && any_value_dtype(&av).is_some_and(|dtype| dtype.is_integer())
        {
            let pa = py.import("pyarrow").ok()?;
            let scalar = pa
                .call_method1(
                    "scalar",
                    (av.extract::<u64>()?, pa.call_method0("uint64").ok()?),
                )
                .ok()?;
            return pc.call_method1("scalar", (scalar,)).ok();
        }
        convert_below(node, and_or_only)
    };
    match expr_arena.get(node) {
        AExpr::BinaryExpr { left, right, op } => {
            match op {
                Operator::EqValidity | Operator::NotEqValidity => {
                    // `eq_missing` and `ne_missing` of an operand and a literal.
                    let (operand, literal) = match expr_arena.get(*left) {
                        AExpr::Literal(_) => (*right, *left),
                        _ => (*left, *right),
                    };
                    let column = convert(operand)?;
                    let is_null = column.call_method0("is_null").ok()?;
                    let eq = matches!(op, Operator::EqValidity);
                    if matches!(expr_arena.get(literal), AExpr::Literal(lv) if lv.is_null()) {
                        return if eq {
                            Some(is_null)
                        } else {
                            is_null.call_method0("__invert__").ok()
                        };
                    }
                    let literal = convert_beside(literal, operand, false)?;
                    // A null operand is not equal to a non-null literal, whereas the plain
                    // comparison gives null.
                    return if eq {
                        column
                            .call_method1("__eq__", (literal,))
                            .ok()?
                            .call_method1("__and__", (is_null.call_method0("__invert__").ok()?,))
                            .ok()
                    } else {
                        column
                            .call_method1("__ne__", (literal,))
                            .ok()?
                            .call_method1("__or__", (is_null,))
                            .ok()
                    };
                },
                _ => {},
            }
            let method = binary_op_method(op)?;
            // Under Kleene logic a null operand of `&` or `|` gives the same
            // filter result as a `false` one.
            let is_and_or = matches!(
                op,
                Operator::And | Operator::Or | Operator::LogicalAnd | Operator::LogicalOr
            );
            let operands_and_or_only = and_or_only && is_and_or;
            let l = convert_beside(*left, *right, operands_and_or_only)?;
            let r = convert_beside(*right, *left, operands_and_or_only)?;
            l.call_method1(method, (r,)).ok()
        },
        AExpr::Column(name) => pc.call_method1("field", (name,)).ok(),
        #[cfg(feature = "dtype-struct")]
        AExpr::Function {
            function: IRFunctionExpr::StructExpr(IRStructFunction::FieldByName(_)),
            ..
        } => {
            let path = struct_field_path(node, expr_arena)?;
            pc.getattr("field")
                .ok()?
                .call1(pyo3::types::PyTuple::new(py, path.iter().map(|n| n.as_str())).ok()?)
                .ok()
        },
        AExpr::Literal(LiteralValue::Series(_)) => None,
        AExpr::Literal(lv) => {
            let av = lv.to_any_value()?;
            let val = anyvalue_to_py(py, av, lance_semantics)?;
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
            let col = convert(needle_node)?;
            let AExpr::Literal(lv) = expr_arena.get(input.get(1)?.node()) else {
                return None;
            };
            let needle = membership_dtype(input[0].dtype(schema, expr_arena).ok()?);
            let isin = match needle_isin_haystack(
                function,
                &needle,
                lv,
                *nulls_equal,
                Some(LIST_ITEM_LIMIT),
            )? {
                IsInHaystack::Empty => pc.call_method1("scalar", (false,)).ok()?,
                IsInHaystack::Series(s) => series_to_pyarrow_isin(py, &col, &s, lance_semantics)?,
            };
            // PyArrow's `isin` gives `false` for a null needle, Polars gives null.
            // Plain `isin` is kept where possible, as readers such as Lance only
            // use their indices for that form.
            if *nulls_equal || and_or_only {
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
            let col = convert(input.first()?.node())?;
            let left_method = match closed {
                ClosedInterval::None | ClosedInterval::Right => "__gt__",
                ClosedInterval::Both | ClosedInterval::Left => "__ge__",
            };
            let right_method = match closed {
                ClosedInterval::None | ClosedInterval::Left => "__lt__",
                ClosedInterval::Both | ClosedInterval::Right => "__le__",
            };

            let lower = convert_beside(input.get(1)?.node(), input.first()?.node(), false)?;
            let upper = convert_beside(input.get(2)?.node(), input.first()?.node(), false)?;

            let lower_cmp = col.call_method1(left_method, (lower,)).ok()?;
            let upper_cmp = col.call_method1(right_method, (upper,)).ok()?;
            lower_cmp.call_method1("__and__", (upper_cmp,)).ok()
        },
        AExpr::Function {
            function, input, ..
        } => {
            let input = convert(input.first()?.node())?;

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
                _ => None,
            }
        },
        _ => None,
    }
}
