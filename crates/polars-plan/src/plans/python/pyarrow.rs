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

/// Who reads a string predicate, which decides how float tests and NaN are written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaTarget {
    /// Evaluated as a PyArrow expression (Delta, user resolvers). PyArrow prunes Parquet row
    /// groups and files by min/max statistics that ignore NaN and takes them as exact, so the
    /// rules of the PyArrow-object converter apply: a float test is written only below `&` and
    /// `|` alone (see [`is_float_test`]), `!=` on a float, `is_nan` and NaN literals stay in
    /// Polars (so no bare `NaN` name is rendered).
    PyArrow,
    /// Walked by Iceberg's AST converter, which prunes by NaN counts and handles NaN itself
    /// (`is_nan`, NaN literals): rendered as it always was.
    Iceberg,
}

/// [`PaTarget`] as the recursion carries it.
#[derive(Clone, Copy)]
enum Dialect {
    Iceberg,
    /// `float_tests`: every ancestor up to the predicate root is `&` or `|`.
    PyArrow {
        float_tests: bool,
    },
}

impl From<PaTarget> for Dialect {
    fn from(target: PaTarget) -> Self {
        match target {
            PaTarget::PyArrow => Dialect::PyArrow { float_tests: true },
            PaTarget::Iceberg => Dialect::Iceberg,
        }
    }
}

impl Dialect {
    /// The dialect for the operands of a node that is `&`/`|` (`and_or`) or anything else.
    fn operands(self, and_or: bool) -> Self {
        match self {
            Dialect::PyArrow { float_tests } => Dialect::PyArrow {
                float_tests: float_tests && and_or,
            },
            Dialect::Iceberg => Dialect::Iceberg,
        }
    }

    fn is_pyarrow(self) -> bool {
        matches!(self, Dialect::PyArrow { .. })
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
    to_pa(
        predicate,
        expr_arena,
        schema,
        Some(LIST_ITEM_LIMIT),
        target.into(),
    )
}

/// [`predicate_to_pa`] with `is_in` lists of up to `list_limit` values (`None`: any length).
pub fn predicate_to_pa_with_list_limit(
    predicate: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    list_limit: Option<usize>,
    target: PaTarget,
) -> Option<String> {
    to_pa(predicate, expr_arena, schema, list_limit, target.into())
}

fn to_pa(
    predicate: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    list_limit: Option<usize>,
    dialect: Dialect,
) -> Option<String> {
    if let Dialect::PyArrow { float_tests: false } = dialect
        && is_float_test(predicate, expr_arena, schema)
    {
        return None;
    }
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
                // `!=` is the negation of `==`, which PyArrow's pruning gets wrong for NaN.
                if dialect.is_pyarrow()
                    && matches!(op, Operator::NotEq)
                    && is_float_test(predicate, expr_arena, schema)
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
                let mut lhs = to_pa(*left, expr_arena, schema, list_limit, operand_dialect)?;
                let rhs = to_pa(*right, expr_arena, schema, list_limit, operand_dialect)?;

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
                        // PyArrow cannot evaluate a bare `NaN`, and its pruning cannot test one.
                        if val.is_nan() && dialect.is_pyarrow() {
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

                let lower = to_pa(
                    input.get(1)?.node(),
                    expr_arena,
                    schema,
                    list_limit,
                    dialect,
                )?;
                let upper = to_pa(
                    input.get(2)?.node(),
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
            // For Iceberg, which prunes by NaN value counts, not by min/max statistics that
            // ignore NaN, the string form keeps NaN predicates.
            if matches!(
                function, // note: only applies to primitive (non-decimal) numeric types
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNan | IRBooleanFunction::IsNotNan)
            ) {
                // Parquet row group pruning ignores NaN in the statistics (see
                // `aexpr_to_pyarrow_impl`).
                if dialect.is_pyarrow() {
                    return None;
                }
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
    // `ne_missing` is a negated comparison, see `!=` in `to_pa`.
    if dialect.is_pyarrow() && !eq && has_float_column(column, expr_arena, schema) {
        return None;
    }
    let column = to_pa(column, expr_arena, schema, list_limit, dialect)?;

    Some(if lv.is_null() {
        if eq {
            format!("({column}).is_null()")
        } else {
            format!("~({column}).is_null()")
        }
    } else {
        let literal = to_pa(literal, expr_arena, schema, list_limit, dialect)?;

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

/// Whether the expression reads a float column.
fn has_float_column(node: Node, expr_arena: &Arena<AExpr>, schema: &Schema) -> bool {
    expr_arena.iter(node).any(|(_, ae)| match ae {
        AExpr::Column(name) => schema.get(name).is_some_and(DataType::is_float),
        // A float field of a struct column (`s.x`, `s.t.x`) is a float column too.
        #[cfg(feature = "dtype-struct")]
        AExpr::Function {
            function: IRFunctionExpr::StructExpr(IRStructFunction::FieldByName(_)),
            ..
        } => ae
            .to_dtype(&ToFieldContext::new(expr_arena, schema))
            .is_ok_and(|dtype| dtype.is_float()),
        _ => false,
    })
}

/// `is_in` and `is_between` exist only with their features.
fn is_membership_test(function: &IRBooleanFunction) -> bool {
    match function {
        #[cfg(feature = "is_in")]
        IRBooleanFunction::IsIn { .. } => true,
        #[cfg(feature = "is_between")]
        IRBooleanFunction::IsBetween { .. } => true,
        _ => false,
    }
}

/// Whether this node itself compares or tests membership of a float column.
///
/// PyArrow prunes Parquet row groups using min/max statistics, which ignore NaN, and
/// takes a row group whose non-NaN values all satisfy a test to satisfy it entirely. If
/// anything but `&`/`|` consumes the result of such a test (a negation, `!=`, `^`, a
/// comparison or `is_in` of booleans, ...), its NaN rows are then dropped although the
/// consumer holds for them. So a float test is pushed only below `&` and `|` alone, and
/// `!=` on a float never (it is the negation of `==`).
fn is_float_test(node: Node, expr_arena: &Arena<AExpr>, schema: &Schema) -> bool {
    match expr_arena.get(node) {
        AExpr::BinaryExpr { left, right, op } if op.is_comparison() => {
            has_float_column(*left, expr_arena, schema)
                || has_float_column(*right, expr_arena, schema)
        },
        AExpr::Function {
            function: IRFunctionExpr::Boolean(function),
            input,
            ..
        } if is_membership_test(function) => input
            .first()
            .is_some_and(|e| has_float_column(e.node(), expr_arena, schema)),
        _ => false,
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

/// Lower a predicate using the fields known to be natively typed Arrow
/// timestamp[ms/us/ns] or date32. Other temporal fields stay in Polars, as does any use of a
/// field whose Arrow type is an extension type.
///
/// `lance_semantics` is set for Lance, which differs from PyArrow: it converts timestamp
/// literals to nanoseconds, so zoned literals beyond that range stay in Polars and zoned
/// `is_in` lists of whole microseconds are given in microseconds, the only form it can use
/// its index for; and its `IN` list never matches a null, so a `nulls_equal` list with a
/// null stays in Polars, as does one without a null unless every ancestor is `&` or `|`.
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
    aexpr_to_pyarrow_impl(
        py,
        pc,
        predicate,
        expr_arena,
        schema,
        arrow_native_temporal_fields,
        arrow_extension_fields,
        lance_semantics,
        true,
        true,
    )
}

// `null_as_false` is set when a null result filters out the row just like
// `false` does, so the conversion may give `false` where Polars gives null.
// `float_tests_pushable` is set while every ancestor up to the predicate root is `&` or
// `|`: only there may a float test be pushed (see [`is_float_test`]).
#[allow(clippy::too_many_arguments)]
fn aexpr_to_pyarrow_impl<'py>(
    py: Python<'py>,
    pc: &Bound<'py, PyAny>,
    node: Node,
    expr_arena: &Arena<AExpr>,
    schema: &Schema,
    arrow_native_temporal_fields: &[PlSmallStr],
    arrow_extension_fields: &[PlSmallStr],
    lance_semantics: bool,
    null_as_false: bool,
    float_tests_pushable: bool,
) -> Option<Bound<'py, PyAny>> {
    let convert_with_policy = |node, null_as_false, float_tests_pushable| {
        aexpr_to_pyarrow_impl(
            py,
            pc,
            node,
            expr_arena,
            schema,
            arrow_native_temporal_fields,
            arrow_extension_fields,
            lance_semantics,
            null_as_false,
            float_tests_pushable,
        )
    };
    let convert = |node| convert_with_policy(node, false, false);
    if !float_tests_pushable && is_float_test(node, expr_arena, schema) {
        return None;
    }
    let is_native_temporal_field = |node| matches!(expr_arena.get(node), AExpr::Column(name) if arrow_native_temporal_fields.contains(name));
    // PyArrow has no kernels comparing an extension type with its storage type, and a field
    // loaded as its storage has no such marker left in the schema.
    let is_extension_column = |node| {
        matches!(
            expr_arena.get(node),
            AExpr::Column(name)
                if arrow_extension_fields.contains(name)
                    || schema.get(name).is_some_and(DataType::is_extension)
        )
    };
    let is_comparable = |node| {
        let AExpr::Column(name) = expr_arena.get(node) else {
            return true;
        };
        match schema.get(name) {
            // Arrow date64 and timestamp[s] import as Datetime(ms) and Arrow can
            // compare their original values differently, or overflow scaling
            // seconds. Only fields known to be natively typed are pushed.
            Some(DataType::Datetime(..) | DataType::Date) => is_native_temporal_field(node),
            _ => true,
        }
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
            // `!=` is the negation of `==`.
            if matches!(op, Operator::NotEq) && is_float_test(node, expr_arena, schema) {
                return None;
            }
            if op.is_comparison()
                && !(is_comparable(*left)
                    && is_comparable(*right)
                    && !is_float16_column(*left, expr_arena, schema)
                    && !is_float16_column(*right, expr_arena, schema))
            {
                return None;
            }
            reject_inexact_arithmetic(*left, *right, *op, expr_arena, schema)?;

            // Under Kleene logic a null operand of `&` or `|` gives the same
            // filter result as a `false` one.
            let is_and_or = matches!(
                op,
                Operator::And | Operator::Or | Operator::LogicalAnd | Operator::LogicalOr
            );
            let operand_null_as_false = null_as_false && is_and_or;
            let operand_float_tests = float_tests_pushable && is_and_or;
            let l = convert_with_policy(*left, operand_null_as_false, operand_float_tests)?;
            let r = convert_with_policy(*right, operand_null_as_false, operand_float_tests)?;
            l.call_method1(method, (r,)).ok()
        },
        AExpr::Column(name) => {
            if is_extension_column(node) {
                return None;
            }
            pc.call_method1("field", (name,)).ok()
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
            if !is_comparable(needle_node) {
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
                // PyArrow's `isin` matches a null needle against a null in the list, as
                // `nulls_equal` does, but Lance's `IN` list never matches a null.
                IsInHaystack::Series(s)
                    if lance_semantics && *nulls_equal && s.null_count() > 0 =>
                {
                    return None;
                },
                // Lance gives null for a null needle where `nulls_equal` gives `false`, which
                // only a filter that takes null as `false` does not tell apart.
                IsInHaystack::Series(_) if lance_semantics && *nulls_equal && !null_as_false => {
                    return None;
                },
                IsInHaystack::Series(s) => series_to_pyarrow_isin(py, &col, &s, lance_semantics)?,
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
                || is_float16_column(input.first()?.node(), expr_arena, schema)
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

            let lower = convert(input.get(1)?.node())?;
            let upper = convert(input.get(2)?.node())?;

            let lower_cmp = col.call_method1(left_method, (lower,)).ok()?;
            let upper_cmp = col.call_method1(right_method, (upper,)).ok()?;
            lower_cmp.call_method1("__and__", (upper_cmp,)).ok()
        },
        AExpr::Function {
            function, input, ..
        } => {
            let input = input.first()?;
            // NaN stays in Polars: PyArrow has no `is_nan` for dictionary columns or
            // half floats, and Parquet row group pruning ignores NaN statistics.
            if matches!(
                function,
                IRFunctionExpr::Boolean(IRBooleanFunction::IsNan | IRBooleanFunction::IsNotNan)
            ) {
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
                _ => None,
            }
        },
        _ => None,
    }
}
