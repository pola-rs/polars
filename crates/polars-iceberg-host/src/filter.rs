//! Filters of `polars_plan` as Iceberg expressions in JSON, for `row_filter`.
//!
//! The result holds for every row that the filter keeps, and may hold for more: parts of an `AND`
//! that cannot be translated are left out. Negations are leaves, never `not`, so replacing a part
//! with `true` only weakens the result.
use polars_core::prelude::*;
use polars_core::schema::Schema;
use polars_defs::expr::ClosedInterval;
use polars_plan::dsl::Operator;
use polars_plan::plans::{
    AExpr, IRBooleanFunction, IRFunctionExpr, IRStringFunction, IRStructFunction, LiteralValue,
};
use polars_utils::arena::{Arena, Node};
use polars_utils::itertools::Itertools;
use serde_json::{Value, json};

/// Longer `is_in` lists are left out, as in Python.
const MAX_IN_VALUES: usize = 100;

/// Of `AND` in `OR` and the other way round. The planner refuses JSON deeper than 512 levels.
const MAX_NESTING: usize = 16;

/// The part of `filter`, over columns of `schema`, that Iceberg has an expression for.
pub fn pruning_filter(filter: Node, arena: &Arena<AExpr>, schema: &Schema) -> Option<String> {
    let filter = Translator { arena, schema }.expr(filter, 0)?;
    Some(filter.to_string())
}

#[derive(Clone, Copy, PartialEq)]
enum Connective {
    And,
    Or,
}

impl Connective {
    fn new(op: Operator) -> Option<Self> {
        match op {
            Operator::And | Operator::LogicalAnd => Some(Self::And),
            Operator::Or | Operator::LogicalOr => Some(Self::Or),
            _ => None,
        }
    }

    /// Joins `terms` as a balanced tree, to keep the JSON of long chains shallow.
    fn join(self, mut terms: Vec<Value>) -> Option<Value> {
        let name = match self {
            Self::And => "and",
            Self::Or => "or",
        };
        while terms.len() > 1 {
            let mut pairs = Vec::with_capacity(terms.len().div_ceil(2));
            let mut iter = terms.into_iter();
            while let Some(left) = iter.next() {
                pairs.push(match iter.next() {
                    // Moves the terms, `json!` copies them.
                    Some(right) => {
                        Value::from_iter([("type", name.into()), ("left", left), ("right", right)])
                    },
                    None => left,
                });
            }
            terms = pairs;
        }
        terms.pop()
    }
}

struct Translator<'a> {
    arena: &'a Arena<AExpr>,
    schema: &'a Schema,
}

impl<'a> Translator<'a> {
    fn expr(&self, node: Node, nesting: usize) -> Option<Value> {
        let Some((connective, _)) = self.connective(node) else {
            return self.predicate(node, false);
        };
        if nesting == MAX_NESTING {
            return None;
        }
        let terms = self.terms(node, connective).into_iter();
        let terms = terms.map(|term| self.expr(term, nesting + 1));
        let terms = match connective {
            Connective::And => terms.flatten().collect(),
            Connective::Or => terms.collect::<Option<Vec<_>>>()?,
        };
        connective.join(terms)
    }

    fn connective(&self, node: Node) -> Option<(Connective, [Node; 2])> {
        match self.arena.get(node) {
            AExpr::BinaryExpr { left, op, right } => Some((Connective::new(*op)?, [*left, *right])),
            _ => None,
        }
    }

    /// The terms of a chain of one connective. Not recursive: SQL can give long chains.
    fn terms(&self, node: Node, connective: Connective) -> Vec<Node> {
        let mut terms = vec![];
        let mut stack = vec![node];
        while let Some(node) = stack.pop() {
            match self.connective(node) {
                Some((c, [left, right])) if c == connective => stack.extend([right, left]),
                _ => terms.push(node),
            }
        }
        terms
    }

    /// Only forms whose negation is known to Iceberg are translated if `negated`.
    fn predicate(&self, node: Node, negated: bool) -> Option<Value> {
        if let Some((term, dtype)) = self.term(node) {
            return (*dtype == DataType::Boolean)
                .then(|| json!({"type": "eq", "term": term, "value": !negated}));
        }
        let (input, function) = match self.arena.get(node) {
            AExpr::BinaryExpr { left, op, right } if !negated => {
                return self.comparison(*left, *op, *right);
            },
            AExpr::Function {
                input, function, ..
            } => (input, function),
            _ => return None,
        };
        let input: Vec<Node> = input.iter().map(|e| e.node()).collect();
        let unary = |name: &str, arg: Node| {
            let (term, _) = self.term(arg)?;
            (!negated).then(|| json!({"type": name, "term": term}))
        };
        // Reading the files raises for other types.
        let supports_is_nan =
            |arg| (self.term(arg)).is_some_and(|(_, dtype)| dtype.is_primitive_numeric());
        use IRBooleanFunction as B;
        match (function, input.as_slice()) {
            (IRFunctionExpr::Boolean(B::Not), [arg]) if !negated => self.predicate(*arg, true),
            // Not in a struct: a required struct can be missing in older files.
            (IRFunctionExpr::Boolean(B::IsNull), [arg]) if self.is_column(*arg) => {
                unary("is-null", *arg)
            },
            (IRFunctionExpr::Boolean(B::IsNotNull), [arg]) if self.is_column(*arg) => {
                unary("not-null", *arg)
            },
            (IRFunctionExpr::Boolean(B::IsNan), [arg]) if supports_is_nan(*arg) => {
                unary("is-nan", *arg)
            },
            (IRFunctionExpr::Boolean(B::IsNotNan), [arg]) if supports_is_nan(*arg) => {
                unary("not-nan", *arg)
            },
            (IRFunctionExpr::Boolean(B::IsBetween { closed }), [arg, low, high]) if !negated => {
                let (lower, upper) = match closed {
                    ClosedInterval::Both => (Operator::GtEq, Operator::LtEq),
                    ClosedInterval::Left => (Operator::GtEq, Operator::Lt),
                    ClosedInterval::Right => (Operator::Gt, Operator::LtEq),
                    ClosedInterval::None => (Operator::Gt, Operator::Lt),
                };
                let bounds = [(lower, *low), (upper, *high)].into_iter();
                let bounds = bounds.filter_map(|(op, bound)| self.comparison(*arg, op, bound));
                Connective::And.join(bounds.collect())
            },
            (
                IRFunctionExpr::Boolean(B::IsIn {
                    nulls_equal,
                    needle_cast: None,
                }),
                [arg, list],
            ) => {
                let (term, dtype) = self.comparable(*arg)?;
                // A NULL in the list matches nothing.
                let values = self.values(*list, dtype, !nulls_equal && !negated)?;
                let name = if negated { "not-in" } else { "in" };
                Some(json!({"type": name, "term": term, "values": values}))
            },
            (IRFunctionExpr::StringExpr(IRStringFunction::StartsWith), [arg, prefix]) => {
                let (term, dtype) = self.term(*arg)?;
                let prefix = literal(self.scalar(*prefix)?, dtype)?;
                let name = if negated {
                    "not-starts-with"
                } else {
                    "starts-with"
                };
                Some(json!({"type": name, "term": term, "value": prefix}))
            },
            _ => None,
        }
    }

    fn comparison(&self, left: Node, op: Operator, right: Node) -> Option<Value> {
        let ((term, dtype), op, value) = match self.comparable(left) {
            Some(term) => (term, op, right),
            None => (self.comparable(right)?, op.swap_operands()?, left),
        };
        let name = match op {
            // The value is not NULL.
            Operator::Eq | Operator::EqValidity => "eq",
            Operator::NotEq => "not-eq",
            Operator::Lt => "lt",
            Operator::LtEq => "lt-eq",
            Operator::Gt => "gt",
            Operator::GtEq => "gt-eq",
            _ => return None,
        };
        let value = self.scalar(value)?;
        // NaN equals NaN, and is larger than other values.
        let is_nan = json!({"type": "is-nan", "term": term});
        if value.is_nan() {
            return match name {
                "eq" => Some(is_nan),
                "not-eq" => Some(json!({"type": "not-nan", "term": term})),
                _ => None,
            };
        }
        let comparison = json!({"type": name, "term": term, "value": literal(value, dtype)?});
        Some(match op {
            Operator::Gt | Operator::GtEq if dtype.is_float() => {
                json!({"type": "or", "left": comparison, "right": is_nan})
            },
            _ => comparison,
        })
    }

    fn is_column(&self, node: Node) -> bool {
        matches!(self.arena.get(node), AExpr::Column(_))
    }

    /// The name of a column, or the path of a field in a struct, with its type.
    fn term(&self, mut node: Node) -> Option<(String, &'a DataType)> {
        let mut fields = vec![];
        let column = loop {
            match self.arena.get(node) {
                AExpr::Column(name) => break name,
                AExpr::Function {
                    input,
                    function: IRFunctionExpr::StructExpr(IRStructFunction::FieldByName(name)),
                    ..
                } => {
                    let [input] = input.as_slice() else {
                        return None;
                    };
                    fields.push(name);
                    node = input.node();
                },
                _ => return None,
            }
        };
        fields.reverse();
        let mut dtype = self.schema.get(column)?;
        for name in &fields {
            let DataType::Struct(struct_fields) = dtype else {
                return None;
            };
            let field = struct_fields
                .iter_field_refs()
                .find(|f| f.name() == *name)?;
            dtype = field.dtype();
        }
        let mut names = std::iter::once(column).chain(fields);
        // The planner splits paths at dots.
        if names.clone().any(|name| name.contains('.')) {
            return None;
        }
        Some((names.join("."), dtype))
    }

    /// A term to compare with values. Not a timestamp in a struct: its bounds can be truncated
    /// (#31660).
    fn comparable(&self, node: Node) -> Option<(String, &'a DataType)> {
        let (term, dtype) = self.term(node)?;
        let in_struct = !self.is_column(node);
        (!(in_struct && matches!(dtype, DataType::Datetime(..)))).then_some((term, dtype))
    }

    fn scalar(&self, node: Node) -> Option<&'a AnyValue<'static>> {
        match self.arena.get(node) {
            AExpr::Literal(LiteralValue::Scalar(scalar)) => Some(scalar.value()),
            _ => None,
        }
    }

    /// The list of an `is_in`. `None` with a NULL, unless these are dropped.
    fn values(&self, node: Node, dtype: &DataType, drop_nulls: bool) -> Option<Vec<Value>> {
        let values = match self.arena.get(node) {
            AExpr::Literal(LiteralValue::Scalar(scalar)) => match scalar.value() {
                AnyValue::List(values) => values.clone(),
                _ => return None,
            },
            AExpr::Literal(LiteralValue::Series(values)) => match values.dtype() {
                // Otherwise a list per row.
                DataType::List(_) if values.len() == 1 => match values.get(0).ok()? {
                    AnyValue::List(values) => values,
                    _ => return None,
                },
                _ => return None,
            },
            _ => return None,
        };
        let values = if drop_nulls {
            values.drop_nulls()
        } else {
            values
        };
        if values.is_empty() || values.len() > MAX_IN_VALUES {
            return None;
        }
        values.iter().map(|value| literal(&value, dtype)).collect()
    }
}

/// A value to compare a column of the given type with, exact. `None` for NULL, NaN and infinity.
fn literal(value: &AnyValue, dtype: &DataType) -> Option<Value> {
    Some(match (dtype, value.as_borrowed()) {
        (DataType::Boolean, AnyValue::Boolean(v)) => json!(v),
        (DataType::Int32, AnyValue::Int32(v)) => json!(v),
        (DataType::Int64, AnyValue::Int64(v)) => json!(v),
        (DataType::Float32, AnyValue::Float32(v)) if v.is_finite() => json!(f64::from(v)),
        (DataType::Float64, AnyValue::Float64(v)) if v.is_finite() => json!(v),
        (DataType::String, AnyValue::String(v)) => json!(v),
        (DataType::Decimal(_, scale), AnyValue::Decimal(v, _, value_scale)) => {
            json!(decimal(rescale(v, value_scale, *scale)?, *scale))
        },
        (DataType::Date, AnyValue::Date(days)) => json!(days),
        (DataType::Time, AnyValue::Time(ns)) if ns % 1000 == 0 => json!(ns / 1000),
        (DataType::Datetime(unit, zone), AnyValue::Datetime(v, value_unit, value_zone))
            if *unit == value_unit && zone.as_ref() == value_zone =>
        {
            match unit {
                TimeUnit::Microseconds => json!(v),
                // As text with all digits: the planner takes fewer as rounded.
                TimeUnit::Nanoseconds => {
                    let zone = if zone.is_some() { "+00:00" } else { "" };
                    let time = chrono::DateTime::from_timestamp_nanos(v);
                    json!(format!("{}{zone}", time.format("%Y-%m-%dT%H:%M:%S%.9f")))
                },
                TimeUnit::Milliseconds => return None,
            }
        },
        _ => return None,
    })
}

/// The same value at another scale, if it has one.
fn rescale(unscaled: i128, from: usize, to: usize) -> Option<i128> {
    let factor = 10i128.checked_pow(u32::try_from(from.abs_diff(to)).ok()?)?;
    if to >= from {
        unscaled.checked_mul(factor)
    } else {
        (unscaled % factor == 0).then(|| unscaled / factor)
    }
}

fn decimal(unscaled: i128, scale: usize) -> String {
    let sign = if unscaled < 0 { "-" } else { "" };
    let digits = format!("{:0>width$}", unscaled.unsigned_abs(), width = scale + 1);
    let (integer, fraction) = digits.split_at(digits.len() - scale);
    let point = if scale > 0 { "." } else { "" };
    format!("{sign}{integer}{point}{fraction}")
}

#[cfg(test)]
mod tests {
    use polars_plan::dsl::Expr;
    use polars_plan::dsl::functions::{col, lit};
    use polars_plan::plans::{ExprToIRContext, to_expr_ir, typed_lit};

    use super::*;

    fn translate(filter: Expr) -> Option<Value> {
        let nested = DataType::try_new_struct([
            Field::new("x".into(), DataType::Int64),
            Field::new("y.z".into(), DataType::Int64),
            Field::new(
                "ts".into(),
                DataType::Datetime(TimeUnit::Microseconds, None),
            ),
        ])
        .unwrap();
        let utc = TimeZone::opt_try_new(Some("UTC")).unwrap();
        let schema = Schema::from_iter([
            Field::new("i".into(), DataType::Int32),
            Field::new("l".into(), DataType::Int64),
            Field::new("f".into(), DataType::Float32),
            Field::new("g".into(), DataType::Float64),
            Field::new("dec".into(), DataType::Decimal(9, 2)),
            Field::new("s".into(), DataType::String),
            Field::new("b".into(), DataType::Boolean),
            Field::new("d".into(), DataType::Date),
            Field::new("t".into(), DataType::Time),
            Field::new(
                "us".into(),
                DataType::Datetime(TimeUnit::Microseconds, None),
            ),
            Field::new("ns".into(), DataType::Datetime(TimeUnit::Nanoseconds, None)),
            Field::new("nsz".into(), DataType::Datetime(TimeUnit::Nanoseconds, utc)),
            Field::new("bin".into(), DataType::Binary),
            Field::new("a.b".into(), DataType::Int64),
            Field::new("st".into(), nested),
        ]);
        let mut arena = Arena::new();
        let mut ctx = ExprToIRContext::new(&mut arena, &schema);
        let filter = to_expr_ir(&filter, &mut ctx).unwrap();
        let json = pruning_filter(filter.node(), &arena, &schema)?;
        assert!(!json.contains(r#""type":"not""#), "{json}");
        Some(serde_json::from_str(&json).unwrap())
    }

    fn value(dtype: DataType, value: AnyValue<'static>) -> Expr {
        lit(Scalar::new(dtype, value))
    }

    fn datetime(v: i64, unit: TimeUnit) -> Expr {
        value(
            DataType::Datetime(unit, None),
            AnyValue::Datetime(v, unit, None),
        )
    }

    fn list<T, P: ?Sized>(values: T) -> Expr
    where
        Series: NamedFrom<T, P>,
    {
        let values = Series::new(PlSmallStr::EMPTY, values);
        lit(values.implode().unwrap().into_series())
    }

    #[test]
    fn filters() {
        let eq = |term: &str, value: Value| json!({"type": "eq", "term": term, "value": value});
        let field = |name: &str| col("st").struct_().field_by_name(name);
        let (one, two) = (col("l").eq(typed_lit(1i64)), col("l").eq(typed_lit(2i64)));
        let unknown = || col("l").eq(col("l"));
        let dec = |v, scale| value(DataType::Decimal(9, scale), AnyValue::Decimal(v, 9, scale));
        let (us, ns) = (TimeUnit::Microseconds, TimeUnit::Nanoseconds);

        for (filter, expected) in [
            (one.clone(), eq("l", json!(1))),
            (
                typed_lit(1i64).lt(col("l")),
                json!({"type": "gt", "term": "l", "value": 1}),
            ),
            (col("l").eq_missing(typed_lit(1i64)), eq("l", json!(1))),
            (col("b").not(), eq("b", json!(false))),
            (field("x").eq(typed_lit(1i64)), eq("st.x", json!(1))),
            // Parts that are not translated.
            (one.clone().and(unknown()), eq("l", json!(1))),
            (
                one.clone().or(two.clone()).and(unknown()),
                json!({"type": "or", "left": eq("l", json!(1)), "right": eq("l", json!(2))}),
            ),
            (
                col("l").is_between(typed_lit(1i64), typed_lit(5i64), ClosedInterval::Left),
                json!({"type": "and",
                    "left": {"type": "gt-eq", "term": "l", "value": 1},
                    "right": {"type": "lt", "term": "l", "value": 5}}),
            ),
            (
                col("g").is_between(typed_lit(1.0), typed_lit(f64::NAN), ClosedInterval::Both),
                json!({"type": "or",
                    "left": {"type": "gt-eq", "term": "g", "value": 1.0},
                    "right": {"type": "is-nan", "term": "g"}}),
            ),
            // Values.
            (
                col("g").eq(typed_lit(f64::NAN)),
                json!({"type": "is-nan", "term": "g"}),
            ),
            (
                col("g").neq(typed_lit(f64::NAN)),
                json!({"type": "not-nan", "term": "g"}),
            ),
            (
                col("f").eq(typed_lit(0.1f32)),
                eq("f", json!(0.10000000149011612)),
            ),
            (col("dec").eq(dec(-5, 2)), eq("dec", json!("-0.05"))),
            (col("dec").eq(dec(1234, 0)), eq("dec", json!("1234.00"))),
            (col("dec").eq(dec(-12300, 4)), eq("dec", json!("-1.23"))),
            (
                col("t").eq(value(DataType::Time, AnyValue::Time(5_000))),
                eq("t", json!(5)),
            ),
            (col("us").eq(datetime(-1, us)), eq("us", json!(-1))),
            (
                col("ns").eq(datetime(-1, ns)),
                eq("ns", json!("1969-12-31T23:59:59.999999999")),
            ),
            (
                col("nsz").eq(value(
                    DataType::Datetime(ns, Some(TimeZone::UTC)),
                    AnyValue::DatetimeOwned(1_000, ns, Some(std::sync::Arc::new(TimeZone::UTC))),
                )),
                eq("nsz", json!("1970-01-01T00:00:00.000001000+00:00")),
            ),
            (
                col("l").is_in(list([1i64, 2]), false).not(),
                json!({"type": "not-in", "term": "l", "values": [1, 2]}),
            ),
            (
                col("l").is_in(list([1i64, 2]), true),
                json!({"type": "in", "term": "l", "values": [1, 2]}),
            ),
            (
                col("l").is_in(list([Some(1i64), None]), false),
                json!({"type": "in", "term": "l", "values": [1]}),
            ),
            (
                col("d").is_in(
                    lit(Series::new(PlSmallStr::EMPTY, [0i32])
                        .cast(&DataType::Date)
                        .unwrap()
                        .implode()
                        .unwrap()
                        .into_series()),
                    false,
                ),
                json!({"type": "in", "term": "d", "values": [0]}),
            ),
            (
                col("s").str().starts_with(lit("a")).not(),
                json!({"type": "not-starts-with", "term": "s", "value": "a"}),
            ),
        ] {
            assert_eq!(translate(filter.clone()), Some(expected), "{filter:?}");
        }

        let null = value(DataType::Int64, AnyValue::Null);
        for filter in [
            col("f").lt(typed_lit(f32::INFINITY)),
            col("dec").eq(dec(12345, 4)),
            one.clone().or(unknown()),
            one.clone().or(two.clone().and(unknown()).or(unknown())),
            one.clone().and(two).not(),
            unknown().not(),
            (col("l") + typed_lit(1i64)).eq(typed_lit(1i64)),
            col("l").cast(DataType::Int32).eq(typed_lit(1i32)),
            col("l").eq(typed_lit(1i32)),
            col("l").eq(null),
            col("dec").is_nan(),
            col("l").eq_missing(value(DataType::Int64, AnyValue::Null)),
            col("l").neq_missing(typed_lit(1i64)),
            col("g").gt(typed_lit(f64::NAN)),
            col("g").lt(typed_lit(f64::INFINITY)),
            col("t").gt(value(DataType::Time, AnyValue::Time(5_001))),
            col("us").gt(datetime(1, ns)),
            col("nsz").gt(datetime(1, ns)),
            col("bin").eq(value(
                DataType::Binary,
                AnyValue::BinaryOwned(b"a".to_vec()),
            )),
            col("a.b").eq(typed_lit(1i64)),
            field("y.z").eq(typed_lit(1i64)),
            field("x").is_null(),
            field("ts").gt(datetime(1, us)),
            col("l").is_in(list([Some(1i64), None]), true),
            col("l").is_in(list([Some(1i64), None]), false).not(),
            col("l").is_in(list([0i64; 0]), false).not(),
            col("l").is_in(list([0i64; MAX_IN_VALUES + 1]), false),
            col("g").is_in(list([f64::NAN]), false),
            col("us").is_in(
                lit(Series::new("".into(), [1i64])
                    .cast(&DataType::Datetime(ns, None))
                    .unwrap()),
                false,
            ),
        ] {
            assert_eq!(translate(filter.clone()), None, "{filter:?}");
        }
    }

    /// The planner refuses JSON deeper than 512 levels.
    #[test]
    fn long_and_deep_filters() {
        fn depth(value: &Value) -> usize {
            match value {
                Value::Object(map) => 1 + map.values().map(depth).max().unwrap_or(0),
                _ => 0,
            }
        }
        let term = |i: i64| col("l").eq(typed_lit(i));
        let chain = (1..2_000).fold(term(0), |chain, i| chain.or(term(i)));
        assert_eq!(depth(&translate(chain).unwrap()), 12);

        let nested = (1..100).fold(term(0), |nested, i| match i % 2 {
            0 => nested.or(term(i)),
            _ => nested.and(term(i)),
        });
        assert!(depth(&translate(nested).unwrap()) <= MAX_NESTING + 1);
    }
}
