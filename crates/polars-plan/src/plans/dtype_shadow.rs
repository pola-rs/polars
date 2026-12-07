//! Test-only differential observations of named outputs over frame scans.

use std::cell::RefCell;

mod aggregate;
#[cfg(feature = "dtype-array")]
mod array;
mod binary;
#[cfg(feature = "bitwise")]
mod bitwise;
mod boolean;
#[cfg(feature = "business")]
mod business;
mod bytes;
#[cfg(feature = "dtype-categorical")]
mod categories;
mod list;
#[cfg(feature = "dtype-map")]
mod map;
mod math;
#[cfg(feature = "range")]
mod range;
#[cfg(any(feature = "rolling_window", feature = "rolling_window_by"))]
mod rolling;
mod source_path;
#[cfg(feature = "strings")]
mod string;
#[cfg(feature = "dtype-struct")]
mod struct_fields;
#[cfg(feature = "temporal")]
mod temporal;

use polars_core::prelude::*;
use polars_dtype_spec::{Diagnostic, Operand, Operation, resolve, resolve_builtin};
use serde_json::{Value, json};

use crate::prelude::*;

#[cfg(any(
    feature = "array_to_struct",
    feature = "list_to_struct",
    feature = "dtype-struct"
))]
fn check_field_names(names: &[PlSmallStr]) -> Result<(), Diagnostic> {
    let mut seen = PlIndexSet::with_capacity(names.len());
    for name in names {
        if !seen.insert(name) {
            return Err(polars_dtype_spec::invalid("duplicate output field name").at("fields"));
        }
    }
    Ok(())
}

#[derive(Default)]
struct Session {
    collects: usize,
    auto_streaming_bypasses: usize,
    schemas: usize,
    records: Vec<Value>,
    schema_records: Vec<Value>,
}

thread_local! {
    static SESSION: RefCell<Option<Session>> = const { RefCell::new(None) };
}

pub fn start() -> bool {
    SESSION.with_borrow_mut(|slot| {
        if slot.is_some() {
            return false;
        }
        *slot = Some(Session::default());
        true
    })
}

pub fn finish() -> Option<String> {
    let s = SESSION.with_borrow_mut(Option::take)?;
    Some(
        json!({
            "collects": s.collects, "records": s.records,
            "auto_streaming_bypasses": s.auto_streaming_bypasses,
            "schemas": s.schemas, "schema_records": s.schema_records,
        })
        .to_string(),
    )
}

fn original(mut plan: &DslPlan) -> &DslPlan {
    while let DslPlan::IR { dsl, .. } = plan {
        plan = dsl;
    }
    plan
}

/// Follow only row operations whose output field names and logical dtypes are unchanged.
fn frame_input(mut input: &DslPlan) -> Option<(&Schema, Vec<&'static str>)> {
    let mut steps = Vec::new();
    loop {
        let plan = original(input);
        input = match plan {
            DslPlan::DataFrameScan { schema, .. } => return Some((schema, steps)),
            DslPlan::Filter { input, .. }
            | DslPlan::Sort { input, .. }
            | DslPlan::Slice { input, .. }
            | DslPlan::Cache { input, .. }
            | DslPlan::Distinct { input, .. } => input,
            _ => return None,
        };
        steps.push(<&'static str>::from(plan));
    }
}

// This metadata is diagnostic only. Never call an extension's formatter or read
// a category mapping (it can grow with the observed data).
fn describe(d: &DataType) -> Value {
    use DataType::*;
    match d {
        // Keep T4's primitive numeric labels for its frozen fixtures.
        List(inner) if inner.is_primitive_numeric() => json!(format!("List({inner:?})")),
        List(inner) => json!({"List": describe(inner)}),
        Array(inner, width) => json!({"Array": [describe(inner), width]}),
        Struct(fields) => json!({"Struct": fields.iter().map(|f|
            json!([f.name().as_str(), describe(f.dtype())])).collect::<Vec<_>>()}),
        Decimal(p, s) => json!({"Decimal": [p, s]}),
        Duration(unit) => json!({"Duration": unit.to_ascii()}),
        Datetime(unit, tz) => {
            json!({"Datetime": [unit.to_ascii(), tz.as_ref().map(|tz| tz.as_str())]})
        },
        #[cfg(feature = "dtype-categorical")]
        Enum(domain, _) => json!({"Enum": domain.categories().values_iter().collect::<Vec<_>>()}),
        #[cfg(feature = "dtype-categorical")]
        Categorical(domain, _) => json!({"Categorical": [
            domain.name().as_str(), domain.namespace().as_str(), domain.physical().as_str()
        ]}),
        #[cfg(feature = "dtype-map")]
        Map(key, value) => json!({"Map": [describe(key), describe(value)]}),
        _ => json!(<&'static str>::from(d)),
    }
}

struct Node {
    name: Option<PlSmallStr>,
    single: bool,
    operand: Option<Operand>,
    description: Value,
}

impl Node {
    fn gap(reason: &str) -> Self {
        Self {
            name: None,
            single: false,
            operand: None,
            description: json!({"unavailable": reason}),
        }
    }
}

fn child(expr: &Expr, schema: &Schema, depth: usize) -> Node {
    if depth > 8 {
        return Node::gap("tree depth limit");
    }
    match expr {
        Expr::Column(name) => {
            let dt = schema.get(name);
            Node {
                name: Some(name.clone()),
                single: true,
                operand: dt.cloned().map(Operand::Typed),
                description: json!({"column": name.as_str(), "dtype": dt.map(describe)}),
            }
        },
        Expr::Literal(lit) => {
            let (operand, description) = match lit {
                LiteralValue::Dyn(DynLiteralValue::Int(v)) => {
                    (Some(Operand::IntLiteral(*v)), json!({"int": v.to_string()}))
                },
                LiteralValue::Scalar(s) => (
                    Some(Operand::Typed(s.dtype().clone())),
                    json!({"typed": describe(s.dtype())}),
                ),
                LiteralValue::Series(s) => (
                    Some(Operand::Typed(s.dtype().clone())),
                    json!({"series": describe(s.dtype())}),
                ),
                _ => (None, json!({"unavailable": "unsupported literal"})),
            };
            Node {
                name: Some(lit.output_column_name()),
                single: true,
                operand,
                description,
            }
        },
        Expr::Alias(expr, alias) => {
            let mut node = child(expr, schema, depth + 1);
            node.name = Some(alias.clone());
            let aliases = node
                .description
                .as_object_mut()
                .unwrap()
                .entry("aliases")
                .or_insert_with(|| json!([]));
            aliases.as_array_mut().unwrap().push(json!(alias.as_str()));
            node
        },
        _ => call(expr, schema, depth).unwrap_or_else(|| Node::gap("opaque expression")),
    }
}

fn call(expr: &Expr, schema: &Schema, depth: usize) -> Option<Node> {
    let mut parameters = json!({});
    let output = None;
    let argument = |arg: &Expr| child(arg, schema, depth + 1);
    let (name, family, op, args): (_, _, _, Vec<&Expr>) = match expr {
        Expr::Agg(f) => {
            let (name, params, input) = aggregate::describe(f);
            return Some(observe(
                name,
                "aggregate",
                params,
                None,
                std::iter::once(argument(input)),
                |args| resolve_builtin(args, |args| aggregate::infer(f, args)),
            ));
        },
        Expr::BinaryExpr { left, op, right } => {
            let (name, family) = match op {
                Operator::Plus => ("add", "structural"),
                Operator::Minus => ("sub", "arithmetic"),
                Operator::Eq => ("eq", "domain"),
                Operator::TrueDivide => ("truediv", "literal"),
                Operator::LogicalAnd => ("logical_and", "binary"),
                Operator::LogicalOr => ("logical_or", "binary"),
                _ => (&*op.to_string(), "binary"),
            };
            return Some(observe(
                name,
                family,
                parameters,
                None,
                [left, right]
                    .into_iter()
                    .map(|arg| child(arg, schema, depth + 1)),
                |args| resolve_builtin(args, |args| binary::infer(*op, args)),
            ));
        },
        Expr::Function { input, function } => {
            use FunctionExpr as F;
            let args = input.iter().map(argument);
            let (name, family, op) = match function {
                #[cfg(feature = "range")]
                F::Range(f) => {
                    return Some(function_call(
                        f,
                        "range",
                        range::parameters(f),
                        None,
                        args,
                        range::infer,
                    ));
                },
                F::Pow(f) => {
                    return Some(function_call(f, "math", json!({}), None, args, math::pow));
                },
                #[cfg(feature = "trigonometry")]
                F::Trigonometry(f) => {
                    return Some(function_call(f, "math", json!({}), None, args, math::trig));
                },
                #[cfg(feature = "trigonometry")]
                F::Atan2 => {
                    return Some(observe("arctan2", "math", json!({}), None, args, |args| {
                        resolve_builtin(args, math::atan2)
                    }));
                },
                #[cfg(feature = "bitwise")]
                F::Bitwise(f) => {
                    return Some(function_call(
                        f,
                        "bitwise",
                        json!({}),
                        None,
                        args,
                        bitwise::infer,
                    ));
                },
                #[cfg(feature = "dtype-categorical")]
                F::Categorical(f) => {
                    return Some(function_call(
                        f,
                        "categorical",
                        categories::parameters(f),
                        None,
                        args,
                        categories::infer,
                    ));
                },
                #[cfg(feature = "business")]
                F::Business(f) => {
                    return Some(function_call(
                        f,
                        "business",
                        business::parameters(f),
                        None,
                        args,
                        business::infer,
                    ));
                },
                #[cfg(feature = "rolling_window")]
                F::RollingExpr {
                    function: f,
                    options,
                } => {
                    return Some(function_call(
                        f,
                        "rolling",
                        rolling::parameters(f, options),
                        None,
                        args,
                        |f, args| rolling::infer(f, options, args),
                    ));
                },
                #[cfg(feature = "rolling_window_by")]
                F::RollingExprBy {
                    function_by: f,
                    options,
                } => {
                    return Some(function_call(
                        f,
                        "rolling",
                        rolling::parameters_by(options),
                        None,
                        args,
                        |f, args| rolling::infer_by(f, options, args),
                    ));
                },
                #[cfg(feature = "dtype-array")]
                F::ArrayExpr(f) => {
                    return Some(function_call(
                        f,
                        "array",
                        array::parameters(f),
                        None,
                        args,
                        array::infer,
                    ));
                },
                F::BinaryExpr(f) => {
                    return Some(function_call(
                        f,
                        "bytes",
                        bytes::parameters(f),
                        None,
                        args,
                        bytes::infer,
                    ));
                },
                FunctionExpr::Boolean(f) => {
                    let output = input.is_empty().then(|| f.to_string().into());
                    return Some(function_call(
                        f,
                        "boolean",
                        boolean::parameters(f),
                        output,
                        args,
                        boolean::infer,
                    ));
                },
                #[cfg(feature = "strings")]
                FunctionExpr::StringExpr(f) => {
                    let output = (input.is_empty() && matches!(f, StringFunction::Format { .. }))
                        .then(crate::constants::get_literal_name);
                    return Some(function_call(
                        f,
                        "string",
                        string::parameters(f),
                        output,
                        args,
                        string::infer,
                    ));
                },
                #[cfg(feature = "temporal")]
                FunctionExpr::TemporalExpr(f) => {
                    return Some(function_call(
                        f,
                        "temporal",
                        temporal::parameters(f),
                        None,
                        args,
                        temporal::infer,
                    ));
                },
                FunctionExpr::Correlation {
                    method: CorrelationMethod::Covariance(ddof),
                } => {
                    parameters = json!({"ddof": ddof});
                    ("cov", "covariance", Operation::Covariance)
                },
                F::ListExpr(f) => {
                    let (name, family) = match f {
                        ListFunction::Concat => ("concat_list", "literal"),
                        ListFunction::Get(_) => ("list.get", "structural"),
                        _ => (&*f.to_string(), "list"),
                    };
                    return Some(observe(
                        name,
                        family,
                        list::parameters(f),
                        None,
                        args,
                        |args| resolve_builtin(args, |args| list::infer(f, args)),
                    ));
                },
                FunctionExpr::Coalesce if input.len() == 2 => {
                    ("coalesce", "arithmetic", Operation::Coalesce)
                },
                #[cfg(feature = "dtype-map")]
                F::MapExpr(f) => {
                    let family = if matches!(f, MapFunction::Get) {
                        "domain"
                    } else {
                        "map"
                    };
                    return Some(function_call(f, family, json!({}), None, args, map::infer));
                },
                #[cfg(feature = "dtype-struct")]
                F::StructExpr(f) => {
                    let (name, family, output) = match f {
                        StructFunction::FieldByName(field) => {
                            ("struct.field", "structural", Some(field.clone()))
                        },
                        _ => (&*f.to_string(), "struct", None),
                    };
                    let mut node = observe(
                        name,
                        family,
                        struct_fields::parameters(f),
                        output,
                        args,
                        |args| resolve_builtin(args, |args| struct_fields::infer(f, args)),
                    );
                    if matches!(
                        f,
                        StructFunction::SelectFields(_) | StructFunction::MapFieldNames(_)
                    ) {
                        node.single = false;
                    }
                    return Some(node);
                },
                // Outside the currently observed families. Keep this explicit: a new DSL
                // operation must either acquire a rule or be recorded as unobserved.
                F::Sql(_)
                | F::TruncArith(_)
                | F::Correlation { .. }
                | F::Coalesce
                | F::Negate
                | F::NullCount
                | F::Mm3Hash
                | F::FillNull
                | F::FillNullWithStrategy(_)
                | F::Append { .. }
                | F::ShiftAndFill
                | F::Shift
                | F::DropNans
                | F::DropNulls
                | F::Quantile { .. }
                | F::ArgUnique
                | F::ArgMin
                | F::ArgMax
                | F::ArgSort { .. }
                | F::MinBy
                | F::MaxBy
                | F::Product
                | F::Repeat
                | F::AsList
                | F::Reverse
                | F::Unique(_)
                | F::RaiseError
                | F::UpperBound
                | F::LowerBound
                | F::ConcatExpr(_)
                | F::ToPhysical
                | F::SetSortedFlag(_)
                | F::FoldHorizontal { .. }
                | F::ReduceHorizontal { .. }
                | F::MaxHorizontal
                | F::MinHorizontal
                | F::SumHorizontal { .. }
                | F::MeanHorizontal { .. }
                | F::GatherEvery { .. }
                | F::ExtendConstant
                | F::RowEncode { .. } => return None,
                #[cfg(feature = "dtype-array")]
                F::Reshape(_) => return None,
                #[cfg(feature = "dtype-struct")]
                F::AsStruct
                | F::ValueCounts { .. }
                | F::CumReduceHorizontal { .. }
                | F::CumFoldHorizontal { .. }
                | F::CumSumHorizontal
                | F::RowDecode { .. } => return None,
                #[cfg(feature = "dtype-decimal")]
                F::DecimalArith { .. } => return None,
                #[cfg(feature = "dtype-extension")]
                F::Extension(_) => return None,
                #[cfg(feature = "abs")]
                F::Abs => return None,
                #[cfg(feature = "hist")]
                F::Hist { .. } => return None,
                #[cfg(feature = "row_hash")]
                F::Hash(_) => return None,
                #[cfg(feature = "arg_where")]
                F::ArgWhere => return None,
                #[cfg(feature = "index_of")]
                F::IndexOf => return None,
                #[cfg(feature = "search_sorted")]
                F::SearchSorted { .. } => return None,
                #[cfg(feature = "sign")]
                F::Sign => return None,
                #[cfg(feature = "mode")]
                F::Mode { .. } => return None,
                #[cfg(feature = "moment")]
                F::Skew(_) | F::Kurtosis(..) => return None,
                #[cfg(feature = "repeat_by")]
                F::RepeatBy => return None,
                #[cfg(feature = "rank")]
                F::Rank { .. } => return None,
                #[cfg(feature = "round_series")]
                F::Clip { .. }
                | F::Round { .. }
                | F::RoundSF { .. }
                | F::Truncate { .. }
                | F::Floor
                | F::Ceil => return None,
                #[cfg(feature = "top_k")]
                F::TopK { .. } | F::TopKBy { .. } => return None,
                #[cfg(feature = "cum_agg")]
                F::CumCount { .. }
                | F::CumSum { .. }
                | F::CumProd { .. }
                | F::CumMin { .. }
                | F::CumMax { .. } => return None,
                #[cfg(feature = "unique_counts")]
                F::UniqueCounts => return None,
                #[cfg(feature = "approx_unique")]
                F::ApproxNUnique => return None,
                #[cfg(feature = "approx_quantile")]
                F::ApproxQuantile { .. } => return None,
                #[cfg(feature = "diff")]
                F::Diff(_) => return None,
                #[cfg(feature = "pct_change")]
                F::PctChange => return None,
                #[cfg(feature = "interpolate")]
                F::Interpolate(_) => return None,
                #[cfg(feature = "interpolate_by")]
                F::InterpolateBy => return None,
                #[cfg(feature = "log")]
                F::Entropy { .. }
                | F::XLogY { .. }
                | F::Log
                | F::Log1p
                | F::Exp
                | F::Erf
                | F::Erfc => return None,
                #[cfg(feature = "peaks")]
                F::PeakMin | F::PeakMax => return None,
                #[cfg(feature = "cutqcut")]
                F::Cut { .. } | F::QCut { .. } | F::Bin(_) => return None,
                #[cfg(feature = "rle")]
                F::RLE | F::RLEID => return None,
                #[cfg(feature = "random")]
                F::Random { .. } => return None,
                #[cfg(feature = "ffi_plugin")]
                F::FfiPlugin { .. } => return None,
                #[cfg(feature = "ewma")]
                F::EwmMean { .. } | F::EwmSum { .. } | F::EwmStd { .. } | F::EwmVar { .. } => {
                    return None;
                },
                #[cfg(feature = "ewma_by")]
                F::EwmMeanBy { .. } | F::EwmSumBy { .. } => return None,
                #[cfg(feature = "replace")]
                F::Replace | F::ReplaceStrict { .. } => return None,
                #[cfg(feature = "reinterpret")]
                F::Reinterpret(..) => return None,
            };
            (name, family, op, input.iter().collect())
        },
        // These bind operands or name outputs rather than providing a call to check.
        Expr::Element
        | Expr::Alias(..)
        | Expr::Column(_)
        | Expr::Literal(_)
        | Expr::Selector(_) => {
            return None;
        },
        #[cfg(feature = "dtype-struct")]
        Expr::Field(_) | Expr::StructEval { .. } => return None,
        #[cfg(feature = "dynamic_group_by")]
        Expr::Rolling { .. } => return None,
        Expr::DataTypeFunction(_)
        | Expr::Cast { .. }
        | Expr::Sort { .. }
        | Expr::Gather { .. }
        | Expr::SortBy { .. }
        | Expr::Ternary { .. }
        | Expr::Explode { .. }
        | Expr::Filter { .. }
        | Expr::Over { .. }
        | Expr::Slice { .. }
        | Expr::KeepName(_)
        | Expr::Len
        | Expr::AnonymousFunction { .. }
        | Expr::Eval { .. }
        | Expr::SubPlan(..)
        | Expr::RenameAlias { .. }
        | Expr::PipeWithDtype { .. }
        | Expr::Display { .. } => return None,
    };
    Some(observe(
        name,
        family,
        parameters,
        output,
        args.into_iter().map(|arg| child(arg, schema, depth + 1)),
        |args| resolve(op, args),
    ))
}

fn function_call<F: std::fmt::Display>(
    f: &F,
    family: &str,
    parameters: Value,
    output: Option<PlSmallStr>,
    args: impl ExactSizeIterator<Item = Node>,
    rule: impl FnOnce(&F, &[Operand]) -> Result<DataType, Diagnostic>,
) -> Node {
    observe(&f.to_string(), family, parameters, output, args, |args| {
        resolve_builtin(args, |args| rule(f, args))
    })
}

fn observe(
    name: &str,
    family: &str,
    parameters: Value,
    mut output: Option<PlSmallStr>,
    args: impl ExactSizeIterator<Item = Node>,
    infer: impl FnOnce(&[Operand]) -> Result<DataType, Diagnostic>,
) -> Node {
    let mut inputs = Vec::with_capacity(args.len());
    let mut operands = Vec::with_capacity(args.len());
    let mut folded = false;
    let mut single = true;
    let mut defect = None;
    for (i, node) in args.enumerate() {
        single &= node.single;
        if let Some(kind @ ("Internal" | "Malformed")) =
            node.description["diagnostic_kind"].as_str()
        {
            defect = Some((
                kind.to_owned(),
                format!("operand[{i}]: {}", node.description["diagnostic"]),
            ));
        }
        if i == 0 && output.is_none() {
            output = node.name;
        }
        if let Some(operand) = node.operand {
            operands.push(operand);
        }
        // Keep the unresolved literal subtree, not the planner's folded result.
        let desc = node.description;
        if name == "add"
            && i == 1
            && desc["operation"] == "add"
            && desc.get("aliases").is_none()
            && desc["inputs"].as_array().is_some_and(|xs| {
                xs.len() == 2
                    && xs
                        .iter()
                        .all(|x| x.get("int").is_some() && x.get("aliases").is_none())
            })
        {
            folded = true;
            inputs.push(json!({"add": desc["inputs"]}));
        } else {
            inputs.push(desc);
        }
    }
    let family = if matches!(name, "add" | "truediv")
        && operands
            .iter()
            .any(|o| matches!(o, Operand::Typed(dt) if dt.is_decimal() || dt.is_temporal()))
    {
        "arithmetic"
    } else {
        family
    };
    let (dtype, kind, diagnostic) = if let Some((kind, message)) = defect {
        (None, Some(kind), Some(message))
    } else if inputs.len() != operands.len() {
        let reason = if folded {
            "#31386: unresolved typing of a folded integer subtree"
        } else {
            "child has no independent result"
        };
        (
            None,
            Some("Unsupported".to_owned()),
            Some(reason.to_owned()),
        )
    } else {
        match infer(&operands) {
            Ok(dt) => (Some(dt), None, None),
            Err(d) => (None, Some(format!("{:?}", d.kind)), Some(d.to_string())),
        }
    };
    let description = json!({
        "operation": name, "family": family, "parameters": parameters, "inputs": inputs,
        "oracle": dtype.as_ref().map(describe), "diagnostic_kind": kind, "diagnostic": diagnostic,
    });
    Node {
        name: output,
        single,
        operand: dtype.map(Operand::Typed),
        description,
    }
}

struct Call {
    output: Option<PlSmallStr>,
    oracle: Option<DataType>,
    planned: Option<DataType>,
    record: Value,
}

// Unknown metadata is not a dtype answer; extension equality may call user code.
fn comparable(d: &DataType) -> bool {
    use DataType::*;
    match d {
        Unknown(_) => false,
        Array(inner, _) | List(inner) => comparable(inner),
        Struct(fields) => fields.iter().all(|f| comparable(f.dtype())),
        #[cfg(feature = "dtype-map")]
        Map(k, v) => comparable(k) && comparable(v),
        _ => {
            d.is_numeric()
                || d.is_temporal()
                || d.is_categorical()
                || d.is_enum()
                || matches!(d, Boolean | String | Binary | BinaryOffset | Null)
        },
    }
}

// Only root expressions have a corresponding field. In a group, only a scalar
// reduction can be compared without modeling implicit list packaging.
pub struct Observation {
    schema_only: bool,
    calls: Vec<Call>,
}

impl Observation {
    /// Account for an alternate collect path without attaching the fallback engine's plan.
    pub fn auto_streaming_bypass() {
        SESSION.with_borrow_mut(|slot| {
            if let Some(session) = slot {
                session.collects += 1;
                session.auto_streaming_bypasses += 1;
            }
        });
    }

    pub fn capture(plan: &DslPlan, engine: Option<&'static str>) -> Option<Self> {
        let query = SESSION.with_borrow_mut(|session| {
            let session = session.as_mut()?;
            let count = if engine.is_some() {
                &mut session.collects
            } else {
                &mut session.schemas
            };
            *count += 1;
            Some(*count)
        })?;
        let (exprs, input, scope) = match original(plan) {
            DslPlan::Select { expr, input, .. } => (expr, input, "select"),
            DslPlan::HStack { exprs, input, .. } => (exprs, input, "with_columns"),
            DslPlan::GroupBy {
                aggs,
                input,
                apply: None,
                ..
            } => (aggs, input, "group_by"),
            _ => return None,
        };
        let (schema, input_steps) = frame_input(input)?;
        let mut calls = Vec::new();
        for (root_index, root) in exprs.iter().enumerate() {
            let mut expr = root;
            let mut aliases = Vec::new();
            while let Expr::Alias(inner, name) = expr {
                aliases.push(name);
                expr = inner;
            }
            if scope == "group_by" && !group_scalar(expr) {
                continue;
            }
            let Some(node) = call(expr, schema, 0) else {
                continue;
            };
            let output = aliases.first().map(|name| (*name).clone()).or(node.name);
            let mut record = node.description;
            if !input_steps.is_empty() {
                record["input_steps"] = json!(input_steps);
            }
            if record["operation"] == "cov" {
                record["ddof"] = record["parameters"]["ddof"].clone();
            }
            record.as_object_mut().unwrap().extend(
                json!({
                    "query": query, "scope": scope, "engine": engine.unwrap_or("schema"),
                    "source_path": source_path::path(expr),
                    "root_index": root_index, "root_count": exprs.len(),
                    "aliases": aliases.iter().map(|n| n.as_str()).collect::<Vec<_>>(),
                    "source": if engine.is_some() { "collect" } else { "schema" },
                    "output": output.as_deref(), "phase": "planning", "error": null,
                    "planned": null, "actual": null, "plan_matches": null, "actual_matches": null,
                    "plan_actual_matches": null,
                })
                .as_object()
                .unwrap()
                .clone(),
            );
            let oracle = match node.operand {
                Some(Operand::Typed(dt)) => Some(dt),
                _ => None,
            };
            let output = output.filter(|_| node.single);
            calls.push(Call {
                output,
                oracle,
                planned: None,
                record,
            });
        }
        (!calls.is_empty()).then_some(Self {
            schema_only: engine.is_none(),
            calls,
        })
    }

    pub fn planned(&mut self, schema: &Schema) {
        for c in &mut self.calls {
            let dt = c.output.as_ref().and_then(|n| schema.get(n));
            c.record["planned"] = json!(dt.map(describe));
            let dt = dt.filter(|d| comparable(d));
            c.record["plan_matches"] = json!(dt.zip(c.oracle.as_ref()).map(|(a, b)| a == b));
            c.planned = dt.cloned();
            c.record["phase"] = json!("planned");
        }
    }

    pub fn returned(&mut self, df: &DataFrame) {
        for c in &mut self.calls {
            let dt = c
                .output
                .as_ref()
                .and_then(|n| df.column(n).ok())
                .map(Column::dtype);
            c.record["actual"] = json!(dt.map(describe));
            let dt = dt.filter(|d| comparable(d));
            c.record["actual_matches"] = json!(dt.zip(c.oracle.as_ref()).map(|(a, b)| a == b));
            c.record["plan_actual_matches"] =
                json!(dt.zip(c.planned.as_ref()).map(|(a, b)| a == b));
            c.record["phase"] = json!("returned");
        }
    }

    pub fn failed(&mut self, mut err: &PolarsError) {
        use PolarsError::*;
        let kind = loop {
            match err {
                Context { error, .. } | ExprContext { error, .. } | Attached { error, .. } => {
                    err = error
                },
                IO { .. } => break "IO",
                OutOfBounds(_) => break "OutOfBounds",
                InvalidOperation(_) => break "InvalidOperation",
                // This kernel reports a concrete data failure through the generic ComputeError.
                ComputeError(msg) if msg.as_ref() == "get index is out of bounds" => {
                    break "ListIndexOutOfBounds";
                },
                ComputeError(_) => break "ComputeError",
                SchemaMismatch(_) => break "SchemaMismatch",
                ColumnNotFound(_) => break "ColumnNotFound",
                StructFieldNotFound(_) => break "StructFieldNotFound",
                _ => break "Other",
            }
        };
        for c in &mut self.calls {
            c.record["error"] = json!(kind);
        }
    }
}

fn group_scalar(expr: &Expr) -> bool {
    match expr {
        Expr::Agg(f) => matches!(aggregate::describe(f).2, Expr::Column(_)),
        Expr::Function { function, .. } => match function {
            FunctionExpr::Correlation {
                method: CorrelationMethod::Covariance(_),
            } => true,
            FunctionExpr::Boolean(f) => boolean::group_scalar(f),
            #[cfg(feature = "bitwise")]
            FunctionExpr::Bitwise(f) => bitwise::group_scalar(f),
            _ => false,
        },
        _ => false,
    }
}

impl Drop for Observation {
    fn drop(&mut self) {
        SESSION.with_borrow_mut(|slot| {
            if let Some(session) = slot {
                let dst = if self.schema_only {
                    &mut session.schema_records
                } else {
                    &mut session.records
                };
                dst.extend(self.calls.drain(..).map(|c| c.record));
            }
        });
    }
}
