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
mod casts;
#[cfg(feature = "dtype-categorical")]
mod categories;
mod conditional;
mod container_signatures;
mod domain_comparison;
#[cfg(any(feature = "dtype-map", feature = "dtype-struct"))]
mod domain_lookup;
mod evaluation;
mod expanded;
#[cfg(feature = "dtype-struct")]
mod expanded_struct;
mod float_literal_comparison;
mod float_literals;
mod group_output;
mod horizontal;
#[cfg(feature = "index_of")]
mod index_search;
mod input_schema;
mod integer_literals;
mod list;
#[cfg(feature = "list_sets")]
mod list_sets;
mod literal_boolean;
mod literal_origin;
#[cfg(feature = "dtype-map")]
mod map;
mod math;
mod name_binding;
mod naming;
mod numeric;
mod numeric_pairs;
mod order_stats;
#[cfg(feature = "range")]
mod range;
mod representation;
#[cfg(feature = "peaks")]
mod residual;
#[cfg(any(feature = "rolling_window", feature = "rolling_window_by"))]
mod rolling;
mod scoped_payload;
mod selection;
mod source_path;
#[cfg(any(
    feature = "interpolate",
    feature = "interpolate_by",
    feature = "ewma",
    feature = "ewma_by",
    feature = "hist",
    feature = "cutqcut",
    feature = "rle"
))]
mod stat_transforms;
#[cfg(feature = "strings")]
mod string;
#[cfg(feature = "dtype-struct")]
mod struct_fields;
#[cfg(feature = "temporal")]
mod temporal;
mod temporal_comparison;
mod transforms;
mod type_expr;
mod window;

use evaluation::Binding;
use polars_core::prelude::*;
use polars_dtype_spec::{Diagnostic, Operand, resolve_builtin};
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
    fn dtype(&self) -> Option<&DataType> {
        match &self.operand {
            Some(Operand::Typed(dt)) => Some(dt),
            _ => None,
        }
    }

    fn gap(reason: &str) -> Self {
        Self {
            name: None,
            single: false,
            operand: None,
            description: json!({"unavailable": reason}),
        }
    }
}

const MAX_CHILD_DEPTH: usize = 8;

fn child(expr: &Expr, scope: Binding<'_>, depth: usize) -> Node {
    if depth > MAX_CHILD_DEPTH {
        return Node::gap("tree depth limit");
    }
    if let Some(node) = evaluation::binding(expr, scope) {
        return node;
    }
    match expr {
        Expr::Column(name) => {
            let Binding::Frame(schema) = scope else {
                return Node::gap("column outside the frame scope");
            };
            let dt = schema.get(name);
            Node {
                name: Some(name.clone()),
                single: true,
                operand: dt.filter(|dt| comparable(dt)).cloned().map(Operand::Typed),
                description: json!({"column": name.as_str(), "dtype": dt.map(describe)}),
            }
        },
        Expr::Literal(lit) => {
            let (operand, description) = match lit {
                LiteralValue::Dyn(DynLiteralValue::Int(v)) => {
                    (Some(Operand::IntLiteral(*v)), json!({"int": v.to_string()}))
                },
                LiteralValue::Dyn(DynLiteralValue::Float(v)) => {
                    (None, json!({"float": v.to_string()}))
                },
                LiteralValue::Scalar(s) => (
                    comparable(s.dtype()).then(|| Operand::Typed(s.dtype().clone())),
                    json!({"typed": describe(s.dtype())}),
                ),
                LiteralValue::Series(s) => (
                    comparable(s.dtype()).then(|| Operand::Typed(s.dtype().clone())),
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
        wrapper if let Some(inner) = naming::inner(wrapper) => {
            let mut node = child(inner, scope, depth + 1);
            node.name = naming::output_name(wrapper, node.name);
            if let Expr::Alias(_, alias) = wrapper {
                let aliases = node
                    .description
                    .as_object_mut()
                    .unwrap()
                    .entry("aliases")
                    .or_insert_with(|| json!([]));
                aliases.as_array_mut().unwrap().push(json!(alias.as_str()));
            } else {
                node.description["naming_wrapper"] = json!(<&str>::from(wrapper));
                node.single &= node.name.is_some();
            }
            node
        },
        _ => {
            let mut node =
                call(expr, scope, depth).unwrap_or_else(|| Node::gap("opaque expression"));
            // A standalone default width is not proof of the dtype a parent will consume.
            if node.operand.is_some() && literal_origin::is_unmaterialized_literal_result(expr) {
                node.operand = None;
            }
            node
        },
    }
}

fn call(expr: &Expr, scope: Binding<'_>, depth: usize) -> Option<Node> {
    let argument = |arg: &Expr| child(arg, scope, depth + 1);
    match expr {
        Expr::Len
        | Expr::Slice { .. }
        | Expr::Sort { .. }
        | Expr::SortBy { .. }
        | Expr::Filter { .. }
        | Expr::Explode { .. }
        | Expr::Gather { .. } => selection::call(expr, scope, depth),
        Expr::Cast {
            expr,
            dtype,
            options,
        } => {
            let mut params = casts::parameters(dtype, *options);
            if dtype.as_literal().is_none() {
                params["target"] = type_expr::describe(dtype);
            }
            Some(observe(
                "cast",
                "cast",
                params,
                None,
                std::iter::once(argument(expr)),
                |args| {
                    resolve_builtin(args, |args| {
                        if let Binding::Frame(schema) = scope
                            && dtype.as_literal().is_none()
                        {
                            let target = type_expr::resolve(dtype, schema, None, depth + 1)?;
                            casts::infer(&DataTypeExpr::Literal(target), *options, args)
                        } else {
                            casts::infer(dtype, *options, args)
                        }
                    })
                },
            ))
        },
        Expr::Ternary {
            predicate,
            truthy,
            falsy,
        } => {
            let arms = [argument(predicate), argument(truthy), argument(falsy)];
            let output = arms[1].name.clone();
            Some(observe(
                "ternary",
                "conditional",
                json!({}),
                output,
                arms.into_iter(),
                |args| resolve_builtin(args, conditional::infer_ternary),
            ))
        },
        Expr::Agg(f) => {
            let (name, params, input) = aggregate::describe(f);
            Some(observe(
                name,
                "aggregate",
                params,
                None,
                std::iter::once(argument(input)),
                |args| resolve_builtin(args, |args| aggregate::infer(f, args)),
            ))
        },
        Expr::BinaryExpr { left, op, right } => {
            let mut children = [argument(left), argument(right)];
            if let Some((index, dt)) =
                float_literals::bind(*op, left, right, children[0].dtype(), children[1].dtype())
                && children[index].description.get("float").is_some()
            {
                children[index].operand = Some(Operand::Typed(dt));
            }
            let (name, family) = match op {
                Operator::Plus => ("add", "structural"),
                Operator::Minus => ("sub", "arithmetic"),
                Operator::Eq => ("eq", "domain"),
                Operator::TrueDivide => ("truediv", "literal"),
                Operator::LogicalAnd => ("logical_and", "binary"),
                Operator::LogicalOr => ("logical_or", "binary"),
                _ => (&*op.to_string(), "binary"),
            };
            let proof = float_literal_comparison::infer(*op, left, right, &children);
            Some(observe_named::<false>(
                name,
                family,
                json!({}),
                None,
                children.into_iter(),
                proof,
                |args, _| resolve_builtin(args, |args| binary::infer(*op, args, [left, right])),
            ))
        },
        Expr::Function { input, function } => {
            use FunctionExpr as F;
            let args = input.iter().map(argument);
            match function {
                #[cfg(feature = "range")]
                F::Range(f) => Some(function_call(
                    f,
                    "range",
                    range::parameters(f),
                    None,
                    args,
                    range::infer,
                )),
                F::Pow(f) => Some(function_call(f, "math", json!({}), None, args, math::pow)),
                #[cfg(feature = "trigonometry")]
                F::Trigonometry(f) => {
                    Some(function_call(f, "math", json!({}), None, args, math::trig))
                },
                #[cfg(feature = "trigonometry")]
                F::Atan2 => Some(observe("arctan2", "math", json!({}), None, args, |args| {
                    resolve_builtin(args, math::atan2)
                })),
                #[cfg(feature = "bitwise")]
                F::Bitwise(f) => Some(function_call(
                    f,
                    "bitwise",
                    json!({}),
                    None,
                    args,
                    bitwise::infer,
                )),
                #[cfg(feature = "dtype-categorical")]
                F::Categorical(f) => Some(function_call(
                    f,
                    "categorical",
                    categories::parameters(f),
                    None,
                    args,
                    categories::infer,
                )),
                #[cfg(feature = "business")]
                F::Business(f) => Some(function_call(
                    f,
                    "business",
                    business::parameters(f),
                    None,
                    args,
                    business::infer,
                )),
                #[cfg(feature = "rolling_window")]
                F::RollingExpr {
                    function: f,
                    options,
                } => Some(function_call(
                    f,
                    "rolling",
                    rolling::parameters(f, options),
                    None,
                    args,
                    |f, args| rolling::infer(f, options, args),
                )),
                #[cfg(feature = "rolling_window_by")]
                F::RollingExprBy {
                    function_by: f,
                    options,
                } => Some(function_call(
                    f,
                    "rolling",
                    rolling::parameters_by(options),
                    None,
                    args,
                    |f, args| rolling::infer_by(f, options, args),
                )),
                #[cfg(feature = "dtype-array")]
                F::ArrayExpr(f) => Some(function_call(
                    f,
                    "array",
                    array::parameters(f),
                    None,
                    args,
                    array::infer,
                )),
                F::BinaryExpr(f) => Some(function_call(
                    f,
                    "bytes",
                    bytes::parameters(f),
                    None,
                    args,
                    bytes::infer,
                )),
                FunctionExpr::Boolean(f) => {
                    if let [arg] = input.as_slice()
                        && matches!(
                            float_literals::unaliased(arg),
                            Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Float(_)))
                        )
                    {
                        let node = argument(arg);
                        let proof = node
                            .description
                            .get("float")
                            .and_then(|_| literal_boolean::infer(f));
                        return Some(observe_named::<false>(
                            &f.to_string(),
                            "boolean",
                            boolean::parameters(f),
                            None,
                            std::iter::once(node),
                            proof,
                            |args, _| resolve_builtin(args, |args| boolean::infer(f, args)),
                        ));
                    }
                    let output = input.is_empty().then(|| f.to_string().into());
                    Some(function_call(
                        f,
                        "boolean",
                        boolean::parameters(f),
                        output,
                        args,
                        boolean::infer,
                    ))
                },
                #[cfg(feature = "strings")]
                FunctionExpr::StringExpr(f) => {
                    let output = (input.is_empty() && matches!(f, StringFunction::Format { .. }))
                        .then(crate::constants::get_literal_name);
                    Some(function_call(
                        f,
                        "string",
                        string::parameters(f),
                        output,
                        args,
                        string::infer,
                    ))
                },
                #[cfg(feature = "temporal")]
                FunctionExpr::TemporalExpr(f) => Some(function_call(
                    f,
                    "temporal",
                    temporal::parameters(f),
                    None,
                    args,
                    temporal::infer,
                )),
                F::Correlation { method } => {
                    let (name, family) = match method {
                        CorrelationMethod::Covariance(_) => ("cov", "covariance"),
                        _ => (&*method.to_string(), "correlation"),
                    };
                    Some(observe(
                        name,
                        family,
                        numeric_pairs::correlation_parameters(method),
                        None,
                        args,
                        |args| {
                            resolve_builtin(args, |args| numeric_pairs::correlation(method, args))
                        },
                    ))
                },
                F::ListExpr(f) => {
                    let (name, family) = match f {
                        ListFunction::Concat => ("concat_list", "literal"),
                        ListFunction::Get(_) => ("list.get", "structural"),
                        _ => (&*f.to_string(), "list"),
                    };
                    Some(observe(
                        name,
                        family,
                        list::parameters(f),
                        None,
                        args,
                        |args| {
                            resolve_builtin(args, |args| {
                                #[cfg(feature = "list_sets")]
                                if matches!(f, ListFunction::SetOperation(_)) {
                                    return list_sets::infer(args, input);
                                }
                                list::infer(f, args)
                            })
                        },
                    ))
                },
                F::Coalesce | F::FillNull | F::FillNullWithStrategy(_) => {
                    let name = match function {
                        F::Coalesce => "coalesce",
                        F::FillNull => "fill_null",
                        _ => "fill_null_with_strategy",
                    };
                    Some(observe(
                        name,
                        "conditional",
                        conditional::parameters(function),
                        None,
                        args,
                        |args| resolve_builtin(args, |args| conditional::infer(function, args)),
                    ))
                },
                #[cfg(feature = "dtype-map")]
                F::MapExpr(f) => {
                    let family = if matches!(f, MapFunction::Get) {
                        "domain"
                    } else {
                        "map"
                    };
                    Some(function_call(f, family, json!({}), None, args, map::infer))
                },
                #[cfg(feature = "dtype-struct")]
                F::StructExpr(f) => {
                    if matches!(f, StructFunction::SelectFields(_)) {
                        return None;
                    }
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
                    Some(node)
                },
                // Outside the currently observed families. Keep this explicit: a new DSL
                // operation must either acquire a rule or be recorded as unobserved.
                F::Sql(_) | F::FoldHorizontal { .. } | F::ReduceHorizontal { .. } => None,
                F::Mm3Hash | F::RaiseError | F::ToPhysical | F::RowEncode { .. } => {
                    Some(representation_node(function, args))
                },
                F::TruncArith(_) | F::Negate | F::UpperBound | F::LowerBound => {
                    numeric_node(function, args)
                },
                F::NullCount
                | F::Quantile { .. }
                | F::ArgUnique
                | F::ArgMin
                | F::ArgMax
                | F::ArgSort { .. }
                | F::MinBy
                | F::MaxBy
                | F::Product
                | F::Unique(_) => order_node(function, args),
                F::Append { .. }
                | F::ShiftAndFill
                | F::Shift
                | F::DropNans
                | F::DropNulls
                | F::Repeat
                | F::Reverse
                | F::SetSortedFlag(_)
                | F::GatherEvery { .. }
                | F::ExtendConstant => transform_node(function, args),
                F::AsList
                | F::ConcatExpr(_)
                | F::MaxHorizontal
                | F::MinHorizontal
                | F::SumHorizontal { .. }
                | F::MeanHorizontal { .. } => Some(horizontal_node::<false>(function, args)),
                #[cfg(feature = "dtype-array")]
                F::Reshape(_) => transform_node(function, args),
                #[cfg(feature = "dtype-struct")]
                F::AsStruct | F::CumSumHorizontal => Some(horizontal_node::<true>(function, args)),
                #[cfg(feature = "dtype-struct")]
                F::ValueCounts { .. } => order_node(function, args),
                #[cfg(feature = "dtype-struct")]
                F::CumReduceHorizontal { .. } | F::CumFoldHorizontal { .. } => None,
                #[cfg(feature = "dtype-struct")]
                F::RowDecode { .. } => Some(representation_node(function, args)),
                #[cfg(feature = "dtype-decimal")]
                F::DecimalArith { .. } => numeric_node(function, args),
                #[cfg(feature = "dtype-extension")]
                F::Extension(_) => None,
                #[cfg(feature = "abs")]
                F::Abs => numeric_node(function, args),
                #[cfg(feature = "hist")]
                F::Hist { .. } => stat_node(function, args),
                #[cfg(feature = "row_hash")]
                F::Hash(_) => Some(representation_node(function, args)),
                #[cfg(feature = "arg_where")]
                F::ArgWhere => order_node(function, args),
                #[cfg(feature = "index_of")]
                F::IndexOf => {
                    if let [receiver, needle] = input.as_slice() {
                        let receiver = argument(receiver);
                        let mut arg = argument(needle);
                        if arg.description.get("float").is_some() {
                            arg.operand =
                                index_search::bind_float_literal(needle, receiver.dtype())
                                    .map(Operand::Typed);
                        }
                        order_node(function, [receiver, arg].into_iter())
                    } else {
                        order_node(function, args)
                    }
                },
                #[cfg(feature = "search_sorted")]
                F::SearchSorted { .. } => order_node(function, args),
                #[cfg(feature = "sign")]
                F::Sign => numeric_node(function, args),
                #[cfg(feature = "mode")]
                F::Mode { .. } => order_node(function, args),
                #[cfg(feature = "moment")]
                F::Skew(_) | F::Kurtosis(..) => order_node(function, args),
                #[cfg(feature = "repeat_by")]
                F::RepeatBy => transform_node(function, args),
                #[cfg(feature = "rank")]
                F::Rank { .. } => order_node(function, args),
                #[cfg(feature = "round_series")]
                F::Clip { .. }
                | F::Round { .. }
                | F::RoundSF { .. }
                | F::Truncate { .. }
                | F::Floor
                | F::Ceil => numeric_node(function, args),
                #[cfg(feature = "top_k")]
                F::TopK { .. } | F::TopKBy { .. } => order_node(function, args),
                #[cfg(feature = "cum_agg")]
                F::CumCount { .. }
                | F::CumSum { .. }
                | F::CumProd { .. }
                | F::CumMin { .. }
                | F::CumMax { .. } => transform_node(function, args),
                #[cfg(feature = "unique_counts")]
                F::UniqueCounts => order_node(function, args),
                #[cfg(feature = "approx_unique")]
                F::ApproxNUnique => order_node(function, args),
                #[cfg(feature = "approx_quantile")]
                F::ApproxQuantile { .. } => order_node(function, args),
                #[cfg(feature = "diff")]
                F::Diff(_) => transform_node(function, args),
                #[cfg(feature = "pct_change")]
                F::PctChange => transform_node(function, args),
                #[cfg(feature = "interpolate")]
                F::Interpolate(_) => stat_node(function, args),
                #[cfg(feature = "interpolate_by")]
                F::InterpolateBy => stat_node(function, args),
                #[cfg(feature = "log")]
                F::Entropy { .. }
                | F::XLogY { .. }
                | F::Log
                | F::Log1p
                | F::Exp
                | F::Erf
                | F::Erfc => numeric_node(function, args),
                #[cfg(feature = "peaks")]
                F::PeakMin | F::PeakMax => Some(function_call(
                    function,
                    "residual",
                    json!({}),
                    None,
                    args,
                    residual::infer,
                )),
                #[cfg(feature = "cutqcut")]
                F::Cut { .. } | F::QCut { .. } | F::Bin(_) => stat_node(function, args),
                #[cfg(feature = "rle")]
                F::RLE | F::RLEID => stat_node(function, args),
                #[cfg(feature = "random")]
                F::Random { .. } => transform_node(function, args),
                #[cfg(feature = "ffi_plugin")]
                F::FfiPlugin { .. } => None,
                #[cfg(feature = "ewma")]
                F::EwmMean { .. } | F::EwmSum { .. } | F::EwmStd { .. } | F::EwmVar { .. } => {
                    stat_node(function, args)
                },
                #[cfg(feature = "ewma_by")]
                F::EwmMeanBy { .. } | F::EwmSumBy { .. } => stat_node(function, args),
                #[cfg(feature = "replace")]
                F::Replace | F::ReplaceStrict { .. } => Some(representation_node(function, args)),
                #[cfg(feature = "reinterpret")]
                F::Reinterpret(..) => Some(representation_node(function, args)),
            }
        },
        // These bind operands or name outputs rather than providing a call to check.
        Expr::Element
        | Expr::Alias(..)
        | Expr::Column(_)
        | Expr::Literal(_)
        | Expr::Selector(_) => None,
        #[cfg(feature = "dtype-struct")]
        Expr::Field(_) => None,
        #[cfg(feature = "dtype-struct")]
        Expr::StructEval { .. } => evaluation::call(expr, scope, depth),
        #[cfg(feature = "dynamic_group_by")]
        Expr::Rolling { .. } => window::call(expr, scope, depth),
        Expr::Over { .. } => window::call(expr, scope, depth),
        Expr::Eval { .. } => evaluation::call(expr, scope, depth),
        Expr::DataTypeFunction(f) => Some(observe(
            representation::dtype_name(f),
            "representation",
            representation::dtype_parameters(f),
            Some(crate::constants::get_literal_name()),
            std::iter::empty(),
            |args| resolve_builtin(args, |_| representation::dtype_function(f)),
        )),
        Expr::KeepName(_)
        | Expr::AnonymousFunction { .. }
        | Expr::SubPlan(..)
        | Expr::RenameAlias { .. }
        | Expr::PipeWithDtype { .. }
        | Expr::Display { .. } => None,
    }
}

fn representation_node(f: &FunctionExpr, args: impl ExactSizeIterator<Item = Node>) -> Node {
    function_call(
        f,
        "representation",
        representation::parameters(f),
        None,
        args,
        representation::infer,
    )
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

#[cfg(any(
    feature = "interpolate",
    feature = "interpolate_by",
    feature = "ewma",
    feature = "ewma_by",
    feature = "hist",
    feature = "cutqcut",
    feature = "rle"
))]
fn stat_node(f: &FunctionExpr, args: impl ExactSizeIterator<Item = Node>) -> Option<Node> {
    let (name, params) = stat_transforms::describe(f)?;
    Some(observe(
        name,
        "stat_transforms",
        params,
        None,
        args,
        |args| resolve_builtin(args, |args| stat_transforms::infer(f, args)),
    ))
}

fn numeric_node(f: &FunctionExpr, args: impl ExactSizeIterator<Item = Node>) -> Option<Node> {
    Some(observe(
        numeric::name(f)?,
        "numeric",
        numeric::parameters(f),
        None,
        args,
        |args| resolve_builtin(args, |args| numeric::infer(f, args)),
    ))
}

fn transform_node(f: &FunctionExpr, args: impl ExactSizeIterator<Item = Node>) -> Option<Node> {
    let (name, params) = transforms::describe(f)?;
    Some(observe(name, "transforms", params, None, args, |args| {
        resolve_builtin(args, |args| transforms::infer(f, args))
    }))
}

fn order_node(f: &FunctionExpr, args: impl ExactSizeIterator<Item = Node>) -> Option<Node> {
    let (name, params) = order_stats::describe(f)?;
    #[cfg(feature = "dtype-struct")]
    if matches!(f, FunctionExpr::ValueCounts { .. }) {
        return Some(observe_named::<true>(
            name,
            "order_stats",
            params,
            None,
            args,
            None,
            |args, names| {
                resolve_builtin(args, |args| {
                    order_stats::infer(f, args, names.first().and_then(Option::as_ref))
                })
            },
        ));
    }
    Some(observe(name, "order_stats", params, None, args, |args| {
        resolve_builtin(args, |args| order_stats::infer(f, args, None))
    }))
}

fn horizontal_node<const NAMES: bool>(
    f: &FunctionExpr,
    args: impl ExactSizeIterator<Item = Node>,
) -> Node {
    observe_named::<NAMES>(
        &f.to_string(),
        "horizontal",
        horizontal::parameters(f),
        None,
        args,
        None,
        |args, names| resolve_builtin(args, |args| horizontal::infer(f, args, names)),
    )
}

fn observe(
    name: &str,
    family: &str,
    parameters: Value,
    output: Option<PlSmallStr>,
    args: impl ExactSizeIterator<Item = Node>,
    infer: impl FnOnce(&[Operand]) -> Result<DataType, Diagnostic>,
) -> Node {
    observe_named::<false>(name, family, parameters, output, args, None, |args, _| {
        infer(args)
    })
}

fn observe_named<const NAMES: bool>(
    name: &str,
    family: &str,
    parameters: Value,
    mut output: Option<PlSmallStr>,
    args: impl ExactSizeIterator<Item = Node>,
    literal_proof: Option<DataType>,
    infer: impl FnOnce(&[Operand], &[Option<PlSmallStr>]) -> Result<DataType, Diagnostic>,
) -> Node {
    let mut names = Vec::with_capacity(if NAMES { args.len() } else { 0 });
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
        if NAMES {
            names.push(node.name.clone());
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
            && desc.get("naming_wrapper").is_none()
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
    let family = if matches!(name, "add" | "truediv" | "coalesce")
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
    } else if let Some(dtype) = literal_proof {
        (Some(dtype), None, None)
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
        match infer(&operands, &names) {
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
        let plan = original(plan);
        let (exprs, input, scope) = match plan {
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
        let (schema, input_steps) = input_schema::recover(input)?;
        let schema = schema.as_ref();
        let mut scoped = match plan {
            DslPlan::Select { options, .. }
                if options.run_parallel
                    && options.duplicate_check
                    && options.should_broadcast
                    && !options.maintain_dataframe_height =>
            {
                scoped_payload::expand_projection(exprs, schema)
            },
            _ => None,
        }
        .into_iter()
        .flatten();
        let mut calls = Vec::new();
        for (root_index, root) in exprs.iter().enumerate() {
            let mut expr = root;
            let mut aliases = Vec::new();
            let mut wrappers = Vec::new();
            while let Some(inner) = naming::inner(expr) {
                if let Expr::Alias(_, name) = expr {
                    aliases.push(name);
                }
                wrappers.push(expr);
                expr = inner;
            }
            let packaged = scope == "group_by" && group_output::is_implicit_list(plan, root);
            if scope == "group_by" && !packaged && !group_scalar(expr) {
                continue;
            }
            let expanded = scoped.next().flatten().or_else(|| {
                if scope == "select" && exprs.len() == 1 && wrappers.is_empty() {
                    let nodes = expanded::expand(root, schema);
                    #[cfg(feature = "dtype-struct")]
                    let nodes = nodes.or_else(|| expanded_struct::expand(root, schema));
                    nodes
                } else {
                    None
                }
            });
            let is_expanded = expanded.is_some();
            let single_node = if is_expanded {
                None
            } else {
                let bound = if let DslPlan::Select { options, .. } = plan
                    && exprs.len() == 1
                    && wrappers.iter().all(|e| matches!(e, Expr::Alias(..)))
                {
                    match expr {
                        Expr::BinaryExpr { .. } => binary::select_root(expr, schema),
                        _ if wrappers.is_empty()
                            && input_steps.is_empty()
                            && !options.run_parallel
                            && options.duplicate_check
                            && options.should_broadcast
                            && !options.maintain_dataframe_height =>
                        {
                            representation::observe_row_wildcard(expr, schema)
                        },
                        _ => None,
                    }
                } else {
                    None
                };
                bound.or_else(|| call(expr, Binding::Frame(schema), 0))
            };
            for (expansion_index, node) in expanded
                .into_iter()
                .flatten()
                .chain(single_node)
                .enumerate()
            {
                let output = wrappers.iter().rev().fold(node.name, |name, wrapper| {
                    naming::output_name(wrapper, name)
                });
                let mut record = node.description;
                if is_expanded {
                    record["expansion_index"] = json!(expansion_index);
                }
                if wrappers.iter().any(|e| !matches!(e, Expr::Alias(..))) {
                    record["name_wrappers"] = json!(
                        wrappers
                            .iter()
                            .map(|e| <&str>::from(*e))
                            .collect::<Vec<_>>()
                    );
                }
                if output.is_none() && !wrappers.is_empty() && record["diagnostic_kind"].is_null() {
                    record["oracle"] = Value::Null;
                    record["diagnostic_kind"] = json!("Unsupported");
                    record["diagnostic"] = json!("no independent output name");
                }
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
                let oracle = if packaged {
                    let grouped = oracle.map(group_output::pack);
                    record["comparison"] = json!("group_output");
                    record["group_output_oracle"] = json!(grouped.as_ref().map(describe));
                    grouped
                } else {
                    oracle
                };
                let output = output.filter(|_| node.single);
                calls.push(Call {
                    output,
                    oracle,
                    planned: None,
                    record,
                });
            }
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
        Expr::Len => true,
        Expr::Agg(f) => matches!(aggregate::describe(f).2, Expr::Column(_)),
        Expr::Function { function, input } => match function {
            FunctionExpr::NullCount
            | FunctionExpr::ArgMin
            | FunctionExpr::ArgMax
            | FunctionExpr::Product => matches!(input.as_slice(), [Expr::Column(_)]),
            FunctionExpr::MinBy | FunctionExpr::MaxBy => {
                matches!(input.as_slice(), [Expr::Column(_), Expr::Column(_)])
            },
            #[cfg(feature = "moment")]
            FunctionExpr::Skew(_) | FunctionExpr::Kurtosis(..) => {
                matches!(input.as_slice(), [Expr::Column(_)])
            },
            #[cfg(feature = "approx_unique")]
            FunctionExpr::ApproxNUnique => matches!(input.as_slice(), [Expr::Column(_)]),
            FunctionExpr::Correlation { .. } => true,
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
