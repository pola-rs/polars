//! Test-only differential observations of named outputs over frame scans.

use std::cell::RefCell;

use polars_core::prelude::*;
use polars_dtype_spec::{Operand, Operation, resolve};
use serde_json::{Value, json};

use crate::prelude::*;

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
                    (Operand::IntLiteral(*v), json!({"int": v.to_string()}))
                },
                LiteralValue::Scalar(s) if s.dtype().is_integer() => (
                    Operand::Typed(s.dtype().clone()),
                    json!({"typed": describe(s.dtype())}),
                ),
                _ => return Node::gap("unsupported literal"),
            };
            Node {
                name: Some(lit.output_column_name()),
                single: true,
                operand: Some(operand),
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
    let mut output = None;
    let (name, family, op, args): (_, _, _, Vec<&Expr>) = match expr {
        Expr::BinaryExpr { left, op, right } => {
            let (name, family, op) = match op {
                Operator::Plus => ("add", "structural", Operation::Add),
                Operator::Minus => ("sub", "arithmetic", Operation::Subtract),
                Operator::Eq => ("eq", "domain", Operation::Equal),
                Operator::TrueDivide => ("truediv", "literal", Operation::TrueDivide),
                _ => return None,
            };
            (name, family, op, vec![left, right])
        },
        Expr::Function { input, function } => {
            let (name, family, op) = match function {
                FunctionExpr::Correlation {
                    method: CorrelationMethod::Covariance(ddof),
                } => {
                    parameters = json!({"ddof": ddof});
                    ("cov", "covariance", Operation::Covariance)
                },
                FunctionExpr::ListExpr(ListFunction::Concat) if input.len() == 2 => {
                    ("concat_list", "literal", Operation::ConcatList)
                },
                FunctionExpr::ListExpr(ListFunction::Get(null_on_oob)) => {
                    parameters = json!({"null_on_oob": null_on_oob});
                    ("list.get", "structural", Operation::ListGet)
                },
                FunctionExpr::Coalesce if input.len() == 2 => {
                    ("coalesce", "arithmetic", Operation::Coalesce)
                },
                #[cfg(feature = "dtype-map")]
                FunctionExpr::MapExpr(MapFunction::Get) => ("map.get", "domain", Operation::MapGet),
                #[cfg(feature = "dtype-struct")]
                FunctionExpr::StructExpr(StructFunction::FieldByName(field)) => {
                    parameters = json!({"field": field.as_str()});
                    output = Some(field.clone());
                    (
                        "struct.field",
                        "structural",
                        Operation::Field(field.to_string()),
                    )
                },
                _ => return None,
            };
            (name, family, op, input.iter().collect())
        },
        _ => return None,
    };
    let mut inputs = Vec::with_capacity(args.len());
    let mut operands = Vec::with_capacity(args.len());
    let mut folded = false;
    let mut single = true;
    let mut defect = None;
    for (i, arg) in args.into_iter().enumerate() {
        let node = child(arg, schema, depth + 1);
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
    let family = if matches!(op, Operation::Add | Operation::TrueDivide)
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
        match resolve(op, &operands) {
            Ok(dt) => (Some(dt), None, None),
            Err(d) => (None, Some(format!("{:?}", d.kind)), Some(d.to_string())),
        }
    };
    let description = json!({
        "operation": name, "family": family, "parameters": parameters, "inputs": inputs,
        "oracle": dtype.as_ref().map(describe), "diagnostic_kind": kind, "diagnostic": diagnostic,
    });
    Some(Node {
        name: output,
        single,
        operand: dtype.map(Operand::Typed),
        description,
    })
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
            DslPlan::GroupBy {
                aggs,
                input,
                apply: None,
                ..
            } => (aggs, input, "group_by"),
            _ => return None,
        };
        let DslPlan::DataFrameScan { schema, .. } = original(input) else {
            return None;
        };
        let mut calls = Vec::new();
        for (root_index, root) in exprs.iter().enumerate() {
            let mut expr = root;
            let mut aliases = Vec::new();
            while let Expr::Alias(inner, name) = expr {
                aliases.push(name);
                expr = inner;
            }
            if scope == "group_by"
                && !matches!(
                    expr,
                    Expr::Function {
                        function: FunctionExpr::Correlation {
                            method: CorrelationMethod::Covariance(_)
                        },
                        ..
                    }
                )
            {
                continue;
            }
            let Some(node) = call(expr, schema, 0) else {
                continue;
            };
            let output = aliases.first().map(|name| (*name).clone()).or(node.name);
            let mut record = node.description;
            if record["operation"] == "cov" {
                record["ddof"] = record["parameters"]["ddof"].clone();
            }
            record.as_object_mut().unwrap().extend(
                json!({
                    "query": query, "scope": scope, "engine": engine.unwrap_or("schema"),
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
