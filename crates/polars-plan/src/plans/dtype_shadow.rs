//! Test-only observations of named root expressions in synchronous local collects.

use std::cell::RefCell;

use polars_core::prelude::*;
use polars_dtype_spec::{Operand, Operation, resolve};
use serde_json::{Value, json};

use crate::prelude::*;

#[derive(Default)]
struct Session {
    collects: usize,
    records: Vec<Value>,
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
    let session = SESSION.with_borrow_mut(Option::take)?;
    Some(json!({"collects": session.collects, "records": session.records}).to_string())
}

fn original(mut plan: &DslPlan) -> &DslPlan {
    while let DslPlan::IR { dsl, .. } = plan {
        plan = dsl;
    }
    plan
}

struct Call {
    output: Option<PlSmallStr>,
    record: Value,
}

// Do not format domain metadata or call extension-provided formatters.
fn dtype_label(dtype: &DataType) -> String {
    if dtype.is_numeric() || matches!(dtype, DataType::List(inner) if inner.is_numeric()) {
        format!("{dtype:?}")
    } else {
        "outside numeric observation".into()
    }
}

fn operand(expr: &Expr, schema: &Schema) -> (Option<Operand>, Value) {
    match expr {
        Expr::Column(name) => {
            let dtype = schema.get(name);
            (
                dtype
                    .filter(|d| d.is_numeric())
                    .cloned()
                    .map(Operand::Typed),
                json!({"column": name.as_str(), "dtype": dtype.map(dtype_label)}),
            )
        },
        Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(value))) => (
            Some(Operand::IntLiteral(*value)),
            json!({"int": value.to_string()}),
        ),
        Expr::Literal(LiteralValue::Scalar(s)) if s.dtype().is_integer() => (
            Some(Operand::Typed(s.dtype().clone())),
            json!({"typed": dtype_label(s.dtype())}),
        ),
        Expr::Literal(_) => (None, json!({"unavailable": "unsupported literal"})),
        _ => (None, json!({"unavailable": "expression"})),
    }
}

fn integer_sum(expr: &Expr) -> Option<Value> {
    let Expr::BinaryExpr {
        left,
        op: Operator::Plus,
        right,
    } = expr
    else {
        return None;
    };
    let Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(a))) = left.as_ref() else {
        return None;
    };
    let Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(b))) = right.as_ref() else {
        return None;
    };
    Some(json!({"add": [{"int": a.to_string()}, {"int": b.to_string()}]}))
}

fn root_call(
    root: &Expr,
    schema: &Schema,
    scope: &str,
    engine: &str,
    query: usize,
) -> Option<Call> {
    let (expr, alias) = match root {
        Expr::Alias(expr, name) => (expr.as_ref(), Some(name)),
        expr => (expr, None),
    };
    let (name, op, args, ddof) = match expr {
        Expr::Function {
            input,
            function:
                FunctionExpr::Correlation {
                    method: CorrelationMethod::Covariance(ddof),
                },
        } => {
            let [a @ Expr::Column(_), b @ Expr::Column(_)] = input.as_slice() else {
                return None;
            };
            ("cov", Some(Operation::Covariance), [a, b], Some(*ddof))
        },
        Expr::Function {
            input,
            function: FunctionExpr::ListExpr(ListFunction::Concat),
        } if scope == "select" => {
            let [a, b] = input.as_slice() else {
                return None;
            };
            ("concat_list", Some(Operation::ConcatList), [a, b], None)
        },
        Expr::BinaryExpr {
            left,
            op: Operator::TrueDivide,
            right,
        } if scope == "select" => (
            "truediv",
            Some(Operation::TrueDivide),
            [left.as_ref(), right.as_ref()],
            None,
        ),
        Expr::BinaryExpr {
            left,
            op: Operator::Plus,
            right,
        } if scope == "select" && matches!(left.as_ref(), Expr::Column(_)) => {
            ("add", None, [left.as_ref(), right.as_ref()], None)
        },
        _ => return None,
    };
    let fold = if op.is_none() {
        Some(integer_sum(args[1])?)
    } else {
        None
    };
    // expr_output_name can invoke a user-supplied RenameAlias callback on an opaque child.
    let output = match (alias, args[0]) {
        (Some(name), _) | (None, Expr::Column(name)) => Some(name.clone()),
        (None, Expr::Literal(lit)) => Some(lit.output_column_name()),
        _ => None,
    };
    let [(a, left), (b, right)] = args.map(|arg| operand(arg, schema));
    let mut record = json!({
        "query": query, "engine": engine, "scope": scope, "output": output.as_deref(),
        "operation": name, "inputs": [left, fold.as_ref().unwrap_or(&right)],
        "oracle": null, "diagnostic_kind": null, "diagnostic": null,
        "planned": null, "actual": null, "phase": "planning",
    });
    if let Some(ddof) = ddof {
        record["ddof"] = json!(ddof);
    }
    let output = match (op, a, b) {
        (Some(op), Some(a), Some(b)) => {
            match resolve(op, &[a, b]) {
                Ok(dtype) => record["oracle"] = json!(dtype_label(&dtype)),
                Err(d) => {
                    record["diagnostic_kind"] = json!(format!("{:?}", d.kind));
                    record["diagnostic"] = json!(d.to_string());
                },
            }
            output
        },
        (None, _, _) => {
            record["diagnostic_kind"] = json!("Unsupported");
            record["diagnostic"] = json!("#31386: unresolved typing of a folded integer subtree");
            output
        },
        _ => {
            record["diagnostic_kind"] = json!("Unsupported");
            record["diagnostic"] = json!("operand outside direct numeric observation");
            // An opaque child may expand; its root doesn't prove a unique output field.
            None
        },
    };
    Some(Call { output, record })
}

// Only root expressions have a named column in the returned frame. An intermediate
// expression with the same name can have a completely different output dtype.
pub struct Collect(Vec<Call>);

impl Collect {
    pub fn capture(plan: &DslPlan, engine: &'static str) -> Option<Self> {
        let query = SESSION.with_borrow_mut(|session| {
            let session = session.as_mut()?;
            session.collects += 1;
            Some(session.collects)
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
        let calls: Vec<_> = exprs
            .iter()
            .filter_map(|root| root_call(root, schema, scope, engine, query))
            .collect();
        (!calls.is_empty()).then(|| Self(calls))
    }

    pub fn planned(&mut self, plan: &IRPlan) {
        let schema = plan.root().schema(&plan.lp_arena);
        for Call { output, record } in &mut self.0 {
            record["planned"] = json!(output.as_ref().and_then(|n| schema.get(n)).map(dtype_label));
            record["phase"] = json!("planned");
        }
    }

    pub fn returned(&mut self, df: &DataFrame) {
        for Call { output, record } in &mut self.0 {
            record["actual"] = json!(
                output
                    .as_ref()
                    .and_then(|n| df.column(n).ok())
                    .map(|c| dtype_label(c.dtype()))
            );
            record["phase"] = json!("returned");
        }
    }
}

impl Drop for Collect {
    fn drop(&mut self) {
        // Planning and execution errors leave the last phase visible to pytest.
        SESSION.with_borrow_mut(|slot| {
            if let Some(session) = slot {
                session.records.extend(self.0.drain(..).map(|c| c.record));
            }
        });
    }
}
