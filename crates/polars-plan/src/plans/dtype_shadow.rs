//! Test-only observations of root covariance calls in synchronous local collects.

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
    output: PlSmallStr,
    record: Value,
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
        let mut calls = Vec::new();
        for root in exprs {
            let expr = match root {
                Expr::Alias(expr, _) => expr.as_ref(),
                expr => expr,
            };
            let Expr::Function {
                input,
                function:
                    FunctionExpr::Correlation {
                        method: CorrelationMethod::Covariance(ddof),
                    },
            } = expr
            else {
                continue;
            };
            let [Expr::Column(left), Expr::Column(right)] = input.as_slice() else {
                continue;
            };
            let (Some(a), Some(b)) = (schema.get(left), schema.get(right)) else {
                continue;
            };
            let Ok(output) = expr_output_name(root) else {
                continue;
            };
            let operands = [Operand::Typed(a.clone()), Operand::Typed(b.clone())];
            let (oracle, diagnostic_kind, diagnostic) =
                match resolve(Operation::Covariance, &operands) {
                    Ok(dtype) => (Some(format!("{dtype:?}")), None, None),
                    Err(d) => (None, Some(format!("{:?}", d.kind)), Some(d.to_string())),
                };
            let record = json!({
                "query": query, "engine": engine, "scope": scope, "output": output.as_str(),
                "operation": "cov", "ddof": ddof, "columns": [left.as_str(), right.as_str()],
                "inputs": [format!("{a:?}"), format!("{b:?}")], "oracle": oracle,
                "diagnostic_kind": diagnostic_kind, "diagnostic": diagnostic,
                "planned": null, "actual": null, "phase": "planning",
            });
            calls.push(Call { output, record });
        }
        (!calls.is_empty()).then(|| Self(calls))
    }

    pub fn planned(&mut self, plan: &IRPlan) {
        let schema = plan.root().schema(&plan.lp_arena);
        for Call { output, record } in &mut self.0 {
            record["planned"] = json!(schema.get(output).map(|d| format!("{d:?}")));
            record["phase"] = json!("planned");
        }
    }

    pub fn returned(&mut self, df: &DataFrame) {
        for Call { output, record } in &mut self.0 {
            record["actual"] = json!(df.column(output).ok().map(|c| format!("{:?}", c.dtype())));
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
