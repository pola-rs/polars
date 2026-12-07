use std::io::Write;
use std::sync::LazyLock;

use serde_json::{Value, json};

use super::*;

// Keep these snapshots local to a conversion: arena indices can recur in other queries.
pub(super) struct SelectTrace(Vec<(Node, Value)>);

fn operand(node: Node, arena: &Arena<AExpr>, schema: &Schema, expand: bool) -> Value {
    match arena.get(node) {
        AExpr::Column(name) => json!({
            "column": name.as_str(),
            "dtype": schema.get(name).map(|dtype| format!("{dtype:?}")),
        }),
        AExpr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(i))) => json!({"int": i.to_string()}),
        AExpr::Literal(LiteralValue::Scalar(s)) => json!({"typed": format!("{:?}", s.dtype())}),
        AExpr::Cast { dtype, .. } => json!({"cast": format!("{dtype:?}")}),
        AExpr::BinaryExpr {
            left,
            op: Operator::Plus,
            right,
        } if expand => {
            json!({"add": [operand(*left, arena, schema, false), operand(*right, arena, schema, false)]})
        },
        _ => json!({"unavailable_node": node.0}),
    }
}

fn call(node: Node, arena: &Arena<AExpr>, schema: &Schema) -> Option<(&'static str, Vec<Value>)> {
    let arg = |n| operand(n, arena, schema, true);
    match arena.get(node) {
        AExpr::Function {
            function: IRFunctionExpr::ListExpr(IRListFunction::Concat),
            input,
            ..
        } => Some(("concat_list", input.iter().map(|e| arg(e.node())).collect())),
        AExpr::BinaryExpr {
            left,
            op: Operator::Plus,
            right,
        } => Some(("add", vec![arg(*left), arg(*right)])),
        _ => None,
    }
}

pub(super) fn capture(plan: &IR, arena: &Arena<AExpr>, schema: &Schema) -> Option<SelectTrace> {
    static ENABLED: LazyLock<bool> =
        LazyLock::new(|| std::env::var("POLARS_DTYPE_TRACE").as_deref() == Ok("1"));
    let IR::Select { expr, .. } = plan else {
        return None;
    };
    if !*ENABLED {
        return None;
    }
    Some(SelectTrace(expr.iter().filter_map(|e| {
        let node = e.node();
        let (op, before) = call(node, arena, schema)?;
        Some((node, json!({"scope": "select", "output": e.output_name().as_str(), "op": op, "before": before})))
    }).collect()))
}

impl SelectTrace {
    pub(super) fn finish(self, arena: &Arena<AExpr>, schema: &Schema) {
        for (node, mut record) in self.0 {
            record["after"] = match call(node, arena, schema) {
                Some((op, inputs)) if record["op"] == op => Value::Array(inputs),
                _ => Value::Null,
            };
            let _ = writeln!(std::io::stderr().lock(), "POLARS_DTYPE_TRACE {record}");
        }
    }
}
