use polars_core::prelude::DataType;
use polars_dtype_spec::Operand;
use serde_json::json;

use super::{Binding, Node, boolean, child, describe};
use crate::dsl::{BooleanFunction, Expr};
use crate::plans::{DynLiteralValue, LiteralValue};

pub(super) fn call(
    f: &BooleanFunction,
    input: &[Expr],
    scope: Binding<'_>,
    depth: usize,
) -> Option<Node> {
    let [arg] = input else {
        return None;
    };
    if !matches!(
        super::float_literals::unaliased(arg),
        Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Float(_)))
    ) {
        return None;
    }
    let dtype = dynamic_float_return(f)?;
    let original = child(arg, scope, depth + 1);
    original.description.get("float")?;
    let description = json!({
        "operation": f.to_string(),
        "family": "boolean",
        "parameters": boolean::parameters(f),
        "inputs": [original.description],
        "oracle": describe(&dtype),
        "diagnostic_kind": null,
        "diagnostic": null,
    });
    Some(Node {
        name: original.name,
        single: original.single,
        operand: Some(Operand::Typed(dtype)),
        description,
    })
}

fn dynamic_float_return(f: &BooleanFunction) -> Option<DataType> {
    // Admission and the Boolean output are independent of float width, not necessarily the value.
    match f {
        BooleanFunction::IsNull
        | BooleanFunction::IsNotNull
        | BooleanFunction::HasNulls
        | BooleanFunction::IsEmpty { .. }
        | BooleanFunction::IsFinite
        | BooleanFunction::IsInfinite
        | BooleanFunction::IsNan
        | BooleanFunction::IsNotNan => Some(DataType::Boolean),
        _ => None,
    }
}
