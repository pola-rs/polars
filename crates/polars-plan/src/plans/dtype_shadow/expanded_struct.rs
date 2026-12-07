use polars_core::prelude::{DataType, InitHashMaps, PlIndexSet, Schema};
use polars_dtype_spec::{Operand, validate_concrete};
use serde_json::json;

use super::expanded::{MAX_METADATA, MAX_OUTPUTS, bound_metadata};
use super::{Node, describe, domain_lookup};
use crate::dsl::{Expr, FunctionExpr, Selector, StructFunction};

pub(super) fn expand(root: &Expr, schema: &Schema) -> Option<Vec<Node>> {
    let Expr::Function {
        input,
        function: FunctionExpr::StructExpr(StructFunction::SelectFields(selector)),
    } = root
    else {
        return None;
    };
    let [Expr::Column(column)] = input.as_slice() else {
        return None;
    };
    let schema_order = matches!(selector, Selector::Union(..));
    let selector = simple_selector(selector)?;
    let dtype @ DataType::Struct(fields) = schema.get(column)? else {
        return None;
    };
    let mut budget = MAX_METADATA.checked_sub(column.len())?;
    bound_metadata(dtype, 0, &mut budget)?;
    let (kind, names) = match selector {
        Selector::Wildcard if (1..=MAX_OUTPUTS).contains(&fields.len()) => (
            "wildcard",
            fields.iter().map(|f| f.name()).collect::<Vec<_>>(),
        ),
        Selector::ByName {
            names,
            strict: true,
        } if (1..=MAX_OUTPUTS).contains(&names.len()) => {
            let mut seen = PlIndexSet::with_capacity(names.len());
            if names.iter().any(|name| !seen.insert(name)) {
                return None;
            }
            let selected = if schema_order {
                let selected: Vec<_> = fields
                    .iter()
                    .map(|f| f.name())
                    .filter(|name| seen.contains(name))
                    .collect();
                if selected.len() != names.len() {
                    return None;
                }
                selected
            } else {
                names.iter().collect()
            };
            ("by_name", selected)
        },
        _ => return None,
    };

    // Each record repeats the receiver, and selected outputs together fit within one receiver.
    let receiver_cost = MAX_METADATA - budget;
    MAX_METADATA.checked_sub(receiver_cost.checked_mul(names.len() + 1)?)?;
    validate_concrete(dtype).ok()?;

    let receiver = [Operand::Typed(dtype.clone())];
    let inputs = json!([{"column": column.as_str(), "dtype": describe(dtype)}]);
    names
        .into_iter()
        .map(|name| {
            let dtype = domain_lookup::struct_field(name.as_str(), &receiver).ok()?;
            let description = json!({
                "operation": "struct.select_fields",
                "family": "struct",
                "parameters": {"selector": kind, "field": name.as_str()},
                "inputs": &inputs,
                "oracle": describe(&dtype),
                "diagnostic_kind": null,
                "diagnostic": null,
            });
            Some(Node {
                name: Some(name.clone()),
                single: true,
                operand: Some(Operand::Typed(dtype)),
                description,
            })
        })
        .collect()
}

fn simple_selector(selector: &Selector) -> Option<&Selector> {
    use Selector::*;

    match selector {
        Wildcard | ByName { strict: true, .. } => Some(selector),
        // `field_by_names_impl` builds unions even for one simple selector.
        Union(left, right) => match (left.as_ref(), right.as_ref()) {
            (Empty, by_name @ ByName { strict: true, .. }) => Some(by_name),
            (
                Union(empty, wildcard),
                ByName {
                    names,
                    strict: true,
                },
            ) if names.is_empty()
                && matches!(empty.as_ref(), Empty)
                && matches!(wildcard.as_ref(), Wildcard) =>
            {
                Some(wildcard.as_ref())
            },
            _ => None,
        },
        _ => None,
    }
}
