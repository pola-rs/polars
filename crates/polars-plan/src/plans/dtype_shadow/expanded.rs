use std::sync::Arc;

use polars_core::prelude::{PlSmallStr, Schema};
use polars_utils::unitvec;

use super::name_binding::{MAX_METADATA, Selection, bound_metadata};
use super::{Binding, Node, call};
use crate::constants::{POLARS_ELEMENT, POLARS_STRUCTFIELDS};
use crate::dsl::{BooleanFunction, EvalVariant, Expr, FunctionExpr, Selector};

/// Bind a direct selector in the sole, unaliased root of a frame-backed select.
pub(super) fn expand(root: &Expr, schema: &Schema) -> Option<Vec<Node>> {
    let (selection, body) = match root {
        Expr::Eval {
            expr,
            evaluation,
            variant: EvalVariant::List,
        } if matches!(expr.as_ref(), Expr::Selector(Selector::Wildcard))
            && matches!(evaluation.as_ref(), Expr::Element) =>
        {
            if schema.contains(POLARS_ELEMENT) || schema.contains(POLARS_STRUCTFIELDS) {
                return None;
            }
            (Selection::Wildcard, Some(evaluation))
        },
        _ => (Selection::simple(direct_selector(root)?, false)?, None),
    };
    let names = selection.bind(schema.iter_names(), |name| schema.contains(name.as_str()))?;

    let mut budget = MAX_METADATA;
    for name in &names {
        let dtype = schema.get(name)?;
        if body.is_some() && !dtype.is_list() {
            return None;
        }
        budget = budget.checked_sub(name.len())?;
        bound_metadata(dtype, 0, &mut budget)?;
    }

    names
        .into_iter()
        .map(|name| {
            if let Some(evaluation) = body {
                let bound = Expr::Eval {
                    expr: Arc::new(Expr::Column(name.clone())),
                    evaluation: evaluation.clone(),
                    variant: EvalVariant::List,
                };
                let node = call(&bound, Binding::Frame(schema), 0)?;
                (node.single && node.dtype().is_some() && node.name.as_ref() == Some(name))
                    .then_some(node)
            } else {
                bind_and_observe(root, name, schema)
            }
        })
        .collect()
}

fn direct_selector(root: &Expr) -> Option<&Selector> {
    use BooleanFunction as B;
    use FunctionExpr as F;
    match root {
        Expr::Agg(_) | Expr::Sort { .. } | Expr::Explode { .. } => {},
        Expr::Function {
            function:
                F::Boolean(B::IsNull | B::IsNotNull | B::HasNulls | B::IsEmpty { .. })
                | F::DropNans
                | F::DropNulls
                | F::Reverse,
            input,
        } if input.len() == 1 => {},
        _ => return None,
    }
    let mut children = unitvec![];
    root.nodes(&mut children);
    match children.as_slice() {
        [Expr::Selector(selector)] => Some(selector),
        _ => None,
    }
}

fn bind_and_observe(root: &Expr, name: &PlSmallStr, schema: &Schema) -> Option<Node> {
    let bound = root.clone().map_expr(|expr| match expr {
        Expr::Selector(_) => Expr::Column(name.clone()),
        other => other,
    });
    let node = call(&bound, Binding::Frame(schema), 0)?;
    (node.name.as_ref() == Some(name)).then_some(node)
}
