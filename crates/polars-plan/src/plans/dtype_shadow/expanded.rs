use polars_core::prelude::{PlSmallStr, Schema};
use polars_utils::unitvec;

use super::name_binding::{MAX_METADATA, Selection, bound_metadata};
use super::{Binding, Node, call};
use crate::dsl::{BooleanFunction, Expr, FunctionExpr, Selector};

/// Bind a direct selector in the sole, unaliased root of a frame-backed select.
pub(super) fn expand(root: &Expr, schema: &Schema) -> Option<Vec<Node>> {
    let names = Selection::simple(direct_selector(root)?, false)?
        .bind(schema.iter_names(), |name| schema.contains(name.as_str()))?;

    let mut budget = MAX_METADATA;
    for name in &names {
        budget = budget.checked_sub(name.len())?;
        bound_metadata(schema.get(name)?, 0, &mut budget)?;
    }

    names
        .into_iter()
        .map(|name| bind_and_observe(root, name, schema))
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
