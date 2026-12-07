use polars_core::prelude::{DataType, InitHashMaps, PlIndexSet, PlSmallStr, Schema};
use polars_utils::unitvec;

use super::{Binding, Node, call};
use crate::dsl::{BooleanFunction, Expr, FunctionExpr, Selector};

pub(super) const MAX_OUTPUTS: usize = 32;
pub(super) const MAX_METADATA: usize = 16 * 1024;
const MAX_DTYPE_DEPTH: usize = 8;

/// Bind a direct selector in the sole, unaliased root of a frame-backed select.
pub(super) fn expand(root: &Expr, schema: &Schema) -> Option<Vec<Node>> {
    let selector = direct_selector(root)?;
    let names = match selector {
        Selector::Wildcard if schema.len() <= MAX_OUTPUTS => {
            schema.iter_names().collect::<Vec<_>>()
        },
        Selector::ByName {
            names,
            strict: true,
        } if names.len() <= MAX_OUTPUTS => {
            let mut seen = PlIndexSet::with_capacity(names.len());
            if names.iter().any(|name| !seen.insert(name)) {
                return None;
            }
            names.iter().collect()
        },
        _ => return None,
    };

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

pub(super) fn bound_metadata(dtype: &DataType, depth: usize, budget: &mut usize) -> Option<()> {
    use DataType::*;
    if depth > MAX_DTYPE_DEPTH {
        return None;
    }
    *budget = budget.checked_sub(32)?;
    match dtype {
        Unknown(_) => return None,
        List(inner) => bound_metadata(inner, depth + 1, budget)?,
        #[cfg(feature = "dtype-array")]
        Array(inner, _) => bound_metadata(inner, depth + 1, budget)?,
        #[cfg(feature = "dtype-struct")]
        Struct(fields) => {
            for field in fields {
                *budget = budget.checked_sub(field.name().len())?;
                bound_metadata(field.dtype(), depth + 1, budget)?;
            }
        },
        #[cfg(feature = "dtype-map")]
        Map(key, value) => {
            bound_metadata(key, depth + 1, budget)?;
            bound_metadata(value, depth + 1, budget)?;
        },
        Datetime(_, Some(zone)) => *budget = budget.checked_sub(zone.as_str().len())?,
        Boolean
        | String
        | Binary
        | BinaryOffset
        | Null
        | Date
        | Time
        | Datetime(_, None)
        | Duration(_) => {},
        #[cfg(feature = "dtype-decimal")]
        Decimal(..) => {},
        dt if dt.is_primitive_numeric() => {},
        _ => return None,
    }
    Some(())
}
