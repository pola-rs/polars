use std::sync::Arc;

use polars_core::prelude::{DataType, InitHashMaps, PlIndexSet, PlSmallStr, Schema};
use polars_utils::format_pl_smallstr;

use super::Node;
use super::evaluation::{self, Binding};
use super::expanded::{MAX_METADATA, MAX_OUTPUTS, bound_metadata};
use crate::constants::{POLARS_ELEMENT, POLARS_STRUCTFIELDS};
use crate::dsl::{EvalVariant, Expr, RenameAliasFn, Selector};

struct Payload<'a> {
    body: &'a Arc<Expr>,
    names: Vec<&'a PlSmallStr>,
}

pub(super) fn expand_projection(roots: &[Expr], schema: &Schema) -> Option<Vec<Option<Vec<Node>>>> {
    if roots.len() > MAX_OUTPUTS
        || !roots.iter().any(|root| selection(root).is_some())
        || schema.contains(POLARS_ELEMENT)
        || schema.contains(POLARS_STRUCTFIELDS)
    {
        return None;
    }

    let mut budget = MAX_METADATA;
    let mut outputs = PlIndexSet::with_capacity(roots.len());
    let mut payloads = Vec::with_capacity(roots.len());
    for root in roots {
        if let Some((prefix, excluded, body)) = selection(root) {
            if schema.len() > MAX_OUTPUTS || !schema.contains(excluded.as_str()) {
                return None;
            }
            budget = budget.checked_sub(excluded.len())?;
            let mut names = Vec::new();
            for (name, dtype) in schema.iter().filter(|(name, _)| *name != excluded) {
                if !matches!(dtype, DataType::List(_)) || outputs.len() == MAX_OUTPUTS {
                    return None;
                }
                budget = budget.checked_sub(name.len())?.checked_sub(prefix.len())?;
                bound_metadata(dtype, 0, &mut budget)?;
                if !outputs.insert(format_pl_smallstr!("{prefix}{name}")) {
                    return None;
                }
                names.push(name);
            }
            payloads.push(Some(Payload { body, names }));
        } else {
            // No other sibling can contribute an unproven output name.
            let (source, output) = match root {
                Expr::Column(name) => (name, name),
                Expr::Alias(expr, output) => match expr.as_ref() {
                    Expr::Column(name) => (name, output),
                    _ => return None,
                },
                _ => return None,
            };
            if !schema.contains(source.as_str()) || outputs.len() == MAX_OUTPUTS {
                return None;
            }
            budget = budget.checked_sub(output.len())?;
            if !outputs.insert(output.clone()) {
                return None;
            }
            payloads.push(None);
        }
    }

    payloads
        .into_iter()
        .map(|payload| match payload {
            None => Some(None),
            Some(payload) => bind_payload(payload, schema).map(Some),
        })
        .collect()
}

fn selection(root: &Expr) -> Option<(&PlSmallStr, &PlSmallStr, &Arc<Expr>)> {
    let Expr::RenameAlias {
        expr,
        function: RenameAliasFn::Prefix(prefix),
    } = root
    else {
        return None;
    };
    let Expr::Eval {
        expr,
        evaluation,
        variant: EvalVariant::ListAgg,
    } = expr.as_ref()
    else {
        return None;
    };
    let Expr::Selector(Selector::Difference(all, excluded)) = expr.as_ref() else {
        return None;
    };
    let Selector::ByName {
        names,
        strict: true,
    } = excluded.as_ref()
    else {
        return None;
    };
    let [excluded] = names.as_ref() else {
        return None;
    };
    matches!(all.as_ref(), Selector::Wildcard).then_some((prefix, excluded, evaluation))
}

fn bind_payload(payload: Payload<'_>, schema: &Schema) -> Option<Vec<Node>> {
    // Only the payload is a selector; the original body retains its lexical scope.
    payload
        .names
        .into_iter()
        .map(|name| {
            let bound = Expr::Eval {
                expr: Arc::new(Expr::Column(name.clone())),
                evaluation: payload.body.clone(),
                variant: EvalVariant::ListAgg,
            };
            let node = evaluation::call(&bound, Binding::Frame(schema), 0)?;
            (node.single && node.dtype().is_some() && node.name.as_ref() == Some(name))
                .then_some(node)
        })
        .collect()
}
