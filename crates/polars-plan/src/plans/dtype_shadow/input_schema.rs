use std::borrow::Cow;

use polars_core::prelude::Schema;
use polars_dtype_spec::{Operand, validate_concrete};
use polars_utils::unitvec;

use super::child;
use super::evaluation::Binding;
use crate::dsl::{DataTypeExpr, DslPlan, Expr};
use crate::plans::ProjectionOptions;

const MAX_PLAN_LINKS: usize = 12;
const MAX_PROJECTION_WIDTH: usize = 32;
const MAX_PROJECTION_OUTPUTS: usize = 64;
const MAX_EXPRESSION_NODES: usize = 256;
const MAX_HSTACK_INPUT_WIDTH: usize = 256;

enum Projection<'a> {
    Select(&'a [Expr]),
    HStack(&'a [Expr]),
}

pub(super) fn recover(mut plan: &DslPlan) -> Option<(Cow<'_, Schema>, Vec<&'static str>)> {
    let mut path = Vec::new();
    let mut projections = Vec::new();
    let mut remaining_outputs = MAX_PROJECTION_OUTPUTS;
    for _ in 0..=MAX_PLAN_LINKS {
        let (input, label) = match plan {
            DslPlan::IR { dsl, .. } => {
                plan = dsl;
                continue;
            },
            DslPlan::DataFrameScan { schema, .. } => {
                let mut schema = Cow::Borrowed(schema.as_ref());
                let mut remaining_nodes = MAX_EXPRESSION_NODES;
                for projection in projections.into_iter().rev() {
                    schema = apply(schema, projection, &mut remaining_nodes)?;
                }
                return Some((schema, path));
            },
            DslPlan::Filter { input, .. }
            | DslPlan::Sort { input, .. }
            | DslPlan::Slice { input, .. }
            | DslPlan::Cache { input, .. }
            | DslPlan::Distinct { input, .. } => (input, <&'static str>::from(plan)),
            DslPlan::Select {
                input,
                expr,
                options,
            } => {
                remaining_outputs = projection_budget(expr, options, remaining_outputs)?;
                projections.push(Projection::Select(expr));
                (input, "Select")
            },
            DslPlan::HStack {
                input,
                exprs,
                options,
            } => {
                remaining_outputs = projection_budget(exprs, options, remaining_outputs)?;
                projections.push(Projection::HStack(exprs));
                (input, "HStack")
            },
            _ => return None,
        };
        path.push(label);
        plan = input;
    }
    None
}

fn projection_budget(
    exprs: &[Expr],
    options: &ProjectionOptions,
    remaining: usize,
) -> Option<usize> {
    if exprs.is_empty()
        || exprs.len() > MAX_PROJECTION_WIDTH
        || !options.run_parallel
        || !options.duplicate_check
        || !options.should_broadcast
    {
        return None;
    }
    remaining.checked_sub(exprs.len())
}

fn apply<'a>(
    mut input: Cow<'a, Schema>,
    projection: Projection<'_>,
    remaining_nodes: &mut usize,
) -> Option<Cow<'a, Schema>> {
    let (exprs, extend) = match projection {
        Projection::Select(exprs) => (exprs, false),
        Projection::HStack(exprs) if input.len() <= MAX_HSTACK_INPUT_WIDTH => (exprs, true),
        Projection::HStack(_) => return None,
    };
    let mut projected = Schema::with_capacity(exprs.len());
    for expr in exprs {
        bounded_projection_expr(expr, remaining_nodes)?;
        let node = child(expr, Binding::Frame(input.as_ref()), 0);
        if !node.single {
            return None;
        }
        let (Some(name), Some(Operand::Typed(dtype))) = (node.name, node.operand) else {
            return None;
        };
        validate_concrete(&dtype).ok()?;
        projected.try_insert(name, dtype).ok()?;
    }
    // Nothing written by this stage is visible until all siblings have resolved.
    if extend {
        if matches!(input, Cow::Borrowed(_)) && !input.iter_values().all(super::comparable) {
            return None;
        }
        input.to_mut().merge(projected);
        Some(input)
    } else {
        Some(Cow::Owned(projected))
    }
}

fn bounded_projection_expr(expr: &Expr, remaining: &mut usize) -> Option<()> {
    let mut stack = unitvec!(expr);
    while let Some(expr) = stack.pop() {
        *remaining = remaining.checked_sub(1)?;
        match expr {
            Expr::Column(_)
            | Expr::Literal(_)
            | Expr::Alias(..)
            | Expr::Agg(_)
            | Expr::BinaryExpr { .. }
            | Expr::Ternary { .. }
            | Expr::Cast {
                dtype: DataTypeExpr::Literal(_),
                ..
            } => {},
            Expr::Function { input, .. } if input.len() <= *remaining => {},
            _ => return None,
        }
        expr.nodes(&mut stack);
        if stack.len() > *remaining {
            return None;
        }
    }
    Some(())
}
