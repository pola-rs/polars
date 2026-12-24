//! Observe top-level products in synchronous projections without changing their plans.

use std::cell::RefCell;
use std::mem::DropGuard;

use polars_core::prelude::*;

use super::{Personality, Resolution, resolve_arithmetic};
use crate::prelude::*;

pub struct Product {
    pub output: PlSmallStr,
    pub left: Option<Field>,
    pub right: Option<Field>,
    pub resolution: Resolution,
}

#[derive(Default)]
pub struct Trace {
    pub products: Vec<Product>,
    pub optimized: Vec<(&'static str, PolarsResult<Schema>)>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub fn observe<T>(f: impl FnOnce() -> T) -> (T, Trace) {
    let previous = TRACE.replace(Some(Trace::default()));
    let _restore = DropGuard::new(previous, |previous| TRACE.set(previous));
    (f(), TRACE.take().unwrap())
}

pub(crate) fn projection(
    exprs: &[Expr],
    lowered: &[ExprIR],
    schema: &Schema,
    arena: &Arena<AExpr>,
) {
    TRACE.with_borrow_mut(|trace| {
        let Some(trace) = trace else { return };
        let column = |node| into_column(node, arena).and_then(|name| schema.get_field(name));
        for (mut expr, ir) in exprs.iter().zip(lowered) {
            // SQL can already have lowered to the same binary IR.
            while let Expr::Alias(inner, _) = expr {
                expr = inner;
            }
            if !matches!(
                expr,
                Expr::BinaryExpr {
                    op: Operator::Multiply,
                    ..
                }
            ) {
                continue;
            }
            let AExpr::BinaryExpr { left, right, .. } = arena.get(ir.node()) else {
                continue;
            };
            let left = column(*left);
            let right = column(*right);
            let resolution = match (&left, &right) {
                (Some(l), Some(r)) => {
                    resolve_arithmetic(Personality::Native, Operator::Multiply, &l.dtype, &r.dtype)
                },
                _ => Resolution::Unsupported("expected two columns"),
            };
            trace.products.push(Product {
                output: ir.output_name().clone(),
                left,
                right,
                resolution,
            });
        }
    });
}

pub(crate) fn optimized(root: Node, flags: OptFlags, plans: &Arena<IR>, arena: &Arena<AExpr>) {
    if !TRACE.with_borrow(Option::is_some) {
        return;
    }
    let IR::Select { input, expr, .. } = plans.get(root) else {
        return;
    };
    let input_schema = plans.get(*input).schema(plans);
    let ctx = ToFieldContext::new(arena, &input_schema);
    // The projection schema and ExprIR cache can predate the last rewrite.
    let fields = Schema::try_from_iter_check_duplicates(expr.iter().map(|e| {
        let dtype = arena.get(e.node()).to_dtype(&ctx)?;
        Ok((e.output_name().clone(), dtype))
    }));
    let engine = if flags.gpu() {
        "gpu"
    } else if flags.streaming() {
        "streaming"
    } else {
        "in-memory"
    };
    TRACE.with_borrow_mut(|trace| trace.as_mut().unwrap().optimized.push((engine, fields)));
}
