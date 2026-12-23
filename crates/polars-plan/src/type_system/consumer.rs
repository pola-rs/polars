//! Opt-in multiplication lowering for synchronous planning.

use std::cell::RefCell;
use std::mem::DropGuard;

use polars_core::prelude::*;

use super::{Personality, Resolution, resolve_mul};
use crate::plans::conversion::type_coercion::binary_with_casts;
use crate::prelude::*;

struct Consumer {
    events: Option<Vec<&'static str>>,
}

thread_local! {
    static ACTIVE: RefCell<Option<Consumer>> = const { RefCell::new(None) };
}

pub fn run<T>(trace: bool, f: impl FnOnce() -> T) -> (T, Vec<&'static str>) {
    let previous = ACTIVE.replace(Some(Consumer {
        events: trace.then(Vec::new),
    }));
    let _restore = DropGuard::new(previous, |previous| ACTIVE.set(previous));
    let result = f();
    (result, ACTIVE.take().unwrap().events.unwrap_or_default())
}

pub(crate) fn enabled() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}

pub(crate) fn record(event: &'static str) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(events) = active.as_mut().and_then(|c| c.events.as_mut()) {
            events.push(event);
        }
    });
}

pub(crate) enum Product<'a> {
    Native(Node, Node),
    Sql(&'a mut Vec<ExprIR>),
}

pub(crate) fn lower_mul(product: Product, ctx: &mut ExprToIRContext) -> PolarsResult<Option<Node>> {
    if !enabled() {
        return Ok(None);
    }
    let (language, left, right) = match &product {
        Product::Native(l, r) => (Personality::Native, *l, *r),
        Product::Sql(inputs) => (Personality::Sql, inputs[0].node(), inputs[1].node()),
    };
    let column = |node| into_column(node, ctx.arena).and_then(|name| ctx.schema.get(name));
    let (Some(l), Some(r)) = (column(left), column(right)) else {
        record("unsupported");
        return Ok(None);
    };
    let dtype = match resolve_mul(language, l, r) {
        Resolution::Unsupported(_) => {
            record("unsupported");
            return Ok(None);
        },
        Resolution::Invalid(err) => {
            record("invalid");
            return Err(err);
        },
        Resolution::Typed(dtype) => dtype,
    };

    let node = match dtype {
        #[cfg(feature = "dtype-decimal")]
        DataType::Decimal(_, scale) => {
            // Keep both original scales: converting to the result scale first can overflow.
            let inputs = match product {
                Product::Native(..) => vec![
                    ExprIR::from_node(left, ctx.arena),
                    ExprIR::from_node(right, ctx.arena),
                ],
                Product::Sql(inputs) => std::mem::take(inputs),
            };
            let function = IRFunctionExpr::DecimalArith {
                op: DecimalArithOp::Mul,
                scale,
                guard_overflow: matches!(language, Personality::Sql),
            };
            AExprBuilder::function(inputs, function, ctx.arena).node()
        },
        _ => {
            let product =
                binary_with_casts((left, l), Operator::Multiply, (right, r), dtype, ctx.arena);
            ctx.arena.add(product)
        },
    };
    record(match language {
        Personality::Native => "native",
        Personality::Sql => "sql",
    });
    Ok(Some(node))
}
