//! Opt-in lowering of concrete numeric operations.

use std::cell::RefCell;
use std::mem::DropGuard;

use polars_core::prelude::*;

use super::{Personality, Resolution, resolve_arithmetic};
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

pub(crate) enum Operands<'a> {
    Native(Node, Node),
    Sql(&'a mut Vec<ExprIR>),
}

pub(crate) fn lower(
    op: Operator,
    operands: Operands,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<Option<Node>> {
    if !enabled() {
        return Ok(None);
    }
    let (language, left, right) = match &operands {
        Operands::Native(l, r) => (Personality::Native, *l, *r),
        Operands::Sql(inputs) => (Personality::Sql, inputs[0].node(), inputs[1].node()),
    };
    let column = |node| into_column(node, ctx.arena).and_then(|name| ctx.schema.get(name));
    let (Some(l), Some(r)) = (column(left), column(right)) else {
        record("unsupported");
        return Ok(None);
    };
    let dtype = match resolve_arithmetic(language, op, l, r) {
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

    record(match language {
        Personality::Native => "native",
        Personality::Sql => "sql",
        Personality::SparkAnsi => unreachable!(),
    });
    let inputs = |arena: &Arena<AExpr>| match operands {
        Operands::Native(..) => vec![
            ExprIR::from_node(left, arena),
            ExprIR::from_node(right, arena),
        ],
        Operands::Sql(inputs) => std::mem::take(inputs),
    };
    if dtype.is_integer() && matches!(op, Operator::Plus | Operator::Minus) {
        return Ok(Some(arithmetic(
            inputs(ctx.arena),
            op,
            dtype,
            ArithmeticPolicy::Wrap,
            l,
            r,
            ctx,
        )));
    }
    let exact = dtype.is_decimal();
    if language == Personality::Sql && matches!(op, Operator::Modulus | Operator::TruncDivide) {
        let mut inputs = inputs(ctx.arena);
        let trunc = if op == Operator::Modulus {
            TruncArithOp::Rem
        } else {
            TruncArithOp::IntDiv
        };
        if !exact {
            if op == Operator::TruncDivide {
                let common =
                    SqlBinaryOp::int_div_input(polars_core::utils::try_get_supertype(l, r)?);
                align_inputs(&mut inputs, l, r, &common, ctx.arena);
            } else {
                align_inputs(&mut inputs, l, r, &dtype, ctx.arena);
            }
        }
        let result = AExprBuilder::function(inputs, IRFunctionExpr::TruncArith(trunc), ctx.arena);
        return Ok(Some(if op == Operator::TruncDivide && !exact {
            result.cast(dtype, ctx.arena).node()
        } else {
            result.node()
        }));
    }
    #[cfg(feature = "dtype-decimal")]
    if let DataType::Decimal(_, scale) = dtype {
        // Keep both original scales: converting to the result scale first can overflow.
        if matches!(op, Operator::Multiply | Operator::TrueDivide) {
            let function = IRFunctionExpr::DecimalArith {
                op: if op == Operator::Multiply {
                    DecimalArithOp::Mul
                } else {
                    DecimalArithOp::Div
                },
                scale,
                guard_errors: language == Personality::Sql,
            };
            return Ok(Some(
                AExprBuilder::function(inputs(ctx.arena), function, ctx.arena).node(),
            ));
        }
        return Ok(Some(ctx.arena.add(AExpr::BinaryExpr { left, op, right })));
    }
    let expr = binary_with_casts((left, l), op, (right, r), dtype, ctx.arena);
    Ok(Some(ctx.arena.add(expr)))
}

pub(crate) fn lower_spark(
    op: Operator,
    inputs: Vec<ExprIR>,
    left: &DataType,
    right: &DataType,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<Node> {
    let dtype = match resolve_arithmetic(Personality::SparkAnsi, op, left, right) {
        Resolution::Typed(dtype) => dtype,
        Resolution::Invalid(err) => return Err(err),
        Resolution::Unsupported(why) => polars_bail!(InvalidOperation:
            "unsupported Spark ANSI arithmetic: {left} {op} {right}: {why}"),
    };
    record("spark");
    Ok(arithmetic(
        inputs,
        op,
        dtype,
        ArithmeticPolicy::Raise,
        left,
        right,
        ctx,
    ))
}

fn arithmetic(
    mut inputs: Vec<ExprIR>,
    op: Operator,
    dtype: DataType,
    policy: ArithmeticPolicy,
    left: &DataType,
    right: &DataType,
    ctx: &mut ExprToIRContext,
) -> Node {
    let exact_div = op == Operator::TruncDivide && (left.is_decimal() || right.is_decimal());
    if !dtype.is_decimal() && !exact_div {
        align_inputs(&mut inputs, left, right, &dtype, ctx.arena);
    }
    let function = IRFunctionExpr::Arithmetic { op, dtype, policy };
    AExprBuilder::function(inputs, function, ctx.arena).node()
}

fn align_inputs(
    inputs: &mut [ExprIR],
    left: &DataType,
    right: &DataType,
    dtype: &DataType,
    arena: &mut Arena<AExpr>,
) {
    for (expr, input) in inputs.iter_mut().zip([left, right]) {
        if input != dtype {
            let cast = AExprBuilder::new_from_node(expr.node()).cast(dtype.clone(), arena);
            expr.set_node(cast.node());
        }
    }
}
