//! Opt-in lowering of bound numeric operations.

use std::cell::RefCell;
use std::mem::DropGuard;

use polars_core::prelude::*;

use super::literals::{Binding, Operand, bind_arithmetic};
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

fn operand(language: Personality, node: Node, ctx: &ExprToIRContext) -> Option<Operand> {
    let typed = |dt: &DataType| Operand::Typed(dt.clone());
    match ctx.arena.get(node) {
        AExpr::Column(name) => ctx.schema.get(name).map(typed),
        AExpr::Literal(lv) => Operand::literal(language, lv),
        AExpr::Cast { dtype, .. } => Some(typed(dtype)),
        AExpr::Function {
            function: IRFunctionExpr::Arithmetic { dtype, .. },
            ..
        } => Some(typed(dtype)),
        _ => ctx.arithmetic_types.get(&node).map(typed),
    }
}

pub(crate) fn lower_wrapper(node: Node, ctx: &mut ExprToIRContext) -> PolarsResult<Node> {
    let (child, magnitude) = match ctx.arena.get(node) {
        AExpr::Sort { expr, options } if options.limit.is_none() => (*expr, false),
        #[cfg(feature = "abs")]
        AExpr::Function {
            function: IRFunctionExpr::Abs,
            input,
            ..
        } => (input[0].node(), true),
        _ => return Ok(node),
    };
    // The same weak value must reach publication, explicit casts and arithmetic parents.
    let value = match operand(Personality::Native, child, ctx) {
        Some(Operand::Typed(dt)) => {
            ctx.arithmetic_types.insert(node, dt);
            return Ok(node);
        },
        Some(Operand::Int(_) | Operand::Float(_)) if !magnitude => return Ok(child),
        Some(Operand::Int(i)) => DynLiteralValue::Int(i.checked_abs().ok_or_else(
            || polars_err!(InvalidOperation: "weak integer magnitude exceeds Int128"),
        )?),
        Some(Operand::Float(f)) => DynLiteralValue::Float(f.abs()),
        _ => return Ok(node),
    };
    Ok(AExprBuilder::lit(LiteralValue::Dyn(value), ctx.arena).node())
}

fn materialize(
    operand: Operand,
    node: Node,
    dtype: &DataType,
    arena: &mut Arena<AExpr>,
) -> PolarsResult<Node> {
    let value = match operand {
        Operand::Typed(_) => return Ok(node),
        Operand::Int(i) => AnyValue::Int128(i),
        Operand::Float(f) => AnyValue::Float64(f),
        #[cfg(feature = "dtype-decimal")]
        Operand::SqlDecimal(decimal) => {
            if &decimal == dtype {
                return Ok(node);
            }
            return Ok(AExprBuilder::new_from_node(node)
                .cast(dtype.clone(), arena)
                .node());
        },
    };
    let literal = value.try_strict_cast(dtype)?.into();
    Ok(AExprBuilder::lit(literal, arena).node())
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
    let (Some(a), Some(b)) = (operand(language, left, ctx), operand(language, right, ctx)) else {
        record("unsupported");
        return Ok(None);
    };
    let binding = match bind_arithmetic(language, op, &a, &b) {
        Resolution::Unsupported(_) => {
            record("unsupported");
            return Ok(None);
        },
        Resolution::Invalid(err) => {
            record("invalid");
            return Err(err);
        },
        Resolution::Typed(binding) => binding,
    };

    for input in [&a, &b] {
        match input {
            Operand::Typed(_) => {},
            Operand::Int(_) => record("weak int"),
            Operand::Float(_) => record("weak float"),
            #[cfg(feature = "dtype-decimal")]
            Operand::SqlDecimal(_) => record("sql decimal"),
        }
    }
    record(match language {
        Personality::Native => "native",
        Personality::Sql => "sql",
        Personality::SparkAnsi => unreachable!(),
    });
    let (l, r, dtype) = match binding {
        Binding::Weak(value) => {
            record("weak result");
            return Ok(Some(
                AExprBuilder::lit(LiteralValue::Dyn(value), ctx.arena).node(),
            ));
        },
        Binding::Concrete {
            left,
            right,
            output,
        } => (left, right, output),
    };
    let left = materialize(a, left, &l, ctx.arena)?;
    let right = materialize(b, right, &r, ctx.arena)?;
    let node = lower_bound(op, operands, (left, &l), (right, &r), dtype.clone(), ctx)?;
    if !matches!(
        ctx.arena.get(node),
        AExpr::Function {
            function: IRFunctionExpr::Arithmetic { .. },
            ..
        } | AExpr::Cast { .. }
    ) {
        ctx.arithmetic_types.insert(node, dtype);
    }
    Ok(Some(node))
}

fn lower_bound(
    op: Operator,
    operands: Operands,
    (left, l): (Node, &DataType),
    (right, r): (Node, &DataType),
    dtype: DataType,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<Node> {
    let sql = matches!(operands, Operands::Sql(_));
    let inputs = |arena: &Arena<AExpr>| match operands {
        Operands::Native(..) => vec![
            ExprIR::from_node(left, arena),
            ExprIR::from_node(right, arena),
        ],
        Operands::Sql(inputs) => {
            inputs[0].set_node(left);
            inputs[1].set_node(right);
            std::mem::take(inputs)
        },
    };
    // Keep binary patterns for fusion and column/literal rewrites. Constant pairs must
    // not reach the simplifier's unchecked Rust integer arithmetic.
    let column_pair = [left, right]
        .iter()
        .all(|&n| into_column(n, ctx.arena).is_some());
    let foldable_pair = [left, right]
        .iter()
        .all(|&n| matches!(ctx.arena.get(n), AExpr::Literal(_) | AExpr::Cast { .. }));
    if dtype.is_integer()
        && match op {
            Operator::Plus | Operator::Minus => column_pair || foldable_pair,
            Operator::Multiply => foldable_pair,
            _ => false,
        }
    {
        return Ok(arithmetic(
            inputs(ctx.arena),
            op,
            dtype,
            ArithmeticPolicy::Wrap,
            l,
            r,
            ctx,
        ));
    }
    let exact = dtype.is_decimal();
    if sql && matches!(op, Operator::Modulus | Operator::TruncDivide) {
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
        return Ok(if op == Operator::TruncDivide && !exact {
            result.cast(dtype, ctx.arena).node()
        } else {
            result.node()
        });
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
                guard_errors: sql,
            };
            return Ok(AExprBuilder::function(inputs(ctx.arena), function, ctx.arena).node());
        }
        return Ok(ctx.arena.add(AExpr::BinaryExpr { left, op, right }));
    }
    let expr = binary_with_casts((left, l), op, (right, r), dtype, ctx.arena);
    Ok(ctx.arena.add(expr))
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
