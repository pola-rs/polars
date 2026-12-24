//! Opt-in lowering of bound numeric operations.

use std::cell::RefCell;
use std::mem::DropGuard;

use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::*;

use super::computation::{Arithmetic, Computation, Conversion};
use super::literals::{Binding, Operand, bind_operands};
use super::{Personality, Resolution, resolve_computation};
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
            return Ok(convert(node, Conversion::numeric(&decimal, dtype), arena));
        },
    };
    let literal = value.try_strict_cast(dtype)?.into();
    Ok(AExprBuilder::lit(literal, arena).node())
}

fn consume<T>(resolution: Resolution<T>) -> PolarsResult<Option<T>> {
    match resolution {
        Resolution::Typed(value) => Ok(Some(value)),
        Resolution::Unsupported(_) => {
            record("unsupported");
            Ok(None)
        },
        Resolution::Invalid(err) => {
            record("invalid");
            Err(err)
        },
    }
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
    let Some(binding) = consume(bind_operands(language, op, &a, &b))? else {
        return Ok(None);
    };
    let trace = || {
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
    };
    let (l, r) = match binding {
        Binding::Weak(value) => {
            trace();
            record("weak result");
            return Ok(Some(
                AExprBuilder::lit(LiteralValue::Dyn(value), ctx.arena).node(),
            ));
        },
        Binding::Concrete { left, right } => (left, right),
    };
    let Some(computation) = consume(resolve_computation(language, op, &l, &r))? else {
        return Ok(None);
    };
    trace();
    let left = materialize(a, left, &l, ctx.arena)?;
    let right = materialize(b, right, &r, ctx.arena)?;
    let dtype = computation.dtype().clone();
    let inputs = match operands {
        Operands::Native(..) => None,
        Operands::Sql(inputs) => Some(std::mem::take(inputs)),
    };
    let node = lower_bound(computation, [left, right], inputs, ctx.arena);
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

pub(crate) fn lower_spark(
    op: Operator,
    inputs: Vec<ExprIR>,
    left: &DataType,
    right: &DataType,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<Node> {
    let computation = match resolve_computation(Personality::SparkAnsi, op, left, right) {
        Resolution::Typed(computation) => computation,
        Resolution::Invalid(err) => return Err(err),
        Resolution::Unsupported(why) => polars_bail!(InvalidOperation:
            "unsupported Spark ANSI arithmetic: {left} {op} {right}: {why}"),
    };
    record("spark");
    Ok(lower_bound(
        computation,
        [inputs[0].node(), inputs[1].node()],
        Some(inputs),
        ctx.arena,
    ))
}

fn convert(expr: Node, conversion: Conversion, arena: &mut Arena<AExpr>) -> Node {
    let (dtype, options) = match conversion {
        Conversion::Identity => return expr,
        // Proven widenings cannot introduce nulls or raise.
        Conversion::Widen(dtype) => (dtype, CastOptions::NonStrict),
        Conversion::Cast(dtype, options) => (dtype, options),
    };
    arena.add(AExpr::Cast {
        expr,
        dtype,
        options,
    })
}

fn lower_bound(
    computation: Computation,
    nodes: [Node; 2],
    inputs: Option<Vec<ExprIR>>,
    arena: &mut Arena<AExpr>,
) -> Node {
    let ([lhs, rhs], mut operation, computed, output) = computation.into_parts();
    // Preserve binary fusion and column/literal rewrites, but don't send constant pairs
    // through the simplifier's unchecked Rust integer arithmetic.
    if let Arithmetic::WithPolicy(op, ArithmeticPolicy::Wrap) = operation {
        let columns = nodes.iter().all(|&n| into_column(n, arena).is_some());
        let foldable = nodes
            .iter()
            .all(|&n| matches!(arena.get(n), AExpr::Literal(_) | AExpr::Cast { .. }));
        if !foldable && (!columns || op == Operator::Multiply) {
            operation = Arithmetic::Binary(op);
        }
    }
    let left = convert(nodes[0], lhs, arena);
    let right = convert(nodes[1], rhs, arena);
    let function = match operation {
        Arithmetic::Binary(op) => {
            let result = arena.add(AExpr::BinaryExpr { left, op, right });
            return convert(result, output, arena);
        },
        Arithmetic::WithPolicy(op, policy) => IRFunctionExpr::Arithmetic {
            op,
            dtype: computed,
            policy,
        },
        Arithmetic::Trunc(op) => IRFunctionExpr::TruncArith(op),
        #[cfg(feature = "dtype-decimal")]
        Arithmetic::Decimal { op, guard_errors } => {
            let DataType::Decimal(_, scale) = computed else {
                unreachable!()
            };
            IRFunctionExpr::DecimalArith {
                op,
                scale,
                guard_errors,
            }
        },
    };
    let inputs = match inputs {
        Some(mut inputs) => {
            inputs[0].set_node(left);
            inputs[1].set_node(right);
            inputs
        },
        None => vec![
            ExprIR::from_node(left, arena),
            ExprIR::from_node(right, arena),
        ],
    };
    let result = AExprBuilder::function(inputs, function, arena).node();
    convert(result, output, arena)
}
