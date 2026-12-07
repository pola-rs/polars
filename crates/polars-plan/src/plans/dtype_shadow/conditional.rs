use polars_core::prelude::{DataType, FillNullStrategy, IdxSize};
use polars_dtype_spec::{
    Diagnostic, Operand, Operation, invalid, malformed, resolve, unsupported, validate_concrete,
};
use serde_json::{Value, json};

use crate::dsl::FunctionExpr;

pub(super) fn parameters(f: &FunctionExpr) -> Value {
    use FillNullStrategy::*;
    match f {
        FunctionExpr::FillNull | FunctionExpr::Coalesce => json!({}),
        FunctionExpr::FillNullWithStrategy(strategy) => {
            let (name, limit): (_, Option<IdxSize>) = match strategy {
                Backward(limit) => ("backward", *limit),
                Forward(limit) => ("forward", *limit),
                Mean => ("mean", None),
                Min => ("min", None),
                Max => ("max", None),
                Zero => ("zero", None),
                One => ("one", None),
            };
            json!({"strategy": name, "limit": limit})
        },
        _ => unreachable!("not a null-fill function"),
    }
}

pub(super) fn infer_ternary(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    let [predicate, arms @ ..] = inputs else {
        return Err(malformed("missing ternary predicate"));
    };
    if arms.len() != 2 {
        return Err(malformed("ternary requires two branches"));
    }
    match predicate {
        Operand::Typed(dt) => {
            validate_concrete(dt).map_err(|e| e.operand(0))?;
            if dt == &DataType::Null {
                return Err(unsupported("Null predicate policy").operand(0));
            }
            if dt != &DataType::Boolean {
                return Err(invalid("ternary requires a Boolean predicate").operand(0));
            }
        },
        Operand::IntLiteral(_) => {
            return Err(invalid("ternary requires a Boolean predicate").operand(0));
        },
    }
    align(arms, 1)
}

pub(super) fn infer(f: &FunctionExpr, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use DataType::*;
    match (f, inputs) {
        (FunctionExpr::FillNull, [receiver, _]) => {
            let dtype = align(inputs, 0)?;
            let receiver = concrete(receiver, 0)?;
            if receiver.is_null() || receiver == &dtype {
                Ok(dtype)
            } else {
                Err(unsupported("fill would change a non-Null receiver dtype"))
            }
        },
        (FunctionExpr::FillNullWithStrategy(strategy), [receiver]) => {
            fill_strategy(concrete(receiver, 0)?, *strategy)
        },
        (FunctionExpr::Coalesce, [Operand::Typed(Decimal(..)), Operand::Typed(Decimal(..))]) => {
            resolve(Operation::Coalesce, inputs)
        },
        (FunctionExpr::Coalesce, [_, ..]) => align(inputs, 0),
        (
            FunctionExpr::Coalesce | FunctionExpr::FillNull | FunctionExpr::FillNullWithStrategy(_),
            _,
        ) => Err(malformed("wrong number of null-fill operands")),
        _ => Err(malformed("expected a null-fill function")),
    }
}

fn concrete(arg: &Operand, index: usize) -> Result<&DataType, Diagnostic> {
    let Operand::Typed(dtype) = arg else {
        return Err(unsupported("conditional literal alignment policy").operand(index));
    };
    validate_concrete(dtype).map_err(|e| e.operand(index))?;
    Ok(dtype)
}

fn align(inputs: &[Operand], start: usize) -> Result<DataType, Diagnostic> {
    let mut result = &DataType::Null;
    let mut first_literal = None;
    for (i, operand) in inputs.iter().enumerate() {
        if matches!(operand, Operand::IntLiteral(_)) {
            first_literal.get_or_insert(i);
            continue;
        }
        let index = i + start;
        let next = concrete(operand, index)?;
        result = join(result, next).ok_or_else(|| {
            unsupported("conditional dtype pair outside the alignment contract").operand(index)
        })?;
    }
    if let Some(first) = first_literal {
        let bounds = super::integer_literals::int_bounds(result)
            .filter(|_| super::representation::dtype_enabled(result));
        for (i, operand) in inputs.iter().enumerate().skip(first) {
            if let Operand::IntLiteral(v) = operand
                && !bounds.is_some_and(|(lo, hi)| lo <= *v && (*v < 0 || *v as u128 <= hi))
            {
                return Err(unsupported(
                    "conditional literal does not fit the typed integer domain",
                )
                .operand(start + i));
            }
        }
    }
    Ok(result.clone())
}

fn join<'a>(a: &'a DataType, b: &'a DataType) -> Option<&'a DataType> {
    use DataType::*;
    if a == b || b.is_null() {
        return Some(a);
    }
    if a.is_null() {
        return Some(b);
    }

    let integer = |d: &DataType| {
        Some(match d {
            Int8 => (true, 8),
            Int16 => (true, 16),
            Int32 => (true, 32),
            Int64 => (true, 64),
            UInt8 => (false, 8),
            UInt16 => (false, 16),
            UInt32 => (false, 32),
            UInt64 => (false, 64),
            _ => return None,
        })
    };
    match (a, b) {
        (Float32, Float64) => Some(b),
        (Float64, Float32) => Some(a),
        _ => {
            let ((a_signed, a_bits), (b_signed, b_bits)) = (integer(a)?, integer(b)?);
            (a_signed == b_signed).then_some(if a_bits >= b_bits { a } else { b })
        },
    }
}

fn fill_strategy(dtype: &DataType, strategy: FillNullStrategy) -> Result<DataType, Diagnostic> {
    use DataType::*;
    use FillNullStrategy::*;
    let numeric = dtype.is_primitive_numeric();
    let binary_or_string = matches!(dtype, Binary | String);
    let supported = match strategy {
        Forward(_) | Backward(_) => true,
        Min | Max => {
            numeric
                || binary_or_string
                || matches!(dtype, Boolean | Null | Decimal(..))
                || dtype.is_temporal()
                || dtype.is_categorical()
                || dtype.is_enum()
        },
        Mean => numeric || dtype.is_null(),
        Zero => numeric || binary_or_string || matches!(dtype, Boolean | Decimal(..)),
        One => {
            numeric
                || dtype == &Boolean
                || matches!(dtype, Decimal(precision, scale) if precision > scale)
        },
    };
    if supported {
        Ok(dtype.clone())
    } else {
        Err(unsupported("fill strategy outside the covered dtype families").operand(0))
    }
}
