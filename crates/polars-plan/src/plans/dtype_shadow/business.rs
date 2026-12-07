use polars_core::prelude::DataType;
use polars_defs::expr::Roll;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported};
use serde_json::{Value, json};

use crate::dsl::BusinessFunction;

pub(super) fn parameters(f: &BusinessFunction) -> Value {
    use BusinessFunction::*;
    match f {
        BusinessDayCount { week_mask } | IsBusinessDay { week_mask } => {
            json!({"week_mask": week_mask})
        },
        AddBusinessDay { week_mask, roll } => {
            let roll = match roll {
                Roll::Raise => "raise",
                Roll::Forward => "forward",
                Roll::Backward => "backward",
            };
            json!({"week_mask": week_mask, "roll": roll})
        },
    }
}

pub(super) fn infer(f: &BusinessFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use BusinessFunction::*;
    let (arity, week_mask) = match f {
        BusinessDayCount { week_mask } | AddBusinessDay { week_mask, .. } => (3, week_mask),
        IsBusinessDay { week_mask } => (2, week_mask),
    };
    if inputs.len() != arity {
        return Err(malformed("wrong number of business-date operands"));
    }
    if !week_mask.contains(&true) {
        return Err(invalid("week mask must contain a business day").at("week_mask"));
    }
    match f {
        BusinessDayCount { .. } => {
            date_like(&inputs[0], 0, false)?;
            date_like(&inputs[1], 1, false)?;
            holidays(&inputs[2], 2)?;
            Ok(DataType::Int32)
        },
        AddBusinessDay { .. } => {
            let start = date_like(&inputs[0], 0, true)?;
            offset(&inputs[1])?;
            holidays(&inputs[2], 2)?;
            Ok(start.clone())
        },
        IsBusinessDay { .. } => {
            date_like(&inputs[0], 0, true)?;
            holidays(&inputs[1], 1)?;
            Ok(DataType::Boolean)
        },
    }
}

fn date_like(arg: &Operand, index: usize, allow_datetime: bool) -> Result<&DataType, Diagnostic> {
    match arg {
        Operand::Typed(dt @ DataType::Date) => Ok(dt),
        Operand::Typed(dt @ DataType::Datetime(_, zone)) if allow_datetime => {
            if !cfg!(feature = "dtype-datetime") || (zone.is_some() && !cfg!(feature = "timezones"))
            {
                return Err(
                    unsupported("business Datetime requires temporal support").operand(index)
                );
            }
            Ok(dt)
        },
        _ => Err(invalid(if allow_datetime {
            "expected Date or Datetime"
        } else {
            "business_day_count expects Date"
        })
        .operand(index)),
    }
}

fn offset(arg: &Operand) -> Result<(), Diagnostic> {
    use DataType::*;
    match arg {
        Operand::Typed(Int32 | Int64 | UInt32 | UInt64) => Ok(()),
        Operand::IntLiteral(n) if i64::try_from(*n).is_ok() || u64::try_from(*n).is_ok() => Ok(()),
        Operand::IntLiteral(_) => {
            Err(unsupported("business offset literal outside Int64 and UInt64").operand(1))
        },
        _ => Err(invalid("expected Int32, Int64, UInt32 or UInt64 offset").operand(1)),
    }
}

fn holidays(arg: &Operand, index: usize) -> Result<(), Diagnostic> {
    match arg {
        Operand::Typed(DataType::List(inner)) if inner.as_ref() == &DataType::Date => Ok(()),
        // Only a Date Series literal is imploded by lowering; Operand does not encode its origin.
        Operand::Typed(DataType::Date) => {
            Err(unsupported("raw Date holidays require Series literal provenance").operand(index))
        },
        _ => Err(invalid("expected List(Date) holidays").operand(index)),
    }
}
