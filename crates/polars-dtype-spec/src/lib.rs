mod diagnostic;
mod signatures;
mod structural;
mod validity;

pub use diagnostic::{Diagnostic, DiagnosticKind, internal, invalid, malformed, unsupported};
use polars_compute::decimal::DEC128_MAX_PREC;
use polars_core::prelude::DataType;
pub use validity::validate_concrete;

#[derive(Debug)]
pub enum Operand {
    Typed(DataType),
    IntLiteral(i128),
}

impl Operand {
    fn dtype(&self, index: usize) -> Result<&DataType, Diagnostic> {
        match self {
            Self::Typed(dt) => Ok(dt),
            Self::IntLiteral(_) => {
                Err(unsupported("no literal rule for this operation").operand(index))
            },
        }
    }
}

#[derive(Debug)]
pub enum Operation {
    ConcatArray,
    Add,
    Subtract,
    Equal,
    Coalesce,
    MapGet,
    ListGet,
    ArrayDot,
    ListToArray { width: usize },
    Covariance,
    TrueDivide,
    ConcatList,
    ListContains,
    Field(String),
    Cast { target: DataType, strict: bool },
}

impl Operation {
    pub fn check_arity(&self, n: usize) -> Result<(), Diagnostic> {
        let valid = match self {
            Self::ConcatArray | Self::ConcatList | Self::Coalesce => n > 0,
            Self::ListToArray { .. } | Self::Field(_) | Self::Cast { .. } => n == 1,
            Self::Add | Self::Subtract | Self::Equal | Self::MapGet | Self::ListGet => n == 2,
            Self::ArrayDot | Self::Covariance | Self::TrueDivide | Self::ListContains => n == 2,
        };
        if valid {
            Ok(())
        } else {
            Err(malformed("wrong number of operands"))
        }
    }
}

type Resolution = Result<DataType, Diagnostic>;

/// Check the metadata boundary around a rule on the caller's own operation representation.
pub fn resolve_builtin(
    inputs: &[Operand],
    rule: impl FnOnce(&[Operand]) -> Resolution,
) -> Resolution {
    for (index, input) in inputs.iter().enumerate() {
        if let Operand::Typed(dt) = input {
            validate_concrete(dt).map_err(|e| e.operand(index))?;
        }
    }
    let result = rule(inputs)?;
    validate_concrete(&result).map_err(|mut e| {
        e.kind = DiagnosticKind::Internal;
        e.at("output")
    })?;
    Ok(result)
}

/// Resolve one original operation without consulting the planner or executing its operands.
pub fn resolve(op: Operation, inputs: &[Operand]) -> Resolution {
    op.check_arity(inputs.len())?;
    for (index, arg) in inputs.iter().enumerate() {
        if let Operand::Typed(dt) = arg {
            validity::validate_for(&op, dt).map_err(|e| e.operand(index))?;
        }
    }
    if let Operation::Cast { target, .. } = &op {
        validity::validate(target).map_err(|e| e.at("target"))?;
    }
    validity::checked_output(&op, infer(&op, inputs)?)
}

fn infer(op: &Operation, inputs: &[Operand]) -> Resolution {
    use DataType::*;
    match (op, inputs) {
        (Operation::ConcatArray, [first, rest @ ..]) => signatures::concat_array(first, rest),
        (Operation::Add, [a, b]) => signatures::add(a.dtype(0)?, b.dtype(1)?),
        (Operation::Subtract, [a, b]) => signatures::subtract(a.dtype(0)?, b.dtype(1)?),
        (Operation::Equal, [a, b]) => signatures::domain_eq(a.dtype(0)?, b.dtype(1)?),
        (Operation::Coalesce, [a, b]) => signatures::decimal_coalesce(a.dtype(0)?, b.dtype(1)?),
        (Operation::Coalesce, _) => Err(unsupported("only binary coalesce covered")),
        #[cfg(feature = "dtype-map")]
        (Operation::MapGet, [items, key]) => signatures::map_get(items.dtype(0)?, key.dtype(1)?),
        #[cfg(not(feature = "dtype-map"))]
        (Operation::MapGet, _) => Err(unsupported("map.get needs dtype-map")),
        (Operation::ListGet, [items, index]) => {
            signatures::list_get(items.dtype(0)?, index.dtype(1)?)
        },
        (Operation::ArrayDot, [a, b]) => {
            let (Array(a, n), Array(b, m)) = (a.dtype(0)?, b.dtype(1)?) else {
                return Err(invalid("arr.dot requires two arrays"));
            };
            if n != m {
                return Err(invalid("arr.dot requires equal widths"));
            }
            match (a.as_ref(), b.as_ref()) {
                (Int8 | Int16, Int8 | Int16) | (UInt8 | UInt16, UInt8 | UInt16) => Ok(Int64),
                (a @ (Int32 | Int64 | UInt32 | UInt64), b) if a == b => Ok(a.clone()),
                (Float32 | Float64, Float32 | Float64) => float_result(a, b),
                _ => Err(unsupported("dot element combination outside the prototype")),
            }
        },
        (Operation::ListToArray { width }, [arg]) => match arg.dtype(0)? {
            List(inner) => Ok(Array(inner.clone(), *width)),
            _ => Err(invalid("list.to_array requires a list").operand(0)),
        },
        (Operation::Covariance, [a, b]) => float_result(a.dtype(0)?, b.dtype(1)?),
        (Operation::TrueDivide, [a, b]) => true_divide(a, b),
        (Operation::ConcatList, [a, b]) => integer_list(a, b),
        (Operation::ConcatList, [_, ..]) => Err(unsupported("only binary concat_list covered")),
        (Operation::ListContains, [items, needle]) => {
            list_contains(items.dtype(0)?, needle.dtype(1)?)
        },
        (Operation::Field(name), [arg]) => structural::field(arg.dtype(0)?, name),
        (Operation::Cast { target, strict }, [arg]) => {
            structural::check_cast(arg.dtype(0)?, target, *strict).map_err(|e| e.at("target"))?;
            Ok(target.clone())
        },
        _ => Err(diagnostic::internal(
            "no rule for validated operation and arity",
        )),
    }
}

fn list_contains(items: &DataType, needle: &DataType) -> Resolution {
    let DataType::List(element) = items else {
        return Err(invalid("list.contains requires a list").operand(0));
    };
    if !element.is_numeric() || !needle.is_numeric() {
        return Err(unsupported("only numeric membership covered"));
    }
    if element.is_float() != needle.is_float() {
        return Err(invalid("float membership requires two float dtypes"));
    }
    Ok(DataType::Boolean)
}

fn true_divide(a: &Operand, b: &Operand) -> Resolution {
    use DataType::*;
    use Operand::{IntLiteral, Typed};
    match (a, b) {
        (Typed(f @ (Float32 | Float64)), IntLiteral(_))
        | (IntLiteral(_), Typed(f @ (Float32 | Float64))) => Ok(f.clone()),
        (Typed(Decimal(_, s)), Typed(Decimal(_, t))) => Ok(Decimal(DEC128_MAX_PREC, *s.max(t))),
        (Typed(Decimal(_, s)), Typed(dt)) | (Typed(dt), Typed(Decimal(_, s)))
            if dt.is_integer() =>
        {
            Ok(Decimal(DEC128_MAX_PREC, *s))
        },
        (Typed(Decimal(..)), Typed(Float32 | Float64))
        | (Typed(Float32 | Float64), Typed(Decimal(..))) => Ok(Float64),
        (Typed(Float32), Typed(Int32 | UInt32 | Int64 | UInt64))
        | (Typed(Int32 | UInt32 | Int64 | UInt64), Typed(Float32)) => Ok(Float64),
        _ => Err(unsupported(
            "division operand combination outside the prototype",
        )),
    }
}

fn integer_bounds(dtype: &DataType) -> Option<(i128, i128)> {
    if !dtype.is_integer() {
        return None;
    }
    Some((
        dtype.min().ok()?.value().extract()?,
        dtype.max().ok()?.value().extract()?,
    ))
}

fn integer_list(a: &Operand, b: &Operand) -> Resolution {
    use DataType::*;
    if matches!((a, b), (Operand::IntLiteral(_), Operand::IntLiteral(_))) {
        return Err(unsupported("literal-only concat_list"));
    }
    let bounds = |arg: &Operand| match arg {
        Operand::IntLiteral(v) => Some((*v, *v)),
        Operand::Typed(dt) => integer_bounds(dt),
    };
    let (Some((al, ah)), Some((bl, bh))) = (bounds(a), bounds(b)) else {
        return Err(unsupported("only scalar integer concat_list covered"));
    };
    let (lo, hi) = (al.min(bl), ah.max(bh));
    let candidates: &[DataType] = if lo < 0 {
        &[Int8, Int16, Int32, Int64, Int128]
    } else {
        &[UInt8, UInt16, UInt32, UInt64]
    };
    candidates
        .iter()
        .find(|dt| integer_bounds(dt).is_some_and(|(min, max)| min <= lo && hi <= max))
        .map(|dt| List(Box::new(dt.clone())))
        .ok_or_else(|| unsupported("concat_list result outside covered integer widths"))
}

fn float_result(a: &DataType, b: &DataType) -> Resolution {
    use DataType::*;
    match (a, b) {
        (Float32, Float32) => Ok(Float32),
        (Float32 | Float64, Float32 | Float64) => Ok(Float64),
        _ => Err(unsupported("only Float32/64 pairs covered")),
    }
}
