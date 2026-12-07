mod structural;

use std::collections::HashSet;

use polars_compute::decimal::{DEC128_MAX_PREC, dec128_verify_prec_scale};
use polars_core::prelude::DataType;

pub enum Operand {
    Typed(DataType),
    IntLiteral(i128),
}

impl Operand {
    fn dtype(&self) -> Result<&DataType, NotTyped> {
        match self {
            Self::Typed(dt) => Ok(dt),
            Self::IntLiteral(_) => Err(NotTyped::Unsupported("no literal rule for this operation")),
        }
    }
}

pub enum Operation {
    ConcatArray,
    ArrayDot,
    ListToArray { width: usize },
    Covariance,
    TrueDivide,
    ConcatList,
    ListContains,
    Field(String),
    Cast { target: DataType, strict: bool },
}

pub enum NotTyped {
    Invalid(&'static str),
    Unsupported(&'static str),
}

type Resolution = Result<DataType, NotTyped>;

// Keep equality and construction within dtype families whose metadata we understand.
fn covered(dtype: &DataType) -> bool {
    use DataType::*;
    match dtype {
        Array(inner, _) | List(inner) => covered(inner),
        Struct(fields) => {
            let mut names = HashSet::with_capacity(fields.len());
            fields
                .iter()
                .all(|f| names.insert(f.name()) && covered(f.dtype()))
        },
        Decimal(p, s) => dec128_verify_prec_scale(*p, *s).is_ok(),
        Boolean
        | String
        | Null
        | Int8
        | Int16
        | Int32
        | Int64
        | UInt8
        | UInt16
        | UInt32
        | UInt64
        | Float16
        | Float32
        | Float64
        | Date
        | Datetime(_, None)
        | Duration(_) => true,
        _ => false,
    }
}

pub fn resolve(op: Operation, inputs: &[Operand]) -> Resolution {
    use DataType::*;
    use NotTyped::*;
    for arg in inputs {
        if let Operand::Typed(dt) = arg {
            if !dt.is_known() {
                return Err(Unsupported("unresolved input"));
            }
            if !covered(dt) {
                return Err(Unsupported("dtype family outside the prototype"));
            }
        }
    }
    match (op, inputs) {
        (Operation::ConcatArray, []) => Err(Invalid("concat_arr requires at least one operand")),
        (Operation::ConcatArray, [first, rest @ ..]) => {
            let (element, mut width) = concat_item(first.dtype()?);
            for input in rest {
                let (next, n) = concat_item(input.dtype()?);
                if element != next {
                    return Err(Invalid("concat_arr element dtypes must match"));
                }
                width = width
                    .checked_add(n)
                    .ok_or(Invalid("array width overflow"))?;
            }
            Ok(Array(Box::new(element.clone()), width))
        },
        (Operation::ArrayDot, [a, b]) => {
            let (Array(a, n), Array(b, m)) = (a.dtype()?, b.dtype()?) else {
                return Err(Invalid("arr.dot requires two arrays"));
            };
            if n != m {
                return Err(Invalid("arr.dot requires equal widths"));
            }
            match (a.as_ref(), b.as_ref()) {
                (Int8 | Int16, Int8 | Int16) | (UInt8 | UInt16, UInt8 | UInt16) => Ok(Int64),
                (a @ (Int32 | Int64 | UInt32 | UInt64), b) if a == b => Ok(a.clone()),
                (Float32 | Float64, Float32 | Float64) => float_result(a, b),
                (Boolean, Boolean) | (Float16, Float16) => Err(Invalid("no dot kernel")),
                _ => Err(Unsupported("dot element combination outside the prototype")),
            }
        },
        (Operation::ListToArray { width }, [arg]) => match arg.dtype()? {
            List(inner) => Ok(Array(inner.clone(), width)),
            _ => Err(Invalid("list.to_array requires a list")),
        },
        (Operation::Covariance, [a, b]) => float_result(a.dtype()?, b.dtype()?),
        (Operation::TrueDivide, [a, b]) => true_divide(a, b),
        (Operation::ConcatList, [a, b]) => integer_list(a, b),
        (Operation::ConcatList, [_, ..]) => Err(Unsupported("only binary concat_list covered")),
        (Operation::ListContains, [items, needle]) => {
            list_contains(items.dtype()?, needle.dtype()?)
        },
        (Operation::Field(name), [arg]) => structural::field(arg.dtype()?, &name),
        (Operation::Cast { target, strict }, [arg]) => {
            if !covered(&target) {
                return Err(Unsupported("cast target outside the prototype"));
            }
            structural::check_cast(arg.dtype()?, &target, strict)?;
            Ok(target)
        },
        _ => Err(Invalid("wrong number of operands")),
    }
}

fn list_contains(items: &DataType, needle: &DataType) -> Resolution {
    let DataType::List(element) = items else {
        return Err(NotTyped::Invalid("list.contains requires a list"));
    };
    if !element.is_numeric() || !needle.is_numeric() {
        return Err(NotTyped::Unsupported("only numeric membership covered"));
    }
    if element.is_float() != needle.is_float() {
        return Err(NotTyped::Invalid(
            "float membership requires two float dtypes",
        ));
    }
    Ok(DataType::Boolean)
}

fn concat_item(dt: &DataType) -> (&DataType, usize) {
    match dt {
        DataType::Array(inner, n) => (inner, *n),
        dt => (dt, 1),
    }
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
        _ => Err(NotTyped::Unsupported(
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
        return Err(NotTyped::Unsupported("literal-only concat_list"));
    }
    let bounds = |arg: &Operand| match arg {
        Operand::IntLiteral(v) => Some((*v, *v)),
        Operand::Typed(dt) => integer_bounds(dt),
    };
    let (Some((al, ah)), Some((bl, bh))) = (bounds(a), bounds(b)) else {
        return Err(NotTyped::Unsupported(
            "only scalar integer concat_list covered",
        ));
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
        .ok_or(NotTyped::Unsupported(
            "concat_list result outside covered integer widths",
        ))
}

fn float_result(a: &DataType, b: &DataType) -> Resolution {
    use DataType::*;
    match (a, b) {
        (Float32, Float32) => Ok(Float32),
        (Float32 | Float64, Float32 | Float64) => Ok(Float64),
        _ => Err(NotTyped::Unsupported("only Float32/64 pairs covered")),
    }
}
