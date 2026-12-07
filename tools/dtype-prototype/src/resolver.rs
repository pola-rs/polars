use polars_core::prelude::DataType;

pub enum Operation {
    ConcatArray,
    ArrayDot,
    ListToArray { width: usize },
    Covariance,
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

pub fn resolve(op: Operation, inputs: &[DataType]) -> Resolution {
    use DataType::*;
    use NotTyped::*;
    if inputs.iter().any(|dt| !dt.is_known()) {
        return Err(Unsupported("unresolved input"));
    }
    if !inputs.iter().all(covered) {
        return Err(Unsupported("dtype family outside the prototype"));
    }
    match (op, inputs) {
        (Operation::ConcatArray, []) => Err(Invalid("concat_arr requires at least one operand")),
        (Operation::ConcatArray, [first, rest @ ..]) => {
            let (element, mut width) = concat_item(first);
            for input in rest {
                let (next, n) = concat_item(input);
                if element != next {
                    return Err(Invalid("concat_arr element dtypes must match"));
                }
                width = width
                    .checked_add(n)
                    .ok_or(Invalid("array width overflow"))?;
            }
            Ok(Array(Box::new(element.clone()), width))
        },
        (Operation::ArrayDot, [Array(a, n), Array(b, m)]) => {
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
        (Operation::ArrayDot, [_, _]) => Err(Invalid("arr.dot requires two arrays")),
        (Operation::ListToArray { width }, [List(inner)]) => Ok(Array(inner.clone(), width)),
        (Operation::ListToArray { .. }, [_]) => Err(Invalid("list.to_array requires a list")),
        (Operation::Covariance, [a, b]) => float_result(a, b),
        _ => Err(Invalid("wrong number of operands")),
    }
}

fn concat_item(dt: &DataType) -> (&DataType, usize) {
    match dt {
        DataType::Array(inner, n) => (inner, *n),
        dt => (dt, 1),
    }
}

fn float_result(a: &DataType, b: &DataType) -> Resolution {
    use DataType::*;
    match (a, b) {
        (Float32, Float32) => Ok(Float32),
        (Float32 | Float64, Float32 | Float64) => Ok(Float64),
        _ => Err(NotTyped::Unsupported("only Float32/64 pairs covered")),
    }
}
