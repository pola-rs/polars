use polars_core::prelude::DataType;

use super::{Diagnostic, Operand, Resolution, invalid, unsupported};

fn require_equal<T: Eq>(bound: &T, next: &T, reason: &'static str) -> Result<(), Diagnostic> {
    if bound == next {
        Ok(())
    } else {
        Err(invalid(reason))
    }
}

pub(super) fn concat_array(first: &Operand, rest: &[Operand]) -> Resolution {
    fn item(dt: &DataType) -> (&DataType, usize) {
        match dt {
            DataType::Array(inner, width) => (inner, *width),
            dt => (dt, 1),
        }
    }

    let (element, mut width) = item(first.dtype(0)?);
    for (i, input) in rest.iter().enumerate() {
        let (next, n) = item(input.dtype(i + 1)?);
        require_equal(element, next, "concat_arr element dtypes must match")
            .map_err(|e| e.operand(i + 1))?;
        width = width
            .checked_add(n)
            .ok_or_else(|| invalid("array width overflow"))?;
    }
    Ok(DataType::Array(Box::new(element.clone()), width))
}

pub(super) fn list_get(items: &DataType, index: &DataType) -> Resolution {
    let DataType::List(element) = items else {
        return Err(invalid("list.get requires a list").operand(0));
    };
    if !index.is_integer() {
        return Err(unsupported("only integral list.get indices covered").operand(1));
    }
    Ok(element.as_ref().clone())
}

pub(super) fn add(a: &DataType, b: &DataType) -> Resolution {
    use DataType::*;
    match (a, b) {
        (Array(a, n), Array(b, m)) => {
            let element = add(a, b).map_err(|e| e.at("element"))?;
            require_equal(n, m, "array add requires equal widths")?;
            Ok(Array(Box::new(element), *n))
        },
        (Int32, Int32) => Ok(Int32),
        (Int64, Int32 | Int64) | (Int32, Int64) => Ok(Int64),
        _ => Err(unsupported("add operand combination outside the prototype")),
    }
}
