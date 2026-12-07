use polars_compute::decimal::DEC128_MAX_PREC;
use polars_core::prelude::DataType;
use polars_core::utils::get_time_units;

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
        (Decimal(_, scale), Int64) | (Int64, Decimal(_, scale)) => {
            Ok(Decimal(DEC128_MAX_PREC, *scale))
        },
        (Datetime(t, zone), Duration(d)) | (Duration(d), Datetime(t, zone)) => {
            Ok(Datetime(get_time_units(t, d), zone.clone()))
        },
        _ => integer_or_array_add(a, b),
    }
}

fn integer_or_array_add(a: &DataType, b: &DataType) -> Resolution {
    use DataType::*;
    match (a, b) {
        (Array(a, n), Array(b, m)) => {
            let element = integer_or_array_add(a, b).map_err(|e| e.at("element"))?;
            require_equal(n, m, "array add requires equal widths")?;
            Ok(Array(Box::new(element), *n))
        },
        (Int32, Int32) => Ok(Int32),
        (Int64, Int32 | Int64) | (Int32, Int64) => Ok(Int64),
        _ => Err(unsupported("add operand combination outside the prototype")),
    }
}

pub(super) fn subtract(a: &DataType, b: &DataType) -> Resolution {
    use DataType::*;
    match (a, b) {
        (Datetime(t, zone), Duration(d)) => Ok(Datetime(get_time_units(t, d), zone.clone())),
        (Duration(_), Datetime(..)) => Err(invalid("cannot subtract a timestamp from a duration")),
        _ => Err(unsupported("sub operand combination outside the prototype")),
    }
}

pub(super) fn decimal_coalesce(a: &DataType, b: &DataType) -> Resolution {
    let (DataType::Decimal(p, s), DataType::Decimal(q, t)) = (a, b) else {
        return Err(unsupported("only decimal pairs covered for coalesce"));
    };
    let scale = *s.max(t);
    let precision = ((p - s).max(q - t) + scale).min(DEC128_MAX_PREC);
    Ok(DataType::Decimal(precision, scale))
}

pub(super) fn domain_eq(a: &DataType, b: &DataType) -> Resolution {
    if (a.is_enum() && b.is_enum()) || (a.is_categorical() && b.is_categorical()) {
        require_equal(a, b, "comparison requires matching domains").map_err(|e| e.operand(1))?;
        Ok(DataType::Boolean)
    } else {
        Err(unsupported(
            "only enum and categorical pairs covered for eq",
        ))
    }
}

#[cfg(feature = "dtype-map")]
pub(super) fn map_get(items: &DataType, needle: &DataType) -> Resolution {
    let DataType::Map(key, value) = items else {
        return Err(invalid("map.get requires a map").operand(0));
    };
    if **key != DataType::Int8 || *needle != DataType::Int64 {
        return Err(unsupported("map.get covers Int8 keys with Int64 needles"));
    }
    Ok(value.as_ref().clone())
}
