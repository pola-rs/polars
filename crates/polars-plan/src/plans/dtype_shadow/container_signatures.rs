use polars_compute::decimal::{DEC128_MAX_PREC, i128_to_dec128};
use polars_core::prelude::{DataType, Field};
use polars_core::utils::get_time_units;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported, validate_concrete};

pub(super) fn list_get(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    let [values, index] = inputs else {
        return Err(malformed("expected a list and an index"));
    };
    let inner = list_element(values, "list.get requires a list")?;
    if let Operand::Typed(dt) = index {
        validate_concrete(dt).map_err(|e| e.operand(1))?;
        if !dt.is_integer() && !dt.is_null() {
            return Err(unsupported("nonintegral list index coercion is not covered").operand(1));
        }
    }
    Ok(inner.clone())
}

#[cfg(feature = "dtype-array")]
pub(super) fn list_to_array(width: usize, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    let [values] = inputs else {
        return Err(malformed("expected one list operand"));
    };
    Ok(DataType::Array(
        Box::new(list_element(values, "list.to_array requires a list")?.clone()),
        width,
    ))
}

#[cfg(feature = "is_in")]
pub(super) fn list_contains(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use DataType::*;

    let [values, needle] = inputs else {
        return Err(malformed("expected a list and a needle"));
    };
    let element = list_element(values, "list.contains requires a list")?;
    let literal_dtype;
    let needle = match needle {
        Operand::Typed(dt) => {
            validate_concrete(dt).map_err(|e| e.operand(1))?;
            dt
        },
        Operand::IntLiteral(v) => {
            literal_dtype = polars_core::utils::materialize_dyn_int(*v).dtype();
            &literal_dtype
        },
    };

    if matches!(element, BinaryOffset) || matches!(needle, BinaryOffset) {
        return Err(unsupported("binary-offset membership is not covered"));
    }
    if element == needle || needle.is_null() || null_shape_of(element, needle) {
        return Ok(Boolean);
    }
    if element.is_numeric() && needle.is_numeric() {
        return if element.is_float() == needle.is_float() {
            Ok(Boolean)
        } else {
            Err(invalid("floating membership requires two floating operands").operand(1))
        };
    }
    match (element, needle) {
        (Datetime(_, left), Datetime(_, right)) if left.is_some() != right.is_some() => {
            Err(invalid("cannot compare aware and naive timestamps").operand(1))
        },
        (Datetime(..), Datetime(..)) | (Duration(_), Duration(_)) => Ok(Boolean),
        (String, dt) | (dt, String) if dt.is_enum() || dt.is_categorical() => Ok(Boolean),
        (a, b) if (a.is_enum() || a.is_categorical()) && (b.is_enum() || b.is_categorical()) => {
            Err(invalid("membership requires matching category domains").operand(1))
        },
        _ => Err(unsupported("membership comparison outside covered dtype pairs").operand(1)),
    }
}

#[cfg(feature = "is_in")]
fn null_shape_of(element: &DataType, needle: &DataType) -> bool {
    use DataType::*;

    match (element, needle) {
        (Null, _) => true,
        (List(a), List(b)) => null_shape_of(a, b),
        (Array(a, n), Array(b, m)) => n == m && null_shape_of(a, b),
        (Struct(a), Struct(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|(a, b)| a.name() == b.name() && null_shape_of(a.dtype(), b.dtype()))
        },
        _ => false,
    }
}

pub(super) fn concat_list(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use DataType::*;

    if inputs.is_empty() {
        return Err(malformed("expected at least one operand"));
    }
    let mut element = Null;
    let mut literals: Option<(i128, u128)> = None;
    for (i, operand) in inputs.iter().enumerate() {
        match operand {
            Operand::Typed(dt) => {
                validate_concrete(dt).map_err(|e| e.operand(i))?;
                let part: &DataType = match dt {
                    List(inner) => inner,
                    dt => dt,
                };
                element = concat_element(&element, part).map_err(|e| e.operand(i))?;
            },
            Operand::IntLiteral(v) => {
                // Every typed integer domain contains zero; its range supplies the other bound.
                let (lo, hi) = literals.unwrap_or((0, 0));
                literals = Some((lo.min(*v), hi.max((*v).max(0) as u128)));
            },
        }
    }
    if let Some((lo, hi)) = literals {
        let Some((min, max)) = int_bounds(&element) else {
            return Err(unsupported(
                "dynamic concat_list requires a typed integer element",
            ));
        };
        element = cover_int(min.min(lo), max.max(hi))
            .ok_or_else(|| unsupported("concat_list integer range has no exact common dtype"))?;
    }
    Ok(List(Box::new(element)))
}

fn concat_element(a: &DataType, b: &DataType) -> Result<DataType, Diagnostic> {
    use DataType::*;

    if a == b || b.is_null() {
        return Ok(a.clone());
    }
    if a.is_null() {
        return Ok(b.clone());
    }
    let out = match (a, b) {
        (Boolean, dt) | (dt, Boolean) if dt.is_primitive_numeric() => dt.clone(),
        (Decimal(p, s), Decimal(q, t)) => {
            let scale = *s.max(t);
            Decimal(((p - s).max(q - t) + scale).min(DEC128_MAX_PREC), scale)
        },
        (Decimal(p, s), dt) | (dt, Decimal(p, s)) if dt.is_integer() => {
            let (lo, hi) = int_bounds(dt).unwrap();
            let fits = i128_to_dec128(lo, *p, *s).is_some()
                && i128::try_from(hi).is_ok_and(|hi| i128_to_dec128(hi, *p, *s).is_some());
            Decimal(if fits { *p } else { DEC128_MAX_PREC }, *s)
        },
        (Decimal(..), dt) | (dt, Decimal(..)) if dt.is_float() => Float64,
        (a, b) if a.is_primitive_numeric() && b.is_primitive_numeric() => {
            primitive_common(a, b).ok_or_else(|| unsupported("no covered common numeric dtype"))?
        },
        (Datetime(a, z), Datetime(b, other)) if z == other => {
            Datetime(get_time_units(a, b), z.clone())
        },
        (Duration(a), Duration(b)) => Duration(get_time_units(a, b)),
        (List(a), List(b)) | (List(a), Array(b, _)) | (Array(a, _), List(b)) => {
            List(Box::new(concat_element(a, b).map_err(|e| e.at("element"))?))
        },
        (Array(a, n), Array(b, m)) => {
            let element = Box::new(concat_element(a, b).map_err(|e| e.at("element"))?);
            if n == m {
                Array(element, *n)
            } else {
                List(element)
            }
        },
        (Struct(a), Struct(b))
            if a.len() == b.len() && a.iter().zip(b).all(|(a, b)| a.name() == b.name()) =>
        {
            let fields: Result<_, Diagnostic> = a
                .iter()
                .zip(b)
                .map(|(a, b)| {
                    let dtype = concat_element(a.dtype(), b.dtype())
                        .map_err(|e| e.at(format!("field[{:?}]", a.name())))?;
                    Ok(Field::new(a.name().clone(), dtype))
                })
                .collect();
            Struct(fields?)
        },
        _ => return Err(unsupported("concat_list element coercion is not covered")),
    };
    Ok(out)
}

#[cfg(feature = "dtype-array")]
pub(super) fn concat_arr(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use DataType::*;

    let [first, rest @ ..] = inputs else {
        return Err(malformed("expected at least one operand"));
    };
    fn part(dt: &DataType) -> (&DataType, usize) {
        match dt {
            Array(inner, width) => (inner.as_ref(), *width),
            dt => (dt, 1),
        }
    }
    let (inner, mut width) = part(typed(first, 0)?);
    for (i, arg) in rest.iter().enumerate() {
        let (next, n) = part(typed(arg, i + 1)?);
        if inner != next {
            return Err(invalid("concat_arr element dtypes must match").operand(i + 1));
        }
        width = width
            .checked_add(n)
            .ok_or_else(|| invalid("array width overflow"))?;
    }
    Ok(Array(Box::new(inner.clone()), width))
}

#[cfg(feature = "dtype-array")]
pub(super) fn array_dot(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use DataType::*;

    let [a, b] = inputs else {
        return Err(malformed("expected two array operands"));
    };
    let Array(a, n) = typed(a, 0)? else {
        return Err(invalid("arr.dot requires array inputs").operand(0));
    };
    let Array(b, m) = typed(b, 1)? else {
        return Err(invalid("arr.dot requires array inputs").operand(1));
    };
    if n != m {
        return Err(invalid("arr.dot requires equal widths"));
    }
    let dt = match (a.as_ref(), b.as_ref()) {
        (Null, b) | (b, Null) => Some(b.clone()),
        (a, b) => primitive_common(a, b),
    }
    .filter(DataType::is_supported_array_dot_input)
    .ok_or_else(|| unsupported("arr.dot has no covered kernel for this element pair"))?;
    Ok(match dt {
        Int8 | Int16 | UInt8 | UInt16 => Int64,
        dt => dt,
    })
}

fn primitive_common(a: &DataType, b: &DataType) -> Option<DataType> {
    use DataType::*;

    if !a.is_primitive_numeric() || !b.is_primitive_numeric() {
        return None;
    }
    if let (Some((al, ah)), Some((bl, bh))) = (int_bounds(a), int_bounds(b)) {
        return cover_int(al.min(bl), ah.max(bh));
    }
    Some(match (a, b) {
        (Float64, _) | (_, Float64) => Float64,
        (Float32, Float16 | Float32 | Int8 | UInt8 | Int16 | UInt16)
        | (Float16 | Int8 | UInt8 | Int16 | UInt16, Float32)
        | (Float16, Int16 | UInt16)
        | (Int16 | UInt16, Float16) => Float32,
        (Float16, Float16 | Int8 | UInt8) | (Int8 | UInt8, Float16) => Float16,
        _ => Float64,
    })
}

fn int_bounds(dtype: &DataType) -> Option<(i128, u128)> {
    use DataType::*;

    macro_rules! bounds {
        ($t:ty) => {
            Some((<$t>::MIN as i128, <$t>::MAX as u128))
        };
    }
    match dtype {
        Int8 => bounds!(i8),
        Int16 => bounds!(i16),
        Int32 => bounds!(i32),
        Int64 => bounds!(i64),
        Int128 => bounds!(i128),
        UInt8 => bounds!(u8),
        UInt16 => bounds!(u16),
        UInt32 => bounds!(u32),
        UInt64 => bounds!(u64),
        UInt128 => bounds!(u128),
        _ => None,
    }
}

fn cover_int(lo: i128, hi: u128) -> Option<DataType> {
    use DataType::*;

    let candidates = if lo < 0 {
        [Int8, Int16, Int32, Int64, Int128]
    } else {
        [UInt8, UInt16, UInt32, UInt64, UInt128]
    };
    candidates
        .into_iter()
        .find(|dt| int_bounds(dt).is_some_and(|(min, max)| min <= lo && hi <= max))
}

fn list_element<'a>(
    values: &'a Operand,
    message: &'static str,
) -> Result<&'a DataType, Diagnostic> {
    match typed(values, 0)? {
        DataType::List(inner) => Ok(inner),
        _ => Err(invalid(message).operand(0)),
    }
}

fn typed(arg: &Operand, index: usize) -> Result<&DataType, Diagnostic> {
    let Operand::Typed(dt) = arg else {
        return Err(unsupported("container operand needs a concrete dtype").operand(index));
    };
    validate_concrete(dt).map_err(|e| e.operand(index))?;
    Ok(dt)
}
