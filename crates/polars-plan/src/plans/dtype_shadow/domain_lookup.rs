//! Lookup rules for original operands checked by the observer's `resolve_builtin`.

use polars_core::prelude::DataType;
#[cfg(feature = "dtype-map")]
use polars_core::utils::materialize_dyn_int;
#[cfg(feature = "dtype-map")]
use polars_dtype_spec::unsupported;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed};

#[cfg(feature = "dtype-map")]
pub(super) fn map_get(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    map_value(inputs).cloned()
}

#[cfg(feature = "dtype-map")]
pub(super) fn map_contains_key(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    map_value(inputs).map(|_| DataType::Boolean)
}

#[cfg(feature = "dtype-map")]
fn map_value(inputs: &[Operand]) -> Result<&DataType, Diagnostic> {
    let [map, needle] = inputs else {
        return Err(malformed("expected a Map and one key operand"));
    };
    let Operand::Typed(map) = map else {
        return Err(invalid("expected Map receiver").operand(0));
    };
    let (key, value) = map
        .as_map()
        .ok_or_else(|| invalid("expected Map receiver").operand(0))?;
    let literal_dtype;
    let needle = match needle {
        Operand::Typed(dt) => dt,
        Operand::IntLiteral(value) => {
            literal_dtype = materialize_dyn_int(*value).dtype();
            if literal_dtype == DataType::Null {
                return Err(unsupported("integer literal has no concrete source dtype").operand(1));
            }
            &literal_dtype
        },
    };
    if !compatible_key(key, needle) {
        return Err(invalid("incompatible Map key and needle dtype").operand(1));
    }
    Ok(value)
}

#[cfg(feature = "dtype-map")]
fn compatible_key(key: &DataType, needle: &DataType) -> bool {
    use DataType::*;
    if key == needle || needle.is_null() {
        return true;
    }
    // These domains admit an exact lookup: a value an exact cast cannot represent
    // is absent, not a different result dtype or a statically incompatible domain.
    let integer_or_decimal = |dt: &DataType| dt.is_integer() || dt.is_decimal();
    if (integer_or_decimal(key) && integer_or_decimal(needle))
        || (key.is_float() && needle.is_float())
    {
        return true;
    }
    match (key, needle) {
        (Datetime(_, left), Datetime(_, right)) => left.is_some() == right.is_some(),
        (Duration(_), Duration(_)) => true,
        (String, dt) | (dt, String) if dt.is_enum() || dt.is_categorical() => true,
        _ => null_key_shape(key, needle),
    }
}

#[cfg(feature = "dtype-map")]
fn null_key_shape(key: &DataType, needle: &DataType) -> bool {
    use DataType::*;
    // A validated Map cannot have a top-level Null key.
    match (key, needle) {
        (Null, _) => true,
        (List(k), List(n)) => null_key_shape(k, n),
        #[cfg(feature = "dtype-array")]
        (Array(k, kw), Array(n, nw)) => kw == nw && null_key_shape(k, n),
        #[cfg(feature = "dtype-struct")]
        (Struct(k), Struct(n)) => {
            k.len() == n.len()
                && k.iter()
                    .zip(n)
                    .all(|(k, n)| k.name() == n.name() && null_key_shape(k.dtype(), n.dtype()))
        },
        _ => false,
    }
}

#[cfg(feature = "dtype-struct")]
pub(super) fn struct_field(name: &str, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    let [receiver] = inputs else {
        return Err(malformed("expected one Struct operand"));
    };
    let Operand::Typed(DataType::Struct(fields)) = receiver else {
        return Err(invalid("expected Struct receiver").operand(0));
    };
    fields
        .iter()
        .find(|f| f.name() == name)
        .map(|f| f.dtype().clone())
        .ok_or_else(|| {
            invalid("missing struct field")
                .at(format!("field[{name:?}]"))
                .operand(0)
        })
}
