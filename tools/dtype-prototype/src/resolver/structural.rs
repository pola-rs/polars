use polars_core::prelude::DataType;

use super::{NotTyped, Resolution};

pub(super) fn field(dtype: &DataType, name: &str) -> Resolution {
    if name == "*" || (name.starts_with('^') && name.ends_with('$')) {
        return Err(NotTyped::Unsupported("field selector expansion"));
    }
    let DataType::Struct(fields) = dtype else {
        return Err(NotTyped::Invalid("struct.field requires a struct"));
    };
    fields
        .iter()
        .find(|f| f.name().as_str() == name)
        .map(|f| f.dtype().clone())
        .ok_or(NotTyped::Invalid("missing struct field"))
}

pub(super) fn check_cast(src: &DataType, target: &DataType, strict: bool) -> Result<(), NotTyped> {
    use DataType::*;
    match (src, target) {
        (a, b) if a == b || (a.is_integer() && b.is_integer()) => Ok(()),
        (List(a), List(b)) => check_cast(a, b, strict),
        (Array(a, n), Array(b, m)) if n == m => check_cast(a, b, strict),
        (Struct(src), Struct(dst)) => {
            if strict
                && !src
                    .iter()
                    .map(|f| f.name())
                    .eq(dst.iter().map(|f| f.name()))
            {
                return Err(NotTyped::Invalid(
                    "strict cast requires the same ordered fields",
                ));
            }
            for out in dst {
                if let Some(input) = src.iter().find(|f| f.name() == out.name()) {
                    check_cast(input.dtype(), out.dtype(), strict)?;
                }
            }
            Ok(())
        },
        _ => Err(NotTyped::Unsupported("cast pair outside the prototype")),
    }
}
