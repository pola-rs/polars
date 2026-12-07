use polars_core::prelude::DataType;

use super::{Diagnostic, Resolution, invalid, unsupported};

pub(super) fn field(dtype: &DataType, name: &str) -> Resolution {
    if name == "*" || (name.starts_with('^') && name.ends_with('$')) {
        return Err(unsupported("field selector expansion"));
    }
    let DataType::Struct(fields) = dtype else {
        return Err(invalid("struct.field requires a struct").operand(0));
    };
    fields
        .iter()
        .find(|f| f.name().as_str() == name)
        .map(|f| f.dtype().clone())
        .ok_or_else(|| invalid("missing struct field").field(name).operand(0))
}

pub(super) fn check_cast(
    src: &DataType,
    target: &DataType,
    strict: bool,
) -> Result<(), Diagnostic> {
    use DataType::*;
    match (src, target) {
        (a, b) if a == b || (a.is_integer() && b.is_integer()) => Ok(()),
        (List(a), List(b)) => check_cast(a, b, strict).map_err(|e| e.at("element")),
        (Array(a, n), Array(b, m)) if n == m => {
            check_cast(a, b, strict).map_err(|e| e.at("element"))
        },
        (Struct(src), Struct(dst)) => {
            if strict
                && !src
                    .iter()
                    .map(|f| f.name())
                    .eq(dst.iter().map(|f| f.name()))
            {
                return Err(invalid("strict cast requires the same ordered fields"));
            }
            for out in dst {
                if let Some(input) = src.iter().find(|f| f.name() == out.name()) {
                    check_cast(input.dtype(), out.dtype(), strict)
                        .map_err(|e| e.field(out.name()))?;
                }
            }
            Ok(())
        },
        _ => Err(unsupported("cast pair outside the prototype")),
    }
}
