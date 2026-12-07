use polars_core::prelude::DataType;
#[cfg(feature = "binary_encoding")]
use polars_dtype_spec::validate_concrete;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported};
use serde_json::{Value, json};

#[cfg(feature = "binary_encoding")]
use super::describe;
use crate::dsl::BinaryFunction;

pub(super) fn infer(f: &BinaryFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use BinaryFunction as B;
    use DataType::*;

    match f {
        B::Contains | B::StartsWith | B::EndsWith | B::Find => {
            receiver(inputs, 2)?;
            match &inputs[1] {
                Operand::Typed(Binary | String | Null) => {},
                Operand::IntLiteral(_) => {
                    return Err(invalid("expected a binary pattern").operand(1));
                },
                Operand::Typed(dt) if dt.is_primitive_numeric() || dt.is_bool() => {
                    return Err(invalid("expected a binary pattern").operand(1));
                },
                _ => return Err(unsupported("binary pattern coercion is not modeled").operand(1)),
            }
            Ok(if matches!(f, B::Find) {
                UInt32
            } else {
                Boolean
            })
        },
        #[cfg(feature = "find_many")]
        B::FindMany {
            overlapping,
            leftmost,
            ..
        } => {
            receiver(inputs, 2)?;
            if *overlapping && *leftmost {
                return Err(invalid(
                    "overlapping and leftmost matching are incompatible",
                ));
            }
            if !matches!(&inputs[1], Operand::Typed(List(dt)) if matches!(dt.as_ref(), Binary | String))
            {
                return Err(invalid("expected List(Binary) or List(String)").operand(1));
            }
            Ok(List(Box::new(UInt32)))
        },
        #[cfg(feature = "binary_encoding")]
        B::HexDecode(_) | B::Base64Decode(_) => {
            receiver(inputs, 1)?;
            Ok(Binary)
        },
        #[cfg(feature = "binary_encoding")]
        B::HexEncode | B::Base64Encode => {
            receiver(inputs, 1)?;
            Ok(String)
        },
        B::Size => {
            receiver(inputs, 1)?;
            Ok(UInt32)
        },
        #[cfg(feature = "binary_encoding")]
        B::Reinterpret(target, _) => {
            receiver(inputs, 1)?;
            let target = target
                .as_literal()
                .ok_or_else(|| unsupported("nonliteral reinterpret target").at("target"))?;
            reinterpret_target(target).map_err(|e| e.at("target"))?;
            Ok(target.clone())
        },
        B::Slice | B::Head | B::Tail | B::Get(_) => {
            receiver(inputs, if matches!(f, B::Slice) { 3 } else { 2 })?;
            for (i, operand) in inputs.iter().enumerate().skip(1) {
                if !matches!(
                    operand,
                    Operand::IntLiteral(_) | Operand::Typed(Null | Boolean | String)
                ) && !matches!(operand, Operand::Typed(dt) if dt.is_primitive_numeric())
                {
                    return Err(unsupported("byte index or length cast is not modeled").operand(i));
                }
            }
            Ok(if matches!(f, B::Get(_)) {
                UInt8
            } else {
                Binary
            })
        },
    }
}

pub(super) fn parameters(f: &BinaryFunction) -> Value {
    use BinaryFunction as B;
    match f {
        #[cfg(feature = "find_many")]
        B::FindMany {
            ascii_case_insensitive,
            overlapping,
            leftmost,
        } => json!({
            "ascii_case_insensitive": ascii_case_insensitive,
            "overlapping": overlapping,
            "leftmost": leftmost,
        }),
        #[cfg(feature = "binary_encoding")]
        B::HexDecode(strict) | B::Base64Decode(strict) => json!({"strict": strict}),
        #[cfg(feature = "binary_encoding")]
        B::Reinterpret(target, little_endian) => json!({
            "target": target.as_literal().map_or_else(
                || json!({"unavailable": "nonliteral dtype expression"}),
                describe,
            ),
            "little_endian": little_endian,
        }),
        B::Get(null_on_oob) => json!({"null_on_oob": null_on_oob}),
        _ => json!({}),
    }
}

fn receiver(inputs: &[Operand], n: usize) -> Result<(), Diagnostic> {
    if inputs.len() != n {
        return Err(malformed("wrong number of binary operands"));
    }
    if !matches!(inputs[0], Operand::Typed(DataType::Binary)) {
        return Err(invalid("expected Binary").operand(0));
    }
    Ok(())
}

#[cfg(feature = "binary_encoding")]
fn reinterpret_target(target: &DataType) -> Result<(), Diagnostic> {
    validate_concrete(target)?;
    #[cfg(feature = "dtype-array")]
    if let DataType::Array(inner, width) = target {
        let size = reinterpret_byte_width(inner).map_err(|e| e.at("element"))?;
        width
            .checked_mul(size)
            .ok_or_else(|| invalid("reinterpret array byte width overflows").at("width"))?;
        return Ok(());
    }
    reinterpret_byte_width(target)?;
    Ok(())
}

#[cfg(feature = "binary_encoding")]
fn reinterpret_byte_width(dtype: &DataType) -> Result<usize, Diagnostic> {
    use DataType::*;
    let enabled = match dtype {
        Int32 | Int64 | UInt32 | UInt64 | Float32 | Float64 => true,
        Int8 => cfg!(feature = "dtype-i8"),
        Int16 => cfg!(feature = "dtype-i16"),
        Int128 => cfg!(feature = "dtype-i128"),
        UInt8 => cfg!(feature = "dtype-u8"),
        UInt16 => cfg!(feature = "dtype-u16"),
        UInt128 => cfg!(feature = "dtype-u128"),
        Float16 => cfg!(feature = "dtype-f16"),
        Date => cfg!(feature = "dtype-date"),
        Datetime(..) => cfg!(feature = "dtype-datetime"),
        Duration(_) => cfg!(feature = "dtype-duration"),
        Time => cfg!(feature = "dtype-time"),
        _ => return Err(invalid("expected a numeric or temporal reinterpret dtype")),
    };
    if !enabled {
        return Err(unsupported("reinterpret target dtype feature is disabled"));
    }
    dtype
        .byte_width()
        .map(|width| width as usize)
        .ok_or_else(|| unsupported("reinterpret target has no fixed byte width"))
}
