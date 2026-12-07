use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::{DataType, PlSmallStr};
use polars_core::utils::check_is_valid_struct_cast;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported, validate_concrete};
use serde_json::{Value, json};

use super::describe;
use crate::dsl::DataTypeExpr;

pub(super) fn parameters(target: &DataTypeExpr, options: CastOptions) -> Value {
    let target = match target {
        DataTypeExpr::Literal(dtype) => describe(dtype),
        _ => json!({"unavailable": "nonliteral dtype expression"}),
    };
    let options = match options {
        CastOptions::Strict => "strict",
        CastOptions::NonStrict => "non_strict",
        CastOptions::Overflowing => "overflowing",
    };
    json!({"target": target, "options": options})
}

pub(super) fn infer(
    target: &DataTypeExpr,
    options: CastOptions,
    inputs: &[Operand],
) -> Result<DataType, Diagnostic> {
    let [input] = inputs else {
        return Err(malformed("cast requires exactly one operand"));
    };
    let DataTypeExpr::Literal(target) = target else {
        return Err(unsupported("nonliteral cast target dtype").at("target"));
    };
    validate_concrete(target).map_err(|e| e.at("target"))?;
    let Operand::Typed(source) = input else {
        return Err(unsupported("cast of dynamic integer literal").operand(0));
    };
    validate_concrete(source).map_err(|e| e.operand(0))?;
    if options.is_strict() {
        check_is_valid_struct_cast(source, target, &PlSmallStr::EMPTY)
            .map_err(|_| invalid("strict cast requires the same ordered fields").at("target"))?;
    }
    check_pair(source, target, options).map_err(|e| e.at("target"))?;
    Ok(target.clone())
}

fn check_pair(
    source: &DataType,
    target: &DataType,
    options: CastOptions,
) -> Result<(), Diagnostic> {
    use DataType::*;
    if source == target || source.is_null() || (source.is_integer() && target.is_integer()) {
        return Ok(());
    }
    let wrapping = matches!(options, CastOptions::Overflowing);
    let standard_integer = |dt: &DataType| dt.is_integer() && !matches!(dt, Int128 | UInt128);
    if super::representation::dtype_enabled(source) && super::representation::dtype_enabled(target)
    {
        if (standard_integer(source) && matches!(target, Float32 | Float64))
            || (source.is_float() && target.is_float())
        {
            return Ok(());
        }
        if source.is_float() && standard_integer(target) {
            return if wrapping {
                Err(unsupported(
                    "overflowing float-to-integer cast policy is not modeled",
                ))
            } else {
                Ok(())
            };
        }
    }
    match (source, target) {
        (String, Int64) if !wrapping => Ok(()),
        (dt, String) if dt.is_integer() && super::representation::dtype_enabled(dt) => Ok(()),
        (Boolean | Binary | BinaryOffset, String) => Ok(()),
        #[cfg(feature = "dtype-categorical")]
        (String, Enum(..) | Categorical(..)) | (Enum(..) | Categorical(..), String) => Ok(()),
        #[cfg(feature = "dtype-categorical")]
        (Boolean, Enum(..) | Categorical(..)) => Err(invalid("Boolean is not a label source")),
        #[cfg(all(feature = "dtype-date", feature = "dtype-datetime"))]
        (Date, Datetime(..)) | (Datetime(..), Date) if !wrapping => Ok(()),
        #[cfg(feature = "dtype-datetime")]
        (Datetime(..), Datetime(..)) if !wrapping => Ok(()),
        #[cfg(feature = "dtype-duration")]
        (Duration(_), Duration(_)) if !wrapping => Ok(()),
        // A List(Null) target may preserve the source element dtype instead.
        (List(src), List(dst)) if !dst.is_null() => {
            check_pair(src, dst, options).map_err(|e| e.at("element"))
        },
        #[cfg(feature = "dtype-array")]
        (Array(src, src_width), Array(dst, dst_width)) if src_width == dst_width => {
            check_pair(src, dst, options).map_err(|e| e.at("element"))
        },
        #[cfg(feature = "dtype-struct")]
        (Struct(src), Struct(dst)) => {
            for field in dst {
                if let Some(input) = src.iter().find(|f| f.name() == field.name()) {
                    check_pair(input.dtype(), field.dtype(), options)
                        .map_err(|e| e.at(format!("field[{:?}]", field.name())))?;
                }
            }
            Ok(())
        },
        _ => Err(unsupported(
            "cast pair outside the covered conversion domains",
        )),
    }
}
