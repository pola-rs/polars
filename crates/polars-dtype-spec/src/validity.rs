use polars_compute::decimal::dec128_verify_prec_scale;
use polars_core::prelude::{DataType, InitHashMaps, PlHashSet, TimeZone};

use super::{Diagnostic, DiagnosticKind, Operation, Resolution, malformed, unsupported};

pub(super) fn validate_for(op: &Operation, dtype: &DataType) -> Result<(), Diagnostic> {
    match (op, dtype) {
        (Operation::Add | Operation::Subtract, DataType::Datetime(_, Some(z)))
            if *z == TimeZone::UTC =>
        {
            Ok(())
        },
        (Operation::Equal, dt) if dt.is_enum() || dt.is_categorical() => Ok(()),
        #[cfg(feature = "dtype-map")]
        (Operation::MapGet, DataType::Map(k, v)) => {
            validate(k).map_err(|e| e.at("key"))?;
            k.ensure_valid_map_key()
                .map_err(|_| malformed("invalid map key dtype").at("key"))?;
            validate(v).map_err(|e| e.at("value"))
        },
        _ => validate(dtype),
    }
}

pub(super) fn validate(dtype: &DataType) -> Result<(), Diagnostic> {
    validate_metadata(dtype, false)
}

/// Validate the concrete logical metadata that an independent built-in rule may inspect.
pub fn validate_concrete(dtype: &DataType) -> Result<(), Diagnostic> {
    validate_metadata(dtype, true)
}

fn validate_metadata(dtype: &DataType, all_builtins: bool) -> Result<(), Diagnostic> {
    use DataType::*;
    match dtype {
        Unknown(_) => Err(unsupported("unresolved dtype")),
        Array(inner, _) | List(inner) => {
            validate_metadata(inner, all_builtins).map_err(|e| e.at("element"))
        },
        Struct(fields) => {
            let mut names = PlHashSet::with_capacity(fields.len());
            for f in fields {
                if !names.insert(f.name()) {
                    return Err(malformed("duplicate struct field").field(f.name()));
                }
                validate_metadata(f.dtype(), all_builtins).map_err(|e| e.field(f.name()))?;
            }
            Ok(())
        },
        Decimal(p, s) => dec128_verify_prec_scale(*p, *s)
            .map_err(|_| malformed("invalid decimal precision or scale")),
        Boolean
        | String
        | Null
        | Int8
        | Int16
        | Int32
        | Int64
        | Int128
        | UInt8
        | UInt16
        | UInt32
        | UInt64
        | Float16
        | Float32
        | Float64
        | Date
        | Datetime(_, None)
        | Duration(_) => Ok(()),
        UInt128 | Time | Binary | BinaryOffset | Datetime(_, Some(_)) if all_builtins => Ok(()),
        dt if all_builtins && (dt.is_enum() || dt.is_categorical()) => Ok(()),
        #[cfg(feature = "dtype-map")]
        Map(k, v) if all_builtins => {
            validate_concrete(k).map_err(|e| e.at("key"))?;
            k.ensure_valid_map_key()
                .map_err(|_| malformed("invalid map key dtype").at("key"))?;
            validate_concrete(v).map_err(|e| e.at("value"))
        },
        _ => Err(unsupported("dtype family outside the prototype")),
    }
}

pub(super) fn checked_output(op: &Operation, dtype: DataType) -> Resolution {
    validate_for(op, &dtype).map_err(|mut err| {
        err.kind = DiagnosticKind::Internal;
        err.at("output")
    })?;
    Ok(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_rule_output_is_a_spec_defect() {
        let err = checked_output(
            &Operation::ConcatList,
            DataType::List(Box::new(DataType::Decimal(0, 0))),
        )
        .unwrap_err();
        assert_eq!(err.kind, DiagnosticKind::Internal);
        assert_eq!(
            err.to_string(),
            "output.element: invalid decimal precision or scale"
        );
    }
}
