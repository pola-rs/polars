use polars_compute::decimal::dec128_verify_prec_scale;
use polars_core::prelude::{DataType, InitHashMaps, PlHashSet};

use super::{Diagnostic, DiagnosticKind, Resolution, malformed, unsupported};

pub(super) fn validate(dtype: &DataType) -> Result<(), Diagnostic> {
    use DataType::*;
    match dtype {
        Unknown(_) => Err(unsupported("unresolved dtype")),
        Array(inner, _) | List(inner) => validate(inner).map_err(|e| e.at("element")),
        Struct(fields) => {
            let mut names = PlHashSet::with_capacity(fields.len());
            for f in fields {
                if !names.insert(f.name()) {
                    return Err(malformed("duplicate struct field").field(f.name()));
                }
                validate(f.dtype()).map_err(|e| e.field(f.name()))?;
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
        _ => Err(unsupported("dtype family outside the prototype")),
    }
}

pub(super) fn checked_output(dtype: DataType) -> Resolution {
    validate(&dtype).map_err(|mut err| {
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
        let err = checked_output(DataType::List(Box::new(DataType::Decimal(0, 0)))).unwrap_err();
        assert_eq!(err.kind, DiagnosticKind::Internal);
        assert_eq!(
            err.to_string(),
            "output.element: invalid decimal precision or scale"
        );
    }
}
