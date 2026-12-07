use polars_core::prelude::DataType;
use polars_core::utils::materialize_dyn_int;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported};

use crate::dsl::FunctionExpr;

pub(super) fn infer(f: &FunctionExpr, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    if !matches!(f, FunctionExpr::PeakMin | FunctionExpr::PeakMax) {
        return Err(malformed("expected a peak expression"));
    }
    let [input] = inputs else {
        return Err(malformed("peak expression requires one operand"));
    };
    let literal_dtype;
    let dtype = match input {
        Operand::Typed(dt) => dt,
        Operand::IntLiteral(value) => {
            literal_dtype = materialize_dyn_int(*value).dtype();
            if literal_dtype == DataType::Null {
                return Err(unsupported("peak integer literal width is unavailable").operand(0));
            }
            &literal_dtype
        },
    };
    use DataType::*;
    // The kernel compares physical values and first converts Booleans to Int8.
    let physical = if dtype.is_bool() {
        Int8
    } else if dtype.is_numeric() || dtype.is_temporal() || dtype.is_enum() || dtype.is_categorical()
    {
        dtype.to_physical()
    } else {
        return Err(invalid("peak expression requires scalar numeric storage").operand(0));
    };
    let available =
        physical.is_primitive_numeric() && super::representation::dtype_enabled(&physical);
    if !available {
        return Err(unsupported("peak physical dtype feature is unavailable").operand(0));
    }
    Ok(Boolean)
}
