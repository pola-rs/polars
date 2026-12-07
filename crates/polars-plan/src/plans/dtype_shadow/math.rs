use polars_core::prelude::DataType;
use polars_core::utils::materialize_dyn_int;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported};

use crate::dsl::PowFunction;
#[cfg(feature = "trigonometry")]
use crate::dsl::TrigonometricFunction;

#[cfg(feature = "trigonometry")]
pub(super) fn trig(f: &TrigonometricFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use TrigonometricFunction::*;
    let [input] = inputs else {
        return Err(malformed("trigonometry requires one operand"));
    };
    match f {
        Cos | Cot | Sin | Tan | ArcCos | ArcSin | ArcTan | Cosh | Sinh | Tanh | ArcCosh
        | ArcSinh | ArcTanh | Degrees | Radians => {
            let dtype = numeric(input, 0)?;
            Ok(float_width(&dtype))
        },
    }
}

pub(super) fn pow(f: &PowFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    match f {
        PowFunction::Generic => {
            let [base, exponent] = inputs else {
                return Err(malformed("pow requires a base and an exponent"));
            };
            let base = numeric(base, 0)?;
            let exponent = numeric(exponent, 1)?;
            // An integer exponent is cast to UInt32 by the kernel; actual values can fail that cast.
            if base.is_integer() && exponent.is_float() {
                Ok(exponent)
            } else {
                Ok(base)
            }
        },
        PowFunction::Sqrt | PowFunction::Cbrt => {
            let [input] = inputs else {
                return Err(malformed("a root requires one operand"));
            };
            Ok(float_width(&float_cast_input(input, 0)?))
        },
    }
}

#[cfg(feature = "trigonometry")]
pub(super) fn atan2(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    let [y, x] = inputs else {
        return Err(malformed("arctan2 requires y and x"));
    };
    let y = float_cast_input(y, 0)?;
    float_cast_input(x, 1)?;
    // The second operand is cast to the first operand's chosen float width.
    Ok(float_width(&y))
}

fn input_dtype(input: &Operand, index: usize) -> Result<DataType, Diagnostic> {
    let dtype = match input {
        Operand::Typed(dt) => dt.clone(),
        Operand::IntLiteral(v) => {
            let dt = materialize_dyn_int(*v).dtype();
            if dt.is_null() {
                return Err(unsupported("integer literal width is not enabled").operand(index));
            }
            dt
        },
    };
    if dtype == DataType::Float16 && !cfg!(feature = "dtype-f16") {
        return Err(unsupported("Float16 math is not enabled").operand(index));
    }
    Ok(dtype)
}

fn numeric(input: &Operand, index: usize) -> Result<DataType, Diagnostic> {
    let dtype = input_dtype(input, index)?;
    if dtype.is_primitive_numeric() {
        Ok(dtype)
    } else {
        Err(invalid("expected a primitive numeric operand").operand(index))
    }
}

fn float_cast_input(input: &Operand, index: usize) -> Result<DataType, Diagnostic> {
    let dtype = input_dtype(input, index)?;
    if dtype.is_primitive_numeric() || dtype.is_bool() || dtype.is_decimal() || dtype.is_null() {
        Ok(dtype)
    } else {
        Err(unsupported("math cast to float is not modeled").operand(index))
    }
}

fn float_width(dtype: &DataType) -> DataType {
    use DataType::*;
    match dtype {
        Float16 | Float32 | Float64 => dtype.clone(),
        _ => Float64,
    }
}
