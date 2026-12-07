#[cfg(feature = "dtype-decimal")]
use polars_compute::decimal::DEC128_MAX_PREC;
use polars_core::prelude::{DataType, PlSmallStr, sum_output_dtype};
#[cfg(feature = "dtype-struct")]
use polars_core::prelude::{Field, IDX_DTYPE, PlIndexSet};
use polars_core::utils::materialize_dyn_int;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported};
use serde_json::{Value, json};

use crate::dsl::FunctionExpr as F;

pub(super) fn parameters(f: &F) -> Value {
    match f {
        F::SumHorizontal { ignore_nulls } | F::MeanHorizontal { ignore_nulls } => {
            json!({"ignore_nulls": ignore_nulls})
        },
        F::ConcatExpr(rechunk) => json!({"rechunk": rechunk}),
        _ => json!({}),
    }
}

pub(super) fn infer(
    f: &F,
    inputs: &[Operand],
    _names: &[Option<PlSmallStr>],
) -> Result<DataType, Diagnostic> {
    use DataType::*;
    if inputs.is_empty() {
        return Err(malformed("expected at least one horizontal operand"));
    }
    match f {
        #[cfg(feature = "dtype-struct")]
        F::AsStruct => named_fields(inputs.len(), _names, |i| dtype(&inputs[i], i)),
        #[cfg(feature = "dtype-struct")]
        F::CumSumHorizontal => {
            let dt = numeric_common(inputs, false)?;
            if dt.is_null() {
                return Err(unsupported("null-only cumulative sum is not modeled"));
            }
            // Each prefix is cast to the common width; this is not the sum accumulator dtype.
            let dt = if dt.is_bool() { IDX_DTYPE } else { dt };
            named_fields(inputs.len(), _names, |_| Ok(dt.clone()))
        },
        F::AsList => Ok(List(Box::new(common(inputs, |_, _| Ok(()))?))),
        F::ConcatExpr(_) => common(inputs, |_, _| Ok(())),
        F::MinHorizontal | F::MaxHorizontal => common(inputs, |dt, index| {
            if inputs.len() == 1
                || numeric_or_null(dt)
                || dt.is_temporal()
                || matches!(dt, String | Binary)
            {
                Ok(())
            } else {
                Err(unsupported("horizontal ordering domain is not modeled").operand(index))
            }
        }),
        F::SumHorizontal { .. } => Ok(sum_output_dtype(&numeric_common(inputs, false)?)),
        F::MeanHorizontal { .. } => {
            let dt = numeric_common(inputs, true)?;
            match dt {
                Float16 | Float32 => Ok(dt),
                #[cfg(feature = "dtype-decimal")]
                Decimal(..) if inputs.len() == 1 => Ok(dt),
                Null if inputs.len() > 1 => {
                    Err(unsupported("null-only multi-input mean is not modeled"))
                },
                _ => Ok(Float64),
            }
        },
        _ => Err(unsupported("not a supported horizontal function")),
    }
}

fn dtype(operand: &Operand, index: usize) -> Result<DataType, Diagnostic> {
    match operand {
        Operand::Typed(dt) => Ok(dt.clone()),
        Operand::IntLiteral(v) => {
            let dt = materialize_dyn_int(*v).dtype();
            if dt.is_null() {
                Err(unsupported("integer literal width is not enabled").operand(index))
            } else {
                Ok(dt)
            }
        },
    }
}

fn common(
    inputs: &[Operand],
    check: impl Fn(&DataType, usize) -> Result<(), Diagnostic>,
) -> Result<DataType, Diagnostic> {
    let mut result = DataType::Null;
    for (i, operand) in inputs.iter().enumerate() {
        if inputs.len() > 1 && matches!(operand, Operand::IntLiteral(_)) {
            return Err(unsupported("horizontal literal coercion is not modeled").operand(i));
        }
        let next = dtype(operand, i)?;
        check(&next, i)?;
        result = join_types(result, next)
            .ok_or_else(|| unsupported("horizontal dtype combination is not modeled").operand(i))?;
    }
    Ok(result)
}

fn join_types(a: DataType, b: DataType) -> Option<DataType> {
    use DataType::*;
    if a == b || b.is_null() {
        return Some(a);
    }
    if a.is_null() {
        return Some(b);
    }
    if (a.is_signed_integer() && b.is_signed_integer())
        || (a.is_unsigned_integer() && b.is_unsigned_integer())
        || (a.is_float() && b.is_float())
    {
        return Some(if a.byte_width()? >= b.byte_width()? {
            a
        } else {
            b
        });
    }
    match (&a, &b) {
        #[cfg(feature = "dtype-decimal")]
        (Decimal(p, s), Decimal(q, t)) => {
            let scale = *s.max(t);
            let integer_digits = (p - s).max(q - t);
            Some(Decimal(
                (integer_digits + scale).min(DEC128_MAX_PREC),
                scale,
            ))
        },
        (Float32, Int8 | Int16 | UInt8 | UInt16) | (Int8 | Int16 | UInt8 | UInt16, Float32) => {
            Some(Float32)
        },
        (Float32 | Float64, dt) | (dt, Float32 | Float64) if dt.is_integer() => Some(Float64),
        _ => None,
    }
}

fn numeric_or_null(dt: &DataType) -> bool {
    dt.is_numeric() || dt.is_bool() || dt.is_null()
}

fn numeric_common(inputs: &[Operand], is_mean: bool) -> Result<DataType, Diagnostic> {
    common(inputs, |dt, index| {
        if numeric_or_null(dt) {
            Ok(())
        } else if is_mean {
            Err(invalid("horizontal mean requires numeric or Boolean operands").operand(index))
        } else {
            Err(unsupported("horizontal sum domain is not modeled").operand(index))
        }
    })
}

#[cfg(feature = "dtype-struct")]
fn named_fields(
    n: usize,
    names: &[Option<PlSmallStr>],
    field_dtype: impl Fn(usize) -> Result<DataType, Diagnostic>,
) -> Result<DataType, Diagnostic> {
    if names.len() != n {
        return Err(malformed("struct names do not match operands"));
    }
    let mut seen = PlIndexSet::default();
    let mut fields = Vec::with_capacity(n);
    for (i, name) in names.iter().enumerate() {
        let name = name
            .as_ref()
            .ok_or_else(|| unsupported("original field name is unknown").operand(i))?;
        if !seen.insert(name.as_str()) {
            return Err(invalid("duplicate struct field name").operand(i));
        }
        fields.push(Field::new(name.clone(), field_dtype(i)?));
    }
    Ok(DataType::Struct(fields))
}
