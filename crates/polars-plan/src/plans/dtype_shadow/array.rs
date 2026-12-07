use polars_core::prelude::{DataType, IDX_DTYPE};
#[cfg(feature = "array_to_struct")]
use polars_core::prelude::{Field, PlSmallStr};
use polars_dtype_spec::{Diagnostic, Operand, Operation, invalid, malformed, resolve, unsupported};
use polars_utils::slice_enum::Slice;
use serde_json::{Value, json};

use crate::dsl::ArrayFunction;

pub(super) fn infer(f: &ArrayFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use ArrayFunction as F;
    use DataType::*;

    match f {
        F::Dot => return resolve(Operation::ArrayDot, inputs),
        F::Concat => return resolve(Operation::ConcatArray, inputs),
        _ => {},
    }

    let [Operand::Typed(Array(element, width)), rest @ ..] = inputs else {
        return Err(if inputs.is_empty() {
            malformed("wrong number of operands")
        } else {
            invalid("array operation requires an Array input").operand(0)
        });
    };
    let element = element.as_ref();
    let width = *width;
    let arity = |n| {
        if rest.len() == n {
            Ok(())
        } else {
            Err(malformed("wrong number of operands"))
        }
    };

    match f {
        F::Dot | F::Concat => unreachable!(),
        F::Length | F::ArgMin | F::ArgMax => {
            arity(0)?;
            Ok(IDX_DTYPE)
        },
        F::ToList => {
            arity(0)?;
            Ok(List(Box::new(element.clone())))
        },
        F::Explode(_) => {
            arity(0)?;
            Ok(element.clone())
        },
        F::Get(_) | F::Shift => {
            arity(1)?;
            match &rest[0] {
                Operand::Typed(dt) if dt.is_integer() || dt.is_null() => {},
                Operand::IntLiteral(_) => {},
                _ => return Err(unsupported("nonintegral array index or shift").operand(1)),
            }
            if matches!(f, F::Get(_)) {
                Ok(element.clone())
            } else {
                Ok(Array(Box::new(element.clone()), width))
            }
        },
        F::Sort(_) => {
            arity(0)?;
            Ok(Array(Box::new(element.clone()), width))
        },
        F::Slice(offset, length) => {
            arity(0)?;
            let magnitude = usize::try_from(length.unsigned_abs()).unwrap_or(usize::MAX);
            let length = if *length < 0 {
                width.saturating_sub(magnitude)
            } else {
                magnitude
            };
            let width = Slice::from((*offset, length)).resolve(width).len();
            Ok(Array(Box::new(element.clone()), width))
        },
        F::Min | F::Max => {
            arity(0)?;
            if !element.is_primitive_numeric() || width == 0 {
                return Err(
                    unsupported("array extrema need a nonempty primitive numeric lane").operand(0),
                );
            }
            Ok(element.clone())
        },
        F::Sum => {
            arity(0)?;
            if element.is_bool() || (width != 0 && element.is_primitive_numeric()) {
                super::aggregate::sum_dtype(element)
            } else {
                Err(unsupported("no array sum rule for this element dtype or width").operand(0))
            }
        },
        F::Mean | F::Median | F::Std(_) | F::Var(_) => {
            arity(0)?;
            if element.is_float() {
                Ok(element.clone())
            } else if element.is_integer()
                || element.is_decimal()
                || (element.is_bool() && matches!(f, F::Mean))
            {
                Ok(Float64)
            } else if element.is_duration() && matches!(f, F::Mean | F::Median) {
                Ok(element.clone())
            } else {
                Err(unsupported("no array moment rule for this element dtype").operand(0))
            }
        },
        F::Join(_) => {
            arity(1)?;
            if !element.is_string() {
                return Err(invalid("array join requires String elements").operand(0));
            }
            if !matches!(&rest[0], Operand::Typed(String)) {
                return Err(invalid("array join requires a String separator").operand(1));
            }
            Ok(String)
        },
        #[cfg(feature = "is_in")]
        F::Contains { .. } => {
            arity(1)?;
            array_contains(element, &rest[0])
        },
        #[cfg(feature = "array_count")]
        F::CountMatches => {
            arity(1)?;
            match &rest[0] {
                Operand::Typed(dt) if dt == element || dt.is_null() => Ok(IDX_DTYPE),
                Operand::IntLiteral(_) if element.is_integer() => Ok(IDX_DTYPE),
                _ => Err(unsupported("array count_matches mixed comparison domain").operand(1)),
            }
        },
        #[cfg(feature = "array_to_struct")]
        F::ToStruct { fields } => {
            arity(0)?;
            array_to_struct(width, element, fields.as_ref().map(|names| names.as_ref()))
        },
    }
}

#[cfg(feature = "is_in")]
fn array_contains(element: &DataType, needle: &Operand) -> Result<DataType, Diagnostic> {
    use DataType::*;
    let compatible = match needle {
        Operand::IntLiteral(_) => element.is_integer() || element.is_decimal() || element.is_null(),
        Operand::Typed(dt) => {
            if matches!(element, BinaryOffset) || matches!(dt, BinaryOffset) {
                return Err(unsupported("array membership has no BinaryOffset kernel"));
            }
            dt == element
                || dt.is_null()
                || element.is_null()
                || (dt.is_float() && element.is_float())
                || ((dt.is_integer() || dt.is_decimal())
                    && (element.is_integer() || element.is_decimal()))
                || (dt.is_string() && (element.is_enum() || element.is_categorical()))
                || (element.is_string() && (dt.is_enum() || dt.is_categorical()))
                || matches!((dt, element), (Duration(_), Duration(_)))
                || matches!((dt, element), (Datetime(_, a), Datetime(_, b)) if a.is_some() == b.is_some())
        },
    };
    if compatible {
        Ok(Boolean)
    } else if element.is_nested() {
        Err(unsupported("array membership with differing nested element shapes").operand(1))
    } else {
        Err(invalid("array membership requires compatible element and needle dtypes").operand(1))
    }
}

#[cfg(feature = "array_to_struct")]
fn array_to_struct(
    width: usize,
    element: &DataType,
    names: Option<&[PlSmallStr]>,
) -> Result<DataType, Diagnostic> {
    if width > 4096 {
        return Err(unsupported("array field count exceeds shadow field budget"));
    }
    if let Some(names) = names {
        if names.len() != width {
            return Err(invalid("field name count must equal the array width"));
        }
        super::check_field_names(names)?;
        Ok(DataType::Struct(
            names
                .iter()
                .map(|name| Field::new(name.clone(), element.clone()))
                .collect(),
        ))
    } else {
        Ok(DataType::Struct(
            (0..width)
                .map(|i| Field::new(format!("field_{i}").into(), element.clone()))
                .collect(),
        ))
    }
}

pub(super) fn parameters(f: &ArrayFunction) -> Value {
    use ArrayFunction as F;
    match f {
        F::Slice(offset, length) => json!({"offset": offset, "length": length}),
        F::Std(ddof) | F::Var(ddof) => json!({"ddof": ddof}),
        F::Sort(options) => json!({
            "descending": options.descending,
            "nulls_last": options.nulls_last,
            "multithreaded": options.multithreaded,
            "maintain_order": options.maintain_order,
            "limit": options.limit,
        }),
        F::Get(null_on_oob) => json!({"null_on_oob": null_on_oob}),
        F::Join(ignore_nulls) => json!({"ignore_nulls": ignore_nulls}),
        #[cfg(feature = "is_in")]
        F::Contains { nulls_equal } => json!({"nulls_equal": nulls_equal}),
        F::Explode(options) => json!({
            "empty_as_null": options.empty_as_null,
            "keep_nulls": options.keep_nulls,
        }),
        #[cfg(feature = "array_to_struct")]
        F::ToStruct { fields } => {
            let fields = fields
                .as_ref()
                .map(|names| names.iter().map(|name| name.as_str()).collect::<Vec<_>>());
            json!({"fields": fields})
        },
        _ => json!({}),
    }
}
