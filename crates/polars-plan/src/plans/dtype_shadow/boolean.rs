use polars_core::prelude::DataType;
use polars_core::utils::materialize_dyn_int;
#[cfg(any(feature = "is_between", feature = "is_close"))]
use polars_dtype_spec::unsupported;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed};
use serde_json::{Value, json};

use crate::dsl::BooleanFunction;

pub(super) fn infer(f: &BooleanFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use BooleanFunction as F;
    use DataType::*;

    let exact_arity = |n| {
        if inputs.len() == n {
            Ok(())
        } else {
            Err(malformed("wrong number of operands"))
        }
    };
    let dtype = |i: usize| match &inputs[i] {
        Operand::Typed(dt) => dt.clone(),
        Operand::IntLiteral(v) => materialize_dyn_int(*v).dtype(),
    };
    match f {
        F::IsEmpty { .. } | F::HasNulls | F::IsNull | F::IsNotNull | F::IsSorted { .. } => {
            exact_arity(1)?;
        },
        F::IsFinite | F::IsInfinite | F::IsNan | F::IsNotNan => {
            exact_arity(1)?;
            let dt = dtype(0);
            if !dt.is_primitive_numeric() && dt != Null {
                return Err(
                    invalid("classification requires a primitive number or Null").operand(0),
                );
            }
        },
        #[cfg(feature = "is_first_distinct")]
        F::IsFirstDistinct => exact_arity(1)?,
        #[cfg(feature = "is_last_distinct")]
        F::IsLastDistinct => exact_arity(1)?,
        #[cfg(feature = "is_unique")]
        F::IsUnique | F::IsDuplicated => {
            exact_arity(1)?;
            if dtype(0) == BinaryOffset {
                return Err(invalid("unique mask does not support BinaryOffset").operand(0));
            }
        },
        #[cfg(feature = "is_between")]
        F::IsBetween { .. } => {
            exact_arity(3)?;
            check_between([&dtype(0), &dtype(1), &dtype(2)])?;
        },
        #[cfg(feature = "is_in")]
        F::IsIn { .. } => {
            exact_arity(2)?;
            check_membership(&dtype(0), &dtype(1))?;
        },
        #[cfg(feature = "is_close")]
        F::IsClose { .. } => {
            exact_arity(2)?;
            let (a, b) = (dtype(0), dtype(1));
            for (i, (dt, other)) in [(&a, &b), (&b, &a)].into_iter().enumerate() {
                if dt == &Boolean && other.is_decimal() {
                    return Err(
                        unsupported("Boolean/Decimal proximity is not specified").operand(i)
                    );
                }
                if !(dt.is_numeric() || other.is_numeric() && matches!(dt, Boolean | Null)) {
                    return Err(invalid("is_close requires a numeric comparison domain").operand(i));
                }
            }
        },
        F::Any { .. } | F::All { .. } | F::AllHorizontal | F::AnyHorizontal => {
            if matches!(f, F::Any { .. } | F::All { .. }) {
                exact_arity(1)?;
            }
            for i in 0..inputs.len() {
                let dt = dtype(i);
                if !dt.is_numeric() && !matches!(dt, Boolean | Null) {
                    return Err(invalid("reduction requires Boolean-convertible input").operand(i));
                }
            }
        },
        F::Not => {
            exact_arity(1)?;
            let dt = dtype(0);
            if dt == Boolean || dt.is_integer() {
                return Ok(dt);
            }
            return Err(invalid("not requires Boolean or an integer").operand(0));
        },
    }
    Ok(Boolean)
}

#[cfg(feature = "is_between")]
fn check_between([value, low, high]: [&DataType; 3]) -> Result<(), Diagnostic> {
    use DataType::*;

    for (i, dt) in [value, low, high].into_iter().enumerate() {
        if dt.is_nested() {
            return Err(invalid("is_between requires ordered scalar operands").operand(i));
        }
    }
    let concrete = [value, low, high].into_iter().filter(|dt| !dt.is_null());
    let Some(domain) = concrete.clone().next() else {
        return Ok(());
    };
    if concrete.clone().all(|dt| dt == domain)
        || concrete.clone().all(|dt| dt.is_numeric() || dt.is_bool())
        || concrete.clone().all(|dt| matches!(dt, String | Binary))
        || concrete.clone().all(|dt| matches!(dt, Duration(_)))
    {
        return Ok(());
    }
    if let Some(Datetime(_, tz)) = concrete.clone().find(|dt| matches!(dt, Datetime(..))) {
        if concrete.clone().all(|dt| match dt {
            Date => true,
            Datetime(_, other) => other == tz,
            _ => false,
        }) {
            return Ok(());
        }
    }
    if concrete
        .clone()
        .any(|dt| dt.is_enum() || dt.is_categorical())
    {
        return Err(unsupported(
            "is_between across different categorical domains",
        ));
    }
    if concrete.clone().any(DataType::is_temporal) {
        return Err(unsupported("is_between across different temporal domains"));
    }
    Err(invalid(
        "is_between operands require a common ordering domain",
    ))
}

#[cfg(feature = "is_in")]
fn check_membership(needle: &DataType, haystack: &DataType) -> Result<(), Diagnostic> {
    use DataType::*;

    #[cfg(feature = "dtype-map")]
    if matches!(haystack, Map(..)) {
        return Err(invalid("is_in does not search map keys").operand(1));
    }
    let element = if needle.nesting_level() == haystack.nesting_level() {
        // The deprecated flat form searches the whole right column.
        haystack
    } else {
        haystack
            .inner_dtype()
            .ok_or_else(|| invalid("is_in requires a list or array of candidates").operand(1))?
    };

    if matches!(needle, BinaryOffset) || matches!(element, BinaryOffset) {
        return Err(invalid("is_in does not support BinaryOffset candidates"));
    }
    let compatible = (needle == element)
        || needle.is_null()
        || null_shape_matches(element, needle)
        || (needle.is_float() && element.is_float())
        || ((needle.is_integer() || needle.is_decimal())
            && (element.is_integer() || element.is_decimal()))
        || matches!((needle, element), (Duration(_), Duration(_)))
        || matches!((needle, element), (Datetime(_, a), Datetime(_, b)) if a.is_some() == b.is_some())
        || (needle.is_string() && (element.is_enum() || element.is_categorical()))
        || (element.is_string() && (needle.is_enum() || needle.is_categorical()));
    if compatible {
        Ok(())
    } else {
        Err(invalid(
            "is_in needle and candidate dtypes do not support exact membership",
        ))
    }
}

#[cfg(feature = "is_in")]
fn null_shape_matches(element: &DataType, needle: &DataType) -> bool {
    use DataType::*;
    match (element, needle) {
        (Null, _) => true,
        (List(e), List(n)) => null_shape_matches(e, n),
        #[cfg(feature = "dtype-array")]
        (Array(e, ew), Array(n, nw)) => ew == nw && null_shape_matches(e, n),
        #[cfg(feature = "dtype-struct")]
        (Struct(ef), Struct(nf)) => {
            ef.len() == nf.len()
                && ef
                    .iter()
                    .zip(nf)
                    .all(|(e, n)| e.name() == n.name() && null_shape_matches(e.dtype(), n.dtype()))
        },
        _ => false,
    }
}

pub(super) fn group_scalar(f: &BooleanFunction) -> bool {
    use BooleanFunction as F;
    matches!(
        f,
        F::Any { .. } | F::All { .. } | F::IsEmpty { .. } | F::HasNulls | F::IsSorted { .. }
    )
}

pub(super) fn parameters(f: &BooleanFunction) -> Value {
    use BooleanFunction as F;
    match f {
        F::Any { ignore_nulls } | F::All { ignore_nulls } | F::IsEmpty { ignore_nulls } => {
            json!({"ignore_nulls": ignore_nulls})
        },
        #[cfg(feature = "is_between")]
        F::IsBetween { closed } => json!({"closed": <&'static str>::from(*closed)}),
        #[cfg(feature = "is_in")]
        F::IsIn { nulls_equal } => json!({"nulls_equal": nulls_equal}),
        #[cfg(feature = "is_close")]
        F::IsClose {
            abs_tol,
            rel_tol,
            nans_equal,
        } => {
            let tolerance = |value: f64| {
                if value.is_finite() {
                    json!(value)
                } else {
                    json!(value.to_string())
                }
            };
            json!({
                "abs_tol": tolerance(abs_tol.0),
                "rel_tol": tolerance(rel_tol.0),
                "nans_equal": nans_equal,
            })
        },
        F::IsSorted {
            descending,
            nulls_last,
        } => json!({"descending": descending, "nulls_last": nulls_last}),
        _ => json!({}),
    }
}
