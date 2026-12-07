use polars_core::prelude::{DataType, IDX_DTYPE, TimeUnit};
use polars_dtype_spec::{Diagnostic, Operand, Operation, invalid, malformed, resolve, unsupported};
use serde_json::{Value, json};

use crate::prelude::ListFunction;

pub(super) fn infer(f: &ListFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use ListFunction as L;

    match f {
        L::Concat if inputs.is_empty() => return Err(malformed("expected at least one operand")),
        L::Concat if inputs.len() != 2 => {
            return Err(unsupported("only binary concat_list covered"));
        },
        L::Concat => return resolve(Operation::ConcatList, inputs),
        L::Get(_) => return resolve(Operation::ListGet, inputs),
        #[cfg(feature = "is_in")]
        L::Contains { .. } => return resolve(Operation::ListContains, inputs),
        #[cfg(feature = "dtype-array")]
        L::ToArray(width) => return resolve(Operation::ListToArray { width: *width }, inputs),
        _ => {},
    }

    let Some((list, args)) = inputs.split_first() else {
        return Err(malformed("expected a list operand"));
    };
    let Operand::Typed(dt) = list else {
        return Err(invalid("expected a list operand").operand(0));
    };
    let DataType::List(inner) = dt else {
        return Err(invalid("expected a list operand").operand(0));
    };
    infer_list(f, dt, inner, args)
}

fn infer_list(
    f: &ListFunction,
    list: &DataType,
    inner: &DataType,
    args: &[Operand],
) -> Result<DataType, Diagnostic> {
    use DataType::*;
    use ListFunction as L;

    let ordered = inner.is_numeric()
        || inner.is_temporal()
        || inner.is_enum()
        || inner.is_categorical()
        || matches!(inner, Boolean | String | Binary);
    let integral = |arg: &Operand| match arg {
        Operand::IntLiteral(_) => true,
        Operand::Typed(dt) => dt.is_integer() || dt.is_null(),
    };
    let gap = || {
        Err(unsupported(
            "operand combination outside covered list rules",
        ))
    };

    match (f, args) {
        (L::Length, []) => Ok(IDX_DTYPE),
        #[cfg(feature = "list_drop_nulls")]
        (L::DropNulls, []) => Ok(list.clone()),
        (L::Slice, [offset, length]) if integral(offset) && integral(length) => Ok(list.clone()),
        (L::Shift, [periods]) if integral(periods) => Ok(list.clone()),
        #[cfg(feature = "list_gather")]
        (L::Gather(_), [Operand::Typed(List(indices))]) if indices.is_integer() => Ok(list.clone()),
        #[cfg(feature = "list_gather")]
        (L::GatherEvery, [n, offset]) if integral(n) && integral(offset) => Ok(list.clone()),
        #[cfg(feature = "list_sample")]
        (L::Sample { is_fraction, .. }, [arg]) => {
            let covered = if *is_fraction {
                matches!(
                    arg,
                    Operand::IntLiteral(_) | Operand::Typed(Float32 | Float64 | Null)
                )
            } else {
                integral(arg)
            };
            if covered { Ok(list.clone()) } else { gap() }
        },
        #[cfg(feature = "list_count")]
        (L::CountMatches, [Operand::Typed(needle)])
            if (inner.is_primitive_numeric() || matches!(inner, Boolean | String | Binary))
                && (needle == inner || needle.is_null()) =>
        {
            Ok(IDX_DTYPE)
        },
        (L::Max | L::Min, []) if ordered || inner.is_null() => Ok(inner.clone()),
        (L::ArgMin | L::ArgMax, []) if ordered || inner.is_null() => Ok(IDX_DTYPE),
        (L::Sort(_), []) if ordered => Ok(list.clone()),
        (L::Sum, []) if inner.is_numeric() || matches!(inner, Null | Boolean | Duration(_)) => {
            super::aggregate::sum_dtype(inner)
        },
        (L::Sum, []) => gap(),
        (L::Mean, []) if inner.is_bool() => Ok(Float64),
        (L::Mean | L::Median, []) => match inner {
            Float16 | Float32 => Ok(inner.clone()),
            Date => Ok(Datetime(TimeUnit::Microseconds, None)),
            Datetime(..) | Duration(_) | Time => Ok(inner.clone()),
            Decimal(..) | Float64 | Null => Ok(Float64),
            dt if dt.is_integer() => Ok(Float64),
            _ => gap(),
        },
        (L::Std(_) | L::Var(_), []) => match inner {
            Float16 | Float32 => Ok(inner.clone()),
            Decimal(..) | Float64 => Ok(Float64),
            dt if dt.is_integer() => Ok(Float64),
            _ => gap(),
        },
        #[cfg(feature = "diff")]
        (L::Diff { .. }, []) => {
            let out = match inner {
                UInt8 => Int16,
                UInt16 => Int32,
                UInt32 | UInt64 => Int64,
                Date => Duration(TimeUnit::Microseconds),
                Datetime(unit, _) => Duration(*unit),
                Time => Duration(TimeUnit::Nanoseconds),
                Int8 | Int16 | Int32 | Int64 | Int128 | Float32 | Float64 | Duration(_) => {
                    inner.clone()
                },
                _ => return gap(),
            };
            Ok(List(Box::new(out)))
        },
        #[cfg(feature = "list_sets")]
        (L::SetOperation(_), [Operand::Typed(other)])
            if list == other
                && (inner.is_primitive_numeric() || matches!(inner, String | Binary)) =>
        {
            Ok(list.clone())
        },
        (L::Join(_), [Operand::Typed(String)]) if matches!(inner, String) => Ok(String),
        (L::Join(_), [_]) if !matches!(inner, String) => {
            Err(invalid("list.join requires string elements").operand(0))
        },
        #[cfg(feature = "list_to_struct")]
        (L::ToStruct(names), []) => {
            super::check_field_names(names)?;
            Ok(Struct(
                names
                    .iter()
                    .map(|name| polars_core::prelude::Field::new(name.clone(), inner.clone()))
                    .collect(),
            ))
        },
        #[cfg(feature = "dtype-map")]
        (L::ToMap, []) => inner
            .map_from_named_entries_dtype()
            .map_err(|_| invalid("list.to_map requires valid named map entries").operand(0)),

        (L::Slice, [_, _])
        | (L::Shift | L::Join(_), [_])
        | (L::Min | L::Max | L::ArgMin | L::ArgMax | L::Sort(_), []) => gap(),
        #[cfg(feature = "list_gather")]
        (L::Gather(_), [_]) | (L::GatherEvery, [_, _]) => gap(),
        #[cfg(feature = "list_count")]
        (L::CountMatches, [_]) => gap(),
        #[cfg(feature = "list_sets")]
        (L::SetOperation(_), [_]) => gap(),
        (L::Concat | L::Get(_), _) => unreachable!(),
        #[cfg(feature = "is_in")]
        (L::Contains { .. }, _) => unreachable!(),
        #[cfg(feature = "dtype-array")]
        (L::ToArray(_), _) => unreachable!(),
        (
            L::Slice
            | L::Shift
            | L::Sum
            | L::Length
            | L::Max
            | L::Min
            | L::Mean
            | L::Median
            | L::Std(_)
            | L::Var(_)
            | L::ArgMin
            | L::ArgMax
            | L::Sort(_)
            | L::Join(_),
            _,
        ) => Err(malformed("wrong number of list operands")),
        #[cfg(feature = "list_drop_nulls")]
        (L::DropNulls, _) => Err(malformed("wrong number of list operands")),
        #[cfg(feature = "list_sample")]
        (L::Sample { .. }, _) => Err(malformed("wrong number of list operands")),
        #[cfg(feature = "list_gather")]
        (L::Gather(_) | L::GatherEvery, _) => Err(malformed("wrong number of list operands")),
        #[cfg(feature = "list_count")]
        (L::CountMatches, _) => Err(malformed("wrong number of list operands")),
        #[cfg(feature = "diff")]
        (L::Diff { .. }, _) => Err(malformed("wrong number of list operands")),
        #[cfg(feature = "list_sets")]
        (L::SetOperation(_), _) => Err(malformed("wrong number of list operands")),
        #[cfg(feature = "list_to_struct")]
        (L::ToStruct(_), _) => Err(malformed("wrong number of list operands")),
        #[cfg(feature = "dtype-map")]
        (L::ToMap, _) => Err(malformed("wrong number of list operands")),
    }
}

pub(super) fn parameters(f: &ListFunction) -> Value {
    use ListFunction::*;

    match f {
        Get(null_on_oob) => json!({"null_on_oob": null_on_oob}),
        #[cfg(feature = "list_gather")]
        Gather(null_on_oob) => json!({"null_on_oob": null_on_oob}),
        #[cfg(feature = "is_in")]
        Contains { nulls_equal } => json!({"nulls_equal": nulls_equal}),
        #[cfg(feature = "list_sample")]
        Sample {
            is_fraction,
            with_replacement,
            shuffle,
            seed,
        } => json!({
            "is_fraction": is_fraction,
            "with_replacement": with_replacement,
            "shuffle": shuffle,
            "seed": seed,
        }),
        Std(ddof) | Var(ddof) => json!({"ddof": ddof}),
        #[cfg(feature = "diff")]
        Diff { n, null_behavior } => {
            json!({"n": n, "null_behavior": format!("{null_behavior:?}")})
        },
        Sort(options) => json!({
            "descending": options.descending,
            "nulls_last": options.nulls_last,
            "maintain_order": options.maintain_order,
            "multithreaded": options.multithreaded,
            "limit": options.limit,
        }),
        #[cfg(feature = "list_sets")]
        SetOperation(op) => json!({"set_operation": op.to_string()}),
        Join(ignore_nulls) => json!({"ignore_nulls": ignore_nulls}),
        #[cfg(feature = "dtype-array")]
        ToArray(width) => json!({"width": width}),
        #[cfg(feature = "list_to_struct")]
        ToStruct(names) => {
            json!({"fields": names.iter().map(|name| name.as_str()).collect::<Vec<_>>()})
        },
        _ => json!({}),
    }
}
