use polars_core::prelude::row_encode::rows_dtype;
use polars_core::prelude::{DataType, IdxSize, Schema};
#[cfg(feature = "dtype-struct")]
use polars_core::prelude::{Field, PlIndexSet};
use polars_core::utils::materialize_dyn_int;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported, validate_concrete};
use serde_json::{Value, json};

use super::name_binding::{MAX_METADATA, MAX_OUTPUTS, bound_metadata};
use super::{Binding, Node, child, describe, representation_node};
use crate::constants::{POLARS_ELEMENT, POLARS_STRUCTFIELDS};
use crate::dsl::{
    ArrayDataTypeFunction, DataTypeExpr, DataTypeFunction, DataTypeSelector, Expr,
    FunctionExpr as F, Selector, StructDataTypeFunction,
};
use crate::plans::{RowEncodingOutputType, RowEncodingVariant};

/// Bind the wildcard as ordered inputs to one row encoder, not as output expansion.
pub(super) fn observe_row_wildcard(root: &Expr, schema: &Schema) -> Option<Node> {
    let Expr::Function {
        input,
        function:
            function @ F::RowEncode {
                variant:
                    RowEncodingVariant::Ordered {
                        descending,
                        nulls_last,
                    },
                output: RowEncodingOutputType::AlwaysBinaryOffset,
                encode_nulls,
                ..
            },
    } = root
    else {
        return None;
    };
    if !matches!(input.as_slice(), [Expr::Selector(Selector::Wildcard)])
        || schema.len() > MAX_OUTPUTS
        || schema.contains(POLARS_ELEMENT)
        || schema.contains(POLARS_STRUCTFIELDS)
        || [descending, nulls_last, encode_nulls]
            .into_iter()
            .flatten()
            .any(|flags| flags.len() > MAX_OUTPUTS)
    {
        return None;
    }
    let first = schema.iter_names().next()?;

    let mut budget = MAX_METADATA;
    for (name, dtype) in schema.iter() {
        budget = budget.checked_sub(name.len())?;
        bound_metadata(dtype, 0, &mut budget)?;
    }

    // The function inherits the first input's name.
    let args = schema
        .iter_names()
        .map(|name| child(&Expr::Column(name.clone()), Binding::Frame(schema), 1));
    let mut node = representation_node(function, args);
    if !node.single || node.dtype().is_none() || node.name.as_ref() != Some(first) {
        return None;
    }
    node.description["input_selector"] = json!({"kind": "Wildcard"});
    Some(node)
}

pub(super) fn infer(f: &F, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use DataType::*;
    match f {
        #[cfg(feature = "row_hash")]
        F::Hash(_) => {
            builtin(&unary(inputs)?).map_err(|e| e.operand(0))?;
            Ok(UInt64)
        },
        F::Mm3Hash => {
            let dt = unary(inputs)?;
            if matches!(dt, Null | String | Binary | Date | Time | Datetime(..))
                || dt.is_integer()
                || dt.is_decimal()
            {
                builtin(&dt).map_err(|e| e.operand(0))?;
                Ok(Int32)
            } else {
                Err(invalid("dtype is not supported by Iceberg Murmur3").operand(0))
            }
        },
        F::ToPhysical => {
            let dt = unary(inputs)?;
            builtin(&dt).map_err(|e| e.operand(0))?;
            Ok(dt.to_physical())
        },
        F::RowEncode {
            variant,
            output,
            encode_nulls,
            ..
        } => {
            let dtypes = inputs
                .iter()
                .enumerate()
                .map(|(i, operand)| {
                    if matches!(operand, Operand::IntLiteral(_)) {
                        return Err(
                            unsupported("row layout of a dynamic literal is not modeled")
                                .operand(i),
                        );
                    }
                    let dt = dtype(operand).map_err(|e| e.operand(i))?;
                    builtin(&dt).map_err(|e| e.operand(i))?;
                    Ok(dt)
                })
                .collect::<Result<Vec<_>, _>>()?;
            row_dtype(&dtypes, variant, output, encode_nulls.as_deref(), true)
        },
        #[cfg(feature = "dtype-struct")]
        F::RowDecode {
            fields,
            variant,
            output,
            encode_nulls,
        } => {
            let source = unary(inputs)?;
            builtin(&source).map_err(|e| e.operand(0))?;
            let mut names = PlIndexSet::default();
            let mut dtypes = Vec::with_capacity(fields.len());
            for (name, dt) in fields {
                if !names.insert(name.as_str()) {
                    return Err(invalid("duplicate row field name").at("fields"));
                }
                dtypes.push(
                    literal(dt)
                        .map_err(|e| e.at(format!("field[{name:?}]")))?
                        .clone(),
                );
            }
            let expected = row_dtype(&dtypes, variant, output, encode_nulls.as_deref(), false)?;
            if source != expected {
                return Err(invalid("input dtype does not match the row layout").operand(0));
            }
            Ok(Struct(
                fields
                    .iter()
                    .zip(dtypes)
                    .map(|((name, _), dt)| Field::new(name.clone(), dt))
                    .collect(),
            ))
        },
        #[cfg(feature = "reinterpret")]
        F::Reinterpret(signed, target) => reinterpret(unary(inputs)?, *signed, target.as_ref()),
        #[cfg(feature = "replace")]
        F::Replace => replace(inputs, None, false),
        #[cfg(feature = "replace")]
        F::ReplaceStrict { return_dtype } => replace(inputs, return_dtype.as_ref(), true),
        F::RaiseError => match unary(inputs)? {
            String | Null => Ok(Null),
            _ => Err(unsupported("raise_error input is not a String or Null dtype").operand(0)),
        },
        _ => Err(unsupported("not a supported representation function")),
    }
}

pub(super) fn parameters(f: &F) -> Value {
    match f {
        #[cfg(feature = "row_hash")]
        F::Hash(seed) => json!({"seed": seed}),
        F::RowEncode {
            variant,
            output,
            encode_nulls,
            propagate_nulls,
        } => json!({
            "variant": variant_metadata(variant),
            "output": output_name(output),
            "encode_nulls": encode_nulls,
            "propagate_nulls": propagate_nulls,
        }),
        #[cfg(feature = "dtype-struct")]
        F::RowDecode {
            fields,
            variant,
            output,
            encode_nulls,
        } => json!({
            "fields": fields.iter().map(|(name, dt)| json!([name.as_str(), target_metadata(dt)])).collect::<Vec<_>>(),
            "variant": variant_metadata(variant),
            "output": output_name(output),
            "encode_nulls": encode_nulls,
        }),
        #[cfg(feature = "reinterpret")]
        F::Reinterpret(signed, target) => {
            json!({"signed": signed, "target": target.as_ref().map(safe_describe)})
        },
        #[cfg(feature = "replace")]
        F::ReplaceStrict { return_dtype } => {
            json!({"target": return_dtype.as_ref().map(target_metadata)})
        },
        _ => json!({}),
    }
}

pub(super) fn dtype_name(f: &DataTypeFunction) -> &'static str {
    use DataTypeFunction as D;
    match f {
        D::Display(_) => "dtype.display",
        D::Eq(..) => "dtype.eq",
        D::Matches(..) => "dtype.matches",
        D::DefaultValue { .. } => "dtype.default_value",
        D::Array(_, ArrayDataTypeFunction::Width) => "dtype.arr.width",
        D::Array(_, ArrayDataTypeFunction::Shape) => "dtype.arr.shape",
        D::Struct(_, StructDataTypeFunction::FieldNames) => "dtype.struct.field_names",
    }
}

pub(super) fn dtype_parameters(f: &DataTypeFunction) -> Value {
    use DataTypeFunction as D;
    match f {
        D::Eq(l, r) => json!({"left": target_metadata(l), "right": target_metadata(r)}),
        D::Matches(dt, selector) => {
            json!({"target": target_metadata(dt), "selector": selector_name(selector)})
        },
        D::DefaultValue {
            dt_expr,
            n,
            numeric_to_one,
            num_list_values,
        } => json!({
            "target": target_metadata(dt_expr),
            "n": n,
            "numeric_to_one": numeric_to_one,
            "num_list_values": num_list_values,
        }),
        D::Display(dt) | D::Array(dt, _) | D::Struct(dt, _) => {
            json!({"target": target_metadata(dt)})
        },
    }
}

pub(super) fn dtype_function(f: &DataTypeFunction) -> Result<DataType, Diagnostic> {
    use DataType::*;
    use DataTypeFunction as D;
    match f {
        D::Display(dt) => {
            literal(dt)?;
            Ok(String)
        },
        D::Eq(l, r) => {
            literal(l).map_err(|e| e.at("left"))?;
            literal(r).map_err(|e| e.at("right"))?;
            Ok(Boolean)
        },
        D::Matches(dt, selector) => {
            literal(dt)?;
            if selector_name(selector).is_none() {
                return Err(unsupported("dtype selector is not modeled").at("selector"));
            }
            Ok(Boolean)
        },
        D::DefaultValue { dt_expr, n, .. } => {
            IdxSize::try_from(*n)
                .map_err(|_| invalid("default value count exceeds index width").at("n"))?;
            Ok(literal(dt_expr)?.clone())
        },
        D::Array(dt, _function) => {
            let dt = literal(dt)?;
            #[cfg(feature = "dtype-array")]
            if let Array(..) = dt {
                let mut dt = dt;
                while let Array(inner, width) = dt {
                    u32::try_from(*width)
                        .map_err(|_| unsupported("array width exceeds UInt32 metadata"))?;
                    if matches!(_function, ArrayDataTypeFunction::Width) {
                        break;
                    }
                    dt = inner;
                }
                return Ok(UInt32);
            }
            let _ = dt;
            Err(invalid("expected a literal Array dtype").at("target"))
        },
        D::Struct(dt, StructDataTypeFunction::FieldNames) => {
            let dt = literal(dt)?;
            #[cfg(feature = "dtype-struct")]
            if matches!(dt, Struct(_)) {
                return Ok(String);
            }
            let _ = dt;
            Err(invalid("expected a literal Struct dtype").at("target"))
        },
    }
}

fn selector_name(selector: &DataTypeSelector) -> Option<&'static str> {
    use DataTypeSelector as S;

    use crate::dsl::{TimeUnitSet, TimeZoneSet};
    Some(match selector {
        S::Wildcard => "Wildcard",
        S::Empty => "Empty",
        S::Integer => "Integer",
        S::UnsignedInteger => "UnsignedInteger",
        S::SignedInteger => "SignedInteger",
        S::Float => "Float",
        S::Enum => "Enum",
        S::Categorical => "Categorical",
        S::Nested => "Nested",
        S::Struct => "Struct",
        S::Map => "Map",
        S::Decimal => "Decimal",
        S::Numeric => "Numeric",
        S::Temporal => "Temporal",
        S::Datetime(units, TimeZoneSet::Any) if *units == TimeUnitSet::all() => "Datetime",
        S::Duration(units) if *units == TimeUnitSet::all() => "Duration",
        S::Object => "Object",
        _ => return None,
    })
}

fn dtype(operand: &Operand) -> Result<DataType, Diagnostic> {
    match operand {
        Operand::Typed(dt) => Ok(dt.clone()),
        Operand::IntLiteral(v) => {
            let dt = materialize_dyn_int(*v).dtype();
            if dt.is_null() {
                return Err(unsupported("integer literal width is not enabled"));
            }
            Ok(dt)
        },
    }
}

fn unary(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    let [input] = inputs else {
        return Err(malformed("expected one operand"));
    };
    dtype(input).map_err(|e| e.operand(0))
}

fn builtin(dt: &DataType) -> Result<(), Diagnostic> {
    use DataType::*;
    match dt {
        List(inner) => builtin(inner).map_err(|e| e.at("element")),
        #[cfg(feature = "dtype-array")]
        Array(inner, _) => builtin(inner).map_err(|e| e.at("element")),
        #[cfg(feature = "dtype-struct")]
        Struct(fields) => fields.iter().try_for_each(|f| {
            builtin(f.dtype()).map_err(|e| e.at(format!("field[{:?}]", f.name())))
        }),
        #[cfg(feature = "dtype-categorical")]
        Categorical(..) | Enum(..) => Ok(()),
        Null | Boolean | String | Binary | BinaryOffset => Ok(()),
        Unknown(_) => Err(unsupported("unresolved dtype")),
        dt if dt.is_numeric() || dt.is_temporal() => {
            if dtype_enabled(dt) {
                Ok(())
            } else {
                Err(unsupported("representation dtype feature is disabled"))
            }
        },
        _ => Err(unsupported(
            "representation of this dtype family is not modeled",
        )),
    }
}

pub(super) fn dtype_enabled(dt: &DataType) -> bool {
    use DataType::*;
    match dt {
        Int8 => cfg!(feature = "dtype-i8"),
        Int16 => cfg!(feature = "dtype-i16"),
        Int128 => cfg!(feature = "dtype-i128"),
        UInt8 => cfg!(feature = "dtype-u8"),
        UInt16 => cfg!(feature = "dtype-u16"),
        UInt128 => cfg!(feature = "dtype-u128"),
        Float16 => cfg!(feature = "dtype-f16"),
        Date => cfg!(feature = "dtype-date"),
        Time => cfg!(feature = "dtype-time"),
        Duration(_) => cfg!(feature = "dtype-duration"),
        Datetime(..) => cfg!(feature = "dtype-datetime"),
        _ => true,
    }
}

fn literal(dt: &DataTypeExpr) -> Result<&DataType, Diagnostic> {
    let dt = dt
        .as_literal()
        .ok_or_else(|| unsupported("nonliteral dtype expression").at("target"))?;
    builtin(dt)
        .and_then(|_| validate_concrete(dt))
        .map_err(|e| e.at("target"))?;
    Ok(dt)
}

fn safe_describe(dt: &DataType) -> Value {
    if builtin(dt).is_ok() {
        describe(dt)
    } else {
        json!({"unavailable": "unmodeled dtype"})
    }
}

fn target_metadata(dt: &DataTypeExpr) -> Value {
    dt.as_literal().map_or_else(
        || json!({"unavailable": "nonliteral dtype expression"}),
        safe_describe,
    )
}

fn row_dtype(
    dtypes: &[DataType],
    variant: &RowEncodingVariant,
    output: &RowEncodingOutputType,
    encode_nulls: Option<&[bool]>,
    encode: bool,
) -> Result<DataType, Diagnostic> {
    let n = dtypes.len();
    if n == 0 {
        return Err(malformed("row layout requires at least one field"));
    }
    if encode_nulls.is_some_and(|flags| flags.len() != n) {
        return Err(invalid("row null encoding requires one flag per field").at("encode_nulls"));
    }
    let variant = match variant {
        RowEncodingVariant::Ordered {
            descending,
            nulls_last,
        } => {
            let flags = |flags: &Option<Vec<bool>>, name| match flags.as_deref() {
                None => Ok(None),
                Some([flag]) if encode => Ok(Some(vec![*flag; n])),
                Some(flags) if flags.len() == n => Ok(Some(flags.to_vec())),
                _ => Err(invalid("row ordering requires one flag per field").at(name)),
            };
            RowEncodingVariant::Ordered {
                descending: flags(descending, "descending")?,
                nulls_last: flags(nulls_last, "nulls_last")?,
            }
        },
        RowEncodingVariant::Unordered => RowEncodingVariant::Unordered,
    };
    let layout = output
        .layout(dtypes, &variant, encode_nulls)
        .map_err(|_| unsupported("row encoding layout is not supported"))?;
    Ok(rows_dtype(&layout))
}

fn variant_metadata(variant: &RowEncodingVariant) -> Value {
    match variant {
        RowEncodingVariant::Unordered => json!({"ordered": false}),
        RowEncodingVariant::Ordered {
            descending,
            nulls_last,
        } => {
            json!({"ordered": true, "descending": descending, "nulls_last": nulls_last})
        },
    }
}

fn output_name(output: &RowEncodingOutputType) -> &'static str {
    match output {
        RowEncodingOutputType::AlwaysBinaryOffset => "binary_offset",
        RowEncodingOutputType::AlwaysBinary => "binary",
        RowEncodingOutputType::Optimal => "optimal",
    }
}

#[cfg(feature = "reinterpret")]
fn reinterpret(
    source: DataType,
    signed: Option<bool>,
    target: Option<&DataType>,
) -> Result<DataType, Diagnostic> {
    use DataType::*;
    if signed.is_some() == target.is_some() {
        return Err(malformed("expected exactly one of signed or target dtype"));
    }
    if !source.is_numeric() {
        return Err(invalid("reinterpret requires a numeric dtype").operand(0));
    }
    let target = match (signed, target) {
        (Some(signed), None) => match (&source, signed) {
            (UInt8, true) => Int8,
            (UInt16, true) => Int16,
            (UInt32, true) => Int32,
            (UInt64, true) => Int64,
            (UInt128, true) => Int128,
            (Int8 | Int16 | Int32 | Int64 | Int128, false) => {
                source.numeric_to_unsigned_bit_repr().unwrap()
            },
            _ => source.clone(),
        },
        (None, Some(dt)) => {
            builtin(dt)
                .and_then(|_| validate_concrete(dt))
                .map_err(|e| e.at("target"))?;
            let same_bits = source.numeric_to_unsigned_bit_repr().is_some_and(|bits| {
                dt.numeric_to_unsigned_bit_repr()
                    .is_some_and(|target_bits| bits == target_bits)
            });
            let decimal_pair =
                source.is_decimal() && *dt == Int128 || source == Int128 && dt.is_decimal();
            if !same_bits && !decimal_pair {
                return Err(
                    invalid("reinterpret target has an incompatible representation").at("target"),
                );
            }
            dt.clone()
        },
        _ => unreachable!("checked exactly one option"),
    };
    if !dtype_enabled(&source) || !dtype_enabled(&target) {
        return Err(unsupported("reinterpret dtype feature is disabled"));
    }
    Ok(target)
}

#[cfg(feature = "replace")]
fn replace(
    inputs: &[Operand],
    target: Option<&DataTypeExpr>,
    strict: bool,
) -> Result<DataType, Diagnostic> {
    use DataType::*;
    let ([input, old, new], default) = match inputs {
        [input, old, new] => ([input, old, new], None),
        [input, old, new, default] if strict => ([input, old, new], Some(default)),
        _ => {
            return Err(malformed(
                "replace expects input, old, new, and optional strict default",
            ));
        },
    };
    let (input_dt, old_dt, new_dt) = (dtype(input)?, dtype(old)?, dtype(new)?);
    for (i, dt) in [&input_dt, &old_dt, &new_dt].into_iter().enumerate() {
        builtin(dt).map_err(|e| e.operand(i))?;
    }
    if input_dt.is_nested() {
        return Err(unsupported("nested replace keys are not modeled").operand(0));
    }
    if !replacement_cast(replacement_value(&old_dt, Some(&input_dt)), &input_dt) {
        return Err(unsupported("old values' cast to key dtype is not modeled").operand(1));
    }
    let target = if strict {
        target.map(literal).transpose()?
    } else {
        Some(&input_dt)
    };
    let new = replacement_value(&new_dt, target);
    let default_dt = default
        .map(|operand| {
            let dt = dtype(operand)?;
            builtin(&dt)?;
            Ok(dt)
        })
        .transpose()
        .map_err(|e: Diagnostic| e.operand(3))?;
    let output = match (target, default_dt.as_ref()) {
        (Some(dt), _) => dt,
        (None, None | Some(Null)) => new,
        (None, Some(default)) if *new == Null || new == default => default,
        _ => {
            return Err(unsupported(
                "replacement/default common dtype is not modeled",
            ));
        },
    };
    if !replacement_cast(new, output) {
        return Err(unsupported("new values' cast to result dtype is not modeled").operand(2));
    }
    if default_dt
        .as_ref()
        .is_some_and(|dt| !replacement_cast(dt, output))
    {
        return Err(unsupported("default cast to result dtype is not modeled").operand(3));
    }
    if strict
        && target.is_none()
        && default.is_none()
        && *output != input_dt
        && !matches!(old, Operand::IntLiteral(_))
    {
        // Without an explicit target, an empty mapping can retain the input dtype.
        return Err(unsupported(
            "strict replacement needs a known nonempty mapping to change dtype",
        ));
    }
    Ok(output.clone())
}

#[cfg(feature = "replace")]
fn replacement_value<'a>(dt: &'a DataType, target: Option<&DataType>) -> &'a DataType {
    match dt {
        DataType::List(inner) if target != Some(dt) => inner,
        _ => dt,
    }
}

#[cfg(feature = "replace")]
fn replacement_cast(from: &DataType, to: &DataType) -> bool {
    from == to || from.is_null() || (from.is_primitive_numeric() && to.is_primitive_numeric())
}
