use polars_core::prelude::DataType;
#[cfg(feature = "dtype-struct")]
use polars_core::prelude::Field;
use polars_defs::format_spec::{FormatKind, FormatSpec};
#[cfg(any(
    feature = "extract_jsonpath",
    feature = "temporal",
    feature = "string_to_integer"
))]
use polars_dtype_spec::validate_concrete;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported};
use serde_json::{Value, json};

#[cfg(any(
    feature = "extract_jsonpath",
    feature = "temporal",
    feature = "string_to_integer"
))]
use super::describe;
#[cfg(any(feature = "extract_jsonpath", feature = "temporal"))]
use crate::dsl::DataTypeExpr;
use crate::dsl::StringFunction;

pub(super) fn infer(f: &StringFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use DataType::*;
    use StringFunction as S;

    match f {
        S::Format {
            insertions, specs, ..
        } => {
            check_arity(inputs, insertions.len())?;
            if !specs.is_empty() && specs.len() != inputs.len() {
                return Err(malformed("format specifier count does not match operands"));
            }
            for (i, operand) in inputs.iter().enumerate() {
                check_format(operand, specs.get(i).and_then(|s| s.as_deref()))
                    .map_err(|e| e.operand(i))?;
            }
            Ok(String)
        },
        #[cfg(feature = "concat_str")]
        S::ConcatHorizontal { .. } | S::ConcatVertical { .. } => {
            if inputs.is_empty() {
                return Err(malformed(
                    "expected at least one string concatenation operand",
                ));
            }
            let n = if matches!(f, S::ConcatVertical { .. }) {
                1
            } else {
                inputs.len()
            };
            check_arity(inputs, n)?;
            for (i, operand) in inputs.iter().enumerate() {
                require_string_cast(operand).map_err(|e| e.operand(i))?;
            }
            Ok(String)
        },
        S::Lowercase | S::Uppercase => unary_string(inputs, String),
        #[cfg(feature = "nightly")]
        S::Titlecase => unary_string(inputs, String),
        #[cfg(feature = "string_normalize")]
        S::Normalize { .. } => unary_string(inputs, String),
        #[cfg(feature = "string_reverse")]
        S::Reverse => unary_string(inputs, String),
        #[cfg(feature = "string_encoding")]
        S::HexEncode | S::Base64Encode => unary_string(inputs, String),
        #[cfg(feature = "binary_encoding")]
        S::HexDecode(_) | S::Base64Decode(_) => unary_string(inputs, Binary),
        #[cfg(feature = "regex")]
        S::EscapeRegex => unary_string(inputs, String),
        S::LenBytes | S::LenChars => unary_string(inputs, UInt32),
        S::FromCodePoint => {
            check_arity(inputs, 1)?;
            match &inputs[0] {
                Operand::IntLiteral(_) => Ok(String),
                Operand::Typed(dt) if dt.is_integer() || dt.is_null() => Ok(String),
                _ => Err(invalid("expected an integer code point").operand(0)),
            }
        },
        S::ToCodePoint => {
            check_arity(inputs, 1)?;
            if !matches!(inputs[0], Operand::Typed(Null)) {
                require_string(&inputs[0], 0)?;
            }
            Ok(UInt32)
        },
        S::EndsWith | S::StartsWith => coerce_strings(inputs, 2, Boolean),
        #[cfg(feature = "regex")]
        S::Contains { .. } => coerce_strings(inputs, 2, Boolean),
        #[cfg(feature = "regex")]
        S::Find { .. } => coerce_strings(inputs, 2, UInt32),
        S::Extract(_) => coerce_strings(inputs, 2, String),
        #[cfg(feature = "regex")]
        S::Replace { .. } => coerce_strings(inputs, 3, String),
        S::CountMatches(_) => binary_strings(inputs, UInt32),
        S::ExtractAll | S::Split(_) => binary_strings(inputs, List(Box::new(String))),
        #[cfg(feature = "regex")]
        S::SplitRegex { .. } => binary_strings(inputs, List(Box::new(String))),
        S::StripPrefix | S::StripSuffix => binary_strings(inputs, String),
        #[cfg(feature = "extract_jsonpath")]
        S::JsonPathMatch => binary_strings(inputs, String),
        S::StripChars | S::StripCharsStart | S::StripCharsEnd => {
            string_receiver(inputs, 2)?;
            if !matches!(inputs[1], Operand::Typed(Null)) {
                require_string(&inputs[1], 1)?;
            }
            Ok(String)
        },
        #[cfg(feature = "string_pad")]
        S::PadStart { .. } | S::PadEnd { .. } | S::ZFill => {
            integer_arguments(inputs, 2)?;
            Ok(String)
        },
        S::Head | S::Tail => {
            integer_arguments(inputs, 2)?;
            Ok(String)
        },
        S::Slice => {
            integer_arguments(inputs, 3)?;
            Ok(String)
        },
        #[cfg(feature = "find_many")]
        S::ContainsAny { .. } => many_strings(inputs, 2, Boolean),
        #[cfg(feature = "find_many")]
        S::ExtractMany { .. } => many_strings(inputs, 2, List(Box::new(String))),
        #[cfg(feature = "find_many")]
        S::FindMany { .. } => many_strings(inputs, 2, List(Box::new(UInt32))),
        #[cfg(feature = "find_many")]
        S::ReplaceMany { .. } => many_strings(inputs, 3, String),
        #[cfg(feature = "dtype-struct")]
        S::SplitExact { n, .. } => {
            two_strings(inputs)?;
            split_fields(
                n.checked_add(1)
                    .ok_or_else(|| malformed("split field count overflow"))?,
            )
        },
        #[cfg(feature = "dtype-struct")]
        S::SplitN(n) => {
            two_strings(inputs)?;
            split_fields(*n)
        },
        #[cfg(feature = "extract_groups")]
        S::ExtractGroups { pat, .. } => {
            string_receiver(inputs, 1)?;
            // The DSL caches a dtype, but it is derived from the regex and not the contract.
            let regex = polars_utils::regex_cache::compile_regex(pat)
                .map_err(|_| invalid("invalid capture regex").at("pattern"))?;
            Ok(Struct(
                regex
                    .capture_names()
                    .enumerate()
                    .skip(1)
                    .map(|(i, name)| {
                        let name = name.map_or_else(|| i.to_string().into(), Into::into);
                        Field::new(name, String)
                    })
                    .collect(),
            ))
        },
        #[cfg(feature = "string_to_integer")]
        S::ToInteger { dtype, .. } => {
            integer_arguments(inputs, 2)?;
            let dtype = dtype.as_ref().unwrap_or(&Int64);
            validate_concrete(dtype).map_err(|e| e.at("target"))?;
            if !dtype.is_integer() {
                return Err(invalid("integer parsing requires an integer target").at("target"));
            }
            Ok(dtype.clone())
        },
        #[cfg(feature = "dtype-decimal")]
        S::ToDecimal { scale } => {
            use polars_compute::decimal::DEC128_MAX_PREC;
            string_receiver(inputs, 1)?;
            if *scale > DEC128_MAX_PREC {
                return Err(invalid("decimal scale exceeds maximum precision").at("scale"));
            }
            Ok(Decimal(DEC128_MAX_PREC, *scale))
        },
        #[cfg(feature = "extract_jsonpath")]
        S::JsonDecode(dtype) => {
            string_receiver(inputs, 1)?;
            let target = literal_target(dtype)?;
            json_target(target).map_err(|e| e.at("target"))?;
            Ok(target.clone())
        },
        #[cfg(feature = "temporal")]
        S::Strptime(dtype, options) => {
            string_receiver(inputs, 2)?;
            match literal_target(dtype)? {
                Date if cfg!(feature = "dtype-date") => Ok(Date),
                Time if cfg!(feature = "dtype-time") && options.exact => Ok(Time),
                Time if cfg!(feature = "dtype-time") => {
                    Err(invalid("time parsing requires an exact match"))
                },
                Datetime(unit, zone) if cfg!(feature = "dtype-datetime") => {
                    use polars_core::prelude::TimeZone;
                    require_string(&inputs[1], 1)?;
                    #[cfg(all(feature = "regex", feature = "timezones"))]
                    let offset_aware = options
                        .format
                        .as_ref()
                        .is_some_and(|format| crate::plans::TZ_AWARE_RE.is_match(format));
                    #[cfg(not(all(feature = "regex", feature = "timezones")))]
                    let offset_aware = false;
                    let zone = zone
                        .clone()
                        .or_else(|| offset_aware.then_some(TimeZone::UTC));
                    Ok(Datetime(*unit, zone))
                },
                Date | Time | Datetime(..) => Err(unsupported("temporal target feature disabled")),
                _ => Err(invalid("expected a Date, Datetime, or Time target").at("target")),
            }
        },
    }
}

pub(super) fn parameters(f: &StringFunction) -> Value {
    use StringFunction as S;
    match f {
        S::Format {
            insertions, specs, ..
        } => json!({
            "insertions": insertions.len(),
            "specs": specs.iter().map(|s| s.as_deref()).collect::<Vec<_>>(),
        }),
        #[cfg(feature = "dtype-struct")]
        S::SplitExact { n, .. } | S::SplitN(n) => json!({"n": n}),
        #[cfg(feature = "extract_groups")]
        S::ExtractGroups { pat, .. } => json!({"pattern": pat.as_str()}),
        #[cfg(feature = "string_to_integer")]
        S::ToInteger { dtype, .. } => json!({"target": dtype.as_ref().map(describe)}),
        #[cfg(feature = "dtype-decimal")]
        S::ToDecimal { scale } => json!({"scale": scale}),
        #[cfg(feature = "extract_jsonpath")]
        S::JsonDecode(dtype) => json!({"target": target_metadata(dtype)}),
        #[cfg(feature = "temporal")]
        S::Strptime(dtype, options) => json!({
            "target": target_metadata(dtype),
            "format": options.format.as_deref(),
            "exact": options.exact,
        }),
        _ => json!({}),
    }
}

fn check_arity(inputs: &[Operand], n: usize) -> Result<(), Diagnostic> {
    if inputs.len() != n {
        return Err(malformed("wrong number of string operands"));
    }
    Ok(())
}

fn require_string(operand: &Operand, index: usize) -> Result<(), Diagnostic> {
    if matches!(operand, Operand::Typed(DataType::String)) {
        Ok(())
    } else {
        Err(invalid("expected String").operand(index))
    }
}

fn string_receiver(inputs: &[Operand], n: usize) -> Result<(), Diagnostic> {
    check_arity(inputs, n)?;
    require_string(&inputs[0], 0)
}

fn unary_string(inputs: &[Operand], output: DataType) -> Result<DataType, Diagnostic> {
    string_receiver(inputs, 1)?;
    Ok(output)
}

fn binary_strings(inputs: &[Operand], output: DataType) -> Result<DataType, Diagnostic> {
    two_strings(inputs)?;
    Ok(output)
}

fn two_strings(inputs: &[Operand]) -> Result<(), Diagnostic> {
    string_receiver(inputs, 2)?;
    require_string(&inputs[1], 1)
}

fn require_string_cast(operand: &Operand) -> Result<(), Diagnostic> {
    use DataType::*;
    if matches!(operand, Operand::IntLiteral(_))
        || matches!(operand, Operand::Typed(dt) if dt.is_primitive_numeric()
            || matches!(dt, String | Boolean | Null))
    {
        Ok(())
    } else {
        Err(unsupported("string cast domain is not modeled"))
    }
}

fn coerce_strings(inputs: &[Operand], n: usize, output: DataType) -> Result<DataType, Diagnostic> {
    string_receiver(inputs, n)?;
    for (i, operand) in inputs.iter().enumerate().skip(1) {
        require_string_cast(operand).map_err(|e| e.operand(i))?;
    }
    Ok(output)
}

fn integer_arguments(inputs: &[Operand], n: usize) -> Result<(), Diagnostic> {
    use DataType::*;
    string_receiver(inputs, n)?;
    for (i, operand) in inputs.iter().enumerate().skip(1) {
        if !matches!(operand, Operand::IntLiteral(_))
            && !matches!(operand, Operand::Typed(dt) if dt.is_integer()
                || matches!(dt, String | Boolean | Null))
        {
            return Err(unsupported("integer cast domain is not modeled").operand(i));
        }
    }
    Ok(())
}

#[cfg(feature = "find_many")]
fn many_strings(inputs: &[Operand], n: usize, output: DataType) -> Result<DataType, Diagnostic> {
    use DataType::*;
    string_receiver(inputs, n)?;
    for (i, operand) in inputs.iter().enumerate().skip(1) {
        if !matches!(operand, Operand::Typed(List(dt)) if dt.as_ref() == &String) {
            return Err(invalid("expected List(String)").operand(i));
        }
    }
    Ok(output)
}

#[cfg(feature = "dtype-struct")]
fn split_fields(width: usize) -> Result<DataType, Diagnostic> {
    // Never allocate an unbounded diagnostic schema from a query's static width.
    if width > 4096 {
        return Err(unsupported("split schema exceeds shadow field budget"));
    }
    let mut fields = Vec::with_capacity(width);
    for i in 0..width {
        fields.push(Field::new(format!("field_{i}").into(), DataType::String));
    }
    Ok(DataType::Struct(fields))
}

fn check_format(operand: &Operand, spec: Option<&str>) -> Result<(), Diagnostic> {
    let Some(spec) = spec else {
        return require_string_cast(operand);
    };
    let spec = FormatSpec::parse(spec).map_err(|_| invalid("invalid format specifier"))?;
    let materialized;
    let dtype = match operand {
        Operand::Typed(dt) => dt,
        Operand::IntLiteral(v) => {
            materialized = polars_core::utils::materialize_dyn_int(*v).dtype();
            &materialized
        },
    };
    if dtype.is_null() {
        return Ok(());
    }
    match spec
        .kind(dtype)
        .map_err(|_| invalid("format specifier does not accept this dtype"))?
    {
        FormatKind::Str => require_string_cast(operand),
        FormatKind::Int | FormatKind::Float => Ok(()),
    }
}

#[cfg(any(feature = "extract_jsonpath", feature = "temporal"))]
fn target_metadata(dtype: &DataTypeExpr) -> Value {
    match dtype {
        DataTypeExpr::Literal(dt) => describe(dt),
        _ => json!({"unavailable": "nonliteral dtype expression"}),
    }
}

#[cfg(any(feature = "extract_jsonpath", feature = "temporal"))]
fn literal_target(dtype: &DataTypeExpr) -> Result<&DataType, Diagnostic> {
    let DataTypeExpr::Literal(dtype) = dtype else {
        return Err(unsupported("target dtype expression is not resolved").at("target"));
    };
    validate_concrete(dtype).map_err(|e| e.at("target"))?;
    Ok(dtype)
}

#[cfg(feature = "extract_jsonpath")]
fn json_target(dtype: &DataType) -> Result<(), Diagnostic> {
    use DataType::*;
    match dtype {
        List(inner) => json_target(inner).map_err(|e| e.at("element")),
        #[cfg(feature = "dtype-array")]
        Array(inner, _) => json_target(inner).map_err(|e| e.at("element")),
        #[cfg(feature = "dtype-struct")]
        Struct(fields) => fields.iter().try_for_each(|f| {
            json_target(f.dtype()).map_err(|e| e.at(format!("field[{:?}]", f.name())))
        }),
        Null | Boolean | String | Date | Time | Datetime(..) | Duration(_) => Ok(()),
        #[cfg(feature = "dtype-decimal")]
        Decimal(..) => Ok(()),
        dt if dt.is_primitive_numeric() => Ok(()),
        _ => Err(unsupported("JSON decode target domain is not modeled")),
    }
}
