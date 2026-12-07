use polars_core::prelude::{DataType, Field, PlIndexSet};
use polars_dtype_spec::{Diagnostic, Operand, Operation, invalid, malformed, resolve, unsupported};
use polars_utils::format_pl_smallstr;
use serde_json::{Value, json};

use crate::dsl::StructFunction;

pub(super) fn parameters(f: &StructFunction) -> Value {
    use StructFunction::*;
    match f {
        FieldByName(name) => json!({"field": name.as_str()}),
        RenameFields(names) => {
            json!({"names": names.iter().map(|n| n.as_str()).collect::<Vec<_>>()})
        },
        Drop(names, strict) => {
            json!({"names": names.iter().map(|n| n.as_str()).collect::<Vec<_>>(), "strict": strict})
        },
        PrefixFields(prefix) => json!({"prefix": prefix.as_str()}),
        SuffixFields(suffix) => json!({"suffix": suffix.as_str()}),
        #[cfg(feature = "json")]
        JsonEncode => json!({}),
        SelectFields(_) | MapFieldNames(_) => json!({}),
    }
}

pub(super) fn infer(f: &StructFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use StructFunction::*;
    let [receiver] = inputs else {
        return Err(malformed("wrong number of Struct operands"));
    };
    match f {
        FieldByName(name) => return resolve(Operation::Field(name.to_string()), inputs),
        SelectFields(_) => return Err(unsupported("struct field selector expansion")),
        MapFieldNames(_) => return Err(unsupported("struct field names supplied by a callback")),
        #[cfg(feature = "json")]
        JsonEncode => return json_encode(receiver),
        RenameFields(_) | Drop(..) | PrefixFields(_) | SuffixFields(_) => {},
    }

    let Operand::Typed(DataType::Struct(fields)) = receiver else {
        return Err(invalid("expected Struct receiver").operand(0));
    };
    let fields = match f {
        RenameFields(names) => {
            if names.len() != fields.len() {
                return Err(invalid("rename requires one name per field").at("names"));
            }
            super::check_field_names(names)?;
            fields
                .iter()
                .zip(names.iter())
                .map(|(f, name)| Field::new(name.clone(), f.dtype().clone()))
                .collect()
        },
        Drop(names, strict) => {
            if *strict {
                let present = fields.iter().map(Field::name).collect::<PlIndexSet<_>>();
                for name in names.iter() {
                    if !present.contains(name) {
                        return Err(invalid("cannot drop missing struct field")
                            .at(format!("field[{name:?}]"))
                            .at("names"));
                    }
                }
            }
            let dropped = names.iter().collect::<PlIndexSet<_>>();
            fields
                .iter()
                .filter(|f| !dropped.contains(f.name()))
                .cloned()
                .collect()
        },
        PrefixFields(prefix) => fields
            .iter()
            .map(|f| {
                Field::new(
                    format_pl_smallstr!("{prefix}{}", f.name()),
                    f.dtype().clone(),
                )
            })
            .collect(),
        SuffixFields(suffix) => fields
            .iter()
            .map(|f| {
                Field::new(
                    format_pl_smallstr!("{}{suffix}", f.name()),
                    f.dtype().clone(),
                )
            })
            .collect(),
        #[cfg(feature = "json")]
        JsonEncode => unreachable!(),
        FieldByName(_) | SelectFields(_) | MapFieldNames(_) => unreachable!(),
    };
    Ok(DataType::Struct(fields))
}

#[cfg(feature = "json")]
fn json_encode(receiver: &Operand) -> Result<DataType, Diagnostic> {
    let Operand::Typed(dtype @ DataType::Struct(_)) = receiver else {
        return Err(unsupported("JSON encoding outside Struct receivers").operand(0));
    };
    dtype
        .ensure_json_map_keys()
        .map_err(|_| invalid("JSON Map keys must be String, Categorical or Enum").operand(0))?;
    let mut binary = false;
    dtype.visit_with(|d| binary |= matches!(d, DataType::Binary | DataType::BinaryOffset));
    if binary {
        return Err(unsupported("JSON encoding of Binary metadata").operand(0));
    }
    Ok(DataType::String)
}
