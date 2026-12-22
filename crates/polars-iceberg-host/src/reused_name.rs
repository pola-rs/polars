//! Workaround for reused column names (#30689, apache/iceberg-python#4318): they can move to
//! another field in the name mapping. Files without field IDs are then read as one
//! column, while their statistics describe another. Existing tables keep such mappings
//! after the upstream fix.
use std::fmt;

use polars_utils::aliases::{InitHashMaps, PlHashMap, PlHashSet};
use serde::Deserialize;
use serde::de::IgnoredAny;

use crate::name_mapping::{MappedField, Object};

/// Set to `1` to use the statistics of tables with a [`ReusedName`].
const ALLOW_VAR: &str = "POLARS_ICEBERG_ALLOW_REUSED_NAMES";

/// A name that the name mapping assigns to another field than a schema of the table.
#[derive(Debug, PartialEq)]
pub struct ReusedName {
    name: String,
    mapped_id: i64,
    schema_id: i64,
}

impl fmt::Display for ReusedName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let Self {
            name,
            mapped_id,
            schema_id,
        } = self;
        write!(
            f,
            "the table's name mapping assigns the name '{name}' to field {mapped_id}, but one of \
            its schemas to field {schema_id}: file statistics can be those of another column \
            (#30689)\n\
            hint: check that the columns hold the right values, rewrite all data files, and \
            remove the table property 'schema.name-mapping.default' once no snapshot or branch \
            you keep needs it. To avoid this, don't reuse the name of a renamed or dropped column\n\
            hint: set {ALLOW_VAR}=1 to use the statistics if you know that they are right, such \
            as after a rewrite"
        )
    }
}

/// Looks for a [`ReusedName`] in a table with the name mapping `mapping`, given all its `schemas`
/// (all JSON). Only for a field that `read_schema` still has: the statistics of others are not
/// used. `None` also if they can't be read, and if the environment allows reused names.
pub fn find_reused_name<'a>(
    mapping: &str,
    schemas: impl IntoIterator<Item = &'a str>,
    read_schema: &str,
) -> Option<ReusedName> {
    if std::env::var(ALLOW_VAR).is_ok_and(|v| v == "1") {
        return None;
    }
    let mapping: Vec<Object<MappedField>> = parse(mapping)?;
    let mut mapped = PlHashMap::new();
    add_names(&mapping, None, &mut mapped);
    let mut read_ids = PlHashSet::new();
    add_ids(&parse(read_schema)?, &mut read_ids);
    (schemas.into_iter()).find_map(|schema| find_in_type(&parse(schema)?, None, &mapped, &read_ids))
}

/// Without the recursion limit of `serde_json`, which nested columns can exceed.
fn parse<'de, T: Deserialize<'de>>(json: &'de str) -> Option<T> {
    let mut deserializer = serde_json::Deserializer::from_str(json);
    deserializer.disable_recursion_limit();
    T::deserialize(serde_stacker::Deserializer::new(&mut deserializer)).ok()
}

/// Field IDs by the ID of the parent, `None` for a column, and the name.
type MappedIds<'a> = PlHashMap<(Option<i64>, &'a str), i64>;

fn add_names<'a>(fields: &'a [Object<MappedField>], parent: Option<i64>, out: &mut MappedIds<'a>) {
    for Object(field) in fields {
        // Without an ID it is not in the schema, nor are its children.
        if let Some(id) = field.field_id.map(i64::from) {
            out.extend(field.names.iter().map(|name| ((parent, name.as_str()), id)));
            add_names(field.fields.as_deref().unwrap_or_default(), Some(id), out);
        }
    }
}

fn add_ids(ty: &Type, out: &mut PlHashSet<i64>) {
    if let Type::Struct { fields } = ty {
        for field in fields {
            out.insert(field.id);
            add_ids(&field.ty, out);
        }
    }
}

fn find_in_type(
    ty: &Type,
    parent: Option<i64>,
    mapped: &MappedIds,
    read_ids: &PlHashSet<i64>,
) -> Option<ReusedName> {
    let Type::Struct { fields } = ty else {
        return None;
    };
    fields
        .iter()
        .find_map(|field| match mapped.get(&(parent, field.name.as_str())) {
            Some(&mapped_id) if mapped_id != field.id && read_ids.contains(&field.id) => {
                Some(ReusedName {
                    name: field.name.clone(),
                    mapped_id,
                    schema_id: field.id,
                })
            },
            _ => find_in_type(&field.ty, Some(field.id), mapped, read_ids),
        })
}

#[derive(Deserialize)]
struct Field {
    id: i64,
    name: String,
    #[serde(rename = "type")]
    ty: Type,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Type {
    /// Also a schema.
    Struct { fields: Vec<Field> },
    /// Statistics of fields in lists and maps are not used.
    Other(IgnoredAny),
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reused_names() {
        let schema = |fields: &str| format!(r#"{{"type": "struct", "fields": [{fields}]}}"#);
        let long =
            |id: i64, name: &str| format!(r#"{{"id": {id}, "name": "{name}", "type": "long"}}"#);
        let find = |mapping: &str, schemas: &[String]| {
            find_reused_name(
                mapping,
                schemas.iter().map(|s| s.as_str()),
                schemas.last().unwrap(),
            )
            .map(|r| (r.name, r.mapped_id, r.schema_id))
        };

        let names = r#"[{"field-id": 1, "names": ["b"]}, {"field-id": 2, "names": ["a"]}]"#;
        let now = schema(&[long(1, "b"), long(2, "a")].join(","));
        assert_eq!(find(names, std::slice::from_ref(&now)), None);
        assert_eq!(
            find(names, &[schema(&long(1, "a")), now]),
            Some(("a".into(), 2, 1))
        );

        // In a struct, next to a column with the same name.
        let names = r#"[{"field-id": 1, "names": ["a"]}, {"field-id": 2, "names": ["s"], "fields": [
            {"field-id": 4, "names": ["a"]}]}]"#;
        let nested = |id| {
            let s = schema(&long(id, "a"));
            schema(&format!(
                r#"{}, {{"id": 2, "name": "s", "type": {s}}}"#,
                long(1, "a")
            ))
        };
        assert_eq!(find(names, &[nested(4)]), None);
        assert_eq!(find(names, &[nested(3)]), Some(("a".into(), 4, 3)));
    }
}
