//! Workaround for reused column names (#30689).
//!
//! **Why:** files without field IDs are read by name, with the name mapping of the table. If a
//! column gets the name that another one had, the mapping moves the name to it
//! (apache/iceberg-python#4318, and Iceberg Java does the same). The rows of older files then belong
//! to the new column, but their statistics and partition values still belong to the old one.
//! Filters lose rows, and min, max and null count are wrong.
//!
//! **Where:** only if a name was reused and files were registered instead of written as Iceberg:
//! - known: `add_files` of PyIceberg;
//! - assumed from their source: `add_files`, `migrate` and `snapshot` of Spark, `migrate` of Trino.
//!
//! Files written as Iceberg have field IDs and are right. The metadata does not tell which files
//! have them, so such columns are slower to filter there too, if the table has a name mapping.
//!
//! **Not found:** names in a mapping edited by hand, or whose old schemas were all removed.
//!
//! **Remove** once the metadata tells which files have no field IDs, or once tables with a moved
//! name need no support. A fix of the mapping is not enough: existing tables keep theirs.
use std::fmt;

use polars_io_ext_ffi::iceberg_v1;
use polars_utils::aliases::{InitHashMaps, PlHashMap, PlHashSet};
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::Value;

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

/// At least one.
#[derive(Debug, PartialEq)]
pub struct ReusedNames(Vec<ReusedName>);

impl ReusedNames {
    /// The fields whose statistics and partition values can be those of another column.
    pub fn field_ids(&self) -> impl Iterator<Item = i64> {
        self.0
            .iter()
            .flat_map(|name| [name.mapped_id, name.schema_id])
    }
}

/// The columns whose statistics are not used, because of reused names.
pub(crate) struct Untrusted {
    pub(crate) reason: ReusedNames,
    /// `None`: all.
    columns: Option<PlHashSet<String>>,
}

impl Untrusted {
    /// `read_schema` is `None` if it is not known, or if schemas of the table were removed: they
    /// can have had other fields with the name.
    pub(crate) fn new(reason: ReusedNames, read_schema: Option<&str>) -> Self {
        let ids: PlHashSet<i64> = reason.field_ids().collect();
        let columns = match read_schema.and_then(parse) {
            Some(Type::Struct { fields }) => Some(
                (fields.into_iter())
                    .filter(|field| has_id(field, &ids))
                    .map(|field| field.name)
                    .collect(),
            ),
            _ => None,
        };
        Self { reason, columns }
    }

    /// Leaves out the filters and statistics of these columns.
    pub(crate) fn remove_from(&self, request: &mut iceberg_v1::Request) {
        let filter = request.row_filter.take();
        let has_statistics = filter.is_some()
            | request.filter_columns.is_some()
            | request.statistics_columns.is_some();
        request.row_filter = filter
            .and_then(|filter| serde_json::from_str(&filter).ok())
            .map(|filter| self.filter(filter).to_string());
        let columns = [&mut request.filter_columns, &mut request.statistics_columns];
        for columns in columns.into_iter().flatten() {
            columns.retain(|column| !self.has(column));
        }
        if request.verbose && has_statistics {
            let reason = &self.reason;
            let columns = match &self.columns {
                Some(columns) => format!("of columns {columns:?}"),
                None => "of any column".to_owned(),
            };
            eprintln!(
                "iceberg: not using the file statistics {columns}, more files may be read: {reason}"
            );
        }
    }

    fn has(&self, column: &str) -> bool {
        (self.columns.as_ref()).is_none_or(|columns| columns.contains(column))
    }

    /// The part of `filter`, an Iceberg expression of [`crate::pruning_filter`], on other columns.
    fn filter(&self, filter: Value) -> Value {
        let Value::Object(mut expr) = filter else {
            return filter;
        };
        for side in ["left", "right"] {
            if let Some(term) = expr.remove(side) {
                expr.insert(side.to_owned(), self.filter(term));
            }
        }
        match expr.get("term").and_then(Value::as_str) {
            // The name of a column has no dot there.
            Some(term) if self.has(term.split('.').next().unwrap()) => Value::Bool(true),
            _ => Value::Object(expr),
        }
    }
}

fn has_id(field: &Field, ids: &PlHashSet<i64>) -> bool {
    ids.contains(&field.id)
        || matches!(&field.ty, Type::Struct { fields } if fields.iter().any(|f| has_id(f, ids)))
}

impl fmt::Display for ReusedNames {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let ReusedName {
            name,
            mapped_id,
            schema_id,
        } = &self.0[0];
        write!(
            f,
            "the table's name mapping assigns the name '{name}' to field {mapped_id}, but one of \
            its schemas to field {schema_id}: their file statistics can be those of another column \
            (#30689)\n\
            hint: check that the columns hold the right values, rewrite all data files, and \
            remove the table property 'schema.name-mapping.default' once no snapshot or branch \
            you keep needs it. To avoid this, don't reuse the name of a renamed or dropped column\n\
            hint: set {ALLOW_VAR}=1 to use the statistics if you know that they are right, such \
            as after a rewrite"
        )
    }
}

/// The reused names that can affect a field of `read_schema`, if it is known. `schemas` are all of
/// the table. `None` also if the JSON can't be read, and if the environment allows reused names.
pub fn find_reused_names<'a>(
    mapping: &str,
    schemas: impl IntoIterator<Item = &'a str>,
    read_schema: Option<&str>,
) -> Option<ReusedNames> {
    if std::env::var(ALLOW_VAR).is_ok_and(|v| v == "1") {
        return None;
    }
    let mapping: Vec<Object<MappedField>> = parse(mapping)?;
    let mut mapped = PlHashMap::new();
    add_names(&mapping, None, &mut mapped);
    let read_schema: Option<Type> = match read_schema {
        Some(schema) => Some(parse(schema)?),
        None => None,
    };
    let mut read_names = PlHashMap::new();
    if let Some(schema) = &read_schema {
        add_field_names(schema, &mut read_names);
    }
    let is_read = |id: i64| read_schema.is_none() || read_names.contains_key(&id);
    let schemas: Vec<Type> = schemas.into_iter().filter_map(parse).collect();
    let mut names = PlHashMap::new();
    schemas.iter().for_each(|s| add_field_names(s, &mut names));
    // A file has statistics for `id`, and for `mapped_id` if that had another name before.
    let affects = |id: i64, mapped_id: i64| {
        is_read(id)
            || is_read(mapped_id) && names.get(&mapped_id).is_some_and(|names| names.len() > 1)
    };
    let mut out = vec![];
    for schema in &schemas {
        find_in_type(schema, None, &mapped, &affects, &mut out);
    }
    (!out.is_empty()).then_some(ReusedNames(out))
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

/// All names per field ID.
fn add_field_names<'a>(ty: &'a Type, out: &mut PlHashMap<i64, PlHashSet<&'a str>>) {
    if let Type::Struct { fields } = ty {
        for field in fields {
            out.entry(field.id).or_default().insert(&field.name);
            add_field_names(&field.ty, out);
        }
    }
}

fn find_in_type(
    ty: &Type,
    parent: Option<i64>,
    mapped: &MappedIds,
    affects: &impl Fn(i64, i64) -> bool,
    out: &mut Vec<ReusedName>,
) {
    let Type::Struct { fields } = ty else {
        return;
    };
    for field in fields {
        match mapped.get(&(parent, field.name.as_str())) {
            Some(&mapped_id) if mapped_id != field.id && affects(field.id, mapped_id) => {
                let reused = ReusedName {
                    name: field.name.clone(),
                    mapped_id,
                    schema_id: field.id,
                };
                if !out.contains(&reused) {
                    out.push(reused);
                }
            },
            _ => find_in_type(&field.ty, Some(field.id), mapped, affects, out),
        }
    }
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
            let read_schema = schemas.last().unwrap();
            find_reused_names(
                mapping,
                schemas.iter().map(|s| s.as_str()),
                Some(read_schema),
            )
            .map(|ReusedNames(names)| {
                assert_eq!(names.len(), 1);
                let name = names.into_iter().next().unwrap();
                (name.name, name.mapped_id, name.schema_id)
            })
        };

        let names = r#"[{"field-id": 1, "names": ["b"]}, {"field-id": 2, "names": ["a"]}]"#;
        let now = schema(&[long(1, "b"), long(2, "a")].join(","));
        assert_eq!(find(names, std::slice::from_ref(&now)), None);
        assert_eq!(
            find(names, &[schema(&long(1, "a")), now]),
            Some(("a".into(), 2, 1))
        );

        // `a` is dropped. Then `b` gets its name, or a new column.
        let names = r#"[{"field-id": 2, "names": ["b", "a"]}]"#;
        let both = schema(&[long(1, "a"), long(2, "b")].join(","));
        let b = schema(&long(2, "b"));
        let renamed = schema(&long(2, "a"));
        assert_eq!(
            find(names, &[both.clone(), b.clone(), renamed]),
            Some(("a".into(), 2, 1))
        );
        let names = r#"[{"field-id": 2, "names": ["b"]}, {"field-id": 3, "names": ["a"]}]"#;
        let added = schema(&[long(2, "b"), long(3, "a")].join(","));
        assert_eq!(find(names, &[both, b, added]), None);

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
