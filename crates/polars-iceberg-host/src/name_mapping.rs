//! The names of a table's fields in data files without field IDs, from the table property
//! `schema.name-mapping.default`.
use std::borrow::Cow;
use std::fmt;
use std::io::Read;
use std::marker::PhantomData;

use polars_error::{PolarsError, PolarsResult, polars_ensure, polars_err};
use polars_utils::aliases::{PlHashMap, PlHashSet, PlIndexMap};
use polars_utils::pl_str::PlSmallStr;
use serde::de::value::MapAccessDeserializer;
use serde::de::{DeserializeOwned, IgnoredAny, MapAccess, Visitor};
use serde::{Deserialize, Deserializer};
use serde_json::Value;
use serde_json::value::RawValue;

use crate::host::MetadataFile;
use crate::reused_name::{Untrusted, find_reused_names};
use crate::version::{MetadataLogEntry, Ref, SchemaId, SnapshotEntry, SnapshotLogEntry};

/// Names by field ID.
pub type FieldNames = PlHashMap<u32, Vec<PlSmallStr>>;

/// Limit of the decompressed size of a metadata file, as in the planner.
const MAX_METADATA_BYTES: u64 = 2 << 30;

const NAME_MAPPING: &str = "schema.name-mapping.default";

/// Higher field IDs are reserved for metadata columns.
const MAX_FIELD_ID: u32 = i32::MAX as u32 - 200;

/// A struct that is a JSON object: a derived `Deserialize` also reads an array of the fields.
pub(crate) struct Object<T>(pub(crate) T);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for Object<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ObjectVisitor<T>(PhantomData<T>);

        impl<'de, T: Deserialize<'de>> Visitor<'de> for ObjectVisitor<T> {
            type Value = Object<T>;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an object")
            }

            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                T::deserialize(MapAccessDeserializer::new(map)).map(Object)
            }
        }

        deserializer.deserialize_map(ObjectVisitor(PhantomData))
    }
}

/// What the host uses of a table metadata file.
#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) struct TableMetadata {
    /// Only views have one.
    view_uuid: Option<IgnoredAny>,
    pub(crate) format_version: Option<u8>,
    pub(crate) properties: Option<serde_json::Map<String, Value>>,
    /// All schemas, past and current. Used by [`Self::reused_name`].
    pub(crate) schemas: Option<Vec<Box<RawValue>>>,
    /// The current schema. Files of format version 1 can have this one only.
    pub(crate) schema: Option<Box<RawValue>>,
    pub(crate) table_uuid: Option<String>,
    // For time travel.
    pub(crate) location: Option<String>,
    pub(crate) last_updated_ms: Option<i64>,
    pub(crate) last_column_id: Option<i32>,
    /// `-1` is none.
    pub(crate) current_snapshot_id: Option<i64>,
    pub(crate) current_schema_id: Option<i32>,
    pub(crate) snapshots: Option<Vec<SnapshotEntry>>,
    /// In the order of the file.
    pub(crate) refs: Option<PlIndexMap<String, Ref>>,
    pub(crate) metadata_log: Option<Vec<MetadataLogEntry>>,
    pub(crate) snapshot_log: Option<Vec<SnapshotLogEntry>>,
}

impl TableMetadata {
    pub(crate) fn read(file: &MetadataFile) -> PolarsResult<Self> {
        file.bytes()
            .ok_or_else(|| polars_err!(ComputeError: "the planner did not read the file"))
            .and_then(|bytes| Self::parse(bytes, MAX_METADATA_BYTES))
            .map_err(|e| e.wrap_msg(|msg| format!("{msg}: {}", file.location())))
    }

    fn parse(bytes: &[u8], limit: u64) -> PolarsResult<Self> {
        let metadata = parse_metadata(bytes, limit)?;
        check_is_table(&metadata)?;
        Ok(metadata)
    }

    /// The JSON of the name mapping. Empty is absent, as in PyIceberg.
    fn name_mapping_json(&self) -> Option<&Value> {
        (self.properties.as_ref()?.get(NAME_MAPPING)).filter(|v| !v.is_null() && *v != "")
    }

    pub(crate) fn name_mapping(&self) -> PolarsResult<Option<FieldNames>> {
        let parse = |json: &Value| match json.as_str() {
            Some(json) => parse_mapping(json),
            None => Err("not a string".to_owned()),
        };
        (self.name_mapping_json().map(parse).transpose()).map_err(
            |e| polars_err!(ComputeError: "invalid Iceberg table property '{NAME_MAPPING}': {e}"),
        )
    }

    fn all_schemas(&self) -> impl Iterator<Item = &str> {
        (self.schemas.iter().flatten().chain(&self.schema)).map(|s| s.get())
    }

    fn schema(&self, id: i32) -> Option<&str> {
        (self.all_schemas()).find(|schema| schema_id(schema) == Some(id))
    }

    /// The current schema, as JSON.
    pub(crate) fn current_schema(&self) -> Option<&str> {
        self.schema(self.current_schema_id?)
    }

    /// Workaround for reused column names (#30689). `read_schema`: the ID of the schema read, if
    /// known.
    pub(crate) fn untrusted(&self, read_schema: Option<i32>) -> Option<Untrusted> {
        let mapping = self.name_mapping_json()?.as_str()?;
        let read_schema = read_schema.and_then(|id| self.schema(id));
        let reused = find_reused_names(mapping, self.all_schemas(), read_schema)?;
        // IDs are given in order, from 0.
        let ids: PlHashSet<i32> = self.all_schemas().filter_map(schema_id).collect();
        let is_complete = ids.iter().max().is_some_and(|max| *max < ids.len() as i32);
        Some(Untrusted::new(reused, read_schema.filter(|_| is_complete)))
    }
}

fn schema_id(schema: &str) -> Option<i32> {
    serde_json::from_str::<SchemaId>(schema).ok()?.schema_id
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) struct MappedField {
    /// PyIceberg reads both spellings.
    #[serde(alias = "field_id")]
    pub(crate) field_id: Option<u32>,
    pub(crate) names: Vec<String>,
    pub(crate) fields: Option<Vec<Object<MappedField>>>,
}

/// The content of a metadata file, which can be gzip-compressed.
fn parse_metadata(bytes: &[u8], limit: u64) -> PolarsResult<TableMetadata> {
    let Object(metadata) =
        serde_json::from_slice(&decompress(bytes, limit)?).map_err(metadata_error)?;
    Ok(metadata)
}

/// The content of a metadata file as `T`.
pub(crate) fn parse_json<T: DeserializeOwned>(bytes: &[u8]) -> PolarsResult<T> {
    let Object(value) =
        serde_json::from_slice(&decompress(bytes, MAX_METADATA_BYTES)?).map_err(metadata_error)?;
    Ok(value)
}

/// Without the value that is not valid, which can be a secret.
fn metadata_error(e: serde_json::Error) -> PolarsError {
    let msg = e.to_string();
    let msg = match msg.rsplit_once(", expected ") {
        Some((_, expected)) => format!("expected {expected}"),
        None => msg,
    };
    polars_err!(ComputeError: "invalid Iceberg table metadata: {msg}")
}

fn check_is_table(metadata: &TableMetadata) -> PolarsResult<()> {
    polars_ensure!(
        metadata.view_uuid.is_none(),
        InvalidOperation: "this is the metadata file of an Iceberg view, not of a table"
    );
    Ok(())
}

/// The error for the metadata file of a view.
pub(crate) fn view_error(file: &MetadataFile) -> Option<PolarsError> {
    let metadata = parse_metadata(file.bytes()?, MAX_METADATA_BYTES).ok()?;
    let error = check_is_table(&metadata).err()?;
    Some(error.wrap_msg(|msg| format!("{msg}: {}", file.location())))
}

fn parse_mapping(json: &str) -> Result<FieldNames, String> {
    let fields: Vec<Object<MappedField>> = serde_json::from_str(json).map_err(|e| e.to_string())?;
    let mut out = FieldNames::default();
    add_fields(fields, &mut out)?;
    Ok(out)
}

/// Adds sibling fields and their children. A field without an ID is left out, its children are not.
/// Its names must differ from those of its siblings too, as in Iceberg Java.
fn add_fields(fields: Vec<Object<MappedField>>, out: &mut FieldNames) -> Result<(), String> {
    let mut field_by_name = PlHashMap::default();
    for (i, Object(field)) in fields.into_iter().enumerate() {
        for name in &field.names {
            if field_by_name
                .insert(name.clone(), i)
                .is_some_and(|j| j != i)
            {
                return Err(format!("two fields have the name '{name}'"));
            }
        }
        if let Some(id) = field.field_id {
            if id > MAX_FIELD_ID {
                return Err(format!("field ID {id} is reserved"));
            }
            let names = field.names.into_iter().map(Into::into).collect();
            if out.insert(id, names).is_some() {
                return Err(format!("field ID {id} is mapped twice"));
            }
        }
        add_fields(field.fields.unwrap_or_default(), out)?;
    }
    Ok(())
}

fn decompress(bytes: &[u8], limit: u64) -> PolarsResult<Cow<'_, [u8]>> {
    if !bytes.starts_with(&[0x1F, 0x8B]) {
        return Ok(Cow::Borrowed(bytes));
    }

    let mut out = Vec::new();
    flate2::read::MultiGzDecoder::new(bytes)
        .take(limit + 1)
        .read_to_end(&mut out)
        .map_err(|e| polars_err!(ComputeError: "cannot decompress Iceberg table metadata: {e}"))?;
    polars_ensure!(
        out.len() as u64 <= limit,
        ComputeError: "Iceberg table metadata is larger than {limit} bytes when decompressed"
    );
    Ok(Cow::Owned(out))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn metadata(mapping: &str) -> Vec<u8> {
        let mapping = serde_json::to_string(mapping).unwrap();
        // Other metadata, and a property that is not a string.
        format!(
            r#"{{"format-version": 2, "schemas": [{{"fields": []}}],
            "properties": {{"a": 1, "{NAME_MAPPING}": {mapping}}}}}"#
        )
        .into_bytes()
    }

    fn from_metadata(bytes: &[u8], limit: u64) -> PolarsResult<Option<FieldNames>> {
        TableMetadata::parse(bytes, limit)?.name_mapping()
    }

    fn parse(bytes: &[u8]) -> PolarsResult<Option<FieldNames>> {
        from_metadata(bytes, 1000)
    }

    #[test]
    fn name_mapping_of_metadata() {
        let json = metadata(
            r#"[
            {"field-id": 1, "names": ["id", "record_id"]},
            {"names": ["no_id"], "fields": [{"field-id": 3, "names": ["id"]}]},
            {"field_id": 2147483447, "names": [], "fields": null}
        ]"#,
        );
        let expected = Some(FieldNames::from_iter([
            (1, vec!["id".into(), "record_id".into()]),
            (3, vec!["id".into()]),
            (MAX_FIELD_ID, vec![]),
        ]));
        assert_eq!(parse(&json).unwrap(), expected);

        let mut gzip = flate2::write::GzEncoder::new(Vec::new(), Default::default());
        gzip.write_all(&json).unwrap();
        let gzip = gzip.finish().unwrap();
        assert_eq!(parse(&gzip).unwrap(), expected);
        assert!(from_metadata(&gzip, json.len() as u64).is_ok());
        assert!(from_metadata(&gzip, json.len() as u64 - 1).is_err());
        assert!(parse(&gzip[..gzip.len() / 2]).is_err());

        // An empty mapping is one, unlike an absent one.
        assert_eq!(parse(&metadata("[]")).unwrap(), Some(FieldNames::default()));
        assert_eq!(parse(&metadata("")).unwrap(), None);
        assert_eq!(parse(br#"{"properties": {}}"#).unwrap(), None);
        assert_eq!(parse(b"{}").unwrap(), None);
        assert!(parse(b"[null, null]").is_err());
        assert!(parse(br#"{"properties": [null]}"#).is_err());

        for invalid in [
            "{",
            r#"[{"field-id": -1, "names": []}]"#,
            r#"{"names": []}"#,
            r#"[{"field-id": 1}]"#,
            r#"[[1, ["a"], null]]"#,
            r#"[{"field-id": 2147483448, "names": ["a"]}]"#,
            r#"[{"field-id": 1, "names": ["a"]}, {"field-id": 1, "names": ["b"]}]"#,
            r#"[{"field-id": 1, "names": ["a"]}, {"names": ["b", "a"]}]"#,
        ] {
            let error = parse(&metadata(invalid)).unwrap_err().to_string();
            assert!(error.contains(NAME_MAPPING), "{error}");
        }
    }
}
