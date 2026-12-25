//! Iceberg table metadata (`metadata.json`), format versions 1 to 3.
//!
//! All fields are checked against the [Iceberg spec](https://iceberg.apache.org/spec/), also those
//! that planning does not use. Unknown keys are ignored.
//!
//! Where the spec is ambiguous, this is accepted because common writers do it:
//! * `current-snapshot-id: -1` for no current snapshot (Java, Nessie).
//! * A v3 snapshot without `first-row-id` and `added-rows` (Java, Lakekeeper).
use std::collections::BTreeMap;
use std::fmt::Display;
use std::sync::Arc;

use polars_io_ext_ffi::common::FfiError;
use polars_utils::aliases::PlHashMap;
use serde::Deserialize;

use crate::iceberg::error::{
    IcebergResult, err_invalid_data, err_invalid_input, err_not_implemented,
};
use crate::iceberg::json::{self, non_null};
use crate::iceberg::spec::{NestedField, PartitionField, PartitionSpec, Schema, Transform};
use crate::iceberg::values::parse_uuid;

const MAX_FORMAT_VERSION: i64 = 3;
const WHAT: &str = "table metadata JSON";

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
struct FormatVersion {
    format_version: i64,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct TableMetadata {
    pub format_version: i64,
    #[serde(default, deserialize_with = "non_null")]
    pub table_uuid: Option<String>,
    pub location: String,
    #[serde(default, deserialize_with = "non_null")]
    pub last_sequence_number: Option<i64>,
    pub last_updated_ms: i64,
    pub last_column_id: i32,
    /// v1 only, replaced by `schemas`.
    #[serde(default, deserialize_with = "non_null")]
    schema: Option<SchemaJson>,
    #[serde(default, deserialize_with = "non_null")]
    schemas: Option<Vec<SchemaJson>>,
    #[serde(default, deserialize_with = "non_null")]
    current_schema_id: Option<i32>,
    /// v1 only, replaced by `partition-specs`.
    #[serde(default, deserialize_with = "non_null")]
    partition_spec: Option<Vec<PartitionFieldJson>>,
    #[serde(default, deserialize_with = "non_null")]
    partition_specs: Option<Vec<PartitionSpecJson>>,
    #[serde(default, deserialize_with = "non_null")]
    default_spec_id: Option<i32>,
    #[serde(default, deserialize_with = "non_null")]
    pub last_partition_id: Option<i32>,
    #[serde(default)]
    pub properties: BTreeMap<String, String>,
    /// Can be `null`.
    #[serde(default)]
    current_snapshot_id: Option<i64>,
    #[serde(default)]
    pub snapshots: Vec<Snapshot>,
    #[serde(default)]
    pub snapshot_log: Vec<SnapshotLogEntry>,
    #[serde(default)]
    pub metadata_log: Vec<MetadataLogEntry>,
    #[serde(default, deserialize_with = "non_null")]
    pub sort_orders: Option<Vec<SortOrder>>,
    #[serde(default, deserialize_with = "non_null")]
    pub default_sort_order_id: Option<i32>,
    #[serde(default)]
    pub refs: BTreeMap<String, SnapshotRef>,
    #[serde(default)]
    pub statistics: Vec<StatisticsFile>,
    #[serde(default)]
    pub partition_statistics: Vec<PartitionStatisticsFile>,
    #[serde(default, deserialize_with = "non_null")]
    pub next_row_id: Option<i64>,
    #[serde(default)]
    pub encryption_keys: Vec<EncryptionKey>,
    #[serde(default)]
    pub stats_fields: Vec<StatsField>,
}

impl TableMetadata {
    pub fn parse(bytes: &[u8]) -> IcebergResult<Self> {
        // Check the version first: newer versions may not match the structs.
        if let Ok(FormatVersion { format_version }) = serde_json::from_slice(bytes)
            && format_version > MAX_FORMAT_VERSION
        {
            return Err(err_not_implemented(format!(
                "table format version {format_version}"
            )));
        }
        let metadata: Self = json::from_slice(bytes, WHAT)?;
        metadata.validate()?;
        Ok(metadata)
    }

    pub fn current_snapshot_id(&self) -> Option<i64> {
        self.current_snapshot_id.filter(|id| *id != -1)
    }

    pub fn current_schema_id(&self) -> i32 {
        let v1 = self.schema.as_ref().and_then(|s| s.schema_id);
        self.current_schema_id.or(v1).unwrap_or(0)
    }

    pub fn default_spec_id(&self) -> i32 {
        self.default_spec_id.unwrap_or(0)
    }

    /// `(id, schema)` pairs from `schemas`, or from the v1 `schema`.
    pub fn schemas(&self) -> impl Iterator<Item = (i32, &SchemaJson)> {
        self.schemas
            .as_deref()
            .unwrap_or(self.schema.as_slice())
            .iter()
            .map(|s| (s.schema_id.unwrap_or(0), s))
    }

    /// `(id, fields)` pairs from `partition-specs`, or from the v1 `partition-spec` (ID 0).
    pub fn partition_specs(&self) -> impl Iterator<Item = (i32, &[PartitionFieldJson])> {
        let v1 = self.partition_spec.as_ref();
        self.partition_specs
            .iter()
            .flatten()
            .map(|s| (s.spec_id, s.fields.as_slice()))
            .chain(
                v1.filter(|_| self.partition_specs.is_none())
                    .map(|fields| (0, fields.as_slice())),
            )
    }

    /// Check the rules that the types do not cover.
    fn validate(&self) -> IcebergResult<()> {
        let v = self.format_version;
        if v < 1 {
            return Err(invalid(
                "format-version",
                format_args!("unknown version {v}"),
            ));
        }

        self.require(v > 1, &self.table_uuid, "table-uuid")?;
        self.require(v > 1, &self.last_sequence_number, "last-sequence-number")?;
        self.require(v == 1, &self.schema, "schema")?;
        self.require(v > 1, &self.schemas, "schemas")?;
        self.require(v == 1, &self.partition_spec, "partition-spec")?;
        self.require(v > 1, &self.partition_specs, "partition-specs")?;
        self.require(v > 1, &self.last_partition_id, "last-partition-id")?;
        self.require(v > 1, &self.sort_orders, "sort-orders")?;
        self.require(v > 2, &self.next_row_id, "next-row-id")?;
        // Each list needs its current or default ID, also in v1.
        let (schemas, specs, orders) = (&self.schemas, &self.partition_specs, &self.sort_orders);
        self.require(
            schemas.is_some(),
            &self.current_schema_id,
            "current-schema-id",
        )?;
        self.require(specs.is_some(), &self.default_spec_id, "default-spec-id")?;
        self.require(
            orders.is_some(),
            &self.default_sort_order_id,
            "default-sort-order-id",
        )?;

        if let Some(uuid) = &self.table_uuid
            && parse_uuid(uuid).is_none()
        {
            return Err(invalid("table-uuid", format_args!("invalid UUID {uuid:?}")));
        }

        if let Some(schema) = &self.schema {
            one_of(&schema.schema_type, &["struct"], "schema.type")?;
        }
        for (i, schema) in schemas.iter().flatten().enumerate() {
            one_of(
                &schema.schema_type,
                &["struct"],
                format_args!("schemas[{i}].type"),
            )?;
            self.require(
                v > 1,
                &schema.schema_id,
                format_args!("schemas[{i}].schema-id"),
            )?;
        }

        self.validate_partition_fields(self.partition_spec.iter().flatten(), "partition-spec")?;
        for (i, spec) in specs.iter().flatten().enumerate() {
            let path = format_args!("partition-specs[{i}].fields");
            self.validate_partition_fields(spec.fields.iter(), path)?;
        }
        for (i, order) in orders.iter().flatten().enumerate() {
            for (j, f) in order.fields.iter().enumerate() {
                let path = format_args!("sort-orders[{i}].fields[{j}]");
                self.validate_source(&f.source_id, &f.source_ids, &f.transform, path)?;
                one_of(
                    &f.direction,
                    &["asc", "desc"],
                    format_args!("{path}.direction"),
                )?;
                let null_orders = &["nulls-first", "nulls-last"];
                one_of(
                    &f.null_order,
                    null_orders,
                    format_args!("{path}.null-order"),
                )?;
            }
        }

        for (i, s) in self.snapshots.iter().enumerate() {
            let path = format_args!("snapshots[{i}]");
            // Snapshots from before an upgrade to v2 still follow the v1 rules.
            let is_v1 = v == 1 || s.sequence_number == 0;
            self.require(
                !is_v1,
                &s.manifest_list,
                format_args!("{path}.manifest-list"),
            )?;
            self.require(!is_v1, &s.summary, format_args!("{path}.summary"))?;
            if s.manifests.is_some() && s.manifest_list.is_some() {
                return Err(invalid(
                    format_args!("{path}.manifests"),
                    "must be omitted if manifest-list is present",
                ));
            }
            if let Some(summary) = &s.summary {
                let path = format_args!("{path}.summary.operation");
                let operation = summary.get("operation");
                self.require(true, &operation, path)?;
                let operations = &["append", "replace", "overwrite", "delete"];
                one_of(operation.unwrap(), operations, path)?;
            }
            if v > 2 {
                // Snapshots from before an upgrade to v3 have neither.
                let (first, added) = (&s.first_row_id, &s.added_rows);
                self.require(added.is_some(), first, format_args!("{path}.first-row-id"))?;
                self.require(first.is_some(), added, format_args!("{path}.added-rows"))?;
            }
        }
        for (name, r) in &self.refs {
            one_of(
                &r.ref_type,
                &["branch", "tag"],
                format_args!("refs.{name}.type"),
            )?;
        }

        let id = self.current_schema_id();
        if !self.schemas().any(|(schema_id, _)| schema_id == id) {
            return Err(invalid(
                "current-schema-id",
                format_args!("schema {id} not found"),
            ));
        }
        let id = self.default_spec_id();
        if !self.partition_specs().any(|(spec_id, _)| spec_id == id) {
            return Err(invalid(
                "default-spec-id",
                format_args!("partition spec {id} not found"),
            ));
        }
        let current = self.current_snapshot_id();
        if let Some(id) = current
            && !self.snapshots.iter().any(|s| s.snapshot_id == id)
        {
            return Err(invalid(
                "current-snapshot-id",
                format_args!("current snapshot {id} not found"),
            ));
        }
        if let Some(main) = self.refs.get("main")
            && Some(main.snapshot_id) != current
        {
            return Err(invalid(
                "refs.main.snapshot-id",
                format_args!("{} is not the current snapshot", main.snapshot_id),
            ));
        }
        Ok(())
    }

    fn validate_partition_fields<'a>(
        &self,
        fields: impl Iterator<Item = &'a PartitionFieldJson> + Clone,
        path: impl Display,
    ) -> IcebergResult<()> {
        // In v1, either all fields have an ID or none.
        let needs_id = self.format_version > 1 || fields.clone().any(|f| f.field_id.is_some());
        for (i, f) in fields.enumerate() {
            self.validate_source(
                &f.source_id,
                &f.source_ids,
                &f.transform,
                format_args!("{path}[{i}]"),
            )?;
            self.require(needs_id, &f.field_id, format_args!("{path}[{i}].field-id"))?;
        }
        Ok(())
    }

    /// Transforms with one argument have `source-id`, those with several (v3) `source-ids`.
    fn validate_source(
        &self,
        source_id: &Option<i32>,
        source_ids: &Option<Vec<i32>>,
        transform: &str,
        path: impl Display,
    ) -> IcebergResult<()> {
        let is_multi = self.format_version > 2
            && source_ids.is_some()
            && matches!(Transform::parse(transform), Transform::Other(_));
        self.require(!is_multi, source_id, format_args!("{path}.source-id"))?;
        if let Some(ids) = source_ids
            && (source_id.is_some() || ids.len() < 2)
        {
            let msg = "only for transforms with several arguments, instead of source-id";
            return Err(invalid(format_args!("{path}.source-ids"), msg));
        }
        Ok(())
    }

    fn require<T>(
        &self,
        is_required: bool,
        field: &Option<T>,
        path: impl Display,
    ) -> IcebergResult<()> {
        if is_required && field.is_none() {
            let msg = format_args!(
                "missing, required in format version {}",
                self.format_version
            );
            return Err(invalid(path, msg));
        }
        Ok(())
    }
}

/// Parsed table metadata with resolved schemas and partition specs.
pub struct Table {
    pub metadata: TableMetadata,
    pub schemas: PlHashMap<i32, Arc<Schema>>,
    pub specs: PlHashMap<i32, Arc<PartitionSpec>>,
}

impl Table {
    pub fn parse(bytes: &[u8]) -> IcebergResult<Self> {
        let metadata = TableMetadata::parse(bytes)?;

        let mut schemas = PlHashMap::default();
        for (id, json) in metadata.schemas() {
            let schema = Schema::new(id, json.fields.clone());
            schema.validate(metadata.format_version, &json.identifier_field_ids)?;
            if schemas.insert(id, Arc::new(schema)).is_some() {
                return Err(invalid("schemas", format_args!("duplicate schema ID {id}")));
            }
        }

        let specs = metadata
            .partition_specs()
            .map(|(spec_id, fields)| {
                let fields = fields
                    .iter()
                    .enumerate()
                    .map(|(i, f)| {
                        let source_id = f.source_id.ok_or_else(|| {
                            err_not_implemented(format!(
                                "multi-argument partition transform '{}'",
                                f.transform
                            ))
                        })?;
                        Ok(PartitionField {
                            source_id,
                            field_id: f.field_id.unwrap_or(1000 + i as i32),
                            transform: Transform::parse(&f.transform),
                        })
                    })
                    .collect::<IcebergResult<_>>()?;
                Ok((spec_id, Arc::new(PartitionSpec { fields })))
            })
            .collect::<IcebergResult<PlHashMap<_, _>>>()?;

        Ok(Self {
            metadata,
            schemas,
            specs,
        })
    }

    pub fn current_schema(&self) -> IcebergResult<&Arc<Schema>> {
        self.schema_by_id(self.metadata.current_schema_id())
    }

    pub fn schema_by_id(&self, id: i32) -> IcebergResult<&Arc<Schema>> {
        self.schemas
            .get(&id)
            .ok_or_else(|| err_invalid_data(format!("schema {id} not found")))
    }

    pub fn snapshot_by_id(&self, id: i64) -> Option<&Snapshot> {
        self.metadata.snapshots.iter().find(|s| s.snapshot_id == id)
    }

    pub fn current_snapshot(&self) -> Option<&Snapshot> {
        self.snapshot_by_id(self.metadata.current_snapshot_id()?)
    }

    /// Ancestors of `snapshot` (including itself), newest first.
    pub fn ancestors<'a>(&'a self, snapshot: &'a Snapshot) -> impl Iterator<Item = &'a Snapshot> {
        let mut next = Some(snapshot);
        std::iter::from_fn(move || {
            let current = next?;
            next = current
                .parent_snapshot_id
                .and_then(|id| self.snapshot_by_id(id));
            Some(current)
        })
    }

    /// Snapshot selected by a user-supplied ID, as `IcebergScanResolver` does.
    pub fn snapshot_for_scan(&self, snapshot_id: i64) -> IcebergResult<(&Snapshot, i32)> {
        let snapshot = self.snapshot_by_id(snapshot_id).ok_or_else(|| {
            err_invalid_input(format!("iceberg snapshot ID not found: {snapshot_id}"))
        })?;
        let schema_id = snapshot.schema_id.ok_or_else(|| {
            err_invalid_input(format!(
                "iceberg: requested snapshot {snapshot_id} did not contain a schema ID"
            ))
        })?;
        Ok((snapshot, schema_id))
    }
}

fn one_of(value: &str, allowed: &[&str], path: impl Display) -> IcebergResult<()> {
    if !allowed.contains(&value) {
        return Err(invalid(
            path,
            format_args!("{value:?}, expected one of {allowed:?}"),
        ));
    }
    Ok(())
}

fn invalid(path: impl Display, msg: impl Display) -> FfiError {
    err_invalid_data(format!("invalid {WHAT}: {path}: {msg}"))
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct SchemaJson {
    /// `struct`.
    #[serde(rename = "type")]
    schema_type: String,
    /// Optional in the v1 `schema` field.
    #[serde(default, deserialize_with = "non_null")]
    pub schema_id: Option<i32>,
    pub fields: Vec<NestedField>,
    #[serde(default)]
    pub identifier_field_ids: Vec<i32>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct PartitionSpecJson {
    pub spec_id: i32,
    pub fields: Vec<PartitionFieldJson>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct PartitionFieldJson {
    #[serde(default, deserialize_with = "non_null")]
    pub source_id: Option<i32>,
    /// v3: replaces `source-id` for transforms with several arguments.
    #[serde(default, deserialize_with = "non_null")]
    pub source_ids: Option<Vec<i32>>,
    /// Can be absent in v1: the fields are then numbered from 1000.
    #[serde(default, deserialize_with = "non_null")]
    pub field_id: Option<i32>,
    pub name: String,
    pub transform: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct SortOrder {
    pub order_id: i32,
    pub fields: Vec<SortField>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct SortField {
    pub transform: String,
    #[serde(default, deserialize_with = "non_null")]
    pub source_id: Option<i32>,
    /// See [`PartitionFieldJson`].
    #[serde(default, deserialize_with = "non_null")]
    pub source_ids: Option<Vec<i32>>,
    /// `asc` or `desc`.
    pub direction: String,
    /// `nulls-first` or `nulls-last`.
    pub null_order: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct Snapshot {
    pub snapshot_id: i64,
    #[serde(default, deserialize_with = "non_null")]
    pub parent_snapshot_id: Option<i64>,
    /// 0 for v1 snapshots.
    #[serde(default)]
    pub sequence_number: i64,
    pub timestamp_ms: i64,
    /// v1 snapshots can have `manifests` instead.
    #[serde(default, deserialize_with = "non_null")]
    pub manifest_list: Option<String>,
    /// v1: manifest paths. Planning does not support these.
    #[serde(default, deserialize_with = "non_null")]
    pub manifests: Option<Vec<String>>,
    #[serde(default, deserialize_with = "non_null")]
    pub summary: Option<PlHashMap<String, String>>,
    #[serde(default, deserialize_with = "non_null")]
    pub schema_id: Option<i32>,
    #[serde(default, deserialize_with = "non_null")]
    pub first_row_id: Option<i64>,
    #[serde(default, deserialize_with = "non_null")]
    pub added_rows: Option<i64>,
    #[serde(default, deserialize_with = "non_null")]
    pub key_id: Option<String>,
}

impl Snapshot {
    pub fn operation(&self) -> Option<&str> {
        self.summary.as_ref()?.get("operation").map(String::as_str)
    }
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct SnapshotLogEntry {
    pub timestamp_ms: i64,
    pub snapshot_id: i64,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct MetadataLogEntry {
    pub timestamp_ms: i64,
    pub metadata_file: String,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct SnapshotRef {
    pub snapshot_id: i64,
    /// `branch` or `tag`.
    #[serde(rename = "type")]
    pub ref_type: String,
    #[serde(default, deserialize_with = "non_null")]
    pub min_snapshots_to_keep: Option<i32>,
    #[serde(default, deserialize_with = "non_null")]
    pub max_snapshot_age_ms: Option<i64>,
    #[serde(default, deserialize_with = "non_null")]
    pub max_ref_age_ms: Option<i64>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct StatisticsFile {
    pub snapshot_id: i64,
    pub statistics_path: String,
    pub file_size_in_bytes: i64,
    pub file_footer_size_in_bytes: i64,
    /// Base64.
    #[serde(default, deserialize_with = "non_null")]
    pub key_metadata: Option<String>,
    pub blob_metadata: Vec<BlobMetadata>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct BlobMetadata {
    #[serde(rename = "type")]
    pub blob_type: String,
    pub snapshot_id: i64,
    pub sequence_number: i64,
    pub fields: Vec<i32>,
    #[serde(default)]
    pub properties: BTreeMap<String, String>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct PartitionStatisticsFile {
    pub snapshot_id: i64,
    pub statistics_path: String,
    pub file_size_in_bytes: i64,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct EncryptionKey {
    pub key_id: String,
    /// Base64.
    pub encrypted_key_metadata: String,
    #[serde(default, deserialize_with = "non_null")]
    pub encrypted_by_id: Option<String>,
    #[serde(default)]
    pub properties: BTreeMap<String, String>,
}

/// A stats-only field. Other keys are not read, as they depend on `type`.
#[derive(Debug, Deserialize)]
#[serde(rename_all = "kebab-case", remote = "Self")]
pub struct StatsField {
    pub field_id: i32,
    #[serde(rename = "type")]
    pub field_type: String,
}

json::deserialize_object!(
    FormatVersion,
    TableMetadata,
    SchemaJson,
    PartitionSpecJson,
    PartitionFieldJson,
    SortOrder,
    SortField,
    Snapshot,
    SnapshotLogEntry,
    MetadataLogEntry,
    SnapshotRef,
    StatisticsFile,
    BlobMetadata,
    PartitionStatisticsFile,
    EncryptionKey,
    StatsField,
);

#[cfg(test)]
mod tests {
    use polars_io_ext_ffi::common::FfiErrorKind;
    use serde_json::{Value, json};

    use super::Table;

    fn metadata(format_version: i64) -> Value {
        let schema = json!({
            "type": "struct",
            "schema-id": 0,
            "fields": [{"id": 1, "name": "a", "required": true, "type": "long"}]
        });
        let partition_fields = json!([
            {"source-id": 1, "field-id": 1000, "name": "a", "transform": "identity"}
        ]);
        let mut snapshot = json!({
            "snapshot-id": 1,
            "timestamp-ms": 1,
            "manifest-list": "m",
            "summary": {"operation": "append"}
        });
        let mut doc = json!({
            "format-version": format_version,
            "table-uuid": "fb072c92-a02b-11e9-ae9c-1bb7bc9eca94",
            "location": "s3://b/t",
            "last-sequence-number": 1,
            "last-updated-ms": 1,
            "last-column-id": 1,
            "schemas": [schema],
            "current-schema-id": 0,
            "partition-specs": [{"spec-id": 0, "fields": partition_fields}],
            "default-spec-id": 0,
            "last-partition-id": 1000,
            "sort-orders": [{"order-id": 1, "fields": [{
                "source-id": 1,
                "transform": "identity",
                "direction": "asc",
                "null-order": "nulls-first"
            }]}],
            "default-sort-order-id": 1,
            "current-snapshot-id": 1,
            "refs": {"main": {"snapshot-id": 1, "type": "branch"}}
        });
        if format_version == 1 {
            doc["schema"] = schema;
            doc["partition-spec"] = partition_fields;
        } else {
            snapshot["sequence-number"] = json!(1);
        }
        if format_version == 3 {
            doc["next-row-id"] = json!(1);
            snapshot["first-row-id"] = json!(0);
            snapshot["added-rows"] = json!(1);
        }
        doc["snapshots"] = json!([snapshot]);
        doc
    }

    /// Set the value at a JSON pointer, or remove it.
    fn edit(doc: &mut Value, pointer: &str, value: Option<Value>) {
        let (parent, key) = pointer.rsplit_once('/').unwrap();
        let parent = doc.pointer_mut(parent).unwrap().as_object_mut().unwrap();
        match value {
            Some(value) => parent.insert(key.to_owned(), value),
            None => parent.remove(key),
        };
    }

    #[test]
    fn metadata_rules() {
        type Edit = (&'static str, Option<Value>);
        let set = |pointer, value| -> Edit { (pointer, Some(value)) };
        let del = |pointer| -> Edit { (pointer, None) };

        // (format version, edits, field named in the error or `None` if valid)
        let cases: Vec<(i64, Vec<Edit>, Option<&str>)> = vec![
            (1, vec![], None),
            (2, vec![], None),
            (3, vec![], None),
            // v1 without optional fields.
            (
                1,
                vec![
                    del("/table-uuid"),
                    del("/last-sequence-number"),
                    del("/schemas"),
                    del("/current-schema-id"),
                    del("/partition-specs"),
                    del("/default-spec-id"),
                    del("/last-partition-id"),
                    del("/sort-orders"),
                    del("/default-sort-order-id"),
                    del("/schema/schema-id"),
                    del("/partition-spec/0/field-id"),
                    del("/refs"),
                    del("/snapshots/0/summary"),
                ],
                None,
            ),
            // PyIceberg does not update the v1 `schema` and `partition-spec`.
            (
                1,
                vec![
                    set("/schema/schema-id", json!(7)),
                    set("/partition-spec", json!([])),
                ],
                None,
            ),
            // A v1 schema without an ID has ID 0.
            (1, vec![del("/schemas/0/schema-id")], None),
            (
                2,
                vec![del("/schemas/0/schema-id")],
                Some("schemas[0].schema-id"),
            ),
            (
                1,
                vec![set(
                    "/schemas",
                    json!([
                        {"type": "struct", "fields": []},
                        {"type": "struct", "schema-id": 0, "fields": []}
                    ]),
                )],
                Some("duplicate schema ID 0"),
            ),
            // A v1 snapshot in an upgraded table.
            (
                3,
                vec![
                    del("/snapshots/0/sequence-number"),
                    del("/snapshots/0/manifest-list"),
                    set("/snapshots/0/manifests", json!(["m"])),
                    del("/snapshots/0/summary"),
                    del("/snapshots/0/first-row-id"),
                    del("/snapshots/0/added-rows"),
                ],
                None,
            ),
            // No current snapshot.
            (
                2,
                vec![set("/current-snapshot-id", json!(-1)), del("/refs")],
                None,
            ),
            (
                3,
                vec![set("/current-snapshot-id", json!(null)), del("/refs")],
                None,
            ),
            // An expired parent snapshot.
            (
                2,
                vec![set("/snapshots/0/parent-snapshot-id", json!(9))],
                None,
            ),
            // Unknown keys, transforms and stats-only fields.
            (
                3,
                vec![
                    set("/x", json!({"a": null})),
                    set("/partition-specs/0/fields/0/transform", json!("x[1]")),
                    set(
                        "/stats-fields",
                        json!([{"field-id": 2, "type": "x", "y": null}]),
                    ),
                ],
                None,
            ),
            // Required fields.
            (2, vec![del("/location")], Some("location")),
            (3, vec![del("/next-row-id")], Some("next-row-id")),
            (
                2,
                vec![del("/snapshots/0/manifest-list")],
                Some("snapshots[0].manifest-list"),
            ),
            (
                2,
                vec![del("/snapshots/0/summary/operation")],
                Some("snapshots[0].summary.operation"),
            ),
            (
                3,
                vec![del("/snapshots/0/added-rows")],
                Some("snapshots[0].added-rows"),
            ),
            // `null`, types and values.
            (
                2,
                vec![set("/snapshots/0/parent-snapshot-id", json!(null))],
                Some("snapshots[0].parent-snapshot-id"),
            ),
            (
                2,
                vec![set("/last-updated-ms", json!("1"))],
                Some("last-updated-ms"),
            ),
            (
                2,
                vec![set("/snapshot-log", json!([[1, 1]]))],
                Some("snapshot-log[0]"),
            ),
            (
                2,
                vec![set("/refs/main/type", json!("BRANCH"))],
                Some("refs.main.type"),
            ),
            (
                2,
                vec![set("/schemas/0/fields/0/type", json!("text"))],
                Some("schemas[0].fields[0].type"),
            ),
            (
                2,
                vec![set("/schemas/0/fields/0/type", json!("timestamp_ns"))],
                Some("field 'a' (ID 1)"),
            ),
            (
                3,
                vec![set("/schemas/0/fields/0/initial-default", json!("1"))],
                Some("field 'a' (ID 1)"),
            ),
            // Fields of type `unknown` must be optional, also list elements and map keys.
            (
                3,
                vec![set("/schemas/0/fields/0/type", json!("unknown"))],
                Some("field 'a' (ID 1): type unknown"),
            ),
            (
                3,
                vec![set(
                    "/schemas/0/fields/0/type",
                    json!({"type": "list", "element-id": 2, "element-required": true, "element": "unknown"}),
                )],
                Some("field 'element' (ID 2): type unknown"),
            ),
            (
                3,
                vec![set(
                    "/schemas/0/fields/0/type",
                    json!({"type": "list", "element-id": 2, "element-required": false, "element": "unknown"}),
                )],
                None,
            ),
            // Duplicate field IDs.
            (
                3,
                vec![set(
                    "/schemas/0/fields",
                    json!([
                        {"id": 1, "name": "a", "required": false, "type": "variant"},
                        {"id": 1, "name": "b", "required": false, "type": "long"}
                    ]),
                )],
                Some("schema 0: duplicate field ID 1"),
            ),
            // References between fields.
            (
                2,
                vec![set("/current-schema-id", json!(1))],
                Some("current-schema-id"),
            ),
            (
                2,
                vec![set("/default-spec-id", json!(1))],
                Some("default-spec-id"),
            ),
            (
                2,
                vec![set("/current-snapshot-id", json!(2)), del("/refs")],
                Some("current-snapshot-id"),
            ),
            (
                2,
                vec![set("/refs/main/snapshot-id", json!(2))],
                Some("refs.main.snapshot-id"),
            ),
            (2, vec![del("/refs/main")], None),
        ];
        for (version, edits, expected) in cases {
            let mut doc = metadata(version);
            for (pointer, value) in &edits {
                edit(&mut doc, pointer, value.clone());
            }
            let result = Table::parse(doc.to_string().as_bytes());
            match (result.err(), expected) {
                (None, None) => {},
                (Some(e), Some(expected)) => {
                    let message = e.message();
                    assert!(message.contains(expected), "{message}");
                    assert_eq!(e.kind(), FfiErrorKind::OTHER, "{message}");
                },
                (e, _) => panic!(
                    "v{version} {edits:?}: {:?}",
                    e.map(|e| e.message().to_string())
                ),
            }
        }

        // Identifier fields, also of a schema that is not the current one.
        let fields = json!([
            {"id": 1, "name": "long", "required": true, "type": "long"},
            {"id": 2, "name": "optional", "required": false, "type": "long"},
            {"id": 3, "name": "float", "required": true, "type": "float"},
            {"id": 4, "name": "double", "required": true, "type": "double"},
            {"id": 5, "name": "struct", "required": true, "type": {"type": "struct", "fields": [
                {"id": 6, "name": "a", "required": true, "type": "string"},
                {"id": 7, "name": "b", "required": false, "type": {"type": "struct", "fields": [
                    {"id": 8, "name": "c", "required": true, "type": "long"}
                ]}}
            ]}},
            {"id": 9, "name": "list", "required": true, "type": {
                "type": "list", "element-id": 10, "element-required": true, "element": {
                    "type": "struct",
                    "fields": [{"id": 11, "name": "d", "required": true, "type": "long"}]
                }
            }},
            {"id": 12, "name": "map", "required": true, "type": {
                "type": "map", "key-id": 13, "key": "long",
                "value-id": 14, "value-required": true, "value": "long"
            }}
        ]);
        for id in 0..=15 {
            let mut doc = metadata(2);
            let schema = json!({
                "type": "struct",
                "schema-id": 1,
                "fields": fields,
                "identifier-field-ids": [1, id]
            });
            doc["schemas"].as_array_mut().unwrap().push(schema);
            let result = Table::parse(doc.to_string().as_bytes());
            match result.err() {
                None => assert!([1, 6].contains(&id), "{id}"),
                Some(e) => {
                    let expected = format!("schema 1: identifier field ID {id} is not");
                    assert!(e.message().contains(&expected), "{}", e.message());
                    assert!(![1, 6].contains(&id), "{id}");
                    assert_eq!(e.kind(), FfiErrorKind::OTHER);
                },
            }
        }

        // Unsupported versions and types.
        for doc in [json!({"format-version": 4}), {
            let mut doc = metadata(3);
            edit(&mut doc, "/schemas/0/fields/0/type", Some(json!("variant")));
            doc
        }] {
            let e = Table::parse(doc.to_string().as_bytes()).err().unwrap();
            assert_eq!(e.kind(), FfiErrorKind::NOT_IMPLEMENTED, "{}", e.message());
        }
    }
}
