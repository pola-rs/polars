//! Scan planning: snapshot selection, manifest list and manifest reading, and assignment of
//! delete files to data files.
//!
//! Semantics follow PyIceberg's `DataScan` / `IncrementalAppendScan` planning (as used by the
//! Python resolver), including file order: manifests in manifest-list order, entries in manifest
//! order.
use std::sync::Arc;

use futures::{StreamExt, TryStreamExt};
use polars_io_ext_ffi::common::FfiError;
use polars_utils::aliases::{PlHashMap, PlHashSet, PlIndexMap};

use crate::iceberg::avro::Datum;
use crate::iceberg::error::{
    IcebergResult, err_invalid_data, err_invalid_input, err_not_implemented, with_context,
};
use crate::iceberg::host::Storage;
use crate::iceberg::manifest::{
    CONTENT_DATA, CONTENT_EQUALITY_DELETES, CONTENT_POSITION_DELETES, DELETE_FILE_PATH_FIELD_ID,
    DataFile, MANIFEST_CONTENT_DATA, MANIFEST_CONTENT_DELETES, ManifestEntry, ManifestFile,
    STATUS_ADDED, parse_manifest, parse_manifest_list,
};
use crate::iceberg::prune::Pruner;
use crate::iceberg::resolve::Contract;
use crate::iceberg::spec::{
    PartitionSpec, PrimitiveType, Schema, Snapshot, Table, Transform, Type,
};
use crate::iceberg::values::parse_uuid;

/// Maximum number of manifests fetched and decoded concurrently.
const MANIFEST_CONCURRENCY: usize = 64;

/// What to scan, as requested by the user.
#[derive(Debug, Default, Clone)]
pub struct SnapshotSelection {
    pub snapshot_id: Option<i64>,
    pub from_snapshot_id_exclusive: Option<i64>,
    pub to_snapshot_id_inclusive: Option<i64>,
    /// The schema to read the snapshot with (`iceberg.v2`); otherwise the snapshot's schema with
    /// `snapshot_id`, else the current schema.
    pub schema_id: Option<i32>,
}

impl SnapshotSelection {
    pub fn is_incremental(&self) -> bool {
        self.from_snapshot_id_exclusive.is_some() || self.to_snapshot_id_inclusive.is_some()
    }
}

/// The schema and version key of a scan, resolved without reading any manifest.
pub struct ResolvedSelection<'a> {
    pub schema: Arc<Schema>,
    pub version_key: String,
    /// The snapshot to scan (non-incremental scans), `None` for an empty table.
    pub snapshot: Option<&'a Snapshot>,
}

/// Resolve the scanned schema and version key. Mirrors `IcebergScanResolver`, including the
/// version key format, so that both paths cache the same way.
pub fn resolve_selection<'a>(
    table: &'a Table,
    selection: &SnapshotSelection,
) -> IcebergResult<ResolvedSelection<'a>> {
    let requested_schema = |id: i32| {
        table
            .schemas
            .get(&id)
            .cloned()
            .ok_or_else(|| err_invalid_input(format!("iceberg schema ID not found: {id}")))
    };

    if let Some(snapshot_id) = selection.snapshot_id {
        // A snapshot's own schema ID (optional in the spec) is needed only without `schema_id`.
        let (snapshot, schema, own_schema_id) = match selection.schema_id {
            Some(id) => {
                let snapshot = table.snapshot_by_id(snapshot_id).ok_or_else(|| {
                    err_invalid_input(format!("iceberg snapshot ID not found: {snapshot_id}"))
                })?;
                (snapshot, requested_schema(id)?, snapshot.schema_id)
            },
            None => {
                let (snapshot, id) = table.snapshot_for_scan(snapshot_id)?;
                (snapshot, table.schema_by_id(id)?.clone(), Some(id))
            },
        };
        let mut version_key = snapshot.snapshot_id.to_string();
        if own_schema_id != Some(schema.schema_id) {
            version_key = format!("{version_key}:schema:{}", schema.schema_id);
        }
        return Ok(ResolvedSelection {
            schema,
            version_key,
            snapshot: Some(snapshot),
        });
    }

    let current_schema = table.current_schema()?;
    let schema = match selection.schema_id {
        Some(id) if id != current_schema.schema_id => requested_schema(id)?,
        _ => current_schema.clone(),
    };
    let current = table.current_snapshot();

    let version_key = if selection.is_incremental() {
        let end = selection
            .to_snapshot_id_inclusive
            .or(current.map(|s| s.snapshot_id));
        format!(
            "incremental:{}:{}:schema:{}",
            py_opt(selection.from_snapshot_id_exclusive),
            py_opt(end),
            schema.schema_id
        )
    } else {
        let key = current.map_or_else(String::new, |s| s.snapshot_id.to_string());
        if schema.schema_id != current_schema.schema_id {
            format!("{key}:schema:{}", schema.schema_id)
        } else {
            key
        }
    };

    Ok(ResolvedSelection {
        schema,
        version_key,
        snapshot: current,
    })
}

/// Python's `str(Optional[int])`.
fn py_opt(v: Option<i64>) -> String {
    v.map_or_else(|| "None".to_owned(), |v| v.to_string())
}

/// A data file to scan, with the delete files that apply to it.
pub struct FileTask {
    pub spec_id: i32,
    /// Partition tuple, in the order of the fields of partition spec `spec_id`.
    pub partition: Vec<Option<Datum>>,
    /// Data sequence number, after inheritance; `None` if unknown.
    pub sequence_number: Option<i64>,
    pub file: DataFile,
    /// Position delete files and deletion vectors.
    pub deletes: Vec<Arc<DataFile>>,
    /// Indices into [`Plan::equality_groups`], ascending.
    pub equality_groups: Vec<u32>,
}

/// Equality delete files with the same equality field IDs and scope.
pub struct EqualityGroup {
    /// Ascending and distinct.
    pub equality_ids: Vec<i32>,
    /// By path as written in the manifest: the data sequence number and the file.
    pub files: PlIndexMap<String, (i64, Arc<DataFile>)>,
}

pub struct Plan {
    pub tasks: Vec<FileTask>,
    pub equality_groups: Vec<EqualityGroup>,
    pub stats: PlanStats,
}

pub struct PlanOptions {
    /// Field IDs whose column statistics are needed.
    pub stats_field_ids: PlHashSet<i32>,
    /// Row filter for pruning manifests and data files, bound to `pruner_schema`.
    pub pruner: Option<Pruner>,
    /// Schema the pruner's filter is bound to (the scanned schema).
    pub pruner_schema: Arc<Schema>,
    /// `iceberg.v2` plans equality delete files, and refuses an unknown sequence number where it
    /// decides whether a delete applies. `iceberg.v1` refuses equality delete files and takes an
    /// unknown sequence number as 0.
    pub contract: Contract,
}

#[derive(Debug, Default)]
pub struct PlanStats {
    pub manifests: usize,
    pub manifests_pruned: usize,
    pub delete_manifests_pruned: usize,
    pub data_files_pruned: usize,
}

pub async fn plan_files(
    storage: &Storage,
    table: &Table,
    selection: &SnapshotSelection,
    resolved: &ResolvedSelection<'_>,
    options: &PlanOptions,
) -> IcebergResult<Plan> {
    if selection.is_incremental() {
        return plan_incremental(storage, table, selection, options).await;
    }

    let Some(snapshot) = resolved.snapshot else {
        return Ok(Plan::empty());
    };

    let manifests = read_manifest_list(storage, snapshot).await?;
    plan_manifests(storage, table, manifests, options, |_| true).await
}

async fn plan_incremental(
    storage: &Storage,
    table: &Table,
    selection: &SnapshotSelection,
    options: &PlanOptions,
) -> IcebergResult<Plan> {
    if selection.from_snapshot_id_exclusive.is_none()
        && selection.to_snapshot_id_inclusive.is_none()
        && table.current_snapshot().is_none()
    {
        return Ok(Plan::empty());
    }

    let to_snapshot = match selection.to_snapshot_id_inclusive {
        Some(id) => table.snapshot_by_id(id).ok_or_else(|| {
            err_invalid_input(format!("End snapshot not found in table metadata: {id}"))
        })?,
        None => table.current_snapshot().ok_or_else(|| {
            err_invalid_input("End snapshot is not set and table has no current snapshot")
        })?,
    };

    if let Some(from) = selection.from_snapshot_id_exclusive
        && !table
            .ancestors(to_snapshot)
            .any(|s| s.parent_snapshot_id == Some(from))
    {
        return Err(err_invalid_input(format!(
            "Starting snapshot (exclusive) {from} is not a parent ancestor of end snapshot {}",
            to_snapshot.snapshot_id
        )));
    }

    let append_snapshots: Vec<&Snapshot> = table
        .ancestors(to_snapshot)
        .take_while(|s| Some(s.snapshot_id) != selection.from_snapshot_id_exclusive)
        .filter(|s| s.operation() == Some("append"))
        .collect();

    let append_ids: PlHashSet<i64> = append_snapshots.iter().map(|s| s.snapshot_id).collect();

    let mut seen = PlHashSet::default();
    let mut manifests = vec![];
    for snapshot in &append_snapshots {
        for m in read_manifest_list(storage, snapshot).await? {
            if m.content == MANIFEST_CONTENT_DATA
                && m.added_snapshot_id
                    .is_some_and(|id| append_ids.contains(&id))
                && seen.insert(m.path.clone())
            {
                manifests.push(m);
            }
        }
    }

    plan_manifests(storage, table, manifests, options, |entry| {
        entry.status == STATUS_ADDED && entry.snapshot_id.is_some_and(|id| append_ids.contains(&id))
    })
    .await
}

async fn read_manifest_list(
    storage: &Storage,
    snapshot: &Snapshot,
) -> IcebergResult<Vec<ManifestFile>> {
    let Some(path) = &snapshot.manifest_list else {
        return Err(err_not_implemented(
            "snapshots without a manifest list (format v1 inline manifests)",
        ));
    };
    let bytes = storage.get(path).await?;
    parse_manifest_list(&bytes).map_err(|e| with_context(e, format_args!("manifest list {path}")))
}

struct EntryView {
    status: i32,
    snapshot_id: Option<i64>,
}

async fn plan_manifests(
    storage: &Storage,
    table: &Table,
    manifests: Vec<ManifestFile>,
    options: &PlanOptions,
    entry_filter: impl Fn(&EntryView) -> bool,
) -> IcebergResult<Plan> {
    let mut stats = PlanStats {
        manifests: manifests.len(),
        ..Default::default()
    };
    let pruner = options.pruner.as_ref().filter(|p| !p.is_trivial());
    let schema = options.pruner_schema.as_ref();

    // Partition-summary pruning, with each manifest's own spec. A delete in a partition applies
    // only to data files of that partition. Manifests of specs without a non-void field (global
    // equality deletes) and summaries that cannot exclude a partition are kept.
    let manifests: Vec<ManifestFile> = match pruner {
        None => manifests,
        Some(pruner) => manifests
            .into_iter()
            .filter(|m| {
                let keep = table
                    .specs
                    .get(&m.spec_id)
                    .is_none_or(|spec| pruner.manifest_might_match(m, spec, schema));
                if !keep {
                    stats.manifests_pruned += 1;
                    if m.content == MANIFEST_CONTENT_DELETES {
                        stats.delete_manifests_pruned += 1;
                    }
                }
                keep
            })
            .collect(),
    };

    // Delete manifests older than all data are irrelevant (`_check_sequence_number`).
    let min_data_sequence_number = manifests
        .iter()
        .filter(|m| m.content == MANIFEST_CONTENT_DATA)
        .map(|m| m.min_sequence_number)
        .min()
        .unwrap_or(0);

    let manifests: Vec<ManifestFile> = manifests
        .into_iter()
        .filter(|m| {
            m.content == MANIFEST_CONTENT_DATA
                || (m.content == MANIFEST_CONTENT_DELETES
                    && m.sequence_number >= min_data_sequence_number)
        })
        .collect();

    let mut stats_field_ids = options.stats_field_ids.clone();
    if let Some(pruner) = pruner {
        stats_field_ids.extend(pruner.field_ids());
    }
    let stats_field_ids = Arc::new(stats_field_ids);

    let decoded: Vec<_> = futures::stream::iter(manifests.into_iter().map(|manifest| {
        let storage = storage.clone();
        let stats_field_ids = stats_field_ids.clone();
        async move {
            let bytes = storage.get(&manifest.path).await?;
            let path = manifest.path.clone();
            let decoded = crate::iceberg::runtime::spawn(async move {
                parse_manifest(&bytes, &stats_field_ids)
                    .map_err(|e| with_context(e, format_args!("manifest {path}")))
            })
            .await
            .map_err(|e| err_invalid_data(format!("manifest decode task failed: {e}")))??;
            IcebergResult::Ok((manifest, decoded))
        }
    }))
    .buffered(MANIFEST_CONCURRENCY)
    .try_collect()
    .await?;

    let partition_keys = PartitionKeys::new(table);
    let mut data_files = vec![];
    let mut delete_index = DeleteFileIndex::default();
    let mut equality_index = EqualityIndex::default();

    for (manifest, mut decoded) in decoded {
        assign_first_row_ids(manifest.first_row_id, &mut decoded.entries)
            .map_err(|e| with_context(e, format_args!("manifest {}", manifest.path)))?;
        let spec = table.specs.get(&manifest.spec_id).ok_or_else(|| {
            err_invalid_data(format!("partition spec {} not found", manifest.spec_id))
        })?;
        let partition_order = partition_order(&decoded.partition_field_ids, spec)
            .map_err(|e| with_context(e, format_args!("manifest {}", manifest.path)))?;
        let decimal_fields = decimal_partition_fields(table, spec);

        for mut entry in decoded.entries {
            // Inheritance from the manifest list (`_inherit_from_manifest`).
            if entry.snapshot_id.is_none() {
                entry.snapshot_id = manifest.added_snapshot_id;
            }
            let inherit = manifest.sequence_number == 0 || entry.status == STATUS_ADDED;
            if entry.sequence_number.is_none() && inherit {
                entry.sequence_number = Some(manifest.sequence_number);
            }

            if !entry_filter(&EntryView {
                status: entry.status,
                snapshot_id: entry.snapshot_id,
            }) {
                continue;
            }

            let mut file = entry.file;
            file.partition = partition_order
                .iter()
                .zip(&decimal_fields)
                .map(|(i, is_decimal)| {
                    let value = file.partition.get(*i).cloned().flatten();
                    match value {
                        Some(Datum::Bytes(b) | Datum::Fixed(b)) if *is_decimal => {
                            Some(Datum::Bytes(minimal_twos_complement(&b).to_vec()))
                        },
                        v => v,
                    }
                })
                .collect();
            let sequence_number = entry.sequence_number;

            match file.content {
                // PyIceberg plans no data file without records.
                CONTENT_DATA if file.record_count == 0 => {},
                CONTENT_DATA => {
                    if let Some(pruner) = pruner
                        && !pruner.file_might_match(
                            manifest.spec_id,
                            spec,
                            schema,
                            &file.partition,
                            &file,
                        )
                    {
                        stats.data_files_pruned += 1;
                        continue;
                    }
                    data_files.push((manifest.spec_id, sequence_number, file))
                },
                // Empty delete files (and deletion vectors) delete nothing; PyIceberg also
                // skips them.
                CONTENT_POSITION_DELETES if file.record_count == 0 => {},
                CONTENT_POSITION_DELETES => {
                    let sequence_number = match sequence_number {
                        Some(n) => n,
                        None if options.contract == Contract::V2 => {
                            return Err(err_not_implemented(format!(
                                "position delete file '{}' has no data sequence number",
                                file.file_path
                            )));
                        },
                        None => 0,
                    };
                    delete_index.add(&partition_keys, manifest.spec_id, sequence_number, file)?
                },
                CONTENT_EQUALITY_DELETES if options.contract == Contract::V1 => {
                    return Err(err_not_implemented(format!(
                        "equality delete files ({})",
                        file.file_path
                    )));
                },
                CONTENT_EQUALITY_DELETES if file.record_count == 0 => {},
                CONTENT_EQUALITY_DELETES => {
                    let sequence_number = sequence_number.ok_or_else(|| {
                        err_not_implemented(format!(
                            "equality delete file '{}' has no data sequence number",
                            file.file_path
                        ))
                    })?;
                    // A spec without a non-void field is unpartitioned: every partition.
                    let scope = if spec.fields.iter().all(|f| f.transform == Transform::Void) {
                        None
                    } else {
                        Some(partition_keys.key(manifest.spec_id, &file.partition)?)
                    };
                    equality_index.add(scope, sequence_number, file);
                },
                other => {
                    return Err(err_invalid_data(format!(
                        "unknown data file content {other} ({})",
                        file.file_path
                    )));
                },
            }
        }
    }

    let equality_index = equality_index.finish();
    let mut equality_starts = vec![];
    let mut tasks = data_files
        .into_iter()
        .map(|(spec_id, sequence_number, file)| {
            if !equality_index.is_empty() {
                equality_starts.push(equality_index.starts(
                    &partition_keys,
                    spec_id,
                    sequence_number,
                    &file,
                )?);
            }
            let deletes = delete_index.for_data_file(
                &partition_keys,
                spec_id,
                sequence_number.unwrap_or(0),
                &file,
            )?;
            if options.contract == Contract::V2 && sequence_number.is_none() && !deletes.is_empty()
            {
                return Err(err_not_implemented(format!(
                    "data file '{}' has no data sequence number",
                    file.file_path
                )));
            }
            Ok(FileTask {
                deletes,
                spec_id,
                partition: file.partition.clone(),
                sequence_number,
                file,
                equality_groups: vec![],
            })
        })
        .collect::<IcebergResult<Vec<_>>>()?;

    let (equality_groups, task_groups) = equality_index.group(&equality_starts)?;
    for (task, groups) in tasks.iter_mut().zip(task_groups) {
        task.equality_groups = groups;
    }
    Ok(Plan {
        tasks,
        equality_groups,
        stats,
    })
}

/// First row IDs (Iceberg spec, "First Row ID Inheritance", as Iceberg Java's `ManifestReader`):
/// a data file without one takes the manifest's, plus the record counts of the files before it in
/// the manifest that took one. Without a manifest first row ID, no file has one. `entries` are the
/// live entries of one manifest as written, before any is filtered or pruned. A negative record
/// count, or a range of row IDs that does not fit in an `i64`, is refused as not implemented.
fn assign_first_row_ids(
    first_row_id: Option<i64>,
    entries: &mut [ManifestEntry],
) -> IcebergResult<()> {
    let Some(mut next) = first_row_id else {
        for entry in entries {
            entry.file.first_row_id = None;
        }
        return Ok(());
    };
    for entry in entries {
        let file = &mut entry.file;
        if file.content == CONTENT_DATA && file.first_row_id.is_none() {
            file.first_row_id = Some(next);
            let count = file.record_count;
            if count < 0 {
                return Err(err_not_implemented(format!(
                    "negative manifest record_count {count} ({})",
                    file.file_path
                )));
            }
            next = next.checked_add(count).ok_or_else(|| {
                err_not_implemented(format!(
                    "row IDs past i64::MAX: {count} rows from first row ID {next} ({})",
                    file.file_path
                ))
            })?;
        }
    }
    Ok(())
}

/// For each field of `spec`, the index of its value in the decoded partition tuple. Matches by
/// field ID when the writer recorded them, otherwise by position. A spec field without a value in
/// the tuple is refused: treating it as null would prune and fill in constants wrongly.
fn partition_order(
    decoded_field_ids: &[Option<i32>],
    spec: &PartitionSpec,
) -> IcebergResult<Vec<usize>> {
    let by_id = decoded_field_ids.iter().all(|id| id.is_some()) && !decoded_field_ids.is_empty();
    spec.fields
        .iter()
        .enumerate()
        .map(|(i, field)| {
            let index = if by_id {
                decoded_field_ids
                    .iter()
                    .position(|id| *id == Some(field.field_id))
            } else {
                (i < decoded_field_ids.len()).then_some(i)
            };
            index.ok_or_else(|| {
                err_not_implemented(format!(
                    "partition field {} not found in manifest partition tuple",
                    field.field_id
                ))
            })
        })
        .collect()
}

/// For each field of `spec`, whether its values are decimals.
fn decimal_partition_fields(table: &Table, spec: &PartitionSpec) -> Vec<bool> {
    spec.fields
        .iter()
        .map(|field| {
            matches!(
                field.transform,
                Transform::Identity | Transform::Truncate(_)
            ) && table.schemas.values().any(|schema| {
                schema.field_by_id(field.source_id).is_some_and(|f| {
                    matches!(f.field_type, Type::Primitive(PrimitiveType::Decimal { .. }))
                })
            })
        })
        .collect()
}

/// Strip redundant sign-extension bytes from a big-endian two's-complement integer. Decimal
/// partition values are Avro `fixed` sized by the precision, so widening the precision (e.g.
/// `decimal(9, 2)` → `decimal(10, 2)`) changes the encoding of equal values: data and delete
/// files written before and after must still match by partition.
fn minimal_twos_complement(be: &[u8]) -> &[u8] {
    let redundant = be
        .windows(2)
        .take_while(|w| (w[0] == 0x00 && w[1] & 0x80 == 0) || (w[0] == 0xFF && w[1] & 0x80 != 0))
        .count();
    &be[redundant..]
}

impl Plan {
    fn empty() -> Self {
        Self {
            tasks: vec![],
            equality_groups: vec![],
            stats: PlanStats::default(),
        }
    }
}

/// The scope of an equality delete file: one partition, or every partition (`None`).
type Scope = Option<PartitionKey>;

/// Equality delete files, per scope by data sequence number.
#[derive(Default)]
struct EqualityIndex {
    /// By path: a delete file listed in several manifests applies once.
    by_scope: PlHashMap<Scope, PlIndexMap<String, (i64, Arc<DataFile>)>>,
}

impl EqualityIndex {
    fn add(&mut self, scope: Scope, sequence_number: i64, file: DataFile) {
        let files = self.by_scope.entry(scope).or_default();
        match files.get_mut(&file.file_path) {
            Some(entry) if entry.0 >= sequence_number => {},
            Some(entry) => *entry = (sequence_number, Arc::new(file)),
            None => {
                files.insert(file.file_path.clone(), (sequence_number, Arc::new(file)));
            },
        }
    }

    fn finish(self) -> SortedEqualityIndex {
        let mut forms = DeleteKeyForms::default();
        let by_scope = self
            .by_scope
            .into_iter()
            .map(|(scope, files)| {
                if let Some(key) = &scope {
                    forms.add(key);
                }
                let mut files: Vec<_> = files.into_values().collect();
                files.sort_by_key(|(sequence_number, _)| *sequence_number);
                (scope, files)
            })
            .collect();
        SortedEqualityIndex { by_scope, forms }
    }
}

struct SortedEqualityIndex {
    /// Sorted by data sequence number.
    by_scope: PlHashMap<Scope, Vec<(i64, Arc<DataFile>)>>,
    /// Of the partition scopes.
    forms: DeleteKeyForms,
}

impl SortedEqualityIndex {
    fn is_empty(&self) -> bool {
        self.by_scope.is_empty()
    }

    /// The scopes of a data file with deletes newer than it, each with the position of the
    /// first of them. Errors if the data file has no sequence number and a scope of it has
    /// deletes.
    fn starts(
        &self,
        keys: &PartitionKeys,
        spec_id: i32,
        sequence_number: Option<i64>,
        file: &DataFile,
    ) -> IcebergResult<Vec<(Scope, usize)>> {
        let mut scopes = vec![None];
        if self.forms.contains(spec_id) {
            let key = keys.key(spec_id, &file.partition)?;
            // Refused only if a delete of an uncertain scope can apply.
            for other in self.forms.uncertain(&key, self.by_scope.keys().flatten()) {
                if let Some((s, delete)) = self
                    .by_scope
                    .get(&Some(other.clone()))
                    .and_then(|d| d.last())
                    && sequence_number.is_none_or(|n| *s > n)
                {
                    return Err(incomparable_partitions(delete, file));
                }
            }
            scopes.push(Some(key));
        }
        let mut starts = vec![];
        for scope in scopes {
            let Some(deletes) = self.by_scope.get(&scope) else {
                continue;
            };
            let sequence_number = sequence_number.ok_or_else(|| {
                err_not_implemented(format!(
                    "data file '{}' has no data sequence number",
                    file.file_path
                ))
            })?;
            let start = deletes.partition_point(|(s, _)| *s <= sequence_number);
            if start < deletes.len() {
                starts.push((scope, start));
            }
        }
        Ok(starts)
    }

    /// The groups of the deletes that apply to the data files, and per data file its groups.
    /// Groups are numbered as `_planning.group_equality_deletes` numbers them.
    fn group(
        &self,
        file_starts: &[Vec<(Scope, usize)>],
    ) -> IcebergResult<(Vec<EqualityGroup>, Vec<Vec<u32>>)> {
        // Scope -> the start positions that data files use, in order of first use.
        let mut starts: PlIndexMap<&Scope, PlHashSet<usize>> = PlIndexMap::default();
        for (scope, start) in file_starts.iter().flatten() {
            starts.entry(scope).or_default().insert(*start);
        }

        let mut groups: Vec<EqualityGroup> = vec![];
        let mut group_index: PlHashMap<(Vec<i32>, &Scope), u32> = PlHashMap::default();
        // (scope, start) -> the groups of the deletes from `start` on.
        let mut groups_from: PlHashMap<(&Scope, usize), Vec<u32>> = PlHashMap::default();
        for (scope, scope_starts) in starts {
            let deletes = &self.by_scope[scope];
            let mut wanted: Vec<usize> = scope_starts.into_iter().collect();
            wanted.sort_unstable();
            let mut seen = std::collections::BTreeSet::new();
            for position in (wanted[0]..deletes.len()).rev() {
                let (sequence_number, file) = &deletes[position];
                if file.file_format != "PARQUET" {
                    return Err(err_not_implemented(format!(
                        "equality delete file format {} ({})",
                        file.file_format, file.file_path
                    )));
                }
                if file.equality_ids.is_empty() {
                    return Err(err_invalid_data(format!(
                        "equality delete file without equality field IDs ({})",
                        file.file_path
                    )));
                }
                let mut ids = file.equality_ids.clone();
                ids.sort_unstable();
                ids.dedup();
                let next = groups.len() as u32;
                let group = *group_index.entry((ids.clone(), scope)).or_insert(next);
                if group == next {
                    groups.push(EqualityGroup {
                        equality_ids: ids,
                        files: PlIndexMap::default(),
                    });
                }
                groups[group as usize]
                    .files
                    .insert(file.file_path.clone(), (*sequence_number, file.clone()));
                seen.insert(group);
                if wanted.last() == Some(&position) {
                    wanted.pop();
                    groups_from.insert((scope, position), seen.iter().copied().collect());
                }
            }
        }

        let per_file = file_starts
            .iter()
            .map(|file_starts| {
                let mut groups: Vec<u32> = file_starts
                    .iter()
                    .flat_map(|(scope, start)| &groups_from[&(scope, *start)])
                    .copied()
                    .collect();
                groups.sort_unstable();
                groups.dedup();
                groups
            })
            .collect();
        Ok((groups, per_file))
    }
}

/// Position delete files (including deletion vectors) indexed by partition and by referenced
/// data file.
#[derive(Default)]
struct DeleteFileIndex {
    by_partition: PlHashMap<PartitionKey, PositionDeletes>,
    /// Of the keys of `by_partition`.
    forms: DeleteKeyForms,
    /// By referenced data file, then by spec ID. The partition tuple is compared when the data
    /// file is planned.
    by_path: PlHashMap<String, PlHashMap<i32, PositionDeletes>>,
}

/// A delete file with its data sequence number.
type SequencedFile = (i64, Arc<DataFile>);

#[derive(Default)]
struct PositionDeletes {
    /// Sorted by sequence number once indexing is done.
    files: Vec<SequencedFile>,
    sorted: bool,
}

impl PositionDeletes {
    fn add(&mut self, sequence_number: i64, file: Arc<DataFile>) {
        self.files.push((sequence_number, file));
        self.sorted = false;
    }

    /// Delete files with a sequence number `>=` the data file's.
    fn filter_by_seq(&mut self, sequence_number: i64) -> impl Iterator<Item = &Arc<DataFile>> {
        self.split_by_seq(sequence_number).1.iter().map(|(_, f)| f)
    }

    /// Delete files with a sequence number `<` and `>=` the data file's.
    fn split_by_seq(&mut self, sequence_number: i64) -> (&[SequencedFile], &[SequencedFile]) {
        if !self.sorted {
            self.files.sort_by_key(|(seq, _)| *seq);
            self.sorted = true;
        }
        let start = self
            .files
            .partition_point(|(seq, _)| *seq < sequence_number);
        self.files.split_at(start)
    }
}

impl DeleteFileIndex {
    fn add(
        &mut self,
        keys: &PartitionKeys,
        spec_id: i32,
        sequence_number: i64,
        file: DataFile,
    ) -> IcebergResult<()> {
        let file = Arc::new(file);
        match referenced_data_file(&file) {
            Some(path) => self
                .by_path
                .entry(path)
                .or_default()
                .entry(spec_id)
                .or_default(),
            None => {
                let key = keys.key(spec_id, &file.partition)?;
                if !self.by_partition.contains_key(&key) {
                    self.forms.add(&key);
                }
                self.by_partition.entry(key).or_default()
            },
        }
        .add(sequence_number, file);
        Ok(())
    }

    fn for_data_file(
        &mut self,
        keys: &PartitionKeys,
        spec_id: i32,
        sequence_number: i64,
        data_file: &DataFile,
    ) -> IcebergResult<Vec<Arc<DataFile>>> {
        let mut out = vec![];
        if self.by_partition.is_empty() && self.by_path.is_empty() {
            return Ok(out);
        }

        let by_path = self.by_path.get_mut(&data_file.file_path);
        if by_path.is_none() && !self.forms.contains(spec_id) {
            return Ok(out);
        }
        let key = keys.key(spec_id, &data_file.partition)?;
        if self.forms.contains(spec_id) {
            // Refused only if a delete of an uncertain partition can apply.
            let uncertain: Vec<_> = (self.forms)
                .uncertain(&key, self.by_partition.keys())
                .into_iter()
                .cloned()
                .collect();
            for other in uncertain {
                if let Some(delete) = self.by_partition.get_mut(&other).and_then(|deletes| {
                    deletes
                        .filter_by_seq(sequence_number)
                        .find(|d| applies_to_data_file(d, &data_file.file_path))
                }) {
                    return Err(incomparable_partitions(delete, data_file));
                }
            }
            if let Some(deletes) = self.by_partition.get_mut(&key) {
                out.extend(
                    deletes
                        .filter_by_seq(sequence_number)
                        .filter(|d| applies_to_data_file(d, &data_file.file_path))
                        .cloned(),
                );
            }
        }

        // Iceberg Java fails the scan on a delete that names this file under another spec or
        // partition, and on an older deletion vector of this file.
        for (delete_spec_id, deletes) in by_path.into_iter().flatten() {
            let (older, newer) = deletes.split_by_seq(sequence_number);
            if let Some((_, vector)) = older.iter().find(|(_, d)| d.file_format == "PUFFIN") {
                return Err(err_not_implemented(format!(
                    "deletion vector '{}' is older than its data file '{}'",
                    vector.file_path, data_file.file_path
                )));
            }
            for (_, delete) in newer {
                let same_partition = if *delete_spec_id == spec_id {
                    keys.key(spec_id, &delete.partition)?.equals(&key)
                } else {
                    Some(false)
                };
                match same_partition {
                    Some(true) => out.push(delete.clone()),
                    Some(false) => {
                        return Err(err_not_implemented(format!(
                            "delete file '{}' names data file '{}' of another partition spec \
                            or partition",
                            delete.file_path, data_file.file_path
                        )));
                    },
                    None => return Err(incomparable_partitions(delete, data_file)),
                }
            }
        }

        // A delete file listed in several manifests applies once. Deletion vectors in one
        // Puffin file differ by offset.
        if out.len() > 1 {
            let mut seen = PlHashSet::default();
            out.retain(|d| seen.insert((d.file_path.clone(), d.content_offset)));
        }

        Ok(out)
    }
}

/// A partition tuple of one spec, compared field by field. Keys that are `==` are equal
/// partitions. [`PartitionKey::equals`] also tells the ones that cannot be compared.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PartitionKey {
    spec_id: i32,
    values: Vec<PartitionValue>,
}

impl PartitionKey {
    /// Whether two partitions are equal, `None` if that cannot be told.
    fn equals(&self, other: &PartitionKey) -> Option<bool> {
        if self.spec_id != other.spec_id {
            return Some(false);
        }
        let mut known = true;
        for (a, b) in self.values.iter().zip(&other.values) {
            match a.equals(b) {
                Some(false) => return Some(false),
                Some(true) => {},
                None => known = false,
            }
        }
        known.then_some(true)
    }

    fn has_stored_zero_or_nan(&self) -> bool {
        self.values
            .iter()
            .any(|v| matches!(v, PartitionValue::Stored(s) if s.is_zero() || s.is_nan()))
    }

    /// The key with every stored zero or NaN float made `+0.0` or one NaN.
    fn with_canonical_floats(&self) -> PartitionKey {
        let values = self
            .values
            .iter()
            .map(|v| match v {
                PartitionValue::Stored(s) => PartitionValue::Stored(s.canonical()),
                v => v.clone(),
            })
            .collect();
        PartitionKey {
            spec_id: self.spec_id,
            values,
        }
    }
}

/// A partition value by its logical value: a writer may encode one value in several Avro types
/// (int or long, float or double, a uuid as bytes or text, a decimal as bytes, int or long).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum PartitionValue {
    Null,
    Bool(bool),
    Int(i64),
    /// Bits of the value as a double; every NaN has the same bits, -0.0 differs from 0.0.
    Float(u64),
    /// Unscaled value.
    Decimal(i128),
    String(String),
    Bytes(Vec<u8>),
    /// A value of a field without a value class, as stored.
    Stored(StoredValue),
    /// A value that does not fit the value class of its field, as stored.
    Unfit(StoredValue),
}

impl PartitionValue {
    /// Whether two values of one field are equal, `None` if that cannot be told. Identical
    /// values are equal. A value without a value class differs from another of its Avro type
    /// and width, except `+0.0` from `-0.0` and a NaN from another NaN.
    fn equals(&self, other: &PartitionValue) -> Option<bool> {
        use PartitionValue as V;
        if self == other {
            return Some(true);
        }
        match (self, other) {
            (V::Null, _) | (_, V::Null) => Some(false),
            (V::Stored(a), V::Stored(b)) => (a.avro_type() == b.avro_type()
                && !(a.is_zero() && b.is_zero())
                && !(a.is_nan() && b.is_nan()))
            .then_some(false),
            (V::Stored(_) | V::Unfit(_), _) | (_, V::Stored(_) | V::Unfit(_)) => None,
            _ => Some(false),
        }
    }
}

/// A partition value as stored, floats by their bits.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum StoredValue {
    Bool(bool),
    Int(i32),
    Long(i64),
    Float(u32),
    Double(u64),
    String(String),
    Bytes(Vec<u8>),
    Fixed(Vec<u8>),
}

impl StoredValue {
    fn new(datum: &Datum) -> Self {
        match datum {
            Datum::Bool(v) => Self::Bool(*v),
            Datum::Int(v) => Self::Int(*v),
            Datum::Long(v) => Self::Long(*v),
            Datum::Float(v) => Self::Float(v.to_bits()),
            Datum::Double(v) => Self::Double(v.to_bits()),
            Datum::String(v) => Self::String(v.clone()),
            Datum::Bytes(v) => Self::Bytes(v.clone()),
            Datum::Fixed(v) => Self::Fixed(v.clone()),
        }
    }

    /// The Avro type, and the width of a `fixed`.
    fn avro_type(&self) -> (u8, usize) {
        match self {
            Self::Bool(_) => (0, 0),
            Self::Int(_) => (1, 0),
            Self::Long(_) => (2, 0),
            Self::Float(_) => (3, 0),
            Self::Double(_) => (4, 0),
            Self::String(_) => (5, 0),
            Self::Bytes(_) => (6, 0),
            Self::Fixed(v) => (7, v.len()),
        }
    }

    fn is_zero(&self) -> bool {
        match self {
            Self::Float(bits) => f32::from_bits(*bits) == 0.0,
            Self::Double(bits) => f64::from_bits(*bits) == 0.0,
            _ => false,
        }
    }

    fn is_nan(&self) -> bool {
        match self {
            Self::Float(bits) => f32::from_bits(*bits).is_nan(),
            Self::Double(bits) => f64::from_bits(*bits).is_nan(),
            _ => false,
        }
    }

    /// `+0.0` for a zero, one NaN for a NaN, else the value.
    fn canonical(&self) -> StoredValue {
        match self {
            Self::Float(_) if self.is_zero() => Self::Float(0.0f32.to_bits()),
            Self::Float(_) if self.is_nan() => Self::Float(f32::NAN.to_bits()),
            Self::Double(_) if self.is_zero() => Self::Double(0.0f64.to_bits()),
            Self::Double(_) if self.is_nan() => Self::Double(f64::NAN.to_bits()),
            v => v.clone(),
        }
    }
}

/// The partition keys of deletes, to find those a data file's key cannot be compared with.
#[derive(Default)]
struct DeleteKeyForms {
    /// Per spec and field, the forms of the values.
    by_spec: PlHashMap<i32, Vec<FieldForms>>,
    /// The keys with a stored zero or NaN float, by [`PartitionKey::with_canonical_floats`].
    by_canonical_floats: PlHashMap<PartitionKey, Vec<PartitionKey>>,
}

#[derive(Clone, Default)]
struct FieldForms {
    /// [`StoredValue::avro_type`] of each [`PartitionValue::Stored`], distinct.
    stored_types: Vec<(u8, usize)>,
    unfit: bool,
}

impl DeleteKeyForms {
    /// Adds a key, once.
    fn add(&mut self, key: &PartitionKey) {
        let forms = self
            .by_spec
            .entry(key.spec_id)
            .or_insert_with(|| vec![FieldForms::default(); key.values.len()]);
        for (form, value) in forms.iter_mut().zip(&key.values) {
            match value {
                PartitionValue::Stored(v) if !form.stored_types.contains(&v.avro_type()) => {
                    form.stored_types.push(v.avro_type())
                },
                PartitionValue::Unfit(_) => form.unfit = true,
                _ => {},
            }
        }
        if key.has_stored_zero_or_nan() {
            self.by_canonical_floats
                .entry(key.with_canonical_floats())
                .or_default()
                .push(key.clone());
        }
    }

    fn contains(&self, spec_id: i32) -> bool {
        self.by_spec.contains_key(&spec_id)
    }

    /// The keys of `delete_keys`, the keys added, that `key` cannot be compared with. Only an
    /// unfit value or another stored type scans `delete_keys`.
    fn uncertain<'a>(
        &'a self,
        key: &PartitionKey,
        delete_keys: impl IntoIterator<Item = &'a PartitionKey>,
    ) -> Vec<&'a PartitionKey> {
        let Some(forms) = self.by_spec.get(&key.spec_id) else {
            return vec![];
        };
        let other_types = forms
            .iter()
            .zip(&key.values)
            .any(|(form, value)| match value {
                PartitionValue::Null => false,
                PartitionValue::Unfit(_) => true,
                PartitionValue::Stored(v) => form.stored_types.iter().any(|t| *t != v.avro_type()),
                _ => form.unfit,
            });
        if other_types {
            return delete_keys
                .into_iter()
                .filter(|k| k.equals(key).is_none())
                .collect();
        }
        if !key.has_stored_zero_or_nan() {
            return vec![];
        }
        self.by_canonical_floats
            .get(&key.with_canonical_floats())
            .into_iter()
            .flatten()
            .filter(|k| *k != key)
            .collect()
    }
}

/// The refusal of a delete whose partition cannot be compared with its data file's.
fn incomparable_partitions(delete: &DataFile, data_file: &DataFile) -> FfiError {
    err_not_implemented(format!(
        "partition {:?} of delete file '{}' cannot be compared with partition {:?} of data file \
        '{}'",
        delete.partition, delete.file_path, data_file.partition, data_file.file_path
    ))
}

/// How the values of a partition field are compared.
#[derive(Clone, Copy, Debug, PartialEq)]
enum ValueClass {
    /// Always null (`void`, or a source of type `unknown`).
    Null,
    Bool,
    Int,
    Float,
    Decimal,
    String,
    Uuid,
    Bytes,
}

/// The value class of each field of each partition spec. `None` for a field whose class cannot
/// be told: its values are compared as stored.
pub struct PartitionKeys {
    by_spec: PlHashMap<i32, Vec<Option<ValueClass>>>,
}

impl PartitionKeys {
    pub fn new(table: &Table) -> Self {
        let by_spec = table
            .specs
            .iter()
            .map(|(spec_id, spec)| {
                let classes = spec
                    .fields
                    .iter()
                    .map(|field| match &field.transform {
                        Transform::Year
                        | Transform::Month
                        | Transform::Day
                        | Transform::Hour
                        | Transform::Bucket(_) => Some(ValueClass::Int),
                        Transform::Void => Some(ValueClass::Null),
                        Transform::Other(_) => None,
                        // The source field may have been promoted: every type it had, other
                        // than `unknown` (always null), has to give the same class.
                        Transform::Identity | Transform::Truncate(_) => {
                            let classes: Vec<_> = table
                                .schemas
                                .values()
                                .filter_map(|s| s.field_by_id(field.source_id))
                                .map(|f| value_class(&f.field_type))
                                .collect();
                            let mut known =
                                classes.iter().filter(|c| **c != Some(ValueClass::Null));
                            match known.next() {
                                Some(first) => {
                                    let first = (*first)?;
                                    known.all(|c| *c == Some(first)).then_some(first)
                                },
                                None => classes.first().copied().flatten(),
                            }
                        },
                    })
                    .collect();
                (*spec_id, classes)
            })
            .collect();
        Self { by_spec }
    }

    /// The key of a partition tuple of spec `spec_id`.
    pub fn key(&self, spec_id: i32, partition: &[Option<Datum>]) -> IcebergResult<PartitionKey> {
        let classes = self
            .by_spec
            .get(&spec_id)
            .ok_or_else(|| err_invalid_data(format!("partition spec {spec_id} not found")))?;
        let values = classes
            .iter()
            .zip(partition)
            .map(|(class, value)| match (class, value) {
                (_, None) => PartitionValue::Null,
                (None, Some(value)) => PartitionValue::Stored(StoredValue::new(value)),
                (Some(class), Some(value)) => partition_value(*class, Some(value))
                    .unwrap_or_else(|| PartitionValue::Unfit(StoredValue::new(value))),
            })
            .collect();
        Ok(PartitionKey { spec_id, values })
    }
}

fn value_class(ty: &Type) -> Option<ValueClass> {
    use PrimitiveType as P;
    Some(match ty.as_primitive()? {
        P::Boolean => ValueClass::Bool,
        P::Int
        | P::Long
        | P::Date
        | P::Time
        | P::Timestamp
        | P::Timestamptz
        | P::TimestampNs
        | P::TimestamptzNs => ValueClass::Int,
        P::Float | P::Double => ValueClass::Float,
        P::Decimal { .. } => ValueClass::Decimal,
        P::String => ValueClass::String,
        P::Uuid => ValueClass::Uuid,
        P::Fixed(_) | P::Binary => ValueClass::Bytes,
        P::Unknown => ValueClass::Null,
    })
}

/// The logical value of a partition value; `None` if it does not fit its class.
fn partition_value(class: ValueClass, value: Option<&Datum>) -> Option<PartitionValue> {
    use PartitionValue as V;
    let Some(value) = value else {
        return Some(V::Null);
    };
    let float = |v: f64| V::Float(if v.is_nan() { f64::NAN } else { v }.to_bits());
    Some(match (class, value) {
        (ValueClass::Null, _) => V::Null,
        (ValueClass::Bool, Datum::Bool(b)) => V::Bool(*b),
        (ValueClass::Int, Datum::Int(v)) => V::Int(i64::from(*v)),
        (ValueClass::Int, Datum::Long(v)) => V::Int(*v),
        (ValueClass::Float, Datum::Float(v)) => float(f64::from(*v)),
        (ValueClass::Float, Datum::Double(v)) => float(*v),
        (ValueClass::Decimal, Datum::Int(v)) => V::Decimal(i128::from(*v)),
        (ValueClass::Decimal, Datum::Long(v)) => V::Decimal(i128::from(*v)),
        (ValueClass::Decimal, Datum::Bytes(b) | Datum::Fixed(b)) => {
            V::Decimal(i128_from_be_bytes(b)?)
        },
        (ValueClass::String, Datum::String(s)) => V::String(s.clone()),
        (ValueClass::Uuid, Datum::Bytes(b) | Datum::Fixed(b)) if b.len() == 16 => {
            V::Bytes(b.clone())
        },
        (ValueClass::Uuid, Datum::String(s)) => V::Bytes(parse_uuid(s)?),
        (ValueClass::Bytes, Datum::Bytes(b) | Datum::Fixed(b)) => V::Bytes(b.clone()),
        (ValueClass::Bytes, Datum::String(s)) => V::Bytes(s.as_bytes().to_vec()),
        _ => return None,
    })
}

/// A big-endian two's-complement integer of at most 16 bytes.
fn i128_from_be_bytes(be: &[u8]) -> Option<i128> {
    if be.len() > 16 {
        return None;
    }
    let negative = be.first().is_some_and(|b| b & 0x80 != 0);
    let mut bytes = if negative { [0xFF; 16] } else { [0; 16] };
    bytes[16 - be.len()..].copy_from_slice(be);
    Some(i128::from_be_bytes(bytes))
}

/// The data file a delete file applies to, if it is limited to one.
pub fn referenced_data_file(file: &DataFile) -> Option<String> {
    if let Some(path) = &file.referenced_data_file {
        return Some(path.clone());
    }
    let lower = file.lower_bound(DELETE_FILE_PATH_FIELD_ID)?;
    let upper = file.upper_bound(DELETE_FILE_PATH_FIELD_ID)?;
    (lower == upper)
        .then(|| std::str::from_utf8(lower).ok().map(str::to_owned))
        .flatten()
}

/// Whether the `file_path` bounds of a position delete file can include `data_path`.
fn applies_to_data_file(delete: &DataFile, data_path: &str) -> bool {
    let (Some(lower), Some(upper)) = (
        delete.lower_bound(DELETE_FILE_PATH_FIELD_ID),
        delete.upper_bound(DELETE_FILE_PATH_FIELD_ID),
    ) else {
        return true;
    };
    let path = data_path.as_bytes();
    lower <= path && path <= upper
}

#[cfg(test)]
mod tests {
    use polars_io_ext_ffi::common::FfiErrorKind;

    use super::*;
    use crate::iceberg::spec::PartitionField;

    #[test]
    fn decimal_partition_keys_ignore_precision_width() {
        // 1.00 as `decimal(9, 2)` (4 bytes) and `decimal(10, 2)` (5 bytes).
        let narrow = [0x00, 0x00, 0x00, 0x64];
        let wide = [0x00, 0x00, 0x00, 0x00, 0x64];
        assert_eq!(minimal_twos_complement(&narrow), [0x64]);
        assert_eq!(minimal_twos_complement(&wide), [0x64]);

        // -1.00
        assert_eq!(minimal_twos_complement(&[0xFF, 0xFF, 0xFF, 0x9C]), [0x9C]);
        assert_eq!(
            minimal_twos_complement(&[0xFF, 0xFF, 0x00, 0x9C]),
            [0xFF, 0x00, 0x9C]
        );
        // 128 needs a leading zero byte.
        assert_eq!(minimal_twos_complement(&[0x00, 0x00, 0x80]), [0x00, 0x80]);
        assert_eq!(minimal_twos_complement(&[0x00]), [0x00]);
        assert_eq!(minimal_twos_complement(&[]), [] as [u8; 0]);
    }

    #[test]
    fn duplicate_delete_files_apply_once() {
        let delete = |path: &str, content_offset| DataFile {
            content: 1,
            file_path: path.into(),
            content_offset,
            ..Default::default()
        };
        let keys = PartitionKeys {
            by_spec: [(0, vec![])].into_iter().collect(),
        };
        let mut index = DeleteFileIndex::default();
        index.add(&keys, 0, 2, delete("d1.parquet", None)).unwrap();
        index.add(&keys, 0, 3, delete("d1.parquet", None)).unwrap();
        index.add(&keys, 0, 2, delete("d2.parquet", None)).unwrap();
        index
            .add(&keys, 0, 2, delete("dv.puffin", Some(4)))
            .unwrap();
        index
            .add(&keys, 0, 2, delete("dv.puffin", Some(40)))
            .unwrap();

        let data_file = DataFile {
            file_path: "data.parquet".into(),
            ..Default::default()
        };
        let mut paths = index
            .for_data_file(&keys, 0, 1, &data_file)
            .unwrap()
            .iter()
            .map(|d| (d.file_path.clone(), d.content_offset))
            .collect::<Vec<_>>();
        paths.sort();
        assert_eq!(
            paths,
            [
                ("d1.parquet".to_string(), None),
                ("d2.parquet".to_string(), None),
                ("dv.puffin".to_string(), Some(4)),
                ("dv.puffin".to_string(), Some(40)),
            ]
        );
    }

    #[test]
    fn position_deletes_match_raw_paths_of_their_partition() {
        let keys = PartitionKeys {
            by_spec: [(0, vec![]), (1, vec![Some(ValueClass::Int)])]
                .into_iter()
                .collect(),
        };
        let delete = |path: &str, spec_id: i32, referenced: Option<&str>, bounds: &[&str]| {
            let file = DataFile {
                content: 1,
                file_path: path.into(),
                file_format: "PARQUET".into(),
                partition: if spec_id == 1 {
                    vec![Some(Datum::Int(7))]
                } else {
                    vec![]
                },
                referenced_data_file: referenced.map(Into::into),
                lower_bounds: bounds
                    .first()
                    .map(|b| (DELETE_FILE_PATH_FIELD_ID, b.as_bytes().to_vec()))
                    .into_iter()
                    .collect(),
                upper_bounds: bounds
                    .last()
                    .map(|b| (DELETE_FILE_PATH_FIELD_ID, b.as_bytes().to_vec()))
                    .into_iter()
                    .collect(),
                ..Default::default()
            };
            (spec_id, file)
        };
        let mut index = DeleteFileIndex::default();
        for (spec_id, file) in [
            delete("shared", 1, None, &["file://C:/a", "file://C:/c"]),
            delete("referenced", 1, Some("file://C:/b"), &[]),
            delete("by_bounds", 1, None, &["file://C:/b", "file://C:/b"]),
            delete("outside", 1, None, &["file://C:/c", "file://C:/d"]),
        ] {
            index.add(&keys, spec_id, 2, file).unwrap();
        }

        // Paths are compared as written.
        for (data_path, expect) in [
            ("file://C:/b", &["by_bounds", "referenced", "shared"][..]),
            ("file:///C:/b", &[][..]),
        ] {
            let data_file = DataFile {
                file_path: data_path.into(),
                partition: vec![Some(Datum::Long(7))],
                ..Default::default()
            };
            let mut paths = index
                .for_data_file(&keys, 1, 1, &data_file)
                .unwrap()
                .iter()
                .map(|d| d.file_path.clone())
                .collect::<Vec<_>>();
            paths.sort();
            assert_eq!(paths, expect);
        }

        // A delete naming the file under another spec or partition, or an older vector of it,
        // is refused; an older position delete file does not apply.
        let data_file = DataFile {
            file_path: "file://C:/b".into(),
            partition: vec![Some(Datum::Long(7))],
            ..Default::default()
        };
        let refused = |spec_id: i32, partition: &[Option<Datum>], format: &str, data_seq| {
            let (_, mut file) = delete("d", spec_id, Some("file://C:/b"), &[]);
            file.partition = partition.to_vec();
            file.file_format = format.into();
            let mut index = DeleteFileIndex::default();
            index.add(&keys, spec_id, 2, file).unwrap();
            match index.for_data_file(&keys, 1, data_seq, &data_file) {
                Ok(deletes) => {
                    assert!(deletes.is_empty());
                    false
                },
                Err(e) => e.kind() == FfiErrorKind::NOT_IMPLEMENTED,
            }
        };
        let other = [Some(Datum::Int(8))];
        assert!(refused(1, &other, "PARQUET", 2));
        assert!(refused(1, &other, "PUFFIN", 1));
        assert!(refused(0, &[], "PARQUET", 1));
        assert!(!refused(1, &other, "PARQUET", 3));
        assert!(refused(1, &[Some(Datum::Int(7))], "PUFFIN", 3));
        assert!(!refused(1, &[Some(Datum::Int(7))], "PARQUET", 3));
    }

    #[test]
    fn equality_deletes_apply_to_older_files_of_their_scope() {
        let keys = PartitionKeys {
            by_spec: [(0, vec![]), (1, vec![Some(ValueClass::Int)])]
                .into_iter()
                .collect(),
        };
        let delete = |path: &str| DataFile {
            content: CONTENT_EQUALITY_DELETES,
            file_path: path.into(),
            file_format: "PARQUET".into(),
            equality_ids: vec![1],
            ..Default::default()
        };
        let partition = |v: i64| Some(keys.key(1, &[Some(Datum::Long(v))]).unwrap());
        let mut index = EqualityIndex::default();
        index.add(None, 2, delete("global"));
        index.add(partition(7), 3, delete("p7"));
        // Listed twice: the greatest sequence number is kept.
        index.add(partition(7), 5, delete("p7"));
        index.add(partition(8), 4, delete("p8"));
        let index = index.finish();

        let data = |v: Option<i32>| DataFile {
            file_path: "data".into(),
            partition: v.map(|v| vec![Some(Datum::Int(v))]).unwrap_or_default(),
            ..Default::default()
        };
        // A delete applies to files with a smaller sequence number only.
        let a = index.starts(&keys, 1, Some(2), &data(Some(7))).unwrap();
        assert_eq!(a, [(partition(7), 0)]);
        let b = index.starts(&keys, 1, Some(5), &data(Some(7))).unwrap();
        assert!(b.is_empty());
        // Global deletes apply to every spec and partition.
        let c = index.starts(&keys, 0, Some(1), &data(None)).unwrap();
        assert_eq!(c, [(None, 0)]);

        let (groups, per_file) = index.group(&[a, b, c]).unwrap();
        let paths = |g: &EqualityGroup| g.files.values().map(|(s, _)| *s).collect::<Vec<_>>();
        assert_eq!(groups.len(), 2);
        assert_eq!(paths(&groups[0]), [5]);
        assert_eq!(paths(&groups[1]), [2]);
        assert_eq!(per_file, [vec![0], vec![], vec![1]]);
    }

    #[test]
    fn partition_values_compare_by_logical_value() {
        use ValueClass as C;
        let keys = PartitionKeys {
            by_spec: [(
                0,
                vec![
                    Some(C::Uuid),
                    Some(C::Decimal),
                    Some(C::Float),
                    Some(C::Int),
                ],
            )]
            .into_iter()
            .collect(),
        };
        let key = |values: [Datum; 4]| keys.key(0, &values.map(Some));
        let uuid: Vec<u8> = (0..16).collect();
        let text = "00010203-0405-0607-0809-0a0b0c0d0e0f";

        // A uuid as bytes or text, a decimal as bytes or int, int or long.
        assert_eq!(
            key([
                Datum::Bytes(uuid.clone()),
                Datum::Bytes(vec![0x00, 0x00, 0x64]),
                Datum::Double(1.5),
                Datum::Int(7),
            ])
            .unwrap(),
            key([
                Datum::String(text.into()),
                Datum::Int(100),
                Datum::Float(1.5),
                Datum::Long(7),
            ])
            .unwrap(),
        );
        // Every NaN is one value, -0.0 is not 0.0.
        let float = |v: f64| {
            key([
                Datum::Bytes(uuid.clone()),
                Datum::Int(1),
                Datum::Double(v),
                Datum::Int(1),
            ])
            .unwrap()
        };
        assert_eq!(
            float(f64::NAN),
            float(f64::from_bits(0x7FF8_0000_0000_0001))
        );
        assert_eq!(float(f64::NAN), float(-f64::NAN));
        assert_ne!(float(-0.0), float(0.0));
        // A value that does not fit its class equals only the same stored value.
        let unfit = key([
            Datum::String("not a uuid".into()),
            Datum::Int(1),
            Datum::Double(1.0),
            Datum::Int(1),
        ])
        .unwrap();
        assert_eq!(unfit.equals(&unfit.clone()), Some(true));
        assert_eq!(unfit.equals(&float(1.0)), None);
        assert_eq!(unfit.equals(&float(2.0)), Some(false));
        // An unknown transform: values compared as stored.
        let unknown = PartitionKeys {
            by_spec: [(0, vec![None])].into_iter().collect(),
        };
        let equals = |a: Option<Datum>, b: Option<Datum>| {
            let a = unknown.key(0, &[a]).unwrap();
            a.equals(&unknown.key(0, &[b]).unwrap())
        };
        let (int, long) = (|v| Some(Datum::Int(v)), |v| Some(Datum::Long(v)));
        let double = |v| Some(Datum::Double(v));
        assert_eq!(equals(None, None), Some(true));
        assert_eq!(equals(int(1), int(1)), Some(true));
        assert_eq!(equals(double(f64::NAN), double(f64::NAN)), Some(true));
        assert_eq!(equals(None, int(1)), Some(false));
        assert_eq!(equals(int(1), int(2)), Some(false));
        assert_eq!(equals(double(1.0), double(f64::NAN)), Some(false));
        assert_eq!(equals(double(0.0), double(f64::NAN)), Some(false));
        // Another Avro type or `fixed` width, opposite zeros or two NaNs cannot be compared.
        let (bytes, fixed) = (
            |v: &[u8]| Some(Datum::Bytes(v.into())),
            |v: &[u8]| Some(Datum::Fixed(v.into())),
        );
        assert_eq!(equals(int(1), long(1)), None);
        assert_eq!(equals(bytes(&[1, 2]), fixed(&[1, 2])), None);
        assert_eq!(equals(fixed(&[0, 1]), fixed(&[0, 0, 1])), None);
        assert_eq!(equals(fixed(&[0, 1]), fixed(&[0, 2])), Some(false));
        assert_eq!(equals(double(0.0), double(-0.0)), None);
        assert_eq!(equals(double(f64::NAN), double(-f64::NAN)), None);
    }

    #[test]
    fn first_row_ids_are_inherited_over_the_manifest_as_written() {
        let entry = |record_count, first_row_id| ManifestEntry {
            status: STATUS_ADDED,
            snapshot_id: None,
            sequence_number: None,
            file_sequence_number: None,
            file: DataFile {
                record_count,
                first_row_id,
                ..Default::default()
            },
        };
        let ids = |first_row_id, mut entries: Vec<ManifestEntry>| {
            assign_first_row_ids(first_row_id, &mut entries).unwrap();
            entries
                .iter()
                .map(|e| e.file.first_row_id)
                .collect::<Vec<_>>()
        };
        // A stored ID is kept and takes no IDs. The first file takes IDs also when a filter
        // prunes it later.
        let entries = vec![
            entry(2, None),
            entry(4, Some(100)),
            entry(0, None),
            entry(3, None),
        ];
        assert_eq!(
            ids(Some(10), entries),
            [Some(10), Some(100), Some(12), Some(12)]
        );
        // A manifest without a first row ID: no file has one.
        assert_eq!(ids(None, vec![entry(2, Some(100))]), [None]);
        // A negative record count, or row IDs past `i64::MAX`, is refused as not implemented.
        for (first_row_id, record_count) in [(10, -1), (i64::MAX, 1)] {
            let err = assign_first_row_ids(Some(first_row_id), &mut [entry(record_count, None)]);
            assert_eq!(err.unwrap_err().kind(), FfiErrorKind::NOT_IMPLEMENTED);
        }
    }

    #[test]
    fn partition_order_refuses_missing_fields() {
        let field = |field_id| PartitionField {
            source_id: 1,
            field_id,
            transform: Transform::Identity,
        };
        let spec = PartitionSpec {
            fields: vec![field(1000), field(1001)],
        };

        assert_eq!(
            partition_order(&[Some(1001), Some(1000)], &spec).unwrap(),
            [1, 0]
        );
        assert_eq!(partition_order(&[None, None], &spec).unwrap(), [0, 1]);
        assert!(partition_order(&[Some(1000), Some(1002)], &spec).is_err());
        assert!(partition_order(&[None], &spec).is_err());
        assert!(partition_order(&[], &spec).is_err());
        assert!(
            partition_order(&[], &PartitionSpec { fields: vec![] })
                .unwrap()
                .is_empty()
        );
    }
}
