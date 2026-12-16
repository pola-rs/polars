//! The `plan` entry point: `resolve()` turns the planned files into the output contract of [`crate::iceberg::output`]. The
//! per-file data (identity-partition constants, `initial-default`s, statistics, deletes, row
//! count) follows the Python resolver (`IcebergScanResolver._to_dataset_scan_impl`).
use std::borrow::Cow;
use std::time::Instant;

use polars_arrow::array::{Array, BooleanArray, PrimitiveArray, new_null_array};
use polars_arrow::compute::concatenate::concatenate;
use polars_utils::aliases::{PlHashMap, PlHashSet};

use crate::iceberg::arrow_types::{null_count_dtype, table_fields, value_dtype};
use crate::iceberg::avro::Datum;
use crate::iceberg::error::{IcebergResult, err_invalid_data, err_not_implemented, with_context};
use crate::iceberg::expr::bind;
use crate::iceberg::host::{Host, Storage, normalize_path};
use crate::iceberg::json;
use crate::iceberg::manifest::DataFile;
use crate::iceberg::metadata::Table;
use crate::iceberg::output::{
    DeleteKind, DeleteRef, FilesTable, GroupFile, OutputGroup, OutputTesting, Resolved,
};
use crate::iceberg::planner::{
    FileTask, Plan, PlanOptions, plan_files, referenced_data_file, resolve_selection,
};
use crate::iceberg::prune::Pruner;
use crate::iceberg::request::{Request, selection};
use crate::iceberg::spec::{NestedField, PrimitiveType, Schema, Transform, Type};
use crate::iceberg::values::{
    bounds_array, bounds_supported, initial_default_array, partition_type_change_allowed,
    partition_values_array, skipping_upper_bound,
};

/// The plugin contract of the output.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Contract {
    V1,
    V2,
}

/// Testing only: `testing_fail` values. `io` and `panic` fail; the others, `iceberg.v2` only,
/// change the output (see [`OutputTesting`]).
enum TestingFail {
    Io,
    Panic,
    Output(OutputTesting),
}

fn testing_fail(request: &Request, contract: Contract) -> IcebergResult<Option<TestingFail>> {
    let Some(fail) = request.testing_fail.as_deref() else {
        return Ok(None);
    };
    let output = match (contract, fail) {
        (_, "io") => return Ok(Some(TestingFail::Io)),
        (_, "panic") => return Ok(Some(TestingFail::Panic)),
        (Contract::V2, "split_batches") => Some(OutputTesting::SplitBatches),
        (Contract::V2, other) => other
            .strip_prefix("malformed:")
            .map(|case| OutputTesting::Malformed(case.to_owned())),
        (Contract::V1, _) => None,
    };
    output
        .map(|o| Some(TestingFail::Output(o)))
        .ok_or_else(|| err_invalid_data(format!("unknown testing.fail value: {fail:?}")))
}

async fn load_table(
    host: &Host,
    request: &Request,
    fail: Option<&TestingFail>,
) -> IcebergResult<(Storage, Table)> {
    let location = request.metadata_location.as_str();
    let storage = host.get_storage(location).await?;

    match fail {
        Some(TestingFail::Panic) => panic!("testing panic requested"),
        Some(TestingFail::Io) => {
            let missing = format!("{location}.polars-iceberg-testing-missing");
            storage.head(&missing).await?;
            unreachable!("{missing} must not exist");
        },
        Some(TestingFail::Output(_)) | None => {},
    }

    let bytes = storage.get(location).await?;
    let table = decompress_metadata(&bytes)
        .and_then(|bytes| Table::parse(&bytes))
        .map_err(|e| with_context(e, location))?;
    Ok((storage, table))
}

/// Table metadata may be gzip-compressed (`*.gz.metadata.json`, `write.metadata.compression-codec`
/// = `gzip`); detected by the gzip magic bytes, as Java and PyIceberg do.
fn decompress_metadata(bytes: &[u8]) -> IcebergResult<Cow<'_, [u8]>> {
    if !bytes.starts_with(&[0x1F, 0x8B]) {
        return Ok(Cow::Borrowed(bytes));
    }
    crate::iceberg::avro::read_to_end_limited(
        flate2::read::MultiGzDecoder::new(bytes),
        bytes.len() * 8,
        crate::iceberg::avro::MAX_DECOMPRESSED_BYTES,
        "gzip-compressed table metadata",
    )
    .map(Cow::Owned)
}

/// Plan the scan of `request`; `schema_id` is that of `iceberg.v2`.
pub async fn resolve(
    host: Host,
    request: &Request,
    schema_id: Option<i32>,
    contract: Contract,
) -> IcebergResult<Resolved> {
    let fail = testing_fail(request, contract)?;
    let (storage, table) = load_table(&host, request, fail.as_ref()).await?;
    let selection = selection(request, schema_id);
    let resolved = resolve_selection(&table, &selection)?;
    let query = request;

    host.debug(&format!(
        "polars-iceberg: resolve(): snapshot ID: {:?}, from snapshot ID exclusive: {:?}, \
        to snapshot ID inclusive: {:?}, schema ID: {:?}, version key: {:?}, \
        limit: {:?}, projection: {:?}, filter_columns: {:?}, statistics_columns: {:?}, \
        use_metadata_statistics: {}",
        selection.snapshot_id,
        selection.from_snapshot_id_exclusive,
        selection.to_snapshot_id_inclusive,
        selection.schema_id,
        resolved.version_key,
        query.limit,
        query.projection,
        query.filter_columns,
        query.statistics_columns,
        request.use_metadata_statistics,
    ));

    let schema = resolved.schema.clone();

    let projected: Vec<&NestedField> = match &query.projection {
        None => schema.fields.iter().collect(),
        Some(names) => schema.select(names),
    };
    let projected_schema = Schema::new(schema.schema_id, projected.into_iter().cloned().collect());

    // Statistics of columns that are not filtered on are best effort.
    let best_effort_columns: Vec<String> = query
        .statistics_columns
        .iter()
        .flatten()
        .filter(|c| !query.filter_columns.iter().flatten().any(|f| f == *c))
        .cloned()
        .collect();
    let best_effort_fields = schema.select(&best_effort_columns);
    let best_effort_ids: PlHashSet<i32> = best_effort_fields.iter().map(|f| f.id).collect();
    let stats_fields: Option<Vec<&NestedField>> = (request.use_metadata_statistics
        && (query.filter_columns.is_some() || !best_effort_fields.is_empty()))
    .then(|| {
        let mut fields = schema.select(query.filter_columns.as_deref().unwrap_or_default());
        fields.extend(best_effort_fields);
        fields
    });

    // Filter column names refer to the scanned schema (the snapshot's schema when time
    // travelling), not the current one: a column may have been renamed since.
    let pruner_schema = schema.clone();
    let row_filter = query
        .row_filter
        .as_deref()
        .map(|s| json::from_slice::<serde_json::Value>(s.as_bytes(), "row_filter JSON"))
        .transpose()?;
    let pruner = row_filter.as_ref().map(|json| {
        let bound = bind(json, &pruner_schema);
        host.debug(&format!(
            "polars-iceberg: resolve(): bound row filter: {}",
            bound.redacted()
        ));
        Pruner::new(bound, &table.specs, &table.schemas)
    });

    let options = PlanOptions {
        stats_field_ids: stats_fields
            .iter()
            .flatten()
            .map(|f| f.id)
            .collect::<PlHashSet<_>>(),
        pruner,
        pruner_schema,
        contract,
    };

    let start = Instant::now();
    let Plan {
        tasks,
        equality_groups,
        stats: plan_stats,
    } = plan_files(&storage, &table, &selection, &resolved, &options).await?;
    host.debug(&format!(
        "polars-iceberg: resolve(): planned {} files ({:.3}s), pruned {} / {} manifests ({} with \
        deletes) and {} data files",
        tasks.len(),
        start.elapsed().as_secs_f64(),
        plan_stats.manifests_pruned,
        plan_stats.manifests,
        plan_stats.delete_manifests_pruned,
        plan_stats.data_files_pruned,
    ));

    // Key fields of the equality groups, by field ID.
    let mut key_ids: Vec<i32> = equality_groups
        .iter()
        .flat_map(|g| g.equality_ids.iter().copied())
        .collect();
    key_ids.sort_unstable();
    key_ids.dedup();
    let key_fields_by_id = key_fields(&table, &schema, &key_ids)?;

    // Keys that are not projected also take their defaults in files that lack them.
    let projected_ids: PlHashSet<i32> = projected_schema.field_ids().collect();
    let defaults_schema = if key_fields_by_id
        .iter()
        .all(|f| projected_ids.contains(&f.id))
    {
        projected_schema
    } else {
        let mut fields = projected_schema.fields.clone();
        fields.extend(
            key_fields_by_id
                .iter()
                .filter(|f| !projected_ids.contains(&f.id))
                .cloned(),
        );
        Schema::new(projected_schema.schema_id, fields)
    };

    let mut files = FilesTable::default();
    let mut row_counts = RowCounts::default();
    let mut num_position_delete_files = 0;
    let mut num_shared_position_delete_files = 0;
    let mut num_deletion_vectors = 0;
    let mut num_sources_with_equality_deletes = 0;

    for task in &tasks {
        let file = &task.file;
        if file.file_format != "PARQUET" {
            return Err(err_not_implemented(format!(
                "non-parquet data file format: {} ({})",
                file.file_format, file.file_path
            )));
        }

        let deletes = file_deletes(task, contract)?;
        match deletes.refs.first().map(|d| d.kind) {
            Some(DeleteKind::DeletionVector) => num_deletion_vectors += 1,
            _ => {
                for d in &deletes.refs {
                    match d.kind {
                        DeleteKind::PositionShared => num_shared_position_delete_files += 1,
                        _ => num_position_delete_files += 1,
                    }
                }
            },
        }
        row_counts.add(
            file.record_count,
            &deletes,
            !task.equality_groups.is_empty(),
        );
        files.paths.push(match contract {
            Contract::V1 => normalize_path(&file.file_path),
            // As in the manifest (rule 12).
            Contract::V2 => file.file_path.clone(),
        });
        files
            .sizes
            .push(non_negative(file.file_size_in_bytes, "file_size_in_bytes")?);
        // Negative: unknown.
        files
            .record_counts
            .push(u64::try_from(file.record_count).ok());
        files.deletes.push(deletes.refs);
        if contract == Contract::V2 {
            files.sequence_numbers.push(task.sequence_number);
            files.first_row_ids.push(task.file.first_row_id);
            files.equality_groups.push(task.equality_groups.clone());
        }
        num_sources_with_equality_deletes += usize::from(!task.equality_groups.is_empty());
    }

    // `initial-default` values of all projected fields (including nested ones) and keys.
    let mut initial_defaults = vec![];
    let mut default_ids: Vec<i32> = defaults_schema.field_ids().collect();
    default_ids.sort_unstable();
    for id in default_ids {
        let field = defaults_schema.field_by_id(id).unwrap();
        if let Some(json) = &field.initial_default {
            initial_defaults.push((id, initial_default_array(&field.field_type, json)?));
        }
    }

    // Identity-partition constants of the projected fields and keys.
    let partition_values = PartitionValues::build(&table, &defaults_schema, &tasks);

    files.constants_present = partition_values
        .present
        .iter()
        .map(|(id, present)| (*id, BooleanArray::from_slice(present).boxed()))
        .collect();

    let mut constant_errors = vec![];
    for (field_id, values) in &partition_values.columns {
        match values {
            Ok(datums) => {
                let ty = &defaults_schema.field_by_id(*field_id).unwrap().field_type;
                let refs: Vec<Option<&Datum>> = datums.iter().map(Option::as_ref).collect();
                let array = partition_values_array(ty, &refs).and_then(|array| {
                    // A null value of a spec with the identity field is a null; files of specs
                    // without it take the `initial-default` (the host only falls back to it for
                    // sources past the end of the constants).
                    match initial_defaults.iter().find(|(id, _)| id == field_id) {
                        Some((_, default)) => fill_absent(
                            array,
                            default.as_ref(),
                            &partition_values.present[field_id],
                        ),
                        None => Ok(array),
                    }
                });
                match array {
                    Ok(array) => files.constants.push((*field_id, array)),
                    Err(e) => constant_errors
                        .push((*field_id, format!("failed to load partition values: {e}"))),
                }
            },
            Err(msg) => constant_errors.push((*field_id, msg.clone())),
        }
    }

    // Statistics of the filter and statistics columns.
    if let Some(stats_fields) = &stats_fields {
        let mut stats = vec![];
        for field in stats_fields {
            let field_stats = match partition_values.columns.get(&field.id) {
                Some(Err(msg)) => Err(err_invalid_data(format!(
                    "statistics load failure for filter column: {msg}"
                ))),
                Some(Ok(v)) => column_statistics(&table, field, &tasks, Some(v.as_slice())),
                None => column_statistics(&table, field, &tasks, None),
            };
            match field_stats {
                Ok(field_stats) => stats.extend(field_stats),
                Err(e) if best_effort_ids.contains(&field.id) => {
                    host.debug(&format!(
                        "polars-iceberg: resolve(): statistics load failed for column {:?}: \
                        {}",
                        field.name,
                        e.message()
                    ));
                    stats.extend(null_column_statistics(field, tasks.len()));
                },
                Err(e) => return Err(e),
            }
        }
        files.stats = Some(stats);
    }

    let row_count = row_counts
        .header(request.fast_deletion_count)
        .filter(|_| request.use_metadata_statistics);

    let equality_groups: Vec<OutputGroup> = equality_groups
        .into_iter()
        .map(|group| {
            Ok(OutputGroup {
                equality_ids: group.equality_ids.iter().map(|id| *id as u32).collect(),
                files: group
                    .files
                    .into_iter()
                    .map(|(path, (data_sequence_number, file))| {
                        Ok(GroupFile {
                            size: delete_file_u64(
                                file.file_size_in_bytes,
                                "file_size_in_bytes",
                                &path,
                            )?,
                            path,
                            data_sequence_number,
                            record_count: u64::try_from(file.record_count).ok(),
                        })
                    })
                    .collect::<IcebergResult<_>>()?,
            })
        })
        .collect::<IcebergResult<_>>()?;
    let equality_files = equality_groups.iter().flat_map(|g| &g.files);

    host.debug(&format!(
        "polars-iceberg: resolve(): native scan_parquet(): num_sources: {}, snapshot ID: {:?}, \
        schema ID: {}, num_position_delete_files: {num_position_delete_files}, \
        num_shared_position_delete_files: {num_shared_position_delete_files}, \
        num_deletion_vectors: {num_deletion_vectors}, num_equality_delete_groups: {}, \
        num_equality_delete_files: {}, num_sources_with_equality_deletes: \
        {num_sources_with_equality_deletes}, equality_delete_bytes: {}, \
        equality_delete_records: {}",
        files.paths.len(),
        resolved.snapshot.map(|s| s.snapshot_id),
        schema.schema_id,
        equality_groups.len(),
        equality_files.clone().count(),
        equality_files.clone().map(|f| f.size).sum::<u64>(),
        equality_files
            .map(|f| f.record_count)
            .sum::<Option<u64>>()
            .map_or_else(|| "unknown".to_owned(), |n| n.to_string()),
    ));

    Ok(Resolved {
        schema: table_fields(&schema),
        files,
        row_count,
        constant_errors,
        initial_defaults,
        equality_keys: key_fields_by_id
            .iter()
            .map(|f| (f.id, f.field_type.clone()))
            .collect(),
        equality_groups,
        testing: match fail {
            Some(TestingFail::Output(o)) => Some(o),
            _ => None,
        },
    })
}

/// The key fields of equality deletes on `ids` (ascending), as `_planning.key_fields`. A key
/// dropped from the scanned schema takes the widest type it had.
fn key_fields(table: &Table, scan_schema: &Schema, ids: &[i32]) -> IcebergResult<Vec<NestedField>> {
    let mut schema_ids: Vec<i32> = table.schemas.keys().copied().collect();
    schema_ids.sort_unstable();
    ids.iter()
        .map(|&id| {
            let (field, field_type) = match scan_schema.fields.iter().find(|f| f.id == id) {
                Some(field) => (field, field.field_type.clone()),
                None => {
                    let fields: Vec<&NestedField> = schema_ids
                        .iter()
                        .filter_map(|s| table.schemas[s].fields.iter().find(|f| f.id == id))
                        .collect();
                    let Some(last) = fields.last() else {
                        return Err(err_not_implemented(format!(
                            "equality delete key field {id} is not a top-level column of the \
                            table"
                        )));
                    };
                    let types: Vec<&Type> = fields.iter().map(|f| &f.field_type).collect();
                    (*last, widest_type(id, &types)?)
                },
            };
            if !field_type.is_primitive()
                || matches!(
                    field_type,
                    Type::Primitive(PrimitiveType::Float | PrimitiveType::Double)
                )
            {
                return Err(err_not_implemented(format!(
                    "equality delete key '{}' of type {}",
                    field.name,
                    type_name(&field_type)
                )));
            }
            Ok(NestedField {
                id,
                name: field.name.clone(),
                required: false,
                field_type,
                initial_default: field.initial_default.clone(),
            })
        })
        .collect()
}

fn widest_type(id: i32, types: &[&Type]) -> IcebergResult<Type> {
    use PrimitiveType as P;
    // `unknown` is promoted to any primitive type.
    let known: Vec<&Type> = types
        .iter()
        .copied()
        .filter(|t| !matches!(t, Type::Primitive(P::Unknown)))
        .collect();
    let known = if known.is_empty() { types } else { &known };
    if known.iter().all(|t| *t == known[0]) {
        return Ok(known[0].clone());
    }
    if known
        .iter()
        .all(|t| matches!(t, Type::Primitive(P::Int | P::Long)))
    {
        return Ok(Type::Primitive(P::Long));
    }
    let decimals: Option<Vec<(u32, u32)>> = known
        .iter()
        .map(|t| match t {
            Type::Primitive(P::Decimal { precision, scale }) => Some((*precision, *scale)),
            _ => None,
        })
        .collect();
    if let Some(decimals) = decimals
        && decimals.iter().all(|(_, s)| *s == decimals[0].1)
    {
        let precision = decimals.iter().map(|(p, _)| *p).max().unwrap();
        return Ok(Type::Primitive(P::Decimal {
            precision,
            scale: decimals[0].1,
        }));
    }
    // Format v3: `date` is promoted to `timestamp` and `timestamp_ns`.
    for timestamp in [P::Timestamp, P::TimestampNs] {
        if known
            .iter()
            .all(|t| matches!(t, Type::Primitive(p) if *p == P::Date || *p == timestamp))
        {
            return Ok(Type::Primitive(timestamp));
        }
    }
    Err(err_not_implemented(format!(
        "equality delete key field {id} has types {}",
        types
            .iter()
            .map(|t| type_name(t))
            .collect::<Vec<_>>()
            .join(", ")
    )))
}

/// The name of a type, as PyIceberg prints it.
pub fn type_name(ty: &Type) -> String {
    use PrimitiveType as P;
    match ty {
        Type::Primitive(p) => match p {
            P::Boolean => "boolean".into(),
            P::Int => "int".into(),
            P::Long => "long".into(),
            P::Float => "float".into(),
            P::Double => "double".into(),
            P::Decimal { precision, scale } => format!("decimal({precision}, {scale})"),
            P::Date => "date".into(),
            P::Time => "time".into(),
            P::Timestamp => "timestamp".into(),
            P::Timestamptz => "timestamptz".into(),
            P::TimestampNs => "timestamp_ns".into(),
            P::TimestamptzNs => "timestamptz_ns".into(),
            P::String => "string".into(),
            P::Uuid => "uuid".into(),
            P::Fixed(n) => format!("fixed[{n}]"),
            P::Binary => "binary".into(),
            P::Unknown => "unknown".into(),
        },
        Type::Struct(_) => "struct".into(),
        Type::List { .. } => "list".into(),
        Type::Map { .. } => "map".into(),
        Type::Unsupported(name) => name.as_str().into(),
    }
}

/// Row counts of the planned files, for the header's `row_count`.
struct RowCounts {
    /// `None` if a file's record count is unknown.
    physical: Option<u64>,
    /// `None` if a delete's record count is unknown.
    deleted: Option<u64>,
    /// Rows deleted by equality deletes or shared position delete files are known after reading.
    known_after_reading: bool,
}

impl Default for RowCounts {
    fn default() -> Self {
        Self {
            physical: Some(0),
            deleted: Some(0),
            known_after_reading: false,
        }
    }
}

impl RowCounts {
    fn add(&mut self, record_count: i64, deletes: &FileDeletes, equality_groups: bool) {
        self.physical = add_record_count(self.physical, record_count);
        self.deleted = self
            .deleted
            .zip(deletes.deleted_rows)
            .map(|(a, b)| a.saturating_add(b));
        self.known_after_reading |= deletes.shared || equality_groups;
    }

    /// `(physical rows, deleted rows)`; with deletes only for `fast_deletion_count`.
    fn header(&self, fast_deletion_count: bool) -> Option<(u64, u64)> {
        self.physical.zip(self.deleted).filter(|(_, deleted)| {
            (fast_deletion_count || *deleted == 0) && !self.known_after_reading
        })
    }
}

/// The deletes of a data file in the output, and the rows they delete if known.
struct FileDeletes {
    refs: Vec<DeleteRef>,
    deleted_rows: Option<u64>,
    /// A `position_shared` delete is listed.
    shared: bool,
}

/// The position delete files and deletion vector of a task. `iceberg.v1` refuses position delete
/// files that may hold rows of other data files, `iceberg.v2` lists them as `position_shared`.
/// A deletion vector supersedes position delete files of any format.
fn file_deletes(task: &FileTask, contract: Contract) -> IcebergResult<FileDeletes> {
    let file = &task.file;
    let v2 = contract == Contract::V2;
    let has_vector = v2 && task.deletes.iter().any(|d| d.file_format == "PUFFIN");
    let mut position = vec![];
    let mut position_rows = Some(0u64);
    let mut shared = false;
    let mut vector = None;
    let mut vector_rows = None;

    for delete in &task.deletes {
        if has_vector && delete.file_format != "PUFFIN" {
            continue;
        }
        match delete.file_format.as_str() {
            "PARQUET" => {
                let kind = if referenced_data_file(delete).is_some() {
                    DeleteKind::Position
                } else if v2 {
                    DeleteKind::PositionShared
                } else {
                    // `iceberg.v1` lists position delete files of one data file only.
                    return Err(err_not_implemented(format!(
                        "position delete file not limited to one data file ({})",
                        delete.file_path
                    )));
                };
                if kind == DeleteKind::PositionShared {
                    shared = true;
                } else if v2 {
                    // Negative: unknown.
                    position_rows = position_rows
                        .zip(u64::try_from(delete.record_count).ok())
                        .map(|(a, b)| a.saturating_add(b));
                } else {
                    let rows = non_negative(delete.record_count, "record_count")?;
                    position_rows = position_rows.map(|n| n.saturating_add(rows));
                }
                position.push(delete_ref(kind, delete, contract)?);
            },
            "PUFFIN" => {
                // A deletion vector must reference its data file (spec). Without it, it would
                // be associated with every data file of its partition.
                if referenced_data_file(delete).is_none() {
                    return Err(err_not_implemented(format!(
                        "deletion vector without referenced data file ({})",
                        delete.file_path
                    )));
                }
                if vector.is_some() {
                    return Err(err_not_implemented(format!(
                        "multiple deletion vectors associated with one data file ({})",
                        file.file_path
                    )));
                }
                vector = Some(delete_ref(DeleteKind::DeletionVector, delete, contract)?);
                vector_rows = if v2 {
                    u64::try_from(delete.record_count).ok()
                } else {
                    Some(non_negative(delete.record_count, "record_count")?)
                };
            },
            other => {
                return Err(err_not_implemented(format!(
                    "deletion file format {other} ({})",
                    delete.file_path
                )));
            },
        }
    }

    // A deletion vector supersedes position delete files for the same data file.
    Ok(match vector {
        Some(vector) => FileDeletes {
            refs: vec![vector],
            deleted_rows: vector_rows,
            shared: false,
        },
        None => FileDeletes {
            refs: position,
            deleted_rows: position_rows,
            shared,
        },
    })
}

fn delete_ref(kind: DeleteKind, delete: &DataFile, contract: Contract) -> IcebergResult<DeleteRef> {
    let vector = kind == DeleteKind::DeletionVector;
    // A Puffin file can hold several deletion vectors of one data file (e.g. a live and a
    // replaced one); the offset selects the blob.
    let content_offset = delete.content_offset.filter(|_| vector);
    if contract == Contract::V2
        && let Some(offset) = content_offset
    {
        delete_file_u64(offset, "content_offset", &delete.file_path)?;
    }
    Ok(DeleteRef {
        kind,
        path: match contract {
            Contract::V1 => normalize_path(&delete.file_path),
            Contract::V2 => delete.file_path.clone(),
        },
        content_offset,
        // `iceberg.v1` does not send it.
        size: match contract {
            Contract::V1 => 0,
            Contract::V2 => delete_file_u64(
                delete.file_size_in_bytes,
                "file_size_in_bytes",
                &delete.file_path,
            )?,
        },
        // Negative: unknown.
        record_count: u64::try_from(delete.record_count).ok(),
        content_size_in_bytes: delete
            .content_size_in_bytes
            .and_then(|n| u64::try_from(n).ok())
            .filter(|_| vector),
    })
}

/// Adds a file's record count to a running total; `None` once a count is unknown (negative: some
/// format v1 writers wrote -1) or the total overflows.
fn add_record_count(total: Option<u64>, record_count: i64) -> Option<u64> {
    total?.checked_add(u64::try_from(record_count).ok()?)
}

/// Identity-partition values of projected fields, one value per file. Mirrors
/// `IdentityTransformedPartitionValuesBuilder`.
struct PartitionValues {
    /// Source field ID → per-file values, or the reason they cannot be used.
    columns: PlHashMap<i32, Result<Vec<Option<Datum>>, String>>,
    /// Source field ID → per-file: whether the file's partition spec has the identity field.
    present: PlHashMap<i32, Vec<bool>>,
}

impl PartitionValues {
    fn build(table: &Table, projected: &Schema, tasks: &[FileTask]) -> Self {
        let projected_ids: PlHashSet<i32> = projected.field_ids().collect();

        // spec ID → [(index in partition tuple, source field ID)]
        let mut identity_fields: PlHashMap<i32, Vec<(usize, i32)>> = PlHashMap::default();
        let mut columns: PlHashMap<i32, Result<Vec<Option<Datum>>, String>> = PlHashMap::default();

        for (spec_id, spec) in &table.specs {
            let fields = spec
                .fields
                .iter()
                .enumerate()
                .filter(|(_, f)| {
                    f.transform == Transform::Identity && projected_ids.contains(&f.source_id)
                })
                .map(|(i, f)| (i, f.source_id))
                .collect::<Vec<_>>();
            for (_, source_id) in &fields {
                columns.insert(*source_id, Ok(vec![]));
            }
            identity_fields.insert(*spec_id, fields);
        }

        for (field_id, column) in columns.iter_mut() {
            let projected_type = &projected.field_by_id(*field_id).unwrap().field_type;
            if !projected_type.is_primitive() {
                *column = Err(format!("non-primitive type: {projected_type:?}"));
            }
            for schema in table.schemas.values() {
                if let Some(other) = schema.field_by_id(*field_id)
                    && !partition_type_change_allowed(projected_type, &other.field_type)
                {
                    *column = Err(format!(
                        "unsupported type change: from: {:?}, to: {projected_type:?}",
                        other.field_type
                    ));
                }
            }
        }

        let n = tasks.len();
        let mut present: PlHashMap<i32, Vec<bool>> =
            columns.keys().map(|id| (*id, vec![false; n])).collect();
        for (i, task) in tasks.iter().enumerate() {
            let Some(fields) = identity_fields.get(&task.spec_id) else {
                for column in columns.values_mut() {
                    *column = Err(format!("partition spec ID not found: {}", task.spec_id));
                }
                continue;
            };
            for (index, source_id) in fields {
                present.get_mut(source_id).unwrap()[i] = true;
                if let Some(Ok(values)) = columns.get_mut(source_id) {
                    values.resize(i, None);
                    values.push(task.partition.get(*index).cloned().flatten());
                }
            }
        }

        for values in columns.values_mut().flatten() {
            values.resize(n, None);
        }

        Self { columns, present }
    }
}

/// `values` with the entries where `present` is false replaced by `default` (length 1).
fn fill_absent(
    values: Box<dyn Array>,
    default: &dyn Array,
    present: &[bool],
) -> Result<Box<dyn Array>, String> {
    if present.iter().all(|p| *p) {
        return Ok(values);
    }
    let mut parts: Vec<Box<dyn Array>> = vec![];
    let mut start = 0;
    while start < present.len() {
        let is_present = present[start];
        let end = present[start..]
            .iter()
            .position(|p| *p != is_present)
            .map_or(present.len(), |len| start + len);
        if is_present {
            parts.push(values.sliced(start, end - start));
        } else {
            parts.extend((start..end).map(|_| default.to_boxed()));
        }
        start = end;
    }
    let refs: Vec<&dyn Array> = parts.iter().map(|a| a.as_ref()).collect();
    concatenate(&refs).map_err(|e| e.to_string())
}

/// `{name}_nc`, `{name}_min`, `{name}_max` for one filter column. Mirrors
/// `IcebergColumnStatisticsLoader`: identity-partition values take precedence over bounds.
fn column_statistics(
    table: &Table,
    field: &NestedField,
    tasks: &[FileTask],
    constants: Option<&[Option<Datum>]>,
) -> IcebergResult<Vec<(String, Box<dyn Array>)>> {
    let name = &field.name;
    let ty = &field.field_type;
    let n = tasks.len();

    let null_counts: Box<dyn Array> = if matches!(ty, Type::Struct(_)) {
        new_null_array(null_count_dtype(ty), n)
    } else {
        PrimitiveArray::<u64>::from(
            tasks
                .iter()
                .map(|t| {
                    t.file
                        .null_value_count(field.id)
                        .and_then(|v| u64::try_from(v).ok())
                })
                .collect::<Vec<_>>(),
        )
        .boxed()
    };

    let all_types: Vec<&Type> = table
        .schemas
        .values()
        .filter_map(|s| s.field_by_id(field.id).map(|f| &f.field_type))
        .collect();

    let (min, max) = if bounds_supported(ty, &all_types) {
        let constant_bytes: Vec<Option<Vec<u8>>> = (0..n)
            .map(|i| {
                constants
                    .and_then(|c| c[i].as_ref())
                    .map(|d| datum_to_bytes(d, ty))
            })
            .collect();
        let bounds = |lower: bool| -> IcebergResult<Box<dyn Array>> {
            let values: Vec<Option<Cow<[u8]>>> = tasks
                .iter()
                .zip(&constant_bytes)
                .map(|(t, c)| {
                    if let Some(c) = c {
                        Some(Cow::Borrowed(c.as_slice()))
                    } else if lower {
                        t.file.lower_bound(field.id).map(Cow::Borrowed)
                    } else {
                        skipping_upper_bound(&t.file, field.id, ty.as_primitive()?)
                    }
                })
                .collect();
            let values: Vec<Option<&[u8]>> = values.iter().map(|v| v.as_deref()).collect();
            bounds_array(ty, &values)
        };
        (bounds(true)?, bounds(false)?)
    } else {
        let values = match constants {
            Some(c) => {
                let refs: Vec<Option<&Datum>> = c.iter().map(Option::as_ref).collect();
                partition_values_array(ty, &refs).map_err(err_invalid_data)?
            },
            None => new_null_array(value_dtype(ty), n),
        };
        (values.clone(), values)
    };

    Ok(vec![
        (format!("{name}_nc"), null_counts),
        (format!("{name}_min"), min),
        (format!("{name}_max"), max),
    ])
}

/// Null `{name}_nc`, `{name}_min`, `{name}_max` for a column whose statistics cannot be loaded.
fn null_column_statistics(field: &NestedField, n: usize) -> Vec<(String, Box<dyn Array>)> {
    let name = &field.name;
    let ty = &field.field_type;
    vec![
        (
            format!("{name}_nc"),
            new_null_array(null_count_dtype(ty), n),
        ),
        (format!("{name}_min"), new_null_array(value_dtype(ty), n)),
        (format!("{name}_max"), new_null_array(value_dtype(ty), n)),
    ]
}

/// Iceberg single-value binary serialization of a partition value.
fn datum_to_bytes(d: &Datum, ty: &Type) -> Vec<u8> {
    match d {
        Datum::Bool(b) => vec![u8::from(*b)],
        // Decimal bounds are big-endian; a writer can store a decimal partition value as an
        // Avro int or long.
        Datum::Int(v) if matches!(ty, Type::Primitive(PrimitiveType::Decimal { .. })) => {
            i128::from(*v).to_be_bytes().to_vec()
        },
        Datum::Long(v) if matches!(ty, Type::Primitive(PrimitiveType::Decimal { .. })) => {
            i128::from(*v).to_be_bytes().to_vec()
        },
        Datum::Int(v) => match ty {
            // Promoted int → long partition values.
            Type::Primitive(PrimitiveType::Long) => i64::from(*v).to_le_bytes().to_vec(),
            _ => v.to_le_bytes().to_vec(),
        },
        Datum::Long(v) => v.to_le_bytes().to_vec(),
        Datum::Float(v) => v.to_le_bytes().to_vec(),
        Datum::Double(v) => v.to_le_bytes().to_vec(),
        Datum::String(s) => s.as_bytes().to_vec(),
        Datum::Bytes(b) | Datum::Fixed(b) => b.clone(),
    }
}

fn non_negative(v: i64, name: &str) -> IcebergResult<u64> {
    u64::try_from(v).map_err(|_| err_invalid_data(format!("negative manifest {name}: {v}")))
}

/// A size or offset of a delete file of `iceberg.v2`; a negative one is refused as not
/// implemented.
fn delete_file_u64(v: i64, name: &str, path: &str) -> IcebergResult<u64> {
    u64::try_from(v)
        .map_err(|_| err_not_implemented(format!("negative manifest {name} {v} ({path})")))
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::Arc;

    use polars_io_ext_ffi::common::FfiErrorKind;

    use super::*;
    use crate::iceberg::error::err_not_implemented;

    #[test]
    fn int_and_long_decimal_partition_values_are_big_endian() {
        let decimal = Type::Primitive(PrimitiveType::Decimal {
            precision: 9,
            scale: 2,
        });
        for d in [Datum::Int(-150), Datum::Long(-150)] {
            let bytes = datum_to_bytes(&d, &decimal);
            assert_eq!(
                crate::iceberg::values::decimal_from_be_bytes(&bytes, 9).unwrap(),
                -150
            );
        }
    }

    #[test]
    fn gzip_metadata_is_decompressed() {
        let json = br#"{"format-version": 2}"#;
        assert_eq!(&*decompress_metadata(json).unwrap(), json);

        let mut encoder = flate2::write::GzEncoder::new(vec![], flate2::Compression::default());
        encoder.write_all(json).unwrap();
        let gz = encoder.finish().unwrap();
        assert_eq!(&*decompress_metadata(&gz).unwrap(), json);
    }

    #[test]
    fn dropped_keys_take_the_widest_type() {
        use PrimitiveType as P;
        let widest = |types: &[P]| {
            let types: Vec<Type> = types.iter().cloned().map(Type::Primitive).collect();
            widest_type(1, &types.iter().collect::<Vec<_>>()).ok()
        };
        let p = |p: P| Some(Type::Primitive(p));
        assert_eq!(widest(&[P::Int, P::Long, P::Unknown]), p(P::Long));
        assert_eq!(widest(&[P::Date, P::Timestamp]), p(P::Timestamp));
        assert_eq!(widest(&[P::Date, P::TimestampNs]), p(P::TimestampNs));
        // Not to a timestamp with a time zone, nor across units.
        assert_eq!(widest(&[P::Date, P::Timestamptz]), None);
        assert_eq!(widest(&[P::Date, P::Timestamp, P::TimestampNs]), None);
    }

    #[test]
    fn unknown_record_count_has_no_total() {
        assert_eq!(add_record_count(Some(10), 5), Some(15));
        assert_eq!(add_record_count(Some(10), 0), Some(10));
        assert_eq!(add_record_count(Some(10), -1), None);
        assert_eq!(add_record_count(None, 5), None);
        assert_eq!(add_record_count(Some(u64::MAX), 1), None);
    }

    #[test]
    fn header_row_count_only_when_known_from_metadata() {
        let delete = |path: &str, format: &str, record_count: i64, one_data_file: bool| {
            Arc::new(DataFile {
                content: 1,
                file_path: path.into(),
                file_format: format.into(),
                record_count,
                file_size_in_bytes: 100,
                referenced_data_file: one_data_file.then(|| "data".into()),
                ..Default::default()
            })
        };
        let task = |deletes: &[&Arc<DataFile>], equality_groups: Vec<u32>| FileTask {
            spec_id: 0,
            partition: vec![],
            sequence_number: Some(1),
            file: DataFile {
                file_path: "data".into(),
                record_count: 10,
                ..Default::default()
            },
            deletes: deletes.iter().map(|d| Arc::clone(d)).collect(),
            equality_groups,
        };
        let header = |tasks: &[FileTask], fast_deletion_count| {
            let mut counts = RowCounts::default();
            for task in tasks {
                let deletes = file_deletes(task, Contract::V2).unwrap();
                counts.add(
                    task.file.record_count,
                    &deletes,
                    !task.equality_groups.is_empty(),
                );
            }
            counts.header(fast_deletion_count)
        };
        let position = delete("p.parquet", "PARQUET", 2, true);
        let shared = delete("s.parquet", "PARQUET", 5, false);
        let vector = delete("v.puffin", "PUFFIN", 3, true);
        let unknown = delete("u.parquet", "PARQUET", -1, true);

        assert_eq!(header(&[task(&[], vec![])], false), Some((10, 0)));
        assert_eq!(header(&[task(&[&position], vec![])], false), None);
        let two = [task(&[&position], vec![]), task(&[], vec![])];
        assert_eq!(header(&two, true), Some((20, 2)));
        // Rows deleted by shared files and equality deletes are known after reading.
        assert_eq!(header(&[task(&[&shared], vec![])], true), None);
        assert_eq!(header(&[task(&[], vec![0])], true), None);
        // The vector supersedes the position delete files.
        let superseded = task(&[&shared, &position, &vector], vec![]);
        assert_eq!(header(&[superseded], true), Some((10, 3)));
        assert_eq!(header(&[task(&[&unknown], vec![])], true), None);
    }

    #[test]
    fn context_keeps_error_kind() {
        let err = with_context(err_not_implemented("Avro codec 'bzip2'"), "manifest m.avro");
        assert_eq!(err.kind(), FfiErrorKind::NOT_IMPLEMENTED);
        assert_eq!(
            err.message(),
            "iceberg: manifest m.avro: unsupported: Avro codec 'bzip2'"
        );
    }
}
