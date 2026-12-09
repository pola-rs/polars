//! The aligned file table: one row per data file in Kernel's scan order, from
//! `Scan::scan_metadata`. Typed partition values and statistics are Kernel's own
//! (`partitionValues_parsed`, `stats_parsed`); this module only selects and renames columns.
use std::sync::Arc;

use delta_kernel::KernelError;
use delta_kernel::arrow::array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Int64Array, LargeListArray, RecordBatch,
    StringArray, StringViewArray, StructArray,
};
use delta_kernel::arrow::buffer::{NullBuffer, OffsetBuffer};
use delta_kernel::arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use delta_kernel::engine::arrow_conversion::TryIntoArrow;
use delta_kernel::engine::arrow_data::ArrowEngineData;
use delta_kernel::expressions::ColumnName;
use delta_kernel::scan::state::ScanFile;
use delta_kernel::scan::{PartitionValuesOptions, StatsOptions};
use delta_kernel::schema::{DataType as KernelType, PrimitiveType};
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};

use crate::delta::error::from_kernel;
use crate::delta::host::PluginResult;
use crate::delta::snapshot::Table;

pub struct Files {
    pub schema: SchemaRef,
    pub batches: Vec<RecordBatch>,
}

fn arrow_err(e: delta_kernel::arrow::error::ArrowError) -> FfiError {
    from_kernel("cannot build the file table", KernelError::Arrow(e))
}

fn to_arrow(dt: &KernelType) -> PluginResult<DataType> {
    dt.try_into_arrow().map_err(arrow_err)
}

fn missing_child(name: &str) -> FfiError {
    FfiError::new(
        FfiErrorKind::INVALID_OPERATION,
        format!("delta: no {name:?} in Kernel's parsed values"),
    )
}

/// `array` shaped as `target`: each struct child is selected by name, not by position (Kernel
/// orders partition values by the table schema, the contract by `partitionColumns`, and
/// statistics by the table schema, not by request), and named as in `target` (Kernel names them
/// physically, the contract logically; column mapping is not read natively, so the names agree).
fn rename(array: &ArrayRef, target: &DataType) -> PluginResult<ArrayRef> {
    let (DataType::Struct(fields), Some(s)) =
        (target, array.as_any().downcast_ref::<StructArray>())
    else {
        return Ok(array.clone());
    };
    let children = fields
        .iter()
        .map(|f| {
            let c = s
                .column_by_name(f.name())
                .ok_or_else(|| missing_child(f.name()))?;
            rename(c, f.data_type())
        })
        .collect::<PluginResult<Vec<_>>>()?;
    let fields: Fields = (fields.iter().zip(&children))
        .map(|(f, c)| Field::new(f.name(), c.data_type().clone(), f.is_nullable()))
        .collect();
    Ok(Arc::new(
        StructArray::try_new(fields, children, s.nulls().cloned()).map_err(arrow_err)?,
    ))
}

/// Whether a timestamp partition value has a nonzero digit past the microsecond. Kernel floors
/// such a value to microseconds, deltalake's route truncates it toward zero (they differ before
/// 1970); the native route leaves the table to deltalake rather than read a different value.
fn has_sub_microsecond_digits(raw: &str) -> bool {
    let Some((_, fraction)) = raw.split_once('.') else {
        return false;
    };
    let digits = fraction.bytes().take_while(u8::is_ascii_digit);
    digits.skip(6).any(|d| d != b'0')
}

/// Whether deltalake's route reads this date or timestamp partition value as the native one
/// would. Where deltalake raises (the Kernel text forms: a date with a time, a timestamp without
/// one, a `T` or an offset in a `timestamp_ntz`), the native route is more lenient: those are
/// left to deltalake so its error stands. A timestamp with sub-microsecond digits is read
/// differently (see `has_sub_microsecond_digits`).
fn is_read_by_deltalake(t: &PrimitiveType, raw: &str) -> bool {
    if t.parse_scalar(raw).is_err() {
        return false;
    }
    !(*t != PrimitiveType::Date && has_sub_microsecond_digits(raw))
}

/// An empty partition value is null (Delta's protocol; deltalake's route reads it so). Kernel's
/// scan keeps an empty value for String and Binary columns, and nulls it for every other type.
fn null_empty(array: &ArrayRef) -> ArrayRef {
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        let a: StringArray = a.iter().map(|v| v.filter(|s| !s.is_empty())).collect();
        return Arc::new(a);
    }
    if let Some(a) = array.as_any().downcast_ref::<BinaryArray>() {
        let a: BinaryArray = a.iter().map(|v| v.filter(|s| !s.is_empty())).collect();
        return Arc::new(a);
    }
    array.clone()
}

/// The `partition` struct column from Kernel's `partitionValues_parsed`. `raw(file, column)` is
/// the value in the file's partition value map, the protocol's source of truth: Kernel takes a checkpoint's own typed
/// column as it is, whatever a writer put there, so where the two disagree the table is left to
/// deltalake's route, which reads the maps.
fn partition_values(
    parsed: &ArrayRef,
    target: &DataType,
    raw: &dyn Fn(usize, &str) -> Option<String>,
) -> PluginResult<ArrayRef> {
    let renamed = rename(parsed, target)?;
    let s = (renamed.as_any().downcast_ref::<StructArray>())
        .ok_or_else(|| missing_child("partitionValues_parsed"))?;
    let children: Vec<_> = s.columns().iter().map(null_empty).collect();
    let disagree = |what: String| {
        FfiError::new(
            FfiErrorKind::INVALID_OPERATION,
            format!("delta: the typed partition values do not match the log's ({what})"),
        )
    };
    if s.null_count() > 0 {
        return Err(disagree("a file has none".into()));
    }
    for (field, child) in s.fields().iter().zip(&children) {
        let strings = child.as_any().downcast_ref::<StringArray>();
        for i in 0..s.len() {
            // An empty value is a null one, as in `null_empty`.
            let value = raw(i, field.name()).filter(|v| !v.is_empty());
            let typed = match (&value, child.is_null(i), strings) {
                (None, true, _) => continue,
                (Some(v), false, Some(typed)) => typed.value(i) == v,
                (Some(_), false, None) => continue,
                _ => false,
            };
            if !typed {
                return Err(disagree(format!("column {:?}, file {i}", field.name())));
            }
        }
    }
    Ok(Arc::new(
        StructArray::try_new(s.fields().clone(), children, s.nulls().cloned())
            .map_err(arrow_err)?,
    ))
}

impl Table {
    /// The file table at this snapshot. `stats_columns` are logical top-level column names;
    /// those without statistics (or not in the table) are ignored.
    pub fn files(&self, stats_columns: &[String], log: &dyn Fn(String)) -> PluginResult<Files> {
        self.files_in(stats_columns, log, false)
    }

    /// `files`; `local_percent` admits a local add path with a `%` (see `file_uri`), for tests.
    fn files_in(
        &self,
        stats_columns: &[String],
        log: &dyn Fn(String),
        local_percent: bool,
    ) -> PluginResult<Files> {
        let t_all = std::time::Instant::now();
        let kernel_schema = self.snapshot.schema();
        let partition_columns = self
            .snapshot
            .table_configuration()
            .logical_partition_columns()
            .to_vec();
        // Date and timestamp partition columns, checked below against what deltalake reads.
        let checked_columns: Vec<_> = (partition_columns.iter())
            .filter_map(|c| match kernel_schema.field(c).map(|f| f.data_type()) {
                Some(KernelType::Primitive(
                    t @ (PrimitiveType::Date
                    | PrimitiveType::Timestamp
                    | PrimitiveType::TimestampNtz),
                )) => Some((c, t.clone())),
                _ => None,
            })
            .collect();
        let stats_columns: Vec<_> = (stats_columns.iter().enumerate())
            .filter(|(i, c)| {
                !partition_columns.contains(c)
                    && kernel_schema.field(c).is_some()
                    && !stats_columns[..*i].contains(c)
            })
            .map(|(_, c)| ColumnName::new([c]))
            .collect();

        let mut builder = self
            .snapshot
            .clone()
            .scan_builder()
            .without_row_transforms();
        if !partition_columns.is_empty() {
            builder = builder.with_partition_values(PartitionValuesOptions::with_struct());
        }
        let mut stats_schemas = None;
        if !stats_columns.is_empty() {
            builder = builder.with_stats(StatsOptions::struct_columns(stats_columns));
            stats_schemas = (builder.stats_output_schemas())
                .map_err(|e| from_kernel("cannot resolve the statistics columns", e))?;
        }
        let scan = builder
            .build()
            .map_err(|e| from_kernel("cannot build the scan", e))?;
        log(format!("delta: scan built in {:.1} ms", ms(t_all)));

        // The output schema comes from Kernel's schemas, so it holds for a table with no files.
        let mut fields = vec![
            Field::new("path", DataType::Utf8View, false),
            Field::new("size", DataType::Int64, false),
            Field::new("num_records", DataType::Int64, true),
        ];
        if !partition_columns.is_empty() {
            let fields_of = (partition_columns.iter())
                .map(|c| {
                    let f = kernel_schema.field(c).ok_or_else(|| {
                        from_kernel("partition column", KernelError::MissingColumn(c.clone()))
                    })?;
                    Ok(Field::new(c, to_arrow(f.data_type())?, true))
                })
                .collect::<PluginResult<Vec<_>>>()?;
            fields.push(Field::new(
                "partition",
                DataType::Struct(fields_of.into()),
                false,
            ));
        }
        let stats_types = match &stats_schemas {
            Some(s) => {
                let DataType::Struct(all) =
                    to_arrow(&KernelType::Struct(Box::new(s.logical.as_ref().clone())))?
                else {
                    unreachable!()
                };
                // Kernel leaves the bounds out when no requested column has any (binary).
                let get = |n: &str| all.iter().find(|f| f.name() == n).map(|f| f.data_type());
                let empty = DataType::Struct(Fields::empty());
                get("nullCount").map(|nc| {
                    vec![
                        get("minValues").unwrap_or(&empty).clone(),
                        get("maxValues").unwrap_or(&empty).clone(),
                        nc.clone(),
                    ]
                })
            },
            None => None,
        };
        // Statistics that resolve to no column leave the optional columns out. A column with
        // null counts only (binary: no bounds) keeps them, as main's route passes them.
        let stats_types = stats_types.filter(|t| {
            t.iter()
                .any(|d| matches!(d, DataType::Struct(f) if !f.is_empty()))
        });
        if let Some(t) = &stats_types {
            for (name, dt) in ["min", "max", "null_count"].into_iter().zip(t) {
                fields.push(Field::new(name, dt.clone(), true));
            }
        }
        // Only tables with the deletion vectors feature have the column (null for files without).
        let has_dvs = (self.header().reader_features)
            .is_some_and(|fs| fs.iter().any(|f| f == "deletionVectors"));
        if has_dvs {
            let item = Field::new("item", DataType::Boolean, true);
            fields.push(Field::new(
                "selection_vector",
                DataType::LargeList(item.into()),
                true,
            ));
        }
        let schema = Arc::new(Schema::new(fields));

        let engine = self.engine.as_ref();
        let dv_engine = has_dvs.then(|| self.caching_engine());
        let (mut t_replay, mut t_assemble, mut t_dv) = (0.0, 0.0, 0.0);
        let mut dv_files = 0usize;
        let mut t_dv_decode = 0.0;
        let table_root = scan.table_root().clone();
        let mut batches = vec![];
        let mut sms = scan
            .scan_metadata(engine)
            .map_err(|e| from_kernel("cannot read the log", e))?;
        loop {
            let t = std::time::Instant::now();
            let Some(sm) = sms.next() else { break };
            let sm = sm.map_err(|e| from_kernel("cannot read the log", e))?;
            let rows = sm
                .visit_scan_files(vec![], |files: &mut Vec<ScanFile>, f| files.push(f))
                .map_err(|e| from_kernel("cannot read the log", e))?;
            t_replay += ms(t);
            if rows.is_empty() {
                continue;
            }
            let t_batch = std::time::Instant::now();
            let data = (sm.scan_files.apply_selection_vector())
                .and_then(ArrowEngineData::try_from_engine_data)
                .map_err(|e| from_kernel("cannot read the log", e))?;
            let batch = data.record_batch();
            if batch.num_rows() != rows.len() {
                return Err(from_kernel(
                    "scan metadata",
                    KernelError::generic(format!(
                        "{} rows for {} files",
                        batch.num_rows(),
                        rows.len()
                    )),
                ));
            }

            for f in &rows {
                for (c, t) in &checked_columns {
                    let Some(v) = f.partition_values.get(*c) else {
                        continue;
                    };
                    if !is_read_by_deltalake(t, v) {
                        return Err(FfiError::new(
                            FfiErrorKind::INVALID_OPERATION,
                            format!("delta: partition value {v:?} of {c:?} left to deltalake"),
                        ));
                    }
                }
            }
            let mut paths = Vec::with_capacity(rows.len());
            for f in &rows {
                let path = file_uri(&table_root, &f.path, local_percent)?;
                // Main's route raises where a partitioned table's file_uris() do not end in
                // the decoded log path (cloud URLs escape what the log leaves raw: a space, a
                // non-ASCII character in a partition directory); that error is left to it.
                if !partition_columns.is_empty() && !path.ends_with(&decode(&f.path)) {
                    return Err(FfiError::new(
                        FfiErrorKind::INVALID_OPERATION,
                        format!("delta: file path {path:?} does not end in the log path"),
                    ));
                }
                paths.push(path);
            }
            let stats = batch
                .column_by_name("stats_parsed")
                .and_then(|c| c.as_any().downcast_ref::<StructArray>().cloned());
            let num_records = {
                let parsed = stats
                    .as_ref()
                    .and_then(|s| s.column_by_name("numRecords"))
                    .cloned();
                let parsed = parsed.and_then(|c| c.as_any().downcast_ref::<Int64Array>().cloned());
                (rows.iter().enumerate())
                    .map(|(i, f)| match (&f.stats, &parsed) {
                        (Some(s), _) => Some(s.num_records as i64),
                        (None, Some(p)) if p.is_valid(i) => Some(p.value(i)),
                        _ => None,
                    })
                    .collect::<Int64Array>()
            };
            let counts: Vec<Option<i64>> = num_records.iter().collect();
            let mut columns: Vec<ArrayRef> = vec![
                Arc::new(StringViewArray::from_iter_values(&paths)),
                Arc::new(rows.iter().map(|f| f.size).collect::<Int64Array>()),
                Arc::new(num_records),
            ];
            if !partition_columns.is_empty() {
                let parsed = batch
                    .column_by_name("partitionValues_parsed")
                    .ok_or_else(|| {
                        from_kernel(
                            "scan metadata",
                            KernelError::MissingColumn("partitionValues_parsed".into()),
                        )
                    })?;
                let raw = |i: usize, c: &str| rows[i].partition_values.get(c).cloned();
                columns.push(partition_values(
                    parsed,
                    schema
                        .field_with_name("partition")
                        .map_err(arrow_err)?
                        .data_type(),
                    &raw,
                )?);
            }
            if let Some(types) = &stats_types {
                let stats = stats.as_ref().ok_or_else(|| {
                    from_kernel(
                        "scan metadata",
                        KernelError::MissingColumn("stats_parsed".into()),
                    )
                })?;
                for (name, dt) in ["minValues", "maxValues", "nullCount"]
                    .into_iter()
                    .zip(types)
                {
                    let Some(c) = stats.column_by_name(name) else {
                        if matches!(dt, DataType::Struct(f) if f.is_empty()) {
                            let empty = StructArray::new_empty_fields(stats.len(), None);
                            columns.push(Arc::new(empty));
                            continue;
                        }
                        return Err(from_kernel(
                            "scan metadata",
                            KernelError::MissingColumn(name.into()),
                        ));
                    };
                    columns.push(rename(c, dt)?);
                }
            }
            t_assemble += ms(t_batch);
            let t_batch = std::time::Instant::now();
            if has_dvs {
                refuse_absolute_deletion_vectors(batch, &table_root)?;
                let (dv_engine, _) = dv_engine.as_ref().expect("an engine for deletion vectors");
                // Kernel's own decode of each file's vector, and its bit-packed mask, on up to
                // `DV_THREADS` threads (the caching engine reads each DV file once, however many
                // threads ask for it).
                let t_decode = std::time::Instant::now();
                let items: Vec<_> = rows.iter().zip(&counts).collect();
                let decoded = parallel_map(&items, DV_THREADS, |(f, count)| {
                    let mask = (f
                        .dv_info
                        .get_selection_vector(dv_engine.as_ref(), &table_root))
                    .map_err(|e| from_kernel("cannot read a deletion vector", e))?;
                    let Some(mut mask) = mask else {
                        return Ok(None);
                    };
                    // Kernel's mask ends at the last deleted row; rows after it are kept.
                    // deltalake's own route pads to the row count too, and fails
                    // without one: left to it.
                    let Some(n) = count else {
                        return Err(FfiError::new(
                            FfiErrorKind::INVALID_OPERATION,
                            "delta: missing numRecords for a file with a deletion vector"
                                .to_string(),
                        ));
                    };
                    mask.resize(mask.len().max(*n as usize), true);
                    Ok(Some(BooleanArray::from(mask)))
                });
                t_dv_decode += ms(t_decode);
                let mut lengths = Vec::with_capacity(decoded.len());
                let mut valid = Vec::with_capacity(decoded.len());
                let mut parts: Vec<BooleanArray> = vec![];
                for mask in decoded {
                    match mask? {
                        Some(m) => {
                            dv_files += 1;
                            lengths.push(m.len());
                            valid.push(true);
                            parts.push(m);
                        },
                        None => {
                            lengths.push(0);
                            valid.push(false);
                        },
                    }
                }
                let values = if parts.is_empty() {
                    Arc::new(BooleanArray::from(Vec::<bool>::new())) as ArrayRef
                } else {
                    let refs: Vec<&dyn Array> = parts.iter().map(|a| a as &dyn Array).collect();
                    delta_kernel::arrow::compute::concat(&refs).map_err(arrow_err)?
                };
                let item = Field::new("item", DataType::Boolean, true);
                let masks = LargeListArray::try_new(
                    item.into(),
                    OffsetBuffer::from_lengths(lengths),
                    values,
                    Some(NullBuffer::from(valid)),
                )
                .map_err(arrow_err)?;
                columns.push(Arc::new(masks));
            }
            t_dv += ms(t_batch);
            batches.push(RecordBatch::try_new(schema.clone(), columns).map_err(arrow_err)?);
        }
        log(format!(
            "delta: scan_metadata iteration {t_replay:.1} ms (Kernel log replay, visit, selection), \
             partition/stats/path assembly {t_assemble:.1} ms"
        ));
        if let Some((_, cache)) = &dv_engine {
            let (reads, bytes, read_ms) = cache.stats();
            log(format!(
                "delta: deletion vectors: {dv_files} files with one, {reads} DV files read ({bytes} bytes, \
                 {read_ms:.1} ms summed read time), Kernel decode (parallel) {t_dv_decode:.1} ms, decode+build {t_dv:.1} ms total"
            ));
        }
        log(format!("delta: files() total {:.1} ms", ms(t_all)));
        Ok(Files { schema, batches })
    }
}

/// Deletion vectors decoded at once.
const DV_THREADS: usize = 16;

/// `f` over `items` on up to `threads` scoped threads, results in the order of `items`.
fn parallel_map<T: Sync, R: Send>(
    items: &[T],
    threads: usize,
    f: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut parts: Vec<Vec<(usize, R)>> = std::thread::scope(|s| {
        let workers: Vec<_> = (0..threads.min(items.len()))
            .map(|_| {
                s.spawn(|| {
                    let mut out = vec![];
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(item) = items.get(i) else { break out };
                        out.push((i, f(item)));
                    }
                })
            })
            .collect();
        // A panic of `f` is the plugin's panic: it reaches `catch_panic`.
        workers.into_iter().map(|w| w.join().unwrap()).collect()
    });
    let mut all: Vec<(usize, R)> = parts.drain(..).flatten().collect();
    all.sort_unstable_by_key(|(i, _)| *i);
    all.into_iter().map(|(_, r)| r).collect()
}

/// Kernel's own client reads an absolute deletion vector (`p`: its path or presigned URL),
/// bypassing the host's storage; only table-relative (`u`) and inline (`i`) ones are read here.
/// A table with another kind is left to deltalake.
fn refuse_absolute_deletion_vectors(
    batch: &RecordBatch,
    table_root: &url::Url,
) -> PluginResult<()> {
    let dv = batch
        .column_by_name("deletionVector")
        .and_then(|c| c.as_any().downcast_ref::<StructArray>());
    let kinds = dv
        .and_then(|c| c.column_by_name("storageType"))
        .and_then(|c| c.as_any().downcast_ref::<StringArray>());
    let paths = dv
        .and_then(|c| c.column_by_name("pathOrInlineDv"))
        .and_then(|c| c.as_any().downcast_ref::<StringArray>());
    let Some(kinds) = kinds else {
        return Err(from_kernel(
            "scan metadata",
            KernelError::MissingColumn("deletionVector.storageType".into()),
        ));
    };
    if let Some(kind) = kinds.iter().flatten().find(|k| !matches!(*k, "u" | "i")) {
        return Err(FfiError::new(
            FfiErrorKind::INVALID_OPERATION,
            format!("delta: a deletion vector of storage type {kind:?} is not read natively"),
        ));
    }
    // A table-relative descriptor's random prefix is joined onto the root as Kernel does; one that
    // resolves outside the table (a `..` or a rooted or absolute prefix) is left to deltalake.
    if let Some(paths) = paths {
        for (kind, path) in kinds.iter().zip(paths.iter()) {
            let (Some("u"), Some(path)) = (kind, path) else {
                continue;
            };
            let prefix = path.get(..path.len().saturating_sub(20)).unwrap_or(path);
            let name = "deletion_vector_00000000-0000-0000-0000-000000000000.bin";
            let rel = if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{prefix}/{name}")
            };
            let inside = table_root.join(&rel).is_ok_and(|u| {
                u.scheme() == table_root.scheme()
                    && u.host_str() == table_root.host_str()
                    && u.port() == table_root.port()
                    && u.path().starts_with(table_root.path())
                    && !u.path_segments().is_some_and(|mut s| s.any(|p| p == ".."))
            });
            if !inside {
                return Err(FfiError::new(
                    FfiErrorKind::INVALID_OPERATION,
                    format!("delta: a deletion vector path {path:?} leaves the table root"),
                ));
            }
        }
    }
    Ok(())
}

fn ms(t: std::time::Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn decode(log_path: &str) -> String {
    percent_encoding::percent_decode_str(log_path)
        .decode_utf8_lossy()
        .into_owned()
}

/// The file's path as deltalake's `file_uris()` gives it, which is the form Polars' own route
/// scans: the percent-decoded log path below the table root, as a plain filesystem path for a
/// local table and as a URL (joined as delta-rs does) otherwise.
fn file_uri(table_root: &url::Url, log_path: &str, local_percent: bool) -> PluginResult<String> {
    let decoded = decode(log_path);
    let err = |e| from_kernel("file path", KernelError::InvalidUrl(e));
    // Main's route opens the file through object_store, which normalizes a path that does not
    // parse (a control character, a `.` or `..` or empty segment) into another file's name: such
    // a path is left to it. A leading or trailing `/` is dropped by `parse`, so it is left too.
    if decoded.starts_with('/')
        || decoded.ends_with('/')
        || object_store::path::Path::parse(&decoded).is_err()
    {
        return Err(FfiError::new(
            FfiErrorKind::INVALID_OPERATION,
            format!("delta: file path {log_path:?} is not a plain object-store path"),
        ));
    }
    if table_root.scheme() == "file" {
        // Main's route does not decode a local add path: it reads the file named by the log's
        // own characters, a `%09` included. That is a known gap there, left for later: this
        // route does not read another file than main would, it leaves such a table to it.
        if log_path.contains('%') && !local_percent {
            return Err(FfiError::new(
                FfiErrorKind::INVALID_OPERATION,
                format!("delta: local file path {log_path:?} has a '%'"),
            ));
        }
        let root = table_root.to_file_path().map_err(|()| {
            from_kernel(
                "file path",
                KernelError::generic("table root is not a local path"),
            )
        })?;
        let root = root.to_string_lossy();
        return Ok(format!("{}/{decoded}", root.trim_end_matches('/')));
    }
    Ok(table_root.join(&decoded).map_err(err)?.to_string())
}

#[cfg(test)]
mod tests {
    use delta_kernel::arrow::array::{Date32Array, Decimal128Array, Float64Array, StringArray};
    use delta_kernel::arrow::compute::concat_batches;

    use super::*;
    use crate::delta::snapshot::tests::fixture;
    use crate::delta::test_host::TestHost;

    /// The file table of a fixture as one batch.
    pub(crate) fn files(name: &str, version: Option<i64>, stats: &[&str]) -> RecordBatch {
        let host = TestHost::new();
        let table = Table::open(host.host(), &fixture(name), version, &[]).unwrap();
        let stats: Vec<_> = stats.iter().map(|s| s.to_string()).collect();
        let f = table.files_in(&stats, &|_| {}, true).unwrap();
        let batch = concat_batches(&f.schema, &f.batches).unwrap();
        // Every path is an existing local file.
        for p in col::<StringViewArray>(&batch, "path").iter().flatten() {
            assert!(std::path::Path::new(p).exists(), "{p}");
        }
        batch
    }

    pub(crate) fn col<'a, A: 'static>(b: &'a RecordBatch, name: &str) -> &'a A {
        b.column_by_name(name)
            .unwrap()
            .as_any()
            .downcast_ref::<A>()
            .unwrap()
    }

    fn sub<'a, A: 'static>(b: &'a RecordBatch, name: &str, field: &str) -> &'a A {
        col::<StructArray>(b, name)
            .column_by_name(field)
            .unwrap()
            .as_any()
            .downcast_ref::<A>()
            .unwrap()
    }

    fn names(b: &RecordBatch) -> Vec<&str> {
        b.schema_ref()
            .fields()
            .iter()
            .map(|f| f.name().as_str())
            .collect()
    }

    #[test]
    fn no_statistics_no_partitions() {
        let b = files("spark-delta-table", None, &[]);
        assert_eq!(names(&b), ["path", "size", "num_records"]);
        assert_eq!(b.num_rows(), 2);
        assert_eq!(col::<Int64Array>(&b, "num_records").null_count(), 2);
        assert_eq!(files("spark-delta-table", Some(0), &[]).num_rows(), 1);
        // Requested, but the files have no statistics: the columns are there, with nulls.
        let b = files("spark-delta-table", None, &["age"]);
        assert_eq!(
            sub::<delta_kernel::arrow::array::Int32Array>(&b, "min", "age").null_count(),
            2
        );
    }

    #[test]
    fn partition_values_are_typed_and_paths_stay_escaped() {
        let b = files("partitioned", None, &[]);
        assert_eq!(names(&b), ["path", "size", "num_records", "partition"]);
        let p = sub::<StringArray>(&b, "partition", "p");
        let d = sub::<Date32Array>(&b, "partition", "d");
        let mut got: Vec<_> = (0..b.num_rows())
            .map(|i| {
                (
                    p.iter().nth(i).unwrap().map(String::from),
                    d.iter().nth(i).unwrap(),
                )
            })
            .collect();
        got.sort();
        let day = |y, m, dd| {
            (chrono::NaiveDate::from_ymd_opt(y, m, dd).unwrap()
                - chrono::NaiveDate::from_ymd_opt(1970, 1, 1).unwrap())
            .num_days() as i32
        };
        assert_eq!(
            got,
            [
                (None, None),
                (Some("100%/x".into()), Some(day(2024, 1, 3))),
                (Some("a b".into()), Some(day(2024, 1, 2))),
                (Some("é+".into()), Some(day(1999, 12, 31))),
            ]
        );
        // The directory is `p=100%25%2Fx` on disk; the path is the log's, decoded once (as
        // deltalake's `file_uris()` gives it), not a URL.
        assert!(
            col::<StringViewArray>(&b, "path")
                .iter()
                .flatten()
                .any(|p| p.contains("/p=100%25%2Fx/") && !p.starts_with("file:"))
        );
        assert_eq!(files("partitioned", Some(0), &[]).num_rows(), 1);
    }

    #[test]
    fn typed_statistics() {
        let all = ["i", "f", "s", "ts", "ntz", "d", "b", "dec", "missing", "i"];
        let b = files("stats", Some(0), &all);
        assert_eq!(
            names(&b),
            ["path", "size", "num_records", "min", "max", "null_count"]
        );
        assert_eq!(col::<Int64Array>(&b, "num_records").value(0), 3);
        assert_eq!(sub::<Int64Array>(&b, "min", "i").value(0), 1);
        assert_eq!(sub::<Int64Array>(&b, "max", "i").value(0), 5);
        // NaN is not in the statistics.
        assert_eq!(sub::<Float64Array>(&b, "min", "f").value(0), -2.0);
        assert_eq!(sub::<Float64Array>(&b, "max", "f").value(0), 1.5);
        assert_eq!(sub::<StringArray>(&b, "max", "s").value(0), "zz");
        assert_eq!(sub::<Decimal128Array>(&b, "min", "dec").value(0), -350);
        assert_eq!(sub::<Int64Array>(&b, "null_count", "b").value(0), 1);
        // Millisecond precision, as written by delta-rs (2024-05-06T07:08:09.123Z).
        let ts = sub::<delta_kernel::arrow::array::TimestampMicrosecondArray>(&b, "min", "ts");
        assert_eq!(ts.value(0), 1_714_979_289_123_000);
        // No min/max for a boolean; its null count is there.
        let DataType::Struct(min) = b
            .schema()
            .field_with_name("min")
            .unwrap()
            .data_type()
            .clone()
        else {
            panic!()
        };
        assert!(min.iter().all(|f| f.name() != "b") && min.len() == 7);

        // The second file is all nulls: counts but no bounds.
        let b = files("stats", None, &["i"]);
        assert_eq!(b.num_rows(), 2);
        let nulls: Vec<_> = (0..2)
            .map(|r| {
                (
                    sub::<Int64Array>(&b, "min", "i").is_null(r),
                    sub::<Int64Array>(&b, "null_count", "i").value(r),
                )
            })
            .collect();
        assert!(nulls.contains(&(true, 2)) && nulls.contains(&(false, 1)));
        // Only a boolean (null counts, no bounds): the counts stay, with empty min and max.
        let b = files("stats", Some(0), &["b"]);
        assert_eq!(
            names(&b),
            ["path", "size", "num_records", "min", "max", "null_count"]
        );
        assert_eq!(sub::<Int64Array>(&b, "null_count", "b").value(0), 1);
        let DataType::Struct(min) = b
            .schema()
            .field_with_name("min")
            .unwrap()
            .data_type()
            .clone()
        else {
            panic!()
        };
        assert!(min.is_empty());
        // Statistics columns that are partition columns or unknown leave the columns out.
        assert_eq!(
            names(&files("partitioned", None, &["p", "zz"])),
            ["path", "size", "num_records", "partition"]
        );
    }

    #[test]
    fn checkpoint_and_time_travel() {
        // Latest: the checkpoint at version 2 (3 files) and the commit after it.
        assert_eq!(files("checkpointed", None, &["a"]).num_rows(), 4);
        let b = files("checkpointed", Some(2), &["a"]);
        assert_eq!(b.num_rows(), 3);
        assert_eq!(col::<Int64Array>(&b, "num_records").values(), &[2, 2, 2]);
        let mut max: Vec<_> = sub::<Int64Array>(&b, "max", "a").values().to_vec();
        max.sort();
        assert_eq!(max, [10, 11, 12]);
        assert_eq!(files("checkpointed", Some(1), &[]).num_rows(), 2);
    }

    #[test]
    fn deletion_vectors_are_decoded_to_keep_masks() {
        use delta_kernel::arrow::array::{BooleanArray, LargeListArray};
        let masks = |name| {
            let b = files(name, None, &[]);
            assert_eq!(names(&b).last(), Some(&"selection_vector"));
            let l = col::<LargeListArray>(&b, "selection_vector");
            (0..b.num_rows())
                .map(|i| {
                    l.is_valid(i).then(|| {
                        let v = l.value(i);
                        v.as_any()
                            .downcast_ref::<BooleanArray>()
                            .unwrap()
                            .iter()
                            .flatten()
                            .collect::<Vec<_>>()
                    })
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            masks("deletion-vector"),
            [Some(vec![true, false, true, true, false, true])]
        );
        // Partitioned, with an escaped value in the directory; the mask is as long as the file.
        assert_eq!(
            masks("deletion-vector-partitioned"),
            [Some(vec![false, true, true, false])]
        );
        // A table without the feature has no column.
        assert!(!names(&files("partitioned", None, &[])).contains(&"selection_vector"));
    }

    #[test]
    fn absolute_deletion_vectors_are_refused() {
        // A copy of the fixture whose vector is an absolute one.
        let dir = tempfile::tempdir().unwrap();
        let src =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/deletion-vector");
        let root = dir.path().join("t");
        std::fs::create_dir_all(root.join("_delta_log")).unwrap();
        for e in std::fs::read_dir(&src).unwrap().flatten() {
            if e.path().is_file() {
                std::fs::copy(e.path(), root.join(e.file_name())).unwrap();
            }
        }
        let mut changed = 0;
        for e in std::fs::read_dir(src.join("_delta_log")).unwrap().flatten() {
            let log = std::fs::read_to_string(e.path()).unwrap();
            let new = log.replace(r#""storageType": "u""#, r#""storageType": "p""#);
            changed += usize::from(new != log);
            std::fs::write(root.join("_delta_log").join(e.file_name()), new).unwrap();
        }
        assert_eq!(changed, 1);

        let host = TestHost::new();
        let uri = url::Url::from_directory_path(root.canonicalize().unwrap()).unwrap();
        let table = Table::open(host.host(), uri.as_str(), None, &[]).unwrap();
        let err = table.files(&[], &|_| {}).err().unwrap();
        assert_eq!(err.kind(), FfiErrorKind::INVALID_OPERATION);
        assert!(err.message().contains("\"p\""), "{}", err.message());
    }

    #[test]
    fn deletion_vector_prefixes_leaving_the_table_root_are_refused() {
        let src =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/deletion-vector");
        let host = TestHost::new();
        // The fixture's descriptor is `NB9%!*R(^lZqAtR/0{C?`: 20 characters, no prefix.
        for (prefix, escapes) in [("../x", true), ("/x", true), ("//h", true), ("ab", false)] {
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().join("t");
            std::fs::create_dir_all(root.join("_delta_log")).unwrap();
            for e in std::fs::read_dir(&src).unwrap().flatten() {
                if e.path().is_file() {
                    std::fs::copy(e.path(), root.join(e.file_name())).unwrap();
                }
            }
            for e in std::fs::read_dir(src.join("_delta_log")).unwrap().flatten() {
                let log = std::fs::read_to_string(e.path()).unwrap();
                let new = log.replace(
                    r#""pathOrInlineDv": ""#,
                    &format!(r#""pathOrInlineDv": "{prefix}"#),
                );
                std::fs::write(root.join("_delta_log").join(e.file_name()), new).unwrap();
            }
            let uri = url::Url::from_directory_path(root.canonicalize().unwrap()).unwrap();
            let table = Table::open(host.host(), uri.as_str(), None, &[]).unwrap();
            let err = table.files(&[], &|_| {}).err().unwrap();
            assert_eq!(
                err.message().contains("leaves the table root"),
                escapes,
                "{prefix}: {}",
                err.message()
            );
        }
    }

    #[test]
    fn deletion_vectors_are_applied_under_roots_main_cannot_use() {
        use delta_kernel::arrow::array::{BooleanArray, LargeListArray};
        let src =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/deletion-vector");
        let dir = tempfile::tempdir().unwrap();
        let host = TestHost::new();
        // Main's route ignores the vectors under these roots; this one applies them.
        // (A `?` cannot be in a Windows file name.)
        for name in ["t#1", "t%1", "t 1", "t?1", "t\u{e9}1"] {
            if cfg!(windows) && name.contains('?') {
                continue;
            }
            let root = dir.path().join(name);
            std::fs::create_dir_all(root.join("_delta_log")).unwrap();
            for e in std::fs::read_dir(&src).unwrap().flatten() {
                if e.path().is_file() {
                    std::fs::copy(e.path(), root.join(e.file_name())).unwrap();
                }
            }
            for e in std::fs::read_dir(src.join("_delta_log")).unwrap().flatten() {
                std::fs::copy(e.path(), root.join("_delta_log").join(e.file_name())).unwrap();
            }
            let uri = url::Url::from_directory_path(root.canonicalize().unwrap()).unwrap();
            let table = Table::open(host.host(), uri.as_str(), None, &[]).unwrap();
            let f = table.files(&[], &|_| {}).unwrap();
            let b = concat_batches(&f.schema, &f.batches).unwrap();
            let l = col::<LargeListArray>(&b, "selection_vector");
            assert_eq!(b.num_rows(), 1, "{name}");
            let v = l.value(0);
            let mask: Vec<bool> = v
                .as_any()
                .downcast_ref::<BooleanArray>()
                .unwrap()
                .iter()
                .flatten()
                .collect();
            assert_eq!(mask, [true, false, true, true, false, true], "{name}");
        }
    }

    #[test]
    fn typed_partition_values_must_match_the_log() {
        use delta_kernel::arrow::array::Int64Array;
        let target = DataType::Struct(
            vec![
                Field::new("p", DataType::Int64, true),
                Field::new("q", DataType::Utf8, true),
            ]
            .into(),
        );
        // The files' maps: `p` always, `q` unless null.
        let maps = [("1", Some("a")), ("2", None), ("3", Some(""))];
        let files = |i: usize, c: &str| match c {
            "p" => Some(maps[i].0.to_string()),
            _ => maps[i].1.map(String::from),
        };
        let typed = |p: Vec<i64>, q: Vec<Option<&str>>, valid: Option<Vec<bool>>| -> ArrayRef {
            let columns: Vec<ArrayRef> = vec![
                Arc::new(Int64Array::from(p)),
                Arc::new(StringArray::from(q)),
            ];
            let DataType::Struct(fields) = &target else {
                unreachable!()
            };
            let nulls = valid.map(delta_kernel::arrow::buffer::NullBuffer::from);
            Arc::new(StructArray::new(fields.clone(), columns, nulls))
        };
        let good = typed(vec![1, 2, 3], vec![Some("a"), None, Some("")], None);
        assert!(partition_values(&good, &target, &files).is_ok());
        // Typed null, the map has a value (a hand-edited checkpoint).
        let null_child = typed(vec![1, 2, 3], vec![None, None, Some("")], None);
        // A value the log has no value for.
        let extra = typed(vec![1, 2, 3], vec![Some("a"), Some("b"), None], None);
        // A different string.
        let other = typed(vec![1, 2, 3], vec![Some("x"), None, None], None);
        // A null struct (a row the writer left out).
        let null_struct = typed(
            vec![1, 2, 3],
            vec![Some("a"), None, Some("")],
            Some(vec![true, false, true]),
        );
        for bad in [null_child, extra, other, null_struct] {
            let err = partition_values(&bad, &target, &files).unwrap_err();
            assert_eq!(err.kind(), FfiErrorKind::INVALID_OPERATION);
        }
    }

    #[test]
    fn file_uri_forms() {
        // A local root in the platform's own path form.
        let dir = tempfile::tempdir().unwrap();
        let local = url::Url::from_directory_path(dir.path().join("x")).unwrap();
        let root = local.to_file_path().unwrap().to_string_lossy().into_owned();
        let root = root.trim_end_matches('/');
        assert_eq!(
            file_uri(&local, "p=a%2520b/f.parquet", true).unwrap(),
            format!("{root}/p=a%20b/f.parquet")
        );
        let s3 = url::Url::parse("s3://b/x/").unwrap();
        // Joined as delta-rs does: what the decoded path leaves raw is escaped, `%` is not.
        assert_eq!(
            file_uri(&s3, "p=a%20b/f.parquet", false).unwrap(),
            "s3://b/x/p=a%20b/f.parquet"
        );
        assert_eq!(
            file_uri(&s3, "p=a%2520b/f.parquet", false).unwrap(),
            "s3://b/x/p=a%20b/f.parquet"
        );
        // A local path with a `%` is left to main's route.
        assert_eq!(
            file_uri(&local, "tab%09file.parquet", false)
                .unwrap_err()
                .kind(),
            FfiErrorKind::INVALID_OPERATION
        );
        assert_eq!(
            file_uri(&local, "plain.parquet", false).unwrap(),
            format!("{root}/plain.parquet")
        );
        // A path object_store would rewrite to another name is left to main's route.
        for bad in [
            "tab\tfile.parquet",
            "./x",
            "a//b",
            "../x",
            "a/./b",
            "/x",
            "x/",
        ] {
            for root in [&local, &s3] {
                assert_eq!(
                    file_uri(root, bad, false).unwrap_err().kind(),
                    FfiErrorKind::INVALID_OPERATION,
                    "{bad:?}"
                );
            }
        }
    }

    #[test]
    fn a_local_table_with_a_percent_in_a_path_is_refused() {
        let host = TestHost::new();
        let table = Table::open(host.host(), &fixture("partitioned"), None, &[]).unwrap();
        let err = table.files(&[], &|_| {}).err().unwrap();
        assert_eq!(err.kind(), FfiErrorKind::INVALID_OPERATION);
        // The version-0 file is `p=a%2520b/...` too.
        let table = Table::open(host.host(), &fixture("partitioned"), Some(0), &[]).unwrap();
        assert!(table.files(&[], &|_| {}).is_err());
        // Without a `%` in any path the table is read.
        let table = Table::open(host.host(), &fixture("spark-delta-table"), None, &[]).unwrap();
        assert!(table.files(&[], &|_| {}).is_ok());
    }

    /// Writes the file tables of the fixtures as Arrow IPC files into `$DUMP_DIR`, for comparing
    /// them with deltalake's (`tests/compare_deltalake.py`):
    /// `DUMP_DIR=/tmp/x cargo test -p polars-delta --lib -- --ignored dump_file_tables`.
    #[test]
    #[ignore]
    fn dump_file_tables() {
        use delta_kernel::arrow::ipc::writer::FileWriter;
        let dir = std::path::PathBuf::from(std::env::var("DUMP_DIR").unwrap());
        let cases: [(&str, &[&str]); 6] = [
            ("spark-delta-table", &[]),
            ("partitioned", &[]),
            ("stats", &["i", "f", "s", "ts", "ntz", "d", "b", "dec"]),
            ("checkpointed", &["a"]),
            ("deletion-vector", &["x", "y"]),
            ("deletion-vector-partitioned", &["x"]),
        ];
        for (name, stats) in cases {
            let b = files(name, None, stats);
            let mut w = FileWriter::try_new(
                std::fs::File::create(dir.join(format!("{name}.arrow"))).unwrap(),
                &b.schema(),
            )
            .unwrap();
            w.write(&b).unwrap();
            w.finish().unwrap();
        }
    }

    fn timestamp_table(column_type: &str, value: &str) -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().unwrap();
        let log = dir.path().join("_delta_log");
        std::fs::create_dir_all(&log).unwrap();
        let schema = format!(
            r#"{{"type":"struct","fields":[{{"name":"x","type":"long","nullable":true,"metadata":{{}}}},{{"name":"p","type":"{column_type}","nullable":true,"metadata":{{}}}}]}}"#
        );
        let actions = [
            r#"{"protocol":{"minReaderVersion":3,"minWriterVersion":7,"readerFeatures":["timestampNtz"],"writerFeatures":["timestampNtz"]}}"#.to_string(),
            format!(
                r#"{{"metaData":{{"id":"t","format":{{"provider":"parquet","options":{{}}}},"schemaString":{schema:?},"partitionColumns":["p"],"configuration":{{}},"createdTime":0}}}}"#
            ),
            format!(
                r#"{{"add":{{"path":"a.parquet","partitionValues":{{"p":"{value}"}},"size":1,"modificationTime":0,"dataChange":true,"stats":"{{\"numRecords\":1}}"}}}}"#
            ),
        ];
        let text: String = actions.iter().map(|a| format!("{a}\n")).collect();
        std::fs::write(log.join("00000000000000000000.json"), text).unwrap();
        let uri = url::Url::from_directory_path(dir.path().canonicalize().unwrap()).unwrap();
        (dir, uri.into())
    }

    #[test]
    fn sub_microsecond_timestamp_partition_values_are_left_to_deltalake() {
        let host = TestHost::new();
        let read = |ty: &str, value: &str| {
            let (_dir, uri) = timestamp_table(ty, value);
            let table = Table::open(host.host(), &uri, None, &[]).unwrap();
            table.files_in(&[], &|_| {}, true).map(|f| f.batches.len())
        };
        for ty in ["timestamp", "timestamp_ntz"] {
            for refused in [
                "1969-12-31 23:59:59.123456789",
                "2024-01-01 00:00:00.123456001",
                "2024-01-01 00:00:00.0000001",
            ] {
                let err = read(ty, refused).unwrap_err();
                assert_eq!(
                    err.kind(),
                    FfiErrorKind::INVALID_OPERATION,
                    "{ty} {refused}"
                );
            }
            for accepted in [
                "1969-12-31 23:59:59.123456000",
                "2024-01-01 00:00:00.123456",
                "2024-01-01 00:00:00",
            ] {
                assert_eq!(read(ty, accepted).unwrap(), 1, "{ty} {accepted}");
            }
        }
        // Where deltalake raises, the native route would read a value: left to it.
        for (ty, refused) in [
            ("date", "2024-01-01 00:00:00"),
            ("timestamp", "2024-01-01"),
            ("timestamp_ntz", "2024-01-01T00:00:00"),
            ("timestamp_ntz", "2024-01-01 00:00:00+01:00"),
        ] {
            let err = read(ty, refused).unwrap_err();
            assert_eq!(
                err.kind(),
                FfiErrorKind::INVALID_OPERATION,
                "{ty} {refused}"
            );
        }
        for (ty, accepted) in [
            ("date", "2024-1-5"),
            ("date", "0001-01-01"),
            ("timestamp", "2024-01-01 00:00:00+01:00"),
            ("timestamp", "2024-01-01T00:00:00.5+0530"),
            ("timestamp_ntz", "1969-12-31 23:59:59.5"),
        ] {
            assert_eq!(read(ty, accepted).unwrap(), 1, "{ty} {accepted}");
        }
        // The ISO form Kernel also reads for `timestamp`.
        assert!(read("timestamp", "2024-01-01T00:00:00.1234567Z").is_err());
        assert_eq!(read("timestamp", "2024-01-01T00:00:00.123456Z").unwrap(), 1);
    }
}
