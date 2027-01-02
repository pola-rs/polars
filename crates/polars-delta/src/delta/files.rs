//! The aligned file table: one row per data file in Kernel's scan order, from
//! `Scan::scan_metadata`. Typed partition values and statistics are Kernel's own
//! (`partitionValues_parsed`, `stats_parsed`); this module assembles the file table.
use std::collections::BTreeSet;
use std::sync::Arc;

use delta_kernel::arrow::array::{
    Array, ArrayRef, BinaryArray, BooleanArray, Date32Array, Decimal128Array, Float32Array,
    Float64Array, Int8Array, Int16Array, Int32Array, Int64Array, RecordBatch, StringArray,
    StringViewArray, StructArray, TimestampMicrosecondArray,
};
use delta_kernel::arrow::buffer::NullBuffer;
use delta_kernel::arrow::datatypes::{DataType, Field, Fields, Schema, SchemaRef};
use delta_kernel::engine::arrow_conversion::TryIntoArrow;
use delta_kernel::engine::arrow_data::ArrowEngineData;
use delta_kernel::expressions::{ColumnName, Scalar};
use delta_kernel::scan::state::ScanFile;
use delta_kernel::scan::{PartitionValuesOptions, ScanMetadata, StatsOptions};
use delta_kernel::schema::{DataType as KernelType, PrimitiveType, StructType};
use delta_kernel::table_features::ColumnMappingMode;
use delta_kernel::{FilteredEngineData, KernelError};
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};
use polars_io_ext_ffi::delta_v2::OutputHeader;
use url::{Position, Url};

use crate::delta::error::from_kernel;
use crate::delta::host::PluginResult;
use crate::delta::snapshot::OpenedSnapshot;

/// One Delta snapshot with its logical schema and aligned file table.
#[derive(Debug)]
pub struct FilePlan {
    pub header: OutputHeader,
    pub schema: Schema,
    pub file_schema: SchemaRef,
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
        FfiErrorKind::OTHER,
        format!("delta: no {name:?} in Kernel's parsed values"),
    )
}

/// `array` shaped as `target`: each struct child is selected by name, not by position (Kernel
/// orders partition values by the table schema, the contract by `partitionColumns`, and
/// statistics by the table schema, not by request), and named as in `target` (Kernel names them
/// physically, the contract logically; column mapping is not read natively, so the names agree).
fn project_struct(
    array: &ArrayRef,
    target: &DataType,
    parent_nulls: Option<&NullBuffer>,
) -> PluginResult<ArrayRef> {
    let (DataType::Struct(fields), Some(s)) =
        (target, array.as_any().downcast_ref::<StructArray>())
    else {
        return Ok(array.clone());
    };
    let nulls = NullBuffer::union(s.nulls(), parent_nulls);
    if fields.is_empty() {
        return Ok(Arc::new(StructArray::new_empty_fields(s.len(), nulls)));
    }
    let children = fields
        .iter()
        .map(|f| {
            let c = s
                .column_by_name(f.name())
                .ok_or_else(|| missing_child(f.name()))?;
            project_struct(c, f.data_type(), None)
        })
        .collect::<PluginResult<Vec<_>>>()?;
    Ok(Arc::new(
        StructArray::try_new(fields.clone(), children, nulls).map_err(arrow_err)?,
    ))
}

/// An empty partition value is null in the Delta log. Kernel's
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

/// Whether row `i` of the typed partition column `child` is the value the raw map text `raw` has,
/// for a column of type `kind`: the text read as the column's type (Kernel's own parse), so
/// `"007"` is 7. Anything that cannot be shown equal is not: a text that does not parse, an
/// array of another type, a float of the other zero's sign (`-0.0` against `0.0`); two NaNs are
/// equal.
fn typed_equals(kind: &PrimitiveType, raw: &str, child: &ArrayRef, i: usize) -> bool {
    let Ok(scalar) = kind.parse_scalar(raw) else {
        return false;
    };
    macro_rules! same {
        ($array:ty, $value:expr) => {
            child
                .as_any()
                .downcast_ref::<$array>()
                .is_some_and(|a| a.value(i) == $value)
        };
    }
    match scalar {
        Scalar::Byte(v) => same!(Int8Array, v),
        Scalar::Short(v) => same!(Int16Array, v),
        Scalar::Integer(v) => same!(Int32Array, v),
        Scalar::Long(v) => same!(Int64Array, v),
        Scalar::Float(v) => child
            .as_any()
            .downcast_ref::<Float32Array>()
            .is_some_and(|a| {
                a.value(i).to_bits() == v.to_bits() || (a.value(i).is_nan() && v.is_nan())
            }),
        Scalar::Double(v) => child
            .as_any()
            .downcast_ref::<Float64Array>()
            .is_some_and(|a| {
                a.value(i).to_bits() == v.to_bits() || (a.value(i).is_nan() && v.is_nan())
            }),
        Scalar::Boolean(v) => same!(BooleanArray, v),
        Scalar::Date(v) => same!(Date32Array, v),
        Scalar::Timestamp(v) | Scalar::TimestampNtz(v) => same!(TimestampMicrosecondArray, v),
        Scalar::Decimal(d) => {
            matches!(
                child.data_type(),
                DataType::Decimal128(_, s) if i32::from(*s) == i32::from(d.scale())
            ) && same!(Decimal128Array, d.bits())
        },
        Scalar::String(v) => child
            .as_any()
            .downcast_ref::<StringArray>()
            .is_some_and(|a| a.value(i) == v),
        Scalar::Binary(v) => same!(BinaryArray, v.as_slice()),
        _ => false,
    }
}

/// Kernel can use pre-parsed checkpoint partition values. Verify they agree with each file's
/// raw partition value map before returning them.
fn partition_values(
    parsed: &ArrayRef,
    target: &DataType,
    files: &[ScanFile],
    schema: &StructType,
) -> PluginResult<ArrayRef> {
    let renamed = project_struct(parsed, target, None)?;
    let s = (renamed.as_any().downcast_ref::<StructArray>())
        .ok_or_else(|| missing_child("partitionValues_parsed"))?;
    let children: Vec<_> = s.columns().iter().map(null_empty).collect();
    let disagree = |what: String| {
        FfiError::new(
            FfiErrorKind::INVALID_ARGUMENT,
            format!("delta: the typed partition values do not match the log's ({what})"),
        )
    };
    if s.null_count() > 0 {
        return Err(disagree("a file has none".into()));
    }
    for (field, child) in s.fields().iter().zip(&children) {
        let dtype = schema.field(field.name()).map(|f| f.data_type());
        for (i, file) in files.iter().enumerate() {
            // An empty value is a null one, as in `null_empty`.
            let value = file
                .partition_values
                .get(field.name())
                .filter(|v| !v.is_empty());
            let typed = match (value, child.is_null(i), dtype) {
                (None, true, _) => continue,
                (Some(v), false, Some(KernelType::Primitive(kind))) => {
                    typed_equals(kind, v, child, i)
                },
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

// The null-count schema contains every eligible leaf, including leaves without bounds.
fn stats_leaf_columns<'a>(
    fields: &'a Fields,
    path: &mut Vec<&'a str>,
    columns: &mut Vec<ColumnName>,
) {
    for field in fields {
        path.push(field.name());
        match field.data_type() {
            DataType::Struct(children) => stats_leaf_columns(children, path, columns),
            _ => columns.push(ColumnName::new(path.iter().copied())),
        }
        path.pop();
    }
}

impl OpenedSnapshot {
    pub(super) fn files(
        &self,
        header: &OutputHeader,
        statistics_columns: Option<&[String]>,
        log: &dyn Fn(String),
    ) -> PluginResult<(SchemaRef, Vec<RecordBatch>)> {
        let result = self.replay_files(header, statistics_columns, log);
        if let Some(refusal) = self.storage.refusal() {
            return Err(from_kernel(
                "cannot read the log",
                KernelError::generic_err(refusal.clone()),
            ));
        }
        result
    }

    fn replay_files(
        &self,
        header: &OutputHeader,
        statistics_columns: Option<&[String]>,
        log: &dyn Fn(String),
    ) -> PluginResult<(SchemaRef, Vec<RecordBatch>)> {
        let t_all = std::time::Instant::now();
        let config = self.snapshot.table_configuration();
        if config.column_mapping_mode() != ColumnMappingMode::None {
            return Err(FfiError::new(
                FfiErrorKind::NOT_IMPLEMENTED,
                "delta: file planning with column mapping is unsupported",
            ));
        }
        let kernel_schema = self.snapshot.schema();
        let partition_columns = &header.partition_columns;
        let mut builder = self
            .snapshot
            .clone()
            .scan_builder()
            .without_row_transforms();
        if !partition_columns.is_empty() {
            builder = builder.with_partition_values(PartitionValuesOptions::with_struct());
        }
        builder = builder.with_stats(StatsOptions::all_struct());
        let stats_schemas = (builder.stats_output_schemas())
            .map_err(|e| from_kernel("cannot resolve the statistics columns", e))?;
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
                let requested = statistics_columns
                    .map(|columns| columns.iter().map(String::as_str).collect::<BTreeSet<_>>());
                // Kernel's statistics schema already follows the table schema order.
                let selected = |dt: &DataType| match dt {
                    DataType::Struct(fields) => DataType::Struct(
                        fields
                            .iter()
                            .filter(|f| {
                                !partition_columns.contains(f.name())
                                    && requested
                                        .as_ref()
                                        .is_none_or(|cols| cols.contains(f.name().as_str()))
                            })
                            .cloned()
                            .collect(),
                    ),
                    other => other.clone(),
                };
                get("nullCount").map(|nc| {
                    vec![
                        selected(get("minValues").unwrap_or(&empty)),
                        selected(get("maxValues").unwrap_or(&empty)),
                        selected(nc),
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
            if statistics_columns.is_some() {
                let [DataType::Struct(min), _, DataType::Struct(null_count)] = t.as_slice() else {
                    unreachable!()
                };
                let has_bounds = stats_schemas
                    .as_ref()
                    .is_some_and(|s| s.logical.field("minValues").is_some());
                // Keep the empty bounds structs' validity when the table has bounds
                // but the selected columns have only null counts.
                if !min.is_empty() || !has_bounds {
                    let mut columns = Vec::new();
                    stats_leaf_columns(null_count, &mut Vec::new(), &mut columns);
                    builder = builder.with_stats(StatsOptions::struct_columns(columns));
                }
            }
            for (name, dt) in ["min", "max", "null_count"].into_iter().zip(t) {
                fields.push(Field::new(name, dt.clone(), true));
            }
        }
        // Only tables with the deletion vectors feature have the column (null for files without).
        let has_dvs = header
            .reader_features
            .as_ref()
            .is_some_and(|fs| fs.iter().any(|f| f == "deletionVectors"));
        if has_dvs {
            fields.push(Field::new(
                "deletion_vector",
                DataType::Struct(dv_fields()),
                true,
            ));
        }
        let schema = Arc::new(Schema::new(fields));

        // An empty resolved selection keeps all_struct: Kernel would omit stats_parsed
        // entirely and lose row counts from checkpoints that provide only structured stats.
        let scan = builder
            .build()
            .map_err(|e| from_kernel("cannot build the scan", e))?;
        log(format!("delta: scan built in {:.1} ms", ms(t_all)));

        let engine = &self.engine;
        let (mut t_replay, mut t_assemble) = (0.0, 0.0);
        let table_root = scan.table_root().clone();
        let mut batches = vec![];
        let mut sms = scan
            .scan_metadata(engine)
            .map_err(|e| from_kernel("cannot read the log", e))?;
        loop {
            let t = std::time::Instant::now();
            let Some(sm) = sms.next() else { break };
            let sm = sm.map_err(|e| from_kernel("cannot read the log", e))?;
            t_replay += ms(t);
            let t_batch = std::time::Instant::now();
            let data = sm
                .scan_files
                .apply_selection_vector()
                .map_err(|e| from_kernel("cannot read the log", e))?;
            let selected = ScanMetadata {
                scan_files: FilteredEngineData::with_all_rows_selected(data),
                // The scan was built without row transforms.
                scan_file_transforms: Vec::new(),
            };
            let batch = selected
                .scan_files
                .data()
                .any_ref()
                .downcast_ref::<ArrowEngineData>()
                .ok_or_else(|| {
                    from_kernel(
                        "cannot read the log",
                        KernelError::engine_data_type("ArrowEngineData"),
                    )
                })?
                .record_batch();
            if batch.num_rows() == 0 {
                continue;
            }
            // Validate the selected descriptors before Kernel's visitor parses them so that
            // malformed and undeclared descriptors get a terminal error kind.
            let vectors = if has_dvs {
                Some(deletion_vectors(batch)?)
            } else {
                refuse_unannounced_deletion_vectors(batch)?;
                None
            };
            let rows = selected
                .visit_scan_files(vec![], |files: &mut Vec<ScanFile>, f| files.push(f))
                .map_err(|e| from_kernel("cannot read the log", e))?;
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

            let mut paths = Vec::with_capacity(rows.len());
            for f in &rows {
                paths.push(file_path(&table_root, &f.path)?);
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
                let mut values = Vec::with_capacity(rows.len());
                for (i, file) in rows.iter().enumerate() {
                    let count = if let Some(stats) = &file.stats {
                        Some(i64::try_from(stats.num_records).map_err(|_| {
                            FfiError::new(FfiErrorKind::INVALID_ARGUMENT, "numRecords exceeds i64")
                        })?)
                    } else {
                        parsed
                            .as_ref()
                            .filter(|p| {
                                p.is_valid(i) && stats.as_ref().is_some_and(|s| s.is_valid(i))
                            })
                            .map(|p| p.value(i))
                    };
                    values.push(count);
                }
                Int64Array::from(values)
            };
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
                columns.push(partition_values(
                    parsed,
                    schema
                        .field_with_name("partition")
                        .map_err(arrow_err)?
                        .data_type(),
                    &rows,
                    kernel_schema.as_ref(),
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
                    columns.push(project_struct(c, dt, stats.nulls())?);
                }
            }
            columns.extend(vectors);
            t_assemble += ms(t_batch);
            batches.push(RecordBatch::try_new(schema.clone(), columns).map_err(arrow_err)?);
        }
        log(format!(
            "delta: Kernel log replay {t_replay:.1} ms, \
             file selection and assembly {t_assemble:.1} ms"
        ));
        log(format!("delta: files() total {:.1} ms", ms(t_all)));
        Ok((schema, batches))
    }
}

/// The fields of the `deletion_vector` column (see the contract).
fn dv_fields() -> Fields {
    vec![
        Field::new("storage_type", DataType::Utf8, true),
        Field::new("path_or_inline_dv", DataType::Utf8, true),
        Field::new("offset", DataType::Int32, true),
        Field::new("size_in_bytes", DataType::Int32, true),
        Field::new("cardinality", DataType::Int64, true),
    ]
    .into()
}

/// Preserve the log descriptor for the host, filling only the stored-vector offset default.
fn deletion_vectors(batch: &RecordBatch) -> PluginResult<ArrayRef> {
    let dv = deletion_vector_struct(batch)?;
    let child = |name: &str| dv.column_by_name(name).cloned();
    let kinds = child("storageType");
    let (Some(kinds), Some(paths), Some(offsets), Some(sizes), Some(cardinalities)) = (
        kinds,
        child("pathOrInlineDv"),
        child("offset"),
        child("sizeInBytes"),
        child("cardinality"),
    ) else {
        return Err(from_kernel(
            "scan metadata",
            KernelError::MissingColumn("deletionVector".into()),
        ));
    };
    let (Some(kind_strings), Some(path_strings)) = (
        kinds.as_any().downcast_ref::<StringArray>(),
        paths.as_any().downcast_ref::<StringArray>(),
    ) else {
        return Err(from_kernel(
            "scan metadata",
            KernelError::generic("deletionVector is not made of strings"),
        ));
    };
    let (Some(log_offsets), Some(size_values), Some(cardinality_values)) = (
        offsets.as_any().downcast_ref::<Int32Array>(),
        sizes.as_any().downcast_ref::<Int32Array>(),
        cardinalities.as_any().downcast_ref::<Int64Array>(),
    ) else {
        return Err(from_kernel(
            "scan metadata",
            KernelError::generic("deletionVector offset, sizeInBytes or cardinality type"),
        ));
    };
    let invalid = |message| FfiError::new(FfiErrorKind::INVALID_ARGUMENT, message);
    let mut needs_default_offset = false;
    for i in 0..dv.len() {
        if dv.is_null(i) {
            continue;
        }
        let (Some(kind), Some(path), Some(size), Some(cardinality)) = (
            kind_strings.is_valid(i).then(|| kind_strings.value(i)),
            path_strings.is_valid(i).then(|| path_strings.value(i)),
            size_values.is_valid(i).then(|| size_values.value(i)),
            cardinality_values
                .is_valid(i)
                .then(|| cardinality_values.value(i)),
        ) else {
            return Err(invalid("delta: missing deletion vector descriptor field"));
        };
        let offset = log_offsets.is_valid(i).then(|| log_offsets.value(i));
        if size < 0 || cardinality < 0 || offset.is_some_and(|n| n < 0) {
            return Err(invalid(
                "delta: negative deletion vector size, cardinality or offset",
            ));
        }
        match kind {
            "i" if offset.is_some() => {
                return Err(invalid(
                    "delta: an inline deletion vector cannot have an offset",
                ));
            },
            "i" => {},
            "p" if !Url::parse(path).is_ok_and(|url| !url.cannot_be_a_base()) => {
                return Err(invalid(
                    "delta: a deletion vector of type p needs an absolute URI",
                ));
            },
            "p" | "u" => needs_default_offset |= offset.is_none(),
            _ => return Err(invalid("delta: unknown deletion vector storage type")),
        }
    }
    // Apply the default only to the output. Kernel replays the original descriptors.
    let offsets = if needs_default_offset {
        let with_defaults: Int32Array = kind_strings
            .iter()
            .zip(log_offsets)
            .zip((0..dv.len()).map(|i| dv.is_valid(i)))
            .map(|((kind, offset), valid)| {
                offset.or_else(|| (valid && matches!(kind, Some("p" | "u"))).then_some(1))
            })
            .collect();
        Arc::new(with_defaults)
    } else {
        offsets
    };
    Ok(Arc::new(
        StructArray::try_new(
            dv_fields(),
            vec![kinds, paths, offsets, sizes, cardinalities],
            dv.nulls().cloned(),
        )
        .map_err(arrow_err)?,
    ))
}

fn deletion_vector_struct(batch: &RecordBatch) -> PluginResult<&StructArray> {
    batch
        .column_by_name("deletionVector")
        .and_then(|c| c.as_any().downcast_ref())
        .ok_or_else(|| missing_child("deletionVector"))
}

fn refuse_unannounced_deletion_vectors(batch: &RecordBatch) -> PluginResult<()> {
    let dv = deletion_vector_struct(batch)?;
    if dv.null_count() < dv.len() {
        return Err(FfiError::new(
            FfiErrorKind::INVALID_ARGUMENT,
            "delta: a file has a deletion vector but the table's protocol has no deletionVectors reader feature",
        ));
    }
    Ok(())
}

fn ms(t: std::time::Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// Paths given to the Parquet scanner use the exact object key or the local filesystem path.
/// Decode the log path once, without reparsing it as a URL.
fn file_path(table_root: &Url, log_path: &str) -> PluginResult<String> {
    use object_store::path::Path;

    let invalid = || {
        FfiError::new(
            FfiErrorKind::INVALID_ARGUMENT,
            "delta: invalid relative add path",
        )
    };
    let starts_with_slash = log_path.starts_with('/')
        || log_path
            .get(..3)
            .is_some_and(|s| s.eq_ignore_ascii_case("%2f"));
    let ends_with_slash = log_path.ends_with('/')
        || log_path
            .get(log_path.len().saturating_sub(3)..)
            .is_some_and(|s| s.eq_ignore_ascii_case("%2f"));
    if starts_with_slash || ends_with_slash || Url::parse(log_path).is_ok() {
        return Err(invalid());
    }
    let path = Path::from_url_path(log_path).map_err(|_| invalid())?;
    let key = path.as_ref();
    if key.is_empty() {
        return Err(invalid());
    }
    if table_root.scheme() == "file" {
        if cfg!(windows) && (key.contains('\\') || key.contains(':')) {
            return Err(invalid());
        }
        let root = table_root.to_file_path().map_err(|()| invalid())?;
        let path = root.join(key);
        return path.into_os_string().into_string().map_err(|_| invalid());
    }
    let root_key = Path::from_url_path(table_root.path()).map_err(|_| invalid())?;
    let origin = &table_root[..Position::BeforePath];
    if root_key.as_ref().is_empty() {
        Ok(format!("{origin}/{key}"))
    } else {
        Ok(format!("{origin}/{root_key}/{key}"))
    }
}

#[cfg(test)]
mod tests;
