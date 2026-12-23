//! Host of the contract `polars.io_plugin.iceberg.v2`: the `iceberg.v1` output with equality
//! deletes (see `polars_io_ext_ffi::iceberg_v2` for the layout).
//!
//! The output is checked against the contract before the scan is built.
use std::sync::Arc;

use polars_arrow::array::{Array, PrimitiveArray, StaticArray, StructArray, Utf8ViewArray};
use polars_arrow::datatypes::{
    ArrowDataType, ArrowSchema as PolarsArrowSchema, Field as ArrowField, TimeUnit,
};
use polars_buffer::Buffer;
use polars_core::prelude::{Column, DataType, Field, PlHashSet, Schema};
use polars_core::schema::iceberg::IcebergSchema;
use polars_error::{PolarsResult, polars_bail, polars_ensure, polars_err};
use polars_io::cloud::CloudOptions;
use polars_io_ext_ffi::common::ArrowArrayStream;
use polars_io_ext_ffi::iceberg_v2::{
    ICEBERG_TYPE_KEY, Output, OutputHeader, Plugin, Request, path_to_open,
};
use polars_plan::dsl::deletion::{
    IcebergDeletionFiles, IcebergEqualityDeleteFile, IcebergEqualityGroup, IcebergEqualityRefs,
    IcebergFileDeletes, IcebergPositionDeletes,
};
use polars_plan::dsl::{DslPlan, FileLineage, RowLineage};
use polars_utils::aliases::{PlHashMap, PlIndexMap};
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;

use crate::convert::{
    Files, ResolvedScan, build_scan, import_arrow_schema, import_struct_series,
    import_struct_stream, parse_field_id, position_deletes, resolved_scan,
};
use crate::host::{MetadataFile, call_plugin};
use crate::metadata_cache::ScopedMetadataCache;
use crate::{HostError, HostResult, LineageColumns, PLUGIN_NAME, ScanOptions};

/// Reserved Iceberg field IDs of the row lineage metadata columns.
const ROW_ID_FIELD_ID: &str = "2147483540";
const LAST_UPDATED_SEQUENCE_NUMBER_FIELD_ID: &str = "2147483539";

/// Plan the scan with the plugin.
pub(crate) fn scan(
    plugin: &Plugin,
    request: &Request,
    options: ScanOptions,
) -> HostResult<DslPlan> {
    let ScanOptions {
        cloud_options,
        metadata_cache,
        cast_columns_policy,
        name_mapping,
        row_lineage,
    } = options;
    let output = call_plugin(
        PLUGIN_NAME,
        request.v1.verbose,
        cloud_options.clone(),
        metadata_cache,
        name_mapping.metadata_file(),
        // SAFETY: The host functions and the request are valid for the call.
        |host| request.with_ffi(|request| unsafe { (plugin.plan)(host, request) }),
    )?;
    let name_mapping = name_mapping.resolve()?;
    let scan = import_output(output, name_mapping.as_ref(), row_lineage)?;
    Ok(build_scan(
        scan,
        cloud_options,
        cast_columns_policy,
        name_mapping,
    )?)
}

/// The schema of the table. Reads no manifest, unless its partition spec is unknown.
pub(crate) fn schema(
    plugin: &Plugin,
    mut request: Request,
    cloud_options: Option<CloudOptions>,
    metadata_cache: Option<ScopedMetadataCache>,
    metadata_file: Arc<MetadataFile>,
) -> HostResult<Schema> {
    // No file matches it.
    request.v1.row_filter = Some("false".to_owned());
    let output = call_plugin(
        PLUGIN_NAME,
        request.v1.verbose,
        cloud_options,
        metadata_cache,
        Some(metadata_file),
        // SAFETY: The host functions and the request are valid for the call.
        |host| request.with_ffi(|request| unsafe { (plugin.plan)(host, request) }),
    )?;
    Ok(import_output(output, None, None)?.schema)
}

/// Testing only: the `files` rows of the plugin's output, with the column types checked as for a
/// scan.
pub fn files_for_testing(
    plugin: &Plugin,
    request: &Request,
    cloud_options: Option<CloudOptions>,
) -> HostResult<polars_core::frame::DataFrame> {
    let output = call_plugin(
        PLUGIN_NAME,
        request.v1.verbose,
        cloud_options,
        None,
        None,
        // SAFETY: The host functions and the request are valid for the call.
        |host| request.with_ffi(|request| unsafe { (plugin.plan)(host, request) }),
    )?;
    let series = struct_rows(import_struct_series(output.files)?, "files")?;
    let frame = match series {
        Some(s) => polars_core::frame::DataFrame::new(s.len(), fields(&s)?)?,
        None => polars_core::frame::DataFrame::empty(),
    };
    check_file_types(&Files::from_frame(Some(frame.clone())))?;
    Ok(frame)
}

fn import_output(
    output: Output,
    name_mapping: Option<&PlHashMap<u32, Vec<PlSmallStr>>>,
    row_lineage: Option<LineageColumns>,
) -> HostResult<ResolvedScan> {
    let Output {
        header,
        schema,
        files,
        table_values,
        equality_keys,
        equality_groups,
    } = output;
    let header = OutputHeader::from_ffi(&header);
    let schema = import_arrow_schema(schema)?;
    check_types(&schema, "schema")?;
    let keys = import_arrow_schema(equality_keys)?;
    check_types(&keys, "equality_keys")?;
    Ok(import_rows(
        header,
        schema,
        files,
        table_values,
        keys,
        equality_groups,
        name_mapping,
        row_lineage,
    )?)
}

/// The scan of an output whose header and schemas are imported.
#[allow(clippy::too_many_arguments)]
fn import_rows(
    header: OutputHeader,
    schema: PolarsArrowSchema,
    files: ArrowArrayStream,
    table_values: ArrowArrayStream,
    keys: PolarsArrowSchema,
    equality_groups: ArrowArrayStream,
    name_mapping: Option<&PlHashMap<u32, Vec<PlSmallStr>>>,
    row_lineage: Option<LineageColumns>,
) -> PolarsResult<ResolvedScan> {
    let files = Files::from_frame(
        struct_rows(import_struct_series(files)?, "files")?
            .map(|s| polars_core::frame::DataFrame::new(s.len(), fields(&s)?))
            .transpose()?,
    );
    let n = files.height;
    check_file_types(&files)?;
    check_constants_present(&files, &header)?;
    let table_values = import_struct_stream(table_values)?;
    let table_rows = table_values.as_ref().map_or(0, |v| v.height());
    polars_ensure!(
        table_rows <= 1,
        ComputeError: "iceberg plugin table_values: {table_rows} rows, expected at most 1"
    );

    let keys = import_keys(keys)?;
    let mut group_key_ids = PlHashSet::default();
    let groups = match struct_rows(import_struct_series(equality_groups)?, "equality_groups")? {
        Some(groups) => import_groups(&groups, &keys, name_mapping, &mut group_key_ids)?,
        None => vec![],
    };
    if let Some(id) = keys.keys().filter(|id| !group_key_ids.contains(*id)).min() {
        polars_bail!(
            ComputeError: "iceberg plugin equality_keys: key {id} is in no equality group"
        );
    }

    let mut by_source: PlIndexMap<usize, IcebergFileDeletes> = position_deletes(&files, true)?
        .into_iter()
        .map(|(i, position)| {
            (
                i,
                IcebergFileDeletes {
                    position: Some(position),
                    equality: None,
                },
            )
        })
        .collect();

    if n > 0 {
        let sequence_numbers = files.required("data_sequence_number")?.i64()?;
        let refs = files.required("equality_groups")?;
        let mut referenced = vec![false; groups.len()];
        for (i, file_groups) in u32_lists(refs, "files.equality_groups")?
            .into_iter()
            .enumerate()
        {
            if file_groups.is_empty() {
                continue;
            }
            // `deletes.validate` checks the references.
            for group in &file_groups {
                if let Some(r) = referenced.get_mut(*group as usize) {
                    *r = true;
                }
            }
            let Some(data_sequence_number) = sequence_numbers.get(i) else {
                polars_bail!(
                    ComputeError: "iceberg plugin files: file {i} has equality groups and no \
                    data sequence number"
                );
            };
            by_source
                .entry(i)
                .or_insert(IcebergFileDeletes {
                    position: None,
                    equality: None,
                })
                .equality = Some(IcebergEqualityRefs {
                data_sequence_number,
                groups: Buffer::from(file_groups),
            });
        }
        if let Some(group) = referenced.iter().position(|r| !r) {
            polars_bail!(
                ComputeError: "iceberg plugin equality_groups: group {group} is not referenced"
            );
        }
        by_source.sort_keys();
    } else {
        polars_ensure!(
            groups.is_empty(),
            ComputeError: "iceberg plugin equality_groups: groups without files"
        );
    }

    let has_shared_position_deletes = by_source.values().any(|d| {
        matches!(
            &d.position,
            Some(IcebergPositionDeletes::PositionDeletes { delete_files, .. })
                if delete_files.iter().any(|f| f.shared)
        )
    });
    polars_ensure!(
        !(has_shared_position_deletes && header.row_count.is_some()),
        ComputeError: "iceberg plugin: row count with shared position delete files"
    );
    let has_equality_deletes = by_source.values().any(|d| d.equality.is_some());
    polars_ensure!(
        !(has_equality_deletes && header.row_count.is_some()),
        ComputeError: "iceberg plugin: row count with equality deletes"
    );

    let deletes = IcebergDeletionFiles {
        by_source,
        equality_groups: Buffer::from(groups),
    };
    deletes.validate(Some(n))?;
    let mut scan = resolved_scan(header, schema, &files, table_values, deletes)?;
    // Lineage can be enabled for a query that reads neither column.
    if let Some(columns) = row_lineage.filter(|c| c.row_id || c.last_updated_sequence_number) {
        let sources = if n == 0 {
            Buffer::default()
        } else {
            let first_row_ids = files.required("first_row_id")?.i64()?;
            let sequence_numbers = files.required("data_sequence_number")?.i64()?;
            (0..n)
                .map(|i| FileLineage::new(first_row_ids.get(i), sequence_numbers.get(i)))
                .collect()
        };
        let row_id = columns.row_id.then(|| PlSmallStr::from_static("_row_id"));
        let last_updated_sequence_number = columns
            .last_updated_sequence_number
            .then(|| PlSmallStr::from_static("_last_updated_sequence_number"));
        for (name, field_id) in [
            (&row_id, ROW_ID_FIELD_ID),
            (
                &last_updated_sequence_number,
                LAST_UPDATED_SEQUENCE_NUMBER_FIELD_ID,
            ),
        ] {
            if let Some(name) = name {
                let field = ArrowField::new(name.clone(), ArrowDataType::Int64, true)
                    .with_metadata([("PARQUET:field_id".into(), field_id.into())].into());
                scan.arrow_schema.with_column(name.clone(), field);
                scan.schema.with_column(name.clone(), DataType::Int64);
            }
        }
        scan.row_lineage = Some(RowLineage {
            row_id,
            last_updated_sequence_number,
            sources,
        });
    }
    Ok(scan)
}

/// The types of the `files` columns, checked before any value is read.
fn check_file_types(files: &Files) -> PolarsResult<()> {
    let delete = DataType::new_struct([
        Field::new("kind".into(), DataType::String),
        Field::new("path".into(), DataType::String),
        Field::new("content_offset".into(), DataType::Int64),
        Field::new("size".into(), DataType::UInt64),
        Field::new("record_count".into(), DataType::UInt64),
        Field::new("content_size_in_bytes".into(), DataType::UInt64),
    ]);
    let expected = [
        ("path", DataType::String),
        ("size", DataType::UInt64),
        ("record_count", DataType::UInt64),
        ("data_sequence_number", DataType::Int64),
        ("first_row_id", DataType::Int64),
        ("deletes", DataType::List(Box::new(delete))),
        (
            "equality_groups",
            DataType::List(Box::new(DataType::UInt32)),
        ),
    ];
    for (name, dtype) in expected {
        check_type(files.required(name)?, &dtype, "files")?;
    }
    if let Some(present) = files.column("constants_present") {
        polars_ensure!(
            matches!(present.dtype(), DataType::Struct(fields)
                if fields.iter_values().all(|dtype| dtype == &DataType::Boolean)),
            ComputeError: "iceberg plugin files: 'constants_present' has type {}",
            present.dtype()
        );
    }
    Ok(())
}

/// The Arrow types of `schema` or `equality_keys`, nested fields included, before any conversion:
/// a field with `ICEBERG:type` is refused as not implemented, a type `iceberg.v2` does not use as
/// malformed.
fn check_types(schema: &PolarsArrowSchema, what: &str) -> HostResult<()> {
    fn check(field: &ArrowField, parent: &str, what: &str) -> HostResult<()> {
        use ArrowDataType as D;
        let path = if parent.is_empty() {
            field.name.to_string()
        } else {
            format!("{parent}.{}", field.name)
        };
        if let Some(ty) = field
            .metadata
            .as_ref()
            .and_then(|m| m.get(ICEBERG_TYPE_KEY))
        {
            return Err(HostError::NotImplemented(format!(
                "iceberg: unsupported: type {ty:?} of field {path:?}"
            )));
        }
        match &field.dtype {
            D::Null
            | D::Boolean
            | D::Int32
            | D::Int64
            | D::Float32
            | D::Float64
            | D::Decimal(_, _)
            | D::Date32
            | D::Time64(TimeUnit::Microsecond)
            | D::LargeUtf8
            | D::LargeBinary
            | D::FixedSizeBinary(_) => Ok(()),
            D::Timestamp(TimeUnit::Microsecond | TimeUnit::Nanosecond, tz)
                if tz.as_deref().is_none_or(|tz| tz == "UTC") =>
            {
                Ok(())
            },
            D::Extension(ext)
                if ext.name == "arrow.uuid" && ext.inner == D::FixedSizeBinary(16) =>
            {
                Ok(())
            },
            D::Struct(fields) => fields.iter().try_for_each(|f| check(f, &path, what)),
            D::LargeList(element) => check(element, &path, what),
            D::Map(entries, _) if matches!(&entries.dtype, D::Struct(kv) if kv.len() == 2) => {
                check(entries, &path, what)
            },
            dtype => Err(polars_err!(
                ComputeError: "iceberg plugin {what}: field {path:?} has type {dtype:?}, which \
                iceberg.v2 does not use"
            )
            .into()),
        }
    }
    schema.iter_values().try_for_each(|f| check(f, "", what))
}

fn check_type(column: &Column, dtype: &DataType, what: &str) -> PolarsResult<()> {
    polars_ensure!(
        column.dtype() == dtype,
        ComputeError: "iceberg plugin {what}: '{}' has type {}, expected {dtype}",
        column.name(),
        column.dtype()
    );
    Ok(())
}

/// The rows of a struct stream; null rows are refused.
fn struct_rows(
    series: Option<polars_core::prelude::Series>,
    what: &str,
) -> PolarsResult<Option<polars_core::prelude::Series>> {
    if let Some(series) = &series {
        polars_ensure!(
            series.null_count() == 0,
            ComputeError: "iceberg plugin {what}: null row"
        );
    }
    Ok(series)
}

fn fields(series: &polars_core::prelude::Series) -> PolarsResult<Vec<Column>> {
    Ok(series
        .struct_()?
        .fields_as_series()
        .into_iter()
        .map(Column::from)
        .collect())
}

/// A field of `constants_present` is in `constants` or in `constant_errors`.
fn check_constants_present(files: &Files, header: &OutputHeader) -> PolarsResult<()> {
    let Some(present) = files.column("constants_present") else {
        return Ok(());
    };
    let constants: PlHashSet<u32> = match files.column("constants") {
        Some(c) => c
            .struct_()?
            .fields_as_series()
            .iter()
            .map(|f| parse_field_id(f.name()))
            .collect::<PolarsResult<_>>()?,
        None => PlHashSet::default(),
    };
    for field in present.struct_()?.fields_as_series() {
        let id = parse_field_id(field.name())?;
        polars_ensure!(
            constants.contains(&id) || header.constant_errors.iter().any(|(e, _)| *e == id),
            ComputeError: "iceberg plugin files: constants_present field {id} without constants"
        );
    }
    Ok(())
}

/// The key fields by field ID, named as the PyIceberg planner names them.
fn import_keys(schema: PolarsArrowSchema) -> PolarsResult<PlHashMap<u32, ArrowField>> {
    schema
        .into_iter()
        .map(|(name, field)| {
            let id = parse_field_id(&name)?;
            let field_id = field
                .metadata
                .as_ref()
                .and_then(|m| m.get("PARQUET:field_id"))
                .map(|v| parse_field_id(v))
                .transpose()?;
            polars_ensure!(
                field_id == Some(id),
                ComputeError: "iceberg plugin equality_keys: field {name:?} has field ID \
                {field_id:?}"
            );
            let mut field = field;
            field.name = format!("__polars_equality_key_{id}").into();
            Ok((id, field))
        })
        .collect()
}

/// The groups, adding their key field IDs to `key_ids`.
fn import_groups(
    groups: &polars_core::prelude::Series,
    keys: &PlHashMap<u32, ArrowField>,
    name_mapping: Option<&PlHashMap<u32, Vec<PlSmallStr>>>,
    key_ids: &mut PlHashSet<u32>,
) -> PolarsResult<Vec<IcebergEqualityGroup>> {
    let columns = fields(groups)?;
    let column = |name: &str| {
        columns.iter().find(|c| c.name() == name).ok_or_else(
            || polars_err!(ComputeError: "iceberg plugin equality_groups: missing column '{name}'"),
        )
    };
    let ids = column("equality_ids")?;
    check_type(
        ids,
        &DataType::List(Box::new(DataType::UInt32)),
        "equality_groups",
    )?;
    let ids = u32_lists(ids, "equality_groups.equality_ids")?;
    let files = column("files")?;
    let file = DataType::new_struct([
        Field::new("path".into(), DataType::String),
        Field::new("data_sequence_number".into(), DataType::Int64),
        Field::new("size".into(), DataType::UInt64),
        Field::new("record_count".into(), DataType::UInt64),
    ]);
    check_type(files, &DataType::List(Box::new(file)), "equality_groups")?;
    let files = group_files(files)?;

    ids.into_iter()
        .zip(files)
        .enumerate()
        .map(|(i, (ids, files))| {
            polars_ensure!(
                !ids.is_empty() && ids.is_sorted_by(|a, b| a < b),
                ComputeError: "iceberg plugin equality_groups: group {i} has equality IDs {ids:?}, \
                expected ascending distinct IDs"
            );
            // A file is identified by its path as written (rule 12).
            let mut paths = PlHashSet::default();
            for (path, _) in &files {
                polars_ensure!(
                    paths.insert(path.as_str()),
                    ComputeError: "iceberg plugin equality_groups: group {i} lists {path} twice"
                );
            }
            let files: Vec<_> = files
                .iter()
                .map(|(path, data_sequence_number)| IcebergEqualityDeleteFile {
                    path: PlRefPath::new(&*path_to_open(path)),
                    data_sequence_number: *data_sequence_number,
                })
                .collect();
            key_ids.extend(ids.iter().copied());
            let key_fields = ids
                .iter()
                .map(|id| {
                    keys.get(id).ok_or_else(|| {
                        polars_err!(
                            ComputeError: "iceberg plugin equality_groups: group {i} key {id} is \
                            not in equality_keys"
                        )
                    })
                })
                .collect::<PolarsResult<Vec<_>>>()?;
            let mut key_schema = IcebergSchema::try_from_arrow_fields_iter(key_fields)?;
            if let Some(names) = name_mapping {
                key_schema.apply_name_mapping(names);
            }
            key_schema.sort_keys();
            Ok(IcebergEqualityGroup {
                key_schema: Arc::new(key_schema),
                files: Buffer::from(files),
            })
        })
        .collect()
}

/// The lists of a `list<u32>` column; null lists and elements are refused.
fn u32_lists(column: &Column, what: &str) -> PolarsResult<Vec<Vec<u32>>> {
    let mut out = Vec::with_capacity(column.len());
    for array in column.list()?.downcast_iter() {
        let values = array
            .values()
            .as_any()
            .downcast_ref::<PrimitiveArray<u32>>()
            .ok_or_else(|| polars_err!(ComputeError: "iceberg plugin {what}: not a list of u32"))?;
        for i in 0..array.len() {
            polars_ensure!(
                array.is_valid(i),
                ComputeError: "iceberg plugin {what}: null list"
            );
            let (start, end) = array.offsets().start_end(i);
            polars_ensure!(
                (start..end).all(|j| values.is_valid(j)),
                ComputeError: "iceberg plugin {what}: null element"
            );
            out.push(values.values()[start..end].to_vec());
        }
    }
    Ok(out)
}

/// The `(path, data sequence number)` of the files of each group; null lists, files, paths,
/// sequence numbers and sizes are refused.
fn group_files(column: &Column) -> PolarsResult<Vec<Vec<(String, i64)>>> {
    let what = "equality_groups.files";
    let mut out = Vec::with_capacity(column.len());
    for array in column.list()?.downcast_iter() {
        let values = array
            .values()
            .as_any()
            .downcast_ref::<StructArray>()
            .ok_or_else(|| polars_err!(ComputeError: "iceberg plugin {what}: not a struct list"))?;
        let child = |name: &str| {
            values
                .fields()
                .iter()
                .position(|f| f.name == name)
                .map(|i| values.values()[i].as_ref())
                .ok_or_else(|| polars_err!(ComputeError: "iceberg plugin {what}: no '{name}'"))
        };
        // The types are checked before.
        let paths = child("path")?
            .as_any()
            .downcast_ref::<Utf8ViewArray>()
            .unwrap();
        let sequence_numbers = child("data_sequence_number")?
            .as_any()
            .downcast_ref::<PrimitiveArray<i64>>()
            .unwrap();
        let sizes = child("size")?;
        for i in 0..array.len() {
            polars_ensure!(
                array.is_valid(i),
                ComputeError: "iceberg plugin {what}: null list"
            );
            let (start, end) = array.offsets().start_end(i);
            let files = (start..end)
                .map(|j| {
                    polars_ensure!(
                        values.is_valid(j),
                        ComputeError: "iceberg plugin {what}: null file"
                    );
                    match (paths.get(j), sequence_numbers.get(j), sizes.is_valid(j)) {
                        (Some(path), Some(data_sequence_number), true) => {
                            Ok((path.to_owned(), data_sequence_number))
                        },
                        _ => polars_bail!(
                            ComputeError: "iceberg plugin {what}: null path, sequence number \
                            or size"
                        ),
                    }
                })
                .collect::<PolarsResult<Vec<_>>>()?;
            out.push(files);
        }
    }
    Ok(out)
}
