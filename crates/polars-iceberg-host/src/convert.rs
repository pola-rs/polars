//! Plugin output → `DslPlan::Scan`, for `iceberg.v1` and `iceberg.v2` (see
//! `polars_io_ext_ffi::iceberg_v1` and `iceberg_v2` for the layouts).
use std::borrow::Cow;
use std::sync::Arc;

use polars_arrow::datatypes::{ArrowDataType, ArrowSchema as PolarsArrowSchema};
use polars_arrow::ffi;
use polars_buffer::Buffer;
use polars_core::prelude::{
    Column, DataFrame, DataType, Field, IDX_DTYPE, IntoColumn, Schema, Series,
};
use polars_core::scalar::Scalar;
use polars_core::schema::iceberg::IcebergSchema;
use polars_error::{PolarsResult, polars_bail, polars_ensure, polars_err};
use polars_io::HiveOptions;
use polars_io::parquet::read::ParquetOptions;
use polars_io_ext_ffi::common::{ArrowArrayStream, ArrowSchema};
use polars_io_ext_ffi::iceberg_v1::{Output, OutputHeader};
use polars_io_ext_ffi::iceberg_v2::path_to_open;
use polars_plan::dsl::default_values::{DefaultFieldValues, IcebergDefaultFieldValues};
use polars_plan::dsl::deletion::{
    DeletionFilesList, IcebergDeletionFiles, IcebergFileDeletes, IcebergPositionDeleteFile,
    IcebergPositionDeletes,
};
use polars_plan::dsl::{
    CastColumnsPolicy, ColumnMapping, DslBuilder, DslPlan, ExtraColumnsPolicy,
    MissingColumnsPolicy, RowLineage, ScanSources, SourceMetadata, StatisticsBounds,
    TableStatistics, UnifiedScanArgs,
};
use polars_utils::aliases::{PlHashMap, PlIndexMap, PlIndexMapHashable};
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;

use crate::StorageOptions;

pub(crate) struct ResolvedScan {
    pub row_lineage: Option<RowLineage>,
    pub schema: Schema,
    pub arrow_schema: PolarsArrowSchema,
    pub paths: Vec<PlRefPath>,
    pub sizes: Vec<u64>,
    pub row_count: Option<(u64, u64)>,
    pub default_values: Option<DefaultFieldValues>,
    pub deletion_files: Option<DeletionFilesList>,
    pub table_statistics: Option<TableStatistics>,
}

/// Import an Arrow struct schema.
pub(crate) fn import_arrow_schema(schema: ArrowSchema) -> PolarsResult<PolarsArrowSchema> {
    polars_ensure!(
        !schema.is_released(),
        ComputeError: "iceberg plugin returned a released schema"
    );

    let schema: ffi::ArrowSchema = unsafe { schema.transmute_into() };
    let field = unsafe { ffi::import_field_from_c(&schema)? };

    let ArrowDataType::Struct(fields) = field.dtype else {
        polars_bail!(
            ComputeError:
            "iceberg plugin returned a non-struct schema: {:?}", field.dtype
        )
    };

    PolarsArrowSchema::from_iter_check_duplicates(fields)
}

pub(crate) fn import_output(output: Output) -> PolarsResult<ResolvedScan> {
    let Output {
        header,
        schema,
        files,
        table_values,
    } = output;

    let files = Files::import(files)?;
    let by_source = position_deletes(&files, false)?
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
    resolved_scan(
        OutputHeader::from_ffi(&header),
        import_arrow_schema(schema)?,
        &files,
        import_struct_stream(table_values)?,
        IcebergDeletionFiles {
            by_source,
            equality_groups: Buffer::new(),
        },
    )
}

/// The columns of the `files` stream.
pub(crate) struct Files {
    pub height: usize,
    pub columns: Vec<Column>,
}

impl Files {
    pub fn import(stream: ArrowArrayStream) -> PolarsResult<Self> {
        Ok(Self::from_frame(import_struct_stream(stream)?))
    }

    pub fn from_frame(files: Option<DataFrame>) -> Self {
        Self {
            height: files.as_ref().map_or(0, |f| f.height()),
            columns: files.map_or_else(Vec::new, |f| f.into_columns()),
        }
    }

    pub fn column(&self, name: &str) -> Option<&Column> {
        self.columns.iter().find(|c| c.name() == name)
    }

    pub fn required(&self, name: &str) -> PolarsResult<&Column> {
        self.column(name).ok_or_else(
            || polars_err!(ComputeError: "iceberg plugin files: missing column '{name}'"),
        )
    }
}

/// The scan of an output, with its deletion files.
pub(crate) fn resolved_scan(
    header: OutputHeader,
    arrow_schema: PolarsArrowSchema,
    files: &Files,
    table_values: Option<DataFrame>,
    deletes: IcebergDeletionFiles,
) -> PolarsResult<ResolvedScan> {
    let OutputHeader {
        row_count,
        constant_errors,
        statistics: has_statistics,
    } = header;

    let schema = arrow_schema
        .iter_values()
        .map(Field::try_from)
        .collect::<PolarsResult<Schema>>()?;

    let n = files.height;
    let (paths, sizes, record_counts) = if n == 0 {
        (vec![], vec![], None)
    } else {
        let path_col = files.required("path")?.as_materialized_series();
        let size_col = files.required("size")?.cast(&DataType::UInt64)?;
        polars_ensure!(
            path_col.null_count() == 0 && size_col.null_count() == 0,
            ComputeError: "iceberg plugin files: 'path' and 'size' must not contain nulls"
        );
        // A Windows drive path `file://C:/...` is opened as `file:///C:/...` (`iceberg.v2` rule
        // 12). `iceberg.v1` sends paths in that form already.
        let paths = path_col
            .str()?
            .iter()
            .flatten()
            .map(|path| PlRefPath::new(&*path_to_open(path)))
            .collect();
        let sizes = size_col.u64()?.into_no_null_iter().collect();
        let record_counts = files
            .column("record_count")
            .map(|c| c.cast(&DataType::UInt64))
            .transpose()?;
        (paths, sizes, record_counts)
    };

    // Per-source constants and table-level default values.
    let mut identity_values = PlIndexMap::default();
    if let Some(constants) = files.column("constants") {
        for field in constants.struct_()?.fields_as_series() {
            let id = parse_field_id(field.name())?;
            identity_values.insert(id, Ok(field.into_column()));
        }
    }
    for (id, msg) in constant_errors {
        identity_values.insert(id, Err(msg));
    }
    // Optional: absent from plugins that predate it.
    let mut identity_present = PlIndexMap::default();
    if let Some(present) = files.column("constants_present") {
        for field in present.struct_()?.fields_as_series() {
            let id = parse_field_id(field.name())?;
            identity_present.insert(id, field.cast(&DataType::Boolean)?.into_column());
        }
    }

    let mut initial_defaults = PlIndexMap::default();
    if let Some(table_values) = &table_values
        && let Some(defaults) = table_values
            .columns()
            .iter()
            .find(|c| c.name() == "initial_defaults")
    {
        for field in defaults.struct_()?.fields_as_series() {
            let id = parse_field_id(field.name())?;
            let value = Scalar::new(field.dtype().clone(), field.get(0)?.into_static());
            initial_defaults.insert(id, value);
        }
    }

    let default_values = IcebergDefaultFieldValues {
        identity_transformed_partition_fields: PlIndexMapHashable(identity_values),
        identity_partition_present: PlIndexMapHashable(identity_present),
        initial_defaults: PlIndexMapHashable(initial_defaults),
    };
    let default_values =
        (!default_values.is_empty()).then(|| DefaultFieldValues::Iceberg(Arc::new(default_values)));

    let deletion_files =
        DeletionFilesList::filter_empty(Some(DeletionFilesList::Iceberg(Arc::new(deletes))));

    // Statistics: `len`, then `<col>_nc` / `_min` / `_max`.
    let table_statistics = if has_statistics {
        let len = match &record_counts {
            // As the PyIceberg planner's statistics; a record count that does not fit
            // becomes null (unknown), which only disables skipping that file.
            Some(rc) => rc.cast(&DataType::UInt32)?.with_name("len".into()),
            None => Column::full_null("len".into(), n, &DataType::UInt32),
        };
        let mut columns = vec![len];
        if let Some(stats) = files.column("stats") {
            for field in stats.struct_()?.fields_as_series() {
                let field = if field.name().ends_with("_nc") {
                    let dtype = idx_null_count_dtype(field.dtype());
                    field.cast(&dtype)?
                } else {
                    field
                };
                columns.push(field.into_column());
            }
        }
        Some(TableStatistics(
            Arc::new(DataFrame::new(n, columns)?),
            StatisticsBounds::Tight,
        ))
    } else {
        None
    };

    Ok(ResolvedScan {
        row_lineage: None,
        schema,
        arrow_schema,
        paths,
        sizes,
        row_count,
        default_values,
        deletion_files,
        table_statistics,
    })
}

/// The position deletes of each file, by file index. With `v2`, the `deletes` column follows
/// `iceberg.v2`: no null list, delete or size, no deletion vector beside position delete files,
/// and the `position_shared` kind, read with the data file's path as written.
pub(crate) fn position_deletes(
    files: &Files,
    v2: bool,
) -> PolarsResult<PlIndexMap<usize, IcebergPositionDeletes>> {
    let mut out = PlIndexMap::default();
    let Some(deletes_col) = files.column("deletes") else {
        return Ok(out);
    };
    // `iceberg.v2` matches deletes to the data file's path as written (rule 12). `iceberg.v1`
    // sends no `position_shared` file and no vector data file path.
    let data_file_paths = if v2 {
        Some(files.required("path")?.str()?.clone())
    } else {
        None
    };
    let data_file_path = |i: usize| {
        data_file_paths
            .as_ref()
            .and_then(|paths| paths.get(i))
            .map(PlSmallStr::from)
    };
    let lists = deletes_col.list()?;
    for (i, entries) in lists.series_iter().enumerate() {
        let Some(entries) = entries else {
            polars_ensure!(
                !v2,
                ComputeError: "iceberg plugin deletes: null list of file {i}"
            );
            continue;
        };
        if entries.is_empty() {
            continue;
        }
        polars_ensure!(
            !v2 || entries.null_count() == 0,
            ComputeError: "iceberg plugin deletes: null delete of file {i}"
        );
        let entries = entries.struct_()?.fields_as_series();
        if v2 {
            let sizes = entries.iter().find(|s| s.name() == "size");
            polars_ensure!(
                sizes.is_some_and(|s| s.null_count() == 0),
                ComputeError: "iceberg plugin deletes: null size of file {i}"
            );
        }
        let kinds = entries
            .iter()
            .find(|s| s.name() == "kind")
            .ok_or_else(|| polars_err!(ComputeError: "iceberg plugin deletes: no 'kind'"))?
            .str()?
            .clone();
        let delete_paths = entries
            .iter()
            .find(|s| s.name() == "path")
            .ok_or_else(|| polars_err!(ComputeError: "iceberg plugin deletes: no 'path'"))?
            .str()?
            .clone();
        // Optional: absent from plugins that predate it.
        let content_offsets = entries.iter().find(|s| s.name() == "content_offset");
        if v2 && let Some(offsets) = content_offsets {
            polars_ensure!(
                offsets.i64()?.iter().flatten().all(|o| o >= 0),
                ComputeError: "iceberg plugin deletes: negative content_offset of file {i}"
            );
        }
        let content_offsets = content_offsets
            .map(|s| s.cast(&DataType::UInt64))
            .transpose()?;
        let content_offsets = content_offsets.as_ref().map(|s| s.u64()).transpose()?;

        let mut position = vec![];
        let mut dv = None;
        for (j, (kind, path)) in kinds.iter().zip(delete_paths.iter()).enumerate() {
            let (Some(kind), Some(path)) = (kind, path) else {
                polars_bail!(ComputeError: "iceberg plugin deletes: null kind or path")
            };
            match kind {
                "position" => position.push(IcebergPositionDeleteFile {
                    path: PlRefPath::new(&*path_to_open(path)),
                    shared: false,
                }),
                "deletion_vector" => {
                    polars_ensure!(
                        !v2 || dv.is_none(),
                        ComputeError: "iceberg plugin deletes: file {i} has two deletion vectors"
                    );
                    dv = Some(IcebergPositionDeletes::DeletionVector {
                        path: PlRefPath::new(&*path_to_open(path)),
                        content_offset: content_offsets.and_then(|c| c.get(j)),
                        data_file_path: data_file_path(i),
                    })
                },
                "position_shared" if v2 => position.push(IcebergPositionDeleteFile {
                    path: PlRefPath::new(&*path_to_open(path)),
                    shared: true,
                }),
                other => {
                    polars_bail!(ComputeError: "iceberg plugin deletes: unknown kind {other:?}")
                },
            }
        }
        polars_ensure!(
            !v2 || dv.is_none() || position.is_empty(),
            ComputeError: "iceberg plugin deletes: file {i} has a deletion vector and position \
            delete files"
        );
        out.insert(
            i,
            dv.unwrap_or_else(|| IcebergPositionDeletes::PositionDeletes {
                delete_files: Buffer::from(position),
                data_file_path: data_file_path(i),
            }),
        );
    }
    Ok(out)
}

pub(crate) fn parse_field_id(name: &str) -> PolarsResult<u32> {
    name.parse()
        .map_err(|_| polars_err!(ComputeError: "iceberg plugin: invalid field ID {name:?}"))
}

/// Null counts use the index type (per leaf for structs).
fn idx_null_count_dtype(dtype: &DataType) -> DataType {
    match dtype {
        DataType::Struct(fields) => DataType::Struct(
            fields
                .map_values(|f| idx_null_count_dtype(f.dtype()))
                .into(),
        ),
        _ => IDX_DTYPE,
    }
}

/// Read a stream of struct arrays into a `DataFrame` of its fields. `None` if the stream's
/// struct has no fields.
pub(crate) fn import_struct_stream(stream: ArrowArrayStream) -> PolarsResult<Option<DataFrame>> {
    import_struct_series(stream)?
        .map(|series| {
            let height = series.len();
            let columns = series
                .struct_()?
                .fields_as_series()
                .into_iter()
                .map(IntoColumn::into_column)
                .collect();
            DataFrame::new(height, columns)
        })
        .transpose()
}

/// Read a stream of struct arrays into a struct `Series`. `None` if the stream's struct has no
/// fields.
pub(crate) fn import_struct_series(stream: ArrowArrayStream) -> PolarsResult<Option<Series>> {
    let stream: ffi::ArrowArrayStream = unsafe { stream.transmute_into() };
    let mut reader = unsafe { ffi::ArrowArrayStreamReader::try_new(Box::new(stream))? };

    let mut arrays = vec![];
    while let Some(array) = unsafe { reader.next() } {
        arrays.push(array?);
    }

    let field = reader.field();
    if arrays.is_empty() {
        // Keep the columns of empty tables, e.g. the statistics of a scan without files.
        let ArrowDataType::Struct(fields) = &field.dtype else {
            return Ok(None);
        };
        if fields.is_empty() {
            return Ok(None);
        }
        arrays.push(polars_arrow::array::new_empty_array(field.dtype.clone()));
    }

    Ok(Some(Series::try_from((field, arrays))?))
}

fn delete_paths(deletes: &DeletionFilesList) -> impl Iterator<Item = &PlRefPath> + Clone {
    #[allow(irrefutable_let_patterns)]
    let deletes = if let DeletionFilesList::Iceberg(deletes) = deletes {
        Some(deletes.as_ref())
    } else {
        None
    };
    let position = (deletes
        .into_iter()
        .flat_map(|deletes| deletes.by_source.values()))
    .filter_map(|deletes| deletes.position.as_ref())
    .flat_map(|position| {
        let (vector, files) = match position {
            IcebergPositionDeletes::DeletionVector { path, .. } => (Some(path), &[][..]),
            IcebergPositionDeletes::PositionDeletes { delete_files, .. } => {
                (None, delete_files.as_slice())
            },
        };
        vector
            .into_iter()
            .chain(files.iter().map(|file| &file.path))
    });
    let equality = (deletes
        .into_iter()
        .flat_map(|deletes| deletes.equality_groups.iter()))
    .flat_map(|group| group.files.iter().map(|file| &file.path));
    position.chain(equality)
}

/// Build the parquet scan for a resolved dataset. Mirrors the `scan_parquet(...)` call of
/// `_NativeIcebergScanData.to_lazyframe()`, with the schema supplied so no footer is read during
/// planning.
pub(crate) fn build_scan(
    scan: ResolvedScan,
    storage: StorageOptions,
    cast_columns_policy: CastColumnsPolicy,
    name_mapping: Option<PlHashMap<u32, Vec<PlSmallStr>>>,
) -> PolarsResult<DslPlan> {
    let ResolvedScan {
        row_lineage,
        schema,
        arrow_schema,
        paths,
        sizes,
        row_count,
        default_values,
        deletion_files,
        table_statistics,
    } = scan;

    let mut iceberg_schema = IcebergSchema::from_arrow_schema(&arrow_schema)?;
    if let Some(names) = &name_mapping {
        iceberg_schema.apply_name_mapping(names);
    }
    let column_mapping = ColumnMapping::Iceberg {
        schema: Arc::new(iceberg_schema),
        has_name_mapping: name_mapping.is_some(),
    };

    let options = ParquetOptions {
        schema: Some(Arc::new(schema)),
        ..Default::default()
    };
    // The delete files are read with the same options.
    let cloud_options = {
        let deletes = deletion_files.iter().flat_map(delete_paths);
        let locations = paths.iter().chain(deletes);
        let options = storage.for_paths(locations.clone())?;
        if let Some(options) = &options {
            options.check_locations(locations)?;
        }
        options.map(Cow::into_owned)
    };

    let unified_scan_args = UnifiedScanArgs {
        source_metadata: SourceMetadata {
            row_lineage,
            ..Default::default()
        },
        cloud_options,
        hive_options: HiveOptions::new_disabled(),
        glob: false,
        expand_paths: false,
        column_mapping: Some(column_mapping),
        default_values,
        deletion_files,
        table_statistics,
        cast_columns_policy,
        missing_columns_policy: MissingColumnsPolicy::Insert,
        extra_columns_policy: ExtraColumnsPolicy::Ignore,
        row_count,
        source_sizes: Some(Buffer::from(sizes)),
        ..Default::default()
    };

    Ok(DslBuilder::scan_parquet(
        ScanSources::Paths(Buffer::from(paths)),
        options,
        unified_scan_args,
    )?
    .build())
}
