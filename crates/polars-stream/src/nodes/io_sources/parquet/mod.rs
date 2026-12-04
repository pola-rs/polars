use std::sync::Arc;

use async_trait::async_trait;
use polars_arrow::datatypes::ArrowSchemaRef;
use polars_async::executor::{self, TaskMetricAggregator};
use polars_async::primitives::wait_group::{WaitGroup, WaitToken};
use polars_core::prelude::{ArrowSchema, DataType};
use polars_core::runtime::ASYNC;
use polars_core::schema::iceberg::{IcebergColumn, IcebergColumnType};
use polars_core::schema::{Schema, SchemaExt, SchemaRef};
use polars_error::{PolarsResult, polars_err};
use polars_io::RowIndex;
use polars_io::cloud::CloudOptions;
use polars_io::parquet::encryption::file_decryption_properties;
use polars_io::predicates::ScanIOPredicate;
use polars_io::prelude::{FileMetadata, ParquetOptions};
use polars_io::utils::byte_source::{BufferByteSource, DynByteSource, DynByteSourceBuilder};
use polars_parquet::read::schema::{SchemaInferenceOptions, infer_schema_with_options};
use polars_plan::dsl::{ColumnMapping, ScanFieldSelection, ScanSource};
use polars_utils::IdxSize;
use polars_utils::aliases::{PlHashMap, PlHashSet};
use polars_utils::mem::prefetch::get_memory_prefetch_func;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::slice_enum::Slice;

use super::multi_scan::reader_interface::output::{FileReaderOutputRecv, FileReaderOutputSend};
use super::multi_scan::reader_interface::{
    BeginReadArgs, FileReader, FileReaderCallbacks, calc_row_position_after_slice,
};
use super::shared::pipeline_budget::PipelineBudget;
use crate::metrics::OptIOMetrics;
use crate::morsel::SourceToken;
use crate::nodes::compute_node_prelude::*;
use crate::nodes::io_sources::parquet::projection::{
    ArrowFieldProjection, PrunedField, narrow_to_scan_schema, resolve_arrow_field_projections,
    resolve_pruned_fields,
};
use crate::nodes::{TaskPriority, io_sources};
use crate::utils::tokio_handle_ext;

pub mod builder;
pub mod init;
mod metadata_utils;
mod passes;
mod projection;
mod row_group_data_fetch;
mod row_group_decode;
mod statistics;

pub struct ParquetFileReader {
    scan_source: ScanSource,
    cloud_options: Option<Arc<CloudOptions>>,
    config: Arc<ParquetOptions>,
    /// The scan's column mapping, which says what the file names its columns.
    column_mapping: Option<Arc<ColumnMapping>>,
    /// Struct fields to read of the columns not read whole.
    field_selection: Option<Arc<ScanFieldSelection>>,
    /// The full schema of the scan, set with `field_selection` or `prune_to_scan_schema`.
    scan_schema: Option<SchemaRef>,
    /// Extra struct fields are ignored: read only the fields of the dtypes in `scan_schema`.
    prune_to_scan_schema: bool,
    /// Set by the builder if we have metadata left over from DSL conversion.
    metadata: Option<Arc<FileMetadata>>,
    file_size: Option<usize>,
    byte_source_builder: DynByteSourceBuilder,
    row_group_prefetch_sync: RowGroupPrefetchSync,
    io_metrics: OptIOMetrics,
    task_metrics: Option<Arc<TaskMetricAggregator>>,
    verbose: bool,

    /// Set during initialize()
    init_data: Option<InitializedState>,
}

/// The INT96 unit options of a file: the unit of the scan schema's `Datetime` columns, found by
/// the column's name in the file.
///
/// A mapped table's files name columns differently from the scan schema (Delta's physical names,
/// an Iceberg rename), so with a `column_mapping` the columns are also keyed by their field ID
/// and by the names the mapping gives them. Delta keys by those only: its logical names don't
/// name file columns.
fn schema_inference_options(
    config: &ParquetOptions,
    column_mapping: Option<&ColumnMapping>,
) -> SchemaInferenceOptions {
    let Some(schema) = config.schema.as_ref() else {
        return SchemaInferenceOptions::default();
    };
    let default = Arc::new(SchemaInferenceOptions::default());

    let mut options = SchemaInferenceOptions {
        int96_coerce_to_timeunit: default.int96_coerce_to_timeunit,
        nested: PlHashMap::default(),
        nested_by_id: PlHashMap::default(),
        map_key: None,
        default: Some(default.clone()),
    };
    match column_mapping {
        None => {
            options.nested = schema
                .iter()
                .map(|(name, dtype)| (name.clone(), Arc::new(int96_options(dtype, &default))))
                .collect();
        },
        Some(ColumnMapping::Delta { schema, by_name }) => insert_mapped_columns(
            &mut options,
            schema.values(),
            &default,
            MappedKeys {
                logical_name: false,
                id: !*by_name,
            },
        ),
        Some(ColumnMapping::Iceberg { schema, .. }) => insert_mapped_columns(
            &mut options,
            schema.values(),
            &default,
            MappedKeys {
                logical_name: true,
                id: true,
            },
        ),
    }
    options
}

/// What a mapped column is looked up by in the file.
#[derive(Clone, Copy)]
struct MappedKeys {
    /// The scan's logical name (Iceberg files may still carry it).
    logical_name: bool,
    /// The Parquet field ID (not Delta's name mode, which resolves by name only).
    id: bool,
}

fn insert_mapped_columns<'a>(
    options: &mut SchemaInferenceOptions,
    columns: impl Iterator<Item = &'a IcebergColumn>,
    default: &Arc<SchemaInferenceOptions>,
    keys: MappedKeys,
) {
    let columns: Vec<(&IcebergColumn, Arc<SchemaInferenceOptions>)> = columns
        .map(|c| (c, Arc::new(mapped_int96_options(c, default, keys))))
        .collect();
    // Logical names first: a mapped name of one column must win over another's logical name.
    for (column, column_options) in &columns {
        insert_column_keys(options, column, column_options, keys, true);
    }
    for (column, column_options) in &columns {
        insert_column_keys(options, column, column_options, keys, false);
    }
}

/// Inserts `column`'s options under its logical name, or (`logical`: false) its mapped names
/// and ID.
fn insert_column_keys(
    options: &mut SchemaInferenceOptions,
    column: &IcebergColumn,
    column_options: &Arc<SchemaInferenceOptions>,
    keys: MappedKeys,
    logical: bool,
) {
    if logical {
        if keys.logical_name {
            options
                .nested
                .insert(column.name.clone(), column_options.clone());
        }
        return;
    }
    for name in &column.mapped_names {
        options.nested.insert(name.clone(), column_options.clone());
    }
    if keys.id
        && let Ok(id) = i32::try_from(column.physical_id)
    {
        options.nested_by_id.insert(id, column_options.clone());
    }
}

fn mapped_int96_options(
    column: &IcebergColumn,
    default: &Arc<SchemaInferenceOptions>,
    keys: MappedKeys,
) -> SchemaInferenceOptions {
    let mut column = column;
    while let IcebergColumnType::List(inner) | IcebergColumnType::FixedSizeList(inner, _) =
        &column.type_
    {
        column = inner;
    }

    let mut options = SchemaInferenceOptions {
        int96_coerce_to_timeunit: default.int96_coerce_to_timeunit,
        nested: PlHashMap::default(),
        nested_by_id: PlHashMap::default(),
        map_key: None,
        default: Some(default.clone()),
    };
    match &column.type_ {
        IcebergColumnType::Primitive {
            dtype: DataType::Datetime(time_unit, _),
        } => options.int96_coerce_to_timeunit = time_unit.to_arrow(),
        IcebergColumnType::Struct(fields) => {
            insert_mapped_columns(&mut options, fields.values(), default, keys)
        },
        IcebergColumnType::Map(key, value) => {
            let key_options = Arc::new(mapped_int96_options(key, default, keys));
            let value_options = Arc::new(mapped_int96_options(value, default, keys));
            for (child, child_options) in [(&**key, &key_options), (&**value, &value_options)] {
                insert_column_keys(&mut options, child, child_options, keys, true);
                insert_column_keys(&mut options, child, child_options, keys, false);
            }
            // Writers name the entries differently (`key`/`value`, `key_value`...): look them up
            // by those names as well, and take any other child as the value.
            options.nested.insert("key".into(), key_options.clone());
            options.nested.insert("value".into(), value_options.clone());
            options.map_key = Some(key_options);
            options.default = Some(value_options);
        },
        _ => {},
    }
    options
}

fn int96_options(
    mut dtype: &DataType,
    default: &Arc<SchemaInferenceOptions>,
) -> SchemaInferenceOptions {
    while let Some(inner) = dtype.inner_dtype() {
        dtype = inner;
    }

    let (int96_coerce_to_timeunit, nested) = match dtype {
        DataType::Datetime(time_unit, _) => (time_unit.to_arrow(), PlHashMap::default()),
        DataType::Struct(fields) => (
            default.int96_coerce_to_timeunit,
            fields
                .iter()
                .map(|f| {
                    (
                        f.name().clone(),
                        Arc::new(int96_options(f.dtype(), default)),
                    )
                })
                .collect(),
        ),
        #[cfg(feature = "dtype-map")]
        DataType::Map(key, value) => {
            let key_options = Arc::new(int96_options(key, default));
            let value_options = Arc::new(int96_options(value, default));
            return SchemaInferenceOptions {
                int96_coerce_to_timeunit: default.int96_coerce_to_timeunit,
                nested: [
                    ("key".into(), key_options.clone()),
                    ("value".into(), value_options.clone()),
                ]
                .into_iter()
                .collect(),
                nested_by_id: PlHashMap::default(),
                map_key: Some(key_options),
                // Writers name the entries differently.
                default: Some(value_options),
            };
        },
        _ => (default.int96_coerce_to_timeunit, PlHashMap::default()),
    };

    SchemaInferenceOptions {
        int96_coerce_to_timeunit,
        nested,
        nested_by_id: PlHashMap::default(),
        map_key: None,
        default: Some(default.clone()),
    }
}

struct RowGroupPrefetchSync {
    /// Pipeline throttling, by count and by memory.
    pipeline_budget: PipelineBudget,
    shared_prefetch_wait_group_slot: Arc<std::sync::Mutex<Option<WaitGroup>>>,
    /// Waits for the previous reader to finish spawning prefetches.
    prev_all_spawned: Option<WaitGroup>,
    /// Dropped once the current reader has finished spawning prefetches.
    current_all_spawned: Option<WaitToken>,
}

#[derive(Clone)]
struct InitializedState {
    file_metadata: Arc<FileMetadata>,
    file_schema: Arc<ArrowSchema>,
    /// The file schema, with pruned struct columns narrowed to the fields read.
    file_schema_pl: Option<SchemaRef>,
    /// Struct columns read for some of their fields.
    pruned_fields: Arc<PlHashMap<PlSmallStr, Arc<PrunedField>>>,
    byte_source: Arc<DynByteSource>,
}

#[async_trait]
impl FileReader for ParquetFileReader {
    async fn initialize(&mut self) -> PolarsResult<()> {
        let verbose = self.verbose;

        if self.init_data.is_some() {
            return Ok(());
        }

        let scan_source = self.scan_source.clone();
        let byte_source_builder = self.byte_source_builder.clone();
        let cloud_options = self.cloud_options.clone();
        let io_metrics = self.io_metrics.clone();
        let file_size = self.file_size;

        let byte_source = ASYNC
            .spawn(async move {
                scan_source
                    .as_scan_source_ref()
                    .to_dyn_byte_source(
                        &byte_source_builder,
                        cloud_options.as_deref(),
                        io_metrics.0,
                    )
                    .await
            })
            .await
            .unwrap()?;

        let mut byte_source = Arc::new(byte_source);

        let file_metadata = if let Some(v) = self.metadata.clone() {
            v
        } else {
            let (metadata_bytes, opt_full_bytes) = {
                let byte_source = byte_source.clone();

                ASYNC
                    .spawn(async move {
                        metadata_utils::read_parquet_metadata_bytes(
                            &byte_source,
                            file_size,
                            verbose,
                        )
                        .await
                    })
                    .await
                    .unwrap()?
            };

            if let Some(full_bytes) = opt_full_bytes {
                byte_source = Arc::new(DynByteSource::Buffer(BufferByteSource(full_bytes)));
            }

            Arc::new(polars_parquet::parquet::read::deserialize_metadata(
                metadata_bytes,
                file_decryption_properties(self.config.decryption.as_ref())?.as_ref(),
            )?)
        };

        let file_schema = Arc::new(infer_schema_with_options(
            &file_metadata,
            &schema_inference_options(&self.config, self.column_mapping.as_deref()),
        )?);

        let narrowed_field_selection;
        let field_selection = match &self.scan_schema {
            Some(scan_schema) if self.prune_to_scan_schema => {
                narrowed_field_selection = narrow_to_scan_schema(
                    self.field_selection.as_deref(),
                    scan_schema,
                    &file_schema,
                );
                narrowed_field_selection.as_ref()
            },
            _ => self.field_selection.as_deref(),
        };
        let pruned_fields = match field_selection {
            Some(field_selection) => resolve_pruned_fields(
                &file_schema,
                field_selection,
                self.scan_schema.as_deref(),
                &file_metadata,
            )?,
            None => PlHashMap::default(),
        };

        self.init_data = Some(InitializedState {
            file_metadata,
            file_schema,
            file_schema_pl: None,
            pruned_fields: Arc::new(pruned_fields),
            byte_source,
        });

        Ok(())
    }

    fn prepare_read(&mut self) -> PolarsResult<()> {
        let wait_group_this_reader = WaitGroup::default();
        let prefetch_all_spawned_token = wait_group_this_reader.token();

        let prev_wait_group: Option<WaitGroup> = self
            .row_group_prefetch_sync
            .shared_prefetch_wait_group_slot
            .try_lock()
            .unwrap()
            .replace(wait_group_this_reader);

        self.row_group_prefetch_sync.prev_all_spawned = prev_wait_group;
        self.row_group_prefetch_sync.current_all_spawned = Some(prefetch_all_spawned_token);

        Ok(())
    }

    fn begin_read(
        &mut self,
        args: BeginReadArgs,
    ) -> PolarsResult<(FileReaderOutputRecv, JoinHandle<PolarsResult<()>>)> {
        let verbose = self.verbose;

        let InitializedState {
            file_metadata,
            file_schema: file_arrow_schema,
            file_schema_pl: _,
            pruned_fields,
            byte_source,
        } = self.init_data.clone().unwrap();

        let n_rows_in_file = self._n_rows_in_file()?;

        let single_morsel_height: Option<usize> = if let BeginReadArgs {
            projection,
            row_index: None,
            pre_slice,
            predicate: None,
            drop_columns_after_predicate: _,
            cast_columns_policy: _,
            extra_columns_policy: _,
            missing_columns_policy: _,
            num_pipelines: _,
            disable_morsel_split: true,
            maintain_order: _,
            last_morsel_pipelines: _,
            fetch_strategy: _,
            callbacks:
                FileReaderCallbacks {
                    file_schema_tx: _,
                    n_rows_in_file_tx: _,
                    row_position_on_end_tx: _,
                },
        } = &args
            && projection.is_empty()
        {
            let mut h: usize = n_rows_in_file as _;

            if let Some(pre_slice) = pre_slice {
                h = usize::min(h, pre_slice.resolve(h).len());
            }

            Some(h)
        } else {
            None
        };

        let BeginReadArgs {
            projection,
            row_index,
            pre_slice: pre_slice_arg,
            predicate,
            drop_columns_after_predicate,
            cast_columns_policy,
            extra_columns_policy: _,
            missing_columns_policy: _,
            num_pipelines,
            disable_morsel_split,
            maintain_order,
            last_morsel_pipelines,
            fetch_strategy: _,
            callbacks:
                FileReaderCallbacks {
                    file_schema_tx,
                    n_rows_in_file_tx,
                    row_position_on_end_tx,
                },
        } = args;

        let file_schema = self._file_schema().clone();

        let normalized_pre_slice =
            pre_slice_arg.map(|x| x.restrict_to_bounds(usize::try_from(n_rows_in_file).unwrap()));

        // Send all callbacks to unblock the next reader. We can do this immediately as we know
        // the total row count upfront.

        if let Some(n_rows_in_file_tx) = n_rows_in_file_tx {
            _ = n_rows_in_file_tx.send(n_rows_in_file);
        }

        // We are allowed to send this value immediately, even though we haven't "ended" yet
        // (see its definition under FileReaderCallbacks).
        if let Some(row_position_on_end_tx) = row_position_on_end_tx {
            _ = row_position_on_end_tx.send(self._row_position_after_slice(normalized_pre_slice)?);
        }

        if let Some(file_schema_tx) = file_schema_tx {
            _ = file_schema_tx.send(file_schema.clone());
        }

        let task_metrics = self.task_metrics.as_deref();

        if normalized_pre_slice.as_ref().is_some_and(|x| x.is_empty()) {
            let (_, rx) = FileReaderOutputSend::new_serial();

            if verbose {
                eprintln!(
                    "[ParquetFileReader]: early return: \
                    n_rows_in_file: {n_rows_in_file}, \
                    pre_slice: {pre_slice_arg:?}, \
                    resolved_pre_slice: {normalized_pre_slice:?}"
                )
            }

            return Ok((
                rx,
                executor::spawn(TaskPriority::Low, task_metrics, std::future::ready(Ok(()))),
            ));
        }

        let mut _projected_arrow_fields: Option<Arc<[ArrowFieldProjection]>> = None;
        let mut projected_arrow_fields = || {
            if _projected_arrow_fields.is_none() {
                _projected_arrow_fields = Some(resolve_arrow_field_projections(
                    &file_arrow_schema,
                    &file_schema,
                    projection.clone(),
                    cast_columns_policy.clone(),
                    &pruned_fields,
                    &file_metadata,
                )?);
            }
            PolarsResult::Ok(_projected_arrow_fields.as_ref().unwrap().clone())
        };

        if verbose {
            eprintln!(
                "[ParquetFileReader]: \
                project: {} / {}, \
                pre_slice: {:?}, \
                resolved_pre_slice: {:?}, \
                row_index: {:?}, \
                predicate: {:?}, \
                maintain_order: {}",
                projected_arrow_fields()?.len(),
                file_schema.len(),
                pre_slice_arg,
                normalized_pre_slice,
                row_index,
                predicate.as_ref().map(|_| "<predicate>"),
                maintain_order,
            )
        }

        if let Some(single_morsel_height) = single_morsel_height {
            let (mut tx, rx) = FileReaderOutputSend::new_serial();

            let handle = executor::spawn(TaskPriority::Low, task_metrics, async move {
                let _ = tx
                    .send_morsel(Morsel::new_unregistered(
                        DataFrame::empty_with_height(single_morsel_height),
                        MorselSeq::default(),
                        SourceToken::default(),
                    ))
                    .await;
                Ok(())
            });

            return Ok((rx, handle));
        }

        // Prepare parameters for dispatch
        let projected_arrow_fields = projected_arrow_fields()?.clone();
        let memory_prefetch_func = get_memory_prefetch_func(verbose);

        // Ordered scans hold completed fetches behind the head of line.
        self.row_group_prefetch_sync.pipeline_budget.begin_file(
            byte_source.window_inflight_budget().is_some(),
            maintain_order,
        );
        let row_group_prefetch_size = self
            .row_group_prefetch_sync
            .pipeline_budget
            .count_limit()
            .min(file_metadata.row_groups.len())
            .max(1);

        // Small enough that the columns of one large row group decode in parallel, so threads stay
        // busy when few row groups are in flight. Set to 1 for one column per task.
        let target_values_per_thread =
            std::env::var("POLARS_PARQUET_DECODE_TARGET_VALUES_PER_THREAD")
                .map(|x| x.parse::<usize>().expect("integer").max(1))
                .unwrap_or(1 << 20);

        let is_full_projection = projected_arrow_fields.len() == file_schema.len()
            && projected_arrow_fields.iter().all(|p| !p.is_pruned());

        let (output_recv, handle) = ParquetReadImpl {
            projected_arrow_fields,
            is_full_projection,
            predicate: predicate.map(|x| x.scan_io_predicate),
            drop_columns_after_predicate,
            // TODO: Refactor to avoid full clone
            options: Arc::unwrap_or_clone(self.config.clone()),
            byte_source,
            normalized_pre_slice: normalized_pre_slice.map(|x| match x {
                Slice::Positive { offset, len } => (offset, len),
                Slice::Negative { .. } | Slice::PositiveUnbounded { .. } => unreachable!(),
            }),
            metadata: file_metadata,
            config: io_sources::parquet::Config {
                num_pipelines,
                row_group_prefetch_size,
                target_values_per_thread,
                last_morsel_pipelines,
            },
            verbose,
            memory_prefetch_func,
            row_index,

            pipeline_budget: self.row_group_prefetch_sync.pipeline_budget.clone(),
            rg_prefetch_prev_all_spawned: Option::take(
                &mut self.row_group_prefetch_sync.prev_all_spawned,
            ),
            rg_prefetch_current_all_spawned: Option::take(
                &mut self.row_group_prefetch_sync.current_all_spawned,
            ),
            disable_morsel_split,
            maintain_order,
            task_metrics: self.task_metrics.clone(),
        }
        .run();

        Ok((
            output_recv,
            executor::spawn(TaskPriority::Low, task_metrics, async move {
                handle.await.unwrap()
            }),
        ))
    }

    async fn file_schema(&mut self) -> PolarsResult<SchemaRef> {
        Ok(self._file_schema().clone())
    }

    async fn file_arrow_schema(&mut self) -> PolarsResult<Option<ArrowSchemaRef>> {
        Ok(Some(self._file_arrow_schema().clone()))
    }

    async fn n_rows_in_file(&mut self) -> PolarsResult<IdxSize> {
        self._n_rows_in_file()
    }

    async fn fast_n_rows_in_file(&mut self) -> PolarsResult<Option<IdxSize>> {
        self._n_rows_in_file().map(Some)
    }

    async fn row_position_after_slice(
        &mut self,
        pre_slice: Option<Slice>,
    ) -> PolarsResult<IdxSize> {
        self._row_position_after_slice(pre_slice)
    }
}

impl ParquetFileReader {
    fn _file_schema(&mut self) -> &SchemaRef {
        let InitializedState {
            file_schema,
            file_schema_pl,
            pruned_fields,
            ..
        } = self.init_data.as_mut().unwrap();

        if file_schema_pl.is_none() {
            let mut schema = Schema::from_arrow_schema(file_schema.as_ref());
            for (name, pruned) in pruned_fields.iter() {
                if let Some(dtype) = schema.get_mut(name) {
                    *dtype = pruned.dtype.clone();
                }
            }
            *file_schema_pl = Some(Arc::new(schema))
        }

        file_schema_pl.as_ref().unwrap()
    }

    fn _file_arrow_schema(&mut self) -> &ArrowSchemaRef {
        let InitializedState { file_schema, .. } = self.init_data.as_mut().unwrap();
        file_schema
    }

    fn _n_rows_in_file(&self) -> PolarsResult<IdxSize> {
        let n = self.init_data.as_ref().unwrap().file_metadata.num_rows;
        IdxSize::try_from(n).map_err(|_| polars_err!(bigidx, ctx = "parquet file", size = n))
    }

    fn _row_position_after_slice(&self, pre_slice: Option<Slice>) -> PolarsResult<IdxSize> {
        Ok(calc_row_position_after_slice(
            self._n_rows_in_file()?,
            pre_slice,
        ))
    }
}

type AsyncTaskData = (
    FileReaderOutputRecv,
    tokio_handle_ext::AbortOnDropHandle<PolarsResult<()>>,
);

struct ParquetReadImpl {
    projected_arrow_fields: Arc<[ArrowFieldProjection]>,
    is_full_projection: bool,
    predicate: Option<ScanIOPredicate>,
    /// See `BeginReadArgs::drop_columns_after_predicate`.
    drop_columns_after_predicate: PlHashSet<PlSmallStr>,
    options: ParquetOptions,
    byte_source: Arc<DynByteSource>,
    normalized_pre_slice: Option<(usize, usize)>,
    metadata: Arc<FileMetadata>,
    // Run-time vars
    config: Config,
    verbose: bool,
    memory_prefetch_func: fn(&[u8]) -> (),
    row_index: Option<RowIndex>,

    pipeline_budget: PipelineBudget,
    rg_prefetch_prev_all_spawned: Option<WaitGroup>,
    rg_prefetch_current_all_spawned: Option<WaitToken>,
    disable_morsel_split: bool,
    /// If false, row groups are emitted in the order they finish decoding.
    maintain_order: bool,
    task_metrics: Option<Arc<TaskMetricAggregator>>,
}

#[derive(Debug)]
struct Config {
    num_pipelines: usize,
    /// Number of row groups to pre-fetch concurrently, this can be across files
    row_group_prefetch_size: usize,
    /// Number of values a decode or filter task aims for: a row group's columns are split into
    /// tasks of about this many values.
    target_values_per_thread: usize,
    /// Minimum number of pieces to split this file's last morsel into. Precomputed by the
    /// multi-scan layer to share the parallelism budget across files.
    last_morsel_pipelines: usize,
}

impl ParquetReadImpl {
    fn run(mut self) -> AsyncTaskData {
        if self.verbose {
            eprintln!("[ParquetFileReader]: {:?}", self.config);
        }

        self.init_morsel_distributor()
    }
}

#[cfg(test)]
mod tests {
    use polars_arrow::datatypes::{ArrowDataType, TimeUnit};
    use polars_core::prelude::TimeUnit as PlTimeUnit;
    use polars_core::schema::iceberg::IcebergSchema;
    use polars_parquet::parquet::metadata::SchemaDescriptor;
    use polars_parquet::read::schema::parquet_to_arrow_schema_with_options;

    use super::*;

    enum Mapping {
        None,
        DeltaName,
        DeltaId,
        Iceberg,
    }

    /// The unit the INT96 column of `message` is inferred in, for a scan whose logical column
    /// `t` is a microsecond timestamp with ID 1 and physical name `col_1`.
    fn int96_unit(message: &str, mapping: Mapping) -> TimeUnit {
        let dtype = DataType::Datetime(PlTimeUnit::Microseconds, None);
        let config = ParquetOptions {
            schema: Some(Arc::new(Schema::from_iter([("t".into(), dtype.clone())]))),
            ..Default::default()
        };
        let schema = Arc::new(IcebergSchema::from_iter([(
            1,
            IcebergColumn {
                name: "t".into(),
                physical_id: 1,
                type_: IcebergColumnType::Primitive { dtype },
                mapped_names: vec!["col_1".into()],
                is_delta_variant: false,
            },
        )]));
        let mapping = match mapping {
            Mapping::None => None,
            Mapping::DeltaName => Some(ColumnMapping::Delta {
                schema,
                by_name: true,
            }),
            Mapping::DeltaId => Some(ColumnMapping::Delta {
                schema,
                by_name: false,
            }),
            Mapping::Iceberg => Some(ColumnMapping::Iceberg {
                schema,
                has_name_mapping: false,
            }),
        };
        let options = schema_inference_options(&config, mapping.as_ref());
        let parquet_schema = SchemaDescriptor::try_from_message(message).unwrap();
        let fields =
            parquet_to_arrow_schema_with_options(parquet_schema.fields(), &options, None).unwrap();
        match fields.iter_values().next().unwrap().dtype() {
            ArrowDataType::Timestamp(unit, _) => *unit,
            dtype => panic!("{dtype:?}"),
        }
    }

    #[test]
    fn int96_unit_follows_the_file_column_not_the_logical_name() {
        let micro = TimeUnit::Microsecond;
        let nano = TimeUnit::Nanosecond;
        let logical = "message m { REQUIRED INT96 t; }";
        let physical = "message m { REQUIRED INT96 col_1; }";
        let renamed = "message m { REQUIRED INT96 other = 1; }";

        // Unmapped control: the logical name is the file's.
        assert_eq!(int96_unit(logical, Mapping::None), micro);
        // Delta name mode: the physical name from the table's mapping, never the logical name.
        assert_eq!(int96_unit(physical, Mapping::DeltaName), micro);
        assert_eq!(int96_unit(logical, Mapping::DeltaName), nano);
        // Delta id mode: the field ID, whatever the name.
        assert_eq!(int96_unit(renamed, Mapping::DeltaId), micro);
        // Iceberg: a renamed column is found by its ID, and one without by its logical name.
        assert_eq!(int96_unit(renamed, Mapping::Iceberg), micro);
        assert_eq!(int96_unit(logical, Mapping::Iceberg), micro);
    }

    #[test]
    fn mapped_int96_options_of_a_deep_struct_are_shared_not_copied() {
        // Each level is keyed by its ID and its names: copying the options below it per key would
        // double the work per level.
        let dtype = DataType::Datetime(PlTimeUnit::Microseconds, None);
        let mut column = IcebergColumn {
            name: "t".into(),
            physical_id: 1,
            type_: IcebergColumnType::Primitive { dtype },
            mapped_names: vec!["col_1".into(), "other".into()],
            is_delta_variant: false,
        };
        for id in 2..=64 {
            column = IcebergColumn {
                name: "f".into(),
                physical_id: id,
                type_: IcebergColumnType::Struct(IcebergSchema::from_iter([(
                    column.physical_id,
                    column,
                )])),
                mapped_names: vec!["col_1".into(), "other".into()],
                is_delta_variant: false,
            };
        }
        let default = Arc::new(SchemaInferenceOptions::default());
        let keys = MappedKeys {
            logical_name: true,
            id: true,
        };
        let options = mapped_int96_options(&column, &default, keys);
        assert_eq!(options.nested_by_id.len(), 1);
    }

    fn primitive(name: &str, id: u32, dtype: DataType) -> IcebergColumn {
        IcebergColumn {
            name: name.into(),
            physical_id: id,
            type_: IcebergColumnType::Primitive { dtype },
            mapped_names: vec![],
            is_delta_variant: false,
        }
    }

    /// The unit of the timestamp a `map<string, timestamp>` (or `map<string, struct<ts>>`)
    /// column `m` of a mapped scan is inferred in.
    fn map_value_unit(message: &str, in_struct: bool, mapping: Mapping) -> TimeUnit {
        let ts = DataType::Datetime(PlTimeUnit::Microseconds, None);
        let value = if in_struct {
            IcebergColumn {
                type_: IcebergColumnType::Struct(IcebergSchema::from_iter([(
                    4,
                    IcebergColumn {
                        mapped_names: vec!["ts".into()],
                        ..primitive("ts", 4, ts)
                    },
                )])),
                ..primitive("value", 3, DataType::Null)
            }
        } else {
            primitive("value", 3, ts)
        };
        let mut map = IcebergColumn {
            type_: IcebergColumnType::Map(
                Box::new(primitive("key", 2, DataType::String)),
                Box::new(value),
            ),
            ..primitive("m", 1, DataType::Null)
        };
        map.mapped_names = vec!["col_1".into()];
        let schema = Arc::new(IcebergSchema::from_iter([(1, map)]));
        let mapping = match mapping {
            Mapping::DeltaName => ColumnMapping::Delta {
                schema,
                by_name: true,
            },
            Mapping::DeltaId => ColumnMapping::Delta {
                schema,
                by_name: false,
            },
            _ => ColumnMapping::Iceberg {
                schema,
                has_name_mapping: false,
            },
        };
        let config = ParquetOptions {
            schema: Some(Arc::new(Schema::default())),
            ..Default::default()
        };
        let options = schema_inference_options(&config, Some(&mapping));
        let parquet_schema = SchemaDescriptor::try_from_message(message).unwrap();
        let fields =
            parquet_to_arrow_schema_with_options(parquet_schema.fields(), &options, None).unwrap();
        let ArrowDataType::Map(entries, _) = fields.iter_values().next().unwrap().dtype() else {
            panic!()
        };
        let ArrowDataType::Struct(kv) = entries.dtype() else {
            panic!()
        };
        let mut dtype = kv[1].dtype();
        if let ArrowDataType::Struct(fields) = dtype {
            dtype = fields[0].dtype();
        }
        match dtype {
            ArrowDataType::Timestamp(unit, _) => *unit,
            dtype => panic!("{dtype:?}"),
        }
    }

    #[test]
    fn mapped_int96_in_a_map_follows_the_mapping() {
        let micro = TimeUnit::Microsecond;
        let plain = "message m { OPTIONAL GROUP col_1 (MAP) { REPEATED GROUP key_value {
            REQUIRED BINARY key (STRING); OPTIONAL INT96 value; } } }";
        let by_id = "message m { OPTIONAL GROUP other (MAP) = 1 { REPEATED GROUP key_value {
            REQUIRED BINARY k (STRING) = 2; OPTIONAL INT96 v = 3; } } }";
        let structs = "message m { OPTIONAL GROUP col_1 (MAP) { REPEATED GROUP key_value {
            REQUIRED BINARY key (STRING); OPTIONAL GROUP value { OPTIONAL INT96 ts = 4; } } } }";
        for in_struct in [false, true] {
            let message = if in_struct { structs } else { plain };
            assert_eq!(
                map_value_unit(message, in_struct, Mapping::DeltaName),
                micro
            );
        }
        assert_eq!(map_value_unit(by_id, false, Mapping::DeltaId), micro);
        assert_eq!(map_value_unit(by_id, false, Mapping::Iceberg), micro);
    }

    #[test]
    fn a_mapped_name_wins_over_another_columns_logical_name() {
        let us = DataType::Datetime(PlTimeUnit::Microseconds, None);
        let ns = DataType::Datetime(PlTimeUnit::Nanoseconds, None);
        let a = primitive("a", 1, us.clone());
        let b = IcebergColumn {
            mapped_names: vec!["a".into()],
            ..primitive("b", 2, ns)
        };
        let config = ParquetOptions {
            schema: Some(Arc::new(Schema::from_iter([("a".into(), us)]))),
            ..Default::default()
        };
        let mapping = ColumnMapping::Iceberg {
            schema: Arc::new(IcebergSchema::from_iter([(1, a), (2, b)])),
            has_name_mapping: true,
        };
        let options = schema_inference_options(&config, Some(&mapping));
        // The file's `a` is `b`'s, by the name mapping.
        assert_eq!(
            options.nested["a"].int96_coerce_to_timeunit,
            TimeUnit::Nanosecond
        );
        assert_eq!(
            options.nested["b"].int96_coerce_to_timeunit,
            TimeUnit::Nanosecond
        );
    }

    #[test]
    fn delta_name_mode_does_not_look_up_ids() {
        let mapping = ColumnMapping::Delta {
            schema: Arc::new(IcebergSchema::from_iter([(
                1,
                primitive("t", 1, DataType::Datetime(PlTimeUnit::Microseconds, None)),
            )])),
            by_name: true,
        };
        let options = schema_inference_options(
            &ParquetOptions {
                schema: Some(Arc::new(Schema::default())),
                ..Default::default()
            },
            Some(&mapping),
        );
        assert!(options.nested_by_id.is_empty());
    }

    #[cfg(feature = "dtype-map")]
    #[test]
    fn unmapped_int96_in_a_map_follows_the_schema() {
        let ts = DataType::Datetime(PlTimeUnit::Microseconds, None);
        let config = ParquetOptions {
            schema: Some(Arc::new(Schema::from_iter([(
                "m".into(),
                DataType::Map(Box::new(DataType::String), Box::new(ts)),
            )]))),
            ..Default::default()
        };
        let message = "message m { OPTIONAL GROUP m (MAP) { REPEATED GROUP key_value {
            REQUIRED BINARY k (STRING); OPTIONAL INT96 v; } } }";
        let parquet_schema = SchemaDescriptor::try_from_message(message).unwrap();
        let fields = parquet_to_arrow_schema_with_options(
            parquet_schema.fields(),
            &schema_inference_options(&config, None),
            None,
        )
        .unwrap();
        let ArrowDataType::Map(entries, _) = fields.iter_values().next().unwrap().dtype() else {
            panic!()
        };
        let ArrowDataType::Struct(kv) = entries.dtype() else {
            panic!()
        };
        assert_eq!(
            kv[1].dtype(),
            &ArrowDataType::Timestamp(TimeUnit::Microsecond, None)
        );
    }

    #[cfg(feature = "dtype-map")]
    #[test]
    fn a_map_key_without_the_expected_name_gets_the_keys_options_not_the_values() {
        let ts = DataType::Datetime(PlTimeUnit::Microseconds, None);
        let config = ParquetOptions {
            schema: Some(Arc::new(Schema::from_iter([(
                "m".into(),
                DataType::Map(Box::new(ts), Box::new(DataType::String)),
            )]))),
            ..Default::default()
        };
        // arrow-rs names the entries `keys` and `values` and writes no field IDs.
        let message = "message m { OPTIONAL GROUP m (MAP) { REPEATED GROUP key_value {
            REQUIRED INT96 keys; OPTIONAL BINARY values (STRING); } } }";
        let parquet_schema = SchemaDescriptor::try_from_message(message).unwrap();
        let fields = parquet_to_arrow_schema_with_options(
            parquet_schema.fields(),
            &schema_inference_options(&config, None),
            None,
        )
        .unwrap();
        let ArrowDataType::Map(entries, _) = fields.iter_values().next().unwrap().dtype() else {
            panic!()
        };
        let ArrowDataType::Struct(kv) = entries.dtype() else {
            panic!()
        };
        assert_eq!(
            kv[0].dtype(),
            &ArrowDataType::Timestamp(TimeUnit::Microsecond, None)
        );
    }

    #[cfg(feature = "dtype-map")]
    #[test]
    fn int96_map_key_is_flagged_exact_in_every_map_path() {
        let us = DataType::Datetime(PlTimeUnit::Microseconds, None);
        let flags = |message: &str, mapping: Option<ColumnMapping>, schema: Schema| {
            let config = ParquetOptions {
                schema: Some(Arc::new(schema)),
                ..Default::default()
            };
            let options = schema_inference_options(&config, mapping.as_ref());
            let parquet_schema = SchemaDescriptor::try_from_message(message).unwrap();
            let fields =
                parquet_to_arrow_schema_with_options(parquet_schema.fields(), &options, None)
                    .unwrap();
            let ArrowDataType::Map(entries, _) = fields.iter_values().next().unwrap().dtype()
            else {
                panic!()
            };
            let ArrowDataType::Struct(kv) = entries.dtype() else {
                panic!()
            };
            // Whether the timestamp leaf under the field is flagged.
            fn flagged(field: &polars_arrow::datatypes::Field) -> bool {
                match field.dtype() {
                    ArrowDataType::Struct(fields) => flagged(&fields[0]),
                    _ => field
                        .metadata
                        .as_ref()
                        .is_some_and(|m| m.contains_key("_PL_MAP_KEY_EXACT")),
                }
            }
            [0, 1].map(|i| flagged(&kv[i]))
        };
        let map_dtype = DataType::Map(Box::new(us.clone()), Box::new(us.clone()));
        let schema = Schema::from_iter([("m".into(), map_dtype)]);
        // The key only, not the value; the standard and the legacy map layouts.
        for annotation in ["MAP", "MAP_KEY_VALUE"] {
            let message = format!(
                "message m {{ OPTIONAL GROUP m ({annotation}) {{ REPEATED GROUP key_value {{
                REQUIRED INT96 keys; OPTIONAL INT96 values; }} }} }}"
            );
            assert_eq!(flags(&message, None, schema.clone()), [true, false]);
        }
        // A mapped table: the key is found by its field ID.
        let mut map = IcebergColumn {
            type_: IcebergColumnType::Map(
                Box::new(primitive("key", 2, us.clone())),
                Box::new(primitive("value", 3, us)),
            ),
            ..primitive("m", 1, DataType::Null)
        };
        map.mapped_names = vec!["other".into()];
        let mapping = ColumnMapping::Iceberg {
            schema: Arc::new(IcebergSchema::from_iter([(1, map)])),
            has_name_mapping: false,
        };
        let message = "message m { OPTIONAL GROUP other (MAP) = 1 { REPEATED GROUP key_value {
            REQUIRED INT96 k = 2; OPTIONAL INT96 v = 3; } } }";
        assert_eq!(
            flags(message, Some(mapping), Schema::default()),
            [true, false]
        );
        // A struct key: its timestamp leaf is flagged, in a mapped table or not.
        let message = "message m { OPTIONAL GROUP other (MAP) = 1 { REPEATED GROUP key_value {
            REQUIRED GROUP k = 2 { REQUIRED INT96 t = 4; } OPTIONAL INT96 v = 3; } } }";
        let key = IcebergColumn {
            type_: IcebergColumnType::Struct(IcebergSchema::from_iter([(
                4,
                primitive("t", 4, DataType::Datetime(PlTimeUnit::Microseconds, None)),
            )])),
            ..primitive("key", 2, DataType::Null)
        };
        let mut map = IcebergColumn {
            type_: IcebergColumnType::Map(
                Box::new(key),
                Box::new(primitive(
                    "value",
                    3,
                    DataType::Datetime(PlTimeUnit::Microseconds, None),
                )),
            ),
            ..primitive("m", 1, DataType::Null)
        };
        map.mapped_names = vec!["other".into()];
        let mapping = ColumnMapping::Iceberg {
            schema: Arc::new(IcebergSchema::from_iter([(1, map)])),
            has_name_mapping: false,
        };
        assert_eq!(
            flags(message, Some(mapping), Schema::default()),
            [true, false]
        );
        let message = "message m { OPTIONAL GROUP m (MAP) { REPEATED GROUP key_value {
            REQUIRED GROUP key { REQUIRED INT96 t; } OPTIONAL INT96 value; } } }";
        let key = DataType::Struct(vec![polars_core::prelude::Field::new(
            "t".into(),
            DataType::Datetime(PlTimeUnit::Microseconds, None),
        )]);
        let schema = Schema::from_iter([(
            "m".into(),
            DataType::Map(
                Box::new(key),
                Box::new(DataType::Datetime(PlTimeUnit::Microseconds, None)),
            ),
        )]);
        assert_eq!(flags(message, None, schema), [true, false]);
    }

    #[cfg(feature = "dtype-map")]
    #[test]
    fn map_children_take_their_options_by_position_not_by_name() {
        let us = DataType::Datetime(PlTimeUnit::Microseconds, None);
        let unit_of = |key: DataType, value: DataType, message: &str, child: usize| {
            let config = ParquetOptions {
                schema: Some(Arc::new(Schema::from_iter([(
                    "m".into(),
                    DataType::Map(Box::new(key), Box::new(value)),
                )]))),
                ..Default::default()
            };
            let parquet_schema = SchemaDescriptor::try_from_message(message).unwrap();

            let fields = parquet_to_arrow_schema_with_options(
                parquet_schema.fields(),
                &schema_inference_options(&config, None),
                None,
            )
            .unwrap();
            let ArrowDataType::Map(entries, _) = fields.iter_values().next().unwrap().dtype()
            else {
                panic!()
            };
            let ArrowDataType::Struct(kv) = entries.dtype() else {
                panic!()
            };
            kv[child].dtype().clone()
        };
        let micro = ArrowDataType::Timestamp(TimeUnit::Microsecond, None);

        // The value is named `key`, the key `k`.
        let message = "message m { OPTIONAL GROUP m (MAP) { REPEATED GROUP key_value {
            REQUIRED BINARY k (STRING); OPTIONAL INT96 key; } } }";
        assert_eq!(unit_of(DataType::String, us.clone(), message, 1), micro);

        // The key is named `value`, the value `key`.
        let message = "message m { OPTIONAL GROUP m (MAP) { REPEATED GROUP key_value {
            REQUIRED INT96 value; OPTIONAL BINARY key (STRING); } } }";
        assert_eq!(unit_of(us, DataType::String, message, 0), micro);
    }
}
