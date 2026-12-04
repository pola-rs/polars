use std::num::NonZeroU64;
use std::sync::Arc;

use polars_arrow::datatypes::{
    ArrowDataType, ArrowSchema, ArrowSchemaRef, TimeUnit as ArrowTimeUnit,
};
use polars_async::executor::{self, TaskMetricAggregator, TaskPriority};
use polars_async::primitives::connector;
use polars_buffer::Buffer;
use polars_core::prelude::{DataType, TimeUnit};
use polars_core::runtime::ASYNC;
use polars_core::schema::Schema;
use polars_error::PolarsResult;
use polars_io::parquet::write::can_state_order;
use polars_io::prelude::{ParquetWriteOptions, get_encodings};
use polars_parquet::arrow::geo::{GEO_KEY, validate_geo_schema};
use polars_parquet::write::{
    ColumnOrder, CompressedPage, Encoding, SchemaDescriptor, SortingKey, Version, WriteOptions,
    to_parquet_schema,
};
use polars_plan::plans::Sorted;
use polars_utils::IdxSize;
use polars_utils::index::NonZeroIdxSize;

use crate::nodes::io_sinks::components::sink_morsel::{SinkMorsel, SinkMorselPermit};
use crate::nodes::io_sinks::components::size::{SplitMode, TargetSinkMorselSize};
use crate::nodes::io_sinks::writers::interface::{
    FileOpenTaskHandle, FileWriterStarter, ideal_sink_morsel_size_env,
};
use crate::utils::tokio_handle_ext;

mod io_writer;
mod row_group_encoder;

pub struct ParquetWriterStarter {
    pub options: Arc<ParquetWriteOptions>,
    pub arrow_schema: ArrowSchemaRef,
    row_group_schema: ArrowSchemaRef,
    pub initialized_state: std::sync::Mutex<Option<InitializedState>>,
    pub row_group_size: Option<IdxSize>,
    /// A lexicographic order the rows are known to be in.
    sorting_keys: Arc<[SortingKey]>,
    /// Sets of columns known from the plan to have contiguous equal values; written to the
    /// file's `polars:sortedness` entry.
    parted: Vec<Vec<String>>,
}

fn unit_rank(unit: ArrowTimeUnit) -> u8 {
    match unit {
        ArrowTimeUnit::Second => 0,
        ArrowTimeUnit::Millisecond => 1,
        ArrowTimeUnit::Microsecond => 2,
        ArrowTimeUnit::Nanosecond => 3,
    }
}

/// Whether exporting a column of `dtype` to `arrow` keeps distinct values distinct: a coarser
/// time unit merges them, and then neither an order nor equal runs of the plan hold for the
/// written values.
fn export_keeps_distinct(dtype: &DataType, arrow: &ArrowDataType) -> bool {
    let polars_unit = |tu: &TimeUnit| unit_rank(tu.to_arrow());
    match (dtype, arrow) {
        (DataType::Time, ArrowDataType::Time64(unit)) => unit_rank(*unit) >= 3,
        (DataType::Time, ArrowDataType::Time32(_)) => false,
        (DataType::Datetime(tu, _), ArrowDataType::Timestamp(unit, _))
        | (DataType::Duration(tu), ArrowDataType::Duration(unit)) => {
            unit_rank(*unit) >= polars_unit(tu)
        },
        _ => true,
    }
}

/// The leading columns of `input_sorted` that can be stated as the order of the file's rows.
fn sorting_keys(
    input_sorted: Option<&[Sorted]>,
    file_schema: &Schema,
    arrow_schema: &ArrowSchema,
) -> Arc<[SortingKey]> {
    let mut keys = Vec::new();
    for sorted in input_sorted.unwrap_or_default() {
        // Stop at the first key that cannot be stated: the keys before it are still the order.
        let Some(descending) = sorted.descending else {
            break;
        };
        let (Some(dtype), Some(column)) = (
            file_schema.get(&sorted.column),
            arrow_schema.index_of(&sorted.column),
        ) else {
            break;
        };
        // Written values must order as the plan's.
        if !can_state_order(dtype) {
            break;
        }
        // A key after one whose values were merged is ordered only within runs of equal values
        // of the merged ones: nothing can be said from here on.
        if !arrow_schema
            .get_at_index(column)
            .is_some_and(|(_, field)| export_keeps_distinct(dtype, field.dtype()))
        {
            break;
        }
        keys.push(SortingKey {
            column,
            descending,
            nulls_last: sorted.nulls_last,
        });
    }
    keys.into()
}

impl ParquetWriterStarter {
    pub fn try_new(
        options: Arc<ParquetWriteOptions>,
        arrow_schema: ArrowSchemaRef,
        row_group_schema: ArrowSchemaRef,
        file_schema: &Schema,
        input_sorted: Option<&[Sorted]>,
        parted: Vec<Vec<String>>,
    ) -> PolarsResult<Self> {
        // Metadata that may set its own `geo` key skips the early checks,
        // as that key replaces the derived one.
        // A callable's keys are only known when each file ends,
        // so for a callable any error comes from `FileWriter::end`.
        if !options
            .key_value_metadata
            .as_ref()
            .is_some_and(|kv| kv.may_contain(GEO_KEY))
        {
            validate_geo_schema(&arrow_schema)?;
        }
        let initialized_state = match &options.encryption {
            Some(encryption) => {
                // Check the encrypted columns exist before any file is opened, rather than
                // when creating the writer for each file.
                let state = InitializedState::new(&arrow_schema)?;
                encryption.validate_encrypted_column_names(&state.schema_descriptor)?;
                Some(state)
            },
            None => None,
        };

        // Not for encrypted files: the footer would show which columns are sorted.
        let sorting_keys = if options.encryption.is_some() {
            Arc::from([])
        } else {
            sorting_keys(input_sorted, file_schema, &arrow_schema)
        };

        // Equal runs of the plan are not runs of the written values where values were merged.
        let mut parted = parted;
        parted.retain(|set| {
            set.iter()
                .all(|c| match (file_schema.get(c), arrow_schema.get(c)) {
                    (Some(dtype), Some(field)) => export_keeps_distinct(dtype, field.dtype()),
                    _ => false,
                })
        });

        Ok(Self {
            sorting_keys,
            parted,
            row_group_size: options
                .row_group_size
                .map(|x| IdxSize::try_from(x).unwrap()),
            options,
            arrow_schema,
            row_group_schema,
            initialized_state: std::sync::Mutex::new(initialized_state),
        })
    }
}

#[derive(Clone)]
pub struct InitializedState {
    encodings: Buffer<Vec<Encoding>>,
    schema_descriptor: Arc<SchemaDescriptor>,
}

impl InitializedState {
    fn new(arrow_schema: &ArrowSchemaRef) -> PolarsResult<Self> {
        Ok(Self {
            encodings: get_encodings(arrow_schema),
            schema_descriptor: Arc::new(to_parquet_schema(arrow_schema)?),
        })
    }
}

struct EncodedRowGroup {
    num_rows: usize,
    data: Vec<Vec<CompressedPage>>,
    /// The order of each top-level column's rows. Empty if sorting is not written.
    orders: Vec<ColumnOrder>,
    morsel_permit: SinkMorselPermit,
}

impl FileWriterStarter for ParquetWriterStarter {
    fn writer_name(&self) -> &str {
        "parquet"
    }

    fn target_sink_morsel_size(&self) -> TargetSinkMorselSize {
        let target_num_bytes_min_rows = const { NonZeroIdxSize::new(16384).unwrap() };

        if let Some(row_group_size) = self.row_group_size
            && row_group_size > 0
        {
            TargetSinkMorselSize {
                target_num_rows: row_group_size.try_into().unwrap(),
                target_num_bytes: NonZeroU64::MAX,
                target_num_bytes_min_rows,
                target_num_rows_mode: SplitMode::Exact,
            }
        } else {
            let (env_num_rows, env_num_bytes) = ideal_sink_morsel_size_env();

            TargetSinkMorselSize {
                target_num_rows: env_num_rows
                    .unwrap_or(const { NonZeroIdxSize::new(122_880).unwrap() }),
                target_num_bytes: env_num_bytes.unwrap_or(NonZeroU64::MAX),
                target_num_bytes_min_rows,
                target_num_rows_mode: SplitMode::Approximate,
            }
        }
    }

    fn start_file_writer(
        &self,
        morsel_rx: connector::Receiver<SinkMorsel>,
        file: FileOpenTaskHandle,
        num_pipelines: std::num::NonZeroUsize,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    ) -> PolarsResult<executor::JoinHandle<PolarsResult<()>>> {
        let InitializedState {
            encodings,
            schema_descriptor,
        } = {
            let mut initialized_state = self.initialized_state.lock().unwrap();

            if initialized_state.is_none() {
                *initialized_state = Some(InitializedState::new(&self.arrow_schema)?)
            };

            initialized_state.clone().unwrap()
        };

        let (encoded_row_group_tx, encoded_row_group_rx) = tokio::sync::mpsc::channel::<
            executor::AbortOnDropHandle<PolarsResult<EncodedRowGroup>>,
        >(num_pipelines.get());

        let key_value_metadata = self.options.key_value_metadata.clone();
        let write_options = WriteOptions {
            statistics: self.options.statistics,
            compression: self.options.compression.into(),
            version: Version::V1,
            data_page_size: self.options.data_page_size,
        };

        let arrow_schema = Arc::clone(&self.arrow_schema);
        let num_leaf_columns = schema_descriptor.columns().len();
        let detect_sorting = self.options.detect_sorting && self.options.encryption.is_none();
        let sorting_keys = Arc::clone(&self.sorting_keys);
        let state_sorting = self.options.encryption.is_none()
            && (detect_sorting || !sorting_keys.is_empty() || !self.parted.is_empty());

        let io_handle = tokio_handle_ext::AbortOnDropHandle(
            ASYNC.spawn(
                io_writer::IOWriter {
                    file,
                    encoded_row_group_rx,
                    arrow_schema,
                    schema_descriptor: Arc::clone(&schema_descriptor),
                    write_options,
                    encodings: Buffer::clone(&encodings),
                    key_value_metadata,
                    num_leaf_columns,
                    encryption: self.options.encryption.clone(),
                    state_sorting,
                    sorting_keys: Arc::clone(&sorting_keys),
                    parted: self.parted.clone(),
                }
                .run(),
            ),
        );

        let arrow_schema = Arc::clone(&self.row_group_schema);
        let compute_handle = executor::AbortOnDropHandle::new(executor::spawn(
            TaskPriority::High,
            task_metrics.as_deref(),
            row_group_encoder::RowGroupEncoder {
                morsel_rx,
                encoded_row_group_tx,
                arrow_schema,
                schema_descriptor,
                write_options,
                encodings,
                num_leaf_columns,
                detect_sorting,
                sorting_keys,
                task_metrics: task_metrics.clone(),
            }
            .run(),
        ));

        let metrics = task_metrics.as_deref();
        Ok(executor::spawn(TaskPriority::Low, metrics, async move {
            compute_handle.await?;
            io_handle.await.unwrap()?;
            Ok(())
        }))
    }
}
