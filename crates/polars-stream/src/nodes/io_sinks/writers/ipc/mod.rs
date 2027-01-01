use std::num::NonZeroU64;
use std::sync::Arc;

use polars_async::executor::{self, TaskMetricAggregator, TaskPriority};
use polars_async::primitives::connector;
use polars_async::primitives::wait_group::{WaitGroup, WaitToken};
use polars_buffer::Buffer;
use polars_core::prelude::ArrowDataType;
use polars_core::runtime::ASYNC;
use polars_core::schema::Schema;
use polars_core::utils::polars_arrow::io::ipc::write::WriteOptions;
use polars_error::{PolarsResult, polars_bail, polars_ensure};
use polars_io::ipc::IpcWriterOptions;
use polars_io::ipc::pl_ipc_metadata::PlIpcBatchStatistics;
use polars_io::utils::bytes_bufferer::BytesBuffererConfig;
use polars_utils::IdxSize;
use polars_utils::index::NonZeroIdxSize;
use polars_utils::pl_str::PlSmallStr;

use crate::nodes::io_sinks::components::sink_morsel::{SinkMorsel, SinkMorselPermit};
use crate::nodes::io_sinks::components::size::{SplitMode, TargetSinkMorselSize};
use crate::nodes::io_sinks::writers::interface::{
    EncodeHandle, FileOpenTaskHandle, FileWriterStarter, ideal_sink_morsel_size_env,
};
use crate::nodes::io_sinks::writers::ipc::initialization::{
    build_ipc_write_components, ipc_arrow_field,
};
use crate::utils::tokio_handle_ext;

mod initialization;
mod io_writer;
mod record_batch_encoder;

pub struct IpcWriterStarter {
    pub options: Arc<IpcWriterOptions>,
    pub schema: Arc<Schema>,
    pub record_batch_size: Option<IdxSize>,
    pub bytes_bufferer_config: BytesBuffererConfig,
    /// Whether the footer stores the minimum, maximum and null count of every record batch, for
    /// each column of `schema`.
    footer_statistics_columns: Arc<[bool]>,
}

impl IpcWriterStarter {
    /// `footer_statistics_columns` are the columns whose minimum, maximum and null count the
    /// footer stores for every record batch. Fails if one is not in `schema`, or has a dtype
    /// that [`PlIpcBatchStatistics::supports_dtype`] rejects.
    pub fn try_new(
        options: IpcWriterOptions,
        schema: Arc<Schema>,
        bytes_bufferer_config: BytesBuffererConfig,
        footer_statistics_columns: &[PlSmallStr],
    ) -> PolarsResult<Self> {
        let mut mask = vec![false; schema.len()];
        for name in footer_statistics_columns {
            let Some((idx, _, dtype)) = schema.get_full(name) else {
                polars_bail!(ColumnNotFound: "footer statistics column '{name}' is not in the schema");
            };
            polars_ensure!(
                PlIpcBatchStatistics::supports_dtype(dtype),
                InvalidOperation: "IPC footer statistics are not supported for column '{name}' of type {dtype}"
            );
            mask[idx] = true;
        }

        Ok(Self {
            record_batch_size: options
                .record_batch_size
                .map(|x| IdxSize::try_from(x).unwrap()),
            options: Arc::new(options),
            schema,
            bytes_bufferer_config,
            footer_statistics_columns: mask.into(),
        })
    }
}

pub enum IpcBatchType {
    Dictionary,
    Record,
}

pub struct IpcBatch {
    pub batch_type: IpcBatchType,
    pub num_rows: IdxSize,
    /// The statistics of a record batch, one entry per column that gets footer statistics, in
    /// schema order.
    pub column_statistics: Vec<PlIpcBatchStatistics>,
    pub continuation_bytes: Vec<u8>,
    pub message_bytes: <Vec<Buffer<u8>> as IntoIterator>::IntoIter,
    pub message_num_bytes: usize,
    pub arrow_data_bytes: <Vec<Buffer<u8>> as IntoIterator>::IntoIter,
    pub arrow_data_num_bytes: usize,
    pub morsel_permit: Option<SinkMorselPermit>,
}

impl FileWriterStarter for IpcWriterStarter {
    fn writer_name(&self) -> &str {
        "ipc"
    }

    fn target_sink_morsel_size(&self) -> TargetSinkMorselSize {
        let target_num_bytes_min_rows = const { NonZeroIdxSize::new(16384).unwrap() };

        if let Some(record_batch_size) = self.record_batch_size
            && record_batch_size > 0
        {
            TargetSinkMorselSize {
                target_num_rows: record_batch_size.try_into().unwrap(),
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

    fn arrow_dtypes(&self) -> Option<Arc<[ArrowDataType]>> {
        let compat_level = self.options.compat_level;
        Some(
            self.schema
                .iter_values()
                .map(|dtype| ipc_arrow_field(dtype, compat_level).dtype)
                .collect(),
        )
    }

    fn start_file_writer(
        &self,
        morsel_rx: connector::Receiver<SinkMorsel>,
        file: FileOpenTaskHandle,
        num_pipelines: std::num::NonZeroUsize,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    ) -> PolarsResult<executor::AbortOnDropHandle<PolarsResult<()>>> {
        let file_schema = Arc::clone(&self.schema);
        let options = Arc::clone(&self.options);
        let compression = self.options.compression.map(|x| x.into());

        // Note. Environment variable is unstable.
        let write_statistics_flags = self.options.record_batch_statistics;
        let footer_statistics_columns = Arc::clone(&self.footer_statistics_columns);
        let write_custom_pl_metadata =
            write_statistics_flags || footer_statistics_columns.iter().any(|&named| named);
        let bytes_bufferer_config = self.bytes_bufferer_config.clone();

        let finish_record_batch_write_wg = WaitGroup::default();
        let encoder_task_metrics = task_metrics.clone();

        let handle = executor::spawn(TaskPriority::High, task_metrics.as_deref(), async move {
            let (ipc_batch_tx, ipc_batch_rx) = tokio::sync::mpsc::channel::<(
                EncodeHandle<IpcBatch>,
                Option<WaitToken>,
            )>(num_pipelines.get());

            let (arrow_converters, ipc_fields, dictionary_id_offsets) =
                build_ipc_write_components(file_schema.as_ref(), options.compat_level);

            let compat_level = options.compat_level;

            let io_handle = tokio_handle_ext::AbortOnDropHandle(
                ASYNC.spawn(
                    io_writer::IOWriter {
                        file,
                        ipc_batch_rx,
                        options,
                        schema: file_schema,
                        ipc_fields,
                        write_custom_pl_metadata,
                        footer_statistics_columns: Arc::clone(&footer_statistics_columns),
                    }
                    .run(),
                ),
            );

            let record_batch_encoder_handle = executor::AbortOnDropHandle::new(executor::spawn(
                TaskPriority::High,
                encoder_task_metrics.as_deref(),
                record_batch_encoder::RecordBatchEncoder {
                    morsel_rx,
                    ipc_batch_tx,
                    arrow_converters,
                    compat_level,
                    dictionary_id_offsets,
                    write_options: WriteOptions { compression },
                    write_statistics_flags,
                    footer_statistics_columns,
                    bytes_bufferer_config,
                    finish_record_batch_write_wg,
                    task_metrics: encoder_task_metrics.clone(),
                }
                .run(),
            ));

            record_batch_encoder_handle.await?;
            io_handle.await.unwrap()?;
            Ok(())
        });

        Ok(executor::AbortOnDropHandle::new(handle))
    }
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::num::NonZeroUsize;
    use std::path::Path;

    use polars_arrow::io::ipc::read::read_file_metadata;
    use polars_core::prelude::*;
    use polars_core::series::IsSorted;
    use polars_io::ipc::pl_ipc_metadata::{PlIpcMetadata, PlIpcValue};
    use polars_io::utils::file::Writable;
    use polars_io::utils::sync_on_close::SyncOnCloseType;
    use tokio::sync::Semaphore;

    use super::*;
    use crate::nodes::io_sinks::components::writable::WriteTarget;
    use crate::nodes::io_sinks::writers::interface::finish_signal;

    fn bytes_bufferer_config() -> BytesBuffererConfig {
        BytesBuffererConfig {
            target_size: NonZeroUsize::new(1 << 16).unwrap()..=NonZeroUsize::MAX,
            copy_buffer_reserve_size: NonZeroUsize::new(1 << 16).unwrap()..=NonZeroUsize::MAX,
        }
    }

    fn try_starter(
        schema: &Schema,
        record_batch_statistics: bool,
        footer_statistics_columns: &[&str],
    ) -> PolarsResult<IpcWriterStarter> {
        let options = IpcWriterOptions {
            record_batch_statistics,
            ..Default::default()
        };
        let footer_statistics_columns: Vec<PlSmallStr> = footer_statistics_columns
            .iter()
            .map(|&c| c.into())
            .collect();
        IpcWriterStarter::try_new(
            options,
            Arc::new(schema.clone()),
            bytes_bufferer_config(),
            &footer_statistics_columns,
        )
    }

    /// Writes `morsels` with `starter` to an IPC file at `path`, one record batch per morsel.
    fn write(starter: &IpcWriterStarter, morsels: Vec<DataFrame>, path: &Path) -> PolarsResult<()> {
        let file = File::create(path).unwrap();
        let open_token = WaitGroup::default().token();
        let open =
            tokio_handle_ext::AbortOnDropHandle(ASYNC.spawn(async move {
                Ok(WriteTarget::new(Writable::Local(file), None, open_token))
            }));
        let (finish_tx, finish) = finish_signal();
        let file = FileOpenTaskHandle::new(open, SyncOnCloseType::None, finish);
        let (mut morsel_tx, morsel_rx) = connector::connector();
        let writer =
            starter.start_file_writer(morsel_rx, file, NonZeroUsize::new(2).unwrap(), None)?;

        let permits = Arc::new(Semaphore::new(morsels.len()));
        ASYNC.block_on(async move {
            for df in morsels {
                let permit = permits.clone().acquire_owned().await.unwrap();
                if morsel_tx.send(SinkMorsel::new(df, permit)).await.is_err() {
                    break;
                }
            }
            drop(morsel_tx);
            finish_tx.send();
            writer.await
        })
    }

    fn footer_metadata(path: &Path) -> PlIpcMetadata {
        let metadata = read_file_metadata(&mut File::open(path).unwrap()).unwrap();
        PlIpcMetadata::from_ipc_footer(&metadata).unwrap()
    }

    #[test]
    fn ipc_writer_footer_statistics_named_columns_only() {
        // `s` has its sorted flag set, which the `record_batch_statistics` option writes. Only
        // the named column `c` gets footer statistics, with the option on or off.
        let morsel = |s: &[i64], c: &[i64]| {
            let mut s = Series::new("s".into(), s);
            s.set_sorted_flag(IsSorted::Ascending);
            DataFrame::new_infer_height(vec![s.into(), Column::new("c".into(), c)]).unwrap()
        };
        let morsels = vec![morsel(&[0, 1, 2], &[3, 1, 2]), morsel(&[3, 4], &[9, 7])];
        let schema = morsels[0].schema().as_ref().clone();

        for record_batch_statistics in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let path = dir.path().join("0.ipc");
            let starter = try_starter(&schema, record_batch_statistics, &["c"]).unwrap();
            write(&starter, morsels.clone(), &path).unwrap();

            let md = footer_metadata(&path);
            assert_eq!(md.record_batch_cum_len, [3, 5]);
            let [c] = &md.column_statistics[..] else {
                panic!("expected statistics of `c` only: {md:?}");
            };
            assert_eq!(c.name(), "c");
            let int = |v| Some(PlIpcValue::Int(v));
            assert_eq!(c.min(), [int(1), int(7)]);
            assert_eq!(c.max(), [int(3), int(9)]);
            assert_eq!(c.null_count(), [Some(0), Some(0)]);
        }
    }

    #[test]
    fn ipc_writer_statistics_all_null_batch() {
        let morsels = vec![
            df!("c" => [None::<i32>, None]).unwrap(),
            df!("c" => [Some(4), None, Some(2)]).unwrap(),
        ];
        let schema = morsels[0].schema().as_ref().clone();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("0.ipc");
        write(
            &try_starter(&schema, false, &["c"]).unwrap(),
            morsels,
            &path,
        )
        .unwrap();

        let md = footer_metadata(&path);
        let c = &md.column_statistics[0];
        assert_eq!(c.min(), [None, Some(PlIpcValue::Int(2))]);
        assert_eq!(c.max(), [None, Some(PlIpcValue::Int(4))]);
        assert_eq!(c.null_count(), [Some(2), Some(1)]);
    }

    #[cfg(all(feature = "dtype-date", feature = "dtype-datetime"))]
    #[test]
    fn ipc_writer_statistics_temporal_roundtrip() {
        // A sorted Date column and a sorted Datetime column with a time zone, in two batches.
        let tz = TimeZone::opt_try_new(Some("Europe/Amsterdam")).unwrap();
        let datetime = DataType::Datetime(TimeUnit::Milliseconds, tz.clone());
        let morsel = |days: &[i32], ms: &[i64]| {
            let d = Series::new("d".into(), days).cast(&DataType::Date).unwrap();
            let t = Series::new("t".into(), ms).cast(&datetime).unwrap();
            DataFrame::new_infer_height(vec![d.into(), t.into()]).unwrap()
        };
        let morsels = vec![
            morsel(&[0, 1, 2], &[10, 20, 30]),
            morsel(&[3, 4], &[40, 50]),
        ];
        let schema = morsels[0].schema().as_ref().clone();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("0.ipc");
        write(
            &try_starter(&schema, false, &["d", "t"]).unwrap(),
            morsels,
            &path,
        )
        .unwrap();

        let md = footer_metadata(&path);
        let [d, t] = &md.column_statistics[..] else {
            panic!("expected statistics of `d` and `t`: {md:?}");
        };
        // The footer holds the physical values: days and milliseconds since the epoch.
        let int = |v| Some(PlIpcValue::Int(v));
        assert_eq!(
            (d.min(), d.max()),
            (&[int(0), int(3)][..], &[int(2), int(4)][..])
        );
        assert_eq!(
            (t.min(), t.max()),
            (&[int(10), int(40)][..], &[int(30), int(50)][..])
        );

        // The reader gets the dtype, time unit and time zone back from the file schema.
        let [min, max, _] = d.to_columns(&DataType::Date).unwrap();
        assert_eq!(
            min,
            Series::new("".into(), [0i32, 3])
                .cast(&DataType::Date)
                .unwrap()
                .into()
        );
        assert_eq!(
            max,
            Series::new("".into(), [2i32, 4])
                .cast(&DataType::Date)
                .unwrap()
                .into()
        );
        let [min, _, _] = t.to_columns(&datetime).unwrap();
        assert_eq!(
            min,
            Series::new("".into(), [10i64, 40])
                .cast(&datetime)
                .unwrap()
                .into()
        );
    }

    #[test]
    fn ipc_writer_statistics_missing_column_error() {
        let schema = Schema::from_iter([Field::new("c".into(), DataType::Int64)]);
        let err = try_starter(&schema, false, &["missing"]).err().unwrap();
        assert!(matches!(err, PolarsError::ColumnNotFound(_)), "{err}");
    }

    #[test]
    fn ipc_writer_statistics_unsupported_dtype_error() {
        let schema = Schema::from_iter([
            Field::new("s".into(), DataType::String),
            Field::new("f".into(), DataType::Float64),
        ]);
        for name in ["s", "f"] {
            let err = try_starter(&schema, false, &[name]).err().unwrap();
            assert!(
                matches!(err, PolarsError::InvalidOperation(_)),
                "{name}: {err}"
            );
        }
    }
}
