use std::num::NonZeroU64;
use std::sync::Arc;

use polars_async::executor::{self, TaskMetricAggregator, TaskPriority};
use polars_async::primitives::connector;
use polars_core::config;
use polars_core::prelude::{ArrowDataType, CompatLevel};
use polars_core::runtime::ASYNC;
use polars_core::schema::Schema;
use polars_error::PolarsResult;
use polars_io::ndjson::NDJsonWriterOptions;
use polars_utils::index::NonZeroIdxSize;

use crate::nodes::io_sinks::components::sink_morsel::{SinkMorsel, SinkMorselPermit};
use crate::nodes::io_sinks::components::size::{
    NonZeroRowCountAndSize, SplitMode, TargetSinkMorselSize,
};
use crate::nodes::io_sinks::writers::interface::{
    EncodeHandle, FileOpenTaskHandle, FileWriterStarter, ideal_sink_morsel_size_env,
};
use crate::utils::tokio_handle_ext;

mod io_writer;
mod morsel_serializer;

pub struct NDJsonWriterStarter {
    pub options: NDJsonWriterOptions,
    pub schema: Arc<Schema>,
    pub initialized_state: std::sync::Mutex<Option<InitializedState>>,
}

#[derive(Clone)]
pub struct InitializedState {
    pub ideal_morsel_size: NonZeroRowCountAndSize,
    pub base_allocation_size: usize,
}

impl NDJsonWriterStarter {
    fn initialized_state(&self) -> InitializedState {
        let mut initialized_state = self.initialized_state.lock().unwrap();

        if initialized_state.is_none() {
            let (env_num_rows, env_num_bytes) = ideal_sink_morsel_size_env();

            let ideal_morsel_size = NonZeroRowCountAndSize {
                num_rows: env_num_rows.unwrap_or(const { NonZeroIdxSize::new(25 * 1024).unwrap() }),
                num_bytes: env_num_bytes
                    .unwrap_or(const { NonZeroU64::new(8 * 1024 * 1024).unwrap() }),
            };

            let serialized_row_size_estimate = u64::saturating_mul(self.schema.len() as _, 50);

            let base_allocation_size: usize = u64::min(
                64 * 1024 * 1024,
                u64::min(
                    ideal_morsel_size.num_bytes.get().saturating_mul(3),
                    u64::saturating_mul(
                        serialized_row_size_estimate,
                        ideal_morsel_size.num_rows.get() as _,
                    ),
                ),
            ) as _;

            if config::verbose() {
                eprintln!("[NDJsonWriterStarter]: base_allocation_size: {base_allocation_size}")
            }

            *initialized_state = Some(InitializedState {
                ideal_morsel_size,
                base_allocation_size,
            })
        }

        initialized_state.clone().unwrap()
    }
}

impl FileWriterStarter for NDJsonWriterStarter {
    fn writer_name(&self) -> &str {
        "ndjson"
    }

    fn target_sink_morsel_size(&self) -> TargetSinkMorselSize {
        let ideal_morsel_size = self.initialized_state().ideal_morsel_size;

        TargetSinkMorselSize {
            target_num_rows: ideal_morsel_size.num_rows,
            target_num_bytes: ideal_morsel_size.num_bytes,
            target_num_bytes_min_rows: const { NonZeroIdxSize::new(256).unwrap() },
            target_num_rows_mode: SplitMode::Approximate,
        }
    }

    fn arrow_dtypes(&self) -> Option<Arc<[ArrowDataType]>> {
        Some(
            self.schema
                .iter_values()
                .map(|dtype| dtype.to_arrow(CompatLevel::newest()))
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
        let (filled_serializer_tx, filled_serializer_rx) = tokio::sync::mpsc::channel::<(
            EncodeHandle<morsel_serializer::MorselSerializer>,
            SinkMorselPermit,
        )>(num_pipelines.get());

        let max_serializers = num_pipelines.get();
        let (reuse_serializer_tx, reuse_serializer_rx) =
            tokio::sync::mpsc::channel::<morsel_serializer::MorselSerializer>(max_serializers);

        let io_handle = tokio_handle_ext::AbortOnDropHandle(
            ASYNC.spawn(
                io_writer::IOWriter {
                    file,
                    filled_serializer_rx,
                    reuse_serializer_tx,
                    options: self.options,
                }
                .run(),
            ),
        );

        let base_allocation_size = self.initialized_state().base_allocation_size;

        let serializer_handle = executor::spawn(
            TaskPriority::High,
            task_metrics.as_deref(),
            morsel_serializer::MorselSerializerPipeline {
                morsel_rx,
                filled_serializer_tx,
                reuse_serializer_rx,
                max_serializers,
                base_allocation_size,
                task_metrics: task_metrics.clone(),
            }
            .run(),
        );

        let metrics = task_metrics.as_deref();
        Ok(executor::AbortOnDropHandle::new(executor::spawn(
            TaskPriority::Low,
            metrics,
            async move {
                io_handle.await.unwrap()?;
                serializer_handle.await;
                Ok(())
            },
        )))
    }
}
