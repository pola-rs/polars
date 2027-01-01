use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use futures::FutureExt;
use polars_async::executor::{self, TaskMetricAggregator};
use polars_async::primitives::connector;
use polars_core::prelude::ArrowDataType;
use polars_error::{PolarsResult, polars_err};
use polars_io::utils::sync_on_close::SyncOnCloseType;
use polars_utils::index::NonZeroIdxSize;
use polars_utils::pl_str::PlSmallStr;

use crate::nodes::io_sinks::components::sink_morsel::SinkMorsel;
use crate::nodes::io_sinks::components::size::TargetSinkMorselSize;
use crate::nodes::io_sinks::components::writable::WriteTarget;
use crate::utils::tokio_handle_ext;

pub const IPC_RW_RECORD_BATCH_FLAGS_KEY: PlSmallStr =
    PlSmallStr::from_static("polars:statistics:v1");

pub trait FileWriterStarter: Send + Sync + 'static {
    fn writer_name(&self) -> &str;

    /// Hints to the sender how morsels should be sized.
    fn target_sink_morsel_size(&self) -> TargetSinkMorselSize;

    /// The arrow dtype each column of the file schema is converted to, for the sender to cut
    /// morsels whose arrow MAP arrays would overflow; `None` if the writer converts to none.
    fn arrow_dtypes(&self) -> Option<Arc<[ArrowDataType]>>;

    /// Dropping the returned handle stops the writer, and leaves the file unfinished.
    fn start_file_writer(
        &self,
        morsel_rx: connector::Receiver<SinkMorsel>,
        file: FileOpenTaskHandle,
        num_pipelines: NonZeroUsize,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    ) -> PolarsResult<executor::AbortOnDropHandle<PolarsResult<()>>>;
}

/// A writer finishes its file only after this; its input also ends when the query fails.
pub struct FinishSignal(tokio::sync::oneshot::Receiver<()>);

pub struct FinishSender(tokio::sync::oneshot::Sender<()>);

pub fn finish_signal() -> (FinishSender, FinishSignal) {
    let (tx, rx) = tokio::sync::oneshot::channel();
    (FinishSender(tx), FinishSignal(rx))
}

impl FinishSender {
    pub fn send(self) {
        let _ = self.0.send(());
    }
}

impl FinishSignal {
    pub async fn wait(self) -> PolarsResult<()> {
        self.0
            .await
            .map_err(|_| polars_err!(ComputeError: "sink cancelled before its input ended"))
    }
}

/// A batch that is being encoded for a file writer.
///
/// Dropping this does not cancel the encoding. A cancel would block until the running step of it is
/// done, and with that keep the file of a cancelled writer open.
pub struct EncodeHandle<T>(executor::JoinHandle<PolarsResult<T>>);

impl<T> EncodeHandle<T> {
    pub fn new(handle: executor::JoinHandle<PolarsResult<T>>) -> Self {
        Self(handle)
    }

    /// Waits until the batch is encoded. A cancelled writer stops here, so it does not write a
    /// batch after it was cancelled.
    pub async fn join(self) -> PolarsResult<T> {
        let batch = self.0.await?;
        tokio::task::yield_now().await;
        Ok(batch)
    }
}

pub struct FileOpenTaskHandle {
    handle: tokio_handle_ext::AbortOnDropHandle<PolarsResult<WriteTarget>>,
    sync_on_close: SyncOnCloseType,
    finish: Option<FinishSignal>,
}

impl FileOpenTaskHandle {
    pub fn new(
        handle: tokio_handle_ext::AbortOnDropHandle<PolarsResult<WriteTarget>>,
        sync_on_close: SyncOnCloseType,
        finish: FinishSignal,
    ) -> Self {
        Self {
            handle,
            sync_on_close,
            finish: Some(finish),
        }
    }
}

impl std::future::Future for FileOpenTaskHandle {
    type Output = PolarsResult<(WriteTarget, SyncOnCloseType, FinishSignal)>;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        use std::task::Poll;

        let file: Result<_, tokio::task::JoinError> = futures::ready!(self.handle.poll_unpin(cx));
        let file: PolarsResult<WriteTarget> = file.unwrap();

        let finish = self.finish.take().unwrap();

        Poll::Ready(file.map(|file| (file, self.sync_on_close, finish)))
    }
}

/// Load ideal morsel size configuration from environment variables.
pub(super) fn ideal_sink_morsel_size_env() -> (Option<NonZeroIdxSize>, Option<NonZeroU64>) {
    let num_rows = std::env::var("POLARS_IDEAL_SINK_MORSEL_SIZE_ROWS")
        .map(|x| {
            x.parse::<NonZeroIdxSize>().ok().unwrap_or_else(|| {
                panic!("invalid value for POLARS_IDEAL_SINK_MORSEL_SIZE_ROWS: {x}")
            })
        })
        .ok();

    let num_bytes = std::env::var("POLARS_IDEAL_SINK_MORSEL_SIZE_BYTES")
        .map(|x| {
            x.parse::<NonZeroU64>().ok().unwrap_or_else(|| {
                panic!("invalid value for POLARS_IDEAL_SINK_MORSEL_SIZE_BYTES: {x}")
            })
        })
        .ok();

    (
        num_rows,
        num_bytes.or(num_rows.is_some().then_some(NonZeroU64::MAX)),
    )
}
