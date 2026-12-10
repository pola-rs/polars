use std::sync::Arc;

use futures::StreamExt;
use futures::stream::FuturesUnordered;
use polars_async::executor::{self, AbortOnDropHandle, TaskMetricAggregator, TaskPriority};
use polars_error::{PolarsError, PolarsResult};
use tokio::sync::mpsc;

use crate::morsel::Morsel;
use crate::nodes::io_sources::multi_scan::components::bridge::BridgeRecvPort;
use crate::nodes::io_sources::multi_scan::pipeline::models::StartedReaderOutput;
use crate::nodes::io_sources::multi_scan::pipeline::tasks::post_apply_extra_ops::{
    PostApplyExtraOps, apply_ops,
};

enum PostItem {
    /// Post work of one morsel.
    Spawned(AbortOnDropHandle<PolarsResult<Morsel>>),
    /// A morsel of a file without row-level work (ordered scans only).
    Ready(Morsel),
}

/// One bounded channel of post tasks per scan. The emitter sends their morsels on in order
/// (ordered scans) or as they finish (unordered scans).
pub(super) struct PostQueue {
    sender: PostSender,
    emitter: AbortOnDropHandle<PolarsResult<()>>,
    emitter_ended: bool,
}

#[derive(Clone)]
pub(super) struct PostSender {
    tx: mpsc::Sender<PostItem>,
    task_metrics: Option<Arc<TaskMetricAggregator>>,
}

/// The queue capacity of a scan.
pub(in super::super) fn post_queue_capacity(num_pipelines: usize, ordered: bool) -> usize {
    if ordered {
        // Morsels leave in order: extra room keeps workers busy behind a slow morsel.
        2 * num_pipelines
    } else {
        // A larger queue delays files that open later.
        num_pipelines
    }
}

impl PostQueue {
    /// A queue for an ordered scan and the bridge port it emits into.
    pub(super) fn ordered(
        capacity: usize,
        verbose: bool,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    ) -> (Self, BridgeRecvPort) {
        if verbose {
            eprintln!("[PostQueue]: ordered (capacity: {capacity})");
        }
        let (tx, rx) = mpsc::channel(capacity);
        let (out, out_rx) = mpsc::channel(1);
        let emitter = executor::spawn(
            TaskPriority::High,
            task_metrics.as_deref(),
            emit_in_order(rx, out),
        );
        let queue = Self::new(tx, emitter, task_metrics);
        (queue, BridgeRecvPort::Merged { rx: out_rx })
    }

    /// A queue for an unordered scan, emitting into `out`.
    pub(super) fn unordered(
        capacity: usize,
        out: mpsc::Sender<Morsel>,
        verbose: bool,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    ) -> Self {
        if verbose {
            eprintln!("[PostQueue]: unordered (capacity: {capacity})");
        }
        let (tx, rx) = mpsc::channel(1);
        let emitter = executor::spawn(
            TaskPriority::High,
            task_metrics.as_deref(),
            emit_unordered(rx, out, capacity),
        );
        Self::new(tx, emitter, task_metrics)
    }

    fn new(
        tx: mpsc::Sender<PostItem>,
        emitter: executor::JoinHandle<PolarsResult<()>>,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    ) -> Self {
        Self {
            sender: PostSender { tx, task_metrics },
            emitter: AbortOnDropHandle::new(emitter),
            emitter_ended: false,
        }
    }

    pub(super) fn into_parts(self) -> (PostSender, AbortOnDropHandle<PolarsResult<()>>) {
        (self.sender, self.emitter)
    }

    /// Sends one file of an ordered scan and joins its reader. Returns false if the bridge disconnects.
    pub(super) async fn run_file(
        &mut self,
        output: StartedReaderOutput,
        reader_handle: AbortOnDropHandle<PolarsResult<()>>,
    ) -> PolarsResult<bool> {
        let sent = match output {
            StartedReaderOutput::Bridge { bridge_recv_port } => {
                self.sender.send_port(bridge_recv_port).await
            },
            StartedReaderOutput::PostWork(stage) => self.sender.send_file(stage).await,
        };
        if !sent {
            return self.stopped().await;
        }
        let Some(result) = self.wait(reader_handle).await? else {
            return Ok(false);
        };
        result?;
        Ok(true)
    }

    pub(super) async fn finish(self) -> PolarsResult<()> {
        let Self {
            sender, emitter, ..
        } = self;
        drop(sender);
        emitter.await
    }

    /// Give earlier morsels a chance to emit or report their own error first.
    pub(super) async fn first_error(self, err: PolarsError) -> PolarsError {
        if self.emitter_ended {
            return err;
        }
        self.finish().await.err().unwrap_or(err)
    }

    /// Stop using the queue if the emitter fails or the bridge disconnects (`Ok(None)`).
    pub(super) async fn wait<T>(
        &mut self,
        fut: impl Future<Output = T>,
    ) -> PolarsResult<Option<T>> {
        if self.emitter_ended {
            return Ok(None);
        }
        tokio::select! {
            biased;
            result = &mut self.emitter => {
                self.emitter_ended = true;
                result.map(|()| None)
            },
            v = fut => Ok(Some(v)),
        }
    }

    /// The emitter's result once a send failed.
    async fn stopped(&mut self) -> PolarsResult<bool> {
        self.wait(std::future::pending::<()>()).await.map(|_| false)
    }
}

impl PostSender {
    /// Spawns the post work of each morsel of a file. Returns false if the queue is gone.
    pub(super) async fn send_file(&self, stage: PostApplyExtraOps) -> bool {
        let ops_applier = stage.ops_applier.clone();
        let (mut morsels, log) = stage.into_morsels();

        loop {
            let next = tokio::select! {
                biased;
                _ = self.tx.closed() => return false,
                next = morsels.next() => next,
            };
            // At the end of the file or the pre-slice. Dropping `morsels` stops the reader.
            let Some((mut morsel, row_offset)) = next else {
                return true;
            };
            // Reserve first, so a full queue also holds back the work.
            let Ok(permit) = self.tx.reserve().await else {
                return false;
            };
            let ops_applier = ops_applier.clone();
            let log = log.clone();
            let task = executor::spawn(
                TaskPriority::Low,
                self.task_metrics.as_deref(),
                async move {
                    apply_ops(&ops_applier, &mut morsel, row_offset, log.as_deref()).await?;
                    Ok(morsel)
                },
            );
            permit.send(PostItem::Spawned(AbortOnDropHandle::new(task)));
        }
    }

    /// Sends each morsel of a file without row-level work. Returns false if the queue is gone.
    async fn send_port(&self, mut port: BridgeRecvPort) -> bool {
        loop {
            let recv = tokio::select! {
                biased;
                _ = self.tx.closed() => return false,
                recv = port.recv() => recv,
            };
            let Ok(morsel) = recv else {
                return true;
            };
            if self.tx.send(PostItem::Ready(morsel)).await.is_err() {
                return false;
            }
        }
    }
}

async fn emit_in_order(
    mut rx: mpsc::Receiver<PostItem>,
    out: mpsc::Sender<Morsel>,
) -> PolarsResult<()> {
    loop {
        let item = tokio::select! {
            biased;
            _ = out.closed() => return Ok(()),
            item = rx.recv() => item,
        };
        let morsel = match item {
            None => return Ok(()),
            Some(PostItem::Ready(morsel)) => morsel,
            Some(PostItem::Spawned(handle)) => tokio::select! {
                biased;
                _ = out.closed() => return Ok(()),
                morsel = handle => morsel?,
            },
        };
        if out.send(morsel).await.is_err() {
            return Ok(());
        }
    }
}

async fn emit_unordered(
    mut rx: mpsc::Receiver<PostItem>,
    out: mpsc::Sender<Morsel>,
    capacity: usize,
) -> PolarsResult<()> {
    let mut running = FuturesUnordered::new();
    let mut rx_done = false;
    while !(rx_done && running.is_empty()) {
        tokio::select! {
            biased;
            _ = out.closed() => return Ok(()),
            Some(morsel) = running.next(), if !running.is_empty() => {
                if out.send(morsel?).await.is_err() {
                    return Ok(());
                }
            },
            item = rx.recv(), if !rx_done && running.len() < capacity => match item {
                Some(PostItem::Spawned(handle)) => running.push(handle),
                Some(PostItem::Ready(_)) => unreachable!(),
                None => rx_done = true,
            },
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use futures::FutureExt;
    use polars_async::ASYNC;
    use polars_core::prelude::DataFrame;

    use super::*;
    use crate::morsel::{MorselSeq, SourceToken};

    fn done_task(seq: u64) -> PostItem {
        let morsel =
            Morsel::new_unregistered(DataFrame::empty(), MorselSeq::new(seq), SourceToken::new());
        let task = executor::spawn(TaskPriority::Low, None, async move { Ok(morsel) });
        PostItem::Spawned(AbortOnDropHandle::new(task))
    }

    #[test]
    fn full_output_keeps_queued_tasks_bounded() {
        ASYNC.block_on(async {
            tokio::time::timeout(Duration::from_secs(10), async {
                let (queue, mut output) = PostQueue::ordered(2, false, None);
                let tx = queue.sender.tx.clone();
                // One morsel in the output channel, one in the emitter, two queued.
                for seq in 0..4 {
                    tx.reserve().await.unwrap().send(done_task(seq));
                }
                assert!(tx.reserve().now_or_never().is_none());
                assert!(output.recv().await.is_ok());
                tx.reserve().await.unwrap().send(done_task(4));
                assert!(tx.reserve().now_or_never().is_none());
                drop((tx, output));
                queue.finish().await.unwrap();
            })
            .await
            .unwrap();
        });
    }
}
