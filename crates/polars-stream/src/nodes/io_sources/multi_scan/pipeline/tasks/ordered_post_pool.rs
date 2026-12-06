use std::sync::Arc;

use polars_async::executor::{self, AbortOnDropHandle, TaskMetricAggregator, TaskPriority};
use polars_error::{PolarsError, PolarsResult};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};

use crate::morsel::Morsel;
use crate::nodes::io_sources::multi_scan::components::bridge::BridgeRecvPort;
use crate::nodes::io_sources::multi_scan::pipeline::models::StartedReaderOutput;
use crate::nodes::io_sources::multi_scan::pipeline::tasks::post_apply_extra_ops::apply_ops;

/// Limit how far a file that needs no post-processing can read ahead.
const READY_PER_FILE: usize = 2;

/// Workers process morsels in parallel. The emitter forwards them in submission order.
pub(super) struct OrderedPostPool {
    items_tx: mpsc::UnboundedSender<Item>,
    emitter: AbortOnDropHandle<PolarsResult<()>>,
    emitter_ended: bool,
    /// Released after the emitter sends the morsel to the bridge.
    held: Arc<Semaphore>,
    /// Released when the worker finishes.
    running: Arc<Semaphore>,
    max_held: usize,
    peak_held: usize,
    verbose: bool,
    task_metrics: Option<Arc<TaskMetricAggregator>>,
}

struct Item {
    morsel: ItemMorsel,
    held: OwnedSemaphorePermit,
    ready: Option<OwnedSemaphorePermit>,
}

enum ItemMorsel {
    Ready(Morsel),
    Task(AbortOnDropHandle<PolarsResult<Morsel>>),
}

impl OrderedPostPool {
    pub(super) fn new(
        num_pipelines: usize,
        verbose: bool,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    ) -> (Self, BridgeRecvPort) {
        let max_running = num_pipelines + 2;
        let max_held = (2 * num_pipelines).max(max_running);

        let (items_tx, mut items_rx) = mpsc::unbounded_channel::<Item>();
        let (morsel_tx, morsel_rx) = mpsc::channel(1);

        let emitter = executor::spawn(TaskPriority::High, task_metrics.as_deref(), async move {
            loop {
                let Item {
                    morsel,
                    held,
                    ready,
                } = tokio::select! {
                    biased;
                    _ = morsel_tx.closed() => return Ok(()),
                    item = items_rx.recv() => match item {
                        Some(item) => item,
                        None => return Ok(()),
                    },
                };
                let morsel = match morsel {
                    ItemMorsel::Ready(morsel) => morsel,
                    ItemMorsel::Task(handle) => tokio::select! {
                        biased;
                        _ = morsel_tx.closed() => return Ok(()),
                        morsel = handle => morsel?,
                    },
                };
                if morsel_tx.send(morsel).await.is_err() {
                    return Ok(());
                }
                drop((held, ready));
            }
        });

        if verbose {
            eprintln!(
                "[OrderedPostPool]: started (max_running: {max_running}, max_held: {max_held})"
            );
        }

        let pool = Self {
            items_tx,
            emitter: AbortOnDropHandle::new(emitter),
            emitter_ended: false,
            held: Arc::new(Semaphore::new(max_held)),
            running: Arc::new(Semaphore::new(max_running)),
            max_held,
            peak_held: 0,
            verbose,
            task_metrics,
        };
        (pool, BridgeRecvPort::Merged { rx: morsel_rx })
    }

    /// Returns false if the bridge disconnects.
    pub(super) async fn run_file(
        &mut self,
        output: StartedReaderOutput,
        reader_handle: AbortOnDropHandle<PolarsResult<()>>,
    ) -> PolarsResult<bool> {
        let mut log = None;

        match output {
            StartedReaderOutput::Bridge {
                mut bridge_recv_port,
                post_apply_pipeline_handle,
            } => {
                assert!(post_apply_pipeline_handle.is_none());
                let ready_this_file = Arc::new(Semaphore::new(READY_PER_FILE));

                loop {
                    let Some(recv) = self.wait(bridge_recv_port.recv()).await? else {
                        return Ok(false);
                    };
                    let Ok(morsel) = recv else {
                        break;
                    };
                    let Some(ready) = self.acquire(&ready_this_file).await? else {
                        return Ok(false);
                    };
                    let Some(held) = self.acquire_held().await? else {
                        return Ok(false);
                    };
                    self.push(Item {
                        morsel: ItemMorsel::Ready(morsel),
                        held,
                        ready: Some(ready),
                    });
                }
            },

            StartedReaderOutput::Pool(stage) => {
                let ops_applier = stage.ops_applier.clone();
                let (mut morsels, file_log) = stage.into_morsels();

                loop {
                    let Some(next) = self.wait(morsels.next()).await? else {
                        return Ok(false);
                    };
                    let Some((mut morsel, row_offset)) = next else {
                        break;
                    };
                    let Some(held) = self.acquire_held().await? else {
                        return Ok(false);
                    };
                    let running = self.running.clone();
                    let Some(running) = self.acquire(&running).await? else {
                        return Ok(false);
                    };

                    let ops_applier = ops_applier.clone();
                    let file_log = file_log.clone();
                    let task = executor::spawn(
                        TaskPriority::Low,
                        self.task_metrics.as_deref(),
                        async move {
                            let _running = running;
                            apply_ops(&ops_applier, &mut morsel, row_offset, file_log.as_deref())
                                .await?;
                            Ok(morsel)
                        },
                    );
                    self.push(Item {
                        morsel: ItemMorsel::Task(AbortOnDropHandle::new(task)),
                        held,
                        ready: None,
                    });
                }

                // Stops a reader whose rows are past the pre-slice.
                drop(morsels);
                log = file_log;
            },
        }

        let Some(result) = self.wait(reader_handle).await? else {
            return Ok(false);
        };
        result?;
        drop(log);
        Ok(true)
    }

    pub(super) async fn finish(self) -> PolarsResult<()> {
        let Self {
            items_tx,
            emitter,
            max_held,
            peak_held,
            verbose,
            ..
        } = self;
        drop(items_tx);
        emitter.await?;
        if verbose {
            eprintln!("[OrderedPostPool]: done (peak_held: {peak_held}, max_held: {max_held})");
        }
        Ok(())
    }

    /// Give earlier morsels a chance to emit or report their own error first.
    pub(super) async fn first_error(self, err: PolarsError) -> PolarsError {
        if self.emitter_ended {
            return err;
        }
        drop(self.items_tx);
        self.emitter.await.err().unwrap_or(err)
    }

    /// Stop using the pool if the emitter fails or the bridge disconnects (`Ok(None)`).
    pub(super) async fn wait<T>(
        &mut self,
        fut: impl Future<Output = T>,
    ) -> PolarsResult<Option<T>> {
        tokio::select! {
            biased;
            result = &mut self.emitter => {
                self.emitter_ended = true;
                result.map(|()| None)
            },
            v = fut => Ok(Some(v)),
        }
    }

    async fn acquire(
        &mut self,
        semaphore: &Arc<Semaphore>,
    ) -> PolarsResult<Option<OwnedSemaphorePermit>> {
        let permit = self.wait(semaphore.clone().acquire_owned()).await?;
        Ok(permit.map(|permit| permit.unwrap()))
    }

    async fn acquire_held(&mut self) -> PolarsResult<Option<OwnedSemaphorePermit>> {
        let held = self.held.clone();
        let permit = self.acquire(&held).await?;
        self.peak_held = self
            .peak_held
            .max(self.max_held - self.held.available_permits());
        Ok(permit)
    }

    fn push(&mut self, item: Item) {
        // The next wait observes the emitter's exit if this send fails.
        let _ = self.items_tx.send(item);
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use futures::FutureExt;
    use polars_async::ASYNC;
    use polars_core::prelude::DataFrame;

    use super::*;
    use crate::morsel::{MorselSeq, SourceToken};

    #[test]
    fn full_output_keeps_queued_morsels_bounded() {
        ASYNC.block_on(async {
            tokio::time::timeout(Duration::from_secs(10), async {
                let (mut pool, mut output) = OrderedPostPool::new(1, false, None);
                let bound = 3;
                for seq in 0..=bound {
                    let held = pool.acquire_held().await.unwrap().unwrap();
                    pool.push(Item {
                        morsel: ItemMorsel::Ready(Morsel::new_unregistered(
                            DataFrame::empty(),
                            MorselSeq::new(seq),
                            SourceToken::new(),
                        )),
                        held,
                        ready: None,
                    });
                }
                // One morsel is in the output channel and the pool still holds three.
                assert!(pool.acquire_held().now_or_never().is_none());
                assert!(output.recv().await.is_ok());
                let _permit = pool.acquire_held().await.unwrap().unwrap();
                assert!(pool.acquire_held().now_or_never().is_none());
                drop(output);
                pool.finish().await.unwrap();
            })
            .await
            .unwrap();
        });
    }

    #[test]
    #[should_panic(expected = "ordered post worker panic")]
    fn emitter_propagates_worker_panic() {
        ASYNC.block_on(async {
            let (mut pool, _output) = OrderedPostPool::new(1, false, None);
            let held = pool.acquire_held().await.unwrap().unwrap();
            let task = executor::spawn(TaskPriority::Low, None, async {
                panic!("ordered post worker panic")
            });
            pool.push(Item {
                morsel: ItemMorsel::Task(AbortOnDropHandle::new(task)),
                held,
                ready: None,
            });
            tokio::time::timeout(Duration::from_secs(10), pool.finish())
                .await
                .unwrap()
                .unwrap();
        });
    }
}
