use std::sync::Arc;

use futures::StreamExt;
use futures::stream::FuturesUnordered;
use polars_async::executor::{self, AbortOnDropHandle, TaskMetricAggregator, TaskPriority};
use polars_async::primitives::connector;
use polars_error::PolarsResult;

use crate::nodes::io_sources::multi_scan::components::bridge::BridgeRecvPort;
use crate::nodes::io_sources::multi_scan::pipeline::models::{
    StartedReader, StartedReaderOutput, StartedReaderState, UnorderedFiles,
};
use crate::nodes::io_sources::multi_scan::pipeline::tasks::post_queue::{
    PostQueue, post_queue_capacity,
};

pub struct AttachReaderToBridge {
    /// Its capacity bounds concurrent readers when they carry no slot.
    pub started_reader_rx: tokio::sync::mpsc::Receiver<StartedReader>,
    /// Awaited once the channel closes, so a failed initialization stops the active readers.
    pub reader_starter_handle: AbortOnDropHandle<PolarsResult<()>>,
    pub bridge_recv_port_tx: connector::Sender<BridgeRecvPort>,
    pub unordered_files: Option<UnorderedFiles>,
    pub num_pipelines: usize,
    pub verbose: bool,
    pub task_metrics: Option<Arc<TaskMetricAggregator>>,
}

impl AttachReaderToBridge {
    pub async fn run(self) -> PolarsResult<()> {
        let AttachReaderToBridge {
            mut started_reader_rx,
            reader_starter_handle,
            mut bridge_recv_port_tx,
            unordered_files,
            num_pipelines,
            verbose,
            task_metrics,
        } = self;

        if let Some(unordered) = unordered_files {
            return run_unordered(
                started_reader_rx,
                reader_starter_handle,
                bridge_recv_port_tx,
                unordered.merge_capacity,
                unordered.post_capacity,
                verbose,
                task_metrics,
            )
            .await;
        }

        let mut queue: Option<PostQueue> = None;
        let result = run_ordered(
            &mut started_reader_rx,
            &mut bridge_recv_port_tx,
            &mut queue,
            num_pipelines,
            verbose,
            task_metrics,
        )
        .await;

        // Unblock the starter's send.
        drop(started_reader_rx);
        match (result, queue) {
            (Err(err), Some(queue)) => return Err(queue.first_error(err).await),
            (result, queue) => {
                drop(queue);
                result?;
            },
        }
        reader_starter_handle.await
    }
}

async fn run_ordered(
    started_reader_rx: &mut tokio::sync::mpsc::Receiver<StartedReader>,
    bridge_recv_port_tx: &mut connector::Sender<BridgeRecvPort>,
    queue: &mut Option<PostQueue>,
    num_pipelines: usize,
    verbose: bool,
    task_metrics: Option<Arc<TaskMetricAggregator>>,
) -> PolarsResult<()> {
    let mut n_readers_received: usize = 0;

    loop {
        let started_reader = match queue {
            Some(queue) => queue.wait(started_reader_rx.recv()).await?,
            None => Some(started_reader_rx.recv().await),
        };
        let Some(started_reader) = started_reader else {
            return Ok(());
        };
        let Some(StartedReader {
            handle,
            wait_token,
            slot,
            read_bytes,
        }) = started_reader
        else {
            if let Some(queue) = queue.take() {
                queue.finish().await?;
            }
            return Ok(());
        };

        n_readers_received = n_readers_received.saturating_add(1);

        if verbose {
            eprintln!(
                "[AttachReaderToBridge]: received reader (n_readers_received: {n_readers_received})"
            );
        }

        let state = match queue {
            Some(queue) => queue.wait(handle).await?.transpose()?,
            None => Some(handle.await?),
        };
        let Some(StartedReaderState {
            output,
            reader_handle,
        }) = state
        else {
            return Ok(());
        };

        // Once a file needs the queue, later files use it too so they can't overtake it.
        if queue.is_none() && matches!(output, StartedReaderOutput::PostWork(_)) {
            let capacity = post_queue_capacity(num_pipelines, true);
            let (new_queue, port) = PostQueue::ordered(capacity, verbose, task_metrics.clone());
            if bridge_recv_port_tx.send(port).await.is_err() {
                return Ok(());
            }
            *queue = Some(new_queue);
        }

        match queue {
            Some(queue) => {
                drop(wait_token);
                if !queue.run_file(output, reader_handle).await? {
                    return Ok(());
                }
            },
            None => {
                let StartedReaderOutput::Bridge { bridge_recv_port } = output else {
                    unreachable!()
                };
                if bridge_recv_port_tx.send(bridge_recv_port).await.is_err() {
                    return Ok(());
                }
                drop(wait_token);
                reader_handle.await?;
            },
        }

        // A waiting reader can take this slot once the current reader has finished.
        drop(slot);
        if verbose && read_bytes.is_some() {
            eprintln!("[AttachReaderToBridge]: releasing read bytes");
        }
        drop(read_bytes);
    }
}

/// Attaches readers as they start. Files without post work forward into the merged port, the
/// others go through the post queue.
async fn run_unordered(
    mut started_reader_rx: tokio::sync::mpsc::Receiver<StartedReader>,
    mut reader_starter_handle: AbortOnDropHandle<PolarsResult<()>>,
    mut bridge_recv_port_tx: connector::Sender<BridgeRecvPort>,
    capacity: usize,
    post_capacity: usize,
    verbose: bool,
    task_metrics: Option<Arc<TaskMetricAggregator>>,
) -> PolarsResult<()> {
    let (merged_tx, merged_rx) = tokio::sync::mpsc::channel(capacity);
    if bridge_recv_port_tx
        .send(BridgeRecvPort::Merged { rx: merged_rx })
        .await
        .is_err()
    {
        return Ok(());
    }

    let queue = PostQueue::unordered(
        post_capacity,
        merged_tx.clone(),
        verbose,
        task_metrics.clone(),
    );
    let (post_sender, mut emitter) = queue.into_parts();
    let mut emitter_ended = false;

    let mut active = FuturesUnordered::new();
    let mut n_readers_received: usize = 0;
    let mut starter_done = false;
    let mut bridge_disconnected = false;

    loop {
        tokio::select! {
            biased;

            Some(result) = active.next() => result?,

            // Ends early only on a post error or a bridge disconnect.
            result = &mut emitter => {
                emitter_ended = true;
                result?;
                bridge_disconnected = true;
                break;
            },

            // Only the bridge exiting early can drop the receiver while we hold a sender.
            _ = merged_tx.closed() => {
                bridge_disconnected = true;
                break;
            },

            // Fail fast on initialization errors instead of starting the buffered readers first.
            result = &mut reader_starter_handle, if !starter_done => {
                result?;
                starter_done = true;
            },

            v = started_reader_rx.recv() => {
                // The attach token only matters with a single concurrent scan, which is never unordered.
                let Some(StartedReader {
                    handle,
                    wait_token: _,
                    slot,
                    read_bytes,
                }) = v
                else {
                    break;
                };

                n_readers_received = n_readers_received.saturating_add(1);

                if verbose {
                    eprintln!(
                        "[AttachReaderToBridge]: received reader \
                        (n_readers_received: {n_readers_received}, active: {})",
                        active.len() + 1,
                    );
                }

                let tx = merged_tx.clone();
                let post_sender = post_sender.clone();
                let metrics = task_metrics.as_deref();

                // Forwarding runs in its own task, so readers don't share one poller.
                let forward_handle = executor::spawn(TaskPriority::High, metrics, async move {
                    let StartedReaderState {
                        output,
                        reader_handle,
                    } = handle.await?;

                    match output {
                        StartedReaderOutput::Bridge {
                            mut bridge_recv_port,
                        } => {
                            while let Ok(morsel) = bridge_recv_port.recv().await {
                                if tx.send(morsel).await.is_err() {
                                    break;
                                }
                            }
                        },
                        StartedReaderOutput::PostWork(stage) => {
                            // The queue is gone; the caller reports the emitter's result.
                            if !post_sender.send_file(stage).await {
                                return Ok(());
                            }
                        },
                    }

                    // Disconnect so the reader stops if the bridge is gone.
                    drop((tx, post_sender));
                    reader_handle.await?;
                    // The queue bounds the remaining post work, so free the slot.
                    drop((slot, read_bytes));
                    PolarsResult::Ok(())
                });
                active.push(AbortOnDropHandle::new(forward_handle));
            },
        }
    }

    // The emitter ends once every sender is dropped.
    drop(post_sender);
    if bridge_disconnected {
        // Nothing can be delivered anymore; abort the readers.
        active.clear();
    } else {
        drop(merged_tx);
        drop(bridge_recv_port_tx);
    }

    // Unblock the starter's send.
    drop(started_reader_rx);
    if !starter_done {
        reader_starter_handle.await?;
    }

    // Report a post error without waiting for the other readers.
    loop {
        tokio::select! {
            biased;
            result = &mut emitter, if !emitter_ended => {
                emitter_ended = true;
                result?;
            },
            result = active.next() => match result {
                Some(result) => result?,
                None => break,
            },
        }
    }

    if !emitter_ended {
        emitter.await?;
    }

    Ok(())
}
