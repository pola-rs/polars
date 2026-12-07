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
use crate::nodes::io_sources::multi_scan::pipeline::tasks::ordered_post_pool::{
    OrderedPostPool, PostBudget,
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
                unordered.post_budget,
                verbose,
                task_metrics,
            )
            .await;
        }

        let mut pool: Option<OrderedPostPool> = None;
        let result = run_ordered(
            &mut started_reader_rx,
            &mut bridge_recv_port_tx,
            &mut pool,
            num_pipelines,
            verbose,
            task_metrics,
        )
        .await;

        // Unblock the starter's send.
        drop(started_reader_rx);
        match (result, pool) {
            (Err(err), Some(pool)) => return Err(pool.first_error(err).await),
            (result, pool) => {
                drop(pool);
                result?;
            },
        }
        reader_starter_handle.await
    }
}

async fn run_ordered(
    started_reader_rx: &mut tokio::sync::mpsc::Receiver<StartedReader>,
    bridge_recv_port_tx: &mut connector::Sender<BridgeRecvPort>,
    pool: &mut Option<OrderedPostPool>,
    num_pipelines: usize,
    verbose: bool,
    task_metrics: Option<Arc<TaskMetricAggregator>>,
) -> PolarsResult<()> {
    let mut n_readers_received: usize = 0;

    loop {
        let started_reader = match pool {
            Some(pool) => pool.wait(started_reader_rx.recv()).await?,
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
            if let Some(pool) = pool.take() {
                pool.finish().await?;
            }
            return Ok(());
        };

        n_readers_received = n_readers_received.saturating_add(1);

        if verbose {
            eprintln!(
                "[AttachReaderToBridge]: received reader (n_readers_received: {n_readers_received})"
            );
        }

        let state = match pool {
            Some(pool) => pool.wait(handle).await?.transpose()?,
            None => Some(handle.await?),
        };
        let Some(StartedReaderState {
            output,
            reader_handle,
        }) = state
        else {
            return Ok(());
        };

        // Once a file needs the pool, later files use it too so they can't overtake it.
        if pool.is_none() && matches!(output, StartedReaderOutput::Pool(_)) {
            let (new_pool, port) =
                OrderedPostPool::new(num_pipelines, verbose, task_metrics.clone());
            if bridge_recv_port_tx.send(port).await.is_err() {
                return Ok(());
            }
            *pool = Some(new_pool);
        }

        match pool {
            Some(pool) => {
                drop(wait_token);
                if !pool.run_file(output, reader_handle).await? {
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

/// Attaches readers as they start; each forwards its morsels into one merged port.
async fn run_unordered(
    mut started_reader_rx: tokio::sync::mpsc::Receiver<StartedReader>,
    mut reader_starter_handle: AbortOnDropHandle<PolarsResult<()>>,
    mut bridge_recv_port_tx: connector::Sender<BridgeRecvPort>,
    capacity: usize,
    post_budget: PostBudget,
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

    let mut active = FuturesUnordered::new();
    let mut n_readers_received: usize = 0;
    let mut starter_done = false;
    let mut bridge_disconnected = false;

    loop {
        tokio::select! {
            biased;

            Some(result) = active.next() => result?,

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
                let post_budget = post_budget.clone();
                let pool_metrics = task_metrics.clone();
                let metrics = task_metrics.as_deref();

                // Forwarding runs in its own task, so readers don't share one poller.
                let forward_handle = executor::spawn(TaskPriority::High, metrics, async move {
                    let StartedReaderState {
                        output,
                        reader_handle,
                    } = handle.await?;

                    if let StartedReaderOutput::Bridge {
                        mut bridge_recv_port,
                    } = output
                    {
                        while let Ok(morsel) = bridge_recv_port.recv().await {
                            if tx.send(morsel).await.is_err() {
                                break;
                            }
                        }

                        // Disconnect so the reader stops if the bridge is gone.
                        drop(bridge_recv_port);
                        drop(tx);

                        reader_handle.await?;
                        return Ok(());
                    }

                    // Post work runs on the scan's shared budget. The pool keeps the file's morsel order:
                    // nothing needs it, but sending morsels as they finish was not faster.
                    let mut pool =
                        OrderedPostPool::with_budget(post_budget, tx, verbose, pool_metrics);
                    // No error precedence across files.
                    if !pool.run_file(output, reader_handle).await? {
                        return Ok(());
                    }
                    // The reader is joined and the budget bounds the rest, so free the slot.
                    drop(slot);
                    drop(read_bytes);
                    pool.finish().await
                });
                active.push(AbortOnDropHandle::new(forward_handle));
            },
        }
    }

    // Unblock the starter's send before waiting for it.
    drop(started_reader_rx);

    if bridge_disconnected {
        // Nothing can be delivered anymore; abort the readers.
        active.clear();
    } else {
        // The merged port closes once the last forwarder is done.
        drop(merged_tx);
        drop(bridge_recv_port_tx);
    }

    if !starter_done {
        reader_starter_handle.await?;
    }

    while let Some(result) = active.next().await {
        result?;
    }

    Ok(())
}
