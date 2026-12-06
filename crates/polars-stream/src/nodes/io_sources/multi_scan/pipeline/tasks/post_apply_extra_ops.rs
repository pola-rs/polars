use std::sync::Arc;

use polars_async::executor::{self, AbortOnDropHandle, TaskMetricAggregator, TaskPriority};
use polars_async::primitives::distributor_channel::distributor_channel;
use polars_error::PolarsResult;
use polars_utils::relaxed_cell::RelaxedCell;
use polars_utils::row_counter::RowCounter;
use polars_utils::slice_enum::Slice;

use crate::morsel::{Morsel, MorselLinearizer};
use crate::nodes::io_sources::multi_scan::components::apply_extra_ops::ApplyExtraOps;
use crate::nodes::io_sources::multi_scan::reader_interface::output::FileReaderOutputRecv;

pub struct PostApplyExtraOps {
    pub reader_output_port: FileReaderOutputRecv,
    pub ops_applier: Arc<ApplyExtraOps>,
    /// We have this because initialization of `ops_applier` causes `reader_output_port` to have the
    /// first morsel consumed.
    pub first_morsel: Morsel,
    pub first_morsel_position: RowCounter,
    pub num_pipelines: usize,
    pub max_concurrent_scans: usize,
    pub task_metrics: Option<Arc<TaskMetricAggregator>>,
}

impl PostApplyExtraOps {
    pub fn run(self) -> (MorselLinearizer, AbortOnDropHandle<PolarsResult<()>>) {
        let num_pipelines = self.num_pipelines;
        let max_concurrent_scans = self.max_concurrent_scans;
        let task_metrics = self.task_metrics.clone();
        let metrics = task_metrics.as_deref();
        let ops_applier = self.ops_applier.clone();
        let (mut morsels, log) = self.into_morsels();

        // Avoid O(n^2) memory for concurrent scans, with n being the number of threads.
        let stage_pipelines = num_pipelines.div_ceil(max_concurrent_scans).max(1);
        let (mut distr_tx, distr_receivers) = distributor_channel(stage_pipelines, 1);

        // Distributor
        executor::spawn(TaskPriority::Low, metrics, async move {
            while let Some(v) = morsels.next().await {
                if distr_tx.send(v).await.is_err() {
                    break;
                }
            }
        });

        let (rx, senders) = MorselLinearizer::new(stage_pipelines, 4);

        let worker_handles = distr_receivers
            .into_iter()
            .zip(senders)
            .map(|(mut morsel_rx, mut morsel_tx)| {
                let ops_applier = ops_applier.clone();
                let log = log.clone();

                AbortOnDropHandle::new(executor::spawn(TaskPriority::Low, metrics, async move {
                    while let Ok((mut morsel, row_offset)) = morsel_rx.recv().await {
                        apply_ops(&ops_applier, &mut morsel, row_offset, log.as_deref()).await?;
                        if morsel_tx.insert(morsel).await.is_err() {
                            break;
                        }
                    }

                    PolarsResult::Ok(())
                }))
            })
            .collect::<Vec<_>>();

        let handle = executor::spawn(TaskPriority::Low, metrics, async move {
            for handle in worker_handles {
                handle.await?;
            }
            drop(log);

            Ok(())
        });

        (rx, AbortOnDropHandle::new(handle))
    }

    pub(super) fn into_morsels(self) -> (PositionedMorsels, Option<Arc<PostApplyLog>>) {
        let ApplyExtraOps::Initialized {
            physical_pre_slice, ..
        } = self.ops_applier.as_ref()
        else {
            unreachable!();
        };
        assert!(physical_pre_slice.is_none_or(|x| !x.is_negative()));

        let log = polars_core::config::verbose().then(|| {
            Arc::new(PostApplyLog {
                ops_applier: self.ops_applier.clone(),
                rows_before: RelaxedCell::new_u64(0),
                rows_after: RelaxedCell::new_u64(0),
            })
        });
        let morsels = PositionedMorsels {
            rx: self.reader_output_port,
            ops_applier: self.ops_applier,
            first_morsel: Some(self.first_morsel),
            row_counter: self.first_morsel_position,
        };
        (morsels, log)
    }
}

pub(super) async fn apply_ops(
    ops_applier: &ApplyExtraOps,
    morsel: &mut Morsel,
    row_offset: RowCounter,
    log: Option<&PostApplyLog>,
) -> PolarsResult<()> {
    if let Some(log) = log {
        log.rows_before.fetch_add(morsel.height() as u64);
    }
    let mut df = morsel.df_mut().await;
    ops_applier.apply_to_df(&mut df, row_offset)?;
    drop(df);
    if let Some(log) = log {
        log.rows_after.fetch_add(morsel.height() as u64);
    }
    Ok(())
}

/// Tracks each morsel's starting row before workers process it.
pub(super) struct PositionedMorsels {
    rx: FileReaderOutputRecv,
    ops_applier: Arc<ApplyExtraOps>,
    first_morsel: Option<Morsel>,
    row_counter: RowCounter,
}

impl PositionedMorsels {
    pub(super) async fn next(&mut self) -> Option<(Morsel, RowCounter)> {
        let morsel = match self.first_morsel.take() {
            Some(morsel) => morsel,
            None => self.rx.recv().await.ok()?,
        };

        let ApplyExtraOps::Initialized {
            physical_pre_slice,
            external_filter_mask,
            ..
        } = self.ops_applier.as_ref()
        else {
            unreachable!();
        };

        let row_counter = self.row_counter;

        if physical_pre_slice
            .and_then(|x| x.offsetted(row_counter.num_physical_rows()))
            .is_some_and(|x| x.is_empty())
        {
            // The caller handles early stop via the reader's row_position_on_end_tx.
            return None;
        }

        let physical_rows = morsel.height();
        // The morsel height already excludes rows deleted by the reader.
        // Count only the deletes we still have to apply.
        let deleted_rows = external_filter_mask.as_ref().map_or(0, |mask| {
            let range = Slice::Positive {
                offset: row_counter.num_physical_rows(),
                len: physical_rows,
            }
            .resolve(mask.len());

            mask.slice(range.start, range.len())
                .num_deleted_rows(range.len())
        });

        self.row_counter = row_counter.add(RowCounter::new(physical_rows, deleted_rows));
        Some((morsel, row_counter))
    }
}

pub(super) struct PostApplyLog {
    ops_applier: Arc<ApplyExtraOps>,
    rows_before: RelaxedCell<u64>,
    rows_after: RelaxedCell<u64>,
}

impl Drop for PostApplyLog {
    fn drop(&mut self) {
        eprintln!(
            "[PostApplyExtraOps]: rows_before: {}, rows_after: {}",
            self.rows_before.load(),
            self.rows_after.load(),
        );
        if let ApplyExtraOps::Initialized {
            equality_probe: Some(step),
            ..
        } = self.ops_applier.as_ref()
        {
            step.probe.log_counts();
        }
    }
}
