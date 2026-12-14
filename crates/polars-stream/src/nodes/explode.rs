use std::sync::Arc;

use polars_async::primitives::wait_group::WaitGroup;
use polars_core::prelude::{ExplodeOptions, exploded_row_offsets};
use polars_utils::pl_str::PlSmallStr;

use super::compute_node_prelude::*;
use crate::morsel::get_ideal_morsel_size;

/// Explodes `columns`, splitting the output of each morsel into morsels of about equal size, at
/// most the ideal morsel size.
pub struct ExplodeNode {
    columns: Arc<[PlSmallStr]>,
    options: ExplodeOptions,
}

impl ExplodeNode {
    pub fn new(columns: Arc<[PlSmallStr]>, options: ExplodeOptions) -> Self {
        assert!(!columns.is_empty());
        Self { columns, options }
    }
}

impl ComputeNode for ExplodeNode {
    fn name(&self) -> &str {
        "explode"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);
        recv.swap_with_slice(send);
        Ok(())
    }

    fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv_ports: &mut [Option<RecvPort<'_>>],
        send_ports: &mut [Option<SendPort<'_>>],
        _state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert!(recv_ports.len() == 1 && send_ports.len() == 1);
        let receivers = recv_ports[0].take().unwrap().parallel();
        let senders = send_ports[0].take().unwrap().parallel();
        let ideal_morsel_size = get_ideal_morsel_size();

        for (mut recv, mut send) in receivers.into_iter().zip(senders) {
            let slf = &*self;
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                let wait_group = WaitGroup::default();
                while let Ok(morsel) = recv.recv().await {
                    let df = morsel.df().await;
                    let first = df.column(&slf.columns[0])?.as_materialized_series();
                    let row_offsets = exploded_row_offsets(first, slf.options)?;
                    let n_rows = *row_offsets.last() as usize;
                    if n_rows == 0 {
                        continue;
                    }
                    let n_morsels = n_rows.div_ceil(ideal_morsel_size);
                    let morsel_size = n_rows.div_ceil(n_morsels) as i64;
                    let row_offsets = row_offsets.as_slice();

                    let mut start = 0;
                    while start < df.height() {
                        let base = row_offsets[start];
                        // A row that exceeds the morsel size on its own forms a morsel.
                        let first_end = row_offsets.partition_point(|&o| o <= base);
                        let limit = i64::max(base + morsel_size, row_offsets[first_end]);
                        let end = row_offsets.partition_point(|&o| o <= limit) - 1;
                        let exploded = df
                            .slice(start..end)
                            .explode(slf.columns.iter(), slf.options)?;
                        start = end;

                        let mut out = Morsel::new_unregistered(
                            exploded,
                            morsel.seq(),
                            morsel.source_token().clone(),
                        );
                        out.set_consume_token(wait_group.token());
                        if send.send(out).await.is_err() {
                            return Ok(());
                        }
                        wait_group.wait().await;
                    }
                }

                Ok(())
            }));
        }
    }
}
