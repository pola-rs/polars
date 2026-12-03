use polars_arrow::array::BooleanArray;
use polars_arrow::bitmap::{BitmapBuilder, MutableBitmap};
use polars_async::executor;
use polars_core::prelude::*;
use polars_core::runtime::{ASYNC, RAYON};
use polars_expr::groups::Grouper;
use polars_utils::IdxSize;
use polars_utils::hashing::HashPartitioner;
use polars_utils::itertools::Itertools;
use rayon::prelude::*;

use super::{SemiAntiJoinParams, select_keys};
use crate::nodes::compute_node_prelude::*;
use crate::nodes::joins::{BufferedStream, emit_morsel_size, send_frames};

/// The rows of one partition of a built left side, and the group of each row.
pub struct BuildPayload {
    pub rows: DataFrame,
    pub group_idxs: Vec<IdxSize>,
}

pub struct ProbeState {
    pub grouper_per_partition: Vec<Box<dyn Grouper>>,
    pub payload_per_partition: Vec<BuildPayload>,
    // When the left side is built: per probe pipeline and partition, the
    // groups a probed key was found for.
    pub marks_per_pipeline: Vec<Vec<MutableBitmap>>,
    pub sampled_probe_morsels: BufferedStream,
}

impl ProbeState {
    pub async fn partition_and_probe(
        mut recv: PortReceiver,
        mut send: PortSender,
        partitions: &[Box<dyn Grouper>],
        partitioner: HashPartitioner,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        let mut probe_match = Vec::new();
        let key_selectors = &params.left_key_selectors;

        while let Ok(morsel) = recv.recv().await {
            let (sf, in_seq, src_token, wait_token) = morsel.into_inner();
            let df = sf.into_df().await;
            if df.height() == 0 {
                continue;
            }

            let hash_keys = select_keys(
                &df,
                key_selectors,
                params,
                params.nulls_equal,
                &state.in_memory_exec_state,
            )
            .await?;

            unsafe {
                let out_df = if params.return_bool {
                    let mut builder = BitmapBuilder::with_capacity(df.height());
                    partitions[0].contains_key_partitioned_groupers(
                        partitions,
                        &hash_keys,
                        &partitioner,
                        params.is_anti,
                        &mut builder,
                    );
                    let mut arr = BooleanArray::from(builder.freeze());
                    if !params.nulls_equal {
                        arr.set_validity(hash_keys.validity().cloned());
                    }
                    let s = BooleanChunked::with_chunk(df[0].name().clone(), arr).into_series();
                    DataFrame::new_unchecked(s.len(), vec![Column::from(s)])
                } else {
                    probe_match.clear();
                    partitions[0].probe_partitioned_groupers(
                        partitions,
                        &hash_keys,
                        &partitioner,
                        params.is_anti,
                        &mut probe_match,
                    );
                    if probe_match.is_empty() {
                        continue;
                    }
                    df.select(params.output_schema.iter_names())?
                        .take_slice_unchecked(&probe_match)
                };

                let mut morsel = Morsel::new_unregistered(out_df, in_seq, src_token.clone());
                if let Some(token) = wait_token {
                    morsel.set_consume_token(token);
                }
                if send.send(morsel).await.is_err() {
                    return Ok(());
                }
            }
        }

        Ok(())
    }

    /// Marks the groups of the built left side that the right rows match.
    pub async fn partition_and_mark(
        mut recv: PortReceiver,
        partitions: &[Box<dyn Grouper>],
        marks: &mut [MutableBitmap],
        partitioner: HashPartitioner,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        let key_selectors = &params.right_key_selectors;

        while let Ok(morsel) = recv.recv().await {
            let df = morsel.into_df().await;
            if df.height() == 0 {
                continue;
            }

            let hash_keys = select_keys(
                &df,
                key_selectors,
                params,
                params.nulls_equal,
                &state.in_memory_exec_state,
            )
            .await?;
            unsafe {
                partitions[0].mark_groups_partitioned_groupers(
                    partitions,
                    &hash_keys,
                    &partitioner,
                    marks,
                );
            }
        }

        Ok(())
    }

    /// Marks the groups matched by the sampled right morsels, so that the
    /// probe only has to read the right port.
    pub fn mark_sampled(
        &mut self,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        if self.sampled_probe_morsels.is_empty() {
            return Ok(());
        }
        let sampled = core::mem::take(&mut self.sampled_probe_morsels);
        let partitioner = HashPartitioner::new(state.num_pipelines, 0);
        executor::task_scope(state.task_metrics(), |scope| {
            let mut join_handles = Vec::new();
            let receivers = sampled
                .reinsert(state.num_pipelines, None, scope, &mut join_handles)
                .unwrap();
            for (marks, recv) in self.marks_per_pipeline.iter_mut().zip(receivers) {
                join_handles.push(scope.spawn_task(
                    TaskPriority::High,
                    ProbeState::partition_and_mark(
                        recv,
                        &self.grouper_per_partition,
                        marks,
                        partitioner.clone(),
                        params,
                        state,
                    ),
                ));
            }

            ASYNC.block_in_place_on(async move {
                for handle in join_handles {
                    handle.await?;
                }
                PolarsResult::Ok(())
            })
        })
    }

    /// The rows of each partition whose group a probe pipeline marked, or the
    /// other rows for `unmatched`.
    pub fn output_rows(&mut self, unmatched: bool) -> Vec<Vec<IdxSize>> {
        let payloads = &self.payload_per_partition;
        let mut marks_per_partition: Vec<Vec<MutableBitmap>> =
            (0..payloads.len()).map(|_| Vec::new()).collect();
        for pipeline_marks in self.marks_per_pipeline.drain(..) {
            for (p, marks) in pipeline_marks.into_iter().enumerate() {
                marks_per_partition[p].push(marks);
            }
        }
        RAYON.install(|| {
            marks_per_partition
                .into_par_iter()
                .zip(payloads)
                .map(|(mut marks, payload)| {
                    let Some(mut merged) = marks.pop() else {
                        return Vec::new();
                    };
                    for m in &marks {
                        let mut merged_mut = &mut merged;
                        merged_mut |= m;
                    }
                    if unmatched {
                        merged = !merged;
                    }
                    payload
                        .group_idxs
                        .iter()
                        .enumerate_idx()
                        .filter(|(_, g)| unsafe { merged.get_unchecked(**g as usize) })
                        .map(|(row, _)| row)
                        .collect()
                })
                .collect()
        })
    }
}

impl Drop for ProbeState {
    fn drop(&mut self) {
        RAYON.install(|| {
            // Parallel drop as the state might be quite big.
            self.grouper_per_partition.par_drain(..).for_each(drop);
            self.payload_per_partition.par_drain(..).for_each(drop);
        })
    }
}

pub struct EmitBuildState {
    pub partitions: Vec<BuildPayload>,
    pub rows_per_partition: Vec<Vec<IdxSize>>,
    pub active_partition_idx: usize,
    pub offset_in_active_p: usize,
    pub morsel_seq: MorselSeq,
}

impl EmitBuildState {
    pub async fn emit(&mut self, send: PortSender, num_pipelines: usize) -> PolarsResult<()> {
        let total_len: usize = self.rows_per_partition.iter().map(|r| r.len()).sum();
        let morsel_size = emit_morsel_size(total_len, num_pipelines);

        let partitions = &self.partitions;
        let rows_per_partition = &self.rows_per_partition;
        let active_partition_idx = &mut self.active_partition_idx;
        let offset_in_active_p = &mut self.offset_in_active_p;
        send_frames(send, &mut self.morsel_seq, || {
            while let Some(p) = partitions.get(*active_partition_idx) {
                let rows = &rows_per_partition[*active_partition_idx];
                if *offset_in_active_p >= rows.len() {
                    *active_partition_idx += 1;
                    *offset_in_active_p = 0;
                    continue;
                }
                let end = (*offset_in_active_p + morsel_size).min(rows.len());
                let idxs = &rows[*offset_in_active_p..end];
                *offset_in_active_p = end;
                return Some(unsafe { p.rows.take_slice_unchecked_impl(idxs, false) });
            }
            None
        })
        .await
    }
}
