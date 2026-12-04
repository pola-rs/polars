use polars_arrow::array::BooleanArray;
use polars_arrow::bitmap::{BitmapBuilder, MutableBitmap};
use polars_async::executor;
use polars_core::prelude::*;
use polars_core::runtime::{ASYNC, RAYON};
use polars_expr::groups::Grouper;
use polars_ooc::MemoryGrant;
use polars_utils::IdxSize;
use polars_utils::hashing::HashPartitioner;
use rayon::prelude::*;

use super::flush::SemiAntiFlushTable;
use super::{SemiAntiJoinParams, select_keys};
use crate::hash_shuffle::frame_with_keys::FrameWithKeys;
use crate::hash_shuffle::split::{NullRows, rows_or_all, split};
use crate::hash_shuffle::store::StoredPartition;
use crate::hash_shuffle::writer::PartitionedWriter;
use crate::nodes::compute_node_prelude::*;
use crate::nodes::joins::BufferedStream;
use crate::nodes::joins::flush::{FlushInput, JoinPartition};

/// The groups of one partition, and for a built left side its rows, the group of each row and
/// the groups a probe key was found for.
pub struct SemiAntiTable {
    pub grouper: Box<dyn Grouper>,
    pub rows: DataFrame,
    pub group_idxs: Vec<IdxSize>,
    pub marks: MutableBitmap,
}

pub struct ProbeState {
    /// The partitions of an unordered join that outputs rows.
    pub partitions: Vec<JoinPartition<SemiAntiTable>>,
    /// The grouper of each partition of an ordered join, `is_in`, or a join with several
    /// partitions, all in memory. Empty otherwise.
    pub groupers: Vec<Box<dyn Grouper>>,
    pub partitioner: HashPartitioner,
    /// When the left side is built: per probe pipeline and partition, the groups of the tables in
    /// memory a probed key was found for.
    pub marks_per_pipeline: Vec<Vec<MutableBitmap>>,
    /// One per pipeline, writing the probe rows of the stored partitions. Empty if no partition is
    /// stored.
    pub writers: Vec<PartitionedWriter>,
    /// The left rows with a null key, if they are output.
    pub null_build_rows: Option<StoredPartition>,
    pub flush_table: Option<SemiAntiFlushTable>,
    pub grant: Option<MemoryGrant>,
    pub max_seq_sent: MorselSeq,
    pub sampled_probe_morsels: BufferedStream,
}

impl ProbeState {
    /// Whether the build side holds nothing that can match or be output: no group, no stored
    /// partition and no left row with a null key.
    pub fn is_empty(&self) -> bool {
        self.null_build_rows
            .as_ref()
            .is_none_or(|p| p.num_rows(0) == 0)
            && self.partitions.iter().all(|p| {
                p.table
                    .as_ref()
                    .is_some_and(|t| t.grouper.num_groups() == 0)
            })
            && self.groupers.iter().all(|g| g.num_groups() == 0)
    }

    /// Probes the groupers of an ordered join or `is_in`, keeping the order of the probe rows.
    pub async fn partition_and_probe_in_order(
        mut recv: PortReceiver,
        mut send: PortSender,
        groupers: &[Box<dyn Grouper>],
        partitioner: &HashPartitioner,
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
                    groupers[0].contains_key_partitioned_groupers(
                        groupers,
                        &hash_keys,
                        partitioner,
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
                    groupers[0].probe_partitioned_groupers(
                        groupers,
                        &hash_keys,
                        partitioner,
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

    /// Probes the tables in memory with the left rows and writes the rows of the stored partitions
    /// with `writer`. Probes `groupers` at once if they're given. Returns the max morsel sequence
    /// sent.
    #[allow(clippy::too_many_arguments)]
    pub async fn partition_and_probe(
        mut recv: PortReceiver,
        mut send: PortSender,
        partitions: &[JoinPartition<SemiAntiTable>],
        groupers: &[Box<dyn Grouper>],
        partitioner: &HashPartitioner,
        mut writer: Option<&mut PartitionedWriter>,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<MorselSeq> {
        let mut probe_match = Vec::new();
        let mut all_rows = Vec::new();
        let mut max_seq = MorselSeq::default();
        // Left rows without a hash (null keys when nulls aren't equal) never match, so an anti join
        // outputs them.
        let nulls = if params.is_anti {
            NullRows::Separate
        } else {
            NullRows::Skip
        };

        while let Ok(morsel) = recv.recv().await {
            let (sf, in_seq, src_token, wait_token) = morsel.into_inner();
            let df = sf.into_df().await;
            let df_height = df.height();
            if df_height == 0 {
                continue;
            }

            let keys = select_keys(
                &df,
                &params.left_key_selectors,
                params,
                params.nulls_equal,
                &state.in_memory_exec_state,
            )
            .await?;
            let mut frame = FrameWithKeys {
                frame: df.select(params.output_schema.iter_names())?,
                keys,
                mask: None,
            };
            probe_match.clear();
            let split = if !groupers.is_empty() {
                unsafe {
                    groupers[0].probe_partitioned_groupers(
                        groupers,
                        &frame.keys,
                        partitioner,
                        params.is_anti,
                        &mut probe_match,
                    )
                };
                None
            } else {
                frame.frame.rechunk_mut();
                let split = split(&frame.keys, None, partitioner, nulls);
                if params.is_anti
                    && let Some(split) = &split
                {
                    probe_match.extend_from_slice(split.partition(partitioner.num_partitions()));
                }
                for p in partitions {
                    let Some(table) = &p.table else {
                        continue;
                    };
                    let rows = split
                        .as_ref()
                        .map(|split| split.partition(p.stored.index()));
                    let rows = rows_or_all(rows, &mut all_rows, df_height);
                    unsafe {
                        table.grouper.probe_subset(
                            &frame.keys,
                            rows,
                            params.is_anti,
                            &mut probe_match,
                        )
                    };
                }
                split
            };

            if !probe_match.is_empty() {
                let out_df = unsafe { frame.frame.take_slice_unchecked(&probe_match) };
                let mut morsel = Morsel::new_unregistered(out_df, in_seq, src_token.clone());
                max_seq = max_seq.max(in_seq);
                if let Some(token) = wait_token {
                    morsel.set_consume_token(token);
                }
                if send.send(morsel).await.is_err() {
                    return Ok(max_seq);
                }
            }

            if let Some(writer) = writer.as_deref_mut() {
                let stored = partitions.iter().filter(|p| p.table.is_none());
                let stored = stored.map(|p| p.stored.index());
                unsafe { writer.write(&frame, split.as_ref(), stored).await };
            }
        }

        Ok(max_seq)
    }

    /// Marks the groups of the tables in memory that the right rows match, and writes the rows of
    /// the stored partitions with `writer`. Probes `groupers` at once if they're given.
    #[allow(clippy::too_many_arguments)]
    pub async fn partition_and_mark(
        mut recv: PortReceiver,
        partitions: &[JoinPartition<SemiAntiTable>],
        groupers: &[Box<dyn Grouper>],
        marks: &mut [MutableBitmap],
        partitioner: &HashPartitioner,
        mut writer: Option<&mut PartitionedWriter>,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        let mut all_rows = Vec::new();

        while let Ok(morsel) = recv.recv().await {
            let df = morsel.into_df().await;
            let df_height = df.height();
            if df_height == 0 {
                continue;
            }

            let keys = select_keys(
                &df,
                &params.right_key_selectors,
                params,
                params.nulls_equal,
                &state.in_memory_exec_state,
            )
            .await?;
            if !groupers.is_empty() {
                unsafe {
                    groupers[0].mark_groups_partitioned_groupers(
                        groupers,
                        &keys,
                        partitioner,
                        marks,
                    )
                };
                continue;
            }

            let frame = FrameWithKeys {
                frame: DataFrame::empty_with_height(df_height),
                keys,
                mask: None,
            };
            let split = split(&frame.keys, None, partitioner, NullRows::Skip);
            for (p, marks) in partitions.iter().zip(marks.iter_mut()) {
                let Some(table) = &p.table else {
                    continue;
                };
                let rows = split
                    .as_ref()
                    .map(|split| split.partition(p.stored.index()));
                let rows = rows_or_all(rows, &mut all_rows, df_height);
                unsafe { table.grouper.mark_groups_subset(&frame.keys, rows, marks) };
            }

            if let Some(writer) = writer.as_deref_mut() {
                let stored = partitions.iter().filter(|p| p.table.is_none());
                let stored = stored.map(|p| p.stored.index());
                unsafe { writer.write(&frame, split.as_ref(), stored).await };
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
        executor::task_scope(state.task_metrics(), |scope| {
            let mut join_handles = Vec::new();
            let receivers = sampled
                .reinsert(state.num_pipelines, None, scope, &mut join_handles)
                .unwrap();
            let mut writers = self.writers.iter_mut();
            for (marks, recv) in self.marks_per_pipeline.iter_mut().zip(receivers) {
                join_handles.push(scope.spawn_task(
                    TaskPriority::High,
                    ProbeState::partition_and_mark(
                        recv,
                        &self.partitions,
                        &self.groupers,
                        marks,
                        &self.partitioner,
                        writers.next(),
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

    /// Merges the groups each probe pipeline marked into the tables in memory, and drops their
    /// groupers, which emitting their rows doesn't need.
    pub fn merge_marks(&mut self) {
        let mut marks_per_partition: Vec<Vec<MutableBitmap>> =
            (0..self.partitions.len()).map(|_| Vec::new()).collect();
        for pipeline_marks in self.marks_per_pipeline.drain(..) {
            for (p, marks) in pipeline_marks.into_iter().enumerate() {
                marks_per_partition[p].push(marks);
            }
        }
        RAYON.install(|| {
            self.partitions
                .par_iter_mut()
                .zip(marks_per_partition)
                .for_each(|(p, marks)| {
                    if let Some(table) = &mut p.table {
                        for m in &marks {
                            let mut merged = &mut table.marks;
                            merged |= m;
                        }
                        table.grouper = table.grouper.new_empty();
                    }
                })
        });
    }

    /// Hands the partitions, writers and grant over to the flush.
    pub fn flush_input(&mut self) -> FlushInput<SemiAntiFlushTable> {
        FlushInput {
            kind: self.flush_table.take().unwrap(),
            partitions: core::mem::take(&mut self.partitions),
            writers: core::mem::take(&mut self.writers),
            null_build_rows: self.null_build_rows.take(),
            grant: self.grant.take().unwrap(),
            max_seq_sent: self.max_seq_sent,
        }
    }
}

impl Drop for ProbeState {
    fn drop(&mut self) {
        RAYON.install(|| {
            // Parallel drop as the state might be quite big.
            self.partitions.par_drain(..).for_each(drop);
            self.groupers.par_drain(..).for_each(drop);
        })
    }
}
