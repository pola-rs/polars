use std::cmp::Reverse;
use std::sync::Arc;

use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_async::primitives::linearizer::Linearizer;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::prelude::{AnyValue, Column, DataType, IdxCa, IntoColumn};
use polars_core::scalar::Scalar;
use polars_core::series::IsSorted;
use polars_error::PolarsResult;
use polars_utils::IdxSize;
use polars_utils::priority::Priority;
use polars_utils::relaxed_cell::RelaxedCell;

use super::ComputeNode;
use crate::execute::StreamingExecutionState;
use crate::graph::PortState;
use crate::pipe::{RecvPort, SendPort};
use crate::utils::morsel_distributor::morsel_distributor;
use crate::{DEFAULT_DISTRIBUTOR_BUFFER_SIZE, DEFAULT_LINEARIZER_BUFFER_SIZE};

/// Finds the runs of each morsel in parallel, numbers them in order, then writes the run ids in
/// parallel again.
pub struct RleIdNode {
    index: IdxSize,
    dtype: DataType,
    last: Option<AnyValue<'static>>,
    seq_offset: Arc<RelaxedCell<u64>>,
}

impl RleIdNode {
    pub fn new(dtype: DataType) -> Self {
        Self {
            index: 0,
            dtype,
            last: None,
            seq_offset: Arc::default(),
        }
    }
}

impl ComputeNode for RleIdNode {
    fn name(&self) -> &str {
        "rle_id"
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
        assert_eq!(recv_ports.len(), 1);
        assert_eq!(send_ports.len(), 1);

        let receivers = recv_ports[0].take().unwrap().parallel();
        let senders = send_ports[0].take().unwrap().parallel();

        let (mut linearizer, inserters) =
            Linearizer::new(receivers.len(), *DEFAULT_LINEARIZER_BUFFER_SIZE);
        let (mut distributor, distr_receivers) = morsel_distributor(
            senders.len(),
            *DEFAULT_DISTRIBUTOR_BUFFER_SIZE,
            self.seq_offset.clone(),
        );

        // Replace each morsel by its run lengths, and keep its first and last value.
        for (mut recv, mut inserter) in Iterator::zip(receivers.into_iter(), inserters) {
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                while let Ok(mut morsel) = recv.recv().await {
                    if morsel.height() == 0 {
                        continue;
                    }

                    let consume_token = morsel.take_consume_token();
                    let mut ends = None;
                    let morsel = morsel
                        .try_map(|df| {
                            assert_eq!(df.width(), 1);
                            let column = &df[0];
                            let first = column.get(0)?.into_static();
                            let last = column.get(column.len() - 1)?.into_static();
                            ends = Some((first, last));

                            let mut lengths = Vec::new();
                            polars_ops::series::rle_lengths(column, &mut lengths)?;
                            let lengths =
                                IdxCa::from_vec(column.name().clone(), lengths).into_column();
                            PolarsResult::Ok(lengths.into_frame())
                        })
                        .await?;
                    let (first, last) = ends.unwrap();

                    if inserter
                        .insert(Priority(Reverse(morsel.seq()), (morsel, first, last)))
                        .await
                        .is_err()
                    {
                        break;
                    }
                    drop(consume_token);
                }

                Ok(())
            }));
        }

        // Determine the run id of the first run of each morsel, in order.
        let dtype = &self.dtype;
        let index = &mut self.index;
        let last = &mut self.last;
        join_handles.push(scope.spawn_task(TaskPriority::High, async move {
            while let Some(Priority(_, (morsel, morsel_first, morsel_last))) =
                linearizer.get().await
            {
                if let Some(last) = last.take() {
                    let first = Scalar::new(dtype.clone(), morsel_first);
                    let last = Scalar::new(dtype.clone(), last);
                    *index += IdxSize::from(first != last);
                }
                let base = *index;
                *index += morsel.height() as IdxSize - 1;
                *last = Some(morsel_last);

                if distributor.send((morsel, base)).await.is_err() {
                    break;
                }
            }

            Ok(())
        }));

        // Expand the run lengths into run ids.
        for (mut send, mut recv) in Iterator::zip(senders.into_iter(), distr_receivers) {
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                let wait_group = WaitGroup::default();
                while let Ok((morsel, base)) = recv.recv().await {
                    let mut morsel = morsel
                        .try_map(|df| {
                            let lengths = df[0].idx()?;
                            let name = lengths.name().clone();
                            let column = if lengths.len() == 1 {
                                let length = lengths.get(0).unwrap();
                                Column::new_scalar(name, Scalar::from(base), length as usize)
                            } else {
                                let height = lengths.into_no_null_iter().sum::<IdxSize>();
                                let mut ids = Vec::with_capacity(height as usize);
                                for (id, length) in
                                    Iterator::zip(base.., lengths.into_no_null_iter())
                                {
                                    ids.extend(std::iter::repeat_n(id, length as usize));
                                }
                                IdxCa::from_vec(name, ids)
                                    .with_sorted_flag(IsSorted::Ascending)
                                    .into_column()
                            };
                            PolarsResult::Ok(column.into_frame())
                        })
                        .await?;
                    morsel.set_consume_token(wait_group.token());
                    if send.send(morsel).await.is_err() {
                        break;
                    }
                    wait_group.wait().await;
                }

                Ok(())
            }));
        }
    }
}
