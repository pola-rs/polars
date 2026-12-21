use std::cmp::Reverse;
use std::sync::Arc;

use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_async::primitives::linearizer::Linearizer;
use polars_core::prelude::{
    AnyValue, Column, DataType, Field, IDX_DTYPE, IdxCa, IntoColumn, Schema, StructChunked,
};
use polars_core::scalar::Scalar;
use polars_error::PolarsResult;
use polars_ops::series::{RLE_LENGTH_COLUMN_NAME, RLE_VALUE_COLUMN_NAME};
use polars_utils::IdxSize;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::priority::Priority;
use polars_utils::scratch_vec::ScratchVec;

use super::ComputeNode;
use crate::DEFAULT_LINEARIZER_BUFFER_SIZE;
use crate::execute::StreamingExecutionState;
use crate::graph::PortState;
use crate::morsel::{Morsel, MorselSeq, SourceToken};
use crate::pipe::{RecvPort, SendPort};

/// Finds the runs of each morsel in parallel, then joins the runs that cross morsel boundaries in
/// order.
pub struct RleNode {
    name: PlSmallStr,
    dtype: DataType,
    seq: MorselSeq,
    /// The `(length, value)` of the last run seen, held back as the next morsel may continue it.
    last_run: Option<(IdxSize, AnyValue<'static>)>,
}

impl RleNode {
    pub fn new(name: PlSmallStr, dtype: DataType) -> Self {
        Self {
            name,
            dtype,
            seq: MorselSeq::default(),
            last_run: None,
        }
    }
}

impl ComputeNode for RleNode {
    fn name(&self) -> &str {
        "rle"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);

        if send[0] == PortState::Done {
            recv[0] = PortState::Done;
            self.last_run = None;
        } else if recv[0] == PortState::Done {
            if self.last_run.is_some() {
                send[0] = PortState::Ready;
            } else {
                send[0] = PortState::Done;
            }
        } else {
            recv.swap_with_slice(send);
        }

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

        let mut send = send_ports[0].take().unwrap().serial();

        let fields = Arc::new(Schema::from_iter([
            Field::new(PlSmallStr::from_static(RLE_LENGTH_COLUMN_NAME), IDX_DTYPE),
            Field::new(
                PlSmallStr::from_static(RLE_VALUE_COLUMN_NAME),
                self.dtype.clone(),
            ),
        ]));

        let Some(recv) = recv_ports[0].take() else {
            // There is no more input. Flush the last run that we have in our buffer.
            if let Some((length, value)) = self.last_run.take() {
                join_handles.push(scope.spawn_task(TaskPriority::Low, async move {
                    let column = run_column(self.name.clone(), fields, length, value);
                    let df = column.into_frame();
                    _ = send
                        .send(Morsel::new_unregistered(
                            df,
                            self.seq.successor(),
                            SourceToken::new(),
                        ))
                        .await;
                    Ok(())
                }));
            }
            return;
        };

        let receivers = recv.parallel();
        let (mut linearizer, inserters) =
            Linearizer::new(receivers.len(), *DEFAULT_LINEARIZER_BUFFER_SIZE);

        // Replace each morsel by the value of each of its runs, and keep their lengths.
        for (mut recv, mut inserter) in Iterator::zip(receivers.into_iter(), inserters) {
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                let mut idxs = ScratchVec::default();
                while let Ok(mut morsel) = recv.recv().await {
                    if morsel.height() == 0 {
                        continue;
                    }

                    let consume_token = morsel.take_consume_token();
                    let mut lengths = Vec::new();
                    let mut ends = None;
                    let morsel = morsel
                        .try_map(|df| {
                            assert_eq!(df.width(), 1);
                            let column = &df[0];
                            let first = column.get(0)?.into_static();
                            let last = column.get(column.len() - 1)?.into_static();
                            ends = Some((first, last));
                            polars_ops::series::rle_lengths(column, &mut lengths)?;

                            let idxs = idxs.get();
                            let mut start = 0;
                            for length in &lengths {
                                idxs.push(start);
                                start += length;
                            }
                            let values = unsafe { column.take_slice_unchecked(idxs) };
                            let values =
                                values.with_name(PlSmallStr::from_static(RLE_VALUE_COLUMN_NAME));
                            PolarsResult::Ok(values.into_frame())
                        })
                        .await?;
                    let (first, last) = ends.unwrap();

                    if inserter
                        .insert(Priority(
                            Reverse(morsel.seq()),
                            (morsel, lengths, first, last),
                        ))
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

        // Join the runs crossing morsel boundaries, in order. The last run is held back, as the
        // run may continue into the next morsel.
        join_handles.push(scope.spawn_task(TaskPriority::High, async move {
            while let Some(Priority(_, (morsel, mut lengths, first, last))) = linearizer.get().await
            {
                self.seq = morsel.seq();

                let prev = self.last_run.take();
                let merges = prev.as_ref().is_some_and(|(_, value)| {
                    let first = Scalar::new(self.dtype.clone(), first);
                    let value = Scalar::new(self.dtype.clone(), value.clone());
                    first == value
                });
                let prefix = match prev {
                    Some((length, _)) if merges => {
                        lengths[0] += length;
                        None
                    },
                    prev => prev.map(|(length, value)| {
                        run_column(self.name.clone(), fields.clone(), length, value)
                    }),
                };
                self.last_run = Some((lengths.pop().unwrap(), last));
                if lengths.is_empty() && prefix.is_none() {
                    continue;
                }

                let morsel = morsel
                    .try_map(|df| {
                        let num_runs = lengths.len();
                        let values = df[0].slice(0..num_runs);
                        let lengths = IdxCa::from_vec(
                            PlSmallStr::from_static(RLE_LENGTH_COLUMN_NAME),
                            lengths,
                        )
                        .into_column();
                        let runs = StructChunked::from_columns(
                            self.name.clone(),
                            num_runs,
                            &[lengths, values],
                        )?
                        .into_column();

                        let column = match prefix {
                            Some(mut prefix) => {
                                prefix.append_owned(runs)?;
                                prefix
                            },
                            None => runs,
                        };
                        PolarsResult::Ok(column.into_frame())
                    })
                    .await?;

                if send.send(morsel).await.is_err() {
                    break;
                }
            }

            Ok(())
        }));
    }
}

/// Create a one-row `rle` output column for a run of `length` times `value`.
fn run_column(
    name: PlSmallStr,
    fields: Arc<Schema>,
    length: IdxSize,
    value: AnyValue<'static>,
) -> Column {
    let dtype = DataType::Struct(fields.clone());
    let value = AnyValue::StructOwned(Box::new((vec![AnyValue::from(length), value], fields)));
    Scalar::new(dtype, value).into_column(name)
}
