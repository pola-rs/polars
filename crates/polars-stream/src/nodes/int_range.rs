use std::sync::Arc;

use polars_async::executor::TaskMetricAggregator;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::prelude::*;
use polars_core::scalar::Scalar;
use polars_core::with_match_physical_integer_polars_type;
use polars_expr::dispatch::{int_range, int_range_bounds};
use polars_utils::pl_str::PlSmallStr;

use super::compute_node_prelude::*;
use super::in_memory_sink::InMemorySinkNode;
use super::in_memory_source::in_memory_morsel_size;
use crate::morsel::SourceToken;

/// Generates `int_range(start, end, step)` from single-value `start` and `end` inputs.
pub struct IntRangeNode {
    name: PlSmallStr,
    dtype: DataType,
    step: i64,
    state: IntRangeState,
}

enum IntRangeState {
    GatheringBounds {
        start: InMemorySinkNode,
        end: InMemorySinkNode,
    },
    Emitting {
        /// The first element of the next morsel.
        start: i128,
        end: i128,
        remaining: usize,
        seq: MorselSeq,
    },
    Done,
}

impl IntRangeNode {
    pub fn new(
        name: PlSmallStr,
        dtype: DataType,
        step: i64,
        start_schema: Arc<Schema>,
        end_schema: Arc<Schema>,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    ) -> Self {
        Self {
            name,
            dtype,
            step,
            state: IntRangeState::GatheringBounds {
                start: InMemorySinkNode::new(start_schema, task_metrics.clone()),
                end: InMemorySinkNode::new(end_schema, task_metrics),
            },
        }
    }
}

impl ComputeNode for IntRangeNode {
    fn name(&self) -> &str {
        "int-range"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 2 && send.len() == 1);

        if send[0] == PortState::Done {
            self.state = IntRangeState::Done;
        }

        if let IntRangeState::GatheringBounds { start, end } = &mut self.state
            && recv.iter().all(|p| *p == PortState::Done)
        {
            let start = start.get_output()?.unwrap().columns()[0].clone();
            let end = end.get_output()?.unwrap().columns()[0].clone();
            let (start, end) = with_match_physical_integer_polars_type!(&self.dtype, |$T| {
                let (start, end) = int_range_bounds::<$T>(&start, &end)?;
                let start = i128::try_from(start).map_err(
                    |_| polars_err!(ComputeError: "streaming `int_range` start bound {start} does not fit in an i128"),
                )?;
                let end = i128::try_from(end).map_err(
                    |_| polars_err!(ComputeError: "streaming `int_range` end bound {end} does not fit in an i128"),
                )?;
                (start, end)
            });
            self.state = IntRangeState::Emitting {
                start,
                end,
                remaining: int_range_len(start, end, self.step)?,
                seq: MorselSeq::default(),
            };
        }

        match &mut self.state {
            IntRangeState::GatheringBounds { start, end } => {
                start.update_state(&mut recv[0..1], &mut [], state)?;
                end.update_state(&mut recv[1..2], &mut [], state)?;
                send[0] = PortState::Blocked;
            },
            IntRangeState::Emitting { remaining, .. } => {
                recv.fill(PortState::Done);
                send[0] = if *remaining > 0 {
                    PortState::Ready
                } else {
                    PortState::Done
                };
            },
            IntRangeState::Done => {
                recv.fill(PortState::Done);
                send[0] = PortState::Done;
            },
        }
        Ok(())
    }

    fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv_ports: &mut [Option<RecvPort<'_>>],
        send_ports: &mut [Option<SendPort<'_>>],
        state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert!(recv_ports.len() == 2 && send_ports.len() == 1);
        match &mut self.state {
            IntRangeState::GatheringBounds { start, end } => {
                assert!(send_ports[0].is_none());
                if recv_ports[0].is_some() {
                    start.spawn(scope, &mut recv_ports[0..1], &mut [], state, join_handles);
                }
                if recv_ports[1].is_some() {
                    end.spawn(scope, &mut recv_ports[1..2], &mut [], state, join_handles);
                }
            },
            IntRangeState::Emitting {
                start,
                end,
                remaining,
                seq,
            } => {
                assert!(recv_ports.iter().all(|p| p.is_none()));
                let mut send = send_ports[0].take().unwrap().serial();
                let morsel_size = in_memory_morsel_size(*remaining, state.num_pipelines);
                let (name, dtype, step) = (&self.name, &self.dtype, self.step);
                let bound_to_scalar_column = |v: i128| {
                    let v = AnyValue::Int128(v)
                        .strict_cast(dtype)
                        .unwrap()
                        .into_static();
                    Column::new_scalar(name.clone(), Scalar::new(dtype.clone(), v), 1)
                };

                join_handles.push(scope.spawn_task(TaskPriority::Low, async move {
                    let source_token = SourceToken::new();

                    let wait_group = WaitGroup::default();
                    while *remaining > 0 && !source_token.stop_requested() {
                        let height = morsel_size.min(*remaining);
                        // The element after the last may not fit in `dtype`.
                        let morsel_end = if height == *remaining {
                            *end
                        } else {
                            *start + height as i128 * step as i128
                        };
                        let start_sc = bound_to_scalar_column(*start);
                        let end_sc = bound_to_scalar_column(morsel_end);
                        let range = int_range(&[start_sc, end_sc], step, dtype.clone())?;
                        assert_eq!(range.len(), height);
                        debug_assert_eq!(
                            int_range_len(*start, morsel_end, step).expect("invalid range bounds"),
                            range.len(),
                        );
                        let mut morsel = Morsel::new_unregistered(
                            range.into_frame(),
                            *seq,
                            source_token.clone(),
                        );
                        morsel.set_consume_token(wait_group.token());

                        *start = morsel_end;
                        *remaining -= height;
                        *seq = seq.successor();

                        if send.send(morsel).await.is_err() {
                            break;
                        }
                        wait_group.wait().await;
                    }

                    Ok(())
                }));
            },
            IntRangeState::Done => unreachable!(),
        }
    }
}

/// Return the number of elements of `int_range(start, end, step)`.
fn int_range_len(start: i128, end: i128, step: i64) -> PolarsResult<usize> {
    polars_ensure!(step != 0, InvalidOperation: "step must not be zero");
    let (lo, hi) = if step > 0 { (start, end) } else { (end, start) };
    if hi <= lo {
        return Ok(0);
    }
    let (diff, abs_step) = (hi.abs_diff(lo), step.unsigned_abs() as u128);
    let len = diff.div_ceil(abs_step);
    // The last element lies before `end`, the one after it does not.
    usize::try_from(len)
        .map_err(|_| polars_err!(ComputeError: "`int_range` length {len} overflows usize"))
}
