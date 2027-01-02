use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use polars_async::primitives::distributor_channel::distributor_channel;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::prelude::ChunkCompareIneq;
use polars_ops::frame::_merge_sorted_dfs;

use crate::DEFAULT_DISTRIBUTOR_BUFFER_SIZE;
use crate::morsel::{SourceToken, get_ideal_morsel_size};
use crate::nodes::compute_node_prelude::*;

/// Performs `merge_sorted` with the last column being regarded as the key column. This key column
/// is also popped in the send pipe.
pub struct MergeSortedNode {
    seq: MorselSeq,

    starting_nulls: bool,

    maintain_order: bool,

    // Whether the inputs will not produce any more morsels.
    left_input_done: bool,
    right_input_done: bool,

    // Not yet merged buffers.
    left_unmerged: VecDeque<DataFrame>,
    right_unmerged: VecDeque<DataFrame>,
}

impl MergeSortedNode {
    pub fn new(maintain_order: bool) -> Self {
        Self {
            seq: MorselSeq::default(),

            starting_nulls: false,

            maintain_order,

            left_input_done: false,
            right_input_done: false,

            left_unmerged: VecDeque::new(),
            right_unmerged: VecDeque::new(),
        }
    }
}

/// Find a part amongst both unmerged buffers which is mergeable.
///
/// This returns `None` if there is nothing mergeable at this point.
fn find_mergeable(
    left_unmerged: &mut VecDeque<DataFrame>,
    right_unmerged: &mut VecDeque<DataFrame>,

    is_first: bool,
    starting_nulls: &mut bool,
    maintain_order: bool,
) -> PolarsResult<Option<(DataFrame, DataFrame)>> {
    fn first_non_empty(vd: &mut VecDeque<DataFrame>) -> Option<DataFrame> {
        let mut df = vd.pop_front()?;
        while df.height() == 0 {
            df = vd.pop_front()?;
        }
        Some(df)
    }

    loop {
        let (mut left, mut right) = match (
            first_non_empty(left_unmerged),
            first_non_empty(right_unmerged),
        ) {
            (Some(l), Some(r)) => (l, r),
            (Some(l), None) => {
                left_unmerged.push_front(l);
                return Ok(None);
            },
            (None, Some(r)) => {
                right_unmerged.push_front(r);
                return Ok(None);
            },
            (None, None) => return Ok(None),
        };

        let left_key = left.columns().last().unwrap();
        let right_key = right.columns().last().unwrap();

        let left_null_count = left_key.null_count();
        let right_null_count = right_key.null_count();

        let has_nulls = left_null_count > 0 || right_null_count > 0;

        // If we are on the first morsel we need to decide whether we have
        // nulls first or not.
        if is_first
            && has_nulls
            && (left_key.head(Some(1)).has_nulls() || right_key.head(Some(1)).has_nulls())
        {
            *starting_nulls = true;
        }

        // For both left and right, find row index of the minimum of the maxima
        // of the left and right key columns. We can safely merge until this
        // point.
        let mut left_cutoff = left.height();
        let mut right_cutoff = right.height();

        let left_key_last = left_key.tail(Some(1));
        let right_key_last = right_key.tail(Some(1));

        // We already made sure we had data to work with.
        assert!(!left_key_last.is_empty());
        assert!(!right_key_last.is_empty());

        if has_nulls {
            let left_is_all_nulls = left_null_count == left.height();
            if *starting_nulls {
                left_cutoff = left_null_count;
                right_cutoff = if maintain_order && left_is_all_nulls {
                    // Hold back the right-side nulls for now, because more
                    // leading left-side nulls may follow in the next morsel.
                    0
                } else {
                    right_null_count
                };
            } else {
                // If there are ending nulls then first do things without the
                // nulls and then repeat with only the nulls.
                let right_is_all_nulls = right_null_count == right.height();

                match (left_is_all_nulls, right_is_all_nulls) {
                    (false, false) => {
                        let left_nulls;
                        let right_nulls;
                        (left, left_nulls) =
                            left.split_at((left.height() - left_null_count) as i64);
                        (right, right_nulls) =
                            right.split_at((right.height() - right_null_count) as i64);

                        left_unmerged.push_front(left_nulls);
                        left_unmerged.push_front(left);
                        right_unmerged.push_front(right_nulls);
                        right_unmerged.push_front(right);
                        continue;
                    },
                    (true, false) => left_cutoff = 0,
                    (false, true) => right_cutoff = 0,
                    (true, true) => {},
                }
                if maintain_order && left_is_all_nulls {
                    right_cutoff -= right_null_count;
                }
            }
        } else if left_key_last.lt(&right_key_last)?.all() {
            // @TODO: This is essentially search sorted, but that does not
            // support categoricals at moment.
            if maintain_order {
                // When maintaining order, hold back right-side rows with keys
                // equal to left's max, since more left rows with that key may
                // arrive in later morsels.
                let gte_mask = right_key.gt_eq(&left_key_last)?;
                right_cutoff = gte_mask.first_true_idx().unwrap_or(gte_mask.len());
            } else {
                let gt_mask = right_key.gt(&left_key_last)?;
                right_cutoff = gt_mask.first_true_idx().unwrap_or(gt_mask.len());
            }
        } else if left_key_last.gt(&right_key_last)?.all() {
            // @TODO: This is essentially search sorted, but that does not
            // support categoricals at moment.
            let gt_mask = left_key.gt(&right_key_last)?;
            left_cutoff = gt_mask.first_true_idx().unwrap_or(gt_mask.len());
        } else if maintain_order {
            // Keys are equal at both maxima. Hold back right-side rows with
            // keys equal to the shared maximum to ensure left-biased ordering.
            let gte_mask = right_key.gt_eq(&left_key_last)?;
            right_cutoff = gte_mask.first_true_idx().unwrap_or(gte_mask.len());
        }

        let left_mergeable: DataFrame;
        let right_mergeable: DataFrame;
        (left_mergeable, left) = left.split_at(left_cutoff as i64);
        (right_mergeable, right) = right.split_at(right_cutoff as i64);

        if left.height() > 0 {
            left_unmerged.push_front(left);
        }
        if right.height() > 0 {
            right_unmerged.push_front(right);
        }

        return Ok(Some((left_mergeable, right_mergeable)));
    }
}

fn remove_key_column(df: &mut DataFrame) {
    // SAFETY:
    // - We only pop so height stays same.
    // - We only pop so no new name collisions.
    // - We clear schema afterwards.
    unsafe { df.columns_mut().pop().unwrap() };
}

impl ComputeNode for MergeSortedNode {
    fn name(&self) -> &str {
        "merge-sorted"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert_eq!(send.len(), 1);
        assert_eq!(recv.len(), 2);

        // Abstraction: we merge buffer state with port state so we can map
        // to one three possible 'effective' states:
        // no data now (_blocked); data available (); or no data anymore (_done)
        self.left_input_done = recv[0] == PortState::Done;
        self.right_input_done = recv[1] == PortState::Done;
        let left_done = self.left_input_done && self.left_unmerged.is_empty();
        let right_done = self.right_input_done && self.right_unmerged.is_empty();

        // We're done when the output is done or both sides are done.
        if send[0] == PortState::Done || (left_done && right_done) {
            recv[0] = PortState::Done;
            recv[1] = PortState::Done;
            send[0] = PortState::Done;
            return Ok(());
        }

        // Each port is ready to proceed unless one of the other ports is effectively
        // blocked. For example:
        // - [Blocked with empty buffer, Ready] [Ready] returns [Ready, Blocked] [Blocked]
        // - [Blocked with non-empty buffer, Ready] [Ready] returns [Ready, Ready, Ready]
        let send_blocked = send[0] == PortState::Blocked;
        let left_blocked = recv[0] == PortState::Blocked && self.left_unmerged.is_empty();
        let right_blocked = recv[1] == PortState::Blocked && self.right_unmerged.is_empty();
        send[0] = if left_blocked || right_blocked {
            PortState::Blocked
        } else {
            PortState::Ready
        };
        recv[0] = if send_blocked || right_blocked {
            PortState::Blocked
        } else {
            PortState::Ready
        };
        recv[1] = if send_blocked || left_blocked {
            PortState::Blocked
        } else {
            PortState::Ready
        };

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
        assert_eq!(recv_ports.len(), 2);
        assert_eq!(send_ports.len(), 1);

        let send = send_ports[0].take().unwrap().parallel();

        let seq = &mut self.seq;
        let starting_nulls = &mut self.starting_nulls;
        let maintain_order = self.maintain_order;
        let left_input_done = self.left_input_done;
        let right_input_done = self.right_input_done;
        let left_unmerged = &mut self.left_unmerged;
        let right_unmerged = &mut self.right_unmerged;

        match (recv_ports[0].take(), recv_ports[1].take()) {
            // If we do not need to merge or flush anymore, just start passing the port in
            // parallel.
            (Some(port), None) | (None, Some(port))
                if left_unmerged.is_empty() && right_unmerged.is_empty() =>
            {
                let recv = port.parallel();
                join_handles.extend(recv.into_iter().zip(send).map(|(mut recv, mut send)| {
                    let seq = *seq;
                    scope.spawn_task(TaskPriority::High, async move {
                        while let Ok(mut morsel) = recv.recv().await {
                            // Ensure the morsel sequence id stream is monotone non-decreasing.
                            let seq = morsel.seq().offset_by(seq);
                            morsel.set_seq(seq);

                            remove_key_column(&mut *morsel.df_mut().await);
                            if send.send(morsel).await.is_err() {
                                break;
                            }
                        }

                        Ok(())
                    })
                }));
            },

            // This is the base case. Either:
            // - Both streams are still open and we still need to merge.
            // - One or both streams are closed stream is closed and we still have some buffered
            // data.
            (left, right) => {
                async fn buffer_unmerged(
                    port: &mut PortReceiver,
                    unmerged: &mut VecDeque<DataFrame>,
                ) {
                    // If a stop was requested, we need to buffer the remaining
                    // morsels and trigger a phase transition.

                    while let Ok(morsel) = port.recv().await {
                        // Request the port stop producing morsels.
                        morsel.source_token().stop();
                        // Buffer all the morsels that were already produced.
                        unmerged.push_back(morsel.into_df().await);
                    }
                }

                let (mut distributor, dist_recv) =
                    distributor_channel(send.len(), *DEFAULT_DISTRIBUTOR_BUFFER_SIZE);

                let mut left = left.map(|p| p.serial());
                let mut right = right.map(|p| p.serial());

                let workers_closed = SourceToken::new();
                let active_workers = Arc::new(AtomicUsize::new(send.len()));

                let workers_closed_prod = workers_closed.clone();
                join_handles.push(scope.spawn_task(TaskPriority::Low, async move {
                    let source_token = SourceToken::new();

                    async fn recv_or_closed(
                        port: &mut PortReceiver,
                        workers_closed: &SourceToken,
                    ) -> Option<Morsel> {
                        tokio::select! {
                            biased;
                            _ = workers_closed.stop_requested_wait() => None,
                            res = port.recv() => res.ok(),
                        }
                    }

                    // While we can still load data for the empty side.
                    while (left.is_some() || right.is_some())
                        && !(left.is_none() && left_unmerged.is_empty())
                        && !(right.is_none() && right_unmerged.is_empty())
                    {
                        // If we have morsels from both input ports, find until where we can merge
                        // them and send that on to be merged.
                        while let Some((left_mergeable, right_mergeable)) = find_mergeable(
                            left_unmerged,
                            right_unmerged,
                            seq.to_u64() == 0,
                            starting_nulls,
                            maintain_order,
                        )? {
                            let left_mergeable = Morsel::new_unregistered(
                                left_mergeable,
                                *seq,
                                source_token.clone(),
                            );
                            *seq = seq.successor();

                            if distributor
                                .send((left_mergeable, right_mergeable))
                                .await
                                .is_err()
                            {
                                return Ok(());
                            };
                        }

                        if source_token.stop_requested() {
                            // Request that a port stops producing morsels and buffers all the
                            // remaining morsels.
                            if let Some(p) = &mut left {
                                buffer_unmerged(p, left_unmerged).await;
                            }
                            if let Some(p) = &mut right {
                                buffer_unmerged(p, right_unmerged).await;
                            }
                            break;
                        }

                        assert!(left_unmerged.is_empty() || right_unmerged.is_empty());
                        let (empty_port, empty_unmerged) = match (
                            left_unmerged.is_empty(),
                            right_unmerged.is_empty(),
                            left.as_mut(),
                            right.as_mut(),
                        ) {
                            (true, _, Some(left), _) => (left, &mut *left_unmerged),
                            (_, true, _, Some(right)) => (right, &mut *right_unmerged),

                            // If the port that is empty is closed, we don't need to merge anymore.
                            _ => break,
                        };

                        // Try to get a new morsel from the empty side.
                        let Some(m) = recv_or_closed(empty_port, &workers_closed_prod).await else {
                            if workers_closed_prod.stop_requested() {
                                return Ok(());
                            }
                            if let Some(p) = &mut left {
                                buffer_unmerged(p, left_unmerged).await;
                            }
                            if let Some(p) = &mut right {
                                buffer_unmerged(p, right_unmerged).await;
                            }
                            break;
                        };
                        empty_unmerged.push_back(m.into_df().await);
                    }

                    // Clear out buffers until we cannot anymore. This helps allows us to go to the
                    // parallel case faster.
                    while let Some((left_mergeable, right_mergeable)) = find_mergeable(
                        left_unmerged,
                        right_unmerged,
                        seq.to_u64() == 0,
                        starting_nulls,
                        maintain_order,
                    )? {
                        let left_mergeable =
                            Morsel::new_unregistered(left_mergeable, *seq, source_token.clone());
                        *seq = seq.successor();

                        if distributor
                            .send((left_mergeable, right_mergeable))
                            .await
                            .is_err()
                        {
                            return Ok(());
                        };
                    }

                    // If one of the ports is done and does not have buffered data anymore, we
                    // flush the data on the other side. After this point, this node just pipes
                    // data through.
                    let pass = if left_input_done && left_unmerged.is_empty() {
                        Some((right.as_mut(), &mut *right_unmerged))
                    } else if right_input_done && right_unmerged.is_empty() {
                        Some((left.as_mut(), &mut *left_unmerged))
                    } else {
                        None
                    };
                    if let Some((pass_port, pass_unmerged)) = pass {
                        for df in std::mem::take(pass_unmerged) {
                            if workers_closed_prod.stop_requested() {
                                return Ok(());
                            }
                            let m = Morsel::new_unregistered(df, *seq, source_token.clone());
                            *seq = seq.successor();
                            if distributor.send((m, DataFrame::empty())).await.is_err() {
                                return Ok(());
                            }
                        }

                        // Start passing on the port that is still open.
                        if let Some(pass_port) = pass_port {
                            while let Some(mut m) =
                                recv_or_closed(pass_port, &workers_closed_prod).await
                            {
                                if source_token.stop_requested() {
                                    m.source_token().stop();
                                }
                                m.set_seq(*seq);
                                *seq = seq.successor();
                                if distributor.send((m, DataFrame::empty())).await.is_err() {
                                    return Ok(());
                                }
                            }
                        }
                    } else {
                        // One side is blocked and has no buffered data, so nothing more can be
                        // merged in this phase. Stop the other side and buffer what it produced.
                        if let Some(p) = &mut left {
                            buffer_unmerged(p, left_unmerged).await;
                        }
                        if let Some(p) = &mut right {
                            buffer_unmerged(p, right_unmerged).await;
                        }
                    }

                    Ok(())
                }));

                struct WorkerGuard {
                    active_workers: Arc<AtomicUsize>,
                    workers_closed: SourceToken,
                }
                impl Drop for WorkerGuard {
                    fn drop(&mut self) {
                        if self.active_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
                            self.workers_closed.stop();
                        }
                    }
                }

                // Task that actually merges the two dataframes. Since this merge might be very
                // expensive, this is split over several tasks.
                join_handles.extend(dist_recv.into_iter().zip(send).map(|(mut recv, mut send)| {
                    let ideal_morsel_size = get_ideal_morsel_size();
                    let _worker_guard = WorkerGuard {
                        active_workers: active_workers.clone(),
                        workers_closed: workers_closed.clone(),
                    };
                    scope.spawn_task(TaskPriority::High, async move {
                        let _guard = _worker_guard;
                        let wait_group = WaitGroup::default();
                        loop {
                            let item = tokio::select! {
                                biased;
                                _ = send.closed() => return Ok(()),
                                res = recv.recv() => match res {
                                    Ok(item) => item,
                                    Err(_) => break,
                                },
                            };
                            let (mut left, mut right) = item;
                            // When we are flushing the buffer, we will just send one morsel from
                            // the input. We don't want to mess with the source token or wait group
                            // and just pass it on.
                            if right.shape_has_zero() {
                                remove_key_column(&mut *left.df_mut().await);

                                if send.send(left).await.is_err() {
                                    return Ok(());
                                }
                                continue;
                            }

                            let (left_sf, seq, source_token, _) = left.into_inner();
                            let mut left = left_sf.into_df().await;
                            let left_s = left
                                .columns()
                                .last()
                                .unwrap()
                                .as_materialized_series()
                                .clone();
                            let right_s = right
                                .columns()
                                .last()
                                .unwrap()
                                .as_materialized_series()
                                .clone();

                            remove_key_column(&mut left);
                            remove_key_column(&mut right);

                            let merged =
                                _merge_sorted_dfs(&left, &right, &left_s, &right_s, false)?;

                            if ideal_morsel_size > 1 && merged.height() > ideal_morsel_size {
                                // The merged dataframe will have at most doubled in size from the
                                // input so we can divide by half.
                                let (m1, m2) = merged.split_at((merged.height() / 2) as i64);

                                // MorselSeq have to be monotonically non-decreasing so we can
                                // pass the same sequence token twice.
                                let morsel =
                                    Morsel::new_unregistered(m1, seq, source_token.clone());
                                if send.send(morsel).await.is_err() {
                                    break;
                                }
                                let mut morsel =
                                    Morsel::new_unregistered(m2, seq, source_token.clone());
                                morsel.set_consume_token(wait_group.token());
                                if send.send(morsel).await.is_err() {
                                    break;
                                }
                            } else {
                                let mut morsel =
                                    Morsel::new_unregistered(merged, seq, source_token.clone());
                                morsel.set_consume_token(wait_group.token());
                                if send.send(morsel).await.is_err() {
                                    break;
                                }
                            }
                            wait_group.wait().await;
                        }

                        Ok(())
                    })
                }));
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use polars_core::prelude::*;
    use polars_utils::slice_enum::Slice;

    use super::*;
    use crate::graph::Graph;
    use crate::nodes::in_memory_sink::InMemorySinkNode;
    use crate::nodes::in_memory_source::InMemorySourceNode;
    use crate::nodes::streaming_slice::StreamingSliceNode;

    #[test]
    fn test_merge_sorted_empty_input_with_limit_no_deadlock() {
        let df_left = df!(
            "a" => (0i64..3600).collect::<Vec<_>>(),
            "key" => (0i64..3600).collect::<Vec<_>>(),
        )
        .unwrap();
        let df_right = df_left.clear();
        let df_offset = df!("n" => [1i64]).unwrap();
        let left_arc = Arc::new(df_left);
        let right_arc = Arc::new(df_right);
        let offset_arc = Arc::new(df_offset);

        for _ in 0..1000 {
            let mut graph = Graph::with_capacity(6);
            let dummy_metrics = crate::metrics::NodeMetricsRegistry {
                graph_key: Default::default(),
                graph_metrics: None,
            };
            let left_src = graph.add_node(
                InMemorySourceNode::new(left_arc.clone(), MorselSeq::default()),
                [],
            );
            let offset_src = graph.add_node(
                InMemorySourceNode::new(offset_arc.clone(), MorselSeq::default()),
                [],
            );
            let shift = graph.add_node(
                crate::nodes::shift::ShiftNode::new(
                    Arc::new(left_arc.schema().as_ref().clone()),
                    Arc::new(offset_arc.schema().as_ref().clone()),
                    false,
                    &dummy_metrics,
                ),
                [(left_src, 0), (offset_src, 0)],
            );
            let right_src = graph.add_node(
                InMemorySourceNode::new(right_arc.clone(), MorselSeq::default()),
                [],
            );
            let merge = graph.add_node(
                MergeSortedNode::new(true),
                [(shift, 0), (right_src, 0)],
            );
            let slice = graph.add_node(
                StreamingSliceNode::new(Some(Slice::Positive {
                    offset: 0,
                    len: 1,
                })),
                [(merge, 0)],
            );
            let sink = graph.add_node(
                InMemorySinkNode::new(
                    Arc::new(Schema::from_iter([("a".into(), DataType::Int64)])),
                    &dummy_metrics,
                ),
                [(slice, 0)],
            );

            let results = polars_core::runtime::RAYON
                .block_on(|| crate::execute::execute_graph(&mut graph, None, 2))
                .unwrap();
            let out = &results[sink];
            assert_eq!(out.height(), 1);
            assert_eq!(out.column("a").unwrap().i64().unwrap().get(0), None);
        }
    }
}
