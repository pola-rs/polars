use std::cmp::Reverse;
use std::sync::Arc;

use num_traits::ToPrimitive;
use polars_arrow::array::Array;
use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_async::primitives::linearizer::Linearizer;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::chunked_array::ops::arity::unary_elementwise_values;
use polars_core::prelude::*;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_core::with_match_physical_integer_polars_type;
use polars_error::{PolarsResult, polars_ensure};
use polars_plan::plans::RowGroupStarts;
use polars_utils::IdxSize;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::priority::Priority;
use polars_utils::relaxed_cell::RelaxedCell;

use super::ComputeNode;
use super::sorted_group_by::SortedGroupBy;
use crate::DEFAULT_LINEARIZER_BUFFER_SIZE;
use crate::execute::StreamingExecutionState;
use crate::expression::StreamExpr;
use crate::graph::PortState;
use crate::morsel::{Morsel, MorselSeq, SourceToken};
use crate::pipe::{RecvPort, SendPort};
use crate::utils::morsel_distributor::morsel_distributor;

/// A group-by on an integer key whose input arrives in clusters: no key of a cluster is
/// below a key of an earlier cluster, but the rows within a cluster have any order.
///
/// Once a key above the start of a cluster arrives, the groups below that start are
/// complete. They are aggregated and sent without a hash table.
pub struct ClusteredGroupBy {
    key: PlSmallStr,
    aggs: Arc<[(PlSmallStr, StreamExpr)]>,
    clusters: Arc<RowGroupStarts>,
    /// The received rows whose groups may not be complete.
    pending: Vec<Piece>,
    /// The groups below this start are complete.
    complete_below: i128,
    seq: MorselSeq,
    seq_offset: Arc<RelaxedCell<u64>>,
}

/// Rows whose keys all belong to the cluster that starts at `start`, or that are complete.
struct Piece {
    df: DataFrame,
    start: i128,
    /// The first and last key if the keys are sorted.
    sorted: Option<(i128, i128)>,
}

/// The rows of a morsel.
struct Pieces {
    pieces: Vec<Piece>,
    /// The groups below this start are complete once the morsel arrives.
    complete_below: i128,
}

impl Pieces {
    /// `starts` holds the smallest key of each cluster in ascending order.
    fn new(df: DataFrame, key: &str, starts: &[i128]) -> PolarsResult<Self> {
        let keys = df.column(key)?.as_materialized_series().to_physical_repr();
        polars_ensure!(
            keys.null_count() == 0,
            ComputeError: "column {key:?} has nulls, but its Parquet statistics say it has none"
        );
        with_match_physical_integer_polars_type!(keys.dtype(), |$T| {
            let keys: &ChunkedArray<$T> = keys.as_ref().as_ref().as_ref();
            Self::split(&df, keys, starts)
        })
    }

    fn split<T: PolarsIntegerType>(
        df: &DataFrame,
        keys: &ChunkedArray<T>,
        starts: &[i128],
    ) -> PolarsResult<Self>
    where
        ChunkedArray<T>: ChunkAgg<T::Native>,
    {
        let is_sorted = is_sorted(keys);
        let (min, max) = if is_sorted {
            keys.first().zip(keys.last()).unwrap()
        } else {
            keys.min_max().unwrap()
        };
        let (min, max) = (as_i128(min), as_i128(max));

        let next = starts.partition_point(|start| *start < max);
        let complete_below = starts[next.saturating_sub(1)];
        let mut cuts = vec![];
        if min < complete_below {
            cuts.push(complete_below);
        }
        if min < max && starts.get(next) == Some(&max) {
            cuts.push(max);
        }

        let cluster = starts.partition_point(|start| *start <= min);
        let mut start = starts[cluster.saturating_sub(1)];
        let mut from = min;
        let mut pieces = Vec::with_capacity(cuts.len() + 1);
        for cut in cuts.into_iter().map(Some).chain([None]) {
            let mask = || {
                unary_elementwise_values(keys, |v| {
                    let v = as_i128(v);
                    v >= from && cut.is_none_or(|cut| v < cut)
                })
            };
            let (df, sorted) = if from == min && cut.is_none() {
                (df.clone(), is_sorted.then_some((min, max)))
            } else if is_sorted {
                let offset = count_below(keys, from);
                let end = cut.map_or(keys.len(), |cut| count_below(keys, cut));
                let df = df.slice(Slice::Positive {
                    offset,
                    len: end - offset,
                });
                let key = |idx| as_i128(keys.get(idx).unwrap());
                (df, (offset < end).then(|| (key(offset), key(end - 1))))
            } else {
                (df.filter_seq(&mask())?, None)
            };
            if df.height() > 0 {
                pieces.push(Piece { df, start, sorted });
            }
            if let Some(cut) = cut {
                (start, from) = (cut, cut);
            }
        }
        Ok(Self {
            pieces,
            complete_below,
        })
    }
}

fn as_i128(key: impl ToPrimitive) -> i128 {
    key.to_i128().unwrap()
}

fn is_sorted<T: PolarsIntegerType>(keys: &ChunkedArray<T>) -> bool {
    let mut last = None;
    let mut arrays = keys.downcast_iter().filter(|arr| !arr.is_empty());
    arrays.all(|arr| {
        let values = arr.values().as_slice();
        let follows = last.is_none_or(|last| last <= values[0]);
        last = values.last().copied();
        follows && values.is_sorted()
    })
}

/// The number of keys below `bound` at the start of sorted keys.
fn count_below<T: PolarsIntegerType>(keys: &ChunkedArray<T>, bound: i128) -> usize {
    let arrays = keys.downcast_iter();
    arrays
        .map(|arr| arr.values().partition_point(|v| as_i128(*v) < bound))
        .sum()
}

/// All rows of some groups.
struct Unit {
    df: DataFrame,
    is_sorted: bool,
}

impl Unit {
    fn new(pieces: Vec<Piece>) -> Option<Self> {
        if pieces.is_empty() {
            return None;
        }
        let mut last = i128::MIN;
        let is_sorted = pieces.iter().all(|piece| {
            piece.sorted.is_some_and(|(first, next_last)| {
                let follows = last <= first;
                last = next_last;
                follows
            })
        });
        let df = accumulate_dataframes_vertical_unchecked(pieces.into_iter().map(|p| p.df));
        Some(Self { df, is_sorted })
    }

    async fn aggregate(
        self,
        key: &PlSmallStr,
        aggs: &[(PlSmallStr, StreamExpr)],
        state: &StreamingExecutionState,
        idxs: &mut Vec<IdxSize>,
    ) -> PolarsResult<DataFrame> {
        let df = if self.is_sorted {
            self.df
        } else {
            let options = SortMultipleOptions::default()
                .with_multithreaded(false)
                .with_maintain_order(true);
            let by = self.df.column(key)?.clone();
            self.df.sort_impl(vec![by], options, None)?
        };
        SortedGroupBy::evaluate_one(key, aggs, &state.in_memory_exec_state, idxs, df, None).await
    }
}

impl ClusteredGroupBy {
    pub fn new(
        key: PlSmallStr,
        aggs: Arc<[(PlSmallStr, StreamExpr)]>,
        clusters: Arc<RowGroupStarts>,
    ) -> Self {
        Self {
            key,
            aggs,
            clusters,
            pending: Vec::new(),
            complete_below: i128::MIN,
            seq: MorselSeq::default(),
            seq_offset: Arc::default(),
        }
    }
}

impl ComputeNode for ClusteredGroupBy {
    fn name(&self) -> &str {
        "clustered-group-by"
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
            self.pending.clear();
        } else if recv[0] == PortState::Done {
            send[0] = if self.pending.is_empty() {
                PortState::Done
            } else {
                PortState::Ready
            };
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
        state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert!(recv_ports.len() == 1 && send_ports.len() == 1);
        let Self {
            key,
            aggs,
            clusters,
            pending,
            complete_below,
            seq: last_seq,
            seq_offset,
        } = self;
        let (key, aggs, starts) = (&*key, &*aggs, &*clusters.starts);

        let Some(recv) = recv_ports[0].take() else {
            let unit = Unit::new(std::mem::take(pending)).unwrap();
            let mut send = send_ports[0].take().unwrap().serial();
            let seq = last_seq.successor().offset_by_u64(seq_offset.load());
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                let df = unit.aggregate(key, aggs, state, &mut Vec::new()).await?;
                let morsel = Morsel::new_unregistered(df, seq, SourceToken::new());
                _ = send.send(morsel).await;
                Ok(())
            }));
            return;
        };

        let receivers = recv.parallel();
        let senders = send_ports[0].take().unwrap().parallel();
        let (mut linearizer, inserters) =
            Linearizer::new(receivers.len(), *DEFAULT_LINEARIZER_BUFFER_SIZE);
        let (mut distributor, distr_receivers) =
            morsel_distributor(senders.len(), 1, seq_offset.clone());

        // Split the morsels at the starts of clusters.
        for (mut recv, mut inserter) in receivers.into_iter().zip(inserters) {
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                while let Ok(morsel) = recv.recv().await {
                    let (df, seq, source_token, consume_token) = morsel.into_inner();
                    let df = df.into_df().await;
                    if df.height() == 0 {
                        continue;
                    }
                    let pieces = Pieces::new(df, key, starts)?;
                    let item = Priority(Reverse(seq), (pieces, source_token));
                    if inserter.insert(item).await.is_err() {
                        break;
                    }
                    drop(consume_token);
                }
                Ok(())
            }));
        }

        // Collect the rows of complete groups.
        join_handles.push(scope.spawn_task(TaskPriority::High, async move {
            while let Some(Priority(Reverse(seq), (new, source_token))) = linearizer.get().await {
                *last_seq = seq;
                pending.extend(new.pieces);
                if new.complete_below <= *complete_below {
                    continue;
                }
                *complete_below = new.complete_below;
                let complete = pending.extract_if(.., |piece| piece.start < new.complete_below);
                if let Some(Unit { df, is_sorted }) = Unit::new(complete.collect()) {
                    let morsel = Morsel::new_unregistered(df, seq, source_token);
                    if distributor.send((morsel, is_sorted)).await.is_err() {
                        break;
                    }
                }
            }
            Ok(())
        }));

        // Aggregate them.
        for (mut send, mut recv) in senders.into_iter().zip(distr_receivers) {
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                let wait_group = WaitGroup::default();
                let mut idxs = Vec::new();
                while let Ok((morsel, is_sorted)) = recv.recv().await {
                    let mut morsel = morsel
                        .async_try_map::<PolarsError, _, _>(async |df| {
                            let unit = Unit { df, is_sorted };
                            unit.aggregate(key, aggs, state, &mut idxs).await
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

#[cfg(test)]
mod tests {
    use super::*;

    /// The start and keys of each piece, and the start below which groups are complete.
    fn split(keys: &[i64]) -> (Vec<(i128, Vec<i64>)>, i128) {
        let df = DataFrame::new(keys.len(), vec![Column::new("k".into(), keys)]).unwrap();
        let Pieces {
            pieces,
            complete_below,
        } = Pieces::new(df, "k", &[0, 10, 20, 30]).unwrap();
        let pieces = pieces
            .into_iter()
            .map(|piece| {
                let keys = piece.df.column("k").unwrap().i64().unwrap();
                let keys: Vec<i64> = keys.into_no_null_iter().collect();
                if let Some((first, last)) = piece.sorted {
                    assert!(keys.is_sorted());
                    assert_eq!((first, last), (keys[0] as _, keys[keys.len() - 1] as _));
                }
                (piece.start, keys)
            })
            .collect();
        (pieces, complete_below)
    }

    #[test]
    fn test_split_at_cluster_starts() {
        // Within a cluster.
        assert_eq!(split(&[3, 4]), (vec![(0, vec![3, 4])], 0));
        assert_eq!(split(&[10, 12]), (vec![(10, vec![10, 12])], 10));
        // The start of the next cluster does not complete the group before it.
        assert_eq!(split(&[0]), (vec![(0, vec![0])], 0));
        assert_eq!(split(&[10, 10]), (vec![(10, vec![10, 10])], 0));
        let expected = (vec![(0, vec![9, 9]), (10, vec![10])], 0);
        assert_eq!(split(&[9, 9, 10]), expected);
        // Several clusters, sorted or not.
        let expected = (
            vec![(0, vec![5, 10, 15]), (20, vec![25]), (30, vec![30])],
            20,
        );
        assert_eq!(split(&[5, 10, 15, 25, 30]), expected);
        let expected = (
            vec![(0, vec![15, 5, 10]), (20, vec![25]), (30, vec![30])],
            20,
        );
        assert_eq!(split(&[15, 30, 5, 25, 10]), expected);
        // No key in the cluster that the morsel reaches.
        let expected = (vec![(0, vec![5]), (30, vec![30])], 20);
        assert_eq!(split(&[30, 5]), expected);
        assert_eq!(split(&[35, 31]), (vec![(30, vec![35, 31])], 30));
    }
}
