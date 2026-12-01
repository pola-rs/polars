use std::sync::Arc;

use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::frame::DataFrame;
use polars_core::prelude::{Column, GroupsType, IntoColumn};
use polars_core::schema::Schema;
use polars_core::series::Series;
use polars_error::{PolarsError, PolarsResult};
use polars_expr::EvictIdx;
use polars_expr::reduce::{GroupRun, GroupedReduction};
use polars_expr::state::ExecutionState;
use polars_ops::series::rle_lengths_parted;
use polars_utils::IdxSize;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;
use polars_utils::slice_enum::Slice;

use super::ComputeNode;
use crate::DEFAULT_DISTRIBUTOR_BUFFER_SIZE;
use crate::execute::StreamingExecutionState;
use crate::expression::StreamExpr;
use crate::graph::PortState;
use crate::morsel::{Morsel, MorselSeq, SourceToken, get_ideal_morsel_size};
use crate::pipe::{RecvPort, SendPort};
use crate::utils::morsel_distributor::morsel_distributor;

/// A grouped reduction with the columns of the node's input it reduces, and its output name.
pub struct SortedReduction {
    pub reduction: Box<dyn GroupedReduction>,
    pub cols: Vec<PlSmallStr>,
    pub name: PlSmallStr,
}

/// How a morsel's groups are aggregated.
#[derive(Clone)]
pub enum SortedAggs {
    /// Expressions evaluated on the groups.
    Eval(Arc<[(PlSmallStr, StreamExpr)]>),
    /// Grouped reductions, updated with the runs of rows of each group.
    Reduce(Arc<Vec<SortedReduction>>),
}

/// The state a task reuses over morsels.
struct Local {
    /// The lengths of the groups.
    idxs: Vec<IdxSize>,
    reductions: Vec<Box<dyn GroupedReduction>>,
    /// The row offsets at which the chunks of the columns of a reduction end.
    cuts: Vec<usize>,
    /// The runs of the groups in a chunk, and the starts (relative to the chunk) of their groups:
    /// the group of the run at position `i` starts at `starts[i]`.
    runs: Vec<GroupRun>,
    starts: Vec<IdxSize>,
    /// The runs of the groups of a unit that is one range: group `g` is run `g`. Valid for the
    /// current unit once `full_runs_ready`.
    full_runs: Vec<GroupRun>,
    full_runs_ready: bool,
    /// `0..n`, only ever extended: the ids of consecutive groups.
    ident: Vec<IdxSize>,
    /// `0..n`: the rows to reduce, and their groups, for reductions without runs.
    subset: Vec<IdxSize>,
    group_idxs: Vec<IdxSize>,
}

/// The values of `column` at the ascending, in-bounds `idxs`. A column of several chunks is taken
/// from chunk by chunk: it is not made one chunk first, which costs a copy of all its rows.
fn take_ascending(column: &Column, idxs: &[IdxSize]) -> Column {
    let series = column.as_materialized_series();
    if series.n_chunks() == 1 || idxs.is_empty() {
        // SAFETY: the indexes are in bounds.
        return unsafe { column.take_slice_unchecked(idxs) };
    }
    let mut out: Option<Series> = None;
    let (mut start, mut i) = (0, 0);
    for len in series.chunk_lengths() {
        let end = start + len;
        let j = i + idxs[i..].partition_point(|x| (*x as usize) < end);
        if j > i {
            let rel = idxs[i..j]
                .iter()
                .map(|x| *x - start as IdxSize)
                .collect::<Vec<_>>();
            // SAFETY: the indexes are in bounds.
            let part = unsafe { series.slice((start as i64, len)).take_slice_unchecked(&rel) };
            match &mut out {
                None => out = Some(part),
                Some(out) => {
                    out.append_owned(part).unwrap();
                },
            }
            i = j;
        }
        start = end;
    }
    out.unwrap().into_column()
}

/// Makes `v` start with `0..n`.
fn extend_identity(v: &mut Vec<IdxSize>, n: usize) {
    if v.len() < n {
        let start = v.len() as IdxSize;
        v.extend(start..n as IdxSize);
    }
}

impl Local {
    fn new(aggs: &SortedAggs) -> Self {
        let reductions = match aggs {
            SortedAggs::Eval(_) => Vec::new(),
            SortedAggs::Reduce(r) => r.iter().map(|r| r.reduction.new_empty()).collect(),
        };
        Self {
            idxs: Vec::new(),
            reductions,
            cuts: Vec::new(),
            runs: Vec::new(),
            starts: Vec::new(),
            full_runs: Vec::new(),
            full_runs_ready: false,
            ident: Vec::new(),
            subset: Vec::new(),
            group_idxs: Vec::new(),
        }
    }
}

/// The rows a unit of work, cut from the buffer, has at least, in ideal morsel sizes, if the runs
/// are long. A morsel handed over costs a roundtrip through the workers and what follows them,
/// more than the work on it when its groups are few.
const MIN_UNIT_MORSELS: usize = 8;

/// Whether the first `n` rows of `key` are mostly in runs longer than a few dozen rows, judged
/// from pairs of rows that are a few rows apart.
fn mostly_long_runs(key: &Series, n: usize) -> bool {
    const PAIRS: usize = 16;
    const GAP: usize = 16;
    if n <= GAP {
        return false;
    }
    let same = (0..PAIRS)
        .filter(|j| {
            let i = j * (n - GAP) / PAIRS;
            let (a, b) = (key.get(i), key.get(i + GAP));
            matches!((a, b), (Ok(a), Ok(b)) if a == b)
        })
        .count();
    same * 2 > PAIRS
}

/// The start of the last run of `key`, which is parted: equal values are contiguous, so the rows
/// equal to the last one are a suffix, and a binary search finds the first of them. For any order
/// of the runs, and for equal values of any type, as a struct of the columns of several keys.
fn last_run_start(key: &Series) -> usize {
    let last = key.get(key.len() - 1).unwrap();
    let (mut lo, mut hi) = (0, key.len() - 1);
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if key.get(mid).unwrap() == last {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    lo
}

pub struct SortedGroupBy {
    buf_df: DataFrame,

    seq: MorselSeq,

    key: PlSmallStr,
    aggs: SortedAggs,

    /// The slice of the groups not yet sent, `None` if it selects every group.
    slice: Option<Slice>,
    seq_offset: Arc<RelaxedCell<u64>>,
}
impl SortedGroupBy {
    pub fn new(
        key: PlSmallStr,
        aggs: SortedAggs,
        slice: Option<Slice>,
        input_schema: Arc<Schema>,
    ) -> Self {
        assert!(slice.is_none_or(|s| s.is_positive()));
        let buf_df = DataFrame::empty_with_arc_schema(input_schema.clone());
        Self {
            buf_df,
            seq: MorselSeq::default(),
            key,
            aggs,
            slice,
            seq_offset: Arc::default(),
        }
    }

    async fn evaluate_one(
        key: &str,
        aggs: &SortedAggs,
        state: &ExecutionState,
        local: &mut Local,
        df: DataFrame,
        windows_slice: Option<Slice>,
    ) -> PolarsResult<DataFrame> {
        let idxs = &mut local.idxs;
        let column = df.column(key).unwrap();
        rle_lengths_parted(column, idxs).unwrap();

        let windows_range = windows_slice.map_or(0..idxs.len(), |s| s.resolve(idxs.len()));
        let windows_offset = windows_range.start;
        let windows_length = windows_range.len();

        let df_offset = idxs[..windows_offset].iter().sum::<IdxSize>();
        let df_height = idxs[windows_offset..][..windows_length]
            .iter()
            .sum::<IdxSize>();

        let df = df.slice((df_offset as usize, df_height as usize));
        idxs.truncate(windows_offset + windows_length);
        idxs.drain(..windows_offset);

        let num_groups = idxs.len();
        let mut columns = Vec::new();

        match aggs {
            SortedAggs::Eval(aggs) => {
                let mut offset = 0;
                let groups = idxs
                    .iter()
                    .map(|i| {
                        let start = offset;
                        offset += i;
                        [start, *i]
                    })
                    .collect();
                let groups = GroupsType::new_slice(groups, false, true).into_sliceable();

                let mut offset = 0;
                idxs.iter_mut().for_each(|idx| {
                    let v = *idx;
                    *idx = offset;
                    offset += v;
                });

                let column = df.column(key).unwrap();
                columns.push(take_ascending(column, idxs));

                for (name, agg) in aggs.iter() {
                    let mut agg = agg.evaluate_on_groups(&df, &groups, state).await?;
                    let agg = agg.finalize();
                    columns.push(agg.with_name(name.clone()));
                }
            },
            SortedAggs::Reduce(reductions) => {
                let height = df.height();

                // Reductions without runs get the group of every row.
                if local.reductions.iter().any(|r| !r.supports_runs()) {
                    local.group_idxs.clear();
                    for (g, len) in idxs.iter().enumerate() {
                        local
                            .group_idxs
                            .resize(local.group_idxs.len() + *len as usize, g as IdxSize);
                    }
                }

                // The lengths of the groups become their starts.
                let mut offset = 0;
                idxs.iter_mut().for_each(|idx| {
                    let v = *idx;
                    *idx = offset;
                    offset += v;
                });
                let group_starts: &[IdxSize] = idxs;
                local.full_runs_ready = false;
                let column = df.column(key).unwrap();
                columns.push(take_ascending(column, group_starts));

                for (spec, reduction) in reductions.iter().zip(local.reductions.iter_mut()) {
                    reduction.resize(num_groups as IdxSize);
                    if num_groups > 0 {
                        let cols = spec
                            .cols
                            .iter()
                            .map(|c| df.column(c))
                            .collect::<PolarsResult<Vec<_>>>()?;

                        // The reductions need single chunks. Feed them the ranges between the
                        // ends of the chunks of the columns one at a time: a group in several
                        // ranges keeps its state, and a first or last value is taken in order.
                        local.cuts.clear();
                        for c in &cols {
                            let mut end = 0;
                            for len in c.as_materialized_series().chunk_lengths() {
                                end += len;
                                local.cuts.push(end);
                            }
                        }
                        local.cuts.sort_unstable();
                        local.cuts.dedup();

                        let mut a = 0;
                        for &b in &local.cuts {
                            if b <= a {
                                continue;
                            }
                            let n = b - a;
                            let in_cols = cols
                                .iter()
                                .map(|c| {
                                    let c = if n == height {
                                        (*c).clone()
                                    } else {
                                        c.slice((a as i64, n))
                                    };
                                    if c.n_chunks() > 1 { c.rechunk() } else { c }
                                })
                                .collect::<Vec<_>>();
                            let in_cols = in_cols.iter().collect::<Vec<_>>();
                            // SAFETY: the rows and groups are in bounds, the runs are those of
                            // the groups in the rows, and no group is evicted.
                            unsafe {
                                if reduction.supports_runs() && a == 0 && b == height {
                                    // The whole unit: group `g` is run `g`, which all the
                                    // reductions share.
                                    if !local.full_runs_ready {
                                        local.full_runs.clear();
                                        local.full_runs.extend((0..num_groups).map(|g| {
                                            GroupRun {
                                                pos: g as IdxSize,
                                                len: group_starts
                                                    .get(g + 1)
                                                    .map_or(height as IdxSize, |s| *s)
                                                    - group_starts[g],
                                            }
                                        }));
                                        extend_identity(&mut local.ident, num_groups);
                                        local.full_runs_ready = true;
                                    }
                                    reduction.update_groups_runs(
                                        &in_cols,
                                        group_starts,
                                        EvictIdx::cast_slice(&local.ident[..num_groups]),
                                        &local.full_runs,
                                        0,
                                    )?;
                                } else if reduction.supports_runs() {
                                    // The groups with rows in `a..b`.
                                    let g0 = group_starts.partition_point(|s| *s as usize <= a) - 1;
                                    let g1 = group_starts.partition_point(|s| (*s as usize) < b);
                                    let group_end = |g: usize| {
                                        group_starts
                                            .get(g + 1)
                                            .map_or(height, |s| *s as usize)
                                            .min(b)
                                    };
                                    local.runs.clear();
                                    local.runs.extend((g0..g1).map(|g| GroupRun {
                                        pos: (g - g0) as IdxSize,
                                        len: (group_end(g) - (group_starts[g] as usize).max(a))
                                            as IdxSize,
                                    }));
                                    local.starts.clear();
                                    local.starts.extend(
                                        group_starts[g0..g1].iter().map(|s| {
                                            (*s as usize).max(a) as IdxSize - a as IdxSize
                                        }),
                                    );
                                    extend_identity(&mut local.ident, g1);
                                    reduction.update_groups_runs(
                                        &in_cols,
                                        &local.starts,
                                        EvictIdx::cast_slice(&local.ident[g0..g1]),
                                        &local.runs,
                                        0,
                                    )?;
                                } else {
                                    extend_identity(&mut local.subset, n);
                                    reduction.update_groups_subset(
                                        &in_cols,
                                        &local.subset[..n],
                                        &local.group_idxs[a..b],
                                        0,
                                    )?;
                                }
                            }
                            a = b;
                        }
                    }
                    columns.push(reduction.finalize()?.with_name(spec.name.clone()).into());
                }
            },
        }

        Ok(unsafe { DataFrame::new_unchecked(num_groups, columns) })
    }
}

impl ComputeNode for SortedGroupBy {
    fn name(&self) -> &str {
        "sorted-group-by"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 1 && send.len() == 1);

        if self.slice.is_some_and(|s| s.is_empty()) {
            recv[0] = PortState::Done;
            send[0] = PortState::Done;
            std::mem::take(&mut self.buf_df);
        }

        if send[0] == PortState::Done {
            recv[0] = PortState::Done;
            std::mem::take(&mut self.buf_df);
        } else if recv[0] == PortState::Done {
            if self.buf_df.height() == 0 {
                send[0] = PortState::Done;
            } else {
                send[0] = PortState::Ready;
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
        state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        assert!(recv_ports.len() == 1 && send_ports.len() == 1);

        let Some(recv) = recv_ports[0].take() else {
            // We no longer have to receive data. Finalize and send all remaining data.
            assert!(self.buf_df.height() > 0);
            assert!(self.slice.is_none_or(|s| !s.is_empty()));
            let mut send = send_ports[0].take().unwrap().serial();
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                let df = Self::evaluate_one(
                    &self.key,
                    &self.aggs,
                    &state.in_memory_exec_state,
                    &mut Local::new(&self.aggs),
                    std::mem::take(&mut self.buf_df),
                    self.slice,
                )
                .await?;

                _ = send
                    .send(Morsel::new_unregistered(
                        df,
                        self.seq.successor().offset_by_u64(self.seq_offset.load()),
                        SourceToken::new(),
                    ))
                    .await;

                Ok(())
            }));
            return;
        };

        let mut recv = recv.serial();
        let send = send_ports[0].take().unwrap().parallel();

        let (mut distributor, rxs) = morsel_distributor(
            send.len(),
            *DEFAULT_DISTRIBUTOR_BUFFER_SIZE,
            self.seq_offset.clone(),
        );

        // Worker tasks.
        //
        // These evaluate the aggregations.
        join_handles.extend(rxs.into_iter().zip(send).map(|(mut rx, mut tx)| {
            let wg = WaitGroup::default();
            let key = self.key.clone();
            let aggs = self.aggs.clone();
            let state = state.in_memory_exec_state.split();
            let mut local = Local::new(&self.aggs);
            scope.spawn_task(TaskPriority::High, async move {
                while let Ok((mut morsel, windows_slice)) = rx.recv().await {
                    morsel = morsel
                        .async_try_map::<PolarsError, _, _>(async |df| {
                            Self::evaluate_one(&key, &aggs, &state, &mut local, df, windows_slice)
                                .await
                        })
                        .await?;
                    morsel.set_consume_token(wg.token());

                    if tx.send(morsel).await.is_err() {
                        break;
                    }
                    wg.wait().await;
                }

                Ok(())
            })
        }));

        // Distributor task.
        //
        // This finds boundaries to distribute to worker threads over.
        let min_unit_rows = MIN_UNIT_MORSELS * get_ideal_morsel_size();
        join_handles.push(scope.spawn_task(TaskPriority::High, async move {
            while let Ok(morsel) = recv.recv().await
                && self.slice.is_none_or(|s| !s.is_empty())
            {
                let (sf, seq, source_token, wait_token) = morsel.into_inner();
                let df = sf.into_df().await;
                self.seq = seq;
                drop(wait_token);

                if df.height() == 0 {
                    continue;
                }

                self.buf_df.vstack_mut_owned(df).unwrap();

                let buf_key_column = self.buf_df.column(&self.key).unwrap();
                let fst = buf_key_column.get(0).unwrap();
                let lst = buf_key_column.get(buf_key_column.len() - 1).unwrap();

                if fst == lst {
                    continue;
                }

                let buf_key_column = buf_key_column.as_materialized_series().clone();
                let num_flushable = last_run_start(&buf_key_column);

                // Wait for more rows if the groups are few: the rest is cut once the input ends.
                if (num_flushable as usize) < min_unit_rows
                    && mostly_long_runs(&buf_key_column, num_flushable as usize)
                {
                    continue;
                }

                let df;
                (df, self.buf_df) = self.buf_df.split_at(num_flushable as i64);

                let windows_slice = self.slice;

                if let Some(slice) = windows_slice {
                    let buf_key_column = buf_key_column.head(Some(num_flushable as usize));

                    // The keys are only parted: count the runs, not the distinct values.
                    let mut run_lengths = Vec::new();
                    rle_lengths_parted(&buf_key_column.into_column(), &mut run_lengths)?;
                    let num_uniq_values = run_lengths.len();

                    let range;
                    (range, self.slice) = slice.split_front(num_uniq_values);

                    // Fast path: Slice allows skipping the entire morsel.
                    if range.is_empty() {
                        continue;
                    }
                }

                if distributor
                    .send((
                        Morsel::new_unregistered(df, seq, source_token),
                        windows_slice,
                    ))
                    .await
                    .is_err()
                {
                    break;
                }
            }

            Ok(())
        }));
    }
}
