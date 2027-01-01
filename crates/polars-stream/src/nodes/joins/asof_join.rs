use std::cmp::Ordering;
use std::collections::VecDeque;

use AsofStrategy::*;
use polars_arrow::array::builder::ShareStrategy;
use polars_arrow::array::{
    Array, ArrayRef, BinaryViewArray, FixedSizeListArray, LargeUnionArray, ListArray, StructArray,
    Utf8ViewArray,
};
use polars_arrow::bitmap::MutableBitmap;
use polars_arrow::datatypes::PhysicalType;
use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_async::primitives::distributor_channel as dc;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::prelude::row_encode::_get_rows_encoded_ca;
use polars_core::prelude::*;
use polars_core::series::builder::SeriesBuilder;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_defs::join::{AsOfOptions, AsofStrategy, JoinArgs, JoinType};
use polars_ooc::{RandomSpillContext, memory_manager};
use polars_ops::frame::is_sorted::DataFrameIsSorted;
use polars_ops::frame::{
    _asof_key_to_physical, _check_asof_columns, _finish_join, _join_asof_dispatch,
};
use polars_ops::series::{rle_lengths, rle_lengths_helper_ca};
use polars_utils::itertools::Itertools;
use polars_utils::scratch_vec::ScratchVec;
use polars_utils::sort::reorder_cmp;

use crate::DEFAULT_DISTRIBUTOR_BUFFER_SIZE;
use crate::execute::StreamingExecutionState;
use crate::graph::PortState;
use crate::metrics::NodeMetricsRegistry;
use crate::morsel::{Morsel, MorselSeq, SourceToken, get_ideal_morsel_size};
use crate::nodes::ComputeNode;
use crate::nodes::joins::utils::{
    JoinPayload, SpillFrameSearchBuffer, stop_and_take_pipe_contents,
};
use crate::pipe::{PortReceiver, PortSender, RecvPort, SendPort};

/// Right rows a task reads from disk at once, as a multiple of the largest of the left rows and the
/// ideal morsel size. It first narrows down a larger number of rows to those that match.
const MAX_RIGHT_CHUNKS_IN_MEMORY: usize = 4;

const ROW_ENCODED_COL_NAME: PlSmallStr = PlSmallStr::from_static("__PL_ASOF_JOIN_BY");

#[derive(Debug)]
pub struct AsOfJoinSideParams {
    pub on: PlSmallStr,
    pub tmp_key_col: Option<PlSmallStr>,
}

impl AsOfJoinSideParams {
    fn key_col(&self) -> &PlSmallStr {
        self.tmp_key_col.as_ref().unwrap_or(&self.on)
    }
}

#[derive(Debug)]
struct AsOfJoinParams {
    left: AsOfJoinSideParams,
    right: AsOfJoinSideParams,
    by_descending: Vec<bool>,
    by_nulls_last: Vec<bool>,
    args: JoinArgs,
    payloads: Option<(JoinPayload, JoinPayload)>,
}

impl AsOfJoinParams {
    fn as_of_options(&self) -> &AsOfOptions {
        let JoinType::AsOf(ref options) = self.args.how else {
            unreachable!();
        };
        options
    }

    fn left_by(&self) -> &[PlSmallStr] {
        self.as_of_options()
            .left_by
            .as_ref()
            .map_or(&[], |x| &x[..])
    }

    fn right_by(&self) -> &[PlSmallStr] {
        self.as_of_options()
            .right_by
            .as_ref()
            .map_or(&[], |x| &x[..])
    }
}

#[derive(Debug, Default, PartialEq)]
enum AsOfJoinState {
    #[default]
    Running,
    FlushInputBuffer,
    Done,
}

#[derive(Debug)]
pub struct AsOfJoinNode {
    params: AsOfJoinParams,
    state: AsOfJoinState,
    /// We may need to stash a morsel on the left side whenever we do not
    /// have enough data on the right side, but the right side is empty.
    /// In these cases, we stash that morsel here.
    left_buffer: VecDeque<DataFrame>,
    /// Buffer of the live range of right AsOf join rows.
    right_buffer: SpillFrameSearchBuffer,
    output_seq: MorselSeq,
    // Slots to store the last row with a key of the previous morsel.
    // Used to check that each side is sorted across morsel boundaries.
    last_non_null_row_left: Option<DataFrame>,
    last_row_right: Option<DataFrame>,
}

impl AsOfJoinNode {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        left_input_schema: Arc<Schema>,
        right_input_schema: Arc<Schema>,
        projected_output: Option<&Arc<Schema>>,
        left_on: PlSmallStr,
        right_on: PlSmallStr,
        tmp_left_key_col: Option<PlSmallStr>,
        tmp_right_key_col: Option<PlSmallStr>,
        by_descending: Option<Vec<bool>>,
        by_nulls_last: Option<Vec<bool>>,
        args: JoinArgs,
        metrics: &NodeMetricsRegistry,
    ) -> PolarsResult<Self> {
        let JoinType::AsOf(ref options) = args.how else {
            unreachable!();
        };
        assert!({
            let by_len = || options.left_by.as_ref().unwrap().len();
            let by_all_none = options.left_by.is_none()
                && options.right_by.is_none()
                && by_descending.is_none()
                && by_nulls_last.is_none();
            by_all_none
                || (options.right_by.as_ref().unwrap().len() == by_len()
                    && by_descending.as_ref().unwrap().len() == by_len()
                    && by_nulls_last.as_ref().unwrap().len() == by_len())
        });

        let left_key_col = tmp_left_key_col.as_ref().unwrap_or(&left_on);
        let right_key_col = tmp_right_key_col.as_ref().unwrap_or(&right_on);
        let left_key_dtype = left_input_schema.get(left_key_col).unwrap();
        let right_key_dtype = right_input_schema.get(right_key_col).unwrap();
        assert_eq!(left_key_dtype, right_key_dtype);
        let empty_key = |dtype| _asof_key_to_physical(&Series::new_empty(PlSmallStr::EMPTY, dtype));
        _check_asof_columns(
            &empty_key(left_key_dtype)?,
            &empty_key(right_key_dtype)?,
            options.tolerance.is_some(),
            false, // Sortedness is checked on the data
            options.left_by.is_some(),
        )?;
        let payloads = projected_output.map(|output| {
            JoinPayload::for_join(
                &left_input_schema,
                &right_input_schema,
                output,
                args.suffix(),
                |name| tmp_left_key_col.as_ref() == Some(name),
                |name| {
                    tmp_right_key_col.as_ref() == Some(name)
                        || options
                            .right_by
                            .as_ref()
                            .is_some_and(|by| by.contains(name))
                        || (args.should_coalesce() && left_on == right_on && name == &right_on)
                },
            )
        });
        let left = AsOfJoinSideParams {
            on: left_on,
            tmp_key_col: tmp_left_key_col,
        };
        let right = AsOfJoinSideParams {
            on: right_on,
            tmp_key_col: tmp_right_key_col,
        };

        let params = AsOfJoinParams {
            left,
            right,
            by_descending: by_descending.unwrap_or_default(),
            by_nulls_last: by_nulls_last.unwrap_or_default(),
            args,
            payloads,
        };
        Ok(AsOfJoinNode {
            params,
            state: AsOfJoinState::default(),
            left_buffer: Default::default(),
            right_buffer: SpillFrameSearchBuffer::empty_with_schema(
                right_input_schema,
                metrics.spill_context("asof-join-search-buffer".into(), RandomSpillContext::new),
            ),
            output_seq: Default::default(),
            last_non_null_row_left: None,
            last_row_right: None,
        })
    }
}

impl ComputeNode for AsOfJoinNode {
    fn name(&self) -> &str {
        "asof-join"
    }

    fn update_state(
        &mut self,
        recv: &mut [PortState],
        send: &mut [PortState],
        _state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        assert!(recv.len() == 2 && send.len() == 1);

        if send[0] == PortState::Done {
            self.state = AsOfJoinState::Done;
        }

        if self.state == AsOfJoinState::Running && recv[0] == PortState::Done {
            self.state = AsOfJoinState::FlushInputBuffer;
        }

        if self.state == AsOfJoinState::FlushInputBuffer && self.left_buffer.is_empty() {
            self.state = AsOfJoinState::Done;
        }

        let recv0_blocked = recv[0] == PortState::Blocked;
        let recv1_blocked = recv[1] == PortState::Blocked;
        let send_blocked = send[0] == PortState::Blocked;
        match self.state {
            AsOfJoinState::Running => {
                recv[0] = PortState::Ready;
                recv[1] = PortState::Ready;
                send[0] = PortState::Ready;
                if recv0_blocked {
                    recv[1] = PortState::Blocked;
                    send[0] = PortState::Blocked;
                }
                if recv1_blocked {
                    recv[0] = PortState::Blocked;
                    send[0] = PortState::Blocked;
                }
                if send_blocked {
                    recv[0] = PortState::Blocked;
                    recv[1] = PortState::Blocked;
                }
            },
            AsOfJoinState::FlushInputBuffer => {
                recv[0] = PortState::Done;
                recv[1] = PortState::Ready;
                send[0] = PortState::Ready;
                if recv1_blocked {
                    send[0] = PortState::Blocked;
                }
                if send_blocked {
                    recv[1] = PortState::Blocked;
                }
            },
            AsOfJoinState::Done => {
                recv.fill(PortState::Done);
                send[0] = PortState::Done;
                self.left_buffer = VecDeque::new();
                self.right_buffer = self.right_buffer.empty_clone();
            },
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
        assert!(recv_ports.len() == 2 && send_ports.len() == 1);

        match &self.state {
            AsOfJoinState::Running | AsOfJoinState::FlushInputBuffer => {
                let params = &self.params;
                let recv_left = match self.state {
                    AsOfJoinState::Running => Some(recv_ports[0].take().unwrap().serial()),
                    _ => None,
                };
                let recv_right = recv_ports[1].take().map(RecvPort::serial);
                let send = send_ports[0].take().unwrap().parallel();
                let (distributor, dist_recv) =
                    dc::distributor_channel(send.len(), *DEFAULT_DISTRIBUTOR_BUFFER_SIZE);
                let left_buffer = &mut self.left_buffer;
                let right_buffer = &mut self.right_buffer;
                let output_seq = &mut self.output_seq;
                let last_non_null_row_left = &mut self.last_non_null_row_left;
                let last_row_right = &mut self.last_row_right;
                join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                    distribute_work_task(
                        recv_left,
                        recv_right,
                        distributor,
                        left_buffer,
                        right_buffer,
                        output_seq,
                        last_non_null_row_left,
                        last_row_right,
                        params,
                    )
                    .await
                }));

                join_handles.extend(dist_recv.into_iter().zip(send).map(|(recv, send)| {
                    scope.spawn_task(TaskPriority::High, async move {
                        compute_and_emit_task(recv, send, params).await
                    })
                }));
            },
            AsOfJoinState::Done => {
                unreachable!();
            },
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn distribute_work_task(
    mut recv_left: Option<PortReceiver>,
    mut recv_right: Option<PortReceiver>,
    mut distributor: dc::Sender<(DataFrame, SpillFrameSearchBuffer, MorselSeq, SourceToken)>,
    left_buffer: &mut VecDeque<DataFrame>,
    right_buffer: &mut SpillFrameSearchBuffer,
    output_seq: &mut MorselSeq,
    last_non_null_row_left: &mut Option<DataFrame>,
    last_row_right: &mut Option<DataFrame>,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    let source_token = SourceToken::new();
    let right_done = recv_right.is_none();

    loop {
        if source_token.stop_requested() {
            for sf in stop_and_take_pipe_contents(recv_left.as_mut()).await {
                left_buffer.push_back(sf.into_df().await);
            }
            right_buffer
                .stop_and_buffer_from_pipe(recv_right.as_mut())
                .await;
            return Ok(());
        }

        let (left_df, st) = if let Some(df) = left_buffer.pop_front() {
            (df, source_token.clone())
        } else if let Some(ref mut recv) = recv_left
            && let Ok(m) = recv.recv().await
        {
            let (sf, _, st, _) = m.into_inner();
            (sf.into_df().await, st)
        } else {
            right_buffer
                .stop_and_buffer_from_pipe(recv_right.as_mut())
                .await;
            return Ok(());
        };

        while need_more_right_side(&left_df, right_buffer, params).await? && !right_done {
            if let Some(ref mut recv) = recv_right
                && let Ok(morsel_right) = recv.recv().await
            {
                right_buffer.push_sf(morsel_right.into_sf()).await;
            } else {
                // The right pipe is empty at this stage, we will need to wait for
                // a new stage and try again.
                left_buffer.push_front(left_df);
                for sf in stop_and_take_pipe_contents(recv_left.as_mut()).await {
                    left_buffer.push_back(sf.into_df().await);
                }
                return Ok(());
            }
        }

        if params.as_of_options().check_sortedness {
            check_left_continuity(last_non_null_row_left, &left_df, params)?;
        }

        if !params.as_of_options().check_sortedness {
            // If we need to check sortedness, we cannot prune the right side
            // yet, because the worker task still needs to check the internal
            // sortedness of this right chunk.
            prune_right_side(&left_df, right_buffer, 0, last_row_right, params).await?;
        }
        if distributor
            .send((left_df.clone(), right_buffer.clone(), *output_seq, st))
            .await
            .is_err()
        {
            return Ok(());
        }
        *output_seq = output_seq.successor();
        prune_right_side(
            &left_df,
            right_buffer,
            left_df.height().saturating_sub(1),
            last_row_right,
            params,
        )
        .await?;
    }
}

/// Check that the first row of the DataFrame is in order with respect to the value in prev_row.
fn check_left_continuity(
    last_non_null_row: &mut Option<DataFrame>,
    df: &DataFrame,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    if df.height() == 0 {
        return Ok(());
    }

    let key_col_name = params.left.key_col();
    let sorted_by = SortedBy::new(params.left_by(), Some(key_col_name), params);
    let project = df.select(sorted_by.columns.iter().cloned())?;
    let first_non_null_at = project.column(key_col_name)?.first_non_null();
    let first_non_null_row = first_non_null_at.map(|at| project.slice((at, 1)));
    check_continuity(last_non_null_row.clone(), first_non_null_row, &sorted_by)?;

    // Store the last non-null row of this DataFrame for the next check.
    if let Some(pos) = project.column(key_col_name)?.last_non_null() {
        *last_non_null_row = Some(project.slice((pos, 1)));
    }
    Ok(())
}

/// Check that the first row of the buffer is in order with respect to the row before it,
/// `last_row`, and set that to the last row before `split_at_idx`.
///
/// The order within the buffer is checked when it is joined.
async fn check_right_continuity(
    last_row: &mut Option<DataFrame>,
    dfsb: &SpillFrameSearchBuffer,
    split_at_idx: usize,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    if dfsb.is_empty() {
        return Ok(());
    }
    let sorted_by = SortedBy::new(params.right_by(), Some(params.right.key_col()), params);
    let row = async |idx| {
        let df = dfsb.slice(idx, 1).into_df().await;
        df.select(sorted_by.columns.iter().cloned())
    };
    if last_row.is_some() {
        check_continuity(last_row.clone(), Some(row(0).await?), &sorted_by)?;
    }
    if split_at_idx > 0 {
        *last_row = Some(row(split_at_idx - 1).await?);
    }
    Ok(())
}

fn check_continuity(
    before_split_point_row: Option<DataFrame>,
    after_split_point_row: Option<DataFrame>,
    sorted_by: &SortedBy,
) -> PolarsResult<()> {
    if let Some(before_split_point) = before_split_point_row
        && let Some(after_split_point) = after_split_point_row
        && !sorted_by.is_sorted(&before_split_point.vstack(&after_split_point)?)?
    {
        return Err(not_sorted_err());
    }
    Ok(())
}

/// The columns an input is sorted by, each of them once.
struct SortedBy {
    columns: Vec<PlSmallStr>,
    descending: Vec<bool>,
    nulls_last: Vec<bool>,
}

impl SortedBy {
    fn new(by: &[PlSmallStr], on: Option<&PlSmallStr>, params: &AsOfJoinParams) -> Self {
        let options = params.by_descending.iter().zip(&params.by_nulls_last);
        let on = on.map(|on| (on, (&false, &false)));
        let (mut columns, mut descending, mut nulls_last) = (Vec::new(), Vec::new(), Vec::new());
        for (column, (column_descending, column_nulls_last)) in by.iter().zip(options).chain(on) {
            if !columns.contains(column) {
                columns.push(column.clone());
                descending.push(*column_descending);
                nulls_last.push(*column_nulls_last);
            }
        }
        Self {
            columns,
            descending,
            nulls_last,
        }
    }

    fn is_sorted(&self, df: &DataFrame) -> PolarsResult<bool> {
        df.is_sorted(&self.columns, &self.descending, &self.nulls_last)
    }
}

/// Do we need more values on the right side before we can compute the AsOf join
/// between the right side and the complete left side?
async fn need_more_right_side(
    left: &DataFrame,
    right: &SpillFrameSearchBuffer,
    params: &AsOfJoinParams,
) -> PolarsResult<bool> {
    let left_key = left.column(params.left.key_col())?;
    // A null key never matches, so the rows after this one do not need the right side.
    let Some(left_row_idx) = left_key.last_non_null() else {
        return Ok(false);
    };
    if right.height() == 0 {
        return Ok(true);
    }

    let options = params.as_of_options();

    // Comparing with the last right row is enough in most cases. A search would unspill frames of
    // the buffer for every right morsel.
    let right_row_idx = right.height() - 1;
    let by_iter = Iterator::zip(params.left_by().iter(), params.right_by().iter());
    let reorder_iter = Iterator::zip(params.by_descending.iter(), params.by_nulls_last.iter());
    for ((left_by, right_by), (descending, nulls_last)) in Iterator::zip(by_iter, reorder_iter) {
        let left_by_col = left.column(left_by)?.as_materialized_series();
        // SAFETY: The indices are of rows of `left` and `right`.
        let left_group = unsafe { left_by_col.get_unchecked(left_row_idx) };
        let right_group = unsafe { right.get_unchecked(right_by, right_row_idx).await };
        match reorder_cmp(&right_group, &left_group, *descending, *nulls_last) {
            Ordering::Less => return Ok(true),
            Ordering::Equal => {},
            Ordering::Greater => return Ok(false),
        }
    }

    // SAFETY: The indices are of rows of `left` and `right`.
    let left_val = unsafe { left_key.get_unchecked(left_row_idx) };
    let key_col = params.right.key_col();
    let right_val = unsafe { right.get_unchecked(key_col, right_row_idx).await };
    let is_past_left = match (options.strategy, options.allow_eq) {
        (Forward, true) | (Backward, false) => right_val >= left_val,
        (Forward, false) | (Backward, true) | (Nearest, _) => right_val > left_val,
    };
    if !is_past_left || options.strategy != Nearest {
        return Ok(!is_past_left);
    }

    // In the Nearest case, there may be a chunk of consecutive equal values following the match
    // value on the left side.  In this case, the AsOf join is greedy and should search until the
    // *end* of that chunk.
    let (start, end) = find_right_group(left, left_row_idx, right, params).await?;
    let first_greater = right
        .binary_search(|x| *x > left_val, key_col, start..end)
        .await;
    // SAFETY: The last row of the group is greater.
    let first_greater_val = unsafe { right.get_unchecked(key_col, first_greater).await };
    Ok(first_greater_val >= right_val)
}

/// The range of the right rows in the same group as a left row.
async fn find_right_group(
    left: &DataFrame,
    left_row_idx: usize,
    right: &SpillFrameSearchBuffer,
    params: &AsOfJoinParams,
) -> PolarsResult<(usize, usize)> {
    let mut start = 0;
    let mut end = right.height();
    let by_iter = Iterator::zip(params.left_by().iter(), params.right_by().iter());
    let reorder_iter = Iterator::zip(params.by_descending.iter(), params.by_nulls_last.iter());
    for ((left_by, right_by), (descending, nulls_last)) in Iterator::zip(by_iter, reorder_iter) {
        let left_by_col = left.column(left_by)?.as_materialized_series();
        // SAFETY: The callers pass the index of a row of `left`.
        let group_val = unsafe { left_by_col.get_unchecked(left_row_idx) };
        let cmp =
            move |a: &AnyValue<'_>, b: &AnyValue<'_>| reorder_cmp(a, b, *descending, *nulls_last);
        start = right
            .binary_search(|x| cmp(x, &group_val).is_ge(), right_by, start..end)
            .await;
        end = right
            .binary_search(|x| cmp(x, &group_val).is_gt(), right_by, start..end)
            .await;
    }
    Ok((start, end))
}

/// Prune right-side rows that are no longer needed using a specific left row as the
/// pruning reference point.
async fn prune_right_side(
    left: &DataFrame,
    right: &mut SpillFrameSearchBuffer,
    left_row_idx: usize,
    last_row: &mut Option<DataFrame>,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    if left.height() == 0 || right.height() == 0 {
        return Ok(());
    }

    let (start, end) = find_right_group(left, left_row_idx, right, params).await?;
    let left_key = left.column(params.left.key_col())?.as_materialized_series();
    // SAFETY: We checked earlier that the dataframes are not empty
    let key_val = unsafe { left_key.get_unchecked(left_row_idx) };
    let options = params.as_of_options();
    let looks_back = matches!(options.strategy, Backward | Nearest);
    // Of the rows before this one, only the last can still match.
    let mut right_range_start = if looks_back == options.allow_eq {
        right
            .binary_search(|x| *x > key_val, params.right.key_col(), start..end)
            .await
    } else {
        right
            .binary_search(|x| *x >= key_val, params.right.key_col(), start..end)
            .await
    };
    if looks_back {
        right_range_start = right_range_start.saturating_sub(1).max(start);
    }

    if params.as_of_options().check_sortedness {
        check_right_continuity(last_row, right, right_range_start, params).await?;
    }
    right.split_at(right_range_start);
    Ok(())
}

async fn compute_and_emit_task(
    mut dist_recv: dc::Receiver<(DataFrame, SpillFrameSearchBuffer, MorselSeq, SourceToken)>,
    mut send: PortSender,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    let wait_group = WaitGroup::default();
    let mut scratch1 = ScratchVec::default();
    let mut scratch2 = ScratchVec::default();
    while let Ok((left_df, right_dfsb, seq, st)) = dist_recv.recv().await {
        let out =
            compute_asof_join(left_df, right_dfsb, params, &mut scratch1, &mut scratch2).await?;
        let mut morsel = Morsel::new_unregistered(out, seq, st);
        morsel.set_consume_token(wait_group.token());
        if send.send(morsel).await.is_err() {
            return Ok(());
        }
        wait_group.wait().await;
    }
    Ok(())
}

/// Encodes the "by" group columns of a DataFrame for sorted group traversal.
///
/// Provides run-length group boundaries and value comparison, abstracting over
/// the single-column and multi-column cases.
struct ByGroups<'a> {
    kind: GroupEncodingKind,
    /// Run-lengths of consecutive equal group values (in sorted order).
    run_lengths: &'a mut Vec<IdxSize>,
}

enum GroupEncodingKind {
    /// Single by-column stored directly.
    Single(Column),
    /// Multiple by-columns merged into a row-encoded binary column for comparison.
    Multi(ChunkedArray<BinaryOffsetType>),
}

impl<'a> ByGroups<'a> {
    fn find_groups(
        df: &DataFrame,
        by: &[PlSmallStr],
        run_lengths: &'a mut ScratchVec<IdxSize>,
        params: &AsOfJoinParams,
    ) -> PolarsResult<Self> {
        let run_lengths = run_lengths.get();
        let kind = match by {
            [col_name] => {
                let col = df.column(col_name)?;
                rle_lengths(col, run_lengths)?;
                GroupEncodingKind::Single(col.clone())
            },
            _ => {
                let cols = by
                    .iter()
                    .map(|n| df.column(n).unwrap().clone())
                    .collect_vec();
                let encoded = _get_rows_encoded_ca(
                    ROW_ENCODED_COL_NAME,
                    &cols,
                    &params.by_descending,
                    &params.by_nulls_last,
                    true,
                )?;
                rle_lengths_helper_ca(&encoded, run_lengths);
                GroupEncodingKind::Multi(encoded)
            },
        };
        Ok(Self { kind, run_lengths })
    }

    /// Returns true if the group value at `idx` is null.
    ///
    /// # Safety
    /// `idx` must be a valid row index.
    unsafe fn is_null_at(&self, idx: usize) -> bool {
        match &self.kind {
            GroupEncodingKind::Single(col) => unsafe { col.get_unchecked(idx) }.is_null(),
            GroupEncodingKind::Multi(enc) => unsafe { enc.get_unchecked(idx) }.is_none(),
        }
    }

    /// Lexicographically compare group `idx` with group `other_idx`.
    ///
    /// # Safety
    /// Both indices must be valid row indices within their respective encodings.
    unsafe fn cmp_at(
        &self,
        self_idx: usize,
        other: &Self,
        other_idx: usize,
        params: &AsOfJoinParams,
    ) -> Ordering {
        match (&self.kind, &other.kind) {
            (GroupEncodingKind::Single(s), GroupEncodingKind::Single(o)) => reorder_cmp(
                &unsafe { s.get_unchecked(self_idx) },
                &unsafe { o.get_unchecked(other_idx) },
                params.by_descending[0],
                params.by_nulls_last[0],
            ),
            (GroupEncodingKind::Multi(s), GroupEncodingKind::Multi(o)) => reorder_cmp(
                &unsafe { s.get_unchecked(self_idx) },
                &unsafe { o.get_unchecked(other_idx) },
                false,
                false,
            ),
            _ => unreachable!("mismatched GroupEncoding kinds"),
        }
    }

    /// Iterates over groups as `(start_row, row_count)` pairs.
    fn iter_groups(&self) -> impl Iterator<Item = (usize, usize)> {
        self.run_lengths.iter().scan(0usize, |offset, &len| {
            let start = *offset;
            *offset += len as usize;
            Some((start, len as usize))
        })
    }
}

fn select_payloads(
    left_df: &mut DataFrame,
    right_df: &mut DataFrame,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    if let Some((left, right)) = &params.payloads {
        *left_df = left.select(left_df);
        *right_df = right.select(right_df);
        return Ok(());
    }

    // Drop any temporary join-key columns that were added before calling _join_asof.
    if let Some(ref col) = params.left.tmp_key_col
        && left_df.schema().contains(col)
    {
        left_df.drop_in_place(col)?;
    }
    if let Some(ref col) = params.right.tmp_key_col
        && right_df.schema().contains(col)
    {
        right_df.drop_in_place(col)?;
    }

    // Only return one set of group columns in the result, and coalesce the key column. The key can
    // be a group column too.
    let coalesces_key = params.args.should_coalesce() && params.left.on == params.right.on;
    let key = coalesces_key.then_some(&params.right.on);
    *right_df = right_df.drop_many(params.right_by().iter().chain(key).cloned());
    Ok(())
}

fn finish_join(
    mut left_df: DataFrame,
    right_df: DataFrame,
    params: &AsOfJoinParams,
) -> PolarsResult<DataFrame> {
    if params.payloads.is_some() {
        left_df.hstack_mut(right_df.columns())?;
        Ok(left_df)
    } else {
        _finish_join(left_df, right_df, params.args.suffix.clone())
    }
}

fn key_to_physical(df: &DataFrame, side: &AsOfJoinSideParams) -> PolarsResult<Column> {
    let key = df.column(side.key_col())?.as_materialized_series();
    Ok(Column::from(_asof_key_to_physical(key)?))
}

/// Calls `f` for every run of left rows in the same group, in order, with the offset and length of
/// the right rows in that group, and the right row in that range that each left row matches.
fn for_each_group_match(
    left_df: &DataFrame,
    right_df: &DataFrame,
    tolerance: Option<&Scalar>,
    params: &AsOfJoinParams,
    left_lengths: &mut ScratchVec<IdxSize>,
    right_lengths: &mut ScratchVec<IdxSize>,
    mut f: impl FnMut(usize, usize, IdxCa) -> PolarsResult<()>,
) -> PolarsResult<()> {
    let options = params.as_of_options();
    let left_key = key_to_physical(left_df, &params.left)?;
    let right_key = key_to_physical(right_df, &params.right)?;
    // Dispatch also validates the matching strategy and tolerance.
    let dispatch = |left_key: &Column, right_key: &Column| {
        _join_asof_dispatch(
            left_key.as_materialized_series(),
            right_key.as_materialized_series(),
            options.strategy,
            tolerance.cloned().map(Scalar::into_value),
            options.allow_eq,
        )
    };
    if params.left_by().is_empty() {
        return f(0, right_df.height(), dispatch(&left_key, &right_key)?);
    }

    // `_join_asof_dispatch` ignores tolerance on string/binary keys.
    _check_asof_columns(
        left_key.as_materialized_series(),
        right_key.as_materialized_series(),
        options.tolerance.is_some(),
        false,
        true,
    )?;

    let left_groups = ByGroups::find_groups(left_df, params.left_by(), left_lengths, params)?;
    let right_groups = ByGroups::find_groups(right_df, params.right_by(), right_lengths, params)?;
    let cmp_at = |left_idx, right_idx| unsafe {
        ByGroups::cmp_at(&left_groups, left_idx, &right_groups, right_idx, params)
    };
    let mut right_groups_iter = right_groups.iter_groups();
    let mut right_group = right_groups_iter.next();

    for (left_start, left_group_len) in left_groups.iter_groups() {
        let right_chunk_len =
            // SAFETY: the iterator results will be in-bounds.
            if unsafe { left_groups.is_null_at(left_start) }  {
                // If the left group is null, then it will have no matches on the right side.
                0
            } else {
                // Advance the right cursor past null groups and any groups that are
                // ordered before the left group.
                let should_bump_right_group =  |right_start| unsafe {
                    right_groups.is_null_at(right_start) || cmp_at(left_start, right_start).is_gt()
                };
                while let Some((right_start, _)) = right_group
                    && should_bump_right_group(right_start)
                {
                    right_group = right_groups_iter.next();
                }
                if let Some((right_start, right_len)) = right_group
                    && cmp_at(left_start, right_start).is_eq()
                {
                    right_len
                } else {
                    // The left group is not present in the right group.
                    0
                }
            };

        let right_start = right_group.map_or(0, |(start, _len)| start);
        let take_idx = dispatch(
            &left_key.slice((left_start, left_group_len)),
            &right_key.slice((right_start, right_chunk_len)),
        )?;
        f(right_start, right_chunk_len, take_idx)?;
    }
    Ok(())
}

/// The bytes of the strings and binaries in `array`, and of the buffers that they are in.
fn string_bytes(array: &dyn Array) -> (usize, usize) {
    let sum = |values: &[ArrayRef]| {
        values
            .iter()
            .map(|values| string_bytes(values.as_ref()))
            .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    };
    let array_any = array.as_any();
    match array.dtype().to_physical_type() {
        PhysicalType::Utf8View => {
            let array = array_any.downcast_ref::<Utf8ViewArray>().unwrap();
            (array.total_bytes_len(), array.total_buffer_len())
        },
        PhysicalType::BinaryView => {
            let array = array_any.downcast_ref::<BinaryViewArray>().unwrap();
            (array.total_bytes_len(), array.total_buffer_len())
        },
        PhysicalType::Struct => sum(array_any.downcast_ref::<StructArray>().unwrap().values()),
        PhysicalType::LargeUnion => sum(array_any
            .downcast_ref::<LargeUnionArray>()
            .unwrap()
            .fields()),
        PhysicalType::LargeList => {
            let array = array_any.downcast_ref::<ListArray<i64>>().unwrap();
            string_bytes(array.values().as_ref())
        },
        PhysicalType::FixedSizeList => {
            let array = array_any.downcast_ref::<FixedSizeListArray>().unwrap();
            string_bytes(array.values().as_ref())
        },
        _ => (0, 0),
    }
}

/// Copies the strings and binaries out of buffers that are larger than they are.
fn compact_strings(series: &Series) -> PolarsResult<Series> {
    if let Some(ca) = series.try_struct() {
        return Ok(ca.try_apply_fields(compact_strings)?.into_series());
    }
    let is_compact = series.chunks().iter().all(|array| {
        let (bytes, buffer_bytes) = string_bytes(array.as_ref());
        bytes >= buffer_bytes
    });
    if is_compact {
        return Ok(series.clone());
    }
    let mut builder = SeriesBuilder::new(series.dtype().clone());
    builder.reserve(series.len());
    builder.extend(series, ShareStrategy::Never);
    Ok(builder.freeze(series.name().clone()))
}

/// The right rows that match a left row, ignoring the tolerance.
///
/// Only `chunk_size` rows and the matches among the rows before them are in memory at a time.
async fn collect_matches(
    left_df: &DataFrame,
    right_dfsb: SpillFrameSearchBuffer,
    chunk_size: usize,
    params: &AsOfJoinParams,
    left_lengths: &mut ScratchVec<IdxSize>,
    right_lengths: &mut ScratchVec<IdxSize>,
) -> PolarsResult<DataFrame> {
    let mut matches = right_dfsb.empty_clone().into_df().await;
    let mut last_row = None;
    for offset in (0..right_dfsb.height()).step_by(chunk_size) {
        let chunk = right_dfsb.slice(offset, chunk_size);
        if params.as_of_options().check_sortedness {
            check_right_continuity(&mut last_row, &chunk, chunk.height(), params).await?;
        }
        let chunk = chunk.into_df().await;
        if params.as_of_options().check_sortedness {
            check_df_sorted(&chunk, params.right_by(), params.right.key_col(), params)?;
        }

        matches.vstack_mut_owned(chunk)?;
        matches.rechunk_mut();
        let mut is_match = MutableBitmap::from_len_zeroed(matches.height());
        for_each_group_match(
            left_df,
            &matches,
            None,
            params,
            left_lengths,
            right_lengths,
            |right_start, _, take_idx| {
                for idx in take_idx.iter().flatten() {
                    is_match.set(right_start + idx as usize, true);
                }
                Ok(())
            },
        )?;
        let is_match = is_match.freeze();
        let match_idx: Vec<_> = is_match.true_idx_iter().map(|i| i as IdxSize).collect();
        // SAFETY: The indices are in bounds.
        matches = unsafe { matches.take_slice_unchecked(&match_idx) };
        // The other rows are not needed anymore.
        for column in unsafe { matches.columns_mut_retain_schema() } {
            *column = compact_strings(column.as_materialized_series())?.into();
        }
        memory_manager().spill().await;
    }
    Ok(matches)
}

async fn compute_asof_join(
    mut left_df: DataFrame,
    right_dfsb: SpillFrameSearchBuffer,
    params: &AsOfJoinParams,
    left_lengths: &mut ScratchVec<IdxSize>,
    right_lengths: &mut ScratchVec<IdxSize>,
) -> PolarsResult<DataFrame> {
    let check_sortedness = params.as_of_options().check_sortedness;
    if check_sortedness {
        check_df_sorted(&left_df, params.left_by(), params.left.key_col(), params)?;
    }

    let chunk_size = left_df.height().max(get_ideal_morsel_size());
    let right_df = if right_dfsb.height() > MAX_RIGHT_CHUNKS_IN_MEMORY * chunk_size
        && right_dfsb.has_spilled_frames()
    {
        collect_matches(
            &left_df,
            right_dfsb,
            chunk_size,
            params,
            left_lengths,
            right_lengths,
        )
        .await?
    } else {
        let right_df = right_dfsb.into_df().await;
        if check_sortedness {
            check_df_sorted(&right_df, params.right_by(), params.right.key_col(), params)?;
        }
        right_df
    };

    let mut left_payload = left_df.clone();
    let mut right_payload = right_df.clone();
    select_payloads(&mut left_payload, &mut right_payload, params)?;

    let gather_right = right_payload.width() > 0;
    let mut out_right = vec![DataFrame::empty_with_arc_schema(
        right_payload.schema().clone(),
    )];
    for_each_group_match(
        &left_df,
        &right_df,
        params.as_of_options().tolerance.as_ref(),
        params,
        left_lengths,
        right_lengths,
        |right_start, right_len, take_idx| {
            if gather_right {
                let group = right_payload.slice((right_start, right_len));
                // SAFETY: The matches are in bounds of the group.
                out_right.push(unsafe { group.take_unchecked(&take_idx) });
            }
            Ok(())
        },
    )?;
    left_df = left_payload;

    let out_right = if gather_right {
        accumulate_dataframes_vertical_unchecked(out_right)
    } else {
        DataFrame::empty_with_height(left_df.height())
    };
    finish_join(left_df, out_right, params)
}

fn check_df_sorted(
    dataframe: &DataFrame,
    by: &[PlSmallStr],
    on: &PlSmallStr,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    let sorted_by = SortedBy::new(by, Some(on), params);
    let key = dataframe.column(on)?;
    let is_sorted = if key.null_count() == 0 || by.is_empty() {
        sorted_by.is_sorted(dataframe)?
    } else {
        // A null key can be anywhere in its group.
        let project = dataframe.select(sorted_by.columns.iter().cloned())?;
        SortedBy::new(by, None, params).is_sorted(&project)?
            && sorted_by.is_sorted(&project.filter(&key.is_not_null())?)?
    };
    if !is_sorted {
        return Err(not_sorted_err());
    }
    Ok(())
}

fn not_sorted_err() -> PolarsError {
    polars_err!(InvalidOperation: "argument in operation 'asof_join' is not sorted, please sort the 'expr/series/column' first")
}

#[cfg(test)]
mod tests {
    use polars_core::df;
    use polars_core::prelude::*;
    use polars_core::runtime::ASYNC;
    use polars_defs::join::{AsOfOptions, JoinArgs, JoinType};
    use polars_ooc::{RandomSpillContext, SpillFrame};
    use polars_utils::scratch_vec::ScratchVec;

    use super::*;

    fn asof_params(tolerance: Option<i64>) -> AsOfJoinParams {
        let mut options = AsOfOptions::default();
        options.tolerance = tolerance.map(Scalar::from);
        options.allow_eq = true;
        options.left_by = Some(vec!["g".into()]);
        options.right_by = Some(vec!["g".into()]);
        AsOfJoinParams {
            left: AsOfJoinSideParams {
                on: "k".into(),
                tmp_key_col: None,
            },
            right: AsOfJoinSideParams {
                on: "k".into(),
                tmp_key_col: None,
            },
            by_descending: vec![false],
            by_nulls_last: vec![false],
            args: JoinArgs::new(JoinType::AsOf(Box::new(options))),
            payloads: None,
        }
    }

    fn right_buffer(df: DataFrame) -> SpillFrameSearchBuffer {
        let mut buf = SpillFrameSearchBuffer::empty_with_schema(
            df.schema().clone(),
            RandomSpillContext::new("test".into(), None, None),
        );
        ASYNC.block_on(buf.push_sf(SpillFrame::new_unregistered(df)));
        buf
    }

    fn join(left: DataFrame, right: DataFrame, tolerance: Option<i64>) -> PolarsResult<DataFrame> {
        let params = asof_params(tolerance);
        let mut left_lengths = ScratchVec::default();
        let mut right_lengths = ScratchVec::default();
        ASYNC.block_on(compute_asof_join(
            left,
            right_buffer(right),
            &params,
            &mut left_lengths,
            &mut right_lengths,
        ))
    }

    #[test]
    fn test_grouped_string_key_tolerance_is_invalid() {
        let left = df!("g" => &[1i32], "k" => &["b"]).unwrap();
        let right = df!("g" => &[1i32], "k" => &["a"], "v" => &[42i64]).unwrap();
        let msg = join(left, right, Some(0)).unwrap_err().to_string();
        assert!(
            msg.contains("asof join with tolerance is only supported on numeric/temporal keys"),
            "{msg}"
        );
    }

    #[test]
    fn test_grouped_string_key_without_tolerance_matches() {
        let left = df!("g" => &[1i32], "k" => &["b"]).unwrap();
        let right = df!("g" => &[1i32], "k" => &["a"], "v" => &[42i64]).unwrap();
        let out = join(left, right, None).unwrap();
        assert_eq!(out.column("v").unwrap().i64().unwrap().get(0), Some(42));
    }
}
