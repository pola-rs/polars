use std::cmp::Ordering;
use std::collections::VecDeque;

use AsofStrategy::*;
use polars_async::executor::{JoinHandle, TaskPriority, TaskScope};
use polars_async::primitives::distributor_channel as dc;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::prelude::row_encode::_get_rows_encoded_ca;
use polars_core::prelude::*;
use polars_core::utils::{Container, accumulate_dataframes_vertical_unchecked};
use polars_defs::join::{AsOfOptions, AsofStrategy, JoinArgs, JoinType};
use polars_ooc::RandomSpillContext;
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
    // Slots to store the last non-null row of the previous morsel.
    // Used to check that each side is sorted across morsel boundaries.
    last_non_null_row_left: Option<DataFrame>,
    last_non_null_row_right: Option<DataFrame>,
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
    ) -> Self {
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
        AsOfJoinNode {
            params,
            state: AsOfJoinState::default(),
            left_buffer: Default::default(),
            right_buffer: SpillFrameSearchBuffer::empty_with_schema(
                right_input_schema,
                metrics.spill_context("asof-join-search-buffer".into(), RandomSpillContext::new),
            ),
            output_seq: Default::default(),
            last_non_null_row_left: None,
            last_non_null_row_right: None,
        }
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
                let last_non_null_row_right = &mut self.last_non_null_row_right;
                let ideal_morsel_size = get_ideal_morsel_size().max(1);
                join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                    distribute_work_task(
                        recv_left,
                        recv_right,
                        distributor,
                        left_buffer,
                        right_buffer,
                        output_seq,
                        last_non_null_row_left,
                        last_non_null_row_right,
                        ideal_morsel_size,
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
    last_non_null_row_right: &mut Option<DataFrame>,
    ideal_morsel_size: usize,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    let source_token = SourceToken::new();
    let right_done = recv_right.is_none();
    let ideal_morsel_size = ideal_morsel_size.max(1);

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

        let mut left_df = if let Some(df) = left_buffer.pop_front() {
            df
        } else if let Some(ref mut recv) = recv_left
            && let Ok(m) = recv.recv().await
        {
            let (sf, _, _, _) = m.into_inner();
            sf.into_df().await
        } else {
            right_buffer
                .stop_and_buffer_from_pipe(recv_right.as_mut())
                .await;
            return Ok(());
        };

        let mut next_split_threshold = ideal_morsel_size;
        while !right_done
            && find_right_needed_end(&left_df, right_buffer, params)
                .await?
                .is_none()
        {
            if right_buffer.height() >= next_split_threshold {
                let split_idx = find_ready_left_prefix(&left_df, right_buffer, params).await?;
                if split_idx > 0 && split_idx < left_df.height() {
                    let left_chunk = left_df.slice(Slice::head(split_idx));
                    let left_rest = left_df.slice((split_idx, left_df.height() - split_idx));

                    if params.as_of_options().check_sortedness {
                        check_left_continuity(last_non_null_row_left, &left_chunk, params)?;
                    }
                    if !params.as_of_options().check_sortedness {
                        prune_right_side(
                            &left_chunk,
                            right_buffer,
                            0,
                            last_non_null_row_right,
                            params,
                        )
                        .await?;
                    }

                    let right_send_end = find_right_needed_end(&left_chunk, right_buffer, params)
                        .await?
                        .unwrap_or(right_buffer.height());
                    let right_slice = right_buffer.slice(0, right_send_end);

                    if distributor
                        .send((left_chunk, right_slice, *output_seq, source_token.clone()))
                        .await
                        .is_err()
                    {
                        return Ok(());
                    }
                    *output_seq = output_seq.successor();

                    let prune_idx =
                        find_right_prune_start(&left_rest, right_buffer, 0, params).await?;
                    let prune_idx = if params.as_of_options().check_sortedness {
                        // Only prune rows included in `right_slice` so workers check sortedness of
                        // every retained right row before it is discarded.
                        prune_idx.min(right_send_end)
                    } else {
                        prune_idx
                    };
                    prune_right_side_at(
                        right_buffer,
                        prune_idx,
                        false,
                        last_non_null_row_right,
                        params,
                    )
                    .await?;

                    left_df = left_rest;
                    if source_token.stop_requested() {
                        left_buffer.push_front(left_df);
                        for sf in stop_and_take_pipe_contents(recv_left.as_mut()).await {
                            left_buffer.push_back(sf.into_df().await);
                        }
                        right_buffer
                            .stop_and_buffer_from_pipe(recv_right.as_mut())
                            .await;
                        return Ok(());
                    }
                    next_split_threshold = ideal_morsel_size;
                    continue;
                } else if split_idx == left_df.height() {
                    break;
                }

                // No prefix of `left_df` is ready yet; discard leading right rows strictly before
                // `left_df[0]` so unmatched leading groups/keys do not accumulate unboundedly.
                let old_right_height = right_buffer.height();
                let prune_idx = find_right_prune_start(&left_df, right_buffer, 0, params).await?;
                if prune_idx > 0 {
                    prune_right_side_at(
                        right_buffer,
                        prune_idx,
                        true,
                        last_non_null_row_right,
                        params,
                    )
                    .await?;
                }
                if right_buffer.height() < old_right_height {
                    next_split_threshold = ideal_morsel_size
                        .max(right_buffer.height().saturating_add(ideal_morsel_size));
                } else {
                    next_split_threshold = right_buffer
                        .height()
                        .saturating_mul(2)
                        .max(ideal_morsel_size);
                }
            }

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
            prune_right_side(&left_df, right_buffer, 0, last_non_null_row_right, params).await?;
        }
        if distributor
            .send((
                left_df.clone(),
                right_buffer.clone(),
                *output_seq,
                source_token.clone(),
            ))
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
            last_non_null_row_right,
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
    let sorted_by_cols = params.left_by().iter().chain([key_col_name]);
    let sorted_by_descending = params.by_descending.iter().chain([&false]);
    let sorted_by_nulls_last = params.by_nulls_last.iter().chain([&false]);
    let project = df.select(sorted_by_cols.clone())?;
    let first_non_null_at = project.column(key_col_name)?.first_non_null();
    let first_non_null_row = first_non_null_at.map(|at| project.slice((at, 1)));
    check_continuity(
        last_non_null_row.clone(),
        first_non_null_row,
        sorted_by_cols,
        sorted_by_descending,
        sorted_by_nulls_last,
    )?;

    // Store the last non-null row of this DataFrame for the next check.
    if let Some(pos) = project.column(key_col_name)?.last_non_null() {
        *last_non_null_row = Some(project.slice((pos, 1)));
    }
    Ok(())
}

async fn check_right_continuity(
    last_non_null_row: &mut Option<DataFrame>,
    dfsb: &SpillFrameSearchBuffer,
    split_at_idx: usize,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    let key_col_name = params.right.key_col();
    let sorted_by_cols = params.right_by().iter().chain([key_col_name]);
    let sorted_by_descending = params.by_descending.iter().chain([&false]);
    let sorted_by_nulls_last = params.by_nulls_last.iter().chain([&false]);
    let df = dfsb
        .clone()
        .into_df()
        .await
        .select(sorted_by_cols.clone())?;
    let before_split = df.slice(Slice::head(split_at_idx));
    let after_split = df.slice((split_at_idx, df.height() - split_at_idx));
    let first_before_non_null = before_split.column(key_col_name)?.first_non_null();
    let last_before_non_null = before_split.column(key_col_name)?.last_non_null();
    let first_after_non_null = after_split.column(key_col_name)?.first_non_null();
    let first_before_row = first_before_non_null.map(|pos| before_split.slice((pos, 1)));
    check_continuity(
        last_non_null_row.clone(),
        first_before_row,
        sorted_by_cols.clone(),
        sorted_by_descending.clone(),
        sorted_by_nulls_last.clone(),
    )?;
    let before_split_point_row = last_before_non_null
        .map(|pos| before_split.slice((pos, 1)))
        .or(last_non_null_row.clone());
    let after_split_point_row = first_after_non_null.map(|pos| after_split.slice((pos, 1)));
    check_continuity(
        before_split_point_row.clone(),
        after_split_point_row,
        sorted_by_cols,
        sorted_by_descending,
        sorted_by_nulls_last,
    )?;

    // Store the last non-null row of this DataFrame for the next check.
    *last_non_null_row = before_split_point_row;

    Ok(())
}

fn check_continuity<'a, IS, IB>(
    before_split_point_row: Option<DataFrame>,
    after_split_point_row: Option<DataFrame>,
    sorted_by_cols: IS,
    sorted_by_descending: IB,
    sorted_by_nulls_last: IB,
) -> PolarsResult<()>
where
    IS: Iterator<Item = &'a PlSmallStr> + Clone,
    IB: Iterator<Item = &'a bool> + Clone,
{
    if let Some(before_split_point) = before_split_point_row
        && let Some(after_split_point) = after_split_point_row
    {
        let across_split_point = before_split_point.vstack(&after_split_point)?;
        if !across_split_point.is_sorted(
            &sorted_by_cols.cloned().collect_vec(),
            &sorted_by_descending.cloned().collect_vec(),
            &sorted_by_nulls_last.cloned().collect_vec(),
        )? {
            return Err(not_sorted_err());
        }
    }
    Ok(())
}

enum ReadyKeyBound {
    /// No row in the trailing right group is ready (only strictly earlier groups).
    None,
    /// Rows in the trailing right group with `left_key < bound` are ready.
    Lt(AnyValue<'static>),
    /// Rows in the trailing right group with `left_key <= bound` are ready.
    Le(AnyValue<'static>),
}

/// Find the length of the longest prefix of `left` whose right-side match window
/// is already completely contained in `right`.
async fn find_ready_left_prefix(
    left: &DataFrame,
    right: &SpillFrameSearchBuffer,
    params: &AsOfJoinParams,
) -> PolarsResult<usize> {
    if left.height() == 0 || right.height() == 0 {
        return Ok(0);
    }

    let right_last_idx = right.height() - 1;
    let mut right_last_by = Vec::with_capacity(params.right_by().len());
    for right_by in params.right_by() {
        // SAFETY: We checked above that `right.height() > 0`.
        right_last_by.push(unsafe { right.get_unchecked(right_by, right_last_idx).await });
    }

    // SAFETY: We checked above that `right.height() > 0`.
    let right_last_key = unsafe {
        right
            .get_unchecked(params.right.key_col(), right_last_idx)
            .await
    };
    let options = params.as_of_options();
    let key_bound = match (options.strategy, options.allow_eq) {
        (Forward, true) | (Backward, false) => ReadyKeyBound::Le(right_last_key),
        (Forward, false) | (Backward, true) => ReadyKeyBound::Lt(right_last_key),
        (Nearest, _) => {
            let mut group_start = 0;
            let mut group_end = right.height();
            for ((right_by, last_val), (&descending, &nulls_last)) in params
                .right_by()
                .iter()
                .zip(&right_last_by)
                .zip(params.by_descending.iter().zip(&params.by_nulls_last))
            {
                let cmp = move |a: &AnyValue<'_>, b: &AnyValue<'_>| {
                    reorder_cmp(a, b, descending, nulls_last)
                };
                group_start = right
                    .binary_search(
                        |x| cmp(x, last_val).is_ge(),
                        right_by,
                        group_start..group_end,
                    )
                    .await;
                group_end = right
                    .binary_search(
                        |x| cmp(x, last_val).is_gt(),
                        right_by,
                        group_start..group_end,
                    )
                    .await;
            }
            let last_key_run_start = right
                .binary_search(
                    |x| *x >= right_last_key,
                    params.right.key_col(),
                    group_start..group_end,
                )
                .await;
            if last_key_run_start > group_start {
                // SAFETY: `group_start < last_key_run_start <= group_end <= right.height()`.
                let prev_key = unsafe {
                    right
                        .get_unchecked(params.right.key_col(), last_key_run_start - 1)
                        .await
                };
                ReadyKeyBound::Lt(prev_key)
            } else {
                ReadyKeyBound::None
            }
        },
    };

    let left_by_cols: Vec<&Series> = params
        .left_by()
        .iter()
        .map(|name| Ok(left.column(name)?.as_materialized_series()))
        .collect::<PolarsResult<_>>()?;
    let left_key_col = left.column(params.left.key_col())?.as_materialized_series();

    let is_row_ready = |idx: usize| -> bool {
        for ((col, right_val), (&descending, &nulls_last)) in left_by_cols
            .iter()
            .zip(&right_last_by)
            .zip(params.by_descending.iter().zip(&params.by_nulls_last))
        {
            // SAFETY: `idx < left.height()`.
            let left_val = unsafe { col.get_unchecked(idx) };
            match reorder_cmp(&left_val, right_val, descending, nulls_last) {
                Ordering::Less => return true,
                Ordering::Greater => return false,
                Ordering::Equal => {},
            }
        }
        match &key_bound {
            ReadyKeyBound::None => false,
            ReadyKeyBound::Lt(bound) => {
                // SAFETY: `idx < left.height()`.
                let left_val = unsafe { left_key_col.get_unchecked(idx) };
                left_val < *bound
            },
            ReadyKeyBound::Le(bound) => {
                // SAFETY: `idx < left.height()`.
                let left_val = unsafe { left_key_col.get_unchecked(idx) };
                left_val <= *bound
            },
        }
    };

    let mut lower = 0;
    let mut upper = left.height();
    while lower < upper {
        let mid = lower + (upper - lower) / 2;
        if is_row_ready(mid) {
            lower = mid + 1;
        } else {
            upper = mid;
        }
    }
    Ok(lower)
}

/// Returns `Some(right_end)` (exclusive end index in `right`) if `right` already
/// contains all rows needed to compute the AsOf join for the complete `left`, or
/// `None` if more right-side rows are required.
async fn find_right_needed_end(
    left: &DataFrame,
    right: &SpillFrameSearchBuffer,
    params: &AsOfJoinParams,
) -> PolarsResult<Option<usize>> {
    if left.height() == 0 {
        return Ok(Some(0));
    } else if right.height() == 0 {
        return Ok(None);
    }

    let options = params.as_of_options();

    let mut start = 0;
    let mut end = right.height();
    let by_iter = Iterator::zip(params.left_by().iter(), params.right_by().iter());
    let reorder_iter = Iterator::zip(params.by_descending.iter(), params.by_nulls_last.iter());
    for ((left_by, right_by), (descending, nulls_last)) in Iterator::zip(by_iter, reorder_iter) {
        let left_by_col = left.column(left_by)?.as_materialized_series();
        // SAFETY: We checked earlier that the dataframes are not empty
        let left_last_group = unsafe { left_by_col.get_unchecked(left.height() - 1) };
        let cmp =
            move |a: &AnyValue<'_>, b: &AnyValue<'_>| reorder_cmp(a, b, *descending, *nulls_last);
        start = right
            .binary_search(|x| cmp(x, &left_last_group).is_ge(), right_by, start..end)
            .await;
        end = right
            .binary_search(|x| cmp(x, &left_last_group).is_gt(), right_by, start..end)
            .await;
        if start >= right.height() {
            return Ok(None);
        } else if end < right.height() {
            return Ok(Some(end));
        }
    }

    let left_key = left.column(params.left.key_col())?.as_materialized_series();
    // SAFETY: We checked earlier that the dataframes are not empty
    let left_last_val = unsafe { left_key.get_unchecked(left_key.len() - 1) };
    let right_range_end = match (options.strategy, options.allow_eq) {
        (Forward, true) => {
            let idx = right
                .binary_search(|x| *x >= left_last_val, params.right.key_col(), start..end)
                .await;
            if idx >= right.height() {
                return Ok(None);
            }
            idx + 1
        },
        (Backward, false) => {
            let idx = right
                .binary_search(|x| *x >= left_last_val, params.right.key_col(), start..end)
                .await;
            if idx >= right.height() {
                return Ok(None);
            }
            idx
        },
        (Forward, false) => {
            let idx = right
                .binary_search(|x| *x > left_last_val, params.right.key_col(), start..end)
                .await;
            if idx >= right.height() {
                return Ok(None);
            }
            idx + 1
        },
        (Backward, true) => {
            let idx = right
                .binary_search(|x| *x > left_last_val, params.right.key_col(), start..end)
                .await;
            if idx >= right.height() {
                return Ok(None);
            }
            idx
        },
        (Nearest, _) => {
            let first_greater = right
                .binary_search(|x| *x > left_last_val, params.right.key_col(), start..end)
                .await;
            if first_greater >= right.height() {
                return Ok(None);
            }
            // In the Nearest case, there may be a chunk of consecutive equal
            // values following the match value on the left side. In this case,
            // the AsOf join is greedy and should include until the *end* of that chunk.

            // SAFETY: We just checked that first_greater is in bounds
            let first_greater_val = unsafe {
                right
                    .get_unchecked(params.right.key_col(), first_greater)
                    .await
            };
            let idx = right
                .binary_search(
                    |x| *x > first_greater_val,
                    params.right.key_col(),
                    first_greater..end,
                )
                .await;
            if idx >= right.height() {
                return Ok(None);
            }
            idx
        },
    };
    Ok(Some(right_range_end))
}

async fn find_right_prune_start(
    left: &DataFrame,
    right: &SpillFrameSearchBuffer,
    left_row_idx: usize,
    params: &AsOfJoinParams,
) -> PolarsResult<usize> {
    if left.height() == 0 || right.height() == 0 {
        return Ok(0);
    }

    let mut start = 0;
    let mut end = right.height();
    let by_iter = Iterator::zip(params.left_by().iter(), params.right_by().iter());
    let reorder_iter = Iterator::zip(params.by_descending.iter(), params.by_nulls_last.iter());
    for ((left_by, right_by), (descending, nulls_last)) in Iterator::zip(by_iter, reorder_iter) {
        let left_by_col = left.column(left_by)?.as_materialized_series();
        // SAFETY: We checked earlier that the dataframes are not empty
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

    let left_key = left.column(params.left.key_col())?.as_materialized_series();
    // SAFETY: We checked earlier that the dataframes are not empty
    let key_val = unsafe { left_key.get_unchecked(left_row_idx) };
    let options = params.as_of_options();
    let mut right_range_start = match (options.strategy, options.allow_eq) {
        (Forward, false) => {
            right
                .binary_search(|x| *x > key_val, params.right.key_col(), start..end)
                .await
        },
        _ => {
            right
                .binary_search(|x| *x >= key_val, params.right.key_col(), start..end)
                .await
        },
    };
    if matches!(options.strategy, Backward | Nearest) {
        right_range_start = right_range_start.saturating_sub(1).max(start);
    }
    Ok(right_range_start)
}

async fn prune_right_side_at(
    right: &mut SpillFrameSearchBuffer,
    split_at_idx: usize,
    check_dropped_sorted: bool,
    last_non_null_row: &mut Option<DataFrame>,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    if right.height() == 0 {
        return Ok(());
    }
    if params.as_of_options().check_sortedness {
        check_right_continuity(last_non_null_row, right, split_at_idx, params).await?;
    }
    let dropped = right.split_at(split_at_idx);
    if check_dropped_sorted && params.as_of_options().check_sortedness && !dropped.is_empty() {
        let dropped_df = dropped.into_df().await;
        check_df_sorted(
            &dropped_df,
            params.right_by(),
            params.right.key_col(),
            params,
        )?;
    }
    Ok(())
}

/// Prune right-side rows that are no longer needed using a specific left row as the
/// pruning reference point.
async fn prune_right_side(
    left: &DataFrame,
    right: &mut SpillFrameSearchBuffer,
    left_row_idx: usize,
    last_non_null_row: &mut Option<DataFrame>,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    if left.height() == 0 || right.height() == 0 {
        return Ok(());
    }

    let right_range_start = find_right_prune_start(left, right, left_row_idx, params).await?;
    prune_right_side_at(right, right_range_start, false, last_non_null_row, params).await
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

    // Only return one set of group columns in the result.
    for col in params.right_by() {
        right_df.drop_in_place(col)?;
    }

    // Coalesce the key column.
    if params.args.should_coalesce() && params.left.on == params.right.on {
        right_df.drop_in_place(&params.right.on)?;
    }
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

/// Calls `_join_asof` on a left/right pair and cleans up the output via
/// [`finalize_output`].
fn join_asof_ungrouped(
    mut left_df: DataFrame,
    mut right_df: DataFrame,
    left_key: &Series,
    right_key: &Series,
    options: &AsOfOptions,
    params: &AsOfJoinParams,
) -> PolarsResult<DataFrame> {
    _check_asof_columns(
        left_key,
        right_key,
        options.tolerance.is_some(),
        false, // Sortedness is already checked
        false,
    )?;

    let take_idx = _join_asof_dispatch(
        left_key,
        right_key,
        options.strategy,
        options.tolerance.clone().map(Scalar::into_value),
        options.allow_eq,
    )?;
    select_payloads(&mut left_df, &mut right_df, params)?;
    // SAFETY: _join_asof_dispatch only returns in-bounds indices.
    let right_df = unsafe { right_df.take_unchecked(&take_idx) };
    finish_join(left_df, right_df, params)
}

async fn compute_asof_join(
    mut left_df: DataFrame,
    right_dfsb: SpillFrameSearchBuffer,
    params: &AsOfJoinParams,
    left_lengths: &mut ScratchVec<IdxSize>,
    right_lengths: &mut ScratchVec<IdxSize>,
) -> PolarsResult<DataFrame> {
    let mut right_df = right_dfsb.into_df().await;
    let options = params.as_of_options();
    let left_key = Column::from(_asof_key_to_physical(
        left_df
            .column(params.left.key_col())?
            .as_materialized_series(),
    )?);
    let right_key = Column::from(_asof_key_to_physical(
        right_df
            .column(params.right.key_col())?
            .as_materialized_series(),
    )?);

    if params.as_of_options().check_sortedness {
        check_df_sorted(&left_df, params.left_by(), params.left.key_col(), params)?;
        check_df_sorted(&right_df, params.right_by(), params.right.key_col(), params)?;
    }

    if params.left_by().is_empty() {
        return join_asof_ungrouped(
            left_df,
            right_df,
            left_key.as_materialized_series(),
            right_key.as_materialized_series(),
            options,
            params,
        );
    }

    let left_groups = ByGroups::find_groups(&left_df, params.left_by(), left_lengths, params)?;
    let right_groups = ByGroups::find_groups(&right_df, params.right_by(), right_lengths, params)?;
    let cmp_at = |left_idx, right_idx| unsafe {
        ByGroups::cmp_at(&left_groups, left_idx, &right_groups, right_idx, params)
    };
    let left_groups_iter = left_groups.iter_groups();
    let mut right_groups_iter = right_groups.iter_groups();
    let mut right_group = right_groups_iter.next();

    select_payloads(&mut left_df, &mut right_df, params)?;

    let gather_right = right_df.width() > 0;
    let mut out_right = Vec::new();
    if gather_right {
        out_right.reserve_exact(left_groups.run_lengths.len());
    }
    for (left_start, left_group_len) in left_groups_iter {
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
        let group_left_key = left_key.slice((left_start, left_group_len));
        let group_right_key = right_key.slice((right_start, right_chunk_len));

        // Dispatch also validates the matching strategy and tolerance.
        let take_idx = _join_asof_dispatch(
            group_left_key.as_materialized_series(),
            group_right_key.as_materialized_series(),
            options.strategy,
            options.tolerance.clone().map(Scalar::into_value),
            options.allow_eq,
        )?;

        if gather_right {
            out_right.push(
                right_df
                    .slice((right_start, right_chunk_len))
                    .take(&take_idx)?,
            );
        }
    }

    if !gather_right {
        let out_right = DataFrame::empty_with_height(left_df.height());
        return finish_join(left_df, out_right, params);
    }
    let initial = DataFrame::empty_with_arc_schema(right_df.schema().clone());
    let out_right =
        accumulate_dataframes_vertical_unchecked([initial].into_iter().chain(out_right));
    finish_join(left_df, out_right, params)
}

fn check_df_sorted(
    dataframe: &DataFrame,
    by: &[PlSmallStr],
    on: &PlSmallStr,
    params: &AsOfJoinParams,
) -> PolarsResult<()> {
    let sorted_by_cols = by.iter().chain([on]);
    let sorted_by_descending = params.by_descending.iter().chain([&false]);
    let sorted_by_nulls_last = params.by_nulls_last.iter().chain([&false]);
    if !dataframe.is_sorted(
        &sorted_by_cols.cloned().collect_vec(),
        &sorted_by_descending.cloned().collect_vec(),
        &sorted_by_nulls_last.cloned().collect_vec(),
    )? {
        return Err(not_sorted_err());
    }
    Ok(())
}

fn not_sorted_err() -> PolarsError {
    polars_err!(InvalidOperation: "argument in operation 'asof_join' is not sorted, please sort the 'expr/series/column' first")
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

    use polars_core::df;
    use polars_core::runtime::ASYNC;
    use polars_ooc::SpillFrame;

    use super::*;
    use crate::pipe::port_channel;

    struct RunStats {
        out: DataFrame,
        dispatches: usize,
        max_dispatched_right_rows: usize,
        right_rows_pushed_before_first_dispatch: usize,
        total_right_rows_pushed: usize,
    }

    fn make_params(
        by: &[&str],
        by_descending: Vec<bool>,
        by_nulls_last: Vec<bool>,
        strategy: AsofStrategy,
        allow_eq: bool,
        tolerance: Option<Scalar>,
        check_sortedness: bool,
    ) -> AsOfJoinParams {
        let by_cols: Option<Vec<PlSmallStr>> =
            (!by.is_empty()).then(|| by.iter().map(|&s| PlSmallStr::from_str(s)).collect());
        let options = AsOfOptions {
            strategy,
            tolerance,
            tolerance_str: None,
            left_by: by_cols.clone(),
            right_by: by_cols,
            allow_eq,
            check_sortedness,
        };
        AsOfJoinParams {
            left: AsOfJoinSideParams {
                on: PlSmallStr::from_static("time"),
                tmp_key_col: None,
            },
            right: AsOfJoinSideParams {
                on: PlSmallStr::from_static("time"),
                tmp_key_col: None,
            },
            by_descending,
            by_nulls_last,
            args: JoinArgs::new(JoinType::AsOf(Box::new(options))),
            payloads: None,
        }
    }

    fn compute_expected(
        left_df: DataFrame,
        right_df: DataFrame,
        params: &AsOfJoinParams,
    ) -> DataFrame {
        let right_schema = right_df.schema().clone();
        ASYNC.block_on(async {
            let mut full_buf = SpillFrameSearchBuffer::empty_with_schema(
                right_schema,
                RandomSpillContext::new("expected".into(), None, None),
            );
            full_buf
                .push_sf(SpillFrame::new_unregistered(right_df))
                .await;
            let mut s1 = ScratchVec::default();
            let mut s2 = ScratchVec::default();
            compute_asof_join(left_df, full_buf, params, &mut s1, &mut s2)
                .await
                .unwrap()
        })
    }

    fn slice_into_morsels(df: &DataFrame, chunk_rows: usize) -> Vec<DataFrame> {
        let mut out = Vec::new();
        let mut offset = 0;
        while offset < df.height() {
            let len = chunk_rows.min(df.height() - offset);
            out.push(df.slice((offset, len)));
            offset += len;
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_phase(
        phase_left: Option<Vec<DataFrame>>,
        phase_right: Option<Vec<DataFrame>>,
        left_buffer: &mut VecDeque<DataFrame>,
        right_buffer: &mut SpillFrameSearchBuffer,
        output_seq: &mut MorselSeq,
        last_left: &mut Option<DataFrame>,
        last_right: &mut Option<DataFrame>,
        right_rows_pushed: &AtomicUsize,
        ideal_morsel_size: usize,
        num_workers: usize,
        stop_after_dispatches: Option<usize>,
        params: &AsOfJoinParams,
    ) -> PolarsResult<(Vec<(MorselSeq, DataFrame)>, usize, usize, Option<usize>)> {
        let (mut send_left, recv_left) = match phase_left {
            Some(morsels) => {
                let (s, r) = port_channel(None);
                (Some((s, morsels)), Some(r))
            },
            None => (None, None),
        };
        let (mut send_right, recv_right) = match phase_right {
            Some(morsels) => {
                let (s, r) = port_channel(None);
                (Some((s, morsels)), Some(r))
            },
            None => (None, None),
        };
        let (distributor, dist_recvs) = dc::distributor_channel(num_workers, 2);

        let left_producer = async move {
            if let Some((mut s, morsels)) = send_left.take() {
                let st = SourceToken::new();
                for (i, df) in morsels.into_iter().enumerate() {
                    if st.stop_requested() {
                        break;
                    }
                    let m = Morsel::new_unregistered(df, MorselSeq::new(i as u64), st.clone());
                    if s.send(m).await.is_err() {
                        break;
                    }
                }
            }
        };

        let right_producer = async move {
            if let Some((mut s, morsels)) = send_right.take() {
                let st = SourceToken::new();
                for (i, df) in morsels.into_iter().enumerate() {
                    if st.stop_requested() {
                        break;
                    }
                    let h = df.height();
                    let m = Morsel::new_unregistered(df, MorselSeq::new(i as u64), st.clone());
                    if s.send(m).await.is_err() {
                        break;
                    }
                    right_rows_pushed.fetch_add(h, AtomicOrdering::SeqCst);
                }
            }
        };

        let dist_task = distribute_work_task(
            recv_left,
            recv_right,
            distributor,
            left_buffer,
            right_buffer,
            output_seq,
            last_left,
            last_right,
            ideal_morsel_size,
            params,
        );

        let dispatched_count = AtomicUsize::new(0);
        let first_pushed = AtomicUsize::new(usize::MAX);
        let max_right = AtomicUsize::new(0);

        let workers_fut = futures::future::try_join_all(dist_recvs.into_iter().map(|mut recv| {
            let dispatched_count = &dispatched_count;
            let first_pushed = &first_pushed;
            let max_right = &max_right;
            async move {
                let mut local_out = Vec::new();
                let mut s1 = ScratchVec::default();
                let mut s2 = ScratchVec::default();
                while let Ok((left_df, right_dfsb, seq, st)) = recv.recv().await {
                    let count = dispatched_count.fetch_add(1, AtomicOrdering::SeqCst) + 1;
                    let _ = first_pushed.compare_exchange(
                        usize::MAX,
                        right_rows_pushed.load(AtomicOrdering::SeqCst),
                        AtomicOrdering::SeqCst,
                        AtomicOrdering::SeqCst,
                    );
                    max_right.fetch_max(right_dfsb.height(), AtomicOrdering::SeqCst);
                    if let Some(limit) = stop_after_dispatches
                        && count >= limit
                    {
                        st.stop();
                    }
                    let out =
                        compute_asof_join(left_df, right_dfsb, params, &mut s1, &mut s2).await?;
                    local_out.push((seq, out));
                }
                PolarsResult::Ok(local_out)
            }
        }));

        let (_, _, dist_res, workers_res) =
            futures::join!(left_producer, right_producer, dist_task, workers_fut);
        dist_res?;
        let mut phase_outputs: Vec<(MorselSeq, DataFrame)> =
            workers_res?.into_iter().flatten().collect();
        phase_outputs.sort_by_key(|(seq, _)| *seq);
        for pair in phase_outputs.windows(2) {
            assert!(
                pair[0].0 < pair[1].0,
                "MorselSeq must be strictly increasing"
            );
        }
        let phase_first_pushed = match first_pushed.load(AtomicOrdering::SeqCst) {
            usize::MAX => None,
            v => Some(v),
        };
        Ok((
            phase_outputs,
            max_right.load(AtomicOrdering::SeqCst),
            dispatched_count.load(AtomicOrdering::SeqCst),
            phase_first_pushed,
        ))
    }

    fn run_distribute(
        left_morsels: Vec<DataFrame>,
        right_morsels: Vec<DataFrame>,
        right_schema: Arc<Schema>,
        ideal_morsel_size: usize,
        num_workers: usize,
        stop_after_dispatches: Option<usize>,
        params: &AsOfJoinParams,
    ) -> PolarsResult<RunStats> {
        ASYNC.block_on(async move {
            let mut left_buffer = VecDeque::new();
            let mut right_buffer = SpillFrameSearchBuffer::empty_with_schema(
                right_schema,
                RandomSpillContext::new("test".into(), None, None),
            );
            let mut output_seq = MorselSeq::default();
            let mut last_non_null_row_left = None;
            let mut last_non_null_row_right = None;

            let right_rows_pushed = AtomicUsize::new(0);
            let mut right_rows_pushed_before_first_dispatch = None;
            let mut max_dispatched_right_rows = 0usize;
            let mut dispatches = 0usize;
            let mut outputs = Vec::new();
            let mut prev_seq: Option<MorselSeq> = None;

            let (p1_out, p1_max, p1_disp, p1_first) = run_phase(
                Some(left_morsels),
                Some(right_morsels),
                &mut left_buffer,
                &mut right_buffer,
                &mut output_seq,
                &mut last_non_null_row_left,
                &mut last_non_null_row_right,
                &right_rows_pushed,
                ideal_morsel_size,
                num_workers,
                stop_after_dispatches,
                params,
            )
            .await?;
            for (seq, df) in p1_out {
                if let Some(p) = prev_seq {
                    assert!(seq > p);
                }
                prev_seq = Some(seq);
                outputs.push(df);
            }
            max_dispatched_right_rows = max_dispatched_right_rows.max(p1_max);
            dispatches += p1_disp;
            right_rows_pushed_before_first_dispatch =
                right_rows_pushed_before_first_dispatch.or(p1_first);

            if stop_after_dispatches.is_none() && !left_buffer.is_empty() {
                let (p2_out, p2_max, p2_disp, p2_first) = run_phase(
                    None,
                    None,
                    &mut left_buffer,
                    &mut right_buffer,
                    &mut output_seq,
                    &mut last_non_null_row_left,
                    &mut last_non_null_row_right,
                    &right_rows_pushed,
                    ideal_morsel_size,
                    num_workers,
                    None,
                    params,
                )
                .await?;
                for (seq, df) in p2_out {
                    if let Some(p) = prev_seq {
                        assert!(seq > p);
                    }
                    prev_seq = Some(seq);
                    outputs.push(df);
                }
                max_dispatched_right_rows = max_dispatched_right_rows.max(p2_max);
                dispatches += p2_disp;
                right_rows_pushed_before_first_dispatch =
                    right_rows_pushed_before_first_dispatch.or(p2_first);
            }

            let out = if outputs.is_empty() {
                DataFrame::empty()
            } else {
                accumulate_dataframes_vertical_unchecked(outputs)
            };
            Ok(RunStats {
                out,
                dispatches,
                max_dispatched_right_rows,
                right_rows_pushed_before_first_dispatch: right_rows_pushed_before_first_dispatch
                    .unwrap_or(0),
                total_right_rows_pushed: right_rows_pushed.load(AtomicOrdering::SeqCst),
            })
        })
    }

    #[test]
    fn test_grouped_asof_bounds_right_buffer_28527() {
        let n_groups = 100i64;
        let left_rows_per_group = 2i64;
        let right_rows_per_group = 40i64;

        let left_group: Vec<i64> = (0..n_groups)
            .flat_map(|g| std::iter::repeat_n(g, left_rows_per_group as usize))
            .collect();
        let left_time: Vec<i64> = (0..n_groups).flat_map(|_| [5, 25]).collect();
        let left_df = df!("group" => left_group, "time" => left_time).unwrap();

        let mut right_morsels = Vec::new();
        for g in 0..n_groups {
            let rg = vec![g; right_rows_per_group as usize];
            let rt: Vec<i64> = (0..right_rows_per_group).collect();
            let rv: Vec<i64> = (0..right_rows_per_group).map(|t| g * 1000 + t).collect();
            right_morsels.push(df!("group" => rg, "time" => rt, "val" => rv).unwrap());
        }
        let right_full = accumulate_dataframes_vertical_unchecked(right_morsels.clone());
        let right_schema = right_full.schema().clone();

        for check_sortedness in [false, true] {
            let params = make_params(
                &["group"],
                vec![false],
                vec![false],
                AsofStrategy::Backward,
                true,
                None,
                check_sortedness,
            );

            let stats = run_distribute(
                vec![left_df.clone()],
                right_morsels.clone(),
                right_schema.clone(),
                64,
                1,
                None,
                &params,
            )
            .unwrap();

            let expected = compute_expected(left_df.clone(), right_full.clone(), &params);
            assert!(stats.out.equals_missing(&expected));
            assert!(
                stats.dispatches > 10,
                "expected left morsel to be split across many dispatches, got {}",
                stats.dispatches
            );
            assert!(
                stats.max_dispatched_right_rows <= 160,
                "expected bounded right buffer (<= 160 rows), got max {} rows (pushed {} before first dispatch)",
                stats.max_dispatched_right_rows,
                stats.right_rows_pushed_before_first_dispatch
            );
            assert!(
                stats.right_rows_pushed_before_first_dispatch <= 200,
                "expected first dispatch before buffering whole right stream, got {} rows pushed",
                stats.right_rows_pushed_before_first_dispatch
            );
        }
    }

    #[test]
    fn test_ungrouped_and_single_giant_group_bounds_right_buffer() {
        let left_time: Vec<i64> = (0..100).map(|i| i * 30 + 15).collect();
        let right_time: Vec<i64> = (0..3_000).collect();
        let right_val: Vec<i64> = (0..3_000).map(|t| t * 10).collect();

        // Ungrouped case
        let left_ungrouped = df!("time" => &left_time).unwrap();
        let right_ungrouped = df!("time" => &right_time, "val" => &right_val).unwrap();
        let right_morsels = slice_into_morsels(&right_ungrouped, 40);
        for strategy in [
            AsofStrategy::Backward,
            AsofStrategy::Forward,
            AsofStrategy::Nearest,
        ] {
            let params = make_params(&[], vec![], vec![], strategy, true, None, true);
            let stats = run_distribute(
                vec![left_ungrouped.clone()],
                right_morsels.clone(),
                right_ungrouped.schema().clone(),
                64,
                1,
                None,
                &params,
            )
            .unwrap();
            let expected =
                compute_expected(left_ungrouped.clone(), right_ungrouped.clone(), &params);
            assert!(stats.out.equals_missing(&expected));
            assert!(stats.dispatches > 10);
            assert!(
                stats.max_dispatched_right_rows <= 200,
                "strategy {strategy:?}: max right rows {} exceeded bound",
                stats.max_dispatched_right_rows
            );
        }

        // Single giant group case
        let left_single =
            df!("group" => vec![7i64; left_time.len()], "time" => &left_time).unwrap();
        let right_single = df!(
            "group" => vec![7i64; right_time.len()],
            "time" => &right_time,
            "val" => &right_val,
        )
        .unwrap();
        let right_morsels = slice_into_morsels(&right_single, 40);
        let params = make_params(
            &["group"],
            vec![false],
            vec![false],
            AsofStrategy::Nearest,
            false,
            None,
            true,
        );
        let stats = run_distribute(
            vec![left_single.clone()],
            right_morsels,
            right_single.schema().clone(),
            64,
            1,
            None,
            &params,
        )
        .unwrap();
        let expected = compute_expected(left_single, right_single, &params);
        assert!(stats.out.equals_missing(&expected));
        assert!(stats.dispatches > 10);
        assert!(stats.max_dispatched_right_rows <= 200);
    }

    #[test]
    fn test_unmatched_leading_right_groups_pruned_before_dispatch() {
        let n_groups = 100i64;
        let right_rows_per_group = 40i64;
        let left_df = df!("group" => [99i64, 99i64], "time" => [5i64, 25i64]).unwrap();

        let mut right_morsels = Vec::new();
        for g in 0..n_groups {
            let rg = vec![g; right_rows_per_group as usize];
            let rt: Vec<i64> = (0..right_rows_per_group).collect();
            let rv: Vec<i64> = (0..right_rows_per_group).map(|t| g * 1000 + t).collect();
            right_morsels.push(df!("group" => rg, "time" => rt, "val" => rv).unwrap());
        }
        let right_full = accumulate_dataframes_vertical_unchecked(right_morsels.clone());
        let right_schema = right_full.schema().clone();

        for check_sortedness in [false, true] {
            let params = make_params(
                &["group"],
                vec![false],
                vec![false],
                AsofStrategy::Backward,
                true,
                None,
                check_sortedness,
            );
            let stats = run_distribute(
                vec![left_df.clone()],
                right_morsels.clone(),
                right_schema.clone(),
                64,
                1,
                None,
                &params,
            )
            .unwrap();
            let expected = compute_expected(left_df.clone(), right_full.clone(), &params);
            assert!(stats.out.equals_missing(&expected));
            assert!(
                stats.max_dispatched_right_rows <= 160,
                "check_sortedness={check_sortedness}: expected leading unmatched right groups to be pruned, got max {} rows",
                stats.max_dispatched_right_rows
            );
        }
    }

    #[test]
    fn test_all_strategies_options_and_groups_parity() {
        let strategies = [
            AsofStrategy::Backward,
            AsofStrategy::Forward,
            AsofStrategy::Nearest,
        ];
        let tolerances = [None, Some(Scalar::from(2i64))];

        // Single-column `by` across all 4 (descending, nulls_last) combinations, with nulls in `by`,
        // nulls in `left.time`, unmatched groups on both sides, and duplicate keys crossing morsels.
        for descending in [false, true] {
            for nulls_last in [false, true] {
                let mut left_rows: Vec<(Option<i64>, Option<i64>, i64)> = Vec::new();
                let mut right_rows: Vec<(Option<i64>, i64, i64)> = Vec::new();
                let mut lid = 0i64;
                let mut rid = 0i64;

                for g in [None, Some(0), Some(1), Some(2), Some(3), Some(4), Some(5)] {
                    // Left skips group 2; right skips group 3.
                    if g != Some(2) {
                        for t in [None, Some(0), Some(2), Some(2), Some(5), Some(7), Some(11)] {
                            left_rows.push((g, t, lid));
                            lid += 1;
                        }
                    }
                    if g != Some(3) {
                        for t in [1, 2, 2, 2, 4, 6, 6, 8, 8, 8, 10] {
                            right_rows.push((g, t, rid));
                            rid += 1;
                        }
                    }
                }

                left_rows.sort_by(|a, b| {
                    reorder_cmp(&a.0, &b.0, descending, nulls_last)
                        .then_with(|| reorder_cmp(&a.1, &b.1, false, false))
                        .then_with(|| a.2.cmp(&b.2))
                });
                right_rows.sort_by(|a, b| {
                    reorder_cmp(&a.0, &b.0, descending, nulls_last)
                        .then_with(|| a.1.cmp(&b.1))
                        .then_with(|| a.2.cmp(&b.2))
                });

                let left_df = df!(
                    "g" => left_rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                    "time" => left_rows.iter().map(|r| r.1).collect::<Vec<_>>(),
                    "lid" => left_rows.iter().map(|r| r.2).collect::<Vec<_>>(),
                )
                .unwrap();
                let right_df = df!(
                    "g" => right_rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                    "time" => right_rows.iter().map(|r| r.1).collect::<Vec<_>>(),
                    "rid" => right_rows.iter().map(|r| r.2).collect::<Vec<_>>(),
                )
                .unwrap();
                let right_morsels = slice_into_morsels(&right_df, 4);

                for &strategy in &strategies {
                    for allow_eq in [true, false] {
                        for tol in &tolerances {
                            for check_sortedness in [false, true] {
                                let params = make_params(
                                    &["g"],
                                    vec![descending],
                                    vec![nulls_last],
                                    strategy,
                                    allow_eq,
                                    tol.clone(),
                                    check_sortedness,
                                );
                                let stats = run_distribute(
                                    vec![left_df.clone()],
                                    right_morsels.clone(),
                                    right_df.schema().clone(),
                                    6,
                                    1,
                                    None,
                                    &params,
                                )
                                .unwrap();
                                let expected =
                                    compute_expected(left_df.clone(), right_df.clone(), &params);
                                assert!(
                                    stats.out.equals_missing(&expected),
                                    "mismatch for desc={descending} nl={nulls_last} strategy={strategy:?} allow_eq={allow_eq} tol={tol:?} check={check_sortedness}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // Multi-column `by` with mixed descending / nulls_last and partial nulls.
        let by_desc = vec![true, false];
        let by_nl = vec![false, true];
        let mut left_rows = Vec::new();
        let mut right_rows = Vec::new();
        let mut lid = 0i64;
        let mut rid = 0i64;
        for g0 in [None, Some(0i64), Some(1), Some(2)] {
            for g1 in [None, Some(0i64), Some(1)] {
                for t in [None, Some(1i64), Some(3), Some(5), Some(8)] {
                    left_rows.push((g0, g1, t, lid));
                    lid += 1;
                }
                if !(g0 == Some(1) && g1 == Some(0)) {
                    for t in [1i64, 2, 2, 5, 5, 6, 9] {
                        right_rows.push((g0, g1, t, rid));
                        rid += 1;
                    }
                }
            }
        }
        left_rows.sort_by(|a, b| {
            reorder_cmp(&a.0, &b.0, by_desc[0], by_nl[0])
                .then_with(|| reorder_cmp(&a.1, &b.1, by_desc[1], by_nl[1]))
                .then_with(|| reorder_cmp(&a.2, &b.2, false, false))
                .then_with(|| a.3.cmp(&b.3))
        });
        right_rows.sort_by(|a, b| {
            reorder_cmp(&a.0, &b.0, by_desc[0], by_nl[0])
                .then_with(|| reorder_cmp(&a.1, &b.1, by_desc[1], by_nl[1]))
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.3.cmp(&b.3))
        });
        let left_multi = df!(
            "g0" => left_rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            "g1" => left_rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            "time" => left_rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            "lid" => left_rows.iter().map(|r| r.3).collect::<Vec<_>>(),
        )
        .unwrap();
        let right_multi = df!(
            "g0" => right_rows.iter().map(|r| r.0).collect::<Vec<_>>(),
            "g1" => right_rows.iter().map(|r| r.1).collect::<Vec<_>>(),
            "time" => right_rows.iter().map(|r| r.2).collect::<Vec<_>>(),
            "rid" => right_rows.iter().map(|r| r.3).collect::<Vec<_>>(),
        )
        .unwrap();
        let right_morsels = slice_into_morsels(&right_multi, 5);
        for &strategy in &strategies {
            for allow_eq in [true, false] {
                let params = make_params(
                    &["g0", "g1"],
                    by_desc.clone(),
                    by_nl.clone(),
                    strategy,
                    allow_eq,
                    Some(Scalar::from(2i64)),
                    true,
                );
                let stats = run_distribute(
                    vec![left_multi.clone()],
                    right_morsels.clone(),
                    right_multi.schema().clone(),
                    8,
                    1,
                    None,
                    &params,
                )
                .unwrap();
                let expected = compute_expected(left_multi.clone(), right_multi.clone(), &params);
                assert!(stats.out.equals_missing(&expected));
            }
        }
    }

    #[test]
    fn test_duplicate_right_key_run_exceeding_morsel_size() {
        let left_df = df!(
            "group" => [0i64, 0, 0, 1],
            "time" => [5i64, 10, 15, 0],
        )
        .unwrap();
        let mut rg = vec![0i64; 201];
        rg.push(1);
        let mut rt = vec![10i64; 200];
        rt.push(20);
        rt.push(0);
        let rv: Vec<i64> = (0..rg.len() as i64).collect();
        let right_df = df!("group" => rg, "time" => rt, "val" => rv).unwrap();
        let right_morsels = slice_into_morsels(&right_df, 10);

        for strategy in [
            AsofStrategy::Backward,
            AsofStrategy::Forward,
            AsofStrategy::Nearest,
        ] {
            for allow_eq in [true, false] {
                let params = make_params(
                    &["group"],
                    vec![false],
                    vec![false],
                    strategy,
                    allow_eq,
                    None,
                    true,
                );
                let stats = run_distribute(
                    vec![left_df.clone()],
                    right_morsels.clone(),
                    right_df.schema().clone(),
                    16,
                    1,
                    None,
                    &params,
                )
                .unwrap();
                let expected = compute_expected(left_df.clone(), right_df.clone(), &params);
                assert!(
                    stats.out.equals_missing(&expected),
                    "mismatch for duplicate run strategy={strategy:?} allow_eq={allow_eq}"
                );
            }
        }
    }

    #[test]
    fn test_unsorted_inputs_detected_with_splitting_and_pruning() {
        let params = make_params(
            &["group"],
            vec![false],
            vec![false],
            AsofStrategy::Backward,
            true,
            None,
            true,
        );

        // 1. Unsorted left after a split point.
        let bad_left = df!(
            "group" => [0i64, 1, 2, 5, 3, 6],
            "time" => [1i64, 1, 1, 1, 1, 1],
        )
        .unwrap();
        let mut right_morsels = Vec::new();
        for g in 0..7i64 {
            right_morsels.push(
                df!(
                    "group" => vec![g; 10],
                    "time" => (0..10i64).collect::<Vec<_>>(),
                    "val" => vec![g; 10],
                )
                .unwrap(),
            );
        }
        let right_schema = right_morsels[0].schema().clone();
        assert!(
            run_distribute(
                vec![bad_left],
                right_morsels,
                right_schema.clone(),
                12,
                1,
                None,
                &params,
            )
            .is_err()
        );

        // 2. Unsorted right inside a leading unmatched prefix pruned before dispatch.
        let left_tail = df!("group" => [20i64], "time" => [5i64]).unwrap();
        let mut bad_leading_right = Vec::new();
        for g in 0..10i64 {
            let times: Vec<i64> = if g == 2 {
                vec![0, 1, 5, 2, 3, 4, 6, 7, 8, 9]
            } else {
                (0..10).collect()
            };
            bad_leading_right
                .push(df!("group" => vec![g; 10], "time" => times, "val" => vec![g; 10]).unwrap());
        }
        bad_leading_right.push(
            df!(
                "group" => vec![20i64; 10],
                "time" => (0..10i64).collect::<Vec<_>>(),
                "val" => vec![20i64; 10],
            )
            .unwrap(),
        );
        assert!(
            run_distribute(
                vec![left_tail],
                bad_leading_right,
                right_schema.clone(),
                16,
                1,
                None,
                &params,
            )
            .is_err()
        );

        // 3. Unsorted right across a full-prune boundary (buffer empties after pruning group 1,
        //    then the next right morsel goes backwards to group 0 while still seeking group 2).
        let left_two = df!("group" => [0i64, 2], "time" => [5i64, 5]).unwrap();
        let bad_cross_morsel_right = vec![
            df!(
                "group" => vec![0i64; 10],
                "time" => (0..10i64).collect::<Vec<_>>(),
                "val" => vec![0i64; 10],
            )
            .unwrap(),
            df!(
                "group" => vec![1i64; 10],
                "time" => (0..10i64).collect::<Vec<_>>(),
                "val" => vec![1i64; 10],
            )
            .unwrap(),
            df!(
                "group" => vec![1i64; 10],
                "time" => (10..20i64).collect::<Vec<_>>(),
                "val" => vec![1i64; 10],
            )
            .unwrap(),
            df!(
                "group" => vec![0i64; 10],
                "time" => (0..10i64).collect::<Vec<_>>(),
                "val" => vec![0i64; 10],
            )
            .unwrap(),
            df!(
                "group" => vec![2i64; 10],
                "time" => (0..10i64).collect::<Vec<_>>(),
                "val" => vec![2i64; 10],
            )
            .unwrap(),
        ];
        assert!(
            run_distribute(
                vec![left_two],
                bad_cross_morsel_right,
                right_schema,
                12,
                1,
                None,
                &params,
            )
            .is_err()
        );
    }

    #[test]
    fn test_early_stop_and_parallel_worker_ordering() {
        let n_groups = 80i64;
        let left_df = df!(
            "group" => (0..n_groups).collect::<Vec<_>>(),
            "time" => vec![10i64; n_groups as usize],
        )
        .unwrap();
        let mut right_morsels = Vec::new();
        for g in 0..n_groups {
            right_morsels.push(
                df!(
                    "group" => vec![g; 20],
                    "time" => (0..20i64).collect::<Vec<_>>(),
                    "val" => (0..20i64).map(|t| g * 100 + t).collect::<Vec<_>>(),
                )
                .unwrap(),
            );
        }
        let right_full = accumulate_dataframes_vertical_unchecked(right_morsels.clone());
        let right_schema = right_full.schema().clone();
        let params = make_params(
            &["group"],
            vec![false],
            vec![false],
            AsofStrategy::Backward,
            true,
            None,
            true,
        );

        // Parallel workers (4) with small morsel size: linearized output matches exactly.
        let par_stats = run_distribute(
            vec![left_df.clone()],
            right_morsels.clone(),
            right_schema.clone(),
            32,
            4,
            None,
            &params,
        )
        .unwrap();
        let expected = compute_expected(left_df.clone(), right_full, &params);
        assert!(par_stats.out.equals_missing(&expected));
        assert!(par_stats.dispatches > 10);

        // Early stop after 1st dispatched chunk halts splitting without pulling all right morsels.
        let stop_stats = run_distribute(
            vec![left_df],
            right_morsels,
            right_schema,
            32,
            1,
            Some(1),
            &params,
        )
        .unwrap();
        assert!(
            (1..=4).contains(&stop_stats.dispatches),
            "expected early stop after at most a few buffered chunks, got {} dispatches",
            stop_stats.dispatches
        );
        assert!(
            stop_stats.total_right_rows_pushed < 400,
            "expected early stop before reading all 1,600 right rows, got {} rows pushed",
            stop_stats.total_right_rows_pushed
        );
    }

    #[test]
    fn test_empty_left_and_empty_right() {
        let empty_left = df!(
            "group" => Vec::<i64>::new(),
            "time" => Vec::<i64>::new(),
        )
        .unwrap();
        let non_empty_left = df!(
            "group" => [0i64, 1],
            "time" => [5i64, 10],
        )
        .unwrap();
        let empty_right = df!(
            "group" => Vec::<i64>::new(),
            "time" => Vec::<i64>::new(),
            "val" => Vec::<i64>::new(),
        )
        .unwrap();
        let non_empty_right = df!(
            "group" => [0i64, 1],
            "time" => [4i64, 9],
            "val" => [100i64, 200],
        )
        .unwrap();

        let params = make_params(
            &["group"],
            vec![false],
            vec![false],
            AsofStrategy::Backward,
            true,
            None,
            true,
        );

        let stats_empty_left = run_distribute(
            vec![empty_left.clone()],
            vec![non_empty_right.clone()],
            non_empty_right.schema().clone(),
            4,
            1,
            None,
            &params,
        )
        .unwrap();
        let expected_empty_left = compute_expected(empty_left, non_empty_right, &params);
        assert!(stats_empty_left.out.equals_missing(&expected_empty_left));

        let stats_empty_right = run_distribute(
            vec![non_empty_left.clone()],
            vec![empty_right.clone()],
            empty_right.schema().clone(),
            4,
            1,
            None,
            &params,
        )
        .unwrap();
        let expected_empty_right = compute_expected(non_empty_left, empty_right, &params);
        assert!(stats_empty_right.out.equals_missing(&expected_empty_right));
    }
}
