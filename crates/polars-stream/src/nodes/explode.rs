use std::ops::Range;
use std::sync::Arc;

use polars_arrow::array::Array;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::prelude::{DataType, ExplodeOptions, Series, exploded_row_offsets};
use polars_utils::pl_str::PlSmallStr;
use polars_utils::scratch_vec::ScratchVec;

use super::compute_node_prelude::*;
use crate::morsel::get_ideal_morsel_size;

/// Explodes `columns`. Output of a morsel that has at least 1.5 times the ideal morsel size is
/// split into morsels of about equal size, at most the ideal morsel size.
pub struct ExplodeNode {
    columns: Arc<[PlSmallStr]>,
    options: ExplodeOptions,
}

impl ExplodeNode {
    pub fn new(columns: Arc<[PlSmallStr]>, options: ExplodeOptions) -> Self {
        assert!(!columns.is_empty());
        Self { columns, options }
    }
}

impl ComputeNode for ExplodeNode {
    fn name(&self) -> &str {
        "explode"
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
        assert!(recv_ports.len() == 1 && send_ports.len() == 1);
        let receivers = recv_ports[0].take().unwrap().parallel();
        let senders = send_ports[0].take().unwrap().parallel();
        let ideal_morsel_size = get_ideal_morsel_size();

        for (mut recv, mut send) in receivers.into_iter().zip(senders) {
            let slf = &*self;
            join_handles.push(scope.spawn_task(TaskPriority::High, async move {
                let wait_group = WaitGroup::default();
                let mut ranges = ScratchVec::default();
                while let Ok(morsel) = recv.recv().await {
                    let df = morsel.df().await;
                    // `explode` leaves columns that are neither List nor Array as they are.
                    let list = slf.columns.iter().find_map(|name| {
                        let c = df.column(name).ok()?;
                        (c.dtype().is_list() || c.dtype().is_array())
                            .then(|| c.as_materialized_series())
                    });
                    let Some(list) = list else {
                        drop(df);
                        if send.send(morsel).await.is_err() {
                            return Ok(());
                        }
                        continue;
                    };
                    let ranges = split_rows(list, slf.options, ideal_morsel_size, &mut ranges)?;
                    for rows in ranges {
                        let exploded = df
                            .slice(rows.clone())
                            .explode(slf.columns.iter(), slf.options)?;
                        // Only the fast path of `split_rows` can give rows without output.
                        if exploded.height() == 0 {
                            continue;
                        }

                        let mut out = Morsel::new_unregistered(
                            exploded,
                            morsel.seq(),
                            morsel.source_token().clone(),
                        );
                        out.set_consume_token(wait_group.token());
                        if send.send(out).await.is_err() {
                            return Ok(());
                        }
                        wait_group.wait().await;
                    }
                }

                Ok(())
            }));
        }
    }
}

/// Split the rows of `list` into ranges whose exploded output is about equally large and at most
/// `ideal_morsel_size`, unless a single row exceeds that on its own.
fn split_rows<'a>(
    list: &Series,
    options: ExplodeOptions,
    ideal_morsel_size: usize,
    ranges: &'a mut ScratchVec<Range<usize>>,
) -> PolarsResult<&'a [Range<usize>]> {
    let ranges = ranges.get();
    // Fast path: emit an output of less than 1.5 times the ideal morsel size as one morsel, which
    // skips exploded_row_offsets().
    if 2 * exploded_len_upper_bound(list, options)? < 3 * ideal_morsel_size {
        ranges.push(0..list.len());
        return Ok(ranges);
    }

    let row_offsets = exploded_row_offsets(list, options)?;
    let n_rows = *row_offsets.last() as usize;
    if n_rows == 0 {
        return Ok(ranges);
    }
    let n_morsels = n_rows.div_ceil(ideal_morsel_size);
    let morsel_size = n_rows.div_ceil(n_morsels) as i64;
    let row_offsets = row_offsets.as_slice();

    let mut start = 0;
    while start < list.len() {
        let base = row_offsets[start];
        // A row that exceeds the morsel size on its own forms a morsel.
        let first_end = row_offsets.partition_point(|&o| o <= base);
        let limit = i64::max(base + morsel_size, row_offsets[first_end]);
        let end = row_offsets.partition_point(|&o| o <= limit) - 1;
        ranges.push(start..end);
        start = end;
    }
    Ok(ranges)
}

/// Return an upper bound on the length of the output of `explode` on a List or Array `Series`,
/// without looking at its rows.
fn exploded_len_upper_bound(s: &Series, options: ExplodeOptions) -> PolarsResult<usize> {
    let mut bound = 0;
    match s.dtype() {
        DataType::List(_) => {
            for arr in s.list()?.downcast_iter() {
                let offsets = arr.offsets();
                // Null rows may cover values, so the span only bounds the values. A null or empty
                // row adds at most one null.
                bound += (*offsets.last() - *offsets.first()) as usize;
                if options.keep_nulls {
                    bound += arr.null_count();
                }
                if options.empty_as_null {
                    bound += arr.len();
                }
            }
        },
        #[cfg(feature = "dtype-array")]
        DataType::Array(_, width) => bound = s.len() * usize::max(*width, 1),
        dt => unreachable!("explode() on a non-explodable data type: {dt}"),
    }
    Ok(bound)
}
