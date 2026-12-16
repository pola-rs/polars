use std::collections::VecDeque;
use std::sync::Arc;

use polars_async::primitives::connector;
use polars_async::primitives::wait_group::WaitToken;
use polars_core::frame::DataFrame;
use polars_core::schema::Schema;
use polars_error::PolarsResult;
use polars_utils::IdxSize;
use polars_utils::calc_morsel_split::PartSizesIter;
use polars_utils::index::idxsize_to_u64;

use crate::morsel::Morsel;
use crate::nodes::io_sinks::components::arrow_map_split::ArrowMapSplit;
use crate::nodes::io_sinks::components::df_with_offset::DfWithOffset;
use crate::nodes::io_sinks::components::sink_morsel::SinkMorsel;
use crate::nodes::io_sinks::components::size::{RowCountAndSize, TargetSinkMorselSize};

/// Splits large morsels / combines small morsels.
pub struct MorselResizePipeline {
    pub schema: Arc<Schema>,
    pub target_sink_morsel_size: TargetSinkMorselSize,
    pub inflight_morsel_semaphore: Arc<tokio::sync::Semaphore>,
    pub arrow_map_split: Option<ArrowMapSplit>,
    pub morsel_rx: connector::Receiver<Morsel>,
    pub morsel_tx: connector::Sender<SinkMorsel>,
}

impl MorselResizePipeline {
    /// # Returns
    /// Returns an error if number of rows overflowed `IdxSize::MAX`.
    pub async fn run(self) -> PolarsResult<RowCountAndSize> {
        let MorselResizePipeline {
            schema,
            target_sink_morsel_size,
            inflight_morsel_semaphore,
            arrow_map_split,
            mut morsel_rx,
            mut morsel_tx,
        } = self;

        let mut buffered_rows: VecDeque<DfWithOffset> = VecDeque::with_capacity(4);
        // <= physical_received_size, incremented as we scan more chunks from the physically
        // received morsel.
        let mut logical_received_size: RowCountAndSize = RowCountAndSize::default();
        let mut physical_received_size: RowCountAndSize = RowCountAndSize::default();
        // Must always be <= logical_received_size.
        let mut sent_size: RowCountAndSize = RowCountAndSize::default();

        let mut num_rows_to_take_iter = PartSizesIter::default();
        // Note: Lengths are reversed as we pop from this.
        let mut next_chunk_lengths: Vec<usize> = vec![];
        let mut wait_token: Option<WaitToken> = None;

        loop {
            let df_to_send = if let Some(num_rows_to_take) = num_rows_to_take_iter.next() {
                take_n_rows_from_buffered(Arc::clone(&schema), &mut buffered_rows, num_rows_to_take)
            } else if let Some(n_rows) = next_chunk_lengths.pop() {
                let next_chunk_size = logical_received_size
                    .calc_delta(n_rows as IdxSize, physical_received_size)
                    .unwrap();

                let logical_buffered_size = logical_received_size.checked_sub(sent_size).unwrap();

                let send_buffered_as_one_df;

                (send_buffered_as_one_df, num_rows_to_take_iter) = target_sink_morsel_size
                    .calc_next_splits(logical_buffered_size, next_chunk_size);

                logical_received_size = logical_received_size.add(next_chunk_size)?;

                if send_buffered_as_one_df {
                    take_n_rows_from_buffered(
                        Arc::clone(&schema),
                        &mut buffered_rows,
                        idxsize_to_u64(logical_buffered_size.num_rows),
                    )
                } else {
                    continue;
                }
            } else if let Ok(morsel) = {
                drop(wait_token.take());
                morsel_rx.recv().await
            } {
                assert_eq!(
                    logical_received_size.num_rows,
                    physical_received_size.num_rows
                );
                // Force num_bytes to match.
                logical_received_size = physical_received_size;

                let df: DataFrame;
                drop(wait_token.take());

                let sf;
                (sf, _, _, wait_token) = morsel.into_inner();
                df = sf.into_df().await;

                if df.height() == 0 {
                    continue;
                }

                let morsel_size = RowCountAndSize::new_from_df(&df);
                physical_received_size = physical_received_size.add(morsel_size)?;

                if let Some(s) = df
                    .columns()
                    .iter()
                    .filter_map(|c| c.as_series())
                    .max_by_key(|s| s.n_chunks())
                {
                    next_chunk_lengths.extend(s.chunk_lengths().rev());
                } else {
                    next_chunk_lengths.push(df.height());
                }

                buffered_rows.push_back(DfWithOffset::new(df));

                continue;
            } else {
                assert_eq!(
                    logical_received_size.num_rows,
                    physical_received_size.num_rows
                );
                // Force num_bytes to match.
                logical_received_size = physical_received_size;

                let logical_buffered_size = logical_received_size.checked_sub(sent_size).unwrap();

                if logical_buffered_size.num_rows == 0 {
                    assert!(buffered_rows.iter().all(|df| df.height() == 0));
                    break;
                }

                take_n_rows_from_buffered(
                    Arc::clone(&schema),
                    &mut buffered_rows,
                    idxsize_to_u64(logical_buffered_size.num_rows),
                )
            };

            sent_size = sent_size
                .add_delta(df_to_send.height() as IdxSize, logical_received_size)
                .unwrap();

            let mut pieces = ArrowMapSplit::pieces(arrow_map_split.as_ref(), df_to_send);
            while pieces.has_next() {
                let morsel_permit = inflight_morsel_semaphore
                    .clone()
                    .acquire_owned()
                    .await
                    .unwrap();
                // Sliced only now, so that a piece is prepared under its own permit.
                let piece = pieces.next().unwrap();

                if morsel_tx
                    .send(SinkMorsel::new(piece, morsel_permit))
                    .await
                    .is_err()
                {
                    return Ok(sent_size);
                };
            }
        }

        assert!(buffered_rows.iter().all(|df| df.height() == 0));
        assert_eq!(logical_received_size.num_rows, sent_size.num_rows);
        assert_eq!(physical_received_size.num_rows, sent_size.num_rows);

        Ok(physical_received_size)
    }
}

/// # Panics
/// Panics if `n_rows` is greater than the total number of rows in `buffered_rows`.
fn take_n_rows_from_buffered(
    schema: Arc<Schema>,
    buffered_rows: &mut VecDeque<DfWithOffset>,
    mut n_rows: u64,
) -> DataFrame {
    if n_rows == 0 {
        return DataFrame::empty_with_arc_schema(schema);
    }

    let mut stacked_df: Option<DataFrame> = None;

    while n_rows != 0 {
        let next_df = buffered_rows.front_mut().unwrap();

        let next_df = if next_df.height() as u64 > n_rows {
            next_df.split_off_front(n_rows as usize)
        } else {
            buffered_rows.pop_front().unwrap().into_df()
        };

        if next_df.height() as u64 == n_rows && stacked_df.is_none() {
            return next_df;
        }

        let next_df_height = next_df.height();

        match stacked_df.as_mut() {
            Some(df) => {
                df.vstack_mut_owned_unchecked(next_df);
            },
            None => stacked_df = Some(next_df),
        };

        n_rows -= next_df_height as u64;
    }

    stacked_df.unwrap()
}

#[cfg(all(test, feature = "dtype-map"))]
mod tests {
    use std::num::NonZeroU64;
    use std::pin::pin;
    use std::sync::Arc;
    use std::task::{Context, Poll};

    use futures::task::noop_waker_ref;
    use polars_async::primitives::connector;
    use polars_core::prelude::*;
    use polars_core::series::arrow_export::MAX_MAP_ENTRIES;
    use polars_core::utils::polars_arrow::array::{
        Array, BooleanArray, ListArray, NullArray, StructArray,
    };
    use polars_core::utils::polars_arrow::bitmap::Bitmap;
    use polars_core::utils::polars_arrow::offset::Offsets;
    use polars_utils::index::NonZeroIdxSize;

    use super::MorselResizePipeline;
    use crate::morsel::{Morsel, MorselSeq, SourceToken};
    use crate::nodes::io_sinks::components::arrow_map_split::ArrowMapSplit;
    use crate::nodes::io_sinks::components::size::{SplitMode, TargetSinkMorselSize};

    /// Two rows of 2^30 `Map(Boolean, Null)` entries, which only fit an arrow MAP one at a time;
    /// the zeroed keys are allocated lazily, so the entries cost no memory.
    fn oversized_map_frame() -> DataFrame {
        let dtype = DataType::new_map(DataType::Boolean, DataType::Null);
        let n = 1usize << 31;
        let entries = StructArray::new(
            dtype
                .as_map()
                .unwrap()
                .entries_dtype()
                .to_physical()
                .to_arrow(CompatLevel::newest()),
            n,
            vec![
                BooleanArray::new(ArrowDataType::Boolean, Bitmap::new_zeroed(n), None).boxed(),
                NullArray::new(ArrowDataType::Null, n).boxed(),
            ],
            None,
        );
        let maps = ListArray::<i64>::new(
            ListArray::<i64>::default_datatype(entries.dtype().clone()),
            Offsets::try_from_lengths([n / 2, n / 2].into_iter())
                .unwrap()
                .into(),
            entries.boxed(),
            None,
        );
        let s = unsafe {
            Series::from_chunks_and_dtype_unchecked("m".into(), vec![maps.boxed()], &dtype)
        };
        DataFrame::new_infer_height(vec![s.into_column()]).unwrap()
    }

    /// Each piece of a split morsel is sent under a permit of its own, so with one permit the
    /// second piece waits until the first is dropped.
    #[test]
    fn each_map_piece_holds_its_own_permit() {
        let df = oversized_map_frame();
        let arrow_dtypes: Arc<[ArrowDataType]> = df
            .columns()
            .iter()
            .map(|c| c.dtype().to_arrow(CompatLevel::newest()))
            .collect();
        let (mut input_tx, input_rx) = connector::connector();
        let (output_tx, mut output_rx) = connector::connector();
        let pipeline = MorselResizePipeline {
            schema: df.schema().clone(),
            target_sink_morsel_size: TargetSinkMorselSize {
                target_num_rows: NonZeroIdxSize::new(1024).unwrap(),
                target_num_bytes: NonZeroU64::MAX,
                target_num_bytes_min_rows: NonZeroIdxSize::new(1).unwrap(),
                target_num_rows_mode: SplitMode::Approximate,
            },
            inflight_morsel_semaphore: Arc::new(tokio::sync::Semaphore::new(1)),
            arrow_map_split: ArrowMapSplit::new(Some(arrow_dtypes), MAX_MAP_ENTRIES),
            morsel_rx: input_rx,
            morsel_tx: output_tx,
        };
        let morsel = Morsel::new_unregistered(df, MorselSeq::new(0), SourceToken::new());
        assert!(input_tx.try_send(morsel).is_ok());
        drop(input_tx);

        let mut run = pin!(pipeline.run());
        let mut cx = Context::from_waker(noop_waker_ref());

        assert!(run.as_mut().poll(&mut cx).is_pending());
        let first = output_rx.try_recv().ok().unwrap();
        assert_eq!(first.height(), 1);

        assert!(run.as_mut().poll(&mut cx).is_pending());
        assert!(output_rx.try_recv().is_err());

        drop(first);
        let Poll::Ready(sent) = run.as_mut().poll(&mut cx) else {
            panic!("the second piece was not sent after the first was dropped");
        };
        assert_eq!(sent.unwrap().num_rows, 2);
        assert_eq!(output_rx.try_recv().ok().unwrap().height(), 1);
    }
}
