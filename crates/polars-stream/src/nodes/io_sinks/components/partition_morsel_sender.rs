use std::sync::Arc;

use polars_async::executor::{self, TaskPriority};
use polars_core::frame::DataFrame;
use polars_error::PolarsResult;
use polars_plan::dsl::file_provider::FileProviderArgs;
use polars_utils::IdxSize;

use crate::nodes::io_sinks::components::arrow_map_split::ArrowMapSplit;
use crate::nodes::io_sinks::components::error_capture::ErrorCapture;
use crate::nodes::io_sinks::components::file_sink::FileSinkPermit;
use crate::nodes::io_sinks::components::hstack_columns::HStackColumns;
use crate::nodes::io_sinks::components::partition_sink_starter::PartitionSinkStarter;
use crate::nodes::io_sinks::components::partition_state::{
    PartitionState, empty_without_dictionaries,
};
use crate::nodes::io_sinks::components::sink_morsel::SinkMorsel;
use crate::nodes::io_sinks::components::size::{
    NonZeroRowCountAndSize, RowCountAndSize, SplitMode, TargetSinkMorselSize,
};

pub struct PartitionMorselSender {
    /// Note: Must be <= `file_size_limit` if there is one.
    pub target_sink_morsel_size: TargetSinkMorselSize,
    pub file_size_limit: NonZeroRowCountAndSize,
    pub inflight_morsel_semaphore: Arc<tokio::sync::Semaphore>,
    pub arrow_map_split: Option<ArrowMapSplit>,
    pub open_sinks_semaphore: Arc<tokio::sync::Semaphore>,
    pub partition_sink_starter: PartitionSinkStarter,
    /// For include_key: true
    pub hstack_keys: Option<HStackColumns>,
    pub error_capture: ErrorCapture,
}

impl PartitionMorselSender {
    /// # Panics
    /// Panics if `partition.file_sink_task_data` is `None`.
    pub async fn send_morsels(
        &self,
        partition: &mut PartitionState,
        flush: bool,
    ) -> PolarsResult<()> {
        loop {
            let file_sink_task_data = partition.file_sink_task_data.as_mut().unwrap();

            let mut used_row_capacity: RowCountAndSize;
            let mut available_row_capacity: RowCountAndSize;

            macro_rules! calc_used_and_available_capacities {
                ($file_sink_task_data:expr) => {{
                    used_row_capacity = partition
                        .sinked_size
                        .checked_sub($file_sink_task_data.start_position())
                        .unwrap();
                    available_row_capacity = if self.file_size_limit.get() == RowCountAndSize::MAX {
                        RowCountAndSize::MAX
                    } else {
                        let file_size_limit = self.file_size_limit.get();
                        RowCountAndSize {
                            num_rows: IdxSize::checked_sub(
                                file_size_limit.num_rows,
                                used_row_capacity.num_rows,
                            )
                            .unwrap(),
                            num_bytes: u64::saturating_sub(
                                file_size_limit.num_bytes,
                                used_row_capacity.num_bytes,
                            ),
                        }
                    };
                }};
            }

            calc_used_and_available_capacities!(file_sink_task_data);

            if used_row_capacity.num_rows == 0 && available_row_capacity.num_rows == 0 {
                available_row_capacity = RowCountAndSize {
                    num_rows: 1,
                    num_bytes: u64::MAX,
                };
            }

            let buffered_size = partition.buffered_size();

            let Some(num_rows_to_take) = self.next_rows_to_take(buffered_size, flush) else {
                return Ok(());
            };

            let file_min_available_rows_for_byte_size = self
                .target_sink_morsel_size
                .target_num_rows
                .get()
                .saturating_sub(used_row_capacity.num_rows);

            let max_takeable_rows: IdxSize = available_row_capacity
                .num_rows_takeable_from(buffered_size, file_min_available_rows_for_byte_size);

            let start_new_sink = max_takeable_rows == 0;
            let num_rows_to_take = if start_new_sink {
                num_rows_to_take
            } else {
                IdxSize::min(num_rows_to_take, max_takeable_rows)
            };

            if start_new_sink {
                assert!(used_row_capacity.num_rows > 0);
                let handle = partition.file_sink_task_data.take().unwrap().close();

                let file_permit: FileSinkPermit =
                    if let Ok(permit) = self.open_sinks_semaphore.clone().try_acquire_owned() {
                        executor::spawn(
                            TaskPriority::Low,
                            self.partition_sink_starter.task_metrics.as_deref(),
                            self.error_capture.clone().wrap_future(handle),
                        );

                        permit
                    } else {
                        handle.await?
                    };

                partition.file_sink_task_data = Some(self.partition_sink_starter.start_sink(
                    FileProviderArgs {
                        index_in_partition: partition.num_sink_opens,
                        partition_keys: partition.keys_df.clone(),
                    },
                    partition.sinked_size,
                    file_permit,
                )?);
                partition.num_sink_opens += 1;
            }

            let file_sink_task_data = partition.file_sink_task_data.as_mut().unwrap();

            if start_new_sink {
                calc_used_and_available_capacities!(file_sink_task_data);
            }

            let (df, remaining) = partition.buffered_rows.split_at(
                #[allow(clippy::unnecessary_fallible_conversions)]
                i64::try_from(num_rows_to_take).unwrap(),
            );

            partition.buffered_rows = if remaining.height() == 0 {
                empty_without_dictionaries(&remaining)
            } else {
                remaining
            };

            let morsel_height: IdxSize = IdxSize::try_from(df.height()).unwrap();

            debug_assert!(
                self.target_sink_morsel_size.target_num_rows.get()
                    <= self.file_size_limit.get().num_rows
            );

            if self.target_sink_morsel_size.target_num_rows_mode == SplitMode::Exact {
                debug_assert!(morsel_height <= self.target_sink_morsel_size.target_num_rows.get());
            }

            assert!((1..=available_row_capacity.num_rows).contains(&morsel_height));

            // The keys are added before the split, whose arrow dtypes follow the file schema.
            let df = match self.hstack_keys.as_ref() {
                Some(hstack_keys) => {
                    let height = df.height();
                    let new_columns = hstack_keys.hstack_columns_broadcast(
                        height,
                        df.columns(),
                        partition.keys_df.columns(),
                    );
                    unsafe { DataFrame::new_unchecked(height, new_columns) }
                },
                None => df,
            };

            let mut pieces = ArrowMapSplit::pieces(self.arrow_map_split.as_ref(), df);
            while pieces.has_next() {
                let morsel_permit = self
                    .inflight_morsel_semaphore
                    .clone()
                    .acquire_owned()
                    .await
                    .unwrap();
                // Sliced only now, so that a piece is prepared under its own permit.
                let morsel = SinkMorsel::new(pieces.next().unwrap(), morsel_permit);

                if file_sink_task_data.send_morsel(morsel).await.is_err() {
                    let handle = partition.file_sink_task_data.take().unwrap().close();
                    return Err(handle.await.unwrap_err());
                }
            }

            partition.sinked_size = partition
                .sinked_size
                .add_delta(morsel_height, partition.total_size)
                .unwrap();
        }
    }

    pub fn next_rows_to_take(
        &self,
        buffered_size: RowCountAndSize,
        flush: bool,
    ) -> Option<IdxSize> {
        self.target_sink_morsel_size
            .calc_next_splits(RowCountAndSize::default(), buffered_size)
            .1
            .next()
            .map(|n_rows| n_rows as IdxSize)
            .or_else(|| (flush && buffered_size.num_rows != 0).then_some(buffered_size.num_rows))
    }
}
