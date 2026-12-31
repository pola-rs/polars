//! Skipping record batches by the statistics in the file footer.

use polars_arrow::bitmap::Bitmap;
use polars_core::prelude::*;
use polars_io::RowIndex;
use polars_io::ipc::pl_ipc_metadata::{PlIpcBatchStatistics, PlIpcMetadata};
use polars_io::predicates::SkipBatchPredicate;
use polars_plan::plans::predicates::null_count_dtype;
use polars_utils::format_pl_smallstr;

use crate::nodes::io_sources::multi_scan::components::column_selector::ColumnSelector;
use crate::nodes::io_sources::multi_scan::components::projection::Projection;

struct StatisticsColumns {
    min: Column,
    max: Column,
    null_count: Column,
}

impl StatisticsColumns {
    /// Statistics that never let a record batch be skipped.
    fn unknown(dtype: &DataType, height: usize) -> Self {
        Self {
            min: Column::full_null(PlSmallStr::EMPTY, height, dtype),
            max: Column::full_null(PlSmallStr::EMPTY, height, dtype),
            null_count: Column::full_null(PlSmallStr::EMPTY, height, &null_count_dtype(dtype)),
        }
    }
}

/// Returns the record batches that the predicate skips, as set bits.
///
/// - `sbp` and `live_columns`: the skip batch predicate and the columns it reads.
/// - `pl_metadata`: the Polars metadata of the file, with its row counts and statistics.
/// - `file_schema`: the schema of the file.
/// - `projection`: the projection of the read, which may cast columns.
/// - `row_index`: the row index of the read, whose statistics follow from the row counts.
///
/// `None` if no column the predicate reads has statistics, from the footer or the row index. A
/// column without statistics does not prevent skipping by the other columns.
pub(super) fn record_batch_skip_mask(
    sbp: &dyn SkipBatchPredicate,
    live_columns: &PlIndexSet<PlSmallStr>,
    pl_metadata: &PlIpcMetadata,
    file_schema: &ArrowSchema,
    projection: &Projection,
    row_index: Option<&RowIndex>,
) -> PolarsResult<Option<Bitmap>> {
    let cum_len = &pl_metadata.record_batch_cum_len;
    let num_batches = cum_len.len();
    // The first row of each record batch, and the row after its last.
    let row_ranges = (0..num_batches)
        .map(|i| (i.checked_sub(1).map_or(0, |prev| cum_len[prev]), cum_len[i]))
        .collect::<Vec<_>>();

    let lengths: Vec<IdxSize> = row_ranges.iter().map(|(start, end)| end - start).collect();
    let mut columns = Vec::with_capacity(1 + 4 * live_columns.len());
    columns.push(Column::new("len".into(), lengths));
    let mut any_known = false;

    for name in live_columns.iter() {
        let (dtype, statistics) = match row_index {
            Some(ri) if ri.name == *name => {
                (IDX_DTYPE, Some(row_index_statistics(ri, &row_ranges)))
            },
            _ => {
                // The predicate's schema has the dtypes it compares the statistics as. Without
                // one, not even unknown statistics can be built, so nothing is skipped.
                let Some(dtype) = sbp.schema().get(name) else {
                    return Ok(None);
                };
                let statistics =
                    footer_statistics(name, dtype, pl_metadata, file_schema, projection)?;
                (dtype.clone(), statistics)
            },
        };
        any_known |= statistics.is_some();
        let statistics =
            statistics.unwrap_or_else(|| StatisticsColumns::unknown(&dtype, num_batches));
        // The footer has no NaN counts, which never skips.
        let nan_count = Column::full_null(
            format_pl_smallstr!("{name}_nan"),
            num_batches,
            statistics.null_count.dtype(),
        );
        columns.extend([
            statistics.min.with_name(format_pl_smallstr!("{name}_min")),
            statistics.max.with_name(format_pl_smallstr!("{name}_max")),
            statistics
                .null_count
                .with_name(format_pl_smallstr!("{name}_nc")),
            nan_count,
        ]);
    }

    if !any_known {
        return Ok(None);
    }
    let statistics_df = DataFrame::new(num_batches, columns)?;
    sbp.evaluate_with_stat_df(&statistics_df).map(Some)
}

/// The footer statistics of the output column `name`, as `dtype`.
///
/// `None` if the column is missing from the file, the footer has no statistics for it, the writer
/// does not store statistics for its dtype in the file, a value does not fit that dtype, or the
/// statistics cannot be cast to `dtype` the way the scan casts the column.
fn footer_statistics(
    name: &PlSmallStr,
    dtype: &DataType,
    pl_metadata: &PlIpcMetadata,
    file_schema: &ArrowSchema,
    projection: &Projection,
) -> PolarsResult<Option<StatisticsColumns>> {
    let Some(mapped) = projection.get_mapped_projection_ref_by_output_name(name) else {
        return Ok(None);
    };
    let Some(column) = pl_metadata
        .column_statistics
        .iter()
        .find(|c| c.name() == mapped.source_name)
    else {
        return Ok(None);
    };
    let Some(field) = file_schema.get(mapped.source_name) else {
        return Ok(None);
    };
    let file_dtype = DataType::from_arrow_field(field)?;
    // Only the dtypes the writer stores statistics for. Float statistics, for one, leave out NaN.
    if !PlIpcBatchStatistics::supports_dtype(&file_dtype) {
        return Ok(None);
    }

    let Some([mut min, mut max, mut null_count]) = column.to_columns(&file_dtype) else {
        return Ok(None);
    };

    // The scan casts the column, so cast its minimum and maximum the same way. This is valid
    // because the casts a scan allows keep the order of values.
    if let Some(transform) = mapped.resolved_transform {
        let selector = transform.attach_transforms(ColumnSelector::Position(0));
        let height = min.len();
        // A cast can fail on the value of one record batch, e.g. a timestamp that overflows a
        // finer time unit. The scan may not read that record batch, so this must not fail it.
        let (Ok(cast_min), Ok(cast_max)) = (
            selector.select_from_columns(&[min], height),
            selector.select_from_columns(&[max], height),
        ) else {
            return Ok(None);
        };
        min = cast_min;
        max = cast_max;
        // A cast that can add nulls leaves the null count unknown.
        null_count = selector
            .null_count_transform()
            .select_from_columns(&[null_count], height)?;
    }
    // The predicate compares the statistics as `dtype`. Statistics of another dtype could
    // compare differently, so they are not used.
    if min.dtype() != dtype {
        return Ok(None);
    }

    Ok(Some(StatisticsColumns {
        min,
        max,
        null_count,
    }))
}

/// The statistics of the row index `ri`, given the first row of each record batch and the row
/// after its last.
fn row_index_statistics(ri: &RowIndex, row_ranges: &[(IdxSize, IdxSize)]) -> StatisticsColumns {
    let (min, max): (Vec<Option<IdxSize>>, Vec<Option<IdxSize>>) = row_ranges
        .iter()
        .map(|&(start, end)| {
            // Unknown for an empty record batch, or when the row index overflows.
            let min = ri.offset.checked_add(start).filter(|_| end > start);
            let max = min.and(ri.offset.checked_add(end.saturating_sub(1)));
            (min, max)
        })
        .unzip();

    StatisticsColumns {
        min: IdxCa::from_iter(min).into_column(),
        max: IdxCa::from_iter(max).into_column(),
        null_count: IdxCa::from_vec(PlSmallStr::EMPTY, vec![0; row_ranges.len()]).into_column(),
    }
}
