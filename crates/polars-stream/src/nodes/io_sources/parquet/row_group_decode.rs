use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use polars_async::executor::{TaskMetricAggregator, TaskPriority};
use polars_async::primitives::opt_spawned_future::parallelize_first_to_local;
use polars_buffer::Buffer;
use polars_core::frame::DataFrame;
use polars_core::frame::column::{DictionaryColumn, SharedDictionary, dictionary_codes_enabled};
use polars_core::prelude::{
    ArrowDataType, ArrowField, BooleanChunked, ChunkFilter, Column, DataType, IDX_DTYPE,
    IntoColumn, StringChunked, UInt32Chunked,
};
use polars_core::scalar::Scalar;
use polars_core::series::Series;
use polars_core::utils::polars_arrow::array::{Array, Utf8ViewArray, View};
use polars_core::utils::polars_arrow::bitmap::Bitmap;
use polars_core::utils::polars_arrow::bitmap::bitmask::BitMask;
use polars_error::{PolarsResult, polars_ensure};
use polars_io::RowIndex;
use polars_io::predicates::{DynamicPredicateSource, PhysicalIoExpr, ScanIOPredicate};
use polars_io::prelude::_internal::canonicalize_parquet_maps;
use polars_io::prelude::try_set_sorted_flag;
use polars_parquet::read::{ColumnChunkMetadata, Filter, PredicateFilter, PrimitiveLogicalType};
use polars_utils::pl_str::PlSmallStr;
use polars_utils::{IdxSize, UnitVec};

use super::passes::{
    LARGE_COLUMN_BYTES, Passes, Selectivity, keeps_most_rows, plan_passes, promote,
    small_columns_first,
};
use super::row_group_data_fetch::RowGroupData;
use super::statistics::RuntimeRangeSkipper;
use crate::nodes::io_sources::parquet::projection::ArrowFieldProjection;

/// Where a column of a row group comes from. Sorts in output order.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Source {
    RowIndex,
    /// Index into `RowGroupDecoder::projected_arrow_fields`.
    Field(usize),
}

/// The conjuncts of the predicate that read one column.
pub(super) struct PredicateColumn {
    pub(super) source: Source,
    /// The static conjuncts, conjoined.
    pub(super) predicate: Option<Arc<dyn PhysicalIoExpr>>,
    /// Evaluates `predicate` while decoding, when the decoder may.
    pub(super) decode_filter: Option<PredicateFilter>,
    /// The value of every kept row when `predicate` is an equality.
    pub(super) constant: Option<Scalar>,
    pub(super) dynamic: Vec<DynamicConjunct>,
}

impl PredicateColumn {
    fn filters_rows(&self) -> bool {
        self.predicate.is_some() || self.dynamic.iter().any(|d| d.is_active())
    }
}

/// A conjunct on a predicate column that a producer sets at run time. It is
/// evaluated once it is set and rejects rows, and no longer once it keeps most
/// of the rows it sees, when its source allows that.
pub(super) struct DynamicConjunct {
    pub(super) predicate: Arc<dyn PhysicalIoExpr>,
    pub(super) source: Arc<dyn DynamicPredicateSource>,
    /// Set once the conjunct was seen filtering rows, so the next row group
    /// measures it on every row.
    activated: AtomicBool,
    measured: Mutex<Selectivity>,
    bypassed: AtomicBool,
}

impl DynamicConjunct {
    pub(super) fn new(
        predicate: Arc<dyn PhysicalIoExpr>,
        source: Arc<dyn DynamicPredicateSource>,
    ) -> Self {
        Self {
            predicate,
            source,
            activated: AtomicBool::new(false),
            measured: Mutex::new(Selectivity::default()),
            bypassed: AtomicBool::new(false),
        }
    }

    fn is_active(&self) -> bool {
        !self.bypassed.load(Ordering::Relaxed) && self.source.filters_rows()
    }

    /// Whether the conjunct filters rows and was not seen doing so before.
    fn newly_active(&self) -> bool {
        self.source.filters_rows() && !self.activated.swap(true, Ordering::Relaxed)
    }

    fn is_measured(&self) -> bool {
        self.measured.lock().unwrap().input_rows > 0
    }

    /// Count the rows an evaluation saw and kept.
    fn measure(&self, input_rows: usize, kept_rows: usize) {
        let measured = {
            let mut measured = self.measured.lock().unwrap();
            measured.input_rows += input_rows;
            measured.kept_rows += kept_rows;
            *measured
        };
        if keeps_most_rows(measured.kept_rows, measured.input_rows)
            && self.source.can_bypass()
            && !self.bypassed.swap(true, Ordering::Relaxed)
            && polars_core::config::verbose()
        {
            eprintln!(
                "[ParquetFileReader]: Dynamic predicate bypassed, it kept {} of {} rows",
                measured.kept_rows, measured.input_rows
            );
        }
    }
}

/// Turns row group data into DataFrames.
pub(super) struct RowGroupDecoder {
    pub(super) num_pipelines: usize,
    pub(super) task_metrics: Option<Arc<TaskMetricAggregator>>,
    pub(super) projected_arrow_fields: Arc<[ArrowFieldProjection]>,
    pub(super) row_index: Option<RowIndex>,
    pub(super) predicate: Option<ScanIOPredicate>,
    pub(super) use_prefiltered: bool,
    /// Indices into `projected_arrow_fields. This must be sorted.
    pub(super) predicate_field_indices: Arc<[usize]>,
    /// The conjuncts of the predicate that read one column.
    pub(super) predicate_columns: Arc<[PredicateColumn]>,
    /// The part of the predicate `predicate_columns` do not cover.
    pub(super) rest_predicate: Option<Arc<dyn PhysicalIoExpr>>,
    /// The predicate fields no predicate column reads. Sorted.
    pub(super) rest_field_indices: Arc<[usize]>,
    /// The predicate columns decoded in each pass over a row group, as indices into
    /// `predicate_columns`; the last pass also decodes `rest_field_indices`. Rows a
    /// pass rejects are not decoded by the next. Shared with the other files in the scan.
    pub(super) passes: Arc<Passes>,
    /// Indices into `projected_arrow_fields. This must be sorted.
    pub(super) non_predicate_field_indices: Arc<[usize]>,
    /// Per projected field: whether it is only read to evaluate the predicate, so that it is not
    /// part of the output. `None` if all fields are kept.
    pub(super) dropped_fields: Option<Bitmap>,
    /// Columns to keep in ordinary decode order, including the row index if present.
    /// `None` if all columns are kept.
    pub(super) output_keep_mask: Option<Bitmap>,
    /// Per projected field: whether it is dropped (see `dropped_fields`) and not read by
    /// `rest_predicate`, so that it can be dropped right after its own evaluation.
    pub(super) early_dropped_fields: Option<Bitmap>,
    pub(super) target_values_per_thread: usize,
    pub(super) runtime_range_skipper: Option<Arc<RuntimeRangeSkipper>>,
}

impl RowGroupDecoder {
    /// Number of tasks a row group of `n_rows` rows decodes in: columns split by
    /// `target_values_per_thread`, or into at most `num_pipelines` tasks when prefiltered.
    pub(super) fn decode_tasks(&self, n_rows: usize, sliced: bool) -> usize {
        let n_cols = self.projected_arrow_fields.len();
        if self.prefilters(sliced, self.nothing_to_evaluate()) {
            n_cols.min(self.num_pipelines)
        } else {
            n_cols.div_ceil(calc_cols_per_thread(n_rows, self.target_values_per_thread))
        }
    }

    fn is_dropped_early(&self, source: Source) -> bool {
        match source {
            Source::Field(i) => self
                .early_dropped_fields
                .as_ref()
                .is_some_and(|fields| fields.get_bit(i)),
            Source::RowIndex => false,
        }
    }

    fn is_dropped(&self, source: Source) -> bool {
        match source {
            Source::Field(i) => self
                .dropped_fields
                .as_ref()
                .is_some_and(|fields| fields.get_bit(i)),
            Source::RowIndex => false,
        }
    }

    /// Whether a row group is decoded by `row_group_data_to_df_prefiltered`.
    fn prefilters(&self, sliced: bool, nothing_to_evaluate: bool) -> bool {
        self.use_prefiltered
            && !sliced
            && !self.predicate_field_indices.is_empty()
            && !nothing_to_evaluate
    }

    pub(super) async fn row_group_data_to_df(
        &self,
        mut row_group_data: RowGroupData,
    ) -> PolarsResult<DataFrame> {
        if self
            .runtime_range_skipper
            .as_ref()
            .is_some_and(|s| s.skips(row_group_data.row_group_idx))
        {
            return Ok(self.empty_df());
        }

        row_group_data.fetched_bytes.fetch_if_evicted().await?;

        // If the slice consumes the entire row-group. Don't slice. This allows for prefiltering to
        // happen more often until we properly support prefiltering with pre-slices.
        row_group_data.slice.take_if(|slice| {
            slice.0 == 0 && slice.1 >= row_group_data.row_group_metadata.num_rows()
        });

        let nothing_to_evaluate = self.nothing_to_evaluate();
        if self.prefilters(row_group_data.slice.is_some(), nothing_to_evaluate) {
            self.row_group_data_to_df_prefiltered(row_group_data).await
        } else {
            self.row_group_data_to_df_impl(row_group_data, nothing_to_evaluate)
                .await
        }
    }

    /// The output of a row group without rows.
    fn empty_df(&self) -> DataFrame {
        let columns = self
            .row_index
            .iter()
            .map(|ri| Column::new_empty(ri.name.clone(), &IDX_DTYPE))
            .chain(
                self.projected_arrow_fields
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| !self.is_dropped(Source::Field(i)))
                    .map(|(_, p)| Column::new_empty(p.output_name().clone(), p.output_dtype())),
            )
            .collect();
        unsafe { DataFrame::new_unchecked(0, columns) }
    }

    /// Whether the predicate keeps every row for now: it has no static part
    /// and none of its dynamic conjuncts filters rows.
    fn nothing_to_evaluate(&self) -> bool {
        self.use_prefiltered
            && self.rest_predicate.is_none()
            && self
                .predicate_columns
                .iter()
                .all(|c| c.predicate.is_none() && c.dynamic.iter().all(|d| !d.is_active()))
    }

    async fn row_group_data_to_df_impl(
        &self,
        row_group_data: RowGroupData,
        nothing_to_evaluate: bool,
    ) -> PolarsResult<DataFrame> {
        let row_group_data = Arc::new(row_group_data);

        let out_width = self.row_index.is_some() as usize + self.projected_arrow_fields.len();

        let mut out_columns = Vec::with_capacity(out_width);

        let slice_range = row_group_data
            .slice
            .map(|(offset, len)| offset..offset + len)
            .unwrap_or(0..row_group_data.row_group_metadata.num_rows());

        assert!(slice_range.end <= row_group_data.row_group_metadata.num_rows());

        if let Some(s) = self.materialize_row_index(row_group_data.as_ref(), slice_range.clone())? {
            out_columns.push(s);
        }

        let mut decoded_cols = Vec::with_capacity(row_group_data.row_group_metadata.n_columns());
        self.decode_projected_columns(
            &mut decoded_cols,
            &row_group_data,
            Some(polars_parquet::read::Filter::Range(slice_range.clone())),
        )
        .await?;

        drop(row_group_data);

        let projection_height = slice_range.len();

        out_columns.extend(decoded_cols);

        let df = unsafe { DataFrame::new_unchecked(projection_height, out_columns) };

        let mask = self
            .predicate
            .as_ref()
            .filter(|p| p.filters_rows && !nothing_to_evaluate)
            .map(|p| p.predicate.evaluate_io(&df))
            .transpose()?;

        let mut columns = df.into_columns();
        // Drop columns only needed for the predicate before gathering rows.
        let expected_width = if let Some(keep) = &self.output_keep_mask {
            let mut keep_iter = keep.iter();
            columns.retain(|_| keep_iter.next().unwrap());
            keep.set_bits()
        } else {
            out_width
        };
        assert_eq!(columns.len(), expected_width);

        let height = if let Some(mask) = &mask {
            let mask = mask.bool().unwrap();
            columns = filter_cols(
                columns,
                mask,
                self.target_values_per_thread,
                self.task_metrics.as_deref(),
            )
            .await?;
            columns
                .first()
                .map_or_else(|| mask.num_trues(), Column::len)
        } else {
            projection_height
        };

        Ok(unsafe { DataFrame::new_unchecked(height, columns) })
    }

    fn materialize_row_index(
        &self,
        row_group_data: &RowGroupData,
        slice_range: core::ops::Range<usize>,
    ) -> PolarsResult<Option<Column>> {
        self.row_index
            .as_ref()
            .map(|row_index| row_index_column(row_index, row_group_data, slice_range))
            .transpose()
    }

    /// Potentially parallelizes based on number of rows & columns. Decoded columns are appended to
    /// `out_vec`.
    async fn decode_projected_columns(
        &self,
        out_vec: &mut Vec<Column>,
        row_group_data: &Arc<RowGroupData>,
        filter: Option<polars_parquet::read::Filter>,
    ) -> PolarsResult<()> {
        let projected_arrow_fields = &self.projected_arrow_fields;
        let expected_num_rows = filter
            .as_ref()
            .map_or(row_group_data.row_group_metadata.num_rows(), |x| {
                x.num_rows(row_group_data.row_group_metadata.num_rows())
            });

        // Ensure we provide the same output column order as the pre-filtered decode.
        let get_projected_field_at_output_index = {
            let predicate_field_indices = self.predicate_field_indices.clone();
            let non_predicate_field_indices = self.non_predicate_field_indices.clone();

            move |i| {
                projected_field_at_output_index(
                    i,
                    &predicate_field_indices,
                    &non_predicate_field_indices,
                )
            }
        };

        let cols_per_thread = calc_cols_per_thread(
            row_group_data.row_group_metadata.num_rows(),
            self.target_values_per_thread,
        );

        let projected_arrow_fields = projected_arrow_fields.clone();
        let row_group_data_2 = row_group_data.clone();

        let task_handles = {
            let projected_arrow_fields = projected_arrow_fields.clone();
            let filter = filter.clone();

            parallelize_first_to_local(
                TaskPriority::Low,
                self.task_metrics.as_deref(),
                (0..projected_arrow_fields.len())
                    .step_by(cols_per_thread)
                    .map(move |offset| {
                        let row_group_data = row_group_data_2.clone();
                        let projected_arrow_fields = projected_arrow_fields.clone();
                        let filter = filter.clone();
                        let get_projected_field_at_output_index =
                            get_projected_field_at_output_index.clone();

                        async move {
                            // This is exact as we have already taken out the remainder.
                            (offset
                                ..offset
                                    .saturating_add(cols_per_thread)
                                    .min(projected_arrow_fields.len()))
                                .map(|i| {
                                    let projection = &projected_arrow_fields
                                        [get_projected_field_at_output_index(i)];

                                    let (col, pred_true_mask) = decode_column(
                                        projection,
                                        &row_group_data,
                                        filter.clone(),
                                        expected_num_rows,
                                    )?;

                                    let col = projection
                                        .apply_transform(col, row_group_data.row_group_idx)?;

                                    Ok((col, pred_true_mask))
                                })
                                .collect::<PolarsResult<UnitVec<_>>>()
                        }
                    }),
            )
        };

        for fut in task_handles {
            out_vec.extend(fut.await?.into_iter().map(|(c, _)| c));
        }

        Ok(())
    }
}

/// Fields are decoded in predicate-first order when there are any predicate fields.
pub(super) fn projected_field_at_output_index(
    i: usize,
    predicate_field_indices: &[usize],
    non_predicate_field_indices: &[usize],
) -> usize {
    if predicate_field_indices.is_empty() {
        i
    } else if i < predicate_field_indices.len() {
        predicate_field_indices[i]
    } else {
        non_predicate_field_indices[i - predicate_field_indices.len()]
    }
}

fn row_index_column(
    row_index: &RowIndex,
    row_group_data: &RowGroupData,
    slice_range: core::ops::Range<usize>,
) -> PolarsResult<Column> {
    let offset = row_index.offset.saturating_add(
        IdxSize::try_from(row_group_data.row_offset + slice_range.start).unwrap_or(IdxSize::MAX),
    );
    // The DataFrame can be empty at this point if no columns were projected from the file,
    // so we create the row index column manually instead of using `df.with_row_index` to
    // ensure it has the correct number of rows.
    Column::new_row_index(row_index.name.clone(), offset, slice_range.len())
}

/// The column chunks of the leaves of `projection` to decode: all leaves of the column, or the
/// selected ones of a pruned struct.
fn projected_column_chunks<'a>(
    projection: &'a ArrowFieldProjection,
    row_group_data: &'a RowGroupData,
) -> Option<impl Iterator<Item = &'a ColumnChunkMetadata>> {
    let leaves = projection.leaves(row_group_data.row_group_idx);

    Some(
        row_group_data
            .row_group_metadata
            .columns_under_root_iter(&projection.arrow_field().name)?
            .enumerate()
            .filter(move |(i, _)| leaves.is_none_or(|leaves| leaves.binary_search(i).is_ok()))
            .map(|(_, col_md)| col_md),
    )
}

fn compressed_bytes(
    projection: &ArrowFieldProjection,
    row_group_data: &RowGroupData,
) -> PolarsResult<usize> {
    let mut bytes = 0;
    for col_md in projected_column_chunks(projection, row_group_data)
        .into_iter()
        .flatten()
    {
        bytes += col_md.compressed_size()? as usize;
    }
    Ok(bytes)
}

fn decode_column(
    projection: &ArrowFieldProjection,
    row_group_data: &RowGroupData,
    filter: Option<polars_parquet::read::Filter>,
    expected_num_rows: usize,
) -> PolarsResult<(Column, Bitmap)> {
    let arrow_field = projection.decode_field(row_group_data.row_group_idx);
    let Some(iter) = projected_column_chunks(projection, row_group_data) else {
        return Ok((
            Column::full_null(
                arrow_field.name.clone(),
                expected_num_rows,
                &DataType::from_arrow_field(arrow_field)?,
            ),
            Bitmap::default(),
        ));
    };

    let columns_to_deserialize = iter
        .map(|col_md| {
            let byte_range = col_md.byte_range()?;

            Ok((
                col_md,
                row_group_data
                    .fetched_bytes
                    .get_range(byte_range.start as usize..byte_range.end as usize)?,
            ))
        })
        .collect::<PolarsResult<Vec<_>>>()?;

    let skip_num_rows_check = matches!(filter, Some(Filter::Predicate(_)));

    if let Some((column, pred_true_mask)) =
        try_decode_dictionary_column(arrow_field, &columns_to_deserialize, filter.clone())?
    {
        if !skip_num_rows_check {
            check_num_rows(&arrow_field.name, column.len(), expected_num_rows)?;
        }
        return Ok((column, pred_true_mask));
    }

    let (arrays, pred_true_mask) = polars_io::prelude::_internal::to_deserializer(
        columns_to_deserialize,
        arrow_field.clone(),
        filter,
    )?;

    if !skip_num_rows_check {
        let num_rows = arrays.iter().map(|array| array.len()).sum::<usize>();
        check_num_rows(&arrow_field.name, num_rows, expected_num_rows)?;
    }

    let mut series = Series::try_from((arrow_field, arrays))?;
    canonicalize_parquet_maps(&mut series)?;

    try_set_sorted_flag(&mut series, &row_group_data.row_group_metadata);

    // TODO: Also load in the metadata.

    Ok((series.into_column(), pred_true_mask))
}

/// A dictionary-coded column is only kept when the dictionary has at most one value per this many
/// rows; a larger dictionary saves too little.
const MIN_ROWS_PER_DICTIONARY_VALUE: usize = 8;
/// The same for values that fit in a view (12 bytes), which are cheap to hash and compare.
const MIN_ROWS_PER_SHORT_DICTIONARY_VALUE: usize = 32;

/// Whether `num_rows` rows of a column chunk (those its filter keeps) are worth decoding as codes
/// into a dictionary of `dict_len` values taking `dict_bytes` bytes (PLAIN-encoded, so with a
/// 4-byte length each).
fn dictionary_pays_off(num_rows: usize, dict_len: usize, dict_bytes: usize) -> bool {
    let avg_len = dict_bytes.saturating_sub(4 * dict_len) / dict_len.max(1);
    let min_rows_per_value = if avg_len <= View::MAX_INLINE_SIZE as usize {
        MIN_ROWS_PER_SHORT_DICTIONARY_VALUE
    } else {
        MIN_ROWS_PER_DICTIONARY_VALUE
    };
    dict_len.saturating_mul(min_rows_per_value) <= num_rows
}

/// Copies out the values of `arr` if its rows use little of its buffers, as the decoder does for
/// dictionary-encoded pages, so that a few rows don't keep a whole dictionary alive.
fn compact_dictionary_values(arr: &Utf8ViewArray) -> Utf8ViewArray {
    // Below this the copy is not worth it, as `gc` allocates at least one block.
    const GC_MIN_BUFFER_LEN: usize = 32 * 1024;
    if arr.total_buffer_len() < GC_MIN_BUFFER_LEN
        || arr.total_bytes_len() >= arr.total_buffer_len() / 4
    {
        return arr.clone();
    }
    // Null rows' views hold a value (that of code 0); clear them so they are not copied.
    let views = match arr.validity() {
        Some(validity) => arr
            .views()
            .iter()
            .zip(validity.iter())
            .map(|(v, is_valid)| if is_valid { *v } else { View::default() })
            .collect::<Vec<_>>()
            .into(),
        None => arr.views().clone(),
    };
    // SAFETY: the views are the array's own or empty.
    unsafe {
        Utf8ViewArray::new_unchecked_unknown_md(
            arr.dtype().clone(),
            views,
            arr.data_buffers().clone(),
            arr.validity().cloned(),
            Some(arr.total_buffer_len()),
        )
    }
    .gc()
}

/// Decodes a flat String column chunk as a [`DictionaryColumn`] if all its data pages are
/// dictionary-encoded and the dictionary is small; returns `None` without decoding otherwise.
///
/// A predicate's result is only known after decoding: if the rows it keeps are too few for the
/// codes to pay off, they are returned materialized instead.
fn try_decode_dictionary_column(
    arrow_field: &ArrowField,
    columns_to_deserialize: &[(&ColumnChunkMetadata, Buffer<u8>)],
    filter: Option<polars_parquet::read::Filter>,
) -> PolarsResult<Option<(Column, Bitmap)>> {
    let [(col_md, chunk)] = columns_to_deserialize else {
        return Ok(None);
    };
    if !dictionary_codes_enabled()
        || !matches!(
            arrow_field.dtype,
            ArrowDataType::Utf8View | ArrowDataType::LargeUtf8 | ArrowDataType::Utf8
        )
    {
        return Ok(None);
    }

    let is_predicate = matches!(filter, Some(Filter::Predicate(_)));
    let Some((arrays, pred_true_mask)) = polars_io::prelude::_internal::to_dictionary_codes(
        col_md,
        chunk.clone(),
        &arrow_field.name,
        filter,
        dictionary_pays_off,
    )?
    else {
        return Ok(None);
    };

    // Every chunk holds the same dictionary, as all pages are dictionary-encoded.
    let values = arrays[0]
        .values()
        .as_any()
        .downcast_ref::<Utf8ViewArray>()
        .unwrap()
        .clone();
    // PLAIN-encoded, as `dictionary_pays_off` takes it.
    let dict_len = values.len();
    let dict_bytes = values.total_bytes_len() + 4 * dict_len;
    let dict = SharedDictionary::new(values);
    let codes = arrays
        .into_iter()
        .map(|a| a.keys().clone())
        .collect::<Vec<_>>();
    let codes = UInt32Chunked::from_chunk_iter(PlSmallStr::EMPTY, codes);
    // SAFETY: the decoder checks every index against the dictionary's length.
    let column = unsafe { DictionaryColumn::new_unchecked(arrow_field.name.clone(), dict, codes) };
    if is_predicate && !dictionary_pays_off(column.len(), dict_len, dict_bytes) {
        let s = column.take_materialized_series();
        let ca = s.str().unwrap();
        let ca = StringChunked::from_chunk_iter(
            ca.name().clone(),
            ca.downcast_iter().map(compact_dictionary_values),
        );
        return Ok(Some((ca.into_column(), pred_true_mask)));
    }
    Ok(Some((column.into_column(), pred_true_mask)))
}

/// Filters columns, in parallel depending number of rows / columns.
async fn filter_cols(
    cols: Vec<Column>,
    mask: &BooleanChunked,
    target_values_per_thread: usize,
    task_metrics: Option<&TaskMetricAggregator>,
) -> PolarsResult<Vec<Column>> {
    if cols.is_empty() {
        return Ok(cols);
    }

    let cols_per_thread = calc_cols_per_thread(cols[0].len(), target_values_per_thread);
    let mut out_vec = Vec::with_capacity(cols.len());
    let cols = Arc::new(cols);
    let mask = mask.clone();

    let task_handles = {
        let cols = &cols;
        let mask = &mask;

        parallelize_first_to_local(
            TaskPriority::Low,
            task_metrics,
            (0..cols.len()).step_by(cols_per_thread).map(move |offset| {
                let cols = cols.clone();
                let mask = mask.clone();
                async move {
                    (offset..offset.saturating_add(cols_per_thread).min(cols.len()))
                        .map(|i| cols[i].filter(&mask))
                        .collect::<PolarsResult<UnitVec<_>>>()
                }
            }),
        )
    };

    for fut in task_handles {
        out_vec.extend(fut.await?)
    }

    Ok(out_vec)
}

fn calc_cols_per_thread(n_rows_per_col: usize, target_n_rows_per_thread: usize) -> usize {
    if n_rows_per_col == 0 {
        return usize::MAX;
    }

    let n = target_n_rows_per_thread / n_rows_per_col;
    let floor_distance = target_n_rows_per_thread % n_rows_per_col;
    let ceil_distance = n_rows_per_col - floor_distance;

    if floor_distance <= ceil_distance {
        n.max(1)
    } else {
        n + 1
    }
}

// Pre-filtered

/// What a pass over a row group decodes.
#[derive(Clone, Copy)]
enum Item {
    /// Index into `RowGroupDecoder::predicate_columns`.
    PredicateColumn(usize),
    Source(Source),
}

/// The rows a predicate column keeps.
enum Kept {
    /// Nothing was evaluated on the column, so it keeps every row of the pass.
    All,
    /// The column holds every row of the pass.
    Masked(Bitmap),
    /// The column holds the kept rows only.
    Filtered(Bitmap),
}

struct Decoded {
    source: Source,
    column: Column,
    /// For a predicate column: its index into `RowGroupDecoder::predicate_columns` and
    /// the rows it keeps.
    predicate: Option<(usize, Kept)>,
}

/// One pass over a row group.
struct Pass {
    predicate_columns: Arc<[PredicateColumn]>,
    projected_arrow_fields: Arc<[ArrowFieldProjection]>,
    row_index: Option<RowIndex>,
    row_group_data: Arc<RowGroupData>,
    /// The rows the passes before kept. `None` while every row is.
    mask: Option<Bitmap>,
    /// The rows of `mask`.
    num_rows: usize,
    use_decode_filters: bool,
}

impl Pass {
    fn decode(&self, item: Item) -> PolarsResult<Decoded> {
        let (source, predicate_column) = match item {
            Item::Source(source) => (source, None),
            Item::PredicateColumn(i) => {
                let c = &self.predicate_columns[i];
                (c.source, Some((i, c)))
            },
        };
        // The rows of `column` that its active dynamic conjuncts keep, `None` when
        // there is none.
        let dynamic_mask = |c: &PredicateColumn, column: &Column| -> PolarsResult<Option<Bitmap>> {
            if c.dynamic.is_empty() {
                return Ok(None);
            }
            let mut mask: Option<Bitmap> = None;
            let df = column.clone().into_frame();
            for d in c.dynamic.iter().filter(|d| d.is_active()) {
                let m = evaluate_mask(d.predicate.as_ref(), &df)?;
                // One value does not tell what the conjunct rejects elsewhere.
                if m.unset_bits() > 0 || !d.source.can_bypass() || !has_single_value(column) {
                    d.measure(m.len(), m.set_bits());
                }
                mask = Some(and_masks(mask, m));
            }
            Ok(mask)
        };
        let evaluate = |column: &Column| -> PolarsResult<Option<(usize, Kept)>> {
            let Some((i, c)) = predicate_column else {
                return Ok(None);
            };
            let mut mask = match &c.predicate {
                Some(p) => {
                    let df =
                        unsafe { DataFrame::new_unchecked(self.num_rows, vec![column.clone()]) };
                    Some(evaluate_mask(p.as_ref(), &df)?)
                },
                None => None,
            };
            if let Some(m) = dynamic_mask(c, column)? {
                mask = Some(and_masks(mask, m));
            }
            Ok(Some((i, mask.map_or(Kept::All, Kept::Masked))))
        };

        let field_idx = match source {
            Source::Field(field_idx) => field_idx,
            Source::RowIndex => {
                let height = self.row_group_data.row_group_metadata.num_rows();
                let mut column = row_index_column(
                    self.row_index.as_ref().unwrap(),
                    &self.row_group_data,
                    0..height,
                )?;
                if let Some(mask) = &self.mask {
                    column = column.filter(&BooleanChunked::from_bitmap(
                        PlSmallStr::EMPTY,
                        mask.clone(),
                    ))?;
                }
                let predicate = evaluate(&column)?;
                return Ok(Decoded {
                    source,
                    column,
                    predicate,
                });
            },
        };
        let projection = &self.projected_arrow_fields[field_idx];

        if let Some((i, c)) = predicate_column
            && self.mask.is_none()
            && self.use_decode_filters
            && let Some(filter) = &c.decode_filter
        {
            let (column, mask) = decode_column(
                projection,
                &self.row_group_data,
                Some(Filter::Predicate(filter.clone())),
                self.num_rows,
            )?;
            let column = match &c.constant {
                Some(v) => Column::new_scalar(column.name().clone(), v.clone(), mask.set_bits()),
                None => column,
            };
            let mut column =
                projection.apply_transform(column, self.row_group_data.row_group_idx)?;
            let mut mask = mask;
            if let Some(m) = dynamic_mask(c, &column)?
                && m.unset_bits() > 0
            {
                column =
                    column.filter(&BooleanChunked::from_bitmap(PlSmallStr::EMPTY, m.clone()))?;
                mask = compose_masks(&mask, &m);
            }
            return Ok(Decoded {
                source,
                column,
                predicate: Some((i, Kept::Filtered(mask))),
            });
        }

        let column = match &self.mask {
            Some(mask) => {
                decode_column_prefiltered(projection, &self.row_group_data, mask, self.num_rows)?
            },
            None => decode_column(projection, &self.row_group_data, None, self.num_rows)?.0,
        };
        let column = projection.apply_transform(column, self.row_group_data.row_group_idx)?;
        let predicate = evaluate(&column)?;
        Ok(Decoded {
            source,
            column,
            predicate,
        })
    }
}

impl RowGroupDecoder {
    async fn row_group_data_to_df_prefiltered(
        &self,
        row_group_data: RowGroupData,
    ) -> PolarsResult<DataFrame> {
        debug_assert!(row_group_data.slice.is_none()); // Invariant of the optimizer.
        assert!(self.predicate_field_indices.len() <= self.projected_arrow_fields.len());

        let mut row_group_data = Arc::new(row_group_data);
        let projection_height = row_group_data.row_group_metadata.num_rows();
        let mut shared_passes = self.passes.lock().unwrap().clone();
        // A conjunct that just started filtering rows is measured on every row
        // of this row group.
        let newly_active: Vec<usize> = (0..self.predicate_columns.len())
            .filter(|&c| {
                self.predicate_columns[c]
                    .dynamic
                    .iter()
                    .any(|d| d.newly_active())
            })
            .collect();
        if !newly_active.is_empty() {
            if polars_core::config::verbose() {
                eprintln!("[ParquetFileReader]: Dynamic predicate started filtering rows");
            }
            shared_passes = Arc::new(promote(&shared_passes, &newly_active));
            *self.passes.lock().unwrap() = shared_passes.clone();
        }

        let mut passes = shared_passes.clone();
        if self.predicate_columns.len() > 1 {
            let bytes = self
                .predicate_columns
                .iter()
                .map(|c| {
                    if !c.filters_rows() {
                        return Ok(None);
                    }
                    match c.source {
                        Source::RowIndex => Ok(Some(0)),
                        Source::Field(f) => {
                            compressed_bytes(&self.projected_arrow_fields[f], &row_group_data)
                                .map(Some)
                        },
                    }
                })
                .collect::<PolarsResult<Vec<_>>>()?;
            // The first pass stays until its newly active conjuncts are measured.
            let num_fixed = passes[0].iter().any(|&c| {
                self.predicate_columns[c]
                    .dynamic
                    .iter()
                    .any(|d| d.is_active() && !d.is_measured())
            }) as usize;
            if bytes.iter().flatten().any(|&b| b >= LARGE_COLUMN_BYTES) {
                let (fixed, rest) = passes.split_at(num_fixed);
                let has_rest = !self.rest_field_indices.is_empty();
                let rest = small_columns_first(rest, &bytes, has_rest);
                passes = Arc::new([fixed, &rest].concat());
            }
        }

        let use_decode_filters = !row_group_data
            .row_group_metadata
            .parquet_columns()
            .iter()
            .any(|c| {
                matches!(
                    c.descriptor().descriptor.primitive_type.logical_type,
                    Some(PrimitiveLogicalType::Float16)
                )
            });

        // The row index and predicate columns decoded so far, holding the kept rows only.
        let mut live_columns: Vec<(Source, Column)> = Vec::with_capacity(
            self.row_index.is_some() as usize + self.predicate_field_indices.len(),
        );
        // The rows kept so far. `None` while every row is.
        let mut mask: Option<Bitmap> = None;
        let mut kept = projection_height;
        let mut selectivity = vec![Selectivity::default(); self.predicate_columns.len()];
        let mut pass_selectivity = Vec::with_capacity(passes.len());

        for (i, pass) in passes.iter().enumerate() {
            let is_last = i + 1 == passes.len();
            let mut items = Vec::with_capacity(pass.len() + 1 + self.rest_field_indices.len());
            if i == 0
                && self.row_index.is_some()
                && self
                    .predicate_columns
                    .iter()
                    .all(|c| c.source != Source::RowIndex)
            {
                items.push(Item::Source(Source::RowIndex));
            }
            items.extend(pass.iter().map(|&c| Item::PredicateColumn(c)));
            if is_last {
                items.extend(
                    self.rest_field_indices
                        .iter()
                        .map(|&f| Item::Source(Source::Field(f))),
                );
            }
            let decoded = self
                .decode_items(
                    items,
                    &row_group_data,
                    mask.as_ref(),
                    kept,
                    use_decode_filters,
                )
                .await?;

            let mut pass_mask: Option<Bitmap> = None;
            let mut filtered = Vec::new();
            // A dropped column the rest predicate does not read is not needed after its own
            // evaluation.
            for d in decoded {
                let Some((c, kept_rows)) = d.predicate else {
                    if !self.is_dropped_early(d.source) {
                        live_columns.push((d.source, d.column));
                    }
                    continue;
                };
                let m = match &kept_rows {
                    Kept::All => None,
                    Kept::Masked(m) | Kept::Filtered(m) => Some(m),
                };
                selectivity[c] = Selectivity {
                    input_rows: kept,
                    kept_rows: m.map_or(kept, |m| m.set_bits()),
                };
                if let Some(m) = m {
                    pass_mask = Some(and_masks(pass_mask, m.clone()));
                }
                if self.is_dropped_early(d.source) {
                    continue;
                }
                match kept_rows {
                    Kept::All | Kept::Masked(_) => live_columns.push((d.source, d.column)),
                    Kept::Filtered(own) => filtered.push((d.source, d.column, own)),
                }
            }

            let kept_before = kept;
            match pass_mask.filter(|m| m.unset_bits() > 0) {
                None => live_columns.extend(filtered.into_iter().map(|(s, c, _)| (s, c))),
                Some(pass_mask) => {
                    let pass_mask_ck =
                        BooleanChunked::from_bitmap(PlSmallStr::EMPTY, pass_mask.clone());
                    live_columns = self.filter_kept(live_columns, &pass_mask_ck).await?;
                    // A column the decoder filtered by its own mask keeps the rows of the
                    // pass mask among those.
                    for (source, column, own) in filtered {
                        let column = if own.set_bits() == pass_mask.set_bits() {
                            column
                        } else {
                            let own = BooleanChunked::from_bitmap(PlSmallStr::EMPTY, own);
                            column.filter(&pass_mask_ck.filter(&own)?)?
                        };
                        live_columns.push((source, column));
                    }
                    kept = pass_mask.set_bits();
                    mask = Some(match mask {
                        None => pass_mask,
                        Some(mask) => compose_masks(&mask, &pass_mask),
                    });
                },
            }
            pass_selectivity.push(Selectivity {
                input_rows: kept_before,
                kept_rows: kept,
            });
        }

        if let Some(rest) = &self.rest_predicate {
            let columns = live_columns.iter().map(|(_, c)| c.clone()).collect();
            let df = unsafe { DataFrame::new_unchecked(kept, columns) };
            let rest_mask = evaluate_mask(rest.as_ref(), &df)?;
            drop(df);
            // Columns only needed for the predicate are not gathered.
            live_columns.retain(|(source, _)| !self.is_dropped(*source));
            if rest_mask.unset_bits() > 0 {
                let rest_mask_ck =
                    BooleanChunked::from_bitmap(PlSmallStr::EMPTY, rest_mask.clone());
                live_columns = self.filter_kept(live_columns, &rest_mask_ck).await?;
                kept = rest_mask.set_bits();
                mask = Some(match mask {
                    None => rest_mask,
                    Some(mask) => compose_masks(&mask, &rest_mask),
                });
            }
        }

        // A deferred row group's pages can be evicted while the passes run, so check again
        // before reading the other columns. The pass tasks have finished, so nothing else holds
        // `row_group_data`.
        if !self.non_predicate_field_indices.is_empty() {
            let data = Arc::get_mut(&mut row_group_data);
            debug_assert!(data.is_some());
            if let Some(data) = data {
                data.fetched_bytes.fetch_if_evicted().await?;
            }
        }

        let dead_columns = self
            .decode_items(
                self.non_predicate_field_indices
                    .iter()
                    .filter(|&&f| !self.is_dropped(Source::Field(f)))
                    .map(|&f| Item::Source(Source::Field(f)))
                    .collect(),
                &row_group_data,
                mask.as_ref(),
                kept,
                false,
            )
            .await?;

        drop(row_group_data);

        let next_passes = plan_passes(
            &passes,
            projection_height,
            &selectivity,
            &pass_selectivity,
            !self.rest_field_indices.is_empty(),
        );
        if next_passes != *shared_passes {
            if polars_core::config::verbose() {
                let names: Vec<Vec<&str>> = next_passes
                    .iter()
                    .map(|pass| {
                        pass.iter()
                            .map(|&c| match self.predicate_columns[c].source {
                                Source::RowIndex => self.row_index.as_ref().unwrap().name.as_str(),
                                Source::Field(f) => {
                                    self.projected_arrow_fields[f].output_name().as_str()
                                },
                            })
                            .collect()
                    })
                    .collect();
                eprintln!("[ParquetFileReader]: Predicate passes: {names:?}");
            }
            *self.passes.lock().unwrap() = Arc::new(next_passes);
        }

        // The row index, `predicate_field_indices`, then the other columns.
        live_columns.sort_unstable_by_key(|(source, _)| *source);
        let columns = live_columns
            .into_iter()
            .map(|(_, c)| c)
            .chain(dead_columns.into_iter().map(|d| d.column))
            .collect();
        let df = unsafe { DataFrame::new_unchecked(kept, columns) };
        Ok(df)
    }

    /// Decodes `items`, keeping only the rows set in the mask when one is given.
    async fn decode_items(
        &self,
        items: Vec<Item>,
        row_group_data: &Arc<RowGroupData>,
        mask: Option<&Bitmap>,
        num_rows: usize,
        use_decode_filters: bool,
    ) -> PolarsResult<Vec<Decoded>> {
        let n_items = items.len();
        let cols_per_thread = n_items.div_ceil(self.num_pipelines).max(1);
        let items: Arc<[Item]> = items.into();
        let pass = Arc::new(Pass {
            predicate_columns: self.predicate_columns.clone(),
            projected_arrow_fields: self.projected_arrow_fields.clone(),
            row_index: self.row_index.clone(),
            row_group_data: row_group_data.clone(),
            mask: mask.cloned(),
            num_rows,
            use_decode_filters,
        });

        let task_handles = {
            parallelize_first_to_local(
                TaskPriority::Low,
                self.task_metrics.as_deref(),
                (0..n_items).step_by(cols_per_thread).map(move |offset| {
                    let items = items.clone();
                    let pass = pass.clone();

                    async move {
                        (offset..offset.saturating_add(cols_per_thread).min(n_items))
                            .map(|i| pass.decode(items[i]))
                            .collect::<PolarsResult<UnitVec<_>>>()
                    }
                }),
            )
        };

        let mut out = Vec::with_capacity(n_items);
        for fut in task_handles {
            out.extend(fut.await?);
        }
        Ok(out)
    }

    /// Keeps the rows of `mask` in the columns decoded so far.
    async fn filter_kept(
        &self,
        live_columns: Vec<(Source, Column)>,
        mask: &BooleanChunked,
    ) -> PolarsResult<Vec<(Source, Column)>> {
        let (sources, columns): (Vec<Source>, Vec<Column>) = live_columns.into_iter().unzip();
        let columns = filter_cols(
            columns,
            mask,
            self.target_values_per_thread,
            self.task_metrics.as_deref(),
        )
        .await?;
        Ok(sources.into_iter().zip(columns).collect())
    }
}

/// Evaluates a row predicate and returns its set rows as a bitmap, treating null as
/// unset.
fn evaluate_mask(predicate: &dyn PhysicalIoExpr, df: &DataFrame) -> PolarsResult<Bitmap> {
    let mut mask = predicate.evaluate_io(df)?.bool().unwrap().clone();
    mask.rechunk_mut();
    let arr = mask.downcast_as_array();
    Ok(match arr.validity() {
        None => arr.values().clone(),
        Some(validity) => arr.values() & validity,
    })
}

/// `mask` narrowed by `m`, both over the same rows.
fn and_masks(mask: Option<Bitmap>, m: Bitmap) -> Bitmap {
    match mask {
        None => m,
        Some(mask) => &mask & &m,
    }
}

/// Narrows `outer` by `inner`, which holds one bit per set bit of `outer`.
fn compose_masks(outer: &Bitmap, inner: &Bitmap) -> Bitmap {
    assert_eq!(inner.len(), outer.set_bits());
    if inner.unset_bits() == 0 {
        return outer.clone();
    }
    let outer_mask = BitMask::from_bitmap(outer);
    let inner_mask = BitMask::from_bitmap(inner);
    let fast_pdep = polars_utils::cpuid::has_fast_bmi2();
    let mut out: Vec<u8> = Vec::with_capacity(outer.len().div_ceil(32) * 4);
    let mut inner_idx = 0;
    for idx in (0..outer.len()).step_by(32) {
        let word = outer_mask.get_u32(idx);
        let bits = inner_mask.get_u32(inner_idx);
        inner_idx += word.count_ones() as usize;
        let composed = if word == u32::MAX {
            bits
        } else {
            deposit_u32(bits, word, fast_pdep)
        };
        out.extend_from_slice(&composed.to_le_bytes());
    }
    Bitmap::from_u8_vec(out, outer.len())
}

/// Places the low bits of `bits` at the set bits of `mask`, lowest first.
#[inline(always)]
fn deposit_u32(mut bits: u32, mut mask: u32, fast_pdep: bool) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if fast_pdep {
        // SAFETY: `has_fast_bmi2` is only true when BMI2 is available.
        return unsafe { std::arch::x86_64::_pdep_u32(bits, mask) };
    }
    let _ = fast_pdep;
    let mut out = 0;
    while mask != 0 {
        let lowest = mask.isolate_lowest_one();
        if bits & 1 != 0 {
            out |= lowest;
        }
        bits >>= 1;
        mask &= mask - 1;
    }
    out
}

fn decode_column_prefiltered(
    projection: &ArrowFieldProjection,
    row_group_data: &RowGroupData,
    mask_bitmap: &Bitmap,
    expected_num_rows: usize,
) -> PolarsResult<Column> {
    let arrow_field = projection.decode_field(row_group_data.row_group_idx);
    let chunks =
        projected_column_chunks(projection, row_group_data).filter(|_| expected_num_rows > 0);
    let Some(iter) = chunks else {
        return Ok(Column::full_null(
            arrow_field.name.clone(),
            expected_num_rows,
            &DataType::from_arrow_field(arrow_field)?,
        ));
    };

    let columns_to_deserialize = iter
        .map(|col_md| {
            let byte_range = col_md.byte_range()?;

            Ok((
                col_md,
                row_group_data
                    .fetched_bytes
                    .get_range(byte_range.start as usize..byte_range.end as usize)?,
            ))
        })
        .collect::<PolarsResult<Vec<_>>>()?;

    let deserialize_filter = Some(Filter::Mask(mask_bitmap.clone()));

    if let Some((column, _)) = try_decode_dictionary_column(
        arrow_field,
        &columns_to_deserialize,
        deserialize_filter.clone(),
    )? {
        check_num_rows(&arrow_field.name, column.len(), expected_num_rows)?;
        return Ok(column);
    }

    let (array, _) = polars_io::prelude::_internal::to_deserializer(
        columns_to_deserialize,
        arrow_field.clone(),
        deserialize_filter,
    )?;

    let mut series = Series::try_from((arrow_field, array))?;

    try_set_sorted_flag(&mut series, &row_group_data.row_group_metadata);

    canonicalize_parquet_maps(&mut series)?;

    check_num_rows(&arrow_field.name, series.len(), expected_num_rows)?;

    Ok(series.into_column())
}

fn has_single_value(column: &Column) -> bool {
    if column.null_count() > 0 {
        return false;
    }
    if let Some(d) = column.as_dictionary_column() {
        // Codes may share a value.
        let values = d.dict().values();
        let mut codes = d.codes().iter().flatten();
        let Some(first) = codes.next() else {
            return true;
        };
        let value = values.value(first as usize);
        return codes.all(|code| code == first || values.value(code as usize) == value);
    }
    matches!((column.min_reduce(), column.max_reduce()), (Ok(min), Ok(max)) if min == max)
}

/// A column chunk with other than the expected number of rows is out of specification.
fn check_num_rows(name: &str, num_rows: usize, expected_num_rows: usize) -> PolarsResult<()> {
    polars_ensure!(
        num_rows == expected_num_rows,
        ComputeError: "parquet column '{}' has {} rows where {} were expected",
        name, num_rows, expected_num_rows
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn test_calc_cols_per_thread() {
        use super::calc_cols_per_thread;

        assert_eq!(
            [
                calc_cols_per_thread(0, 5),
                calc_cols_per_thread(1, 5),
                calc_cols_per_thread(2, 5),
                calc_cols_per_thread(3, 5),
                calc_cols_per_thread(4, 5),
                calc_cols_per_thread(5, 5),
            ],
            [usize::MAX, 5, 2, 2, 1, 1]
        );

        assert_eq!(
            [
                calc_cols_per_thread(11_184_810, 16_777_216),
                calc_cols_per_thread(11_184_811, 16_777_216),
            ],
            [2, 1]
        );

        assert_eq!(
            [
                calc_cols_per_thread(0, 0),
                calc_cols_per_thread(0, 99),
                calc_cols_per_thread(99, 0),
                calc_cols_per_thread(99, 99),
            ],
            [usize::MAX, usize::MAX, 1, 1],
        )
    }

    use super::{Bitmap, compose_masks, deposit_u32};

    fn compose_masks_reference(outer: &Bitmap, inner: &Bitmap) -> Vec<bool> {
        let mut inner = inner.iter();
        outer.iter().map(|o| o && inner.next().unwrap()).collect()
    }

    #[test]
    fn test_compose_masks() {
        let mut state = 0x9E3779B97F4A7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for len in [1, 31, 32, 33, 64, 100, 1000] {
            for density in [0, 1, 2, 4, 8] {
                // Set bits around both slices must not leak into the result.
                let outer: Bitmap = (0..len + 3)
                    .map(|_| next() % 8 < density)
                    .chain(std::iter::repeat_n(true, 7))
                    .collect();
                let outer = outer.sliced(3, len);
                let inner: Bitmap = (0..outer.set_bits() + 5)
                    .map(|_| next() % 2 == 0)
                    .chain(std::iter::repeat_n(true, 7))
                    .collect();
                let inner = inner.sliced(5, outer.set_bits());
                let out = compose_masks(&outer, &inner);
                assert_eq!(out.len(), len);
                assert_eq!(
                    out.iter().collect::<Vec<_>>(),
                    compose_masks_reference(&outer, &inner)
                );
            }
        }
        for fast_pdep in [false, polars_utils::cpuid::has_fast_bmi2()] {
            assert_eq!(deposit_u32(0b1011, 0b1111_0000, fast_pdep), 0b1011_0000);
            assert_eq!(deposit_u32(0b110, 0b1010_0001, fast_pdep), 0b1010_0000);
        }
    }
}
