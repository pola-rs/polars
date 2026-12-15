use std::ops::Range;

use polars_arrow::record_batch::RecordBatch;
use rayon::prelude::*;

use crate::frame::column::ScalarColumn;
use crate::prelude::*;
use crate::runtime::RAYON;
use crate::series::arrow_dtypes_compatible;
use crate::series::arrow_export::{
    MAX_MAP_ENTRIES, arrow_export_cut, contains_arrow_map, max_map_span,
};
use crate::utils::{_split_offsets, accumulate_dataframes_vertical_unchecked, split_df_as_ref};

impl TryFrom<RecordBatch> for DataFrame {
    type Error = PolarsError;

    fn try_from(rb: RecordBatch) -> PolarsResult<DataFrame> {
        let height = rb.height();
        let (schema, arrays) = rb.into_schema_and_arrays();

        let columns: Vec<Column> = arrays
            .into_iter()
            .zip(schema.iter())
            .map(|(arr, (name, field))| {
                // `RecordBatch` doesn't check that the arrays match the schema.
                polars_ensure!(
                    arrow_dtypes_compatible(arr.dtype(), field.dtype()),
                    SchemaMismatch: "the array of column '{name}' does not match its Arrow field dtype"
                );
                // SAFETY: checked above.
                unsafe {
                    Series::_try_from_arrow_unchecked_with_md(
                        name.clone(),
                        vec![arr],
                        field.dtype(),
                        field.metadata.as_deref(),
                    )
                }
                .map(Series::into_column)
            })
            .collect::<PolarsResult<_>>()?;

        // SAFETY: RecordBatch has the same invariants for names and heights as DataFrame.
        Ok(unsafe { DataFrame::new_unchecked(height, columns) })
    }
}

impl DataFrame {
    pub fn split_chunks(&mut self) -> impl Iterator<Item = DataFrame> + '_ {
        self.align_chunks_par();

        // Follows the first column that has chunks (a series, or a dictionary column's codes);
        // scalar columns have none and are sliced.
        let chunk_lengths: Vec<usize> = self.first_col_chunk_lengths().collect();
        let mut offset = 0;
        (0..chunk_lengths.len()).map(move |i| {
            let rows = offset..offset + chunk_lengths[i];
            offset += chunk_lengths[i];
            self.chunk_frame(i, rows)
        })
    }

    /// Chunk `chunk_idx` of this aligned frame, which holds `rows`, as a frame of single chunks.
    pub(crate) fn chunk_frame(&self, chunk_idx: usize, rows: Range<usize>) -> DataFrame {
        let columns = self
            .columns()
            .iter()
            .map(|col| match col {
                // `Column::from` would turn a one-row chunk into a Scalar, which reads the row.
                Column::Series(s) => Column::Series(s.select_chunk(chunk_idx).into()),
                // These are sliced by offset.
                Column::Scalar(_) | Column::Dictionary(_) => col.slice(rows.clone()),
            })
            .collect();

        // SAFETY: each column holds the chunk's rows.
        unsafe { DataFrame::new_unchecked(rows.len(), columns) }
    }

    pub fn split_chunks_by_n(self, n: usize, parallel: bool) -> Vec<DataFrame> {
        let split = _split_offsets(self.height(), n);

        let split_fn = |(offset, len)| self.slice((offset, len));

        if parallel {
            // Parallel so that null_counts run in parallel
            RAYON.install(|| split.into_par_iter().map(split_fn).collect())
        } else {
            split.into_iter().map(split_fn).collect()
        }
    }

    /// Convert the columns of this [DataFrame] to arrow arrays, one per column.
    ///
    /// Use [`DataFrame::try_iter_chunks`] for Map columns that may need several arrays.
    pub fn rechunk_to_arrow(&self, compat_level: CompatLevel) -> Vec<ArrayRef> {
        self.columns()
            .iter()
            .map(|c| c.clone().rechunk_to_arrow(compat_level))
            .collect()
    }

    /// Convert the columns of this [DataFrame] to arrow arrays, one per column.
    ///
    /// Use [`DataFrame::try_iter_chunks`] for Map columns that may need several arrays.
    pub fn rechunk_into_arrow(self, compat_level: CompatLevel) -> Vec<ArrayRef> {
        self.into_columns()
            .into_iter()
            .map(|c| c.rechunk_to_arrow(compat_level))
            .collect()
    }
}

/// The one row a Scalar column repeats, as an array; `None` for an empty column, which has none.
pub(crate) fn scalar_column_row(sc: &ScalarColumn) -> Option<ArrayRef> {
    let row = sc.as_single_value_series().rechunk();
    row.chunks().first().filter(|row| row.len() == 1).cloned()
}

impl DataFrame {
    /// The pieces of this frame that each export to `arrow_dtypes`, one per column, with at most
    /// `max_map_entries` entries in any arrow MAP; just the frame unless that would be exceeded.
    pub fn split_for_arrow_export<'a, I>(
        self,
        arrow_dtypes: I,
        max_map_entries: u64,
    ) -> ArrowExportPieces
    where
        I: IntoIterator<Item = &'a ArrowDataType>,
        I::IntoIter: Clone,
    {
        let arrow_dtypes = arrow_dtypes.into_iter();
        let height = self.height();
        // Before any row is read, as an empty Scalar column has none.
        if height == 0 || !arrow_dtypes.clone().any(contains_arrow_map) {
            return ArrowExportPieces::whole(self);
        }
        assert_eq!(
            arrow_dtypes.clone().count(),
            self.width(),
            "one arrow dtype per column"
        );
        let limit = max_map_entries.min(MAX_MAP_ENTRIES);
        let map_columns: Vec<PlannedMapColumn> = self
            .columns()
            .iter()
            .zip(arrow_dtypes)
            .enumerate()
            .filter(|(_, (_, dtype))| contains_arrow_map(dtype))
            .map(|(idx, (c, dtype))| PlannedMapColumn {
                idx,
                dtype: dtype.clone(),
                row: c.as_scalar_column().and_then(scalar_column_row),
                chunk: 0,
                chunk_start: 0,
            })
            .collect();

        // The spans of all chunks added up bound every MAP of the frame.
        let fits = map_columns.iter().all(|m| {
            let c = &self.columns()[m.idx];
            match (c.as_scalar_column(), &m.row) {
                (Some(_), Some(row)) => {
                    max_map_span(row.as_ref(), 0..1, &m.dtype).saturating_mul(height as u64)
                        <= limit
                },
                (Some(_), None) => true,
                (None, _) => {
                    c.as_materialized_series()
                        .chunks()
                        .iter()
                        .map(|arr| max_map_span(arr.as_ref(), 0..arr.len(), &m.dtype))
                        .fold(0u64, u64::saturating_add)
                        <= limit
                },
            }
        });
        if fits {
            return ArrowExportPieces::whole(self);
        }

        // Nothing is rechunked, so a frame over the limit is first cut at the chunk boundaries of
        // its MAP columns, which can give more pieces than needed. Within a candidate, each
        // chunked MAP column is then a slice of one of its chunks.
        let mut cuts = vec![height];
        for m in &map_columns {
            if m.row.is_none() {
                let lengths = self.columns()[m.idx]
                    .as_materialized_series()
                    .chunk_lengths();
                cuts.extend(lengths.scan(0, |end, len| {
                    *end += len;
                    Some(*end)
                }));
            }
        }
        cuts.retain(|&end| end > 0);
        cuts.sort_unstable();
        cuts.dedup();

        ArrowExportPieces {
            df: self,
            start: Some(0),
            plan: Some(SplitPlan {
                limit,
                map_columns,
                cuts,
                cut: 0,
            }),
        }
    }
}

/// The pieces [`DataFrame::split_for_arrow_export`] cuts a frame into, sliced as they are taken.
pub struct ArrowExportPieces {
    df: DataFrame,
    /// The first row of the next piece; `None` once every piece was taken.
    start: Option<usize>,
    /// `None` if the frame is one piece.
    plan: Option<SplitPlan>,
}

struct SplitPlan {
    limit: u64,
    map_columns: Vec<PlannedMapColumn>,
    /// The ends of the candidate ranges, ascending: the chunk boundaries of the MAP columns.
    cuts: Vec<usize>,
    /// The candidate holding the next piece.
    cut: usize,
}

struct PlannedMapColumn {
    idx: usize,
    dtype: ArrowDataType,
    /// The one row a Scalar column repeats; `None` for a column with chunks of its own.
    row: Option<ArrayRef>,
    /// The chunk holding the next piece, and its first row.
    chunk: usize,
    chunk_start: usize,
}

impl From<DataFrame> for ArrowExportPieces {
    /// The frame as its only piece.
    fn from(df: DataFrame) -> Self {
        Self::whole(df)
    }
}

impl ArrowExportPieces {
    fn whole(df: DataFrame) -> Self {
        Self {
            df,
            start: Some(0),
            plan: None,
        }
    }

    /// Whether a piece is left, without slicing it.
    pub fn has_next(&self) -> bool {
        self.start.is_some()
    }
}

impl SplitPlan {
    /// Whether `rows`, which lie in the current chunk of every MAP column, stay within the limit.
    fn fits(&self, df: &DataFrame, rows: Range<usize>) -> bool {
        self.map_columns.iter().all(|m| {
            let span = match &m.row {
                Some(row) => {
                    max_map_span(row.as_ref(), 0..1, &m.dtype).saturating_mul(rows.len() as u64)
                },
                None => {
                    let chunks = df.columns()[m.idx].as_materialized_series().chunks();
                    let local = rows.start - m.chunk_start..rows.end - m.chunk_start;
                    max_map_span(chunks[m.chunk].as_ref(), local, &m.dtype)
                },
            };
            span <= self.limit
        })
    }
}

impl Iterator for ArrowExportPieces {
    type Item = DataFrame;

    fn next(&mut self) -> Option<DataFrame> {
        let start = self.start?;
        let Some(plan) = &mut self.plan else {
            self.start = None;
            return Some(std::mem::take(&mut self.df));
        };

        let height = self.df.height();
        while plan.cuts[plan.cut] <= start {
            plan.cut += 1;
        }
        for m in &mut plan.map_columns {
            if m.row.is_none() {
                let chunks = self.df.columns()[m.idx].as_materialized_series().chunks();
                while m.chunk_start + chunks[m.chunk].len() <= start {
                    m.chunk_start += chunks[m.chunk].len();
                    m.chunk += 1;
                }
            }
        }
        let end = arrow_export_cut(start..plan.cuts[plan.cut], |r| plan.fits(&self.df, r));
        self.start = (end < height).then_some(end);

        let rows = start..end;
        let mut columns: Vec<Column> = self
            .df
            .columns()
            .iter()
            .map(|c| match c {
                // `Column::slice` makes a one-row Series a Scalar by reading its row, which can
                // panic where the export of that row would return an error.
                Column::Series(s) => Column::Series(s.slice(rows.clone()).into()),
                _ => c.slice(rows.clone()),
            })
            .collect();
        if rows.len() == 1 {
            for m in &plan.map_columns {
                let s = columns[m.idx].as_materialized_series();
                if let Some(s) = s.normalize_overflowing_row(&m.dtype) {
                    // Not `into_column`, which would read the row into a Scalar.
                    columns[m.idx] = Column::Series(s.into());
                }
            }
        }
        // SAFETY: every column is sliced to the rows of `rows`, and keeps its name and dtype.
        Some(unsafe { DataFrame::new_unchecked(rows.len(), columns).with_schema_from(&self.df) })
    }
}

/// Split DataFrame into chunks in preparation for writing. The chunks have a
/// maximum number of rows per chunk to ensure reasonable memory efficiency when
/// reading the resulting file, and a minimum size per chunk to ensure
/// reasonable performance when writing.
///
/// [`DataFrame::iter_chunks`] can still cut a chunk into several record batches, where its
/// arrow MAP arrays would overflow their `i32` offsets.
pub fn chunk_df_for_writing(
    df: &mut DataFrame,
    row_group_size: usize,
) -> PolarsResult<std::borrow::Cow<'_, DataFrame>> {
    // ensures all chunks are aligned.
    df.align_chunks_par();

    // Accumulate many small chunks to the row group size.
    // See: #16403
    if !df.columns().is_empty()
        && df
            .first_col_chunk_lengths()
            .take(5)
            .all(|len| len < row_group_size)
    {
        fn finish(scratch: &mut Vec<DataFrame>, new_chunks: &mut Vec<DataFrame>) {
            let mut new = accumulate_dataframes_vertical_unchecked(scratch.drain(..));
            new.rechunk_mut_par();
            new_chunks.push(new);
        }

        let mut new_chunks = Vec::with_capacity(df.first_col_n_chunks()); // upper limit;
        let mut scratch = vec![];
        let mut remaining = row_group_size;

        for df in df.split_chunks() {
            remaining = remaining.saturating_sub(df.height());
            scratch.push(df);

            if remaining == 0 {
                remaining = row_group_size;
                finish(&mut scratch, &mut new_chunks);
            }
        }
        if !scratch.is_empty() {
            finish(&mut scratch, &mut new_chunks);
        }
        return Ok(std::borrow::Cow::Owned(
            accumulate_dataframes_vertical_unchecked(new_chunks),
        ));
    }

    let n_splits = df.height() / row_group_size;
    let result = if n_splits > 0 {
        let mut splits = split_df_as_ref(df, n_splits, false);

        for df in splits.iter_mut() {
            // If the chunks are small enough, writing many small chunks
            // leads to slow writing performance, so in that case we
            // merge them.
            let n_chunks = df.first_col_n_chunks();
            if n_chunks > 1 && (df.estimated_size(true) / n_chunks < 128 * 1024) {
                df.rechunk_mut_par();
            }
        }

        std::borrow::Cow::Owned(accumulate_dataframes_vertical_unchecked(splits))
    } else {
        std::borrow::Cow::Borrowed(df)
    };
    Ok(result)
}
