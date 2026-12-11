use std::sync::Arc;

use polars_arrow::array::builder::ShareStrategy;
use polars_utils::IdxSize;

use crate::frame::DataFrame;
use crate::frame::column::ScalarColumn;
use crate::prelude::*;
use crate::schema::Schema;
use crate::series::builder::SeriesBuilder;

pub struct DataFrameBuilder {
    schema: Arc<Schema>,
    builders: Vec<ColumnBuilder>,
    height: usize,
}

struct ColumnBuilder {
    series: SeriesBuilder,
    rows: Rows,
    /// The capacity `series` gets once it holds the rows.
    reserve: usize,
}

/// Where the rows of a column are.
enum Rows {
    Empty,
    /// The rows are one repeated scalar, which is not in the `SeriesBuilder`.
    Scalar(ScalarColumn),
    Series,
}

impl ColumnBuilder {
    fn new(dtype: &DataType) -> Self {
        Self {
            series: SeriesBuilder::new(dtype.clone()),
            rows: Rows::Empty,
            reserve: 0,
        }
    }

    fn reserve(&mut self, additional: usize) {
        match &self.rows {
            Rows::Empty => self.reserve = self.reserve.max(additional),
            Rows::Scalar(scalar) => self.reserve = self.reserve.max(scalar.len() + additional),
            Rows::Series => self.series.reserve(additional),
        }
    }

    /// The builder of the materialized rows, which a repeated scalar is moved to.
    #[inline]
    fn series(&mut self, share: ShareStrategy) -> &mut SeriesBuilder {
        if !matches!(self.rows, Rows::Series) {
            self.materialize(share);
        }
        &mut self.series
    }

    fn materialize(&mut self, share: ShareStrategy) {
        match std::mem::replace(&mut self.rows, Rows::Series) {
            Rows::Empty => self.series.reserve(self.reserve),
            Rows::Scalar(scalar) => {
                self.series.reserve(self.reserve.max(scalar.len()));
                self.series.subslice_extend_each_repeated(
                    &scalar.as_single_value_series(),
                    0,
                    1,
                    scalar.len(),
                    share,
                );
            },
            Rows::Series => {},
        }
    }

    /// Appends `length` rows of the scalar of `column` without materializing them and returns
    /// true, if every row so far equals it.
    fn try_extend_scalar(&mut self, column: &ScalarColumn, length: usize) -> bool {
        if length == 0 {
            return true;
        }
        // An expression that draws random values is evaluated once for a scalar column, and a
        // column of one row is a scalar whatever it holds, so it must not grow into a longer one.
        if column.len() <= 1 {
            return false;
        }
        let scalar = column.scalar();
        match &mut self.rows {
            Rows::Empty if scalar.dtype() == self.series.dtype() => {
                let rows = ScalarColumn::new(PlSmallStr::EMPTY, scalar.clone(), length);
                self.rows = Rows::Scalar(rows);
                true
            },
            Rows::Scalar(rows) => rows.try_append_scalar(scalar, length),
            _ => false,
        }
    }

    /// Appends `length` rows of the scalar of `column`.
    fn extend_scalar(&mut self, column: &ScalarColumn, length: usize, share: ShareStrategy) {
        if !self.try_extend_scalar(column, length) {
            let scalar_as_series = column.scalar().clone().into_series(PlSmallStr::EMPTY);
            self.series(share).subslice_extend_each_repeated(
                &scalar_as_series,
                0,
                1,
                length,
                share,
            );
        }
    }

    fn freeze(self, name: PlSmallStr) -> Column {
        match self.rows {
            Rows::Scalar(scalar) => Column::from(scalar).with_name(name),
            _ => self.series.freeze(name).into(),
        }
    }

    fn freeze_reset(&mut self, name: PlSmallStr) -> Column {
        self.reserve = 0;
        match std::mem::replace(&mut self.rows, Rows::Empty) {
            Rows::Scalar(scalar) => Column::from(scalar).with_name(name),
            _ => self.series.freeze_reset(name).into(),
        }
    }
}

impl DataFrameBuilder {
    pub fn new(schema: Arc<Schema>) -> Self {
        let builders = schema.iter_values().map(ColumnBuilder::new).collect();
        Self {
            schema,
            builders,
            height: 0,
        }
    }

    pub fn reserve(&mut self, additional: usize) {
        for builder in &mut self.builders {
            builder.reserve(additional);
        }
    }

    pub fn freeze(self) -> DataFrame {
        let columns = self
            .schema
            .iter_names()
            .zip(self.builders)
            .map(|(n, b)| {
                let c = b.freeze(n.clone());
                assert_eq!(c.len(), self.height);
                c
            })
            .collect();

        // SAFETY: we checked the lengths and the names are unique because they
        // come from Schema.
        unsafe { DataFrame::new_unchecked(self.height, columns) }
    }

    pub fn freeze_reset(&mut self) -> DataFrame {
        let columns = self
            .schema
            .iter_names()
            .zip(&mut self.builders)
            .map(|(n, b)| {
                let c = b.freeze_reset(n.clone());
                assert!(c.len() == self.height);
                c
            })
            .collect();

        // SAFETY: we checked the lengths and the names are unique because they
        // come from Schema.
        let out = unsafe { DataFrame::new_unchecked(self.height, columns) };
        self.height = 0;
        out
    }

    pub fn len(&self) -> usize {
        self.height
    }

    pub fn is_empty(&self) -> bool {
        self.height == 0
    }

    /// Extends this builder with the contents of the given dataframe. May panic
    /// if other does not match the schema of this builder.
    pub fn extend(&mut self, other: &DataFrame, share: ShareStrategy) {
        self.subslice_extend(other, 0, other.height(), share);
    }

    /// Extends this builder with the contents of the given dataframe subslice.
    /// May panic if other does not match the schema of this builder.
    pub fn subslice_extend(
        &mut self,
        other: &DataFrame,
        start: usize,
        length: usize,
        share: ShareStrategy,
    ) {
        let columns = other.columns();
        assert!(self.builders.len() == columns.len());
        for (builder, column) in self.builders.iter_mut().zip(columns) {
            match column {
                // Only the rows taken are materialized, not the whole dictionary column.
                Column::Dictionary(d) if d.lazy_as_materialized_series().is_none() => {
                    let s = d.slice((start, length)).take_materialized_series();
                    builder.series(share).subslice_extend(&s, 0, s.len(), share);
                },
                Column::Series(_) | Column::Dictionary(_) => {
                    let s = column.as_materialized_series();
                    builder
                        .series(share)
                        .subslice_extend(s, start, length, share);
                },
                Column::Scalar(sc) => {
                    let len = sc.len().saturating_sub(start).min(length);
                    builder.extend_scalar(sc, len, share);
                },
            }
        }

        self.height += length.min(other.height().saturating_sub(start));
    }

    /// Extends this builder with the contents of the given dataframe subslice, repeating it `repeats` times.
    /// May panic if other does not match the schema of this builder.
    pub fn subslice_extend_repeated(
        &mut self,
        other: &DataFrame,
        start: usize,
        length: usize,
        repeats: usize,
        share: ShareStrategy,
    ) {
        let columns = other.columns();
        assert!(self.builders.len() == columns.len());
        for (builder, column) in self.builders.iter_mut().zip(columns) {
            match column {
                Column::Dictionary(d) if d.lazy_as_materialized_series().is_none() => {
                    let s = d.slice((start, length)).take_materialized_series();
                    builder
                        .series(share)
                        .subslice_extend_repeated(&s, 0, s.len(), repeats, share);
                },
                Column::Series(_) | Column::Dictionary(_) => {
                    let s = column.as_materialized_series();
                    builder
                        .series(share)
                        .subslice_extend_repeated(s, start, length, repeats, share);
                },
                Column::Scalar(sc) => {
                    let len = sc.len().saturating_sub(start).min(length);
                    builder.extend_scalar(sc, len * repeats, share);
                },
            }
        }

        self.height += length.min(other.height().saturating_sub(start)) * repeats;
    }

    /// Extends this builder with the contents of the given dataframe subslice.
    /// Each element is repeated repeats times. May panic if other does not
    /// match the schema of this builder.
    pub fn subslice_extend_each_repeated(
        &mut self,
        other: &DataFrame,
        start: usize,
        length: usize,
        repeats: usize,
        share: ShareStrategy,
    ) {
        let columns = other.columns();
        assert!(self.builders.len() == columns.len());
        for (builder, column) in self.builders.iter_mut().zip(columns) {
            match column {
                Column::Dictionary(d) if d.lazy_as_materialized_series().is_none() => {
                    let s = d.slice((start, length)).take_materialized_series();
                    builder.series(share).subslice_extend_each_repeated(
                        &s,
                        0,
                        s.len(),
                        repeats,
                        share,
                    );
                },
                Column::Series(_) | Column::Dictionary(_) => {
                    let s = column.as_materialized_series();
                    builder
                        .series(share)
                        .subslice_extend_each_repeated(s, start, length, repeats, share);
                },
                Column::Scalar(sc) => {
                    let len = sc.len().saturating_sub(start).min(length);
                    builder.extend_scalar(sc, len * repeats, share);
                },
            }
        }

        self.height += length.min(other.height().saturating_sub(start)) * repeats;
    }

    /// Extends this builder with the contents of the given dataframe at the given
    /// indices. That is, `other[idxs[i]]` is appended to this builder in order,
    /// for each i=0..idxs.len(). May panic if other does not match the schema
    /// of this builder, or if the other dataframe is not rechunked.
    ///
    /// # Safety
    /// The indices must be in-bounds.
    pub unsafe fn gather_extend(
        &mut self,
        other: &DataFrame,
        idxs: &[IdxSize],
        share: ShareStrategy,
    ) {
        let columns = other.columns();
        assert!(self.builders.len() == columns.len());
        for (builder, column) in self.builders.iter_mut().zip(columns) {
            match column {
                Column::Dictionary(d) if d.lazy_as_materialized_series().is_none() => {
                    // SAFETY: the indices are in bounds.
                    let s = unsafe { d.take_slice_unchecked(idxs) }.take_materialized_series();
                    builder.series(share).subslice_extend(&s, 0, s.len(), share);
                },
                Column::Series(_) | Column::Dictionary(_) => {
                    let s = column.as_materialized_series();
                    builder.series(share).gather_extend(s, idxs, share);
                },
                Column::Scalar(sc) => {
                    builder.extend_scalar(sc, idxs.len(), share);
                },
            }
        }

        self.height += idxs.len();
    }

    /// Extends this builder with the contents of the given dataframe at the given
    /// indices. That is, `other[idxs[i]]` is appended to this builder in order,
    /// for each i=0..idxs.len(). Out-of-bounds indices extend with nulls.
    /// May panic if other does not match the schema of this builder, or if the
    /// other dataframe is not rechunked.
    pub fn opt_gather_extend(&mut self, other: &DataFrame, idxs: &[IdxSize], share: ShareStrategy) {
        let columns = other.columns();
        assert!(self.builders.len() == columns.len());
        for (builder, column) in self.builders.iter_mut().zip(columns) {
            match column {
                Column::Dictionary(d) if d.lazy_as_materialized_series().is_none() => {
                    // Out-of-bounds indices become null indices, which gather nulls.
                    let idxs = idxs
                        .iter()
                        .map(|i| ((*i as usize) < d.len()).then_some(*i))
                        .collect::<IdxCa>();
                    // SAFETY: the valid indices are in bounds.
                    let s = unsafe { d.take_unchecked(&idxs) }.take_materialized_series();
                    builder.series(share).subslice_extend(&s, 0, s.len(), share);
                },
                Column::Series(_) | Column::Dictionary(_) => {
                    let s = column.as_materialized_series();
                    builder.series(share).opt_gather_extend(s, idxs, share);
                },
                Column::Scalar(sc) => {
                    // An out-of-bounds index gathers a null, which differs from the scalar.
                    let is_one_scalar = !matches!(builder.rows, Rows::Series)
                        && (sc.scalar().is_null()
                            || idxs.iter().all(|idx| (*idx as usize) < sc.len()));
                    if !(is_one_scalar && builder.try_extend_scalar(sc, idxs.len())) {
                        let s = sc.as_materialized_series();
                        builder.series(share).opt_gather_extend(s, idxs, share);
                    }
                },
            }
        }

        self.height += idxs.len();
    }
}
