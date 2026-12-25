use std::sync::Arc;

use polars_arrow::array::builder::ShareStrategy;
use polars_error::constants::LENGTH_LIMIT_MSG;
use polars_utils::IdxSize;

use crate::chunked_array::ops::chunkops::CHECK_LENGTH;
use crate::frame::DataFrame;
use crate::frame::column::ScalarColumn;
use crate::prelude::*;
use crate::schema::Schema;
use crate::series::builder::SeriesBuilder;

pub struct DataFrameBuilder {
    schema: Arc<Schema>,
    builders: Vec<ColumnBuilder>,
    height: usize,
    gather_idxs: Vec<IdxSize>,
}

struct ColumnBuilder {
    series: SeriesBuilder,
    rows: Rows,
    /// The capacity `series` gets once it holds the rows.
    reserve: usize,
    /// The last scalar that needed a series, and one row of it that shares no buffers with it.
    unit: Option<(Scalar, Series)>,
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
            unit: None,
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
                let unit = self.unit_series(scalar.scalar());
                self.series.reserve(self.reserve.max(scalar.len()));
                self.series
                    .subslice_extend_each_repeated(&unit, 0, 1, scalar.len(), share);
            },
            Rows::Series => {},
        }
    }

    /// One row of `scalar` that shares no buffers with it, kept for the next equal scalar.
    fn unit_series(&mut self, scalar: &Scalar) -> Series {
        // For objects `==` calls into Python, so a kept one would never be reused.
        if scalar.dtype().contains_objects() {
            return scalar.clone().into_series(PlSmallStr::EMPTY);
        }
        if let Some((last, unit)) = &self.unit
            && last == scalar
        {
            return unit.clone();
        }
        let mut unit = scalar.clone().into_series(PlSmallStr::EMPTY);
        let mut last = scalar.clone();
        // A nested value is a series, which can be a slice of a larger buffer.
        if scalar.dtype().is_nested() {
            let mut builder = SeriesBuilder::new(scalar.dtype().clone());
            builder.subslice_extend(&unit, 0, 1, ShareStrategy::Never);
            unit = builder.freeze(PlSmallStr::EMPTY);
            last = ScalarColumn::from_single_value_series(unit.clone(), 1)
                .scalar()
                .clone();
        }
        self.unit = Some((last, unit.clone()));
        unit
    }

    /// Appends `length` rows of the scalar of `column` without materializing them and returns
    /// true, if every row so far equals it.
    fn try_extend_scalar(
        &mut self,
        column: &ScalarColumn,
        length: usize,
        share: ShareStrategy,
    ) -> bool {
        let scalar = column.scalar();
        match &mut self.rows {
            Rows::Scalar(rows) => rows.try_append_scalar(scalar, length),
            Rows::Empty if scalar.dtype() == self.series.dtype() => {
                let rows = if matches!(share, ShareStrategy::Never) && scalar.dtype().is_nested() {
                    ScalarColumn::from_single_value_series(self.unit_series(scalar), length)
                } else {
                    ScalarColumn::new(PlSmallStr::EMPTY, scalar.clone(), length)
                };
                self.rows = Rows::Scalar(rows);
                true
            },
            _ => false,
        }
    }

    /// Appends `length` rows of the scalar of `column`.
    fn extend_scalar(&mut self, column: &ScalarColumn, length: usize, share: ShareStrategy) {
        if !self.try_extend_scalar(column, length, share) {
            let unit = self.unit_series(column.scalar());
            self.series(share)
                .subslice_extend_each_repeated(&unit, 0, 1, length, share);
        }
    }

    fn freeze(self, name: PlSmallStr) -> Column {
        match self.rows {
            Rows::Empty => Column::new_empty(name, self.series.dtype()),
            Rows::Scalar(scalar) => Column::from(scalar).with_name(name),
            Rows::Series => self.series.freeze(name).into(),
        }
    }

    fn freeze_reset(&mut self, name: PlSmallStr) -> Column {
        self.reserve = 0;
        match std::mem::replace(&mut self.rows, Rows::Empty) {
            Rows::Empty => Column::new_empty(name, self.series.dtype()),
            Rows::Scalar(scalar) => Column::from(scalar).with_name(name),
            Rows::Series => self.series.freeze_reset(name).into(),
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
            gather_idxs: Vec::new(),
        }
    }

    pub fn reserve(&mut self, additional: usize) {
        for builder in &mut self.builders {
            builder.reserve(additional);
        }
    }

    /// Panics for a height that a `Series` can't have.
    fn check_height(&self) {
        if self.height >= IdxSize::MAX as usize && CHECK_LENGTH.get() {
            panic!("{}", LENGTH_LIMIT_MSG);
        }
    }

    /// The height after appending `num_rows` rows.
    fn height_after(&self, num_rows: usize) -> usize {
        self.height.checked_add(num_rows).expect(LENGTH_LIMIT_MSG)
    }

    pub fn freeze(self) -> DataFrame {
        self.check_height();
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
        self.check_height();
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
        let num_rows = length.min(other.height().saturating_sub(start));
        if num_rows == 0 {
            return;
        }
        let height = self.height_after(num_rows);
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

        self.height = height;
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
        let num_rows = length
            .min(other.height().saturating_sub(start))
            .checked_mul(repeats)
            .expect(LENGTH_LIMIT_MSG);
        if num_rows == 0 {
            return;
        }
        let height = self.height_after(num_rows);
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

        self.height = height;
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
        let num_rows = length
            .min(other.height().saturating_sub(start))
            .checked_mul(repeats)
            .expect(LENGTH_LIMIT_MSG);
        if num_rows == 0 {
            return;
        }
        let height = self.height_after(num_rows);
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

        self.height = height;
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
        if idxs.is_empty() {
            return;
        }
        let height = self.height_after(idxs.len());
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

        self.height = height;
    }

    /// Extends this builder with the contents of the given dataframe at the given
    /// indices. That is, `other[idxs[i]]` is appended to this builder in order,
    /// for each i=0..idxs.len(). Out-of-bounds indices extend with nulls.
    /// May panic if other does not match the schema of this builder, or if the
    /// other dataframe is not rechunked.
    pub fn opt_gather_extend(&mut self, other: &DataFrame, idxs: &[IdxSize], share: ShareStrategy) {
        if idxs.is_empty() {
            return;
        }
        let height = self.height_after(idxs.len());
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
                    if is_one_scalar && builder.try_extend_scalar(sc, idxs.len(), share) {
                        continue;
                    }
                    let unit = builder.unit_series(sc.scalar());
                    let builder = builder.series(share);
                    // Row 0 of the unit series is the scalar, and row 1 is out of its bounds.
                    for idx_chunk in idxs.chunks(4096) {
                        self.gather_idxs.clear();
                        self.gather_idxs.extend(
                            idx_chunk
                                .iter()
                                .map(|idx| ((*idx as usize) >= sc.len()) as IdxSize),
                        );
                        builder.opt_gather_extend(&unit, &self.gather_idxs, share);
                    }
                },
            }
        }

        self.height = height;
    }
}
