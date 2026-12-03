use std::io::Write;
use std::sync::Mutex;

use polars_arrow::array::Array;
use polars_arrow::record_batch::RecordBatch;
use polars_buffer::Buffer;
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_core::series::IsSorted;
use polars_parquet::read::{ParquetError, fallible_streaming_iterator};
use polars_parquet::write::{
    ColumnOrder, CompressedPage, Compressor, DynIter, DynStreamingIterator, Encoding,
    FallibleStreamingIterator, FileSortedness, FileWriter, Page, ParquetType, RowGroupIterColumns,
    SORTEDNESS_KEY, SchemaDescriptor, SortingKey, SortingState, WriteOptions, array_to_columns,
    arrow_schema_entries_agree, schema_to_metadata_key,
};
use rayon::prelude::*;

use super::{KeyValueMetadata, ParquetMetadataContext};

pub struct BatchedWriter<W: Write> {
    // A mutex so that streaming engine can get concurrent read access to
    // compress pages.
    //
    // @TODO: Remove mutex when old streaming engine is removed
    pub(super) writer: Mutex<FileWriter<W>>,
    // @TODO: Remove when old streaming engine is removed
    pub(super) parquet_schema: SchemaDescriptor,
    pub(super) encodings: Buffer<Vec<Encoding>>,
    pub(super) options: WriteOptions,
    pub(super) parallel: bool,
    pub(super) key_value_metadata: Option<KeyValueMetadata>,
    /// Scan the columns of each row group for their order, to write `sorting_columns`.
    pub(super) detect_sorting: bool,
    /// A lexicographic order the rows are known to be in.
    pub(super) sorting_keys: Vec<SortingKey>,
    /// The order of the rows of the file so far, if it is stated. Behind a lock as
    /// [`Self::write_row_groups`] only has `&self`.
    pub(super) sorting: Mutex<Option<SortingState>>,
}

impl<W: Write> BatchedWriter<W> {
    pub fn new(
        writer: Mutex<FileWriter<W>>,
        encodings: Buffer<Vec<Encoding>>,
        options: WriteOptions,
        parallel: bool,
        key_value_metadata: Option<KeyValueMetadata>,
    ) -> Self {
        Self {
            writer,
            parquet_schema: SchemaDescriptor::new(PlSmallStr::EMPTY, vec![]),
            encodings,
            options,
            parallel,
            key_value_metadata,
            detect_sorting: false,
            sorting_keys: Vec::new(),
            sorting: Mutex::new(None),
        }
    }

    pub fn encode_and_compress<'a>(
        &'a self,
        df: &'a DataFrame,
    ) -> impl Iterator<Item = PolarsResult<RowGroupIterColumns<'static, PolarsError>>> + 'a {
        let rb_iter = df.try_iter_chunks(CompatLevel::newest(), false);
        rb_iter.filter_map(move |batch| match batch {
            Ok(batch) if batch.is_empty() => None,
            Ok(batch) => Some(create_eager_serializer(
                batch,
                self.parquet_schema.fields(),
                self.encodings.as_ref(),
                self.options,
            )),
            Err(err) => Some(Err(err)),
        })
    }

    /// The top-level Parquet columns of the file (for [`Self::with_sorting`]).
    pub fn parquet_schema_fields(&self) -> Vec<ParquetType> {
        self.parquet_schema.fields().to_vec()
    }

    /// States the order of the rows: of each row group (`sorting_columns`) and of the file
    /// (the `polars:sortedness` entry).
    ///
    /// - `detect_sorting`: scan the columns for their order when writing a batch (see
    ///   [`Self::write_batch`]). Row groups written with [`Self::write_row_group_with_sorting`]
    ///   come with their orders.
    /// - `sorting_keys`: a lexicographic order of the rows known from the plan.
    /// - `parted`: sets of columns known from the plan to have contiguous equal values.
    /// - `fields`: the top-level Parquet columns, as the row groups have them.
    pub fn with_sorting(
        mut self,
        fields: &[ParquetType],
        detect_sorting: bool,
        sorting_keys: Vec<SortingKey>,
        parted: Vec<Vec<String>>,
    ) -> Self {
        self.detect_sorting = detect_sorting;
        let mut state = SortingState::new(fields, sorting_keys.clone(), parted);
        // Rows written before tracking started (or before it was replaced) are not covered.
        if self.writer.get_mut().unwrap().num_rows() > 0 {
            state.invalidate();
        }
        self.sorting = Mutex::new(Some(state));
        self.sorting_keys = sorting_keys;
        self
    }

    /// Write a batch to the parquet writer.
    ///
    /// # Panics
    /// The caller must ensure the chunks in the given [`DataFrame`] are aligned.
    pub fn write_batch(&mut self, df: &DataFrame) -> PolarsResult<()> {
        let sorting = SortingContext {
            detect: self.detect_sorting,
            keys: &self.sorting_keys,
            parallel: self.parallel,
            flags: frame_sorted_flags(df),
        };
        let row_group_iter = prepare_rg_iter(
            df,
            &self.parquet_schema,
            &self.encodings,
            self.options,
            self.parallel,
            &sorting,
        );
        // Lock before looping so that order is maintained under contention.
        let mut writer = self.writer.lock().unwrap();
        let mut state = self.sorting.lock().unwrap();
        for (num_rows, orders, group) in row_group_iter {
            let result = group.and_then(|group| {
                let sorting_columns = state
                    .as_mut()
                    .map(|s| s.row_group(num_rows as u64, &orders));
                writer.write_with_sorting_columns(num_rows as u64, group, sorting_columns)?;
                Ok(())
            });
            // A failed write leaves the tracked rows and the written ones apart.
            if let Err(err) = result {
                if let Some(s) = state.as_mut() {
                    s.invalidate();
                }
                return Err(err);
            }
        }
        Ok(())
    }

    pub fn parquet_schema(&mut self) -> &SchemaDescriptor {
        let writer = self.writer.get_mut().unwrap();
        writer.parquet_schema()
    }

    /// Note: `num_rows` can be passed as `u64::MAX` to infer `num_rows` from the encoded data.
    pub fn write_row_group(
        &mut self,
        num_rows: u64,
        rg: &[Vec<CompressedPage>],
    ) -> PolarsResult<()> {
        self.write_row_group_with_sorting(num_rows, rg, &[])
    }

    /// As [`Self::write_row_group`], with the order of each top-level column in the row group
    /// (none if not known: then the file's order is not stated).
    pub fn write_row_group_with_sorting(
        &mut self,
        num_rows: u64,
        rg: &[Vec<CompressedPage>],
        orders: &[ColumnOrder],
    ) -> PolarsResult<()> {
        let sorting_columns = self.sorting.get_mut().unwrap().as_mut().map(|state| {
            if orders.is_empty() {
                state.unknown_row_group();
                Vec::new()
            } else {
                state.row_group(num_rows, orders)
            }
        });
        let writer = self.writer.get_mut().unwrap();
        let rg = DynIter::new(rg.iter().map(|col_pages| {
            Ok(DynStreamingIterator::new(
                fallible_streaming_iterator::convert(col_pages.iter().map(PolarsResult::Ok)),
            ))
        }));
        if let Err(err) = writer.write_with_sorting_columns(num_rows, rg, sorting_columns) {
            if let Some(state) = self.sorting.get_mut().unwrap().as_mut() {
                state.invalidate();
            }
            return Err(err);
        }
        Ok(())
    }

    /// The inner writer. Row groups written through it are not tracked: the file states nothing
    /// of its rows' order once it was handed out.
    pub fn get_writer(&self) -> &Mutex<FileWriter<W>> {
        if let Some(state) = self.sorting.lock().unwrap().as_mut() {
            state.invalidate();
        }
        &self.writer
    }

    pub fn write_row_groups(
        &self,
        rgs: Vec<RowGroupIterColumns<'static, PolarsError>>,
    ) -> PolarsResult<()> {
        // Lock before looping so that order is maintained.
        let mut writer = self.writer.lock().unwrap();
        if let Some(state) = self.sorting.lock().unwrap().as_mut() {
            state.unknown_row_group();
        }
        for group in rgs {
            if let Err(err) = writer.write(u64::MAX, group) {
                if let Some(state) = self.sorting.lock().unwrap().as_mut() {
                    state.invalidate();
                }
                return Err(err);
            }
        }
        Ok(())
    }

    /// Writes the footer of the parquet file. Returns the total size of the file.
    pub fn finish(&self) -> PolarsResult<u64> {
        let mut writer = self.writer.lock().unwrap();

        let key_value_metadata = self
            .key_value_metadata
            .as_ref()
            .map(|meta| {
                let arrow_schema = schema_to_metadata_key(writer.schema());
                let ctx = ParquetMetadataContext {
                    arrow_schema: arrow_schema.value.as_ref().unwrap(),
                };
                let mut out = meta.collect(ctx)?;
                if !out.iter().any(|kv| kv.key == arrow_schema.key) {
                    out.insert(0, arrow_schema);
                }
                PolarsResult::Ok(out)
            })
            .transpose()?;

        // The order of the rows. The writer owns this key: an entry of a user's metadata (often
        // copied from another file's) is replaced, or dropped if there is nothing to say.
        let sortedness = self
            .sorting
            .lock()
            .unwrap()
            .as_ref()
            .map(|state| FileSortedness {
                rows: writer.num_rows(),
                ..state.file_sortedness()
            })
            .filter(|f| {
                // A reader restores types from the Arrow schema entry of the file: if the
                // metadata of the user gives the columns of the facts other types (an enum
                // with other categories, say), the order is not the one it was detected in.
                let own = schema_to_metadata_key(writer.schema());
                let supplied = key_value_metadata
                    .as_ref()
                    .and_then(|out| out.iter().find(|kv| kv.key == own.key))
                    .and_then(|kv| kv.value.as_deref());
                match (supplied, own.value.as_deref()) {
                    (Some(supplied), Some(own)) => {
                        arrow_schema_entries_agree(supplied, own, &f.columns())
                    },
                    _ => true,
                }
            })
            .and_then(|f| f.to_key_value());
        let mut key_value_metadata = key_value_metadata;
        if let Some(out) = key_value_metadata.as_mut() {
            out.retain(|kv| kv.key != SORTEDNESS_KEY);
        }
        if let Some(kv) = sortedness {
            key_value_metadata
                .get_or_insert_with(|| vec![schema_to_metadata_key(writer.schema())])
                .push(kv);
        }

        let size = writer.end(key_value_metadata)?;
        Ok(size)
    }
}

// Note that the df should be rechunked
fn prepare_rg_iter<'a>(
    df: &'a DataFrame,
    parquet_schema: &'a SchemaDescriptor,
    encodings: &'a [Vec<Encoding>],
    options: WriteOptions,
    parallel: bool,
    sorting: &'a SortingContext<'a>,
) -> impl Iterator<
    Item = (
        usize,
        Vec<ColumnOrder>,
        PolarsResult<RowGroupIterColumns<'static, PolarsError>>,
    ),
> + 'a {
    let rb_iter = df.try_iter_chunks(CompatLevel::newest(), false);
    rb_iter.filter_map(move |batch| match batch {
        Ok(batch) if batch.is_empty() => None,
        Ok(batch) => {
            let num_rows = batch.len();
            let orders = sorting.orders(&batch);
            let row_group =
                create_serializer(batch, parquet_schema.fields(), encodings, options, parallel);

            Some((num_rows, orders, row_group))
        },
        Err(err) => Some((0, Vec::new(), Err(err))),
    })
}

fn pages_iter_to_compressor(
    encoded_columns: Vec<DynIter<'static, PolarsResult<Page>>>,
    options: WriteOptions,
) -> Vec<PolarsResult<DynStreamingIterator<'static, CompressedPage, PolarsError>>> {
    encoded_columns
        .into_iter()
        .map(|encoded_pages| {
            // iterator over pages
            let pages = DynStreamingIterator::new(
                Compressor::new_from_vec(
                    encoded_pages.map(|result| {
                        result.map_err(|e| {
                            ParquetError::FeatureNotSupported(format!("reraised in polars: {e}",))
                        })
                    }),
                    options.compression,
                    vec![],
                )
                .map_err(PolarsError::from),
            );

            Ok(pages)
        })
        .collect::<Vec<_>>()
}

fn array_to_pages_iter(
    array: &ArrayRef,
    type_: &ParquetType,
    encoding: &[Encoding],
    options: WriteOptions,
) -> Vec<PolarsResult<DynStreamingIterator<'static, CompressedPage, PolarsError>>> {
    let encoded_columns = array_to_columns(array, type_.clone(), options, encoding).unwrap();
    pages_iter_to_compressor(encoded_columns, options)
}

fn create_serializer(
    batch: RecordBatch,
    fields: &[ParquetType],
    encodings: &[Vec<Encoding>],
    options: WriteOptions,
    parallel: bool,
) -> PolarsResult<RowGroupIterColumns<'static, PolarsError>> {
    let func = move |((array, type_), encoding): ((&ArrayRef, &ParquetType), &Vec<Encoding>)| {
        array_to_pages_iter(array, type_, encoding, options)
    };

    let columns = if parallel {
        RAYON.install(|| {
            batch
                .columns()
                .par_iter()
                .zip(fields)
                .zip(encodings)
                .flat_map(func)
                .collect::<Vec<_>>()
        })
    } else {
        batch
            .columns()
            .iter()
            .zip(fields)
            .zip(encodings)
            .flat_map(func)
            .collect::<Vec<_>>()
    };

    let row_group = DynIter::new(columns.into_iter());

    Ok(row_group)
}

/// This serializer encodes and compresses all eagerly in memory.
/// Used for separating compute from IO.
fn create_eager_serializer(
    batch: RecordBatch,
    fields: &[ParquetType],
    encodings: &[Vec<Encoding>],
    options: WriteOptions,
) -> PolarsResult<RowGroupIterColumns<'static, PolarsError>> {
    let func = move |((array, type_), encoding): ((&ArrayRef, &ParquetType), &Vec<Encoding>)| {
        array_to_pages_iter(array, type_, encoding, options)
    };

    let columns = batch
        .columns()
        .iter()
        .zip(fields)
        .zip(encodings)
        .flat_map(func)
        .collect::<Vec<_>>();

    let row_group = DynIter::new(columns.into_iter());

    Ok(row_group)
}

/// The IsSorted flags of the frame's columns: `Some(descending)` for a sorted column that cannot be
/// misread: no nulls (the flag does not say where they are) and not a float (it does not say how
/// NaN orders).
/// Whether a column of this type is written such that a sorted order of its values is the order
/// Parquet readers see: not for nested types, categoricals (which order by their categories or
/// lexically but are written as strings), enums, objects, and 128-bit integers (written as bytes
/// without a logical type, which Parquet orders as unsigned).
pub fn can_state_order(dtype: &DataType) -> bool {
    !(dtype.is_nested()
        || dtype.is_categorical()
        || dtype.is_enum()
        || dtype.is_object()
        || matches!(dtype, DataType::Int128 | DataType::UInt128))
}

fn frame_sorted_flags(df: &DataFrame) -> Vec<Option<bool>> {
    df.columns()
        .iter()
        .map(|c| {
            if c.null_count() > 0 || c.dtype().is_float() || !can_state_order(c.dtype()) {
                return None;
            }
            match c.is_sorted_flag() {
                IsSorted::Ascending => Some(false),
                IsSorted::Descending => Some(true),
                IsSorted::Not => None,
            }
        })
        .collect()
}

struct SortingContext<'a> {
    detect: bool,
    keys: &'a [SortingKey],
    parallel: bool,
    flags: Vec<Option<bool>>,
}

impl SortingContext<'_> {
    /// The order of each column of one row group.
    fn orders(&self, batch: &RecordBatch) -> Vec<ColumnOrder> {
        let order_of = |(i, array): (usize, &ArrayRef)| {
            let is_key = self.keys.iter().any(|k| k.column == i);
            match self.flags.get(i) {
                Some(Some(descending)) if !is_key => {
                    ColumnOrder::sorted_without_nulls(array.as_ref(), *descending)
                },
                _ => column_order(array.as_ref(), is_key, self.detect),
            }
        };
        if self.parallel {
            RAYON.install(|| {
                batch
                    .columns()
                    .par_iter()
                    .enumerate()
                    .map(order_of)
                    .collect()
            })
        } else {
            batch.columns().iter().enumerate().map(order_of).collect()
        }
    }
}

/// The order of a column of a row group: not scanned if it is a key (only checked to be one) or if
/// detection is off.
pub fn column_order(array: &dyn Array, is_key: bool, detect: bool) -> ColumnOrder {
    if is_key {
        ColumnOrder::for_key(array)
    } else if detect {
        ColumnOrder::detect(array)
    } else {
        ColumnOrder::unknown(array.null_count())
    }
}
