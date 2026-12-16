use std::any::Any;

use matched_rows::{MARKED, MatchedRows};
use polars_core::prelude::*;
use polars_utils::IdxSize;

use crate::hash_keys::{HashKeys, KeyEncoder, KeyKind};

mod binview;
mod key_rows;
mod matched_rows;
mod row_encoded;
mod single_key;

pub trait IdxTable: Any + Send + Sync {
    /// Creates a new empty IdxTable similar to this one.
    fn new_empty(&self) -> Box<dyn IdxTable>;

    /// Reserves space for the given number additional keys.
    fn reserve(&mut self, additional: usize) {
        self.reserve_split(additional, additional);
    }

    /// Reserves room for `table` more keys in the hash table and `storage` more keys in the
    /// storage next to it, if there is any.
    fn reserve_split(&mut self, table: usize, storage: usize);

    /// Returns the number of unique keys in this IdxTable.
    fn num_keys(&self) -> IdxSize;

    /// Inserts the given keys into this IdxTable.
    fn insert_keys(&mut self, keys: &HashKeys, track_unmatchable: bool);

    /// Inserts a subset of the given keys into this IdxTable.
    /// # Safety
    /// The provided subset indices must be in-bounds.
    unsafe fn insert_keys_subset(
        &mut self,
        keys: &HashKeys,
        subset: &[IdxSize],
        track_unmatchable: bool,
    );

    /// Probe the table, adding an entry to table_match and probe_match for each
    /// match. Will stop processing new keys once limit matches have been
    /// generated, returning the number of keys processed.
    ///
    /// If mark_matches is true, matches are marked in the table as such.
    ///
    /// If emit_unmatched is true, for keys that do not have a match we emit a
    /// match with ChunkId::null() on the table match.
    fn probe(
        &self,
        hash_keys: &HashKeys,
        table_match: &mut Vec<IdxSize>,
        probe_match: &mut Vec<IdxSize>,
        mark_matches: bool,
        emit_unmatched: bool,
        limit: IdxSize,
    ) -> IdxSize;

    /// The same as probe, except it will only apply to the specified subset of keys.
    /// # Safety
    /// The provided subset indices must be in-bounds.
    #[allow(clippy::too_many_arguments)]
    unsafe fn probe_subset(
        &self,
        hash_keys: &HashKeys,
        subset: &[IdxSize],
        table_match: &mut Vec<IdxSize>,
        probe_match: &mut Vec<IdxSize>,
        mark_matches: bool,
        emit_unmatched: bool,
        limit: IdxSize,
    ) -> IdxSize;

    /// Marks the given rows as matched, as `probe` does with `mark_matches`.
    fn mark_rows(&self, rows: &[IdxSize]);

    /// Get the ChunkIds for each key which was never marked during probing.
    fn unmarked_keys(&self, out: &mut Vec<IdxSize>, offset: IdxSize, limit: IdxSize) -> IdxSize;
}

pub fn new_idx_table(encoder: &KeyEncoder) -> Box<dyn IdxTable> {
    match encoder.kind() {
        KeyKind::Packed(packed) => single_key_idx_table(&packed.layout().word_dtype()),
        KeyKind::KeyRows(layout) => Box::new(key_rows::KeyRowIdxTable::new(layout.clone())),
        KeyKind::RowEncoded => Box::new(row_encoded::RowEncodedIdxTable::new()),
        KeyKind::Binview => Box::new(binview::BinviewKeyIdxTable::new()),
        KeyKind::Single => single_key_idx_table(encoder.schema().get_at_index(0).unwrap().1),
    }
}

fn single_key_idx_table(dt: &DataType) -> Box<dyn IdxTable> {
    use single_key::SingleKeyIdxTable as SKIT;
    match dt {
        #[cfg(feature = "dtype-u8")]
        DataType::UInt8 => Box::new(SKIT::<UInt8Type>::new()),
        #[cfg(feature = "dtype-u16")]
        DataType::UInt16 => Box::new(SKIT::<UInt16Type>::new()),
        DataType::UInt32 => Box::new(SKIT::<UInt32Type>::new()),
        DataType::UInt64 => Box::new(SKIT::<UInt64Type>::new()),
        #[cfg(feature = "dtype-u128")]
        DataType::UInt128 => Box::new(SKIT::<UInt128Type>::new()),
        #[cfg(feature = "dtype-i8")]
        DataType::Int8 => Box::new(SKIT::<Int8Type>::new()),
        #[cfg(feature = "dtype-i16")]
        DataType::Int16 => Box::new(SKIT::<Int16Type>::new()),
        DataType::Int32 => Box::new(SKIT::<Int32Type>::new()),
        DataType::Int64 => Box::new(SKIT::<Int64Type>::new()),
        #[cfg(feature = "dtype-i128")]
        DataType::Int128 => Box::new(SKIT::<Int128Type>::new()),
        #[cfg(feature = "dtype-f16")]
        DataType::Float16 => Box::new(SKIT::<Float16Type>::new()),
        DataType::Float32 => Box::new(SKIT::<Float32Type>::new()),
        DataType::Float64 => Box::new(SKIT::<Float64Type>::new()),

        #[cfg(feature = "dtype-date")]
        DataType::Date => Box::new(SKIT::<Int32Type>::new()),
        #[cfg(feature = "dtype-datetime")]
        DataType::Datetime(_, _) => Box::new(SKIT::<Int64Type>::new()),
        #[cfg(feature = "dtype-duration")]
        DataType::Duration(_) => Box::new(SKIT::<Int64Type>::new()),
        #[cfg(feature = "dtype-time")]
        DataType::Time => Box::new(SKIT::<Int64Type>::new()),

        #[cfg(feature = "dtype-decimal")]
        DataType::Decimal(_, _) => Box::new(SKIT::<Int128Type>::new()),
        #[cfg(feature = "dtype-categorical")]
        dt @ (DataType::Enum(_, _) | DataType::Categorical(_, _)) => {
            with_match_categorical_physical_type!(dt.cat_physical().unwrap(), |$C| {
                Box::new(SKIT::<<$C as PolarsCategoricalType>::PolarsPhysical>::new())
            })
        },

        _ => unreachable!(),
    }
}
