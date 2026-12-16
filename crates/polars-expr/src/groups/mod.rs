use std::any::Any;

use polars_arrow::bitmap::{BitmapBuilder, MutableBitmap};
use polars_core::prelude::*;
#[cfg(feature = "dtype-categorical")]
use polars_core::with_match_categorical_physical_type;
use polars_core::with_match_physical_numeric_polars_type;
use polars_utils::IdxSize;
use polars_utils::hashing::HashPartitioner;

use crate::hash_keys::{HashKeys, KeyEncoder, KeyKind};

mod binview;
mod key_rows;
mod row_encoded;
mod single_key;

/// A Grouper maps keys to groups, such that duplicate keys map to the same group.
pub trait Grouper: Any + Send + Sync {
    /// Creates a new empty Grouper similar to this one.
    fn new_empty(&self) -> Box<dyn Grouper>;

    /// Reserves space for the given number additional groups.
    fn reserve(&mut self, additional: usize) {
        self.reserve_split(additional, additional);
    }

    /// Reserves room for `table` more groups in the hash table and `storage` more groups in the
    /// storage next to it, if there is any.
    fn reserve_split(&mut self, table: usize, storage: usize);

    /// Returns the number of groups in this Grouper.
    fn num_groups(&self) -> IdxSize;

    /// Inserts the given subset of keys into this Grouper. If group_idxs is
    /// passed it is extended such with the group index of keys[subset[i]].
    /// New groups get consecutive indices in the order they first occur.
    ///
    /// # Safety
    /// The subset indexes must be in-bounds.
    unsafe fn insert_keys_subset(
        &mut self,
        keys: &HashKeys,
        subset: &[IdxSize],
        group_idxs: Option<&mut Vec<IdxSize>>,
    );

    /// Returns the keys in this Grouper in group order, that is the key for
    /// group i is returned in row i.
    fn get_keys_in_group_order(&self, schema: &Schema) -> DataFrame;

    /// The keys in group order, as `get_keys_in_group_order`. Afterwards the
    /// grouper may hold no groups.
    fn take_keys_in_group_order(&mut self, schema: &Schema) -> DataFrame {
        self.get_keys_in_group_order(schema)
    }

    /// Returns the (indices of the) keys found in the groupers. If
    /// invert is true it instead returns the keys not found in the groupers.
    /// A null key whose nulls are not valid is never found.
    /// # Safety
    /// All groupers must have the same schema, the schema of `keys`.
    unsafe fn probe_partitioned_groupers(
        &self,
        groupers: &[Box<dyn Grouper>],
        keys: &HashKeys,
        partitioner: &HashPartitioner,
        invert: bool,
        probe_matches: &mut Vec<IdxSize>,
    );

    /// Returns for each key if it is found in the groupers. If invert is true
    /// it returns true if it isn't found. A null key whose nulls are not
    /// valid is never found.
    /// # Safety
    /// All groupers must have the same schema, the schema of `keys`.
    unsafe fn contains_key_partitioned_groupers(
        &self,
        groupers: &[Box<dyn Grouper>],
        keys: &HashKeys,
        partitioner: &HashPartitioner,
        invert: bool,
        contains_key: &mut BitmapBuilder,
    );

    /// Marks the group of each key found in the groupers, in the marks of
    /// that group's partition. A null key whose nulls are not valid marks
    /// nothing.
    /// # Safety
    /// All groupers must be of the type of this grouper and made for the key
    /// encoding of `keys`, and marks[p] must have a bit for every group of
    /// groupers[p].
    unsafe fn mark_groups_partitioned_groupers(
        &self,
        groupers: &[Box<dyn Grouper>],
        keys: &HashKeys,
        partitioner: &HashPartitioner,
        marks: &mut [MutableBitmap],
    );

    /// Pushes the indices in `subset` of the keys found in this grouper, or of
    /// those not found if `invert`. A null key whose nulls are not valid is
    /// never found.
    /// # Safety
    /// The subset indices must be in-bounds, and `keys` must have the schema of
    /// this grouper.
    unsafe fn probe_subset(
        &self,
        keys: &HashKeys,
        subset: &[IdxSize],
        invert: bool,
        probe_matches: &mut Vec<IdxSize>,
    );

    /// Marks the group of each key in `subset` found in this grouper. A null
    /// key whose nulls are not valid marks nothing.
    /// # Safety
    /// The subset indices must be in-bounds, `keys` must have the schema of
    /// this grouper, and `marks` must have a bit for every group.
    unsafe fn mark_groups_subset(
        &self,
        keys: &HashKeys,
        subset: &[IdxSize],
        marks: &mut MutableBitmap,
    );

    fn as_any(&self) -> &dyn Any;
}

pub fn new_hash_grouper(encoder: &KeyEncoder) -> Box<dyn Grouper> {
    match encoder.kind() {
        KeyKind::Packed(packed) => {
            with_match_physical_numeric_polars_type!(packed.layout().word_dtype(), |$T| {
                Box::new(single_key::SingleKeyHashGrouper::<$T>::new())
            })
        },
        KeyKind::KeyRows(layout) => Box::new(key_rows::KeyRowHashGrouper::new(layout.clone())),
        KeyKind::RowEncoded => Box::new(row_encoded::RowEncodedHashGrouper::new()),
        KeyKind::Binview => Box::new(binview::BinviewHashGrouper::new()),
        KeyKind::Single => {
            let (_name, dt) = encoder.schema().get_at_index(0).unwrap();
            match dt {
                dt if dt.is_primitive_numeric() | dt.is_temporal() => {
                    with_match_physical_numeric_polars_type!(dt.to_physical(), |$T| {
                        Box::new(single_key::SingleKeyHashGrouper::<$T>::new())
                    })
                },

                #[cfg(feature = "dtype-decimal")]
                DataType::Decimal(_, _) => {
                    Box::new(single_key::SingleKeyHashGrouper::<Int128Type>::new())
                },
                #[cfg(feature = "dtype-categorical")]
                dt @ (DataType::Enum(_, _) | DataType::Categorical(_, _)) => {
                    with_match_categorical_physical_type!(dt.cat_physical().unwrap(), |$C| {
                        Box::new(single_key::SingleKeyHashGrouper::<<$C as PolarsCategoricalType>::PolarsPhysical>::new())
                    })
                },

                _ => unreachable!(),
            }
        },
    }
}
