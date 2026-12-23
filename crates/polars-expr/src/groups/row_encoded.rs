use polars_arrow::array::Array;
use polars_row::{RowEncodingOptions, RowEncodingOutput};
use polars_utils::idx_map::bytes_idx_map::{BytesIndexMap, Entry};
use polars_utils::itertools::Itertools;
use polars_utils::vec::PushUnchecked;

use self::row_encode::get_row_encoding_layout;
use super::*;
use crate::hash_keys::HashKeys;

#[derive(Default)]
pub struct RowEncodedHashGrouper {
    idx_map: BytesIndexMap<()>,
}

impl RowEncodedHashGrouper {
    pub fn new() -> Self {
        Self {
            idx_map: BytesIndexMap::new(),
        }
    }

    fn insert_key(&mut self, hash: u64, key: &[u8]) -> IdxSize {
        match self.idx_map.entry(hash, key) {
            Entry::Occupied(o) => o.index(),
            Entry::Vacant(v) => {
                let index = v.index();
                v.insert(());
                index
            },
        }
    }

    fn group_idx(&self, hash: u64, key: &[u8]) -> Option<IdxSize> {
        self.idx_map.get_index_of(hash, key)
    }

    fn contains_key(&self, hash: u64, key: &[u8]) -> bool {
        self.group_idx(hash, key).is_some()
    }

    /// Calls `f` for each key in `subset` with its group, or `None` if the key
    /// is null or not found.
    ///
    /// # Safety
    /// The subset indices must be in-bounds for `keys`.
    #[inline(always)]
    unsafe fn probe_subset_impl(
        &self,
        keys: &HashKeys,
        subset: &[IdxSize],
        mut f: impl FnMut(IdxSize, Option<IdxSize>),
    ) {
        let HashKeys::RowEncoded(keys) = keys else {
            unreachable!()
        };
        unsafe {
            keys.for_each_hash_subset(subset, |idx, opt_hash| {
                let found = opt_hash
                    .and_then(|hash| self.group_idx(hash, keys.keys.value_unchecked(idx as usize)));
                f(idx, found);
            });
        }
    }

    fn finalize_keys(&self, key_schema: &Schema, mut key_rows: Vec<&[u8]>) -> DataFrame {
        let key_dtypes = key_schema.iter_values().cloned().collect::<Vec<_>>();
        let layout = get_row_encoding_layout(
            &key_dtypes,
            &vec![RowEncodingOptions::new_unsorted(); key_dtypes.len()],
            RowEncodingOutput::AlwaysBinaryOffset,
        );
        let key_columns = unsafe { polars_row::decode::decode_rows(&mut key_rows, &layout) };

        let cols = key_schema
            .iter()
            .zip(key_columns)
            .map(|((name, dt), col)| {
                let s = Series::try_from((name.clone(), col)).unwrap();
                unsafe { s.from_physical_unchecked(dt) }
                    .unwrap()
                    .into_column()
            })
            .collect();
        unsafe { DataFrame::new_unchecked_infer_height(cols) }
    }
}

impl Grouper for RowEncodedHashGrouper {
    fn new_empty(&self) -> Box<dyn Grouper> {
        Box::new(Self::new())
    }

    fn reserve(&mut self, additional: usize) {
        self.idx_map.reserve(additional);
    }

    fn slot_bytes(&self) -> usize {
        size_of::<IdxSize>()
    }

    #[inline]
    fn num_groups(&self) -> IdxSize {
        self.idx_map.len()
    }

    unsafe fn insert_keys_subset(
        &mut self,
        keys: &HashKeys,
        subset: &[IdxSize],
        group_idxs: Option<&mut Vec<IdxSize>>,
    ) {
        let HashKeys::RowEncoded(keys) = keys else {
            unreachable!()
        };

        unsafe {
            if let Some(group_idxs) = group_idxs {
                group_idxs.reserve(subset.len());
                keys.for_each_hash_subset(subset, |idx, opt_hash| {
                    if let Some(hash) = opt_hash {
                        let key = keys.keys.value_unchecked(idx as usize);
                        group_idxs.push_unchecked(self.insert_key(hash, key));
                    }
                });
            } else {
                keys.for_each_hash_subset(subset, |idx, opt_hash| {
                    if let Some(hash) = opt_hash {
                        let key = keys.keys.value_unchecked(idx as usize);
                        self.insert_key(hash, key);
                    }
                });
            }
        }
    }

    fn get_keys_in_group_order(&self, schema: &Schema) -> DataFrame {
        unsafe {
            let mut key_rows: Vec<&[u8]> = Vec::with_capacity(self.idx_map.len() as usize);
            for (_, key) in self.idx_map.iter_hash_keys_to_buffer_end() {
                key_rows.push_unchecked(key);
            }
            self.finalize_keys(schema, key_rows)
        }
    }

    /// # Safety
    /// All groupers must be a RowEncodedHashGrouper.
    unsafe fn probe_partitioned_groupers(
        &self,
        groupers: &[Box<dyn Grouper>],
        keys: &HashKeys,
        partitioner: &HashPartitioner,
        invert: bool,
        probe_matches: &mut Vec<IdxSize>,
    ) {
        let HashKeys::RowEncoded(keys) = keys else {
            unreachable!()
        };
        assert!(partitioner.num_partitions() == groupers.len());

        unsafe {
            if keys.keys.has_nulls() {
                for (idx, hash) in keys.hashes.values_iter().enumerate_idx() {
                    let has_group = if let Some(key) = keys.keys.get_unchecked(idx as usize) {
                        let p = partitioner.hash_to_partition(*hash);
                        let dyn_grouper: &dyn Grouper = &**groupers.get_unchecked(p);
                        let grouper =
                            &*(dyn_grouper as *const dyn Grouper as *const RowEncodedHashGrouper);
                        grouper.contains_key(*hash, key)
                    } else {
                        false
                    };

                    if has_group != invert {
                        probe_matches.push(idx);
                    }
                }
            } else {
                for (idx, (hash, key)) in keys
                    .hashes
                    .values_iter()
                    .zip(keys.keys.values_iter())
                    .enumerate_idx()
                {
                    let p = partitioner.hash_to_partition(*hash);
                    let dyn_grouper: &dyn Grouper = &**groupers.get_unchecked(p);
                    let grouper =
                        &*(dyn_grouper as *const dyn Grouper as *const RowEncodedHashGrouper);
                    if grouper.contains_key(*hash, key) != invert {
                        probe_matches.push(idx);
                    }
                }
            }
        }
    }

    /// # Safety
    /// All groupers must be a RowEncodedHashGrouper.
    unsafe fn contains_key_partitioned_groupers(
        &self,
        groupers: &[Box<dyn Grouper>],
        keys: &HashKeys,
        partitioner: &HashPartitioner,
        invert: bool,
        contains_key: &mut BitmapBuilder,
    ) {
        let HashKeys::RowEncoded(keys) = keys else {
            unreachable!()
        };
        assert!(partitioner.num_partitions() == groupers.len());

        unsafe {
            if keys.keys.has_nulls() {
                for (idx, hash) in keys.hashes.values_iter().enumerate_idx() {
                    let has_group = if let Some(key) = keys.keys.get_unchecked(idx as usize) {
                        let p = partitioner.hash_to_partition(*hash);
                        let dyn_grouper: &dyn Grouper = &**groupers.get_unchecked(p);
                        let grouper =
                            &*(dyn_grouper as *const dyn Grouper as *const RowEncodedHashGrouper);
                        grouper.contains_key(*hash, key)
                    } else {
                        false
                    };

                    contains_key.push(has_group != invert);
                }
            } else {
                for (hash, key) in keys.hashes.values_iter().zip(keys.keys.values_iter()) {
                    let p = partitioner.hash_to_partition(*hash);
                    let dyn_grouper: &dyn Grouper = &**groupers.get_unchecked(p);
                    let grouper =
                        &*(dyn_grouper as *const dyn Grouper as *const RowEncodedHashGrouper);
                    contains_key.push(grouper.contains_key(*hash, key) != invert);
                }
            }
        }
    }

    /// # Safety
    /// All groupers must be a RowEncodedHashGrouper.
    unsafe fn mark_groups_partitioned_groupers(
        &self,
        groupers: &[Box<dyn Grouper>],
        keys: &HashKeys,
        partitioner: &HashPartitioner,
        marks: &mut [MutableBitmap],
    ) {
        let HashKeys::RowEncoded(keys) = keys else {
            unreachable!()
        };
        assert!(partitioner.num_partitions() == groupers.len());
        assert!(marks.len() == groupers.len());

        unsafe {
            let mut mark = |hash: u64, key: &[u8]| {
                let p = partitioner.hash_to_partition(hash);
                let dyn_grouper: &dyn Grouper = &**groupers.get_unchecked(p);
                let grouper = &*(dyn_grouper as *const dyn Grouper as *const RowEncodedHashGrouper);
                if let Some(group_idx) = grouper.group_idx(hash, key) {
                    marks
                        .get_unchecked_mut(p)
                        .set_unchecked(group_idx as usize, true);
                }
            };

            if keys.keys.has_nulls() {
                for (idx, hash) in keys.hashes.values_iter().enumerate_idx() {
                    if let Some(key) = keys.keys.get_unchecked(idx as usize) {
                        mark(*hash, key);
                    }
                }
            } else {
                for (hash, key) in keys.hashes.values_iter().zip(keys.keys.values_iter()) {
                    mark(*hash, key);
                }
            }
        }
    }

    unsafe fn probe_subset(
        &self,
        keys: &HashKeys,
        subset: &[IdxSize],
        invert: bool,
        probe_matches: &mut Vec<IdxSize>,
    ) {
        unsafe {
            self.probe_subset_impl(keys, subset, |idx, found| {
                if found.is_some() != invert {
                    probe_matches.push(idx);
                }
            });
        }
    }

    unsafe fn mark_groups_subset(
        &self,
        keys: &HashKeys,
        subset: &[IdxSize],
        marks: &mut MutableBitmap,
    ) {
        unsafe {
            self.probe_subset_impl(keys, subset, |_, found| {
                if let Some(group_idx) = found {
                    marks.set_unchecked(group_idx as usize, true);
                }
            });
        }
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
