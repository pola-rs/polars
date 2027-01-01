use std::sync::Arc;

use num_traits::AsPrimitive;
use polars_core::error::constants::LENGTH_LIMIT_MSG;
use polars_core::with_match_physical_integer_polars_type;
use polars_utils::mem::prefetch::prefetch_l1;
use polars_utils::relaxed_cell::RelaxedCell;

use super::*;
use crate::hash_keys::BLOCK_SIZE;

/// Smaller slot arrays fit in the cache and aren't prefetched.
const MIN_PREFETCH_SLOTS: usize = 1 << 16;

/// A slot for every integer in a range, shared by the tables of a join's partitions.
struct Slots {
    /// The start of the range, sign extended to 64 bits.
    min: u64,
    /// One more than the last build row with the key, in the table that holds
    /// the key, combined with the MARKED flag. Zero for keys without a row.
    last: Box<[RelaxedCell<IdxSize>]>,
}

impl Slots {
    /// The offsets in the range of the keys `rows` of `keys`. Those of keys out
    /// of the range are past its end.
    ///
    /// # Safety
    /// The rows must be in-bounds.
    unsafe fn load_offsets(&self, keys: &Series, rows: &[IdxSize], offsets: &mut [u64]) {
        with_match_physical_integer_polars_type!(keys.dtype().to_physical(), |$T| {
            let ca: &ChunkedArray<$T> = keys.as_phys_any().downcast_ref().unwrap();
            let values = ca.downcast_as_array().values().as_slice();
            for (offset, row) in offsets.iter_mut().zip(rows) {
                // SAFETY: the rows are in-bounds.
                let key: u64 = unsafe { values.get_unchecked(*row as usize) }.as_();
                *offset = key.wrapping_sub(self.min);
            }
        });
        if self.last.len() >= MIN_PREFETCH_SLOTS {
            for offset in &offsets[..rows.len()] {
                let slot = self.last.as_ptr().wrapping_add(*offset as usize);
                prefetch_l1(slot.cast());
            }
        }
    }

    #[inline(always)]
    fn get(&self, offset: u64) -> Option<&RelaxedCell<IdxSize>> {
        self.last.get(usize::try_from(offset).ok()?)
    }
}

/// An [`IdxTable`] for integer keys in a small range, which finds the rows of a
/// key by its position in the range.
pub struct DenseIdxTable {
    slots: Arc<Slots>,
    num_keys: IdxSize,
    /// For each build row the next row with its key, and for the last row of a
    /// key the first. Rows past its end are the only row of their key.
    next: Vec<IdxSize>,
    idx_offset: IdxSize,
    null_keys: Vec<IdxSize>,
    nulls_marked: RelaxedCell<bool>,
    matched: MatchedRows,
}

impl DenseIdxTable {
    /// The most rows a table holds, as the top bit of each slot is reserved for
    /// MARKED and zero for keys without a row.
    pub const MAX_ROWS: usize = MARKED as usize - 1;

    /// The size in bytes of the slots for a range of `width` integers, which all
    /// tables made from one share.
    pub fn slots_bytes(width: u64) -> u64 {
        width.saturating_mul(size_of::<IdxSize>() as u64)
    }

    /// A table for integer keys of at most 64 bits in `min..min + width`.
    pub fn new(min: i128, width: u64) -> Self {
        // SAFETY: zero is a valid `RelaxedCell`.
        let last = unsafe { Box::new_zeroed_slice(width.try_into().unwrap()).assume_init() };
        Self::with_slots(Arc::new(Slots {
            min: min as u64,
            last,
        }))
    }

    /// An empty table for another partition of the keys, which shares the slots of
    /// this one.
    ///
    /// # Safety
    /// A key may only be inserted in and probed from one of the tables that share
    /// slots.
    pub unsafe fn new_partition(&self) -> Self {
        Self::with_slots(self.slots.clone())
    }

    fn with_slots(slots: Arc<Slots>) -> Self {
        Self {
            slots,
            num_keys: 0,
            next: Vec::new(),
            idx_offset: 0,
            null_keys: Vec::new(),
            nulls_marked: RelaxedCell::from(false),
            matched: MatchedRows::default(),
        }
    }

    /// Calls `f` on each build row of the key whose last row is `last`, in
    /// insertion order.
    #[inline(always)]
    fn for_each_row(&self, last: IdxSize, mut f: impl FnMut(IdxSize)) {
        if let Some(first) = self.next.get(last as usize) {
            let mut idx = *first;
            while idx != last {
                f(idx);
                idx = unsafe { *self.next.get_unchecked(idx as usize) };
            }
        }
        f(last);
    }
}

impl IdxTable for DenseIdxTable {
    fn new_empty(&self) -> Box<dyn IdxTable> {
        let width = self.slots.last.len() as u64;
        Box::new(Self::new(self.slots.min as i128, width))
    }

    fn reserve(&mut self, _additional: usize) {}

    fn slot_bytes(&self) -> usize {
        size_of::<IdxSize>()
    }

    fn num_keys(&self) -> IdxSize {
        self.num_keys
    }

    fn insert_keys(&mut self, _hash_keys: &HashKeys, _track_unmatchable: bool) {
        unimplemented!()
    }

    unsafe fn insert_keys_subset(
        &mut self,
        hash_keys: &HashKeys,
        subset: &[IdxSize],
        track_unmatchable: bool,
    ) {
        let HashKeys::Single(hash_keys) = hash_keys else {
            unreachable!()
        };
        let new_idx_offset = (self.idx_offset as usize)
            .checked_add(subset.len())
            .unwrap();
        assert!(new_idx_offset <= Self::MAX_ROWS, "{}", LENGTH_LIMIT_MSG);

        if track_unmatchable {
            self.matched.grow(new_idx_offset);
        }

        let keys = &hash_keys.keys;
        let validity = keys.chunks()[0].validity();
        let mut offsets = [0; BLOCK_SIZE];
        let mut idx = self.idx_offset;
        for block in subset.chunks(BLOCK_SIZE) {
            unsafe { self.slots.load_offsets(keys, block, &mut offsets) };
            for (offset, row) in offsets.iter().zip(block) {
                if validity.is_some_and(|v| unsafe { !v.get_bit_unchecked(*row as usize) }) {
                    if hash_keys.null_is_valid {
                        self.null_keys.push(idx);
                    }
                } else {
                    let slot = self.slots.get(*offset).unwrap();
                    match slot.load() {
                        0 => self.num_keys += 1,
                        last => {
                            if self.next.len() < new_idx_offset {
                                self.next
                                    .extend(self.next.len() as IdxSize..new_idx_offset as IdxSize);
                            }
                            self.next.swap(last as usize - 1, idx as usize);
                        },
                    }
                    slot.store(idx + 1);
                }
                idx += 1;
            }
        }
        self.idx_offset = idx;
    }

    fn probe(
        &self,
        _hash_keys: &HashKeys,
        _table_match: &mut Vec<IdxSize>,
        _probe_match: &mut Vec<IdxSize>,
        _mark_matches: bool,
        _emit_unmatched: bool,
        _limit: IdxSize,
    ) -> IdxSize {
        unimplemented!()
    }

    unsafe fn probe_subset(
        &self,
        hash_keys: &HashKeys,
        subset: &[IdxSize],
        table_match: &mut Vec<IdxSize>,
        probe_match: &mut Vec<IdxSize>,
        mark_matches: bool,
        emit_unmatched: bool,
        limit: IdxSize,
    ) -> IdxSize {
        let HashKeys::Single(hash_keys) = hash_keys else {
            unreachable!()
        };
        let keys = &hash_keys.keys;
        let validity = keys.chunks()[0].validity().filter(|v| v.unset_bits() > 0);
        let mut offsets = [0; BLOCK_SIZE];
        let mut keys_processed = 0;
        for block in subset.chunks(BLOCK_SIZE) {
            unsafe { self.slots.load_offsets(keys, block, &mut offsets) };
            for (offset, key_idx) in offsets.iter().zip(block) {
                let key_idx = *key_idx;
                let len_before = table_match.len();
                if validity.is_none_or(|v| unsafe { v.get_bit_unchecked(key_idx as usize) }) {
                    if let Some(slot) = self.slots.get(*offset)
                        && let value = slot.load()
                        && value != 0
                    {
                        let last = (value & !MARKED) - 1;
                        self.for_each_row(last, |idx| {
                            table_match.push(idx);
                            probe_match.push(key_idx);
                        });
                        if mark_matches && value & MARKED == 0 {
                            slot.store(value | MARKED);
                            self.for_each_row(last, |idx| self.matched.mark(idx));
                        }
                    }
                } else if hash_keys.null_is_valid {
                    table_match.extend_from_slice(&self.null_keys);
                    probe_match.extend(std::iter::repeat_n(key_idx, self.null_keys.len()));
                    if mark_matches && !self.nulls_marked.load() {
                        self.nulls_marked.store(true);
                        self.mark_rows(&self.null_keys);
                    }
                }

                if emit_unmatched && table_match.len() == len_before {
                    table_match.push(IdxSize::MAX);
                    probe_match.push(key_idx);
                }

                keys_processed += 1;
                if table_match.len() >= limit as usize {
                    return keys_processed;
                }
            }
        }
        keys_processed
    }

    fn finish_probes(&mut self) {
        self.slots = Arc::new(Slots {
            min: 0,
            last: Box::default(),
        });
        self.next = Vec::new();
        self.null_keys = Vec::new();
    }

    fn mark_rows(&self, rows: &[IdxSize]) {
        for row in rows {
            self.matched.mark(*row);
        }
    }

    fn unmarked_keys(&self, out: &mut Vec<IdxSize>, offset: IdxSize, limit: IdxSize) -> IdxSize {
        self.matched
            .unmarked_rows(self.idx_offset, out, offset, limit)
    }
}

#[cfg(test)]
mod tests {
    use polars_utils::aliases::PlRandomState;

    use super::*;

    type Probe = (Vec<IdxSize>, Vec<IdxSize>);

    fn hash_keys(values: &[Option<i32>], null_is_valid: bool) -> HashKeys {
        let df = Column::new("k".into(), values).into_frame();
        KeyEncoder::new(df.schema().clone(), null_is_valid, &[]).hash_keys(
            &df,
            PlRandomState::default(),
            null_is_valid,
        )
    }

    /// The matches of all `keys` and the rows that stay unmarked, probed with a small limit.
    fn run(
        table: &mut dyn IdxTable,
        build: &[HashKeys],
        probe: &HashKeys,
        mark: bool,
        emit: bool,
    ) -> (Probe, Vec<IdxSize>, IdxSize) {
        for keys in build {
            let rows: Vec<IdxSize> = (0..keys.len() as IdxSize).rev().collect();
            unsafe { table.insert_keys_subset(keys, &rows, true) };
        }
        let rows: Vec<IdxSize> = (0..probe.len() as IdxSize).collect();
        let (mut build_rows, mut probe_rows) = (Vec::new(), Vec::new());
        let mut offset = 0;
        while offset < rows.len() {
            let limit = build_rows.len() as IdxSize + 50;
            offset += unsafe {
                table.probe_subset(
                    probe,
                    &rows[offset..],
                    &mut build_rows,
                    &mut probe_rows,
                    mark,
                    emit,
                    limit,
                )
            } as usize;
        }
        let mut unmarked = Vec::new();
        table.unmarked_keys(&mut unmarked, 0, IdxSize::MAX);
        ((build_rows, probe_rows), unmarked, table.num_keys())
    }

    #[test]
    fn links_no_frames_after_the_last_duplicate() {
        let build = [vec![Some(1), Some(1)], vec![None; 500], vec![Some(2)]];
        let build = build.map(|values| hash_keys(&values, true));
        let probe = hash_keys(&[Some(1), Some(2), Some(3), None], true);
        let dense = &mut DenseIdxTable::new(0, 10);
        let hash = &mut *single_key_idx_table(&DataType::Int32);
        assert_eq!(
            run(dense, &build, &probe, true, true),
            run(hash, &build, &probe, true, true),
        );
        assert_eq!(dense.next.len(), 2);
    }

    #[test]
    fn matches_the_hash_table() {
        // Unique keys, and keys with up to three rows spread over the frames.
        let unique: Vec<_> = (0..300).map(|i| Some(i * 7 % 300 - 100)).collect();
        let repeated: Vec<_> = (0..700)
            .map(|i| (i % 11 != 0).then_some(i * 13 % 250 - 100))
            .collect();
        let probe: Vec<_> = (-300..600).map(|i| (i % 17 != 0).then_some(i)).collect();
        for build in [unique, repeated] {
            for null_is_valid in [false, true] {
                let build: Vec<_> = build
                    .chunks(260)
                    .map(|c| hash_keys(c, null_is_valid))
                    .collect();
                let probe = hash_keys(&probe, null_is_valid);
                for (mark, emit) in [(false, false), (true, false), (false, true), (true, true)] {
                    let dense = &mut DenseIdxTable::new(-100, 300);
                    let hash = &mut *single_key_idx_table(&DataType::Int32);
                    assert_eq!(
                        run(dense, &build, &probe, mark, emit),
                        run(hash, &build, &probe, mark, emit),
                    );
                }
            }
        }
    }
}
