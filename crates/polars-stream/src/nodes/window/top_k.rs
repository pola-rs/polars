use std::sync::Arc;

use polars_arrow::array::Array;
use polars_core::prelude::row_encode::_get_rows_encoded_arr;
use polars_core::prelude::*;
use polars_expr::groups::{Grouper, new_hash_grouper};
use polars_expr::hash_keys::KeyEncoder;
use polars_plan::plans::{TopKMethod, WindowTopK};
use polars_utils::IdxSize;
use polars_utils::aliases::PlRandomState;

/// The number of rows after which the filter is checked to drop enough rows.
const CHECK_ROWS: usize = if cfg!(debug_assertions) { 256 } else { 1 << 17 };
/// The number of these checks that are skipped first, as the first rows of a partition are kept.
const SKIPPED_CHECKS: usize = 1;
/// The filter is not worth its cost if fewer than one in this many rows are dropped.
const MIN_DROPPED_RATIO: usize = 16;
/// The filter is not worth its cost if it needs room for more order keys than this.
const MAX_KEPT_KEYS: usize = if cfg!(debug_assertions) { 512 } else { 1 << 17 };

/// An order-preserving prefix of the row encoding of the order key. Smaller prefixes are of
/// smaller keys.
type KeyPrefix = u128;
const PREFIX_BYTES: usize = size_of::<KeyPrefix>();
/// Not smaller than any prefix. Rows with this prefix are always kept.
const NO_KEY: KeyPrefix = KeyPrefix::MAX;

/// Finds rows that are not among the first `k` rows of their partition, given the rows before
/// them in the same pipeline.
pub struct TopKFilter {
    top_k: WindowTopK,
    partition_by: Vec<PlSmallStr>,
    key_encoder: KeyEncoder,
    random_state: PlRandomState,
    grouper: Box<dyn Grouper>,
    /// The `k` smallest order keys of each partition seen so far, sorted, with [`NO_KEY`] for
    /// keys that are missing. Distinct with [`TopKMethod::DenseRank`].
    smallest: Vec<KeyPrefix>,
    subset: Vec<IdxSize>,
    groups: Vec<IdxSize>,
    rows_since_check: usize,
    dropped_since_check: usize,
    num_checks: usize,
    is_worthwhile: bool,
}

impl TopKFilter {
    pub fn new(top_k: WindowTopK, partition_by: Vec<PlSmallStr>, key_schema: Arc<Schema>) -> Self {
        let key_encoder = KeyEncoder::new(key_schema, true, &[]);
        Self {
            top_k,
            partition_by,
            random_state: PlRandomState::default(),
            grouper: new_hash_grouper(&key_encoder),
            key_encoder,
            smallest: Vec::new(),
            subset: Vec::new(),
            groups: Vec::new(),
            rows_since_check: 0,
            dropped_since_check: 0,
            num_checks: 0,
            is_worthwhile: true,
        }
    }

    /// Whether the filter is expected to save more work than it costs.
    pub fn is_worthwhile(&self) -> bool {
        self.is_worthwhile
    }

    /// The rows of `df` that may be among the first `k` rows of their partition, `None` if that
    /// is every row.
    pub fn rows_to_keep(&mut self, df: &DataFrame) -> PolarsResult<Option<IdxCa>> {
        let height = df.height();
        let keys = df.select(self.partition_by.iter().cloned())?;
        let keys = self
            .key_encoder
            .hash_keys(&keys, self.random_state.clone(), true);
        self.subset
            .extend(self.subset.len() as IdxSize..height as IdxSize);
        self.groups.clear();
        // SAFETY: the subset is in bounds.
        unsafe {
            self.grouper
                .insert_keys_subset(&keys, &self.subset[..height], Some(&mut self.groups))
        };
        let num_keys = self.grouper.num_groups() as usize * self.top_k.k as usize;
        if num_keys > MAX_KEPT_KEYS {
            self.is_worthwhile = false;
            return Ok(None);
        }
        self.smallest.resize(num_keys, NO_KEY);

        let mut keep = Vec::with_capacity(height);
        if self.top_k.order_by.is_empty() {
            self.filter_rows((0..height).map(|_| Some((0, true))), &mut keep);
        } else {
            let order_by = self
                .top_k
                .order_by
                .iter()
                .map(|name| df.column(name).cloned())
                .collect::<PolarsResult<Vec<_>>>()?;
            let skip_nulls = self.top_k.method != TopKMethod::RowNumber;
            let rows = _get_rows_encoded_arr(
                &order_by,
                &self.top_k.descending,
                &self.top_k.nulls_last,
                skip_nulls,
            )?;
            if rows.null_count() == 0 {
                let prefixes = rows.values_iter().map(|row| Some(key_prefix(row)));
                self.filter_rows(prefixes, &mut keep);
            } else {
                let prefixes = rows.iter().map(|row| row.map(key_prefix));
                self.filter_rows(prefixes, &mut keep);
            }
        }

        let num_dropped = height - keep.len();
        self.check_dropped(height, num_dropped);
        Ok((num_dropped > 0).then(|| IdxCa::from_vec(PlSmallStr::EMPTY, keep)))
    }

    /// Adds the rows to keep to `keep`. `rows` has the order key of each row, and whether its
    /// prefix is the whole key. A row without a key is kept.
    fn filter_rows(
        &mut self,
        rows: impl Iterator<Item = Option<(KeyPrefix, bool)>>,
        keep: &mut Vec<IdxSize>,
    ) {
        let k = self.top_k.k as usize;
        let drop_ties = self.top_k.method == TopKMethod::RowNumber;
        let distinct = self.top_k.method == TopKMethod::DenseRank;
        for (row, (key, group)) in rows.zip(&self.groups).enumerate() {
            let Some((key, is_whole_key)) = key else {
                keep.push(row as IdxSize);
                continue;
            };
            let start = *group as usize * k;
            let smallest = &mut self.smallest[start..start + k];
            let bound = smallest[k - 1];
            if key > bound || (key == bound && key != NO_KEY && drop_ties && is_whole_key) {
                continue;
            }
            keep.push(row as IdxSize);
            if key == bound {
                continue;
            }

            let pos = smallest.partition_point(|other| *other <= key);
            if distinct && pos > 0 && smallest[pos - 1] == key {
                continue;
            }
            let last = match bound {
                NO_KEY => smallest.partition_point(|other| *other != NO_KEY),
                _ => k - 1,
            };
            smallest.copy_within(pos..last, pos + 1);
            smallest[pos] = key;
        }
    }

    fn check_dropped(&mut self, num_rows: usize, num_dropped: usize) {
        self.rows_since_check += num_rows;
        self.dropped_since_check += num_dropped;
        if self.rows_since_check >= CHECK_ROWS {
            self.is_worthwhile = self.num_checks < SKIPPED_CHECKS
                || self.dropped_since_check >= self.rows_since_check / MIN_DROPPED_RATIO;
            self.num_checks += 1;
            self.rows_since_check = 0;
            self.dropped_since_check = 0;
        }
    }
}

/// The prefix of an encoded row, and whether it is the whole row. No encoded row is a prefix of
/// another one, so equal prefixes are of equal rows if one of them is whole.
fn key_prefix(row: &[u8]) -> (KeyPrefix, bool) {
    let prefix = match row.first_chunk::<PREFIX_BYTES>() {
        Some(prefix) => *prefix,
        None => {
            let mut prefix = [0; PREFIX_BYTES];
            prefix[..row.len()].copy_from_slice(row);
            prefix
        },
    };
    (KeyPrefix::from_be_bytes(prefix), row.len() <= PREFIX_BYTES)
}
