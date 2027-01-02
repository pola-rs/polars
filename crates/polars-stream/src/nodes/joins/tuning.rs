use std::str::FromStr;

use polars_utils::IdxSize;

use super::utils::{hash_table_alloc_bytes, reserved_keys, table_bytes};
use crate::hash_shuffle::frame_with_keys::FrameWithKeys;
use crate::hash_shuffle::split::unhashed_validity;

/// The largest share of the memory grant pool held by one join. Tables up to this size are kept
/// in memory.
const DEFAULT_MAX_GRANT_FRACTION: f64 = 2.0 / 3.0;
/// The smallest frame worth storing for one partition from one pipeline, in bytes.
const MIN_STORED_FRAME_BYTES: u64 = 256 * 1024;
/// The most partitions chosen without forcing, unless that is fewer than two per pipeline.
const MAX_PARTITIONS: u64 = 1024;
/// In-memory build sides up to these sizes get one table instead of one per pipeline. Building it
/// takes little time, and ordered probes then don't switch between tables within a morsel.
const DEFAULT_SINGLE_TABLE_MAX_ROWS: u64 = 1 << 16;
const SINGLE_TABLE_MAX_BYTES: u64 = 4 << 20;

fn budget() -> u64 {
    polars_config::config().ooc_memory_budget_bytes()
}

fn env_var<T: FromStr>(name: &str) -> Option<T> {
    let v = std::env::var(name).ok()?;
    let parsed = v
        .parse()
        .unwrap_or_else(|_| panic!("invalid value for {name}: {v}"));
    Some(parsed)
}

/// What is known about the build side once it is received.
#[derive(Default)]
pub struct BuildStats {
    pub rows: u64,
    /// The rows with a null key, unless nulls are valid keys.
    pub null_rows: u64,
    /// The estimated memory of the payload and keys of all rows, in bytes.
    pub bytes: u64,
    /// The estimated memory of the keys of all rows, in bytes.
    pub key_bytes: u64,
    pub estimated_keys: u64,
    /// The size of a slot of the hash tables, in bytes.
    pub slot_bytes: usize,
}

impl BuildStats {
    /// Adds the rows and bytes of a build frame.
    pub fn add_frame(&mut self, frame: &FrameWithKeys) {
        self.rows += frame.keys.len() as u64;
        self.null_rows += unhashed_validity(&frame.keys).map_or(0, |v| v.unset_bits()) as u64;
        self.bytes += frame.estimated_size() as u64;
        self.key_bytes += frame.keys.estimated_size() as u64;
    }

    /// Adds the row and byte counts of `other`.
    pub fn add(&mut self, other: &BuildStats) {
        self.rows += other.rows;
        self.null_rows += other.null_rows;
        self.bytes += other.bytes;
        self.key_bytes += other.key_bytes;
    }

    /// The estimated keys in each of `num_tables` hash partitions. Keys are spread evenly,
    /// whatever the number of rows of each.
    pub fn keys_per_table(&self, num_tables: usize) -> u64 {
        self.estimated_keys / num_tables as u64
    }

    /// The estimated keys in one of `num_partitions` hash partitions, which has `rows` rows: an
    /// even share, or more if the other partitions have too few rows for the other keys.
    pub fn partition_keys(&self, num_partitions: usize, rows: u64) -> u64 {
        let share = self.estimated_keys.div_ceil(num_partitions as u64);
        let other_rows = self.table_rows(false).saturating_sub(rows);
        let min_keys = self.estimated_keys.saturating_sub(other_rows);
        share.max(min_keys).min(rows)
    }

    /// The estimated memory of the payload and keys of `rows` rows, in bytes.
    pub fn row_bytes(&self, rows: u64) -> u64 {
        (self.bytes as f64 * rows as f64 / self.rows.max(1) as f64) as u64
    }

    /// The estimated memory of `rows` rows in a table, in bytes, without the distinct keys.
    pub fn table_row_bytes(&self, rows: u64) -> u64 {
        self.row_bytes(rows) + rows * size_of::<IdxSize>() as u64
    }

    /// The memory of the slots that a table for `keys` keys starts with, in bytes.
    pub fn slots_bytes(&self, keys: u64) -> u64 {
        hash_table_alloc_bytes(reserved_keys(keys as usize), self.slot_bytes) as u64
    }

    /// The estimated memory of `num_tables` tables for `keys` keys in all and `table_keys` keys
    /// each, without the rows, in bytes.
    fn keys_bytes(&self, keys: u64, table_keys: u64, num_tables: u64) -> u64 {
        let key_width = self.key_bytes as f64 / self.rows.max(1) as f64;
        let key_bytes = table_bytes(keys as f64, key_width, 0.0, 0.0) as u64;
        key_bytes.max(num_tables * self.slots_bytes(table_keys))
    }

    /// The estimated memory of a table of `keys` keys, without the rows, in bytes.
    pub fn key_table_bytes(&self, keys: u64) -> u64 {
        self.keys_bytes(keys, keys, 1)
    }

    /// The estimated memory of a table of `keys` keys and `rows` rows whose payload and keys take
    /// `bytes` bytes, in bytes.
    pub fn table_bytes(&self, keys: u64, rows: u64, bytes: u64) -> u64 {
        self.key_table_bytes(keys) + bytes + rows * size_of::<IdxSize>() as u64
    }

    /// The estimated memory of all tables, in bytes, if the rows are split over `num_tables`
    /// tables. The rows with a null key are in a table only if `with_null_rows`.
    pub fn all_tables_bytes(&self, with_null_rows: bool, num_tables: usize) -> u64 {
        let rows = self.table_rows(with_null_rows);
        self.all_key_tables_bytes(num_tables) + self.table_row_bytes(rows)
    }

    /// As `all_tables_bytes`, for tables of only the distinct keys, without null keys.
    pub fn all_key_tables_bytes(&self, num_tables: usize) -> u64 {
        let table_keys = self.keys_per_table(num_tables);
        self.keys_bytes(self.estimated_keys, table_keys, num_tables as u64)
    }

    /// The rows in all tables. The rows with a null key are in a table only if `with_null_rows`.
    pub fn table_rows(&self, with_null_rows: bool) -> u64 {
        if with_null_rows {
            self.rows
        } else {
            self.rows - self.null_rows
        }
    }
}

/// Tuning knobs of the join nodes, read from the environment at node construction so that each
/// query sees the current values.
pub struct JoinTuning {
    /// Forces the size of a batch of build frames.
    batch_bytes: Option<usize>,
    /// Forces the number of partitions, and storing partitions.
    num_partitions: Option<usize>,
    /// Forces the number of partitions kept in memory when partitions are stored.
    in_memory_partitions: Option<usize>,
    /// The most rows of an in-memory build side with one table.
    single_table_max_rows: u64,
    /// The largest share of the memory grant pool held by one join.
    pub max_grant_fraction: f64,
}

impl JoinTuning {
    pub fn from_env() -> Self {
        Self {
            batch_bytes: env_var("POLARS_JOIN_BATCH_BYTES"),
            num_partitions: env_var::<usize>("POLARS_JOIN_NUM_PARTITIONS").map(|n| n.max(1)),
            in_memory_partitions: env_var("POLARS_JOIN_IN_MEMORY_PARTITIONS"),
            single_table_max_rows: env_var("POLARS_JOIN_SINGLE_TABLE_MAX_ROWS")
                .unwrap_or(DEFAULT_SINGLE_TABLE_MAX_ROWS),
            max_grant_fraction: env_var("POLARS_JOIN_MEMORY_GRANT_FRACTION")
                .unwrap_or(DEFAULT_MAX_GRANT_FRACTION)
                .clamp(0.0, 1.0),
        }
    }

    /// Whether the number of partitions is set, so that hash tables must be used.
    #[cfg(feature = "semi_anti_join")]
    pub fn forces_partitions(&self) -> bool {
        self.num_partitions.is_some()
    }

    /// The size of the build frames loaded together: an eighth of the memory budget.
    pub fn batch_bytes(&self) -> usize {
        self.batch_bytes
            .unwrap_or_else(|| usize::try_from(budget() / 8).unwrap_or(usize::MAX))
    }

    /// The largest memory grant, in bytes. Tables up to this size are kept in memory.
    pub fn max_grant_bytes(&self) -> u64 {
        let pool_bytes = polars_config::config().ooc_memory_grant_budget_bytes();
        (pool_bytes as f64 * self.max_grant_fraction).round() as u64
    }

    /// The number of tables of a build side kept in memory, with `table_rows` rows in
    /// `table_bytes` bytes: one if it is small, else one per pipeline.
    pub fn num_in_memory_tables(
        &self,
        table_rows: u64,
        table_bytes: u64,
        num_pipelines: usize,
    ) -> usize {
        if table_rows <= self.single_table_max_rows && table_bytes <= SINGLE_TABLE_MAX_BYTES {
            1
        } else {
            num_pipelines
        }
    }

    /// The number of partitions to store the build side in, or `None` to build every table in
    /// memory: when the tables fit in the grant taken. Stored, the partitions are a multiple of
    /// `num_pipelines`, and each pipeline writes frames of at least `MIN_STORED_FRAME_BYTES` for
    /// every partition into a quarter of the budget. Within that limit, the tables of any
    /// `2 * num_pipelines` partitions aim to fit in half the memory budget. They can take up to
    /// twice that, as the rounding of hash table sizes depends on the number of partitions.
    pub fn num_partitions(
        &self,
        table_bytes: u64,
        grant_bytes: u64,
        num_pipelines: usize,
    ) -> Option<usize> {
        if let Some(n) = self.num_partitions {
            return Some(n);
        }
        if table_bytes <= grant_bytes {
            return None;
        }

        let t = num_pipelines.max(1) as u64;
        let n_memory = (2 * t)
            .saturating_mul(table_bytes)
            .div_ceil((budget() / 2).max(1));
        let max_partitions = MAX_PARTITIONS.min(budget() / 4 / (t * MIN_STORED_FRAME_BYTES));
        let n_cap = (max_partitions / t * t).max(2 * t);
        let n = n_memory.div_ceil(t).saturating_mul(t).clamp(2 * t, n_cap);
        Some(usize::try_from(n).unwrap())
    }

    /// The number of stored partitions whose tables are kept in memory, given the estimated sizes
    /// of their tables from small to large: as many as fit in the grant.
    pub fn num_in_memory_partitions(&self, table_bytes: &[u64], grant_bytes: u64) -> usize {
        if let Some(n) = self.in_memory_partitions {
            return n.min(table_bytes.len());
        }
        let mut total = 0;
        table_bytes
            .iter()
            .take_while(|bytes| {
                total += **bytes;
                total <= grant_bytes
            })
            .count()
    }

    /// The most bytes a pipeline writes into a frame of one of `num_stored` stored partitions,
    /// so that the frames being written take at most a quarter of the memory budget.
    pub fn writer_frame_bytes(&self, num_pipelines: usize, num_stored: usize) -> usize {
        let writers = (num_pipelines * num_stored).max(1) as u64;
        usize::try_from(budget() / 4 / writers).unwrap_or(usize::MAX)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_bytes_cover_slots_and_rows_with_null_keys() {
        let (key_rows, estimated_keys) = (24_000, 15_000);
        for null_rows in [0, 1_000_000] {
            let rows = key_rows + null_rows;
            let stats = BuildStats {
                rows,
                null_rows,
                bytes: rows * 12,
                key_bytes: rows * 8,
                estimated_keys,
                slot_bytes: 16,
            };
            let row_bytes = key_rows * (12 + size_of::<IdxSize>() as u64);
            for num_tables in [1, 3, 4, 12] {
                let table_keys = stats.keys_per_table(num_tables);
                let slots_bytes = num_tables as u64 * stats.slots_bytes(table_keys);
                assert!(stats.all_tables_bytes(false, num_tables) >= slots_bytes + row_bytes);
            }
            // 5000 keys and a quarter more take 8192 slots.
            assert_eq!(stats.partition_keys(3, 8000), 5000);
            assert_eq!(stats.slots_bytes(5000), 8192 * 17);
        }
    }

    #[test]
    fn keys_per_table_do_not_add_slots() {
        let stats = BuildStats {
            estimated_keys: 22_941,
            slot_bytes: 16,
            ..Default::default()
        };
        // One key more in each table would take 16384 slots.
        assert_eq!(stats.slots_bytes(stats.keys_per_table(4)), 8192 * 17);
        assert_eq!(stats.slots_bytes(stats.keys_per_table(4) + 1), 16_384 * 17);
    }

    #[test]
    fn partition_keys_are_an_even_share_within_the_rows() {
        let stats = |rows, estimated_keys| BuildStats {
            rows,
            estimated_keys,
            ..Default::default()
        };
        assert_eq!(stats(2000, 80).partition_keys(4, 1000), 20);
        assert_eq!(stats(2000, 80).partition_keys(4, 10), 10);
        assert_eq!(stats(20, 1).partition_keys(4, 10), 1);
        assert_eq!(stats(2000, 80).partition_keys(4, 0), 0);
        // All rows have a key of their own.
        assert_eq!(
            [1, 2].map(|rows| stats(3, 3).partition_keys(2, rows)),
            [1, 2]
        );
        assert_eq!(
            [1, 5].map(|rows| stats(6, 6).partition_keys(2, rows)),
            [1, 5]
        );
    }

    #[test]
    fn one_wide_key_is_counted_once() {
        let stats = BuildStats {
            rows: 10,
            bytes: 6_000_000,
            key_bytes: 6_000_000,
            estimated_keys: 1,
            slot_bytes: 16,
            ..Default::default()
        };
        assert!((600_000..700_000).contains(&stats.all_key_tables_bytes(4)));
    }
}
