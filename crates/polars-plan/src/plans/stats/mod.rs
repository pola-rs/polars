//! Plan-time statistics.
//!
//! [`ScanStats`] is what a scan leaf resolves at plan time. [`node_stats`]
//! estimates the same shape for any node of the IR, and [`subplan_cost`] sums that
//! over a whole subtree.

#[cfg(feature = "asof_join")]
mod asof_memory;
mod cost;
mod dataset;
mod node;
mod value_range;

use std::sync::Arc;

#[cfg(feature = "asof_join")]
pub use asof_memory::asof_join_sorts_inputs;
pub(crate) use cost::subplan_cost;
pub(crate) use dataset::{counts, dataset_scan_stats, sum_if_all_known};
pub use node::{
    NodeStats, composite_key_domain, join_cardinality, key_domain, node_stats, unique_side_rows,
};
pub(crate) use node::{SharedKeyColumns, StatsCache, node_stats_with_cache, sliced};
use polars_core::prelude::Scalar;
#[allow(clippy::disallowed_types)]
use polars_utils::aliases::PlHashMap;
use polars_utils::pl_str::PlSmallStr;
pub(crate) use value_range::row_group_span;
pub use value_range::{column_row_group_starts, column_value_range};

use crate::plans::IR;

/// Relative error for an estimate that carries no better information.
pub(crate) const DEFAULT_REL_ERR: f32 = 0.5;

/// A cardinality: a count that may be unknown, guaranteed, or estimated.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum Card {
    #[default]
    Unknown,
    /// Guaranteed by the source, e.g. a parquet footer or an Iceberg manifest.
    Exact(u64),
    /// Derived. `rel_err` is a rough 1-sigma relative error.
    Approx { value: u64, rel_err: f32 },
}

impl Card {
    /// An estimate with the default relative error.
    pub fn approx(value: u64) -> Self {
        Card::Approx {
            value,
            rel_err: DEFAULT_REL_ERR,
        }
    }

    /// The value, exact or estimated.
    pub fn value(self) -> Option<u64> {
        match self {
            Card::Unknown => None,
            Card::Exact(v) | Card::Approx { value: v, .. } => Some(v),
        }
    }

    /// The value, only when it is known to within `max_rel_err`.
    pub fn confident(self, max_rel_err: f32) -> Option<u64> {
        match self {
            Card::Unknown => None,
            Card::Exact(v) => Some(v),
            Card::Approx { value, rel_err } => (rel_err <= max_rel_err).then_some(value),
        }
    }

    /// Turn a guarantee into an estimate.
    pub fn demote(self, rel_err: f32) -> Self {
        match self {
            Card::Unknown => Card::Unknown,
            Card::Exact(value) => Card::Approx { value, rel_err },
            Card::Approx { value, rel_err: e } => Card::Approx {
                value,
                rel_err: e.max(rel_err),
            },
        }
    }

    /// [`Card::demote`] with the default relative error.
    pub fn demote_default(self) -> Self {
        self.demote(DEFAULT_REL_ERR)
    }

    fn rel_err(self) -> f32 {
        match self {
            Card::Unknown => f32::INFINITY,
            Card::Exact(_) => 0.0,
            Card::Approx { rel_err, .. } => rel_err,
        }
    }

    /// Combine two counts with `f`, keeping the lower confidence.
    fn combine(self, other: Self, f: impl FnOnce(u64, u64) -> u64) -> Self {
        match (self, other) {
            (Card::Exact(l), Card::Exact(r)) => Card::Exact(f(l, r)),
            (l, r) => match (l.value(), r.value()) {
                (Some(lv), Some(rv)) => Card::Approx {
                    value: f(lv, rv),
                    rel_err: l.rel_err().max(r.rel_err()),
                },
                _ => Card::Unknown,
            },
        }
    }

    /// Apply `f` to the value, keeping the confidence.
    pub fn map(self, f: impl FnOnce(u64) -> u64) -> Self {
        match self {
            Card::Unknown => Card::Unknown,
            Card::Exact(v) => Card::Exact(f(v)),
            Card::Approx { value, rel_err } => Card::Approx {
                value: f(value),
                rel_err,
            },
        }
    }
}

/// Statistics for one column, keyed on the output column name, i.e. after column
/// mapping.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct ScanColumnStats {
    /// Number of distinct values.
    pub distinct: Card,
    pub null_count: Card,
    /// Average width of one value in the source, in bytes.
    pub avg_byte_width: Option<f32>,
    /// Inclusive value range of an integer column, folded over the chunks that were
    /// read. When a large scan was sampled, it is widened by the mean gap between
    /// the samples and is an estimate.
    #[cfg_attr(feature = "serde", serde(default))]
    pub int_range: Option<(i128, i128)>,
    /// Values far outside `int_range` may exist. This happens when it misses sources
    /// whose statistics were not read, or comes from a single sampled row group. It also
    /// happens when some files lack the column and a column mapping fills it in with a
    /// default value.
    #[cfg_attr(feature = "serde", serde(default))]
    pub int_range_partial: bool,
    /// The statistics each sampled row group records of this column (bounds, counts
    /// and sizes), present only when `POLARS_SCAN_CHUNK_STATISTICS` is enabled.
    #[cfg_attr(feature = "serde", serde(skip))]
    #[cfg_attr(feature = "dsl-schema", schemars(skip))]
    /// One entry per sampled row group, ordered by source file, and by row group within a
    /// file.
    pub sampled_row_groups: Option<Arc<[RowGroupStats]>>,
    /// The mean number of integers from the smallest to the largest value of a row
    /// group. It is far below the size of `int_range` when the values are clustered.
    /// Only known if the statistics cover every source.
    #[cfg_attr(feature = "serde", serde(skip))]
    #[cfg_attr(feature = "dsl-schema", schemars(skip))]
    pub row_group_span: Option<u64>,
    /// Present if the values are in clusters, one per row group.
    #[cfg_attr(feature = "serde", serde(skip))]
    #[cfg_attr(feature = "dsl-schema", schemars(skip))]
    pub row_group_starts: Option<Arc<RowGroupStarts>>,
    /// `int_range` was folded over sampled chunks and widened, so it is an estimate.
    /// Missing in older serialized plans, which are read as sampled.
    #[cfg_attr(feature = "serde", serde(default = "default_true"))]
    pub int_range_sampled: bool,
}

/// The row groups of a scan, for an integer column without nulls whose values never go
/// below the largest value of an earlier row group.
#[derive(Debug, PartialEq)]
pub struct RowGroupStarts {
    /// The smallest values of the row groups, ascending and without duplicates.
    pub starts: Vec<i128>,
    /// The largest value of the last row group.
    pub end: i128,
    /// The most rows from one start to the next.
    pub max_rows: u64,
}

/// How many bytes one stored value of a parquet column takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueWidth {
    /// Every value takes this many bytes, e.g. 4 for INT32 and 8 for INT64.
    Fixed(u32),
    /// Booleans, which are stored as bits.
    Bits,
    /// Byte arrays, whose values differ in length.
    Variable,
}

/// The statistics of one parquet column in one row group.
#[derive(Clone, Debug, PartialEq)]
pub struct RowGroupStats {
    /// The index of the scan source, i.e. the file, that holds the row group.
    pub source: usize,
    pub rows: u64,
    pub null_count: Option<u64>,
    /// The number of distinct values, as read from the row group's statistics. Most
    /// writers don't write this.
    pub distinct_count: Option<u64>,
    /// How the column chunk stores its values, which writers choose differently for
    /// some types, e.g. a decimal as INT32 or as a fixed-length byte array.
    pub value_width: ValueWidth,
    /// The size in bytes of the column chunk once decompressed.
    pub uncompressed_size: u64,
    /// The size in bytes of the column chunk's dictionary page as stored on disk
    /// (compressed), if it has one.
    pub dictionary_page_size: Option<u64>,
    /// Whether some data pages aren't dictionary-encoded although the chunk has a
    /// dictionary page. Arrow and parquet-mr switch to plain encoding once the
    /// dictionary grows too large, so the dictionary then holds only part of the values.
    /// `None` when the writer doesn't record page encodings; Polars doesn't.
    pub dictionary_fallback: Option<bool>,
    /// Combined length in bytes of all string or binary values in the column chunk.
    /// Every occurrence counts, but nulls don't. `None` for other column types, or
    /// when the writer didn't write size statistics. Arrow, parquet-rs, parquet-java
    /// and Polars write them by default.
    pub unencoded_byte_array_size: Option<u64>,
    /// The minimum and maximum value, typed as the column, or as its values for a
    /// categorical column. `None` when the row group doesn't record both exactly, or
    /// they can't be converted to that type.
    pub bounds: Option<(Scalar, Scalar)>,
}

impl ScanColumnStats {
    /// Values the column could hold, from its integer range.
    pub fn int_domain(&self) -> Option<f64> {
        let (min, max) = self.int_range?;
        (max >= min).then(|| range_width(min, max))
    }
}

/// Values in `min..=max`. The count can exceed `i128`, e.g. for a 128-bit decimal.
pub(crate) fn range_width(min: i128, max: i128) -> f64 {
    max.checked_sub(min)
        .and_then(|width| width.checked_add(1))
        .map_or(max as f64 - min as f64 + 1.0, |width| width as f64)
}

#[cfg(feature = "serde")]
fn default_true() -> bool {
    true
}

// We don't index
#[allow(clippy::disallowed_types)]
pub type ScanColumnStatsMap = PlHashMap<PlSmallStr, ScanColumnStats>;

/// Plan-time statistics for a scan.
///
/// Derivative: takes no part in plan equality or hashing.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct ScanStats {
    #[cfg_attr(feature = "serde", serde(default))]
    pub rows: Card,
    #[cfg_attr(feature = "serde", serde(default))]
    #[cfg_attr(
        feature = "dsl-schema",
        schemars(with = "Option<Vec<(PlSmallStr, ScanColumnStats)>>")
    )]
    columns: Option<Arc<ScanColumnStatsMap>>,
}

impl ScanStats {
    pub fn unknown() -> Self {
        Self::default()
    }

    pub fn new(rows: Card) -> Self {
        ScanStats {
            rows,
            columns: None,
        }
    }

    pub fn exact_rows(rows: u64) -> Self {
        Self::new(Card::Exact(rows))
    }

    pub fn approx_rows(rows: u64) -> Self {
        Self::new(Card::approx(rows))
    }

    pub fn with_columns(mut self, columns: ScanColumnStatsMap) -> Self {
        self.columns = (!columns.is_empty()).then(|| Arc::new(columns));
        self
    }

    /// Drops the statistics of the columns `names`.
    pub(crate) fn exclude_columns<'a>(&mut self, names: impl Iterator<Item = &'a PlSmallStr>) {
        if let Some(columns) = &mut self.columns {
            for name in names {
                if columns.contains_key(name) {
                    Arc::make_mut(columns).remove(name);
                }
            }
        }
    }

    pub fn column(&self, name: &str) -> Option<&ScanColumnStats> {
        self.columns.as_ref()?.get(name)
    }

    /// Narrows the statistics to the sources that remain after some of the scan's
    /// `n_sources` are dropped, e.g. by a predicate. `surviving` lists the indices of the
    /// remaining sources, which become sources 0, 1, and so on. The row count is scaled by
    /// the share of sources kept, and the sampled row groups of the dropped sources are
    /// dropped. A column whose sampled row groups all belonged to dropped sources keeps
    /// `Some` of an empty list (no sampled row groups in the kept sources), distinct from
    /// `None` (none were kept). The other statistics of a column, such as its null count,
    /// still cover every source.
    pub fn gather_sources(&mut self, n_sources: usize, surviving: impl Iterator<Item = usize>) {
        let mut new_index = vec![None; n_sources];
        let mut kept = 0;
        for (new, old) in surviving.enumerate() {
            new_index[old] = Some(new);
            kept += 1;
        }
        self.rows = self
            .rows
            .map(|rows| {
                rows.div_ceil(n_sources.max(1) as u64)
                    .saturating_mul(kept as u64)
            })
            .demote_default();
        let Some(columns) = self.columns.as_mut() else {
            return;
        };
        if columns.values().all(|c| c.sampled_row_groups.is_none()) {
            return;
        }
        for column in Arc::make_mut(columns).values_mut() {
            let Some(row_groups) = &column.sampled_row_groups else {
                continue;
            };
            let kept: Vec<RowGroupStats> = row_groups
                .iter()
                .filter_map(|rg| {
                    let source = new_index.get(rg.source).copied().flatten()?;
                    Some(RowGroupStats {
                        source,
                        ..rg.clone()
                    })
                })
                .collect();
            column.sampled_row_groups = Some(kept.into());
        }
    }

    /// Drops the statistics of the sampled row groups, whose source indices no longer hold
    /// once the scan's sources are replaced.
    pub(crate) fn drop_row_groups(&mut self) {
        let Some(columns) = self.columns.as_mut() else {
            return;
        };
        for column in Arc::make_mut(columns).values_mut() {
            column.sampled_row_groups = None;
            column.row_group_starts = None;
        }
    }

    /// Adds the statistics read from parquet footers, `footer`, to those taken from a
    /// table's metadata. A column without statistics takes those of the footers. A
    /// column with statistics keeps its null count and integer range, which cover
    /// every file, and takes the footers' distinct count, byte width and row groups,
    /// which the metadata doesn't hold.
    pub(crate) fn with_footer_columns(mut self, footer: ScanColumnStatsMap) -> Self {
        if footer.is_empty() {
            return self;
        }
        let mut columns = self
            .columns
            .take()
            .map(Arc::unwrap_or_clone)
            .unwrap_or_default();
        for (name, from_footer) in footer {
            match columns.get_mut(&name) {
                Some(column) => {
                    column.distinct = from_footer.distinct;
                    column.avg_byte_width = from_footer.avg_byte_width;
                    column.sampled_row_groups = from_footer.sampled_row_groups;
                    column.row_group_span = from_footer.row_group_span;
                },
                None => {
                    columns.insert(name, from_footer);
                },
            }
        }
        self.with_columns(columns)
    }

    /// Statistics of one scan that reads the sources of `parts` one after another. A column
    /// keeps statistics only if every part has them.
    pub(crate) fn concat(parts: &[&Self]) -> Self {
        let rows = parts
            .iter()
            .map(|s| s.rows)
            .reduce(|l, r| l.combine(r, u64::saturating_add))
            .unwrap_or_default();

        let Some(maps) = parts
            .iter()
            .map(|s| s.columns.as_deref())
            .collect::<Option<Vec<_>>>()
        else {
            return Self::new(rows);
        };

        let columns =
            maps[0]
                .iter()
                .filter_map(|(name, first)| {
                    // Only the first part's sampled row groups are kept. Their source
                    // indices still hold, as the concatenated sources start with the first
                    // part's.
                    let mut out = first.clone();
                    if parts.len() > 1 {
                        out.row_group_starts = None;
                    }
                    let mut width_rows = parts[0].rows.value().unwrap_or(0) as f64;
                    for (map, part) in maps.iter().zip(parts).skip(1) {
                        let col = map.get(name)?;
                        let part_rows = part.rows.value().unwrap_or(0) as f64;
                        out.distinct = out.distinct.combine(col.distinct, u64::max);
                        out.null_count =
                            out.null_count.combine(col.null_count, u64::saturating_add);
                        out.avg_byte_width =
                            out.avg_byte_width.zip(col.avg_byte_width).map(|(l, r)| {
                                let total = width_rows + part_rows;
                                if total == 0.0 {
                                    (l + r) / 2.0
                                } else {
                                    ((l as f64 * width_rows + r as f64 * part_rows) / total) as f32
                                }
                            });
                        out.int_range = out.int_range.zip(col.int_range).map(
                            |((l_min, l_max), (r_min, r_max))| (l_min.min(r_min), l_max.max(r_max)),
                        );
                        out.row_group_span = out
                            .row_group_span
                            .zip(col.row_group_span)
                            .map(|(l, r)| l.max(r));
                        out.int_range_partial |= col.int_range_partial;
                        out.int_range_sampled |= col.int_range_sampled;
                        width_rows += part_rows;
                    }
                    Some((name.clone(), out))
                })
                .collect();

        Self::new(rows).with_columns(columns)
    }
}

/// Row count of a leaf node.
pub fn leaf_row_count(ir: &IR) -> Card {
    match ir {
        IR::Scan { file_info, .. } => file_info.stats.rows,
        IR::DataFrameScan { df, .. } => Card::Exact(df.height() as u64),
        _ => Card::Unknown,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn int_domain_beyond_i128() {
        let max = 10i128.pow(38) - 1;
        let stats = ScanColumnStats {
            int_range: Some((-max, max)),
            ..Default::default()
        };
        assert_eq!(stats.int_domain(), Some(2e38));
    }

    /// `a` has statistics from the table's metadata, which keep their null count and
    /// range and gain the footers' distinct count. `b` has only footer statistics.
    #[test]
    fn footer_columns_fill_metadata() {
        let from_metadata = ScanColumnStats {
            null_count: Card::Exact(5),
            int_range: Some((0, 99)),
            ..Default::default()
        };
        let from_footer = ScanColumnStats {
            distinct: Card::approx(40),
            null_count: Card::Unknown,
            int_range: Some((10, 50)),
            int_range_partial: true,
            ..Default::default()
        };
        let metadata = [("a".into(), from_metadata)].into_iter().collect();
        let footer = [("a".into(), from_footer.clone()), ("b".into(), from_footer)];

        let stats = ScanStats::exact_rows(100)
            .with_columns(metadata)
            .with_footer_columns(footer.into_iter().collect());
        let a = stats.column("a").unwrap();
        assert_eq!(a.null_count, Card::Exact(5));
        assert_eq!(a.int_range, Some((0, 99)));
        assert_eq!(a.distinct, Card::approx(40));
        assert_eq!(stats.column("b").unwrap().int_range, Some((10, 50)));
    }

    /// Dropping sources drops the statistics of their row groups and renumbers those of
    /// the others.
    #[test]
    fn gather_sources_keeps_survivors() {
        let row_group = |source| RowGroupStats {
            source,
            rows: 10,
            null_count: Some(0),
            distinct_count: None,
            value_width: ValueWidth::Fixed(8),
            uncompressed_size: 80,
            dictionary_page_size: None,
            dictionary_fallback: None,
            unencoded_byte_array_size: None,
            bounds: None,
        };
        let column = ScanColumnStats {
            sampled_row_groups: Some([0, 0, 1, 2].map(row_group).into()),
            ..Default::default()
        };
        let mut stats =
            ScanStats::exact_rows(40).with_columns([("a".into(), column)].into_iter().collect());

        stats.gather_sources(3, [0, 2].into_iter());
        assert_eq!(stats.rows, Card::approx(28));
        let row_groups = stats.column("a").unwrap().sampled_row_groups.as_deref();
        let sources: Vec<_> = row_groups.unwrap().iter().map(|rg| rg.source).collect();
        assert_eq!(sources, [0, 0, 1]);
    }
}
