//! The row order of a single Parquet file, from its footer alone.
//!
//! Two sources, in order:
//! 1. The `polars:sortedness` entry (see [`FileSortedness`]), trusted only for a file written by a
//!    Polars that owns it (marked in `created_by`) and whose row count the entry repeats: other
//!    tools, and older Polars, copy the key-value metadata of a file through a read, sort and
//!    write.
//! 2. `sorting_columns` stated by every row group, together with row-group statistics that
//!    ascend (or descend, as the sort does) across row groups. A row group's `sorting_columns`
//!    only describe the rows of that row group.
//!
//! Row-group statistics alone give no order within a row group, so they give nothing here.
//!
//! The metadata is trusted as written (no runtime check): see the decision on foreign sort
//! metadata. Only the metadata of the footer is used, never the data.

use std::cmp::Ordering;

use polars_parquet::parquet::metadata::{
    ColumnOrder, FileMetadata, FooterSortedness, SortOrder, StatOrder, get_sort_order,
};
use polars_parquet::parquet::schema::types::PhysicalType;
use polars_parquet::parquet::statistics::Statistics;
use polars_parquet::write::{FileSortedness, SortedColumn, SortingColumn};

/// The facts the footer of a file states about the order of its rows, by column name. `None` if
/// it states nothing. Every fact is inferred from the file, not stated by the user. Computed
/// once per footer.
///
/// A footer pruned to some columns (`FileMetadata::pruned`) has no `created_by` and no
/// `sorting_columns`, so it states nothing: its leaf indices are not those of the file.
pub fn footer_sortedness(md: &FileMetadata) -> Option<&FooterSortedness> {
    md.sortedness_with(|md| {
        let (sortedness, orders) = match from_polars_entry(md) {
            Some(s) => (s, None),
            None => {
                let (s, orders) = from_sorting_columns(md)?;
                (s, Some(orders))
            },
        };
        (!sortedness.is_empty()).then_some(FooterSortedness { sortedness, orders })
    })
}

/// Was the file written by a Polars that owns the `polars:sortedness` entry? Older Polars
/// writers copy the entry of the user's metadata and write a `created_by` without the marker.
fn written_by_sortedness_writer(md: &FileMetadata) -> bool {
    md.created_by.as_deref().is_some_and(|c| {
        c.starts_with("Polars")
            && c.split_whitespace()
                .any(|word| word == polars_parquet::write::SORTEDNESS_WRITER_MARKER)
    })
}

fn from_polars_entry(md: &FileMetadata) -> Option<FileSortedness> {
    if !written_by_sortedness_writer(md) {
        return None;
    }
    let entry = md
        .key_value_metadata()
        .as_ref()?
        .iter()
        .find(|kv| kv.key == polars_parquet::write::SORTEDNESS_KEY)?;
    let sortedness = FileSortedness::from_json(entry.value.as_deref()?)?;
    (sortedness.rows == md.num_rows as u64).then_some(sortedness)
}

/// A value of a column to compare across row groups.
#[derive(PartialEq, Eq, PartialOrd, Ord)]
enum Bound {
    Int(i128),
    Bytes(Vec<u8>),
}

/// What a row group says about one column.
struct Chunk {
    /// Number of nulls, or `None` if unknown (then no order is claimed).
    nulls: Option<usize>,
    num_rows: usize,
    /// The minimum and maximum of the values, `None` when all are null.
    bounds: Option<(Bound, Bound)>,
}

fn chunk(md: &FileMetadata, rg: usize, leaf: usize) -> Option<Chunk> {
    let rg = &md.row_groups[rg];
    let cc = rg.parquet_columns().get(leaf)?;
    let num_rows = rg.num_rows();
    let nulls = usize::try_from(cc.null_count()?).ok()?;
    if nulls > num_rows {
        return None;
    }
    if nulls == num_rows {
        return Some(Chunk {
            nulls: Some(nulls),
            num_rows,
            bounds: None,
        });
    }
    let primitive = &cc.descriptor().descriptor.primitive_type;
    // Min and max of the type's own order, for types whose order we compare exactly.
    let type_order = get_sort_order(
        &primitive.logical_type,
        &primitive.converted_type,
        &primitive.physical_type,
    );
    let defined = matches!(md.column_order(leaf), ColumnOrder::TypeDefinedOrder(_));
    let stats = cc.statistics(&md.footer_buf)?.ok()?;
    let bounds = match (stats, type_order) {
        (Statistics::Int32(s), SortOrder::Signed) => (s.min_value? as i128, s.max_value? as i128),
        // Without a stated column order the legacy statistics may use the signed order.
        (Statistics::Int32(s), SortOrder::Unsigned) if defined => {
            (s.min_value? as u32 as i128, s.max_value? as u32 as i128)
        },
        (Statistics::Int64(s), SortOrder::Signed) => (s.min_value? as i128, s.max_value? as i128),
        (Statistics::Int64(s), SortOrder::Unsigned) if defined => {
            (s.min_value? as u64 as i128, s.max_value? as u64 as i128)
        },
        (Statistics::Boolean(s), _) => (s.min_value? as i128, s.max_value? as i128),
        (Statistics::Binary(s), SortOrder::Unsigned)
            if defined && primitive.physical_type == PhysicalType::ByteArray =>
        {
            return Some(Chunk {
                nulls: Some(nulls),
                num_rows,
                bounds: Some((Bound::Bytes(s.min_value?), Bound::Bytes(s.max_value?))),
            });
        },
        _ => return None,
    };
    Some(Chunk {
        nulls: Some(nulls),
        num_rows,
        bounds: Some((Bound::Int(bounds.0), Bound::Int(bounds.1))),
    })
}

fn same_sorting_column(a: &SortingColumn, b: &SortingColumn) -> bool {
    a.column_idx == b.column_idx && a.descending == b.descending && a.nulls_first == b.nulls_first
}

/// How the statistics of a column order its values, if we compare them exactly.
fn stat_order(md: &FileMetadata, leaf: usize) -> Option<StatOrder> {
    let primitive = &md
        .schema_descr
        .columns()
        .get(leaf)?
        .descriptor
        .primitive_type;
    let sort_order = get_sort_order(
        &primitive.logical_type,
        &primitive.converted_type,
        &primitive.physical_type,
    );
    // Without a stated column order the legacy statistics may use the signed order.
    let defined = matches!(md.column_order(leaf), ColumnOrder::TypeDefinedOrder(_));
    match (primitive.physical_type, sort_order) {
        (PhysicalType::Int32 | PhysicalType::Int64, SortOrder::Signed) => Some(StatOrder::Signed),
        (PhysicalType::Int32 | PhysicalType::Int64, SortOrder::Unsigned) if defined => {
            Some(StatOrder::Unsigned)
        },
        (PhysicalType::Boolean, _) => Some(StatOrder::Boolean),
        (PhysicalType::ByteArray, SortOrder::Unsigned) if defined => Some(StatOrder::Bytes),
        _ => None,
    }
}

fn from_sorting_columns(md: &FileMetadata) -> Option<(FileSortedness, Vec<StatOrder>)> {
    let row_groups = &md.row_groups;
    let mut columns: Vec<SortingColumn> = row_groups.first()?.sorting_columns()?.to_vec();
    // The prefix every row group states.
    for rg in &row_groups[1..] {
        let sorting = rg.sorting_columns()?;
        let n = columns
            .iter()
            .zip(sorting)
            .take_while(|(a, b)| same_sorting_column(a, b))
            .count();
        columns.truncate(n);
    }
    // Only flat columns with comparable statistics. Each column once.
    let mut chunks: Vec<Vec<Chunk>> = Vec::new();
    let mut names = Vec::new();
    let mut orders = Vec::new();
    for sc in &columns {
        let leaf = usize::try_from(sc.column_idx).ok()?;
        let Some(descr) = md.schema_descr.columns().get(leaf) else {
            break;
        };
        // A flat column: no repetition (a legacy two-level list is a top-level primitive too).
        let flat = descr.path_in_schema.len() == 1
            && descr.descriptor.max_rep_level == 0
            && descr.descriptor.max_def_level <= 1;
        if !flat || names.contains(&descr.path_in_schema[0]) {
            break;
        }
        let Some(order) = stat_order(md, leaf) else {
            break;
        };
        let Some(col_chunks) = (0..row_groups.len())
            .map(|rg| chunk(md, rg, leaf))
            .collect::<Option<Vec<_>>>()
        else {
            break;
        };
        // Nulls of the later columns are ordered within the runs of the earlier ones, which
        // statistics can't tell across row groups: only the first column may have nulls.
        let has_nulls = col_chunks.iter().any(|c| c.nulls != Some(0));
        if has_nulls && !chunks.is_empty() {
            break;
        }
        names.push(descr.path_in_schema[0].clone());
        orders.push(order);
        chunks.push(col_chunks);
    }
    columns.truncate(chunks.len());

    // Nulls of the first column sit at the start (or the end) of the file: no row group has
    // nulls after (before) one with values.
    if let Some(first) = columns.first() {
        let c = &chunks[0];
        let ordered = |seq: &mut dyn Iterator<Item = &Chunk>| {
            let mut seen_values = false;
            for ch in seq {
                if ch.nulls != Some(0) && seen_values {
                    return false;
                }
                seen_values |= ch.nulls != Some(ch.num_rows);
            }
            true
        };
        let ok = if first.nulls_first {
            ordered(&mut c.iter())
        } else {
            ordered(&mut c.iter().rev())
        };
        if !ok {
            return None;
        }
        // A null run over several row groups ties the first column across their boundaries,
        // which only the later columns could settle, and `row_groups_follow` skips all-null row
        // groups: claim the first column alone.
        if c.iter().filter(|ch| ch.nulls != Some(0)).count() > 1 {
            columns.truncate(1);
            chunks.truncate(1);
            names.truncate(1);
            orders.truncate(1);
        }
    }

    // The longest prefix for which each row group ends before the next starts, in the sort's
    // order. A shorter prefix is implied by a longer one.
    let n = (1..=columns.len())
        .rev()
        .find(|&n| row_groups_follow(&columns[..n], &chunks[..n], row_groups.len()))?;

    let sorted = (0..n)
        .map(|i| SortedColumn {
            column: names[i].to_string(),
            descending: columns[i].descending,
            nulls_first: columns[i].nulls_first,
        })
        .collect();
    orders.truncate(n);
    let facts = FileSortedness {
        rows: md.num_rows as u64,
        sorted,
        constant: Vec::new(),
        parted: Vec::new(),
    };
    Some((facts, orders))
}

/// Do the rows of every row group sort before those of the next ones, by the first columns
/// lexicographically? Each column is compared by the bounds of the whole row group: a tie is
/// only settled by the next column, whose bounds then must not overlap either.
fn row_groups_follow(
    columns: &[SortingColumn],
    chunks: &[Vec<Chunk>],
    n_row_groups: usize,
) -> bool {
    // Row groups without values (all nulls, or empty) don't take part in the chain.
    let with_values: Vec<usize> = (0..n_row_groups)
        .filter(|&i| chunks[0][i].bounds.is_some())
        .collect();
    with_values.windows(2).all(|w| {
        let (prev, next) = (w[0], w[1]);
        for (sc, col) in columns.iter().zip(chunks) {
            let (Some((pmin, pmax)), Some((nmin, nmax))) = (&col[prev].bounds, &col[next].bounds)
            else {
                return false;
            };
            // The sort order of the boundary: the end of `prev` against the start of `next`.
            let ord = if sc.descending {
                nmax.cmp(pmin)
            } else {
                pmax.cmp(nmin)
            };
            match ord {
                Ordering::Less => return true,
                Ordering::Equal => {},
                Ordering::Greater => return false,
            }
        }
        // Equal on every listed column.
        true
    })
}
