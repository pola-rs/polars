use std::hash::Hash;

use polars_arrow::array::Array;
use polars_core::prelude::*;
use polars_core::series::{BitRepr, IsSorted};
use polars_core::with_match_physical_float_polars_type;
use polars_utils::select::select_unpredictable;
use polars_utils::total_ord::{ToTotalOrd, TotalEq, TotalHash};

pub static RLE_VALUE_COLUMN_NAME: &str = "value";
pub static RLE_LENGTH_COLUMN_NAME: &str = "len";

/// Get the run-lengths of values.
pub fn rle_lengths(s: &Column, lengths: &mut Vec<IdxSize>) -> PolarsResult<()> {
    rle_lengths_impl::<false>(s, lengths)
}

/// Get the run-lengths of values that are parted: equal values are contiguous. Searches for the
/// end of a long run instead of reading each of its values, which is faster for few, long runs.
/// For values that are not parted the lengths are some partition of the values, not the runs.
pub fn rle_lengths_parted(s: &Column, lengths: &mut Vec<IdxSize>) -> PolarsResult<()> {
    rle_lengths_impl::<true>(s, lengths)
}

/// A function telling whether two rows of `s` are equal, nulls too, as the runs are.
fn row_eq(s: &Series) -> Box<dyn Fn(usize, usize) -> bool> {
    fn of<T>(ca: ChunkedArray<T>) -> Box<dyn Fn(usize, usize) -> bool>
    where
        T: PolarsDataType + 'static,
        for<'a> T::Physical<'a>: ToTotalOrd + Copy,
        for<'a> <T::Physical<'a> as ToTotalOrd>::TotalOrdItem: Eq,
    {
        // SAFETY: the rows are in bounds.
        Box::new(move |i, j| unsafe {
            ca.get_unchecked(i).map(|v| v.to_total_ord())
                == ca.get_unchecked(j).map(|v| v.to_total_ord())
        })
    }

    let phys = s.to_physical_repr();
    match phys.dtype() {
        DataType::Boolean => return of(phys.bool().unwrap().clone()),
        dt if dt.is_float() => {
            with_match_physical_float_polars_type!(dt, |$T| {
                let ca: &ChunkedArray<$T> = phys.as_ref().as_ref().as_ref();
                return of(ca.clone());
            })
        },
        dt if dt.is_numeric() => {
            use BitRepr as B;
            return match phys.bit_repr().unwrap() {
                B::U8(ca) => of(ca),
                B::U16(ca) => of(ca),
                B::U32(ca) => of(ca),
                B::U64(ca) => of(ca),
                #[cfg(feature = "dtype-u128")]
                B::U128(ca) => of(ca),
            };
        },
        DataType::String => return of(phys.str().unwrap().as_binary()),
        DataType::Binary => return of(phys.binary().unwrap().clone()),
        DataType::BinaryOffset => return of(phys.binary_offset().unwrap().clone()),
        _ => {},
    }
    let s = s.clone();
    Box::new(move |i, j| matches!((s.get(i), s.get(j)), (Ok(a), Ok(b)) if a == b))
}

/// Whether rows of `s`, which are parted, are mostly in runs of more than a few dozen: whether
/// most of the pairs of rows that far apart, sampled over `s`, are equal.
fn has_long_runs(s: &Series) -> bool {
    const PAIRS: usize = 16;
    const GAP: usize = 64;
    if s.len() <= 2 * GAP {
        return false;
    }
    let same = (0..PAIRS)
        .filter(|j| {
            let i = j * (s.len() - GAP) / PAIRS;
            matches!((s.get(i), s.get(i + GAP)), (Ok(a), Ok(b)) if a == b)
        })
        .count();
    same * 2 > PAIRS
}

/// The run lengths of rows where a run ends where it ends in `a` or in `b`, which have the same
/// number of rows.
fn merge_run_lengths(a: &[IdxSize], b: &[IdxSize], out: &mut Vec<IdxSize>) {
    out.clear();
    out.reserve(a.len().max(b.len()));
    let (mut i, mut j) = (0, 0);
    let (mut end_a, mut end_b) = (a[0], b[0]);
    let mut prev = 0;
    loop {
        let end = end_a.min(end_b);
        out.push(end - prev);
        prev = end;
        if end_a == end {
            i += 1;
            if i == a.len() {
                break;
            }
            end_a += a[i];
        }
        if end_b == end {
            j += 1;
            if j == b.len() {
                break;
            }
            end_b += b[j];
        }
    }
}

/// Run lengths of a struct that is parted as a whole, without outer nulls and with fields.
fn struct_lengths_parted(s: &Series, lengths: &mut Vec<IdxSize>) -> PolarsResult<()> {
    if has_long_runs(s) {
        // Search for the ends of the runs of rows, which are only parted as a whole, not by field.
        let eqs: Vec<_> = s.struct_()?.fields_as_series().iter().map(row_eq).collect();
        let mut pos = 0;
        while pos < s.len() {
            let end = first_past_run(pos, s.len(), |k| eqs.iter().all(|eq| eq(pos, k)));
            debug_assert!(end > pos, "row equality is not reflexive");
            // Progress even for an `eq` that is not reflexive.
            let end = end.max(pos + 1);
            lengths.push((end - pos) as IdxSize);
            pos = end;
        }
        return Ok(());
    }

    // A run ends where one of the fields has its run end. The buffers of the other fields' lengths
    // are kept per thread, and rotate with `lengths`, so that no unit allocates.
    thread_local! {
        static SCRATCH: std::cell::RefCell<(Vec<IdxSize>, Vec<IdxSize>)> = const {
            std::cell::RefCell::new((Vec::new(), Vec::new()))
        };
    }
    let (mut field_lengths, mut merged) = SCRATCH.with(|c| std::mem::take(&mut *c.borrow_mut()));
    let mut result = Ok(());
    for (i, field) in s.struct_()?.fields_as_series().into_iter().enumerate() {
        let field = field.into_column();
        if i == 0 {
            result = rle_lengths_impl::<false>(&field, lengths);
        } else {
            result = rle_lengths_impl::<false>(&field, &mut field_lengths);
            if result.is_ok() {
                merge_run_lengths(lengths, &field_lengths, &mut merged);
                std::mem::swap(lengths, &mut merged);
            }
        }
        if result.is_err() {
            break;
        }
    }
    SCRATCH.with(|c| *c.borrow_mut() = (field_lengths, merged));
    result
}

fn rle_lengths_impl<const PARTED: bool>(
    s: &Column,
    lengths: &mut Vec<IdxSize>,
) -> PolarsResult<()> {
    lengths.clear();
    if s.is_empty() {
        return Ok(());
    }
    if s.len() == 1 {
        lengths.push(1);
        return Ok(());
    }

    if let Some(sc) = s.as_scalar_column() {
        lengths.push(sc.len() as IdxSize);
        return Ok(());
    }

    // Only parted structs without outer nulls and with fields take the paths of their fields,
    // which ignore the outer validity. Otherwise the generic comparison below decides.
    if PARTED && let DataType::Struct(fields) = s.dtype() {
        let s = s.as_materialized_series();
        let outer_nulls = s.chunks().iter().any(|a| a.null_count() > 0);
        if !fields.is_empty() && !outer_nulls {
            return struct_lengths_parted(s, lengths);
        }
    }

    let s = s.as_materialized_series().to_physical_repr();
    match s.dtype() {
        DataType::Boolean => {
            let ca: &BooleanChunked = s.as_ref().as_ref().as_ref();
            rle_lengths_helper_ca_impl::<_, PARTED>(ca, lengths);
            return Ok(());
        },
        dt if dt.is_float() => {
            with_match_physical_float_polars_type!(dt, |$T| {
                let ca: &ChunkedArray<$T> = s.as_ref().as_ref().as_ref();
                rle_lengths_helper_ca_impl::<_, PARTED>(ca, lengths);
                return Ok(());
            })
        },
        dt if dt.is_numeric() => {
            use BitRepr as B;
            match s.bit_repr().unwrap() {
                B::U8(ca) => rle_lengths_helper_ca_impl::<_, PARTED>(&ca, lengths),
                B::U16(ca) => rle_lengths_helper_ca_impl::<_, PARTED>(&ca, lengths),
                B::U32(ca) => rle_lengths_helper_ca_impl::<_, PARTED>(&ca, lengths),
                B::U64(ca) => rle_lengths_helper_ca_impl::<_, PARTED>(&ca, lengths),
                #[cfg(feature = "dtype-u128")]
                B::U128(ca) => rle_lengths_helper_ca_impl::<_, PARTED>(&ca, lengths),
            }
            return Ok(());
        },
        DataType::String => {
            let ca: &StringChunked = s.as_ref().as_ref().as_ref();
            rle_lengths_helper_ca_impl::<_, PARTED>(&ca.as_binary(), lengths);
            return Ok(());
        },
        DataType::Binary => {
            let ca: &BinaryChunked = s.as_ref().as_ref().as_ref();
            rle_lengths_helper_ca_impl::<_, PARTED>(ca, lengths);
            return Ok(());
        },
        DataType::BinaryOffset => {
            let ca: &BinaryOffsetChunked = s.as_ref().as_ref().as_ref();
            rle_lengths_helper_ca_impl::<_, PARTED>(ca, lengths);
            return Ok(());
        },
        _ => {},
    }

    let (s1, s2) = (
        s.slice(Slice::head(s.len() - 1)),
        s.slice((1usize, s.len())),
    );
    let s_neq = s1.not_equal_missing(&s2)?;
    let n_runs = s_neq.sum().unwrap() + 1;

    lengths.reserve(n_runs as usize);
    lengths.push(1);

    assert!(!s_neq.has_nulls());
    for arr in s_neq.downcast_iter() {
        let mut values = arr.values().clone();
        while !values.is_empty() {
            // @NOTE: This `as IdxSize` is safe because it is less than or equal to a ChunkedArray
            // length.
            *lengths.last_mut().unwrap() += values.take_leading_zeros() as IdxSize;

            if !values.is_empty() {
                lengths.push(1);
                values.slice(1, values.len() - 1);
            }
        }
    }
    Ok(())
}

pub fn rle_lengths_helper_ca<'a, T>(ca: &'a ChunkedArray<T>, lengths: &mut Vec<IdxSize>)
where
    T: PolarsDataType,
    T::Physical<'a>: TotalHash + TotalEq + ToTotalOrd + Copy,
    <T::Physical<'a> as ToTotalOrd>::TotalOrdItem: Hash + Eq + Copy,
{
    rle_lengths_helper_ca_impl::<T, false>(ca, lengths)
}

/// The first row in `from..n` not in the run that rows before `from` are in, if the rows equal to
/// it are contiguous: `in_run(row)` holds for a prefix of `from..n`. Exponential, then binary search.
fn first_past_run(from: usize, n: usize, in_run: impl Fn(usize) -> bool) -> usize {
    let mut lo = from;
    let mut hi = n;
    let mut step = 1;
    loop {
        let probe = lo + step;
        if probe >= n {
            break;
        }
        if !in_run(probe) {
            hi = probe;
            break;
        }
        lo = probe + 1;
        step *= 2;
    }
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if in_run(mid) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    lo
}

/// The rows after which a run is searched for its end instead of read.
const PARTED_BLOCK: usize = 64;

fn rle_lengths_helper_ca_impl<'a, T, const PARTED: bool>(
    ca: &'a ChunkedArray<T>,
    lengths: &mut Vec<IdxSize>,
) where
    T: PolarsDataType,
    T::Physical<'a>: TotalHash + TotalEq + ToTotalOrd + Copy,
    <T::Physical<'a> as ToTotalOrd>::TotalOrdItem: Hash + Eq + Copy,
{
    lengths.clear();
    if ca.is_empty() {
        return;
    }

    unsafe {
        lengths.reserve(ca.len());

        if ca.has_nulls() {
            let mut prev = ca.get_unchecked(0).map(|v| v.to_total_ord());
            let mut out_idx = 0;
            let mut run_len = 0;
            for arr in ca.downcast_iter() {
                for val in arr.iter() {
                    let val = val.map(|v| v.to_total_ord());
                    let diff = val != prev;
                    run_len = 1 + select_unpredictable(diff, 0, run_len);
                    out_idx += diff as usize;
                    lengths.as_mut_ptr().add(out_idx).write(run_len);
                    prev = val;
                }
            }
            lengths.set_len(out_idx + 1);
        } else {
            let mut prev = ca.value_unchecked(0).to_total_ord();
            let mut out_idx = 0;
            let mut run_len = 0;
            for arr in ca.downcast_iter() {
                if !PARTED {
                    for val in arr.values_iter() {
                        let val = val.to_total_ord();
                        let diff = val != prev;
                        run_len = 1 + select_unpredictable(diff, 0, run_len);
                        out_idx += diff as usize;
                        lengths.as_mut_ptr().add(out_idx).write(run_len);
                        prev = val;
                    }
                    continue;
                }

                // Blocks of rows, read one by one. A block of one run is followed by a search
                // for the end of the run.
                let n = arr.len();
                let mut i = 0;
                while i < n {
                    let end = (i + PARTED_BLOCK).min(n);
                    let before = out_idx;
                    for k in i..end {
                        let val = arr.value_unchecked(k).to_total_ord();
                        let diff = val != prev;
                        run_len = 1 + select_unpredictable(diff, 0, run_len);
                        out_idx += diff as usize;
                        lengths.as_mut_ptr().add(out_idx).write(run_len);
                        prev = val;
                    }
                    let full = end - i == PARTED_BLOCK;
                    i = end;
                    if full && out_idx == before && i < n {
                        let lo =
                            first_past_run(i, n, |k| arr.value_unchecked(k).to_total_ord() == prev);
                        run_len += (lo - i) as IdxSize;
                        lengths.as_mut_ptr().add(out_idx).write(run_len);
                        i = lo;
                    }
                }
            }
            lengths.set_len(out_idx + 1);
        }
    }
}

/// Get the lengths of runs of identical values.
pub fn rle(s: &Column) -> PolarsResult<Column> {
    let mut lengths = Vec::new();
    rle_lengths(s, &mut lengths)?;

    let mut idxs = Vec::with_capacity(lengths.len());
    if !lengths.is_empty() {
        idxs.push(0);
        for length in &lengths[..lengths.len() - 1] {
            idxs.push(*idxs.last().unwrap() + length);
        }
    }

    let vals = s
        .take_slice(&idxs)
        .unwrap()
        .with_name(PlSmallStr::from_static(RLE_VALUE_COLUMN_NAME));
    let outvals = vec![
        Series::from_vec(PlSmallStr::from_static(RLE_LENGTH_COLUMN_NAME), lengths).into(),
        vals,
    ];
    Ok(StructChunked::from_columns(s.name().clone(), idxs.len(), &outvals)?.into_column())
}

/// Similar to `rle`, but maps values to run IDs.
pub fn rle_id(s: &Column) -> PolarsResult<Column> {
    if s.is_empty() {
        return Ok(Column::new_empty(s.name().clone(), &IDX_DTYPE));
    }

    let (s1, s2) = (
        s.slice(Slice::head(s.len() - 1)),
        s.slice((1usize, s.len())),
    );
    let s_neq = s1
        .as_materialized_series()
        .not_equal_missing(s2.as_materialized_series())?;

    let mut out = Vec::<IdxSize>::with_capacity(s.len());
    let mut last = 0;
    out.push(last); // Run numbers start at zero
    assert_eq!(s_neq.null_count(), 0);
    for a in s_neq.downcast_iter() {
        for aa in a.values_iter() {
            last += aa as IdxSize;
            out.push(last);
        }
    }
    Ok(IdxCa::from_vec(s.name().clone(), out)
        .with_sorted_flag(IsSorted::Ascending)
        .into_column())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs of the given lengths, around the block after which a run is searched for its end.
    const RUN_LENGTHS: [usize; 12] = [1, 2, 63, 64, 65, 66, 1, 127, 128, 129, 1000, 1];

    fn check(column: &Column) {
        let (mut parted, mut general) = (Vec::new(), Vec::new());
        rle_lengths_parted(column, &mut parted).unwrap();
        rle_lengths(column, &mut general).unwrap();
        assert_eq!(parted, general);
    }

    /// A struct, whose runs are the runs of its fields together, also for its fields in several
    /// chunks, and a slice of it.
    fn check_struct(s: &Series) {
        let mut chunked = s.clone();
        chunked.append(&s.slice((0i64, 5usize))).unwrap();
        for s in [s.clone(), s.slice((3i64, 500usize)), chunked] {
            check(&s.into_column());
        }
    }

    /// `values` repeated by `RUN_LENGTHS` in both orders of the runs, in one chunk and in chunks
    /// of every size that cuts runs at different offsets.
    fn check_runs<T: Clone>(values: &[T], build: impl Fn(Vec<T>) -> Series) {
        for rev in [false, true] {
            let mut lens = RUN_LENGTHS.to_vec();
            if rev {
                lens.reverse();
            }
            let flat: Vec<T> = lens
                .iter()
                .zip(values.iter().cycle())
                .flat_map(|(n, v)| std::iter::repeat_n(v.clone(), *n))
                .collect();
            check(&build(flat.clone()).into_column());
            for chunk_size in [1, 7, 64, 100, 129] {
                let mut s = build(flat[..chunk_size.min(flat.len())].to_vec());
                for c in flat[chunk_size.min(flat.len())..].chunks(chunk_size) {
                    s.append(&build(c.to_vec())).unwrap();
                }
                assert!(chunk_size >= flat.len() || s.n_chunks() > 1);
                check(&s.into_column());
            }
        }
    }

    #[test]
    fn rle_lengths_parted_matches_rle_lengths() {
        check_runs(&[5i32, -1, 7, 3, 2, 9], |v| Series::new("a".into(), v));
        check_runs(&[1.5f64, f64::NAN, -0.0, 0.0, 2.0, f64::NAN], |v| {
            Series::new("a".into(), v)
        });
        check_runs(&["a", "bb", "", "ccc", "d", "e"], |v| {
            Series::new("a".into(), v)
        });
        check_runs(&[true, false, true], |v| Series::new("a".into(), v));
        // The runs of a struct are those of its fields together.
        for rev in [false, true] {
            let mut lens = RUN_LENGTHS.to_vec();
            if rev {
                lens.reverse();
            }
            let a: Vec<i32> = lens
                .iter()
                .enumerate()
                .flat_map(|(i, n)| std::iter::repeat_n(i as i32 / 2, *n))
                .collect();
            let b: Vec<&str> = lens
                .iter()
                .enumerate()
                .flat_map(|(i, n)| std::iter::repeat_n(if i % 3 == 0 { "x" } else { "yy" }, *n))
                .collect();
            let fields = [Series::new("a".into(), a), Series::new("b".into(), b)];
            let s = StructChunked::from_series("s".into(), fields[0].len(), fields.iter())
                .unwrap()
                .into_series();
            check_struct(&s);
        }
        // Short runs, where fields are parted only together.
        let a: Vec<i32> = (0..700).map(|i| i / 3).collect();
        let b: Vec<&str> = (0..700).map(|i| ["x", "yy", "x"][(i / 3) % 3]).collect();
        let fields = [Series::new("a".into(), a), Series::new("b".into(), b)];
        let s = StructChunked::from_series("s".into(), fields[0].len(), fields.iter())
            .unwrap()
            .into_series();
        check_struct(&s);
        // One run, and one value.
        check(&Series::new("a".into(), vec![1i64; 1000]).into_column());
        check(&Series::new("a".into(), vec![1i64]).into_column());
    }
}
