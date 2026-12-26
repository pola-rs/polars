//! Per-group kernels for slice groups, working on borrowed values and validity.
//!
//! Slicing a `ChunkedArray` per group clones `Arc`s and allocates, which dominates for small
//! groups and contends between threads. These take `&[T]` and a [`BitMask`] view instead, and
//! give the same results as the `ChunkedArray` aggregations on the same rows.

use std::num::NonZeroUsize;

use num_traits::AsPrimitive;
use polars_arrow::bitmap::bitmask::BitMask;
use polars_compute::float_sum::FloatSum;
use polars_compute::moment::{VarState, var_masked};
use polars_compute::sum::WrappingSum;
use polars_utils::arg_min_max::ArgMinMax;
use polars_utils::float16::pf16;
use polars_utils::min_max::{MaxIgnoreNan, MinIgnoreNan, MinMax, MinMaxPolicy};

use crate::prelude::*;

/// The values and (if any nulls) validity of each chunk of an array, to take groups from.
pub(super) struct SliceInput<'a, T> {
    /// Non-empty chunks: `(start row, values, validity)`.
    chunks: Vec<(usize, &'a [T], Validity<'a>)>,
    len: usize,
}

/// The rows of a group: borrowed from one chunk, or the parts of it in several chunks.
///
/// A group crossing chunks is never copied; the kernels below aggregate each part and merge.
pub(super) enum Group<'a, T> {
    One(&'a [T], Validity<'a>),
    Multi {
        input: &'a SliceInput<'a, T>,
        /// The chunk of the first row.
        ci: usize,
        start: usize,
        end: usize,
    },
}

/// A mask view with a cached valid count when it is cheap to retain.
#[derive(Clone, Copy)]
pub(super) enum Validity<'a> {
    AllValid,
    AllNull,
    Masked {
        mask: BitMask<'a>,
        valid_count: Option<NonZeroUsize>,
    },
}

impl<'a> Validity<'a> {
    fn mask_if_has_values(self) -> Option<Option<BitMask<'a>>> {
        match self {
            Self::AllValid => Some(None),
            Self::AllNull => None,
            Self::Masked { mask, .. } => Some(Some(mask)),
        }
    }

    fn valid_count(self, len: usize) -> usize {
        match self {
            Self::AllValid => len,
            Self::AllNull => 0,
            Self::Masked { mask, valid_count } => {
                valid_count.map_or_else(|| mask.set_bits(), NonZeroUsize::get)
            },
        }
    }

    fn sliced(self, offset: usize, len: usize) -> Self {
        let Self::Masked { mask, valid_count } = self else {
            return self;
        };
        let end = offset + len;
        let excluded = mask.len() - len;
        // Like Bitmap::slice, reuse the cached count for near-full slices.
        // Count only the discarded edges so repeated slices can skip all-null ranges.
        let valid_count = if let Some(count) = valid_count
            && excluded <= (mask.len() / 5).max(32).min(len)
        {
            let mut count = count.get();
            if offset != 0 {
                count -= mask.sliced(0, offset).set_bits();
            }
            if end != mask.len() {
                count -= mask.sliced(end, mask.len() - end).set_bits();
            }
            let Some(count) = NonZeroUsize::new(count) else {
                return Self::AllNull;
            };
            Some(count)
        } else {
            None
        };
        Self::Masked {
            mask: mask.sliced(offset, len),
            valid_count,
        }
    }
}

/// The parts of a group within each chunk: `(start within the group, values, validity)`.
pub(super) struct Parts<'a, T> {
    input: &'a SliceInput<'a, T>,
    ci: usize,
    pos: usize,
    start: usize,
    end: usize,
}

impl<'a, T> Iterator for Parts<'a, T> {
    type Item = (usize, &'a [T], Validity<'a>);

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        if self.pos >= self.end {
            return None;
        }
        let (c_start, vals, validity) = self.input.chunks[self.ci];
        let off = self.pos - c_start;
        let n = (self.end - self.pos).min(vals.len() - off);
        let out = (
            self.pos - self.start,
            &vals[off..off + n],
            validity.sliced(off, n),
        );
        self.pos += n;
        self.ci += 1;
        Some(out)
    }
}

impl<'a, T> Group<'a, T> {
    #[inline]
    pub(super) fn len(&self) -> usize {
        match self {
            Group::One(v, _) => v.len(),
            Group::Multi { start, end, .. } => end - start,
        }
    }

    /// The parts of the group in each chunk, in order.
    fn parts(&self) -> Parts<'a, T> {
        match *self {
            Group::One(..) => unreachable!("only for groups crossing chunks"),
            Group::Multi {
                input,
                ci,
                start,
                end,
            } => Parts {
                input,
                ci,
                pos: start,
                start,
                end,
            },
        }
    }
}

impl<'a, T: NumericNative> SliceInput<'a, T> {
    pub(super) fn new<K: PolarsNumericType<Native = T>>(ca: &'a ChunkedArray<K>) -> Self {
        let mut start = 0;
        let mut chunks = Vec::with_capacity(ca.chunks().len());
        for arr in ca.downcast_iter().filter(|a| !a.is_empty()) {
            let null_count = arr.null_count();
            let validity = match null_count {
                0 => Validity::AllValid,
                n if n == arr.len() => Validity::AllNull,
                n => Validity::Masked {
                    mask: BitMask::from_bitmap(arr.validity().unwrap()),
                    valid_count: NonZeroUsize::new(arr.len() - n),
                },
            };
            chunks.push((start, arr.values().as_slice(), validity));
            start += arr.len();
        }
        Self { chunks, len: start }
    }

    /// The rows of the group; out-of-range groups are clamped like `slice`.
    ///
    /// Groups within a chunk are borrowed; one crossing chunks is split into its parts.
    #[inline]
    pub(super) fn group(&self, [first, len]: [IdxSize; 2]) -> Group<'_, T> {
        let start = (first as usize).min(self.len);
        let end = (first as usize).saturating_add(len as usize).min(self.len);
        if start == end {
            return Group::One(&[], Validity::AllValid);
        }
        let ci = self.chunks.partition_point(|c| c.0 <= start) - 1;
        let (c_start, vals, validity) = self.chunks[ci];
        let (off, n) = (start - c_start, end - start);
        if off + n <= vals.len() {
            return Group::One(&vals[off..off + n], validity.sliced(off, n));
        }
        Group::Multi {
            input: self,
            ci,
            start,
            end,
        }
    }
}

/// The only value of a group of one, if valid.
#[inline]
pub(super) fn single<T: Copy>(group: &Group<'_, T>) -> Option<T> {
    match group {
        Group::One(vals, validity) => {
            debug_assert_eq!(vals.len(), 1);
            match validity.mask_if_has_values()? {
                Some(mask) if !mask.get(0) => None,
                _ => Some(vals[0]),
            }
        },
        Group::Multi { .. } => unreachable!("a group of one is in one chunk"),
    }
}

fn sum_part<T: NumericNative>(vals: &[T], validity: Validity<'_>) -> T {
    let Some(mask) = validity.mask_if_has_values() else {
        return T::default();
    };
    if T::is_float() {
        // SAFETY: the types are checked, so these are no-op conversions.
        unsafe {
            if T::is_f16() {
                let v = std::mem::transmute::<&[T], &[pf16]>(vals);
                let s: pf16 = float_sum::<pf16, f32>(v, mask).as_();
                std::mem::transmute_copy::<pf16, T>(&s)
            } else if T::is_f32() {
                let v = std::mem::transmute::<&[T], &[f32]>(vals);
                let s = float_sum::<f32, f32>(v, mask);
                std::mem::transmute_copy::<f32, T>(&s)
            } else if T::is_f64() {
                let v = std::mem::transmute::<&[T], &[f64]>(vals);
                let s = float_sum::<f64, f64>(v, mask);
                std::mem::transmute_copy::<f64, T>(&s)
            } else {
                unreachable!("only supported float types are f16, f32 and f64");
            }
        }
    } else {
        match mask {
            Some(m) => <T as WrappingSum>::wrapping_sum_with_validity(vals, &m),
            None => <T as WrappingSum>::wrapping_sum(vals),
        }
    }
}

fn float_sum<T, F>(vals: &[T], mask: Option<BitMask<'_>>) -> F
where
    T: FloatSum<F>,
{
    match mask {
        Some(m) => T::sum_with_mask(vals, m),
        None => T::sum(vals),
    }
}

/// The mean of the valid values, `None` if there are none.
fn mean_part<T: NumericNative>(vals: &[T], validity: Validity<'_>) -> Option<f64> {
    let mask = validity.mask_if_has_values()?;
    let count = validity.valid_count(vals.len());
    if count == 0 {
        return None;
    }
    Some(float_sum::<T, f64>(vals, mask) / count as f64)
}

fn min_part<T: NumericNative>(vals: &[T], validity: Validity<'_>) -> Option<T> {
    T::min_ignore_nan_masked(vals, validity.mask_if_has_values()?)
}

fn max_part<T: NumericNative>(vals: &[T], validity: Validity<'_>) -> Option<T> {
    T::max_ignore_nan_masked(vals, validity.mask_if_has_values()?)
}

fn var_part<T: NumericNative + AsPrimitive<f64>>(
    vals: &[T],
    validity: Validity<'_>,
    ddof: u8,
) -> Option<f64> {
    var_masked(vals, validity.mask_if_has_values()?).finalize(ddof)
}

/// The position of the first minimum of the valid values (NaN skipped unless all are NaN),
/// `None` if there are none. Same as `arg_min_numeric` on the group of an unsorted array.
fn arg_min_part<T: NumericNative>(vals: &[T], validity: Validity<'_>) -> Option<usize>
where
    for<'b> &'b [T]: ArgMinMax,
{
    match validity.mask_if_has_values()? {
        Some(m) => {
            let (bytes, offset, _) = m.inner();
            vals.argmin_masked(bytes, offset)
        },
        None => Some(vals.argmin()),
    }
}

/// The position of the first maximum of the valid values; see [`arg_min`].
fn arg_max_part<T: NumericNative>(vals: &[T], validity: Validity<'_>) -> Option<usize>
where
    for<'b> &'b [T]: ArgMinMax,
{
    match validity.mask_if_has_values()? {
        Some(m) => {
            let (bytes, offset, _) = m.inner();
            vals.argmax_masked(bytes, offset)
        },
        None => Some(vals.argmax()),
    }
}

/// The sum of the group: the sums of its parts, added like `ChunkAgg::sum` adds those of chunks.
pub(super) fn sum<T: NumericNative>(group: &Group<'_, T>) -> T {
    match group {
        Group::One(vals, validity) => sum_part(vals, *validity),
        Group::Multi { .. } => group.parts().fold(T::zero(), |acc, (_, vals, validity)| {
            let s = sum_part(vals, validity);
            if T::is_float() {
                acc + s
            } else {
                <T as WrappingSum>::wrapping_sum(&[acc, s])
            }
        }),
    }
}

/// The mean of the valid values, `None` if there are none.
pub(super) fn mean<T: NumericNative>(group: &Group<'_, T>) -> Option<f64> {
    match group {
        Group::One(vals, validity) => mean_part(vals, *validity),
        Group::Multi { .. } => {
            let (mut sum, mut count) = (0.0, 0usize);
            for (_, vals, validity) in group.parts() {
                let Some(mask) = validity.mask_if_has_values() else {
                    continue;
                };
                let part_count = validity.valid_count(vals.len());
                if part_count > 0 {
                    count += part_count;
                    sum += float_sum::<T, f64>(vals, mask);
                }
            }
            (count > 0).then(|| sum / count as f64)
        },
    }
}

/// Parts merge like `ChunkAgg::min`: `MinMax::min_ignore_nan` (`f64::min`, so -0.0 beats 0.0).
pub(super) fn min<T: NumericNative>(group: &Group<'_, T>) -> Option<T> {
    match group {
        Group::One(vals, validity) => min_part(vals, *validity),
        Group::Multi { .. } => group.parts().fold(None, |acc, (_, vals, validity)| {
            match (acc, min_part(vals, validity)) {
                (Some(a), Some(b)) => Some(MinMax::min_ignore_nan(a, b)),
                (a, b) => a.or(b),
            }
        }),
    }
}

pub(super) fn max<T: NumericNative>(group: &Group<'_, T>) -> Option<T> {
    match group {
        Group::One(vals, validity) => max_part(vals, *validity),
        Group::Multi { .. } => group.parts().fold(None, |acc, (_, vals, validity)| {
            match (acc, max_part(vals, validity)) {
                (Some(a), Some(b)) => Some(MinMax::max_ignore_nan(a, b)),
                (a, b) => a.or(b),
            }
        }),
    }
}

/// The variance of the group, with the parts' states combined like `ChunkVar` does for chunks.
pub(super) fn var<T: NumericNative + AsPrimitive<f64>>(
    group: &Group<'_, T>,
    ddof: u8,
) -> Option<f64> {
    match group {
        Group::One(vals, validity) => var_part(vals, *validity, ddof),
        Group::Multi { .. } => {
            let mut state = VarState::default();
            for (_, vals, validity) in group.parts() {
                if let Some(mask) = validity.mask_if_has_values() {
                    state.combine(&var_masked(vals, mask));
                }
            }
            state.finalize(ddof)
        },
    }
}

/// The position of the first minimum of the valid values (NaN skipped unless all are NaN),
/// `None` if there are none. The earlier part wins ties, as in `arg_min_numeric_chunked`.
pub(super) fn arg_min<T: NumericNative>(group: &Group<'_, T>) -> Option<usize>
where
    for<'b> &'b [T]: ArgMinMax,
{
    match group {
        Group::One(vals, validity) => arg_min_part(vals, *validity),
        Group::Multi { .. } => {
            let mut best: Option<(usize, T)> = None;
            for (off, vals, validity) in group.parts() {
                if let Some(i) = arg_min_part(vals, validity) {
                    let v = vals[i];
                    if best.is_none_or(|(_, b)| MinIgnoreNan::is_better(&v, &b)) {
                        best = Some((off + i, v));
                    }
                }
            }
            best.map(|(i, _)| i)
        },
    }
}

/// The position of the first maximum of the valid values; see [`arg_min`].
pub(super) fn arg_max<T: NumericNative>(group: &Group<'_, T>) -> Option<usize>
where
    for<'b> &'b [T]: ArgMinMax,
{
    match group {
        Group::One(vals, validity) => arg_max_part(vals, *validity),
        Group::Multi { .. } => {
            let mut best: Option<(usize, T)> = None;
            for (off, vals, validity) in group.parts() {
                if let Some(i) = arg_max_part(vals, validity) {
                    let v = vals[i];
                    if best.is_none_or(|(_, b)| MaxIgnoreNan::is_better(&v, &b)) {
                        best = Some((off + i, v));
                    }
                }
            }
            best.map(|(i, _)| i)
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_full_slices_retain_validity_counts() {
        let ca = Int64Chunked::from_iter_options(
            PlSmallStr::EMPTY,
            [Some(9), Some(1)]
                .into_iter()
                .chain([None; 62])
                .chain([Some(2), Some(9)]),
        )
        .slice(1..65);
        let input = SliceInput::new(&ca);

        let Group::One(_, Validity::Masked { valid_count, .. }) = input.group([1, 63]) else {
            panic!("the suffix still contains one valid value");
        };
        assert_eq!(valid_count.map(NonZeroUsize::get), Some(1));
        assert!(matches!(
            input.group([1, 62]),
            Group::One(_, Validity::AllNull)
        ));
    }
}
