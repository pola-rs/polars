mod agg_list;
mod boolean;
#[cfg(feature = "dtype-categorical")]
mod categorical;
#[cfg(feature = "dtype-decimal")]
mod decimal;
mod dispatch;
mod string;

use std::borrow::Cow;

pub use agg_list::*;
pub(crate) use dispatch::nulls_at_one_end;
use num_traits::pow::Pow;
use num_traits::{Bounded, Float, Num, NumCast, ToPrimitive, Zero};
use polars_arrow::bitmap::bitmask::BitMask;
use polars_arrow::bitmap::{Bitmap, MutableBitmap};
use polars_arrow::legacy::kernels::take_agg::*;
use polars_arrow::legacy::trusted_len::TrustedLenPush;
use polars_arrow::types::NativeType;
use polars_compute::float_sum::FloatSum;
use polars_compute::moment::{VarState, var_values};
use polars_compute::rolling::no_nulls::{MomentWindow, QuantileWindow, RollingAggWindowNoNulls};
use polars_compute::rolling::nulls::{RollingAggWindowNulls, VarianceMoment};
use polars_compute::rolling::{
    self, ArgMinMaxWindow, MeanWindow, MinMaxWindow, QuantileMethod, RollingFnParams,
    RollingQuantileParams, RollingVarParams, SumWindow, quantile_filter, rolling_argmax_by,
    rolling_argmin_by,
};
use polars_compute::sum::WrappingSum;
use polars_utils::arg_min_max::ArgMinMax;
use polars_utils::float::IsFloat;
use polars_utils::idx_vec::IdxVec;
use polars_utils::kahan_sum::KahanSum;
use polars_utils::min_max::{MaxIgnoreNan, MinIgnoreNan, MinMax};
use polars_utils::scratch_vec::ScratchVec;
use rayon::prelude::*;

use crate::chunked_array::cast::CastOptions;
use crate::chunked_array::from_iterator_par::{
    collect_primitive_opt_par, collect_primitive_opt_par_with_scratch,
};
#[cfg(feature = "object")]
use crate::chunked_array::object::extension::create_extension;
use crate::chunked_array::ops::aggregate::{
    quantile_of_nonnull, quantile_with, sorted_quantile, sum_values,
};
use crate::chunked_array::{arg_max_numeric, arg_min_numeric};
#[cfg(feature = "object")]
use crate::frame::group_by::GroupsIndicator;
use crate::prelude::*;
use crate::runtime::RAYON;
use crate::series::IsSorted;
use crate::series::implementations::SeriesWrap;
use crate::utils::{Container, NoNull};

#[inline]
fn idx2usize(idx: &[IdxSize]) -> impl ExactSizeIterator<Item = usize> + '_ {
    idx.iter().map(|i| *i as usize)
}

/// Whether every index in `idx` is below `len`.
///
/// A group can repeat an index, so `idx.len()` can exceed `len`.
#[inline]
pub fn _idx_in_bounds(idx: &[IdxSize], len: usize) -> bool {
    idx.iter().all(|&i| (i as usize) < len)
}

// Unlike `rolling_min` and `rolling_max`, group aggregations ignore NaN.
type MinWindow<'a, T> = MinMaxWindow<'a, T, MinIgnoreNan>;
type MaxWindow<'a, T> = MinMaxWindow<'a, T, MaxIgnoreNan>;
type ArgMinWindow<'a, T> = ArgMinMaxWindow<'a, T, MinIgnoreNan>;
type ArgMaxWindow<'a, T> = ArgMinMaxWindow<'a, T, MaxIgnoreNan>;

// if the windows overlap, we can use the rolling_<agg> kernels
// they maintain state, which saves a lot of compute by not naively traversing all elements every
// window
//
// if the windows don't overlap, we should not use these kernels as they are single threaded, so
// we miss out on easy parallelization.
//
// The kernels need one chunk, so callers rechunk first. Chunked input only takes the kernels
// for dense windows.
//
// TODO: Single-chunk input takes the kernels at any step, also where the per-window pass is
// faster. A test for it must handle streaming batches and sliced groups.
pub fn _use_rolling_kernels(
    groups: &GroupsSlice,
    overlapping: bool,
    monotonic: bool,
    chunks: &[ArrayRef],
) -> bool {
    match groups.len() {
        0 | 1 => false,
        n_windows => {
            overlapping
                && monotonic
                && (chunks.len() == 1 || {
                    let n_rows: usize = chunks.iter().map(|arr| arr.len()).sum();
                    n_rows <= n_windows.saturating_mul(ROLLING_KERNEL_MAX_STEP)
                })
        },
    }
}

/// Max average rows between window starts for which chunked input takes the kernels.
const ROLLING_KERNEL_MAX_STEP: usize = 4;

/// Max rows of a slice group that is read directly from its chunk. Slicing the column for a group
/// costs more than aggregating so few rows, above all when many threads update the reference
/// counts of its buffers.
const MAX_DIRECT_GROUP_LEN: usize = 1024;

/// The chunks of a column, to read small slice groups without slicing the column.
pub(super) struct GroupChunks<'a, A> {
    /// Every chunk with the row at which it starts.
    chunks: Vec<(usize, &'a A)>,
}

impl<'a, A: Array> GroupChunks<'a, A> {
    pub(super) fn new(chunks: impl Iterator<Item = &'a A>) -> Self {
        let mut start = 0;
        let chunks = chunks
            .map(|arr| {
                let chunk = (start, arr);
                start += arr.len();
                chunk
            })
            .collect();
        Self { chunks }
    }

    /// The chunk that holds all rows of a group and the offset of the group in that chunk.
    /// `None` if the group spans chunks or is large.
    pub(super) fn find(&self, first: IdxSize, len: IdxSize) -> Option<(&'a A, usize)> {
        let (first, len) = (first as usize, len as usize);
        if len > MAX_DIRECT_GROUP_LEN {
            return None;
        }
        let i = self.chunks.partition_point(|(start, _)| *start <= first);
        let (start, arr) = self.chunks[i.checked_sub(1)?];
        let offset = first - start;
        (offset + len <= arr.len()).then_some((arr, offset))
    }
}

impl<'a, T: NativeType> GroupChunks<'a, PrimitiveArray<T>> {
    /// The values of a group, and their validity if it has nulls.
    fn values(&self, first: IdxSize, len: IdxSize) -> Option<(&'a [T], Option<BitMask<'a>>)> {
        let (arr, offset) = self.find(first, len)?;
        let len = len as usize;
        let validity = arr
            .validity()
            .map(|validity| BitMask::from_bitmap(validity).sliced(offset, len))
            .filter(|validity| validity.unset_bits() > 0);
        Some((&arr.values()[offset..offset + len], validity))
    }
}

fn reduce_values<T: Copy>(
    values: &[T],
    validity: Option<BitMask<'_>>,
    f: impl Fn(T, T) -> T,
) -> Option<T> {
    match validity {
        None => values.iter().copied().reduce(f),
        Some(validity) => validity.true_idx_iter().map(|i| values[i]).reduce(f),
    }
}

fn mean_of_values<T: NumericNative>(values: &[T], validity: Option<BitMask<'_>>) -> Option<f64> {
    let (sum, n): (f64, usize) = match validity {
        None => (FloatSum::sum(values), values.len()),
        Some(validity) => (
            FloatSum::sum_with_mask(values, validity),
            validity.set_bits(),
        ),
    };
    (n > 0).then_some(sum / n as f64)
}

fn var_of_values<T: NumericNative>(
    values: &[T],
    validity: Option<BitMask<'_>>,
    ddof: u8,
) -> Option<f64> {
    let mut state = VarState::default();
    state.combine(&var_values(values, validity));
    state.finalize(ddof)
}

/// Rolling min_by/max_by for numeric `by` columns using O(n) deque kernel.
///
/// # Panics
/// Panics if the `by` column's physical dtype is not primitive numeric or if it is a categorical.
pub fn rolling_numeric_minmax_by(by_col: &Column, slices: &GroupsSlice, is_max_by: bool) -> IdxCa {
    let dtype = by_col.dtype();
    let by_series = by_col.as_materialized_series().rechunk();
    let by_phys = by_series.to_physical_repr();
    let phys_dtype = by_phys.dtype();

    assert!(
        phys_dtype.is_primitive_numeric() && !dtype.to_storage().is_categorical(),
        "rolling_numeric_minmax_by requires a numeric by column, got {dtype}",
    );

    let arr = with_match_physical_numeric_polars_type!(phys_dtype, |$T| {
        let ca: &ChunkedArray<$T> = by_phys.as_ref().as_ref().as_ref();
        let arr = ca.downcast_as_array();
        let values = arr.values().as_slice();
        let validity = arr.validity();

        if is_max_by {
            rolling_argmax_by(values, validity, slices, 1)
        } else {
            rolling_argmin_by(values, validity, slices, 1)
        }
    });

    IdxCa::with_chunk(PlSmallStr::EMPTY, arr)
}

// Use an aggregation window that maintains the state
pub fn _rolling_apply_agg_window_nulls<Agg, T, O, Out>(
    values: &[T],
    validity: &Bitmap,
    offsets: O,
    params: Option<RollingFnParams>,
) -> PrimitiveArray<Out>
where
    O: Iterator<Item = (IdxSize, IdxSize)> + TrustedLen,
    Agg: RollingAggWindowNulls<T, Out>,
    T: IsFloat + NativeType,
    Out: NativeType,
{
    // This iterators length can be trusted
    // these represent the number of groups in the group_by operation
    let output_len = offsets.size_hint().0;
    // Validity is read unchecked at the indices of the values.
    assert_eq!(validity.len(), values.len());
    // start with a dummy index, will be overwritten on first iteration.
    let mut agg_window = Agg::new(values, validity, 0, 0, params, None);

    let mut validity = MutableBitmap::with_capacity(output_len);
    validity.extend_constant(output_len, true);

    let out = offsets
        .enumerate()
        .map(|(idx, (start, len))| {
            let (start, len) = (start as usize, len as usize);
            // Windows must lie within the values, so chunked input has to be rechunked first.
            assert!(start <= values.len() && len <= values.len() - start);

            // SAFETY: checked above.
            unsafe { agg_window.update(start, start + len) };
            match agg_window.get_agg(idx) {
                Some(val) => val,
                None => {
                    // SAFETY: we are in bounds
                    unsafe { validity.set_unchecked(idx, false) };
                    Out::default()
                },
            }
        })
        .collect_trusted::<Vec<_>>();

    PrimitiveArray::new(Out::PRIMITIVE.into(), out.into(), Some(validity.into()))
}

// Use an aggregation window that maintains the state.
pub fn _rolling_apply_agg_window_no_nulls<Agg, T, O, Out>(
    values: &[T],
    offsets: O,
    params: Option<RollingFnParams>,
) -> PrimitiveArray<Out>
where
    // items (offset, len) -> so offsets are offset, offset + len
    Agg: RollingAggWindowNoNulls<T, Out>,
    O: Iterator<Item = (IdxSize, IdxSize)> + TrustedLen,
    T: IsFloat + NativeType,
    Out: NativeType,
{
    // start with a dummy index, will be overwritten on first iteration.
    let mut agg_window = Agg::new(values, 0, 0, params, None);

    offsets
        .enumerate()
        .map(|(idx, (start, len))| {
            let (start, len) = (start as usize, len as usize);
            // Windows must lie within the values, so chunked input has to be rechunked first.
            assert!(start <= values.len() && len <= values.len() - start);

            // SAFETY: checked above.
            unsafe { agg_window.update(start, start + len) };
            agg_window.get_agg(idx)
        })
        .collect::<PrimitiveArray<Out>>()
}

pub fn _slice_from_offsets<T>(ca: &ChunkedArray<T>, first: IdxSize, len: IdxSize) -> ChunkedArray<T>
where
    T: PolarsDataType,
{
    ca.slice((first as usize, len as usize))
}

/// Helper that combines the groups into a parallel iterator over `(first, all): (u32, &Vec<u32>)`.
pub fn _agg_helper_idx<T, F>(groups: &GroupsIdx, f: F) -> Series
where
    F: Fn((IdxSize, &IdxVec)) -> Option<T::Native> + Send + Sync,
    T: PolarsNumericType,
{
    let ca: ChunkedArray<T> = RAYON.install(|| {
        let first = groups.first();
        let all = groups.all();
        collect_primitive_opt_par(groups.len(), |g| f((first[g], &all[g])))
    });
    ca.into_series()
}

/// Same helper as `_agg_helper_idx` but for aggregations that don't return an Option.
pub fn _agg_helper_idx_no_null<T, F>(groups: &GroupsIdx, f: F) -> Series
where
    F: Fn((IdxSize, &IdxVec)) -> T::Native + Send + Sync,
    T: PolarsNumericType,
{
    let ca: NoNull<ChunkedArray<T>> = RAYON.install(|| groups.into_par_iter().map(f).collect());
    ca.into_inner().into_series()
}

/// Helper that iterates on the `all: Vec<Vec<u32>` collection,
/// this doesn't have traverse the `first: Vec<u32>` memory and is therefore faster.
fn agg_helper_idx_on_all<T, F>(groups: &GroupsIdx, f: F) -> Series
where
    F: Fn(&IdxVec) -> Option<T::Native> + Send + Sync,
    T: PolarsNumericType,
{
    agg_helper_idx_on_all_with_scratch::<T, (), _>(groups, |_, _, idx| f(idx))
}

pub fn _agg_helper_slice<T, F>(groups: &[[IdxSize; 2]], f: F) -> Series
where
    F: Fn([IdxSize; 2]) -> Option<T::Native> + Send + Sync,
    T: PolarsNumericType,
{
    agg_helper_slice_with_scratch::<T, (), _>(groups, |_, _, g| f(g))
}

pub fn _agg_helper_idx_idx<'a, F>(groups: &'a GroupsIdx, f: F) -> Series
where
    F: Fn((IdxSize, &'a IdxVec)) -> Option<IdxSize> + Send + Sync,
{
    let first = groups.first();
    let all = groups.all();
    let ca: IdxCa =
        RAYON.install(|| collect_primitive_opt_par(groups.len(), |g| f((first[g], &all[g]))));
    ca.into_series()
}

pub fn _agg_helper_slice_idx<F>(groups: &[[IdxSize; 2]], f: F) -> Series
where
    F: Fn([IdxSize; 2]) -> Option<IdxSize> + Send + Sync,
{
    let ca: IdxCa = RAYON.install(|| collect_primitive_opt_par(groups.len(), |g| f(groups[g])));
    ca.into_series()
}

pub fn _agg_helper_slice_no_null<T, F>(groups: &[[IdxSize; 2]], f: F) -> Series
where
    F: Fn([IdxSize; 2]) -> T::Native + Send + Sync,
    T: PolarsNumericType,
{
    let ca: NoNull<ChunkedArray<T>> = RAYON.install(|| groups.par_iter().copied().map(f).collect());
    ca.into_inner().into_series()
}

/// [`agg_helper_idx_on_all`] for an `f` that reuses a scratch value across groups and receives
/// the group index.
fn agg_helper_idx_on_all_with_scratch<T, S, F>(groups: &GroupsIdx, f: F) -> Series
where
    F: Fn(&mut S, usize, &IdxVec) -> Option<T::Native> + Send + Sync,
    T: PolarsNumericType,
    S: Default,
{
    let ca: ChunkedArray<T> = RAYON.install(|| {
        let all = groups.all();
        collect_primitive_opt_par_with_scratch(groups.len(), S::default, |scratch, g| {
            f(scratch, g, &all[g])
        })
    });
    ca.into_series()
}

/// [`_agg_helper_slice`] for an `f` that reuses a scratch value across groups and receives the
/// group index.
fn agg_helper_slice_with_scratch<T, S, F>(groups: &[[IdxSize; 2]], f: F) -> Series
where
    F: Fn(&mut S, usize, [IdxSize; 2]) -> Option<T::Native> + Send + Sync,
    T: PolarsNumericType,
    S: Default,
{
    let ca: ChunkedArray<T> = RAYON.install(|| {
        collect_primitive_opt_par_with_scratch(groups.len(), S::default, |scratch, g| {
            f(scratch, g, groups[g])
        })
    });
    ca.into_series()
}

/// The `quantile` of the non-null values at `rows`, gathered into `scratch`.
///
/// # Safety
/// Every row is in bounds of `values` and `validity`.
unsafe fn quantile_of_rows<N: NumericNative>(
    scratch: &mut ScratchVec<N>,
    values: &[N],
    validity: Option<&Bitmap>,
    mut rows: impl ExactSizeIterator<Item = usize>,
    quantile: f64,
    method: QuantileMethod,
) -> Option<f64> {
    let is_valid = |i: usize| validity.is_none_or(|v| unsafe { v.get_bit_unchecked(i) });
    let value = |i: usize| unsafe { *values.get_unchecked(i) };
    if rows.len() == 1 {
        let i = rows.next().unwrap();
        return is_valid(i).then(|| value(i).to_f64().unwrap());
    }
    let vals = scratch.get();
    // Without a validity the rows keep their exact length, so the copy is a single sized extend.
    match validity {
        None => vals.extend(rows.map(value)),
        Some(_) => vals.extend(rows.filter(|&i| is_valid(i)).map(value)),
    }
    quantile_of_nonnull(vals, quantile, method)
}

/// The `quantile` of `n` values, where `value_at(rank)` reads the value at an ascending rank.
fn quantile_of_ranked<N: ToPrimitive + Copy + Default>(
    n: usize,
    quantile: f64,
    method: QuantileMethod,
    value_at: impl Fn(usize) -> N,
) -> Option<f64> {
    quantile_with(n, quantile, method, |ranks, out| {
        for (o, &r) in out.iter_mut().zip(ranks) {
            *o = value_at(r);
        }
    })
}

/// The quantile to take of each group.
#[derive(Clone, Copy, Debug)]
pub enum GroupQuantile<'a> {
    Scalar(f64),
    /// One quantile per group; a null quantile gives a null result.
    PerGroup(&'a Float64Chunked),
}

unsafe fn agg_quantile_generic<T, K>(
    ca: &ChunkedArray<T>,
    groups: &GroupsType,
    quantile: GroupQuantile<'_>,
    method: QuantileMethod,
) -> Series
where
    T: PolarsNumericType,
    K: PolarsNumericType,
    <K as datatypes::PolarsNumericType>::Native: num_traits::Float + quantile_filter::SealedRolling,
{
    let in_range = |q: &f64| (0.0..=1.0).contains(q);
    let (scalar, per_group) = match quantile {
        GroupQuantile::Scalar(q) if !in_range(&q) => {
            return Series::full_null(ca.name().clone(), groups.len(), &K::get_static_dtype());
        },
        GroupQuantile::Scalar(q) => (Some(q), None),
        GroupQuantile::PerGroup(qs) => {
            assert_eq!(qs.len(), groups.len());
            (None, Some(qs.rechunk()))
        },
    };
    let per_group = per_group.as_deref().map(|qs| qs.downcast_as_array());
    let quantile_of_group = |g: usize| scalar.or_else(|| per_group?.get(g).filter(in_range));
    let to_out = |v: f64| -> K::Native { NumCast::from(v).unwrap() };
    match groups {
        GroupsType::Idx(groups) => {
            let ca = ca.rechunk();
            let arr = ca.downcast_as_array();
            let values = arr.values().as_slice();
            let validity = arr.validity();
            agg_helper_idx_on_all_with_scratch::<K, ScratchVec<_>, _>(groups, |scratch, g, idx| {
                debug_assert!(idx.iter().all(|&i| (i as usize) < values.len()));
                let quantile = quantile_of_group(g)?;
                let rows = idx.iter().map(|&i| i as usize);
                quantile_of_rows(scratch, values, validity, rows, quantile, method).map(to_out)
            })
        },
        GroupsType::Slice {
            groups,
            overlapping,
            monotonic,
        } => {
            if _use_rolling_kernels(groups, *overlapping, *monotonic, ca.chunks()) {
                // this cast is a no-op for floats
                let s = ca
                    .cast_with_options(&K::get_static_dtype(), CastOptions::Overflowing)
                    .unwrap();
                let ca: &ChunkedArray<K> = s.as_ref().as_ref();
                let ca = ca.rechunk();
                let arr = ca.downcast_as_array();
                let values = arr.values().as_slice();
                // The windows only rank the values, so their own probability is unused.
                let params = Some(RollingFnParams::Quantile(RollingQuantileParams {
                    prob: 0.5,
                    method,
                }));
                let windows = groups.iter().enumerate();
                let out: ChunkedArray<K> = match arr.validity() {
                    None => {
                        let mut window = QuantileWindow::new(values, 0, 0, params, None);
                        windows
                            .map(|(g, [first, len])| {
                                // SAFETY: the groups are in bounds.
                                unsafe { window.update(*first as usize, (first + len) as usize) };
                                let quantile = quantile_of_group(g)?;
                                quantile_of_ranked(window.n_values(), quantile, method, |r| {
                                    window.value_at_rank(r)
                                })
                                .map(to_out)
                            })
                            .collect()
                    },
                    Some(validity) => {
                        let mut window = rolling::nulls::QuantileWindow::new(
                            values, validity, 0, 0, params, None,
                        );
                        windows
                            .map(|(g, [first, len])| {
                                // SAFETY: the groups are in bounds.
                                unsafe { window.update(*first as usize, (first + len) as usize) };
                                let quantile = quantile_of_group(g)?;
                                quantile_of_ranked(window.n_values(), quantile, method, |r| {
                                    window.value_at_rank(r)
                                })
                                .map(to_out)
                            })
                            .collect()
                    },
                };
                out.into_series()
            } else if let sorted @ (IsSorted::Ascending | IsSorted::Descending) =
                ca.is_sorted_flag()
            {
                // A contiguous slice of a sorted column is itself sorted, with its nulls at one end,
                // so each group reads its order statistics directly.
                let descending = sorted == IsSorted::Descending;
                agg_helper_slice_with_scratch::<K, (), _>(groups, |_, g, [first, len]| {
                    debug_assert!(first + len <= ca.len() as IdxSize);
                    let quantile = quantile_of_group(g)?;
                    match len {
                        0 => None,
                        1 => ca.get(first as usize).map(|v| NumCast::from(v).unwrap()),
                        _ => {
                            let group = _slice_from_offsets(ca, first, len);
                            sorted_quantile(&group, descending, quantile, method).map(to_out)
                        },
                    }
                })
            } else {
                let ca = ca.rechunk();
                let arr = ca.downcast_as_array();
                let values = arr.values().as_slice();
                let validity = arr.validity();
                agg_helper_slice_with_scratch::<K, ScratchVec<_>, _>(
                    groups,
                    |scratch, g, [first, len]| {
                        let (first, len) = (first as usize, len as usize);
                        debug_assert!(first + len <= values.len());
                        let quantile = quantile_of_group(g)?;
                        let rows = first..first + len;
                        quantile_of_rows(scratch, values, validity, rows, quantile, method)
                            .map(to_out)
                    },
                )
            }
        },
    }
}

/// # Safety
///
/// No bounds checks on `groups`.
#[cfg(feature = "bitwise")]
unsafe fn bitwise_agg<T: PolarsNumericType>(
    ca: &ChunkedArray<T>,
    groups: &GroupsType,
    f: fn(&ChunkedArray<T>) -> Option<T::Native>,
) -> Series
where
    ChunkedArray<T>: ChunkTakeUnchecked<[IdxSize]> + ChunkBitwiseReduce<Physical = T::Native>,
{
    // Prevent a rechunk for every individual group.

    let s = if groups.len() > 1 {
        ca.rechunk()
    } else {
        Cow::Borrowed(ca)
    };

    match groups {
        GroupsType::Idx(groups) => agg_helper_idx_on_all::<T, _>(groups, |idx| {
            debug_assert!(_idx_in_bounds(idx, s.len()));
            if idx.is_empty() {
                None
            } else {
                let take = unsafe { s.take_unchecked(idx) };
                f(&take)
            }
        }),
        GroupsType::Slice { groups, .. } => _agg_helper_slice::<T, _>(groups, |[first, len]| {
            debug_assert!(len <= s.len() as IdxSize);
            if len == 0 {
                None
            } else {
                let take = _slice_from_offsets(&s, first, len);
                f(&take)
            }
        }),
    }
}

#[cfg(feature = "bitwise")]
impl<T> ChunkedArray<T>
where
    T: PolarsNumericType,
    ChunkedArray<T>: ChunkTakeUnchecked<[IdxSize]> + ChunkBitwiseReduce<Physical = T::Native>,
{
    /// # Safety
    ///
    /// No bounds checks on `groups`.
    pub(crate) unsafe fn agg_and(&self, groups: &GroupsType) -> Series {
        unsafe { bitwise_agg(self, groups, ChunkBitwiseReduce::and_reduce) }
    }

    /// # Safety
    ///
    /// No bounds checks on `groups`.
    pub(crate) unsafe fn agg_or(&self, groups: &GroupsType) -> Series {
        unsafe { bitwise_agg(self, groups, ChunkBitwiseReduce::or_reduce) }
    }

    /// # Safety
    ///
    /// No bounds checks on `groups`.
    pub(crate) unsafe fn agg_xor(&self, groups: &GroupsType) -> Series {
        unsafe { bitwise_agg(self, groups, ChunkBitwiseReduce::xor_reduce) }
    }
}

/// Group-wise arg min or arg max of `s` in its row-encoding (sort) order, skipping null rows.
///
/// # Safety
///
/// No bounds checks on `groups`.
pub(crate) unsafe fn agg_arg_min_max_row_encoded(
    s: &Series,
    groups: &GroupsType,
    is_max: bool,
) -> Series {
    let encoded = row_encode::row_encode_ordered_propagate_nulls(s)
        .cast(&DataType::Binary)
        .unwrap();
    let encoded = encoded.binary().unwrap();
    unsafe {
        if is_max {
            encoded.agg_arg_max(groups)
        } else {
            encoded.agg_arg_min(groups)
        }
    }
}

/// Group-wise min or max of `s` in its row-encoding (sort) order, skipping null rows.
///
/// # Safety
///
/// No bounds checks on `groups`.
pub(crate) unsafe fn agg_min_max_row_encoded(
    s: &Series,
    groups: &GroupsType,
    is_max: bool,
) -> Series {
    let idx_in_group = unsafe { agg_arg_min_max_row_encoded(s, groups, is_max) };
    let idx_in_group = idx_in_group.idx().unwrap();
    let idx: IdxCa = match groups {
        GroupsType::Idx(g) => idx_in_group
            .iter()
            .zip(g.all())
            .map(|(i, g)| i.map(|i| unsafe { *g.get_unchecked(i as usize) }))
            .collect(),
        GroupsType::Slice { groups, .. } => idx_in_group
            .iter()
            .zip(groups)
            .map(|(i, [first, _])| i.map(|i| first + i))
            .collect(),
    };
    unsafe { s.take_unchecked(&idx) }
}

impl<T> ChunkedArray<T>
where
    T: PolarsNumericType + Sync,
    T::Native: NativeType
        + PartialOrd
        + Num
        + NumCast
        + Zero
        + Bounded
        + std::iter::Sum<T::Native>
        + WrappingSum,
    ChunkedArray<T>: ChunkAgg<T::Native>,
{
    pub(crate) unsafe fn agg_min(&self, groups: &GroupsType) -> Series {
        // faster paths
        if groups.has_sorted_idxs_in_groups() {
            match self.is_sorted_flag() {
                IsSorted::Ascending => {
                    return self.clone().into_series().agg_first_non_null(groups);
                },
                IsSorted::Descending => {
                    return self.clone().into_series().agg_last_non_null(groups);
                },
                _ => {},
            }
        }

        match groups {
            GroupsType::Idx(groups) => {
                let ca = self.rechunk();
                let arr = ca.downcast_iter().next().unwrap();
                let no_nulls = arr.null_count() == 0;
                _agg_helper_idx::<T, _>(groups, |(first, idx)| {
                    debug_assert!(_idx_in_bounds(idx, arr.len()));
                    if idx.is_empty() {
                        None
                    } else if idx.len() == 1 {
                        arr.get(first as usize)
                    } else if no_nulls {
                        take_agg_no_null_primitive_iter_unchecked(arr, idx2usize(idx))
                            .reduce(|a, b| a.min_ignore_nan(b))
                    } else {
                        take_agg_primitive_iter_unchecked(arr, idx2usize(idx))
                            .reduce(|a, b| a.min_ignore_nan(b))
                    }
                })
            },
            GroupsType::Slice {
                groups: groups_slice,
                overlapping,
                monotonic,
            } => {
                if _use_rolling_kernels(groups_slice, *overlapping, *monotonic, self.chunks()) {
                    let ca = self.rechunk();
                    let arr = ca.downcast_as_array();
                    let values = arr.values().as_slice();
                    let offset_iter = groups_slice.iter().map(|[first, len]| (*first, *len));
                    let arr = match arr.validity() {
                        None => _rolling_apply_agg_window_no_nulls::<MinWindow<_>, _, _, _>(
                            values,
                            offset_iter,
                            None,
                        ),
                        Some(validity) => _rolling_apply_agg_window_nulls::<MinWindow<_>, _, _, _>(
                            values,
                            validity,
                            offset_iter,
                            None,
                        ),
                    };
                    Self::from(arr).into_series()
                } else {
                    let chunks = GroupChunks::new(self.downcast_iter());
                    _agg_helper_slice::<T, _>(groups_slice, |[first, len]| {
                        debug_assert!(len <= self.len() as IdxSize);
                        match len {
                            0 => None,
                            1 => self.get(first as usize),
                            _ => match chunks.values(first, len) {
                                Some((values, validity)) => {
                                    reduce_values(values, validity, MinMax::min_ignore_nan)
                                },
                                None => {
                                    let arr_group = _slice_from_offsets(self, first, len);
                                    ChunkAgg::min(&arr_group)
                                },
                            },
                        }
                    })
                }
            },
        }
    }

    pub(crate) unsafe fn agg_arg_min(&self, groups: &GroupsType) -> Series
    where
        for<'b> &'b [T::Native]: ArgMinMax,
    {
        if groups.has_sorted_idxs_in_groups() {
            match self.is_sorted_flag() {
                IsSorted::Ascending => {
                    return self.clone().into_series().agg_arg_first_non_null(groups);
                },
                IsSorted::Descending => {
                    return self.clone().into_series().agg_arg_last_non_null(groups);
                },
                _ => {},
            }
        }

        match groups {
            GroupsType::Idx(groups) => {
                let ca = self.rechunk();
                let arr = ca.downcast_iter().next().unwrap();
                let no_nulls = !arr.has_nulls();

                agg_helper_idx_on_all::<IdxType, _>(groups, |idx| {
                    if idx.is_empty() {
                        return None;
                    }

                    if no_nulls {
                        let first_i = idx[0] as usize;
                        let mut best_pos: IdxSize = 0;
                        let mut best_val: T::Native = unsafe { arr.value_unchecked(first_i) };

                        for (pos, &i) in idx.iter().enumerate().skip(1) {
                            let v = unsafe { arr.value_unchecked(i as usize) };
                            if v.nan_max_lt(&best_val) {
                                best_val = v;
                                best_pos = pos as IdxSize;
                            }
                        }
                        Some(best_pos)
                    } else {
                        let (start_pos, mut best_val) =
                            idx.iter().enumerate().find_map(|(pos, &i)| {
                                unsafe { arr.get_unchecked(i as usize) }.map(|v| (pos, v))
                            })?;

                        let mut best_pos: IdxSize = start_pos as IdxSize;

                        for (pos, &i) in idx.iter().enumerate().skip(start_pos + 1) {
                            if let Some(v) = unsafe { arr.get_unchecked(i as usize) } {
                                if v.nan_max_lt(&best_val) {
                                    best_val = v;
                                    best_pos = pos as IdxSize;
                                }
                            }
                        }

                        Some(best_pos)
                    }
                })
            },
            GroupsType::Slice {
                groups: groups_slice,
                overlapping,
                monotonic,
            } => {
                if _use_rolling_kernels(groups_slice, *overlapping, *monotonic, self.chunks()) {
                    let ca = self.rechunk();
                    let arr = ca.downcast_as_array();
                    let values = arr.values().as_slice();
                    let offset_iter = groups_slice.iter().map(|[first, len]| (*first, *len));
                    let idx_arr = match arr.validity() {
                        None => {
                            _rolling_apply_agg_window_no_nulls::<ArgMinWindow<_>, _, _, IdxSize>(
                                values,
                                offset_iter,
                                None,
                            )
                        },
                        Some(validity) => {
                            _rolling_apply_agg_window_nulls::<ArgMinWindow<_>, _, _, IdxSize>(
                                values,
                                validity,
                                offset_iter,
                                None,
                            )
                        },
                    };

                    IdxCa::from(idx_arr).into_series()
                } else {
                    _agg_helper_slice::<IdxType, _>(groups_slice, |[first, len]| {
                        debug_assert!(len <= self.len() as IdxSize);
                        match len {
                            0 => None,
                            1 => unsafe { self.get_unchecked(first as usize) }.map(|_| 0),
                            _ => {
                                let group_ca = _slice_from_offsets(self, first, len);
                                let pos_in_group: Option<usize> = arg_min_numeric(&group_ca);
                                pos_in_group.map(|p| p as IdxSize)
                            },
                        }
                    })
                }
            },
        }
    }

    pub(crate) unsafe fn agg_max(&self, groups: &GroupsType) -> Series {
        // Sorted fast-path. We skip this for floats because the largest value might be NaN, which
        // max is supposed to skip unless everything is NaN. We would need an
        // agg_first_non_null_non_nan.
        if groups.has_sorted_idxs_in_groups() && !T::Native::is_float() {
            match self.is_sorted_flag() {
                IsSorted::Ascending => return self.clone().into_series().agg_last_non_null(groups),
                IsSorted::Descending => {
                    return self.clone().into_series().agg_first_non_null(groups);
                },
                _ => {},
            }
        }

        match groups {
            GroupsType::Idx(groups) => {
                let ca = self.rechunk();
                let arr = ca.downcast_iter().next().unwrap();
                let no_nulls = arr.null_count() == 0;
                _agg_helper_idx::<T, _>(groups, |(first, idx)| {
                    debug_assert!(_idx_in_bounds(idx, arr.len()));
                    if idx.is_empty() {
                        None
                    } else if idx.len() == 1 {
                        arr.get(first as usize)
                    } else if no_nulls {
                        take_agg_no_null_primitive_iter_unchecked(arr, idx2usize(idx))
                            .reduce(|a, b| a.max_ignore_nan(b))
                    } else {
                        take_agg_primitive_iter_unchecked(arr, idx2usize(idx))
                            .reduce(|a, b| a.max_ignore_nan(b))
                    }
                })
            },
            GroupsType::Slice {
                groups: groups_slice,
                overlapping,
                monotonic,
            } => {
                if _use_rolling_kernels(groups_slice, *overlapping, *monotonic, self.chunks()) {
                    let ca = self.rechunk();
                    let arr = ca.downcast_as_array();
                    let values = arr.values().as_slice();
                    let offset_iter = groups_slice.iter().map(|[first, len]| (*first, *len));
                    let arr = match arr.validity() {
                        None => _rolling_apply_agg_window_no_nulls::<MaxWindow<_>, _, _, _>(
                            values,
                            offset_iter,
                            None,
                        ),
                        Some(validity) => _rolling_apply_agg_window_nulls::<MaxWindow<_>, _, _, _>(
                            values,
                            validity,
                            offset_iter,
                            None,
                        ),
                    };
                    Self::from(arr).into_series()
                } else {
                    let chunks = GroupChunks::new(self.downcast_iter());
                    _agg_helper_slice::<T, _>(groups_slice, |[first, len]| {
                        debug_assert!(len <= self.len() as IdxSize);
                        match len {
                            0 => None,
                            1 => self.get(first as usize),
                            _ => match chunks.values(first, len) {
                                Some((values, validity)) => {
                                    reduce_values(values, validity, MinMax::max_ignore_nan)
                                },
                                None => {
                                    let arr_group = _slice_from_offsets(self, first, len);
                                    ChunkAgg::max(&arr_group)
                                },
                            },
                        }
                    })
                }
            },
        }
    }

    pub(crate) unsafe fn agg_arg_max(&self, groups: &GroupsType) -> Series
    where
        for<'b> &'b [T::Native]: ArgMinMax,
    {
        // Skipped for floats for the same reason as in `agg_max`.
        if groups.has_sorted_idxs_in_groups() && !T::Native::is_float() {
            match self.is_sorted_flag() {
                IsSorted::Ascending => {
                    return self.clone().into_series().agg_arg_last_non_null(groups);
                },
                IsSorted::Descending => {
                    return self.clone().into_series().agg_arg_first_non_null(groups);
                },
                _ => {},
            }
        }
        match groups {
            GroupsType::Idx(groups) => {
                let ca = self.rechunk();
                let arr = ca.downcast_as_array();
                let no_nulls = arr.null_count() == 0;

                agg_helper_idx_on_all::<IdxType, _>(groups, |idx| {
                    if idx.is_empty() {
                        return None;
                    }

                    if no_nulls {
                        let first_i = idx[0] as usize;
                        let mut best_pos: IdxSize = 0;
                        let mut best_val: T::Native = unsafe { arr.value_unchecked(first_i) };

                        for (pos, &i) in idx.iter().enumerate().skip(1) {
                            let v = unsafe { arr.value_unchecked(i as usize) };

                            if v.nan_min_gt(&best_val) {
                                best_val = v;
                                best_pos = pos as IdxSize;
                            }
                        }

                        Some(best_pos)
                    } else {
                        let (start_pos, mut best_val) =
                            idx.iter().enumerate().find_map(|(pos, &i)| {
                                unsafe { arr.get_unchecked(i as usize) }.map(|v| (pos, v))
                            })?;

                        let mut best_pos: IdxSize = start_pos as IdxSize;

                        for (pos, &i) in idx.iter().enumerate().skip(start_pos + 1) {
                            if let Some(v) = unsafe { arr.get_unchecked(i as usize) } {
                                if v.nan_min_gt(&best_val) {
                                    best_val = v;
                                    best_pos = pos as IdxSize;
                                }
                            }
                        }

                        Some(best_pos)
                    }
                })
            },

            GroupsType::Slice {
                groups: groups_slice,
                overlapping,
                monotonic,
            } => {
                if _use_rolling_kernels(groups_slice, *overlapping, *monotonic, self.chunks()) {
                    let ca = self.rechunk();
                    let arr = ca.downcast_as_array();
                    let values = arr.values().as_slice();
                    let offset_iter = groups_slice.iter().map(|[first, len]| (*first, *len));
                    let idx_arr = match arr.validity() {
                        None => {
                            _rolling_apply_agg_window_no_nulls::<ArgMaxWindow<_>, _, _, IdxSize>(
                                values,
                                offset_iter,
                                None,
                            )
                        },
                        Some(validity) => {
                            _rolling_apply_agg_window_nulls::<ArgMaxWindow<_>, _, _, IdxSize>(
                                values,
                                validity,
                                offset_iter,
                                None,
                            )
                        },
                    };
                    IdxCa::from(idx_arr).into_series()
                } else {
                    _agg_helper_slice::<IdxType, _>(groups_slice, |[first, len]| {
                        debug_assert!(len <= self.len() as IdxSize);
                        match len {
                            0 => None,
                            1 => unsafe { self.get_unchecked(first as usize) }.map(|_| 0),
                            _ => {
                                let group_ca = _slice_from_offsets(self, first, len);
                                let pos_in_group: Option<usize> = arg_max_numeric(&group_ca);
                                pos_in_group.map(|p| p as IdxSize)
                            },
                        }
                    })
                }
            },
        }
    }
    pub(crate) unsafe fn agg_sum(&self, groups: &GroupsType) -> Series {
        match groups {
            GroupsType::Idx(groups) => {
                let ca = self.rechunk();
                let arr = ca.downcast_iter().next().unwrap();
                let no_nulls = arr.null_count() == 0;
                _agg_helper_idx_no_null::<T, _>(groups, |(first, idx)| {
                    debug_assert!(_idx_in_bounds(idx, self.len()));
                    if idx.is_empty() {
                        T::Native::zero()
                    } else if idx.len() == 1 {
                        arr.get(first as usize).unwrap_or(T::Native::zero())
                    } else if no_nulls {
                        if T::Native::is_float() {
                            take_agg_no_null_primitive_iter_unchecked(arr, idx2usize(idx))
                                .fold(KahanSum::default(), |k, x| k + x)
                                .sum()
                        } else {
                            take_agg_no_null_primitive_iter_unchecked(arr, idx2usize(idx))
                                .fold(T::Native::zero(), |a, b| a + b)
                        }
                    } else if T::Native::is_float() {
                        take_agg_primitive_iter_unchecked(arr, idx2usize(idx))
                            .fold(KahanSum::default(), |k, x| k + x)
                            .sum()
                    } else {
                        take_agg_primitive_iter_unchecked(arr, idx2usize(idx))
                            .fold(T::Native::zero(), |a, b| a + b)
                    }
                })
            },
            GroupsType::Slice {
                groups,
                overlapping,
                monotonic,
            } => {
                if _use_rolling_kernels(groups, *overlapping, *monotonic, self.chunks()) {
                    let ca = self.rechunk();
                    let arr = ca.downcast_as_array();
                    let values = arr.values().as_slice();
                    let offset_iter = groups.iter().map(|[first, len]| (*first, *len));
                    let arr = match arr.validity() {
                        None => _rolling_apply_agg_window_no_nulls::<
                            SumWindow<T::Native, T::Native>,
                            _,
                            _,
                            _,
                        >(values, offset_iter, None),
                        Some(validity) => {
                            _rolling_apply_agg_window_nulls::<
                                SumWindow<T::Native, T::Native>,
                                _,
                                _,
                                _,
                            >(values, validity, offset_iter, None)
                        },
                    };
                    Self::from(arr).into_series()
                } else {
                    let chunks = GroupChunks::new(self.downcast_iter());
                    _agg_helper_slice_no_null::<T, _>(groups, |[first, len]| {
                        debug_assert!(len <= self.len() as IdxSize);
                        match len {
                            0 => T::Native::zero(),
                            1 => self.get(first as usize).unwrap_or(T::Native::zero()),
                            _ => match chunks.values(first, len) {
                                Some((values, validity)) => {
                                    T::Native::zero() + sum_values(values, validity)
                                },
                                None => {
                                    let arr_group = _slice_from_offsets(self, first, len);
                                    arr_group.sum().unwrap_or(T::Native::zero())
                                },
                            },
                        }
                    })
                }
            },
        }
    }
}

impl<T> SeriesWrap<ChunkedArray<T>>
where
    T: PolarsFloatType,
    ChunkedArray<T>: ChunkVar
        + VarAggSeries
        + ChunkQuantile<T::Native>
        + QuantileAggSeries
        + ChunkAgg<T::Native>,
    T::Native: Pow<T::Native, Output = T::Native>,
{
    pub(crate) unsafe fn agg_mean(&self, groups: &GroupsType) -> Series {
        match groups {
            GroupsType::Idx(groups) => {
                let ca = self.rechunk();
                let arr = ca.downcast_iter().next().unwrap();
                let no_nulls = arr.null_count() == 0;
                _agg_helper_idx::<T, _>(groups, |(first, idx)| {
                    // this can fail due to a bug in lazy code.
                    // here users can create filters in aggregations
                    // and thereby creating shorter columns than the original group tuples.
                    // the group tuples are modified, but if that's done incorrect there can be out of bounds
                    // access
                    debug_assert!(_idx_in_bounds(idx, self.len()));
                    let out = if idx.is_empty() {
                        None
                    } else if idx.len() == 1 {
                        arr.get(first as usize).map(|sum| sum.to_f64().unwrap())
                    } else if no_nulls {
                        Some(
                            take_agg_no_null_primitive_iter_unchecked(arr, idx2usize(idx))
                                .fold(KahanSum::default(), |a, b| {
                                    a + b.to_f64().unwrap_unchecked()
                                })
                                .sum()
                                / idx.len() as f64,
                        )
                    } else {
                        take_agg_primitive_iter_unchecked_count_nulls(
                            arr,
                            idx2usize(idx),
                            KahanSum::default(),
                            |a, b| a + b.to_f64().unwrap_unchecked(),
                            idx.len() as IdxSize,
                        )
                        .map(|(sum, null_count)| sum.sum() / (idx.len() as f64 - null_count as f64))
                    };
                    out.map(|flt| NumCast::from(flt).unwrap())
                })
            },
            GroupsType::Slice {
                groups,
                overlapping,
                monotonic,
            } => {
                if _use_rolling_kernels(groups, *overlapping, *monotonic, self.chunks()) {
                    let ca = self.rechunk();
                    let arr = ca.downcast_as_array();
                    let values = arr.values().as_slice();
                    let offset_iter = groups.iter().map(|[first, len]| (*first, *len));
                    let arr = match arr.validity() {
                        None => _rolling_apply_agg_window_no_nulls::<MeanWindow<_>, _, _, _>(
                            values,
                            offset_iter,
                            None,
                        ),
                        Some(validity) => {
                            _rolling_apply_agg_window_nulls::<MeanWindow<_>, _, _, _>(
                                values,
                                validity,
                                offset_iter,
                                None,
                            )
                        },
                    };
                    ChunkedArray::<T>::from(arr).into_series()
                } else {
                    let chunks = GroupChunks::new(self.downcast_iter());
                    _agg_helper_slice::<T, _>(groups, |[first, len]| {
                        debug_assert!(len <= self.len() as IdxSize);
                        match len {
                            0 => None,
                            1 => self.get(first as usize),
                            _ => match chunks.values(first, len) {
                                Some((values, validity)) => mean_of_values(values, validity)
                                    .map(|flt| NumCast::from(flt).unwrap()),
                                None => {
                                    let arr_group = _slice_from_offsets(self, first, len);
                                    arr_group.mean().map(|flt| NumCast::from(flt).unwrap())
                                },
                            },
                        }
                    })
                }
            },
        }
    }

    pub(crate) unsafe fn agg_var(&self, groups: &GroupsType, ddof: u8) -> Series
    where
        <T as datatypes::PolarsNumericType>::Native: num_traits::Float,
    {
        let ca = &self.0.rechunk();
        match groups {
            GroupsType::Idx(groups) => {
                let ca = ca.rechunk();
                let arr = ca.downcast_iter().next().unwrap();
                let no_nulls = arr.null_count() == 0;
                agg_helper_idx_on_all::<T, _>(groups, |idx| {
                    debug_assert!(_idx_in_bounds(idx, ca.len()));
                    if idx.is_empty() {
                        return None;
                    }
                    let out = if no_nulls {
                        take_var_no_null_primitive_iter_unchecked(arr, idx2usize(idx), ddof)
                    } else {
                        take_var_nulls_primitive_iter_unchecked(arr, idx2usize(idx), ddof)
                    };
                    out.map(|flt| NumCast::from(flt).unwrap())
                })
            },
            GroupsType::Slice {
                groups,
                overlapping,
                monotonic,
            } => {
                if _use_rolling_kernels(groups, *overlapping, *monotonic, self.chunks()) {
                    let arr = ca.downcast_as_array();
                    let values = arr.values().as_slice();
                    let offset_iter = groups.iter().map(|[first, len]| (*first, *len));
                    let arr = match arr.validity() {
                        None => _rolling_apply_agg_window_no_nulls::<
                            MomentWindow<_, VarianceMoment>,
                            _,
                            _,
                            _,
                        >(
                            values,
                            offset_iter,
                            Some(RollingFnParams::Var(RollingVarParams { ddof })),
                        ),
                        Some(validity) => _rolling_apply_agg_window_nulls::<
                            rolling::nulls::MomentWindow<_, VarianceMoment>,
                            _,
                            _,
                            _,
                        >(
                            values,
                            validity,
                            offset_iter,
                            Some(RollingFnParams::Var(RollingVarParams { ddof })),
                        ),
                    };
                    ChunkedArray::<T>::from(arr).into_series()
                } else {
                    let chunks = GroupChunks::new(self.downcast_iter());
                    _agg_helper_slice::<T, _>(groups, |[first, len]| {
                        debug_assert!(len <= self.len() as IdxSize);
                        match len {
                            0 => None,
                            1 => self.get(first as usize).filter(|_| ddof == 0).map(|x| {
                                if Float::is_finite(x) {
                                    T::Native::zero()
                                } else {
                                    Float::nan()
                                }
                            }),
                            _ => match chunks.values(first, len) {
                                Some((values, validity)) => var_of_values(values, validity, ddof)
                                    .map(|flt| NumCast::from(flt).unwrap()),
                                None => {
                                    let arr_group = _slice_from_offsets(self, first, len);
                                    arr_group.var(ddof).map(|flt| NumCast::from(flt).unwrap())
                                },
                            },
                        }
                    })
                }
            },
        }
    }
    pub(crate) unsafe fn agg_std(&self, groups: &GroupsType, ddof: u8) -> Series
    where
        <T as datatypes::PolarsNumericType>::Native: num_traits::Float,
    {
        let ca = &self.0.rechunk();
        match groups {
            GroupsType::Idx(groups) => {
                let arr = ca.downcast_iter().next().unwrap();
                let no_nulls = arr.null_count() == 0;
                agg_helper_idx_on_all::<T, _>(groups, |idx| {
                    debug_assert!(_idx_in_bounds(idx, ca.len()));
                    if idx.is_empty() {
                        return None;
                    }
                    let out = if no_nulls {
                        take_var_no_null_primitive_iter_unchecked(arr, idx2usize(idx), ddof)
                    } else {
                        take_var_nulls_primitive_iter_unchecked(arr, idx2usize(idx), ddof)
                    };
                    out.map(|flt| NumCast::from(flt.sqrt()).unwrap())
                })
            },
            GroupsType::Slice {
                groups,
                overlapping,
                monotonic,
            } => {
                if _use_rolling_kernels(groups, *overlapping, *monotonic, self.chunks()) {
                    let arr = ca.downcast_as_array();
                    let values = arr.values().as_slice();
                    let offset_iter = groups.iter().map(|[first, len]| (*first, *len));
                    let arr = match arr.validity() {
                        None => _rolling_apply_agg_window_no_nulls::<
                            MomentWindow<_, VarianceMoment>,
                            _,
                            _,
                            _,
                        >(
                            values,
                            offset_iter,
                            Some(RollingFnParams::Var(RollingVarParams { ddof })),
                        ),
                        Some(validity) => _rolling_apply_agg_window_nulls::<
                            rolling::nulls::MomentWindow<_, rolling::nulls::VarianceMoment>,
                            _,
                            _,
                            _,
                        >(
                            values,
                            validity,
                            offset_iter,
                            Some(RollingFnParams::Var(RollingVarParams { ddof })),
                        ),
                    };

                    let mut ca = ChunkedArray::<T>::from(arr);
                    ca.apply_mut(|v| v.powf(NumCast::from(0.5).unwrap()));
                    ca.into_series()
                } else {
                    let chunks = GroupChunks::new(self.downcast_iter());
                    _agg_helper_slice::<T, _>(groups, |[first, len]| {
                        debug_assert!(len <= self.len() as IdxSize);
                        match len {
                            0 => None,
                            1 => self.get(first as usize).filter(|_| ddof == 0).map(|x| {
                                if Float::is_finite(x) {
                                    T::Native::zero()
                                } else {
                                    Float::nan()
                                }
                            }),
                            _ => match chunks.values(first, len) {
                                Some((values, validity)) => var_of_values(values, validity, ddof)
                                    .map(|var| NumCast::from(var.sqrt()).unwrap()),
                                None => {
                                    let arr_group = _slice_from_offsets(self, first, len);
                                    arr_group.std(ddof).map(|flt| NumCast::from(flt).unwrap())
                                },
                            },
                        }
                    })
                }
            },
        }
    }
}

#[cfg(feature = "dtype-f16")]
impl Float16Chunked {
    pub(crate) unsafe fn agg_quantile(
        &self,
        groups: &GroupsType,
        quantile: GroupQuantile<'_>,
        method: QuantileMethod,
    ) -> Series {
        agg_quantile_generic::<_, Float16Type>(self, groups, quantile, method)
    }
    pub(crate) unsafe fn agg_median(&self, groups: &GroupsType) -> Series {
        agg_quantile_generic::<_, Float16Type>(
            self,
            groups,
            GroupQuantile::Scalar(0.5),
            QuantileMethod::Linear,
        )
    }
}
impl Float32Chunked {
    pub(crate) unsafe fn agg_quantile(
        &self,
        groups: &GroupsType,
        quantile: GroupQuantile<'_>,
        method: QuantileMethod,
    ) -> Series {
        agg_quantile_generic::<_, Float32Type>(self, groups, quantile, method)
    }
    pub(crate) unsafe fn agg_median(&self, groups: &GroupsType) -> Series {
        agg_quantile_generic::<_, Float32Type>(
            self,
            groups,
            GroupQuantile::Scalar(0.5),
            QuantileMethod::Linear,
        )
    }
}
impl Float64Chunked {
    pub(crate) unsafe fn agg_quantile(
        &self,
        groups: &GroupsType,
        quantile: GroupQuantile<'_>,
        method: QuantileMethod,
    ) -> Series {
        agg_quantile_generic::<_, Float64Type>(self, groups, quantile, method)
    }
    pub(crate) unsafe fn agg_median(&self, groups: &GroupsType) -> Series {
        agg_quantile_generic::<_, Float64Type>(
            self,
            groups,
            GroupQuantile::Scalar(0.5),
            QuantileMethod::Linear,
        )
    }
}

impl<T> ChunkedArray<T>
where
    T: PolarsIntegerType,
    ChunkedArray<T>: ChunkAgg<T::Native> + ChunkVar,
    T::Native: NumericNative + Ord,
{
    pub(crate) unsafe fn agg_mean(&self, groups: &GroupsType) -> Series {
        match groups {
            GroupsType::Idx(groups) => {
                let ca = self.rechunk();
                let arr = ca.downcast_get(0).unwrap();
                _agg_helper_idx::<Float64Type, _>(groups, |(first, idx)| {
                    // this can fail due to a bug in lazy code.
                    // here users can create filters in aggregations
                    // and thereby creating shorter columns than the original group tuples.
                    // the group tuples are modified, but if that's done incorrect there can be out of bounds
                    // access
                    debug_assert!(_idx_in_bounds(idx, self.len()));
                    if idx.is_empty() {
                        None
                    } else if idx.len() == 1 {
                        self.get(first as usize).map(|sum| sum.to_f64().unwrap())
                    } else {
                        match (self.has_nulls(), self.chunks.len()) {
                            (false, 1) => Some(
                                take_agg_no_null_primitive_iter_unchecked(arr, idx2usize(idx))
                                    .fold(KahanSum::default(), |a, b| a + b.to_f64().unwrap())
                                    .sum()
                                    / idx.len() as f64,
                            ),
                            (_, 1) => {
                                take_agg_primitive_iter_unchecked_count_nulls(
                                    arr,
                                    idx2usize(idx),
                                    KahanSum::default(),
                                    |a, b| a + b.to_f64().unwrap(),
                                    idx.len() as IdxSize,
                                )
                            }
                            .map(|(sum, null_count)| {
                                sum.sum() / (idx.len() as f64 - null_count as f64)
                            }),
                            _ => {
                                let take = { self.take_unchecked(idx) };
                                take.mean()
                            },
                        }
                    }
                })
            },
            GroupsType::Slice {
                groups: groups_slice,
                overlapping,
                monotonic,
            } => {
                if _use_rolling_kernels(groups_slice, *overlapping, *monotonic, self.chunks()) {
                    let ca = self
                        .cast_with_options(&DataType::Float64, CastOptions::Overflowing)
                        .unwrap();
                    ca.agg_mean(groups)
                } else {
                    let chunks = GroupChunks::new(self.downcast_iter());
                    _agg_helper_slice::<Float64Type, _>(groups_slice, |[first, len]| {
                        debug_assert!(first + len <= self.len() as IdxSize);
                        match len {
                            0 => None,
                            1 => self.get(first as usize).map(|v| NumCast::from(v).unwrap()),
                            _ => match chunks.values(first, len) {
                                Some((values, validity)) => mean_of_values(values, validity),
                                None => {
                                    let arr_group = _slice_from_offsets(self, first, len);
                                    arr_group.mean()
                                },
                            },
                        }
                    })
                }
            },
        }
    }

    pub(crate) unsafe fn agg_var(&self, groups: &GroupsType, ddof: u8) -> Series {
        match groups {
            GroupsType::Idx(groups) => {
                let ca_self = self.rechunk();
                let arr = ca_self.downcast_iter().next().unwrap();
                let no_nulls = arr.null_count() == 0;
                agg_helper_idx_on_all::<Float64Type, _>(groups, |idx| {
                    debug_assert!(_idx_in_bounds(idx, arr.len()));
                    if idx.is_empty() {
                        return None;
                    }
                    if no_nulls {
                        take_var_no_null_primitive_iter_unchecked(arr, idx2usize(idx), ddof)
                    } else {
                        take_var_nulls_primitive_iter_unchecked(arr, idx2usize(idx), ddof)
                    }
                })
            },
            GroupsType::Slice {
                groups: groups_slice,
                overlapping,
                monotonic,
            } => {
                if _use_rolling_kernels(groups_slice, *overlapping, *monotonic, self.chunks()) {
                    let ca = self
                        .cast_with_options(&DataType::Float64, CastOptions::Overflowing)
                        .unwrap();
                    ca.agg_var(groups, ddof)
                } else {
                    let chunks = GroupChunks::new(self.downcast_iter());
                    _agg_helper_slice::<Float64Type, _>(groups_slice, |[first, len]| {
                        debug_assert!(first + len <= self.len() as IdxSize);
                        match len {
                            0 => None,
                            1 => self.get(first as usize).filter(|_| ddof == 0).map(|_| 0.0),
                            _ => match chunks.values(first, len) {
                                Some((values, validity)) => var_of_values(values, validity, ddof),
                                None => {
                                    let arr_group = _slice_from_offsets(self, first, len);
                                    arr_group.var(ddof)
                                },
                            },
                        }
                    })
                }
            },
        }
    }
    pub(crate) unsafe fn agg_std(&self, groups: &GroupsType, ddof: u8) -> Series {
        match groups {
            GroupsType::Idx(groups) => {
                let ca_self = self.rechunk();
                let arr = ca_self.downcast_iter().next().unwrap();
                let no_nulls = arr.null_count() == 0;
                agg_helper_idx_on_all::<Float64Type, _>(groups, |idx| {
                    debug_assert!(_idx_in_bounds(idx, self.len()));
                    if idx.is_empty() {
                        return None;
                    }
                    let out = if no_nulls {
                        take_var_no_null_primitive_iter_unchecked(arr, idx2usize(idx), ddof)
                    } else {
                        take_var_nulls_primitive_iter_unchecked(arr, idx2usize(idx), ddof)
                    };
                    out.map(|v| v.sqrt())
                })
            },
            GroupsType::Slice {
                groups: groups_slice,
                overlapping,
                monotonic,
            } => {
                if _use_rolling_kernels(groups_slice, *overlapping, *monotonic, self.chunks()) {
                    let ca = self
                        .cast_with_options(&DataType::Float64, CastOptions::Overflowing)
                        .unwrap();
                    ca.agg_std(groups, ddof)
                } else {
                    let chunks = GroupChunks::new(self.downcast_iter());
                    _agg_helper_slice::<Float64Type, _>(groups_slice, |[first, len]| {
                        debug_assert!(first + len <= self.len() as IdxSize);
                        match len {
                            0 => None,
                            1 => self.get(first as usize).filter(|_| ddof == 0).map(|_| 0.0),
                            _ => match chunks.values(first, len) {
                                Some((values, validity)) => {
                                    var_of_values(values, validity, ddof).map(f64::sqrt)
                                },
                                None => {
                                    let arr_group = _slice_from_offsets(self, first, len);
                                    arr_group.std(ddof)
                                },
                            },
                        }
                    })
                }
            },
        }
    }

    pub(crate) unsafe fn agg_quantile(
        &self,
        groups: &GroupsType,
        quantile: GroupQuantile<'_>,
        method: QuantileMethod,
    ) -> Series {
        agg_quantile_generic::<_, Float64Type>(self, groups, quantile, method)
    }
    pub(crate) unsafe fn agg_median(&self, groups: &GroupsType) -> Series {
        agg_quantile_generic::<_, Float64Type>(
            self,
            groups,
            GroupQuantile::Scalar(0.5),
            QuantileMethod::Linear,
        )
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn test_use_rolling_kernels() {
        let max_step = ROLLING_KERNEL_MAX_STEP;
        let n_rows = 10 * max_step;
        let windows = |step: usize| -> GroupsSlice {
            (0..n_rows)
                .step_by(step)
                .map(|start| [start as IdxSize, (n_rows - start).min(2 * step) as IdxSize])
                .collect()
        };
        let half = Float64Chunked::from_vec(PlSmallStr::EMPTY, vec![0.0; n_rows / 2]);
        let one = Float64Chunked::from_vec(PlSmallStr::EMPTY, vec![0.0; n_rows]);
        let one = one.chunks().as_slice();
        let two = [half.chunks()[0].clone(), half.chunks()[0].clone()];
        let (dense, sparse) = (windows(max_step), windows(2 * max_step));
        let single: GroupsSlice = vec![[0, n_rows as IdxSize]];

        // One chunk: always the kernel.
        assert!(_use_rolling_kernels(&dense, true, true, one));
        assert!(_use_rolling_kernels(&sparse, true, true, one));
        // Chunked: the kernel only for dense windows.
        assert!(_use_rolling_kernels(&dense, true, true, &two));
        assert!(!_use_rolling_kernels(&sparse, true, true, &two));
        // Never for disjoint, non-monotonic, single or no windows.
        for chunks in [one, &two[..]] {
            assert!(!_use_rolling_kernels(&dense, false, true, chunks));
            assert!(!_use_rolling_kernels(&dense, true, false, chunks));
            assert!(!_use_rolling_kernels(&single, true, true, chunks));
            assert!(!_use_rolling_kernels(&vec![], true, true, chunks));
        }
    }
}
