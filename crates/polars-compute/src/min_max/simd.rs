use std::simd::prelude::*;
use std::simd::{Select, SimdElement};

use polars_arrow::array::PrimitiveArray;
use polars_arrow::bitmap::bitmask::BitMask;
use polars_arrow::types::{NativeType, PrimitiveType};
use polars_utils::min_max::MinMax;

use super::{MinMaxKernel, MinMaxSliceKernel};

fn scalar_reduce_min_propagate_nan<T: MinMax + Copy, const N: usize>(arr: &[T; N]) -> T {
    let it = arr.iter().copied();
    it.reduce(MinMax::min_propagate_nan).unwrap()
}

fn scalar_reduce_max_propagate_nan<T: MinMax + Copy, const N: usize>(arr: &[T; N]) -> T {
    let it = arr.iter().copied();
    it.reduce(MinMax::max_propagate_nan).unwrap()
}

/// Folds `chunks` into `state`, where `load(i, chunk)` turns the `i`-th chunk into a state.
///
/// With a single running state every step waits for the previous one, so the loop is bound by
/// the latency of `f` (for floats that includes the NaN handling) rather than its throughput.
/// Four independent states let consecutive steps overlap. 8- to 32-bit integer min/max is a single
/// instruction that already keeps up, so those types keep one state.
fn fold_chunks<const N: usize, T: NativeType, S, F, L>(
    chunks: &[[T; N]],
    mut state: S,
    f: &mut F,
    mut load: L,
) -> S
where
    S: Copy,
    F: FnMut(S, S) -> S,
    L: FnMut(usize, &[T; N]) -> S,
{
    let split = matches!(
        T::PRIMITIVE,
        PrimitiveType::Int64
            | PrimitiveType::UInt64
            | PrimitiveType::Float32
            | PrimitiveType::Float64
    );
    let (quads, rest) = if split {
        chunks.as_chunks::<4>()
    } else {
        (&[][..], chunks)
    };
    if !quads.is_empty() {
        let mut acc = [state; 4];
        for (i, quad) in quads.iter().enumerate() {
            for (j, (a, c)) in acc.iter_mut().zip(quad).enumerate() {
                *a = f(*a, load(4 * i + j, c));
            }
        }
        let lo = f(acc[0], acc[1]);
        let hi = f(acc[2], acc[3]);
        state = f(lo, hi);
    }
    for (i, c) in rest.iter().enumerate() {
        state = f(state, load(4 * quads.len() + i, c));
    }
    state
}

/// Reject all-null arrays before borrowing their validity, so the array's cached
/// null count is retained on this path.
fn array_mask<T: NativeType>(arr: &PrimitiveArray<T>) -> Option<Option<BitMask<'_>>> {
    match arr.validity() {
        Some(validity) if validity.unset_bits() == arr.len() => None,
        validity => Some(validity.map(BitMask::from_bitmap)),
    }
}

/// A mask sliced out of an array may have no valid values even if the array does.
fn slice_mask(mask: Option<BitMask<'_>>) -> Option<Option<BitMask<'_>>> {
    if mask.is_some_and(|m| m.unset_bits() == m.len()) {
        None
    } else {
        Some(mask)
    }
}

// The callers reject wholly null masks using array_mask or slice_mask.
fn fold_agg_kernel<const N: usize, T, F>(
    arr: &[T],
    validity: Option<BitMask<'_>>,
    scalar_identity: T,
    mut simd_f: F,
) -> Option<Simd<T, N>>
where
    T: SimdElement + NativeType,
    F: FnMut(Simd<T, N>, Simd<T, N>) -> Simd<T, N>,
{
    if arr.is_empty() {
        return None;
    }

    let (arr_chunks, arr_rest) = arr.as_chunks::<N>();

    let identity = Simd::splat(scalar_identity);
    let mut state = identity;
    if let Some(mask) = validity {
        state = fold_chunks(arr_chunks, state, &mut simd_f, |i, c| {
            let m: Mask<T::Mask, N> = mask.get_simd(i * N);
            m.select(Simd::from_slice(c), identity)
        });
        if !arr_rest.is_empty() {
            let mut rest: [T; N] = identity.to_array();
            rest[..arr_rest.len()].copy_from_slice(arr_rest);
            let m: Mask<T::Mask, N> = mask.get_simd(arr_chunks.len() * N);
            state = simd_f(state, m.select(Simd::from_array(rest), identity));
        }
    } else {
        state = fold_chunks(arr_chunks, state, &mut simd_f, |_, c| Simd::from_slice(c));
        if !arr_rest.is_empty() {
            let mut rest: [T; N] = identity.to_array();
            rest[..arr_rest.len()].copy_from_slice(arr_rest);
            state = simd_f(state, Simd::from_array(rest));
        }
    }

    Some(state)
}

fn fold_agg_min_max_kernel<const N: usize, T, F>(
    arr: &[T],
    validity: Option<BitMask<'_>>,
    min_scalar_identity: T,
    max_scalar_identity: T,
    mut simd_f: F,
) -> Option<(Simd<T, N>, Simd<T, N>)>
where
    T: SimdElement + NativeType,
    F: FnMut((Simd<T, N>, Simd<T, N>), (Simd<T, N>, Simd<T, N>)) -> (Simd<T, N>, Simd<T, N>),
{
    if arr.is_empty() {
        return None;
    }

    let (arr_chunks, arr_rest) = arr.as_chunks::<N>();

    let min_identity = Simd::splat(min_scalar_identity);
    let max_identity = Simd::splat(max_scalar_identity);
    let mut state = (min_identity, max_identity);
    if let Some(mask) = validity {
        state = fold_chunks(arr_chunks, state, &mut simd_f, |i, c| {
            let m: Mask<T::Mask, N> = mask.get_simd(i * N);
            let slice = Simd::from_slice(c);
            (m.select(slice, min_identity), m.select(slice, max_identity))
        });
        if !arr_rest.is_empty() {
            let mut min_rest: [T; N] = min_identity.to_array();
            let mut max_rest: [T; N] = max_identity.to_array();
            min_rest[..arr_rest.len()].copy_from_slice(arr_rest);
            max_rest[..arr_rest.len()].copy_from_slice(arr_rest);

            let m: Mask<T::Mask, N> = mask.get_simd(arr_chunks.len() * N);

            let min_rest = Simd::from_array(min_rest);
            let max_rest = Simd::from_array(max_rest);

            state = simd_f(
                state,
                (
                    m.select(min_rest, min_identity),
                    m.select(max_rest, max_identity),
                ),
            );
        }
    } else {
        state = fold_chunks(arr_chunks, state, &mut simd_f, |_, c| {
            let slice = Simd::from_slice(c);
            (slice, slice)
        });
        if !arr_rest.is_empty() {
            let mut min_rest: [T; N] = min_identity.to_array();
            let mut max_rest: [T; N] = max_identity.to_array();
            min_rest[..arr_rest.len()].copy_from_slice(arr_rest);
            max_rest[..arr_rest.len()].copy_from_slice(arr_rest);

            let min_rest = Simd::from_array(min_rest);
            let max_rest = Simd::from_array(max_rest);

            state = simd_f(state, (min_rest, max_rest));
        }
    }

    Some(state)
}

macro_rules! impl_min_max_kernel_int {
    ($T:ty, $N:literal) => {
        impl MinMaxKernel for PrimitiveArray<$T> {
            type Scalar<'a> = $T;

            fn min_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self.values(), array_mask(self)?, <$T>::MAX, |a, b| {
                    a.simd_min(b)
                })
                .map(|s| s.reduce_min())
            }

            fn max_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self.values(), array_mask(self)?, <$T>::MIN, |a, b| {
                    a.simd_max(b)
                })
                .map(|s| s.reduce_max())
            }

            fn min_max_ignore_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self.values(),
                    array_mask(self)?,
                    <$T>::MAX,
                    <$T>::MIN,
                    |(cmin, cmax), (min, max)| (cmin.simd_min(min), cmax.simd_max(max)),
                )
                .map(|(min, max)| (min.reduce_min(), max.reduce_max()))
            }

            fn min_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                self.min_ignore_nan_kernel()
            }

            fn max_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                self.max_ignore_nan_kernel()
            }

            fn min_max_propagate_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                self.min_max_ignore_nan_kernel()
            }
        }

        impl MinMaxKernel for [$T] {
            type Scalar<'a> = $T;

            fn min_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::MAX, |a, b| a.simd_min(b))
                    .map(|s| s.reduce_min())
            }

            fn max_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::MIN, |a, b| a.simd_max(b))
                    .map(|s| s.reduce_max())
            }

            fn min_max_ignore_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self,
                    None,
                    <$T>::MAX,
                    <$T>::MIN,
                    |(cmin, cmax), (min, max)| (cmin.simd_min(min), cmax.simd_max(max)),
                )
                .map(|(min, max)| (min.reduce_min(), max.reduce_max()))
            }

            fn min_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                self.min_ignore_nan_kernel()
            }

            fn max_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                self.max_ignore_nan_kernel()
            }

            fn min_max_propagate_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                self.min_max_ignore_nan_kernel()
            }
        }

        impl MinMaxSliceKernel for $T {
            fn min_ignore_nan_masked(vals: &[Self], mask: Option<BitMask<'_>>) -> Option<Self> {
                fold_agg_kernel::<$N, $T, _>(vals, slice_mask(mask)?, <$T>::MAX, |a, b| {
                    a.simd_min(b)
                })
                .map(|s| s.reduce_min())
            }

            fn max_ignore_nan_masked(vals: &[Self], mask: Option<BitMask<'_>>) -> Option<Self> {
                fold_agg_kernel::<$N, $T, _>(vals, slice_mask(mask)?, <$T>::MIN, |a, b| {
                    a.simd_max(b)
                })
                .map(|s| s.reduce_max())
            }
        }
    };
}

impl_min_max_kernel_int!(u8, 32);
impl_min_max_kernel_int!(u16, 16);
impl_min_max_kernel_int!(u32, 16);
impl_min_max_kernel_int!(u64, 8);
impl_min_max_kernel_int!(i8, 32);
impl_min_max_kernel_int!(i16, 16);
impl_min_max_kernel_int!(i32, 16);
impl_min_max_kernel_int!(i64, 8);

macro_rules! impl_min_max_kernel_float {
    ($T:ty, $N:literal) => {
        impl MinMaxKernel for PrimitiveArray<$T> {
            type Scalar<'a> = $T;

            fn min_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self.values(), array_mask(self)?, <$T>::NAN, |a, b| {
                    a.simd_min(b)
                })
                .map(|s| s.reduce_min())
            }

            fn max_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self.values(), array_mask(self)?, <$T>::NAN, |a, b| {
                    a.simd_max(b)
                })
                .map(|s| s.reduce_max())
            }

            fn min_max_ignore_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self.values(),
                    array_mask(self)?,
                    <$T>::NAN,
                    <$T>::NAN,
                    |(cmin, cmax), (min, max)| (cmin.simd_min(min), cmax.simd_max(max)),
                )
                .map(|(min, max)| (min.reduce_min(), max.reduce_max()))
            }

            fn min_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(
                    self.values(),
                    array_mask(self)?,
                    <$T>::INFINITY,
                    |a, b| (a.simd_lt(b) | a.simd_ne(a)).select(a, b),
                )
                .map(|s| scalar_reduce_min_propagate_nan(s.as_array()))
            }

            fn max_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(
                    self.values(),
                    array_mask(self)?,
                    <$T>::NEG_INFINITY,
                    |a, b| (a.simd_gt(b) | a.simd_ne(a)).select(a, b),
                )
                .map(|s| scalar_reduce_max_propagate_nan(s.as_array()))
            }

            fn min_max_propagate_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self.values(),
                    array_mask(self)?,
                    <$T>::INFINITY,
                    <$T>::NEG_INFINITY,
                    |(cmin, cmax), (min, max)| {
                        (
                            (cmin.simd_lt(min) | cmin.simd_ne(cmin)).select(cmin, min),
                            (cmax.simd_gt(max) | cmax.simd_ne(cmax)).select(cmax, max),
                        )
                    },
                )
                .map(|(min, max)| {
                    (
                        scalar_reduce_min_propagate_nan(min.as_array()),
                        scalar_reduce_max_propagate_nan(max.as_array()),
                    )
                })
            }
        }

        impl MinMaxKernel for [$T] {
            type Scalar<'a> = $T;

            fn min_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::NAN, |a, b| a.simd_min(b))
                    .map(|s| s.reduce_min())
            }

            fn max_ignore_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::NAN, |a, b| a.simd_max(b))
                    .map(|s| s.reduce_max())
            }

            fn min_max_ignore_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self,
                    None,
                    <$T>::NAN,
                    <$T>::NAN,
                    |(cmin, cmax), (min, max)| (cmin.simd_min(min), cmax.simd_max(max)),
                )
                .map(|(min, max)| (min.reduce_min(), max.reduce_max()))
            }

            fn min_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::INFINITY, |a, b| {
                    (a.simd_lt(b) | a.simd_ne(a)).select(a, b)
                })
                .map(|s| scalar_reduce_min_propagate_nan(s.as_array()))
            }

            fn max_propagate_nan_kernel(&self) -> Option<Self::Scalar<'_>> {
                fold_agg_kernel::<$N, $T, _>(self, None, <$T>::NEG_INFINITY, |a, b| {
                    (a.simd_gt(b) | a.simd_ne(a)).select(a, b)
                })
                .map(|s| scalar_reduce_max_propagate_nan(s.as_array()))
            }

            fn min_max_propagate_nan_kernel(&self) -> Option<(Self::Scalar<'_>, Self::Scalar<'_>)> {
                fold_agg_min_max_kernel::<$N, $T, _>(
                    self,
                    None,
                    <$T>::INFINITY,
                    <$T>::NEG_INFINITY,
                    |(cmin, cmax), (min, max)| {
                        (
                            (cmin.simd_lt(min) | cmin.simd_ne(cmin)).select(cmin, min),
                            (cmax.simd_gt(max) | cmax.simd_ne(cmax)).select(cmax, max),
                        )
                    },
                )
                .map(|(min, max)| {
                    (
                        scalar_reduce_min_propagate_nan(min.as_array()),
                        scalar_reduce_max_propagate_nan(max.as_array()),
                    )
                })
            }
        }

        impl MinMaxSliceKernel for $T {
            fn min_ignore_nan_masked(vals: &[Self], mask: Option<BitMask<'_>>) -> Option<Self> {
                fold_agg_kernel::<$N, $T, _>(vals, slice_mask(mask)?, <$T>::NAN, |a, b| {
                    a.simd_min(b)
                })
                .map(|s| s.reduce_min())
            }

            fn max_ignore_nan_masked(vals: &[Self], mask: Option<BitMask<'_>>) -> Option<Self> {
                fold_agg_kernel::<$N, $T, _>(vals, slice_mask(mask)?, <$T>::NAN, |a, b| {
                    a.simd_max(b)
                })
                .map(|s| s.reduce_max())
            }
        }
    };
}

impl_min_max_kernel_float!(f32, 16);
impl_min_max_kernel_float!(f64, 8);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn array_and_slice_min_max_with_nulls() {
        let mut values = [Some(0.0); 37];
        values[1] = None;
        values[6] = Some(-2.0);
        values[11] = Some(f64::NAN);
        values[36] = Some(4.0);
        let arr = PrimitiveArray::from(values);
        assert_eq!(arr.min_max_ignore_nan_kernel(), Some((-2.0, 4.0)));
        let (min, max) = arr.min_max_propagate_nan_kernel().unwrap();
        assert!(min.is_nan() && max.is_nan());

        let mask = BitMask::from_bitmap(arr.validity().unwrap());
        assert_eq!(
            f64::min_ignore_nan_masked(arr.values(), Some(mask)),
            Some(-2.0)
        );
        assert_eq!(
            f64::max_ignore_nan_masked(&arr.values()[1..2], Some(mask.sliced(1, 1))),
            None
        );
        assert_eq!(
            PrimitiveArray::<f64>::from([None; 37]).min_max_ignore_nan_kernel(),
            None
        );
    }
}
