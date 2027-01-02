// Some formulae:
//     mean_x = sum(weight[i] * x[i]) / sum(weight)
//     dp_xy = weighted sum of deviation products of variables x, y, written in
//             the paper as simply XY.
//     dp_xy = sum(weight[i] * (x[i] - mean_x) * (y[i] - mean_y))
//
//     cov(x, y) = dp_xy / sum(weight)
//     var(x) = cov(x, x)
//
// Algorithms from:
// Numerically stable parallel computation of (co-)variance.
// Schubert, E. & Gertz, M. (2018).
//
// Key equations from the paper:
// (17) for mean update, (23) for dp update (and also Table 1).
//
//
// For higher moments we refer to:
// Numerically Stable, Scalable Formulas for Parallel and Online Computation of
// Higher-Order Multivariate Central Moments with Arbitrary Weights.
// Pébay, P. & Terriberry, T. B. & Kolla, H. & Bennett J. (2016)
//
// Key equations from paper:
// (3.26) mean update, (3.27) moment update.
//
// Here we use mk to mean the weighted kth central moment:
//    mk = sum(weight[i] * (x[i] - mean_x)**k)
// Note that we'll use the terms m2 = dp = dp_xx if unambiguous.

#![allow(clippy::collapsible_else_if)]

use num_traits::AsPrimitive;
use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::bitmap::bitmask::BitMask;
use polars_arrow::types::NativeType;
use polars_utils::algebraic_ops::*;

const CHUNK_SIZE: usize = 128;
const MAX_POW2_F64: f64 = f64::from_bits(0x7fe0_0000_0000_0000);

#[inline]
fn pow2_scale(v: f64) -> f64 {
    let a = v.abs();
    if a == 0.0 {
        0.0
    } else if a.is_finite() {
        let exp = a.to_bits() & 0x7ff0_0000_0000_0000;
        if exp == 0 {
            f64::MIN_POSITIVE
        } else {
            f64::from_bits(exp)
        }
    } else {
        f64::NAN
    }
}

#[inline]
fn diff_pow2_scale(a: f64, b: f64) -> f64 {
    let d = a - b;
    if d.is_finite() {
        pow2_scale(d)
    } else if a.is_finite() && b.is_finite() {
        MAX_POW2_F64
    } else {
        f64::NAN
    }
}

#[inline(always)]
fn inv_pow2(scale: f64) -> f64 {
    debug_assert!(
        scale > 0.0 && scale < MAX_POW2_F64 && (scale.to_bits() & 0x000f_ffff_ffff_ffff) == 0
    );
    f64::from_bits(0x7fe0_0000_0000_0000 - scale.to_bits())
}

#[inline(always)]
fn scale_val(x: f64, scale: f64) -> f64 {
    debug_assert!(
        scale.is_finite() && scale > 0.0 && (scale.to_bits() & 0x000f_ffff_ffff_ffff) == 0
    );
    if scale < MAX_POW2_F64 {
        x * inv_pow2(scale)
    } else {
        x / scale
    }
}

#[inline(always)]
fn rescale_mean(mean: f64, old_scale: f64, new_scale: f64) -> f64 {
    if old_scale == 0.0 {
        scale_val(mean, new_scale)
    } else if old_scale == new_scale {
        mean
    } else {
        mean * scale_val(old_scale, new_scale)
    }
}

#[inline]
fn max_scale(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

#[inline]
fn combine_scales(mean_a: f64, scale_a: f64, mean_b: f64, scale_b: f64) -> (f64, f64, f64) {
    if scale_a == 0.0 && scale_b == 0.0 {
        let new_scale = diff_pow2_scale(mean_b, mean_a);
        if new_scale == 0.0 {
            return (mean_a, mean_b, 0.0);
        }
        return (
            scale_val(mean_a, new_scale),
            scale_val(mean_b, new_scale),
            new_scale,
        );
    }

    let base_scale = max_scale(scale_a, scale_b);
    let ma_base = rescale_mean(mean_a, scale_a, base_scale);
    let mb_base = rescale_mean(mean_b, scale_b, base_scale);

    let diff_base = mb_base - ma_base;
    let new_scale = if diff_base.is_finite() {
        let ad = diff_base.abs();
        if ad < 2.0 || base_scale == MAX_POW2_F64 {
            return (ma_base, mb_base, base_scale);
        }
        let s = pow2_scale(ad) * base_scale;
        if s.is_finite() && s < MAX_POW2_F64 {
            s
        } else {
            MAX_POW2_F64
        }
    } else {
        let raw_a = if scale_a == 0.0 {
            mean_a
        } else {
            mean_a * scale_a
        };
        let raw_b = if scale_b == 0.0 {
            mean_b
        } else {
            mean_b * scale_b
        };
        max_scale(base_scale, diff_pow2_scale(raw_b, raw_a))
    };

    (
        rescale_mean(mean_a, scale_a, new_scale),
        rescale_mean(mean_b, scale_b, new_scale),
        new_scale,
    )
}

#[derive(Default, Clone, Copy)]
struct ScaledMoments {
    weight: f64,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    scale: f64,
}

impl ScaledMoments {
    #[inline]
    fn nan(weight: f64) -> Self {
        Self {
            weight,
            mean: f64::NAN,
            m2: f64::NAN,
            m3: f64::NAN,
            m4: f64::NAN,
            scale: f64::NAN,
        }
    }

    #[inline(always)]
    fn rescale<const WITH_M4: bool>(&self, new_scale: f64) -> (f64, f64, f64) {
        if self.scale == 0.0 {
            (0.0, 0.0, 0.0)
        } else if self.scale == new_scale {
            (self.m2, self.m3, self.m4)
        } else {
            let r = scale_val(self.scale, new_scale);
            let r2 = r * r;
            (
                self.m2 * r2,
                self.m3 * (r2 * r),
                if WITH_M4 { self.m4 * (r2 * r2) } else { 0.0 },
            )
        }
    }

    #[inline(always)]
    fn accumulate<const WITH_M4: bool>(iter: impl Iterator<Item = f64>) -> (f64, f64, f64) {
        let (mut m2, mut m3, mut m4) = (0.0, 0.0, 0.0);
        for d in iter {
            let d2 = d * d;
            m2 = alg_add_f64(m2, d2);
            m3 = alg_add_f64(m3, d * d2);
            if WITH_M4 {
                m4 = alg_add_f64(m4, d2 * d2);
            }
        }
        (m2, m3, m4)
    }

    fn from_iter<const WITH_M4: bool>(
        mut iter: impl Iterator<Item = f64> + Clone,
        length: usize,
    ) -> Self {
        if length == 0 {
            return Self::default();
        }
        if length == 1 {
            return match iter.next() {
                None => Self::default(),
                Some(x) if x.is_finite() => Self {
                    weight: 1.0,
                    mean: x,
                    ..Self::default()
                },
                Some(_) => Self::nan(1.0),
            };
        }

        let weight = length as f64;
        let mut sum = -0.0;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for xi in iter.clone() {
            sum = alg_add_f64(sum, xi);
            if xi < min_v {
                min_v = xi;
            }
            if xi > max_v {
                max_v = xi;
            }
        }

        if !min_v.is_finite()
            || !max_v.is_finite()
            || (!sum.is_finite() && !iter.clone().all(f64::is_finite))
        {
            return Self::nan(weight);
        }

        let scale = diff_pow2_scale(max_v, min_v);
        if scale == 0.0 {
            return Self {
                weight,
                mean: min_v,
                ..Self::default()
            };
        }

        let max_abs = min_v.abs().max(max_v.abs());
        let raw_mean = sum / weight;
        let direct = sum.is_finite()
            && scale > f64::MIN_POSITIVE
            && max_abs <= 16.0 * scale
            && (sum == 0.0 || raw_mean.abs() >= f64::MIN_POSITIVE);

        let (mean, m2, m3, m4) = if direct {
            let mean_s = scale_val(raw_mean, scale);
            let (m2, m3, m4) = if scale < MAX_POW2_F64 {
                let inv = inv_pow2(scale);
                Self::accumulate::<WITH_M4>(iter.map(|xi| xi * inv - mean_s))
            } else {
                Self::accumulate::<WITH_M4>(iter.map(|xi| xi / MAX_POW2_F64 - mean_s))
            };
            (mean_s, m2, m3, m4)
        } else {
            // Shift by min_s before averaging/centering to avoid catastrophic cancellation
            // when offset >> spread, near f64::MAX, or on subnormals.
            let min_s = scale_val(min_v, scale);
            let (off, m2, m3, m4) = if scale < MAX_POW2_F64 {
                let inv = inv_pow2(scale);
                let off = alg_sum_f64(iter.clone().map(|xi| xi * inv - min_s)) / weight;
                let (m2, m3, m4) =
                    Self::accumulate::<WITH_M4>(iter.map(|xi| (xi * inv - min_s) - off));
                (off, m2, m3, m4)
            } else {
                let off = alg_sum_f64(iter.clone().map(|xi| xi / MAX_POW2_F64 - min_s)) / weight;
                let (m2, m3, m4) =
                    Self::accumulate::<WITH_M4>(iter.map(|xi| (xi / MAX_POW2_F64 - min_s) - off));
                (off, m2, m3, m4)
            };
            (min_s + off, m2, m3, m4)
        };

        Self {
            weight,
            mean,
            m2,
            m3,
            m4,
            scale,
        }
    }

    fn from_array<const WITH_M4: bool>(
        arr: &PrimitiveArray<f64>,
        start: usize,
        length: usize,
    ) -> Self {
        let validity = arr
            .validity()
            .cloned()
            .map(|v| v.sliced(start, length))
            .filter(|v| v.unset_bits() > 0);
        match validity {
            None => {
                let slice = &arr.values().as_slice()[start..][..length];
                Self::from_iter::<WITH_M4>(slice.iter().copied(), slice.len())
            },
            Some(validity) => {
                let iter = arr.values()[start..][..length]
                    .iter()
                    .copied()
                    .zip(validity.iter())
                    .filter_map(|(x, v)| v.then_some(x));
                Self::from_iter::<WITH_M4>(iter, validity.set_bits())
            },
        }
    }

    #[inline(always)]
    fn pebay_insert_one<const WITH_M4: bool>(&mut self, delta: f64) {
        let w = self.weight;
        let new_weight = w + 1.0;
        let delta_w = delta / new_weight;
        let weight_diff = w - 1.0;
        let m2_update = w * delta * delta_w;

        if WITH_M4 {
            self.m4 += delta_w
                * (delta_w * (m2_update * (w * weight_diff + 1.0) + 6.0 * self.m2) - 4.0 * self.m3);
        }
        self.m3 += delta_w * (m2_update * weight_diff - 3.0 * self.m2);
        self.m2 += m2_update;
        self.mean += delta_w;
        self.weight = new_weight;
    }

    #[inline(always)]
    fn pebay_combine<const WITH_M4: bool>(
        &mut self,
        other_weight: f64,
        other_mean: f64,
        b2: f64,
        b3: f64,
        b4: f64,
    ) {
        let wa = self.weight;
        let wb = other_weight;
        let new_weight = wa + wb;
        let delta = other_mean - self.mean;
        let delta_w = delta / new_weight;
        let other_delta = wb * delta_w;

        let weight_diff = wa - wb;
        let wa_b2 = wa * b2;
        let wb_a2 = wb * self.m2;
        let m2_update = wa * delta * other_delta;

        if WITH_M4 {
            self.m4 += b4
                + delta_w
                    * (delta_w
                        * (m2_update * (wa * weight_diff + wb * wb)
                            + 6.0 * (wa * wa_b2 + wb * wb_a2))
                        + 4.0 * (wa * b3 - wb * self.m3));
        }
        self.m3 += b3 + delta_w * (m2_update * weight_diff + 3.0 * (wa_b2 - wb_a2));
        self.m2 += b2 + m2_update;
        self.mean += other_delta;
        self.weight = new_weight;
    }

    #[inline]
    fn insert_one<const WITH_M4: bool>(&mut self, x: f64) {
        if self.scale > 0.0 && self.scale < MAX_POW2_F64 {
            let delta_s = x * inv_pow2(self.scale) - self.mean;
            if delta_s.abs() < 2.0 {
                self.pebay_insert_one::<WITH_M4>(delta_s);
                return;
            }
        }
        self.insert_one_slow::<WITH_M4>(x);
    }

    #[cold]
    #[inline(never)]
    fn insert_one_slow<const WITH_M4: bool>(&mut self, x: f64) {
        if self.weight == 0.0 {
            *self = if x.is_finite() {
                Self {
                    weight: 1.0,
                    mean: x,
                    ..Self::default()
                }
            } else {
                Self::nan(1.0)
            };
            return;
        }
        if !x.is_finite() || !self.mean.is_finite() || !self.scale.is_finite() {
            *self = Self::nan(self.weight + 1.0);
            return;
        }

        let (mean_a, x_s, new_scale) = combine_scales(self.mean, self.scale, x, 0.0);
        if new_scale == 0.0 {
            self.weight += 1.0;
            return;
        }

        (self.m2, self.m3, self.m4) = self.rescale::<WITH_M4>(new_scale);
        self.mean = mean_a;
        self.scale = new_scale;
        self.pebay_insert_one::<WITH_M4>(x_s - mean_a);
    }

    #[inline]
    fn combine<const WITH_M4: bool>(&mut self, other: &Self) {
        if other.weight == 0.0 {
            return;
        }
        if self.weight == 0.0 {
            *self = *other;
            return;
        }
        if self.scale == other.scale && self.scale > 0.0 {
            let delta_s = other.mean - self.mean;
            if delta_s.is_finite() && (delta_s.abs() < 2.0 || self.scale == MAX_POW2_F64) {
                self.pebay_combine::<WITH_M4>(
                    other.weight,
                    other.mean,
                    other.m2,
                    other.m3,
                    other.m4,
                );
                return;
            }
        }
        self.combine_slow::<WITH_M4>(other);
    }

    #[cold]
    #[inline(never)]
    fn combine_slow<const WITH_M4: bool>(&mut self, other: &Self) {
        if !self.mean.is_finite()
            || !other.mean.is_finite()
            || !self.scale.is_finite()
            || !other.scale.is_finite()
        {
            *self = Self::nan(self.weight + other.weight);
            return;
        }

        let (mean_a, mean_b, new_scale) =
            combine_scales(self.mean, self.scale, other.mean, other.scale);
        if new_scale == 0.0 {
            self.weight += other.weight;
            return;
        }

        (self.m2, self.m3, self.m4) = self.rescale::<WITH_M4>(new_scale);
        let (b2, b3, b4) = other.rescale::<WITH_M4>(new_scale);
        self.mean = mean_a;
        self.scale = new_scale;
        self.pebay_combine::<WITH_M4>(other.weight, mean_b, b2, b3, b4);
    }
}

#[derive(Default, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)] // For serialization, don't change struct member order.
pub struct VarState {
    weight: f64,
    mean: f64,
    dp: f64,
}

#[derive(Default, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)] // For serialization, don't change struct member order.
pub struct CovState {
    weight: f64,
    mean_x: f64,
    mean_y: f64,
    dp_xy: f64,
}

#[derive(Default, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)] // For serialization, don't change struct member order.
pub struct PearsonState {
    weight: f64,
    mean_x: f64,
    mean_y: f64,
    dp_xx: f64,
    dp_xy: f64,
    dp_yy: f64,
}

impl VarState {
    fn new(x: &[f64]) -> Self {
        if x.is_empty() {
            return Self::default();
        }

        let weight = x.len() as f64;
        let mean = alg_sum_f64(x.iter().copied()) / weight;
        Self {
            weight,
            mean,
            dp: alg_sum_f64(x.iter().map(|&xi| (xi - mean) * (xi - mean))),
        }
    }

    fn clear_zero_weight_nan(&mut self) {
        // Clear NaNs due to division by zero.
        if self.weight == 0.0 {
            self.mean = 0.0;
            self.dp = 0.0;
        }
    }

    pub fn insert_one(&mut self, x: f64) {
        // Just a specialized version of
        // self.combine(&Self { weight: 1.0, mean: x, dp: 0.0 })
        let new_weight = self.weight + 1.0;
        let delta_mean = x - self.mean;
        let new_mean = self.mean + delta_mean / new_weight;
        self.dp += (x - new_mean) * delta_mean;
        self.weight = new_weight;
        self.mean = new_mean;
        self.clear_zero_weight_nan();
    }

    pub fn combine(&mut self, other: &Self) {
        if other.weight == 0.0 {
            return;
        }

        let new_weight = self.weight + other.weight;
        let other_weight_frac = other.weight / new_weight;
        let delta_mean = other.mean - self.mean;
        let new_mean = self.mean + delta_mean * other_weight_frac;
        self.dp += other.dp + other.weight * (other.mean - new_mean) * delta_mean;
        self.weight = new_weight;
        self.mean = new_mean;
        self.clear_zero_weight_nan();
    }

    pub fn finalize(&self, ddof: u8) -> Option<f64> {
        if self.weight <= ddof as f64 {
            None
        } else {
            let var = self.dp / (self.weight - ddof as f64);
            Some(if var < 0.0 {
                // Variance can't be negative, except through numerical instability.
                // We don't use f64::max here so we propagate nans.
                0.0
            } else {
                var
            })
        }
    }
}

impl CovState {
    pub fn weight(&self) -> f64 {
        self.weight
    }

    fn new(x: &[f64], y: &[f64]) -> Self {
        assert!(x.len() == y.len());
        if x.is_empty() {
            return Self::default();
        }

        let weight = x.len() as f64;
        let mean_x = alg_sum_f64(x.iter().copied()) / weight;
        let mean_y = alg_sum_f64(y.iter().copied()) / weight;
        Self {
            weight,
            mean_x,
            mean_y,
            dp_xy: alg_sum_f64(
                x.iter()
                    .zip(y)
                    .map(|(&xi, &yi)| (xi - mean_x) * (yi - mean_y)),
            ),
        }
    }

    pub fn insert_one(&mut self, x: f64, y: f64) {
        let new_weight = self.weight + 1.0;
        let new_weight_frac = 1.0 / new_weight;
        let delta_mean_x = x - self.mean_x;
        let delta_mean_y = y - self.mean_y;
        let new_mean_x = self.mean_x + delta_mean_x * new_weight_frac;
        let new_mean_y = self.mean_y + delta_mean_y * new_weight_frac;
        self.dp_xy += (x - new_mean_x) * delta_mean_y;
        self.weight = new_weight;
        self.mean_x = new_mean_x;
        self.mean_y = new_mean_y;
    }

    pub fn combine(&mut self, other: &Self) {
        if other.weight == 0.0 {
            return;
        } else if self.weight == 0.0 {
            *self = other.clone();
            return;
        }

        let new_weight = self.weight + other.weight;
        let other_weight_frac = other.weight / new_weight;
        let delta_mean_x = other.mean_x - self.mean_x;
        let delta_mean_y = other.mean_y - self.mean_y;
        let new_mean_x = self.mean_x + delta_mean_x * other_weight_frac;
        let new_mean_y = self.mean_y + delta_mean_y * other_weight_frac;
        self.dp_xy += other.dp_xy + other.weight * (other.mean_x - new_mean_x) * delta_mean_y;
        self.weight = new_weight;
        self.mean_x = new_mean_x;
        self.mean_y = new_mean_y;
    }

    pub fn finalize(&self, ddof: u8) -> Option<f64> {
        if self.weight <= ddof as f64 {
            None
        } else {
            Some(self.dp_xy / (self.weight - ddof as f64))
        }
    }
}

impl PearsonState {
    pub fn weight(&self) -> f64 {
        self.weight
    }

    fn new(x: &[f64], y: &[f64]) -> Self {
        assert!(x.len() == y.len());
        if x.is_empty() {
            return Self::default();
        }

        let weight = x.len() as f64;
        let mean_x = alg_sum_f64(x.iter().copied()) / weight;
        let mean_y = alg_sum_f64(y.iter().copied()) / weight;
        let mut dp_xx = 0.0;
        let mut dp_xy = 0.0;
        let mut dp_yy = 0.0;
        for (xi, yi) in x.iter().zip(y.iter()) {
            dp_xx = alg_add_f64(dp_xx, (xi - mean_x) * (xi - mean_x));
            dp_xy = alg_add_f64(dp_xy, (xi - mean_x) * (yi - mean_y));
            dp_yy = alg_add_f64(dp_yy, (yi - mean_y) * (yi - mean_y));
        }
        Self {
            weight,
            mean_x,
            mean_y,
            dp_xx,
            dp_xy,
            dp_yy,
        }
    }

    pub fn insert_one(&mut self, x: f64, y: f64) {
        let new_weight = self.weight + 1.0;
        let new_weight_frac = 1.0 / new_weight;
        let delta_mean_x = x - self.mean_x;
        let delta_mean_y = y - self.mean_y;
        let new_mean_x = self.mean_x + delta_mean_x * new_weight_frac;
        let new_mean_y = self.mean_y + delta_mean_y * new_weight_frac;
        self.dp_xx += (x - new_mean_x) * delta_mean_x;
        self.dp_xy += (x - new_mean_x) * delta_mean_y;
        self.dp_yy += (y - new_mean_y) * delta_mean_y;
        self.weight = new_weight;
        self.mean_x = new_mean_x;
        self.mean_y = new_mean_y;
    }

    pub fn combine(&mut self, other: &Self) {
        if other.weight == 0.0 {
            return;
        } else if self.weight == 0.0 {
            *self = other.clone();
            return;
        }

        let new_weight = self.weight + other.weight;
        let other_weight_frac = other.weight / new_weight;
        let delta_mean_x = other.mean_x - self.mean_x;
        let delta_mean_y = other.mean_y - self.mean_y;
        let new_mean_x = self.mean_x + delta_mean_x * other_weight_frac;
        let new_mean_y = self.mean_y + delta_mean_y * other_weight_frac;
        self.dp_xx += other.dp_xx + other.weight * (other.mean_x - new_mean_x) * delta_mean_x;
        self.dp_xy += other.dp_xy + other.weight * (other.mean_x - new_mean_x) * delta_mean_y;
        self.dp_yy += other.dp_yy + other.weight * (other.mean_y - new_mean_y) * delta_mean_y;
        self.weight = new_weight;
        self.mean_x = new_mean_x;
        self.mean_y = new_mean_y;
    }

    pub fn finalize(&self) -> f64 {
        let denom_sq = self.dp_xx * self.dp_yy;
        if denom_sq > 0.0 {
            self.dp_xy / denom_sq.sqrt()
        } else {
            f64::NAN
        }
    }
}

#[derive(Default, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)] // For serialization, don't change struct member order.
pub struct SkewState {
    weight: f64,
    mean: f64,
    m2: f64,
    m3: f64,
    scale: f64,
}

impl SkewState {
    #[inline]
    fn from_scaled(s: ScaledMoments) -> Self {
        Self {
            weight: s.weight,
            mean: s.mean,
            m2: s.m2,
            m3: s.m3,
            scale: s.scale,
        }
    }

    #[inline]
    fn to_scaled(&self) -> ScaledMoments {
        ScaledMoments {
            weight: self.weight,
            mean: self.mean,
            m2: self.m2,
            m3: self.m3,
            m4: 0.0,
            scale: self.scale,
        }
    }

    #[inline]
    fn new(x: &[f64]) -> Self {
        Self::from_iter(x.iter().copied(), x.len())
    }

    #[inline]
    fn from_iter(iter: impl Iterator<Item = f64> + Clone, length: usize) -> Self {
        Self::from_scaled(ScaledMoments::from_iter::<false>(iter, length))
    }

    pub fn from_array(arr: &PrimitiveArray<f64>, start: usize, length: usize) -> Self {
        Self::from_scaled(ScaledMoments::from_array::<false>(arr, start, length))
    }

    #[inline]
    pub fn insert_one(&mut self, x: f64) {
        let mut s = self.to_scaled();
        s.insert_one::<false>(x);
        *self = Self::from_scaled(s);
    }

    #[inline]
    pub fn combine(&mut self, other: &Self) {
        let mut s = self.to_scaled();
        s.combine::<false>(&other.to_scaled());
        *self = Self::from_scaled(s);
    }

    pub fn finalize(&self, bias: bool) -> Option<f64> {
        if bias {
            if self.weight == 0.0 {
                return None;
            }
        } else if self.weight <= 2.0 {
            return None;
        }

        let biased_est = if !self.mean.is_finite()
            || !self.scale.is_finite()
            || !self.m2.is_finite()
            || !self.m3.is_finite()
            || self.scale == 0.0
        {
            f64::NAN
        } else {
            let m2 = self.m2 / self.weight;
            let m3 = self.m3 / self.weight;
            let is_zero = m2 <= (f64::EPSILON * self.mean).powi(2);
            if is_zero { f64::NAN } else { m3 / m2.powf(1.5) }
        };

        if bias {
            Some(biased_est)
        } else {
            let correction = (self.weight * (self.weight - 1.0)).sqrt() / (self.weight - 2.0);
            Some(correction * biased_est)
        }
    }
}

#[derive(Default, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)] // For serialization, don't change struct member order.
pub struct KurtosisState {
    weight: f64,
    mean: f64,
    m2: f64,
    m3: f64,
    m4: f64,
    scale: f64,
}

impl KurtosisState {
    #[inline]
    fn from_scaled(s: ScaledMoments) -> Self {
        Self {
            weight: s.weight,
            mean: s.mean,
            m2: s.m2,
            m3: s.m3,
            m4: s.m4,
            scale: s.scale,
        }
    }

    #[inline]
    fn to_scaled(&self) -> ScaledMoments {
        ScaledMoments {
            weight: self.weight,
            mean: self.mean,
            m2: self.m2,
            m3: self.m3,
            m4: self.m4,
            scale: self.scale,
        }
    }

    #[inline]
    pub fn new(x: &[f64]) -> Self {
        Self::from_iter(x.iter().copied(), x.len())
    }

    #[inline]
    pub fn from_iter(iter: impl Iterator<Item = f64> + Clone, length: usize) -> Self {
        Self::from_scaled(ScaledMoments::from_iter::<true>(iter, length))
    }

    pub fn from_array(arr: &PrimitiveArray<f64>, start: usize, length: usize) -> Self {
        Self::from_scaled(ScaledMoments::from_array::<true>(arr, start, length))
    }

    #[inline]
    pub fn insert_one(&mut self, x: f64) {
        let mut s = self.to_scaled();
        s.insert_one::<true>(x);
        *self = Self::from_scaled(s);
    }

    #[inline]
    pub fn combine(&mut self, other: &Self) {
        let mut s = self.to_scaled();
        s.combine::<true>(&other.to_scaled());
        *self = Self::from_scaled(s);
    }

    pub fn finalize(&self, fisher: bool, bias: bool) -> Option<f64> {
        if bias {
            if self.weight == 0.0 {
                return None;
            }
        } else if self.weight <= 3.0 {
            return None;
        }

        let biased_est = if !self.mean.is_finite()
            || !self.scale.is_finite()
            || !self.m2.is_finite()
            || !self.m4.is_finite()
            || self.scale == 0.0
        {
            f64::NAN
        } else {
            let m4 = self.m4 / self.weight;
            let m2 = self.m2 / self.weight;
            let is_zero = m2 <= (f64::EPSILON * self.mean).powi(2);
            if is_zero { f64::NAN } else { m4 / (m2 * m2) }
        };

        let out = if bias {
            biased_est
        } else {
            let n = self.weight;
            let nm1_nm2 = (n - 1.0) / (n - 2.0);
            let np1_nm3 = (n + 1.0) / (n - 3.0);
            let nm1_nm3 = (n - 1.0) / (n - 3.0);
            nm1_nm2 * (np1_nm3 * biased_est - 3.0 * nm1_nm3) + 3.0
        };

        if fisher { Some(out - 3.0) } else { Some(out) }
    }
}

fn chunk_as_float<T, I, F>(it: I, mut f: F)
where
    T: NativeType + AsPrimitive<f64>,
    I: IntoIterator<Item = T>,
    F: FnMut(&[f64]),
{
    let mut chunk = [0.0; CHUNK_SIZE];
    let mut i = 0;
    for val in it {
        if i >= CHUNK_SIZE {
            f(&chunk);
            i = 0;
        }
        chunk[i] = val.as_();
        i += 1;
    }
    if i > 0 {
        f(&chunk[..i]);
    }
}

fn chunk_as_float_binary<T, U, I, F>(it: I, mut f: F)
where
    T: NativeType + AsPrimitive<f64>,
    U: NativeType + AsPrimitive<f64>,
    I: IntoIterator<Item = (T, U)>,
    F: FnMut(&[f64], &[f64]),
{
    let mut left_chunk = [0.0; CHUNK_SIZE];
    let mut right_chunk = [0.0; CHUNK_SIZE];
    let mut i = 0;
    for (l, r) in it {
        if i >= CHUNK_SIZE {
            f(&left_chunk, &right_chunk);
            i = 0;
        }
        left_chunk[i] = l.as_();
        right_chunk[i] = r.as_();
        i += 1;
    }
    if i > 0 {
        f(&left_chunk[..i], &right_chunk[..i]);
    }
}

pub fn var<T>(arr: &PrimitiveArray<T>) -> VarState
where
    T: NativeType + AsPrimitive<f64>,
{
    let validity = arr.validity().filter(|_| arr.has_nulls());
    var_values(arr.values(), validity.map(BitMask::from_bitmap))
}

/// The variance state of the valid `values`.
pub fn var_values<T>(values: &[T], validity: Option<BitMask<'_>>) -> VarState
where
    T: NativeType + AsPrimitive<f64>,
{
    let mut out = VarState::default();
    match validity {
        None => chunk_as_float(values.iter().copied(), |chunk| {
            out.combine(&VarState::new(chunk))
        }),
        Some(validity) => chunk_as_float(validity.true_idx_iter().map(|i| values[i]), |chunk| {
            out.combine(&VarState::new(chunk))
        }),
    }
    out
}

pub fn cov<T, U>(x: &PrimitiveArray<T>, y: &PrimitiveArray<U>) -> CovState
where
    T: NativeType + AsPrimitive<f64>,
    U: NativeType + AsPrimitive<f64>,
{
    assert!(x.len() == y.len());
    let mut out = CovState::default();
    if x.has_nulls() || y.has_nulls() {
        chunk_as_float_binary(
            x.iter()
                .zip(y.iter())
                .filter_map(|(l, r)| l.copied().zip(r.copied())),
            |l, r| out.combine(&CovState::new(l, r)),
        );
    } else {
        chunk_as_float_binary(
            x.values().iter().copied().zip(y.values().iter().copied()),
            |l, r| out.combine(&CovState::new(l, r)),
        );
    }
    out
}

pub fn pearson_corr<T, U>(x: &PrimitiveArray<T>, y: &PrimitiveArray<U>) -> PearsonState
where
    T: NativeType + AsPrimitive<f64>,
    U: NativeType + AsPrimitive<f64>,
{
    assert!(x.len() == y.len());
    let mut out = PearsonState::default();
    if x.has_nulls() || y.has_nulls() {
        chunk_as_float_binary(
            x.iter()
                .zip(y.iter())
                .filter_map(|(l, r)| l.copied().zip(r.copied())),
            |l, r| out.combine(&PearsonState::new(l, r)),
        );
    } else {
        chunk_as_float_binary(
            x.values().iter().copied().zip(y.values().iter().copied()),
            |l, r| out.combine(&PearsonState::new(l, r)),
        );
    }
    out
}

pub fn skew<T>(arr: &PrimitiveArray<T>) -> SkewState
where
    T: NativeType + AsPrimitive<f64>,
{
    let mut out = SkewState::default();
    if arr.has_nulls() {
        chunk_as_float(arr.non_null_values_iter(), |chunk| {
            out.combine(&SkewState::new(chunk))
        });
    } else {
        chunk_as_float(arr.values().iter().copied(), |chunk| {
            out.combine(&SkewState::new(chunk))
        });
    }
    out
}

pub fn kurtosis<T>(arr: &PrimitiveArray<T>) -> KurtosisState
where
    T: NativeType + AsPrimitive<f64>,
{
    let mut out = KurtosisState::default();
    if arr.has_nulls() {
        chunk_as_float(arr.non_null_values_iter(), |chunk| {
            out.combine(&KurtosisState::new(chunk))
        });
    } else {
        chunk_as_float(arr.values().iter().copied(), |chunk| {
            out.combine(&KurtosisState::new(chunk))
        });
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_opt_close(actual: Option<f64>, expected: Option<f64>, tol: f64) {
        match (actual, expected) {
            (None, None) => {},
            (Some(a), Some(e)) if e.is_nan() => assert!(a.is_nan(), "expected NaN, got {a}"),
            (Some(a), Some(e)) => {
                assert!(
                    (a - e).abs() <= tol,
                    "expected {e}, got {a} (diff = {})",
                    (a - e).abs()
                );
            },
            _ => panic!("expected {expected:?}, got {actual:?}"),
        }
    }

    fn check_all_paths(
        values: &[f64],
        expected_skew: Option<f64>,
        expected_kurt: Option<f64>,
        tol: f64,
    ) {
        let mut online_s = SkewState::default();
        let mut online_k = KurtosisState::default();
        for &v in values {
            online_s.insert_one(v);
            online_k.insert_one(v);
        }

        assert_opt_close(SkewState::new(values).finalize(true), expected_skew, tol);
        assert_opt_close(online_s.finalize(true), expected_skew, tol);
        assert_opt_close(
            KurtosisState::new(values).finalize(true, true),
            expected_kurt,
            tol,
        );
        assert_opt_close(online_k.finalize(true, true), expected_kurt, tol);

        for split in 1..values.len() {
            let mut cs = SkewState::new(&values[..split]);
            cs.combine(&SkewState::new(&values[split..]));
            assert_opt_close(cs.finalize(true), expected_skew, tol);

            let mut ck = KurtosisState::new(&values[..split]);
            ck.combine(&KurtosisState::new(&values[split..]));
            assert_opt_close(ck.finalize(true, true), expected_kurt, tol);
        }
    }

    #[test]
    fn test_skew_kurtosis_scale_and_chunk_invariance() {
        // Reproducer from #24960.
        check_all_paths(&[0.0, 1.1288e103], Some(0.0), Some(-2.0), 1e-12);

        let base = [0.0, 1.0, 1.0, 4.0, 2.0];
        for bias in [true, false] {
            let exp_s = SkewState::new(&base).finalize(bias);
            for scale in [1e-300, 1e-150, 1.0, 1e78, 1.1288e103, 1e200, 1e305] {
                let scaled: Vec<f64> = base.iter().map(|&x| x * scale).collect();
                assert_opt_close(SkewState::new(&scaled).finalize(bias), exp_s, 1e-12);
                let mut cs = SkewState::new(&scaled[..2]);
                cs.combine(&SkewState::new(&scaled[2..]));
                assert_opt_close(cs.finalize(bias), exp_s, 1e-12);

                let mut os = SkewState::default();
                for &v in &scaled {
                    os.insert_one(v);
                }
                assert_opt_close(os.finalize(bias), exp_s, 1e-12);
            }

            for fisher in [true, false] {
                let exp_k = KurtosisState::new(&base).finalize(fisher, bias);
                for scale in [1e-300, 1e-150, 1.0, 1e78, 1.1288e103, 1e200, 1e305] {
                    let scaled: Vec<f64> = base.iter().map(|&x| x * scale).collect();
                    assert_opt_close(
                        KurtosisState::new(&scaled).finalize(fisher, bias),
                        exp_k,
                        1e-12,
                    );
                    let mut ck = KurtosisState::new(&scaled[..2]);
                    ck.combine(&KurtosisState::new(&scaled[2..]));
                    assert_opt_close(ck.finalize(fisher, bias), exp_k, 1e-12);

                    let mut ok = KurtosisState::default();
                    for &v in &scaled {
                        ok.insert_one(v);
                    }
                    assert_opt_close(ok.finalize(fisher, bias), exp_k, 1e-12);
                }
            }
        }
    }

    #[test]
    fn test_skew_kurtosis_extreme_and_subnormal_values() {
        let half_max = f64::MAX / 2.0;
        let exp_s = SkewState::new(&[1.0, 1.0, -1.0]).finalize(true);
        let exp_k = KurtosisState::new(&[1.0, 1.0, -1.0]).finalize(true, true);
        check_all_paths(&[half_max, half_max, -half_max], exp_s, exp_k, 1e-12);

        // Near f64::MAX where raw sum overflows.
        let near_max = [
            f64::MAX * 0.5,
            f64::MAX * 0.75,
            f64::MAX,
            f64::MAX,
            f64::MAX * 0.5,
        ];
        let exp_nm_s = SkewState::new(&[0.5, 0.75, 1.0, 1.0, 0.5]).finalize(true);
        let exp_nm_k = KurtosisState::new(&[0.5, 0.75, 1.0, 1.0, 0.5]).finalize(true, true);
        check_all_paths(&near_max, exp_nm_s, exp_nm_k, 1e-12);

        // Subnormal values (including smallest positive f64).
        let sub_tiny = f64::from_bits(1);
        let exp_sub_s = SkewState::new(&[0.0, 1.0, 1.0]).finalize(true);
        let exp_sub_k = KurtosisState::new(&[0.0, 1.0, 1.0]).finalize(true, true);
        check_all_paths(&[0.0, sub_tiny, sub_tiny], exp_sub_s, exp_sub_k, 1e-12);
        check_all_paths(&[sub_tiny, 2.0 * sub_tiny], Some(0.0), Some(-2.0), 1e-12);
    }

    #[test]
    fn test_skew_kurtosis_large_offset_no_cancellation() {
        // Large offset relative to spread should avoid single-chunk cancellation.
        check_all_paths(&[1e16, 1e16 + 10.0], Some(0.0), Some(-2.0), 1e-12);

        let mut balanced = vec![1e15; 64];
        balanced.extend(std::iter::repeat_n(1e15 + 4.0, 64));
        assert_opt_close(SkewState::new(&balanced).finalize(true), Some(0.0), 1e-12);
        assert_opt_close(
            KurtosisState::new(&balanced).finalize(true, true),
            Some(-2.0),
            1e-12,
        );
        let mut cs = SkewState::new(&balanced[..64]);
        cs.combine(&SkewState::new(&balanced[64..]));
        assert_opt_close(cs.finalize(true), Some(0.0), 1e-12);

        let ulp_max = f64::MAX - f64::from_bits(f64::MAX.to_bits() - 1);
        check_all_paths(
            &[f64::MAX - ulp_max, f64::MAX - 10.0 * ulp_max],
            Some(0.0),
            Some(-2.0),
            1e-12,
        );
    }

    #[test]
    fn test_skew_kurtosis_edge_cases_and_cross_scale_combine() {
        // Empty, constant, small-weight, and non-finite semantics.
        assert_eq!(SkewState::new(&[]).finalize(true), None);
        assert_eq!(SkewState::new(&[1.0, 2.0]).finalize(false), None);
        assert_eq!(KurtosisState::new(&[]).finalize(true, true), None);
        assert_eq!(
            KurtosisState::new(&[1.0, 2.0, 3.0]).finalize(true, false),
            None
        );

        for vals in [
            vec![42.0; 5],
            vec![1e200; 5],
            vec![f64::NAN, 1.0, 2.0, 3.0],
            vec![f64::INFINITY, 1.0, 2.0, 3.0],
            vec![f64::NEG_INFINITY, f64::INFINITY, 0.0, 1.0],
        ] {
            check_all_paths(&vals, Some(f64::NAN), Some(f64::NAN), 0.0);
        }
        assert_eq!(SkewState::new(&[f64::NAN, 1.0]).finalize(false), None);
        assert_eq!(
            KurtosisState::new(&[f64::NAN, 1.0, 2.0]).finalize(true, false),
            None
        );

        // Cross-scale combine across 200+ orders of magnitude.
        let mut s = SkewState::new(&[1.0, 2.0, 3.0]);
        s.combine(&SkewState::new(&[1e200, 2e200, 3e200]));
        let exp_s = SkewState::new(&[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]).finalize(true);
        assert_opt_close(s.finalize(true), exp_s, 1e-12);

        let mut k = KurtosisState::new(&[1.0, 2.0, 3.0]);
        k.combine(&KurtosisState::new(&[1e-200, 2e-200]));
        let exp_k = KurtosisState::new(&[1.0, 2.0, 3.0, 0.0, 0.0]).finalize(true, true);
        assert_opt_close(k.finalize(true, true), exp_k, 1e-12);

        // PrimitiveArray with nulls via from_array and top-level skew/kurtosis.
        let arr = PrimitiveArray::<f64>::from(&[
            Some(0.0),
            None,
            Some(1e103),
            Some(1e103),
            None,
            Some(4e103),
        ]);
        let exp_arr_s = SkewState::new(&[0.0, 1.0, 1.0, 4.0]).finalize(true);
        let exp_arr_k = KurtosisState::new(&[0.0, 1.0, 1.0, 4.0]).finalize(true, true);
        assert_opt_close(
            SkewState::from_array(&arr, 0, arr.len()).finalize(true),
            exp_arr_s,
            1e-12,
        );
        assert_opt_close(skew(&arr).finalize(true), exp_arr_s, 1e-12);
        assert_opt_close(
            KurtosisState::from_array(&arr, 0, arr.len()).finalize(true, true),
            exp_arr_k,
            1e-12,
        );
        assert_opt_close(kurtosis(&arr).finalize(true, true), exp_arr_k, 1e-12);
    }
}
