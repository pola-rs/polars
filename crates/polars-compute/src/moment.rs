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
use polars_arrow::types::NativeType;
use polars_utils::algebraic_ops::*;

const CHUNK_SIZE: usize = 128;
const MAX_POW2_F64: f64 = f64::from_bits(0x7fe0_0000_0000_0000);
const UNSCALED_MAX_MEAN: f64 = 1e15;
const UNSCALED_MIN_M2: f64 = 1e-60;
const UNSCALED_MAX_M2: f64 = 1e60;
const UNSCALED_MIN_DELTA: f64 = 1e-25;
const UNSCALED_MAX_DELTA: f64 = 1e10;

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

fn mean_and_scale(iter: impl Iterator<Item = f64> + Clone, weight: f64) -> (f64, f64) {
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

    if !min_v.is_finite() || !max_v.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    if !sum.is_finite() && !iter.clone().all(f64::is_finite) {
        return (f64::NAN, f64::NAN);
    }

    let scale = diff_pow2_scale(max_v, min_v);
    if scale == 0.0 {
        return (min_v, 0.0);
    }

    if sum.is_finite() && scale > f64::MIN_POSITIVE {
        let raw_mean = sum / weight;
        if raw_mean.is_finite() && (sum == 0.0 || raw_mean.abs() >= f64::MIN_POSITIVE) {
            return (scale_val(raw_mean, scale), scale);
        }
    }

    let min_s = scale_val(min_v, scale);
    let mean_s = min_s + alg_sum_f64(iter.map(|xi| scale_val(xi, scale) - min_s)) / weight;
    (mean_s, scale)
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
    fn new(x: &[f64]) -> Self {
        Self::from_iter(x.iter().copied(), x.len())
    }

    #[inline]
    fn from_iter(mut iter: impl Iterator<Item = f64> + Clone, length: usize) -> Self {
        if length == 0 {
            return Self::default();
        }
        if length == 1 {
            return match iter.next() {
                None => Self::default(),
                Some(x) if x.is_finite() => Self {
                    weight: 1.0,
                    mean: x,
                    m2: 0.0,
                    m3: 0.0,
                    scale: 0.0,
                },
                Some(_) => Self {
                    weight: 1.0,
                    mean: f64::NAN,
                    m2: f64::NAN,
                    m3: f64::NAN,
                    scale: f64::NAN,
                },
            };
        }

        let weight = length as f64;
        let mean = alg_sum_f64(iter.clone()) / weight;
        if mean.abs() <= UNSCALED_MAX_MEAN {
            let mut m2 = 0.0;
            let mut m3 = 0.0;
            for xi in iter.clone() {
                let d = xi - mean;
                let d2 = d * d;
                let d3 = d * d2;
                m2 = alg_add_f64(m2, d2);
                m3 = alg_add_f64(m3, d3);
            }
            let noise = (weight + 4.0) * f64::EPSILON * mean;
            if (UNSCALED_MIN_M2..=UNSCALED_MAX_M2).contains(&m2)
                && m2 > weight * (noise * noise)
                && m3.is_finite()
            {
                return Self {
                    weight,
                    mean,
                    m2,
                    m3,
                    scale: 1.0,
                };
            }
        }

        Self::from_iter_scaled(iter, weight)
    }

    #[cold]
    #[inline(never)]
    fn from_iter_scaled(iter: impl Iterator<Item = f64> + Clone, weight: f64) -> Self {
        let (mean, scale) = mean_and_scale(iter.clone(), weight);
        if !scale.is_finite() {
            return Self {
                weight,
                mean: f64::NAN,
                m2: f64::NAN,
                m3: f64::NAN,
                scale: f64::NAN,
            };
        }
        if scale == 0.0 {
            return Self {
                weight,
                mean,
                m2: 0.0,
                m3: 0.0,
                scale: 0.0,
            };
        }

        let mut m2 = 0.0;
        let mut m3 = 0.0;
        if scale < MAX_POW2_F64 {
            let inv_scale = inv_pow2(scale);
            for xi in iter {
                let d = xi * inv_scale - mean;
                let d2 = d * d;
                let d3 = d * d2;
                m2 = alg_add_f64(m2, d2);
                m3 = alg_add_f64(m3, d3);
            }
        } else {
            for xi in iter {
                let d = xi / MAX_POW2_F64 - mean;
                let d2 = d * d;
                let d3 = d * d2;
                m2 = alg_add_f64(m2, d2);
                m3 = alg_add_f64(m3, d3);
            }
        }
        Self {
            weight,
            mean,
            m2,
            m3,
            scale,
        }
    }

    pub fn from_array(arr: &PrimitiveArray<f64>, start: usize, length: usize) -> Self {
        let validity = arr.validity().cloned();
        let validity = validity
            .map(|v| v.sliced(start, length))
            .filter(|v| v.unset_bits() > 0);

        match validity {
            None => Self::new(&arr.values().as_slice()[start..][..length]),
            Some(validity) => {
                let iter = arr.values()[start..][..length].iter().copied();
                let iter = iter
                    .zip(validity.iter())
                    .filter_map(|(x, v)| v.then_some(x));
                Self::from_iter(iter, validity.set_bits())
            },
        }
    }

    #[inline]
    pub fn insert_one(&mut self, x: f64) {
        if self.scale == 1.0 {
            let delta = x - self.mean;
            if delta.abs() <= UNSCALED_MAX_DELTA {
                let new_weight = self.weight + 1.0;
                let delta_weight = delta / new_weight;
                let new_mean = self.mean + delta_weight;

                let weight_diff = self.weight - 1.0;
                let m2_update = (x - new_mean) * delta;
                let new_m2 = self.m2 + m2_update;
                let new_m3 = self.m3 + delta_weight * (m2_update * weight_diff - 3.0 * self.m2);

                self.weight = new_weight;
                self.mean = new_mean;
                self.m2 = new_m2;
                self.m3 = new_m3;
                return;
            }
        }

        *self = self.clone().insert_one_slow(x);
    }

    #[cold]
    #[inline(never)]
    fn insert_one_slow(mut self, x: f64) -> Self {
        if self.scale == 0.0 {
            if self.weight == 0.0 {
                self.weight = 1.0;
                if x.is_finite() {
                    self.mean = x;
                    self.m2 = 0.0;
                    self.m3 = 0.0;
                    self.scale = 0.0;
                } else {
                    self.mean = f64::NAN;
                    self.m2 = f64::NAN;
                    self.m3 = f64::NAN;
                    self.scale = f64::NAN;
                }
                return self;
            }

            let delta = x - self.mean;
            if delta == 0.0 {
                self.weight += 1.0;
                return self;
            }
            let abs_delta = delta.abs();
            if (UNSCALED_MIN_DELTA..=UNSCALED_MAX_DELTA).contains(&abs_delta)
                && self.mean.abs() <= UNSCALED_MAX_MEAN
            {
                let new_weight = self.weight + 1.0;
                let delta_weight = delta / new_weight;
                let m2_update = self.weight * delta * delta_weight;

                self.mean += delta_weight;
                self.m2 = m2_update;
                self.m3 = delta_weight * (m2_update * (self.weight - 1.0));
                self.weight = new_weight;
                self.scale = 1.0;
                return self;
            }
        } else if self.scale > 0.0 && self.scale != 1.0 && self.scale < MAX_POW2_F64 {
            let x_s = x * inv_pow2(self.scale);
            let delta_s = x_s - self.mean;
            if delta_s.abs() < 2.0 {
                let new_weight = self.weight + 1.0;
                let delta_s_weight = delta_s / new_weight;
                let new_mean = self.mean + delta_s_weight;

                let weight_diff = self.weight - 1.0;
                let m2_update = self.weight * delta_s * delta_s_weight;
                let new_m2 = self.m2 + m2_update;
                let new_m3 = self.m3 + delta_s_weight * (m2_update * weight_diff - 3.0 * self.m2);

                self.weight = new_weight;
                self.mean = new_mean;
                self.m2 = new_m2;
                self.m3 = new_m3;
                return self;
            }
        }

        let new_weight = self.weight + 1.0;
        if !x.is_finite() || !self.mean.is_finite() || !self.scale.is_finite() {
            self.weight = new_weight;
            self.mean = f64::NAN;
            self.m2 = f64::NAN;
            self.m3 = f64::NAN;
            self.scale = f64::NAN;
            return self;
        }

        let (mean_a, x_s, new_scale) = combine_scales(self.mean, self.scale, x, 0.0);
        if new_scale == 0.0 {
            self.weight = new_weight;
            return self;
        }

        let (a2, a3) = if self.scale == 0.0 {
            (0.0, 0.0)
        } else if self.scale == new_scale {
            (self.m2, self.m3)
        } else {
            let r = scale_val(self.scale, new_scale);
            let r2 = r * r;
            (self.m2 * r2, self.m3 * (r2 * r))
        };

        let delta_s = x_s - mean_a;
        let delta_s_weight = delta_s / new_weight;
        let new_mean = mean_a + delta_s_weight;

        let weight_diff = self.weight - 1.0;
        let m2_update = self.weight * delta_s * delta_s_weight;
        let new_m2 = a2 + m2_update;
        let new_m3 = a3 + delta_s_weight * (m2_update * weight_diff - 3.0 * a2);

        self.weight = new_weight;
        self.mean = new_mean;
        self.m2 = new_m2;
        self.m3 = new_m3;
        self.scale = new_scale;
        self
    }

    #[inline]
    pub fn combine(&mut self, other: &Self) {
        if other.weight == 0.0 {
            return;
        } else if self.weight == 0.0 {
            *self = other.clone();
            return;
        }

        let new_weight = self.weight + other.weight;
        if self.scale == other.scale && self.scale > 0.0 {
            let delta_s = other.mean - self.mean;
            let fast = if self.scale == 1.0 {
                delta_s.abs() <= UNSCALED_MAX_DELTA
                    && self.m2 <= UNSCALED_MAX_M2
                    && other.m2 <= UNSCALED_MAX_M2
            } else {
                delta_s.is_finite() && (delta_s.abs() < 2.0 || self.scale == MAX_POW2_F64)
            };
            if fast {
                let delta_s_weight = delta_s / new_weight;
                let other_delta = other.weight * delta_s_weight;
                let new_mean = self.mean + other_delta;

                let weight_diff = self.weight - other.weight;
                let self_weight_other_m2 = self.weight * other.m2;
                let other_weight_self_m2 = other.weight * self.m2;
                let m2_update = self.weight * delta_s * other_delta;
                let new_m2 = self.m2 + other.m2 + m2_update;
                let new_m3 = self.m3
                    + other.m3
                    + delta_s_weight
                        * (m2_update * weight_diff
                            + 3.0 * (self_weight_other_m2 - other_weight_self_m2));

                self.weight = new_weight;
                self.mean = new_mean;
                self.m2 = new_m2;
                self.m3 = new_m3;
                return;
            }
        }

        self.combine_slow(other, new_weight);
    }

    #[cold]
    #[inline(never)]
    fn combine_slow(&mut self, other: &Self, new_weight: f64) {
        if !self.mean.is_finite()
            || !other.mean.is_finite()
            || !self.scale.is_finite()
            || !other.scale.is_finite()
        {
            self.weight = new_weight;
            self.mean = f64::NAN;
            self.m2 = f64::NAN;
            self.m3 = f64::NAN;
            self.scale = f64::NAN;
            return;
        }

        let (mean_a, mean_b, new_scale) =
            combine_scales(self.mean, self.scale, other.mean, other.scale);
        if new_scale == 0.0 {
            self.weight = new_weight;
            return;
        }

        let (a2, a3) = if self.scale == 0.0 {
            (0.0, 0.0)
        } else if self.scale == new_scale {
            (self.m2, self.m3)
        } else {
            let ra = scale_val(self.scale, new_scale);
            let ra2 = ra * ra;
            (self.m2 * ra2, self.m3 * (ra2 * ra))
        };

        let (b2, b3) = if other.scale == 0.0 {
            (0.0, 0.0)
        } else if other.scale == new_scale {
            (other.m2, other.m3)
        } else {
            let rb = scale_val(other.scale, new_scale);
            let rb2 = rb * rb;
            (other.m2 * rb2, other.m3 * (rb2 * rb))
        };

        let delta_s = mean_b - mean_a;
        let delta_s_weight = delta_s / new_weight;
        let other_delta = other.weight * delta_s_weight;
        let new_mean = mean_a + other_delta;

        let weight_diff = self.weight - other.weight;
        let self_weight_other_m2 = self.weight * b2;
        let other_weight_self_m2 = other.weight * a2;
        let m2_update = self.weight * delta_s * other_delta;
        let new_m2 = a2 + b2 + m2_update;
        let new_m3 = a3
            + b3
            + delta_s_weight
                * (m2_update * weight_diff + 3.0 * (self_weight_other_m2 - other_weight_self_m2));

        self.weight = new_weight;
        self.mean = new_mean;
        self.m2 = new_m2;
        self.m3 = new_m3;
        self.scale = new_scale;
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
    pub fn new(x: &[f64]) -> Self {
        Self::from_iter(x.iter().copied(), x.len())
    }

    #[inline]
    pub fn from_iter(mut iter: impl Iterator<Item = f64> + Clone, length: usize) -> Self {
        if length == 0 {
            return Self::default();
        }
        if length == 1 {
            return match iter.next() {
                None => Self::default(),
                Some(x) if x.is_finite() => Self {
                    weight: 1.0,
                    mean: x,
                    m2: 0.0,
                    m3: 0.0,
                    m4: 0.0,
                    scale: 0.0,
                },
                Some(_) => Self {
                    weight: 1.0,
                    mean: f64::NAN,
                    m2: f64::NAN,
                    m3: f64::NAN,
                    m4: f64::NAN,
                    scale: f64::NAN,
                },
            };
        }

        let weight = length as f64;
        let mean = alg_sum_f64(iter.clone()) / weight;
        if mean.abs() <= UNSCALED_MAX_MEAN {
            let mut m2 = 0.0;
            let mut m3 = 0.0;
            let mut m4 = 0.0;
            for xi in iter.clone() {
                let d = xi - mean;
                let d2 = d * d;
                let d3 = d * d2;
                let d4 = d2 * d2;
                m2 = alg_add_f64(m2, d2);
                m3 = alg_add_f64(m3, d3);
                m4 = alg_add_f64(m4, d4);
            }
            let noise = (weight + 4.0) * f64::EPSILON * mean;
            if (UNSCALED_MIN_M2..=UNSCALED_MAX_M2).contains(&m2)
                && m2 > weight * (noise * noise)
                && m3.is_finite()
                && m4.is_finite()
            {
                return Self {
                    weight,
                    mean,
                    m2,
                    m3,
                    m4,
                    scale: 1.0,
                };
            }
        }

        Self::from_iter_scaled(iter, weight)
    }

    #[cold]
    #[inline(never)]
    fn from_iter_scaled(iter: impl Iterator<Item = f64> + Clone, weight: f64) -> Self {
        let (mean, scale) = mean_and_scale(iter.clone(), weight);
        if !scale.is_finite() {
            return Self {
                weight,
                mean: f64::NAN,
                m2: f64::NAN,
                m3: f64::NAN,
                m4: f64::NAN,
                scale: f64::NAN,
            };
        }
        if scale == 0.0 {
            return Self {
                weight,
                mean,
                m2: 0.0,
                m3: 0.0,
                m4: 0.0,
                scale: 0.0,
            };
        }

        let mut m2 = 0.0;
        let mut m3 = 0.0;
        let mut m4 = 0.0;
        if scale < MAX_POW2_F64 {
            let inv_scale = inv_pow2(scale);
            for xi in iter {
                let d = xi * inv_scale - mean;
                let d2 = d * d;
                let d3 = d * d2;
                let d4 = d2 * d2;
                m2 = alg_add_f64(m2, d2);
                m3 = alg_add_f64(m3, d3);
                m4 = alg_add_f64(m4, d4);
            }
        } else {
            for xi in iter {
                let d = xi / MAX_POW2_F64 - mean;
                let d2 = d * d;
                let d3 = d * d2;
                let d4 = d2 * d2;
                m2 = alg_add_f64(m2, d2);
                m3 = alg_add_f64(m3, d3);
                m4 = alg_add_f64(m4, d4);
            }
        }
        Self {
            weight,
            mean,
            m2,
            m3,
            m4,
            scale,
        }
    }

    pub fn from_array(arr: &PrimitiveArray<f64>, start: usize, length: usize) -> Self {
        let validity = arr.validity().cloned();
        let validity = validity
            .map(|v| v.sliced(start, length))
            .filter(|v| v.unset_bits() > 0);

        match validity {
            None => Self::new(&arr.values().as_slice()[start..][..length]),
            Some(validity) => {
                let iter = arr.values()[start..][..length].iter().copied();
                let iter = iter
                    .zip(validity.iter())
                    .filter_map(|(x, v)| v.then_some(x));
                Self::from_iter(iter, validity.set_bits())
            },
        }
    }

    #[inline]
    pub fn insert_one(&mut self, x: f64) {
        if self.scale == 1.0 {
            let delta = x - self.mean;
            if delta.abs() <= UNSCALED_MAX_DELTA {
                let new_weight = self.weight + 1.0;
                let delta_weight = delta / new_weight;
                let new_mean = self.mean + delta_weight;

                let weight_diff = self.weight - 1.0;
                let m2_update = (x - new_mean) * delta;
                let new_m2 = self.m2 + m2_update;
                let new_m3 = self.m3 + delta_weight * (m2_update * weight_diff - 3.0 * self.m2);
                let new_m4 = self.m4
                    + delta_weight
                        * (delta_weight
                            * (m2_update * (self.weight * weight_diff + 1.0) + 6.0 * self.m2)
                            - 4.0 * self.m3);

                self.weight = new_weight;
                self.mean = new_mean;
                self.m2 = new_m2;
                self.m3 = new_m3;
                self.m4 = new_m4;
                return;
            }
        }

        *self = self.clone().insert_one_slow(x);
    }

    #[cold]
    #[inline(never)]
    fn insert_one_slow(mut self, x: f64) -> Self {
        if self.scale == 0.0 {
            if self.weight == 0.0 {
                self.weight = 1.0;
                if x.is_finite() {
                    self.mean = x;
                    self.m2 = 0.0;
                    self.m3 = 0.0;
                    self.m4 = 0.0;
                    self.scale = 0.0;
                } else {
                    self.mean = f64::NAN;
                    self.m2 = f64::NAN;
                    self.m3 = f64::NAN;
                    self.m4 = f64::NAN;
                    self.scale = f64::NAN;
                }
                return self;
            }

            let delta = x - self.mean;
            if delta == 0.0 {
                self.weight += 1.0;
                return self;
            }
            let abs_delta = delta.abs();
            if (UNSCALED_MIN_DELTA..=UNSCALED_MAX_DELTA).contains(&abs_delta)
                && self.mean.abs() <= UNSCALED_MAX_MEAN
            {
                let new_weight = self.weight + 1.0;
                let delta_weight = delta / new_weight;
                let weight_diff = self.weight - 1.0;
                let m2_update = self.weight * delta * delta_weight;

                self.mean += delta_weight;
                self.m2 = m2_update;
                self.m3 = delta_weight * (m2_update * weight_diff);
                self.m4 =
                    delta_weight * (delta_weight * (m2_update * (self.weight * weight_diff + 1.0)));
                self.weight = new_weight;
                self.scale = 1.0;
                return self;
            }
        } else if self.scale > 0.0 && self.scale != 1.0 && self.scale < MAX_POW2_F64 {
            let x_s = x * inv_pow2(self.scale);
            let delta_s = x_s - self.mean;
            if delta_s.abs() < 2.0 {
                let new_weight = self.weight + 1.0;
                let delta_s_weight = delta_s / new_weight;
                let new_mean = self.mean + delta_s_weight;

                let weight_diff = self.weight - 1.0;
                let m2_update = self.weight * delta_s * delta_s_weight;
                let new_m2 = self.m2 + m2_update;
                let new_m3 = self.m3 + delta_s_weight * (m2_update * weight_diff - 3.0 * self.m2);
                let new_m4 = self.m4
                    + delta_s_weight
                        * (delta_s_weight
                            * (m2_update * (self.weight * weight_diff + 1.0) + 6.0 * self.m2)
                            - 4.0 * self.m3);

                self.weight = new_weight;
                self.mean = new_mean;
                self.m2 = new_m2;
                self.m3 = new_m3;
                self.m4 = new_m4;
                return self;
            }
        }

        let new_weight = self.weight + 1.0;
        if !x.is_finite() || !self.mean.is_finite() || !self.scale.is_finite() {
            self.weight = new_weight;
            self.mean = f64::NAN;
            self.m2 = f64::NAN;
            self.m3 = f64::NAN;
            self.m4 = f64::NAN;
            self.scale = f64::NAN;
            return self;
        }

        let (mean_a, x_s, new_scale) = combine_scales(self.mean, self.scale, x, 0.0);
        if new_scale == 0.0 {
            self.weight = new_weight;
            return self;
        }

        let (a2, a3, a4) = if self.scale == 0.0 {
            (0.0, 0.0, 0.0)
        } else if self.scale == new_scale {
            (self.m2, self.m3, self.m4)
        } else {
            let r = scale_val(self.scale, new_scale);
            let r2 = r * r;
            (self.m2 * r2, self.m3 * (r2 * r), self.m4 * (r2 * r2))
        };

        let delta_s = x_s - mean_a;
        let delta_s_weight = delta_s / new_weight;
        let new_mean = mean_a + delta_s_weight;

        let weight_diff = self.weight - 1.0;
        let m2_update = self.weight * delta_s * delta_s_weight;
        let new_m2 = a2 + m2_update;
        let new_m3 = a3 + delta_s_weight * (m2_update * weight_diff - 3.0 * a2);
        let new_m4 = a4
            + delta_s_weight
                * (delta_s_weight * (m2_update * (self.weight * weight_diff + 1.0) + 6.0 * a2)
                    - 4.0 * a3);

        self.weight = new_weight;
        self.mean = new_mean;
        self.m2 = new_m2;
        self.m3 = new_m3;
        self.m4 = new_m4;
        self.scale = new_scale;
        self
    }

    #[inline]
    pub fn combine(&mut self, other: &Self) {
        if other.weight == 0.0 {
            return;
        } else if self.weight == 0.0 {
            *self = other.clone();
            return;
        }

        let new_weight = self.weight + other.weight;
        if self.scale == other.scale && self.scale > 0.0 {
            let delta_s = other.mean - self.mean;
            let fast = if self.scale == 1.0 {
                delta_s.abs() <= UNSCALED_MAX_DELTA
                    && self.m2 <= UNSCALED_MAX_M2
                    && other.m2 <= UNSCALED_MAX_M2
            } else {
                delta_s.is_finite() && (delta_s.abs() < 2.0 || self.scale == MAX_POW2_F64)
            };
            if fast {
                let delta_s_weight = delta_s / new_weight;
                let other_delta = other.weight * delta_s_weight;
                let new_mean = self.mean + other_delta;

                let weight_diff = self.weight - other.weight;
                let self_weight_other_m2 = self.weight * other.m2;
                let other_weight_self_m2 = other.weight * self.m2;
                let m2_update = self.weight * delta_s * other_delta;
                let new_m2 = self.m2 + other.m2 + m2_update;
                let new_m3 = self.m3
                    + other.m3
                    + delta_s_weight
                        * (m2_update * weight_diff
                            + 3.0 * (self_weight_other_m2 - other_weight_self_m2));
                let new_m4 = self.m4
                    + other.m4
                    + delta_s_weight
                        * (delta_s_weight
                            * (m2_update
                                * (self.weight * weight_diff + other.weight * other.weight)
                                + 6.0
                                    * (self.weight * self_weight_other_m2
                                        + other.weight * other_weight_self_m2))
                            + 4.0 * (self.weight * other.m3 - other.weight * self.m3));

                self.weight = new_weight;
                self.mean = new_mean;
                self.m2 = new_m2;
                self.m3 = new_m3;
                self.m4 = new_m4;
                return;
            }
        }

        self.combine_slow(other, new_weight);
    }

    #[cold]
    #[inline(never)]
    fn combine_slow(&mut self, other: &Self, new_weight: f64) {
        if !self.mean.is_finite()
            || !other.mean.is_finite()
            || !self.scale.is_finite()
            || !other.scale.is_finite()
        {
            self.weight = new_weight;
            self.mean = f64::NAN;
            self.m2 = f64::NAN;
            self.m3 = f64::NAN;
            self.m4 = f64::NAN;
            self.scale = f64::NAN;
            return;
        }

        let (mean_a, mean_b, new_scale) =
            combine_scales(self.mean, self.scale, other.mean, other.scale);
        if new_scale == 0.0 {
            self.weight = new_weight;
            return;
        }

        let (a2, a3, a4) = if self.scale == 0.0 {
            (0.0, 0.0, 0.0)
        } else if self.scale == new_scale {
            (self.m2, self.m3, self.m4)
        } else {
            let ra = scale_val(self.scale, new_scale);
            let ra2 = ra * ra;
            (self.m2 * ra2, self.m3 * (ra2 * ra), self.m4 * (ra2 * ra2))
        };

        let (b2, b3, b4) = if other.scale == 0.0 {
            (0.0, 0.0, 0.0)
        } else if other.scale == new_scale {
            (other.m2, other.m3, other.m4)
        } else {
            let rb = scale_val(other.scale, new_scale);
            let rb2 = rb * rb;
            (
                other.m2 * rb2,
                other.m3 * (rb2 * rb),
                other.m4 * (rb2 * rb2),
            )
        };

        let delta_s = mean_b - mean_a;
        let delta_s_weight = delta_s / new_weight;
        let other_delta = other.weight * delta_s_weight;
        let new_mean = mean_a + other_delta;

        let weight_diff = self.weight - other.weight;
        let self_weight_other_m2 = self.weight * b2;
        let other_weight_self_m2 = other.weight * a2;
        let m2_update = self.weight * delta_s * other_delta;
        let new_m2 = a2 + b2 + m2_update;
        let new_m3 = a3
            + b3
            + delta_s_weight
                * (m2_update * weight_diff + 3.0 * (self_weight_other_m2 - other_weight_self_m2));
        let new_m4 = a4
            + b4
            + delta_s_weight
                * (delta_s_weight
                    * (m2_update * (self.weight * weight_diff + other.weight * other.weight)
                        + 6.0
                            * (self.weight * self_weight_other_m2
                                + other.weight * other_weight_self_m2))
                    + 4.0 * (self.weight * b3 - other.weight * a3));

        self.weight = new_weight;
        self.mean = new_mean;
        self.m2 = new_m2;
        self.m3 = new_m3;
        self.m4 = new_m4;
        self.scale = new_scale;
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
    let mut out = VarState::default();
    if arr.has_nulls() {
        chunk_as_float(arr.non_null_values_iter(), |chunk| {
            out.combine(&VarState::new(chunk))
        });
    } else {
        chunk_as_float(arr.values().iter().copied(), |chunk| {
            out.combine(&VarState::new(chunk))
        });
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

    fn skew_chunked(values: &[f64], split: usize, bias: bool) -> Option<f64> {
        let mut s = SkewState::new(&values[..split]);
        s.combine(&SkewState::new(&values[split..]));
        s.finalize(bias)
    }

    fn skew_online(values: &[f64], bias: bool) -> Option<f64> {
        let mut s = SkewState::default();
        for &v in values {
            s.insert_one(v);
        }
        s.finalize(bias)
    }

    fn kurtosis_chunked(values: &[f64], split: usize, fisher: bool, bias: bool) -> Option<f64> {
        let mut s = KurtosisState::new(&values[..split]);
        s.combine(&KurtosisState::new(&values[split..]));
        s.finalize(fisher, bias)
    }

    fn kurtosis_online(values: &[f64], fisher: bool, bias: bool) -> Option<f64> {
        let mut s = KurtosisState::default();
        for &v in values {
            s.insert_one(v);
        }
        s.finalize(fisher, bias)
    }

    #[test]
    fn test_skew_chunk_invariance_large_values() {
        // Reproducer from #24960.
        let values = [0.0, 1.1288e103];
        let single = SkewState::new(&values).finalize(true);
        let chunked = skew_chunked(&values, 1, true);
        let online = skew_online(&values, true);
        assert_opt_close(single, Some(0.0), 1e-12);
        assert_opt_close(chunked, Some(0.0), 1e-12);
        assert_opt_close(online, Some(0.0), 1e-12);

        // Asymmetric data across tiny to near-MAX scales.
        let base = [0.0, 1.0, 1.0, 4.0];
        let expected_biased = SkewState::new(&base).finalize(true);
        let expected_unbiased = SkewState::new(&base).finalize(false);

        for scale in [1e-300, 1e-150, 1.0, 1.1288e103, 1e200, 1e305] {
            let scaled: Vec<f64> = base.iter().map(|&x| x * scale).collect();
            for (bias, expected) in [(true, expected_biased), (false, expected_unbiased)] {
                assert_opt_close(SkewState::new(&scaled).finalize(bias), expected, 1e-12);
                assert_opt_close(skew_online(&scaled, bias), expected, 1e-12);
                for split in 0..=scaled.len() {
                    assert_opt_close(skew_chunked(&scaled, split, bias), expected, 1e-12);
                }
            }
        }

        // Values whose pairwise difference and sum overflow f64::MAX.
        let extreme = [1.5e308, 1.5e308, -1.5e308];
        let expected = SkewState::new(&[1.0, 1.0, -1.0]).finalize(true);
        assert_opt_close(SkewState::new(&extreme).finalize(true), expected, 1e-12);
        assert_opt_close(skew_chunked(&extreme, 1, true), expected, 1e-12);
        assert_opt_close(skew_chunked(&extreme, 2, true), expected, 1e-12);
        assert_opt_close(skew_online(&extreme, true), expected, 1e-12);

        // Non-constant values near f64::MAX where the unscaled sum overflows.
        let near_max = [
            f64::MAX * 0.5,
            f64::MAX * 0.75,
            f64::MAX,
            f64::MAX,
            f64::MAX * 0.5,
        ];
        let expected_near_max = SkewState::new(&[0.5, 0.75, 1.0, 1.0, 0.5]).finalize(true);
        assert_opt_close(
            SkewState::new(&near_max).finalize(true),
            expected_near_max,
            1e-12,
        );
        assert_opt_close(skew_online(&near_max, true), expected_near_max, 1e-12);
        for split in 0..=near_max.len() {
            assert_opt_close(
                skew_chunked(&near_max, split, true),
                expected_near_max,
                1e-12,
            );
        }

        // ULP-scale spread near f64::MAX must not overflow or produce NaN.
        let ulp_max = f64::MAX - f64::from_bits(f64::MAX.to_bits() - 1);
        let ulp_near_max = [
            f64::MAX,
            f64::MAX,
            f64::MAX,
            f64::MAX,
            f64::MAX,
            f64::MAX,
            f64::MAX,
            f64::MAX,
            f64::MAX - 9.0 * ulp_max,
        ];
        let expected_ulp_near_max =
            SkewState::new(&[9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 9.0, 0.0]).finalize(true);
        assert_opt_close(
            SkewState::new(&ulp_near_max).finalize(true),
            expected_ulp_near_max,
            1e-12,
        );
        assert_opt_close(
            skew_online(&ulp_near_max, true),
            expected_ulp_near_max,
            1e-12,
        );
        assert!(
            KurtosisState::new(&ulp_near_max)
                .finalize(true, true)
                .unwrap()
                .is_finite()
        );
        assert!(
            kurtosis_online(&ulp_near_max, true, true)
                .unwrap()
                .is_finite()
        );

        // Values at MIN_POSITIVE and subnormal scales.
        let min_pos = [0.0, f64::MIN_POSITIVE, f64::MIN_POSITIVE];
        let expected_asym = SkewState::new(&[0.0, 1.0, 1.0]).finalize(true);
        assert_opt_close(
            SkewState::new(&min_pos).finalize(true),
            expected_asym,
            1e-12,
        );
        assert_opt_close(skew_chunked(&min_pos, 1, true), expected_asym, 1e-12);
        assert_opt_close(skew_online(&min_pos, true), expected_asym, 1e-12);

        let sub = [0.0, 1e-315, 1e-315];
        assert_opt_close(SkewState::new(&sub).finalize(true), expected_asym, 1e-12);
        assert_opt_close(skew_chunked(&sub, 1, true), expected_asym, 1e-12);
        assert_opt_close(skew_online(&sub, true), expected_asym, 1e-12);

        let min_sub = f64::from_bits(1);
        let sub_pair = [0.0, min_sub];
        assert_opt_close(SkewState::new(&sub_pair).finalize(true), Some(0.0), 1e-12);
        assert_opt_close(skew_chunked(&sub_pair, 1, true), Some(0.0), 1e-12);
        assert_opt_close(skew_online(&sub_pair, true), Some(0.0), 1e-12);

        let sub_triple = [0.0, min_sub, min_sub];
        assert_opt_close(
            SkewState::new(&sub_triple).finalize(true),
            expected_asym,
            1e-12,
        );
        assert_opt_close(skew_chunked(&sub_triple, 1, true), expected_asym, 1e-12);
        assert_opt_close(skew_chunked(&sub_triple, 2, true), expected_asym, 1e-12);
        assert_opt_close(skew_online(&sub_triple, true), expected_asym, 1e-12);
    }

    #[test]
    fn test_kurtosis_chunk_invariance_large_values() {
        let base = [0.0, 1.0, 1.0, 4.0, 2.0];
        for fisher in [true, false] {
            for bias in [true, false] {
                let expected = KurtosisState::new(&base).finalize(fisher, bias);
                for scale in [1e-300, 1e-150, 1.0, 1e78, 1e200, 1e305] {
                    let scaled: Vec<f64> = base.iter().map(|&x| x * scale).collect();
                    assert_opt_close(
                        KurtosisState::new(&scaled).finalize(fisher, bias),
                        expected,
                        1e-12,
                    );
                    assert_opt_close(kurtosis_online(&scaled, fisher, bias), expected, 1e-12);
                    for split in 0..=scaled.len() {
                        assert_opt_close(
                            kurtosis_chunked(&scaled, split, fisher, bias),
                            expected,
                            1e-12,
                        );
                    }
                }
            }
        }

        let extreme = [-1.5e308, 1.5e308, 1.5e308, -1.5e308];
        let expected = KurtosisState::new(&[-1.0, 1.0, 1.0, -1.0]).finalize(true, true);
        assert_opt_close(
            KurtosisState::new(&extreme).finalize(true, true),
            expected,
            1e-12,
        );
        assert_opt_close(kurtosis_chunked(&extreme, 1, true, true), expected, 1e-12);
        assert_opt_close(kurtosis_chunked(&extreme, 2, true, true), expected, 1e-12);
        assert_opt_close(kurtosis_online(&extreme, true, true), expected, 1e-12);

        let near_max = [
            f64::MAX * 0.5,
            f64::MAX * 0.75,
            f64::MAX,
            f64::MAX,
            f64::MAX * 0.5,
        ];
        let expected_near_max =
            KurtosisState::new(&[0.5, 0.75, 1.0, 1.0, 0.5]).finalize(true, true);
        assert_opt_close(
            KurtosisState::new(&near_max).finalize(true, true),
            expected_near_max,
            1e-12,
        );
        assert_opt_close(
            kurtosis_online(&near_max, true, true),
            expected_near_max,
            1e-12,
        );
        for split in 0..=near_max.len() {
            assert_opt_close(
                kurtosis_chunked(&near_max, split, true, true),
                expected_near_max,
                1e-12,
            );
        }

        let min_sub = f64::from_bits(1);
        let sub_pair = [0.0, min_sub];
        assert_opt_close(
            KurtosisState::new(&sub_pair).finalize(true, true),
            Some(-2.0),
            1e-12,
        );
        assert_opt_close(
            kurtosis_chunked(&sub_pair, 1, true, true),
            Some(-2.0),
            1e-12,
        );
        assert_opt_close(kurtosis_online(&sub_pair, true, true), Some(-2.0), 1e-12);

        let sub_triple = [0.0, min_sub, min_sub];
        let expected_sub_triple = KurtosisState::new(&[0.0, 1.0, 1.0]).finalize(true, true);
        assert_opt_close(
            KurtosisState::new(&sub_triple).finalize(true, true),
            expected_sub_triple,
            1e-12,
        );
        assert_opt_close(
            kurtosis_chunked(&sub_triple, 1, true, true),
            expected_sub_triple,
            1e-12,
        );
        assert_opt_close(
            kurtosis_chunked(&sub_triple, 2, true, true),
            expected_sub_triple,
            1e-12,
        );
        assert_opt_close(
            kurtosis_online(&sub_triple, true, true),
            expected_sub_triple,
            1e-12,
        );
    }

    #[test]
    fn test_skew_kurtosis_edge_cases() {
        // Constant values (including values that overflow sum or accumulate ULP drift).
        for (val, len, split) in [
            (0.0, 11, 5),
            (1.0042855193121334, 11, 5),
            (1.0042855193121334, 128, 64),
            (0.1, 22, 11),
            (1.98362023933261, 7, 3),
            (1e200, 11, 5),
            (f64::MAX, 11, 5),
        ] {
            let vals = vec![val; len];
            assert_opt_close(SkewState::new(&vals).finalize(true), Some(f64::NAN), 0.0);
            assert_opt_close(skew_chunked(&vals, split, true), Some(f64::NAN), 0.0);
            assert_opt_close(skew_online(&vals, true), Some(f64::NAN), 0.0);
            assert_opt_close(
                KurtosisState::new(&vals).finalize(true, true),
                Some(f64::NAN),
                0.0,
            );
            assert_opt_close(
                kurtosis_chunked(&vals, split, true, true),
                Some(f64::NAN),
                0.0,
            );
            assert_opt_close(kurtosis_online(&vals, true, true), Some(f64::NAN), 0.0);
        }

        // Empty and short lengths.
        assert_eq!(SkewState::default().finalize(true), None);
        assert_eq!(SkewState::new(&[1.0, 2.0]).finalize(false), None);
        assert_eq!(KurtosisState::default().finalize(true, true), None);
        assert_eq!(
            KurtosisState::new(&[1.0, 2.0, 3.0]).finalize(true, false),
            None
        );

        // Non-finite propagation.
        for vals in [
            [1.0, f64::NAN, 2.0, 3.0],
            [1.0, f64::INFINITY, 2.0, 3.0],
            [1.0, f64::NEG_INFINITY, 2.0, 3.0],
            [f64::INFINITY, f64::NEG_INFINITY, 0.0, 1.0],
        ] {
            assert_opt_close(SkewState::new(&vals).finalize(true), Some(f64::NAN), 0.0);
            assert_opt_close(skew_chunked(&vals, 2, true), Some(f64::NAN), 0.0);
            assert_opt_close(skew_online(&vals, true), Some(f64::NAN), 0.0);
            assert_opt_close(
                KurtosisState::new(&vals).finalize(true, true),
                Some(f64::NAN),
                0.0,
            );
            assert_opt_close(kurtosis_chunked(&vals, 2, true, true), Some(f64::NAN), 0.0);
            assert_opt_close(kurtosis_online(&vals, true, true), Some(f64::NAN), 0.0);
        }

        // Unbiased skew/kurtosis below minimum sample count returns None even with NaN.
        assert_eq!(SkewState::new(&[f64::NAN, 1.0]).finalize(false), None);
        assert_eq!(
            KurtosisState::new(&[f64::NAN, 1.0, 2.0]).finalize(true, false),
            None
        );

        // Combining drastically different scales (tiny chunk + huge chunk).
        let mixed = [0.0, 1e-200, 1e200, 1e200];
        let expected_skew = SkewState::new(&[0.0, 0.0, 1.0, 1.0]).finalize(true);
        assert_opt_close(skew_chunked(&mixed, 2, true), expected_skew, 1e-12);
        assert_opt_close(SkewState::new(&mixed).finalize(true), expected_skew, 1e-12);
        assert_opt_close(skew_online(&mixed, true), expected_skew, 1e-12);

        // Transitions between unscaled (scale == 1.0) and scaled states.
        let normal = [1.0, 2.0, 3.0];
        let huge = [1e150, 2e150, 3e150];
        let tiny = [0.0, f64::from_bits(1)];

        let mut s_norm = SkewState::new(&normal);
        assert_eq!(s_norm.scale, 1.0);
        let s_huge = SkewState::new(&huge);
        let mut s_fwd = s_norm.clone();
        s_fwd.combine(&s_huge);
        let mut s_rev = s_huge.clone();
        s_rev.combine(&s_norm);
        let expected_nh_skew = SkewState::new(&[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]).finalize(true);
        assert_opt_close(s_fwd.finalize(true), expected_nh_skew, 1e-12);
        assert_opt_close(s_rev.finalize(true), expected_nh_skew, 1e-12);

        s_norm.insert_one(1e150);
        assert_opt_close(
            s_norm.finalize(true),
            SkewState::new(&[0.0, 0.0, 0.0, 1.0]).finalize(true),
            1e-12,
        );

        let s_norm2 = SkewState::new(&normal);
        let s_tiny = SkewState::new(&tiny);
        let mut s_nt = s_norm2.clone();
        s_nt.combine(&s_tiny);
        let mut s_tn = s_tiny.clone();
        s_tn.combine(&s_norm2);
        let expected_nt_skew = SkewState::new(&[1.0, 2.0, 3.0, 0.0, 0.0]).finalize(true);
        assert_opt_close(s_nt.finalize(true), expected_nt_skew, 1e-12);
        assert_opt_close(s_tn.finalize(true), expected_nt_skew, 1e-12);

        let mut k_norm = KurtosisState::new(&normal);
        assert_eq!(k_norm.scale, 1.0);
        let k_huge = KurtosisState::new(&huge);
        let mut k_fwd = k_norm.clone();
        k_fwd.combine(&k_huge);
        let mut k_rev = k_huge.clone();
        k_rev.combine(&k_norm);
        let expected_nh_kurt =
            KurtosisState::new(&[0.0, 0.0, 0.0, 1.0, 2.0, 3.0]).finalize(true, true);
        assert_opt_close(k_fwd.finalize(true, true), expected_nh_kurt, 1e-12);
        assert_opt_close(k_rev.finalize(true, true), expected_nh_kurt, 1e-12);

        k_norm.insert_one(1e150);
        assert_opt_close(
            k_norm.finalize(true, true),
            KurtosisState::new(&[0.0, 0.0, 0.0, 1.0]).finalize(true, true),
            1e-12,
        );

        let k_norm2 = KurtosisState::new(&normal);
        let k_tiny = KurtosisState::new(&tiny);
        let mut k_nt = k_norm2.clone();
        k_nt.combine(&k_tiny);
        let mut k_tn = k_tiny.clone();
        k_tn.combine(&k_norm2);
        let expected_nt_kurt = KurtosisState::new(&[1.0, 2.0, 3.0, 0.0, 0.0]).finalize(true, true);
        assert_opt_close(k_nt.finalize(true, true), expected_nt_kurt, 1e-12);
        assert_opt_close(k_tn.finalize(true, true), expected_nt_kurt, 1e-12);

        // Online insert_one stays on scale == 1.0 for normal data, then transitions cleanly.
        let mut s_online = SkewState::default();
        let mut k_online = KurtosisState::default();
        for &v in &[0.2, 0.3, -0.5, 1.2, -0.8, 2.5] {
            s_online.insert_one(v);
            k_online.insert_one(v);
        }
        assert_eq!(s_online.scale, 1.0);
        assert_eq!(k_online.scale, 1.0);
        s_online.insert_one(1e150);
        k_online.insert_one(1e150);
        assert_opt_close(
            s_online.finalize(true),
            SkewState::new(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).finalize(true),
            1e-12,
        );
        assert_opt_close(
            k_online.finalize(true, true),
            KurtosisState::new(&[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]).finalize(true, true),
            1e-12,
        );

        // Cancelling huge values with small mean must reject the unscaled fast path.
        for vals in [[1.0, 1.0, 1e100, -1e100], [1e308, -1e308, 1.0, 2.0]] {
            let expected_s = SkewState::new(&[0.0, 0.0, 1.0, -1.0]).finalize(true);
            let expected_k = KurtosisState::new(&[0.0, 0.0, 1.0, -1.0]).finalize(true, true);
            assert_opt_close(SkewState::new(&vals).finalize(true), expected_s, 1e-12);
            assert_opt_close(skew_online(&vals, true), expected_s, 1e-12);
            assert_opt_close(
                KurtosisState::new(&vals).finalize(true, true),
                expected_k,
                1e-12,
            );
            assert_opt_close(kurtosis_online(&vals, true, true), expected_k, 1e-12);
        }
    }
}
