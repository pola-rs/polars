//! Arithmetic for the ewm states' `combine`, which weighs states by shares kept as natural
//! logarithms in `f64`, so that a share is never rounded to zero before it meets its value.

use num_traits::{AsPrimitive, Float};

/// `ln(v)`, and `-inf` for `v <= 0`.
pub(super) fn ln_pos(v: f64) -> f64 {
    if v > 0.0 { v.ln() } else { f64::NEG_INFINITY }
}

/// `k * l`, and zero for `k == 0` even when `l` is infinite.
pub(super) fn times(k: u64, l: f64) -> f64 {
    if k == 0 { 0.0 } else { k as f64 * l }
}

/// `ln(e^x / (1 + e^x))`.
pub(super) fn ln_share(x: f64) -> f64 {
    if x <= 0.0 {
        x - x.exp().ln_1p()
    } else {
        -(-x).exp().ln_1p()
    }
}

/// `x * e^l`, without letting `e^l` underflow before the product does.
pub(super) fn mul_exp(mut x: f64, mut l: f64) -> f64 {
    if x.is_nan() || l.is_nan() {
        return f64::NAN;
    }
    if x == 0.0 || l == f64::NEG_INFINITY {
        return 0.0;
    }
    if !x.is_finite() {
        return x;
    }
    // The largest finite value times `e^-1500` is below the smallest subnormal.
    if l < -1500.0 {
        return 0.0;
    }
    while l < -600.0 {
        x *= (-600.0f64).exp();
        l += 600.0;
    }
    x * l.exp()
}

/// `x * y * e^l`, scaling the whole product so that it can't underflow before its last factor.
pub(super) fn mul_exp2(x: f64, y: f64, l: f64) -> f64 {
    let p = x * y;
    if p.is_finite() || p.is_nan() {
        mul_exp(p, l)
    } else {
        mul_exp(x, 0.5 * l) * mul_exp(y, 0.5 * l)
    }
}

/// `a - b` as `(d, k)` with `a - b = d * k`, halved when the difference of finite values overflows.
pub(super) fn half_diff(a: f64, b: f64) -> (f64, f64) {
    let d = a - b;
    if d.is_finite() || !(a.is_finite() && b.is_finite()) {
        (d, 1.0)
    } else {
        (0.5 * a - 0.5 * b, 2.0)
    }
}

/// The weighted mean of `m1` and the later `m2`, whose weights have natural logarithms `l1` and `l2`.
pub(super) fn merge_mean(m1: f64, l1: f64, m2: f64, l2: f64) -> f64 {
    let d = l1 - l2;
    if d.is_nan() {
        return m2;
    }
    if !(m1.is_finite() && m2.is_finite()) {
        // The row kernels' order, so that NaN and infinities come out as they do there.
        return m1 + (m2 - m1) * ln_share(-d).exp();
    }
    let (base, other, ln_other) = if d <= 0.0 {
        (m2, m1, ln_share(d))
    } else {
        (m1, m2, ln_share(-d))
    };
    let mean = base + mul_exp(other - base, ln_other);
    if mean.is_finite() {
        mean
    } else {
        mul_exp(other, ln_other) + base / (1.0 + (-d.abs()).exp())
    }
}

/// The logarithm of the share of an `adjust=False` state that a value keeps after a gap.
pub(super) struct GapShares {
    ln_r: f64,
    ln_alpha: f64,
    /// Filled on first use for a gap of `i + 2` rows; the logarithm dominates the cost.
    short: [f64; 15],
}

impl GapShares {
    pub(super) fn new(ln_r: f64, ln_alpha: f64) -> Self {
        Self {
            ln_r,
            ln_alpha,
            short: [f64::NAN; 15],
        }
    }

    /// `ln(r^gap / (r^gap + alpha))` for a value `gap` rows after the previous one.
    #[inline]
    pub(super) fn ln_kept(&mut self, gap: u64) -> f64 {
        let (ln_r, ln_alpha) = (self.ln_r, self.ln_alpha);
        match self.short.get_mut((gap - 2) as usize) {
            Some(cached) => {
                if cached.is_nan() {
                    *cached = ln_kept_uncached(gap, ln_r, ln_alpha);
                }
                *cached
            },
            None => ln_kept_uncached(gap, ln_r, ln_alpha),
        }
    }
}

// Out of line and given only values, so that the row kernels keep their registers and loads.
#[cold]
#[inline(never)]
fn ln_kept_uncached(gap: u64, ln_r: f64, ln_alpha: f64) -> f64 {
    ln_share(times(gap, ln_r) - ln_alpha)
}

/// Rounds a mean of finite values into `T`, which can't overflow since it lies within their range.
pub(super) fn round_mean<T>(v: f64) -> T
where
    T: Float + 'static,
    f64: AsPrimitive<T>,
{
    let x: T = v.as_();
    if !x.is_infinite() {
        x
    } else if x > T::zero() {
        T::max_value()
    } else {
        T::min_value()
    }
}

/// `v * factor^rows` in `T`, as `rows` multiplications by `factor` give it, including where they
/// stall at a subnormal value.
pub(super) fn decay<T>(mut v: T, factor: T, mut rows: u64) -> T
where
    T: Float + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    if rows == 0 || factor == T::one() || v.is_nan() || v == T::zero() {
        return v;
    }
    if factor == T::zero() {
        return v * factor;
    }
    let f: f64 = factor.as_();
    let ln_f = f.ln();
    let min_positive: f64 = T::min_positive_value().as_();
    let epsilon: f64 = T::epsilon().as_();
    // Repeated multiplication can only stall below `min_subnormal / (1 - factor)`.
    let ln_threshold = (4.0 * min_positive * epsilon).ln() - (1.0 - f).ln();
    let max_jump = (epsilon.ln() / ln_f).max(1.0) as u64;
    while rows > 0 && v != T::zero() && v.is_finite() {
        let magnitude: f64 = v.abs().as_();
        let to_threshold = (ln_threshold - magnitude.ln()) / ln_f;
        let k = rows.min(max_jump).min(to_threshold as u64);
        if k == 0 {
            break;
        }
        v = v * f.powf(k as f64).as_();
        rows -= k;
    }
    while rows > 0 && v != T::zero() {
        let next = v * factor;
        if next == v {
            break;
        }
        v = next;
        rows -= 1;
    }
    v
}
