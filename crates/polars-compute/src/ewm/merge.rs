//! Bookkeeping and arithmetic for the ewm states' `combine`, which weighs states by shares kept as
//! natural logarithms in `f64`, so that a share is never rounded to zero before it meets its value.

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
    r: f64,
    alpha: f64,
    /// Filled on first use for a gap of `i + 2` rows; the logarithm dominates the cost.
    short: [f64; 15],
}

impl GapShares {
    pub(super) fn new(r: f64, alpha: f64) -> Self {
        Self {
            r,
            alpha,
            short: [f64::NAN; 15],
        }
    }

    /// `ln(r^gap / (r^gap + alpha))` for a value `gap` rows after the previous one.
    #[inline]
    pub(super) fn ln_kept(&mut self, gap: u64) -> f64 {
        let (r, alpha) = (self.r, self.alpha);
        match self.short.get_mut((gap - 2) as usize) {
            Some(cached) => {
                if cached.is_nan() {
                    *cached = ln_kept_uncached(gap, r, alpha);
                }
                *cached
            },
            None => ln_kept_uncached(gap, r, alpha),
        }
    }
}

// Out of line and given only values, so that the row kernels keep their registers and loads.
#[cold]
#[inline(never)]
fn ln_kept_uncached(gap: u64, r: f64, alpha: f64) -> f64 {
    ln_share(times(gap, ln_pos(r)) - ln_pos(alpha))
}

/// What a mean or covariance state tracks for `combine` beyond its row kernel's fields: `W` holds
/// the weights and `V` a value.
#[derive(Debug, Clone, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct Tracking<W, V> {
    /// The nulls that decayed the state (none with `ignore_nulls`), and those after its last value.
    null_rows: u64,
    trailing_nulls: u64,
    /// The weights right after the last value, once nulls follow it.
    weights_at_last: W,
    /// The first value and the decaying rows up to and including it.
    pub(super) first: V,
    pub(super) rows_to_first: u64,
    /// With `adjust=False`, the values that followed a null, and the sum of the logarithms of the
    /// shares of the state they kept.
    gap_values: usize,
    gap_ln: f64,
}

impl<W: Copy, V> Tracking<W, V> {
    #[inline]
    pub(super) fn on_first(&mut self, first: V) {
        self.first = first;
        self.rows_to_first = self.null_rows + 1;
    }

    /// A null that decays the state, whose current weights are `weights`.
    #[inline]
    pub(super) fn on_null(&mut self, seen_value: bool, weights: W) {
        self.null_rows += 1;
        if seen_value {
            if self.trailing_nulls == 0 {
                self.weights_at_last = weights;
            }
            self.trailing_nulls += 1;
        }
    }

    /// A value after the first.
    #[inline]
    pub(super) fn on_value(&mut self, adjust: bool, gap_shares: &mut GapShares) {
        if self.trailing_nulls != 0 {
            if !adjust {
                // From the row count, not from the weight, which may have stalled.
                self.gap_values += 1;
                self.gap_ln += gap_shares.ln_kept(self.trailing_nulls + 1);
            }
            self.trailing_nulls = 0;
        }
    }

    pub(super) fn null_rows(&self) -> u64 {
        self.null_rows
    }

    pub(super) fn trailing_nulls(&self) -> u64 {
        self.trailing_nulls
    }

    /// The rows that decayed the state up to and including its last value.
    pub(super) fn rows_at_last(&self, values: usize) -> u64 {
        values as u64 + self.null_rows - self.trailing_nulls
    }

    /// The weights right after the last value, where `current` are the state's weights now.
    pub(super) fn weights_at_last(&self, current: W) -> W {
        if self.trailing_nulls == 0 {
            current
        } else {
            self.weights_at_last
        }
    }

    pub(super) fn set_weights_at_last(&mut self, weights: W) {
        self.weights_at_last = weights;
    }

    /// `ln` of the weight `weight_at_last` after the trailing nulls and `rows` more rows.
    pub(super) fn ln_weight_into(&self, weight_at_last: f64, rows: u64, ln_r: f64) -> f64 {
        ln_pos(weight_at_last) + times(self.trailing_nulls + rows, ln_r)
    }

    /// `ln` of the share of the state that its first of `values` values holds, with `adjust=False`,
    /// where `ln_kept` is the share kept by a value that no null preceded.
    pub(super) fn ln_retention(&self, values: usize, ln_kept: f64) -> f64 {
        times((values - 1 - self.gap_values) as u64, ln_kept) + self.gap_ln
    }

    /// Appends `null_rows` decaying nulls, from a state without values.
    pub(super) fn push_nulls(&mut self, seen_value: bool, current: W, null_rows: u64) {
        if seen_value && null_rows > 0 {
            self.weights_at_last = self.weights_at_last(current);
            self.trailing_nulls += null_rows;
        }
        self.null_rows += null_rows;
    }

    /// Prepends `null_rows` decaying nulls, from a state without values.
    pub(super) fn prepend_nulls(&mut self, null_rows: u64) {
        self.null_rows += null_rows;
        self.rows_to_first += null_rows;
    }

    /// Takes over `later`'s gaps with `adjust=False`, its first value having kept `ln_lambda`.
    pub(super) fn append_gaps(&mut self, later: &Self, ln_lambda: f64) {
        self.gap_values += later.gap_values + 1;
        self.gap_ln += later.gap_ln + ln_lambda;
    }

    /// Appends `later`'s rows, after the statistics are merged.
    pub(super) fn append(&mut self, later: &Self) {
        self.null_rows += later.null_rows;
        self.trailing_nulls = later.trailing_nulls;
    }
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
