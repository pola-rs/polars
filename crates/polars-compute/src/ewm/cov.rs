use std::ops::{AddAssign, DivAssign, MulAssign};

use num_traits::{AsPrimitive, Float};
use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::trusted_len::TrustedLen;
use polars_arrow::types::NativeType;

use super::merge::{
    GapShares, Tracking, decay, half_diff, ln_pos, ln_share, merge_mean, mul_exp, mul_exp2,
    round_mean,
};
use crate::ewm::{EWMOptions, EwmMergeable, EwmStateUpdate};

/// With `MERGEABLE`, the state also tracks what [`EwmCovState::combine`] needs, at a cost per row.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EwmCovState<T, const MERGEABLE: bool = false> {
    /// The sum of the observation weights.
    weight: T,
    mean_x: T,
    mean_y: T,
    cov: T,
    /// Sum of `w_i * w_j` over all pairs `i < j` of observation weights.
    weight_pair_sum: T,
    alpha: T,
    non_null_count: usize,
    adjust: bool,
    bias: bool,
    min_samples: usize,
    ignore_nulls: bool,
    /// `weight` and `weight_pair_sum`, and the first pair.
    tracking: Tracking<(T, T), (T, T)>,
}

impl<T, const MERGEABLE: bool> EwmCovState<T, MERGEABLE>
where
    T: NativeType + num_traits::Float,
{
    pub fn from_options(options: &EWMOptions) -> Self
    where
        f64: AsPrimitive<T>,
    {
        Self::new(
            options.alpha.as_(),
            options.adjust,
            options.bias,
            options.min_samples,
            options.ignore_nulls,
        )
    }

    pub fn new(alpha: T, adjust: bool, bias: bool, min_samples: usize, ignore_nulls: bool) -> Self {
        Self {
            mean_x: T::zero(),
            mean_y: T::zero(),
            weight: T::zero(),
            cov: T::zero(),
            weight_pair_sum: T::zero(),
            alpha,
            non_null_count: 0,
            adjust,
            bias,
            min_samples: min_samples.max(1),
            ignore_nulls,
            tracking: Tracking::default(),
        }
    }
}

impl<T, const MERGEABLE: bool> EwmCovState<T, MERGEABLE>
where
    T: NativeType
        + num_traits::Float
        + std::ops::AddAssign
        + std::ops::DivAssign
        + std::ops::MulAssign,
{
    pub fn update_iter<I>(&mut self, values: I) -> impl Iterator<Item = Option<T>>
    where
        I: IntoIterator<Item = Option<(T, T)>>,
    {
        let other_weight = if self.adjust { T::one() } else { self.alpha };
        // Kept out of the state, so that a row loads no field next to the ones it stores.
        let r = T::one() - self.alpha;
        let r2 = r * r;
        let to_f64 = |v: T| v.to_f64().unwrap_or(f64::NAN);
        let mut gap_shares = GapShares::new(to_f64(r), to_f64(self.alpha));

        values.into_iter().map(move |opt_xy| {
            if self.non_null_count == 0
                && let Some((x, y)) = opt_xy
            {
                // Initialize
                self.non_null_count = 1;
                self.mean_x = x;
                self.mean_y = y;
                self.weight = T::one();
                self.weight_pair_sum = T::zero();
                if MERGEABLE {
                    self.tracking.on_first((x, y));
                }
            } else {
                if MERGEABLE && opt_xy.is_none() && !self.ignore_nulls {
                    self.tracking
                        .on_null(self.non_null_count > 0, (self.weight, self.weight_pair_sum));
                }
                if opt_xy.is_some() || !self.ignore_nulls {
                    self.weight_pair_sum *= r2;
                    self.weight *= r;
                }

                if let Some((other_x, other_y)) = opt_xy {
                    self.non_null_count += 1;
                    if MERGEABLE {
                        self.tracking.on_value(self.adjust, &mut gap_shares);
                    }

                    let new_weight = self.weight + other_weight;
                    let other_weight_frac = other_weight / new_weight;
                    let delta_mean_x = other_x - self.mean_x;
                    let delta_mean_y = other_y - self.mean_y;

                    let new_mean_x = self.mean_x + delta_mean_x * other_weight_frac;
                    let new_mean_y = self.mean_y + delta_mean_y * other_weight_frac;

                    let cov = ((self.weight
                        * (self.cov + (self.mean_x - new_mean_x) * (self.mean_y - new_mean_y)))
                        + other_weight * (other_x - new_mean_x) * (other_y - new_mean_y))
                        / new_weight;

                    self.weight_pair_sum += self.weight * other_weight;
                    self.cov = cov;
                    self.weight = new_weight;
                    self.mean_x = new_mean_x;
                    self.mean_y = new_mean_y;

                    if !self.adjust {
                        self.weight_pair_sum /= new_weight * new_weight;
                        self.weight = T::one();
                    }
                }
            }

            (opt_xy.is_some() && self.non_null_count >= self.min_samples)
                .then_some(self.cov)
                .and_then(|cov| {
                    if self.bias {
                        Some(cov)
                    } else {
                        let numerator = self.weight * self.weight;
                        // Equal to `numerator - sum(w_i^2)`, without the cancellation.
                        let denominator = self.weight_pair_sum + self.weight_pair_sum;
                        if denominator > T::zero() {
                            Some((numerator / denominator) * cov)
                        } else {
                            None
                        }
                    }
                })
        })
    }
}

impl<T> EwmCovState<T, true>
where
    T: NativeType + Float + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    /// Turns `self` into the state after its rows and then `other`'s, up to rounding, where `other`
    /// was run from empty with the same options.
    pub fn combine(&mut self, other: &Self) {
        assert!(
            self.alpha == other.alpha
                && self.adjust == other.adjust
                && self.bias == other.bias
                && self.min_samples == other.min_samples
                && self.ignore_nulls == other.ignore_nulls,
            "ewm states with different options can't be combined"
        );
        let r = T::one() - self.alpha;
        let r2 = r * r;
        if other.non_null_count == 0 {
            let null_rows = other.tracking.null_rows();
            self.tracking
                .push_nulls(self.non_null_count > 0, self.weights(), null_rows);
            self.weight = decay(self.weight, r, null_rows);
            self.weight_pair_sum = decay(self.weight_pair_sum, r2, null_rows);
            return;
        }
        if self.non_null_count == 0 {
            let null_rows = self.tracking.null_rows();
            *self = other.clone();
            self.tracking.prepend_nulls(null_rows);
            return;
        }

        let f = |v: T| -> f64 { v.as_() };
        let (mx1, my1, cov1) = (f(self.mean_x), f(self.mean_y), f(self.cov));
        let (mx2, my2, cov2) = (f(other.mean_x), f(other.mean_y), f(other.cov));
        let finite = mx1.is_finite() && my1.is_finite() && mx2.is_finite() && my2.is_finite();
        let ln_r = ln_pos(f(r));
        let trailing = other.tracking.trailing_nulls();
        let (other_weight, other_weight_pair_sum) = other.tracking.weights_at_last(other.weights());
        if self.adjust {
            let k = other.tracking.rows_at_last(other.non_null_count);
            let self_weight = decay(self.weight, r, k);
            let weight = self_weight + other_weight;
            let weight_pair_sum = decay(self.weight_pair_sum, r2, k)
                + other_weight_pair_sum
                + self_weight * other_weight;

            let l1 = self.ln_weight_into(k, ln_r);
            let l2 = ln_pos(f(other_weight));
            let d = l1 - l2;
            let mean_x = merge_mean(mx1, l1, mx2, l2);
            let mean_y = merge_mean(my1, l1, my2, l2);
            if finite {
                self.mean_x = round_mean(mean_x);
                self.mean_y = round_mean(mean_y);
            } else {
                self.mean_x = mean_x.as_();
                self.mean_y = mean_y.as_();
            }
            self.cov = if !finite {
                T::nan()
            } else if d.is_nan() {
                other.cov
            } else {
                // The moment merge of two weighted covariances, with the lighter side's share as
                // a logarithm.
                let ln_small = ln_share(-d.abs());
                let large = 1.0 / (1.0 + (-d.abs()).exp());
                let (cov_small, cov_large) = if d <= 0.0 { (cov1, cov2) } else { (cov2, cov1) };
                let (dx, kx) = half_diff(mx1, mx2);
                let (dy, ky) = half_diff(my1, my2);
                (mul_exp(cov_small, ln_small)
                    + large * cov_large
                    + large * mul_exp2(dx, dy, ln_small) * (kx * ky))
                    .as_()
            };

            self.tracking.set_weights_at_last((weight, weight_pair_sum));
            self.weight = decay(weight, r, trailing);
            self.weight_pair_sum = decay(weight_pair_sum, r2, trailing);
        } else if self.alpha == T::zero() {
            // Every pair after the first weighs nothing, but the row kernel's
            // `mean + (v - mean) * 0` is NaN when either side isn't finite.
            if !finite {
                self.mean_x = T::nan();
                self.mean_y = T::nan();
                self.cov = T::nan();
            }
        } else {
            // `other`'s first pair stands in for `self`, which takes over its share of `other`.
            let ln_alpha = ln_pos(f(self.alpha));
            let rows_to_first = other.tracking.rows_to_first;
            let ln_lambda = ln_share(self.ln_weight_into(rows_to_first, ln_r) - ln_alpha);
            // The kernel keeps a slightly different share of the means than of the covariance.
            let n = other.non_null_count;
            let ln_retention = other.tracking.ln_retention(n, self.ln_kept_cov());
            let ln_cov_in = ln_retention + ln_lambda;
            let ln_mean_in = other.tracking.ln_retention(n, self.ln_kept_mean()) + ln_lambda;

            let (fx, fy) = other.tracking.first;
            let (fx, fy) = (f(fx), f(fy));
            let (ux, kux) = half_diff(mx1, fx);
            let (uy, kuy) = half_diff(my1, fy);
            if finite && fx.is_finite() && fy.is_finite() {
                let (px, kpx) = half_diff(fx, mx2);
                let (py, kpy) = half_diff(fy, my2);
                let hx = mul_exp(ux, ln_mean_in);
                let hy = mul_exp(uy, ln_mean_in);
                // `ln(c * (1 - c))` with `c` the share taken over, so that neither share is
                // applied after the product of the differences.
                let ln_both = ln_mean_in + ln_pos(-ln_mean_in.exp_m1());
                self.mean_x = round_mean((mx2 / kux + hx) * kux);
                self.mean_y = round_mean((my2 / kuy + hy) * kuy);
                self.cov = (cov2
                    + mul_exp(cov1, ln_cov_in)
                    + mul_exp2(px, uy, ln_mean_in) * (kpx * kuy)
                    + mul_exp2(py, ux, ln_mean_in) * (kpy * kux)
                    + mul_exp2(ux, uy, ln_both) * (kux * kuy))
                    .as_();
            } else {
                let c = ln_mean_in.exp();
                self.mean_x = (mx2 + c * ux * kux).as_();
                self.mean_y = (my2 + c * uy * kuy).as_();
                self.cov = T::nan();
            }

            let lambda = ln_lambda.exp();
            let (self_weight, self_weight_pair_sum) = self.tracking.weights_at_last(self.weights());
            let ws1 = f(self_weight);
            let pair_share_in = if ws1 != 0.0 {
                f(self_weight_pair_sum) / (ws1 * ws1)
            } else {
                0.0
            };
            let ws2 = f(other_weight);
            let weight_pair_sum: T = (f(other_weight_pair_sum)
                + ws2
                    * ws2
                    * (ln_retention + ln_cov_in).exp()
                    * (lambda * pair_share_in - ln_lambda.exp_m1()))
            .as_();

            self.weight = other.weight;
            self.tracking
                .set_weights_at_last((other_weight, weight_pair_sum));
            self.weight_pair_sum = decay(weight_pair_sum, r2, trailing);
            self.tracking.append_gaps(&other.tracking, ln_lambda);
        }
        self.non_null_count += other.non_null_count;
        self.tracking.append(&other.tracking);
    }

    /// The same state without the bookkeeping for `combine`, to produce output from.
    pub fn into_plain(self) -> EwmCovState<T> {
        EwmCovState {
            weight: self.weight,
            mean_x: self.mean_x,
            mean_y: self.mean_y,
            cov: self.cov,
            weight_pair_sum: self.weight_pair_sum,
            alpha: self.alpha,
            non_null_count: self.non_null_count,
            adjust: self.adjust,
            bias: self.bias,
            min_samples: self.min_samples,
            ignore_nulls: self.ignore_nulls,
            tracking: self.tracking,
        }
    }

    fn weights(&self) -> (T, T) {
        (self.weight, self.weight_pair_sum)
    }

    /// `ln` of this state's weight `rows` rows into a later one, from its last pair on.
    fn ln_weight_into(&self, rows: u64, ln_r: f64) -> f64 {
        let (weight, _) = self.tracking.weights_at_last(self.weights());
        self.tracking.ln_weight_into(weight.as_(), rows, ln_r)
    }

    /// `ln` of the share of the means kept when a pair follows another without a null between them.
    fn ln_kept_mean(&self) -> f64 {
        let r = T::one() - self.alpha;
        let frac: f64 = (self.alpha / (r + self.alpha)).as_();
        if frac < 1.0 {
            (-frac).ln_1p()
        } else {
            f64::NEG_INFINITY
        }
    }

    /// `ln` of the share of the covariance kept when a pair follows another without a null between
    /// them.
    fn ln_kept_cov(&self) -> f64 {
        let r = T::one() - self.alpha;
        let new_weight: f64 = (r + self.alpha).as_();
        ln_pos(r.as_()) - new_weight.ln()
    }
}

/// With `MERGEABLE`, the state also tracks what [`EwmMergeable::combine`] needs, at a cost per row.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EwmVarState<T, const MERGEABLE: bool = false>(EwmCovState<T, MERGEABLE>);

impl<T, const MERGEABLE: bool> EwmVarState<T, MERGEABLE> {
    pub fn new(cov_state: EwmCovState<T, MERGEABLE>) -> Self {
        Self(cov_state)
    }

    pub fn from_options(options: &EWMOptions) -> Self
    where
        T: NativeType + Float,
        f64: AsPrimitive<T>,
    {
        Self(EwmCovState::from_options(options))
    }
}

impl<T> EwmMergeable for EwmVarState<T, true>
where
    T: NativeType + Float + AddAssign + DivAssign + MulAssign + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    type Plain = EwmVarState<T>;

    fn from_options(options: &EWMOptions) -> Self {
        Self::from_options(options)
    }

    fn combine(&mut self, other: &Self) {
        combine_variance(&mut self.0, &other.0);
    }

    fn advance(&mut self, values: &dyn Array) {
        advance_variance(&mut self.0, values);
    }

    fn into_plain(self) -> EwmVarState<T> {
        EwmVarState(self.0.into_plain())
    }
}

/// [`EwmMergeable::advance`] for a variance.
fn advance_variance<T>(state: &mut EwmCovState<T, true>, values: &dyn Array)
where
    T: NativeType + Float + AddAssign + DivAssign + MulAssign,
{
    let values: &PrimitiveArray<T> = values.as_any().downcast_ref().unwrap();
    state
        .update_iter(values.iter().map(|x| x.map(|x| (*x, *x))))
        .for_each(drop);
}

/// [`EwmCovState::combine`] for a variance, which rounding in the merge can make negative.
fn combine_variance<T>(state: &mut EwmCovState<T, true>, other: &EwmCovState<T, true>)
where
    T: NativeType + Float + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    state.combine(other);
    if state.cov.is_finite() && state.cov < T::zero() {
        state.cov = T::zero();
    }
}

impl<T, const MERGEABLE: bool> EwmStateUpdate for EwmVarState<T, MERGEABLE>
where
    T: NativeType
        + num_traits::Float
        + std::ops::AddAssign
        + std::ops::DivAssign
        + std::ops::MulAssign,
{
    fn ewm_state_update(&mut self, values: &dyn Array) -> Box<dyn Array> {
        let values: &PrimitiveArray<T> = values.as_any().downcast_ref().unwrap();

        let out: PrimitiveArray<T> = self
            .0
            .update_iter(values.iter().map(|x| x.map(|x| (*x, *x))))
            .collect();

        out.boxed()
    }
}

/// With `MERGEABLE`, the state also tracks what [`EwmMergeable::combine`] needs, at a cost per row.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EwmStdState<T, const MERGEABLE: bool = false>(EwmCovState<T, MERGEABLE>);

impl<T, const MERGEABLE: bool> EwmStdState<T, MERGEABLE> {
    pub fn new(cov_state: EwmCovState<T, MERGEABLE>) -> Self {
        Self(cov_state)
    }

    pub fn from_options(options: &EWMOptions) -> Self
    where
        T: NativeType + Float,
        f64: AsPrimitive<T>,
    {
        Self(EwmCovState::from_options(options))
    }
}

impl<T> EwmMergeable for EwmStdState<T, true>
where
    T: NativeType + Float + AddAssign + DivAssign + MulAssign + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    type Plain = EwmStdState<T>;

    fn from_options(options: &EWMOptions) -> Self {
        Self::from_options(options)
    }

    fn combine(&mut self, other: &Self) {
        combine_variance(&mut self.0, &other.0);
    }

    fn advance(&mut self, values: &dyn Array) {
        advance_variance(&mut self.0, values);
    }

    fn into_plain(self) -> EwmStdState<T> {
        EwmStdState(self.0.into_plain())
    }
}

impl<T, const MERGEABLE: bool> EwmStateUpdate for EwmStdState<T, MERGEABLE>
where
    T: NativeType
        + num_traits::Float
        + std::ops::AddAssign
        + std::ops::DivAssign
        + std::ops::MulAssign,
{
    fn ewm_state_update(&mut self, values: &dyn Array) -> Box<dyn Array> {
        let values: &PrimitiveArray<T> = values.as_any().downcast_ref().unwrap();

        let out: PrimitiveArray<T> = self
            .0
            .update_iter(values.iter().map(|x| x.map(|x| (*x, *x))))
            .map(|x| x.map(|x| x.sqrt()))
            .collect();

        out.boxed()
    }
}

pub fn ewm_var<I, T>(
    xs: I,
    alpha: T,
    adjust: bool,
    bias: bool,
    min_samples: usize,
    ignore_nulls: bool,
) -> PrimitiveArray<T>
where
    I: IntoIterator<Item = Option<T>>,
    I::IntoIter: TrustedLen,
    T: Float + NativeType + AddAssign + MulAssign + DivAssign,
{
    let mut state: EwmCovState<T> =
        EwmCovState::new(alpha, adjust, bias, min_samples, ignore_nulls);
    let iter = state.update_iter(xs.into_iter().map(|x| x.map(|x| (x, x))));

    iter.collect()
}

pub fn ewm_std<I, T>(
    xs: I,
    alpha: T,
    adjust: bool,
    bias: bool,
    min_samples: usize,
    ignore_nulls: bool,
) -> PrimitiveArray<T>
where
    I: IntoIterator<Item = Option<T>>,
    T: NativeType
        + num_traits::Float
        + std::ops::AddAssign
        + std::ops::DivAssign
        + std::ops::MulAssign,
{
    let mut state: EwmCovState<T> =
        EwmCovState::new(alpha, adjust, bias, min_samples, ignore_nulls);
    let iter = state.update_iter(xs.into_iter().map(|x| x.map(|x| (x, x))));

    iter.map(|opt_x| opt_x.map(|x| x.sqrt())).collect()
}

#[cfg(test)]
mod test {
    use super::super::assert_allclose;
    use super::*;
    const ALPHA: f64 = 0.5;
    const EPS: f64 = 1e-14;
    type Var<T> = EwmVarState<T, true>;
    type Std<T> = EwmStdState<T, true>;
    type Cov<T> = EwmCovState<T, true>;
    use std::f64::consts::SQRT_2;

    use polars_utils::float16::pf16;
    use rand::prelude::*;

    use super::super::test_util::*;

    fn cov_state<T: TestFloat>(options: &Options) -> Cov<T>
    where
        f64: AsPrimitive<T>,
    {
        EwmCovState::new(
            options.alpha.as_(),
            options.adjust,
            options.bias,
            options.min_samples,
            options.ignore_nulls,
        )
    }

    /// The unbiased correction `weight_sum^2 / (2 * weight_pair_sum)` of a sequential run.
    fn unbiased_scale<T: TestFloat>(options: &Options, xs: &[Option<T>]) -> Vec<f64>
    where
        f64: AsPrimitive<T>,
    {
        if options.bias {
            return vec![1.0; xs.len()];
        }
        let mut state = cov_state::<T>(options);
        xs.iter()
            .map(|&x| {
                state
                    .update_iter(std::iter::once(x.map(|x| (x, x))))
                    .for_each(drop);
                let weight_sum: f64 = state.weight.as_();
                let weight_pair_sum: f64 = state.weight_pair_sum.as_();
                if weight_pair_sum > 0.0 {
                    weight_sum * weight_sum / (2.0 * weight_pair_sum)
                } else {
                    1.0
                }
            })
            .collect()
    }

    impl<T: TestFloat> Kernel for Var<T>
    where
        f64: AsPrimitive<T>,
    {
        type T = T;
        const STAT: Stat = Stat::Var;

        fn new(options: &Options) -> Self {
            EwmMergeable::from_options(&options.ewm())
        }

        fn run(&mut self, xs: &[Option<T>]) -> Vec<Option<T>> {
            self.0
                .update_iter(xs.iter().map(|x| x.map(|x| (x, x))))
                .collect()
        }

        fn merge(&mut self, other: &Self) {
            EwmMergeable::combine(self, other)
        }

        fn summarize(&mut self, xs: &[Option<T>]) {
            advance(self, xs)
        }

        fn resume(&self, xs: &[Option<T>]) -> Vec<Option<T>> {
            resume_plain(self, xs)
        }

        fn bound_scale(options: &Options, xs: &[Option<T>]) -> Vec<f64> {
            unbiased_scale(options, xs)
        }
    }

    impl<T: TestFloat> Kernel for Std<T>
    where
        f64: AsPrimitive<T>,
    {
        type T = T;
        const STAT: Stat = Stat::Var;

        fn new(options: &Options) -> Self {
            EwmMergeable::from_options(&options.ewm())
        }

        fn run(&mut self, xs: &[Option<T>]) -> Vec<Option<T>> {
            // Through the path the streaming engine takes.
            let out = self.ewm_state_update(&PrimitiveArray::from_iter(xs.iter().copied()));
            let out: &PrimitiveArray<T> = out.as_any().downcast_ref().unwrap();
            out.iter().map(|x| x.copied()).collect()
        }

        fn merge(&mut self, other: &Self) {
            EwmMergeable::combine(self, other)
        }

        fn summarize(&mut self, xs: &[Option<T>]) {
            advance(self, xs)
        }

        fn resume(&self, xs: &[Option<T>]) -> Vec<Option<T>> {
            resume_plain(self, xs)
        }
    }

    const BOTH: [bool; 2] = [false, true];

    #[test]
    fn test_ewm_var_combine_splits() {
        split_test::<Var<pf16>>(&BOTH, &BOTH);
        split_test::<Var<f32>>(&BOTH, &BOTH);
        split_test::<Var<f64>>(&BOTH, &BOTH);
    }

    #[test]
    fn test_ewm_var_mergeable_api() {
        mergeable_api_test::<Var<pf16>>(&BOTH, &BOTH);
        mergeable_api_test::<Var<f32>>(&BOTH, &BOTH);
        mergeable_api_test::<Var<f64>>(&BOTH, &BOTH);
        mergeable_api_test::<Std<pf16>>(&BOTH, &BOTH);
        mergeable_api_test::<Std<f32>>(&BOTH, &BOTH);
        mergeable_api_test::<Std<f64>>(&BOTH, &BOTH);
    }

    #[test]
    fn test_ewm_var_combine_stress() {
        stress_test::<Var<pf16>>(&BOTH, &BOTH);
        stress_test::<Var<f32>>(&BOTH, &BOTH);
        stress_test::<Var<f64>>(&BOTH, &BOTH);
    }

    #[test]
    fn test_ewm_var_combine_non_finite() {
        non_finite_test::<Var<pf16>>(&BOTH, &BOTH);
        non_finite_test::<Var<f32>>(&BOTH, &BOTH);
        non_finite_test::<Var<f64>>(&BOTH, &BOTH);
        non_finite_test::<Std<f64>>(&BOTH, &BOTH);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_ewm_var_combine_serde() {
        serde_test::<Var<pf16>>(&BOTH, &BOTH);
        serde_test::<Var<f32>>(&BOTH, &BOTH);
        serde_test::<Var<f64>>(&BOTH, &BOTH);
        serde_test::<Std<pf16>>(&BOTH, &BOTH);
        serde_test::<Std<f32>>(&BOTH, &BOTH);
        serde_test::<Std<f64>>(&BOTH, &BOTH);
    }

    /// Asserts that a partitioned standard deviation is within the square roots of the ends of a
    /// sequential variance's interval, plus one ulp for the final rounding; rows where either is
    /// infinite are skipped only with `overflow_edge`.
    fn assert_std_in_interval<T: TestFloat>(
        context: &dyn std::fmt::Debug,
        var: &[Option<T>],
        bound: &[f64],
        std: &[Option<T>],
        overflow_edge: bool,
    ) {
        for (i, (&v, &s)) in var.iter().zip(std).enumerate() {
            match (v, s) {
                (None, None) => {},
                (Some(v), Some(s)) => {
                    let (v, s): (f64, f64) = (v.as_(), s.as_());
                    assert_eq!(v.is_nan(), s.is_nan(), "{context:?}: row {i}: {v} vs {s}");
                    if v.is_nan() || overflow_edge && (v.is_infinite() || s.is_infinite()) {
                        continue;
                    }
                    let lo = (v - 64.0 * bound[i]).max(0.0).sqrt();
                    let hi = (v + 64.0 * bound[i]).sqrt();
                    let ulp = hi.max(min_normal::<T>()) * epsilon::<T>();
                    assert!(
                        lo - ulp <= s && s <= hi + ulp,
                        "{context:?}: row {i}: {s:e} not in [{lo:e}, {hi:e}]"
                    );
                },
                _ => panic!("{context:?}: row {i}: {v:?} vs {s:?}"),
            }
        }
    }

    fn std_within_variance_interval<T: TestFloat>()
    where
        f64: AsPrimitive<T>,
    {
        let eps = epsilon::<T>();
        for suite in SUITES {
            let mut rng = SmallRng::seed_from_u64(seed(&["std", suite, &format!("{eps}")]));
            let long = matches!(suite, "nullruns" | "bigzero" | "bignull");
            let cases = if long && eps < 1e-10 { 40 } else { 120 };
            for case in 0..cases {
                let (alpha, xs) = suite_case::<T>(&mut rng, suite);
                let cuts = random_cuts(&mut rng, xs.len());
                let ignore_nulls = rng.random::<f64>() < 0.3;
                for adjust in BOTH {
                    for bias in BOTH {
                        let options = Options::new(alpha, adjust, bias, ignore_nulls);
                        let var = sequential::<Var<T>>(&options, &xs);
                        let mut bound = error_bound(Stat::Var, &options, alpha.as_(), &xs);
                        for (b, s) in bound.iter_mut().zip(unbiased_scale(&options, &xs)) {
                            *b *= s;
                        }
                        let std = distributed::<Std<T>>(&options, &split(&xs, &cuts)).0;
                        let context = (suite, case, &options, &cuts);
                        assert_std_in_interval(&context, &var, &bound, &std, true);
                    }
                }
            }
        }
    }

    #[test]
    fn test_ewm_std_combine_within_the_variance_interval() {
        // The standard deviations differ by one ulp, far more than the variance bound.
        let options = Options::new(0.5, true, true, false);
        let xs: Vec<Option<f64>> = [1.0, 2.0, 3.0, 4.0]
            .map(|x| Some(x * 2f64.powi(-30)))
            .into();
        let var = sequential::<Var<f64>>(&options, &xs);
        let bound = error_bound(Stat::Var, &options, 0.5, &xs);
        let std = distributed::<Std<f64>>(&options, &split(&xs, &[1, 3])).0;
        assert_std_in_interval(&"scaled", &var, &bound, &std, false);

        std_within_variance_interval::<pf16>();
        std_within_variance_interval::<f32>();
        std_within_variance_interval::<f64>();
    }

    fn last(xs: &[Option<f64>]) -> Option<f64> {
        xs.last().copied().flatten()
    }

    #[test]
    fn test_ewm_var_combine_null_run_validity() {
        // The Float16 weights stall at a subnormal, so the unbiased variance stays valid.
        let options = Options::new(0.25, true, false, false);
        let parts = [
            vec![Some(0.0), Some(0.0)],
            repeat(None, 80),
            vec![Some(1.0)],
        ];
        let (seq, out) = run_parts::<Var<pf16>>(&options, &parts);
        assert_eq!(last(&seq), Some(f64::INFINITY));
        assert_eq!(last(&out), Some(f64::INFINITY));
    }

    #[test]
    fn test_ewm_var_combine_contribution_survives() {
        // Expected values are the exact results for the stored inputs, rounded; the tolerance
        // grows with `l = rows * |ln(1 - alpha)|`, from the logarithm of the shares.
        let tolerance =
            |rows: usize, alpha: f64| 8.0 + 2.0 * rows as f64 * (1.0 - alpha).ln().abs();

        let options = Options::new(0.875, true, false, false);
        let first = [repeat(Some(0.0), 4), vec![Some(-2f64.powi(56))]].concat();
        let parts = [first, repeat(Some(0.0), 52), vec![Some(0.0)]];
        let (_, out) = run_parts::<Var<f32>>(&options, &parts);
        let want = 2.7977620220553945e-14;
        assert_relative::<f32>(&"f32", last(&out).unwrap(), want, tolerance(58, 0.875));

        for (adjust, want) in [
            (true, 6.02479966275721e-182),
            (false, 1.204959932551442e-181),
        ] {
            let options = Options::new(0.5, adjust, true, false);
            let parts = [
                vec![Some(2f64.powi(500))],
                repeat(Some(0.0), 1600),
                vec![Some(0.0)],
            ];
            let (_, out) = run_parts::<Var<f64>>(&options, &parts);
            assert_relative::<f64>(&adjust, last(&out).unwrap(), want, tolerance(1602, 0.5));
        }
    }

    #[test]
    fn test_ewm_var_combine_unbiased_after_a_long_null_run() {
        // The unbiased correction is about `2.4e32` on the first value after the null run.
        let values = [
            57.43688201904297,
            -98.18268585205078,
            49.8700065612793,
            60.29228591918945,
            51.83803176879883,
            -69.63213348388672,
            -11.232443809509277,
            -8.086963653564453,
            -17.021434783935547,
            2.9799258708953857,
            -35.24728775024414,
            -71.39324951171875,
            -52.29191207885742,
        ];
        let mut xs = vec![Some(values[0]), None, Some(values[1])];
        xs.extend(repeat(None, 719));
        xs.extend(values[2..9].iter().map(|&v| Some(v)));
        xs.extend([None, Some(values[9]), None]);
        xs.extend(values[10..].iter().map(|&v| Some(v)));
        let xs: Vec<Option<f32>> = from_f64(&xs);
        let options = Options::new(0.1, true, false, false);
        let seq = sequential::<Var<f32>>(&options, &xs);
        let mut bound = error_bound(Stat::Var, &options, 0.1, &xs);
        let scale = unbiased_scale(&options, &xs);
        assert!(scale[722] > 1e32);
        for (b, s) in bound.iter_mut().zip(scale) {
            *b *= s;
        }
        let out = distributed::<Var<f32>>(&options, &split(&xs, &[134, 139, 677])).0;
        assert_rows_close(&"f32", &out, &seq, &bound, false);
    }

    /// Sequential and partitioned covariances of the pairs in `parts`, in `f64`.
    fn run_pairs(
        options: &Options,
        parts: &[Vec<Option<(f64, f64)>>],
    ) -> (Vec<Option<f64>>, Vec<Option<f64>>) {
        let flat = parts.concat();
        let seq = cov_state::<f64>(options).update_iter(flat).collect();
        let mut incoming = cov_state::<f64>(options);
        let mut out = Vec::new();
        for part in parts {
            out.extend(incoming.clone().update_iter(part.iter().copied()));
            let mut summary = cov_state::<f64>(options);
            summary.update_iter(part.iter().copied()).for_each(drop);
            incoming.combine(&summary);
        }
        (seq, out)
    }

    #[test]
    fn test_ewm_cov_combine_signed() {
        // Fails if the variance wrappers' clamp to zero leaks into the covariance.
        let parts = [
            vec![Some((0.0, 1.0))],
            vec![Some((1.0, 0.0))],
            vec![Some((0.0, 1.0))],
        ];
        for (adjust, want) in [(false, -0.1875), (true, -0.2040816326530612)] {
            let options = Options::new(0.5, adjust, true, false);
            let (seq, out) = run_pairs(&options, &parts);
            assert!((last(&seq).unwrap() - want).abs() < 1e-15);
            assert!((last(&out).unwrap() - want).abs() < 1e-15, "{out:?}");
        }
    }

    #[test]
    fn test_ewm_cov_combine_two_columns() {
        // Fails if a cross term takes the wrong column's difference.
        let parts = [
            vec![Some((0.0, 0.0))],
            vec![Some((2.0, 1.0)), Some((4.0, 7.0))],
            vec![Some((0.0, 0.0))],
        ];
        for adjust in [false, true] {
            let options = Options::new(0.5, adjust, true, false);
            let (seq, out) = run_pairs(&options, &parts);
            if !adjust {
                assert_eq!(last(&seq), Some(4.90625));
            }
            let want = last(&seq).unwrap();
            assert_relative::<f64>(&adjust, last(&out).unwrap(), want, 8.0);
        }
    }

    #[test]
    fn test_ewm_var_combine_product_of_differences_fits() {
        // `c * dx * dy` overflows, `c * (1 - c) * dx * dy` doesn't.
        let options = Options::new(0.01, false, true, false);
        let parts = [vec![Some(0.0)], vec![Some(1.5e154)], vec![Some(0.0)]];
        let (seq, out) = run_parts::<Var<f64>>(&options, &parts);
        assert_eq!(last(&seq), Some(2.2054477500000005e306));
        assert_relative::<f64>(&"f64", last(&out).unwrap(), last(&seq).unwrap(), 8.0);
    }

    #[test]
    fn test_ewm_var_combine_share_close_to_one() {
        // `1 - lambda` is about `1e-20`, but `lambda` rounds to one.
        let options = Options::new(1e-20, false, false, false);
        let parts = [vec![Some(0.0)], vec![Some(0.0)], vec![Some(1.0)]];
        let (seq, out) = run_parts::<Var<f64>>(&options, &parts);
        assert_eq!(last(&seq), Some(0.25));
        assert_relative::<f64>(&"f64", last(&out).unwrap(), 0.25, 8.0);
    }

    #[test]
    fn test_ewm_cov_tracks_only_when_mergeable() {
        let xs = [Some((1.0, 1.0)), None, None, Some((2.0, 2.0))];
        let mut plain: EwmCovState<f64> = EwmCovState::new(0.5, false, true, 1, false);
        plain.update_iter(xs).for_each(drop);
        assert_eq!(plain.tracking.null_rows(), 0);
        let mut mergeable: Cov<f64> = EwmCovState::new(0.5, false, true, 1, false);
        mergeable.update_iter(xs).for_each(drop);
        assert_eq!(mergeable.tracking.null_rows(), 2);
    }

    #[test]
    fn test_ewm_cov_combine_at_the_maximum() {
        // The difference of the two `x` means overflows, the correction doesn't.
        let parts = [
            vec![Some((-1.2e308, 0.0))],
            vec![Some((0.0, 0.0)), Some((1.2e308, 1e-300))],
            vec![Some((0.0, 0.0))],
        ];
        let options = Options::new(0.5, true, true, false);
        let (seq, out) = run_pairs(&options, &parts);
        assert_relative::<f64>(&"seq", last(&seq).unwrap(), 25_600_000.0, 16.0);
        assert_relative::<f64>(&"out", last(&out).unwrap(), 25_600_000.0, 16.0);
    }

    #[test]
    fn test_ewm_var_combine_zero_alpha() {
        // `1e-50` is zero in Float32.
        let parts = [vec![Some(1.0)], vec![Some(2f64.powi(60))], vec![Some(0.0)]];
        for (bias, want) in [(true, Some(0.0)), (false, None)] {
            let options = Options::new(1e-50, false, bias, false);
            let (seq, out) = run_parts::<Var<f32>>(&options, &parts);
            assert_eq!(seq, [want; 3]);
            assert_eq!(out, seq);
        }
        let options = Options::new(1e-50, false, true, false);
        for x in [f64::NAN, f64::INFINITY] {
            let parts = [vec![Some(1.0)], vec![Some(x)], vec![Some(0.0)]];
            let (seq, out) = run_parts::<Var<f32>>(&options, &parts);
            for xs in [&seq, &out] {
                assert_eq!(xs[0], Some(0.0));
                assert!(xs[1].unwrap().is_nan() && xs[2].unwrap().is_nan(), "{xs:?}");
            }
        }
    }

    #[test]
    fn test_ewm_var_combine_never_negative() {
        let mut rng = SmallRng::seed_from_u64(seed(&["near-constant"]));
        let mut negative = 0;
        for case in 0..3000 {
            let n = rng.random_range(2..=40);
            let c = 10f64.powf(rng.random_range(-3.0..3.0));
            let xs: Vec<Option<f64>> = (0..n)
                .map(|_| Some(c * (1.0 + rng.random_range(-4..=4) as f64 * f64::EPSILON)))
                .collect();
            let cuts = random_cuts(&mut rng, n);
            let alpha = [0.9, 0.5, 0.1, 0.01][rng.random_range(0..4)];
            let options = Options::new(alpha, rng.random_bool(0.5), true, false);
            let mut var = <Var<f64> as Kernel>::new(&options);
            let mut std = <Std<f64> as Kernel>::new(&options);
            let mut cov = cov_state::<f64>(&options);
            for part in split(&xs, &cuts) {
                let mut summary = <Var<f64> as Kernel>::new(&options);
                summary.run(part);
                cov.combine(&summary.0);
                var.combine(&summary);
                std.combine(&Std::new(summary.0));
                negative += (cov.cov < 0.0) as usize;
                assert!(var.0.cov >= 0.0, "{case} {options:?} {xs:?} {cuts:?}");
                let next = std.clone().run(&[Some(c)]);
                assert!(
                    !next[0].unwrap().is_nan(),
                    "{case} {options:?} {xs:?} {cuts:?}"
                );
            }
        }
        // The clamp did fire.
        assert!(negative > 0);
    }

    fn state_against_reference<T: TestFloat>()
    where
        f64: AsPrimitive<T>,
    {
        let eps = epsilon::<T>();
        let mut rng = SmallRng::seed_from_u64(seed(&["var state", &format!("{eps}")]));
        let cases = if eps < 1e-10 { 60 } else { 400 };
        for case in 0..cases {
            let big = max_value::<T>().sqrt() / 8.0;
            let (alpha, ignore_nulls, xs, cuts) = big_then_zeros_case::<T>(&mut rng, big);
            let r: f64 = (T::one() - AsPrimitive::<T>::as_(alpha)).as_();
            let x0: f64 = xs[0].unwrap().as_();
            for adjust in BOTH {
                let options = Options::new(alpha, adjust, true, ignore_nulls);
                let shares = first_share(&to_f64(&xs), alpha, r, adjust, ignore_nulls);
                let mut state = <Var<T> as Kernel>::new(&options);
                let mut end = 0;
                for part in split(&xs, &cuts) {
                    let mut summary = <Var<T> as Kernel>::new(&options);
                    summary.run(part);
                    state.combine(&summary);
                    end += part.len();
                    let last = (0..end).rev().find(|&i| xs[i].is_some()).unwrap();
                    // One value `x0` and zeros: the variance is `x0^2 * p * (1 - p)`.
                    let share = shares[last].unwrap();
                    let rest = Scaled::new(1.0 - share.to_f64());
                    let want = Scaled::new(x0 * x0).mul(share).mul(rest).to_f64();
                    let context = (case, &options, &cuts, end);
                    assert_state_close::<T>(&context, state.0.cov, want);
                }
            }
        }
    }

    #[test]
    fn test_ewm_var_combine_state_against_reference() {
        state_against_reference::<pf16>();
        state_against_reference::<f32>();
        state_against_reference::<f64>();
    }

    const XS: [Option<f64>; 7] = [
        Some(1.0),
        Some(5.0),
        Some(7.0),
        Some(1.0),
        Some(2.0),
        Some(1.0),
        Some(4.0),
    ];
    const YS: [Option<f64>; 7] = [None, Some(5.0), Some(7.0), None, None, Some(1.0), Some(4.0)];

    fn ewm_cov<I, T>(
        xs: I,
        ys: I,
        alpha: T,
        adjust: bool,
        bias: bool,
        min_samples: usize,
        ignore_nulls: bool,
    ) -> PrimitiveArray<T>
    where
        I: IntoIterator<Item = Option<T>>,
        I::IntoIter: TrustedLen,
        T: Float + NativeType + AddAssign + MulAssign + DivAssign + AsPrimitive<f64>,
    {
        let mut state: EwmCovState<T> =
            EwmCovState::new(alpha, adjust, bias, min_samples, ignore_nulls);
        let iter = state.update_iter(xs.into_iter().zip(ys).map(|(x, y)| x.zip(y)));

        iter.collect()
    }

    #[test]
    fn test_ewm_var() {
        assert_allclose!(
            ewm_var(XS.to_vec(), ALPHA, true, true, 0, true),
            PrimitiveArray::from([
                Some(0.0),
                Some(3.555_555_555_555_556),
                Some(4.244_897_959_183_674),
                Some(7.182_222_222_222_221),
                Some(3.796_045_785_639_958),
                Some(2.467_120_181_405_896),
                Some(2.476_036_952_073_904_3),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(XS.to_vec(), ALPHA, true, true, 0, false),
            PrimitiveArray::from([
                Some(0.0),
                Some(3.555_555_555_555_556),
                Some(4.244_897_959_183_674),
                Some(7.182_222_222_222_221),
                Some(3.796_045_785_639_958),
                Some(2.467_120_181_405_896),
                Some(2.476_036_952_073_904_3),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(XS.to_vec(), ALPHA, true, false, 0, true),
            PrimitiveArray::from([
                None,
                Some(8.0),
                Some(7.428_571_428_571_429),
                Some(11.542_857_142_857_143),
                Some(5.883_870_967_741_934_5),
                Some(3.760_368_663_594_470_6),
                Some(3.743_532_058_492_688_6),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(XS.to_vec(), ALPHA, true, false, 0, false),
            PrimitiveArray::from([
                None,
                Some(8.0),
                Some(7.428_571_428_571_429),
                Some(11.542_857_142_857_143),
                Some(5.883_870_967_741_934_5),
                Some(3.760_368_663_594_470_6),
                Some(3.743_532_058_492_688_6),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(XS.to_vec(), ALPHA, false, true, 0, true),
            PrimitiveArray::from([
                Some(0.0),
                Some(4.0),
                Some(6.0),
                Some(7.0),
                Some(3.75),
                Some(2.437_5),
                Some(2.484_375),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(XS.to_vec(), ALPHA, false, true, 0, false),
            PrimitiveArray::from([
                Some(0.0),
                Some(4.0),
                Some(6.0),
                Some(7.0),
                Some(3.75),
                Some(2.437_5),
                Some(2.484_375),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(XS.to_vec(), ALPHA, false, true, 0, false),
            PrimitiveArray::from([
                Some(0.0),
                Some(4.0),
                Some(6.0),
                Some(7.0),
                Some(3.75),
                Some(2.437_5),
                Some(2.484_375),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(XS.to_vec(), ALPHA, false, false, 0, true),
            PrimitiveArray::from([
                None,
                Some(8.0),
                Some(9.600_000_000_000_001),
                Some(10.666_666_666_666_666),
                Some(5.647_058_823_529_411),
                Some(3.659_824_046_920_821),
                Some(3.727_472_527_472_527_6),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(XS.to_vec(), ALPHA, false, false, 0, false),
            PrimitiveArray::from([
                None,
                Some(8.0),
                Some(9.600_000_000_000_001),
                Some(10.666_666_666_666_666),
                Some(5.647_058_823_529_411),
                Some(3.659_824_046_920_821),
                Some(3.727_472_527_472_527_6),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(YS.to_vec(), ALPHA, true, true, 0, true),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(0.888_888_888_888_889),
                None,
                None,
                Some(7.346_938_775_510_203),
                Some(3.555_555_555_555_555_4),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(YS.to_vec(), ALPHA, true, true, 0, false),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(0.888_888_888_888_889),
                None,
                None,
                Some(3.922_437_673_130_193_3),
                Some(2.549_788_542_868_127_3),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(YS.to_vec(), ALPHA, true, false, 0, true),
            PrimitiveArray::from([
                None,
                None,
                Some(2.0),
                None,
                None,
                Some(12.857_142_857_142_856),
                Some(5.714_285_714_285_714),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(YS.to_vec(), ALPHA, true, false, 0, false),
            PrimitiveArray::from([
                None,
                None,
                Some(2.0),
                None,
                None,
                Some(14.159_999_999_999_997),
                Some(5.039_513_677_811_549_5),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(YS.to_vec(), ALPHA, false, true, 0, true),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(1.0),
                None,
                None,
                Some(6.75),
                Some(3.437_5),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(YS.to_vec(), ALPHA, false, true, 0, false),
            PrimitiveArray::from([None, Some(0.0), Some(1.0), None, None, Some(4.2), Some(3.1)]),
            EPS
        );
        assert_allclose!(
            ewm_var(YS.to_vec(), ALPHA, false, false, 0, true),
            PrimitiveArray::from([
                None,
                None,
                Some(2.0),
                None,
                None,
                Some(10.8),
                Some(5.238_095_238_095_238),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(YS.to_vec(), ALPHA, false, false, 0, false),
            PrimitiveArray::from([
                None,
                None,
                Some(2.0),
                None,
                None,
                Some(12.352_941_176_470_589),
                Some(5.299_145_299_145_3),
            ]),
            EPS
        );
    }

    #[test]
    fn test_ewm_cov() {
        assert_allclose!(
            ewm_cov(XS.to_vec(), YS.to_vec(), ALPHA, true, true, 0, true),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(0.888_888_888_888_889),
                None,
                None,
                Some(7.346_938_775_510_203),
                Some(3.555_555_555_555_555_4)
            ]),
            EPS
        );
        assert_allclose!(
            ewm_cov(XS.to_vec(), YS.to_vec(), ALPHA, true, true, 0, false),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(0.888_888_888_888_889),
                None,
                None,
                Some(3.922_437_673_130_193_3),
                Some(2.549_788_542_868_127_3)
            ]),
            EPS
        );
        assert_allclose!(
            ewm_cov(XS.to_vec(), YS.to_vec(), ALPHA, true, false, 0, true),
            PrimitiveArray::from([
                None,
                None,
                Some(2.0),
                None,
                None,
                Some(12.857_142_857_142_856),
                Some(5.714_285_714_285_714)
            ]),
            EPS
        );
        assert_allclose!(
            ewm_cov(XS.to_vec(), YS.to_vec(), ALPHA, true, false, 0, false),
            PrimitiveArray::from([
                None,
                None,
                Some(2.0),
                None,
                None,
                Some(14.159_999_999_999_997),
                Some(5.039_513_677_811_549_5)
            ]),
            EPS
        );
        assert_allclose!(
            ewm_cov(XS.to_vec(), YS.to_vec(), ALPHA, false, true, 0, true),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(1.0),
                None,
                None,
                Some(6.75),
                Some(3.437_5)
            ]),
            EPS
        );
        assert_allclose!(
            ewm_cov(XS.to_vec(), YS.to_vec(), ALPHA, false, true, 0, false),
            PrimitiveArray::from([None, Some(0.0), Some(1.0), None, None, Some(4.2), Some(3.1)]),
            EPS
        );
        assert_allclose!(
            ewm_cov(XS.to_vec(), YS.to_vec(), ALPHA, false, false, 0, true),
            PrimitiveArray::from([
                None,
                None,
                Some(2.0),
                None,
                None,
                Some(10.8),
                Some(5.238_095_238_095_238)
            ]),
            EPS
        );
        assert_allclose!(
            ewm_cov(XS.to_vec(), YS.to_vec(), ALPHA, false, false, 0, false),
            PrimitiveArray::from([
                None,
                None,
                Some(2.0),
                None,
                None,
                Some(12.352_941_176_470_589),
                Some(5.299_145_299_145_3)
            ]),
            EPS
        );
    }

    #[test]
    fn test_ewm_std() {
        assert_allclose!(
            ewm_std(XS.to_vec(), ALPHA, true, true, 0, true),
            PrimitiveArray::from([
                Some(0.0),
                Some(1.885_618_083_164_126_7),
                Some(2.060_315_014_550_851_3),
                Some(2.679_966_832_298_904),
                Some(1.948_344_370_392_451_5),
                Some(1.570_706_904_997_204_2),
                Some(1.573_542_802_746_053_2),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(XS.to_vec(), ALPHA, true, true, 0, false),
            PrimitiveArray::from([
                Some(0.0),
                Some(1.885_618_083_164_126_7),
                Some(2.060_315_014_550_851_3),
                Some(2.679_966_832_298_904),
                Some(1.948_344_370_392_451_5),
                Some(1.570_706_904_997_204_2),
                Some(1.573_542_802_746_053_2),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(XS.to_vec(), ALPHA, true, false, 0, true),
            PrimitiveArray::from([
                None,
                Some(2.828_427_124_746_190_3),
                Some(2.725_540_575_476_987_5),
                Some(3.397_478_056_273_085_3),
                Some(2.425_669_179_369_259),
                Some(1.939_167_002_502_484_5),
                Some(1.934_820_937_061_796_6),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(XS.to_vec(), ALPHA, true, false, 0, false),
            PrimitiveArray::from([
                None,
                Some(2.828_427_124_746_190_3),
                Some(2.725_540_575_476_987_5),
                Some(3.397_478_056_273_085_3),
                Some(2.425_669_179_369_259),
                Some(1.939_167_002_502_484_5),
                Some(1.934_820_937_061_796_6),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(XS.to_vec(), ALPHA, false, true, 0, true),
            PrimitiveArray::from([
                Some(0.0),
                Some(2.0),
                Some(2.449_489_742_783_178),
                Some(2.645_751_311_064_590_7),
                Some(1.936_491_673_103_708_5),
                Some(1.561_249_499_599_599_6),
                Some(1.576_190_026_614_811_4),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(XS.to_vec(), ALPHA, false, true, 0, false),
            PrimitiveArray::from([
                Some(0.0),
                Some(2.0),
                Some(2.449_489_742_783_178),
                Some(2.645_751_311_064_590_7),
                Some(1.936_491_673_103_708_5),
                Some(1.561_249_499_599_599_6),
                Some(1.576_190_026_614_811_4),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(XS.to_vec(), ALPHA, false, false, 0, true),
            PrimitiveArray::from([
                None,
                Some(2.828_427_124_746_190_3),
                Some(3.098_386_676_965_933_6),
                Some(3.265_986_323_710_904),
                Some(2.376_354_103_144_018_3),
                Some(1.913_066_660_344_281_2),
                Some(1.930_666_342_865_210_7),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(XS.to_vec(), ALPHA, false, false, 0, false),
            PrimitiveArray::from([
                None,
                Some(2.828_427_124_746_190_3),
                Some(3.098_386_676_965_933_6),
                Some(3.265_986_323_710_904),
                Some(2.376_354_103_144_018_3),
                Some(1.913_066_660_344_281_2),
                Some(1.930_666_342_865_210_7),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(YS.to_vec(), ALPHA, true, true, 0, true),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(0.942_809_041_582_063_4),
                None,
                None,
                Some(2.710_523_708_715_753_4),
                Some(1.885_618_083_164_126_7),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(YS.to_vec(), ALPHA, true, true, 0, false),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(0.942_809_041_582_063_4),
                None,
                None,
                Some(1.980_514_497_076_503),
                Some(1.596_805_731_098_222),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(YS.to_vec(), ALPHA, true, false, 0, true),
            PrimitiveArray::from([
                None,
                None,
                Some(SQRT_2),
                None,
                None,
                Some(3.585_685_828_003_181),
                Some(2.390_457_218_668_787),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(YS.to_vec(), ALPHA, true, false, 0, false),
            PrimitiveArray::from([
                None,
                None,
                Some(SQRT_2),
                None,
                None,
                Some(3.762_977_544_445_355_3),
                Some(2.244_886_116_891_356),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(YS.to_vec(), ALPHA, false, true, 0, true),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(1.0),
                None,
                None,
                Some(2.598_076_211_353_316),
                Some(1.854_049_621_773_915_7),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(YS.to_vec(), ALPHA, false, true, 0, false),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(1.0),
                None,
                None,
                Some(2.049_390_153_191_92),
                Some(1.760_681_686_165_901),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(YS.to_vec(), ALPHA, false, false, 0, true),
            PrimitiveArray::from([
                None,
                None,
                Some(SQRT_2),
                None,
                None,
                Some(3.286_335_345_030_997),
                Some(2.288_688_541_085_317_5),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_std(YS.to_vec(), ALPHA, false, false, 0, false),
            PrimitiveArray::from([
                None,
                None,
                Some(SQRT_2),
                None,
                None,
                Some(3.514_675_116_774_036_7),
                Some(2.301_987_249_996_250_4),
            ]),
            EPS
        );
    }

    #[test]
    fn test_ewm_min_samples() {
        assert_allclose!(
            ewm_var(YS.to_vec(), ALPHA, true, true, 0, false),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(0.888_888_888_888_889),
                None,
                None,
                Some(3.922_437_673_130_193_3),
                Some(2.549_788_542_868_127_3),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(YS.to_vec(), ALPHA, true, true, 1, false),
            PrimitiveArray::from([
                None,
                Some(0.0),
                Some(0.888_888_888_888_889),
                None,
                None,
                Some(3.922_437_673_130_193_3),
                Some(2.549_788_542_868_127_3),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_var(YS.to_vec(), ALPHA, true, true, 2, false),
            PrimitiveArray::from([
                None,
                None,
                Some(0.888_888_888_888_889),
                None,
                None,
                Some(3.922_437_673_130_193_3),
                Some(2.549_788_542_868_127_3),
            ]),
            EPS
        );
    }
}
