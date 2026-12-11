use num_traits::AsPrimitive;
use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::types::NativeType;

use super::merge::{
    GapShares, Tracking, decay, half_diff, ln_pos, ln_share, merge_mean, mul_exp, round_mean,
};
use crate::ewm::{EWMOptions, EwmMergeable, EwmStateUpdate};

pub fn ewm_mean<I, T>(
    xs: I,
    alpha: T,
    adjust: bool,
    min_samples: usize,
    ignore_nulls: bool,
) -> PrimitiveArray<T>
where
    I: IntoIterator<Item = Option<T>>,
    T: num_traits::Float + NativeType + std::ops::MulAssign,
{
    let mut state: EwmMeanState<T> = EwmMeanState::new(alpha, adjust, min_samples, ignore_nulls);
    state.update_iter(xs).collect()
}

/// With `MERGEABLE`, the state also tracks what [`EwmMergeable::combine`] needs, at a cost per row.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EwmMeanState<T, const MERGEABLE: bool = false> {
    weighted_mean: T,
    weight: T,
    alpha: T,
    non_null_count: usize,
    adjust: bool,
    min_samples: usize,
    ignore_nulls: bool,
    tracking: Tracking<T, T>,
}

impl<T, const MERGEABLE: bool> EwmMeanState<T, MERGEABLE>
where
    T: NativeType + num_traits::Float + std::ops::MulAssign,
{
    pub fn from_options(options: &EWMOptions) -> Self
    where
        f64: AsPrimitive<T>,
    {
        Self::new(
            options.alpha.as_(),
            options.adjust,
            options.min_samples,
            options.ignore_nulls,
        )
    }

    pub fn new(alpha: T, adjust: bool, min_samples: usize, ignore_nulls: bool) -> Self {
        Self {
            weighted_mean: T::zero(),
            weight: T::zero(),
            alpha,
            non_null_count: 0,
            adjust,
            min_samples: min_samples.max(1),
            ignore_nulls,
            tracking: Tracking::default(),
        }
    }

    pub fn update(&mut self, values: &PrimitiveArray<T>) -> PrimitiveArray<T> {
        self.update_iter(values.iter().map(|x| x.copied()))
            .collect()
    }

    pub fn update_iter<I>(&mut self, values: I) -> impl Iterator<Item = Option<T>>
    where
        I: IntoIterator<Item = Option<T>>,
    {
        let new_value_weight = if self.adjust { T::one() } else { self.alpha };
        let to_f64 = |v: T| v.to_f64().unwrap_or(f64::NAN);
        let mut gap_shares = GapShares::new(to_f64(T::one() - self.alpha), to_f64(self.alpha));

        values.into_iter().map(move |opt_v| {
            if self.non_null_count == 0
                && let Some(v) = opt_v
            {
                // Initialize
                self.non_null_count = 1;
                self.weighted_mean = v;
                self.weight = T::one();
                if MERGEABLE {
                    self.tracking.on_first(v);
                }
            } else {
                if MERGEABLE && opt_v.is_none() && !self.ignore_nulls {
                    self.tracking.on_null(self.non_null_count > 0, self.weight);
                }
                if opt_v.is_some() || !self.ignore_nulls {
                    self.weight *= T::one() - self.alpha;
                }

                if let Some(new_v) = opt_v {
                    if MERGEABLE {
                        self.tracking.on_value(self.adjust, &mut gap_shares);
                    }
                    let new_weight = self.weight + new_value_weight;

                    let new_value_frac = new_value_weight / new_weight;
                    let mut new_mean =
                        self.weighted_mean + (new_v - self.weighted_mean) * new_value_frac;
                    if !new_mean.is_finite() && new_v.is_finite() && self.weighted_mean.is_finite()
                    {
                        // `new_v - weighted_mean` overflowed, the mean itself is in range.
                        new_mean = self.weighted_mean * (self.weight / new_weight)
                            + new_v * new_value_frac;
                    }
                    self.weighted_mean = new_mean;

                    self.weight = if self.adjust {
                        self.weight + T::one()
                    } else {
                        T::one()
                    };

                    self.non_null_count += 1;
                }
            }

            (opt_v.is_some() && self.non_null_count >= self.min_samples)
                .then_some(self.weighted_mean)
        })
    }
}

impl<T> EwmMergeable for EwmMeanState<T, true>
where
    T: NativeType + num_traits::Float + std::ops::MulAssign + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    type Plain = EwmMeanState<T>;

    fn from_options(options: &EWMOptions) -> Self {
        Self::from_options(options)
    }

    fn combine(&mut self, other: &Self) {
        assert!(
            self.alpha == other.alpha
                && self.adjust == other.adjust
                && self.min_samples == other.min_samples
                && self.ignore_nulls == other.ignore_nulls,
            "ewm states with different options can't be combined"
        );
        let r = T::one() - self.alpha;
        if other.non_null_count == 0 {
            let null_rows = other.tracking.null_rows();
            self.tracking
                .push_nulls(self.non_null_count > 0, self.weight, null_rows);
            self.weight = decay(self.weight, r, null_rows);
            return;
        }
        if self.non_null_count == 0 {
            let null_rows = self.tracking.null_rows();
            *self = other.clone();
            self.tracking.prepend_nulls(null_rows);
            return;
        }

        let m1: f64 = self.weighted_mean.as_();
        let m2: f64 = other.weighted_mean.as_();
        let finite = m1.is_finite() && m2.is_finite();
        let ln_r = ln_pos(r.as_());
        let other_rows = other.tracking.rows_at_last(other.non_null_count);
        let other_trailing = other.tracking.trailing_nulls();
        let other_weight = other.tracking.weights_at_last(other.weight);
        if self.adjust {
            let l1 = self.ln_weight_into(other_rows, ln_r);
            let l2 = ln_pos(other_weight.as_());
            let mean = merge_mean(m1, l1, m2, l2);
            self.weighted_mean = if finite { round_mean(mean) } else { mean.as_() };
            let weight = decay(self.weight, r, other_rows) + other_weight;
            self.tracking.set_weights_at_last(weight);
            self.weight = decay(weight, r, other_trailing);
        } else if self.alpha == T::zero() {
            // Every value after the first weighs nothing, but the row kernel's
            // `mean + (v - mean) * 0` is NaN when either side isn't finite.
            if !finite {
                self.weighted_mean = T::nan();
            }
        } else {
            // `other`'s first value stands in for `self`, which takes over its share of `other`.
            let ln_alpha = ln_pos(self.alpha.as_());
            let rows_to_first = other.tracking.rows_to_first;
            let ln_lambda = ln_share(self.ln_weight_into(rows_to_first, ln_r) - ln_alpha);
            let ln_share_in = other
                .tracking
                .ln_retention(other.non_null_count, self.ln_kept())
                + ln_lambda;
            let first: f64 = other.tracking.first.as_();
            self.weighted_mean = if finite && first.is_finite() {
                let (d, k) = half_diff(m1, first);
                round_mean((m2 / k + mul_exp(d, ln_share_in)) * k)
            } else {
                (m2 + ln_share_in.exp() * (m1 - first)).as_()
            };
            self.tracking.append_gaps(&other.tracking, ln_lambda);
            self.weight = other.weight;
            self.tracking.set_weights_at_last(other_weight);
        }
        self.non_null_count += other.non_null_count;
        self.tracking.append(&other.tracking);
    }

    fn advance(&mut self, values: &dyn Array) {
        let values: &PrimitiveArray<T> = values.as_any().downcast_ref().unwrap();
        self.update_iter(values.iter().map(|x| x.copied()))
            .for_each(drop);
    }

    fn into_plain(self) -> EwmMeanState<T> {
        EwmMeanState {
            weighted_mean: self.weighted_mean,
            weight: self.weight,
            alpha: self.alpha,
            non_null_count: self.non_null_count,
            adjust: self.adjust,
            min_samples: self.min_samples,
            ignore_nulls: self.ignore_nulls,
            tracking: self.tracking,
        }
    }
}

impl<T> EwmMeanState<T, true>
where
    T: NativeType + num_traits::Float + std::ops::MulAssign + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    /// `ln` of this state's weight `rows` rows into a later one, from its last value on.
    fn ln_weight_into(&self, rows: u64, ln_r: f64) -> f64 {
        let weight = self.tracking.weights_at_last(self.weight);
        self.tracking.ln_weight_into(weight.as_(), rows, ln_r)
    }

    /// `ln` of the share of the mean kept when a value follows another without a null between them.
    fn ln_kept(&self) -> f64 {
        let r = T::one() - self.alpha;
        let frac: f64 = (self.alpha / (r + self.alpha)).as_();
        if frac < 1.0 {
            (-frac).ln_1p()
        } else {
            f64::NEG_INFINITY
        }
    }
}

impl<T, const MERGEABLE: bool> EwmStateUpdate for EwmMeanState<T, MERGEABLE>
where
    T: NativeType + num_traits::Float + std::ops::MulAssign,
{
    fn ewm_state_update(&mut self, values: &dyn Array) -> Box<dyn Array> {
        let values: &PrimitiveArray<T> = values.as_any().downcast_ref().unwrap();

        let out: PrimitiveArray<T> = self.update(values);

        out.boxed()
    }
}

#[cfg(test)]
mod test {
    use polars_utils::float16::pf16;
    use rand::prelude::*;

    use super::super::assert_allclose;
    use super::super::test_util::*;
    use super::*;
    const ALPHA: f64 = 0.5;
    const EPS: f64 = 1e-15;
    type Mean<T> = EwmMeanState<T, true>;

    impl<T: TestFloat> Kernel for Mean<T>
    where
        f64: AsPrimitive<T>,
    {
        type T = T;
        const STAT: Stat = Stat::Mean;

        fn new(options: &Options) -> Self {
            EwmMergeable::from_options(&options.ewm())
        }

        fn run(&mut self, xs: &[Option<T>]) -> Vec<Option<T>> {
            self.update_iter(xs.iter().copied()).collect()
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
    fn test_ewm_mean_combine_splits() {
        split_test::<Mean<pf16>>(&BOTH, &[false]);
        split_test::<Mean<f32>>(&BOTH, &[false]);
        split_test::<Mean<f64>>(&BOTH, &[false]);
    }

    #[test]
    fn test_ewm_mean_mergeable_api() {
        mergeable_api_test::<Mean<pf16>>(&BOTH, &[false]);
        mergeable_api_test::<Mean<f32>>(&BOTH, &[false]);
        mergeable_api_test::<Mean<f64>>(&BOTH, &[false]);
    }

    #[test]
    fn test_ewm_mean_combine_stress() {
        stress_test::<Mean<pf16>>(&BOTH, &[false]);
        stress_test::<Mean<f32>>(&BOTH, &[false]);
        stress_test::<Mean<f64>>(&BOTH, &[false]);
    }

    #[test]
    fn test_ewm_mean_combine_non_finite() {
        non_finite_test::<Mean<pf16>>(&BOTH, &[false]);
        non_finite_test::<Mean<f32>>(&BOTH, &[false]);
        non_finite_test::<Mean<f64>>(&BOTH, &[false]);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_ewm_mean_combine_serde() {
        serde_test::<Mean<pf16>>(&BOTH, &[false]);
        serde_test::<Mean<f32>>(&BOTH, &[false]);
        serde_test::<Mean<f64>>(&BOTH, &[false]);
    }

    fn last(xs: &[Option<f64>]) -> f64 {
        xs.last().copied().flatten().unwrap()
    }

    #[test]
    fn test_ewm_mean_combine_starts_from_the_heavier_partition() {
        let options = Options::new(0.5, true, false, false);
        let parts = [
            vec![Some(2f64.powi(60))],
            repeat(Some(1.0), 120),
            vec![Some(1.0)],
        ];
        let (_, out) = run_parts::<Mean<f64>>(&options, &parts);
        assert_eq!(last(&out), 1.0);
    }

    #[test]
    fn test_ewm_mean_combine_zero_weights() {
        // With `alpha=1` the null erases every weight before the last value.
        let options = Options::new(1.0, true, false, false);
        for (parts, want) in [
            (
                [vec![Some(2.0)], vec![Some(6.0), None], vec![Some(8.0)]],
                8.0,
            ),
            (
                [vec![Some(1.0)], vec![Some(3.0), None], vec![Some(4.0)]],
                4.0,
            ),
        ] {
            let (seq, out) = run_parts::<Mean<f64>>(&options, &parts);
            assert_eq!(out, seq);
            assert_eq!(last(&out), want);
        }
    }

    #[test]
    fn test_ewm_mean_combine_overflowing_difference() {
        let options = Options::new(0.5, false, false, false);
        let parts = [vec![Some(40000.0)], vec![Some(-40000.0), Some(40000.0)]];
        let (seq, out) = run_parts::<Mean<pf16>>(&options, &parts);
        assert_eq!(out, seq);
        assert_eq!(out, [Some(40000.0), Some(0.0), Some(20000.0)]);

        let m = f64::MAX;
        let options = Options::new(0.25, false, false, false);
        let parts = [vec![Some(m)], vec![Some(-m)], vec![Some(0.0)]];
        let (seq, out) = run_parts::<Mean<f64>>(&options, &parts);
        for (got, want) in out.iter().zip(&seq) {
            assert!((got.unwrap() - want.unwrap()).abs() <= 8.0 * f64::EPSILON * m);
        }
        assert!((last(&out) / m - 0.375).abs() < 1e-15);
    }

    #[test]
    fn test_ewm_mean_combine_retention_keeps_decaying() {
        // Float16 retention would stall at a subnormal.
        let options = Options::new(0.25, false, false, false);
        let parts = [vec![Some(30000.0)], repeat(Some(0.0), 128), vec![Some(0.0)]];
        let (_, out) = run_parts::<Mean<pf16>>(&options, &parts);
        assert_eq!(last(&out), 0.0);
    }

    #[test]
    fn test_ewm_mean_combine_contribution_survives() {
        // The incoming weight is `2^-24`, half a Float16 subnormal of the total weight 2.
        let options = Options::new(0.5, true, false, false);
        let parts = [vec![Some(16384.0)], repeat(Some(0.0), 24), vec![Some(0.0)]];
        let (_, out) = run_parts::<Mean<pf16>>(&options, &parts);
        let l = 25.0 * 2f64.ln();
        assert_relative::<pf16>(&"f16", last(&out), 0.000244140625, 8.0 + 2.0 * l);
    }

    #[test]
    fn test_ewm_mean_combine_null_runs_in_either_partition() {
        // Float16 weights stall at a subnormal in a null run; where the run ends must not matter.
        let options = Options::new(0.25, false, false, false);
        let gap_inside = [
            vec![Some(32768.0)],
            [vec![Some(0.0)], repeat(None, 128), vec![Some(0.0)]].concat(),
            vec![Some(0.0)],
        ];
        let gap_starting = [
            vec![Some(32768.0)],
            vec![Some(0.0)],
            [repeat(None, 128), vec![Some(0.0)]].concat(),
            vec![Some(0.0)],
        ];
        for parts in [&gap_inside[..], &gap_starting[..]] {
            let (seq, out) = run_parts::<Mean<pf16>>(&options, parts);
            assert_eq!(last(&seq), 0.0);
            assert_eq!(last(&out), 0.0, "{parts:?}");
        }

        for adjust in [false, true] {
            let options = Options::new(0.25, adjust, false, false);
            let null_partition = [
                vec![Some(32768.0)],
                repeat(None, 128),
                vec![Some(0.0)],
                vec![Some(0.0)],
            ];
            let null_starting = [
                vec![Some(32768.0)],
                [repeat(None, 128), vec![Some(0.0)]].concat(),
                vec![Some(0.0)],
            ];
            for parts in [&null_partition[..], &null_starting[..]] {
                let (seq, out) = run_parts::<Mean<pf16>>(&options, parts);
                assert_eq!(last(&seq), 0.0);
                assert_eq!(last(&out), 0.0, "{adjust} {parts:?}");
            }
        }
    }

    /// Every partition of every row of the family is finite and within 4 ulps of a sequential run.
    fn at_max_family<T: TestFloat>()
    where
        f64: AsPrimitive<T>,
    {
        let max = max_value::<T>();
        let ulp = 2f64.powi((max * epsilon::<T>() / 2.0).log2().round() as i32);
        for adjust in [false, true] {
            for alpha in [0.5, 0.125, 0.0625] {
                let options = Options::new(alpha, adjust, false, false);
                for top in 0..2 {
                    for k in 0..13 {
                        for j in 0..2 {
                            for n in 1..9 {
                                let hi = max - top as f64 * ulp;
                                let middle = [
                                    vec![Some(hi - k as f64 * ulp)],
                                    repeat(Some(hi - j as f64 * ulp), n),
                                ]
                                .concat();
                                let parts = [vec![Some(hi)], middle, vec![Some(hi)]];
                                let (seq, out) = run_parts::<Mean<T>>(&options, &parts);
                                for (got, want) in out.iter().zip(&seq) {
                                    let (got, want) = (got.unwrap(), want.unwrap());
                                    assert!(
                                        got.is_finite() && (got - want).abs() <= 4.0 * ulp,
                                        "{options:?} {parts:?}: {got} vs {want}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_ewm_mean_combine_stays_finite_at_the_maximum() {
        let options = Options::new(0.125, false, false, false);
        let middle = vec![Some(65312.0), Some(65504.0), Some(65504.0), Some(65504.0)];
        let parts = [vec![Some(65504.0)], middle, vec![Some(65504.0)]];
        let (seq, out) = run_parts::<Mean<pf16>>(&options, &parts);
        assert_eq!(last(&seq), 65472.0);
        assert_eq!(last(&out), 65504.0);

        at_max_family::<pf16>();
        at_max_family::<f32>();
        at_max_family::<f64>();
    }

    /// Every split of every short sequence of the extreme values agrees with a sequential run.
    fn both_signs_at_max<T: TestFloat>()
    where
        f64: AsPrimitive<T>,
    {
        let m = max_value::<T>();
        let half: f64 = AsPrimitive::<f64>::as_(AsPrimitive::<T>::as_(m / 2.0));
        let values = [m, -m, half, -half, 0.0];
        let tolerance = 8.0 * epsilon::<T>() * m;
        for adjust in [false, true] {
            for alpha in [0.5, 0.25, 0.125] {
                let options = Options::new(alpha, adjust, false, false);
                for n in 2..=3u32 {
                    for code in 0..5usize.pow(n) {
                        let xs: Vec<Option<f64>> = (0..n)
                            .map(|i| Some(values[code / 5usize.pow(i) % 5]))
                            .collect();
                        for mask in 1..(1usize << (n - 1)) {
                            let cuts: Vec<usize> = (1..n as usize)
                                .filter(|i| mask >> (i - 1) & 1 == 1)
                                .collect();
                            let parts: Vec<Vec<Option<f64>>> =
                                split(&xs, &cuts).into_iter().map(<[_]>::to_vec).collect();
                            let (seq, out) = run_parts::<Mean<T>>(&options, &parts);
                            for (got, want) in out.iter().zip(&seq) {
                                let (got, want) = (got.unwrap(), want.unwrap());
                                let close = if got.is_finite() && want.is_finite() {
                                    (got - want).abs() <= tolerance
                                } else {
                                    got.to_bits() == want.to_bits()
                                };
                                assert!(close, "{options:?} {parts:?}: {got} vs {want}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_ewm_mean_combine_both_signs_at_the_maximum() {
        both_signs_at_max::<pf16>();
        both_signs_at_max::<f32>();
        both_signs_at_max::<f64>();
    }

    #[test]
    fn test_ewm_mean_combine_zero_alpha() {
        // `1e-50` is zero in Float32.
        let options = Options::new(1e-50, false, false, false);
        let parts = [vec![Some(1.0)], vec![Some(2f64.powi(60))], vec![Some(0.0)]];
        let (seq, out) = run_parts::<Mean<f32>>(&options, &parts);
        assert_eq!(seq, [Some(1.0); 3]);
        assert_eq!(out, seq);
        for x in [f64::NAN, f64::INFINITY] {
            let parts = [vec![Some(1.0)], vec![Some(x)], vec![Some(0.0)]];
            let (seq, out) = run_parts::<Mean<f32>>(&options, &parts);
            for xs in [&seq, &out] {
                assert_eq!(xs[0], Some(1.0));
                assert!(xs[1].unwrap().is_nan() && xs[2].unwrap().is_nan(), "{xs:?}");
            }
        }
    }

    /// After every `combine` of a big value followed by zeros and null runs, the merged mean
    /// against the big value's exact share of the weights.
    fn state_against_reference<T: TestFloat>()
    where
        f64: AsPrimitive<T>,
    {
        let eps = epsilon::<T>();
        let mut rng = SmallRng::seed_from_u64(seed(&["mean state", &format!("{eps}")]));
        let cases = if eps < 1e-10 { 60 } else { 400 };
        for case in 0..cases {
            let big = max_value::<T>() / 2.0;
            let (alpha, ignore_nulls, xs, cuts) = big_then_zeros_case::<T>(&mut rng, big);
            let r: f64 = (T::one() - AsPrimitive::<T>::as_(alpha)).as_();
            let x0: f64 = xs[0].unwrap().as_();
            for adjust in [false, true] {
                let options = Options::new(alpha, adjust, false, ignore_nulls);
                let shares = first_share(&to_f64(&xs), alpha, r, adjust, ignore_nulls);
                let mut state = Mean::<T>::new(alpha.as_(), adjust, 1, ignore_nulls);
                let mut end = 0;
                for part in split(&xs, &cuts) {
                    let mut summary = <Mean<T> as Kernel>::new(&options);
                    summary.run(part);
                    state.combine(&summary);
                    end += part.len();
                    let last = (0..end).rev().find(|&i| xs[i].is_some()).unwrap();
                    let share = shares[last].unwrap();
                    let want = x0.signum() * Scaled::new(x0.abs()).mul(share).to_f64();
                    let context = (case, &options, &cuts, end);
                    assert_state_close::<T>(&context, state.weighted_mean, want);
                }
            }
        }
    }

    #[test]
    fn test_ewm_mean_combine_state_against_reference() {
        state_against_reference::<pf16>();
        state_against_reference::<f32>();
        state_against_reference::<f64>();
    }

    #[test]
    fn test_ewm_mean_tracks_only_when_mergeable() {
        let xs = [Some(1.0), None, None, Some(2.0)];
        let mut plain: EwmMeanState<f64> = EwmMeanState::new(0.5, false, 1, false);
        plain.update_iter(xs).for_each(drop);
        assert_eq!(plain.tracking.null_rows(), 0);
        let mut mergeable: Mean<f64> = EwmMeanState::new(0.5, false, 1, false);
        mergeable.update_iter(xs).for_each(drop);
        assert_eq!(mergeable.tracking.null_rows(), 2);
    }

    #[test]
    fn test_ewm_mean_without_null() {
        let xs: Vec<Option<f64>> = vec![Some(1.0), Some(2.0), Some(3.0)];
        for adjust in [false, true] {
            for ignore_nulls in [false, true] {
                for min_samples in [0, 1] {
                    let result = ewm_mean(xs.clone(), ALPHA, adjust, min_samples, ignore_nulls);
                    let expected = match adjust {
                        false => PrimitiveArray::from([Some(1.0f64), Some(1.5f64), Some(2.25f64)]),
                        true => PrimitiveArray::from([
                            Some(1.0),
                            Some(1.666_666_666_666_666_7),
                            Some(2.428_571_428_571_428_4),
                        ]),
                    };
                    assert_allclose!(result, expected, 1e-15);
                }
                let result = ewm_mean(xs.clone(), ALPHA, adjust, 2, ignore_nulls);
                let expected = match adjust {
                    false => PrimitiveArray::from([None, Some(1.5f64), Some(2.25f64)]),
                    true => PrimitiveArray::from([
                        None,
                        Some(1.666_666_666_666_666_7),
                        Some(2.428_571_428_571_428_4),
                    ]),
                };
                assert_allclose!(result, expected, EPS);
            }
        }
    }

    #[test]
    fn test_ewm_mean_with_null() {
        let xs1 = vec![
            None,
            None,
            Some(5.0f64),
            Some(7.0f64),
            None,
            Some(2.0f64),
            Some(1.0f64),
            Some(4.0f64),
        ];
        assert_allclose!(
            ewm_mean(xs1.clone(), 0.5, true, 0, true),
            PrimitiveArray::from([
                None,
                None,
                Some(5.0),
                Some(6.333_333_333_333_333),
                None,
                Some(3.857_142_857_142_857),
                Some(2.333_333_333_333_333_5),
                Some(3.193_548_387_096_774),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_mean(xs1.clone(), 0.5, true, 0, false),
            PrimitiveArray::from([
                None,
                None,
                Some(5.0),
                Some(6.333_333_333_333_333),
                None,
                Some(3.181_818_181_818_181_7),
                Some(1.888_888_888_888_888_8),
                Some(3.033_898_305_084_745_7),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_mean(xs1.clone(), 0.5, false, 0, true),
            PrimitiveArray::from([
                None,
                None,
                Some(5.0),
                Some(6.0),
                None,
                Some(4.0),
                Some(2.5),
                Some(3.25),
            ]),
            EPS
        );
        assert_allclose!(
            ewm_mean(xs1, 0.5, false, 0, false),
            PrimitiveArray::from([
                None,
                None,
                Some(5.0),
                Some(6.0),
                None,
                Some(3.333_333_333_333_333_5),
                Some(2.166_666_666_666_667),
                Some(3.083_333_333_333_333_5),
            ]),
            EPS
        );
    }
}
