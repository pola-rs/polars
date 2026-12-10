use num_traits::AsPrimitive;
use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::types::NativeType;

use super::merge::{
    GapShares, decay, half_diff, ln_pos, ln_share, merge_mean, mul_exp, round_mean, times,
};
use crate::ewm::EwmStateUpdate;

pub fn ewm_mean<I, T>(
    xs: I,
    alpha: T,
    adjust: bool,
    min_samples: usize,
    ignore_nulls: bool,
) -> PrimitiveArray<T>
where
    I: IntoIterator<Item = Option<T>>,
    T: num_traits::Float + NativeType + std::ops::MulAssign + AsPrimitive<f64>,
{
    let mut state: EwmMeanState<T> = EwmMeanState::new(alpha, adjust, min_samples, ignore_nulls);
    state.update_iter(xs).collect()
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EwmMeanState<T> {
    weighted_mean: T,
    weight: T,
    alpha: T,
    non_null_count: usize,
    adjust: bool,
    min_samples: usize,
    ignore_nulls: bool,
    /// The nulls that decayed the state (none with `ignore_nulls`), and those after its last value.
    null_rows: u64,
    trailing_nulls: u64,
    /// `weight` right after the last non-null value, once nulls follow it.
    weight_at_last: T,
    /// The first non-null value and the decaying rows up to and including it.
    first: T,
    rows_to_first: u64,
    /// With `adjust=False`, the values that followed a null, and the sum of the logarithms of the
    /// shares of the state they kept.
    gap_values: usize,
    gap_ln: f64,
}

impl<T> EwmMeanState<T>
where
    T: NativeType + num_traits::Float + std::ops::MulAssign + AsPrimitive<f64>,
{
    pub fn new(alpha: T, adjust: bool, min_samples: usize, ignore_nulls: bool) -> Self {
        Self {
            weighted_mean: T::zero(),
            weight: T::zero(),
            alpha,
            non_null_count: 0,
            adjust,
            min_samples: min_samples.max(1),
            ignore_nulls,
            null_rows: 0,
            trailing_nulls: 0,
            weight_at_last: T::zero(),
            first: T::zero(),
            rows_to_first: 0,
            gap_values: 0,
            gap_ln: 0.0,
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
        let mut gap_shares = GapShares::new(
            ln_pos((T::one() - self.alpha).as_()),
            ln_pos(self.alpha.as_()),
        );

        values.into_iter().map(move |opt_v| {
            if self.non_null_count == 0
                && let Some(v) = opt_v
            {
                // Initialize
                self.non_null_count = 1;
                self.weighted_mean = v;
                self.weight = T::one();
                self.first = v;
                self.rows_to_first = self.null_rows + 1;
            } else {
                if opt_v.is_none() && !self.ignore_nulls {
                    self.null_rows += 1;
                    if self.non_null_count > 0 {
                        if self.trailing_nulls == 0 {
                            self.weight_at_last = self.weight;
                        }
                        self.trailing_nulls += 1;
                    }
                }
                if opt_v.is_some() || !self.ignore_nulls {
                    self.weight *= T::one() - self.alpha;
                }

                if let Some(new_v) = opt_v {
                    if self.trailing_nulls != 0 {
                        if !self.adjust {
                            // From the row count, not from `weight`, which may have stalled.
                            self.gap_values += 1;
                            self.gap_ln += gap_shares.ln_kept(self.trailing_nulls + 1);
                        }
                        self.trailing_nulls = 0;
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

impl<T> EwmMeanState<T>
where
    T: NativeType + num_traits::Float + std::ops::MulAssign + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    /// Turns `self` into the state after its rows and then `other`'s, up to rounding, where `other`
    /// was run from empty with the same options.
    pub fn combine(&mut self, other: &Self) {
        assert!(
            self.alpha == other.alpha
                && self.adjust == other.adjust
                && self.min_samples == other.min_samples
                && self.ignore_nulls == other.ignore_nulls,
            "ewm states with different options can't be combined"
        );
        let r = T::one() - self.alpha;
        if other.non_null_count == 0 {
            if self.non_null_count > 0 && other.null_rows > 0 {
                self.weight_at_last = self.weight_at_last();
                self.trailing_nulls += other.null_rows;
            }
            self.weight = decay(self.weight, r, other.null_rows);
            self.null_rows += other.null_rows;
            return;
        }
        if self.non_null_count == 0 {
            let null_rows = self.null_rows;
            *self = other.clone();
            self.null_rows += null_rows;
            self.rows_to_first += null_rows;
            return;
        }

        let m1: f64 = self.weighted_mean.as_();
        let m2: f64 = other.weighted_mean.as_();
        let finite = m1.is_finite() && m2.is_finite();
        let ln_r = ln_pos(r.as_());
        if self.adjust {
            let l1 = self.ln_weight_into(other.rows_at_last(), ln_r);
            let l2 = ln_pos(other.weight_at_last().as_());
            let mean = merge_mean(m1, l1, m2, l2);
            self.weighted_mean = if finite { round_mean(mean) } else { mean.as_() };
            let weight = decay(self.weight, r, other.rows_at_last()) + other.weight_at_last();
            self.weight_at_last = weight;
            self.weight = decay(weight, r, other.trailing_nulls);
        } else if self.alpha == T::zero() {
            // Every value after the first weighs nothing, but the row kernel's
            // `mean + (v - mean) * 0` is NaN when either side isn't finite.
            if !finite {
                self.weighted_mean = T::nan();
            }
        } else {
            // `other.first` stands in for `self`, which takes over its share of `other`'s mean.
            let ln_alpha = ln_pos(self.alpha.as_());
            let ln_lambda = ln_share(self.ln_weight_into(other.rows_to_first, ln_r) - ln_alpha);
            let ln_share_in = other.ln_retention(self.ln_kept()) + ln_lambda;
            let first: f64 = other.first.as_();
            self.weighted_mean = if finite && first.is_finite() {
                let (d, k) = half_diff(m1, first);
                round_mean((m2 / k + mul_exp(d, ln_share_in)) * k)
            } else {
                (m2 + ln_share_in.exp() * (m1 - first)).as_()
            };
            self.gap_values += other.gap_values + 1;
            self.gap_ln += other.gap_ln + ln_lambda;
            self.weight = other.weight;
            self.weight_at_last = other.weight_at_last;
        }
        self.non_null_count += other.non_null_count;
        self.null_rows += other.null_rows;
        self.trailing_nulls = other.trailing_nulls;
    }

    /// The rows that decayed the state up to and including its last non-null value.
    fn rows_at_last(&self) -> u64 {
        self.non_null_count as u64 + self.null_rows - self.trailing_nulls
    }

    fn weight_at_last(&self) -> T {
        if self.trailing_nulls == 0 {
            self.weight
        } else {
            self.weight_at_last
        }
    }

    /// `ln` of this state's weight `rows` rows into a later one, from its last non-null value on.
    fn ln_weight_into(&self, rows: u64, ln_r: f64) -> f64 {
        ln_pos(self.weight_at_last().as_()) + times(self.trailing_nulls + rows, ln_r)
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

    /// `ln` of the share of this state's mean that its first value holds, with `adjust=False`.
    fn ln_retention(&self, ln_kept: f64) -> f64 {
        let plain_values = self.non_null_count - 1 - self.gap_values;
        times(plain_values as u64, ln_kept) + self.gap_ln
    }
}

impl<T> EwmStateUpdate for EwmMeanState<T>
where
    T: NativeType + num_traits::Float + std::ops::MulAssign + AsPrimitive<f64>,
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

    impl<T: TestFloat> Kernel for EwmMeanState<T>
    where
        f64: AsPrimitive<T>,
    {
        type T = T;
        const STAT: Stat = Stat::Mean;

        fn new(options: &Options) -> Self {
            EwmMeanState::new(
                options.alpha.as_(),
                options.adjust,
                options.min_samples,
                options.ignore_nulls,
            )
        }

        fn run(&mut self, xs: &[Option<T>]) -> Vec<Option<T>> {
            self.update_iter(xs.iter().copied()).collect()
        }

        fn combine(&mut self, other: &Self) {
            EwmMeanState::combine(self, other)
        }
    }

    const BOTH: [bool; 2] = [false, true];

    #[test]
    fn test_ewm_mean_combine_splits() {
        split_test::<EwmMeanState<pf16>>(&BOTH, &[false]);
        split_test::<EwmMeanState<f32>>(&BOTH, &[false]);
        split_test::<EwmMeanState<f64>>(&BOTH, &[false]);
    }

    #[test]
    fn test_ewm_mean_combine_stress() {
        stress_test::<EwmMeanState<pf16>>(&BOTH, &[false]);
        stress_test::<EwmMeanState<f32>>(&BOTH, &[false]);
        stress_test::<EwmMeanState<f64>>(&BOTH, &[false]);
    }

    #[test]
    fn test_ewm_mean_combine_non_finite() {
        non_finite_test::<EwmMeanState<pf16>>(&BOTH, &[false]);
        non_finite_test::<EwmMeanState<f32>>(&BOTH, &[false]);
        non_finite_test::<EwmMeanState<f64>>(&BOTH, &[false]);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_ewm_mean_combine_serde() {
        serde_test::<EwmMeanState<pf16>>(&BOTH, &[false]);
        serde_test::<EwmMeanState<f32>>(&BOTH, &[false]);
        serde_test::<EwmMeanState<f64>>(&BOTH, &[false]);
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
        let (_, out) = run_parts::<EwmMeanState<f64>>(&options, &parts);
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
            let (seq, out) = run_parts::<EwmMeanState<f64>>(&options, &parts);
            assert_eq!(out, seq);
            assert_eq!(last(&out), want);
        }
    }

    #[test]
    fn test_ewm_mean_combine_overflowing_difference() {
        let options = Options::new(0.5, false, false, false);
        let parts = [vec![Some(40000.0)], vec![Some(-40000.0), Some(40000.0)]];
        let (seq, out) = run_parts::<EwmMeanState<pf16>>(&options, &parts);
        assert_eq!(out, seq);
        assert_eq!(out, [Some(40000.0), Some(0.0), Some(20000.0)]);

        let m = f64::MAX;
        let options = Options::new(0.25, false, false, false);
        let parts = [vec![Some(m)], vec![Some(-m)], vec![Some(0.0)]];
        let (seq, out) = run_parts::<EwmMeanState<f64>>(&options, &parts);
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
        let (_, out) = run_parts::<EwmMeanState<pf16>>(&options, &parts);
        assert_eq!(last(&out), 0.0);
    }

    #[test]
    fn test_ewm_mean_combine_contribution_survives() {
        // The incoming weight is `2^-24`, half a Float16 subnormal of the total weight 2.
        let options = Options::new(0.5, true, false, false);
        let parts = [vec![Some(16384.0)], repeat(Some(0.0), 24), vec![Some(0.0)]];
        let (_, out) = run_parts::<EwmMeanState<pf16>>(&options, &parts);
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
            let (seq, out) = run_parts::<EwmMeanState<pf16>>(&options, parts);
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
                let (seq, out) = run_parts::<EwmMeanState<pf16>>(&options, parts);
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
            for alpha in [0.5, 0.25, 0.125, 0.0625, 0.03] {
                let options = Options::new(alpha, adjust, false, false);
                for top in 0..4 {
                    for k in 0..13 {
                        for j in 0..3 {
                            for n in 1..9 {
                                let hi = max - top as f64 * ulp;
                                let middle = [
                                    vec![Some(hi - k as f64 * ulp)],
                                    repeat(Some(hi - j as f64 * ulp), n),
                                ]
                                .concat();
                                let parts = [vec![Some(hi)], middle, vec![Some(hi)]];
                                let (seq, out) = run_parts::<EwmMeanState<T>>(&options, &parts);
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
        let (seq, out) = run_parts::<EwmMeanState<pf16>>(&options, &parts);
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
                for n in 2..=4u32 {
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
                            let (seq, out) = run_parts::<EwmMeanState<T>>(&options, &parts);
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
        let (seq, out) = run_parts::<EwmMeanState<f32>>(&options, &parts);
        assert_eq!(seq, [Some(1.0); 3]);
        assert_eq!(out, seq);
        for x in [f64::NAN, f64::INFINITY] {
            let parts = [vec![Some(1.0)], vec![Some(x)], vec![Some(0.0)]];
            let (seq, out) = run_parts::<EwmMeanState<f32>>(&options, &parts);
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
                let mut state = EwmMeanState::<T>::new(alpha.as_(), adjust, 1, ignore_nulls);
                let mut end = 0;
                for part in split(&xs, &cuts) {
                    let mut summary = <EwmMeanState<T> as Kernel>::new(&options);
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
