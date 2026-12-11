use num_traits::AsPrimitive;
use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::types::NativeType;

use super::merge::decay;
use crate::ewm::{EWMOptions, EwmMergeable, EwmStateUpdate};

pub fn ewm_sum<I, T>(xs: I, alpha: T, min_samples: usize, ignore_nulls: bool) -> PrimitiveArray<T>
where
    I: IntoIterator<Item = Option<T>>,
    T: num_traits::Float + NativeType + std::ops::MulAssign,
{
    let mut state: EwmSumState<T> = EwmSumState::new(alpha, min_samples, ignore_nulls);
    state.update_iter(xs).collect()
}

/// With `MERGEABLE`, the state also tracks what [`EwmMergeable::combine`] needs, at a cost per row.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EwmSumState<T, const MERGEABLE: bool = false> {
    sum: T,
    alpha: T,
    non_null_count: usize,
    min_samples: usize,
    ignore_nulls: bool,
    /// The nulls that decay the state: all of them, or none with `ignore_nulls`.
    null_rows: u64,
}

impl<T, const MERGEABLE: bool> EwmSumState<T, MERGEABLE>
where
    T: NativeType + num_traits::Float + std::ops::MulAssign,
{
    pub fn from_options(options: &EWMOptions) -> Self
    where
        f64: AsPrimitive<T>,
    {
        Self::new(
            options.alpha.as_(),
            options.min_samples,
            options.ignore_nulls,
        )
    }

    pub fn new(alpha: T, min_samples: usize, ignore_nulls: bool) -> Self {
        Self {
            sum: T::zero(),
            alpha,
            non_null_count: 0,
            min_samples: min_samples.max(1),
            ignore_nulls,
            null_rows: 0,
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
        values.into_iter().map(move |opt_v| {
            if MERGEABLE && opt_v.is_none() && !self.ignore_nulls {
                self.null_rows += 1;
            }
            if let Some(v) = opt_v {
                if self.non_null_count == 0 {
                    self.sum = v;
                } else {
                    self.sum *= T::one() - self.alpha;
                    self.sum = self.sum + v;
                }
                self.non_null_count += 1;
            } else if self.non_null_count > 0 && !self.ignore_nulls {
                self.sum *= T::one() - self.alpha;
            }

            (opt_v.is_some() && self.non_null_count >= self.min_samples).then_some(self.sum)
        })
    }
}

impl<T> EwmMergeable for EwmSumState<T, true>
where
    T: NativeType + num_traits::Float + std::ops::MulAssign + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    type Plain = EwmSumState<T>;

    fn from_options(options: &EWMOptions) -> Self {
        Self::from_options(options)
    }

    fn combine(&mut self, other: &Self) {
        assert!(
            self.alpha == other.alpha
                && self.min_samples == other.min_samples
                && self.ignore_nulls == other.ignore_nulls,
            "ewm states with different options can't be combined"
        );
        let rows = other.non_null_count as u64 + other.null_rows;
        self.sum = decay(self.sum, T::one() - self.alpha, rows) + other.sum;
        self.non_null_count += other.non_null_count;
        self.null_rows += other.null_rows;
    }

    fn advance(&mut self, values: &dyn Array) {
        let values: &PrimitiveArray<T> = values.as_any().downcast_ref().unwrap();
        self.update_iter(values.iter().map(|x| x.copied()))
            .for_each(drop);
    }

    fn into_plain(self) -> EwmSumState<T> {
        EwmSumState {
            sum: self.sum,
            alpha: self.alpha,
            non_null_count: self.non_null_count,
            min_samples: self.min_samples,
            ignore_nulls: self.ignore_nulls,
            null_rows: self.null_rows,
        }
    }
}

impl<T, const MERGEABLE: bool> EwmStateUpdate for EwmSumState<T, MERGEABLE>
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

    use super::super::assert_allclose;
    use super::super::test_util::*;
    use super::*;

    const ALPHA: f64 = 0.5;
    const EPS: f64 = 1e-15;
    type Sum<T> = EwmSumState<T, true>;

    impl<T: TestFloat> Kernel for Sum<T>
    where
        f64: AsPrimitive<T>,
    {
        type T = T;
        const STAT: Stat = Stat::Sum;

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

    #[test]
    fn test_ewm_sum_combine_splits() {
        split_test::<Sum<pf16>>(&[false], &[false]);
        split_test::<Sum<f32>>(&[false], &[false]);
        split_test::<Sum<f64>>(&[false], &[false]);
    }

    #[test]
    fn test_ewm_sum_mergeable_api() {
        mergeable_api_test::<Sum<pf16>>(&[false], &[false]);
        mergeable_api_test::<Sum<f32>>(&[false], &[false]);
        mergeable_api_test::<Sum<f64>>(&[false], &[false]);
    }

    #[test]
    fn test_ewm_sum_combine_stress() {
        stress_test::<Sum<pf16>>(&[false], &[false]);
        stress_test::<Sum<f32>>(&[false], &[false]);
        stress_test::<Sum<f64>>(&[false], &[false]);
    }

    #[test]
    fn test_ewm_sum_combine_non_finite() {
        non_finite_test::<Sum<pf16>>(&[false], &[false]);
        non_finite_test::<Sum<f32>>(&[false], &[false]);
        non_finite_test::<Sum<f64>>(&[false], &[false]);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_ewm_sum_combine_serde() {
        serde_test::<Sum<pf16>>(&[false], &[false]);
        serde_test::<Sum<f32>>(&[false], &[false]);
        serde_test::<Sum<f64>>(&[false], &[false]);
    }

    #[test]
    fn test_ewm_sum_combine_decays_below_the_factor() {
        // `(1 - alpha)^rows` underflows before the sum does; the last part reads the merged sum.
        let options = Options::new(0.5, false, false, false);
        let parts = [vec![Some(32768.0)], repeat(Some(0.0), 26), vec![Some(0.0)]];
        let (seq, out) = run_parts::<Sum<pf16>>(&options, &parts);
        assert_eq!(out, seq);
        assert_eq!(out.last(), Some(&Some(2f64.powi(-12))));

        let parts = [
            vec![Some(2f64.powi(100))],
            repeat(Some(0.0), 160),
            vec![Some(0.0)],
        ];
        let (seq, out) = run_parts::<Sum<f32>>(&options, &parts);
        assert_eq!(out, seq);
        assert_eq!(out.last(), Some(&Some(2f64.powi(-61))));
    }

    #[test]
    fn test_ewm_sum_tracks_only_when_mergeable() {
        let xs = [Some(1.0), None, None, Some(2.0)];
        let mut plain: EwmSumState<f64> = EwmSumState::new(0.5, 1, false);
        plain.update_iter(xs).for_each(drop);
        assert_eq!(plain.null_rows, 0);
        let mut mergeable: Sum<f64> = EwmSumState::new(0.5, 1, false);
        mergeable.update_iter(xs).for_each(drop);
        assert_eq!(mergeable.null_rows, 2);
    }

    #[test]
    fn test_ewm_sum_without_null() {
        let xs: Vec<Option<f64>> = vec![Some(1.0), Some(2.0), Some(3.0)];

        for ignore_nulls in [false, true] {
            for min_samples in [0, 1] {
                let result = ewm_sum(xs.clone(), ALPHA, min_samples, ignore_nulls);
                let expected =
                    PrimitiveArray::from(vec![Some(1.0f64), Some(2.5f64), Some(4.25f64)]);
                assert_allclose!(result, expected, EPS);
            }

            let result = ewm_sum(xs.clone(), ALPHA, 2, ignore_nulls);
            let expected = PrimitiveArray::from(vec![None, Some(2.5f64), Some(4.25f64)]);
            assert_allclose!(result, expected, EPS);
        }
    }

    #[test]
    fn test_ewm_sum_with_null() {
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
            ewm_sum(xs1.clone(), ALPHA, 0, true),
            PrimitiveArray::from(vec![
                None,
                None,
                Some(5.0),
                Some(9.5),
                None,
                Some(6.75),
                Some(4.375),
                Some(6.1875),
            ]),
            EPS
        );

        assert_allclose!(
            ewm_sum(xs1.clone(), ALPHA, 0, false),
            PrimitiveArray::from(vec![
                None,
                None,
                Some(5.0),
                Some(9.5),
                None,
                Some(4.375),
                Some(3.1875),
                Some(5.59375),
            ]),
            EPS
        );
    }
}
