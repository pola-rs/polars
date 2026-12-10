use num_traits::AsPrimitive;
use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::types::NativeType;

use super::merge::decay;
use crate::ewm::EwmStateUpdate;

pub fn ewm_sum<I, T>(xs: I, alpha: T, min_samples: usize, ignore_nulls: bool) -> PrimitiveArray<T>
where
    I: IntoIterator<Item = Option<T>>,
    T: num_traits::Float + NativeType + std::ops::MulAssign,
{
    let mut state: EwmSumState<T> = EwmSumState::new(alpha, min_samples, ignore_nulls);
    state.update_iter(xs).collect()
}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EwmSumState<T> {
    sum: T,
    alpha: T,
    non_null_count: usize,
    min_samples: usize,
    ignore_nulls: bool,
    /// The nulls that decay the state: all of them, or none with `ignore_nulls`.
    null_rows: u64,
}

impl<T> EwmSumState<T>
where
    T: NativeType + num_traits::Float + std::ops::MulAssign,
{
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
            if let Some(v) = opt_v {
                if self.non_null_count == 0 {
                    self.sum = v;
                } else {
                    self.sum *= T::one() - self.alpha;
                    self.sum = self.sum + v;
                }
                self.non_null_count += 1;
            } else if !self.ignore_nulls {
                self.null_rows += 1;
                if self.non_null_count > 0 {
                    self.sum *= T::one() - self.alpha;
                }
            }

            (opt_v.is_some() && self.non_null_count >= self.min_samples).then_some(self.sum)
        })
    }
}

impl<T> EwmSumState<T>
where
    T: NativeType + num_traits::Float + std::ops::MulAssign + AsPrimitive<f64>,
    f64: AsPrimitive<T>,
{
    /// Turns `self` into the state after its rows and then `other`'s, up to rounding, where `other`
    /// was run from empty with the same options.
    pub fn combine(&mut self, other: &Self) {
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
}

impl<T> EwmStateUpdate for EwmSumState<T>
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

    impl<T: TestFloat> Kernel for EwmSumState<T>
    where
        f64: AsPrimitive<T>,
    {
        type T = T;
        const STAT: Stat = Stat::Sum;

        fn new(options: &Options) -> Self {
            EwmSumState::new(
                options.alpha.as_(),
                options.min_samples,
                options.ignore_nulls,
            )
        }

        fn run(&mut self, xs: &[Option<T>]) -> Vec<Option<T>> {
            self.update_iter(xs.iter().copied()).collect()
        }

        fn combine(&mut self, other: &Self) {
            EwmSumState::combine(self, other)
        }
    }

    #[test]
    fn test_ewm_sum_combine_splits() {
        split_test::<EwmSumState<pf16>>(&[false], &[false]);
        split_test::<EwmSumState<f32>>(&[false], &[false]);
        split_test::<EwmSumState<f64>>(&[false], &[false]);
    }

    #[test]
    fn test_ewm_sum_combine_stress() {
        stress_test::<EwmSumState<pf16>>(&[false], &[false]);
        stress_test::<EwmSumState<f32>>(&[false], &[false]);
        stress_test::<EwmSumState<f64>>(&[false], &[false]);
    }

    #[test]
    fn test_ewm_sum_combine_non_finite() {
        non_finite_test::<EwmSumState<pf16>>(&[false], &[false]);
        non_finite_test::<EwmSumState<f32>>(&[false], &[false]);
        non_finite_test::<EwmSumState<f64>>(&[false], &[false]);
    }

    #[cfg(feature = "serde")]
    #[test]
    fn test_ewm_sum_combine_serde() {
        serde_test::<EwmSumState<pf16>>(&[false], &[false]);
        serde_test::<EwmSumState<f32>>(&[false], &[false]);
        serde_test::<EwmSumState<f64>>(&[false], &[false]);
    }

    #[test]
    fn test_ewm_sum_combine_decays_below_the_factor() {
        // `(1 - alpha)^rows` underflows before the sum does.
        let options = Options::new(0.5, false, false, false);
        let parts = [vec![Some(32768.0)], repeat(Some(0.0), 26)];
        let (seq, out) = run_parts::<EwmSumState<pf16>>(&options, &parts);
        assert_eq!(out, seq);
        assert_eq!(out.last(), Some(&Some(2f64.powi(-11))));

        let parts = [vec![Some(2f64.powi(100))], repeat(Some(0.0), 160)];
        let (seq, out) = run_parts::<EwmSumState<f32>>(&options, &parts);
        assert_eq!(out, seq);
        assert_eq!(out.last(), Some(&Some(2f64.powi(-60))));
    }

    #[test]
    fn test_ewm_sum_combine_overflowing_partition() {
        // The middle partition overflows when run from empty, but not when resumed.
        let options = Options::new(0.5, false, false, false);
        let parts = [
            vec![Some(-40000.0)],
            vec![Some(60000.0), Some(40000.0)],
            vec![Some(0.0)],
        ];
        let (seq, out) = run_parts::<EwmSumState<pf16>>(&options, &parts);
        assert_eq!(out[..3], seq[..3]);
        assert_eq!(seq[..3], [Some(-40000.0), Some(40000.0), Some(60000.0)]);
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
