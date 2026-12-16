use num_traits::{AsPrimitive, Float};
use polars_arrow::array::{Array, PrimitiveArray};
use polars_arrow::types::NativeType;

use super::{EWMOptions, EwmKernel};

pub fn ewm_sum<I, T>(xs: I, alpha: f64, min_samples: usize, ignore_nulls: bool) -> PrimitiveArray<T>
where
    I: IntoIterator<Item = Option<T>>,
    T: NativeType + Float + Into<f64>,
    f64: AsPrimitive<T>,
{
    EwmSumState::new(alpha, min_samples, ignore_nulls).apply(xs)
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EwmSumState {
    sum: f64,
    alpha: f64,
    non_null_count: usize,
    min_samples: usize,
    ignore_nulls: bool,
}

impl EwmSumState {
    pub fn new(alpha: f64, min_samples: usize, ignore_nulls: bool) -> Self {
        Self {
            sum: 0.0,
            alpha,
            non_null_count: 0,
            min_samples: min_samples.max(1),
            ignore_nulls,
        }
    }
}

impl EwmKernel for EwmSumState {
    fn update_iter(
        &mut self,
        values: impl Iterator<Item = Option<f64>>,
    ) -> impl Iterator<Item = Option<f64>> {
        values.map(move |opt_v| {
            if let Some(v) = opt_v {
                if self.non_null_count == 0 {
                    self.sum = v;
                } else {
                    self.sum *= 1.0 - self.alpha;
                    self.sum += v;
                }
                self.non_null_count += 1;
            } else if self.non_null_count > 0 && !self.ignore_nulls {
                self.sum *= 1.0 - self.alpha;
            }

            (opt_v.is_some() && self.non_null_count >= self.min_samples).then_some(self.sum)
        })
    }
}

/// A sum partition maps an incoming sum `S` to `(1 - alpha)^ticks * S + local_sum`.
#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EwmSumSummary {
    ticks: usize,
    state: EwmSumState,
}

impl EwmSumSummary {
    pub fn new(options: EWMOptions) -> Self {
        assert!((0.0..=1.0).contains(&options.alpha));
        Self {
            ticks: 0,
            state: EwmSumState::new(options.alpha, options.min_samples, options.ignore_nulls),
        }
    }

    /// Append a chunk of this partition without materializing its outputs.
    pub fn extend<T: NativeType + Float + Into<f64>>(&mut self, values: &PrimitiveArray<T>) {
        self.ticks += if self.state.ignore_nulls {
            values.len() - values.null_count()
        } else {
            values.len()
        };
        self.state
            .update_iter(values.iter().map(|v| v.copied().map(Into::into)))
            .for_each(drop);
    }

    /// Advance the prefix past the next partition with the same decay rules.
    pub fn apply(&mut self, part: &Self) {
        let (left, right) = (&mut self.state, &part.state);
        assert_eq!(left.alpha, right.alpha);
        assert_eq!(left.ignore_nulls, right.ignore_nulls);
        left.sum = (1.0 - left.alpha).powf(part.ticks as f64) * left.sum + right.sum;
        left.non_null_count += right.non_null_count;
        self.ticks += part.ticks;
    }

    pub fn sum_state(&self) -> EwmSumState {
        self.state.clone()
    }
}

#[cfg(test)]
mod test {
    use super::super::assert_allclose;
    use super::*;

    const ALPHA: f64 = 0.5;
    const EPS: f64 = 1e-15;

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
