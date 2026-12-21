use num_traits::{AsPrimitive, Float};
use polars_arrow::array::PrimitiveArray;
use polars_arrow::types::NativeType;

use super::partition::EwmPrefix;
use super::{EWMOptions, EwmKernel};

pub fn ewm_mean<I, T>(xs: I, options: EWMOptions) -> PrimitiveArray<T>
where
    I: IntoIterator<Item = Option<T>>,
    T: NativeType + Float + Into<f64>,
    f64: AsPrimitive<T>,
{
    EwmMeanState::new(options).apply(xs)
}

pub struct EwmMeanState {
    weighted_mean: f64,
    weight: f64,
    alpha: f64,
    non_null_count: usize,
    adjust: bool,
    min_samples: usize,
    ignore_nulls: bool,
}

impl EwmMeanState {
    pub fn new(options: EWMOptions) -> Self {
        assert!((0.0..=1.0).contains(&options.alpha));
        Self {
            weighted_mean: 0.0,
            weight: 0.0,
            alpha: options.alpha,
            non_null_count: 0,
            adjust: options.adjust,
            min_samples: options.min_samples.max(1),
            ignore_nulls: options.ignore_nulls,
        }
    }
}

impl EwmKernel for EwmMeanState {
    fn update_iter(
        &mut self,
        values: impl Iterator<Item = Option<f64>>,
    ) -> impl Iterator<Item = Option<f64>> {
        let new_value_weight = if self.adjust { 1.0 } else { self.alpha };

        values.map(move |opt_v| {
            if let Some(v) = opt_v
                && (self.non_null_count == 0
                    || (self.alpha == 1.0 && self.weighted_mean.is_finite() && v.is_finite()))
            {
                // With zero decay, `mean + (v - mean)` can lose v to cancellation.
                self.non_null_count += 1;
                self.weighted_mean = v;
                self.weight = 1.0;
            } else {
                if opt_v.is_some() || !self.ignore_nulls {
                    self.weight *= 1.0 - self.alpha;
                }

                if let Some(new_v) = opt_v {
                    let new_weight = self.weight + new_value_weight;
                    let delta = new_v - self.weighted_mean;
                    self.weighted_mean = if self.weight < new_value_weight && delta.is_finite() {
                        new_v - delta * (self.weight / new_weight)
                    } else {
                        let frac = new_value_weight / new_weight;
                        let mean = self.weighted_mean + delta * frac;
                        if !mean.is_finite() && new_v.is_finite() && self.weighted_mean.is_finite()
                        {
                            // The difference overflowed, but the weighted mean is in range.
                            self.weighted_mean * (self.weight / new_weight) + new_v * frac
                        } else {
                            mean
                        }
                    };

                    self.weight = if self.adjust { new_weight } else { 1.0 };

                    self.non_null_count += 1;
                }
            }

            (opt_v.is_some() && self.non_null_count >= self.min_samples)
                .then_some(self.weighted_mean)
        })
    }
}

impl EwmPrefix {
    pub fn mean_state(&self) -> EwmMeanState {
        let m = self.decayed_moments();
        EwmMeanState {
            weighted_mean: m.mean,
            weight: m.weight,
            non_null_count: self.count,
            ..EwmMeanState::new(self.options)
        }
    }
}

#[cfg(test)]
mod test {
    use super::super::assert_allclose;
    use super::*;
    const ALPHA: f64 = 0.5;
    const EPS: f64 = 1e-15;

    #[test]
    fn test_ewm_mean_without_null() {
        let xs: Vec<Option<f64>> = vec![Some(1.0), Some(2.0), Some(3.0)];
        for adjust in [false, true] {
            for ignore_nulls in [false, true] {
                let options = EWMOptions {
                    alpha: ALPHA,
                    adjust,
                    ignore_nulls,
                    ..Default::default()
                };
                for min_samples in [0, 1] {
                    let result = ewm_mean(xs.clone(), options.and_min_samples(min_samples));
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
                let result = ewm_mean(xs.clone(), options.and_min_samples(2));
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
        let options = EWMOptions {
            alpha: ALPHA,
            min_samples: 0,
            ..Default::default()
        };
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
            ewm_mean(xs1.clone(), options),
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
            ewm_mean(xs1.clone(), options.and_ignore_nulls(false)),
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
            ewm_mean(xs1.clone(), options.and_adjust(false)),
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
            ewm_mean(xs1, options.and_adjust(false).and_ignore_nulls(false)),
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
