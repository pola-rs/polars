use num_traits::{AsPrimitive, Float};
use polars_arrow::array::PrimitiveArray;
use polars_arrow::types::NativeType;

use super::partition::EwmPrefix;
use super::{EWMOptions, EwmKernel};

pub struct EwmCovState {
    weight: f64,
    mean_x: f64,
    mean_y: f64,
    cov: f64,
    /// Sum of `w_i * w_j` over all pairs `i < j` of observation weights.
    weight_pair_sum: f64,
    alpha: f64,
    non_null_count: usize,
    adjust: bool,
    bias: bool,
    min_samples: usize,
    ignore_nulls: bool,
}

impl EwmCovState {
    pub fn new(options: EWMOptions) -> Self {
        assert!((0.0..=1.0).contains(&options.alpha));
        Self {
            mean_x: 0.0,
            mean_y: 0.0,
            weight: 0.0,
            cov: 0.0,
            weight_pair_sum: 0.0,
            alpha: options.alpha,
            non_null_count: 0,
            adjust: options.adjust,
            bias: options.bias,
            min_samples: options.min_samples.max(1),
            ignore_nulls: options.ignore_nulls,
        }
    }

    pub fn update_iter(
        &mut self,
        values: impl Iterator<Item = Option<(f64, f64)>>,
    ) -> impl Iterator<Item = Option<f64>> {
        let other_weight = if self.adjust { 1.0 } else { self.alpha };
        let decay = 1.0 - self.alpha;

        values.map(move |opt_xy| {
            if let Some((x, y)) = opt_xy
                && (self.non_null_count == 0
                    || (self.alpha == 1.0
                        && self.mean_x.is_finite()
                        && self.mean_y.is_finite()
                        && x.is_finite()
                        && y.is_finite()))
            {
                // Only the current pair has weight, but min_samples counts all observations.
                self.non_null_count += 1;
                self.mean_x = x;
                self.mean_y = y;
                self.cov = 0.0;
                self.weight = 1.0;
                self.weight_pair_sum = 0.0;
            } else {
                if opt_xy.is_some() || !self.ignore_nulls {
                    self.weight_pair_sum *= decay * decay;
                    self.weight *= decay;
                }

                if let Some((other_x, other_y)) = opt_xy {
                    self.non_null_count += 1;

                    let new_weight = self.weight + other_weight;
                    let dx = other_x - self.mean_x;
                    let dy = other_y - self.mean_y;
                    // After a long gap, debiasing amplifies even a tiny rounding error
                    // in the distance from the new observation. Anchor at the heavier pair.
                    let (anchor_x, anchor_y, signed_weight) =
                        if self.weight < other_weight && dx.is_finite() && dy.is_finite() {
                            (other_x, other_y, -self.weight)
                        } else {
                            (self.mean_x, self.mean_y, other_weight)
                        };
                    let frac = signed_weight / new_weight;
                    let new_mean_x = anchor_x + dx * frac;
                    let new_mean_y = anchor_y + dy * frac;

                    let cov = ((self.weight
                        * (self.cov + (self.mean_x - new_mean_x) * (self.mean_y - new_mean_y)))
                        + other_weight * (other_x - new_mean_x) * (other_y - new_mean_y))
                        / new_weight;

                    self.cov = cov;
                    self.mean_x = new_mean_x;
                    self.mean_y = new_mean_y;

                    self.weight_pair_sum += self.weight * other_weight;
                    if self.adjust {
                        self.weight = new_weight;
                    } else {
                        self.weight_pair_sum /= new_weight * new_weight;
                        self.weight = 1.0;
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
                        if denominator > 0.0 {
                            Some((numerator / denominator) * cov)
                        } else {
                            None
                        }
                    }
                })
        })
    }
}

pub struct EwmVarState(EwmCovState);

impl EwmVarState {
    pub fn new(options: EWMOptions) -> Self {
        Self(EwmCovState::new(options))
    }
}

impl EwmKernel for EwmVarState {
    fn update_iter(
        &mut self,
        values: impl Iterator<Item = Option<f64>>,
    ) -> impl Iterator<Item = Option<f64>> {
        self.0.update_iter(values.map(|x| x.map(|x| (x, x))))
    }
}

pub struct EwmStdState(EwmVarState);

impl EwmStdState {
    pub fn new(options: EWMOptions) -> Self {
        Self(EwmVarState::new(options))
    }
}

impl EwmKernel for EwmStdState {
    fn update_iter(
        &mut self,
        values: impl Iterator<Item = Option<f64>>,
    ) -> impl Iterator<Item = Option<f64>> {
        self.0.update_iter(values).map(|x| x.map(f64::sqrt))
    }
}

pub fn ewm_var<I, T>(xs: I, options: EWMOptions) -> PrimitiveArray<T>
where
    I: IntoIterator<Item = Option<T>>,
    T: NativeType + Float + Into<f64>,
    f64: AsPrimitive<T>,
{
    EwmVarState::new(options).apply(xs)
}

pub fn ewm_std<I, T>(xs: I, options: EWMOptions) -> PrimitiveArray<T>
where
    I: IntoIterator<Item = Option<T>>,
    T: NativeType + Float + Into<f64>,
    f64: AsPrimitive<T>,
{
    EwmStdState::new(options).apply(xs)
}

impl EwmPrefix {
    pub fn var_state(&self) -> EwmVarState {
        let m = self.decayed_moments();
        EwmVarState(EwmCovState {
            mean_x: m.mean,
            mean_y: m.mean,
            cov: m.variance,
            weight: m.weight,
            weight_pair_sum: m.pairs,
            non_null_count: self.count,
            ..EwmCovState::new(self.options)
        })
    }

    pub fn std_state(&self) -> EwmStdState {
        EwmStdState(self.var_state())
    }
}

#[cfg(test)]
mod test {
    use super::super::assert_allclose;
    use super::*;
    const EPS: f64 = 1e-14;
    use std::f64::consts::SQRT_2;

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

    fn options(adjust: bool, bias: bool, ignore_nulls: bool) -> EWMOptions {
        EWMOptions {
            alpha: 0.5,
            adjust,
            bias,
            min_samples: 0,
            ignore_nulls,
        }
    }

    fn ewm_cov<I>(xs: I, ys: I, options: EWMOptions) -> PrimitiveArray<f64>
    where
        I: IntoIterator<Item = Option<f64>>,
    {
        let mut state = EwmCovState::new(options);
        let iter = state.update_iter(xs.into_iter().zip(ys).map(|(x, y)| x.zip(y)));

        iter.collect()
    }

    #[test]
    fn test_ewm_var() {
        assert_allclose!(
            ewm_var(XS, options(true, true, true)),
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
            ewm_var(XS, options(true, true, false)),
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
            ewm_var(XS, options(true, false, true)),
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
            ewm_var(XS, options(true, false, false)),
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
            ewm_var(XS, options(false, true, true)),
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
            ewm_var(XS, options(false, true, false)),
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
            ewm_var(XS, options(false, false, true)),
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
            ewm_var(XS, options(false, false, false)),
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
            ewm_var(YS, options(true, true, true)),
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
            ewm_var(YS, options(true, true, false)),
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
            ewm_var(YS, options(true, false, true)),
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
            ewm_var(YS, options(true, false, false)),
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
            ewm_var(YS, options(false, true, true)),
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
            ewm_var(YS, options(false, true, false)),
            PrimitiveArray::from([None, Some(0.0), Some(1.0), None, None, Some(4.2), Some(3.1)]),
            EPS
        );
        assert_allclose!(
            ewm_var(YS, options(false, false, true)),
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
            ewm_var(YS, options(false, false, false)),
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
            ewm_cov(XS, YS, options(true, true, true)),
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
            ewm_cov(XS, YS, options(true, true, false)),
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
            ewm_cov(XS, YS, options(true, false, true)),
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
            ewm_cov(XS, YS, options(true, false, false)),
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
            ewm_cov(XS, YS, options(false, true, true)),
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
            ewm_cov(XS, YS, options(false, true, false)),
            PrimitiveArray::from([None, Some(0.0), Some(1.0), None, None, Some(4.2), Some(3.1)]),
            EPS
        );
        assert_allclose!(
            ewm_cov(XS, YS, options(false, false, true)),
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
            ewm_cov(XS, YS, options(false, false, false)),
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
            ewm_std(XS, options(true, true, true)),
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
            ewm_std(XS, options(true, true, false)),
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
            ewm_std(XS, options(true, false, true)),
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
            ewm_std(XS, options(true, false, false)),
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
            ewm_std(XS, options(false, true, true)),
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
            ewm_std(XS, options(false, true, false)),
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
            ewm_std(XS, options(false, false, true)),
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
            ewm_std(XS, options(false, false, false)),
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
            ewm_std(YS, options(true, true, true)),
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
            ewm_std(YS, options(true, true, false)),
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
            ewm_std(YS, options(true, false, true)),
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
            ewm_std(YS, options(true, false, false)),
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
            ewm_std(YS, options(false, true, true)),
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
            ewm_std(YS, options(false, true, false)),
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
            ewm_std(YS, options(false, false, true)),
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
            ewm_std(YS, options(false, false, false)),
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
        let opts = options(true, true, false);
        assert_allclose!(
            ewm_var(YS, opts),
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
            ewm_var(YS, opts.and_min_samples(1)),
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
            ewm_var(YS, opts.and_min_samples(2)),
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
