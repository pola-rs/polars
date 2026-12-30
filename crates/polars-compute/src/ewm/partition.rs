//! Ordered partition scan for EWM sum, mean, variance and standard deviation.
//!
//! Build a summary per partition, scan the summaries in input order, then
//! replay each partition from its incoming state. Sum needs only a local sum
//! and a decay count. For the other statistics only the first observation
//! depends on the gap across the boundary. After it, each observation maps
//! the weighted history `H` to `aH + b{x}`, so the whole tail maps it to
//! `retention * H + tail`.
//!
//! The scan regroups floating-point operations. In particular a partition's
//! decay factor can underflow before it is applied to the incoming state.

use num_traits::Float;
use polars_arrow::array::PrimitiveArray;
use polars_arrow::types::NativeType;

use super::EWMOptions;
pub use super::sum::EwmSumSummary;

#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct Moments {
    pub weight: f64,
    pub mean: f64,
    pub variance: f64,
    /// Sum of w_i * w_j for i < j, so debiasing never subtracts similar weights.
    pub pairs: f64,
}

impl Moments {
    fn scale(&mut self, factor: f64) {
        self.weight *= factor;
        self.pairs *= factor * factor;
    }

    fn merge(&mut self, other: Self) {
        // The row kernels propagate non-finite observations even at zero weight.
        if other.weight == 0.0 && other.mean.is_finite() {
            return;
        }
        if self.weight == 0.0 && self.mean.is_finite() {
            *self = other;
            return;
        }

        let weight = self.weight + other.weight;
        let p = self.weight / weight;
        let q = other.weight / weight;
        let delta = other.mean - self.mean;
        self.variance = p * self.variance + q * other.variance + (p * delta) * (q * delta);
        self.mean = if !delta.is_finite() {
            p * self.mean + q * other.mean
        } else if p >= q {
            self.mean + q * delta
        } else {
            other.mean - p * delta
        };
        self.pairs += other.pairs + self.weight * other.weight;
        self.weight = weight;
    }

    /// Returns the fraction of the incoming history retained by this step.
    #[inline]
    fn observe(&mut self, x: f64, nulls: usize, options: EWMOptions) -> f64 {
        let r = 1.0 - options.alpha;
        let decay = if nulls == 0 {
            r
        } else {
            r.powf((nulls + 1) as f64)
        };
        let (keep, add) = if options.adjust {
            (decay, 1.0)
        } else {
            // Normalize the *whole* history, not just the portion stored in the tail.
            let total = decay + options.alpha;
            (decay / total, options.alpha / total)
        };
        self.scale(keep);
        self.merge(Self {
            weight: add,
            mean: x,
            ..Self::default()
        });
        keep
    }
}

/// A partition built independently of the observations preceding it.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EwmSummary {
    options: EWMOptions,
    count: usize,
    leading: usize,
    trailing: usize,
    first: Option<f64>,
    retention: f64,
    tail: Moments,
}

impl EwmSummary {
    pub fn new(options: EWMOptions) -> Self {
        assert!((0.0..=1.0).contains(&options.alpha));
        Self {
            options,
            count: 0,
            leading: 0,
            trailing: 0,
            first: None,
            retention: 1.0,
            tail: Moments::default(),
        }
    }

    /// Append a chunk of this partition without materializing its outputs.
    pub fn extend<T: NativeType + Float + Into<f64>>(&mut self, values: &PrimitiveArray<T>) {
        for value in values {
            let Some(&x) = value else {
                self.trailing += usize::from(!self.options.ignore_nulls);
                continue;
            };
            let x = x.into();
            let nulls = std::mem::take(&mut self.trailing);
            if self.first.is_none() {
                self.leading = nulls;
                self.first = Some(x);
            } else {
                self.retention *= self.tail.observe(x, nulls, self.options);
            }
            self.count += 1;
        }
    }
}

/// An exclusive prefix from which the ordinary row kernels can resume.
#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EwmPrefix {
    pub(super) options: EWMOptions,
    pub(super) count: usize,
    trailing: usize,
    moments: Moments,
}

impl EwmPrefix {
    pub fn new(options: EWMOptions) -> Self {
        assert!((0.0..=1.0).contains(&options.alpha));
        Self {
            options,
            count: 0,
            trailing: 0,
            moments: Moments::default(),
        }
    }

    /// Advance the prefix past the next partition with the same options.
    pub fn apply(&mut self, part: &EwmSummary) {
        assert_eq!(self.options, part.options);
        let Some(first) = part.first else {
            self.trailing += part.trailing;
            return;
        };

        if self.count == 0 {
            self.moments = Moments {
                weight: 1.0,
                mean: first,
                ..Moments::default()
            };
        } else {
            self.moments
                .observe(first, self.trailing + part.leading, self.options);
        }
        self.moments.scale(part.retention);
        self.moments.merge(part.tail);
        self.count += part.count;
        self.trailing = part.trailing;
    }

    pub(super) fn decayed_moments(&self) -> Moments {
        let mut moments = self.moments;
        moments.scale((1.0 - self.options.alpha).powf(self.trailing as f64));
        moments
    }
}
