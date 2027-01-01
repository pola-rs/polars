use std::borrow::Borrow;
use std::ops::RangeInclusive;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::{fmt, mem, slice};

pub use kll::KLLSketch;
use polars_error::{PolarsError, PolarsResult, polars_bail, polars_ensure};
use polars_utils::itertools::Itertools;
use polars_utils::total_ord::TotalOrd;
use rand::RngExt;
use rand::rngs::SmallRng;
pub use req::{DoubleReqSketch, ReqSketch};

/// Compute these quantile values using KLL, if the method is Auto.
const KLL_RANGE: RangeInclusive<f64> = 0.05..=0.95;

/// The probability that a query exceeds `error`. KLL calls this `δ`.
///
/// Taken from the 3-sigma rule.
pub const DEFAULT_FAILURE_PROBABILITY: f64 = 1.0 - 0.9973;

/// Smallest error a sketch can be parameterised for.
pub const MIN_ERROR: f64 = 1.0 / (1u64 << 32) as f64;

/// Looseness of the formal KLL error bound (estimated by measuring).
const KLL_BOUND_LOOSENESS: f64 = 3.1;
/// Looseness of the formal REQ error bound (estimated by measuring).
const REQ_BOUND_LOOSENESS: f64 = 34.0;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum ApproxQuantileMethod {
    Auto,
    KLL,
    ReqSketch { hra: bool },
    DoubleReqSketch,
}

impl FromStr for ApproxQuantileMethod {
    type Err = PolarsError;

    fn from_str(s: &str) -> PolarsResult<Self> {
        Ok(match s {
            "auto" => Self::Auto,
            "kll" => Self::KLL,
            "req_lo" => Self::ReqSketch { hra: false },
            "req_hi" => Self::ReqSketch { hra: true },
            "req_both" => Self::DoubleReqSketch,
            v => {
                polars_bail!(
                    InvalidOperation:
                    "`method` must be one of {{'auto', 'kll', 'req_lo', 'req_hi', 'req_both'}}, got {v}"
                )
            },
        })
    }
}

impl ApproxQuantileMethod {
    /// Replace `Auto` by a concrete method.
    pub fn resolve(&self, quantiles: Option<&[f64]>) -> Self {
        use ApproxQuantileMethod as M;
        let M::Auto = self else {
            return self.clone();
        };
        let Some(quantiles) = quantiles else {
            return M::DoubleReqSketch;
        };
        let lo = quantiles.iter().any(|q| *q < *KLL_RANGE.start());
        let hi = quantiles.iter().any(|q| *q > *KLL_RANGE.end());
        match (lo, hi) {
            (false, false) => M::KLL,
            (true, false) => M::ReqSketch { hra: false },
            (false, true) => M::ReqSketch { hra: true },
            (true, true) => M::DoubleReqSketch,
        }
    }

    /// Translate an empirically calibrated error into the formal bound of this method.
    pub fn empirical_error_to_formal(&self, empirical_error: f64) -> f64 {
        // The maths get weird at errors close to 1 (especially for REQ), so cap it below that.
        const MAX_ERROR: f64 = 0.90;
        match self {
            Self::Auto => panic!("method not resolved"),
            Self::KLL => f64::min(MAX_ERROR, KLL_BOUND_LOOSENESS * empirical_error),
            Self::ReqSketch { .. } | Self::DoubleReqSketch => {
                f64::min(MAX_ERROR, REQ_BOUND_LOOSENESS * empirical_error)
            },
        }
    }
}

/// How the values that sketch items are the bits of are ordered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItemOrder {
    /// The items order like the values.
    Natural,
    /// The items are the bits of signed integers.
    Signed,
    /// The items are the bits of floats.
    Float,
}

/// An item that is encoded to a key before a sketch retains it, such that keys order like values.
pub trait SketchItem: Copy {
    fn to_key(self, order: ItemOrder) -> Self;
    /// The inverse of [`to_key`](Self::to_key), up to the sign and payload of NaNs.
    fn into_item(self, order: ItemOrder) -> Self;
}

macro_rules! impl_bits_sketch_item {
    ($($T:ty => $F:ty),*) => {$(
        impl SketchItem for $T {
            #[inline(always)]
            fn to_key(self, order: ItemOrder) -> Self {
                const SIGN: $T = 1 << (<$T>::BITS - 1);
                match order {
                    ItemOrder::Natural => self,
                    ItemOrder::Signed => self ^ SIGN,
                    ItemOrder::Float => {
                        // A NaN without its sign bit orders above infinity.
                        let is_nan = self & !SIGN > <$F>::INFINITY.to_bits() as $T;
                        let bits = if is_nan { self & !SIGN } else { self };
                        if bits & SIGN != 0 { !bits } else { bits | SIGN }
                    },
                }
            }

            #[inline(always)]
            fn into_item(self, order: ItemOrder) -> Self {
                const SIGN: $T = 1 << (<$T>::BITS - 1);
                match order {
                    ItemOrder::Natural => self,
                    ItemOrder::Signed => self ^ SIGN,
                    ItemOrder::Float => {
                        if self & SIGN != 0 { self ^ SIGN } else { !self }
                    },
                }
            }
        }
    )*};
}

// There is no 128-bit float, so `ItemOrder::Float` is not used for `u128`.
impl_bits_sketch_item!(u32 => f32, u64 => f64, u128 => f64);

macro_rules! impl_natural_sketch_item {
    ($($T:ty),*) => {$(
        impl SketchItem for $T {
            #[inline(always)]
            fn to_key(self, order: ItemOrder) -> Self {
                debug_assert_eq!(order, ItemOrder::Natural);
                self
            }

            #[inline(always)]
            fn into_item(self, order: ItemOrder) -> Self {
                debug_assert_eq!(order, ItemOrder::Natural);
                self
            }
        }
    )*};
}

impl_natural_sketch_item!(&str, &[u8]);

/// The keys of `items`. Skipped items are not encoded.
#[derive(Clone)]
pub struct Keys<I> {
    items: I,
    order: ItemOrder,
}

impl<I> Keys<I> {
    pub fn new(items: I, order: ItemOrder) -> Self {
        Self { items, order }
    }
}

impl<I: Iterator<Item: SketchItem>> Iterator for Keys<I> {
    type Item = I::Item;

    #[inline]
    fn next(&mut self) -> Option<I::Item> {
        Some(self.items.next()?.to_key(self.order))
    }

    #[inline]
    fn nth(&mut self, n: usize) -> Option<I::Item> {
        Some(self.items.nth(n)?.to_key(self.order))
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.items.size_hint()
    }
}

impl<I: ExactSizeIterator<Item: SketchItem>> ExactSizeIterator for Keys<I> {}

#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FinalizedSketch<T: fmt::Debug + Clone + TotalOrd> {
    /// All retained items, sorted.
    items: Box<[T]>,
    /// Inclusive cumulative weight, i.e. `cum_weight[i]` is the 1-based rank of
    /// `items[i]`. `None` when every item has weight 1.
    cum_weight: Option<Box<[u64]>>,
    /// Number of times the weights count every ingested item.
    weight_factor: u64,
}

impl<T: fmt::Debug + Clone + TotalOrd> FinalizedSketch<T> {
    fn new(items: Box<[T]>, cum_weight: Option<Box<[u64]>>) -> Self {
        Self {
            items,
            cum_weight,
            weight_factor: 1,
        }
    }

    /// The number of items this sketch ingested.
    pub fn num_items(&self) -> u64 {
        debug_assert!(self.total_weight().is_multiple_of(self.weight_factor));
        self.total_weight() / self.weight_factor
    }

    /// The summed weight of all retained items.
    fn total_weight(&self) -> u64 {
        match &self.cum_weight {
            Some(cum_weight) => cum_weight.last().copied().unwrap_or(0),
            None => self.items.len() as u64,
        }
    }

    pub fn estimate_quantile(&self, quantile: f64) -> PolarsResult<Option<&T>> {
        polars_ensure!(
            (0.0..=1.0).contains(&quantile),
            ComputeError: "`quantile` should be between 0.0 and 1.0, got {}", quantile,
        );
        // We round with ties toward ∞ for consistency with the regular quantile.
        let rank = (quantile * self.num_items().saturating_sub(1) as f64).round();
        Ok(self.estimate_at_rank(rank as u64))
    }

    /// Estimates the item at 0-based `rank` among the ingested items, `None` if out of range.
    pub fn estimate_at_rank(&self, rank: u64) -> Option<&T> {
        let num_items = self.num_items();
        if rank >= num_items {
            return None;
        }
        let weighted_rank = match num_items {
            1 => 1,
            _ => {
                1 + (rank as f64 * (self.total_weight() - 1) as f64 / (num_items - 1) as f64)
                    .round() as u64
            },
        };
        let idx = estimate_quantile_index(self.cum_weight.as_deref(), weighted_rank);
        Some(&self.items[idx])
    }

    /// Estimates how many ingested items are below `item`, or at or below it if `inclusive`.
    ///
    /// The estimate is within `error * n` of the true count w.p. >= 1 - `failure_probability`
    /// for a *single* query value. It lies in `0..=num_items()`.
    pub fn estimate_rank(&self, item: &T, inclusive: bool) -> u64 {
        let idx = match inclusive {
            false => self.items.partition_point(|x| x.tot_lt(item)),
            true => self.items.partition_point(|x| x.tot_le(item)),
        };
        let weight_below = match (&self.cum_weight, idx) {
            (_, 0) => 0,
            (Some(cum_weight), _) => cum_weight[idx - 1],
            (None, _) => idx as u64,
        };
        (weight_below + self.weight_factor / 2) / self.weight_factor
    }

    /// Split into the retained items and each item's individual weight.
    fn into_items_and_weights(self) -> (Vec<T>, Vec<u64>) {
        let items = self.items.into_vec();
        let weights = match self.cum_weight {
            Some(cum_weight) => {
                let mut weights = cum_weight.into_vec();
                let mut last = 0;
                for w in weights.iter_mut() {
                    (*w, last) = (*w - last, *w);
                }
                weights
            },
            None => vec![1; items.len()],
        };
        (items, weights)
    }

    /// Combine two sketches of the same items into one, summing their weights.
    fn merge_halves(s1: Self, s2: Self) -> Self {
        assert_eq!(s1.num_items(), s2.num_items());
        let weight_factor = s1.weight_factor + s2.weight_factor;

        if s1.cum_weight.is_none() && s2.cum_weight.is_none() {
            let mut items = Vec::new();
            merge_sorted(
                &mut items,
                s1.items.into_vec().into_iter(),
                s2.items.into_vec().into_iter(),
                TotalOrd::tot_cmp,
            );
            return Self {
                items: items.into_boxed_slice(),
                cum_weight: None,
                weight_factor,
            };
        }

        let (items1, weights1) = s1.into_items_and_weights();
        let (items2, weights2) = s2.into_items_and_weights();

        let mut merged = Vec::new();
        merge_sorted(
            &mut merged,
            Itertools::zip_eq(items1.into_iter(), weights1),
            Itertools::zip_eq(items2.into_iter(), weights2),
            |(item1, _), (item2, _)| TotalOrd::tot_cmp(item1, item2),
        );

        let mut items = Vec::with_capacity(merged.len());
        let mut cum_weights = Vec::with_capacity(merged.len());
        let mut cum_weight = 0;
        for (item, weight) in merged {
            cum_weight += weight;
            items.push(item);
            cum_weights.push(cum_weight);
        }

        Self {
            items: items.into_boxed_slice(),
            cum_weight: Some(cum_weights.into_boxed_slice()),
            weight_factor,
        }
    }

    /// Combine sketches of disjoint items into one, retaining every item.
    pub fn union(parts: Vec<Self>) -> Self {
        let mut parts = parts.into_iter().filter(|p| !p.items.is_empty()).peekable();
        let Some(weight_factor) = parts.peek().map(|p| p.weight_factor) else {
            return Self::new(Box::default(), None);
        };

        let mut is_weighted = false;
        let mut merged = Vec::new();
        for part in parts {
            assert_eq!(part.weight_factor, weight_factor);
            is_weighted |= part.cum_weight.is_some();
            let (items, weights) = part.into_items_and_weights();
            merged.extend(Iterator::zip(items.into_iter(), weights));
        }

        merged.sort_by(|(item1, weight1), (item2, weight2)| {
            TotalOrd::tot_cmp(item1, item2).then(u64::cmp(weight1, weight2))
        });

        let cum_weight = is_weighted.then(|| {
            merged
                .iter()
                .scan(0, |cum_weight, (_, weight)| {
                    *cum_weight += weight;
                    Some(*cum_weight)
                })
                .collect()
        });
        Self {
            items: merged.into_iter().map(|(item, _)| item).collect(),
            cum_weight,
            weight_factor,
        }
    }
}

#[inline(never)]
fn estimate_quantile_index(cum_weight: Option<&[u64]>, estimated_rank: u64) -> usize {
    match cum_weight {
        Some(cum_weight) => cum_weight.partition_point(|w| *w < estimated_rank),
        None => estimated_rank as usize - 1,
    }
}

pub mod kll {
    use super::*;

    /// `CAPACITY_DECAY` specifies how much smaller compactor h+1 is wrt h.
    /// KLL calls this `c`.
    const CAPACITY_DECAY: f64 = 2.0 / 3.0;

    /// Require compactors to be at least this size.
    const MIN_COMPACTOR_SIZE: usize = 2;

    /// Compactors at or below this capacity are replaced by [`Sampler`].
    const SAMPLER_CUTOFF: usize = 8;

    /// Sync with the shared count every `max(k, consumed_items / SYNC_DIVISOR)` items. That
    /// bounds the syncs of a sketch to `O(log n)`, while the shared count lags by at most about
    /// `1 / SYNC_DIVISOR`.
    const SYNC_DIVISOR: u64 = 8;

    /// Some small `k` guaranteeing rank error <= `error * n` w.p. >= 1 - `delta`
    /// for a *single* query value, with `delta` = `failure_probability`.
    #[inline(never)]
    fn compute_k(error: f64, failure_probability: f64) -> usize {
        assert!((MIN_ERROR..1.0).contains(&error), "invalid error: {error}");
        assert!(
            0.0 < failure_probability && failure_probability < 1.0,
            "invalid failure probability: {failure_probability}"
        );

        // `Σ_{d >= 1} r^d` for `r < 1`.
        let geometric_tail = |r| r / (1.0 - r);

        // Hoeffding's tail `2 exp(-t² / 2Σw²)` (KLL Lemma 1) at `t = εn`, solved for `Σw²`.
        let z = f64::sqrt(2.0 * f64::ln(2.0 / failure_probability));

        // Solve `z * sqrt(Σw²) ≤ error * n` for `k`, with `Σw² = var * (n/k)²`.
        let k_from_total_variance = |var: f64| z * f64::sqrt(var) / error;

        // `Σw²` of the compactors in units of (n/k)²:
        //   * Where c is the CAPACITY_DECAY.
        //   * Where h is the height of a compactor (counting from 0).
        //   * Let d(h) := H - 1 - h (the depth of a compactor).
        //   * k * c^d is the capacity of a compactor at depth d.
        //   * 2^h is the weight of each item in the compactor at height h.
        //   * Each compactor leads to at most `y_h := n / (k * c^d(h) * 2^h)` "weight shifts".
        //   * A weight shift at height h moves a rank by at most one item's weight, so it adds
        //     (2^h)² = 4^h to `Σw²`.
        //   * So each compactor adds y_(h+1) * 4^(h+1) / (y_h * 4^h) times as many
        //     weight-shifts as the one below it:
        //     == (c^d(h) / c^d(h+1)) * (2^h / 2^(h+1)) * 4
        //     == c^(H - 1 - h - H + 1 + (h+1)) * 2^(h - (h+1)) * 4
        //     == 2*c
        //  * Level H-1 has never compacted, so the top compacting level is H-2 (depth 1). It adds
        //    y_(H-2) * 4^(H-2) = n * 2^(H-2) / (k * c).
        //  * Each level below adds 1/(2c) times as much as the one above it, so all levels add
        //    at most:
        //       n * 2^(H-2) / (k * c) * (1 + 1/(2c) + 1/(2c)^2 + ...)
        //    == n * 2^(H-1) / k * (1/(2c) + 1/(2c)^2 + 1/(2c)^3 + ...)
        //  * Level H-1 was either created by compacting k items of weight 2^(H-2), or added by
        //    `raise_height_for_num_items(G)` with `k * 2^(H-2) ≤ G`, where `finalize` asserts
        //    `G ≤ n`. Either way, `k * 2^(H-2) ≤ n`.
        //    Rewrite ⇒ n/k ≥ 2^(H-2) ⇒ 2^(H-1) ≤ 2*(n/k).
        //  * Finish: Total variance (in terms of (n/k)²) is at most 2 * (1/(2c) + 1/(2c)^2 + ...).
        let compactor_var = 2.0 * geometric_tail(1.0 / (2.0 * CAPACITY_DECAY));

        // `Σw²` of the sampler in units of (n/k)²:
        //   * The sampler conserves weight, so at most `n / 2^h` emissions happen at height `h`,
        //     each a step of size `2^h` (KLL Lemma 2). Summed, that is at most `n * 2^L`.
        //   * Level L-1 sits at depth D = H - L and was replaced, so `k * c^D ≤ CUTOFF`.
        //     Hence `2^D ≥ (k / CUTOFF)^α` where `α = ln 2 / ln(1/c)` (KLL Theorem. 2).
        //   * Recall `n/k ≥ 2^(H-2)` ⇒ `2^H ≤ 4 * n/k`.
        //   * Compute the full variance:
        //       n * 2^L = n * 2^H / 2^D ≤ (4 * n²/k) / (k / CUTOFF)^α
        //               = (n/k)² * 4 * k * (CUTOFF / k)^α
        let alpha = f64::ln(2.0) / f64::ln(1.0 / CAPACITY_DECAY);
        let sampler_var = |k: f64| 4.0 * k * f64::powf(SAMPLER_CUTOFF as f64 / k, alpha);

        let k0 = k_from_total_variance(compactor_var);
        let k = k_from_total_variance(compactor_var + sampler_var(k0));
        debug_assert!(k >= k0);
        usize::max(MIN_COMPACTOR_SIZE, k.ceil() as usize)
    }

    #[derive(Debug, Clone, Copy, Default)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    struct Level {
        offset: usize,
        size: usize,
    }

    /// Stand-in for the run of [`SAMPLER_CUTOFF`]-sized compactors at the bottom
    /// of the chain, which is a uniform sampler in distribution.
    #[derive(Debug, Clone)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    struct Sampler<T> {
        /// The retained item. `Some` whenever `weight` is nonzero.
        item: Option<T>,
        /// Weight `item` stands for, below the weight at which it is promoted.
        weight: u64,
    }

    impl<T> Default for Sampler<T> {
        fn default() -> Self {
            Self {
                item: None,
                weight: 0,
            }
        }
    }

    impl<T> Sampler<T> {
        /// Absorb `item` of weight `item_weight` into the sample.
        ///
        /// Once per window of `promote_weight` size, return a uniformly sampled
        /// item from the window.
        fn feed_weighted<Q: ToOwned<Owned = T> + ?Sized>(
            &mut self,
            item_weight: u64,
            promote_weight: u64,
            rng: &mut SmallRng,
            item: &Q,
        ) -> Option<T> {
            debug_assert!(0 < item_weight && item_weight < promote_weight);
            debug_assert_eq!(self.weight == 0, self.item.is_none());

            let total_weight = self.weight + item_weight;
            if total_weight < promote_weight {
                // Probabilistically replace the internal value.
                if rng.random_range(0..total_weight) < item_weight {
                    match &mut self.item {
                        Some(held) => item.clone_into(held),
                        None => self.item = Some(item.to_owned()),
                    }
                }
                self.weight = total_weight;
                None
            } else {
                // Weight overflow: randomly emit either of the two compactor values.
                let carry = total_weight - promote_weight;
                let emit_internal_value =
                    rng.random_range(0..promote_weight - carry) < self.weight - carry;
                let held = self.item.take();
                self.weight = carry;
                let (emitted, kept) = match emit_internal_value {
                    true => (held, (carry > 0).then(|| item.to_owned())),
                    false => (Some(item.to_owned()), held.filter(|_| carry > 0)),
                };
                self.item = kept;
                emitted
            }
        }

        /// Absorb the unit-weight items of `items`, of which `remaining` are left, up to the end
        /// of the current window of `promote_weight` size.
        ///
        /// Return the number of items absorbed, and a uniformly sampled item from the window if
        /// it was completed. Only the sampled item is cloned; the others are skipped.
        fn feed<Q: ToOwned<Owned = T> + ?Sized>(
            &mut self,
            promote_weight: u64,
            rng: &mut SmallRng,
            items: &mut impl Iterator<Item: Borrow<Q>>,
            remaining: usize,
        ) -> (usize, Option<T>) {
            debug_assert!(0 < remaining && self.weight < promote_weight);
            debug_assert_eq!(self.weight == 0, self.item.is_none());

            let window_rest = promote_weight - self.weight;
            if (remaining as u64) < window_rest {
                let total_weight = self.weight + remaining as u64;
                if let Some(idx) = rng.random_range(0..total_weight).checked_sub(self.weight) {
                    let item = items.nth(idx as usize).unwrap();
                    match &mut self.item {
                        Some(held) => item.borrow().clone_into(held),
                        None => self.item = Some(item.borrow().to_owned()),
                    }
                }
                self.weight = total_weight;
                return (remaining, None);
            }

            let held = self.item.take();
            let emitted = match rng.random_range(0..promote_weight).checked_sub(self.weight) {
                None => {
                    skip(items, window_rest);
                    held
                },
                Some(idx) => {
                    let item = items.nth(idx as usize).unwrap().borrow().to_owned();
                    skip(items, window_rest - idx - 1);
                    Some(item)
                },
            };
            self.weight = 0;
            (window_rest as usize, emitted)
        }
    }

    fn skip(items: &mut impl Iterator, n: u64) {
        if let Some(last) = n.checked_sub(1) {
            items.nth(last as usize);
        }
    }

    /// A count of the items consumed by several sketches, and the share of one sketch in it.
    #[derive(Debug, Clone)]
    struct SharedCount {
        /// Number of items consumed by all sketches sharing this count, as far as each has
        /// synced.
        count: Arc<AtomicU64>,
        /// Number of items this sketch already added to `count`.
        synced_items: u64,
        /// Number of consumed items at which this sketch syncs next.
        next_sync_at: u64,
    }

    impl SharedCount {
        fn new(count: Arc<AtomicU64>, k: usize) -> Self {
            Self {
                count,
                synced_items: 0,
                next_sync_at: k as u64,
            }
        }

        /// Add the unsynced part of `consumed_items` to the count, and return the new count.
        #[cold]
        fn sync(&mut self, consumed_items: u64, k: usize) -> u64 {
            let delta = consumed_items - self.synced_items;
            self.synced_items = consumed_items;
            self.next_sync_at = consumed_items + u64::max(k as u64, consumed_items / SYNC_DIVISOR);
            self.count.fetch_add(delta, Ordering::Relaxed) + delta
        }
    }

    #[derive(Debug)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    struct IngestingState<T: fmt::Debug + Clone + TotalOrd> {
        /// Contents of the compactors, from the top compactor down to the base
        /// compactor. So the order of `levels` is *reversed* wrt `items`.
        items: Vec<T>,
        /// `levels[i]` is the compactor at height `base_height + i`.
        levels: Vec<Level>,
        k: usize,
        /// Total number of items that were consumed by this sketch.
        consumed_items: u64,
        #[cfg_attr(feature = "serde", serde(skip))]
        shared_count: Option<SharedCount>,
        /// Maximum number of items before we compact.
        total_capacity: usize,
        /// Height of the base compactor at `levels[0]`.
        base_compactor_height: usize,
        /// Sampler representing the (virtual) compactors below `base_height`.
        sampler: Sampler<T>,
        #[cfg_attr(feature = "serde", serde(skip, default = "rand::make_rng"))]
        rng: SmallRng,
        #[cfg_attr(feature = "serde", serde(skip, default = "Vec::new"))]
        scratch: Vec<T>,
    }

    impl<T: fmt::Debug + Clone + TotalOrd> Clone for IngestingState<T> {
        fn clone(&self) -> Self {
            IngestingState {
                items: self.items.clone(),
                levels: self.levels.clone(),
                k: self.k,
                consumed_items: self.consumed_items,
                shared_count: self.shared_count.clone(),
                total_capacity: self.total_capacity,
                sampler: self.sampler.clone(),
                base_compactor_height: self.base_compactor_height,
                rng: rand::make_rng(),
                scratch: Vec::new(),
            }
        }
    }

    #[derive(Debug, Clone)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    #[repr(transparent)]
    pub struct KLLSketch<T: fmt::Debug + Clone + TotalOrd>(IngestingState<T>);

    impl<T: fmt::Debug + Clone + TotalOrd> KLLSketch<T> {
        pub fn new(error: f64, failure_probability: f64) -> Self {
            let k = compute_k(error, failure_probability);
            let state = IngestingState {
                items: Vec::new(),
                levels: vec![Level::default()],
                k,
                consumed_items: 0,
                shared_count: None,
                total_capacity: k,
                rng: rand::make_rng(),
                scratch: Vec::default(),
                base_compactor_height: 0,
                sampler: Sampler::default(),
            };
            KLLSketch(state)
        }

        #[inline]
        pub fn update<Q: ToOwned<Owned = T> + ?Sized>(
            &mut self,
            items: impl ExactSizeIterator<Item: Borrow<Q>>,
        ) {
            self.0.update(items);
        }

        pub fn merge(&mut self, other: &Self) {
            self.0.merge(&other.0);
        }

        /// Count the items of every sketch given this `count`, and of their clones, in `count`,
        /// and grow each to the tallest height the error bound allows for it.
        ///
        /// Only use this if all those sketches are merged into one before it is finalized.
        pub fn with_shared_count(mut self, count: Arc<AtomicU64>) -> Self {
            self.0.shared_count = Some(SharedCount::new(count, self.0.k));
            self
        }

        /// Stop ingesting, keeping only what this sketch retained.
        ///
        /// # Panics
        ///
        /// Panics if the sketches sharing its count synced more items to it than were merged
        /// into this one.
        pub fn finalize(self) -> FinalizedSketch<T> {
            self.0.finalize()
        }
    }

    impl<T: fmt::Debug + Clone + TotalOrd> IngestingState<T> {
        fn update<Q: ToOwned<Owned = T> + ?Sized>(
            &mut self,
            items: impl ExactSizeIterator<Item: Borrow<Q>>,
        ) {
            let mut items = items;
            let mut remaining = items.len();
            self.consumed_items += remaining as u64;
            if let Some(shared_count) = &mut self.shared_count
                && self.consumed_items >= shared_count.next_sync_at
            {
                let count = shared_count.sync(self.consumed_items, self.k);
                self.raise_height_for_num_items(count);
            }

            while remaining > 0 {
                if self.items.len() >= self.total_capacity {
                    self.compact(true);
                }
                if self.sampler_is_activated() {
                    let promote_weight = 1 << self.base_compactor_height;
                    let Self { sampler, rng, .. } = self;
                    let (absorbed, emitted) =
                        sampler.feed(promote_weight, rng, &mut items, remaining);
                    remaining -= absorbed;
                    if let Some(item) = emitted {
                        self.update_compactors(item);
                    }
                } else {
                    // One compaction may leave the sketch over capacity; take an item regardless.
                    let free = self.total_capacity.saturating_sub(self.items.len());
                    let n = free.clamp(1, remaining);
                    let new_items = items.by_ref().take(n);
                    self.items
                        .extend(new_items.map(|item| item.borrow().to_owned()));
                    self.levels[0].size += n;
                    remaining -= n;
                }
            }
        }

        #[cold]
        fn raise_height_for_num_items(&mut self, count: u64) {
            let height = height_for_count(self.k, count);
            while self.base_compactor_height + self.levels.len() < height {
                self.add_new_compactor();
            }
        }

        fn sampler_is_activated(&self) -> bool {
            self.base_compactor_height > 0
        }

        #[inline]
        fn feed_sampler<Q: ToOwned<Owned = T> + ?Sized>(&mut self, item_weight: u64, item: &Q) {
            let promote_weight = 1 << self.base_compactor_height;
            let Self { sampler, rng, .. } = self;
            if let Some(item) = sampler.feed_weighted(item_weight, promote_weight, rng, item) {
                self.update_compactors(item);
            }
        }

        fn update_compactors(&mut self, item: T) {
            self.items.push(item);
            self.levels[0].size += 1;
        }

        /// Compact all of the compactors from base to top.
        ///
        /// If break_early is true, then the sweeping stops once a compaction has
        /// taken place.
        fn compact(&mut self, break_early: bool) {
            for level in 0..self.levels.len() {
                if self.levels[level].size
                    >= compactor_threshold(self.k, self.levels.len() - 1 - level)
                {
                    let height = self.base_compactor_height + level;
                    if level == self.levels.len() - 1 {
                        self.add_new_compactor();
                    }
                    let old_size = self.items.len();
                    self.compact_level(height - self.base_compactor_height);
                    debug_assert!(self.items.len() < old_size);
                    if break_early {
                        return;
                    };
                }
            }
        }

        fn add_new_compactor(&mut self) {
            self.levels.push(Level::default());
            self.flush_to_sampler();
            self.recompute_total_capacity();
        }

        /// Move the compactors at or below [`SAMPLER_CUTOFF`] into the sampler.
        fn flush_to_sampler(&mut self) {
            let num_levels = self.levels.len();
            let num_replaced = (0..num_levels)
                .filter(|level| {
                    compactor_threshold(self.k, num_levels - 1 - level) <= SAMPLER_CUTOFF
                })
                .count();
            if num_replaced == 0 {
                return;
            }
            // Make sure there is space for the sampler output to go.
            debug_assert!(num_replaced < num_levels - 1);

            let base_compactor = self.levels[num_replaced];
            let start = base_compactor.offset + base_compactor.size;
            let old_base_height = self.base_compactor_height;
            self.base_compactor_height += num_replaced;
            let promote_weight = 1u64 << self.base_compactor_height;

            debug_assert!(self.scratch.is_empty());
            let mut promoted = mem::take(&mut self.scratch);

            let mut drain = self.items.drain(start..);
            for (level, compactor) in self.levels.drain(..num_replaced).enumerate().rev() {
                for item in drain.by_ref().take(compactor.size) {
                    promoted.extend(self.sampler.feed_weighted(
                        1u64 << (old_base_height + level),
                        promote_weight,
                        &mut self.rng,
                        &item,
                    ));
                }
            }
            debug_assert_eq!(drain.len(), 0);
            drop(drain);

            for item in promoted.drain(..) {
                self.update_compactors(item);
            }
            self.scratch = promoted;
        }

        fn recompute_total_capacity(&mut self) {
            self.total_capacity = (0..self.levels.len())
                .map(|depth| compactor_threshold(self.k, depth))
                .sum::<usize>()
                .next_multiple_of(2);
        }

        fn compact_level(&mut self, level: usize) {
            let mut compact_level = self.levels[level];
            let rand: u8 = self.rng.random();
            let coin1 = rand & 0x1 != 0;
            let coin2 = rand & 0x2 != 0;

            let mut next_level = self.levels[level + 1];
            let mut compact_start = compact_level.offset;
            let mut compact_end = compact_start + compact_level.size;
            let old_compact_end = compact_end;
            let next_start = next_level.offset;
            let next_end = next_start + next_level.size;
            self.scratch.clear();
            let buf = &mut self.scratch;

            // If there is an odd number of items in this compactor, stash the "straggler" to add it back later
            let mut straggler = None;
            if !compact_level.size.is_multiple_of(2) {
                if coin1 {
                    straggler = Some(self.items[compact_start].clone());
                    compact_start += 1;
                } else {
                    straggler = Some(self.items[old_compact_end - 1].clone());
                    compact_end -= 1;
                }
            }

            // The base compactor is not sorted yet
            if level == 0 {
                self.items[compact_start..compact_end].sort_unstable_by(TotalOrd::tot_cmp);
            }

            let next_level_items = self.items[next_start..next_end].iter().cloned();
            let mut compacted_items = self.items[compact_start..compact_end].iter().cloned();

            // Throw away half of the values during the compaction
            if coin2 {
                compacted_items.next();
            }
            let compacted_items = compacted_items.step_by(2);

            // Merge the items into the next compactor
            merge_sorted(buf, next_level_items, compacted_items, TotalOrd::tot_cmp);
            self.items[next_start..next_start + buf.len()].clone_from_slice(buf);
            next_level.size = buf.len();
            buf.clear();

            // Add back the straggler
            compact_level.offset = next_level.offset + next_level.size;
            if let Some(item) = straggler {
                self.items[compact_level.offset] = item;
                compact_level.size = 1;
            } else {
                compact_level.size = 0;
            }
            let new_compact_end = compact_level.offset + compact_level.size;

            // Shift all of the compactors below the current one
            let shift = old_compact_end - new_compact_end;
            self.items.drain(new_compact_end..old_compact_end);
            for level_below_compact in self.levels[..level].iter_mut() {
                level_below_compact.offset -= shift;
            }
            self.levels[level] = compact_level;
            self.levels[level + 1] = next_level;

            // Double-check that all the offsets are correct
            let mut offset = 0;
            for level in self.levels.iter().rev() {
                debug_assert_eq!(level.offset, offset);
                offset += level.size;
            }
            debug_assert_eq!(offset, self.items.len());
        }

        /// Merge `other` into `self`.
        fn merge(&mut self, other: &Self) {
            // `k` is a function of the error, so k₁ = k₂ ⇒ ε₁ = ε₂.
            assert_eq!(self.k, other.k);

            // Make sure we have enough compactors on the left side.
            while self.base_compactor_height + self.levels.len()
                < other.base_compactor_height + other.levels.len()
            {
                self.add_new_compactor();
            }
            debug_assert!(self.base_compactor_height >= other.base_compactor_height);

            let mut items = Vec::with_capacity(self.items.len() + other.items.len());
            let items1 = mem::take(&mut self.items);
            let items2 = &other.items;

            let mut next_offset = 0;
            for level in (0..self.levels.len()).rev() {
                let height = self.base_compactor_height + level;
                let l1 = self.levels[level];
                let l2 = other.try_level_at(height).unwrap_or_default();
                let comp1 = &items1[l1.offset..l1.offset + l1.size];
                let comp2 = &items2[l2.offset..l2.offset + l2.size];
                if level == 0 {
                    items.extend_from_slice(comp1);
                    items.extend_from_slice(comp2);
                } else {
                    let (c1, c2) = (comp1.iter().cloned(), comp2.iter().cloned());
                    merge_sorted(&mut items, c1, c2, TotalOrd::tot_cmp);
                }

                self.levels[level] = Level {
                    offset: next_offset,
                    size: l1.size + l2.size,
                };
                next_offset += l1.size + l2.size;
            }
            debug_assert_eq!(next_offset, items.len());
            self.items = items;

            self.consumed_items += other.consumed_items;
            if let Some(shared_count) = &mut self.shared_count {
                // Leave out `other`'s items: it may have synced them already, and an undercount
                // is safe.
                shared_count.synced_items += other.consumed_items;
            }
            // Absorb the low-weight compactors into our sampler.
            for height in other.base_compactor_height..self.base_compactor_height {
                let Some(l2) = other.try_level_at(height) else {
                    break;
                };
                for item in &items2[l2.offset..l2.offset + l2.size] {
                    self.feed_sampler(1 << height, item);
                }
            }
            if let Some(item) = other.sampler.item.as_ref() {
                self.feed_sampler(other.sampler.weight, item);
            }
            self.compact(false);
        }

        /// Get the compactor at `height`, if there is one.
        fn try_level_at(&self, height: usize) -> Option<Level> {
            let level = height.checked_sub(self.base_compactor_height)?;
            self.levels.get(level).copied()
        }

        fn finalize(self) -> FinalizedSketch<T> {
            let IngestingState {
                mut items,
                levels,
                k,
                consumed_items,
                shared_count,
                mut scratch,
                base_compactor_height: base_height,
                sampler,
                ..
            } = self;

            if let Some(shared_count) = shared_count {
                let count = shared_count.count.load(Ordering::Relaxed);
                assert!(
                    count <= consumed_items,
                    "sketches sharing a count synced {count} items to it, but only \
                     {consumed_items} were merged into this one"
                );
            }
            let height = base_height + levels.len();
            debug_assert!(height < 2 || (k as u128) << (height - 2) <= consumed_items as u128);

            // Base level is not yet sorted
            let base = levels[0];
            items[base.offset..base.offset + base.size].sort_unstable_by(TotalOrd::tot_cmp);

            // With a single compactor every item has weight 1.
            if levels.len() == 1 {
                debug_assert_eq!(sampler.weight, 0);
                return FinalizedSketch::new(items.into_boxed_slice(), None);
            }

            // Merge all sorted levels
            let mut level_items: Vec<&[T]> = levels
                .iter()
                .map(|level| &items[level.offset..level.offset + level.size])
                .collect();
            let num_levels = levels.len();
            if let Some(item) = &sampler.item {
                level_items.push(slice::from_ref(item));
            }
            let level_to_weight = |level| {
                if level == num_levels {
                    sampler.weight
                } else {
                    1u64 << (base_height + level)
                }
            };
            let cum_weights = finalize_merge_levels(&level_items, level_to_weight, &mut scratch);

            debug_assert_eq!(
                scratch.len(),
                items.len() + usize::from(sampler.item.is_some())
            );
            debug_assert_eq!(cum_weights.last().unwrap_or(&0), &consumed_items);

            FinalizedSketch::new(
                scratch.into_boxed_slice(),
                Some(cum_weights.into_boxed_slice()),
            )
        }
    }

    /// The tallest height `H` with `k * 2^(H-2) ≤ count`, or 1 if `count < k`.
    fn height_for_count(k: usize, count: u64) -> usize {
        match count / k as u64 {
            0 => 1,
            ratio => ratio.ilog2() as usize + 2,
        }
    }

    /// Capacity of the compactor `depth` levels below the top: `ceil(k (2/3)^depth)`
    /// rounded up to an even number, and never below `MIN_COMPACTOR_SIZE`.
    fn compactor_threshold(k: usize, depth: usize) -> usize {
        let nominal_size =
            ((k as u128) * 2u128.pow(depth as u32)).div_ceil(3u128.pow(depth as u32));
        let nominal_size = usize::try_from(nominal_size).expect("overflow");
        usize::max(nominal_size.next_multiple_of(2), MIN_COMPACTOR_SIZE)
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        const ERROR: f64 = 0.1;

        fn height<T: fmt::Debug + Clone + TotalOrd>(sketch: &KLLSketch<T>) -> usize {
            sketch.0.base_compactor_height + sketch.0.levels.len()
        }

        fn feed(sketch: &mut KLLSketch<u64>, items: std::ops::Range<u64>) {
            let items: Vec<u64> = items.collect();
            sketch.update::<u64>(items.iter());
        }

        #[test]
        fn height_for_count_is_tallest_within_bound() {
            for k in [2, 36, 1605] {
                for count in (0..100_000).chain([u64::MAX / 2, u64::MAX]) {
                    let h = height_for_count(k, count);
                    let k = k as u128;
                    assert!(h == 1 || k << (h - 2) <= count as u128);
                    assert!(k << (h - 1) > count as u128);
                }
            }
        }

        #[test]
        fn shared_count_raises_clones() {
            const N: u64 = 1_000_000;
            const CLONES: u64 = 4;
            const CHUNK: u64 = 1_000;
            let template = KLLSketch::<u64>::new(ERROR, DEFAULT_FAILURE_PROBABILITY)
                .with_shared_count(Arc::default());
            let k = template.0.k;
            let mut clones: Vec<_> = (0..CLONES).map(|_| template.clone()).collect();
            for (i, start) in (0..N).step_by(CHUNK as usize).enumerate() {
                feed(&mut clones[i % CLONES as usize], start..start + CHUNK);
            }
            for clone in &clones {
                assert!(height(clone) >= height_for_count(k, N / 2));
            }

            let mut merged = template;
            for clone in &clones {
                merged.merge(clone);
            }
            assert!(height(&merged) >= height_for_count(k, N / 2));
            let finalized = merged.finalize();
            assert_eq!(finalized.num_items(), N);
            let median = *finalized.estimate_quantile(0.5).unwrap().unwrap();
            assert!(median.abs_diff(N / 2) as f64 <= ERROR * N as f64);
        }

        #[test]
        #[should_panic(expected = "were merged into this one")]
        fn finalize_panics_on_unmerged_clone() {
            let template = KLLSketch::<u64>::new(ERROR, DEFAULT_FAILURE_PROBABILITY)
                .with_shared_count(Arc::default());
            let mut a = template.clone();
            let mut b = template;
            feed(&mut b, 0..100_000);
            feed(&mut a, 0..10_000);
            a.finalize();
        }

        #[test]
        fn late_clone_is_raised_and_merged() {
            let template = KLLSketch::<u64>::new(ERROR, DEFAULT_FAILURE_PROBABILITY)
                .with_shared_count(Arc::default());
            let k = template.0.k;
            let mut early = template.clone();
            let mut late = template;
            feed(&mut early, 0..100_000);
            feed(&mut late, 100_000..110_000);
            assert!(height(&late) > height_for_count(k, 10_000));

            early.merge(&late);
            let finalized = early.finalize();
            assert_eq!(finalized.num_items(), 110_000);
            let median = *finalized.estimate_quantile(0.5).unwrap().unwrap();
            assert!(median.abs_diff(55_000) as f64 <= ERROR * 110_000.0);
        }

        #[test]
        fn shared_count_is_bumped_by_whole_chunk() {
            const N: u64 = 1_000_000;
            let count = Arc::default();
            let template = KLLSketch::<u64>::new(ERROR, DEFAULT_FAILURE_PROBABILITY)
                .with_shared_count(Arc::clone(&count));
            let k = template.0.k;
            let mut a = template.clone();
            let mut b = template;
            feed(&mut a, 0..N);
            assert_eq!(count.load(Ordering::Relaxed), N);
            assert!(height(&a) >= height_for_count(k, N));

            feed(&mut b, N..N + k as u64);
            assert!(height(&b) >= height_for_count(k, N));
        }

        #[test]
        fn stratified_sampler_is_uniform_per_window() {
            use rand::SeedableRng;

            const W: u64 = 8;
            const WINDOWS: u64 = 80_000;
            let mut rng = SmallRng::seed_from_u64(0);
            let items: Vec<u64> = (0..W * WINDOWS).collect();
            let mut sampler = Sampler::default();
            let mut emitted = Vec::new();
            let mut rest = &items[..];
            while !rest.is_empty() {
                // Cut the stream at arbitrary points, so windows straddle chunks.
                let len = usize::min(rng.random_range(1..3 * W as usize), rest.len());
                let (chunk, tail) = rest.split_at(len);
                let mut iter = chunk.iter();
                let mut remaining = len;
                while remaining > 0 {
                    let (absorbed, item) = sampler.feed::<u64>(W, &mut rng, &mut iter, remaining);
                    remaining -= absorbed;
                    emitted.extend(item);
                }
                rest = tail;
            }

            assert_eq!(emitted.len() as u64, WINDOWS);
            let mut counts = [0u64; W as usize];
            for (window, item) in emitted.iter().enumerate() {
                assert_eq!(item / W, window as u64);
                counts[(item % W) as usize] += 1;
            }
            let expected = (WINDOWS / W) as f64;
            let chi2: f64 = counts
                .iter()
                .map(|c| (*c as f64 - expected).powi(2) / expected)
                .sum();
            // The 0.999 quantile of chi² with 7 degrees of freedom.
            assert!(chi2 < 24.32, "chi² = {chi2}, counts = {counts:?}");
        }
    }
}

pub mod req {
    use super::*;

    /// Stream length to parameterise a fresh sketch for.
    fn initial_n(error: f64, failure_probability: f64) -> usize {
        // Choose initial guess of n such that `error * n > 1`: at `error * n ==
        // 1` the `log2` in `compute_k` is zero and `k` overflows.
        let mut n = (f64::ceil(2.0 / error) as usize).next_power_of_two();
        // Ensure that:
        //   1. There are strictly more items than `k`, because at `k == n` no item
        //      could get promoted at all during compaction, and `ReqSketch::new`
        //      relies on `n > k`.
        //   2. The number of consumable items in the sketch is greater than the
        //      capacity of a compactor. Otherwise, we would not even fill up
        //      that first compactor.
        let n_is_ok = |n| {
            let k = compute_k(error, failure_probability, n);
            n > k && n > compute_b(k, n)
        };
        while !n_is_ok(n) {
            n = n.checked_mul(2).expect("no sketch size fits this error");
        }
        n
    }

    fn compute_k(error: f64, failure_probability: f64, n: usize) -> usize {
        assert!((MIN_ERROR..1.0).contains(&error), "invalid error: {error}");
        assert!(
            0.0 < failure_probability && failure_probability < 1.0,
            "invalid failure probability: {failure_probability}"
        );

        // Eq. 6
        let k = 2 * f64::ceil(
            (4.0 / error)
                * f64::sqrt((-f64::ln(failure_probability)) / f64::log2(error * n as f64)),
        ) as usize;
        assert!(k >= 2);
        k
    }

    fn compute_b(k: usize, n: usize) -> usize {
        // Sec 2.1: k is an *even* integer parameter.
        debug_assert!(
            k > 0 && k.is_multiple_of(2),
            "k must be a positive even integer"
        );
        2 * k * (usize::div_ceil(n, k) * 2 - 1).ilog2() as usize
    }

    /// Put the items a compaction takes at the front of the
    /// compactor, next to the level they are promoted into.
    #[inline(always)]
    fn cmp_desc<const HRA: bool, T: TotalOrd>(a: &T, b: &T) -> std::cmp::Ordering {
        match HRA {
            false => TotalOrd::tot_cmp(b, a),
            true => TotalOrd::tot_cmp(a, b),
        }
    }

    #[derive(Debug, Clone, Copy, Default)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    struct Level {
        offset: usize,
        size: usize,
        compaction_schedule: u64,
    }

    #[derive(Debug)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    struct IngestingState<T: fmt::Debug + Clone + TotalOrd> {
        /// Contents of the relative compactors. The offsets of the compactors
        /// are stored in the levels vector. The top-level compactor is stored at
        /// the start of this Vec, and the bottom-most compactor is stored at the
        /// end of this Vec.
        ///
        /// This algorithm uses the convention that the top-level compactor has
        /// *level* h-1.  The bottom-level compactor has *level* h,
        /// and height *0*. So the order of `levels` is *reversed* wrt `items`.
        items: Vec<T>,
        /// Scratch Vec to reduce an allocation during merging.
        #[cfg_attr(feature = "serde", serde(skip, default = "Vec::new"))]
        scratch: Vec<T>,
        levels: Vec<Level>,
        /// Bit that specifies if this sketch is high-rank-accurate or low-rank-accurate.
        is_hra: bool,
        /// Upper bound on the number of items this sketch is parameterised
        /// for. Doubled on every growth.
        n: usize,
        /// The allowed error as a fraction of `n`.
        error: f64,
        failure_probability: f64,
        /// k parameter of the paper: the size of a compactor section. Impacts
        /// how many items are protected during a compaction. Shrinks over time,
        /// see `close_out_if_needed`.
        k: usize,
        consumed_items: u64,
        #[cfg_attr(feature = "serde", serde(skip, default = "rand::make_rng"))]
        rng: SmallRng,
    }

    impl<T: fmt::Debug + Clone + TotalOrd> Clone for IngestingState<T> {
        fn clone(&self) -> Self {
            IngestingState {
                items: self.items.clone(),
                scratch: Vec::new(),
                levels: self.levels.clone(),
                is_hra: self.is_hra,
                n: self.n,
                error: self.error,
                failure_probability: self.failure_probability,
                k: self.k,
                consumed_items: self.consumed_items,
                rng: rand::make_rng(),
            }
        }
    }

    #[derive(Debug, Clone)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    #[repr(transparent)]
    pub struct ReqSketch<T: fmt::Debug + Clone + TotalOrd>(IngestingState<T>);

    impl<T: fmt::Debug + Clone + TotalOrd> ReqSketch<T> {
        pub fn new(error: f64, failure_probability: f64, hra: bool) -> Self {
            let n = initial_n(error, failure_probability);
            let k = compute_k(error, failure_probability, n);
            assert!(n > k, "n must be greater than k");
            let state = IngestingState {
                items: Vec::new(),
                scratch: Vec::new(),
                levels: vec![Level::default()],
                is_hra: hra,
                n,
                error,
                failure_probability,
                k,
                consumed_items: 0,
                rng: rand::make_rng(),
            };
            ReqSketch(state)
        }

        #[inline]
        pub fn update<Q: ToOwned<Owned = T> + ?Sized>(
            &mut self,
            items: impl ExactSizeIterator<Item: Borrow<Q>>,
        ) {
            self.0.update(items);
        }

        pub fn merge(&mut self, other: &Self) {
            assert_eq!(self.0.is_hra, other.0.is_hra);
            self.0.merge(&other.0);
        }

        /// Stop ingesting, keeping only what this sketch retained.
        pub fn finalize(self) -> FinalizedSketch<T> {
            self.0.finalize()
        }
    }

    /// A pair of [`ReqSketch`]es that is relative-error accurate over the
    /// *whole* rank range.
    ///
    /// Costs 2x the size and speed of a single [`ReqSketch`]
    #[derive(Debug, Clone)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    pub struct DoubleReqSketch<T: fmt::Debug + Clone + TotalOrd> {
        lra: ReqSketch<T>,
        hra: ReqSketch<T>,
    }

    impl<T: fmt::Debug + Clone + TotalOrd> DoubleReqSketch<T> {
        pub fn new(error: f64, failure_probability: f64) -> Self {
            DoubleReqSketch {
                lra: ReqSketch::new(error, failure_probability, false),
                hra: ReqSketch::new(error, failure_probability, true),
            }
        }

        #[inline]
        pub fn update<Q: ToOwned<Owned = T> + ?Sized>(
            &mut self,
            items: impl ExactSizeIterator<Item: Borrow<Q>> + Clone,
        ) {
            self.lra.update(items.clone());
            self.hra.update(items);
        }

        pub fn merge(&mut self, other: &Self) {
            self.lra.merge(&other.lra);
            self.hra.merge(&other.hra);
        }

        /// Stop ingesting, keeping only what both sketches retained.
        pub fn finalize(self) -> FinalizedSketch<T> {
            FinalizedSketch::merge_halves(self.lra.finalize(), self.hra.finalize())
        }
    }

    impl<T: fmt::Debug + Clone + TotalOrd> IngestingState<T> {
        fn update<Q: ToOwned<Owned = T> + ?Sized>(
            &mut self,
            items: impl ExactSizeIterator<Item: Borrow<Q>>,
        ) {
            let mut items = items;
            let mut remaining = items.len();
            self.consumed_items += remaining as u64;
            while remaining > 0 {
                self.compact_if_needed(0);
                // A close-out can shrink the capacity below the size of level 0.
                let free = self
                    .compactor_capacity()
                    .saturating_sub(self.levels[0].size);
                let n = free.clamp(1, remaining);
                let new_items = items.by_ref().take(n);
                self.items
                    .extend(new_items.map(|item| item.borrow().to_owned()));
                self.levels[0].size += n;
                remaining -= n;
            }
        }

        /// Grow the compactors once a compaction schedule runs out of sections.
        fn close_out_if_needed(&mut self, level: usize) {
            if self.num_sections() >= 64 {
                // We assume that the compaction schedule will never overflow over 64 bits.
                return;
            }

            let schedule = self.levels[level].compaction_schedule;
            let sections_needed = u64::BITS - schedule.leading_zeros();

            // The paper squares here, but growing is quite cheap in practice,
            // so we just amortize by doubling.
            while sections_needed >= self.num_sections() as u32 {
                self.n = self.n.checked_mul(2).expect("overflow");
                self.k = compute_k(self.error, self.failure_probability, self.n);
            }
        }

        /// `B` of the paper: the capacity of every relative compactor.
        fn compactor_capacity(&self) -> usize {
            compute_b(self.k, self.n)
        }

        /// The largest number of sections a single compaction may cover.
        fn num_sections(&self) -> usize {
            self.compactor_capacity() / (2 * self.k)
        }

        fn is_compactor_full(&self, level: usize) -> bool {
            self.levels[level].size >= self.compactor_capacity()
        }

        /// Merge `other` into `self`.
        fn merge(&mut self, other: &Self) {
            assert_eq!(self.is_hra, other.is_hra);
            assert_eq!(self.error, other.error);

            // We need a compactor for every one of `other`'s levels.
            while self.levels.len() < other.levels.len() {
                self.add_new_compactor();
            }

            let mut items = Vec::with_capacity(self.items.len() + other.items.len());
            let items1 = mem::take(&mut self.items);
            let items2 = &other.items;

            let mut next_offset = 0;
            for level in (0..self.levels.len()).rev() {
                let l1 = self.levels[level];
                let l2 = other.levels.get(level).copied().unwrap_or_default();
                let comp1 = &items1[l1.offset..l1.offset + l1.size];
                let comp2 = &items2[l2.offset..l2.offset + l2.size];
                if level == 0 {
                    items.extend_from_slice(comp1);
                    items.extend_from_slice(comp2);
                } else {
                    let (c1, c2) = (comp1.iter().cloned(), comp2.iter().cloned());
                    match self.is_hra {
                        false => merge_sorted(&mut items, c1, c2, cmp_desc::<false, T>),
                        true => merge_sorted(&mut items, c1, c2, cmp_desc::<true, T>),
                    }
                }

                self.levels[level] = Level {
                    offset: next_offset,
                    size: l1.size + l2.size,
                    compaction_schedule: l1.compaction_schedule | l2.compaction_schedule,
                };
                next_offset += l1.size + l2.size;
            }
            debug_assert_eq!(next_offset, items.len());
            self.items = items;

            self.n = usize::max(self.n, other.n);
            self.k = compute_k(self.error, self.failure_probability, self.n);
            self.consumed_items += other.consumed_items;

            for level in 0..self.levels.len() {
                self.compact_if_needed(level);
            }
        }

        /// Compact `level` if it is full.
        fn compact_if_needed(&mut self, level: usize) {
            if self.is_compactor_full(level) {
                let old_size = self.levels[level].size;
                self.compact_level_once(level);
                debug_assert!(self.levels[level].size < old_size);
            }
            debug_assert!(!self.is_compactor_full(level))
        }

        fn add_new_compactor(&mut self) {
            self.levels.push(Level::default());
        }

        fn compact_level_once(&mut self, level: usize) {
            if level == self.levels.len() - 1 {
                self.add_new_compactor();
            }
            let capacity = self.compactor_capacity();
            debug_assert!(self.levels[level].size >= capacity, "compactor is not full");
            debug_assert_eq!(
                self.levels[level + 1].offset + self.levels[level + 1].size,
                self.levels[level].offset
            );

            let compactor_start = self.levels[level].offset;
            let compactor_size = self.levels[level].size;
            let compactor_end = compactor_start + compactor_size;
            let compactor = &self.items[compactor_start..compactor_end];

            if level > 0 {
                debug_assert!(
                    compactor.windows(2).all(|w| match self.is_hra {
                        false => cmp_desc::<false, T>(&w[0], &w[1]).is_le(),
                        true => cmp_desc::<true, T>(&w[0], &w[1]).is_le(),
                    }),
                    "compactor is not a single descending run"
                );
            }

            let z_c = self.levels[level].compaction_schedule.trailing_ones();
            let l_c = usize::min(z_c as usize + 1, self.num_sections()) * self.k;
            let promote_count = compactor[self.compactor_capacity() - l_c..].len() & !1;
            debug_assert!(l_c <= self.compactor_capacity() / 2);
            debug_assert!(l_c.is_multiple_of(2));
            debug_assert!(promote_count >= l_c);

            let coin: bool = self.rng.random();

            // Level 0 is not sorted yet.
            let compactor = &mut self.items[compactor_start..compactor_end];
            if level == 0 {
                match self.is_hra {
                    false => Self::partition_compactor::<false>(compactor, promote_count),
                    true => Self::partition_compactor::<true>(compactor, promote_count),
                }
            }

            // Throw away half of the values during the compaction, gathering the
            // survivors at the front of the compacted range.
            for i in 0..promote_count / 2 {
                compactor.swap(i, 2 * i + coin as usize);
            }

            // Drop the non-promoted items from the item pool.
            let gap_start = compactor_start + promote_count / 2;
            let gap_end = compactor_start + promote_count;
            self.items.drain(gap_start..gap_end);

            // Merge the promoted items into the next compactor.
            let next_start = self.levels[level + 1].offset;
            let next_split = self.levels[level + 1].size;
            let next_end = next_split + promote_count / 2;
            if next_split > 0 {
                let next = next_start..next_start + next_end;
                let (left, right) = self.items[next.clone()].split_at(next_split);
                let (left, right) = (left.iter().cloned(), right.iter().cloned());
                self.scratch.clear();
                match self.is_hra {
                    false => merge_sorted(&mut self.scratch, left, right, cmp_desc::<false, T>),
                    true => merge_sorted(&mut self.scratch, left, right, cmp_desc::<true, T>),
                }
                self.items[next].clone_from_slice(&self.scratch);
                self.scratch.clear();
            }
            self.levels[level + 1].size = next_end;
            self.levels[level].offset += promote_count / 2;
            self.levels[level].size -= promote_count;

            // Update the other compactor offsets after removing the non-promoted items.
            for level_below_compact in self.levels[..level].iter_mut() {
                level_below_compact.offset -= promote_count / 2;
            }

            // Double-check that all the offsets are correct
            let mut offset = 0;
            for level in self.levels.iter().rev() {
                debug_assert_eq!(level.offset, offset);
                offset += level.size;
            }
            debug_assert_eq!(offset, self.items.len());

            self.levels[level].compaction_schedule += 1;
            self.close_out_if_needed(level);
            self.compact_if_needed(level + 1);
        }

        fn partition_compactor<const HRA: bool>(compactor: &mut [T], promote_count: usize) {
            compactor.select_nth_unstable_by(promote_count, cmp_desc::<HRA, T>);
            compactor[..promote_count].sort_unstable_by(cmp_desc::<HRA, T>);
        }

        fn finalize(self) -> FinalizedSketch<T> {
            let IngestingState {
                mut items,
                levels,
                consumed_items,
                mut scratch,
                ..
            } = self;

            // Compaction only partially orders a compactor, so sort them all.
            for level in levels.iter() {
                items[level.offset..level.offset + level.size].sort_unstable_by(TotalOrd::tot_cmp);
            }

            // With a single compactor every item has weight 1.
            if levels.len() == 1 {
                return FinalizedSketch::new(items.into_boxed_slice(), None);
            }

            // Merge all sorted levels
            let level_items: Vec<&[T]> = levels
                .iter()
                .map(|level| &items[level.offset..level.offset + level.size])
                .collect();
            let cum_weights = finalize_merge_levels(&level_items, |level| 1 << level, &mut scratch);

            debug_assert_eq!(scratch.len(), items.len());
            debug_assert_eq!(cum_weights.last().unwrap_or(&0), &consumed_items);

            FinalizedSketch::new(
                scratch.into_boxed_slice(),
                Some(cum_weights.into_boxed_slice()),
            )
        }
    }
}

/// H-way merge-sort of the per-level sorted runs into a single sorted run, and
/// the inclusive cumulative weight of every merged item, weighing the items of
/// `levels[i]` by `weight(i)`.
fn finalize_merge_levels<T: fmt::Debug + Clone + TotalOrd>(
    levels: &[&[T]],
    weight: impl Fn(usize) -> u64,
    out: &mut Vec<T>,
) -> Vec<u64> {
    let num_items: usize = levels.iter().map(|level| level.len()).sum();
    debug_assert!(out.is_empty());
    out.clear();
    out.reserve_exact(num_items);
    let mut cum_weights = Vec::with_capacity(num_items);
    let mut cursors: Vec<usize> = vec![0; levels.len()];

    // Are we done draining this level?
    let is_done = |level: usize, cursors: &[usize]| cursors[level] >= levels[level].len();
    // Get the next value corresponding to level `level`.
    let next_value = |level: usize, cursors: &[usize]| &levels[level][cursors[level]];

    while let Some(level_idx) = (0..levels.len())
        .filter(|i| !is_done(*i, &cursors))
        .min_by(|i1, i2| TotalOrd::tot_cmp(next_value(*i1, &cursors), next_value(*i2, &cursors)))
    {
        let cum_weight = cum_weights.last().unwrap_or(&0) + weight(level_idx);
        out.push(next_value(level_idx, &cursors).clone());
        cum_weights.push(cum_weight);
        cursors[level_idx] += 1;
    }

    debug_assert_eq!(out.len(), num_items);
    debug_assert_eq!(cum_weights.len(), num_items);
    cum_weights
}

/// Append the merge of two runs, both sorted by `compare`, to `vec`.
fn merge_sorted<T>(
    vec: &mut Vec<T>,
    iter1: impl ExactSizeIterator<Item = T>,
    iter2: impl ExactSizeIterator<Item = T>,
    mut compare: impl FnMut(&T, &T) -> std::cmp::Ordering,
) {
    vec.reserve(iter1.len() + iter2.len());
    let mut iter1 = iter1.peekable();
    let mut iter2 = iter2.peekable();
    loop {
        match (iter1.peek(), iter2.peek()) {
            (None, None) => return,
            (Some(_), None) => vec.push(iter1.next().unwrap()),
            (None, Some(_)) => vec.push(iter2.next().unwrap()),
            (Some(x1), Some(x2)) => {
                if compare(x1, x2).is_le() {
                    vec.push(iter1.next().unwrap());
                } else {
                    vec.push(iter2.next().unwrap())
                }
            },
        }
    }
}

/// A sketch picked by [`ApproxQuantileMethod`].
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Sketch<T: fmt::Debug + Clone + TotalOrd> {
    Kll(KLLSketch<T>),
    Req(ReqSketch<T>),
    DoubleReq(DoubleReqSketch<T>),
}

impl<T: fmt::Debug + Clone + TotalOrd> Sketch<T> {
    pub fn new(method: &ApproxQuantileMethod, error: f64, failure_probability: f64) -> Self {
        match method {
            ApproxQuantileMethod::Auto => unreachable!(),
            ApproxQuantileMethod::KLL => Sketch::Kll(KLLSketch::new(error, failure_probability)),
            ApproxQuantileMethod::ReqSketch { hra } => {
                Sketch::Req(ReqSketch::new(error, failure_probability, *hra))
            },
            ApproxQuantileMethod::DoubleReqSketch => {
                Sketch::DoubleReq(DoubleReqSketch::new(error, failure_probability))
            },
        }
    }

    #[inline]
    pub fn update<Q: ToOwned<Owned = T> + ?Sized>(
        &mut self,
        items: impl ExactSizeIterator<Item: Borrow<Q>> + Clone,
    ) {
        match self {
            Sketch::Kll(s) => s.update(items),
            Sketch::Req(s) => s.update(items),
            Sketch::DoubleReq(s) => s.update(items),
        }
    }

    /// See [`KLLSketch::with_shared_count`]. A no-op for the other methods.
    pub fn with_shared_count(self, count: Arc<AtomicU64>) -> Self {
        match self {
            Sketch::Kll(s) => Sketch::Kll(s.with_shared_count(count)),
            s @ (Sketch::Req(_) | Sketch::DoubleReq(_)) => s,
        }
    }

    pub fn merge(&mut self, other: &Self) {
        match (self, other) {
            (Sketch::Kll(a), Sketch::Kll(b)) => a.merge(b),
            (Sketch::Req(a), Sketch::Req(b)) => a.merge(b),
            (Sketch::DoubleReq(a), Sketch::DoubleReq(b)) => a.merge(b),
            _ => panic!("cannot merge sketches of a different method"),
        }
    }

    pub fn finalize(self) -> FinalizedSketch<T> {
        match self {
            Sketch::Kll(s) => s.finalize(),
            Sketch::Req(s) => s.finalize(),
            Sketch::DoubleReq(s) => s.finalize(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_order_like_values() {
        const F32: [u32; 9] = [
            f32::NEG_INFINITY.to_bits(),
            f32::MIN.to_bits(),
            (-1.5f32).to_bits(),
            (-0.0f32).to_bits(),
            0.0f32.to_bits(),
            1.0e-40f32.to_bits(),
            f32::MAX.to_bits(),
            f32::INFINITY.to_bits(),
            f32::NAN.to_bits(),
        ];
        let f64s = F32.map(|bits| (f32::from_bits(bits) as f64).to_bits());
        let i32s = [i32::MIN, -1, 0, 1, i32::MAX].map(|v| v as u32);
        let i64s = [i64::MIN, -1, 0, 1, i64::MAX].map(|v| v as u64);
        let i128s = [i128::MIN, -1, 0, 1, i128::MAX].map(|v| v as u128);

        fn check<T: SketchItem + Copy + Ord + fmt::Debug>(items: &[T], order: ItemOrder) {
            let keys: Vec<T> = Keys::new(items.iter().copied(), order).collect();
            assert!(keys.is_sorted_by(|a, b| a < b), "{order:?}: {keys:?}");
            let decoded: Vec<T> = keys.iter().map(|key| key.into_item(order)).collect();
            assert_eq!(decoded, items);
            for n in 0..=items.len() {
                let nth = Keys::new(items.iter().copied(), order).nth(n);
                assert_eq!(nth, keys.get(n).copied());
            }
        }
        check(&F32, ItemOrder::Float);
        check(&f64s, ItemOrder::Float);
        check(&i32s, ItemOrder::Signed);
        check(&i64s, ItemOrder::Signed);
        check(&i128s, ItemOrder::Signed);
        check(&[0u32, 1, u32::MAX], ItemOrder::Natural);

        // Every NaN is the same key.
        for nan in [-f64::NAN, f64::from_bits(u64::MAX), f64::NAN] {
            let key = nan.to_bits().to_key(ItemOrder::Float);
            assert!(key > f64::INFINITY.to_bits().to_key(ItemOrder::Float));
            assert!(f64::from_bits(key.into_item(ItemOrder::Float)).is_nan());
        }
    }

    #[test]
    fn auto_resolves_by_queried_quantiles() {
        use ApproxQuantileMethod as M;
        let auto = |qs: Option<&[f64]>| M::Auto.resolve(qs);

        assert_eq!(auto(None), M::DoubleReqSketch);
        assert_eq!(auto(Some(&[])), M::KLL);
        assert_eq!(auto(Some(&[0.5])), M::KLL);
        // The bounds themselves are in range.
        assert_eq!(auto(Some(&[0.05, 0.95])), M::KLL);
        assert_eq!(auto(Some(&[0.01])), M::ReqSketch { hra: false });
        assert_eq!(auto(Some(&[0.99])), M::ReqSketch { hra: true });
        assert_eq!(auto(Some(&[0.0, 0.5])), M::ReqSketch { hra: false });
        assert_eq!(auto(Some(&[0.5, 1.0])), M::ReqSketch { hra: true });
        assert_eq!(auto(Some(&[0.01, 0.99])), M::DoubleReqSketch);

        // An explicit method is never overridden.
        for method in [M::KLL, M::ReqSketch { hra: false }, M::DoubleReqSketch] {
            assert_eq!(method.resolve(None), method);
            assert_eq!(method.resolve(Some(&[0.01, 0.99])), method);
        }
    }

    /// Clones must not make identical random choices.
    #[test]
    fn clones_are_reseeded() {
        use ApproxQuantileMethod as M;
        for method in [M::KLL, M::ReqSketch { hra: true }] {
            let agreed = (0..10)
                .filter(|_| {
                    let mut a = Sketch::new(&method, 0.5, DEFAULT_FAILURE_PROBABILITY);
                    let mut b = a.clone();
                    for v in 0..1_000 {
                        a.update::<i32>([v].iter());
                        b.update::<i32>([v].iter());
                    }
                    a.finalize().items == b.finalize().items
                })
                .count();
            assert!(agreed <= 5, "{method:?} clones agreed {agreed}/10 times");
        }
    }

    #[test]
    fn chunk_sizes_do_not_affect_accuracy() {
        use ApproxQuantileMethod as M;
        const N: u64 = 200_000;
        // Loose enough for KLL to switch to its sampler within `N` items.
        const ERROR: f64 = 0.1;
        let items: Vec<u64> = (0..N).collect();
        let methods = [M::KLL, M::ReqSketch { hra: false }, M::DoubleReqSketch];
        for method in methods {
            for chunk_size in [1, 7, 255, 256, 257, 100_000, N as usize] {
                let mut sketch = Sketch::new(&method, ERROR, DEFAULT_FAILURE_PROBABILITY);
                for chunk in items.chunks(chunk_size) {
                    sketch.update::<u64>(chunk.iter());
                }
                let finalized = sketch.finalize();
                assert_eq!(finalized.num_items(), N);
                for q in [0.1, 0.5, 0.9] {
                    let estimate = *finalized.estimate_quantile(q).unwrap().unwrap();
                    let rank_error = estimate.abs_diff((q * (N - 1) as f64) as u64) as f64;
                    assert!(
                        rank_error <= ERROR * N as f64,
                        "{method:?} with chunks of {chunk_size}: q={q} estimated {estimate}"
                    );
                }
            }
        }
    }

    /// 2^-96: small enough to make a flake impossible, even over many queries.
    const NEGLIGIBLE_FAILURE_PROBABILITY: f64 = 1.0 / (1u128 << 96) as f64;

    const METHODS: [ApproxQuantileMethod; 4] = [
        ApproxQuantileMethod::KLL,
        ApproxQuantileMethod::ReqSketch { hra: false },
        ApproxQuantileMethod::ReqSketch { hra: true },
        ApproxQuantileMethod::DoubleReqSketch,
    ];

    /// `n` scrambled items in `0..n / 4`, so every value occurs about four times.
    fn scrambled_items(n: u64) -> Vec<u64> {
        (0..n)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) % (n / 4))
            .collect()
    }

    fn sketch_of(method: &ApproxQuantileMethod, error: f64, items: &[u64]) -> FinalizedSketch<u64> {
        let mut sketch = Sketch::new(method, error, NEGLIGIBLE_FAILURE_PROBABILITY);
        sketch.update::<u64>(items.iter());
        sketch.finalize()
    }

    fn true_rank(sorted: &[u64], item: u64, inclusive: bool) -> u64 {
        match inclusive {
            false => sorted.partition_point(|x| *x < item) as u64,
            true => sorted.partition_point(|x| *x <= item) as u64,
        }
    }

    /// Assert every rank estimate of `sketch` is within `error * n` of the rank in `sorted`.
    fn assert_ranks_within_bound(sketch: &FinalizedSketch<u64>, sorted: &[u64], error: f64) {
        let n = sorted.len() as u64;
        assert_eq!(sketch.num_items(), n);
        let max_item = *sorted.last().unwrap();
        let step = usize::max(1, max_item as usize / 500);
        for item in (0..=max_item + 1).step_by(step) {
            for inclusive in [false, true] {
                let estimate = sketch.estimate_rank(&item, inclusive);
                let truth = true_rank(sorted, item, inclusive);
                assert!(estimate <= n);
                assert!(
                    estimate.abs_diff(truth) as f64 <= error * n as f64,
                    "item {item} (inclusive: {inclusive}): estimated {estimate}, true rank {truth}"
                );
            }
        }
    }

    #[test]
    fn estimate_rank_is_exact_without_compaction() {
        let items = [5u64, 3, 9, 3, 3, 7, 1, 9];
        let mut sorted = items.to_vec();
        sorted.sort();
        for method in METHODS {
            let sketch = sketch_of(&method, 0.01, &items);
            assert!(sketch.cum_weight.is_none());
            // Below the minimum, a run of duplicates, absent, the maximum, above the maximum.
            for item in [0, 1, 3, 4, 9, 10] {
                for inclusive in [false, true] {
                    assert_eq!(
                        sketch.estimate_rank(&item, inclusive),
                        true_rank(&sorted, item, inclusive),
                        "{method:?}: item {item} (inclusive: {inclusive})"
                    );
                }
            }
        }

        let empty = sketch_of(&ApproxQuantileMethod::KLL, 0.01, &[]);
        assert_eq!(empty.estimate_rank(&0, false), 0);
        assert_eq!(empty.estimate_rank(&0, true), 0);
    }

    #[test]
    fn estimate_rank_is_within_bound() {
        const N: u64 = 100_000;
        const ERROR: f64 = 0.05;
        let items = scrambled_items(N);
        let mut sorted = items.clone();
        sorted.sort();
        for method in METHODS {
            let sketch = sketch_of(&method, ERROR, &items);
            assert!(sketch.cum_weight.is_some(), "{method:?} did not compact");
            assert_ranks_within_bound(&sketch, &sorted, ERROR);
        }
    }

    #[test]
    fn estimate_rank_is_within_bound_after_union() {
        const N: u64 = 100_000;
        const ERROR: f64 = 0.05;
        let items = scrambled_items(N);
        let mut sorted = items.clone();
        sorted.sort();
        let split = N / 4 / 3;
        let parts = [
            items.iter().copied().filter(|x| *x < split).collect_vec(),
            items.iter().copied().filter(|x| *x >= split).collect_vec(),
        ];
        // `DoubleReqSketch` halves have a weight factor of 2.
        for method in [
            ApproxQuantileMethod::KLL,
            ApproxQuantileMethod::DoubleReqSketch,
        ] {
            let sketch = FinalizedSketch::union(
                parts.iter().map(|p| sketch_of(&method, ERROR, p)).collect(),
            );
            assert_ranks_within_bound(&sketch, &sorted, ERROR);
        }
    }

    #[test]
    fn estimate_rank_inverts_estimate_at_rank() {
        const N: u64 = 100_000;
        let items = scrambled_items(N);
        for method in METHODS {
            let sketch = sketch_of(&method, 0.05, &items);
            for rank in (0..N).step_by(97) {
                let item = sketch.estimate_at_rank(rank).unwrap();
                let below = sketch.estimate_rank(item, false);
                let at_or_below = sketch.estimate_rank(item, true);
                assert!(
                    below <= rank + 1 && rank <= at_or_below,
                    "{method:?}: rank {rank} gave {item}, which has rank {below}..{at_or_below}"
                );
            }
        }
    }
}
