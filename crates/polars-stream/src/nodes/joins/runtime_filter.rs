//! What a hash join knows about a build-side key, published to the scans
//! below its probe side once the build is done: the key's range, which scans
//! use to skip batches by their statistics and to drop rows, and optionally a
//! bloom filter over the keys, which scans probe per row instead. Integer keys
//! in a small range get an exact bitset instead of a bloom filter.

use std::sync::Arc;

use num_traits::ToPrimitive;
use parking_lot::Mutex;
use polars_arrow::bitmap::BitmapBuilder;
use polars_core::prelude::*;
use polars_core::runtime::{ASYNC, RAYON};
use polars_core::{config, with_match_physical_integer_polars_type};
use polars_expr::hash_keys::{HashKeys, KeyEncoder};
use polars_io::predicates::{RuntimeRange, cast_bound};
use polars_ooc::{MemoryGrant, memory_manager};
use polars_plan::plans::options::{MAX_BUILD_PROBE_DISTINCT_RATIO, RuntimeFilter};
use polars_plan::plans::{PredicateExpr, TrivialPredicateExpr};
use polars_utils::bloom_filter::{AtomicSplitBlockBloom, SplitBlockBloom};
use polars_utils::cardinality_sketch::CardinalitySketch;
use polars_utils::relaxed_cell::RelaxedCell;
use rayon::prelude::*;

use super::key_bits::{KeyBits, is_dense_dtype};
use super::select_key_columns;
use crate::expression::StreamExpr;
use crate::morsel::Morsel;
use crate::nodes::ExecutionState;

/// Bits per key a bloom filter is sized for.
const BLOOM_BITS_PER_KEY: usize = 8;
/// A bloom filter with fewer bits per distinct key than this is not published.
const BLOOM_MIN_BITS_PER_KEY: usize = 4;
/// Smallest bloom filter that is built.
const BLOOM_MIN_BYTES: usize = 64 << 10;
/// Largest bloom filter that is published.
const BLOOM_MAX_BYTES: usize = 32 << 20;
/// Largest key range a bitset is built for.
const BITSET_MAX_BITS: u64 = 64 << 20;
/// Largest bitset that is built for a key range the plan knows.
const KNOWN_BITSET_MAX_BYTES: u64 = 128 << 20;
/// The share of the free memory grant pool such a bitset may take.
const KNOWN_BITSET_GRANT_FRACTION: f64 = 0.25;
/// Largest ratio of distinct build keys to distinct probe keys for which a bitset
/// is published. It is cheaper to probe than a bloom filter.
const MAX_BITSET_BUILD_PROBE_DISTINCT_RATIO: f64 = 0.8;
/// A bitset up to this size is taken even when a bloom filter would be smaller,
/// as it needs no hashing.
const BITSET_MIN_BYTES: usize = 1 << 20;
/// Build rows whose key hashes are kept, over all builders of one filter, so
/// the bloom filter can be sized from the keys seen. Past this, the builders
/// share one bloom filter of the size the plan estimated.
const BUFFERED_ROWS_BUDGET: usize = BLOOM_MAX_BYTES / size_of::<u64>();

/// The runtime filters of a join and how each is built. Published once, from
/// the side the plan named as build side. Builders come from `new_builders`
/// and hold one entry per filter, in the same order.
pub(super) struct RuntimeFilters {
    filters: Vec<(RuntimeFilter, KeyFilterSpec)>,
}

impl RuntimeFilters {
    /// `key_schema` holds the join keys by position; both sides have the same
    /// dtypes.
    pub(super) fn new(filters: Vec<RuntimeFilter>, key_schema: &Schema) -> Self {
        let filters = filters
            .into_iter()
            .map(|filter| {
                let spec = KeyFilterSpec::new(&filter, key_schema);
                (filter, spec)
            })
            .collect();
        Self { filters }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.filters.is_empty()
    }

    /// Whether the filters were published already.
    pub(super) fn is_set(&self) -> bool {
        self.filters.first().is_some_and(|(f, _)| f.pred.is_set())
    }

    pub(super) fn new_builders(&self) -> Vec<KeyFilterBuilder> {
        self.filters
            .iter()
            .map(|(_, spec)| KeyFilterBuilder::new(spec))
            .collect()
    }

    /// Add the key column of every filter to its builder.
    pub(super) fn extend(
        &self,
        keys: &DataFrame,
        builders: &mut [KeyFilterBuilder],
    ) -> PolarsResult<()> {
        assert_eq!(builders.len(), self.filters.len());
        for ((filter, _), builder) in self.filters.iter().zip(builders) {
            builder.extend(&keys.columns()[filter.key_idx])?;
        }
        Ok(())
    }

    /// Set every filter to the keys of a completely sampled side. The filter
    /// holds whichever side is built later, as no key of the other side outside
    /// it can match.
    pub(super) fn publish_from_sample(
        &self,
        morsels: &[Morsel],
        key_selectors: &[StreamExpr],
        state: &ExecutionState,
    ) -> PolarsResult<()> {
        // One set of builders per thread. They are made before the parallel work, as a thread that
        // waits for memory can run other jobs.
        let chunk_len = morsels.len().div_ceil(RAYON.current_num_threads()).max(1);
        let chunks: Vec<_> = morsels
            .chunks(chunk_len)
            .map(|chunk| (chunk, self.new_builders()))
            .collect();
        let locals = RAYON.install(|| {
            chunks
                .into_par_iter()
                .map(|(chunk, mut builders)| {
                    for morsel in chunk {
                        {
                            let df = morsel.df_blocking();
                            let keys =
                                ASYNC.block_on(select_key_columns(&df, key_selectors, state))?;
                            self.extend(&keys, &mut builders)?;
                        }
                        memory_manager().spill_blocking();
                    }
                    PolarsResult::Ok(builders)
                })
                .collect::<PolarsResult<Vec<_>>>()
        })?;
        self.publish_merged(locals);
        Ok(())
    }

    /// Set every filter to what the builders of every local build collected.
    pub(super) fn publish_merged(&self, locals: impl IntoIterator<Item = Vec<KeyFilterBuilder>>) {
        let mut per_filter: Vec<Vec<KeyFilterBuilder>> =
            self.filters.iter().map(|_| Vec::new()).collect();
        for local in locals {
            assert_eq!(local.len(), per_filter.len());
            for (builders, builder) in per_filter.iter_mut().zip(local) {
                builders.push(builder);
            }
        }
        for ((filter, spec), builders) in self.filters.iter().zip(per_filter) {
            let key_filter = KeyFilter::from_builders(spec, builders);
            if config::verbose() {
                eprintln!(
                    "publishing runtime filter for key {}: {key_filter:?}",
                    filter.key_idx
                );
            }
            filter.pred.set(Arc::new(key_filter));
        }
    }

    /// Free the keys of the filters, once their scans are read or the join stops.
    pub(super) fn release(&mut self) {
        for (filter, _) in self.filters.drain(..) {
            filter.pred.set(Arc::new(TrivialPredicateExpr));
        }
    }

    /// Set every filter not published yet to one that skips nothing.
    pub(super) fn publish_nothing(&self) {
        for (filter, _) in &self.filters {
            if !filter.pred.is_set() {
                filter.pred.set(Arc::new(TrivialPredicateExpr));
            }
        }
    }
}

/// How a join builds the filter of one key.
#[derive(Clone)]
struct KeyFilterSpec {
    dtype: DataType,
    /// Distinct keys the bloom filter is sized for; `None` gives the range only.
    bloom_keys: Option<usize>,
    /// The probe's distinct keys, when the plan could estimate them.
    probe_distinct: Option<usize>,
    /// Shared by the build and probe sides.
    random_state: PlRandomState,
    key_encoder: KeyEncoder,
    /// Integer keys, which can get a bitset.
    int_keys: bool,
    /// The range of the keys, when the plan knows it and probing a bitset of it
    /// reads no more memory at a time than a bloom filter. All builders then share
    /// that bitset.
    bitset_range: Option<(i64, i64)>,
    shared: Arc<SharedBloom>,
}

/// A bitset of keys with the memory granted for it, unless it is small.
struct GrantedBits {
    bits: KeyBits,
    _grant: Option<MemoryGrant>,
}

/// What all builders of one filter share.
#[derive(Default)]
struct SharedBloom {
    /// Build rows seen by all builders. It only grows.
    rows_seen: RelaxedCell<usize>,
    /// The bloom filter of the planned size, made by the first builder past
    /// `BUFFERED_ROWS_BUDGET` and filled by all of them. Taken when publishing.
    planned: Mutex<Option<Arc<AtomicSplitBlockBloom>>>,
    /// The bitset of the range the plan knows, made with the first builder, or
    /// `Some(None)` if its memory wasn't granted. Taken when publishing.
    bits: Mutex<Option<Option<Arc<GrantedBits>>>>,
}

fn key_encoder(name: PlSmallStr, dtype: DataType) -> KeyEncoder {
    KeyEncoder::new(Arc::new(Schema::from_iter([(name, dtype)])), false, &[])
}

impl KeyFilterSpec {
    fn new(filter: &RuntimeFilter, key_schema: &Schema) -> Self {
        let (name, dtype) = key_schema.get_at_index(filter.key_idx).unwrap();
        let dtype = dtype.clone();
        let int_keys = dtype.is_integer() && is_dense_dtype(&dtype);
        let bitset_range = filter
            .key_range
            .zip(filter.bloom_keys)
            .filter(|(range, bloom_keys)| {
                int_keys && Self::prefers_bitset(*range, *bloom_keys, filter.probe_span)
            })
            .map(|(range, _)| range);
        Self {
            key_encoder: key_encoder(name.clone(), dtype.clone()),
            int_keys,
            bitset_range,
            dtype,
            bloom_keys: filter.bloom_keys,
            probe_distinct: filter.probe_distinct,
            random_state: PlRandomState::default(),
            shared: Arc::default(),
        }
    }

    /// Whether a bitset of the keys in `range` beats a bloom filter for `bloom_keys`
    /// distinct keys: when it isn't too large, and the part that the rows of one row
    /// group read, whose keys span `probe_span` integers, is no larger than the bloom
    /// filter.
    fn prefers_bitset(range: (i64, i64), bloom_keys: usize, probe_span: Option<u64>) -> bool {
        let Some(width) = range_width(range) else {
            return false;
        };
        let bloom_bytes =
            SplitBlockBloom::size_for(Self::bloom_capacity(bloom_keys), BLOOM_BITS_PER_KEY);
        let touched = probe_span.map_or(width, |span| span.min(width));
        KeyBits::size_for(width) <= KNOWN_BITSET_MAX_BYTES
            && KeyBits::size_for(touched) <= bloom_bytes.max(BITSET_MIN_BYTES) as u64
    }

    /// The keys a bloom filter for `keys` distinct keys is sized for.
    fn bloom_capacity(keys: usize) -> usize {
        keys.max(BLOOM_MIN_BYTES * 8 / BLOOM_BITS_PER_KEY)
    }

    /// An empty bloom filter for `keys` distinct keys, or `None` when it would
    /// be larger than is published.
    fn bloom_for(keys: usize) -> Option<SplitBlockBloom> {
        let keys = Self::bloom_capacity(keys);
        (SplitBlockBloom::size_for(keys, BLOOM_BITS_PER_KEY) <= BLOOM_MAX_BYTES)
            .then(|| SplitBlockBloom::with_capacity(keys, BLOOM_BITS_PER_KEY))
    }

    /// The bloom filter of the size the plan estimated, which all builders
    /// share, or `None` when it would be larger than is published.
    fn planned_bloom(&self) -> Option<Arc<AtomicSplitBlockBloom>> {
        let mut planned = self.shared.planned.lock();
        if planned.is_none() {
            *planned = Self::bloom_for(self.bloom_keys?).map(|bloom| Arc::new(bloom.into()));
            if planned.is_some() && config::verbose() {
                eprintln!(
                    "runtime filter over {BUFFERED_ROWS_BUDGET} build rows, using the planned bloom filter size"
                );
            }
        }
        planned.clone()
    }

    /// The bitset all builders share, for the key range the plan knows. `None` if
    /// its memory isn't granted, for all builders alike.
    fn shared_bits(&self) -> Option<Arc<GrantedBits>> {
        let range = self.bitset_range?;
        let make = || {
            let width = range_width(range).unwrap();
            let bytes = KeyBits::size_for(width);
            let grant = MemoryGrant::take(bytes, KNOWN_BITSET_GRANT_FRACTION);
            (grant.bytes() >= bytes).then(|| {
                let _reservation = memory_manager().reserve_blocking(bytes);
                Arc::new(GrantedBits {
                    bits: KeyBits::new(range.0 as i128, width),
                    _grant: Some(grant),
                })
            })
        };
        self.shared.bits.lock().get_or_insert_with(make).clone()
    }

    fn hash_keys(&self, column: &Column) -> HashKeys {
        let df = column.clone().into_frame();
        self.key_encoder
            .hash_keys(&df, self.random_state.clone(), false)
    }
}

/// Collects the keys one builder sees for a `KeyFilter`.
pub(super) struct KeyFilterBuilder {
    range: KeyRange,
    /// The shared bitset, which takes the place of the bloom filter.
    bits: Option<Arc<GrantedBits>>,
    bloom: Option<BloomBuilder>,
}

struct BloomBuilder {
    spec: KeyFilterSpec,
    keys: BloomKeys,
    /// Every key hash seen while buffered, else those of the last batch.
    hashes: Vec<u64>,
    /// Every integer key seen while buffered, until their range is too wide
    /// for a bitset.
    values: Option<Vec<i64>>,
    sketch: CardinalitySketch,
}

enum BloomKeys {
    /// The key hashes are kept while the filter's build rows fit in
    /// `BUFFERED_ROWS_BUDGET`. The bloom filter is sized when publishing.
    Buffered,
    /// The shared bloom filter of the planned size, or `None` when that is too
    /// large.
    Planned(Option<Arc<AtomicSplitBlockBloom>>),
}

impl BloomBuilder {
    /// Move the buffered hashes into the shared bloom filter of the planned
    /// size.
    fn switch_to_planned(&mut self) {
        if matches!(self.keys, BloomKeys::Buffered) {
            let bloom = self.spec.planned_bloom();
            if let Some(bloom) = &bloom {
                bloom.insert_many(&self.hashes);
            }
            self.hashes = Vec::new();
            self.values = None;
            self.keys = BloomKeys::Planned(bloom);
        }
    }
}

impl KeyFilterBuilder {
    fn new(spec: &KeyFilterSpec) -> Self {
        let bits = spec.shared_bits();
        let bloom_keys = spec.bloom_keys.filter(|_| bits.is_none());
        Self {
            range: KeyRange::default(),
            bits,
            bloom: bloom_keys.map(|_| BloomBuilder {
                spec: spec.clone(),
                keys: BloomKeys::Buffered,
                hashes: Vec::new(),
                values: spec.int_keys.then(Vec::new),
                sketch: CardinalitySketch::new(),
            }),
        }
    }

    /// Add the non-null values of `column`.
    fn extend(&mut self, column: &Column) -> PolarsResult<()> {
        self.range.extend(column)?;
        if let Some(bits) = &self.bits {
            insert_column(&bits.bits, column);
        } else if let Some(b) = &mut self.bloom {
            let rows_seen = b.spec.shared.rows_seen.fetch_add(column.len()) + column.len();
            if rows_seen > BUFFERED_ROWS_BUDGET {
                b.switch_to_planned();
            }
            let bloom = match &b.keys {
                BloomKeys::Buffered => {
                    if let Some(values) = &mut b.values {
                        let too_wide = self.range.bounds.is_some()
                            && self.range.int_width().is_none_or(|w| w > BITSET_MAX_BITS);
                        if too_wide || !push_int_values(values, column) {
                            b.values = None;
                        }
                    }
                    None
                },
                BloomKeys::Planned(None) => return Ok(()),
                BloomKeys::Planned(Some(bloom)) => {
                    b.hashes.clear();
                    Some(bloom)
                },
            };
            b.hashes.reserve(column.len());
            b.spec.hash_keys(column).for_each_hash(|_, hash| {
                if let Some(hash) = hash {
                    b.hashes.push(hash);
                    b.sketch.insert(hash);
                }
            });
            if let Some(bloom) = bloom {
                bloom.insert_many(&b.hashes);
            }
        }
        Ok(())
    }
}

impl KeyFilter {
    /// The filter to publish from all builders of `spec`. The bloom filter is
    /// left out when it holds too many distinct keys for its size, or too large
    /// a share of the probe's distinct keys to be worth probing.
    fn from_builders(spec: &KeyFilterSpec, builders: Vec<KeyFilterBuilder>) -> Self {
        let mut range = KeyRange::default();
        let mut sketch = CardinalitySketch::new();
        let mut planned = false;
        let mut buffered = Vec::new();
        let mut values = Some(Vec::new());
        for builder in builders {
            range.merge(builder.range);
            if let Some(b) = builder.bloom {
                sketch.combine(&b.sketch);
                match b.keys {
                    BloomKeys::Buffered => {
                        buffered.push(b.hashes);
                        match (&mut values, b.values) {
                            (Some(all), Some(v)) => all.push(v),
                            _ => values = None,
                        }
                    },
                    BloomKeys::Planned(_) => planned = true,
                }
            }
        }
        // Taken whether it is published or not, so it is freed.
        let shared = spec.shared.planned.lock().take();
        if spec.bloom_keys.is_none() {
            return Self::range_only(range);
        }

        let is_weak = |distinct: usize, max_ratio: f64| {
            spec.probe_distinct
                .is_some_and(|probe| distinct as f64 > probe as f64 * max_ratio)
        };
        if let Some(known) = spec.bitset_range
            && let Some(bits) = spec.shared.bits.lock().take().flatten()
        {
            let bitset = Some(bits).filter(|bits| {
                let Some((min, max)) = range.int_bounds().filter(|_| range.is_within(known)) else {
                    return false;
                };
                let keys = bits.bits.count(min, max);
                !is_weak(keys as usize, MAX_BITSET_BUILD_PROBE_DISTINCT_RATIO)
                    && range.int_width().is_some_and(|width| keys < width)
            });
            return Self {
                range,
                bloom: None,
                bitset: bitset.map(|bits| KeyBitset {
                    dtype: spec.dtype.clone(),
                    bits,
                }),
            };
        }

        let distinct = sketch.estimate();
        let takes_bitset = !planned && !is_weak(distinct, MAX_BITSET_BUILD_PROBE_DISTINCT_RATIO);
        if let Some(values) = values.filter(|_| takes_bitset) {
            let max_bytes = SplitBlockBloom::size_for(
                KeyFilterSpec::bloom_capacity(distinct),
                BLOOM_BITS_PER_KEY,
            )
            .max(BITSET_MIN_BYTES);
            if let Some(bitset) = KeyBitset::new(&spec.dtype, &range, &values, max_bytes) {
                // The range alone is exact when every value in it is a key.
                let is_full = range.int_bounds().is_some_and(|(min, max)| {
                    range.int_width() == Some(bitset.bits.bits.count(min, max))
                });
                let bitset = (!is_full).then_some(bitset);
                return Self {
                    range,
                    bloom: None,
                    bitset,
                };
            }
        }
        let bloom = if is_weak(distinct, MAX_BUILD_PROBE_DISTINCT_RATIO) {
            None
        } else if planned {
            // Every builder holding it was dropped above, so no thread inserts
            // anymore.
            shared
                .and_then(|bloom| {
                    debug_assert_eq!(Arc::strong_count(&bloom), 1);
                    Arc::into_inner(bloom).map(AtomicSplitBlockBloom::into_inner)
                })
                .filter(|bloom| distinct.saturating_mul(BLOOM_MIN_BITS_PER_KEY) <= bloom.num_bits())
        } else {
            KeyFilterSpec::bloom_for(distinct)
        };
        let bloom = bloom.map(|mut bloom| {
            for hashes in &buffered {
                bloom.insert_many(hashes);
            }
            bloom
        });
        if bloom.is_none() && config::verbose() {
            eprintln!(
                "dropping bloom filter: {distinct} distinct build keys, {:?} distinct probe keys",
                spec.probe_distinct
            );
        }
        Self {
            range,
            bloom: bloom.map(|bloom| KeyBloom {
                spec: spec.clone(),
                bloom,
            }),
            bitset: None,
        }
    }

    fn range_only(range: KeyRange) -> Self {
        Self {
            range,
            bloom: None,
            bitset: None,
        }
    }
}

/// The range of one build key column and, when it pays, a bloom filter or a
/// bitset over its values.
#[derive(Clone, Debug)]
struct KeyFilter {
    range: KeyRange,
    bloom: Option<KeyBloom>,
    bitset: Option<KeyBitset>,
}

#[derive(Clone)]
struct KeyBloom {
    spec: KeyFilterSpec,
    bloom: SplitBlockBloom,
}

impl std::fmt::Debug for KeyBloom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bloom of {} bytes", self.bloom.size_bytes())
    }
}

impl PredicateExpr for KeyFilter {
    /// Whether each value may be a build key. Nulls never are. Without a bloom
    /// filter only the range is checked. A column of another dtype than the key
    /// hashes differently and is left alone.
    fn evaluate(&self, columns: &[Column]) -> PolarsResult<Option<Column>> {
        if let Some(bitset) = &self.bitset {
            return Ok(bitset.evaluate(&columns[0]));
        }
        let Some(KeyBloom { spec, bloom }) = &self.bloom else {
            return self.range.evaluate(columns);
        };
        let column = &columns[0];
        if column.dtype() != &spec.dtype {
            return Ok(None);
        }
        let mut mask = BitmapBuilder::with_capacity(column.len());
        spec.hash_keys(column).for_each_hash(|_, hash| {
            mask.push(hash.is_some_and(|hash| bloom.contains(hash)));
        });
        Ok(Some(
            BooleanChunked::from_bitmap(column.name().clone(), mask.freeze()).into_column(),
        ))
    }

    fn evaluate_stats(
        &self,
        min: &Column,
        max: &Column,
        null_count: &Column,
    ) -> PolarsResult<Option<Column>> {
        self.range.evaluate_stats(min, max, null_count)
    }

    fn runtime_range(&self) -> RuntimeRange {
        self.range.runtime_range()
    }

    fn filters_rows(&self) -> bool {
        self.bloom.is_some() || self.bitset.is_some() || self.range.filters_rows()
    }

    fn can_bypass(&self) -> bool {
        true
    }
}

/// The exact set of integer keys of `dtype`.
#[derive(Clone)]
struct KeyBitset {
    dtype: DataType,
    bits: Arc<GrantedBits>,
}

impl std::fmt::Debug for KeyBitset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "bitset of {} bytes", self.bits.bits.size_bytes())
    }
}

impl KeyBitset {
    /// The bitset of `values`, all within `range`, or `None` when the range
    /// does not fit in `max_bytes`.
    fn new(
        dtype: &DataType,
        range: &KeyRange,
        values: &[Vec<i64>],
        max_bytes: usize,
    ) -> Option<Self> {
        let (min, _) = range.int_bounds()?;
        let width = range.int_width()?;
        if width > BITSET_MAX_BITS || KeyBits::size_for(width) > max_bytes as u64 {
            return None;
        }
        let bits = KeyBits::new(min as i128, width);
        for values in values {
            bits.insert_values(values, None);
        }
        Some(Self {
            dtype: dtype.clone(),
            bits: Arc::new(GrantedBits { bits, _grant: None }),
        })
    }

    /// Whether each value is a key. Nulls never are. A column of another dtype
    /// than the keys is left alone.
    fn evaluate(&self, column: &Column) -> Option<Column> {
        if column.dtype() != &self.dtype {
            return None;
        }
        let s = column.as_materialized_series().to_physical_repr();
        let mut mask = BitmapBuilder::with_capacity(column.len());
        with_match_physical_integer_polars_type!(s.dtype(), |$T| {
            let ca: &ChunkedArray<$T> = s.as_ref().as_ref().as_ref();
            for arr in ca.downcast_iter() {
                self.bits.bits.extend_mask(&mut mask, arr.values().as_slice(), arr.validity());
            }
        });
        Some(BooleanChunked::from_bitmap(column.name().clone(), mask.freeze()).into_column())
    }
}

/// Inserts the non-null values of the integer `column`.
fn insert_column(bits: &KeyBits, column: &Column) {
    let s = column.as_materialized_series().to_physical_repr();
    with_match_physical_integer_polars_type!(s.dtype(), |$T| {
        let ca: &ChunkedArray<$T> = s.as_ref().as_ref().as_ref();
        for arr in ca.downcast_iter() {
            bits.insert_values(arr.values().as_slice(), arr.validity());
        }
    });
}

/// Number of integers in an inclusive range.
fn range_width((min, max): (i64, i64)) -> Option<u64> {
    u64::try_from(max as i128 - min as i128 + 1).ok()
}

/// Appends the non-null values of the integer `column`, or returns `false` when
/// one does not fit in an `i64`.
fn push_int_values(values: &mut Vec<i64>, column: &Column) -> bool {
    let s = column.as_materialized_series().to_physical_repr();
    with_match_physical_integer_polars_type!(s.dtype(), |$T| {
        let ca: &ChunkedArray<$T> = s.as_ref().as_ref().as_ref();
        values.reserve(ca.len() - ca.null_count());
        ca.iter().flatten().all(|v| v.to_i64().map(|v| values.push(v)).is_some())
    })
}

/// Min and max of one build key column. Empty until a non-null key is seen; an
/// empty range published after the build means nothing can match.
#[derive(Clone, Debug, Default)]
struct KeyRange {
    bounds: Option<(Scalar, Scalar)>,
}

impl KeyRange {
    fn int_bounds(&self) -> Option<(i64, i64)> {
        let (lo, hi) = self.bounds.as_ref()?;
        Some((lo.value().extract::<i64>()?, hi.value().extract::<i64>()?))
    }

    /// Number of integers in the range, if its bounds fit in an `i64`.
    fn int_width(&self) -> Option<u64> {
        range_width(self.int_bounds()?)
    }

    /// Whether every key lies in the inclusive range `known`.
    fn is_within(&self, known: (i64, i64)) -> bool {
        self.int_bounds()
            .is_some_and(|(min, max)| known.0 <= min && max <= known.1)
    }

    /// Widen the range to cover the non-null values of `column`.
    fn extend(&mut self, column: &Column) -> PolarsResult<()> {
        let min = column.min_reduce()?;
        let max = column.max_reduce()?;
        if !min.is_null() && !max.is_null() {
            self.merge(Self {
                bounds: Some((min, max)),
            });
        }
        Ok(())
    }

    /// Widen the range to cover `other`.
    fn merge(&mut self, other: Self) {
        let Some((min, max)) = other.bounds else {
            return;
        };
        match &mut self.bounds {
            None => self.bounds = Some((min, max)),
            Some((lo, hi)) => {
                if min.value() < lo.value() {
                    *lo = min;
                }
                if max.value() > hi.value() {
                    *hi = max;
                }
            },
        }
    }
}

/// The bounds as length-one series of `dtype`, or `None` when a bound does not
/// survive the cast, in which case the range says nothing.
fn bounds_for(bounds: &(Scalar, Scalar), dtype: &DataType) -> Option<(Series, Series)> {
    let lo = cast_bound(&bounds.0, dtype)?;
    let hi = cast_bound(&bounds.1, dtype)?;
    Some((
        lo.into_series(PlSmallStr::EMPTY),
        hi.into_series(PlSmallStr::EMPTY),
    ))
}

impl PredicateExpr for KeyRange {
    /// Whether each value lies in the range. Nulls never do.
    fn evaluate(&self, columns: &[Column]) -> PolarsResult<Option<Column>> {
        let Some(bounds) = &self.bounds else {
            return Ok(None);
        };
        let column = columns[0].as_materialized_series();
        let Some((lo, hi)) = bounds_for(bounds, column.dtype()) else {
            return Ok(None);
        };
        let mask = (column.gt_eq(&lo)? & column.lt_eq(&hi)?).fill_null_with_values(false)?;
        Ok(Some(mask.into_column()))
    }

    fn evaluate_stats(
        &self,
        min: &Column,
        max: &Column,
        _null_count: &Column,
    ) -> PolarsResult<Option<Column>> {
        let Some(bounds) = &self.bounds else {
            return Ok(Some(Column::new_scalar(
                min.name().clone(),
                Scalar::from(true),
                min.len(),
            )));
        };
        let min = min.as_materialized_series();
        let max = max.as_materialized_series();
        let Some((lo, hi)) = bounds_for(bounds, min.dtype()) else {
            return Ok(None);
        };
        // A batch is skipped when it lies entirely below or above the range. An
        // unknown statistic is null and settles nothing.
        let skip = max.lt(&lo)? | min.gt(&hi)?;
        Ok(Some(skip.fill_null_with_values(false)?.into_column()))
    }

    fn runtime_range(&self) -> RuntimeRange {
        match &self.bounds {
            None => RuntimeRange::Empty,
            Some((lo, hi)) => RuntimeRange::Range {
                lo: Some(lo.clone()),
                hi: Some(hi.clone()),
                nulls_match: false,
            },
        }
    }

    fn filters_rows(&self) -> bool {
        self.bounds.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A spec whose builders keep hashes for `rows_left` more rows.
    fn spec(bloom_keys: usize, rows_left: usize) -> KeyFilterSpec {
        spec_with_hashes(bloom_keys, rows_left, PlRandomState::default())
    }

    /// A spec with its own row count, hashing like every other spec given
    /// `random_state`, so their filters can be compared bit for bit.
    fn spec_with_hashes(
        bloom_keys: usize,
        rows_left: usize,
        random_state: PlRandomState,
    ) -> KeyFilterSpec {
        KeyFilterSpec {
            dtype: DataType::Int64,
            key_encoder: key_encoder("k".into(), DataType::Int64),
            bloom_keys: Some(bloom_keys),
            probe_distinct: None,
            random_state,
            int_keys: false,
            bitset_range: None,
            shared: Arc::new(SharedBloom {
                rows_seen: RelaxedCell::from(BUFFERED_ROWS_BUDGET - rows_left),
                planned: Mutex::default(),
                bits: Mutex::default(),
            }),
        }
    }

    fn keys(range: std::ops::Range<i64>) -> Column {
        Column::new("k".into(), range.collect::<Vec<_>>())
    }

    /// A builder of `spec` that saw the keys of `range` in one batch.
    fn built(spec: &KeyFilterSpec, range: std::ops::Range<i64>) -> KeyFilterBuilder {
        let mut builder = KeyFilterBuilder::new(spec);
        builder.extend(&keys(range)).unwrap();
        builder
    }

    fn planned_bloom(builder: &KeyFilterBuilder) -> Option<&Arc<AtomicSplitBlockBloom>> {
        match &builder.bloom.as_ref().unwrap().keys {
            BloomKeys::Planned(bloom) => bloom.as_ref(),
            BloomKeys::Buffered => None,
        }
    }

    fn is_buffered(builder: &KeyFilterBuilder) -> bool {
        matches!(builder.bloom.as_ref().unwrap().keys, BloomKeys::Buffered)
    }

    /// The bloom filter's size and which of `probe` it may contain.
    fn published(
        spec: &KeyFilterSpec,
        builders: Vec<KeyFilterBuilder>,
        probe: &Column,
    ) -> Option<(usize, Vec<bool>)> {
        let filter = KeyFilter::from_builders(spec, builders);
        let size = filter.bloom.as_ref()?.bloom.size_bytes();
        let mask = filter
            .evaluate(std::slice::from_ref(probe))
            .unwrap()
            .unwrap();
        let mask = mask.bool().unwrap().iter().map(|m| m.unwrap()).collect();
        Some((size, mask))
    }

    #[test]
    fn buffered_bloom_is_sized_from_the_keys_seen() {
        // Planned for 1000 keys, but 1M arrive.
        let spec = spec(1000, BUFFERED_ROWS_BUDGET);
        let builder = built(&spec, 0..1_000_000);
        assert!(is_buffered(&builder));

        let (size, mask) = published(&spec, vec![builder], &keys(0..1_000_000)).unwrap();
        assert!(size * 8 >= 1_000_000 * BLOOM_MIN_BITS_PER_KEY);
        assert!(mask.iter().all(|m| *m));
    }

    #[test]
    fn planned_bloom_past_the_budget() {
        let filled = spec(1000, 10_000);
        let mut builder = built(&filled, 0..5_000);
        assert!(is_buffered(&builder));
        builder.extend(&keys(5_000..10_001)).unwrap();
        assert!(!is_buffered(&builder));

        // The planned size holds these keys, so it is published.
        let (size, mask) = published(&filled, vec![builder], &keys(0..10_001)).unwrap();
        assert_eq!(size, BLOOM_MIN_BYTES);
        assert!(mask.iter().all(|m| *m));

        // Too many keys for the planned size, so it is dropped.
        let overloaded = spec(1000, 10_000);
        let builder = built(&overloaded, 0..1_000_000);
        assert!(published(&overloaded, vec![builder], &keys(0..10)).is_none());
    }

    #[test]
    fn budget_and_bloom_are_shared_by_all_builders() {
        let spec = spec(1000, 1000);
        let mut a = built(&spec, 0..600);
        let b = built(&spec, 600..1200);
        assert!(is_buffered(&a));
        assert!(!is_buffered(&b));
        // `a` goes over on its next batch, however small, into the same bloom
        // filter.
        a.extend(&keys(1200..1201)).unwrap();
        assert!(Arc::ptr_eq(
            planned_bloom(&a).unwrap(),
            planned_bloom(&b).unwrap()
        ));
    }

    #[test]
    fn skew_under_the_budget_stays_buffered() {
        let probe = keys(0..20_000);
        let random_state = PlRandomState::default();
        let build = |splits: &[std::ops::Range<i64>]| {
            let spec = spec_with_hashes(10, 100_000, random_state.clone());
            let builders = splits
                .iter()
                .map(|range| built(&spec, range.clone()))
                .collect::<Vec<_>>();
            assert!(builders.iter().all(is_buffered));
            published(&spec, builders, &probe).unwrap()
        };
        let skewed = build(&[0..90_000, 90_000..95_000, 95_000..100_000]);
        let even = build(&[0..33_000, 33_000..66_000, 66_000..100_000]);
        assert_eq!(skewed, even);
    }

    #[test]
    fn split_over_builders_does_not_matter() {
        let probe = keys(0..40_000);
        let random_state = PlRandomState::default();
        let spec = || spec_with_hashes(1000, 5_000, random_state.clone());

        // All keys in one builder, which goes over the budget halfway.
        let one = spec();
        let mut builder = built(&one, 0..4_000);
        builder.extend(&keys(4_000..8_000)).unwrap();
        let expected = published(&one, vec![builder], &probe).unwrap();
        assert!(expected.1[..8_000].iter().all(|m| *m));

        // Two builders, one of which stays buffered, in either order.
        for buffered_first in [true, false] {
            let two = spec();
            let buffered = built(&two, 0..4_000);
            let planned = built(&two, 4_000..8_000);
            assert!(is_buffered(&buffered));
            assert!(!is_buffered(&planned));
            let builders = if buffered_first {
                vec![buffered, planned]
            } else {
                vec![planned, buffered]
            };
            assert_eq!(expected, published(&two, builders, &probe).unwrap());
        }
    }

    /// A spec for integer keys of `dtype`, which can get a bitset.
    fn int_spec(dtype: DataType, rows_left: usize) -> KeyFilterSpec {
        KeyFilterSpec {
            key_encoder: key_encoder("k".into(), dtype.clone()),
            dtype,
            int_keys: true,
            ..spec(1000, rows_left)
        }
    }

    fn mask(filter: &KeyFilter, probe: &Column) -> Vec<bool> {
        let mask = filter
            .evaluate(std::slice::from_ref(probe))
            .unwrap()
            .unwrap();
        mask.bool().unwrap().iter().map(|m| m.unwrap()).collect()
    }

    #[test]
    fn dense_keys_publish_the_range_only() {
        let spec = int_spec(DataType::Int64, BUFFERED_ROWS_BUDGET);
        let filter = KeyFilter::from_builders(&spec, vec![built(&spec, 0..1000)]);
        assert!(filter.bloom.is_none() && filter.bitset.is_none());
        let mask = mask(&filter, &keys(-5..1005));
        assert!(
            mask.iter()
                .enumerate()
                .all(|(i, m)| *m == (5..1005).contains(&i))
        );
    }

    #[test]
    fn sparse_keys_in_a_small_range_get_a_bitset() {
        let spec = int_spec(DataType::Int32, BUFFERED_ROWS_BUDGET);
        let build = |values: Vec<Option<i32>>| {
            let mut builder = KeyFilterBuilder::new(&spec);
            builder.extend(&Column::new("k".into(), values)).unwrap();
            builder
        };
        // A batch of only nulls, in a builder of its own and before other keys.
        let mut nulls_first = build(vec![None]);
        nulls_first
            .extend(&Column::new(
                "k".into(),
                (500..1000)
                    .map(|v| Some(v * 3))
                    .chain([None])
                    .collect::<Vec<_>>(),
            ))
            .unwrap();
        let builders = vec![
            build((0..500).map(|v| Some(v * 3)).collect()),
            build(vec![None, None]),
            nulls_first,
        ];
        let filter = KeyFilter::from_builders(&spec, builders);
        assert!(filter.bloom.is_none() && filter.bitset.is_some());

        let probe: Vec<Option<i32>> = (-10..3010).map(Some).chain([None]).collect();
        let expected: Vec<bool> = probe
            .iter()
            .map(|v| v.is_some_and(|v| v % 3 == 0 && (0..3000).contains(&v)))
            .collect();
        assert_eq!(mask(&filter, &Column::new("k".into(), probe)), expected);
        // Another dtype is left alone.
        assert!(filter.evaluate(&[keys(0..10)]).unwrap().is_none());
    }

    #[test]
    fn wide_or_large_builds_keep_the_bloom_filter() {
        let spread = |range: std::ops::Range<i64>| {
            Column::new("k".into(), range.map(|v| v << 30).collect::<Vec<_>>())
        };
        let spec = int_spec(DataType::Int64, BUFFERED_ROWS_BUDGET);
        let mut builder = KeyFilterBuilder::new(&spec);
        builder.extend(&spread(0..1000)).unwrap();
        let filter = KeyFilter::from_builders(&spec, vec![builder]);
        assert!(filter.bloom.is_some() && filter.bitset.is_none());
        assert!(mask(&filter, &spread(0..1000)).iter().all(|m| *m));

        // Past the budget the keys are not kept, so even dense keys get a bloom.
        let spec = int_spec(DataType::Int64, 100);
        let filter = KeyFilter::from_builders(&spec, vec![built(&spec, 0..1000)]);
        assert!(filter.bloom.is_some() && filter.bitset.is_none());
    }

    #[test]
    fn bitset_masks_sliced_chunks() {
        let spec = int_spec(DataType::Int64, BUFFERED_ROWS_BUDGET);
        let build = Column::new("k".into(), (0..100).map(|v| v * 7).collect::<Vec<i64>>());
        let mut builder = KeyFilterBuilder::new(&spec);
        builder.extend(&build).unwrap();
        let filter = KeyFilter::from_builders(&spec, vec![builder]);
        assert!(filter.bitset.is_some());

        let values = |range: std::ops::Range<i64>| -> Vec<Option<i64>> {
            range.map(|v| (v % 5 != 0).then_some(v)).collect()
        };
        let mut probe = Series::new("k".into(), values(-20..400));
        probe
            .append(&Series::new("k".into(), values(400..800)))
            .unwrap();
        let probe = probe.slice(3..793);
        assert_eq!(probe.chunks().len(), 2);
        let expected: Vec<bool> = probe
            .i64()
            .unwrap()
            .iter()
            .map(|v| v.is_some_and(|v| v % 7 == 0 && (0..700).contains(&v)))
            .collect();
        assert_eq!(mask(&filter, &probe.into_column()), expected);
    }

    #[test]
    fn keys_beyond_a_bitset_keep_the_bloom_filter() {
        // The full i64 range, and u64 keys past it.
        let i64_keys = Column::new("k".into(), [i64::MIN, 0, i64::MAX]);
        let u64_keys = Column::new("k".into(), [0, u64::MAX - 1, u64::MAX]);
        for (dtype, keys) in [(DataType::Int64, i64_keys), (DataType::UInt64, u64_keys)] {
            let spec = int_spec(dtype, BUFFERED_ROWS_BUDGET);
            let mut builder = KeyFilterBuilder::new(&spec);
            builder.extend(&keys).unwrap();
            let filter = KeyFilter::from_builders(&spec, vec![builder]);
            assert!(filter.bloom.is_some() && filter.bitset.is_none());
            assert!(mask(&filter, &keys).iter().all(|m| *m));
        }
    }

    #[test]
    fn a_planned_builder_keeps_the_bloom_filter() {
        // One builder stays buffered with its keys, the other goes over the
        // budget: the keys the latter saw are not kept.
        let spec = int_spec(DataType::Int64, 1000);
        let buffered = built(&spec, 0..600);
        let planned = built(&spec, 600..1200);
        assert!(is_buffered(&buffered) && !is_buffered(&planned));
        let filter = KeyFilter::from_builders(&spec, vec![buffered, planned]);
        assert!(filter.bloom.is_some() && filter.bitset.is_none());
        assert!(mask(&filter, &keys(0..1200)).iter().all(|m| *m));
    }

    #[test]
    fn known_ranges_get_a_bitset_when_probes_stay_close() {
        let takes = |range, span| KeyFilterSpec::prefers_bitset(range, 5_000_000, span);
        // No larger than the bloom filter, whatever the order of the probe keys.
        assert!(takes((-1000, 1000), None));
        // Larger, which pays only for probe keys that are clustered.
        let wide = (0, 600_000_000);
        assert!(!takes(wide, None));
        assert!(!takes(wide, Some(600_000_000)));
        assert!(takes(wide, Some(4_000_000)));
        // Too large.
        assert!(!takes((0, 1 << 40), Some(1000)));
        assert!(!takes((i64::MIN, i64::MAX), Some(1000)));
    }

    /// A spec for keys the plan knows the range of.
    fn known_spec(range: (i64, i64)) -> KeyFilterSpec {
        KeyFilterSpec {
            bitset_range: Some(range),
            ..int_spec(DataType::Int64, BUFFERED_ROWS_BUDGET)
        }
    }

    #[test]
    fn builders_share_the_bitset_of_a_known_range() {
        let build = |spec: &KeyFilterSpec, values: Vec<Option<i64>>| {
            let mut builder = KeyFilterBuilder::new(spec);
            builder.extend(&Column::new("k".into(), values)).unwrap();
            builder
        };
        let spec = known_spec((-100, 5000));
        let builders = vec![
            build(&spec, (0..500).map(|v| Some(v * 3)).collect()),
            build(&spec, vec![None, Some(-100), None]),
        ];
        assert!(builders.iter().all(|b| b.bloom.is_none()));
        let filter = KeyFilter::from_builders(&spec, builders);
        assert!(filter.bitset.is_some());
        let probe: Vec<Option<i64>> = (-200..6000).map(Some).chain([None]).collect();
        let expected: Vec<bool> = probe
            .iter()
            .map(|v| v.is_some_and(|v| v == -100 || (v % 3 == 0 && (0..1500).contains(&v))))
            .collect();
        assert_eq!(mask(&filter, &Column::new("k".into(), probe)), expected);

        // Every value of the range the keys span is a key.
        let spec = known_spec((-100, 5000));
        let filter = KeyFilter::from_builders(&spec, vec![built(&spec, 0..1000)]);
        assert!(filter.bitset.is_none() && filter.bloom.is_none());

        // Keys in a few words in the middle of a wide range.
        let spec = known_spec((-(1 << 24), 1 << 24));
        let filter = KeyFilter::from_builders(&spec, vec![built(&spec, 1000..1200)]);
        assert!(filter.bitset.is_none() && filter.bloom.is_none());
        let spec = known_spec((-(1 << 24), 1 << 24));
        let builder = build(&spec, vec![Some(-70), Some(63), Some(130)]);
        let filter = KeyFilter::from_builders(&spec, vec![builder]);
        assert_eq!(mask(&filter, &keys(62..65)), [false, true, false]);

        // A key out of the known range leaves only the range of the keys.
        let spec = known_spec((0, 100));
        let builder = build(&spec, vec![Some(1), Some(900)]);
        let filter = KeyFilter::from_builders(&spec, vec![builder]);
        assert!(filter.bitset.is_none() && filter.bloom.is_none());
        assert_eq!(mask(&filter, &keys(899..902)), [true, true, false]);

        // No keys at all match nothing.
        let spec = known_spec((0, 100));
        let filter = KeyFilter::from_builders(&spec, vec![build(&spec, vec![None])]);
        assert!(filter.bitset.is_none() && matches!(filter.runtime_range(), RuntimeRange::Empty));
    }

    #[test]
    fn no_builders_publish_an_empty_filter() {
        let spec = spec(1000, BUFFERED_ROWS_BUDGET);
        let (_, mask) = published(&spec, Vec::new(), &keys(0..1000)).unwrap();
        assert!(mask.iter().all(|m| !*m));
    }
}
