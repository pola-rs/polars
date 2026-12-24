use std::collections::BTreeMap;
use std::ops::{Range, RangeBounds};
use std::sync::Arc;

use polars_core::frame::DataFrame;
use polars_core::prelude::*;
use polars_core::runtime::ASYNC;
use polars_core::schema::Schema;
use polars_core::series::Series;
use polars_expr::hash_keys::KeyEncoder;
use polars_ooc::{ParameterFreeSpillContext, RandomSpillContext, SpillFrame};
use polars_utils::IdxSize;
use polars_utils::aliases::PlRandomState;
use polars_utils::cardinality_sketch::CardinalitySketch;
use polars_utils::min_hash_sketch::MinHashSketch;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::range::check_range;

use super::{fold_sample, select_key_columns};
use crate::expression::StreamExpr;
use crate::morsel::Morsel;
use crate::nodes::ExecutionState;
use crate::pipe::PortReceiver;

#[cfg(any(feature = "asof_join", feature = "iejoin"))]
#[derive(Debug)]
pub(super) struct JoinPayload {
    pub schema: Arc<Schema>,
    indices: Vec<usize>,
}

#[cfg(any(feature = "asof_join", feature = "iejoin"))]
impl JoinPayload {
    /// Resolve suffixes before pruning either side's payload. The skipped columns
    /// are matching inputs that would have been omitted even without the drop.
    pub fn for_join(
        left: &Schema,
        right: &Schema,
        output: &Schema,
        suffix: &str,
        skip_left: impl Fn(&PlSmallStr) -> bool,
        skip_right: impl Fn(&PlSmallStr) -> bool,
    ) -> (Self, Self) {
        let build = |selected: Vec<(usize, PlSmallStr)>| {
            let (indices, names): (Vec<_>, Vec<_>) = selected.into_iter().unzip();
            Self {
                schema: Arc::new(output.try_project(names.iter()).unwrap()),
                indices,
            }
        };
        let left_payload = build(
            left.iter_names()
                .enumerate()
                .filter(|(_, name)| !skip_left(name) && output.contains(name))
                .map(|(idx, name)| (idx, name.clone()))
                .collect(),
        );
        let right_payload = build(
            right
                .iter_names()
                .enumerate()
                .filter(|(_, name)| !skip_right(name))
                .filter_map(|(idx, name)| {
                    let output_name = if left.contains(name) && !skip_left(name) {
                        polars_utils::format_pl_smallstr!("{name}{suffix}")
                    } else {
                        name.clone()
                    };
                    output.contains(&output_name).then_some((idx, output_name))
                })
                .collect(),
        );
        debug_assert!(
            left_payload
                .schema
                .iter_names()
                .chain(right_payload.schema.iter_names())
                .eq(output.iter_names())
        );
        (left_payload, right_payload)
    }

    pub fn select(&self, df: &DataFrame) -> DataFrame {
        let columns = self
            .indices
            .iter()
            .zip(self.schema.iter_names())
            .map(|(&idx, name)| {
                let mut column = df.columns()[idx].clone();
                if column.name() != name {
                    column.rename(name.clone());
                }
                column
            })
            .collect();
        // SAFETY: These are distinct output names and all columns have the input height.
        unsafe { DataFrame::new_unchecked(df.height(), columns) }
    }
}

#[derive(Clone, Debug)]
pub(super) struct SpillFrameSearchBuffer {
    schema: Arc<Schema>,
    // Use Arc<_> to prevent unspilling the SpillFrames when splitting the DFSB.
    sfs_at_offsets: BTreeMap<usize, Arc<SpillFrame>>,
    spill_ctx: RandomSpillContext,
    total_rows: usize,
    skip_rows: usize,
    frozen: bool,
}

impl SpillFrameSearchBuffer {
    pub(super) fn empty_with_schema(schema: Arc<Schema>, spill_ctx: RandomSpillContext) -> Self {
        SpillFrameSearchBuffer {
            schema,
            sfs_at_offsets: BTreeMap::new(),
            spill_ctx,
            total_rows: 0,
            skip_rows: 0,
            frozen: false,
        }
    }

    pub(super) fn empty_clone(&self) -> Self {
        Self::empty_with_schema(self.schema.clone(), self.spill_ctx.clone())
    }

    pub(super) fn height(&self) -> usize {
        self.total_rows
    }

    /// Get the offset of the first live row in `sfs_at_offsets` coordinates.
    fn live_start(&self) -> usize {
        let first_offset = match self.sfs_at_offsets.first_key_value() {
            Some((offset, _)) => *offset,
            None => 0,
        };
        first_offset + self.skip_rows
    }

    fn spillframe_at(&self, row_index: usize) -> (&Arc<SpillFrame>, usize) {
        debug_assert!(row_index < self.total_rows);
        let buf_index = self.live_start() + row_index;
        let (frame_offset, frame) = self.sfs_at_offsets.range(..=buf_index).next_back().unwrap();
        (frame, buf_index - frame_offset)
    }

    /// Get the `row_index`th value from the `column`.
    ///
    /// SAFETY: Caller must ensure that `row_index` is within bounds.
    pub(super) async unsafe fn get_unchecked(
        &self,
        column: &str,
        row_index: usize,
    ) -> AnyValue<'static> {
        unsafe { self.get_bypass_validity(column, row_index, false).await }
    }

    /// Get the `row_index`th value from the `column` potentially bypassing its
    /// validity bitmap.
    ///
    /// SAFETY: Caller must ensure that `row_index` is within bounds.
    pub(super) async unsafe fn get_bypass_validity(
        &self,
        column: &str,
        row_index: usize,
        bypass_validity: bool,
    ) -> AnyValue<'static> {
        let (frame, frame_index) = self.spillframe_at(row_index);
        let df = frame.get().await;
        let series = df.column(column).unwrap().as_materialized_series();
        unsafe { series_get_bypass_validity(series, frame_index, bypass_validity) }.into_static()
    }

    pub(super) async fn push_sf(&mut self, sf: SpillFrame) {
        assert!(!self.frozen);
        let added_rows = sf.height();
        if added_rows == 0 {
            return;
        }
        let offset = match self.sfs_at_offsets.last_key_value() {
            Some((last_key, last_sf)) => last_key + last_sf.height(),
            None => 0,
        };
        self.spill_ctx.register(&sf).await;
        self.sfs_at_offsets.insert(offset, Arc::new(sf));
        self.total_rows += added_rows;
    }

    pub(super) fn split_at(&mut self, mut at: usize) -> Self {
        at = at.clamp(0, self.total_rows);
        let top = self.slice(0, at);
        self.skip_rows += at;
        self.total_rows -= at;
        self.gc();
        top
    }

    /// Returns a frozen buffer that only holds the frames covering the given rows.
    pub(super) fn slice(&self, offset: usize, len: usize) -> Self {
        let offset = offset.min(self.total_rows);
        let len = len.min(self.total_rows - offset);
        let mut sfs_at_offsets = BTreeMap::new();
        let mut skip_rows = 0;
        if len > 0 {
            let start = self.live_start() + offset;
            let first_offset = *self.sfs_at_offsets.range(..=start).next_back().unwrap().0;
            sfs_at_offsets.extend(
                self.sfs_at_offsets
                    .range(first_offset..start + len)
                    .map(|(offset, frame)| (*offset, frame.clone())),
            );
            skip_rows = start - first_offset;
        }
        SpillFrameSearchBuffer {
            schema: self.schema.clone(),
            sfs_at_offsets,
            spill_ctx: self.spill_ctx.clone(),
            total_rows: len,
            skip_rows,
            frozen: true,
        }
    }

    pub(super) async fn into_df(self) -> DataFrame {
        let mut acc = DataFrame::empty_with_schema(&self.schema);
        if self.total_rows == 0 {
            return acc;
        }

        let live_start = self.live_start();
        let live_end = live_start + self.total_rows;
        let first_offset = *self
            .sfs_at_offsets
            .range(..=live_start)
            .next_back()
            .unwrap()
            .0;
        for (_, frame) in self.sfs_at_offsets.range(first_offset..live_end) {
            acc.vstack_mut(&*frame.get().await).unwrap();
        }
        acc.slice((live_start - first_offset, self.total_rows))
    }

    fn gc(&mut self) {
        while let Some((_, frame)) = self.sfs_at_offsets.first_key_value()
            && self.skip_rows >= frame.height()
        {
            let (_, gc_frame) = self.sfs_at_offsets.pop_first().unwrap();
            self.skip_rows -= gc_frame.height();
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        self.total_rows == 0
    }

    /// Find the index of the first item in the buffer that satisfies `predicate`,
    /// assuming it is first always false and then always true.
    pub(super) async fn binary_search<P, R>(
        &self,
        predicate: P,
        key_col_name: &str,
        range: R,
    ) -> usize
    where
        P: Fn(&AnyValue<'_>) -> bool,
        R: RangeBounds<usize>,
    {
        self.binary_search_binary_offset_bypass_validity(predicate, key_col_name, range, false)
            .await
    }

    /// Find the index of the first item in the buffer that satisfies `predicate`,
    /// assuming it is first always false and then always true.
    pub(super) async fn binary_search_binary_offset_bypass_validity<P, R>(
        &self,
        predicate: P,
        key_col_name: &str,
        range: R,
        binary_offset_bypass_validity: bool,
    ) -> usize
    where
        P: Fn(&AnyValue<'_>) -> bool,
        R: RangeBounds<usize>,
    {
        let Range {
            start: mut lower,
            end: mut upper,
        } = check_range(range, ..self.height());
        while lower < upper {
            let mid = (lower + upper) / 2;
            let (frame, frame_index) = self.spillframe_at(mid);
            let df = frame.get().await;
            let series = df.column(key_col_name).unwrap().as_materialized_series();
            let mid_val = unsafe {
                series_get_bypass_validity(series, frame_index, binary_offset_bypass_validity)
            };
            if predicate(&mid_val) {
                upper = mid;
            } else {
                lower = mid + 1;
            }
        }
        lower
    }

    pub(super) async fn stop_and_buffer_from_pipe(&mut self, port: Option<&mut PortReceiver>) {
        for sf in stop_and_take_pipe_contents(port).await {
            self.push_sf(sf).await;
        }
    }
}

/// Tell the sender to this port to stop, and take everything that is still in the pipe.
pub(super) async fn stop_and_take_pipe_contents(
    port: Option<&mut PortReceiver>,
) -> Vec<SpillFrame> {
    let mut frames = Vec::new();
    let Some(port) = port else {
        return frames;
    };

    while let Ok(morsel) = port.recv().await {
        morsel.source_token().stop();
        let (sf, _, _, _) = morsel.into_inner();
        frames.push(sf);
    }
    frames
}

/// Get value from series bypassing the validity bitmap.
///
/// SAFETY: Caller must ensure that `index` is within bounds of `s`.
unsafe fn series_get_bypass_validity<'a>(
    s: &'a Series,
    index: usize,
    binary_offset_bypass_validity: bool,
) -> AnyValue<'a> {
    debug_assert!(index < s.len());
    if binary_offset_bypass_validity {
        let arr = s.binary_offset().unwrap();
        unsafe { arr.get_any_value_bypass_validity(index) }
    } else {
        unsafe { s.get_unchecked(index) }
    }
}

/// Bytes a hash table takes per key on top of the key itself.
const KEY_SLOT_OVERHEAD: f64 = 16.0;

/// Bytes retained by a table of `keys` distinct keys of `key_width` bytes, keeping `rows` rows
/// of `row_width` bytes.
pub fn table_bytes(keys: f64, key_width: f64, rows: f64, row_width: f64) -> f64 {
    keys * (key_width + KEY_SLOT_OVERHEAD) + rows * (row_width + size_of::<IdxSize>() as f64)
}

/// The number of keys a table reserves room for: a quarter more than estimated.
pub fn reserved_keys(estimated_keys: usize) -> usize {
    estimated_keys * 5 / 4
}

/// Bytes allocated by a hashbrown table with room for `capacity` slots of `slot_bytes` bytes: at
/// most 7/8 of its slots are used, their number is a power of two, and each has a control byte.
pub fn hash_table_alloc_bytes(capacity: usize, slot_bytes: usize) -> usize {
    if capacity == 0 {
        return 0;
    }
    (capacity * 8 / 7).next_power_of_two() * (slot_bytes + 1)
}

/// A side with at least this key ratio is taken to have unique keys, allowing
/// for some duplicates.
pub(super) const UNIQUE_KEY_RATIO: f64 = 0.9;

/// A side with at most this key ratio is taken as referencing a side with
/// unique keys.
pub(super) const REF_KEY_RATIO: f64 = 0.55;

/// Extra weight against building a side referencing a side with unique keys.
/// Referencing sides tend to keep growing and a prefix under-counts their
/// repeats.
pub(super) const UNIQUE_BUILD_MARGIN: f64 = 8.0;

/// How much smaller the left side's score must be for it to be built.
/// This is used to make noisy near-50/50 decisions more stable.
pub(super) const LEFT_BUILD_MARGIN: f64 = 1.1;

/// Statistics of one join side's sample, used to estimate the bytes its build
/// keeps.
pub struct JoinSampleStats {
    /// Distinct keys, as a fraction of the rows.
    pub key_ratio: f64,
    /// Like `key_ratio`, but weighting each distinct key equally. Exact for
    /// unique keys, but over-estimates when a few keys hold many rows. `None`
    /// if not requested or there were no non-null keys.
    pub min_hash_key_ratio: Option<f64>,
    /// Like `key_ratio`, but over the rows whose key is not an invalid null.
    /// `None` if not requested or there were no such rows.
    pub ref_key_ratio: Option<f64>,
    pub key_width: f64,
    /// The bytes per row of the keys as a build stores them.
    pub hash_keys_width: f64,
    pub row_width: f64,
}

impl JoinSampleStats {
    /// With a `payload_select` a row is its selected columns and its keys,
    /// otherwise it is the whole frame.
    #[allow(clippy::too_many_arguments)]
    pub fn from_sample(
        morsels: &[Morsel],
        key_selectors: &[StreamExpr],
        payload_select: Option<&[Option<PlSmallStr>]>,
        with_min_hash: bool,
        key_encoder: &KeyEncoder,
        null_is_valid: bool,
        random_state: &PlRandomState,
        sample_limit: usize,
        state: &ExecutionState,
    ) -> PolarsResult<Self> {
        if morsels.is_empty() || sample_limit == 0 {
            return Ok(Self {
                key_ratio: 0.0,
                min_hash_key_ratio: None,
                ref_key_ratio: None,
                key_width: 0.0,
                hash_keys_width: 0.0,
                row_width: 0.0,
            });
        }
        let ((sketch, min_hash, null_rows, key_bytes, hash_key_bytes, row_bytes), rows) =
            fold_sample(
                morsels,
                sample_limit,
                || {
                    let min_hash = with_min_hash.then(MinHashSketch::new);
                    (
                        CardinalitySketch::new(),
                        min_hash,
                        0usize,
                        0usize,
                        0usize,
                        0usize,
                    )
                },
                |(
                    mut sketch,
                    mut min_hash,
                    mut null_rows,
                    key_bytes,
                    hash_key_bytes,
                    row_bytes,
                ),
                 df| {
                    let keys = ASYNC.block_on(select_key_columns(df, key_selectors, state))?;
                    let hash_keys =
                        key_encoder.try_hash_keys(&keys, random_state.clone(), null_is_valid)?;
                    match &mut min_hash {
                        Some(min_hash) => hash_keys.for_each_hash(|_, opt_h| {
                            sketch.insert(opt_h.unwrap_or(0));
                            match opt_h {
                                Some(h) => min_hash.insert(h),
                                None if !null_is_valid => null_rows += 1,
                                None => {},
                            }
                        }),
                        None => hash_keys.sketch_cardinality(&mut sketch),
                    }
                    let row_size = match payload_select {
                        None => df.estimated_size(true),
                        Some(select) => {
                            let payload = df
                                .columns()
                                .iter()
                                .zip(select)
                                .filter(|(_, name)| name.is_some())
                                .map(|(c, _)| c.clone())
                                .collect();
                            let payload = unsafe { DataFrame::new_unchecked(df.height(), payload) };
                            payload.estimated_size(true) + keys.estimated_size(true)
                        },
                    };
                    Ok((
                        sketch,
                        min_hash,
                        null_rows,
                        key_bytes + keys.estimated_size(true),
                        hash_key_bytes + hash_keys.estimated_size(),
                        row_bytes + row_size,
                    ))
                },
                |(mut a, mut am, an, ak, ah, ar), (b, bm, bn, bk, bh, br)| {
                    a.combine(&b);
                    if let (Some(am), Some(bm)) = (&mut am, &bm) {
                        am.combine(bm);
                    }
                    (a, am, an + bn, ak + bk, ah + bh, ar + br)
                },
            )?;
        let distinct = sketch.estimate() as f64;
        // The invalid null keys share hash 0 in the sketch and are left out here.
        let ref_key_ratio = (with_min_hash && null_rows < rows).then(|| {
            let distinct = distinct - f64::from(null_rows > 0);
            (distinct / (rows - null_rows) as f64).clamp(0.0, 1.0)
        });
        let rows = rows as f64;
        Ok(Self {
            key_ratio: (distinct / rows).min(1.0),
            min_hash_key_ratio: min_hash.and_then(|m| m.key_ratio()),
            ref_key_ratio,
            key_width: key_bytes as f64 / rows,
            hash_keys_width: hash_key_bytes as f64 / rows,
            row_width: row_bytes as f64 / rows,
        })
    }

    /// Whether this side looks like it references the keys of `other`, which are
    /// unique: its non-null keys repeat and those of `other` don't.
    pub fn references_unique(&self, other: &JoinSampleStats) -> bool {
        self.ref_key_ratio
            .is_some_and(|ratio| ratio <= REF_KEY_RATIO)
            && other.min_hash_key_ratio.unwrap_or(0.0) >= UNIQUE_KEY_RATIO
    }

    /// Bytes retained when building the distinct keys of `rows` rows, with every
    /// stored key and its partition index kept until the table is built.
    pub fn all_keys_build_bytes(&self, rows: usize) -> f64 {
        rows as f64 * (self.hash_keys_width + size_of::<IdxSize>() as f64)
            + self.distinct_keys_build_bytes(rows)
    }

    /// Bytes retained when building a table of the distinct keys of `rows` rows.
    pub fn distinct_keys_build_bytes(&self, rows: usize) -> f64 {
        table_bytes(rows as f64 * self.key_ratio, self.key_width, 0.0, 0.0)
    }

    /// Bytes retained when building the distinct keys of `rows` rows and
    /// keeping every row.
    pub fn all_rows_build_bytes(&self, rows: usize) -> f64 {
        let rows = rows as f64;
        table_bytes(rows * self.key_ratio, self.key_width, rows, self.row_width)
    }
}

#[cfg(test)]
mod tests {
    use polars_core::df;

    use super::*;

    fn buffer(frames: usize, rows_per_frame: usize) -> SpillFrameSearchBuffer {
        let schema = Arc::new(Schema::from_iter([Field::new("k".into(), DataType::Int64)]));
        let mut buf = SpillFrameSearchBuffer::empty_with_schema(
            schema,
            RandomSpillContext::new("test".into(), None, None),
        );
        for i in 0..frames {
            let start = (i * rows_per_frame) as i64;
            let df =
                df!("k" => (start..start + rows_per_frame as i64).collect::<Vec<_>>()).unwrap();
            ASYNC.block_on(buf.push_sf(SpillFrame::new_unregistered(df)));
        }
        buf
    }

    fn keys(buf: &SpillFrameSearchBuffer) -> Vec<i64> {
        let df = ASYNC.block_on(buf.clone().into_df());
        df.column("k")
            .unwrap()
            .i64()
            .unwrap()
            .into_no_null_iter()
            .collect()
    }

    #[test]
    fn test_slice_keeps_only_covered_frames() {
        let buf = buffer(100, 10);
        let slice = buf.slice(25, 20);
        assert_eq!(keys(&slice), (25..45).collect::<Vec<_>>());
        assert_eq!(slice.sfs_at_offsets.len(), 3);

        assert_eq!(keys(&buf.slice(990, 100)), (990..1000).collect::<Vec<_>>());
        assert!(buf.slice(1000, 5).is_empty());
    }

    #[test]
    fn test_split_at_keeps_only_covered_frames() {
        let mut buf = buffer(100, 10);
        let mut start = 0;
        while !buf.is_empty() {
            let top = buf.split_at(15);
            let end = (start + 15).min(1000);
            assert!(top.sfs_at_offsets.len() <= 3);
            assert_eq!(keys(&top), (start..end).collect::<Vec<_>>());
            start = end;
        }
        assert_eq!(start, 1000);
        assert!(buf.sfs_at_offsets.is_empty());
    }

    #[test]
    fn test_split_at_exact_frame_boundary_frees_frames() {
        let mut buf = buffer(3, 10);
        let first = buf.split_at(10);
        assert_eq!(keys(&first), (0..10).collect::<Vec<_>>());
        assert_eq!(buf.sfs_at_offsets.len(), 2);
        assert_eq!(keys(&buf), (10..30).collect::<Vec<_>>());

        let rest = buf.split_at(20);
        assert_eq!(keys(&rest), (10..30).collect::<Vec<_>>());
        assert!(buf.is_empty());
        assert!(buf.sfs_at_offsets.is_empty());
    }
}
