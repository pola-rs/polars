use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use num_traits::AsPrimitive;
use polars_arrow::array::BooleanArray;
use polars_arrow::array::builder::ShareStrategy;
use polars_arrow::bitmap::{Bitmap, BitmapBuilder};
use polars_async::executor;
use polars_async::parallel::for_each_parallel;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::frame::builder::DataFrameBuilder;
use polars_core::prelude::*;
use polars_core::runtime::ASYNC;
use polars_core::{config, with_match_physical_integer_polars_type};
use polars_expr::hash_keys::{HashKeys, SingleKeys};
use polars_ooc::{MemoryGrant, memory_manager};

use super::{SemiAntiJoinParams, select_keys};
use crate::hash_shuffle::frame_with_keys::{FrameWithKeys, SpillFrameWithKeys};
use crate::morsel::{SourceToken, get_ideal_morsel_size};
use crate::nodes::compute_node_prelude::*;
use crate::nodes::joins::BufferedStream;
use crate::nodes::joins::tuning::JoinTuning;

/// A bitmap up to this size is used however few keys there are.
const MIN_BITMAP_BYTES: u64 = 256 * 1024;

/// A task sends the rows it copied once the frames they are from reach this size.
const MAX_OUTPUT_BYTES: usize = 32 * 1024 * 1024;

/// Other crates can enable small integers and categoricals without this crate handling them.
fn is_dense_dtype(dtype: &DataType) -> bool {
    match dtype {
        DataType::Int8 => cfg!(feature = "dtype-i8"),
        DataType::Int16 => cfg!(feature = "dtype-i16"),
        DataType::UInt8 => cfg!(feature = "dtype-u8"),
        DataType::UInt16 => cfg!(feature = "dtype-u16"),
        DataType::Int128 | DataType::UInt128 => false,
        dtype => dtype.is_integer() || dtype.is_temporal(),
    }
}

/// The range of the build keys, as long as they are integers of at most 64 bits.
#[derive(Clone, Default)]
pub struct KeyBounds {
    bounds: Option<(i128, i128)>,
    unsupported: bool,
}

impl KeyBounds {
    pub fn extend(&mut self, keys: &HashKeys) {
        match keys {
            HashKeys::Single(single) if is_dense_dtype(single.keys.dtype()) => {
                let keys = single.keys.to_physical_repr();
                let bounds = with_match_physical_integer_polars_type!(keys.dtype(), |$T| {
                    let ca: &ChunkedArray<$T> = keys.as_ref().as_ref().as_ref();
                    ca.min_max().map(|(min, max)| (min as i128, max as i128))
                });
                self.extend_bounds(bounds);
            },
            _ => self.unsupported = true,
        }
    }

    pub fn merge(&mut self, other: &Self) {
        self.unsupported |= other.unsupported;
        self.extend_bounds(other.bounds);
    }

    fn extend_bounds(&mut self, other: Option<(i128, i128)>) {
        self.bounds = match (self.bounds, other) {
            (Some((lo, hi)), Some((min, max))) => Some((lo.min(min), hi.max(max))),
            (bounds, other) => bounds.or(other),
        };
    }

    /// The smallest key and the number of integers in the range. `None` without a non-null key.
    fn range(&self) -> Option<(i128, u64)> {
        if self.unsupported {
            return None;
        }
        let (min, max) = self.bounds?;
        Some((min, u64::try_from(max - min + 1).ok()?))
    }
}

/// A set of integer keys, as a bit for every integer in their range. Threads share it while they
/// insert keys.
struct KeyBits {
    /// The smallest key, sign extended to 64 bits.
    min: u64,
    width: u64,
    words: Box<[AtomicU64]>,
    has_null: AtomicBool,
}

impl KeyBits {
    fn new(min: i128, width: u64) -> Self {
        let num_words = usize::try_from(width.div_ceil(64)).unwrap();
        // The zeroed pages are first touched by the threads that insert the keys.
        // SAFETY: zero is a valid `AtomicU64`.
        let words = unsafe { Box::new_zeroed_slice(num_words).assume_init() };
        Self {
            min: min as u64,
            width,
            words,
            has_null: AtomicBool::new(false),
        }
    }

    #[inline(always)]
    fn insert(&self, key: u64) {
        let offset = key.wrapping_sub(self.min);
        if offset < self.width {
            // SAFETY: an offset below `width` is within `words`.
            let word = unsafe { self.words.get_unchecked((offset / 64) as usize) };
            let bit = 1 << (offset % 64);
            // Words whose bit is set already stay shared between threads.
            if word.load(Ordering::Relaxed) & bit == 0 {
                word.fetch_or(bit, Ordering::Relaxed);
            }
        }
    }

    #[inline(always)]
    fn contains(&self, key: u64) -> bool {
        let offset = key.wrapping_sub(self.min);
        // SAFETY: an offset below `width` is within `words`.
        offset < self.width
            && unsafe { self.words.get_unchecked((offset / 64) as usize) }.load(Ordering::Relaxed)
                >> (offset % 64)
                & 1
                != 0
    }

    /// Inserts the keys that are in the range.
    fn insert_keys(&self, keys: &HashKeys) {
        let single = single_keys(keys);
        let validity = keys.validity().filter(|v| v.unset_bits() > 0);
        if validity.is_some() && single.null_is_valid {
            self.has_null.store(true, Ordering::Relaxed);
        }
        let keys = single.keys.to_physical_repr();
        with_match_physical_integer_polars_type!(keys.dtype(), |$T| {
            let ca: &ChunkedArray<$T> = keys.as_ref().as_ref().as_ref();
            let values = ca.downcast_as_array().values().as_slice();
            match validity {
                None => values.iter().for_each(|v| self.insert(v.as_())),
                Some(validity) => {
                    for (v, valid) in values.iter().zip(validity) {
                        if valid {
                            self.insert(v.as_());
                        }
                    }
                },
            }
        })
    }

    /// Whether each key is in the set, or for `invert` whether it is not. A null key that is not
    /// valid never is.
    fn contains_keys(&self, keys: &HashKeys, invert: bool) -> Bitmap {
        let single = single_keys(keys);
        let validity = keys.validity().filter(|v| v.unset_bits() > 0);
        let keys = single.keys.to_physical_repr();
        let found = with_match_physical_integer_polars_type!(keys.dtype(), |$T| {
            let ca: &ChunkedArray<$T> = keys.as_ref().as_ref().as_ref();
            self.contains_values(ca.downcast_as_array().values().as_slice(), invert)
        });
        let Some(validity) = validity else {
            return found;
        };
        let null_found = single.null_is_valid && self.has_null.load(Ordering::Relaxed);
        if null_found != invert {
            &found | &!validity
        } else {
            &found & validity
        }
    }

    fn contains_values<N: AsPrimitive<u64>>(&self, values: &[N], invert: bool) -> Bitmap {
        let mut out = BitmapBuilder::with_capacity(values.len());
        for chunk in values.chunks(64) {
            let word = chunk.iter().enumerate().fold(0, |word, (i, v)| {
                word | (((self.contains(v.as_()) != invert) as u64) << i)
            });
            // SAFETY: the capacity is that of all values, and `word` holds no bits past `chunk`.
            unsafe { out.push_word_with_len_unchecked(word, chunk.len()) };
        }
        out.freeze()
    }
}

fn single_keys(keys: &HashKeys) -> &SingleKeys {
    let HashKeys::Single(single) = keys else {
        unreachable!()
    };
    single
}

/// A join whose build keys lie in a small range: a bitmap replaces the hash tables. A built right
/// side sets the bits of its keys, which the left rows then test. A built left side is kept as it
/// came in: the right rows set the bits of their keys, and the left rows test them afterwards.
pub struct DenseJoin {
    bits: KeyBits,
    /// The rows of a built left side, with their keys.
    left_frames: Vec<SpillFrameWithKeys>,
    pub sampled_probe_morsels: BufferedStream,
    grant: MemoryGrant,
}

impl DenseJoin {
    /// Returns `None`, leaving `frames` as they are, if the keys have no range or a bitmap of it
    /// takes more memory than hash tables of the keys, `table_bytes`, or than can be granted.
    pub fn try_new(
        frames: &mut Vec<SpillFrameWithKeys>,
        bounds: &KeyBounds,
        table_bytes: u64,
        params: &SemiAntiJoinParams,
        tuning: &JoinTuning,
        state: &StreamingExecutionState,
    ) -> PolarsResult<Option<Self>> {
        if tuning.forces_partitions() {
            return Ok(None);
        }
        let Some((min, width)) = bounds.range() else {
            return Ok(None);
        };
        let bitmap_bytes = width.div_ceil(64) * 8;
        if bitmap_bytes > table_bytes.max(MIN_BITMAP_BYTES) {
            return Ok(None);
        }
        let grant = MemoryGrant::take(bitmap_bytes, tuning.max_grant_fraction);
        if grant.bytes() < bitmap_bytes && params.can_store_partitions() {
            return Ok(None);
        }

        let reservation = memory_manager().reserve_blocking(bitmap_bytes);
        let bits = KeyBits::new(min, width);
        drop(reservation);
        let mut left_frames = core::mem::take(frames);
        let num_frames = left_frames.len();
        if !params.left_is_build() {
            // One task per pipeline, so that few spilled frames are loaded at once.
            let frames = Mutex::new(core::mem::take(&mut left_frames).into_iter());
            for_each_parallel(0..state.num_pipelines, state.task_metrics(), &|_| async {
                loop {
                    let Some(frame) = frames.lock().unwrap().next() else {
                        return Ok(());
                    };
                    bits.insert_keys(&frame.load().await.keys);
                }
            })?;
        }
        if config::verbose() {
            eprintln!(
                "[semi-anti-join]: using a bitmap of {bitmap_bytes} bytes for {num_frames} build frames"
            );
        }
        Ok(Some(Self {
            bits,
            left_frames,
            sampled_probe_morsels: BufferedStream::default(),
            grant,
        }))
    }

    /// Outputs the left rows whose key is in the bitmap, or for an anti join those whose key is
    /// not, in the order they came in.
    async fn probe(
        mut recv: PortReceiver,
        mut send: PortSender,
        bits: &KeyBits,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        while let Ok(morsel) = recv.recv().await {
            let (sf, seq, source_token, consume_token) = morsel.into_inner();
            let df = sf.into_df().await;
            if df.height() == 0 {
                continue;
            }
            let keys = select_keys(
                &df,
                &params.left_key_selectors,
                params,
                params.nulls_equal,
                &state.in_memory_exec_state,
            )
            .await?;
            let mask = bits.contains_keys(&keys, params.is_anti);
            let out = if params.return_bool {
                let mut arr = BooleanArray::from(mask);
                if !params.nulls_equal {
                    arr.set_validity(keys.validity().cloned());
                }
                let column = BooleanChunked::with_chunk(df[0].name().clone(), arr).into_column();
                unsafe { DataFrame::new_unchecked(df.height(), vec![column]) }
            } else {
                if mask.set_bits() == 0 {
                    continue;
                }
                let mask = BooleanChunked::from_bitmap(PlSmallStr::EMPTY, mask);
                df.select(params.output_schema.iter_names())?
                    .filter_seq(&mask)?
            };

            let mut morsel = Morsel::new_unregistered(out, seq, source_token);
            if let Some(token) = consume_token {
                morsel.set_consume_token(token);
            }
            if send.send(morsel).await.is_err() {
                break;
            }
        }
        Ok(())
    }

    /// Sets the bits of the keys of the right rows.
    async fn mark(
        mut recv: PortReceiver,
        bits: &KeyBits,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        while let Ok(morsel) = recv.recv().await {
            let df = morsel.into_df().await;
            if df.height() == 0 {
                continue;
            }
            let keys = select_keys(
                &df,
                &params.right_key_selectors,
                params,
                params.nulls_equal,
                &state.in_memory_exec_state,
            )
            .await?;
            bits.insert_keys(&keys);
        }
        Ok(())
    }

    /// Sets the bits of the keys of the sampled right morsels, so that only the right port is left
    /// to read.
    pub fn mark_sampled(
        &mut self,
        params: &SemiAntiJoinParams,
        state: &StreamingExecutionState,
    ) -> PolarsResult<()> {
        if self.sampled_probe_morsels.is_empty() {
            return Ok(());
        }
        let sampled = core::mem::take(&mut self.sampled_probe_morsels);
        let bits = &self.bits;
        executor::task_scope(state.task_metrics(), |scope| {
            let mut join_handles = Vec::new();
            let receivers = sampled
                .reinsert(state.num_pipelines, None, scope, &mut join_handles)
                .unwrap();
            for recv in receivers {
                join_handles.push(
                    scope.spawn_task(TaskPriority::High, Self::mark(recv, bits, params, state)),
                );
            }
            ASYNC.block_in_place_on(async move {
                for handle in join_handles {
                    handle.await?;
                }
                Ok(())
            })
        })
    }

    /// Reads the probe side: one task per receiver, sending to `senders` if the right side is
    /// built.
    pub fn spawn<'env, 's>(
        &'env mut self,
        scope: &'s TaskScope<'s, 'env>,
        recv: Option<RecvPort<'_>>,
        send: Option<SendPort<'_>>,
        params: &'env SemiAntiJoinParams,
        state: &'s StreamingExecutionState,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        let bits = &self.bits;
        let receivers = self
            .sampled_probe_morsels
            .reinsert(state.num_pipelines, recv, scope, join_handles)
            .unwrap();
        if params.left_is_build() {
            assert!(send.is_none());
            for recv in receivers {
                join_handles.push(
                    scope.spawn_task(TaskPriority::High, Self::mark(recv, bits, params, state)),
                );
            }
        } else {
            for (recv, send) in receivers.into_iter().zip(send.unwrap().parallel()) {
                join_handles.push(scope.spawn_task(
                    TaskPriority::High,
                    Self::probe(recv, send, bits, params, state),
                ));
            }
        }
    }

    /// Hands a built left side over to be output, once all right rows are read.
    pub fn take_left_rows(&mut self) -> DenseOutput {
        DenseOutput {
            bits: core::mem::replace(&mut self.bits, KeyBits::new(0, 0)),
            frames: Mutex::new(core::mem::take(&mut self.left_frames).into_iter()),
            next_seq: AtomicU64::new(0),
            _grant: core::mem::replace(&mut self.grant, MemoryGrant::take(0, 0.0)),
        }
    }
}

/// Outputs the rows of a built left side whose key a right row has, or for an anti join those
/// whose key none has.
pub struct DenseOutput {
    bits: KeyBits,
    frames: Mutex<std::vec::IntoIter<SpillFrameWithKeys>>,
    next_seq: AtomicU64,
    _grant: MemoryGrant,
}

impl DenseOutput {
    pub fn is_finished(&self) -> bool {
        self.frames.lock().unwrap().len() == 0
    }

    pub fn spawn<'env, 's>(
        &'env self,
        scope: &'s TaskScope<'s, 'env>,
        senders: Vec<PortSender>,
        params: &'env SemiAntiJoinParams,
        join_handles: &mut Vec<JoinHandle<PolarsResult<()>>>,
    ) {
        let source_token = SourceToken::new();
        for send in senders {
            let source_token = source_token.clone();
            join_handles
                .push(scope.spawn_task(TaskPriority::Low, self.run(send, source_token, params)));
        }
    }

    async fn run(
        &self,
        mut send: PortSender,
        source_token: SourceToken,
        params: &SemiAntiJoinParams,
    ) -> PolarsResult<()> {
        let wait_group = WaitGroup::default();
        let morsel_size = get_ideal_morsel_size().max(1);
        let mut rows = DataFrameBuilder::new(params.output_schema.clone());
        let mut idxs = Vec::new();
        loop {
            let mut bytes = 0;
            while rows.len() < morsel_size
                && bytes < MAX_OUTPUT_BYTES
                && !source_token.stop_requested()
            {
                let Some(frame) = self.frames.lock().unwrap().next() else {
                    break;
                };
                let FrameWithKeys { frame, keys, .. } = frame.load().await;
                let mask = self.bits.contains_keys(&keys, params.is_anti);
                idxs.clear();
                idxs.extend(mask.true_idx_iter().map(|i| i as IdxSize));
                if !idxs.is_empty() {
                    bytes += frame.estimated_size(true);
                }
                // Strings are copied, so that a few rows don't keep the buffers of their frame.
                // SAFETY: the mask has a bit for each row.
                unsafe { rows.gather_extend(&frame, &idxs, ShareStrategy::Never) };
                drop((frame, keys));
                memory_manager().spill().await;
            }
            // After a stop, the rows that were taken are still sent.
            if rows.is_empty() {
                return Ok(());
            }
            let seq = MorselSeq::new(self.next_seq.fetch_add(1, Ordering::Relaxed));
            let mut morsel =
                Morsel::new_unregistered(rows.freeze_reset(), seq, source_token.clone());
            morsel.set_consume_token(wait_group.token());
            if send.send(morsel).await.is_err() {
                return Ok(());
            }
            wait_group.wait().await;
        }
    }
}
