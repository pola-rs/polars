//! Fetches the bytes of a file ahead of its reader. Terms, here and in the readers:
//!
//! - Chunk: the bytes of one read, at most `chunk_size`.
//! - In flight: a chunk that is being fetched, or fetched and not yet received.
//! - Received: the reader took the chunk from the channel. Its permits return to the fetcher.
//! - Window: the bytes of one local file that may be in flight, `local_prefetch_limit` chunks at
//!   most. A growing window starts small and follows the bytes received, see [`FetchMode`].
//! - Carry: bytes of the scan's earlier files, from which the window of a later file starts.
//! - Batch: whole lines that a reader cuts from its chunks for one worker. While its batches are
//!   small a reader takes few chunks, so a growing window stays small.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use polars_async::primitives::wait_group::WaitToken;
use polars_buffer::Buffer;
use polars_core::runtime::ASYNC;
use polars_error::PolarsResult;
use polars_io::utils::byte_source::{ByteSource, DynByteSource};
use polars_io::utils::stream_buf_reader::PrefetchedChunk;
use tokio::sync::Semaphore;
use tokio::sync::mpsc::Sender;

use crate::nodes::io_sources::multi_scan::reader_interface::FetchStrategy;
use crate::utils::tokio_handle_ext;

const KIB: usize = 1024;
/// Smallest read and window of the growing modes, in KiB. Small, so `head(n)` reads little.
const WINDOW_START_KIB: u32 = 256;
/// The largest read of [`FetchMode::RampUp`] starts here.
pub(crate) const RAMP_UP_START: usize = WINDOW_START_KIB as usize * KIB;
/// KiB in flight per KiB received in [`FetchMode::RampUp`].
const RAMP_UP_GROWTH: u32 = 4;

/// How the fetcher reads ahead: what it does with a [`FetchStrategy`] on its source.
enum FetchMode {
    /// Chunk-size reads, as many in flight as the limits allow.
    Unramped,
    /// A window of [`RAMP_UP_GROWTH`] times the bytes received, and a largest read that doubles.
    RampUp,
    /// A window of the bytes received.
    InStep,
}

pub(crate) struct ChunkDataFetcher {
    pub(crate) memory_prefetch_func: fn(&[u8]) -> (),
    pub(crate) byte_source: Arc<DynByteSource>,
    pub(crate) file_size: usize,
    pub(crate) chunk_size: usize,
    /// Already fetched source bytes from offset 0, at most `file_size` long. Sent whole as the
    /// first chunk, also when longer than `chunk_size`, and fetching continues after it.
    pub(crate) prefix: Option<Buffer<u8>>,
    pub(crate) prefetch_send: Sender<PrefetchedChunk>,
    pub(crate) prefetch_semaphore: Arc<Semaphore>,
    pub(crate) prefetch_current_all_spawned: Option<WaitToken>,
    pub(crate) strategy: FetchStrategy,
    /// Limit on the chunks of a local file (`DynByteSource::File`) in flight.
    pub(crate) local_prefetch_limit: usize,
    /// `Eager` and `ProgressiveUnknown` on a local file are [`FetchMode::RampUp`].
    // @TODO: Ramp up CSV too, once its first batches are small.
    pub(crate) ramp_local_reads: bool,
    /// Read-ahead carried across the scan's files, see `ChunkPrefetchSync::progressive_carry`.
    pub(crate) progressive_carry: Arc<AtomicUsize>,
    /// Read a local file from its end: its chunks arrive last to first.
    pub(crate) reverse: bool,
}

impl ChunkDataFetcher {
    pub(crate) async fn run(&mut self) -> PolarsResult<()> {
        debug_assert!(
            !self.reverse
                || (self.prefix.is_none()
                    && matches!(self.byte_source.as_ref(), DynByteSource::File(_)))
        );
        // Only a local file without a fetched prefix has a window that grows.
        let growable =
            self.prefix.is_none() && matches!(self.byte_source.as_ref(), DynByteSource::File(_));
        let mode = match self.strategy {
            _ if !growable => FetchMode::Unramped,
            FetchStrategy::ProgressiveKnown => FetchMode::InStep,
            FetchStrategy::Eager | FetchStrategy::ProgressiveUnknown if self.ramp_local_reads => {
                FetchMode::RampUp
            },
            FetchStrategy::Eager | FetchStrategy::ProgressiveUnknown => FetchMode::Unramped,
        };
        // A read of the whole file starts with a full window, and leaves the scan's carry alone.
        if self.strategy == FetchStrategy::Eager {
            self.progressive_carry = Arc::new(AtomicUsize::new(self.file_size));
        }

        match mode {
            FetchMode::Unramped => self.run_unramped().await,
            FetchMode::RampUp => self.run_growing_window(RAMP_UP_GROWTH, true).await,
            FetchMode::InStep => self.run_growing_window(1, false).await,
        }

        drop(self.prefetch_current_all_spawned.take());

        Ok(())
    }

    async fn run_unramped(&mut self) {
        let mut byte_offset = 0;
        let file_size = self.file_size;

        let mut prefix = self.prefix.take().filter(|x| !x.is_empty());
        debug_assert!(prefix.as_ref().is_none_or(|x| x.len() <= file_size));

        // At most `local_prefetch_limit` chunks of a local file in flight.
        let file_window = matches!(self.byte_source.as_ref(), DynByteSource::File(_))
            .then(|| Arc::new(Semaphore::new(self.local_prefetch_limit.max(1))));

        while byte_offset < file_size {
            // Before the scan's permit, so that one is only held by a spawned read.
            let file_permit = match &file_window {
                Some(window) => Some(window.clone().acquire_owned().await.unwrap()),
                None => None,
            };

            let fetch_permit = self
                .prefetch_semaphore
                .clone()
                .acquire_owned()
                .await
                .unwrap();

            let prefix = prefix.take();
            let chunk_size = prefix.as_ref().map_or(self.chunk_size, |x| x.len());
            let range = byte_offset..std::cmp::min(file_size, byte_offset + chunk_size);
            let range_len = range.len();

            let handle = self.spawn_fetch(self.oriented(range), prefix);
            if self
                .prefetch_send
                .send(PrefetchedChunk {
                    handle,
                    chunk_permit: fetch_permit,
                    file_permit,
                })
                .await
                .is_err()
            {
                break;
            }

            byte_offset += range_len;
        }
    }

    /// Sizes reads by a [`ByteWindow`]. With `ramp` the largest read doubles up to the chunk size.
    async fn run_growing_window(&mut self, growth: u32, ramp: bool) {
        let file_size = self.file_size;
        let mut window = ByteWindow::new(
            self.chunk_size,
            self.local_prefetch_limit,
            self.progressive_carry.load(Ordering::Relaxed),
            growth,
        );
        let byte_window = Arc::new(Semaphore::new(window.granted as usize));
        let mut max_read = if ramp { window.start } else { window.chunk };
        let mut byte_offset = 0;

        while byte_offset < file_size {
            let left = (file_size - byte_offset).div_ceil(KIB) as u64;
            let min_read = window.min_read(left);
            // Waits for the reader to receive earlier reads.
            let mut bytes_permit = byte_window
                .clone()
                .acquire_many_owned(min_read)
                .await
                .unwrap();

            if self.prefetch_send.is_closed() {
                break;
            }

            // Before the read is sized, so that it takes what the reader received meanwhile.
            let fetch_permit = self
                .prefetch_semaphore
                .clone()
                .acquire_owned()
                .await
                .unwrap();

            if self.prefetch_send.is_closed() {
                break;
            }

            let add = window.grow(available_kib(&byte_window), min_read);
            if add > 0 {
                byte_window.add_permits(add as usize);
            }

            let extra = window.extra(min_read, max_read, available_kib(&byte_window), left);
            max_read = max_read.saturating_mul(2).min(window.chunk);
            if extra > 0 {
                // One permit for the whole read. Nothing else takes permits, so these are free.
                bytes_permit.merge(byte_window.clone().try_acquire_many_owned(extra).unwrap());
            }

            let read_kib = bytes_permit.num_permits();
            window.spawned(read_kib as u32);
            let range =
                byte_offset..byte_offset + std::cmp::min(file_size - byte_offset, read_kib * KIB);
            let range_end = range.end;

            let handle = self.spawn_fetch(self.oriented(range), None);
            if self
                .prefetch_send
                .send(PrefetchedChunk {
                    handle,
                    chunk_permit: fetch_permit,
                    file_permit: Some(bytes_permit),
                })
                .await
                .is_err()
            {
                break;
            }

            byte_offset = range_end;
        }

        if byte_offset >= file_size {
            let add = |carry: usize| Some(carry.saturating_add(file_size));
            _ = self
                .progressive_carry
                .try_update(Ordering::Relaxed, Ordering::Relaxed, add);
        }
    }

    /// Maps a range counted from the start of the read to the file range.
    fn oriented(&self, range: std::ops::Range<usize>) -> std::ops::Range<usize> {
        if self.reverse {
            self.file_size - range.end..self.file_size - range.start
        } else {
            range
        }
    }

    fn spawn_fetch(
        &self,
        range: std::ops::Range<usize>,
        prefix: Option<Buffer<u8>>,
    ) -> tokio_handle_ext::AbortOnDropHandle<PolarsResult<Buffer<u8>>> {
        let current_byte_source = self.byte_source.clone();
        let memory_prefetch_func = self.memory_prefetch_func;

        let handle = ASYNC.spawn(async move {
            if let Some(prefix) = prefix {
                return Ok(prefix);
            }

            let fetched_bytes =
                if let DynByteSource::Buffer(mem_slice) = current_byte_source.as_ref() {
                    let slice = mem_slice.0.as_ref();

                    if !std::ptr::eq(
                        memory_prefetch_func as *const (),
                        polars_utils::mem::prefetch::no_prefetch as *const (),
                    ) {
                        debug_assert!(range.end <= slice.len());
                        memory_prefetch_func(unsafe { slice.get_unchecked(range.clone()) })
                    }

                    mem_slice.0.clone().sliced(range)
                } else {
                    // @NOTE. Performance can be optimized by grouping requests and downloading
                    // through `get_ranges()`.
                    current_byte_source.get_range(range.clone()).await?
                };

            PolarsResult::Ok(fetched_bytes)
        });

        tokio_handle_ext::AbortOnDropHandle(handle)
    }
}

fn available_kib(semaphore: &Semaphore) -> u32 {
    // At most `ByteWindow::cap`, a `u32`.
    semaphore.available_permits() as u32
}

/// Read-ahead of the growing modes in KiB (tokio permits are `u32`, reads round up to a KiB).
/// An early stop has spawned at most received + min(cap, max(start, carry, growth * received)).
struct ByteWindow {
    /// First read and smallest window.
    start: u32,
    /// The largest read.
    chunk: u32,
    /// The largest window: `chunk_limit` chunks.
    cap: u32,
    /// KiB in flight per KiB received.
    growth: u32,
    /// Permits given to the semaphore so far. Never shrinks. As KiB in a `u32`, up to 4 TiB.
    granted: u32,
    /// KiB of the reads spawned so far.
    spawned: u64,
}

impl ByteWindow {
    /// The window starts at `carry`, the bytes of earlier files spawned to the end, and grows to at
    /// most `chunk_limit` chunks.
    fn new(chunk_size: usize, chunk_limit: usize, carry: usize, growth: u32) -> Self {
        let to_kib = |bytes: usize| u32::try_from(bytes.div_ceil(KIB)).unwrap_or(u32::MAX);
        let chunk = to_kib(chunk_size).max(1);
        let start = chunk.min(WINDOW_START_KIB);
        let cap = chunk.saturating_mul(u32::try_from(chunk_limit.max(1)).unwrap_or(u32::MAX));
        Self {
            start,
            chunk,
            cap,
            growth,
            granted: cap.min(start.max(to_kib(carry))),
            spawned: 0,
        }
    }

    /// Permits to wait for before the next read, `left` is the KiB not yet spawned (> 0).
    fn min_read(&self, left: u64) -> u32 {
        debug_assert!(left > 0);
        self.start.min(left.try_into().unwrap_or(u32::MAX))
    }

    /// Grows the window after `min_read` permits were taken. Returns the permits to add.
    fn grow(&mut self, available: u32, min_read: u32) -> u32 {
        // Spawned = received + (granted - available - min_read); a stale `available` lowers it.
        let total = self.spawned + u64::from(available) + u64::from(min_read);
        debug_assert!(total >= u64::from(self.granted));
        let received = total.saturating_sub(u64::from(self.granted));
        let target = received.saturating_mul(u64::from(self.growth));
        let target = u64::from(self.start).max(target).min(u64::from(self.cap)) as u32;
        let add = target.saturating_sub(self.granted);
        self.granted += add;
        add
    }

    /// Permits to take on top of `min_read`: what is free, up to `max_read` and the KiB left.
    fn extra(&self, min_read: u32, max_read: u32, available: u32, left: u64) -> u32 {
        let left_after = (left - u64::from(min_read)).try_into().unwrap_or(u32::MAX);
        max_read
            .saturating_sub(min_read)
            .min(available)
            .min(left_after)
    }

    fn spawned(&mut self, kib: u32) {
        self.spawned += u64::from(kib);
    }
}
