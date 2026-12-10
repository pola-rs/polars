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
/// First read and smallest window of a Progressive fetch, in KiB. Small, so `head(n)` on a slow
/// disk reads little. The window doubles per round trip, so a larger start saves few steps.
const PROGRESSIVE_START_KIB: u32 = 256;
/// First read of a ramped Eager fetch, as for Progressive.
pub(crate) const EAGER_RAMP_START: usize = PROGRESSIVE_START_KIB as usize * KIB;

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
    /// Limit on the chunks of a local file (`DynByteSource::File`) in flight. Eager takes a permit
    /// before each read, and Progressive caps its window at this many chunks.
    pub(crate) local_prefetch_limit: usize,
    /// Double the reads of an Eager fetch of a local file (`DynByteSource::File`) from
    /// [`EAGER_RAMP_START`] up to `chunk_size`, so that parsing starts before a small file is read
    /// whole. One read per file was 1.2-1.7x slower on cold scans of many 3-50 MiB NDJSON files.
    // @TODO: Ramp CSV too. Small warm CSV files were 10% slower with it, at twice the peak RSS.
    pub(crate) ramp_local_reads: bool,
    /// Read-ahead carried across the scan's files, see `ChunkPrefetchSync::progressive_carry`.
    pub(crate) progressive_carry: Arc<AtomicUsize>,
    /// Read a local file (`DynByteSource::File`) from its end: each range is mirrored, so chunks
    /// arrive in descending file order.
    pub(crate) reverse: bool,
}

impl ChunkDataFetcher {
    pub(crate) async fn run(&mut self) -> PolarsResult<()> {
        debug_assert!(
            !self.reverse
                || (self.prefix.is_none()
                    && matches!(self.byte_source.as_ref(), DynByteSource::File(_)))
        );
        let progressive = self.strategy == FetchStrategy::Progressive
            && self.prefix.is_none()
            && matches!(self.byte_source.as_ref(), DynByteSource::File(_));

        if progressive {
            self.run_progressive().await;
        } else {
            self.run_eager().await;
        }

        drop(self.prefetch_current_all_spawned.take());

        Ok(())
    }

    async fn run_eager(&mut self) {
        let mut byte_offset = 0;
        let file_size = self.file_size;

        let mut prefix = self.prefix.take().filter(|x| !x.is_empty());
        debug_assert!(prefix.as_ref().is_none_or(|x| x.len() <= file_size));

        // At most `local_prefetch_limit` chunks of a local file in flight.
        let file_window = matches!(self.byte_source.as_ref(), DynByteSource::File(_))
            .then(|| Arc::new(Semaphore::new(self.local_prefetch_limit.max(1))));

        let mut read_size = if self.ramp_local_reads && file_window.is_some() {
            EAGER_RAMP_START.min(self.chunk_size)
        } else {
            self.chunk_size
        };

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
            let chunk_size = prefix.as_ref().map_or(read_size, |x| x.len());
            read_size = read_size.saturating_mul(2).min(self.chunk_size);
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

    /// Sizes reads by a [`ProgressiveWindow`]: it starts at 256 KiB and grows to the KiB the
    /// reader has received, so read-ahead about doubles per round trip, up to the Eager window.
    /// Each read also takes a chunk permit, as in Eager.
    async fn run_progressive(&mut self) {
        let file_size = self.file_size;
        let mut window = ProgressiveWindow::new(
            self.chunk_size,
            self.local_prefetch_limit,
            self.progressive_carry.load(Ordering::Relaxed),
        );
        let byte_window = Arc::new(Semaphore::new(window.granted as usize));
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

            let add = window.grow(available_kib(&byte_window), min_read);
            if add > 0 {
                byte_window.add_permits(add as usize);
            }

            let extra = window.extra(min_read, available_kib(&byte_window), left);
            if extra > 0 {
                // One permit for the whole read. Nothing else takes permits, so these are free.
                bytes_permit.merge(byte_window.clone().try_acquire_many_owned(extra).unwrap());
            }

            if self.prefetch_send.is_closed() {
                break;
            }

            let fetch_permit = self
                .prefetch_semaphore
                .clone()
                .acquire_owned()
                .await
                .unwrap();

            if self.prefetch_send.is_closed() {
                break;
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
    // At most `ProgressiveWindow::cap`, a `u32`.
    semaphore.available_permits() as u32
}

/// Read-ahead of a Progressive fetch in KiB (tokio permits are `u32`, reads round up to a KiB).
/// The window grows to the KiB received, from `max(start, carry)` up to `cap`, so an early stop
/// has spawned at most received + min(cap, max(start, carry, received)).
struct ProgressiveWindow {
    /// First read and smallest window.
    start: u32,
    /// The largest read.
    chunk: u32,
    /// The largest window: the Eager window.
    cap: u32,
    /// Permits given to the semaphore so far. Never shrinks. As KiB in a `u32`, up to 4 TiB.
    granted: u32,
    /// KiB of the reads spawned so far.
    spawned: u64,
}

impl ProgressiveWindow {
    /// The window starts at `carry`, the bytes of earlier files spawned to the end, and grows to at
    /// most `chunk_limit` chunks.
    fn new(chunk_size: usize, chunk_limit: usize, carry: usize) -> Self {
        let to_kib = |bytes: usize| u32::try_from(bytes.div_ceil(KIB)).unwrap_or(u32::MAX);
        let chunk = to_kib(chunk_size).max(1);
        let start = chunk.min(PROGRESSIVE_START_KIB);
        let cap = chunk.saturating_mul(u32::try_from(chunk_limit.max(1)).unwrap_or(u32::MAX));
        Self {
            start,
            chunk,
            cap,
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
        let target = u64::from(self.start).max(received).min(u64::from(self.cap)) as u32;
        let add = target.saturating_sub(self.granted);
        self.granted += add;
        add
    }

    /// Permits to take on top of `min_read`: what is free, up to one chunk and the KiB left.
    fn extra(&self, min_read: u32, available: u32, left: u64) -> u32 {
        let left_after = (left - u64::from(min_read)).try_into().unwrap_or(u32::MAX);
        (self.chunk - min_read).min(available).min(left_after)
    }

    fn spawned(&mut self, kib: u32) {
        self.spawned += u64::from(kib);
    }
}
