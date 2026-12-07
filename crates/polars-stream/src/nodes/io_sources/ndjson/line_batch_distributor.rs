use std::cmp;
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use polars_async::primitives::distributor_channel;
use polars_buffer::Buffer;
use polars_core::runtime::ASYNC;
use polars_error::PolarsResult;
use polars_io::utils::compression::{ByteSourceReader, SupportedCompression};
use polars_io::utils::stream_buf_reader::{ReaderSource, StreamBufReader};
use polars_utils::mem::prefetch::prefetch_l2;

use super::line_batch_processor::LineBatch;
use crate::utils::tokio_handle_ext;

const LF: u8 = b'\n';

pub(super) struct LineBatchDistributor {
    pub(super) reader: ReaderSource,
    pub(super) reverse: bool,
    pub(super) row_skipper: RowSkipper,
    pub(super) line_batch_distribute_tx: distributor_channel::Sender<LineBatch>,
    pub(super) compression: Option<SupportedCompression>,
    pub(super) uncompressed_file_size_hint: Option<usize>,
    pub(super) use_async_prefetch: bool,
    /// Slice uncompressed input without copying it (local and in-memory input).
    pub(super) zero_copy: bool,
    pub(super) slice_ramp: Option<SliceRamp>,
    pub(super) verbose: bool,
}

/// Read sizes of a slice that may end early. They grow once per round of `batches_per_round`
/// batches sent, counted over the scan's files, instead of with every batch.
pub(super) struct SliceRamp {
    /// Batches sent so far by the scan's files while their read size grows.
    pub(super) batches_sent: Arc<AtomicUsize>,
    pub(super) batches_per_round: usize,
}

impl SliceRamp {
    /// The read size after `batches_sent` batches.
    fn read_size(&self, batches_sent: usize) -> usize {
        // Two rounds reach the ideal size: the bound only keeps the shift small.
        let rounds = (batches_sent / self.batches_per_round).min(8);
        let initial = ByteSourceReader::<ReaderSource>::initial_read_size();
        (initial << (2 * rounds)).min(ByteSourceReader::<ReaderSource>::ideal_read_size())
    }
}

impl LineBatchDistributor {
    /// Returns the number of rows skipped (i.e. were not sent to LineBatchProcessors).
    pub(crate) async fn run(self) -> PolarsResult<usize> {
        if self.use_async_prefetch {
            self.run_async().await
        } else {
            self.run_direct().await
        }
    }

    /// Direct path for memory-mapped / non-streaming sources. No blocking calls.
    async fn run_direct(self) -> PolarsResult<usize> {
        if self.verbose {
            eprintln!("[NDJsonFileReader]: Start line batch distributor direct");
        }

        let reader = SliceSource::new(self.reader, self.compression, self.zero_copy, self.reverse)?;
        let mut line_batch_tx = self.line_batch_distribute_tx;
        let use_prefetch_l2 = true;

        let mut producer = LineBatchProducer::new(
            reader,
            self.reverse,
            self.row_skipper,
            self.uncompressed_file_size_hint,
            use_prefetch_l2,
            self.slice_ramp,
            self.verbose,
        )?;

        while let Some(batch) = producer.next_batch()? {
            if line_batch_tx.send(batch).await.is_err() {
                break;
            }
        }

        Ok(producer.n_rows_skipped())
    }

    /// Streaming path for async-prefetched / compressed sources.
    /// The blocking read loop runs on tokio's elastic blocking pool to avoid
    /// starvation of the polars-stream executor.
    async fn run_async(self) -> PolarsResult<usize> {
        let LineBatchDistributor {
            reader: reader_source,
            reverse,
            row_skipper,
            line_batch_distribute_tx: mut line_batch_tx,
            compression,
            uncompressed_file_size_hint,
            use_async_prefetch: _,
            zero_copy,
            slice_ramp,
            verbose,
        } = self;

        let read_loop_handle =
            tokio_handle_ext::AbortOnDropHandle(ASYNC.spawn_blocking(move || {
                if verbose {
                    eprintln!("[NDJsonFileReader]: Start line batch distributor async");
                }

                let reader = SliceSource::new(reader_source, compression, zero_copy, reverse)?;
                let use_prefetch_l2 = false;

                let mut producer = LineBatchProducer::new(
                    reader,
                    reverse,
                    row_skipper,
                    uncompressed_file_size_hint,
                    use_prefetch_l2,
                    slice_ramp,
                    verbose,
                )?;

                while let Some(batch) = producer.next_batch()? {
                    // Effectively, this is `blocking_send`.
                    if ASYNC.block_on(line_batch_tx.send(batch)).is_err() {
                        break;
                    }
                }

                PolarsResult::Ok(producer.n_rows_skipped())
            }));

        let n_rows_skipped = read_loop_handle.await.unwrap()?;

        Ok(n_rows_skipped)
    }
}

/// The producer's input: chunks it slices without copying, or a reader that copies every slice.
enum SliceSource {
    /// Uncompressed local or in-memory input. Chunks of a negative slice are in descending file
    /// order.
    Chunks(ChunkSlicer),
    /// Compressed input, or input fetched from cloud storage.
    Reader(Box<ByteSourceReader<ReaderSource>>),
}

impl SliceSource {
    fn new(
        source: ReaderSource,
        compression: Option<SupportedCompression>,
        zero_copy: bool,
        reverse: bool,
    ) -> PolarsResult<Self> {
        if !zero_copy || compression.is_some() {
            let reader = ByteSourceReader::try_new(source, compression)?;
            return Ok(Self::Reader(Box::new(reader)));
        }

        Ok(Self::Chunks(match source {
            ReaderSource::Memory(cursor) => {
                let pos = cursor.position() as usize;
                ChunkSlicer::new(None, cursor.into_inner().sliced(pos..), reverse)
            },
            ReaderSource::Streaming(stream) => {
                ChunkSlicer::new(Some(stream), Buffer::new(), reverse)
            },
        }))
    }

    /// Returns the next slice, see [`ChunkSlicer::next_slice`]. A reader only reads forward.
    fn next_slice(
        &mut self,
        prev_leftover: &Buffer<u8>,
        read_size: usize,
    ) -> std::io::Result<(Buffer<u8>, usize)> {
        match self {
            Self::Chunks(slicer) => slicer.next_slice(prev_leftover, read_size),
            Self::Reader(reader) => reader.read_next_slice(
                prev_leftover,
                read_size,
                Some(prev_leftover.len() + read_size),
            ),
        }
    }

    /// Returns the rest of the input of a reader.
    fn read_to_end(
        reader: &mut ByteSourceReader<ReaderSource>,
        size_hint: Option<usize>,
    ) -> std::io::Result<Buffer<u8>> {
        Ok(reader
            .read_next_slice(&Buffer::new(), usize::MAX, size_hint)?
            .0)
    }
}

/// Slices uncompressed input as [`ByteSourceReader::read_next_slice`] does, returning the same
/// bytes, but copies only a slice that crosses into another chunk. Reversed, it slices from the
/// end of the input, and the chunks come in descending file order.
struct ChunkSlicer {
    /// The chunks after `chunk`, `None` for a single in-memory buffer.
    stream: Option<StreamBufReader>,
    /// The chunk after `chunk` if fetched already, empty at the end of the input.
    peeked: Option<Buffer<u8>>,
    chunk: Buffer<u8>,
    /// Bytes of `chunk` returned so far, from its end if reversed.
    pos: usize,
    reverse: bool,
}

impl ChunkSlicer {
    fn new(stream: Option<StreamBufReader>, chunk: Buffer<u8>, reverse: bool) -> Self {
        Self {
            stream,
            peeked: None,
            chunk,
            pos: 0,
            reverse,
        }
    }

    /// Returns true if `chunk` is the last chunk.
    fn is_last_chunk(&mut self) -> std::io::Result<bool> {
        let Some(stream) = self.stream.as_mut() else {
            return Ok(true);
        };
        if self.peeked.is_none() {
            self.peeked = Some(stream.next_buffer()?);
        }
        Ok(self.peeked.as_ref().is_some_and(|x| x.is_empty()))
    }

    /// Moves to the next chunk. Returns false at the end of the input.
    fn next_chunk(&mut self) -> std::io::Result<bool> {
        if self.is_last_chunk()? {
            return Ok(false);
        }
        // Fetched chunks are never empty: an empty buffer is the end of the input.
        self.chunk = self.peeked.take().unwrap();
        self.pos = 0;
        Ok(true)
    }

    /// Returns `prev_leftover` followed by up to `read_size` new bytes (preceded by them if
    /// reversed), and the number of new bytes, fewer only at the end of the input.
    /// `prev_leftover` is empty or a suffix (prefix if reversed) of the last slice returned.
    fn next_slice(
        &mut self,
        prev_leftover: &Buffer<u8>,
        read_size: usize,
    ) -> std::io::Result<(Buffer<u8>, usize)> {
        let prev_len = prev_leftover.len();
        if prev_len == 0 && self.pos == self.chunk.len() {
            self.next_chunk()?;
        }

        let left = self.chunk.len() - self.pos;
        // The leftover is the last bytes taken from `chunk`, so the slice is a part of it.
        if prev_len <= self.pos && (left >= read_size || self.is_last_chunk()?) {
            let n = left.min(read_size);
            let range = if self.reverse {
                left - n..left + prev_len
            } else {
                self.pos - prev_len..self.pos + n
            };
            let slice = self.chunk.clone().sliced(range);
            debug_assert!(if self.reverse {
                slice[n..] == prev_leftover[..]
            } else {
                slice[..prev_len] == prev_leftover[..]
            });
            self.pos += n;
            return Ok((slice, n));
        }

        // The slice spans chunks: copy it.
        let mut new_bytes = Vec::new();
        let mut n = 0;
        while n < read_size {
            if self.pos == self.chunk.len() && !self.next_chunk()? {
                break;
            }
            let take = (read_size - n).min(self.chunk.len() - self.pos);
            let range = if self.reverse {
                let left = self.chunk.len() - self.pos;
                left - take..left
            } else {
                self.pos..self.pos + take
            };
            new_bytes.push(self.chunk.clone().sliced(range));
            self.pos += take;
            n += take;
        }

        let mut buf = Vec::with_capacity(prev_len + n);
        if self.reverse {
            new_bytes
                .iter()
                .rev()
                .for_each(|x| buf.extend_from_slice(x));
            buf.extend_from_slice(prev_leftover);
        } else {
            buf.extend_from_slice(prev_leftover);
            new_bytes.iter().for_each(|x| buf.extend_from_slice(x));
        }
        Ok((Buffer::from_vec(buf), n))
    }
}

/// Produces LineBatches from a [`SliceSource`].
struct LineBatchProducer {
    reader: SliceSource,
    reverse: bool,
    row_skipper: RowSkipper,
    use_prefetch_l2: bool,
    fixed_read_size: Option<NonZeroUsize>,
    full_input_opt: Option<(Buffer<u8>, usize)>,
    prev_leftover: Buffer<u8>,
    read_size: usize,
    /// Without it, the read size grows with every slice read, skipped rows included.
    slice_ramp: Option<SliceRamp>,
    chunk_idx: usize,
    finished: bool,
}

impl LineBatchProducer {
    fn new(
        mut reader: SliceSource,
        reverse: bool,
        row_skipper: RowSkipper,
        uncompressed_file_size_hint: Option<usize>,
        use_prefetch_l2: bool,
        slice_ramp: Option<SliceRamp>,
        verbose: bool,
    ) -> PolarsResult<Self> {
        let fixed_read_size = std::env::var("POLARS_FORCE_NDJSON_READ_SIZE")
            .map(|x| {
                x.parse::<NonZeroUsize>().ok().unwrap_or_else(|| {
                    panic!("invalid value for POLARS_FORCE_NDJSON_READ_SIZE: {x}")
                })
            })
            .ok();

        let read_size = match (fixed_read_size, &slice_ramp) {
            (Some(x), _) => x.get(),
            (None, Some(ramp)) => ramp.read_size(ramp.batches_sent.load(Ordering::Relaxed)),
            (None, None) => ByteSourceReader::<ReaderSource>::initial_read_size(),
        };

        if verbose {
            eprintln!(
                "[NDJson LineBatchDistributor]: \
                n_rows_to_skip: {}, \
                reverse: {reverse}, \
                fixed_read_size: {fixed_read_size:?}",
                row_skipper.cfg_n_rows_to_skip,
            );
        }

        let full_input_opt = match &mut reader {
            // A reader only reads forward, so a negative slice reads the whole input first.
            SliceSource::Reader(byte_reader) if reverse => {
                debug_assert!(
                    !byte_reader.is_compressed(),
                    "Negative slicing and decompression risk OOM, should be handled on higher level."
                );
                let full_input =
                    SliceSource::read_to_end(byte_reader, uncompressed_file_size_hint)?;
                let offset = full_input.len();
                Some((full_input, offset))
            },
            _ => None,
        };

        Ok(Self {
            reader,
            reverse,
            row_skipper,
            use_prefetch_l2,
            fixed_read_size,
            full_input_opt,
            prev_leftover: Buffer::new(),
            read_size,
            slice_ramp,
            chunk_idx: 0,
            finished: false,
        })
    }

    fn next_batch(&mut self) -> PolarsResult<Option<LineBatch>> {
        if self.finished {
            return Ok(None);
        }

        loop {
            let (mem_slice, bytes_read) =
                if let Some((full_input, offset)) = self.full_input_opt.as_mut() {
                    let new_offset = offset.saturating_sub(self.read_size);
                    let bytes_read = *offset - new_offset;
                    let new_slice = full_input
                        .clone()
                        .sliced(new_offset..(*offset + self.prev_leftover.len()));
                    *offset = new_offset;
                    (new_slice, bytes_read)
                } else {
                    self.reader
                        .next_slice(&self.prev_leftover, self.read_size)?
                };

            if mem_slice.is_empty() {
                self.finished = true;
                return Ok(None);
            }

            if self.use_prefetch_l2 {
                prefetch_l2(&mem_slice);
            }

            let is_eof = bytes_read == 0;
            let (batch, unconsumed_offset) = process_chunk(
                mem_slice.clone(),
                is_eof,
                self.reverse,
                &mut self.chunk_idx,
                &mut self.row_skipper,
            );

            if is_eof {
                self.finished = true;
                return Ok(batch);
            }

            if let Some(offset) = unconsumed_offset {
                self.prev_leftover = if self.reverse {
                    mem_slice.sliced(..offset)
                } else {
                    mem_slice.sliced(offset..)
                };
            } else {
                if self.fixed_read_size.is_none() {
                    self.read_size = self.read_size.saturating_mul(2);
                }
                self.prev_leftover = mem_slice;
                continue;
            }

            if self.read_size < ByteSourceReader::<ReaderSource>::ideal_read_size()
                && self.fixed_read_size.is_none()
            {
                match &self.slice_ramp {
                    None => self.read_size *= 4,
                    Some(ramp) if batch.is_some() => {
                        let sent = ramp.batches_sent.fetch_add(1, Ordering::Relaxed) + 1;
                        self.read_size = self.read_size.max(ramp.read_size(sent));
                    },
                    Some(_) => {},
                }
            }

            if batch.is_some() {
                return Ok(batch);
            }
        }
    }

    fn n_rows_skipped(&self) -> usize {
        self.row_skipper.n_rows_skipped
    }
}

/// Processes a raw buffer and returns a newline-aligned batch and the matching offset.
fn process_chunk(
    chunk: Buffer<u8>,
    is_eof: bool,
    reverse: bool,
    chunk_idx: &mut usize,
    row_skipper: &mut RowSkipper,
) -> (Option<LineBatch>, Option<usize>) {
    let len = chunk.len();
    if len == 0 {
        return (None, None);
    }

    let unconsumed_offset = if is_eof {
        Some(0)
    } else if reverse {
        memchr::memchr(LF, &chunk)
    } else {
        memchr::memrchr(LF, &chunk)
    }
    .map(|offset| cmp::min(offset + 1, len));

    let batch = if let Some(offset) = unconsumed_offset {
        let line_chunk = if is_eof {
            // Consume full input in EOF case.
            chunk
        } else if reverse {
            chunk.sliced(offset..)
        } else {
            chunk.sliced(..offset)
        };

        // Since this path is only executed if at least one line is found or EOF, we guarantee that
        // `skip_rows` will always make progress.
        let batch_chunk = row_skipper.skip_rows(line_chunk);

        if !batch_chunk.is_empty() {
            let batch = LineBatch {
                bytes: batch_chunk,
                chunk_idx: *chunk_idx,
            };
            *chunk_idx += 1;
            Some(batch)
        } else {
            None
        }
    } else {
        None
    };

    (batch, unconsumed_offset)
}

pub(super) struct RowSkipper {
    /// Configured number of rows to skip. This MUST NOT be mutated during runtime.
    pub(super) cfg_n_rows_to_skip: usize,
    /// Number of rows skipped so far.
    pub(super) n_rows_skipped: usize,
    pub(super) reverse: bool,
    /// Empty / whitespace lines are not counted for ndjson, but are counted for scan_lines.
    pub(super) is_line: fn(&[u8]) -> bool,
}

impl RowSkipper {
    /// Takes `chunk` which contains N lines and consumes min(N, M) lines, where M is the number of
    /// lines that have not yet been skipped.
    ///
    /// `chunk` is expected in the form "line_a\nline_b\nline_c(\n)?" regardless of `reverse`. The
    /// returned bytes are the remaining whole lines.
    fn skip_rows(&mut self, chunk: Buffer<u8>) -> Buffer<u8> {
        if self.n_rows_skipped >= self.cfg_n_rows_to_skip || chunk.is_empty() {
            return chunk;
        }

        if self.reverse {
            self._skip_rows_backward(chunk)
        } else {
            self._skip_rows_forward(chunk)
        }
    }

    fn _skip_rows_forward(&mut self, chunk: Buffer<u8>) -> Buffer<u8> {
        let len = chunk.len();
        // The last line of the input may have no `\n`.
        let unterminated_end = (chunk.last() != Some(&LF)).then_some(len);
        let mut start = 0;

        for end in memchr::memchr_iter(LF, &chunk).chain(unterminated_end) {
            if (self.is_line)(&chunk[start..end]) {
                self.n_rows_skipped += 1;

                if self.n_rows_skipped >= self.cfg_n_rows_to_skip {
                    return chunk.sliced(cmp::min(end + 1, len)..);
                }
            }
            start = end + 1;
        }

        Buffer::new()
    }

    fn _skip_rows_backward(&mut self, chunk: Buffer<u8>) -> Buffer<u8> {
        // A final `\n` ends the last line.
        let mut end = chunk.len() - (chunk.last() == Some(&LF)) as usize;

        for start in memchr::memrchr_iter(LF, &chunk[..end])
            .map(|i| i + 1)
            .chain([0])
        {
            if (self.is_line)(&chunk[start..end]) {
                self.n_rows_skipped += 1;

                if self.n_rows_skipped >= self.cfg_n_rows_to_skip {
                    return chunk.sliced(0..start);
                }
            }
            end = start.saturating_sub(1);
        }

        Buffer::new()
    }
}
