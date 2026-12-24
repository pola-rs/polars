//! This module implements the `DELTA_BINARY_PACKED` encoding.
//!
//! For performance reasons this is done without iterators. Instead, we have `gather_n` functions
//! and a `DeltaGatherer` trait. These allow efficient decoding and mapping of the decoded values.
//!
//! Full information on the delta encoding can be found on the Apache Parquet Format repository.
//!
//! <https://github.com/apache/parquet-format/blob/e517ac4dbe08d518eb5c2e58576d4c711973db94/Encodings.md#delta-encoding-delta_binary_packed--5>
//!
//! Delta encoding compresses sequential integer values by encoding the first value and the
//! differences between consecutive values. This variant encodes the data into `Block`s and
//! `MiniBlock`s.
//!
//! - A `Block` contains a minimum delta, bitwidths and one or more miniblocks.
//! - A `MiniBlock` contains many deltas that are encoded in [`bitpacked`] encoding.
//!
//! The decoder keeps track of the last value and calculates a new value with the following
//! function.
//!
//! ```text
//! NextValue(Delta) = {
//!     Value = Decoder.LastValue + Delta + Block.MinDelta
//!     Decoder.LastValue = Value
//!     return Value
//! }
//! ```
//!
//! Note that all these additions need to be wrapping.

use super::super::{bitpacked, uleb128, zigzag_leb128};
use crate::parquet::encoding::bitpacked::{Unpackable, Unpacked};
use crate::parquet::error::{ParquetError, ParquetResult};

const MAX_BITWIDTH: u8 = 64;

/// Decoder of parquets' `DELTA_BINARY_PACKED`.
#[derive(Debug)]
pub struct Decoder<'a> {
    num_miniblocks_per_block: usize,
    values_per_block: usize,

    values_remaining: usize,

    last_value: i64,

    values: &'a [u8],

    block: Block<'a>,
}

#[derive(Debug)]
struct Block<'a> {
    min_delta: i64,

    /// Bytes that give the `num_bits` for the [`bitpacked::Decoder`].
    ///
    /// Invariant: `bitwidth[i] <= MAX_BITWIDTH` for all `i`
    bitwidths: &'a [u8],
    values_remaining: usize,
    miniblock: MiniBlock<'a>,
}

#[derive(Debug)]
struct MiniBlock<'a> {
    decoder: bitpacked::Decoder<'a, u64>,
    buffered: <u64 as Unpackable>::Unpacked,
    unpacked_start: usize,
    unpacked_end: usize,
}

pub trait DeltaGatherer {
    type Target: std::fmt::Debug;

    fn target_len(&self, target: &Self::Target) -> usize;
    fn target_reserve(&self, target: &mut Self::Target, n: usize);

    /// Gather one element with value `v` into `target`.
    fn gather_one(&mut self, target: &mut Self::Target, v: i64) -> ParquetResult<()>;

    /// Gather `num_repeats` elements into `target`.
    ///
    /// The first value is `v` and the `n`-th value is `v + (n-1)*delta`.
    fn gather_constant(
        &mut self,
        target: &mut Self::Target,
        v: i64,
        delta: i64,
        num_repeats: usize,
    ) -> ParquetResult<()> {
        for i in 0..num_repeats {
            self.gather_one(target, v + (i as i64) * delta)?;
        }
        Ok(())
    }
    /// Gather a `slice` of elements into `target`.
    fn gather_slice(&mut self, target: &mut Self::Target, slice: &[i64]) -> ParquetResult<()> {
        for &v in slice {
            self.gather_one(target, v)?;
        }
        Ok(())
    }
    /// Gather a `chunk` of elements into `target`.
    fn gather_chunk(&mut self, target: &mut Self::Target, chunk: &[i64; 64]) -> ParquetResult<()> {
        self.gather_slice(target, chunk)
    }
}

/// Gather the rest of the [`bitpacked::Decoder`] into `target`
fn gather_bitpacked<G: DeltaGatherer>(
    target: &mut G::Target,
    min_delta: i64,
    last_value: &mut i64,
    mut decoder: bitpacked::Decoder<u64>,
    gatherer: &mut G,
) -> ParquetResult<()> {
    let mut chunked = decoder.chunked();
    for mut chunk in chunked.by_ref() {
        for value in &mut chunk {
            *last_value = last_value
                .wrapping_add(*value as i64)
                .wrapping_add(min_delta);
            *value = *last_value as u64;
        }

        let chunk = bytemuck::cast_ref(&chunk);
        gatherer.gather_chunk(target, chunk)?;
    }

    if let Some((mut chunk, length)) = chunked.remainder() {
        let slice = &mut chunk[..length];

        for value in slice.iter_mut() {
            *last_value = last_value
                .wrapping_add(*value as i64)
                .wrapping_add(min_delta);
            *value = *last_value as u64;
        }

        let slice = bytemuck::cast_slice(slice);
        gatherer.gather_slice(target, slice)?;
    }

    Ok(())
}

/// Gather an entire [`MiniBlock`] into `target`
fn gather_miniblock<G: DeltaGatherer>(
    target: &mut G::Target,
    min_delta: i64,
    bitwidth: u8,
    values: &[u8],
    values_per_miniblock: usize,
    last_value: &mut i64,
    gatherer: &mut G,
) -> ParquetResult<()> {
    let bitwidth = bitwidth as usize;

    if bitwidth == 0 {
        let v = last_value.wrapping_add(min_delta);
        gatherer.gather_constant(target, v, min_delta, values_per_miniblock)?;
        *last_value = last_value.wrapping_add(min_delta * values_per_miniblock as i64);
        return Ok(());
    }

    debug_assert!(bitwidth <= 64);
    debug_assert_eq!((bitwidth * values_per_miniblock).div_ceil(8), values.len());

    let start_length = gatherer.target_len(target);
    gather_bitpacked(
        target,
        min_delta,
        last_value,
        bitpacked::Decoder::new(values, bitwidth, values_per_miniblock),
        gatherer,
    )?;
    let target_length = gatherer.target_len(target);

    debug_assert_eq!(target_length - start_length, values_per_miniblock);

    Ok(())
}

/// Gather an entire [`Block`] into `target`
fn gather_block<'a, G: DeltaGatherer>(
    target: &mut G::Target,
    num_miniblocks: usize,
    values_per_miniblock: usize,
    mut values: &'a [u8],
    last_value: &mut i64,
    gatherer: &mut G,
) -> ParquetResult<&'a [u8]> {
    let (min_delta, consumed) = zigzag_leb128::decode(values);
    values = &values[consumed..];
    let bitwidths;
    (bitwidths, values) = values
        .split_at_checked(num_miniblocks)
        .ok_or_else(|| ParquetError::oos("Not enough bitwidths available in delta encoding"))?;

    gatherer.target_reserve(target, num_miniblocks * values_per_miniblock);
    for &bitwidth in bitwidths {
        let miniblock;
        (miniblock, values) = values
            .split_at_checked((bitwidth as usize * values_per_miniblock).div_ceil(8))
            .ok_or_else(|| ParquetError::oos("Not enough bytes for miniblock in delta encoding"))?;
        gather_miniblock(
            target,
            min_delta,
            bitwidth,
            miniblock,
            values_per_miniblock,
            last_value,
            gatherer,
        )?;
    }

    Ok(values)
}

/// Skip the encoded miniblocks and return the following bytes and the last block's unused widths.
/// Validate used bit widths up front so the decoder can rely on them when unpacking.
fn skip_blocks(
    mut values: &[u8],
    mut remaining_miniblocks: usize,
    num_miniblocks_per_block: usize,
    values_per_miniblock: usize,
) -> ParquetResult<(&[u8], &[u8])> {
    let mut last_unused_widths: &[u8] = &[];
    while remaining_miniblocks > 0 {
        // The last block may have arbitrary widths for unused miniblocks, but no bodies for them.
        let num_miniblocks = num_miniblocks_per_block.min(remaining_miniblocks);

        // Block: <min delta> <list of bit widths of miniblocks> <miniblocks>
        let (_, consumed) = zigzag_leb128::decode(values);
        values = values
            .get(consumed..)
            .ok_or_else(|| ParquetError::oos("No min-delta value in delta encoding miniblock"))?;
        let (bitwidths, packed) = values
            .split_at_checked(num_miniblocks_per_block)
            .ok_or_else(|| ParquetError::oos("Not enough bitwidths available in delta encoding"))?;
        let (used, unused) = bitwidths.split_at(num_miniblocks);
        last_unused_widths = unused;
        let mut width_sum = 0usize;
        for &width in used {
            if width > MAX_BITWIDTH {
                return Err(ParquetError::oos(format!(
                    "Delta encoding miniblock with bitwidth {width} higher than maximum {MAX_BITWIDTH} bits",
                )));
            }
            width_sum += usize::from(width);
        }
        values = width_sum
            .checked_mul(values_per_miniblock / 8)
            .and_then(|bytes| packed.get(bytes..))
            .ok_or_else(|| {
                ParquetError::oos("Not enough bytes for all bitpacked values in delta encoding")
            })?;
        remaining_miniblocks -= num_miniblocks;
    }
    Ok((values, last_unused_widths))
}

impl<'a> Decoder<'a> {
    /// Decode at most `max_values` of an embedded stream, whose end must be unambiguous.
    pub(crate) fn try_new(
        values: &'a [u8],
        max_values: Option<usize>,
    ) -> ParquetResult<(Self, &'a [u8])> {
        Self::try_new_inner(values, max_values, false)
    }

    /// A page can stop at its value count, but clamping must not leave encoded bytes behind.
    pub(crate) fn try_new_page(values: &'a [u8], num_values: usize) -> ParquetResult<Self> {
        Self::try_new_inner(values, Some(num_values), true).map(|(decoder, _)| decoder)
    }

    fn try_new_inner(
        mut values: &'a [u8],
        max_values: Option<usize>,
        page: bool,
    ) -> ParquetResult<(Self, &'a [u8])> {
        let header_err = || ParquetError::oos("Insufficient bytes for Delta encoding header");
        let valid_varint = |bytes: &[u8]| {
            bytes
                .iter()
                .take(10)
                .position(|&byte| byte < 0x80)
                .is_some_and(|idx| idx < 9 || bytes[idx] <= 1)
        };

        // header:
        // <block size in values> <number of miniblocks in a block> <total value count> <first value>

        let (values_per_block, consumed) = uleb128::decode(values);
        let values_per_block = values_per_block as usize;
        values = values.get(consumed..).ok_or_else(header_err)?;

        let (num_miniblocks_per_block, consumed) = uleb128::decode(values);
        let num_miniblocks_per_block = num_miniblocks_per_block as usize;
        values = values.get(consumed..).ok_or_else(header_err)?;

        if !valid_varint(values) {
            return Err(header_err());
        }
        let (claimed_count, consumed) = uleb128::decode(values);
        let claimed_count = claimed_count as usize;
        values = values.get(consumed..).ok_or_else(header_err)?;

        let total_count = claimed_count.min(max_values.unwrap_or(claimed_count));
        // A count that uses more bytes than the page count can consume the first value.
        if claimed_count > total_count && consumed > (total_count.max(1).ilog2() / 7 + 1) as usize {
            return Err(ParquetError::oos(
                "Delta encoding count varint extends beyond page count width",
            ));
        }
        if total_count > 0 && !valid_varint(values) {
            return Err(header_err());
        }
        let (first_value, consumed) = zigzag_leb128::decode(values);
        values = values.get(consumed..).ok_or_else(header_err)?;

        if values_per_block == 0
            || num_miniblocks_per_block == 0
            || !values_per_block.is_multiple_of(128)
            || !values_per_block.is_multiple_of(num_miniblocks_per_block)
            || !(values_per_block / num_miniblocks_per_block).is_multiple_of(32)
        {
            return Err(ParquetError::oos("Invalid Delta encoding block dimensions"));
        }
        let values_per_miniblock = values_per_block / num_miniblocks_per_block;

        // The first value is in the header. Only subsequent deltas occupy miniblocks.
        let miniblocks_for = |count: usize| count.saturating_sub(1).div_ceil(values_per_miniblock);

        let num_miniblocks = miniblocks_for(total_count);
        let (rem, last_unused_widths) = skip_blocks(
            values,
            num_miniblocks,
            num_miniblocks_per_block,
            values_per_miniblock,
        )?;
        let values = &values[..values.len() - rem.len()];

        if claimed_count > total_count && page && !rem.is_empty() {
            return Err(ParquetError::oos(
                "Trailing bytes in delta-encoded integer page",
            ));
        }
        // Embedded streams need a proven end to locate the next stream. Extra claimed values
        // end at the same byte only if they fit unused miniblocks with zero width.
        if claimed_count > total_count
            && !page
            && !last_unused_widths
                .get(..miniblocks_for(claimed_count) - num_miniblocks)
                .is_some_and(|widths| widths.iter().all(|&width| width == 0))
        {
            return Err(ParquetError::oos(format!(
                "Delta encoding header claims {claimed_count} values, but its page holds at most {total_count}",
            )));
        }

        let decoder = Self {
            num_miniblocks_per_block,
            values_per_block,
            values_remaining: total_count.saturating_sub(1),
            last_value: first_value,
            values,

            block: Block {
                // @NOTE:
                // We add one delta=0 into the buffered block which allows us to
                // prepend like the `first_value` is just any normal value.
                //
                // This is a bit of a hack, but makes the rest of the logic
                // **A LOT** simpler.
                values_remaining: usize::from(total_count > 0),
                min_delta: 0,
                bitwidths: &[],
                miniblock: MiniBlock {
                    decoder: bitpacked::Decoder::try_new_allow_zero(&[], 0, 1)?,
                    buffered: <u64 as Unpackable>::Unpacked::zero(),
                    unpacked_start: 0,
                    unpacked_end: 0,
                },
            },
        };

        Ok((decoder, rem))
    }

    /// Consume a new [`Block`] from `self.values`.
    fn consume_block(&mut self) {
        // @NOTE: All the panics here should be prevented in the `Decoder::try_new`.

        debug_assert!(!self.values.is_empty());

        let values_per_miniblock = self.values_per_miniblock();

        let length = usize::min(self.values_remaining, self.values_per_block);
        let actual_num_miniblocks = usize::min(
            self.num_miniblocks_per_block,
            length.div_ceil(values_per_miniblock),
        );

        debug_assert!(actual_num_miniblocks > 0);

        // <min delta> <list of bitwidths of miniblocks> <miniblocks>

        let (min_delta, consumed) = zigzag_leb128::decode(self.values);

        self.values = &self.values[consumed..];
        let (bitwidths, remainder) = self.values.split_at(self.num_miniblocks_per_block);

        let first_bitwidth = bitwidths[0];
        let bitwidths = &bitwidths[1..actual_num_miniblocks];
        debug_assert!(first_bitwidth <= MAX_BITWIDTH);
        let first_bitwidth = first_bitwidth as usize;

        let values_in_first_miniblock = usize::min(length, values_per_miniblock);
        let num_allocated_bytes = (first_bitwidth * values_per_miniblock).div_ceil(8);
        let num_actual_bytes = (first_bitwidth * values_in_first_miniblock).div_ceil(8);
        let (bytes, remainder) = remainder.split_at(num_allocated_bytes);
        let bytes = &bytes[..num_actual_bytes];

        let decoder =
            bitpacked::Decoder::new_allow_zero(bytes, first_bitwidth, values_in_first_miniblock);

        self.block = Block {
            min_delta,
            bitwidths,
            values_remaining: length,
            miniblock: MiniBlock {
                decoder,
                // We can leave this as it should not be read before it is updated
                buffered: self.block.miniblock.buffered,
                unpacked_start: 0,
                unpacked_end: 0,
            },
        };

        self.values_remaining -= length;
        self.values = remainder;
    }

    /// Gather `n` elements from the current [`MiniBlock`] to `target`
    fn gather_miniblock_n_into<G: DeltaGatherer>(
        &mut self,
        target: &mut G::Target,
        mut n: usize,
        gatherer: &mut G,
    ) -> ParquetResult<()> {
        debug_assert!(n > 0);
        debug_assert!(self.miniblock_len() >= n);

        // If the `num_bits == 0`, the delta is constant and equal to `min_delta`. The
        // `bitpacked::Decoder` basically only keeps track of the length.
        if self.block.miniblock.decoder.num_bits() == 0 {
            let num_repeats = usize::min(self.miniblock_len(), n);
            let v = self.last_value.wrapping_add(self.block.min_delta);
            gatherer.gather_constant(target, v, self.block.min_delta, num_repeats)?;
            self.last_value = self
                .last_value
                .wrapping_add(self.block.min_delta * num_repeats as i64);
            self.block.miniblock.decoder.length -= num_repeats;
            return Ok(());
        }

        if self.block.miniblock.unpacked_start < self.block.miniblock.unpacked_end {
            let length = usize::min(
                n,
                self.block.miniblock.unpacked_end - self.block.miniblock.unpacked_start,
            );
            self.block.miniblock.buffered
                [self.block.miniblock.unpacked_start..self.block.miniblock.unpacked_start + length]
                .iter_mut()
                .for_each(|v| {
                    self.last_value = self
                        .last_value
                        .wrapping_add(*v as i64)
                        .wrapping_add(self.block.min_delta);
                    *v = self.last_value as u64;
                });
            gatherer.gather_slice(
                target,
                bytemuck::cast_slice(
                    &self.block.miniblock.buffered[self.block.miniblock.unpacked_start
                        ..self.block.miniblock.unpacked_start + length],
                ),
            )?;
            n -= length;
            self.block.miniblock.unpacked_start += length;
        }

        if n == 0 {
            return Ok(());
        }

        const ITEMS_PER_PACK: usize = <<u64 as Unpackable>::Unpacked as Unpacked<u64>>::LENGTH;
        for _ in 0..n / ITEMS_PER_PACK {
            let mut chunk = self.block.miniblock.decoder.chunked().next().unwrap();
            chunk.iter_mut().for_each(|v| {
                self.last_value = self
                    .last_value
                    .wrapping_add(*v as i64)
                    .wrapping_add(self.block.min_delta);
                *v = self.last_value as u64;
            });
            gatherer.gather_chunk(target, bytemuck::cast_ref(&chunk))?;
            n -= ITEMS_PER_PACK;
        }

        if n == 0 {
            return Ok(());
        }

        let Some((chunk, len)) = self.block.miniblock.decoder.chunked().next_inexact() else {
            debug_assert_eq!(n, 0);
            self.block.miniblock.buffered = <u64 as Unpackable>::Unpacked::zero();
            self.block.miniblock.unpacked_start = 0;
            self.block.miniblock.unpacked_end = 0;
            return Ok(());
        };

        self.block.miniblock.buffered = chunk;
        self.block.miniblock.unpacked_start = 0;
        self.block.miniblock.unpacked_end = len;

        if n > 0 {
            let length = usize::min(n, self.block.miniblock.unpacked_end);
            self.block.miniblock.buffered[..length]
                .iter_mut()
                .for_each(|v| {
                    self.last_value = self
                        .last_value
                        .wrapping_add(*v as i64)
                        .wrapping_add(self.block.min_delta);
                    *v = self.last_value as u64;
                });
            gatherer.gather_slice(
                target,
                bytemuck::cast_slice(&self.block.miniblock.buffered[..length]),
            )?;
            self.block.miniblock.unpacked_start = length;
        }

        Ok(())
    }

    /// Gather `n` elements from the current [`Block`] to `target`
    fn gather_block_n_into<G: DeltaGatherer>(
        &mut self,
        target: &mut G::Target,
        n: usize,
        gatherer: &mut G,
    ) -> ParquetResult<()> {
        let values_per_miniblock = self.values_per_miniblock();

        debug_assert!(n <= self.values_per_block);
        debug_assert!(self.values_per_block >= values_per_miniblock);
        debug_assert_eq!(self.values_per_block % values_per_miniblock, 0);

        let mut n = usize::min(self.block.values_remaining, n);

        if n == 0 {
            return Ok(());
        }

        let miniblock_len = self.miniblock_len();
        if n < miniblock_len {
            self.gather_miniblock_n_into(target, n, gatherer)?;
            debug_assert_eq!(self.miniblock_len(), miniblock_len - n);
            self.block.values_remaining -= n;
            return Ok(());
        }

        if miniblock_len > 0 {
            self.gather_miniblock_n_into(target, miniblock_len, gatherer)?;
            n -= miniblock_len;
            self.block.values_remaining -= miniblock_len;
        }

        while n >= values_per_miniblock {
            let bitwidth = self.block.bitwidths[0];
            self.block.bitwidths = &self.block.bitwidths[1..];

            let miniblock;
            (miniblock, self.values) = self
                .values
                .split_at((bitwidth as usize * values_per_miniblock).div_ceil(8));
            gather_miniblock(
                target,
                self.block.min_delta,
                bitwidth,
                miniblock,
                values_per_miniblock,
                &mut self.last_value,
                gatherer,
            )?;
            n -= values_per_miniblock;
            self.block.values_remaining -= values_per_miniblock;
        }

        if n == 0 {
            return Ok(());
        }

        if !self.block.bitwidths.is_empty() {
            let bitwidth = self.block.bitwidths[0];
            self.block.bitwidths = &self.block.bitwidths[1..];

            if bitwidth > MAX_BITWIDTH {
                return Err(ParquetError::oos(format!(
                    "Delta encoding bitwidth '{bitwidth}' is larger than maximum {MAX_BITWIDTH})"
                )));
            }

            let length = usize::min(values_per_miniblock, self.block.values_remaining);

            let num_allocated_bytes = (bitwidth as usize * values_per_miniblock).div_ceil(8);
            let num_actual_bytes = (bitwidth as usize * length).div_ceil(8);

            let miniblock;
            (miniblock, self.values) =
                self.values
                    .split_at_checked(num_allocated_bytes)
                    .ok_or(ParquetError::oos(
                        "Not enough space for delta encoded miniblock",
                    ))?;

            let miniblock = &miniblock[..num_actual_bytes];

            let decoder =
                bitpacked::Decoder::try_new_allow_zero(miniblock, bitwidth as usize, length)?;
            self.block.miniblock = MiniBlock {
                decoder,
                buffered: self.block.miniblock.buffered,
                unpacked_start: 0,
                unpacked_end: 0,
            };

            if n > 0 {
                self.gather_miniblock_n_into(target, n, gatherer)?;
                self.block.values_remaining -= n;
            }
        }

        Ok(())
    }

    /// Gather `n` elements to `target`
    pub fn gather_n_into<G: DeltaGatherer>(
        &mut self,
        target: &mut G::Target,
        mut n: usize,
        gatherer: &mut G,
    ) -> ParquetResult<()> {
        n = usize::min(n, self.len());

        if n == 0 {
            return Ok(());
        }

        let values_per_miniblock = self.values_per_block / self.num_miniblocks_per_block;

        let start_num_values_remaining = self.block.values_remaining;
        if n <= self.block.values_remaining {
            self.gather_block_n_into(target, n, gatherer)?;
            debug_assert_eq!(self.block.values_remaining, start_num_values_remaining - n);
            return Ok(());
        }

        n -= self.block.values_remaining;
        self.gather_block_n_into(target, self.block.values_remaining, gatherer)?;
        debug_assert_eq!(self.block.values_remaining, 0);

        while usize::min(n, self.values_remaining) >= self.values_per_block {
            self.values = gather_block(
                target,
                self.num_miniblocks_per_block,
                values_per_miniblock,
                self.values,
                &mut self.last_value,
                gatherer,
            )?;
            n -= self.values_per_block;
            self.values_remaining -= self.values_per_block;
        }

        if n == 0 {
            return Ok(());
        }

        self.consume_block();
        self.gather_block_n_into(target, n, gatherer)?;

        Ok(())
    }

    /// Extends `target` with the next `n` values, each mapped by `f`.
    pub(crate) fn collect_n<T: std::fmt::Debug>(
        &mut self,
        target: &mut Vec<T>,
        n: usize,
        f: impl Fn(i64) -> T,
    ) -> ParquetResult<()> {
        struct ExtendGatherer<F>(F);

        impl<T: std::fmt::Debug, F: Fn(i64) -> T> DeltaGatherer for ExtendGatherer<F> {
            type Target = Vec<T>;

            fn target_len(&self, target: &Self::Target) -> usize {
                target.len()
            }

            fn target_reserve(&self, _target: &mut Self::Target, _n: usize) {}

            fn gather_one(&mut self, target: &mut Self::Target, v: i64) -> ParquetResult<()> {
                target.push((self.0)(v));
                Ok(())
            }

            fn gather_slice(
                &mut self,
                target: &mut Self::Target,
                slice: &[i64],
            ) -> ParquetResult<()> {
                target.extend(slice.iter().map(|&v| (self.0)(v)));
                Ok(())
            }

            fn gather_constant(
                &mut self,
                target: &mut Self::Target,
                v: i64,
                delta: i64,
                num_repeats: usize,
            ) -> ParquetResult<()> {
                target.extend(
                    (0..num_repeats)
                        .map(|i| (self.0)(v.wrapping_add((i as i64).wrapping_mul(delta)))),
                );
                Ok(())
            }
        }

        self.gather_n_into(target, n, &mut ExtendGatherer(f))
    }

    #[cfg(test)]
    pub(crate) fn collect<E: FromIterator<i64>>(mut self) -> ParquetResult<E> {
        let mut values = Vec::with_capacity(self.len());
        self.collect_n(&mut values, self.len(), |v| v)?;
        Ok(values.into_iter().collect())
    }

    pub fn len(&self) -> usize {
        self.values_remaining + self.block.values_remaining
    }

    fn values_per_miniblock(&self) -> usize {
        debug_assert_eq!(self.values_per_block % self.num_miniblocks_per_block, 0);
        self.values_per_block / self.num_miniblocks_per_block
    }

    fn miniblock_len(&self) -> usize {
        self.block.miniblock.unpacked_end - self.block.miniblock.unpacked_start
            + self.block.miniblock.decoder.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_examples() {
        // Each header starts with block size 128, four miniblocks, a count, and first value 1.
        let cases: &[(&[u8], &[i64], &[u8])] = &[
            // Generated by parquet-rs.
            (&[128, 1, 4, 1, 2], &[1], &[]),
            // Spark 3.1.1: min delta 1, all miniblock widths zero.
            (&[128, 1, 4, 5, 2, 2, 0, 0, 0, 0], &[1, 2, 3, 4, 5], &[]),
            // Spark 3.1.1: min delta -4, first miniblock width 3, then three unused widths.
            (
                &[
                    128, 1, 4, 6, 2, 7, 3, 0, 0, 0, 0b01101101, 0b00001011, 0, 0, 0, 0, 0, 0, 0, 0,
                    0, 0, 1, 2, 3,
                ],
                &[1, 2, 3, 4, 5, 1],
                &[1, 2, 3],
            ),
        ];
        for &(data, expected, remainder) in cases {
            let (decoder, rem) = Decoder::try_new(data, None).unwrap();
            assert_eq!(decoder.collect::<Vec<_>>().unwrap(), expected);
            assert_eq!(rem, remainder);
        }
    }

    #[test]
    fn missing_or_incomplete_first_value() {
        for data in [
            &[128, 1, 4, 0x81, 0x0e][..], // The count consumes the first value.
            &[128, 1, 4, 1],
            &[128, 1, 4, 1, 0x80],
            &[128, 1, 4, 1, 0x80, 0x80],
            &[
                128, 1, 4, 1, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 2,
            ],
            &[
                128, 1, 4, 1, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
            ],
        ] {
            assert!(Decoder::try_new(data, Some(1)).is_err());
        }

        let (decoder, _) = Decoder::try_new(&[128, 1, 4, 1], Some(0)).unwrap();
        assert_eq!(decoder.collect::<Vec<_>>().unwrap(), Vec::<i64>::new());
    }

    #[test]
    fn multiple_miniblocks() {
        // First value 50, then two miniblocks with deltas -4 and +4.
        // The unused third width 255 is permitted by the format.
        let mut data = vec![128, 1, 4, 65, 100, 7, 3, 4, 255, 0];
        data.extend([0; 12]);
        data.extend([0x88; 16]);
        data.extend([1, 2, 3]); // trailing bytes

        let mut expected = vec![50];
        expected.extend((1..=32).map(|i| 50 - 4 * i));
        expected.extend((1..=32).map(|i| -78 + 4 * i));

        let (decoder, rem) = Decoder::try_new(&data, None).unwrap();
        assert_eq!(decoder.collect::<Vec<_>>().unwrap(), expected);
        assert_eq!(rem, &[1, 2, 3]);

        // The deltas of 33 values fill one miniblock; the next one has a nonzero width.
        assert!(Decoder::try_new(&data, Some(33)).is_err());
        assert!(Decoder::try_new_page(&data[..data.len() - rem.len()], 33).is_err());
        let (bounded, bounded_rem) = Decoder::try_new(&data, Some(34)).unwrap();
        assert_eq!(bounded.collect::<Vec<_>>().unwrap(), expected[..34]);
        assert_eq!(bounded_rem, rem);
    }
}
