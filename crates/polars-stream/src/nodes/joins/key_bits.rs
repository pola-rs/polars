use std::sync::atomic::{AtomicU64, Ordering};

use num_traits::AsPrimitive;
use polars_arrow::bitmap::{Bitmap, BitmapBuilder};
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use rayon::prelude::*;

/// Other crates can enable small integers and categoricals without this crate handling them.
pub fn is_dense_dtype(dtype: &DataType) -> bool {
    match dtype {
        DataType::Int8 => cfg!(feature = "dtype-i8"),
        DataType::Int16 => cfg!(feature = "dtype-i16"),
        DataType::UInt8 => cfg!(feature = "dtype-u8"),
        DataType::UInt16 => cfg!(feature = "dtype-u16"),
        DataType::Int128 | DataType::UInt128 => false,
        dtype => dtype.is_integer() || dtype.is_temporal(),
    }
}

/// A set of integer keys, as a bit for every integer in a range. Threads share it while they
/// insert keys.
pub struct KeyBits {
    /// The start of the range, sign extended to 64 bits.
    min: u64,
    width: u64,
    words: Box<[AtomicU64]>,
}

impl KeyBits {
    /// An empty set for keys in `min..min + width`.
    pub fn new(min: i128, width: u64) -> Self {
        let num_words = usize::try_from(width.div_ceil(64)).unwrap();
        // The zeroed pages are first touched by the threads that insert the keys.
        // SAFETY: zero is a valid `AtomicU64`.
        let words = unsafe { Box::new_zeroed_slice(num_words).assume_init() };
        Self {
            min: min as u64,
            width,
            words,
        }
    }

    /// The size in bytes of a set for a range of `width` integers.
    pub fn size_for(width: u64) -> u64 {
        width.div_ceil(64) * 8
    }

    pub fn size_bytes(&self) -> usize {
        size_of_val(&*self.words)
    }

    /// The number of keys, once no thread inserts anymore. All keys must lie in the inclusive
    /// range `min..=max`, as only its part of the bits is read.
    pub fn count(&self, min: i64, max: i64) -> u64 {
        let word = |key: i64| ((key as u64).wrapping_sub(self.min) / 64) as usize;
        let words = &self.words[word(min)..=word(max)];
        let count = |words: &[AtomicU64]| -> u64 {
            let ones = |w: &AtomicU64| w.load(Ordering::Relaxed).count_ones() as u64;
            words.iter().map(ones).sum()
        };
        if words.len() <= 1 << 16 {
            return count(words);
        }
        RAYON.install(|| words.par_chunks(1 << 16).map(count).sum())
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

    /// Inserts the valid `values`. Those out of the range are left out.
    pub fn insert_values<N: AsPrimitive<u64>>(&self, values: &[N], validity: Option<&Bitmap>) {
        match validity.filter(|v| v.unset_bits() > 0) {
            None => values.iter().for_each(|v| self.insert(v.as_())),
            Some(validity) => {
                for (v, valid) in values.iter().zip(validity) {
                    if valid {
                        self.insert(v.as_());
                    }
                }
            },
        }
    }

    /// Appends which of `values` are in the set to `mask`. A null never is.
    pub fn extend_mask<N: AsPrimitive<u64>>(
        &self,
        mask: &mut BitmapBuilder,
        values: &[N],
        validity: Option<&Bitmap>,
    ) {
        let word = |chunk: &[N]| {
            chunk.iter().enumerate().fold(0u64, |word, (i, v)| {
                word | ((self.contains(v.as_()) as u64) << i)
            })
        };
        mask.reserve(values.len());
        let chunks = values.chunks_exact(64);
        let rest = chunks.remainder();
        // SAFETY: `values.len()` bits were reserved, and a word holds no bits past its length.
        unsafe {
            match validity {
                None => {
                    for chunk in chunks {
                        mask.push_word_with_len_unchecked(word(chunk), 64);
                    }
                    mask.push_word_with_len_unchecked(word(rest), rest.len());
                },
                Some(validity) => {
                    let mut valid = validity.chunks::<u64>();
                    for (chunk, valid) in chunks.zip(&mut valid) {
                        mask.push_word_with_len_unchecked(word(chunk) & valid, 64);
                    }
                    mask.push_word_with_len_unchecked(word(rest) & valid.remainder(), rest.len());
                },
            }
        }
    }
}
