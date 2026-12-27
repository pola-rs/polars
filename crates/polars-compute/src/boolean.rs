use polars_arrow::array::{Array, BooleanArray};
use polars_arrow::bitmap::bitmask::BitMask;
use polars_arrow::bitmap::{Bitmap, BitmapBuilder, binary_fold, quaternary, ternary};
use polars_arrow::datatypes::ArrowDataType;
use polars_utils::IdxSize;

/// Returns whether any of the non-null values in the array are `true`.
///
/// If there are no non-null values, None is returned.
pub fn any(arr: &BooleanArray) -> Option<bool> {
    let null_count = arr.null_count();
    if null_count == arr.len() {
        None
    } else if null_count == 0 {
        Some(arr.values().set_bits() > 0)
    } else {
        Some(arr.values().intersects_with(arr.validity().unwrap()))
    }
}

/// Returns whether all non-null values in the array are `true`.
///
/// If there are no non-null values, None is returned.
pub fn all(arr: &BooleanArray) -> Option<bool> {
    let null_count = arr.null_count();
    if null_count == arr.len() {
        None
    } else if null_count == 0 {
        Some(arr.values().unset_bits() == 0)
    } else {
        let false_found = binary_fold(
            arr.values(),
            arr.validity().unwrap(),
            |lhs, rhs| (!lhs & rhs) != 0,
            false,
            |a, b| a || b,
        );
        Some(!false_found)
    }
}

/// Inverts false to true and vice versa. Nulls remain null.
pub fn not(array: &BooleanArray) -> BooleanArray {
    let values = !array.values();
    let validity = array.validity().cloned();
    BooleanArray::new(ArrowDataType::Boolean, values, validity)
}

/// Logical 'or' operation on two arrays with [Kleene logic](https://en.wikipedia.org/wiki/Three-valued_logic#Kleene_and_Priest_logics)..
pub fn or(lhs: &BooleanArray, rhs: &BooleanArray) -> BooleanArray {
    assert_eq!(
        lhs.len(),
        rhs.len(),
        "lhs and rhs must have the same length"
    );

    let lhs_values = lhs.values();
    let rhs_values = rhs.values();

    let lhs_validity = lhs.validity();
    let rhs_validity = rhs.validity();

    let validity = match (lhs_validity, rhs_validity) {
        (Some(lhs_validity), Some(rhs_validity)) => {
            Some(quaternary(
                lhs_values,
                rhs_values,
                lhs_validity,
                rhs_validity,
                |lhs, rhs, lhs_v, rhs_v| {
                    // A = T
                    (lhs & lhs_v) |
                    // B = T
                    (rhs & rhs_v) |
                    // A = F & B = F
                    (!lhs & lhs_v) & (!rhs & rhs_v)
                },
            ))
        },
        (Some(lhs_validity), None) => {
            // B != U
            Some(ternary(
                lhs_values,
                rhs_values,
                lhs_validity,
                |lhs, rhs, lhs_v| {
                    // A = T
                    (lhs & lhs_v) |
                    // B = T
                    rhs |
                    // A = F & B = F
                    (!lhs & lhs_v) & !rhs
                },
            ))
        },
        (None, Some(rhs_validity)) => {
            Some(ternary(
                lhs_values,
                rhs_values,
                rhs_validity,
                |lhs, rhs, rhs_v| {
                    // A = T
                    lhs |
                    // B = T
                    (rhs & rhs_v) |
                    // A = F & B = F
                    !lhs & (!rhs & rhs_v)
                },
            ))
        },
        (None, None) => None,
    };
    BooleanArray::new(ArrowDataType::Boolean, lhs_values | rhs_values, validity)
}

/// Logical 'and' operation on two arrays with [Kleene logic](https://en.wikipedia.org/wiki/Three-valued_logic#Kleene_and_Priest_logics).
pub fn and(lhs: &BooleanArray, rhs: &BooleanArray) -> BooleanArray {
    assert_eq!(
        lhs.len(),
        rhs.len(),
        "lhs and rhs must have the same length"
    );

    let lhs_values = lhs.values();
    let rhs_values = rhs.values();

    let lhs_validity = lhs.validity();
    let rhs_validity = rhs.validity();

    let validity = match (lhs_validity, rhs_validity) {
        (Some(lhs_validity), Some(rhs_validity)) => {
            Some(quaternary(
                lhs_values,
                rhs_values,
                lhs_validity,
                rhs_validity,
                |lhs, rhs, lhs_v, rhs_v| {
                    // B = F
                    (!rhs & rhs_v) |
                    // A = F
                    (!lhs & lhs_v) |
                    // A = T & B = T
                    (lhs & lhs_v) & (rhs & rhs_v)
                },
            ))
        },
        (Some(lhs_validity), None) => {
            Some(ternary(
                lhs_values,
                rhs_values,
                lhs_validity,
                |lhs, rhs, lhs_v| {
                    // B = F
                    !rhs |
                    // A = F
                    (!lhs & lhs_v) |
                    // A = T & B = T
                    (lhs & lhs_v) & rhs
                },
            ))
        },
        (None, Some(rhs_validity)) => {
            Some(ternary(
                lhs_values,
                rhs_values,
                rhs_validity,
                |lhs, rhs, rhs_v| {
                    // B = F
                    (!rhs & rhs_v) |
                    // A = F
                    !lhs |
                    // A = T & B = T
                    lhs & (rhs & rhs_v)
                },
            ))
        },
        (None, None) => None,
    };
    BooleanArray::new(ArrowDataType::Boolean, lhs_values & rhs_values, validity)
}

/// Places the bits of `values` at the set bits of `mask`, lowest first, and sets the other bits to
/// `fill`. `values` holds one bit per set bit of `mask`. This undoes
/// [`filter_boolean_kernel`](crate::filter::filter_boolean_kernel): filtering the result by `mask`
/// gives back `values`.
pub fn deposit_boolean_kernel(values: &Bitmap, mask: &Bitmap, fill: bool) -> Bitmap {
    #[cfg(target_arch = "x86_64")]
    if polars_utils::cpuid::has_fast_bmi2() {
        return deposit_boolean_kernel_pdep(values, mask, fill, |v, m| {
            // SAFETY: has_fast_bmi2 ensures this is a legal instruction.
            unsafe { core::arch::x86_64::_pdep_u64(v, m) }
        });
    }
    deposit_boolean_kernel_pdep(values, mask, fill, pdep64_polyfill)
}

/// Does 64 bits per step: `pdep` places the next `m.count_ones()` values at the set bits of the
/// mask word `m`.
#[inline(always)]
fn deposit_boolean_kernel_pdep(
    values: &Bitmap,
    mask: &Bitmap,
    fill: bool,
    pdep: impl Fn(u64, u64) -> u64,
) -> Bitmap {
    assert_eq!(values.len(), mask.set_bits());
    let len = mask.len();
    let values = BitMask::from_bitmap(values);
    let mask = BitMask::from_bitmap(mask);
    // The 64 bits from idx on, zero past the end.
    let get_u64 =
        |b: BitMask<'_>, idx: usize| b.get_u32(idx) as u64 | ((b.get_u32(idx + 32) as u64) << 32);

    let mut out = BitmapBuilder::with_capacity(len);
    let mut value_idx = 0;
    for idx in (0..len).step_by(64) {
        let word_len = (len - idx).min(64);
        let m = get_u64(mask, idx);
        // pdep reads only the lowest m.count_ones() bits of its source.
        let mut word = pdep(get_u64(values, value_idx), m);
        if fill {
            word |= !m & (u64::MAX >> (64 - word_len));
        }
        value_idx += m.count_ones() as usize;
        // SAFETY: the capacity is len, and the bits past word_len are zero.
        unsafe { out.push_word_with_len_unchecked(word, word_len) };
    }
    out.freeze()
}

/// Portable `pdep`: places the low bits of `v` at the set bits of `m`, lowest first. Loops over
/// the set bits of `m` or over its unset bits, whichever are fewer.
fn pdep64_polyfill(mut v: u64, mut m: u64) -> u64 {
    if m.count_ones() <= 32 {
        let mut out = 0;
        while m != 0 {
            let lowest = m.isolate_lowest_one();
            out |= lowest & (v & 1).wrapping_neg();
            v >>= 1;
            m &= m - 1;
        }
        out
    } else {
        // Insert a zero at each unset bit, lowest first, shifting the bits above it up by one.
        let mut unset = !m;
        while unset != 0 {
            let lowest = unset.isolate_lowest_one();
            let below = lowest - 1;
            v = (v & below) | ((v << 1) & !(below | lowest));
            unset &= unset - 1;
        }
        v
    }
}

// Above 12 set bits per word, the lookup table is faster than the sparse loop.
const SPARSE_MAX_ONES: usize = 12;
// Dense words write 8 elements per byte after up to `7 * 8 = 56` earlier elements (`56 + 8 = 64`).
const DENSE_WINDOW: usize = 64;
/// For each byte mask `b`, stores the bit offsets (`0..8`) of its set bits
/// in the first `b.count_ones()` elements, lowest bit first.
const BYTE_INDICES: [[u8; 8]; 256] = {
    let mut table = [[0u8; 8]; 256];
    let mut b = 0usize;
    while b < 256 {
        let mut m = b as u8;
        let mut i = 0;
        while m != 0 {
            table[b][i] = m.trailing_zeros() as u8;
            i += 1;
            m &= m - 1;
        }
        b += 1;
    }
    table
};

/// Appends the set-bit indices of `word` (offset by `base`) to `out` and returns the remaining slice.
#[inline]
fn write_word64(base: IdxSize, mut word: u64, mut out: &mut [IdxSize]) -> &mut [IdxSize] {
    match word {
        0 => out,
        u64::MAX => {
            let (dst, rest) = out.split_at_mut(64);
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = base.wrapping_add(i as IdxSize);
            }
            rest
        },
        _ if (word.count_ones() as usize) <= SPARSE_MAX_ONES => {
            let (dst, rest) = out.split_at_mut(word.count_ones() as usize);
            for slot in dst {
                *slot = base.wrapping_add(word.trailing_zeros() as IdxSize);
                word &= word.wrapping_sub(1);
            }
            rest
        },
        _ => {
            // Each byte writes 8 elements and advances `out` by its popcount, so later
            // bytes and words overwrite the unused trailing elements.
            // Asserting `len >= 64` upfront lets the compiler elide per-byte bounds checks.
            assert!(out.len() >= DENSE_WINDOW);
            for (k, byte) in word.to_le_bytes().into_iter().enumerate() {
                let byte_base = base.wrapping_add((k * 8) as IdxSize);
                if let Some(dst) = out.first_chunk_mut::<8>() {
                    *dst = BYTE_INDICES[byte as usize]
                        .map(|off| byte_base.wrapping_add(off as IdxSize));
                }
                out = &mut out[byte.count_ones() as usize..];
            }
            out
        },
    }
}

/// Writes the set-bit indices of `mask`, splitting off any unaligned head and tail
/// so the bulk loop reads aligned `u64` words.
fn write_single_bitmap<'a>(
    mut base: IdxSize,
    mask: &Bitmap,
    mut out: &'a mut [IdxSize],
) -> &'a mut [IdxSize] {
    if mask.set_bits() == 0 {
        return out;
    }

    let aligned = mask.aligned::<u64>();

    if aligned.prefix_bitlen() > 0 {
        out = write_word64(base, aligned.prefix(), out);
        base = base.wrapping_add(aligned.prefix_bitlen() as IdxSize);
    }

    for &w in aligned.bulk() {
        out = write_word64(base, u64::from_le(w), out);
        base = base.wrapping_add(64);
    }

    if aligned.suffix_bitlen() > 0 {
        out = write_word64(base, aligned.suffix(), out);
    }

    out
}

/// Writes the set-bit indices where both `a` and `b` are set, intersecting `u64` words
/// on the fly without allocating a new `Bitmap`.
fn write_dual_bitmaps<'a>(
    mut base: IdxSize,
    a: &Bitmap,
    b: &Bitmap,
    mut out: &'a mut [IdxSize],
) -> &'a mut [IdxSize] {
    let mut a = a.fast_iter_u64();
    let mut b = b.fast_iter_u64();

    for (wa, wb) in (&mut a).zip(&mut b) {
        out = write_word64(base, wa & wb, out);
        base = base.wrapping_add(64);
    }

    let ([a0, a1], rem_len) = a.remainder();
    let ([b0, b1], _) = b.remainder();
    if rem_len > 0 {
        out = write_word64(base, a0 & b0, out);
        if rem_len > 64 {
            out = write_word64(base.wrapping_add(64), a1 & b1, out);
        }
    }

    out
}

/// Returns the ascending indices of non-null `true` values across `chunks`.
pub fn arg_where<'a>(chunks: impl IntoIterator<Item = &'a BooleanArray> + Clone) -> Vec<IdxSize> {
    let mut total_len = 0usize;
    let mut total_trues = 0usize;

    for arr in chunks.clone() {
        assert!(
            arr.len() <= (IdxSize::MAX as usize).saturating_sub(total_len),
            "arg_where length overflows IdxSize"
        );
        total_len = total_len.wrapping_add(arr.len());

        let trues = match arr.validity() {
            Some(v) if v.unset_bits() == arr.len() => 0,
            Some(v) if v.unset_bits() > 0 => arr.values().num_intersections_with(v),
            _ => arr.values().set_bits(),
        };
        total_trues = total_trues.wrapping_add(trues);
    }

    if total_trues == 0 {
        return Vec::new();
    }

    // Only words with > SPARSE_MAX_ONES set bits write into a 64-slot window.
    let slop = if total_trues <= SPARSE_MAX_ONES {
        0
    } else {
        DENSE_WINDOW
    };
    let mut out = vec![0; total_trues.saturating_add(slop)];
    let mut slice = out.as_mut_slice();
    let mut base: IdxSize = 0;

    for arr in chunks {
        slice = match arr.validity() {
            Some(v) if v.unset_bits() == arr.len() => slice,
            // Null slots can still have `1` in `values`, so both bitmaps must be `1`.
            Some(v) if v.unset_bits() > 0 => write_dual_bitmaps(base, arr.values(), v, slice),
            _ => write_single_bitmap(base, arr.values(), slice),
        };
        base = base.wrapping_add(arr.len() as IdxSize);
    }

    let remaining = slice.len();
    let written = out.len() - remaining;
    debug_assert_eq!(written, total_trues);
    out.truncate(written);
    out
}

#[cfg(test)]
mod tests {
    use polars_arrow::array::BooleanArray;
    use polars_arrow::bitmap::Bitmap;
    use polars_arrow::bitmap::proptest::bitmap;
    use polars_arrow::datatypes::ArrowDataType;
    use polars_utils::IdxSize;
    use proptest::prelude::*;

    use super::{arg_where, deposit_boolean_kernel, deposit_boolean_kernel_pdep, pdep64_polyfill};

    fn sliced_bitmap(len: usize) -> impl Strategy<Value = Bitmap> {
        (
            prop_oneof![Just(0.0), Just(0.05), Just(0.5), Just(1.0), 0.0..=1.0],
            0..70usize, // slice offset (> 64 so it can start in the next u64 word)
            0..40usize, // extra trailing bits past the slice
        )
            .prop_flat_map(move |(density, offset, tail)| {
                prop::collection::vec(prop::bool::weighted(density), offset + len + tail).prop_map(
                    move |mut b| {
                        // Make sure bits after the slice are ignored.
                        b[offset + len..].fill(true);
                        Bitmap::from_iter(b).sliced(offset, len)
                    },
                )
            })
    }

    fn boolean_chunk() -> impl Strategy<Value = BooleanArray> {
        (0..300usize)
            .prop_flat_map(|len| (sliced_bitmap(len), prop::option::of(sliced_bitmap(len))))
            .prop_map(|(values, validity)| {
                BooleanArray::new(ArrowDataType::Boolean, values, validity)
            })
    }

    #[test]
    fn test_arg_where_word_boundaries() {
        let fixed = [
            0,                     // all false
            u64::MAX,              // all true
            (1 << 12) - 1,         // max sparse word (SPARSE_MAX_ONES = 12)
            (1 << 13) - 1,         // min dense word (13 set bits)
            0x00FF_FFFF_FFFF_FFFF, // 7 full bytes (56 set bits before last byte)
        ];
        // Every word with a single 1 bit, and every word with a single 0 bit.
        for w in fixed
            .into_iter()
            .chain((0..64).flat_map(|b| [1u64 << b, !(1u64 << b)]))
        {
            let arr = BooleanArray::from(Bitmap::from_u8_vec(w.to_le_bytes().to_vec(), 64));
            let expected: Vec<IdxSize> = (0..64).filter(|&i| (w >> i) & 1 == 1).collect();
            assert_eq!(arg_where([&arr]), expected);
        }
    }

    fn naive_pdep64(v: u64, m: u64) -> u64 {
        let (mut out, mut k) = (0, 0);
        for i in 0..64 {
            if (m >> i) & 1 == 1 {
                out |= ((v >> k) & 1) << i;
                k += 1;
            }
        }
        out
    }

    fn naive_deposit(values: &Bitmap, mask: &Bitmap, fill: bool) -> Bitmap {
        let mut values = values.iter();
        mask.iter()
            .map(|is_set| if is_set { values.next().unwrap() } else { fill })
            .collect()
    }

    /// A mask of any density, starting at a bit offset, and one value per set bit.
    fn mask_and_values() -> impl Strategy<Value = (Bitmap, Bitmap)> {
        (
            prop_oneof![Just(0.0), Just(1.0), 0.0..=1.0],
            0..300usize,
            0..70usize,
        )
            .prop_flat_map(|(density, len, offset)| {
                prop::collection::vec(prop::bool::weighted(density), offset + len)
                    .prop_map(move |bits| Bitmap::from_iter(bits).sliced(offset, len))
            })
            .prop_flat_map(|mask| {
                let num_values = mask.set_bits();
                (Just(mask), bitmap(num_values))
            })
    }

    proptest! {
        #[test]
        fn test_pdep64_polyfill(v in any::<u64>(), m in any::<u64>(), r in any::<u64>()) {
            // Sparse and dense masks as well as random ones.
            for m in [m, m & r, m | r, 0, u64::MAX] {
                prop_assert_eq!(pdep64_polyfill(v, m), naive_pdep64(v, m));
            }
        }

        #[test]
        fn test_deposit_boolean_kernel(
            (ref mask, ref values) in mask_and_values(),
            fill in any::<bool>(),
        ) {
            let expected = naive_deposit(values, mask, fill);
            prop_assert_eq!(&deposit_boolean_kernel(values, mask, fill), &expected);
            prop_assert_eq!(&crate::filter::filter_boolean_kernel(&expected, mask), values);
            prop_assert_eq!(
                &deposit_boolean_kernel_pdep(values, mask, fill, pdep64_polyfill),
                &expected
            );
        }

        #[test]
        fn test_arg_where(chunks in prop::collection::vec(boolean_chunk(), 0..5)) {
            let mut expected = Vec::new();
            let mut offset = 0usize;
            for arr in &chunks {
                for (i, val) in arr.iter().enumerate() {
                    if val == Some(true) {
                        expected.push((offset + i) as IdxSize);
                    }
                }
                offset += arr.len();
            }
            prop_assert_eq!(arg_where(&chunks), expected);
        }
    }
}
