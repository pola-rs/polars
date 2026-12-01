use polars_arrow::array::{Array, BooleanArray};
use polars_arrow::bitmap::bitmask::BitMask;
use polars_arrow::bitmap::{Bitmap, BitmapBuilder, binary_fold, quaternary, ternary};
use polars_arrow::datatypes::ArrowDataType;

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

#[cfg(test)]
mod tests {
    use polars_arrow::bitmap::Bitmap;
    use polars_arrow::bitmap::proptest::bitmap;
    use proptest::prelude::*;

    use super::{deposit_boolean_kernel, deposit_boolean_kernel_pdep, pdep64_polyfill};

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
    }
}
