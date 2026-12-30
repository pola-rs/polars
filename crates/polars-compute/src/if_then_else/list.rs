use polars_arrow::array::builder::{self, ShareStrategy, StaticArrayBuilder, make_builder};
use polars_arrow::array::{Array, ArrayCollectIterExt, ListArray, ListArrayBuilder};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::ArrowDataType;

use super::{IfThenElseKernel, if_then_else_extend};

/// A builder for `len` lists of `values_len` values in total. Reserving the values up front
/// avoids growing them, which for large arrays copies every value written so far.
fn reserved_builder(
    dtype: &ArrowDataType,
    len: usize,
    values_len: usize,
) -> ListArrayBuilder<i64, Box<dyn builder::ArrayBuilder>> {
    let mut values = make_builder(dtype.inner_dtype().unwrap());
    values.reserve(values_len);
    let mut builder = ListArrayBuilder::new(dtype.clone(), values);
    builder.reserve(len);
    builder
}

/// The number of values in the rows of `array` where `mask` is set.
fn selected_values_len(mask: &Bitmap, array: &ListArray<i64>) -> usize {
    debug_assert_eq!(mask.len(), array.len());

    /// The number of values in the rows (`offsets.windows(2)`) whose bit is set in `word`.
    fn word_values_len(offsets: &[i64], word: u64) -> i64 {
        match word {
            0 => 0,
            // Only a full word (65 offsets) can have every bit set.
            u64::MAX => offsets[64] - offsets[0],
            // A set bit negates to all ones, which keeps the row's length.
            _ => offsets
                .windows(2)
                .enumerate()
                .map(|(j, w)| (w[1] - w[0]) & -(((word >> j) & 1) as i64))
                .sum(),
        }
    }

    let offsets = array.offsets().as_slice();
    let mut words = mask.chunks::<u64>();
    let mut values_len = 0;
    for (i, word) in words.by_ref().enumerate() {
        values_len += word_values_len(&offsets[64 * i..=64 * i + 64], word);
    }
    let start = mask.len() - words.remainder_len();
    values_len += word_values_len(&offsets[start..], words.remainder());
    values_len as usize
}

impl IfThenElseKernel for ListArray<i64> {
    type Scalar<'a> = Box<dyn Array>;

    fn if_then_else(mask: &Bitmap, if_true: &Self, if_false: &Self) -> Self {
        let inner_dt = if_true.dtype().inner_dtype().unwrap();
        let mut builder = ListArrayBuilder::new(if_true.dtype().clone(), make_builder(inner_dt));
        builder.reserve(mask.len());
        if_then_else_extend(
            &mut builder,
            mask,
            |b, off, len| b.subslice_extend(if_true, off, len, ShareStrategy::Always),
            |b, off, len| b.subslice_extend(if_false, off, len, ShareStrategy::Always),
        );
        builder.freeze()
    }

    fn if_then_else_broadcast_true(
        mask: &Bitmap,
        if_true: Self::Scalar<'_>,
        if_false: &Self,
    ) -> Self {
        let values_len = mask.set_bits() * if_true.len() + if_false.offsets().range() as usize
            - selected_values_len(mask, if_false);
        let if_true_list: ListArray<i64> =
            std::iter::once(if_true).collect_arr_trusted_with_dtype(if_false.dtype().clone());
        let mut builder = reserved_builder(if_false.dtype(), mask.len(), values_len);
        if_then_else_extend(
            &mut builder,
            mask,
            |b, _, len| b.subslice_extend_repeated(&if_true_list, 0, 1, len, ShareStrategy::Always),
            |b, off, len| b.subslice_extend(if_false, off, len, ShareStrategy::Always),
        );
        let out = builder.freeze();
        debug_assert_eq!(out.values().len(), values_len);
        out
    }

    fn if_then_else_broadcast_false(
        mask: &Bitmap,
        if_true: &Self,
        if_false: Self::Scalar<'_>,
    ) -> Self {
        let values_len = mask.unset_bits() * if_false.len() + selected_values_len(mask, if_true);
        let if_false_list: ListArray<i64> =
            std::iter::once(if_false).collect_arr_trusted_with_dtype(if_true.dtype().clone());
        let mut builder = reserved_builder(if_true.dtype(), mask.len(), values_len);
        if_then_else_extend(
            &mut builder,
            mask,
            |b, off, len| b.subslice_extend(if_true, off, len, ShareStrategy::Always),
            |b, _, len| {
                b.subslice_extend_repeated(&if_false_list, 0, 1, len, ShareStrategy::Always)
            },
        );
        let out = builder.freeze();
        debug_assert_eq!(out.values().len(), values_len);
        out
    }

    fn if_then_else_broadcast_both(
        dtype: ArrowDataType,
        mask: &Bitmap,
        if_true: Self::Scalar<'_>,
        if_false: Self::Scalar<'_>,
    ) -> Self {
        let values_len = mask.set_bits() * if_true.len() + mask.unset_bits() * if_false.len();
        let if_true_list: ListArray<i64> =
            std::iter::once(if_true).collect_arr_trusted_with_dtype(dtype.clone());
        let if_false_list: ListArray<i64> =
            std::iter::once(if_false).collect_arr_trusted_with_dtype(dtype.clone());
        let mut builder = reserved_builder(&dtype, mask.len(), values_len);
        if_then_else_extend(
            &mut builder,
            mask,
            |b, _, len| b.subslice_extend_repeated(&if_true_list, 0, 1, len, ShareStrategy::Always),
            |b, _, len| {
                b.subslice_extend_repeated(&if_false_list, 0, 1, len, ShareStrategy::Always)
            },
        );
        let out = builder.freeze();
        debug_assert_eq!(out.values().len(), values_len);
        out
    }
}
