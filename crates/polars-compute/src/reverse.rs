use polars_arrow::array::builder::{ArrayBuilder, ShareStrategy, make_builder};
use polars_arrow::array::{
    Array, BinaryViewArrayGeneric, BooleanArray, FixedSizeListArray, ListArray, PrimitiveArray,
    StructArray, View, ViewType,
};
use polars_arrow::bitmap::{Bitmap, BitmapBuilder};
use polars_arrow::datatypes::PhysicalType;
use polars_arrow::offset::{Offset, Offsets};
use polars_arrow::with_match_primitive_type_full;
use polars_utils::IdxSize;

/// Returns the elements of `array` in reverse order.
pub fn reverse(array: &dyn Array) -> Box<dyn Array> {
    use PhysicalType::*;
    match array.dtype().to_physical_type() {
        Null => array.to_boxed(),
        Boolean => {
            let arr: &BooleanArray = array.as_any().downcast_ref().unwrap();
            let values = reverse_bitmap(arr.values());
            let validity = arr.validity().map(reverse_bitmap);
            BooleanArray::new(arr.dtype().clone(), values, validity).boxed()
        },
        Primitive(primitive) => with_match_primitive_type_full!(primitive, |$T| {
            let arr: &PrimitiveArray<$T> = array.as_any().downcast_ref().unwrap();
            let values: Vec<$T> = arr.values().iter().rev().copied().collect();
            let validity = arr.validity().map(reverse_bitmap);
            PrimitiveArray::new(arr.dtype().clone(), values.into(), validity).boxed()
        }),
        BinaryView => reverse_view::<[u8]>(array.as_any().downcast_ref().unwrap()).boxed(),
        Utf8View => reverse_view::<str>(array.as_any().downcast_ref().unwrap()).boxed(),
        Struct => {
            let arr: &StructArray = array.as_any().downcast_ref().unwrap();
            let fields = arr.values().iter().map(|f| reverse(f.as_ref())).collect();
            let validity = arr.validity().map(reverse_bitmap);
            StructArray::new(arr.dtype().clone(), arr.len(), fields, validity).boxed()
        },
        List => reverse_list::<i32>(array.as_any().downcast_ref().unwrap()).boxed(),
        LargeList => reverse_list::<i64>(array.as_any().downcast_ref().unwrap()).boxed(),
        FixedSizeList => reverse_fixed_size_list(array.as_any().downcast_ref().unwrap()).boxed(),
        _ => {
            let idxs: Vec<IdxSize> = (0..array.len() as IdxSize).rev().collect();
            let mut builder = make_builder(array.dtype());
            builder.reserve(array.len());
            // SAFETY: all indices are in bounds.
            unsafe { builder.gather_extend(array, &idxs, ShareStrategy::Always) };
            builder.freeze()
        },
    }
}

fn reverse_view<T: ViewType + ?Sized>(
    arr: &BinaryViewArrayGeneric<T>,
) -> BinaryViewArrayGeneric<T> {
    let views: Vec<View> = arr.views().iter().rev().copied().collect();
    let validity = arr.validity().map(reverse_bitmap);
    // SAFETY: the views and buffers are those of a valid array, only reordered.
    unsafe {
        BinaryViewArrayGeneric::new_unchecked(
            arr.dtype().clone(),
            views.into(),
            arr.data_buffers().clone(),
            validity,
            arr.try_total_bytes_len(),
            arr.total_buffer_len(),
        )
    }
}

fn reverse_list<O: Offset>(arr: &ListArray<O>) -> ListArray<O> {
    let values = arr.values().as_ref();
    let mut builder = make_builder(values.dtype());
    builder.reserve(arr.offsets().range().to_usize());
    let mut offsets = Offsets::<O>::with_capacity(arr.len());
    for w in arr.offsets().as_slice().windows(2).rev() {
        let (start, end) = (w[0].to_usize(), w[1].to_usize());
        builder.subslice_extend(values, start, end - start, ShareStrategy::Always);
        // Cannot overflow: the total length equals that of the input.
        offsets.try_push(end - start).unwrap();
    }
    ListArray::new(
        arr.dtype().clone(),
        offsets.into(),
        builder.freeze(),
        arr.validity().map(reverse_bitmap),
    )
}

fn reverse_fixed_size_list(arr: &FixedSizeListArray) -> FixedSizeListArray {
    let values = arr.values().as_ref();
    let size = arr.size();
    let mut builder = make_builder(values.dtype());
    builder.reserve(arr.len() * size);
    for i in (0..arr.len()).rev() {
        builder.subslice_extend(values, i * size, size, ShareStrategy::Always);
    }
    FixedSizeListArray::new(
        arr.dtype().clone(),
        arr.len(),
        builder.freeze(),
        arr.validity().map(reverse_bitmap),
    )
}

/// Returns the bits of `bitmap` in reverse order.
pub fn reverse_bitmap(bitmap: &Bitmap) -> Bitmap {
    let mut iter = bitmap.fast_iter_u64();
    let words: Vec<u64> = iter.by_ref().collect();
    let ([lo, hi], rem_len) = iter.remainder();

    let mut builder = BitmapBuilder::with_capacity(bitmap.len());
    // SAFETY: we push exactly bitmap.len() bits, each word with at most 64 bits.
    unsafe {
        push_reversed_word(&mut builder, hi, rem_len.saturating_sub(64));
        push_reversed_word(&mut builder, lo, rem_len.min(64));
        for word in words.into_iter().rev() {
            builder.push_word_with_len_unchecked(word.reverse_bits(), 64);
        }
    }
    builder.freeze()
}

/// # Safety
/// Same as [`BitmapBuilder::push_word_with_len_unchecked`].
unsafe fn push_reversed_word(builder: &mut BitmapBuilder, word: u64, len: usize) {
    if len > 0 {
        unsafe { builder.push_word_with_len_unchecked(word.reverse_bits() >> (64 - len), len) };
    }
}
