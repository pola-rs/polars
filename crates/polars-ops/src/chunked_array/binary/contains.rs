use memchr::memmem::Finder;
use polars_arrow::array::{Array, BinaryViewArray, BooleanArray, View};
use polars_arrow::bitmap::{Bitmap, MutableBitmap};
use polars_core::prelude::*;

/// Strings at most this many bytes apart in a buffer are searched together.
const MAX_GAP: usize = 64;

/// Whether each value contains `literal`.
///
/// Values that follow each other in a buffer are searched as one slice, so that the cost is per
/// byte and per match instead of per value.
pub(super) fn contains(ca: &BinaryChunked, literal: &[u8]) -> BooleanChunked {
    let finder = Finder::new(literal);
    let chunks = ca.downcast_iter().map(|arr| contains_arr(arr, &finder));
    BooleanChunked::from_chunk_iter(ca.name().clone(), chunks)
}

fn contains_arr(arr: &BinaryViewArray, finder: &Finder<'_>) -> BooleanArray {
    let views = arr.views().as_slice();
    let buffers = arr.data_buffers();
    let len = finder.needle().len();
    if len == 0 {
        let values = Bitmap::new_with_value(true, views.len());
        return BooleanArray::new(ArrowDataType::Boolean, values, arr.validity().cloned());
    }
    let mut out = MutableBitmap::from_len_zeroed(views.len());

    let mut i = 0;
    while i < views.len() {
        let first = views[i];
        if first.is_inline() {
            if first.length as usize >= len {
                // SAFETY: the view is inline.
                let value = unsafe { first.get_inlined_slice_unchecked() };
                out.set(i, finder.find(value).is_some());
            }
            i += 1;
            continue;
        }

        let buffer = buffers[first.buffer_idx as usize].as_slice();
        let start = first.offset as usize;
        let mut end = start + first.length as usize;
        let mut run_end = i + 1;
        while let Some(view) = views.get(run_end)
            && !view.is_inline()
            && view.buffer_idx == first.buffer_idx
            && (end..=end + MAX_GAP).contains(&(view.offset as usize))
        {
            end = view.offset as usize + view.length as usize;
            run_end += 1;
        }

        let mut pos = start;
        while let Some(at) = finder.find(&buffer[pos..end]) {
            let at = pos + at;
            let value_end = |view: &View| view.offset as usize + view.length as usize;
            while value_end(&views[i]) <= at {
                i += 1;
            }
            let value = &views[i];
            if value.offset as usize <= at && at + len <= value_end(value) {
                out.set(i, true);
                pos = value_end(value);
            } else {
                pos = at + 1;
            }
        }
        i = run_end;
    }
    BooleanArray::new(ArrowDataType::Boolean, out.into(), arr.validity().cloned())
}
