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
    if ca.null_count() == ca.len() {
        return BooleanChunked::full_null(ca.name().clone(), ca.len());
    }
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
    let value_end = |view: &View| view.offset as usize + view.length as usize;
    // The view of a null may point anywhere.
    let may_match = |i: usize| {
        views[i].length as usize >= len && arr.validity().is_none_or(|validity| validity.get_bit(i))
    };

    let mut i = 0;
    while i < views.len() {
        // The values in `i..run_end` that are in the buffer, as one slice of it.
        let mut run: Option<(u32, usize, usize)> = None;
        let mut run_end = i;
        while let Some(view) = views.get(run_end) {
            if may_match(run_end) {
                if let Some(value) = view.get_inlined_slice() {
                    out.set(run_end, finder.find(value).is_some());
                } else {
                    let offset = view.offset as usize;
                    run = match run {
                        None => Some((view.buffer_idx, offset, value_end(view))),
                        Some((buffer_idx, start, end))
                            if view.buffer_idx == buffer_idx
                                && (end..=end + MAX_GAP).contains(&offset) =>
                        {
                            Some((buffer_idx, start, value_end(view)))
                        },
                        Some(_) => break,
                    };
                }
            }
            run_end += 1;
        }

        if let Some((buffer_idx, mut pos, end)) = run {
            let buffer = &buffers[buffer_idx as usize].as_slice()[..end];
            while let Some(at) = finder.find(&buffer[pos..]) {
                let at = pos + at;
                while !may_match(i) || views[i].is_inline() || value_end(&views[i]) <= at {
                    i += 1;
                }
                let value = &views[i];
                let value_start = value.offset as usize;
                if at < value_start {
                    pos = value_start;
                } else {
                    // A later match in this value ends past it as well.
                    out.set(i, at + len <= value_end(value));
                    pos = value_end(value);
                }
            }
        }
        i = run_end;
    }
    BooleanArray::new(ArrowDataType::Boolean, out.into(), arr.validity().cloned())
}
