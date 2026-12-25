use polars_compute::reverse::reverse as reverse_fn;

use crate::prelude::*;

impl<T> ChunkReverse for ChunkedArray<T>
where
    T: PolarsDataType<IsObject = FalseT>,
{
    fn reverse(&self) -> Self {
        let chunks = self
            .chunks()
            .iter()
            .rev()
            .map(|arr| reverse_fn(arr.as_ref()))
            .collect();
        // SAFETY: reversing preserves the dtype.
        let mut out = unsafe { self.copy_with_chunks(chunks) };

        let mut flags = self.get_flags();
        flags.set_sorted(flags.is_sorted().reverse());
        out.set_flags(flags);
        out
    }
}

#[cfg(feature = "object")]
impl<T: PolarsObject> ChunkReverse for ObjectChunked<T> {
    fn reverse(&self) -> Self {
        // SAFETY: we know we don't go out of bounds.
        unsafe {
            self.take_unchecked(
                &(0..self.len() as IdxSize)
                    .rev()
                    .collect_ca(PlSmallStr::EMPTY),
            )
        }
    }
}
