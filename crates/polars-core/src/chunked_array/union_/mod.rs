mod access;
mod arrow;
mod cast;

pub(crate) use arrow::{union_array_to_arrow, union_from_arrow};
use polars_arrow::array::LargeUnionArray;
use polars_error::constants::LENGTH_LIMIT_MSG;

use crate::chunked_array::ops::append::new_chunks_owned;
use crate::prelude::*;
use crate::series::IsSorted;

impl UnionChunked {
    /// The variants of this union.
    pub fn union_fields(&self) -> &UnionFields {
        let DataType::Union(fields) = self.dtype() else {
            unreachable!()
        };
        fields
    }

    /// Transform selected variant children chunk by chunk, returning `None` if none changed.
    #[cfg(feature = "dtype-map")]
    pub(crate) fn try_apply_variants(
        &self,
        select: impl Fn(&DataType) -> bool,
        f: impl Fn(&Series) -> PolarsResult<Option<Series>>,
    ) -> PolarsResult<Option<Self>> {
        let mut chunks = None;
        for (i, arr) in self.downcast_iter().enumerate() {
            let mut children = None;
            for (j, field) in self.union_fields().iter().enumerate() {
                if !select(field.dtype()) {
                    continue;
                }
                let child = &arr.fields()[j];
                // SAFETY: each child has the physical dtype of its variant.
                let values = unsafe {
                    Series::from_chunks_and_dtype_unchecked(
                        field.name().clone(),
                        vec![child.clone()],
                        field.dtype(),
                    )
                };
                let Some(new) = f(&values)? else { continue };
                polars_ensure!(
                    new.dtype() == field.dtype() && new.len() == child.len(),
                    ComputeError: "transform changed the dtype or length of variant `{}`", field.name()
                );
                let new = new.rechunk();
                let replacement = &new.chunks()[0];
                polars_ensure!(
                    (child.null_count() == 0 && replacement.null_count() == 0)
                        || child.validity() == replacement.validity(),
                    ComputeError: "transform changed the validity of variant `{}`", field.name()
                );
                children.get_or_insert_with(|| arr.fields().to_vec())[j] = replacement.clone();
            }
            if let Some(children) = children {
                // SAFETY: the checked child lengths and validity preserve all slot references.
                let new = unsafe {
                    LargeUnionArray::new_unchecked(
                        arr.dtype().clone(),
                        arr.types().clone(),
                        arr.offsets().clone(),
                        children,
                        arr.validity().cloned(),
                    )
                };
                chunks.get_or_insert_with(|| self.chunks().clone())[i] = new.boxed();
            }
        }
        // SAFETY: all chunks retain the physical dtype of this union.
        Ok(chunks.map(|chunks| unsafe { self.copy_with_chunks(chunks) }))
    }

    /// An all-null union of the given `Union` dtype.
    pub fn full_null_with_dtype(name: PlSmallStr, length: usize, dtype: &DataType) -> Self {
        let arr = LargeUnionArray::new_null(dtype.to_physical_arrow(CompatLevel::newest()), length);
        // SAFETY: the chunk has the physical arrow dtype of `dtype`.
        unsafe { Self::from_chunks_and_dtype_unchecked(name, vec![arr.boxed()], dtype.clone()) }
    }

    pub fn append(&mut self, other: &Self) -> PolarsResult<()> {
        self.append_owned(other.clone())
    }

    pub fn append_owned(&mut self, mut other: Self) -> PolarsResult<()> {
        polars_ensure!(self.dtype() == other.dtype(), append);
        let len = self.len();
        self.length = self
            .length
            .checked_add(other.length)
            .ok_or_else(|| polars_err!(ComputeError: LENGTH_LIMIT_MSG))?;
        self.null_count += other.null_count;
        self.set_sorted_flag(IsSorted::Not);
        crate::chunked_array::ops::append::retain_nesting_flags(self, &other);
        new_chunks_owned(&mut self.chunks, std::mem::take(&mut other.chunks), len);
        Ok(())
    }

    pub fn extend(&mut self, other: &Self) -> PolarsResult<()> {
        self.append(other)
    }
}
