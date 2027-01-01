use std::borrow::Cow;

use polars_arrow::bitmap::{Bitmap, BitmapBuilder};
use polars_arrow::compute::utils::{combine_validities_and, combine_validities_and_not};
use polars_compute::if_then_else::{IfThenElseKernel, if_then_else_validity};
use polars_error::PolarsContext;
use polars_utils::broadcast::broadcast_len;

#[cfg(feature = "object")]
use crate::chunked_array::object::ObjectArray;
use crate::prelude::*;
use crate::utils::{align_chunks_binary, align_chunks_ternary};

const SHAPE_MISMATCH_STR: &str =
    "shapes of `self`, `mask` and `other` are not suitable for `zip_with` operation";

fn if_then_else_broadcast_mask<T: PolarsDataType>(
    mask: bool,
    if_true: &ChunkedArray<T>,
    if_false: &ChunkedArray<T>,
) -> PolarsResult<ChunkedArray<T>>
where
    ChunkedArray<T>: ChunkExpandAtIndex<T>,
{
    let src = if mask { if_true } else { if_false };
    let other = if mask { if_false } else { if_true };
    let len = broadcast_len([src.len(), other.len()]).context(SHAPE_MISMATCH_STR)?;
    let mut ret = src.broadcast_to(len)?.into_owned();
    if ret.name() != if_true.name() {
        ret.rename(if_true.name().clone());
    }
    Ok(ret)
}

fn bool_null_to_false(mask: &BooleanArray) -> Bitmap {
    if mask.null_count() == 0 {
        mask.values().clone()
    } else {
        mask.true_and_valid()
    }
}

/// Combines the validities of ca with the bits in mask using the given combiner.
///
/// If the mask itself has validity, those null bits are converted to false.
fn combine_validities_chunked<
    T: PolarsDataType,
    F: Fn(Option<&Bitmap>, Option<&Bitmap>) -> Option<Bitmap>,
>(
    ca: &ChunkedArray<T>,
    mask: &BooleanChunked,
    combiner: F,
) -> ChunkedArray<T> {
    let (ca_al, mask_al) = align_chunks_binary(ca, mask);
    let chunks = ca_al
        .downcast_iter()
        .zip(mask_al.downcast_iter())
        .map(|(a, m)| {
            let bm = bool_null_to_false(m);
            let validity = combiner(a.validity(), Some(&bm));
            a.clone().with_validity_typed(validity)
        });
    ChunkedArray::from_chunk_iter_like(ca, chunks)
}

impl<T> ChunkZip<T> for ChunkedArray<T>
where
    T: PolarsDataType<IsStruct = FalseT>,
    T::Array: for<'a> IfThenElseKernel<Scalar<'a> = T::Physical<'a>>,
    ChunkedArray<T>: ChunkExpandAtIndex<T>,
{
    fn zip_with(
        &self,
        mask: &BooleanChunked,
        other: &ChunkedArray<T>,
    ) -> PolarsResult<ChunkedArray<T>> {
        let if_true = self;
        let if_false = other;

        // Broadcast mask.
        if mask.len() == 1 {
            return if_then_else_broadcast_mask(mask.get(0).unwrap_or(false), if_true, if_false);
        }

        // Broadcast both.
        let ret = if if_true.len() == 1 && if_false.len() == 1 {
            match (if_true.get(0), if_false.get(0)) {
                (None, None) => ChunkedArray::full_null_like(if_true, mask.len()),
                (None, Some(_)) => combine_validities_chunked(
                    &if_false.new_from_index(0, mask.len()),
                    mask,
                    combine_validities_and_not,
                ),
                (Some(_), None) => combine_validities_chunked(
                    &if_true.new_from_index(0, mask.len()),
                    mask,
                    combine_validities_and,
                ),
                (Some(t), Some(f)) => {
                    let dtype = if_true.downcast_iter().next().unwrap().dtype();
                    let chunks = mask.downcast_iter().map(|m| {
                        let bm = bool_null_to_false(m);
                        let t = t.clone();
                        let f = f.clone();
                        IfThenElseKernel::if_then_else_broadcast_both(dtype.clone(), &bm, t, f)
                    });
                    ChunkedArray::from_chunk_iter_like(if_true, chunks)
                },
            }

        // Broadcast neither.
        } else if if_true.len() == if_false.len() {
            polars_ensure!(mask.len() == if_true.len(), ShapeMismatch: SHAPE_MISMATCH_STR);
            let (mask_al, if_true_al, if_false_al) = align_chunks_ternary(mask, if_true, if_false);
            let chunks = mask_al
                .downcast_iter()
                .zip(if_true_al.downcast_iter())
                .zip(if_false_al.downcast_iter())
                .map(|((m, t), f)| IfThenElseKernel::if_then_else(&bool_null_to_false(m), t, f));
            ChunkedArray::from_chunk_iter_like(if_true, chunks)

        // Broadcast true value.
        } else if if_true.len() == 1 {
            polars_ensure!(mask.len() == if_false.len(), ShapeMismatch: SHAPE_MISMATCH_STR);
            if let Some(true_scalar) = if_true.get(0) {
                let (mask_al, if_false_al) = align_chunks_binary(mask, if_false);
                let chunks = mask_al
                    .downcast_iter()
                    .zip(if_false_al.downcast_iter())
                    .map(|(m, f)| {
                        let bm = bool_null_to_false(m);
                        let t = true_scalar.clone();
                        IfThenElseKernel::if_then_else_broadcast_true(&bm, t, f)
                    });
                ChunkedArray::from_chunk_iter_like(if_true, chunks)
            } else {
                combine_validities_chunked(if_false, mask, combine_validities_and_not)
            }

        // Broadcast false value.
        } else if if_false.len() == 1 {
            polars_ensure!(mask.len() == if_true.len(), ShapeMismatch: SHAPE_MISMATCH_STR);
            if let Some(false_scalar) = if_false.get(0) {
                let (mask_al, if_true_al) = align_chunks_binary(mask, if_true);
                let chunks =
                    mask_al
                        .downcast_iter()
                        .zip(if_true_al.downcast_iter())
                        .map(|(m, t)| {
                            let bm = bool_null_to_false(m);
                            let f = false_scalar.clone();
                            IfThenElseKernel::if_then_else_broadcast_false(&bm, t, f)
                        });
                ChunkedArray::from_chunk_iter_like(if_false, chunks)
            } else {
                combine_validities_chunked(if_true, mask, combine_validities_and)
            }
        } else {
            polars_bail!(ShapeMismatch: SHAPE_MISMATCH_STR)
        };

        Ok(ret.with_name(if_true.name().clone()))
    }
}

// Basic implementation for ObjectArray.
#[cfg(feature = "object")]
impl<T: PolarsObject> IfThenElseKernel for ObjectArray<T> {
    type Scalar<'a> = &'a T;

    fn if_then_else(mask: &Bitmap, if_true: &Self, if_false: &Self) -> Self {
        mask.iter()
            .zip(if_true.iter())
            .zip(if_false.iter())
            .map(|((m, t), f)| if m { t } else { f })
            .collect_arr()
    }

    fn if_then_else_broadcast_true(
        mask: &Bitmap,
        if_true: Self::Scalar<'_>,
        if_false: &Self,
    ) -> Self {
        mask.iter()
            .zip(if_false.iter())
            .map(|(m, f)| if m { Some(if_true) } else { f })
            .collect_arr()
    }

    fn if_then_else_broadcast_false(
        mask: &Bitmap,
        if_true: &Self,
        if_false: Self::Scalar<'_>,
    ) -> Self {
        mask.iter()
            .zip(if_true.iter())
            .map(|(m, t)| if m { t } else { Some(if_false) })
            .collect_arr()
    }

    fn if_then_else_broadcast_both(
        _dtype: ArrowDataType,
        mask: &Bitmap,
        if_true: Self::Scalar<'_>,
        if_false: Self::Scalar<'_>,
    ) -> Self {
        mask.iter()
            .map(|m| if m { if_true } else { if_false })
            .collect_arr()
    }
}

#[cfg(feature = "dtype-struct")]
impl ChunkZip<StructType> for StructChunked {
    fn zip_with(
        &self,
        mask: &BooleanChunked,
        other: &ChunkedArray<StructType>,
    ) -> PolarsResult<ChunkedArray<StructType>> {
        if mask.length == 1 {
            return if_then_else_broadcast_mask(mask.get(0).unwrap_or(false), self, other);
        }
        let length =
            broadcast_len([self.length, mask.length, other.length]).context(SHAPE_MISMATCH_STR)?;

        let mut if_true: Cow<ChunkedArray<StructType>> = Cow::Borrowed(self);
        let mut if_false: Cow<ChunkedArray<StructType>> = Cow::Borrowed(other);

        // Aligning chunks with a fragmented mask would expand the scalar to the full length.
        // When both sides are single chunks, rechunking the mask instead lets the field zips
        // broadcast the scalar. This covers a non-null scalar whose sole field is a numeric list;
        // other scalars keep the existing path for now. A singleton list also keeps it, as the
        // one-value fast path in `ListChunked::full` repeats it faster when most rows take it.
        let scalar = if self.len() == 1 { self } else { other };
        let mask = if mask.chunks().len() > 1
            && self.chunks().len() == 1
            && other.chunks().len() == 1
            && self.len() != other.len()
            && scalar.null_count() == 0
            && matches!(
                scalar.struct_fields().get_at_index(0),
                Some((_, DataType::List(inner))) if inner.is_primitive_numeric()
            )
            && let [field] = scalar.downcast_as_array().values()
            && let Some(list) = field.as_any().downcast_ref::<ListArray<i64>>()
            && list.is_valid(0)
            && list.offsets().length_at(0) != 1
        {
            mask.rechunk()
        } else {
            Cow::Borrowed(mask)
        };
        let mask = mask.as_ref();

        // align_chunks_ternary can only align chunks if:
        // - Each chunkedarray only has 1 chunk
        // - Each chunkedarray has an equal length (i.e. is broadcasted)
        //
        // Therefore, we broadcast only those that are necessary to be broadcasted.
        let needs_broadcast =
            if_true.chunks().len() > 1 || if_false.chunks().len() > 1 || mask.chunks().len() > 1;
        if needs_broadcast && length > 1 {
            if_true = self.broadcast_to(length)?;
            if_false = other.broadcast_to(length)?;
        }

        let if_true = if_true.as_ref();
        let if_false = if_false.as_ref();

        let (if_true, if_false, mask) = align_chunks_ternary(if_true, if_false, mask);

        // Prepare the boolean arrays such that Null maps to false.
        // This prevents every field doing that.
        // # SAFETY
        // We don't modify the length and update the null count.
        let mut mask = mask.into_owned();
        unsafe {
            for arr in mask.downcast_iter_mut() {
                let bm = bool_null_to_false(arr);
                *arr = BooleanArray::from_data_default(bm, None);
            }
            mask.set_null_count(0);
        }

        // Zip all the fields.
        let fields = if_true
            .fields_as_series()
            .iter()
            .zip(if_false.fields_as_series())
            .map(|(lhs, rhs)| lhs.zip_with_same_type(&mask, &rhs))
            .collect::<PolarsResult<Vec<_>>>()?;

        let mut out = StructChunked::from_series(self.name().clone(), length, fields.iter())?;

        fn rechunk_bitmaps(
            total_length: usize,
            iter: impl Iterator<Item = (usize, Option<Bitmap>)>,
        ) -> Option<Bitmap> {
            let mut rechunked_length = 0;
            let mut rechunked_validity = None;
            for (chunk_length, validity) in iter {
                if let Some(validity) = validity {
                    if validity.unset_bits() > 0 {
                        let v = rechunked_validity.get_or_insert_with(|| {
                            let mut bm = BitmapBuilder::with_capacity(total_length);
                            bm.extend_constant(rechunked_length, true);
                            bm
                        });
                        v.extend_constant(rechunked_length - v.len(), true);
                        v.extend_from_bitmap(&validity);
                    }
                }

                rechunked_length += chunk_length;
            }

            if let Some(rechunked_validity) = rechunked_validity.as_mut() {
                rechunked_validity.extend_constant(total_length - rechunked_validity.len(), true);
            }

            rechunked_validity.map(BitmapBuilder::freeze)
        }

        // Zip the validities.
        //
        // We need to take two things into account:
        // 1. The chunk lengths of `out` might not necessarily match `l`, `r` and `mask`.
        // 2. `l` and `r` might still need to be broadcasted.
        if (if_true.null_count + if_false.null_count) > 0 {
            // Create one validity mask that spans the entirety of out.
            let rechunked_validity = match (if_true.len(), if_false.len()) {
                (1, 1) if length != 1 => {
                    match (if_true.null_count() == 0, if_false.null_count() == 0) {
                        (true, true) => None,
                        (false, true) => {
                            if mask.chunks().len() == 1 {
                                let m = mask.chunks()[0]
                                    .as_any()
                                    .downcast_ref::<BooleanArray>()
                                    .unwrap()
                                    .values();
                                Some(!m)
                            } else {
                                rechunk_bitmaps(
                                    length,
                                    mask.downcast_iter()
                                        .map(|m| (m.len(), Some(m.values().clone()))),
                                )
                            }
                        },
                        (true, false) => {
                            if mask.chunks().len() == 1 {
                                let m = mask.chunks()[0]
                                    .as_any()
                                    .downcast_ref::<BooleanArray>()
                                    .unwrap()
                                    .values();
                                Some(m.clone())
                            } else {
                                rechunk_bitmaps(
                                    length,
                                    mask.downcast_iter().map(|m| (m.len(), Some(!m.values()))),
                                )
                            }
                        },
                        (false, false) => Some(Bitmap::new_zeroed(length)),
                    }
                },
                (1, _) if length != 1 => {
                    debug_assert!(
                        if_false
                            .chunk_lengths()
                            .zip(mask.chunk_lengths())
                            .all(|(r, m)| r == m)
                    );

                    let combine = if if_true.null_count() == 0 {
                        |if_false: Option<&Bitmap>, m: &Bitmap| {
                            if_false.map(|v| polars_arrow::bitmap::or(v, m))
                        }
                    } else {
                        |if_false: Option<&Bitmap>, m: &Bitmap| {
                            Some(
                                if_false
                                    .map_or_else(|| !m, |v| polars_arrow::bitmap::and_not(v, m)),
                            )
                        }
                    };

                    if if_false.chunks().len() == 1 {
                        let if_false = if_false.chunks()[0].validity();
                        let m = mask.chunks()[0]
                            .as_any()
                            .downcast_ref::<BooleanArray>()
                            .unwrap()
                            .values();

                        let validity = combine(if_false, m);
                        validity.filter(|v| v.unset_bits() > 0)
                    } else {
                        rechunk_bitmaps(
                            length,
                            if_false.chunks().iter().zip(mask.downcast_iter()).map(
                                |(chunk, mask)| {
                                    (mask.len(), combine(chunk.validity(), mask.values()))
                                },
                            ),
                        )
                    }
                },
                (_, 1) if length != 1 => {
                    debug_assert!(
                        if_true
                            .chunk_lengths()
                            .zip(mask.chunk_lengths())
                            .all(|(l, m)| l == m)
                    );

                    let combine = if if_false.null_count() == 0 {
                        |if_true: Option<&Bitmap>, m: &Bitmap| {
                            if_true.map(|v| polars_arrow::bitmap::or_not(v, m))
                        }
                    } else {
                        |if_true: Option<&Bitmap>, m: &Bitmap| {
                            Some(
                                if_true
                                    .map_or_else(|| m.clone(), |v| polars_arrow::bitmap::and(v, m)),
                            )
                        }
                    };

                    if if_true.chunks().len() == 1 {
                        let if_true = if_true.chunks()[0].validity();
                        let m = mask.chunks()[0]
                            .as_any()
                            .downcast_ref::<BooleanArray>()
                            .unwrap()
                            .values();

                        let validity = combine(if_true, m);
                        validity.filter(|v| v.unset_bits() > 0)
                    } else {
                        rechunk_bitmaps(
                            length,
                            if_true.chunks().iter().zip(mask.downcast_iter()).map(
                                |(chunk, mask)| {
                                    (mask.len(), combine(chunk.validity(), mask.values()))
                                },
                            ),
                        )
                    }
                },
                (_, _) => {
                    debug_assert!(
                        if_true
                            .chunk_lengths()
                            .zip(if_false.chunk_lengths())
                            .all(|(l, r)| l == r)
                    );
                    debug_assert!(
                        if_true
                            .chunk_lengths()
                            .zip(mask.chunk_lengths())
                            .all(|(l, r)| l == r)
                    );

                    let validities = if_true
                        .chunks()
                        .iter()
                        .zip(if_false.chunks())
                        .map(|(l, r)| (l.validity(), r.validity()));

                    rechunk_bitmaps(
                        length,
                        validities
                            .zip(mask.downcast_iter())
                            .map(|((if_true, if_false), mask)| {
                                (
                                    mask.len(),
                                    if_then_else_validity(mask.values(), if_true, if_false),
                                )
                            }),
                    )
                },
            };

            // Apply the validity spreading over the chunks of out.
            if let Some(mut rechunked_validity) = rechunked_validity {
                assert_eq!(rechunked_validity.len(), out.len());

                let num_chunks = out.chunks().len();
                let null_count = rechunked_validity.unset_bits();

                // SAFETY: We do not change the lengths of the chunks and we update the null_count
                // afterwards.
                let chunks = unsafe { out.chunks_mut() };

                if num_chunks == 1 {
                    chunks[0] = chunks[0].with_validity(Some(rechunked_validity));
                } else {
                    for chunk in chunks {
                        let chunk_len = chunk.len();
                        let chunk_validity;

                        // SAFETY: We know that rechunked_validity.len() == out.len()
                        (chunk_validity, rechunked_validity) =
                            unsafe { rechunked_validity.split_at_unchecked(chunk_len) };
                        *chunk = chunk.with_validity(
                            (chunk_validity.unset_bits() > 0).then_some(chunk_validity),
                        );
                    }
                }

                out.null_count = null_count;
            } else {
                // SAFETY: We do not change the lengths of the chunks and we update the null_count
                // afterwards.
                let chunks = unsafe { out.chunks_mut() };

                for chunk in chunks {
                    *chunk = chunk.with_validity(None);
                }

                out.null_count = 0;
            }
        }

        if cfg!(debug_assertions) {
            let start_length = out.len();
            let start_null_count = out.null_count();

            out.compute_len();

            assert_eq!(start_length, out.len());
            assert_eq!(start_null_count, out.null_count());
        }
        Ok(out)
    }
}

#[cfg(feature = "dtype-union")]
impl ChunkZip<UnionType> for UnionChunked {
    fn zip_with(&self, mask: &BooleanChunked, other: &UnionChunked) -> PolarsResult<UnionChunked> {
        polars_ensure!(
            self.dtype() == other.dtype(),
            SchemaMismatch: "cannot zip unions of dtypes {} and {}", self.dtype(), other.dtype()
        );
        if mask.len() == 1 {
            return if_then_else_broadcast_mask(mask.get(0).unwrap_or(false), self, other);
        }
        broadcast_len([self.len(), mask.len(), other.len()]).context(SHAPE_MISMATCH_STR)?;

        // Multi-chunk alignment requires equal lengths, so leave scalars out.
        let (mask, left, right) = match (self.len(), other.len()) {
            (1, 1) => (
                Cow::Borrowed(mask),
                Cow::Borrowed(self),
                Cow::Borrowed(other),
            ),
            (1, _) => {
                let (m, r) = align_chunks_binary(mask, other);
                (m, Cow::Borrowed(self), r)
            },
            (_, 1) => {
                let (m, l) = align_chunks_binary(mask, self);
                (m, l, Cow::Borrowed(other))
            },
            _ => align_chunks_ternary(mask, self, other),
        };

        fn side_chunks(ca: &UnionChunked) -> impl Iterator<Item = &LargeUnionArray> {
            let mut chunks = ca.downcast_iter();
            if ca.len() == 1 {
                let scalar = chunks.find(|a| !a.is_empty()).unwrap();
                either::Either::Left(std::iter::repeat(scalar))
            } else {
                either::Either::Right(chunks)
            }
        }

        let chunks = mask
            .downcast_iter()
            .zip(side_chunks(&left))
            .zip(side_chunks(&right))
            .map(|((m, l), r)| {
                let selected = bool_null_to_false(m);
                // Copying runs beats bulk gathers once runs average 16 rows or more.
                if selected.num_edges() * 16 <= selected.len() {
                    zip_runs(&selected, [l, r])
                } else {
                    zip_chunk(&selected, [l, r])
                }
                .boxed()
            })
            .collect();
        // SAFETY: the chunks have the physical dtype of `self`.
        Ok(unsafe { self.copy_with_chunks(chunks) })
    }
}

/// Copies one run at a time from `sides[0]` where `selected` is set and `sides[1]` elsewhere.
#[cfg(feature = "dtype-union")]
fn zip_runs(selected: &Bitmap, sides: [&LargeUnionArray; 2]) -> LargeUnionArray {
    use polars_arrow::array::LargeUnionArrayBuilder;
    use polars_arrow::array::builder::{ShareStrategy, StaticArrayBuilder};
    use polars_compute::if_then_else::if_then_else_extend;

    let mut builder = LargeUnionArrayBuilder::new(sides[0].dtype().clone());
    builder.reserve(selected.len());
    let [extend_true, extend_false] = sides.map(|a| {
        let broadcast = a.len() != selected.len();
        move |b: &mut LargeUnionArrayBuilder, start, len| {
            if broadcast {
                b.subslice_extend_each_repeated(a, 0, 1, len, ShareStrategy::Always);
            } else {
                b.subslice_extend(a, start, len, ShareStrategy::Always);
            }
        }
    });
    if_then_else_extend(&mut builder, selected, extend_true, extend_false);
    builder.freeze()
}

/// For short runs, gathers each side's contribution to each child and interleaves them in row order.
#[cfg(feature = "dtype-union")]
fn zip_chunk(selected: &Bitmap, sides: [&LargeUnionArray; 2]) -> LargeUnionArray {
    use polars_arrow::array::ChildPositions;
    use polars_compute::gather::gather_child;

    let n = selected.len();
    let mut variants: Vec<_> = (0..sides[0].fields().len())
        .map(|t| {
            let positions = sides.map(|a| ChildPositions::new(a.fields()[t].len()));
            (positions, BitmapBuilder::new())
        })
        .collect();
    let mut types = Vec::with_capacity(n);
    let mut offsets = Vec::with_capacity(n);
    let mut validity = BitmapBuilder::with_capacity(n);
    for r in 0..n {
        let s = usize::from(!selected.get_bit(r));
        let arr = sides[s];
        let i = if arr.len() == 1 { 0 } else { r };
        let (t, pos) = if arr.is_valid(i) {
            // SAFETY: `is_valid` checked the row index.
            let (t, pos) = unsafe { arr.index_unchecked(i) };
            (t, Some(pos))
        } else {
            // Null rows get a null placeholder in child 0.
            (0, None)
        };
        let (positions, from_second) = &mut variants[t];
        types.push(t as i8);
        offsets.push(from_second.len() as i64);
        positions[s].push(pos);
        from_second.push(s == 1);
        validity.push(pos.is_some());
    }

    let children = variants
        .into_iter()
        .enumerate()
        .map(|(t, ([first, second], from_second))| {
            let take = |s: usize, positions| {
                // SAFETY: each queue was sized for this child and holds only its offsets or nulls.
                unsafe { gather_child(sides[s].fields()[t].as_ref(), positions) }
            };
            if second.is_empty() {
                return take(0, first);
            }
            if first.is_empty() {
                return take(1, second);
            }

            let a = take(0, first);
            let b = take(1, second);
            let both =
                polars_arrow::compute::concatenate::concatenate(&[a.as_ref(), b.as_ref()]).unwrap();
            let mut order = ChildPositions::new(both.len());
            let (mut next_a, mut next_b) = (0, a.len());
            for second in from_second.freeze().iter() {
                let next = if second { &mut next_b } else { &mut next_a };
                order.push(Some(*next));
                *next += 1;
            }
            // SAFETY: every position is below `a.len() + b.len()`.
            unsafe { gather_child(both.as_ref(), order) }
        })
        .collect();
    // SAFETY: every row's slot points at its value, or a null for a null row, in its variant's
    // child, and the slots of each child are increasing.
    unsafe {
        LargeUnionArray::new_unchecked(
            sides[0].dtype().clone(),
            types.into(),
            offsets.into(),
            children,
            validity.into_opt_validity(),
        )
    }
}
