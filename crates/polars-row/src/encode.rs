#![allow(unsafe_op_in_unsafe_fn)]
use std::hash::{BuildHasher, Hash};
use std::mem::MaybeUninit;

use polars_arrow::array::{
    Array, BinaryArray, BinaryViewArray, BooleanArray, ChildPositions, FixedSizeListArray,
    LargeUnionArray, ListArray, PrimitiveArray, StructArray, UInt8Array, UInt16Array, UInt32Array,
    Utf8Array, Utf8ViewArray,
};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::compute::utils::combine_validities_and_many;
use polars_arrow::datatypes::ArrowDataType;
use polars_arrow::offset::Offsets;
use polars_arrow::trusted_len::TrustedLen;
use polars_arrow::types::{NativeType, Offset};
use polars_compute::cast::binary_to_binview;
use polars_compute::gather::gather_child;
use polars_dtype::categorical::CatNative;
use polars_utils::aliases::PlFixedStateQuality;
use polars_utils::float16::pf16;

use crate::fixed::numeric::FixedLengthEncoding;
use crate::fixed::{boolean, decimal, numeric, packed};
use crate::layout::{RowEncodingField, RowEncodingLayout};
use crate::row::RowEncodingOptions;
use crate::variable::{binary, no_order, utf8};
use crate::widths::RowWidths;
use crate::{
    ArrayRef, RowEncodingCategoricalContext, RowEncodingContext, with_match_arrow_primitive_type,
};

/// Encodes the columns into rows of the type chosen by `layout`. With `propagate_nulls` a row is
/// null if any of its values is null.
pub fn convert_columns(
    num_rows: usize,
    columns: &[ArrayRef],
    layout: &RowEncodingLayout,
    propagate_nulls: bool,
) -> ArrayRef {
    assert_eq!(columns.len(), layout.fields().len());
    for (column, field) in columns.iter().zip(layout.fields()) {
        assert_eq!(column.len(), num_rows);
        assert!(
            field.opt.encode_nulls() || propagate_nulls || column.null_count() == 0,
            "row encoding got a null in a column that does not encode nulls"
        );
    }

    let rows = convert_columns_no_propagate(num_rows, columns, layout);
    if propagate_nulls {
        let validities = columns.iter().map(|c| c.validity()).collect::<Vec<_>>();
        rows.with_validity(combine_validities_and_many(&validities))
    } else {
        rows
    }
}

fn convert_columns_no_propagate(
    num_rows: usize,
    columns: &[ArrayRef],
    layout: &RowEncodingLayout,
) -> ArrayRef {
    if layout.is_pass_through() {
        let column = &columns[0];
        return match column.dtype() {
            ArrowDataType::Utf8View => column
                .as_any()
                .downcast_ref::<Utf8ViewArray>()
                .unwrap()
                .to_binview()
                .boxed(),
            _ => column.clone(),
        };
    }
    if layout.is_packed() {
        return packed::encode(num_rows, columns, layout);
    }

    let rows = encode_bytes(num_rows, columns, layout.fields());
    match layout.dtype() {
        ArrowDataType::BinaryView => binary_to_binview(&rows).boxed(),
        _ => rows.boxed(),
    }
}

/// Number of rows encoded across all columns at a time.
const ENCODE_ROW_TILE: usize = 1024;

fn encode_bytes(
    num_rows: usize,
    columns: &[ArrayRef],
    fields: &[RowEncodingField],
) -> BinaryArray<i64> {
    let mut masked_out_max_length = 0;
    let mut row_widths = RowWidths::new(num_rows);
    let mut encoders = columns
        .iter()
        .zip(fields)
        .map(|(column, field)| {
            get_encoder(
                column.as_ref(),
                field.opt,
                field.ctx.as_ref(),
                &mut row_widths,
                &mut masked_out_max_length,
            )
        })
        .collect::<Vec<_>>();

    // Create an offsets array, we append 0 at the beginning here so it can serve as the final
    // offset array.
    let mut offsets = Vec::with_capacity(num_rows + 1);
    offsets.push(0);
    row_widths.extend_with_offsets(&mut offsets);

    // Create a buffer without initializing everything to zero.
    let total_num_bytes = row_widths.sum();
    let mut out = Vec::<u8>::with_capacity(total_num_bytes + masked_out_max_length);
    let buffer = &mut out.spare_capacity_mut()[..total_num_bytes + masked_out_max_length];

    let masked_out_write_offset = total_num_bytes;
    let mut scratches = EncodeScratches::default();
    if encoders.len() > 1 && encoders.iter().all(|e| e.state.is_none()) {
        let mut start = 0;
        while start < num_rows {
            let len = ENCODE_ROW_TILE.min(num_rows - start);
            for (encoder, field) in encoders.iter().zip(fields) {
                let array = encoder.array.sliced(start, len);
                unsafe {
                    encode_flat_array(
                        buffer,
                        array.as_ref(),
                        field.opt,
                        field.ctx.as_ref(),
                        &mut offsets[1 + start..1 + start + len],
                    )
                };
            }
            start += len;
        }
    } else {
        for (encoder, field) in encoders.iter_mut().zip(fields) {
            unsafe {
                encode_array(
                    buffer,
                    encoder,
                    field.opt,
                    field.ctx.as_ref(),
                    &mut offsets[1..],
                    masked_out_write_offset,
                    &mut scratches,
                )
            };
        }
    }
    // SAFETY: All the bytes in out up to total_num_bytes should now be initialized.
    unsafe {
        out.set_len(total_num_bytes);
    }

    let offsets = if size_of::<usize>() == size_of::<i64>() {
        assert!(
            (*offsets.last().unwrap() as u64) < i64::MAX as u64,
            "row encoding output overflowed"
        );

        // SAFETY: we checked overflow and size
        bytemuck::cast_vec::<usize, i64>(offsets)
    } else {
        offsets.into_iter().map(|v| v as i64).collect()
    };

    // SAFETY: monotonically increasing
    let offsets = unsafe { Offsets::new_unchecked(offsets) };

    BinaryArray::new(ArrowDataType::LargeBinary, offsets.into(), out.into(), None)
}

fn list_num_column_bytes<O: Offset>(
    array: &dyn Array,
    opt: RowEncodingOptions,
    dicts: Option<&RowEncodingContext>,
    row_widths: &mut RowWidths,
    masked_out_max_width: &mut usize,
) -> Encoder {
    let array = array.as_any().downcast_ref::<ListArray<O>>().unwrap();
    let values = array.values();

    let mut list_row_widths = RowWidths::new(values.len());
    let encoder = get_encoder(
        values.as_ref(),
        opt.into_nested(),
        dicts,
        &mut list_row_widths,
        masked_out_max_width,
    );

    match array.validity() {
        None => row_widths.push_iter(array.offsets().offset_and_length_iter().map(
            |(offset, length)| {
                let mut sum = 0;
                for i in offset..offset + length {
                    sum += list_row_widths.get(i);
                }
                1 + length + sum
            },
        )),
        Some(validity) => row_widths.push_iter(
            array
                .offsets()
                .offset_and_length_iter()
                .zip(validity.iter())
                .map(|((offset, length), is_valid)| {
                    if !is_valid {
                        if length > 0 {
                            for i in offset..offset + length {
                                *masked_out_max_width =
                                    (*masked_out_max_width).max(list_row_widths.get(i));
                            }
                        }
                        return 1;
                    }

                    let mut sum = 0;
                    for i in offset..offset + length {
                        sum += list_row_widths.get(i);
                    }
                    1 + length + sum
                }),
        ),
    };

    Encoder {
        array: array.to_boxed(),
        state: Some(Box::new(EncoderState::List(
            Box::new(encoder),
            list_row_widths,
        ))),
    }
}

fn biniter_num_column_bytes(
    array: &dyn Array,
    iter: impl ExactSizeIterator<Item = usize>,
    validity: Option<&Bitmap>,
    opt: RowEncodingOptions,
    row_widths: &mut RowWidths,
) -> Encoder {
    if opt.contains(RowEncodingOptions::NO_ORDER) {
        match validity {
            None => row_widths.push_iter(iter.map(|v| no_order::len_from_item(Some(v), opt))),
            Some(validity) => row_widths.push_iter(
                iter.zip(validity.iter())
                    .map(|(v, is_valid)| no_order::len_from_item(is_valid.then_some(v), opt)),
            ),
        }
    } else {
        match validity {
            None => row_widths.push_iter(
                iter.map(|v| crate::variable::binary::encoded_len_from_len(Some(v), opt)),
            ),
            Some(validity) => row_widths.push_iter(
                iter.zip(validity.iter())
                    .map(|(v, is_valid)| binary::encoded_len_from_len(is_valid.then_some(v), opt)),
            ),
        }
    };

    Encoder {
        array: array.to_boxed(),
        state: None,
    }
}

fn striter_num_column_bytes(
    array: &dyn Array,
    iter: impl ExactSizeIterator<Item = usize>,
    validity: Option<&Bitmap>,
    opt: RowEncodingOptions,
    row_widths: &mut RowWidths,
) -> Encoder {
    if opt.contains(RowEncodingOptions::NO_ORDER) {
        match validity {
            None => row_widths.push_iter(iter.map(|v| no_order::len_from_item(Some(v), opt))),
            Some(validity) => row_widths.push_iter(
                iter.zip(validity.iter())
                    .map(|(v, is_valid)| no_order::len_from_item(is_valid.then_some(v), opt)),
            ),
        }
    } else {
        match validity {
            None => row_widths
                .push_iter(iter.map(|v| crate::variable::utf8::len_from_item(Some(v), opt))),
            Some(validity) => row_widths.push_iter(
                iter.zip(validity.iter())
                    .map(|(v, is_valid)| utf8::len_from_item(is_valid.then_some(v), opt)),
            ),
        }
    };

    Encoder {
        array: array.to_boxed(),
        state: None,
    }
}

/// Get the encoder for a specific array.
fn get_encoder(
    array: &dyn Array,
    opt: RowEncodingOptions,
    dict: Option<&RowEncodingContext>,
    row_widths: &mut RowWidths,
    masked_out_max_width: &mut usize,
) -> Encoder {
    use ArrowDataType as D;
    let dtype = array.dtype();

    // Fast path: column has a fixed size encoding
    if let Some(size) = fixed_size(dtype, opt, dict) {
        row_widths.push_constant(size);
        let state = match dtype {
            D::FixedSizeList(_, width) => {
                let array = array.as_any().downcast_ref::<FixedSizeListArray>().unwrap();

                debug_assert_eq!(array.values().len(), array.len() * width);
                let mut nested_row_widths = RowWidths::new(array.values().len());
                let nested_encoder = get_encoder(
                    array.values().as_ref(),
                    opt.into_nested(),
                    dict,
                    &mut nested_row_widths,
                    masked_out_max_width,
                );
                Some(EncoderState::FixedSizeList(
                    Box::new(nested_encoder),
                    *width,
                    nested_row_widths,
                ))
            },
            D::Struct(_) => {
                let struct_array = array.as_any().downcast_ref::<StructArray>().unwrap();

                Some(EncoderState::Struct(match dict {
                    None => struct_array
                        .values()
                        .iter()
                        .map(|array| {
                            get_encoder(
                                array.as_ref(),
                                opt.into_nested(),
                                None,
                                &mut RowWidths::new(row_widths.num_rows()),
                                masked_out_max_width,
                            )
                        })
                        .collect(),
                    Some(RowEncodingContext::Struct(dicts)) => struct_array
                        .values()
                        .iter()
                        .zip(dicts)
                        .map(|(array, dict)| {
                            get_encoder(
                                array.as_ref(),
                                opt.into_nested(),
                                dict.as_ref(),
                                &mut RowWidths::new(row_widths.num_rows()),
                                masked_out_max_width,
                            )
                        })
                        .collect(),
                    _ => unreachable!(),
                }))
            },
            _ => None,
        };

        let state = state.map(Box::new);
        return Encoder {
            array: array.to_boxed(),
            state,
        };
    }

    // Non-fixed-size categorical path.
    if let Some(RowEncodingContext::Categorical(ctx)) = dict {
        match dtype {
            D::UInt8 => {
                assert!(opt.is_ordered() && !ctx.is_enum);
                let dc_array = array.as_any().downcast_ref::<UInt8Array>().unwrap();
                return striter_num_column_bytes(
                    array,
                    dc_array.values_iter().map(|cat| {
                        ctx.mapping
                            .cat_to_str(cat.as_cat())
                            .map(|s| s.len())
                            .unwrap_or(0)
                    }),
                    dc_array.validity(),
                    opt,
                    row_widths,
                );
            },
            D::UInt16 => {
                assert!(opt.is_ordered() && !ctx.is_enum);
                let dc_array = array.as_any().downcast_ref::<UInt16Array>().unwrap();
                return striter_num_column_bytes(
                    array,
                    dc_array.values_iter().map(|cat| {
                        ctx.mapping
                            .cat_to_str(cat.as_cat())
                            .map(|s| s.len())
                            .unwrap_or(0)
                    }),
                    dc_array.validity(),
                    opt,
                    row_widths,
                );
            },
            D::UInt32 => {
                assert!(opt.is_ordered() && !ctx.is_enum);
                let dc_array = array.as_any().downcast_ref::<UInt32Array>().unwrap();
                return striter_num_column_bytes(
                    array,
                    dc_array.values_iter().map(|cat| {
                        ctx.mapping
                            .cat_to_str(cat.as_cat())
                            .map(|s| s.len())
                            .unwrap_or(0)
                    }),
                    dc_array.validity(),
                    opt,
                    row_widths,
                );
            },
            _ => {
                // Fall through to below, should be nested type containing categorical.
                debug_assert!(dtype.is_nested())
            },
        }
    }

    match dtype {
        D::FixedSizeList(_, width) => {
            let array = array.as_any().downcast_ref::<FixedSizeListArray>().unwrap();

            debug_assert_eq!(array.values().len(), array.len() * width);
            let mut nested_row_widths = RowWidths::new(array.values().len());
            let nested_encoder = get_encoder(
                array.values().as_ref(),
                opt.into_nested(),
                dict,
                &mut nested_row_widths,
                masked_out_max_width,
            );

            let mut fsl_row_widths = nested_row_widths.collapse_chunks(*width, array.len());
            if opt.encode_nulls() {
                fsl_row_widths.push_constant(1);
            }

            row_widths.push(&fsl_row_widths);
            Encoder {
                array: array.to_boxed(),
                state: Some(Box::new(EncoderState::FixedSizeList(
                    Box::new(nested_encoder),
                    *width,
                    nested_row_widths,
                ))),
            }
        },
        D::Struct(_) => {
            let array = array.as_any().downcast_ref::<StructArray>().unwrap();

            let mut nested_encoders = Vec::with_capacity(array.values().len());
            if opt.encode_nulls() {
                row_widths.push_constant(1);
            }
            match dict {
                None => {
                    for array in array.values() {
                        let encoder = get_encoder(
                            array.as_ref(),
                            opt.into_nested(),
                            None,
                            row_widths,
                            masked_out_max_width,
                        );
                        nested_encoders.push(encoder);
                    }
                },
                Some(RowEncodingContext::Struct(dicts)) => {
                    for (array, dict) in array.values().iter().zip(dicts) {
                        let encoder = get_encoder(
                            array.as_ref(),
                            opt.into_nested(),
                            dict.as_ref(),
                            row_widths,
                            masked_out_max_width,
                        );
                        nested_encoders.push(encoder);
                    }
                },
                _ => unreachable!(),
            }
            Encoder {
                array: array.to_boxed(),
                state: Some(Box::new(EncoderState::Struct(nested_encoders))),
            }
        },

        D::List(_) => {
            list_num_column_bytes::<i32>(array, opt, dict, row_widths, masked_out_max_width)
        },
        D::LargeList(_) => {
            list_num_column_bytes::<i64>(array, opt, dict, row_widths, masked_out_max_width)
        },

        D::BinaryView => {
            let dc_array = array.as_any().downcast_ref::<BinaryViewArray>().unwrap();
            biniter_num_column_bytes(
                array,
                dc_array.views().iter().map(|v| v.length as usize),
                dc_array.validity(),
                opt,
                row_widths,
            )
        },
        D::Binary => {
            let dc_array = array.as_any().downcast_ref::<BinaryArray<i32>>().unwrap();
            biniter_num_column_bytes(
                array,
                dc_array.offsets().lengths(),
                dc_array.validity(),
                opt,
                row_widths,
            )
        },
        D::LargeBinary => {
            let dc_array = array.as_any().downcast_ref::<BinaryArray<i64>>().unwrap();
            biniter_num_column_bytes(
                array,
                dc_array.offsets().lengths(),
                dc_array.validity(),
                opt,
                row_widths,
            )
        },

        D::Utf8View => {
            let dc_array = array.as_any().downcast_ref::<Utf8ViewArray>().unwrap();
            striter_num_column_bytes(
                array,
                dc_array.views().iter().map(|v| v.length as usize),
                dc_array.validity(),
                opt,
                row_widths,
            )
        },
        D::Utf8 => {
            let dc_array = array.as_any().downcast_ref::<Utf8Array<i32>>().unwrap();
            striter_num_column_bytes(
                array,
                dc_array.offsets().lengths(),
                dc_array.validity(),
                opt,
                row_widths,
            )
        },
        D::LargeUtf8 => {
            let dc_array = array.as_any().downcast_ref::<Utf8Array<i64>>().unwrap();
            striter_num_column_bytes(
                array,
                dc_array.offsets().lengths(),
                dc_array.validity(),
                opt,
                row_widths,
            )
        },

        D::LargeUnion(_) => {
            let array = array.as_any().downcast_ref::<LargeUnionArray>().unwrap();
            union_num_column_bytes(array, opt, dict, row_widths, masked_out_max_width)
        },

        D::Union(_) => unreachable!(),
        D::Map(_, _) => unreachable!(),
        D::Extension(_) => unreachable!(),
        D::Unknown => unreachable!(),

        // All non-physical types
        D::Timestamp(_, _)
        | D::Date32
        | D::Date64
        | D::Time32(_)
        | D::Time64(_)
        | D::Duration(_)
        | D::Interval(_)
        | D::Dictionary(_, _, _)
        | D::Decimal(_, _)
        | D::Decimal32(_, _)
        | D::Decimal64(_, _)
        | D::Decimal256(_, _) => unreachable!(),

        // Should be fixed size type
        _ => unreachable!(),
    }
}

/// The context of variant `t` of a union with context `dict`.
pub(crate) fn union_variant_ctx(
    dict: Option<&RowEncodingContext>,
    t: usize,
) -> Option<&RowEncodingContext> {
    match dict {
        None => None,
        Some(RowEncodingContext::Union(dicts)) => dicts[t].as_ref(),
        Some(_) => unreachable!(),
    }
}

/// Calls `f(slot, variant)` for every valid slot of `array`, in order.
fn for_each_valid_slot(array: &LargeUnionArray, mut f: impl FnMut(usize, usize)) {
    let types = array.types();
    match array.validity() {
        None => types
            .iter()
            .enumerate()
            .for_each(|(i, &t)| f(i, t as usize)),
        Some(validity) => validity
            .true_idx_iter()
            .for_each(|i| f(i, types[i] as usize)),
    }
}

/// The children of `array` reduced to the values valid slots reference, in slot order. The
/// `k`-th valid slot of a variant then refers to value `k` of its child.
fn referenced_union_children(array: &LargeUnionArray) -> Vec<Box<dyn Array>> {
    let fields = array.fields();
    let mut counts = vec![0usize; fields.len()];
    for_each_valid_slot(array, |_, t| counts[t] += 1);

    // Offsets increase strictly per child, so a child is fully referenced iff the counts match.
    let mut positions: Vec<Option<ChildPositions>> = fields
        .iter()
        .zip(&counts)
        .map(|(c, &n)| (n != c.len()).then(|| ChildPositions::new(c.len())))
        .collect();
    if positions.iter().all(Option::is_none) {
        return fields.to_vec();
    }
    let offsets = array.offsets();
    for_each_valid_slot(array, |i, t| {
        if let Some(p) = &mut positions[t] {
            p.push(Some(offsets[i] as usize));
        }
    });
    fields
        .iter()
        .zip(positions)
        .map(|(child, positions)| match positions {
            None => child.clone(),
            // SAFETY: the positions of valid slots are in bounds.
            Some(positions) => unsafe { gather_child(child.as_ref(), positions) },
        })
        .collect()
}

/// A valid union value is its variant's tag followed by the value; a null is the null sentinel.
fn union_num_column_bytes(
    array: &LargeUnionArray,
    opt: RowEncodingOptions,
    dict: Option<&RowEncodingContext>,
    row_widths: &mut RowWidths,
    masked_out_max_width: &mut usize,
) -> Encoder {
    let children = referenced_union_children(array);
    let mut child_widths = Vec::with_capacity(children.len());
    let encoders = children
        .iter()
        .enumerate()
        .map(|(t, child)| {
            let mut widths = RowWidths::new(child.len());
            let encoder = get_encoder(
                child.as_ref(),
                opt.into_nested(),
                union_variant_ctx(dict, t),
                &mut widths,
                masked_out_max_width,
            );
            child_widths.push(widths);
            encoder
        })
        .collect();

    let mut next = vec![0usize; children.len()];
    let validity = array.validity();
    row_widths.push_iter(array.types().iter().enumerate().map(|(i, &t)| {
        if validity.is_some_and(|v| !unsafe { v.get_bit_unchecked(i) }) {
            return 1;
        }
        let t = t as usize;
        next[t] += 1;
        1 + child_widths[t].get(next[t] - 1)
    }));

    Encoder {
        array: array.to_boxed(),
        state: Some(Box::new(EncoderState::Union(encoders, child_widths))),
    }
}

struct Encoder {
    array: Box<dyn Array>,

    /// State contains nested encoders and extra information needed to encode.
    state: Option<Box<EncoderState>>,
}

enum EncoderState {
    List(Box<Encoder>, RowWidths),
    FixedSizeList(Box<Encoder>, usize, RowWidths),
    Struct(Vec<Encoder>),
    /// The encoders of the referenced children and their widths.
    Union(Vec<Encoder>, Vec<RowWidths>),
}

unsafe fn encode_strs<'a>(
    buffer: &mut [MaybeUninit<u8>],
    iter: impl Iterator<Item = Option<&'a str>>,
    opt: RowEncodingOptions,
    offsets: &mut [usize],
) {
    if opt.contains(RowEncodingOptions::NO_ORDER) {
        no_order::encode_variable_no_order(
            buffer,
            iter.map(|v| v.map(str::as_bytes)),
            opt,
            offsets,
        );
    } else {
        utf8::encode_str(buffer, iter, opt, offsets);
    }
}

unsafe fn encode_bins<'a>(
    buffer: &mut [MaybeUninit<u8>],
    iter: impl Iterator<Item = Option<&'a [u8]>>,
    opt: RowEncodingOptions,
    offsets: &mut [usize],
) {
    if opt.contains(RowEncodingOptions::NO_ORDER) {
        no_order::encode_variable_no_order(buffer, iter, opt, offsets);
    } else {
        binary::encode_iter(buffer, iter, opt, offsets);
    }
}

/// The hashes of a binary or string array, or `None` for other arrays. Strings are hashed like
/// the categories of a `CategoricalMapping`, so a string and an equal category hash equally.
fn hash_variable_width(array: &dyn Array) -> Option<PrimitiveArray<u64>> {
    fn hash<'a, T: Hash + ?Sized + 'a>(
        values: impl TrustedLen<Item = Option<&'a T>>,
    ) -> PrimitiveArray<u64> {
        let hasher = PlFixedStateQuality::default();
        PrimitiveArray::from_trusted_len_iter(values.map(|v| v.map(|v| hasher.hash_one(v))))
    }

    use ArrowDataType as D;
    let any = array.as_any();
    Some(match array.dtype() {
        D::Binary => hash(any.downcast_ref::<BinaryArray<i32>>().unwrap().iter()),
        D::LargeBinary => hash(any.downcast_ref::<BinaryArray<i64>>().unwrap().iter()),
        D::BinaryView => hash(any.downcast_ref::<BinaryViewArray>().unwrap().iter()),
        D::Utf8 => hash(any.downcast_ref::<Utf8Array<i32>>().unwrap().iter()),
        D::LargeUtf8 => hash(any.downcast_ref::<Utf8Array<i64>>().unwrap().iter()),
        D::Utf8View => hash(any.downcast_ref::<Utf8ViewArray>().unwrap().iter()),
        _ => return None,
    })
}

unsafe fn encode_cat_array<T: NativeType + FixedLengthEncoding + CatNative>(
    buffer: &mut [MaybeUninit<u8>],
    keys: &PrimitiveArray<T>,
    opt: RowEncodingOptions,
    ctx: &RowEncodingCategoricalContext,
    offsets: &mut [usize],
) {
    if opt.contains(RowEncodingOptions::HASH_ONLY) && !ctx.is_enum {
        let hashes = PrimitiveArray::from_trusted_len_iter(
            keys.iter()
                .map(|k| k.map(|&cat| ctx.mapping.cat_to_hash_unchecked(cat.as_cat()))),
        );
        numeric::encode(buffer, &hashes, opt, offsets);
    } else if ctx.is_enum || !opt.is_ordered() {
        numeric::encode(buffer, keys, opt, offsets);
    } else {
        utf8::encode_str(
            buffer,
            keys.iter()
                .map(|k| k.map(|&cat| ctx.mapping.cat_to_str_unchecked(cat.as_cat()))),
            opt,
            offsets,
        );
    }
}

unsafe fn encode_flat_array(
    buffer: &mut [MaybeUninit<u8>],
    array: &dyn Array,
    opt: RowEncodingOptions,
    dict: Option<&RowEncodingContext>,
    offsets: &mut [usize],
) {
    use ArrowDataType as D;

    if let Some(RowEncodingContext::Categorical(ctx)) = dict {
        match array.dtype() {
            D::UInt8 => {
                let keys = array.as_any().downcast_ref::<PrimitiveArray<u8>>().unwrap();
                encode_cat_array(buffer, keys, opt, ctx, offsets);
            },
            D::UInt16 => {
                let keys = array
                    .as_any()
                    .downcast_ref::<PrimitiveArray<u16>>()
                    .unwrap();
                encode_cat_array(buffer, keys, opt, ctx, offsets);
            },
            D::UInt32 => {
                let keys = array
                    .as_any()
                    .downcast_ref::<PrimitiveArray<u32>>()
                    .unwrap();
                encode_cat_array(buffer, keys, opt, ctx, offsets);
            },
            _ => unreachable!(),
        };
        return;
    }

    if opt.contains(RowEncodingOptions::HASH_ONLY)
        && let Some(hashes) = hash_variable_width(array)
    {
        numeric::encode(buffer, &hashes, opt, offsets);
        return;
    }

    match array.dtype() {
        D::Null => {},
        D::Boolean => {
            let array = array.as_any().downcast_ref::<BooleanArray>().unwrap();
            boolean::encode_bool(buffer, array.iter(), opt, offsets);
        },

        dt if dt.is_numeric() => {
            if matches!(dt, D::Int128) {
                if let Some(RowEncodingContext::Decimal(precision)) = dict {
                    decimal::encode(
                        buffer,
                        array
                            .as_any()
                            .downcast_ref::<PrimitiveArray<i128>>()
                            .unwrap(),
                        opt,
                        offsets,
                        *precision,
                    );
                    return;
                }
            }

            with_match_arrow_primitive_type!(dt, |$T| {
                let array = array.as_any().downcast_ref::<PrimitiveArray<$T>>().unwrap();
                numeric::encode(buffer, array, opt, offsets);
            })
        },

        D::Binary => {
            let array = array.as_any().downcast_ref::<BinaryArray<i32>>().unwrap();
            encode_bins(buffer, array.iter(), opt, offsets);
        },
        D::LargeBinary => {
            let array = array.as_any().downcast_ref::<BinaryArray<i64>>().unwrap();
            encode_bins(buffer, array.iter(), opt, offsets);
        },
        D::BinaryView => {
            let array = array.as_any().downcast_ref::<BinaryViewArray>().unwrap();
            if opt.contains(RowEncodingOptions::NO_ORDER) {
                no_order::encode_view_no_order(buffer, array, opt, offsets);
            } else {
                binary::encode_iter(buffer, array.iter(), opt, offsets);
            }
        },
        D::Utf8 => {
            let array = array.as_any().downcast_ref::<Utf8Array<i32>>().unwrap();
            encode_strs(buffer, array.iter(), opt, offsets);
        },
        D::LargeUtf8 => {
            let array = array.as_any().downcast_ref::<Utf8Array<i64>>().unwrap();
            encode_strs(buffer, array.iter(), opt, offsets);
        },
        D::Utf8View => {
            let array = array.as_any().downcast_ref::<Utf8ViewArray>().unwrap();
            if opt.contains(RowEncodingOptions::NO_ORDER) {
                no_order::encode_view_no_order(buffer, array, opt, offsets);
            } else {
                utf8::encode_str_view(buffer, array, opt, offsets);
            }
        },

        // Lexical ordered Categorical are cast to PrimitiveArray above.
        D::Dictionary(_, _, _) => todo!(),

        D::FixedSizeBinary(_) => todo!(),
        D::Decimal(_, _) => todo!(),
        D::Decimal32(_, _) => todo!(),
        D::Decimal64(_, _) => todo!(),
        D::Decimal256(_, _) => todo!(),

        D::Union(_) | D::LargeUnion(_) => unreachable!(),
        D::Map(_, _) => todo!(),
        D::Extension(_) => todo!(),
        D::Unknown => todo!(),

        // All are non-physical types.
        D::Timestamp(_, _)
        | D::Date32
        | D::Date64
        | D::Time32(_)
        | D::Time64(_)
        | D::Duration(_)
        | D::Interval(_) => unreachable!(),

        _ => unreachable!(),
    }
}

#[derive(Default)]
struct EncodeScratches {
    nested_offsets: Vec<usize>,
    nested_buffer: Vec<u8>,
}

impl EncodeScratches {
    fn clear(&mut self) {
        self.nested_offsets.clear();
        self.nested_buffer.clear();
    }
}

unsafe fn encode_array(
    buffer: &mut [MaybeUninit<u8>],
    encoder: &Encoder,
    opt: RowEncodingOptions,
    dict: Option<&RowEncodingContext>,
    offsets: &mut [usize],
    masked_out_write_offset: usize, // Masked out values need to be written somewhere. We just
    // reserved space at the end and tell all values to write
    // there.
    scratches: &mut EncodeScratches,
) {
    let Some(state) = &encoder.state else {
        // This is actually the main path.
        //
        // If no nested types or special types are needed, this path is taken.
        return encode_flat_array(buffer, encoder.array.as_ref(), opt, dict, offsets);
    };

    match state.as_ref() {
        EncoderState::List(nested_encoder, nested_row_widths) => {
            // @TODO: make more general.
            let array = encoder
                .array
                .as_any()
                .downcast_ref::<ListArray<i64>>()
                .unwrap();

            scratches.clear();

            scratches
                .nested_offsets
                .reserve(nested_row_widths.num_rows());
            let nested_offsets = &mut scratches.nested_offsets;

            let list_null_sentinel = opt.list_null_sentinel();
            let list_continuation_token = opt.list_continuation_token();
            let list_termination_token = opt.list_termination_token();

            match array.validity() {
                None => {
                    for (i, (offset, length)) in
                        array.offsets().offset_and_length_iter().enumerate()
                    {
                        for j in offset..offset + length {
                            buffer[offsets[i]] = MaybeUninit::new(list_continuation_token);
                            offsets[i] += 1;

                            nested_offsets.push(offsets[i]);
                            offsets[i] += nested_row_widths.get(j);
                        }
                        buffer[offsets[i]] = MaybeUninit::new(list_termination_token);
                        offsets[i] += 1;
                    }
                },
                Some(validity) => {
                    for (i, ((offset, length), is_valid)) in array
                        .offsets()
                        .offset_and_length_iter()
                        .zip(validity.iter())
                        .enumerate()
                    {
                        if !is_valid {
                            buffer[offsets[i]] = MaybeUninit::new(list_null_sentinel);
                            offsets[i] += 1;

                            // Values might have been masked out.
                            if length > 0 {
                                nested_offsets
                                    .extend(std::iter::repeat_n(masked_out_write_offset, length));
                            }

                            continue;
                        }

                        for j in offset..offset + length {
                            buffer[offsets[i]] = MaybeUninit::new(list_continuation_token);
                            offsets[i] += 1;

                            nested_offsets.push(offsets[i]);
                            offsets[i] += nested_row_widths.get(j);
                        }
                        buffer[offsets[i]] = MaybeUninit::new(list_termination_token);
                        offsets[i] += 1;
                    }
                },
            }

            unsafe {
                encode_array(
                    buffer,
                    nested_encoder,
                    opt.into_nested(),
                    dict,
                    nested_offsets,
                    masked_out_write_offset,
                    &mut EncodeScratches::default(),
                )
            };
        },
        EncoderState::FixedSizeList(array, width, nested_row_widths) => {
            encode_validity(buffer, encoder.array.validity(), opt, offsets);

            if *width == 0 {
                return;
            }

            let mut child_offsets = Vec::with_capacity(offsets.len() * width);
            for (i, offset) in offsets.iter_mut().enumerate() {
                for j in 0..*width {
                    child_offsets.push(*offset);
                    *offset += nested_row_widths.get((i * width) + j);
                }
            }

            encode_array(
                buffer,
                array.as_ref(),
                opt.into_nested(),
                dict,
                &mut child_offsets,
                masked_out_write_offset,
                scratches,
            );
            for (i, offset) in offsets.iter_mut().enumerate() {
                *offset = child_offsets[(i + 1) * width - 1];
            }
        },
        EncoderState::Struct(arrays) => {
            encode_validity(buffer, encoder.array.validity(), opt, offsets);

            match dict {
                None => {
                    for array in arrays {
                        encode_array(
                            buffer,
                            array,
                            opt.into_nested(),
                            None,
                            offsets,
                            masked_out_write_offset,
                            scratches,
                        );
                    }
                },
                Some(RowEncodingContext::Struct(dicts)) => {
                    for (array, dict) in arrays.iter().zip(dicts) {
                        encode_array(
                            buffer,
                            array,
                            opt.into_nested(),
                            dict.as_ref(),
                            offsets,
                            masked_out_write_offset,
                            scratches,
                        );
                    }
                },
                _ => unreachable!(),
            }
        },
        EncoderState::Union(encoders, child_widths) => {
            let array = encoder
                .array
                .as_any()
                .downcast_ref::<LargeUnionArray>()
                .unwrap();
            let mut child_offsets: Vec<Vec<usize>> = child_widths
                .iter()
                .map(|w| Vec::with_capacity(w.num_rows()))
                .collect();
            let validity = array.validity();
            for (i, (&t, offset)) in array.types().iter().zip(offsets.iter_mut()).enumerate() {
                if validity.is_some_and(|v| !v.get_bit_unchecked(i)) {
                    buffer[*offset] = MaybeUninit::new(opt.null_sentinel());
                    *offset += 1;
                    continue;
                }
                let t = t as usize;
                buffer[*offset] = MaybeUninit::new(opt.union_tag(t));
                *offset += 1;
                let k = child_offsets[t].len();
                child_offsets[t].push(*offset);
                *offset += child_widths[t].get(k);
            }
            for (t, (child, child_offsets)) in encoders.iter().zip(&mut child_offsets).enumerate() {
                encode_array(
                    buffer,
                    child,
                    opt.into_nested(),
                    union_variant_ctx(dict, t),
                    child_offsets,
                    masked_out_write_offset,
                    scratches,
                );
            }
        },
    }
}

unsafe fn encode_validity(
    buffer: &mut [MaybeUninit<u8>],
    validity: Option<&Bitmap>,
    opt: RowEncodingOptions,
    row_starts: &mut [usize],
) {
    if !opt.encode_nulls() {
        return;
    }
    let null_sentinel = opt.null_sentinel();
    match validity {
        None => {
            for row_start in row_starts.iter_mut() {
                buffer[*row_start] = MaybeUninit::new(1);
                *row_start += 1;
            }
        },
        Some(validity) => {
            for (row_start, is_valid) in row_starts.iter_mut().zip(validity.iter()) {
                let v = if is_valid {
                    MaybeUninit::new(1)
                } else {
                    MaybeUninit::new(null_sentinel)
                };
                buffer[*row_start] = v;
                *row_start += 1;
            }
        },
    }
}

pub fn fixed_size(
    dtype: &ArrowDataType,
    opt: RowEncodingOptions,
    dict: Option<&RowEncodingContext>,
) -> Option<usize> {
    use ArrowDataType as D;

    if opt.contains(RowEncodingOptions::HASH_ONLY) {
        let is_hashed = match dict {
            Some(RowEncodingContext::Categorical(ctx)) => {
                !ctx.is_enum && matches!(dtype, D::UInt8 | D::UInt16 | D::UInt32)
            },
            _ => matches!(
                dtype,
                D::Binary | D::LargeBinary | D::BinaryView | D::Utf8 | D::LargeUtf8 | D::Utf8View
            ),
        };
        if is_hashed {
            return Some(numeric::encoded_len::<u64>(opt));
        }
    }

    if let Some(RowEncodingContext::Categorical(ctx)) = dict {
        // If ordered categorical (non-enum) we encode strings, otherwise physical.
        if !ctx.is_enum && opt.is_ordered() {
            return None;
        }
    }

    let validity_len = opt.encode_nulls() as usize;
    let nested_opt = opt.into_nested();
    Some(match dtype {
        D::Null => 0,
        D::Boolean => 1,

        D::UInt8 => numeric::encoded_len::<u8>(opt),
        D::UInt16 => numeric::encoded_len::<u16>(opt),
        D::UInt32 => numeric::encoded_len::<u32>(opt),
        D::UInt64 => numeric::encoded_len::<u64>(opt),
        D::UInt128 => numeric::encoded_len::<u128>(opt),

        D::Int8 => numeric::encoded_len::<i8>(opt),
        D::Int16 => numeric::encoded_len::<i16>(opt),
        D::Int32 => numeric::encoded_len::<i32>(opt),
        D::Int64 => numeric::encoded_len::<i64>(opt),
        D::Int128 => match dict {
            None => numeric::encoded_len::<i128>(opt),
            Some(RowEncodingContext::Decimal(precision)) => {
                decimal::len_from_precision(*precision, opt)
            },
            _ => unreachable!(),
        },

        D::Float16 => numeric::encoded_len::<pf16>(opt),
        D::Float32 => numeric::encoded_len::<f32>(opt),
        D::Float64 => numeric::encoded_len::<f64>(opt),
        D::FixedSizeList(f, width) => {
            validity_len + width * fixed_size(f.dtype(), nested_opt, dict)?
        },
        D::Struct(fs) => match dict {
            None => {
                let mut sum = 0;
                for f in fs {
                    sum += fixed_size(f.dtype(), nested_opt, None)?;
                }
                validity_len + sum
            },
            Some(RowEncodingContext::Struct(dicts)) => {
                let mut sum = 0;
                for (f, dict) in fs.iter().zip(dicts) {
                    sum += fixed_size(f.dtype(), nested_opt, dict.as_ref())?;
                }
                validity_len + sum
            },
            _ => unreachable!(),
        },
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use polars_arrow::array::proptest::{
        ArrayArbitraryOptions, ArrowDataTypeArbitraryOptions, ArrowDataTypeArbitrarySelection,
        array_with_options,
    };

    use super::*;
    use crate::decode::decode_rows_from_array;
    use crate::layout::RowEncodingOutput;

    fn binary_offset_layout(arrays: &[ArrayRef], opts: &[RowEncodingOptions]) -> RowEncodingLayout {
        let fields = arrays
            .iter()
            .zip(opts)
            .map(|(a, opt)| RowEncodingField {
                dtype: a.dtype().clone(),
                opt: *opt,
                ctx: None,
            })
            .collect();
        RowEncodingLayout::new(fields, RowEncodingOutput::AlwaysBinaryOffset)
    }

    fn contains_float(dtype: &ArrowDataType) -> bool {
        use ArrowDataType as D;
        match dtype {
            D::Float16 | D::Float32 | D::Float64 => true,
            D::List(f) | D::LargeList(f) | D::FixedSizeList(f, _) => contains_float(f.dtype()),
            D::Struct(fs) => fs.iter().any(|f| contains_float(f.dtype())),
            _ => false,
        }
    }

    /// Encode, decode and check that the result round trips. Floats are compared through
    /// their encoding since the encoding canonicalizes them.
    fn check_round_trip(arrays: &[ArrayRef], opts: &[RowEncodingOptions]) {
        let num_rows = arrays[0].len();
        let layout = binary_offset_layout(arrays, opts);

        let encoded = convert_columns(num_rows, arrays, &layout, false);
        let decoded = unsafe { decode_rows_from_array(encoded.as_ref(), &layout) };

        for (array, decoded) in arrays.iter().zip(&decoded) {
            assert_eq!(array.len(), decoded.len());
            if !contains_float(array.dtype()) {
                assert_eq!(array, decoded);
            }
        }

        let reencoded = convert_columns(num_rows, &decoded, &layout, false);
        assert_eq!(encoded, reencoded);
    }

    fn all_options() -> Vec<RowEncodingOptions> {
        vec![
            RowEncodingOptions::new_unsorted(),
            RowEncodingOptions::new_sorted(false, false),
            RowEncodingOptions::new_sorted(false, true),
            RowEncodingOptions::new_sorted(true, false),
            RowEncodingOptions::new_sorted(true, true),
        ]
    }

    #[test]
    fn test_string_lengths_round_trip() {
        let lengths = [
            0usize, 1, 2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 23, 31, 32, 33, 47, 63, 64,
            65, 100, 253, 254, 255, 256, 300, 1000,
        ];
        let mut values: Vec<Option<String>> = Vec::new();
        for (i, len) in lengths.iter().enumerate() {
            values.push(Some(
                (0..*len)
                    .map(|j| (b'a' + ((i + j) % 26) as u8) as char)
                    .collect(),
            ));
            values.push(Some("é".repeat(*len / 2)));
            if i % 3 == 0 {
                values.push(None);
            }
        }
        let strs =
            Utf8ViewArray::from_slice(values.iter().map(|v| v.as_deref()).collect::<Vec<_>>());
        let bins = BinaryViewArray::from_slice(
            values
                .iter()
                .map(|v| v.as_deref().map(str::as_bytes))
                .collect::<Vec<_>>(),
        );
        let ints: PrimitiveArray<u64> = (0..values.len() as u64).map(Some).collect();
        let num_rows = values.len();

        for opt in all_options() {
            for array in [strs.to_boxed(), bins.to_boxed()] {
                check_round_trip(std::slice::from_ref(&array), &[opt]);
                check_round_trip(&[array.clone(), ints.to_boxed()], &[opt, opt]);
                check_round_trip(&[ints.to_boxed(), array.clone()], &[opt, opt]);
                let mut shifted = array.sliced(1, num_rows - 1).to_boxed();
                shifted = polars_arrow::compute::concatenate::concatenate(&[
                    shifted.as_ref(),
                    array.sliced(0, 1).as_ref(),
                ])
                .unwrap();
                check_round_trip(&[array.clone(), shifted], &[opt, opt]);
                // No nulls
                let array = array.with_validity(None);
                check_round_trip(std::slice::from_ref(&array), &[opt]);
            }
        }
    }

    /// The decoded strings cross the size limit of one data buffer. Slow without
    /// optimizations, so run with `cargo test --release -- --ignored`.
    #[test]
    #[ignore]
    fn test_string_buffer_rollover() {
        let value = "x".repeat(1 << 20);
        let values: Vec<Option<&str>> = (0..2048).map(|_| Some(value.as_str())).collect();
        let strs = Utf8ViewArray::from_slice(values).to_boxed();
        for opt in [
            RowEncodingOptions::new_sorted(false, false),
            RowEncodingOptions::new_unsorted(),
        ] {
            let columns = std::slice::from_ref(&strs);
            let layout = binary_offset_layout(columns, &[opt]);
            let encoded = convert_columns(strs.len(), columns, &layout, false);
            let decoded = unsafe { decode_rows_from_array(encoded.as_ref(), &layout) };
            assert_eq!(&strs, &decoded[0]);
        }
    }

    proptest::prop_compose! {
        fn arrays
            ()
            (length in 0..100usize)
            (arrays in proptest::collection::vec(array_with_options(length, ArrayArbitraryOptions {
                dtype: ArrowDataTypeArbitraryOptions {
                    allowed_dtypes: ArrowDataTypeArbitrarySelection::all() & !ArrowDataTypeArbitrarySelection::BINARY,
                    ..Default::default()
                }
            }), 1..3))
        -> Vec<Box<dyn Array>> {
            arrays
        }
    }

    proptest::proptest! {
        #[test]
        fn test_encode_arrays
            (arrays in arrays())
         {
            let opts = vec![RowEncodingOptions::default(); arrays.len()];
            convert_columns(arrays[0].len(), &arrays, &binary_offset_layout(&arrays, &opts), false);
        }
    }
}
