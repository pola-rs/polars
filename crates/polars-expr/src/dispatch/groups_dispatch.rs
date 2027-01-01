use std::borrow::Cow;
use std::sync::Arc;

use polars_arrow::array::PrimitiveArray;
use polars_arrow::array::builder::{ArrayBuilder, ShareStrategy, make_builder};
use polars_arrow::bitmap::bitmask::BitMask;
use polars_arrow::bitmap::{Bitmap, MutableBitmap};
use polars_arrow::offset::OffsetsBuffer;
use polars_arrow::trusted_len::TrustMyLength;
use polars_compute::rolling::QuantileMethod;
use polars_compute::unique::{AmortizedUnique, amortized_unique_from_dtype};
use polars_core::error::{PolarsResult, polars_bail, polars_ensure, polars_err};
use polars_core::frame::DataFrame;
use polars_core::frame::group_by::aggregations::GroupQuantile;
use polars_core::prelude::row_encode::encode_rows_unordered;
use polars_core::prelude::{
    AnyValue, BooleanChunked, ChunkCast, ChunkNestingUtils, Column, CompatLevel, DataType,
    ExplodeOptions, Float64Chunked, GroupPositions, GroupsIdx, GroupsType, IDX_DTYPE, IntoColumn,
    IntoSeries, LargeListArray, ListChunked, QuantileFractionDtypes, cast_quantile_fractions,
    explode_with_row_offsets, extract_quantiles,
};
use polars_core::runtime::RAYON;
use polars_core::scalar::Scalar;
use polars_core::series::{ChunkCompareEq, Series};
use polars_utils::itertools::Itertools;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::{IdxSize, UnitVec};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

use crate::expressions::evaluate_count_on_ac;
use crate::prelude::{AggState, AggregationContext, PhysicalExpr, UpdateGroups};
use crate::state::ExecutionState;

pub fn reverse<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);

    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;

    // Length preserving operation on scalars keeps scalar.
    if let AggState::AggregatedScalar(_) | AggState::LiteralScalar(_) = &ac.agg_state() {
        return Ok(ac);
    }

    RAYON.install(|| {
        let positions = GroupsType::Idx(match &**ac.groups().as_ref() {
            GroupsType::Idx(idx) => idx
                .into_par_iter()
                .map(|(first, idx)| {
                    (
                        idx.last().copied().unwrap_or(first),
                        idx.iter().copied().rev().collect(),
                    )
                })
                .collect(),
            GroupsType::Slice {
                groups,
                overlapping: _,
                monotonic: _,
            } => groups
                .into_par_iter()
                .map(|[start, len]| {
                    (
                        start + len.saturating_sub(1),
                        (*start..*start + *len).rev().collect(),
                    )
                })
                .collect(),
        })
        .into_sliceable();
        ac.with_groups(positions);
    });

    Ok(ac)
}

pub fn shift<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    dtype: &DataType,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 2);

    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;
    if groups.is_empty() {
        let name = ac.get_values().name().clone();
        let out = Column::full_null(name, 0, &dtype.clone().implode());
        ac.state = AggState::AggregatedList(out);
        ac.with_update_groups(UpdateGroups::WithSeriesLen);
        return Ok(ac);
    }
    let n = inputs[1].evaluate(df, state)?;
    polars_ensure!(n.len() == 1, ComputeError: "n must be a single value.");
    let n = n
        .cast(&DataType::Int64)?
        .i64()?
        .get(0)
        .ok_or_else(|| polars_err!(ComputeError: "shift value 'n' must not be null."))?;

    let lists = ac.aggregated_as_list();
    let lists = lists
        .as_ref()
        .trim_lists_to_normalized_offsets()
        .unwrap_or_else(|| lists.as_ref().clone())
        .rechunk()
        .into_owned();
    let arr = lists.downcast_as_array();
    let values = arr.values();
    let mut builder = make_builder(values.dtype());
    builder.reserve(values.len());
    let max_nulls = usize::try_from(n.unsigned_abs()).unwrap_or(usize::MAX);
    let mut has_empty = false;
    for (start, len) in arr.offsets().offset_and_length_iter() {
        has_empty |= len == 0;
        let num_nulls = max_nulls.min(len);
        let num_kept = len - num_nulls;
        if n >= 0 {
            builder.extend_nulls(num_nulls);
            builder.subslice_extend(values.as_ref(), start, num_kept, ShareStrategy::Never);
        } else {
            builder.subslice_extend(
                values.as_ref(),
                start + num_nulls,
                num_kept,
                ShareStrategy::Never,
            );
            builder.extend_nulls(num_nulls);
        }
    }
    // SAFETY: the values keep their dtype.
    let shifted = unsafe {
        Series::from_chunks_and_dtype_unchecked(
            lists.name().clone(),
            vec![builder.freeze()],
            lists.inner_dtype(),
        )
    };
    let mut out = lists.with_inner_values(&shifted);
    if !has_empty && !lists.has_nulls() {
        out.set_fast_explode();
    }
    ac.state = AggState::AggregatedList(out.into_column());
    ac.with_update_groups(UpdateGroups::WithSeriesLen);
    Ok(ac)
}

pub fn null_count<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);

    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;

    if let AggState::AggregatedScalar(s) | AggState::LiteralScalar(s) = &mut ac.state {
        *s = s.is_null().cast(&IDX_DTYPE).unwrap().into_column();
        return Ok(ac);
    }

    ac.groups();
    let values = ac.flat_naive();
    let name = values.name().clone();
    let Some(validity) = values.rechunk_validity() else {
        ac.state = AggState::AggregatedScalar(Column::new_scalar(
            name,
            (0 as IdxSize).into(),
            groups.len(),
        ));
        return Ok(ac);
    };

    RAYON.install(|| {
        let validity = BitMask::from_bitmap(&validity);
        let null_count: Vec<IdxSize> = match &**ac.groups.as_ref() {
            GroupsType::Idx(idx) => idx
                .into_par_iter()
                .map(|(_, idx)| {
                    idx.iter()
                        .map(|i| IdxSize::from(!unsafe { validity.get_bit_unchecked(*i as usize) }))
                        .sum::<IdxSize>()
                })
                .collect(),
            GroupsType::Slice {
                groups,
                overlapping: _,
                monotonic: _,
            } => groups
                .into_par_iter()
                .map(|[start, length]| {
                    unsafe { validity.sliced_unchecked(*start as usize, *length as usize) }
                        .unset_bits() as IdxSize
                })
                .collect(),
        };

        ac.state = AggState::AggregatedScalar(Column::new(name, null_count));
    });

    Ok(ac)
}

pub fn has_nulls<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);

    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;

    if let AggState::AggregatedScalar(s) | AggState::LiteralScalar(s) = &mut ac.state {
        *s = s.is_null().into_column();
        return Ok(ac);
    }

    ac.groups();
    let values = ac.flat_naive();
    let name = values.name().clone();
    let Some(validity) = values.rechunk_validity() else {
        ac.state = AggState::AggregatedScalar(Column::new_scalar(name, false.into(), groups.len()));
        return Ok(ac);
    };

    RAYON.install(|| {
        let validity = BitMask::from_bitmap(&validity);
        let has_nulls: BooleanChunked = match &**ac.groups.as_ref() {
            GroupsType::Idx(idx) => idx
                .into_par_iter()
                .map(|(_, idx)| {
                    idx.iter()
                        .any(|i| !unsafe { validity.get_bit_unchecked(*i as usize) })
                })
                .collect(),
            GroupsType::Slice {
                groups,
                overlapping: _,
                monotonic: _,
            } => groups
                .into_par_iter()
                .map(|[start, length]| {
                    unsafe { validity.sliced_unchecked(*start as usize, *length as usize) }
                        .unset_bits()
                        > 0
                })
                .collect(),
        };

        ac.state = AggState::AggregatedScalar(has_nulls.with_name(name).into_column());
    });

    Ok(ac)
}

pub fn any<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    ignore_nulls: bool,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);

    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;

    if let AggState::AggregatedScalar(s) | AggState::LiteralScalar(s) = &mut ac.state {
        if ignore_nulls {
            *s = s
                .equal_missing(&Column::new_scalar(PlSmallStr::EMPTY, true.into(), 1))
                .unwrap()
                .into_column();
        } else {
            *s = s
                .equal(&Column::new_scalar(PlSmallStr::EMPTY, true.into(), 1))
                .unwrap()
                .into_column();
        }
        return Ok(ac);
    }

    ac.groups();
    let values = ac.flat_naive();
    let values = values.bool()?;
    let out = unsafe { values.agg_any(ac.groups.as_ref(), ignore_nulls) };
    ac.state = AggState::AggregatedScalar(out.into_column());

    Ok(ac)
}

pub fn all<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    ignore_nulls: bool,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);

    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;

    if let AggState::AggregatedScalar(s) | AggState::LiteralScalar(s) = &mut ac.state {
        if ignore_nulls {
            *s = s
                .not_equal_missing(&Column::new_scalar(PlSmallStr::EMPTY, false.into(), 1))
                .unwrap()
                .into_column();
        } else {
            *s = s
                .equal(&Column::new_scalar(PlSmallStr::EMPTY, true.into(), 1))
                .unwrap()
                .into_column();
        }
        return Ok(ac);
    }

    ac.groups();
    let values = ac.flat_naive();
    let values = values.bool()?;
    let out = unsafe { values.agg_all(ac.groups.as_ref(), ignore_nulls) };
    ac.state = AggState::AggregatedScalar(out.into_column());

    Ok(ac)
}

pub fn is_empty<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    ignore_nulls: bool,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);

    // TODO: dedicated impl.
    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;
    if let AggState::AggregatedScalar(s) = &mut ac.state {
        *s = if ignore_nulls {
            s.is_null().into_column()
        } else {
            Column::new_scalar(s.name().clone(), false.into(), s.len())
        };
        return Ok(ac);
    }
    let counts = evaluate_count_on_ac(ac, !ignore_nulls)?;
    let is_empty = counts.equal(&Column::new_scalar(
        PlSmallStr::EMPTY,
        Scalar::new_idxsize(0),
        1,
    ))?;
    Ok(AggregationContext::from_agg_state(
        AggState::AggregatedScalar(is_empty.into_column()),
        Cow::Borrowed(groups),
    ))
}

#[cfg(feature = "bitwise")]
pub fn bitwise_agg<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    op: &'static str,
    f: impl Fn(&Column, &GroupsType) -> Column,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);

    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;

    if let AggState::AggregatedScalar(s) | AggState::LiteralScalar(s) = &ac.state {
        let dtype = s.dtype();
        polars_core::error::polars_ensure!(
            dtype.is_bool() | dtype.is_primitive_numeric(),
            op = op,
            dtype
        );
        return Ok(ac);
    }

    ac.groups();
    let values = ac.flat_naive();
    let out = f(values.as_ref(), ac.groups.as_ref());
    ac.state = AggState::AggregatedScalar(out.into_column());

    Ok(ac)
}

#[cfg(feature = "bitwise")]
pub fn bitwise_and<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
) -> PolarsResult<AggregationContext<'a>> {
    bitwise_agg(
        inputs,
        df,
        groups,
        state,
        "and_reduce",
        |v, groups| unsafe { v.agg_and(groups) },
    )
}

#[cfg(feature = "bitwise")]
pub fn bitwise_or<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
) -> PolarsResult<AggregationContext<'a>> {
    bitwise_agg(inputs, df, groups, state, "or_reduce", |v, groups| unsafe {
        v.agg_or(groups)
    })
}

#[cfg(feature = "bitwise")]
pub fn bitwise_xor<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
) -> PolarsResult<AggregationContext<'a>> {
    bitwise_agg(
        inputs,
        df,
        groups,
        state,
        "xor_reduce",
        |v, groups| unsafe { v.agg_xor(groups) },
    )
}

pub fn drop_items<'a>(
    mut ac: AggregationContext<'a>,
    predicate: &Bitmap,
) -> PolarsResult<AggregationContext<'a>> {
    // No elements are filtered out.
    if predicate.unset_bits() == 0 {
        if let AggState::AggregatedScalar(c) | AggState::LiteralScalar(c) = &mut ac.state {
            *c = c.to_unit_list();
            if c.len() == 1 && ac.groups.len() != 1 {
                *c = c.new_from_index(0, ac.groups.len());
            }
            ac.state = AggState::AggregatedList(std::mem::take(c));
            ac.update_groups = UpdateGroups::WithSeriesLen;
        }
        return Ok(ac);
    }

    ac.set_original_groups(false);

    // All elements are filtered out.
    if predicate.set_bits() == 0 {
        let name = ac.agg_state().name();
        let dtype = ac.agg_state().flat_dtype();

        ac.state = AggState::AggregatedList(Column::new_scalar(
            name.clone(),
            Scalar::new(
                dtype.clone().implode(),
                AnyValue::List(Series::new_empty(PlSmallStr::EMPTY, dtype)),
            ),
            ac.groups.len(),
        ));
        ac.with_update_groups(UpdateGroups::WithSeriesLen);
        return Ok(ac);
    }

    if let AggState::AggregatedScalar(c) = &mut ac.state {
        ac.state = AggState::NotAggregated(std::mem::take(c));
        ac.with_groups(
            {
                let groups = predicate
                    .iter()
                    .enumerate_idx()
                    .map(|(i, p)| [i, IdxSize::from(p)])
                    .collect();
                GroupsType::new_slice(groups, false, true)
            }
            .into_sliceable(),
        );
        ac.update_groups = UpdateGroups::No;
        return Ok(ac);
    }

    ac.groups();
    let predicate = BitMask::from_bitmap(predicate);
    RAYON.install(|| {
        let sorted_idxs_in_groups = ac.groups.has_sorted_idxs_in_groups();
        let mut positions: GroupsIdx = match &**ac.groups.as_ref() {
            GroupsType::Idx(idxs) => idxs
                .into_par_iter()
                .map(|(fst, idxs)| {
                    let out = idxs
                        .iter()
                        .copied()
                        .filter(|i| unsafe { predicate.get_bit_unchecked(*i as usize) })
                        .collect::<UnitVec<IdxSize>>();
                    (out.first().copied().unwrap_or(fst), out)
                })
                .collect(),
            GroupsType::Slice {
                groups,
                overlapping: _,
                monotonic: _,
            } => groups
                .into_par_iter()
                .map(|[start, length]| {
                    let predicate =
                        unsafe { predicate.sliced_unchecked(*start as usize, *length as usize) };
                    let num_values = predicate.set_bits();

                    if num_values == 0 {
                        (*start, UnitVec::new())
                    } else if num_values == 1 {
                        let item = *start + predicate.leading_zeros() as IdxSize;
                        let mut out = UnitVec::with_capacity(1);
                        out.push(item);
                        (item, out)
                    } else if num_values == *length as usize {
                        (*start, (*start..*start + *length).collect())
                    } else {
                        let out = unsafe {
                            TrustMyLength::new(
                                (0..*length)
                                    .filter(|i| predicate.get_bit_unchecked(*i as usize))
                                    .map(|i| i + *start),
                                num_values,
                            )
                        };
                        let out = out.collect::<UnitVec<IdxSize>>();

                        (out.first().copied().unwrap(), out)
                    }
                })
                .collect(),
        };
        positions.set_sorted_idxs_in_groups(sorted_idxs_in_groups);
        ac.with_groups(GroupsType::Idx(positions).into_sliceable());
    });

    Ok(ac)
}

pub fn drop_nans<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);
    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;
    ac.groups();
    let predicate = if ac.agg_state().flat_dtype().is_float() {
        let values = ac.flat_naive();
        let mut values = values.is_nan().unwrap();
        values.rechunk_mut();
        // A null slot can hold a NaN value, so mask with the validity.
        values.downcast_as_array().true_and_valid()
    } else {
        Bitmap::new_with_value(false, 1)
    };
    let predicate = !&predicate;
    drop_items(ac, &predicate)
}

pub fn drop_nulls<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);
    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;
    ac.groups();
    let predicate = ac.flat_naive().as_ref().clone();
    let predicate = predicate.rechunk_to_arrow(CompatLevel::newest());
    let predicate = predicate
        .validity()
        .cloned()
        .unwrap_or(Bitmap::new_with_value(true, 1));
    drop_items(ac, &predicate)
}

pub fn explode<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    options: ExplodeOptions,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);
    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;
    ac.set_groups_for_undefined_agg_states();
    let dtype = ac.agg_state().flat_dtype();
    polars_ensure!(is_nested(dtype), SchemaMismatch: "unexpected non-explodable dtype: {dtype}");

    if matches!(ac.agg_state(), AggState::NotAggregated(_))
        && explode_slice_groups(&mut ac, options)?
    {
        return Ok(ac);
    }

    let agg = match ac.agg_state() {
        AggState::AggregatedScalar(c) => c.as_materialized_series().to_unit_list(),
        _ => ac.aggregated().list()?.clone(),
    };
    let out = explode_within_lists(&agg, options)?;

    ac.with_update_groups(UpdateGroups::WithSeriesLen);
    ac.with_values_and_args(out.into_column(), true, None, false, false)?;
    Ok(ac)
}

fn is_nested(dtype: &DataType) -> bool {
    #[cfg(feature = "dtype-array")]
    return dtype.is_list() || dtype.is_array();
    #[cfg(not(feature = "dtype-array"))]
    return dtype.is_list();
}

/// Slice groups of a flat column map to slices of the exploded column, so rolling
/// windows stay lazy. Returns `false` for other group types.
fn explode_slice_groups(
    ac: &mut AggregationContext,
    options: ExplodeOptions,
) -> PolarsResult<bool> {
    ac.groups();
    let GroupsType::Slice {
        groups: slices,
        overlapping,
        monotonic,
    } = &**ac.groups.as_ref()
    else {
        return Ok(false);
    };
    let (values, row_offsets) =
        explode_with_row_offsets(ac.flat_naive().as_materialized_series(), options)?;
    let row_offsets = row_offsets.as_slice();
    let slices = slices
        .iter()
        .map(|[start, len]| {
            let lo = row_offsets[*start as usize];
            let hi = row_offsets[(*start + *len) as usize];
            [lo as IdxSize, (hi - lo) as IdxSize]
        })
        .collect();
    let groups = GroupsType::new_slice(slices, *overlapping, *monotonic).into_sliceable();

    ac.state = AggState::NotAggregated(values.into_column());
    ac.with_groups(groups);
    Ok(true)
}

/// Explode each row of a `list[list[T]]` or `list[array[T]]` into a `list[T]` row.
fn explode_within_lists(ca: &ListChunked, options: ExplodeOptions) -> PolarsResult<ListChunked> {
    if !is_nested(ca.inner_dtype()) {
        return Ok(ca.clone());
    }

    let ca = ca.rechunk();
    let arr = ca.downcast_as_array();
    let outer = arr.offsets().as_slice();
    let (first, last) = (outer[0] as usize, outer[outer.len() - 1] as usize);
    // SAFETY: the inner dtype matches the child array.
    let mut rows = unsafe {
        Series::from_chunks_and_dtype_unchecked(
            ca.name().clone(),
            vec![arr.values().sliced(first, last - first)],
            ca.inner_dtype(),
        )
    };
    if let Ok(inner) = rows.list()
        && null_rows_are_empty(inner.downcast_as_array())
    {
        // Lets explode reuse the values buffer when the options allow it.
        let mut inner = inner.clone();
        inner.set_fast_explode();
        rows = inner.into_series();
    }
    let (mut values, row_offsets) = explode_with_row_offsets(&rows, options)?;
    let row_offsets = row_offsets.as_slice();
    let mut offsets = outer
        .iter()
        .map(|o| row_offsets[*o as usize - first])
        .collect::<Vec<_>>();

    // Null groups stay null rows; drop any values they span.
    let validity = arr.validity().filter(|v| v.unset_bits() > 0).cloned();
    if let Some(validity) = &validity {
        let hides_values = offsets
            .windows(2)
            .zip(validity.iter())
            .any(|(w, valid)| !valid && w[1] > w[0]);
        if hides_values {
            (values, offsets) = drop_null_rows(&values, &offsets, validity)?;
        }
    }

    let dtype = DataType::List(Box::new(values.dtype().clone()));
    // Physical chunk, as List chunks store it; `to_arrow` would convert logical types.
    let values = values.rechunk().array_ref(0).clone();
    let arr = LargeListArray::new(
        LargeListArray::default_datatype(values.dtype().clone()),
        // SAFETY: monotonically increasing.
        unsafe { OffsetsBuffer::new_unchecked(offsets.into()) },
        values,
        validity,
    );
    // SAFETY: the arrow dtype matches the physical `dtype`.
    Ok(unsafe { ListChunked::from_chunks_and_dtype(ca.name().clone(), vec![arr.boxed()], dtype) })
}

/// Whether no null row spans values, so the values buffer is the exploded output.
fn null_rows_are_empty(arr: &LargeListArray) -> bool {
    arr.validity().is_none_or(|v| {
        arr.offsets()
            .lengths()
            .zip(v.iter())
            .all(|(len, valid)| valid || len == 0)
    })
}

/// Remove the values of null rows, returning the filtered values and new offsets.
fn drop_null_rows(
    values: &Series,
    offsets: &[i64],
    validity: &Bitmap,
) -> PolarsResult<(Series, Vec<i64>)> {
    let mut keep = MutableBitmap::with_capacity(values.len());
    let mut new_offsets = Vec::with_capacity(offsets.len());
    let mut length_so_far = 0;
    new_offsets.push(length_so_far);
    for (i, w) in offsets.windows(2).enumerate() {
        let len = w[1] - w[0];
        let is_valid = validity.get_bit(i);
        keep.extend_constant(len as usize, is_valid);
        length_so_far += if is_valid { len } else { 0 };
        new_offsets.push(length_so_far);
    }
    let keep = BooleanChunked::from_bitmap(PlSmallStr::EMPTY, keep.freeze());
    Ok((values.filter(&keep)?, new_offsets))
}

pub fn quantile<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    method: QuantileMethod,
) -> PolarsResult<AggregationContext<'a>> {
    assert!(inputs.len() == 2);

    // AggregatedScalar has no defined group structure. We fix it up here, so that we can
    // reliably call `agg_quantile` functions with the groups.
    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;
    ac.set_groups_for_undefined_agg_states();

    // Don't change names by aggregations as is done in polars-core.
    let keep_name = ac.get_values().name().clone();

    let (quantile_column, per_group) = if inputs[1].is_literal() {
        (inputs[1].evaluate(df, state)?, false)
    } else {
        match inputs[1].evaluate_on_groups(df, groups, state)?.state {
            AggState::LiteralScalar(c) => (c, false),
            AggState::AggregatedScalar(c) => (c, true),
            AggState::AggregatedList(_) | AggState::NotAggregated(_) => polars_bail!(
                ComputeError:
                    "the 'quantile' expression input should produce a single quantile per group; \
                    use `.item()` to take the single value of each group"
            ),
        }
    };
    let quantile_column = quantile_column.as_materialized_series();
    let aggregated_scalar = |out: Column| {
        Ok(AggregationContext::from_agg_state(
            AggState::AggregatedScalar(out),
            Cow::Borrowed(groups),
        ))
    };

    let per_group_quantiles;
    let quantile = if per_group {
        per_group_quantiles =
            cast_quantile_fractions(quantile_column, QuantileFractionDtypes::Number)?;
        let quantiles = per_group_quantiles.f64()?;
        if let AggState::LiteralScalar(c) = &ac.state {
            // The quantile of a single value is that value, for any valid quantile.
            let value = c.quantile_reduce(0.5, method)?;
            let dtype = value.dtype().clone();
            let mut out = Column::new_scalar(keep_name.clone(), value, groups.len());
            if quantiles.has_nulls() {
                let null = Column::full_null(keep_name, groups.len(), &dtype);
                out = out.zip_with(&quantiles.is_not_null(), &null)?;
            }
            return aggregated_scalar(out);
        }
        GroupQuantile::PerGroup(quantiles)
    } else {
        let quantile = extract_quantiles(quantile_column, QuantileFractionDtypes::Number)?
            .and_then(|quantiles| quantiles[0]);
        let Some(quantile) = quantile else {
            // A null fraction gives a null for every group, of the dtype of the quantile.
            let null = ac.flat_naive().clear().quantile_reduce(0.5, method)?;
            return aggregated_scalar(Column::new_scalar(keep_name, null, groups.len()));
        };
        if let AggState::LiteralScalar(c) = &mut ac.state {
            *c = c.quantile_reduce(quantile, method)?.into_column(keep_name);
            return Ok(ac);
        }
        GroupQuantile::Scalar(quantile)
    };

    // SAFETY: groups are in bounds.
    let mut agg = unsafe {
        ac.flat_naive()
            .into_owned()
            .agg_quantile(ac.groups(), quantile, method)
    };
    agg.rename(keep_name);
    Ok(AggregationContext::from_agg_state(
        AggState::AggregatedScalar(agg),
        Cow::Borrowed(groups),
    ))
}

#[cfg(feature = "moment")]
pub fn moment_agg<'a, S: Default>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,

    insert_one: impl Fn(&mut S, f64) + Send + Sync,
    new_from_slice: impl Fn(&PrimitiveArray<f64>, usize, usize) -> S + Send + Sync,
    finalize: impl Fn(S) -> Option<f64> + Send + Sync,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);
    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;

    if let AggState::AggregatedScalar(s) | AggState::LiteralScalar(s) = &mut ac.state {
        let ca = s.f64()?;
        *s = ca
            .iter()
            .map(|v| {
                v.and_then(|v| {
                    let mut state = S::default();
                    insert_one(&mut state, v);
                    finalize(state)
                })
            })
            .collect::<Float64Chunked>()
            .with_name(ca.name().clone())
            .into_column();
        return Ok(ac);
    }

    ac.groups();

    let name = ac.get_values().name().clone();
    let ca = ac.flat_naive();
    let ca = ca.f64()?;
    let ca = ca.rechunk();
    let arr = ca.downcast_as_array();

    let ca = RAYON.install(|| match &**ac.groups.as_ref() {
        GroupsType::Idx(idx) => {
            if let Some(validity) = arr.validity().filter(|v| v.unset_bits() > 0) {
                idx.into_par_iter()
                    .map(|(_, idx)| {
                        let mut state = S::default();
                        for &i in idx.iter() {
                            if unsafe { validity.get_bit_unchecked(i as usize) } {
                                insert_one(&mut state, arr.values()[i as usize]);
                            }
                        }
                        finalize(state)
                    })
                    .collect::<Float64Chunked>()
            } else {
                idx.into_par_iter()
                    .map(|(_, idx)| {
                        let mut state = S::default();
                        for &i in idx.iter() {
                            insert_one(&mut state, arr.values()[i as usize]);
                        }
                        finalize(state)
                    })
                    .collect::<Float64Chunked>()
            }
        },
        GroupsType::Slice {
            groups,
            overlapping: _,
            monotonic: _,
        } => groups
            .into_par_iter()
            .map(|[start, length]| finalize(new_from_slice(arr, *start as usize, *length as usize)))
            .collect::<Float64Chunked>(),
    });

    ac.state = AggState::AggregatedScalar(ca.with_name(name).into_column());
    Ok(ac)
}

#[cfg(feature = "moment")]
pub fn skew<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    bias: bool,
) -> PolarsResult<AggregationContext<'a>> {
    use polars_compute::moment::SkewState;
    moment_agg::<SkewState>(
        inputs,
        df,
        groups,
        state,
        SkewState::insert_one,
        SkewState::from_array,
        |s| s.finalize(bias),
    )
}

#[cfg(feature = "moment")]
pub fn kurtosis<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    fisher: bool,
    bias: bool,
) -> PolarsResult<AggregationContext<'a>> {
    use polars_compute::moment::KurtosisState;
    moment_agg::<KurtosisState>(
        inputs,
        df,
        groups,
        state,
        KurtosisState::insert_one,
        KurtosisState::from_array,
        |s| s.finalize(fisher, bias),
    )
}

pub fn unique<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    stable: bool,
) -> PolarsResult<AggregationContext<'a>> {
    _ = stable;

    assert_eq!(inputs.len(), 1);
    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;
    ac.groups();

    if let AggState::AggregatedScalar(c) | AggState::LiteralScalar(c) = &mut ac.state {
        *c = c.to_unit_list();
        if c.len() == 1 && ac.groups.len() != 1 {
            *c = c.new_from_index(0, ac.groups.len());
        }
        ac.state = AggState::AggregatedList(std::mem::take(c));
        ac.update_groups = UpdateGroups::WithSeriesLen;
        return Ok(ac);
    }

    let values = ac.flat_naive().to_physical_repr();
    let dtype = values.dtype();
    let values = if dtype.contains_objects() {
        polars_bail!(opq = unique, dtype);
    } else if let Some(ca) = values.try_str() {
        ca.as_binary().into_column()
    } else if dtype.is_nested() {
        encode_rows_unordered(&[values])?.into_column()
    } else {
        values
    };

    let values = values.rechunk_to_arrow(CompatLevel::newest());
    let values = values.as_ref();
    let state = amortized_unique_from_dtype(values.dtype());

    struct CloneWrapper(Box<dyn AmortizedUnique>);
    impl Clone for CloneWrapper {
        fn clone(&self) -> Self {
            Self(self.0.new_empty())
        }
    }

    RAYON.install(|| {
        let sorted_idxs_in_groups = ac.groups().has_sorted_idxs_in_groups();
        let mut positions: GroupsIdx = match &**ac.groups().as_ref() {
            GroupsType::Idx(idx) => idx
                .into_par_iter()
                .map_with(CloneWrapper(state), |state, (first, idx)| {
                    let mut idx = idx.clone();
                    unsafe { state.0.retain_unique(values, &mut idx) };
                    (idx.first().copied().unwrap_or(first), idx)
                })
                .collect(),
            GroupsType::Slice {
                groups,
                overlapping: _,
                monotonic: _,
            } => groups
                .into_par_iter()
                .map_with(CloneWrapper(state), |state, [start, len]| {
                    let mut idx = UnitVec::new();
                    state.0.arg_unique(values, &mut idx, *start, *len);
                    (idx.first().copied().unwrap_or(*start), idx)
                })
                .collect(),
        };
        positions.set_sorted_idxs_in_groups(sorted_idxs_in_groups);
        ac.with_groups(GroupsType::Idx(positions).into_sliceable());
    });

    Ok(ac)
}

fn fw_bw_fill_null<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    f_idx: impl Fn(
        std::iter::Copied<std::slice::Iter<'_, IdxSize>>,
        BitMask<'_>,
        usize,
    ) -> UnitVec<IdxSize>
    + Send
    + Sync,
    f_range: impl Fn(std::ops::Range<IdxSize>, BitMask<'_>, usize) -> UnitVec<IdxSize> + Send + Sync,
) -> PolarsResult<AggregationContext<'a>> {
    assert_eq!(inputs.len(), 1);
    let mut ac = inputs[0].evaluate_on_groups(df, groups, state)?;
    ac.groups();

    if let AggState::AggregatedScalar(_) | AggState::LiteralScalar(_) = &mut ac.state {
        return Ok(ac);
    }

    let values = ac.flat_naive();
    let Some(validity) = values.rechunk_validity() else {
        return Ok(ac);
    };

    let validity = BitMask::from_bitmap(&validity);
    RAYON.install(|| {
        let sorted_idxs_in_groups = ac.groups().has_sorted_idxs_in_groups();
        let mut positions: GroupsIdx = match &**ac.groups().as_ref() {
            GroupsType::Idx(idx) => idx
                .into_par_iter()
                .map(|(first, idx)| {
                    let idx = f_idx(idx.iter().copied(), validity, idx.len());
                    (idx.first().copied().unwrap_or(first), idx)
                })
                .collect(),
            GroupsType::Slice {
                groups,
                overlapping: _,
                monotonic: _,
            } => groups
                .into_par_iter()
                .map(|[start, len]| {
                    let idx = f_range(*start..*start + *len, validity, *len as usize);
                    (idx.first().copied().unwrap_or(*start), idx)
                })
                .collect(),
        };
        positions.set_sorted_idxs_in_groups(sorted_idxs_in_groups);
        ac.with_groups(GroupsType::Idx(positions).into_sliceable());
    });

    Ok(ac)
}

pub fn forward_fill_null<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    limit: Option<IdxSize>,
) -> PolarsResult<AggregationContext<'a>> {
    let limit = limit.unwrap_or(IdxSize::MAX);
    macro_rules! arg_forward_fill {
        (
            $iter:ident,
            $validity:ident,
            $length:ident
        ) => {{
            |$iter, $validity, $length| {
                let Some(start) = $iter
                    .clone()
                    .position(|i| unsafe { $validity.get_bit_unchecked(i as usize) })
                else {
                    return $iter.collect();
                };

                let mut idx = UnitVec::with_capacity($length);
                let mut iter = $iter;
                idx.extend((&mut iter).take(start));

                let mut current_limit = limit;
                let mut value = iter.next().unwrap();
                idx.push(value);

                idx.extend(iter.map(|i| {
                    if unsafe { $validity.get_bit_unchecked(i as usize) } {
                        current_limit = limit;
                        value = i;
                        i
                    } else if current_limit == 0 {
                        i
                    } else {
                        current_limit -= 1;
                        value
                    }
                }));
                idx
            }
        }};
    }

    fw_bw_fill_null(
        inputs,
        df,
        groups,
        state,
        arg_forward_fill!(iter, validity, length),
        arg_forward_fill!(iter, validity, length),
    )
}

pub fn backward_fill_null<'a>(
    inputs: &[Arc<dyn PhysicalExpr>],
    df: &DataFrame,
    groups: &'a GroupPositions,
    state: &ExecutionState,
    limit: Option<IdxSize>,
) -> PolarsResult<AggregationContext<'a>> {
    let limit = limit.unwrap_or(IdxSize::MAX);
    macro_rules! arg_backward_fill {
        (
            $iter:ident,
            $validity:ident,
            $length:ident
        ) => {{
            |$iter, $validity, $length| {
                let Some(start) = $iter
                    .clone()
                    .rev()
                    .position(|i| unsafe { $validity.get_bit_unchecked(i as usize) })
                else {
                    return $iter.collect();
                };

                let mut idx = UnitVec::from_iter($iter);
                let mut current_limit = limit;
                let mut value = idx[$length - start - 1];
                for i in idx[..$length - start].iter_mut().rev() {
                    if unsafe { $validity.get_bit_unchecked(*i as usize) } {
                        current_limit = limit;
                        value = *i;
                    } else if current_limit != 0 {
                        current_limit -= 1;
                        *i = value;
                    }
                }

                idx
            }
        }};
    }

    fw_bw_fill_null(
        inputs,
        df,
        groups,
        state,
        arg_backward_fill!(iter, validity, length),
        arg_backward_fill!(iter, validity, length),
    )
}

#[cfg(test)]
mod tests {
    use polars_arrow::array::{Array, Int64Array};
    use polars_core::prelude::*;

    use super::*;

    #[test]
    fn test_explode_within_lists_null_rows() {
        // Rows: [1, 2], [3], [], [4, 5].
        let inner = LargeListArray::new(
            LargeListArray::default_datatype(ArrowDataType::Int64),
            vec![0i64, 2, 3, 3, 5].try_into().unwrap(),
            Int64Array::from_slice([1, 2, 3, 4, 5]).boxed(),
            None,
        );
        // The null group still spans rows `[3]` and `[]`.
        let outer = LargeListArray::new(
            LargeListArray::default_datatype(inner.dtype().clone()),
            vec![0i64, 1, 3, 4].try_into().unwrap(),
            inner.boxed(),
            Some(Bitmap::from_iter([true, false, true])),
        );
        let ca = ListChunked::with_chunk("a".into(), outer);

        for empty_as_null in [false, true] {
            for keep_nulls in [false, true] {
                let options = ExplodeOptions {
                    empty_as_null,
                    keep_nulls,
                };
                let out = explode_within_lists(&ca, options).unwrap();
                let expected: ListChunked = ca
                    .series_iter()
                    .map(|s| s.map(|s| s.explode(options).unwrap()))
                    .collect();
                assert_eq!(
                    out.rechunk().downcast_as_array().offsets().as_slice(),
                    &[0, 2, 2, 4]
                );
                assert!(out.into_series().equals_missing(&expected.into_series()));
            }
        }
    }
}
