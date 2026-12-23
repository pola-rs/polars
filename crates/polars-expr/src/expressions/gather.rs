use polars_arrow::array::builder::{ArrayBuilder, ShareStrategy, make_builder};
use polars_core::chunked_array::cast::CastOptions;
use polars_core::prelude::arity::unary_elementwise_values;
use polars_core::prelude::*;
use polars_core::with_match_physical_integer_polars_type;
use polars_ops::prelude::lst_get;
use polars_ops::series::convert_and_bound_index;

use super::*;
use crate::expressions::{AggState, AggregationContext, PhysicalExpr, UpdateGroups};

pub struct GatherExpr {
    pub(crate) phys_expr: Arc<dyn PhysicalExpr>,
    pub(crate) idx: Arc<dyn PhysicalExpr>,
    pub(crate) expr: Expr,
    pub(crate) returns_scalar: bool,
    pub(crate) null_on_oob: bool,
}

/// Gathers `idx` from the lists of `ca` in one pass over all groups. Returns `None` if there is at
/// most one group, there are nulls, an index is out of bounds or the values are nested or Object.
fn gather_flat(ca: &ListChunked, idx: &ListChunked) -> Option<ListChunked> {
    let physical = ca.inner_dtype().to_physical();
    if ca.len() <= 1
        || physical.is_nested()
        || physical.is_object()
        || ca.len() != idx.len()
        || ca.has_nulls()
        || idx.has_nulls()
    {
        return None;
    }
    let ca = ca.rechunk();
    let idx = idx
        .trim_lists_to_normalized_offsets()
        .unwrap_or_else(|| idx.clone())
        .rechunk()
        .into_owned();
    let idx_values = idx.get_inner();
    let values = ca.get_inner();
    if idx_values.has_nulls() || values.len() > IdxSize::MAX as usize {
        return None;
    }
    let idx_values = idx_values.idx().unwrap().downcast_as_array().values();

    let mut flat_idx = Vec::with_capacity(idx_values.len());
    let mut has_empty = false;
    for ((start, len), (idx_start, idx_len)) in ca
        .downcast_as_array()
        .offsets()
        .offset_and_length_iter()
        .zip(idx.downcast_as_array().offsets().offset_and_length_iter())
    {
        has_empty |= idx_len == 0;
        let mut in_bounds = true;
        flat_idx.extend(idx_values[idx_start..idx_start + idx_len].iter().map(|i| {
            in_bounds &= *i < len as IdxSize;
            (start as IdxSize).wrapping_add(*i)
        }));
        if !in_bounds {
            return None;
        }
    }
    let values = values.chunks()[0].as_ref();
    let mut builder = make_builder(values.dtype());
    builder.reserve(flat_idx.len());
    // Copy long strings, so that the output doesn't keep all strings of the input in memory.
    // SAFETY: every index is within its list, and the values keep their dtype.
    let taken = unsafe {
        builder.gather_extend(values, &flat_idx, ShareStrategy::Never);
        Series::from_chunks_and_dtype_unchecked(
            ca.name().clone(),
            vec![builder.freeze()],
            ca.inner_dtype(),
        )
    };
    let mut out = idx.with_inner_values(&taken);
    if !has_empty {
        out.set_fast_explode();
    }
    Some(out)
}

impl PhysicalExpr for GatherExpr {
    fn as_expression(&self) -> Option<&Expr> {
        Some(&self.expr)
    }

    fn evaluate_impl(&self, df: &DataFrame, state: &ExecutionState) -> PolarsResult<Column> {
        let series = self.phys_expr.evaluate(df, state)?;
        let idx = self.idx.evaluate(df, state)?;
        let idx =
            convert_and_bound_index(idx.as_materialized_series(), series.len(), self.null_on_oob)?;
        series.take(&idx)
    }

    #[allow(clippy::ptr_arg)]
    fn evaluate_on_groups_impl<'a>(
        &self,
        df: &DataFrame,
        groups: &'a GroupPositions,
        state: &ExecutionState,
    ) -> PolarsResult<AggregationContext<'a>> {
        let mut ac = self.phys_expr.evaluate_on_groups(df, groups, state)?;
        let mut idx = self.idx.evaluate_on_groups(df, groups, state)?;

        let ac_list = ac.aggregated_as_list();

        if self.returns_scalar {
            polars_ensure!(
                !matches!(idx.agg_state(), AggState::AggregatedList(_) | AggState::NotAggregated(_)),
                ComputeError: "expected single index"
            );

            // For returns_scalar=true, we can dispatch to `list.get`.
            let idx = idx.flat_naive();
            let idx = idx.cast(&DataType::Int64)?;
            let idx = idx.i64().unwrap();
            let taken = lst_get(ac_list.as_ref(), idx, self.null_on_oob)?;

            ac.with_values_and_args(taken, true, Some(&self.expr), false, true)?;
            ac.with_update_groups(UpdateGroups::No);
            return Ok(ac);
        }

        // Cast the indices to
        // - IdxSize, if they all fit.
        // - Int64,   if they all fit, e.g. if some are negative.
        // Else they keep their type. Masked out elements may give a slower path.
        let idx = idx.aggregated_as_list();
        let idx = if self.null_on_oob {
            idx.into_owned()
        } else {
            idx.apply_to_inner(&|s| {
                let dtype = s.dtype();
                polars_ensure!(
                    dtype.is_integer(),
                    op = "gather/get",
                    got = dtype,
                    expected = "integer type"
                );
                if dtype == &IDX_DTYPE {
                    return Ok(s);
                }
                // The range is checked first, so the casts don't wrap. Only scan for the
                // bounds that the dtype doesn't already give.
                let dtype_max = dtype.max()?.value().extract::<u128>().unwrap();
                let has_negative = match dtype {
                    #[cfg(feature = "dtype-i8")]
                    DataType::Int8 => s.i8()?.has_negative(),
                    #[cfg(feature = "dtype-i16")]
                    DataType::Int16 => s.i16()?.has_negative(),
                    DataType::Int32 => s.i32()?.has_negative(),
                    DataType::Int64 => s.i64()?.has_negative(),
                    #[cfg(feature = "dtype-i128")]
                    DataType::Int128 => s.i128()?.has_negative(),
                    _ => false,
                };
                if !has_negative {
                    let max = if dtype_max <= IdxSize::MAX as u128 {
                        dtype_max
                    } else {
                        s.max::<u128>()?.unwrap_or(0)
                    };
                    return if max <= IdxSize::MAX as u128 {
                        s.cast_with_options(&IDX_DTYPE, CastOptions::Overflowing)
                    } else if max <= i64::MAX as u128 {
                        s.cast_with_options(&DataType::Int64, CastOptions::Overflowing)
                    } else {
                        Ok(s)
                    };
                }
                let fits_i64 = dtype_max <= i64::MAX as u128
                    || with_match_physical_integer_polars_type!(dtype, |$T| {
                        let ca: &ChunkedArray<$T> = s.as_ref().as_ref();
                        ca.min_max().is_some_and(|(min, max)| {
                            i64::try_from(min).is_ok() && i64::try_from(max).is_ok()
                        })
                    });
                if fits_i64 {
                    s.cast_with_options(&DataType::Int64, CastOptions::Overflowing)
                } else {
                    Ok(s)
                }
            })?
        };

        let taken = if !self.null_on_oob
            && idx.inner_dtype() == &IDX_DTYPE
            && let Some(taken) = gather_flat(&ac_list, &idx)
        {
            taken.with_name(ac.get_values().name().clone())
        } else if !self.null_on_oob && idx.inner_dtype() == &IDX_DTYPE {
            // All indices are positive.
            ac_list
                .amortized_iter()
                .zip(idx.amortized_iter())
                .map(|(s, idx)| Some(s?.as_ref().take(idx?.as_ref().idx().unwrap())))
                .map(|opt_res| opt_res.transpose())
                .collect::<PolarsResult<ListChunked>>()?
                .with_name(ac.get_values().name().clone())
        } else if !self.null_on_oob && idx.inner_dtype() == &DataType::Int64 {
            // Slower path: some indices are negative.
            ac_list
                .amortized_iter()
                .zip(idx.amortized_iter())
                .map(|(s, idx)| {
                    let s = s?;
                    let idx = idx?;
                    let idx = idx.as_ref().i64().unwrap();
                    let len = s.as_ref().len() as i64;
                    // An index that is out of bounds becomes `len`, so `take` raises.
                    let idx = unary_elementwise_values(idx, |v| {
                        let v = if v < 0 { v + len } else { v };
                        (if (0..len).contains(&v) { v } else { len }) as IdxSize
                    });
                    Some(s.as_ref().take(&idx))
                })
                .map(|opt_res| opt_res.transpose())
                .collect::<PolarsResult<ListChunked>>()?
                .with_name(ac.get_values().name().clone())
        } else {
            ac_list
                .amortized_iter()
                .zip(idx.amortized_iter())
                .map(|(s, idx)| {
                    let s = s?;
                    let idx =
                        convert_and_bound_index(idx?.as_ref(), s.as_ref().len(), self.null_on_oob);
                    Some(idx.and_then(|idx| s.as_ref().take(&idx)))
                })
                .map(|opt_res| opt_res.transpose())
                .collect::<PolarsResult<ListChunked>>()?
                .with_name(ac.get_values().name().clone())
        };

        ac.with_agg_state(AggState::AggregatedList(taken.into_column()));
        ac.with_update_groups(UpdateGroups::WithSeriesLen);
        Ok(ac)
    }

    fn to_field(&self, input_schema: &Schema) -> PolarsResult<Field> {
        self.phys_expr.to_field(input_schema)
    }

    fn is_scalar(&self) -> bool {
        self.returns_scalar
    }
}
