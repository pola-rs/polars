use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::prelude::*;
use polars_utils::arena::{Arena, Node};

use super::*;
use crate::reduce::any_all::{new_all_reduction, new_any_reduction};
#[cfg(feature = "approx_unique")]
use crate::reduce::approx_n_unique::new_approx_n_unique_reduction;
#[cfg(feature = "approx_quantile")]
use crate::reduce::approx_quantile::new_approx_quantile_sketch_reduction;
#[cfg(feature = "bitwise")]
use crate::reduce::bitwise::{
    new_bitwise_and_reduction, new_bitwise_or_reduction, new_bitwise_xor_reduction,
};
use crate::reduce::count::{CountReduce, NullCountReduce};
#[cfg(feature = "cov")]
use crate::reduce::cov::{new_cov_reduction, new_pearson_corr_reduction};
#[cfg(feature = "dtype-extension")]
use crate::reduce::extension::new_storage_reduction;
use crate::reduce::first_last::{new_first_reduction, new_item_reduction, new_last_reduction};
use crate::reduce::first_last_nonnull::{new_first_nonnull_reduction, new_last_nonnull_reduction};
use crate::reduce::has_nulls::HasNullsReduce;
use crate::reduce::implode::{new_ordered_implode_reduction, new_unordered_implode_reduction};
use crate::reduce::is_empty::IsEmptyReduce;
use crate::reduce::mean::new_mean_reduction;
use crate::reduce::min_max::{new_max_reduction, new_min_reduction, null_if_has_nulls};
use crate::reduce::min_max_by::{new_max_by_reduction, new_min_by_reduction};
#[cfg(feature = "moment")]
use crate::reduce::skew_kurtosis::{new_kurtosis_reduction, new_skew_reduction};
use crate::reduce::sum::{IdxTypeCheckedSumReducer, new_sum_reduction};
use crate::reduce::unique::{
    new_n_unique_reduction, new_unique_reduction, supports_unique_reduction,
};
use crate::reduce::var_std::new_var_std_reduction;

/// Returns `x` if `node` is `x.unique()` without `maintain_order`.
pub fn unordered_unique_input(node: Node, expr_arena: &Arena<AExpr>) -> Option<Node> {
    match expr_arena.get(node) {
        AExpr::Function {
            input,
            function: IRFunctionExpr::Unique(false),
            ..
        } => Some(input[0].node()),
        _ => None,
    }
}

/// The ascending row encoding of `node`, null where it is null.
fn row_encode_key(node: Node, dtype: DataType, expr_arena: &mut Arena<AExpr>) -> Node {
    AExprBuilder::row_encode(
        vec![ExprIR::from_node(node, expr_arena)],
        vec![dtype],
        RowEncodingVariant::Ordered {
            descending: None,
            nulls_last: None,
        },
        true,
        expr_arena,
    )
    .node()
}

/// Converts a node into a reduction + its associated selector expression.
pub fn into_reduction(
    node: Node,
    expr_arena: &mut Arena<AExpr>,
    schema: &Schema,
    is_aggregation_context: bool,
) -> PolarsResult<(Box<dyn GroupedReduction>, Vec<Node>)> {
    let get_dt = |node| {
        expr_arena
            .get(node)
            .to_dtype(&ToFieldContext::new(expr_arena, schema))?
            .materialize_unknown(false)
    };
    let (gr, in_node) = match expr_arena.get(node) {
        AExpr::Agg(agg) => match agg {
            IRAggExpr::Sum {
                input,
                null_on_empty,
            } => (new_sum_reduction(get_dt(*input)?, *null_on_empty)?, *input),
            IRAggExpr::Mean(input) => (new_mean_reduction(get_dt(*input)?)?, *input),
            IRAggExpr::Min {
                propagate_nans,
                propagate_nulls,
                input,
            }
            | IRAggExpr::Max {
                propagate_nans,
                propagate_nulls,
                input,
            } => {
                let is_max = matches!(agg, IRAggExpr::Max { .. });
                let (input, propagate_nans, propagate_nulls) =
                    (*input, *propagate_nans, *propagate_nulls);
                let dtype = get_dt(input)?;
                if dtype.is_nested() {
                    // The value at the arg min (max) of the sort order.
                    let by = row_encode_key(input, dtype.clone(), expr_arena);
                    let (by_dtype, order) = (DataType::BinaryOffset, MinMaxByOrder::SkipNulls);
                    let gr = if is_max {
                        new_max_by_reduction(dtype, by_dtype, order)?
                    } else {
                        new_min_by_reduction(dtype, by_dtype, order)?
                    };
                    return Ok((null_if_has_nulls(gr, propagate_nulls), vec![input, by]));
                }
                let new_reduction = |dtype| {
                    if is_max {
                        new_max_reduction(dtype, propagate_nans)
                    } else {
                        new_min_reduction(dtype, propagate_nans)
                    }
                };
                let gr = match dtype {
                    #[cfg(feature = "dtype-extension")]
                    DataType::Extension(..) => {
                        new_storage_reduction(new_reduction(dtype.to_storage())?, dtype)
                    },
                    dtype => new_reduction(dtype)?,
                };
                (null_if_has_nulls(gr, propagate_nulls), input)
            },
            IRAggExpr::Var(input, ddof) => (
                new_var_std_reduction(get_dt(*input)?, false, *ddof)?,
                *input,
            ),
            IRAggExpr::Std(input, ddof) => {
                (new_var_std_reduction(get_dt(*input)?, true, *ddof)?, *input)
            },
            IRAggExpr::First(input) => (new_first_reduction(get_dt(*input)?), *input),
            IRAggExpr::FirstNonNull(input) => {
                (new_first_nonnull_reduction(get_dt(*input)?), *input)
            },
            IRAggExpr::Last(input) => (new_last_reduction(get_dt(*input)?), *input),
            IRAggExpr::LastNonNull(input) => (new_last_nonnull_reduction(get_dt(*input)?), *input),
            IRAggExpr::Item { input, allow_empty } => {
                (new_item_reduction(get_dt(*input)?, *allow_empty), *input)
            },
            IRAggExpr::Count {
                input,
                include_nulls,
            } => {
                let count = Box::new(CountReduce::new(*include_nulls)) as Box<_>;
                (count, *input)
            },
            IRAggExpr::Implode {
                input,
                maintain_order: false,
            } => {
                let unique_input = unordered_unique_input(*input, expr_arena);
                let unique_dtype = unique_input.map(get_dt).transpose()?;
                match (unique_input, unique_dtype) {
                    (Some(x), Some(dt)) if supports_unique_reduction(&dt) => {
                        (new_unique_reduction(dt), x)
                    },
                    _ => (new_unordered_implode_reduction(get_dt(*input)?), *input),
                }
            },
            IRAggExpr::Implode {
                input,
                maintain_order: true,
            } => (new_ordered_implode_reduction(get_dt(*input)?), *input),
            IRAggExpr::NUnique(input) => (new_n_unique_reduction(get_dt(*input)?), *input),
            IRAggExpr::Median(_) => todo!(),
        },
        AExpr::Len => {
            if let Some(first_column) = schema.iter_names().next() {
                let out: Box<dyn GroupedReduction> = Box::new(CountReduce::new(true));
                let expr = expr_arena.add(AExpr::Column(first_column.as_str().into()));

                (out, expr)
            } else {
                // Support len aggregation on 0-width morsels, used by `scan_*().select(len())`.
                // Notes:
                // * We do this instead of projecting a scalar, because scalar literals don't
                //   project to the height of the DataFrame (in the PhysicalExpr impl).
                // * This approach is not sound for `update_groups()`, but currently that case is
                //   not hit (it would need group-by -> len on empty morsels).
                polars_ensure!(
                    !is_aggregation_context,
                    ComputeError:
                    "not implemented: len() of groups with no columns"
                );

                let out: Box<dyn GroupedReduction> =
                    Box::new(IdxTypeCheckedSumReducer::new_grouped_reduction());
                let expr = expr_arena.add(AExpr::Len);

                (out, expr)
            }
        },

        AExpr::Function {
            input: inner_exprs,
            function: IRFunctionExpr::NullCount,
            options: _,
        } => {
            assert!(inner_exprs.len() == 1);
            let input = inner_exprs[0].node();
            let count = Box::new(NullCountReduce::new()) as Box<_>;
            (count, input)
        },

        #[cfg(feature = "approx_unique")]
        AExpr::Function {
            input: inner_exprs,
            function: IRFunctionExpr::ApproxNUnique,
            options: _,
        } => {
            assert!(inner_exprs.len() == 1);
            let input = inner_exprs[0].node();
            let out = new_approx_n_unique_reduction(get_dt(input)?)?;
            (out, input)
        },

        #[cfg(feature = "approx_quantile")]
        AExpr::Function {
            input: inner_exprs,
            function:
                IRFunctionExpr::ApproxQuantileSketch {
                    method,
                    error,
                    failure_probability,
                },
            options: _,
        } => {
            assert!(inner_exprs.len() == 1);
            let input = inner_exprs[0].node();
            // Outside an aggregation context this is the single group of a `ReduceNode`, as
            // scalar windows do not reduce `approx_quantile`.
            let out = new_approx_quantile_sketch_reduction(
                get_dt(input)?,
                method.clone(),
                *error,
                *failure_probability,
                !is_aggregation_context,
            )?;
            (out, input)
        },

        #[cfg(feature = "bitwise")]
        AExpr::Function {
            input: inner_exprs,
            function: IRFunctionExpr::Bitwise(inner_fn),
            options: _,
        } => {
            assert!(inner_exprs.len() == 1);
            let input = inner_exprs[0].node();
            match inner_fn {
                IRBitwiseFunction::And => (new_bitwise_and_reduction(get_dt(input)?), input),
                IRBitwiseFunction::Or => (new_bitwise_or_reduction(get_dt(input)?), input),
                IRBitwiseFunction::Xor => (new_bitwise_xor_reduction(get_dt(input)?), input),
                _ => unreachable!(),
            }
        },

        AExpr::Function {
            input: inner_exprs,
            function: IRFunctionExpr::Boolean(inner_fn),
            options: _,
        } => {
            assert!(inner_exprs.len() == 1);
            let input = inner_exprs[0].node();
            match inner_fn {
                IRBooleanFunction::Any { ignore_nulls } => {
                    (new_any_reduction(*ignore_nulls), input)
                },
                IRBooleanFunction::All { ignore_nulls } => {
                    (new_all_reduction(*ignore_nulls), input)
                },
                IRBooleanFunction::IsEmpty { ignore_nulls } => {
                    let is_empty = Box::new(IsEmptyReduce::new(*ignore_nulls)) as Box<_>;
                    (is_empty, input)
                },
                IRBooleanFunction::HasNulls => (Box::new(HasNullsReduce::new()) as Box<_>, input),
                _ => unreachable!(),
            }
        },

        AExpr::Function {
            input: inner_exprs,
            function: IRFunctionExpr::MinBy { order },
            options: _,
        } => {
            let order = *order;
            assert!(inner_exprs.len() == 2);
            let input = inner_exprs[0].node();
            let mut by = inner_exprs[1].node();
            let input_dtype = get_dt(input)?;
            let mut by_dtype = get_dt(by)?;
            if by_dtype.is_nested() {
                by = row_encode_key(by, by_dtype, expr_arena);
                by_dtype = DataType::BinaryOffset;
            }
            if by_dtype.is_null() && order != MinMaxByOrder::SkipNulls {
                // All keys are null, so they tie.
                return Ok((new_first_reduction(input_dtype), vec![input]));
            }
            #[cfg(feature = "dtype-extension")]
            if by_dtype.is_extension() {
                let storage =
                    new_min_by_reduction(input_dtype.to_storage(), by_dtype.to_storage(), order)?;
                let gr = new_storage_reduction(storage, input_dtype);
                return Ok((gr, vec![input, by]));
            }
            let gr = new_min_by_reduction(input_dtype, by_dtype, order)?;
            return Ok((gr, vec![input, by]));
        },

        AExpr::Function {
            input: inner_exprs,
            function: IRFunctionExpr::MaxBy { order },
            options: _,
        } => {
            let order = *order;
            assert!(inner_exprs.len() == 2);
            let input = inner_exprs[0].node();
            let mut by = inner_exprs[1].node();
            let input_dtype = get_dt(input)?;
            let mut by_dtype = get_dt(by)?;
            if by_dtype.is_nested() {
                by = row_encode_key(by, by_dtype, expr_arena);
                by_dtype = DataType::BinaryOffset;
            }
            if by_dtype.is_null() && order != MinMaxByOrder::SkipNulls {
                // All keys are null, so they tie.
                return Ok((new_first_reduction(input_dtype), vec![input]));
            }
            #[cfg(feature = "dtype-extension")]
            if by_dtype.is_extension() {
                let storage =
                    new_max_by_reduction(input_dtype.to_storage(), by_dtype.to_storage(), order)?;
                let gr = new_storage_reduction(storage, input_dtype);
                return Ok((gr, vec![input, by]));
            }
            let gr = new_max_by_reduction(input_dtype, by_dtype, order)?;
            return Ok((gr, vec![input, by]));
        },

        AExpr::AnonymousAgg {
            input: inner_exprs,
            fmt_str: _,
            function,
        } => {
            let ann_agg = function.materialize()?;
            let reduction = ann_agg.as_any();
            let reduction = reduction
                .downcast_ref::<Box<dyn GroupedReduction>>()
                .unwrap();
            return Ok((
                reduction.new_empty(),
                inner_exprs.iter().map(|e| e.node()).collect(),
            ));
        },

        #[cfg(feature = "cov")]
        AExpr::Function {
            input: inner_exprs,
            function:
                IRFunctionExpr::Correlation {
                    method:
                        method @ (polars_plan::plans::IRCorrelationMethod::Covariance(_)
                        | polars_plan::plans::IRCorrelationMethod::Pearson),
                },
            options: _,
        } => {
            use polars_plan::plans::IRCorrelationMethod;
            assert!(inner_exprs.len() == 2);
            let input_x = inner_exprs[0].node();
            let input_y = inner_exprs[1].node();
            let dtype_x = get_dt(input_x)?;
            let dtype_y = get_dt(input_y)?;
            let gr: Box<dyn GroupedReduction> = match method {
                IRCorrelationMethod::Covariance(ddof) => {
                    new_cov_reduction(dtype_x, dtype_y, *ddof)?
                },
                IRCorrelationMethod::Pearson => new_pearson_corr_reduction(dtype_x, dtype_y)?,
                _ => unreachable!(),
            };
            return Ok((gr, vec![input_x, input_y]));
        },

        #[cfg(feature = "moment")]
        AExpr::Function {
            input: inner_exprs,
            function: IRFunctionExpr::Skew(bias),
            options: _,
        } => {
            assert!(inner_exprs.len() == 1);
            let input = inner_exprs[0].node();
            let out = new_skew_reduction(get_dt(input)?, *bias)?;
            (out, input)
        },

        #[cfg(feature = "moment")]
        AExpr::Function {
            input: inner_exprs,
            function: IRFunctionExpr::Kurtosis(fisher, bias),
            options: _,
        } => {
            assert!(inner_exprs.len() == 1);
            let input = inner_exprs[0].node();
            let out = new_kurtosis_reduction(get_dt(input)?, *fisher, *bias)?;
            (out, input)
        },

        _ => unreachable!(),
    };
    Ok((gr, vec![in_node]))
}
