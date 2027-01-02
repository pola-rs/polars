use std::sync::Arc;

use parking_lot::Mutex;
use polars_core::frame::DataFrame;
use polars_core::prelude::{
    Field, IDX_DTYPE, InitHashMaps, PlIndexMap, PlIndexSet, SortMultipleOptions,
};
use polars_core::scalar::Scalar;
use polars_core::schema::Schema;
use polars_defs::join::{JoinArgs, JoinType, MaintainOrderJoin};
use polars_error::{PolarsResult, polars_err};
use polars_expr::hash_keys::KeyRange;
use polars_expr::reduce::{supports_unique_reduction, unordered_unique_input};
use polars_expr::state::ExecutionState;
use polars_mem_engine::create_physical_plan;
use polars_plan::plans::expr_ir::{ExprIR, OutputName};
use polars_plan::plans::{
    AExpr, CanonicalExprId, CanonicalExprMap, IR, IRAggExpr, IRFunctionExpr, write_group_by,
};
use polars_plan::prelude::*;
use polars_plan::utils::{aexpr_to_leaf_names_iter, rename_columns};
use polars_utils::arena::{Arena, Node};
use polars_utils::format_pl_smallstr;
use polars_utils::pl_str::PlSmallStr;
use recursive::recursive;
use slotmap::DenseSlotMap;

use super::{PhysNode, PhysNodeKey, PhysNodeKind, PhysStream, StreamingLowerIRContext};
use crate::physical_plan::lower_expr::{
    build_hstack_stream, build_select_stream, build_sort_stream, compute_output_schema,
    input_height_expr,
};
use crate::physical_plan::lower_ir::{
    build_explode_stream, build_filter_stream, build_row_idx_stream, build_slice_stream,
};
use crate::physical_plan::split_select::{
    guards_fallible_arm, split_pre_post_select_minsize_elementwise,
};
use crate::unique_column_name;
use crate::utils::late_materialized_df::LateMaterializedDataFrame;

#[derive(Copy, Clone, Debug)]
pub enum GroupByLowerKind {
    Groups,
    Over,
}

/// The schema a `PhysNodeKind::GroupBy` input has after evaluating its fused agg inputs,
/// in order, each of which may refer to those before it.
pub fn augmented_group_by_input_schema(
    input_schema: &Arc<Schema>,
    fused: &[ExprIR],
    expr_arena: &Arena<AExpr>,
) -> PolarsResult<Arc<Schema>> {
    if fused.is_empty() {
        return Ok(input_schema.clone());
    }
    let mut schema = Schema::clone(input_schema);
    for e in fused {
        let fused_schema = compute_output_schema(&schema, std::slice::from_ref(e), expr_arena)?;
        schema.merge(Arc::unwrap_or_clone(fused_schema));
    }
    Ok(Arc::new(schema))
}

#[allow(clippy::too_many_arguments)]
fn build_group_by_fallback(
    input: PhysStream,
    keys: &[ExprIR],
    aggs: &[ExprIR],
    output_schema: Arc<Schema>,
    maintain_order: bool,
    options: Arc<GroupbyOptionsIR>,
    apply: Option<PlanCallback<DataFrame, DataFrame>>,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    format_str: Option<String>,
) -> PolarsResult<PhysStream> {
    let input_schema = input.output_schema(phys_sm).clone();
    let lmdf = Arc::new(LateMaterializedDataFrame::default());
    let mut lp_arena = Arena::default();
    let input_lp_node = lp_arena.add(lmdf.clone().as_ir_node(input_schema));
    let group_by_lp_node = lp_arena.add(IR::GroupBy {
        input: input_lp_node,
        keys: keys.to_vec(),
        aggs: aggs.to_vec(),
        schema: output_schema.clone(),
        maintain_order,
        options,
        apply,
    });
    let executor = Mutex::new(create_physical_plan(
        group_by_lp_node,
        &mut lp_arena,
        expr_arena,
        None,
    )?);

    let group_by_node = PhysNode::new(
        output_schema,
        PhysNodeKind::InMemoryMap {
            input,
            map: Arc::new(move |df| {
                lmdf.set_materialized_dataframe(df);
                let mut state = ExecutionState::new();
                executor.lock().execute(&mut state)
            }),
            format_str,
        },
    );

    Ok(PhysStream::first(phys_sm.insert(group_by_node)))
}

// Given an aggregate expression returns a column expression which is to
// represent the aggregate result in the post-select.
//
// For each input to this aggregate uniq_input_names is updated to map the
// unique id of the input expressions to an input column the aggregate
// expression expects.
//
// uniq_agg_exprs is updated with the unique id of the aggregate mapping to
// the aggregate expression and vector of unique input ids for that aggregate.
//
// If unique_of is Some(x), expr is implode(unique(x)) and x becomes the input.
#[allow(clippy::too_many_arguments)]
fn replace_agg_uniq(
    expr: Node,
    unique_of: Option<Node>,
    canonical_exprs: &mut CanonicalExprMap,
    expr_props: &mut ExprProperties,
    expr_arena: &mut Arena<AExpr>,
    agg_exprs: &mut Vec<ExprIR>,
    uniq_input_names: &mut PlIndexMap<CanonicalExprId, PlSmallStr>,
    uniq_agg_exprs: &mut PlIndexMap<CanonicalExprId, (ExprIR, Vec<CanonicalExprId>)>,
    uniq_elementwise_exprs: &mut PlIndexMap<CanonicalExprId, ExprIR>,
    substream_input_ids: &mut PlIndexSet<CanonicalExprId>,
) -> Node {
    let aexpr = expr_arena.get(expr).clone();
    let mut inputs = Vec::new();
    aexpr.inputs_rev(&mut inputs);
    inputs.reverse();

    let agg_id = canonical_exprs.resolve(expr, expr_arena);
    let name = uniq_agg_exprs
        .entry(agg_id)
        .or_insert_with(|| {
            let mut input_ids = Vec::new();
            let input_cols = inputs
                .iter()
                .map(|input| {
                    if let Some(x) = unique_of {
                        let (Some(x_id), x_col) = replace_elementwise_components(
                            x,
                            canonical_exprs,
                            expr_props,
                            expr_arena,
                            uniq_input_names,
                            uniq_elementwise_exprs,
                            substream_input_ids,
                        ) else {
                            unreachable!()
                        };
                        input_ids.push(x_id);
                        return AExprBuilder::function(
                            vec![ExprIR::from_node(x_col, expr_arena)],
                            IRFunctionExpr::Unique(false),
                            expr_arena,
                        )
                        .node();
                    }

                    let (input_id, node) = replace_elementwise_components(
                        *input,
                        canonical_exprs,
                        expr_props,
                        expr_arena,
                        uniq_input_names,
                        uniq_elementwise_exprs,
                        substream_input_ids,
                    );
                    if let Some(id) = input_id {
                        // Already elementwise.
                        input_ids.push(id);
                        node
                    } else {
                        let input_id = canonical_exprs.resolve(node, expr_arena);
                        input_ids.push(input_id);
                        let input_col = uniq_input_names
                            .entry(input_id)
                            .or_insert_with(unique_column_name)
                            .clone();
                        expr_arena.add(AExpr::Column(input_col))
                    }
                })
                .collect::<Vec<_>>();
            let trans_agg_node = expr_arena.add(aexpr.replace_inputs(&input_cols));

            // Add to aggregation expressions and replace with a reference to its output.
            let agg_expr = ExprIR::new(trans_agg_node, OutputName::Alias(unique_column_name()));
            agg_exprs.push(agg_expr.clone());
            (agg_expr, input_ids)
        })
        .0
        .output_name()
        .clone();
    expr_arena.add(AExpr::Column(name))
}

/// Replaces all elementwise subexpressions with column references, storing the elementwise
/// expressions uniquely in canonical_exprs/uniq_elementwise_exprs keys.
#[recursive]
fn replace_elementwise_components(
    expr: Node,
    canonical_exprs: &mut CanonicalExprMap,
    expr_props: &mut ExprProperties,
    expr_arena: &mut Arena<AExpr>,
    uniq_input_names: &mut PlIndexMap<CanonicalExprId, PlSmallStr>,
    uniq_elementwise_exprs: &mut PlIndexMap<CanonicalExprId, ExprIR>,
    substream_input_ids: &mut PlIndexSet<CanonicalExprId>,
) -> (Option<CanonicalExprId>, Node) {
    if expr_props.is_elementwise(expr, expr_arena)
        || (expr_props.is_input_independent(expr, expr_arena) && is_scalar_ae(expr, expr_arena))
    {
        let id = canonical_exprs.resolve(expr, expr_arena);
        let name = uniq_input_names
            .entry(id)
            .or_insert_with(unique_column_name)
            .clone();
        let node = uniq_elementwise_exprs
            .entry(id)
            .or_insert_with(|| ExprIR::from_column_name(name, expr_arena))
            .node();
        (Some(id), node)
    } else {
        let aexpr = expr_arena.get(expr).clone();
        let mut inputs = Vec::new();
        aexpr.inputs_rev(&mut inputs);
        inputs.reverse();

        for input in &mut inputs {
            let (input_id, node) = replace_elementwise_components(
                *input,
                canonical_exprs,
                expr_props,
                expr_arena,
                uniq_input_names,
                uniq_elementwise_exprs,
                substream_input_ids,
            );
            substream_input_ids.extend(input_id);
            *input = node;
        }
        let rec_node = expr_arena.add(aexpr.replace_inputs(&inputs));
        (None, rec_node)
    }
}

/// Whether `node`, evaluated on a struct, reads a field of that struct outside the evaluation of a
/// list, which runs when the struct is available.
fn reads_struct_field(node: Node, expr_arena: &Arena<AExpr>) -> bool {
    let mut stack = vec![node];
    while let Some(node) = stack.pop() {
        match expr_arena.get(node) {
            AExpr::StructField(_) => return true,
            // Its evaluation reads the fields of `expr`.
            AExpr::StructEval { expr, .. } => stack.push(*expr),
            ae => ae.inputs_rev(&mut stack),
        }
    }
    false
}

/// Whether `expr` has a struct evaluation that reads fields and is not elementwise. Its
/// aggregations would read the fields from the input of the group-by.
fn has_grouped_struct_eval(
    expr: Node,
    expr_props: &mut ExprProperties,
    expr_arena: &Arena<AExpr>,
) -> bool {
    if !has_aexpr(expr, expr_arena, |ae| {
        matches!(ae, AExpr::StructEval { .. })
    }) {
        return false;
    }
    // The nodes, and whether they are below an aggregation.
    let mut stack = vec![(expr, false)];
    let mut inputs = Vec::new();
    while let Some((node, is_agg_input)) = stack.pop() {
        // Evaluated once for all groups.
        if expr_props.is_input_independent(node, expr_arena)
            && (!is_agg_input || is_scalar_ae(node, expr_arena))
        {
            continue;
        }
        let ae = expr_arena.get(node);
        if let AExpr::StructEval { evaluation, .. } = ae
            && !expr_props.is_elementwise(node, expr_arena)
            && evaluation
                .iter()
                .any(|e| reads_struct_field(e.node(), expr_arena))
        {
            return true;
        }
        match ae {
            AExpr::StructEval { .. } => ae.children_rev(&mut inputs),
            // The evaluation of an `Eval` does not aggregate groups.
            _ => ae.inputs_rev(&mut inputs),
        }
        let is_agg_input = is_agg_input
            || match ae {
                AExpr::Agg(_) => true,
                AExpr::Function { options, .. } => !options.is_elementwise(),
                _ => false,
            };
        stack.extend(inputs.drain(..).map(|input| (input, is_agg_input)));
    }
    false
}

/// Tries to lower an expression as a 'elementwise scalar agg expression'.
///
/// Such an expression is defined as the elementwise combination of scalar
/// aggregations.
#[recursive]
#[allow(clippy::too_many_arguments)]
fn try_lower_elementwise_scalar_agg_expr(
    expr: Node,
    gbl_kind: GroupByLowerKind,
    input_schema: &Schema,
    canonical_exprs: &mut CanonicalExprMap,
    expr_props: &mut ExprProperties,
    expr_arena: &mut Arena<AExpr>,
    agg_exprs: &mut Vec<ExprIR>,
    uniq_input_names: &mut PlIndexMap<CanonicalExprId, PlSmallStr>,
    uniq_agg_exprs: &mut PlIndexMap<CanonicalExprId, (ExprIR, Vec<CanonicalExprId>)>,
    uniq_elementwise_exprs: &mut PlIndexMap<CanonicalExprId, ExprIR>,
    substream_input_ids: &mut PlIndexSet<CanonicalExprId>,
    unique_input_ids: &PlIndexSet<CanonicalExprId>,
) -> Option<Node> {
    // Helper macros to simplify (recursive) calls.
    macro_rules! lower_rec {
        ($input:expr) => {
            try_lower_elementwise_scalar_agg_expr(
                $input,
                gbl_kind,
                input_schema,
                canonical_exprs,
                expr_props,
                expr_arena,
                agg_exprs,
                uniq_input_names,
                uniq_agg_exprs,
                uniq_elementwise_exprs,
                substream_input_ids,
                unique_input_ids,
            )
        };
    }

    macro_rules! replace_agg_uniq {
        ($input:expr) => {
            replace_agg_uniq!($input, unique_of = None)
        };
        ($input:expr, unique_of = $x:expr) => {
            replace_agg_uniq(
                $input,
                $x,
                canonical_exprs,
                expr_props,
                expr_arena,
                agg_exprs,
                uniq_input_names,
                uniq_agg_exprs,
                uniq_elementwise_exprs,
                substream_input_ids,
            )
        };
    }

    if expr_props.is_input_independent(expr, expr_arena) {
        if is_scalar_ae(expr, expr_arena) {
            return Some(expr);
        } else {
            let agg = IRAggExpr::Implode {
                input: expr,
                maintain_order: true,
            };
            return Some(expr_arena.add(AExpr::Agg(agg)));
        }
    }

    // Whether `x` can be the input of a unique reduction.
    let mut unique_reducible = |x: Node, expr_arena: &Arena<AExpr>| {
        expr_props.is_elementwise(x, expr_arena)
            && expr_arena
                .get(x)
                .to_dtype(&ToFieldContext::new(expr_arena, input_schema))
                .is_ok_and(|dtype| supports_unique_reduction(&dtype))
    };

    let input_dtype = |x: Node| {
        expr_arena
            .get(x)
            .to_dtype(&ToFieldContext::new(expr_arena, input_schema))
            .ok()
    };

    match expr_arena.get(expr) {
        // Should be handled separately in `Eval`.
        AExpr::Element | AExpr::EvalColumn(_) => unreachable!(),
        #[cfg(feature = "dtype-union")]
        AExpr::UnionMatchInput(_) => unreachable!(),

        AExpr::StructField(_) => {
            // Reflecting StructEval expr state is not yet supported.
            None
        },

        AExpr::Column(_) => {
            match gbl_kind {
                GroupByLowerKind::Over => {
                    let id = canonical_exprs.resolve(expr, expr_arena);
                    let name = uniq_input_names
                        .entry(id)
                        .or_insert_with(unique_column_name)
                        .clone();
                    let node = uniq_elementwise_exprs
                        .entry(id)
                        .or_insert_with(|| ExprIR::from_column_name(name, expr_arena))
                        .node();
                    Some(node)
                },
                GroupByLowerKind::Groups => None, // Implicit implode not yet supported.
            }
        },

        AExpr::Literal(lit) => {
            if lit.is_scalar() {
                Some(expr)
            } else {
                None
            }
        },

        #[cfg(feature = "dynamic_group_by")]
        AExpr::Rolling { .. } => None,

        AExpr::Slice { .. }
        | AExpr::Over { .. }
        | AExpr::Sort { .. }
        | AExpr::SortBy { .. }
        | AExpr::Gather { .. } => None,

        // Explode and filter are row-separable and should thus in theory work
        // in a streaming fashion but they change the length of the input which
        // means the same filter/explode should also be applied to the key
        // column, which is not (yet) supported.
        AExpr::Explode { .. } | AExpr::Filter { .. } => None,

        AExpr::BinaryExpr { left, op, right } => {
            let (left, op, right) = (*left, *op, *right);
            let left = lower_rec!(left)?;
            let right = lower_rec!(right)?;
            Some(expr_arena.add(AExpr::BinaryExpr { left, op, right }))
        },

        // The columns that the evaluation reads are not aggregated.
        AExpr::Eval { columns, .. } if !columns.is_empty() => None,
        // Evaluates over the values of all rows, which are the groups after the group-by.
        AExpr::Eval {
            variant: EvalVariant::Cumulative { .. },
            ..
        } => None,
        AExpr::Eval {
            expr,
            evaluation,
            variant,
            columns: _,
        } => {
            let (expr, evaluation, variant) = (*expr, *evaluation, *variant);
            let expr = lower_rec!(expr)?;
            Some(expr_arena.add(AExpr::Eval {
                expr,
                evaluation,
                variant,
                columns: Vec::new(),
            }))
        },

        // The values that the arms read are not aggregated.
        #[cfg(feature = "dtype-union")]
        AExpr::UnionMatch { inputs, .. } if !inputs.is_empty() => None,
        #[cfg(feature = "dtype-union")]
        AExpr::UnionMatch {
            expr,
            names,
            arms,
            default,
            inputs: _,
        } => {
            let (expr, names, arms, default) = (*expr, names.clone(), arms.clone(), *default);
            let expr = lower_rec!(expr)?;
            Some(expr_arena.add(AExpr::UnionMatch {
                expr,
                names,
                arms,
                default,
                inputs: Vec::new(),
            }))
        },

        AExpr::StructEval {
            expr,
            evaluation,
            variant,
        } => {
            // @TODO: Reflect the lowering result of `expr` into the respective
            // StructField lowering calls.
            let (expr, evaluation, variant) = (*expr, evaluation.clone(), *variant);
            let expr = lower_rec!(expr)?;

            let new_evaluation = evaluation
                .into_iter()
                .map(|i| {
                    let new_node = lower_rec!(i.node())?;
                    Some(ExprIR::new(
                        new_node,
                        OutputName::Alias(i.output_name().clone()),
                    ))
                })
                .collect::<Option<Vec<_>>>()?;

            Some(expr_arena.add(AExpr::StructEval {
                expr,
                evaluation: new_evaluation,
                variant,
            }))
        },

        AExpr::Ternary {
            predicate,
            truthy,
            falsy,
        } => {
            let (predicate, truthy, falsy) = (*predicate, *truthy, *falsy);
            let predicate = lower_rec!(predicate)?;
            let truthy = lower_rec!(truthy)?;
            let falsy = lower_rec!(falsy)?;
            Some(expr_arena.add(AExpr::Ternary {
                predicate,
                truthy,
                falsy,
            }))
        },

        #[cfg(feature = "bitwise")]
        AExpr::Function {
            function:
                IRFunctionExpr::Bitwise(
                    IRBitwiseFunction::And | IRBitwiseFunction::Or | IRBitwiseFunction::Xor,
                ),
            ..
        } => Some(replace_agg_uniq!(expr)),

        #[cfg(feature = "approx_unique")]
        AExpr::Function {
            function: IRFunctionExpr::ApproxNUnique,
            ..
        } => Some(replace_agg_uniq!(expr)),

        #[cfg(feature = "approx_quantile")]
        AExpr::Function {
            function: IRFunctionExpr::ApproxQuantileSketch { .. },
            ..
        } => Some(replace_agg_uniq!(expr)),

        AExpr::Function {
            function:
                IRFunctionExpr::Boolean(
                    IRBooleanFunction::Any { .. }
                    | IRBooleanFunction::All { .. }
                    | IRBooleanFunction::IsEmpty { .. }
                    | IRBooleanFunction::HasNulls,
                )
                | IRFunctionExpr::NullCount,
            ..
        } => Some(replace_agg_uniq!(expr)),

        AExpr::Function {
            input,
            function: function @ (IRFunctionExpr::MinBy { .. } | IRFunctionExpr::MaxBy { .. }),
            options,
        } => {
            let (input, function, options) = (input.clone(), function.clone(), *options);
            let by_dtype = input[1].dtype(input_schema, expr_arena).ok()?.clone();
            if !by_dtype.is_nested() {
                return Some(replace_agg_uniq!(expr));
            }

            let by = AExprBuilder::row_encode(
                vec![input[1].clone()],
                vec![by_dtype],
                RowEncodingVariant::Ordered {
                    descending: None,
                    nulls_last: None,
                },
                true,
                expr_arena,
            )
            .expr_ir_unnamed();
            let encoded = expr_arena.add(AExpr::Function {
                input: vec![input[0].clone(), by],
                function,
                options,
            });
            Some(replace_agg_uniq!(encoded))
        },

        #[cfg(feature = "cov")]
        AExpr::Function {
            function:
                IRFunctionExpr::Correlation {
                    method:
                        polars_plan::plans::IRCorrelationMethod::Pearson
                        | polars_plan::plans::IRCorrelationMethod::Covariance(_),
                },
            ..
        } => Some(replace_agg_uniq!(expr)),

        #[cfg(feature = "moment")]
        AExpr::Function {
            function: IRFunctionExpr::Skew(_) | IRFunctionExpr::Kurtosis(_, _),
            ..
        } => Some(replace_agg_uniq!(expr)),

        AExpr::AnonymousAgg { .. } => Some(replace_agg_uniq!(expr)),

        node @ AExpr::Function { input, options, .. }
        | node @ AExpr::AnonymousFunction { input, options, .. }
            if options.is_elementwise() =>
        {
            let node = node.clone();
            let input = input.clone();
            let new_input = input
                .into_iter()
                .map(|i| {
                    // The function may be sensitive to names (e.g. pl.struct), so we restore them.
                    let new_node = lower_rec!(i.node())?;
                    Some(ExprIR::new(
                        new_node,
                        OutputName::Alias(i.output_name().clone()),
                    ))
                })
                .collect::<Option<Vec<_>>>()?;

            let mut new_node = node;
            match &mut new_node {
                AExpr::Function { input, .. } | AExpr::AnonymousFunction { input, .. } => {
                    *input = new_input;
                },
                _ => unreachable!(),
            }
            Some(expr_arena.add(new_node))
        },

        #[cfg(feature = "log")]
        AExpr::Function {
            input: inner_exprs,
            function: IRFunctionExpr::Entropy { base, normalize },
            ..
        } => {
            // See the `Entropy` arm in `lower_exprs_with_ctx`.
            let (base, normalize) = (*base, *normalize);
            let to_field_ctx = ToFieldContext::new(expr_arena, input_schema);
            let dtype = expr_arena.get(expr).to_dtype(&to_field_ctx).ok()?;
            let x_dtype = inner_exprs[0].dtype(input_schema, expr_arena).ok()?.clone();
            let mut x = AExprBuilder::new_from_node(inner_exprs[0].node());
            if x_dtype != dtype {
                x = x.cast(dtype, expr_arena);
            }
            let sum_x_log_x = AExprBuilder::function(
                vec![x.expr_ir_unnamed(), x.expr_ir_unnamed()],
                IRFunctionExpr::XLogY { base },
                expr_arena,
            )
            .sum(expr_arena);
            let mut entropy = sum_x_log_x.negate(expr_arena);
            if normalize {
                // sum(x) is deduplicated by CSE.
                let sum_x = x.sum(expr_arena);
                let base = AExprBuilder::lit_scalar(Scalar::from(base), expr_arena);
                let log_sum_x = AExprBuilder::function(
                    vec![sum_x.expr_ir_unnamed(), base.expr_ir_unnamed()],
                    IRFunctionExpr::Log,
                    expr_arena,
                );
                entropy = log_sum_x.minus(sum_x_log_x.true_divide(sum_x, expr_arena), expr_arena);
            }
            lower_rec!(entropy.node())
        },

        AExpr::Function {
            input,
            function: IRFunctionExpr::Quantile { method },
            ..
        } if matches!(gbl_kind, GroupByLowerKind::Groups)
            && input_dtype(input[0].node()).is_some_and(|dtype| !dtype.is_bool())
            && matches!(expr_arena.get(input[1].node()), AExpr::Literal(lv) if lv.is_scalar()) =>
        {
            let (x, quantile, method) = (input[0].node(), input[1].clone(), *method);
            let element = expr_arena.add(AExpr::Element);
            let evaluation = AExprBuilder::function(
                vec![ExprIR::from_node(element, expr_arena), quantile],
                IRFunctionExpr::Quantile { method },
                expr_arena,
            );
            let values = replace_agg_uniq!(unordered_implode(x, expr_arena));
            Some(list_agg(values, evaluation.node(), expr_arena))
        },

        AExpr::Function { .. } | AExpr::AnonymousFunction { .. } => None,

        AExpr::Cast {
            expr,
            dtype,
            options,
        } => {
            let (expr, dtype, options) = (*expr, dtype.clone(), *options);
            let expr = lower_rec!(expr)?;
            Some(expr_arena.add(AExpr::Cast {
                expr,
                dtype,
                options,
            }))
        },

        AExpr::Agg(agg) => {
            match agg {
                IRAggExpr::Implode {
                    input,
                    maintain_order: false,
                } if let Some(x) = unordered_unique_input(*input, expr_arena)
                    && unique_reducible(x, expr_arena) =>
                {
                    Some(replace_agg_uniq!(expr, unique_of = Some(x)))
                },
                IRAggExpr::Min {
                    input,
                    propagate_nulls,
                    ..
                }
                | IRAggExpr::Max {
                    input,
                    propagate_nulls,
                    ..
                } if input_dtype(*input)?.is_nested() => {
                    if *propagate_nulls {
                        return None;
                    }
                    // Grouped reductions only take columns, so this goes through `min_by`, whose
                    // lowering row-encodes the key.
                    let x = AExprBuilder::new_from_node(*input);
                    let by = if matches!(agg, IRAggExpr::Max { .. }) {
                        x.max_by(x, MinMaxByOrder::SkipNulls, expr_arena)
                    } else {
                        x.min_by(x, MinMaxByOrder::SkipNulls, expr_arena)
                    };
                    lower_rec!(by.node())
                },
                IRAggExpr::Min { .. }
                | IRAggExpr::Max { .. }
                | IRAggExpr::First(_)
                | IRAggExpr::FirstNonNull(_)
                | IRAggExpr::Last(_)
                | IRAggExpr::LastNonNull(_)
                | IRAggExpr::Item { .. }
                | IRAggExpr::Mean(_)
                | IRAggExpr::Sum { .. }
                | IRAggExpr::Var(..)
                | IRAggExpr::Std(..)
                | IRAggExpr::Count { .. }
                | IRAggExpr::Implode {
                    maintain_order: false,
                    ..
                } => Some(replace_agg_uniq!(expr)),
                IRAggExpr::NUnique(uniq_input) => {
                    // `drop_nulls().n_unique()` is the count of the non-null unique values.
                    let (uniq_input, include_nulls) = match expr_arena.get(*uniq_input) {
                        AExpr::Function {
                            input,
                            function: IRFunctionExpr::DropNulls,
                            ..
                        } => (input[0].node(), false),
                        _ => (*uniq_input, true),
                    };
                    if input_dtype(uniq_input).is_some_and(|dt| supports_unique_reduction(&dt)) {
                        let uniq_input_id = canonical_exprs.resolve(uniq_input, expr_arena);
                        let n_unique = if unique_reducible(uniq_input, expr_arena)
                            && unique_input_ids.contains(&uniq_input_id)
                        {
                            // Count the unique list that is already computed.
                            let unique = AExprBuilder::function(
                                vec![ExprIR::from_node(uniq_input, expr_arena)],
                                IRFunctionExpr::Unique(false),
                                expr_arena,
                            );
                            let implode = AExprBuilder::agg(
                                IRAggExpr::Implode {
                                    input: unique.node(),
                                    maintain_order: false,
                                },
                                expr_arena,
                            );
                            let list =
                                replace_agg_uniq!(implode.node(), unique_of = Some(uniq_input));
                            AExprBuilder::function(
                                vec![ExprIR::from_node(list, expr_arena)],
                                IRFunctionExpr::ListExpr(IRListFunction::Length),
                                expr_arena,
                            )
                            .node()
                        } else {
                            let n_unique =
                                AExprBuilder::agg(IRAggExpr::NUnique(uniq_input), expr_arena);
                            replace_agg_uniq!(n_unique.node())
                        };
                        if include_nulls {
                            return Some(n_unique);
                        }
                        let has_nulls = AExprBuilder::function(
                            vec![ExprIR::from_node(uniq_input, expr_arena)],
                            IRFunctionExpr::Boolean(IRBooleanFunction::HasNulls),
                            expr_arena,
                        );
                        let has_nulls = replace_agg_uniq!(has_nulls.node());
                        let has_nulls =
                            AExprBuilder::new_from_node(has_nulls).cast(IDX_DTYPE, expr_arena);
                        return Some(
                            AExprBuilder::new_from_node(n_unique)
                                .minus(has_nulls, expr_arena)
                                .node(),
                        );
                    }
                    let function = IRFunctionExpr::Unique(false);
                    let uniq_input_expr = ExprIR::from_node(uniq_input, expr_arena);
                    let uniq_node = expr_arena.add(AExpr::Function {
                        input: vec![uniq_input_expr],
                        options: function.function_options(),
                        function,
                    });

                    let count = IRAggExpr::Count {
                        input: uniq_node,
                        include_nulls,
                    };
                    let count_node = expr_arena.add(AExpr::Agg(count));
                    Some(replace_agg_uniq!(count_node))
                },
                IRAggExpr::Median(x)
                    if matches!(gbl_kind, GroupByLowerKind::Groups)
                        && input_dtype(*x).is_some_and(|dtype| !dtype.is_bool()) =>
                {
                    let x = *x;
                    let element = expr_arena.add(AExpr::Element);
                    let evaluation = AExprBuilder::agg(IRAggExpr::Median(element), expr_arena);
                    let values = replace_agg_uniq!(unordered_implode(x, expr_arena));
                    Some(list_agg(values, evaluation.node(), expr_arena))
                },
                IRAggExpr::Median(..)
                | IRAggExpr::Implode {
                    maintain_order: true,
                    ..
                } => None, // TODO: allow all aggregates,
            }
        },
        AExpr::Len => {
            let agg_id = canonical_exprs.resolve(expr, expr_arena);
            let name = uniq_agg_exprs
                .entry(agg_id)
                .or_insert_with(|| {
                    let agg_expr = ExprIR::new(expr, OutputName::Alias(unique_column_name()));
                    agg_exprs.push(agg_expr.clone());
                    (agg_expr, Vec::new())
                })
                .0
                .output_name()
                .clone();
            Some(expr_arena.add(AExpr::Column(name)))
        },
    }
}

/// Whether `matches` holds for `node` or any of its inputs that depend on the input.
fn has_input_aexpr(
    node: Node,
    expr_props: &mut ExprProperties,
    expr_arena: &Arena<AExpr>,
    matches: impl Fn(&AExpr) -> bool,
) -> bool {
    let mut stack = vec![node];
    while let Some(node) = stack.pop() {
        if expr_props.is_input_independent(node, expr_arena) {
            continue;
        }
        let ae = expr_arena.get(node);
        if matches(ae) {
            return true;
        }
        ae.inputs_rev(&mut stack);
    }
    false
}

/// The values of `x` in a group as a list, in any order.
fn unordered_implode(x: Node, expr_arena: &mut Arena<AExpr>) -> Node {
    expr_arena.add(AExpr::Agg(IRAggExpr::Implode {
        input: x,
        maintain_order: false,
    }))
}

/// `evaluation`, an aggregation of `pl.element()`, over each list of `lists`.
fn list_agg(lists: Node, evaluation: Node, expr_arena: &mut Arena<AExpr>) -> Node {
    expr_arena.add(AExpr::Eval {
        expr: lists,
        evaluation,
        variant: EvalVariant::ListAgg,
        columns: Vec::new(),
    })
}

/// Moves the largest subexpressions of `expr` that compute a value from only aggregates to
/// `per_group_exprs`, and replaces them with column references. Columns that are not in
/// `row_schema` are aggregates. `expr` must be elementwise.
#[recursive]
fn split_per_group_exprs(
    expr: Node,
    row_schema: &Schema,
    canonical_exprs: &mut CanonicalExprMap,
    expr_arena: &mut Arena<AExpr>,
    per_group_exprs: &mut PlIndexMap<Node, ExprIR>,
) -> Node {
    let is_row_column = |name: &PlSmallStr| row_schema.contains(name);
    let ae = expr_arena.get(expr);
    if matches!(ae, AExpr::Column(_))
        || aexpr_to_leaf_names_iter(expr, expr_arena).all(is_row_column)
    {
        return expr;
    }

    if !aexpr_to_leaf_names_iter(expr, expr_arena).any(is_row_column) {
        let id = canonical_exprs.resolve(expr, expr_arena);
        let key = if canonical_exprs.is_nondeterministic(id) {
            expr
        } else {
            canonical_exprs.representative(id)
        };
        let name = per_group_exprs
            .entry(key)
            .or_insert_with(|| ExprIR::new(expr, OutputName::Alias(unique_column_name())))
            .output_name()
            .clone();
        return expr_arena.add(AExpr::Column(name));
    }

    if guards_fallible_arm(ae, expr_arena) {
        return expr;
    }

    let ae = ae.clone();
    let mut inputs = Vec::new();
    ae.inputs_rev_strict(&mut inputs);
    inputs.reverse();
    for input in &mut inputs {
        *input = split_per_group_exprs(
            *input,
            row_schema,
            canonical_exprs,
            expr_arena,
            per_group_exprs,
        );
    }
    expr_arena.add(ae.replace_inputs(&inputs))
}

#[allow(clippy::too_many_arguments)]
fn try_lower_agg_input_expr(
    input_stream: PhysStream,
    keys: &[ExprIR],
    expr: Node,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_props: &mut ExprProperties,
    ctx: StreamingLowerIRContext<'_>,
) -> PolarsResult<Option<(PhysStream, Node, /* all_keys_included */ bool)>> {
    if expr_props.is_elementwise(expr, expr_arena) {
        return Ok(Some((input_stream, expr, true)));
    }

    match expr_arena.get(expr) {
        AExpr::Function {
            input: uniq_input,
            function: IRFunctionExpr::Unique(stable),
            options: _,
        } => {
            assert!(uniq_input.len() == 1);
            let input_node = uniq_input[0].node();
            let maintain_order = *stable;

            let Some((stream, node, all_keys_included)) = try_lower_agg_input_expr(
                input_stream,
                keys,
                input_node,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )?
            else {
                return Ok(None);
            };

            let output_name = unique_column_name();
            let mut gb_keys = keys.to_vec();
            gb_keys.push(ExprIR::new(node, OutputName::Alias(output_name.clone())));

            let aggs = &[];
            let options = Arc::new(GroupbyOptionsIR::default());
            let Some(stream) = try_build_streaming_group_by(
                stream,
                &gb_keys,
                aggs,
                maintain_order,
                options,
                None,
                GroupByLowerKind::Groups,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )?
            else {
                return Ok(None);
            };

            let trans_output = expr_arena.add(AExpr::Column(output_name));
            Ok(Some((stream, trans_output, all_keys_included)))
        },

        AExpr::Filter {
            input: filter_input,
            by: predicate,
        } => {
            if !expr_props.is_elementwise(*filter_input, expr_arena)
                || !expr_props.is_elementwise(*predicate, expr_arena)
            {
                return Ok(None);
            }

            let output_name = unique_column_name();
            let predicate_name = unique_column_name();
            let mut select_exprs = keys.to_vec();
            select_exprs.push(ExprIR::new(
                *filter_input,
                OutputName::Alias(output_name.clone()),
            ));
            select_exprs.push(ExprIR::new(
                *predicate,
                OutputName::Alias(predicate_name.clone()),
            ));

            let mut stream = build_select_stream(
                input_stream,
                &select_exprs,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )?;
            stream = build_filter_stream(
                stream,
                ExprIR::from_column_name(predicate_name, expr_arena),
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )?;

            let trans_output = expr_arena.add(AExpr::Column(output_name));
            Ok(Some((stream, trans_output, false)))
        },
        AExpr::Explode {
            expr: list,
            options,
        } => {
            let options = *options;
            let Some((stream, list, _)) = try_lower_agg_input_expr(
                input_stream,
                keys,
                *list,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )?
            else {
                return Ok(None);
            };

            let output_name = unique_column_name();
            let mut select_exprs = keys.to_vec();
            select_exprs.push(ExprIR::new(list, OutputName::Alias(output_name.clone())));
            let stream =
                build_select_stream(stream, &select_exprs, expr_arena, phys_sm, expr_props, ctx)?;
            let stream =
                build_explode_stream(stream, Arc::new([output_name.clone()]), options, phys_sm)?;

            let trans_output = expr_arena.add(AExpr::Column(output_name));
            Ok(Some((stream, trans_output, false)))
        },
        AExpr::Function {
            input: inputs_ref,
            function: function @ (IRFunctionExpr::DropNulls | IRFunctionExpr::DropNans),
            options: _,
        } => {
            let input = inputs_ref[0].node();
            let is_drop_nulls = matches!(function, IRFunctionExpr::DropNulls);
            let Some((input_stream, input, all_keys_included)) = try_lower_agg_input_expr(
                input_stream,
                keys,
                input,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )?
            else {
                return Ok(None);
            };

            let predicate = if is_drop_nulls {
                AExprBuilder::new_from_node(input).is_not_null(expr_arena)
            } else {
                let input_schema = input_stream.output_schema(phys_sm);
                let dtype = expr_arena
                    .get(input)
                    .to_dtype(&ToFieldContext::new(expr_arena, input_schema))?;
                // `drop_nans` only drops values of float columns.
                if !dtype.is_float() {
                    return Ok(Some((input_stream, input, all_keys_included)));
                }
                // Keep nulls, for which `is_not_nan` is null.
                let x = AExprBuilder::new_from_node(input);
                let is_null = x.is_null(expr_arena);
                x.is_not_nan(expr_arena).or(is_null, expr_arena)
            };

            let filter = expr_arena.add(AExpr::Filter {
                input,
                by: predicate.node(),
            });
            try_lower_agg_input_expr(
                input_stream,
                keys,
                filter,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )
        },
        _ => Ok(None),
    }
}

/// Merges the `min_by`/`max_by` aggregations that share the function and the `by` input into one
/// over a struct of their inputs, so that the group-by keeps one `by` value per group for all of
/// them. Returns `None` if nothing is merged.
fn merge_min_max_by(
    aggs: &[ExprIR],
    input_schema: &Schema,
    canonical_exprs: &mut CanonicalExprMap,
    expr_props: &mut ExprProperties,
    expr_arena: &mut Arena<AExpr>,
) -> Option<Vec<ExprIR>> {
    let mut merged: PlIndexMap<_, Vec<usize>> = PlIndexMap::new();
    for (i, agg) in aggs.iter().enumerate() {
        let AExpr::Function {
            input, function, ..
        } = expr_arena.get(agg.node())
        else {
            continue;
        };
        let (is_max, order) = match function {
            IRFunctionExpr::MinBy { order } => (false, *order),
            IRFunctionExpr::MaxBy { order } => (true, *order),
            _ => continue,
        };
        let [x, by] = input.as_slice() else {
            continue;
        };
        let (x, by) = (x.node(), by.node());
        if !expr_props.is_elementwise(x, expr_arena) || !expr_props.is_elementwise(by, expr_arena) {
            continue;
        }
        let Ok(dtype) = expr_arena
            .get(x)
            .to_dtype(&ToFieldContext::new(expr_arena, input_schema))
        else {
            continue;
        };
        if dtype.contains_objects() {
            continue;
        }
        let by_id = canonical_exprs.resolve(by, expr_arena);
        merged.entry((is_max, order, by_id)).or_default().push(i);
    }
    merged.retain(|_, idxs| idxs.len() > 1);
    if merged.is_empty() {
        return None;
    }

    let mut out = aggs.to_vec();
    for idxs in merged.values() {
        let AExpr::Function {
            input,
            function,
            options,
        } = expr_arena.get(aggs[idxs[0]].node()).clone()
        else {
            unreachable!()
        };
        let fields = idxs
            .iter()
            .enumerate()
            .map(|(j, i)| {
                let AExpr::Function { input, .. } = expr_arena.get(aggs[*i].node()) else {
                    unreachable!()
                };
                ExprIR::new(
                    input[0].node(),
                    OutputName::Alias(format_pl_smallstr!("{j}")),
                )
            })
            .collect();
        let payload =
            AExprBuilder::function(fields, IRFunctionExpr::AsStruct, expr_arena).expr_ir_unnamed();
        let merged_node = expr_arena.add(AExpr::Function {
            input: vec![payload, input[1].clone()],
            function,
            options,
        });
        for (j, i) in idxs.iter().enumerate() {
            let field = AExprBuilder::function(
                vec![ExprIR::from_node(merged_node, expr_arena)],
                IRFunctionExpr::StructExpr(IRStructFunction::FieldByName(format_pl_smallstr!(
                    "{j}"
                ))),
                expr_arena,
            )
            .node();
            out[*i] = ExprIR::new(field, OutputName::Alias(aggs[*i].output_name().clone()));
        }
    }
    Some(out)
}

#[allow(clippy::too_many_arguments)]
pub fn try_build_streaming_group_by(
    input: PhysStream,
    keys: &[ExprIR],
    aggs: &[ExprIR],
    maintain_order: bool,
    options: Arc<GroupbyOptionsIR>,
    apply: Option<PlanCallback<DataFrame, DataFrame>>,
    gbl_kind: GroupByLowerKind,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_props: &mut ExprProperties,
    ctx: StreamingLowerIRContext<'_>,
) -> PolarsResult<Option<PhysStream>> {
    try_build_streaming_group_by_with_key_ranges(
        input,
        keys,
        aggs,
        maintain_order,
        options,
        apply,
        gbl_kind,
        expr_arena,
        phys_sm,
        expr_props,
        ctx,
        &[],
    )
}

/// `key_ranges` holds an inclusive value range per key, or is empty.
#[allow(clippy::too_many_arguments)]
fn try_build_streaming_group_by_with_key_ranges(
    mut input: PhysStream,
    keys: &[ExprIR],
    aggs: &[ExprIR],
    maintain_order: bool,
    options: Arc<GroupbyOptionsIR>,
    apply: Option<PlanCallback<DataFrame, DataFrame>>,
    gbl_kind: GroupByLowerKind,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_props: &mut ExprProperties,
    ctx: StreamingLowerIRContext<'_>,
    key_ranges: &[KeyRange],
) -> PolarsResult<Option<PhysStream>> {
    if apply.is_some() {
        return Ok(None); // TODO
    }

    #[cfg(feature = "dynamic_group_by")]
    if options.dynamic.is_some() || options.rolling.is_some() {
        return Ok(None); // TODO
    }

    if keys.is_empty() {
        return Err(
            polars_err!(ComputeError: "at least one key is required in a group_by operation"),
        );
    }

    // Not supported yet.
    let all_independent = keys
        .iter()
        .chain(aggs.iter())
        .all(|expr| expr_props.is_input_independent(expr.node(), expr_arena));
    if all_independent {
        return Ok(None);
    }

    if aggs
        .iter()
        .any(|agg| has_grouped_struct_eval(agg.node(), expr_props, expr_arena))
    {
        return Ok(None);
    }

    // Order-sensitive aggregations keep the group-by from spilling the values of a quantile.
    let has_quantile = matches!(gbl_kind, GroupByLowerKind::Groups)
        && aggs.iter().any(|agg| {
            has_input_aexpr(agg.node(), expr_props, expr_arena, |ae| {
                matches!(
                    ae,
                    AExpr::Agg(IRAggExpr::Median(_))
                        | AExpr::Function {
                            function: IRFunctionExpr::Quantile { .. },
                            ..
                        }
                )
            })
        });
    let is_order_sensitive = |ae: &AExpr| {
        matches!(
            ae,
            AExpr::Agg(
                IRAggExpr::First(_)
                    | IRAggExpr::FirstNonNull(_)
                    | IRAggExpr::Last(_)
                    | IRAggExpr::LastNonNull(_)
            )
        )
    };
    // The evaluation of a list reads the fields of a struct only if both run in the same select.
    let is_field_eval = |ae: &AExpr| {
        matches!(ae, AExpr::Eval { evaluation, .. }
            if has_aexpr(*evaluation, expr_arena, |ae| matches!(ae, AExpr::StructField(_))))
    };
    if has_quantile
        && aggs.iter().any(|agg| {
            has_input_aexpr(agg.node(), expr_props, expr_arena, is_order_sensitive)
                || has_aexpr(agg.node(), expr_arena, is_field_eval)
        })
    {
        return Ok(None);
    }

    // Augment with row index if maintaining order.
    let row_idx_name = unique_column_name();
    let row_idx_node = expr_arena.add(AExpr::Column(row_idx_name.clone()));
    let mut agg_storage;
    let aggs = if maintain_order {
        input = build_row_idx_stream(input, row_idx_name.clone(), None, phys_sm);
        let first_agg = if has_quantile {
            IRAggExpr::Min {
                input: row_idx_node,
                propagate_nans: false,
                propagate_nulls: false,
            }
        } else {
            IRAggExpr::First(row_idx_node)
        };
        let first_agg_node = expr_arena.add(AExpr::Agg(first_agg));
        agg_storage = aggs.to_vec();
        agg_storage.push(ExprIR::from_node(first_agg_node, expr_arena));
        &agg_storage
    } else {
        aggs
    };

    let mut canonical_exprs = CanonicalExprMap::new();
    let input_schema = input.output_schema(phys_sm).clone();
    let merged_aggs = merge_min_max_by(
        aggs,
        &input_schema,
        &mut canonical_exprs,
        expr_props,
        expr_arena,
    );
    let aggs = merged_aggs.as_deref().unwrap_or(aggs);

    // Extract aggregates, input expressions for those aggregates and replace
    // with agg node output columns.
    let mut uniq_input_names = PlIndexMap::new();
    let mut key_ids = PlIndexSet::new();
    let mut trans_agg_exprs = Vec::new();
    let mut trans_keys = Vec::new();
    let mut trans_key_ranges = Vec::new();
    let mut trans_output_exprs = Vec::new();
    for (i, key) in keys.iter().enumerate() {
        let key_id = canonical_exprs.resolve(key.node(), expr_arena);
        key_ids.insert(key_id);
        let key_name = uniq_input_names
            .entry(key_id)
            .or_insert_with(|| {
                let key_name = unique_column_name();
                trans_keys.push(ExprIR::from_column_name(key_name.clone(), expr_arena));
                trans_key_ranges.push(key_ranges.get(i).copied().flatten());
                key_name
            })
            .clone();

        let output_name = OutputName::Alias(key.output_name().clone());
        let trans_output_node = expr_arena.add(AExpr::Column(key_name));
        trans_output_exprs.push(ExprIR::new(trans_output_node, output_name));
    }

    // Maps aggregation expression ids to output column expression and a vec
    // of input expression ids.
    let mut uniq_agg_exprs = PlIndexMap::new();

    // Maps elementwise input expression ids to column expression.
    let mut uniq_elementwise_exprs = PlIndexMap::new();

    // Elementwise inputs hoisted out of an aggregation input that is resolved by its own
    // sub-stream derived from the pre-select, which reads them from there as columns.
    let mut substream_input_ids = PlIndexSet::new();

    // Inputs of unordered unique lists, whose length also gives their n_unique.
    let mut unique_input_ids = PlIndexSet::new();
    for agg in aggs {
        for (_, ae) in expr_arena.iter(agg.node()) {
            if let AExpr::Agg(IRAggExpr::Implode {
                input,
                maintain_order: false,
            }) = ae
                && let Some(x) = unordered_unique_input(*input, expr_arena)
            {
                unique_input_ids.insert(canonical_exprs.resolve(x, expr_arena));
            }
        }
    }

    for agg in aggs {
        let Some(trans_node) = try_lower_elementwise_scalar_agg_expr(
            agg.node(),
            gbl_kind,
            &input_schema,
            &mut canonical_exprs,
            expr_props,
            expr_arena,
            &mut trans_agg_exprs,
            &mut uniq_input_names,
            &mut uniq_agg_exprs,
            &mut uniq_elementwise_exprs,
            &mut substream_input_ids,
            &unique_input_ids,
        ) else {
            return Ok(None);
        };
        let output_name = OutputName::Alias(agg.output_name().clone());
        trans_output_exprs.push(ExprIR::new(trans_node, output_name));
    }

    // Agg inputs the pre-select has to materialize, on top of the keys.
    let mut must_preselect_ids = key_ids.clone();
    match gbl_kind {
        // Over can't fuse agg inputs.
        GroupByLowerKind::Over => must_preselect_ids.extend(uniq_elementwise_exprs.keys()),
        GroupByLowerKind::Groups => must_preselect_ids.extend(&substream_input_ids),
    }

    let expr_ir = |id: &CanonicalExprId| {
        let node = canonical_exprs.representative(*id);
        ExprIR::new(node, OutputName::Alias(uniq_input_names[id].clone()))
    };
    let must_preselect = must_preselect_ids.iter().map(expr_ir).collect::<Vec<_>>();
    let splittable_agg_inputs = uniq_elementwise_exprs
        .keys()
        .filter(|id| !must_preselect_ids.contains(*id))
        .map(expr_ir)
        .collect::<Vec<_>>();

    // Keep the pre-select narrow: whatever is cheaper to recompute inside the group-by
    // node than to store in its (spilled) payload comes back as a post-select expression,
    // which the node evaluates over the rows that need it.
    let (mut pre_select_exprs, post_select_agg_inputs) = split_pre_post_select_minsize_elementwise(
        &splittable_agg_inputs,
        &must_preselect,
        &input_schema,
        expr_arena,
    )?;

    // A post-select expression that is a bare column reference means the split chose to
    // materialize this input in the pre-select, under either the source column's own name
    // or a generated one. Point the aggregation at that column instead of fusing a rename.
    let mut fused_agg_inputs = Vec::new();
    let mut agg_input_renames = PlIndexMap::new();
    for expr in post_select_agg_inputs {
        if let AExpr::Column(stored) = expr_arena.get(expr.node()) {
            agg_input_renames.insert(expr.output_name().clone(), stored.clone());
        } else {
            fused_agg_inputs.push(expr);
        }
    }

    // If all inputs are input independent add a dummy column so the group sizes are correct. See #23868.
    let mut direct_input_needed = false;
    if pre_select_exprs
        .iter()
        .all(|e| expr_props.is_input_independent(e.node(), expr_arena))
    {
        direct_input_needed = true;
        let dummy_col = input_height_expr(&input_schema, expr_arena);
        pre_select_exprs.push(ExprIR::new(
            dummy_col,
            OutputName::Alias(unique_column_name()),
        ));
    }

    // Create pre-select.
    let pre_select = build_select_stream(
        input,
        &pre_select_exprs,
        expr_arena,
        phys_sm,
        expr_props,
        ctx,
    )?;

    // Create input streams.
    let mut all_keys_included_in_other_inputs = false;
    let mut aggs_with_elementwise_inputs = Vec::new();
    let mut other_agg_input_streams = PlIndexMap::new();
    for (_uniq_agg_id, (agg_expr, input_ids)) in uniq_agg_exprs.iter() {
        if input_ids
            .iter()
            .all(|i| uniq_elementwise_exprs.contains_key(i))
        {
            let agg_expr = if agg_input_renames.is_empty() {
                agg_expr.clone()
            } else {
                let node = rename_columns(agg_expr.node(), expr_arena, &agg_input_renames);
                ExprIR::new(node, agg_expr.output_name_inner().clone())
            };
            aggs_with_elementwise_inputs.push(agg_expr);
            direct_input_needed = true;
            continue;
        }

        // More than one non-elementwise input to this agg, unsure how to handle this.
        if input_ids.len() != 1 {
            return Ok(None);
        }

        let input_id = input_ids[0];
        let input_node = canonical_exprs.representative(input_id);
        let input_name = uniq_input_names[&input_id].clone();
        if !other_agg_input_streams.contains_key(&input_id) {
            let Some((stream, trans_node, keys_included)) = try_lower_agg_input_expr(
                pre_select,
                &trans_keys,
                input_node,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )?
            else {
                return Ok(None);
            };
            all_keys_included_in_other_inputs |= keys_included;
            let mut trans_stream_outputs = trans_keys.clone();
            trans_stream_outputs.push(ExprIR::new(trans_node, OutputName::Alias(input_name)));
            let stream = build_select_stream(
                stream,
                &trans_stream_outputs,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )?;
            other_agg_input_streams.insert(input_id, (stream, Vec::new()));
        }

        other_agg_input_streams[&input_id].1.push(agg_expr.clone());
    }

    // Reconstruct the output schema of this node.
    let mut group_by_output_schema = Schema::default();
    let mut inputs = Vec::new();
    let mut key_per_input = Vec::new();
    let mut fused_agg_inputs_per_input = Vec::new();
    let mut aggs_per_input = Vec::new();
    if direct_input_needed || !all_keys_included_in_other_inputs {
        let this_input_schema = augmented_group_by_input_schema(
            pre_select.output_schema(phys_sm),
            &fused_agg_inputs,
            expr_arena,
        )?;
        let exprs = [
            trans_keys.as_slice(),
            aggs_with_elementwise_inputs.as_slice(),
        ]
        .concat();
        let elementwise_out_schema =
            compute_output_schema(&this_input_schema, &exprs, expr_arena).unwrap();
        group_by_output_schema.merge((*elementwise_out_schema).clone());
        inputs.push(pre_select);
        key_per_input.push(trans_keys.clone());
        fused_agg_inputs_per_input.push(fused_agg_inputs);
        aggs_per_input.push(aggs_with_elementwise_inputs);
    }
    for (_input_id, (stream, aggs)) in other_agg_input_streams {
        let this_input_schema = stream.output_schema(phys_sm);
        let exprs = [trans_keys.as_slice(), aggs.as_slice()].concat();
        let this_out_schema = compute_output_schema(this_input_schema, &exprs, expr_arena).unwrap();
        group_by_output_schema.merge((*this_out_schema).clone());
        inputs.push(stream);
        key_per_input.push(trans_keys.clone());
        fused_agg_inputs_per_input.push(Vec::new());
        aggs_per_input.push(aggs);
    }
    let group_by_output_schema = Arc::new(group_by_output_schema);

    let agg_node = phys_sm.insert(PhysNode::new(
        group_by_output_schema,
        PhysNodeKind::GroupBy {
            inputs,
            key_per_input,
            fused_agg_inputs_per_input,
            aggs_per_input,
            key_ranges: trans_key_ranges,
        },
    ));

    // Sort the input based on the first row index if maintaining order.
    let mut post_select_input = PhysStream::first(agg_node);
    if maintain_order && has_quantile {
        // Sort the quantiles, not the values they are computed from.
        post_select_input = build_select_stream(
            post_select_input,
            &trans_output_exprs,
            expr_arena,
            phys_sm,
            expr_props,
            ctx,
        )?;
        for e in &mut trans_output_exprs {
            *e = ExprIR::from_column_name(e.output_name().clone(), expr_arena);
        }
    }
    if maintain_order {
        post_select_input = build_sort_stream(
            post_select_input,
            vec![trans_output_exprs.last().unwrap().clone()],
            None,
            SortMultipleOptions::new(),
            expr_arena,
            phys_sm,
            expr_props,
            ctx,
        )?;
        trans_output_exprs.pop(); // Remove row idx from post-select.
    }

    if let GroupByLowerKind::Over = gbl_kind {
        // If there were any non-elementwise functions left over we can't simply
        // apply them in the post-select while ignoring groups, so we have to abort.
        if trans_output_exprs
            .iter()
            .any(|e| !expr_props.is_elementwise(e.node(), expr_arena))
        {
            return Ok(None);
        }

        // Evaluate what reads only aggregates before the join, which repeats its result for every
        // row of the group.
        let row_schema = pre_select.output_schema(phys_sm);
        let mut per_group_exprs = PlIndexMap::new();
        for e in &mut trans_output_exprs {
            e.set_node(split_per_group_exprs(
                e.node(),
                row_schema,
                &mut canonical_exprs,
                expr_arena,
                &mut per_group_exprs,
            ));
        }
        if !per_group_exprs.is_empty() {
            let agg_schema = post_select_input.output_schema(phys_sm);
            let agg_names: PlIndexSet<PlSmallStr> = trans_output_exprs
                .iter()
                .flat_map(|e| aexpr_to_leaf_names_iter(e.node(), expr_arena))
                .filter(|name| agg_schema.contains(name) && !row_schema.contains(name))
                .cloned()
                .collect();
            let mut group_select_exprs = trans_keys.clone();
            group_select_exprs.extend(per_group_exprs.into_values());
            group_select_exprs.extend(
                agg_names
                    .into_iter()
                    .map(|name| ExprIR::from_column_name(name, expr_arena)),
            );
            post_select_input = build_select_stream(
                post_select_input,
                &group_select_exprs,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )?;
        }

        // TODO: projection pushdown on left side (original input).
        // All the aggregates should have unique names so, schema should be simple.
        let preselect_schema = pre_select.output_schema(phys_sm);
        let agg_schema = post_select_input.output_schema(phys_sm);
        let mut join_schema = (**preselect_schema).clone();
        join_schema.merge((**agg_schema).clone());
        let args = JoinArgs {
            how: JoinType::Left,
            maintain_order: MaintainOrderJoin::Left,
            nulls_equal: true,
            ..JoinArgs::default()
        };
        let join_key = phys_sm.insert(PhysNode::new(
            Arc::new(join_schema),
            PhysNodeKind::EquiJoin {
                input_left: pre_select,
                input_right: post_select_input,
                left_on: trans_keys.clone(),
                right_on: trans_keys,
                args,
                fused_predicate: None,
                runtime_filters: Vec::new(),
                estimated_rows: None,
                key_ranges: Vec::new(),
                pre_drop_schema: None,
            },
        ));
        post_select_input = PhysStream::first(join_key);
    }

    let post_select = build_select_stream(
        post_select_input,
        &trans_output_exprs,
        expr_arena,
        phys_sm,
        expr_props,
        ctx,
    )?;

    let out = if let Some(slice) = options.slice {
        build_slice_stream(post_select, slice, phys_sm)
    } else {
        post_select
    };
    Ok(Some(out))
}

#[expect(clippy::too_many_arguments)]
pub fn try_build_sorted_group_by(
    input: PhysStream,
    keys: &[ExprIR],
    aggs: &[ExprIR],
    output_schema: Arc<Schema>,
    maintain_order: bool,
    options: Arc<GroupbyOptionsIR>,
    apply: Option<PlanCallback<DataFrame, DataFrame>>,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_props: &mut ExprProperties,
    ctx: StreamingLowerIRContext<'_>,
    are_keys_sorted: bool,
) -> PolarsResult<Option<PhysStream>> {
    let input_schema = input.output_schema(phys_sm).as_ref();

    if keys.is_empty()
        || apply.is_some()
        || options.is_rolling()
        || options.is_dynamic()
        || keys.iter().any(|k| {
            k.dtype(input_schema, expr_arena)
                .is_ok_and(|dtype| dtype.contains_unknown())
        })
    {
        return Ok(None);
    }

    let mut input = input;
    let mut input_column = unique_column_name();
    let mut projected = false;
    let mut row_encoded: Option<Vec<Field>> = None;

    if keys.len() > 1 || keys[0].dtype(input_schema, expr_arena)?.is_nested() {
        let key_fields = keys
            .iter()
            .map(|k| k.field(input_schema, expr_arena))
            .collect::<PolarsResult<Vec<_>>>()?;
        let expr = AExprBuilder::row_encode(
            keys.to_vec(),
            key_fields.iter().map(|k| k.dtype().clone()).collect(),
            RowEncodingVariant::Ordered {
                descending: None,
                nulls_last: None,
            },
            false,
            expr_arena,
        )
        .expr_ir(input_column.clone());
        input = build_hstack_stream(input, &[expr], expr_arena, phys_sm, expr_props, ctx)?;
        projected = true;
        row_encoded = Some(key_fields);
    } else if !matches!(expr_arena.get(keys[0].node()), AExpr::Column(c) if c == keys[0].output_name())
    {
        input = build_hstack_stream(
            input,
            &[keys[0].with_alias(input_column.clone())],
            expr_arena,
            phys_sm,
            expr_props,
            ctx,
        )?;
        projected = true;
    } else {
        input_column = keys[0].output_name().clone();
    }

    let key = AExprBuilder::col(input_column.clone(), expr_arena).expr_ir(input_column.clone());

    // Sorting puts the groups in key order, so the order of first occurrence
    // is restored afterwards by sorting on the first row index of each group.
    let row_idx_name = (maintain_order && !are_keys_sorted).then(unique_column_name);
    let mut agg_storage;
    let aggs = if let Some(row_idx_name) = &row_idx_name {
        input = build_row_idx_stream(input, row_idx_name.clone(), None, phys_sm);
        let row_idx_node = expr_arena.add(AExpr::Column(row_idx_name.clone()));
        let first_agg_node = expr_arena.add(AExpr::Agg(IRAggExpr::First(row_idx_node)));
        agg_storage = aggs.to_vec();
        agg_storage.push(ExprIR::from_node(first_agg_node, expr_arena));
        &agg_storage
    } else {
        aggs
    };

    let schema = input.output_schema(phys_sm).clone();
    if !are_keys_sorted {
        input = build_sort_stream(
            input,
            vec![key],
            None,
            SortMultipleOptions::default().with_maintain_order(true),
            expr_arena,
            phys_sm,
            expr_props,
            ctx,
        )?;
    }

    let mut gb_output_schema = Schema::with_capacity(aggs.len() + 1);
    gb_output_schema.with_column(
        input_column.clone(),
        schema.get(input_column.as_str()).unwrap().clone(),
    );
    for agg in aggs {
        let field = agg.field(schema.as_ref(), expr_arena)?;
        let dtype = field.dtype.materialize_unknown(true)?;
        let dtype = if agg.is_scalar(expr_arena) {
            dtype
        } else {
            dtype.implode()
        };
        gb_output_schema.with_column(field.name, dtype);
    }
    // With restored order, the slice applies to the groups after the final sort.
    let gb_slice = options
        .slice
        .filter(|slice| row_idx_name.is_none() && slice.is_positive());
    input = PhysStream::first(phys_sm.insert(PhysNode::new(
        Arc::new(gb_output_schema.clone()),
        PhysNodeKind::SortedGroupBy {
            input,
            key: input_column.clone(),
            aggs: aggs.to_vec(),
            slice: gb_slice,
        },
    )));
    if let Some(row_idx_name) = row_idx_name {
        let row_idx =
            AExprBuilder::col(row_idx_name.clone(), expr_arena).expr_ir(row_idx_name.clone());
        input = build_sort_stream(
            input,
            vec![row_idx],
            options.slice,
            SortMultipleOptions::new(),
            expr_arena,
            phys_sm,
            expr_props,
            ctx,
        )?;
        let exprs = gb_output_schema
            .iter_names()
            .filter(|name| **name != row_idx_name)
            .map(|name| AExprBuilder::col(name.clone(), expr_arena).expr_ir(name.clone()))
            .collect::<Vec<_>>();
        input = build_select_stream(input, &exprs, expr_arena, phys_sm, expr_props, ctx)?;
    } else if let Some(slice) = options.slice.filter(|slice| slice.is_negative()) {
        input = build_slice_stream(input, slice, phys_sm);
    }

    if projected {
        if let Some(key_fields) = row_encoded {
            let expr =
                AExprBuilder::col(input_column.clone(), expr_arena).expr_ir(input_column.clone());
            let expr = AExprBuilder::function(
                vec![expr],
                IRFunctionExpr::RowDecode {
                    fields: key_fields,
                    variant: RowEncodingVariant::Ordered {
                        descending: None,
                        nulls_last: None,
                    },
                    output: RowEncodingOutputType::AlwaysBinaryOffset,
                    encode_nulls: None,
                },
                expr_arena,
            )
            .expr_ir(input_column.clone());
            input = build_hstack_stream(input, &[expr], expr_arena, phys_sm, expr_props, ctx)?;

            // Unnest the row encoded columns.
            input = PhysStream::first(phys_sm.insert(PhysNode::new(
                output_schema.clone(),
                PhysNodeKind::Map {
                    input,
                    map: Arc::new(move |df: DataFrame| df.unnest([input_column.clone()], None))
                        as _,
                    format_str: ctx.prepare_visualization.then(|| "UNNEST".to_string()),
                },
            )));

            let exprs = output_schema
                .iter_names()
                .map(|name| AExprBuilder::col(name.clone(), expr_arena).expr_ir(name.clone()))
                .collect::<Vec<_>>();
            input = build_select_stream(input, &exprs, expr_arena, phys_sm, expr_props, ctx)?;
        } else {
            let exprs = std::iter::once(input_column)
                .map(|name| (name, output_schema.get_at_index(0).unwrap().0.clone()))
                .chain(
                    output_schema
                        .iter_names_cloned()
                        .skip(1)
                        .map(|name| (name.clone(), name.clone())),
                )
                .map(|(col_name, out_name)| {
                    AExprBuilder::col(col_name, expr_arena).expr_ir(out_name)
                })
                .collect::<Vec<_>>();
            input = build_select_stream(input, &exprs, expr_arena, phys_sm, expr_props, ctx)?;
        }
    }

    Ok(Some(input))
}

#[allow(clippy::too_many_arguments)]
pub fn build_group_by_stream(
    input: PhysStream,
    keys: &[ExprIR],
    aggs: &[ExprIR],
    output_schema: Arc<Schema>,
    maintain_order: bool,
    options: Arc<GroupbyOptionsIR>,
    apply: Option<PlanCallback<DataFrame, DataFrame>>,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_props: &mut ExprProperties,
    ctx: StreamingLowerIRContext<'_>,
    are_keys_sorted: bool,
) -> PolarsResult<PhysStream> {
    build_group_by_stream_with_key_ranges(
        input,
        keys,
        aggs,
        output_schema,
        maintain_order,
        options,
        apply,
        expr_arena,
        phys_sm,
        expr_props,
        ctx,
        are_keys_sorted,
        &[],
    )
}

/// `key_ranges` holds an inclusive value range per key, or is empty.
#[allow(clippy::too_many_arguments)]
pub fn build_group_by_stream_with_key_ranges(
    input: PhysStream,
    keys: &[ExprIR],
    aggs: &[ExprIR],
    output_schema: Arc<Schema>,
    maintain_order: bool,
    options: Arc<GroupbyOptionsIR>,
    apply: Option<PlanCallback<DataFrame, DataFrame>>,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_props: &mut ExprProperties,
    ctx: StreamingLowerIRContext<'_>,
    are_keys_sorted: bool,
    key_ranges: &[KeyRange],
) -> PolarsResult<PhysStream> {
    'build_streaming_group_by: {
        // Fallback to in-mem for objects. Otherwise we get an error in CI:
        //   FAILED tests/unit/dataframe/test_df.py::test_hashing_on_python_objects
        //   pyo3_runtime.PanicException: Unsupported in row encoding
        if input
            .output_schema(phys_sm)
            .iter_values()
            .any(|dtype| dtype.contains_objects())
        {
            break 'build_streaming_group_by;
        }

        #[cfg(feature = "dynamic_group_by")]
        if let Some(rolling_options) = options.as_ref().rolling.as_ref()
            && keys.is_empty()
            && apply.is_none()
        {
            let mut input = PhysStream::first(phys_sm.insert(PhysNode::new(
                output_schema.clone(),
                PhysNodeKind::RollingGroupBy {
                    input,
                    index_column: rolling_options.index_column.clone(),
                    period: rolling_options.period,
                    offset: rolling_options.offset,
                    closed: rolling_options.closed_window,
                    placement: rolling_options.placement,
                    slice: options.slice.filter(|slice| slice.is_positive()),
                    aggs: aggs.to_vec(),
                },
            )));
            if let Some(slice) = options.slice.filter(|slice| slice.is_negative()) {
                input = build_slice_stream(input, slice, phys_sm);
            }
            return Ok(input);
        } else if let Some(dynamic_options) = options.as_ref().dynamic.as_ref()
            && keys.is_empty()
            && apply.is_none()
        {
            let mut input = PhysStream::first(phys_sm.insert(PhysNode::new(
                output_schema.clone(),
                PhysNodeKind::DynamicGroupBy {
                    input,
                    options: dynamic_options.clone(),
                    aggs: aggs.to_vec(),
                    slice: options.slice.filter(|slice| slice.is_positive()),
                },
            )));
            if let Some(slice) = options.slice.filter(|slice| slice.is_negative()) {
                input = build_slice_stream(input, slice, phys_sm);
            }
            return Ok(input);
        }

        return if (are_keys_sorted
            || std::env::var("POLARS_FORCE_SORTED_GROUP_BY").is_ok_and(|v| v == "1"))
            && let Some(stream) = try_build_sorted_group_by(
                input,
                keys,
                aggs,
                output_schema.clone(),
                maintain_order,
                options.clone(),
                apply.clone(),
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
                are_keys_sorted,
            )? {
            Ok(stream)
        } else if let Some(stream) = try_build_streaming_group_by_with_key_ranges(
            input,
            keys,
            aggs,
            maintain_order,
            options.clone(),
            apply.clone(),
            GroupByLowerKind::Groups,
            expr_arena,
            phys_sm,
            expr_props,
            ctx,
            key_ranges,
        )? {
            Ok(stream)
        } else if let Some(stream) = try_build_sorted_group_by(
            input,
            keys,
            aggs,
            output_schema.clone(),
            maintain_order,
            options.clone(),
            apply.clone(),
            expr_arena,
            phys_sm,
            expr_props,
            ctx,
            are_keys_sorted,
        )? {
            Ok(stream)
        } else {
            break 'build_streaming_group_by;
        };
    }

    let format_str = ctx.prepare_visualization.then(|| {
        let mut buffer = String::new();
        write_group_by(
            &mut buffer,
            0,
            expr_arena,
            keys,
            aggs,
            apply.as_ref(),
            maintain_order,
        )
        .unwrap();
        buffer
    });
    build_group_by_fallback(
        input,
        keys,
        aggs,
        output_schema,
        maintain_order,
        options,
        apply,
        expr_arena,
        phys_sm,
        format_str,
    )
}
