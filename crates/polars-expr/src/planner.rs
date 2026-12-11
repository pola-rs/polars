use polars_core::prelude::*;
use polars_plan::constants::{get_literal_name, get_pl_element_name, get_pl_structfields_name};
use polars_plan::prelude::expr_ir::ExprIR;
use polars_plan::prelude::*;
use recursive::recursive;

use crate::dispatch::{explode_groups_udf, function_expr_to_groups_udf, function_expr_to_udf};
use crate::expressions as phys_expr;
use crate::expressions::*;
use crate::reduce::GroupedReduction;

pub fn get_expr_depth_limit() -> PolarsResult<u16> {
    let depth = if let Ok(d) = std::env::var("POLARS_MAX_EXPR_DEPTH") {
        let v = d
            .parse::<u64>()
            .map_err(|_| polars_err!(ComputeError: "could not parse 'max_expr_depth': {}", d))?;
        u16::try_from(v).unwrap_or(0)
    } else {
        512
    };
    Ok(depth)
}

fn ok_checker(_i: usize, _state: &ExpressionConversionState) -> PolarsResult<()> {
    Ok(())
}

pub fn create_physical_expressions_from_irs(
    exprs: &[ExprIR],
    expr_arena: &mut Arena<AExpr>,
    schema: &Arc<Schema>,
    state: &mut ExpressionConversionState,
) -> PolarsResult<Vec<Arc<dyn PhysicalExpr>>> {
    create_physical_expressions_check_state(exprs, expr_arena, schema, state, ok_checker)
}

pub(crate) fn create_physical_expressions_check_state<F>(
    exprs: &[ExprIR],
    expr_arena: &mut Arena<AExpr>,
    schema: &Arc<Schema>,
    state: &mut ExpressionConversionState,
    checker: F,
) -> PolarsResult<Vec<Arc<dyn PhysicalExpr>>>
where
    F: Fn(usize, &ExpressionConversionState) -> PolarsResult<()>,
{
    exprs
        .iter()
        .enumerate()
        .map(|(i, e)| {
            state.reset();
            let out = create_physical_expr(e, expr_arena, schema, state);
            checker(i, state)?;
            out
        })
        .collect()
}

pub(crate) fn create_physical_expressions_from_nodes(
    exprs: &[Node],
    expr_arena: &mut Arena<AExpr>,
    schema: &Arc<Schema>,
    state: &mut ExpressionConversionState,
) -> PolarsResult<Vec<Arc<dyn PhysicalExpr>>> {
    create_physical_expressions_from_nodes_check_state(exprs, expr_arena, schema, state, ok_checker)
}

pub(crate) fn create_physical_expressions_from_nodes_check_state<F>(
    exprs: &[Node],
    expr_arena: &mut Arena<AExpr>,
    schema: &Arc<Schema>,
    state: &mut ExpressionConversionState,
    checker: F,
) -> PolarsResult<Vec<Arc<dyn PhysicalExpr>>>
where
    F: Fn(usize, &ExpressionConversionState) -> PolarsResult<()>,
{
    exprs
        .iter()
        .enumerate()
        .map(|(i, e)| {
            state.reset();
            let out = create_physical_expr_inner(*e, expr_arena, schema, state);
            checker(i, state)?;
            out
        })
        .collect()
}

#[derive(Copy, Clone)]
pub struct ExpressionConversionState {
    // settings per context
    // they remain active between
    // expressions
    pub allow_threading: bool,
    pub has_windows: bool,
    // settings per expression
    // those are reset every expression
    local: LocalConversionState,
}

#[derive(Copy, Clone, Default)]
struct LocalConversionState {
    has_window: bool,
    has_lit: bool,
}

impl ExpressionConversionState {
    pub fn new(allow_threading: bool) -> Self {
        Self {
            allow_threading,
            has_windows: false,
            local: LocalConversionState {
                ..Default::default()
            },
        }
    }

    fn reset(&mut self) {
        self.local = LocalConversionState::default();
    }

    fn set_window(&mut self) {
        self.has_windows = true;
        self.local.has_window = true;
    }
}

pub fn create_physical_expr(
    expr_ir: &ExprIR,
    expr_arena: &mut Arena<AExpr>,
    schema: &Arc<Schema>, // Schema of the input.
    state: &mut ExpressionConversionState,
) -> PolarsResult<Arc<dyn PhysicalExpr>> {
    let phys_expr = create_physical_expr_inner(expr_ir.node(), expr_arena, schema, state)?;

    if let Some(name) = expr_ir.get_alias() {
        Ok(Arc::new(AliasExpr::new(
            phys_expr,
            name.clone(),
            node_to_expr(expr_ir.node(), expr_arena),
        )))
    } else {
        Ok(phys_expr)
    }
}

/// Creates the physical expression of the `over` expression at `expression`.
pub fn create_window_expr(
    expression: Node,
    expr_arena: &mut Arena<AExpr>,
    schema: &Arc<Schema>, // Schema of the input.
    state: &mut ExpressionConversionState,
) -> PolarsResult<WindowExpr> {
    let aexpr = expr_arena.get(expression);
    let AExpr::Over {
        function,
        partition_by,
        order_by,
        mapping,
        may_reorder: _,
    } = aexpr.clone()
    else {
        polars_bail!(InvalidOperation: "expected a window expression")
    };
    let output_field = aexpr.to_field(&ToFieldContext::new(expr_arena, schema))?;
    state.set_window();
    let phys_function = create_physical_expr_inner(function, expr_arena, schema, state)?;

    let mut order_by_is_elementwise = false;
    let order_by = order_by
        .map(|(node, options)| {
            order_by_is_elementwise |= is_elementwise_rec(node, expr_arena);
            PolarsResult::Ok((
                create_physical_expr_inner(node, expr_arena, schema, state)?,
                options,
            ))
        })
        .transpose()?;

    let expr = node_to_expr(expression, expr_arena);

    // set again as the state can be reset
    state.set_window();
    let all_group_by_are_elementwise = partition_by
        .iter()
        .all(|n| is_elementwise_rec(*n, expr_arena));
    let group_by =
        create_physical_expressions_from_nodes(&partition_by, expr_arena, schema, state)?;
    let mut apply_columns = aexpr_to_leaf_names(function, expr_arena);
    if apply_columns.is_empty() {
        if has_aexpr(function, expr_arena, |e| matches!(e, AExpr::Literal(_))) {
            apply_columns.push(get_literal_name())
        } else if has_aexpr(function, expr_arena, |e| matches!(e, AExpr::Len)) {
            apply_columns.push(PlSmallStr::from_static("len"))
        } else if has_aexpr(function, expr_arena, |e| matches!(e, AExpr::Element)) {
            apply_columns.push(PlSmallStr::from_static("element"))
        } else if let Some((_, AExpr::EvalColumn(name))) = expr_arena
            .iter(function)
            .find(|(_, e)| matches!(e, AExpr::EvalColumn(_)))
        {
            apply_columns.push(name.clone())
        } else {
            let e = node_to_expr(function, expr_arena);
            polars_bail!(
                ComputeError:
                "cannot apply a window function, did not find a root column; \
                this is likely due to a syntax error in this expression: {:?}", e
            );
        }
    }

    // Check if the branches have an aggregation
    // when(a > sum)
    // then (foo)
    // otherwise(bar - sum)
    let mut has_arity = false;
    let mut agg_col = false;
    for (_, e) in expr_arena.iter(function) {
        match e {
            AExpr::Ternary { .. } | AExpr::BinaryExpr { .. } => {
                has_arity = true;
            },
            AExpr::Agg(_) => {
                agg_col = true;
            },
            AExpr::Function { options, .. } | AExpr::AnonymousFunction { options, .. }
                if options.flags.returns_scalar() =>
            {
                agg_col = true;
            },
            _ => {},
        }
    }
    let has_different_group_sources = has_arity && agg_col;

    Ok(WindowExpr {
        group_by,
        order_by,
        apply_columns,
        phys_function,
        mapping,
        expr,
        has_different_group_sources,
        output_field,

        order_by_is_elementwise,
        all_group_by_are_elementwise,
    })
}

#[recursive]
fn create_physical_expr_inner(
    expression: Node,
    expr_arena: &mut Arena<AExpr>,
    schema: &Arc<Schema>, // Schema of the input.
    state: &mut ExpressionConversionState,
) -> PolarsResult<Arc<dyn PhysicalExpr>> {
    use AExpr::*;

    let aexpr = expr_arena.get(expression);
    match aexpr.clone() {
        Len => Ok(Arc::new(phys_expr::LenExpr::new())),
        #[cfg(feature = "dynamic_group_by")]
        Rolling {
            function,
            index_column,
            period,
            offset,
            closed_window,
        } => {
            let output_field = aexpr.to_field(&ToFieldContext::new(expr_arena, schema))?;
            let index_column = create_physical_expr_inner(index_column, expr_arena, schema, state)?;

            state.set_window();
            let phys_function = create_physical_expr_inner(function, expr_arena, schema, state)?;
            let expr = node_to_expr(expression, expr_arena);

            // set again as the state can be reset
            state.set_window();
            Ok(Arc::new(RollingExpr {
                phys_function,
                index_column,
                period,
                offset,
                closed_window,
                expr,
                output_field,
            }))
        },
        Over { .. } => Ok(Arc::new(create_window_expr(
            expression, expr_arena, schema, state,
        )?)),
        Literal(value) => {
            state.local.has_lit = true;
            Ok(Arc::new(LiteralExpr::new(
                value.clone(),
                node_to_expr(expression, expr_arena),
            )))
        },
        BinaryExpr { left, op, right } => {
            let output_field = expr_arena
                .get(expression)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;
            let is_scalar = is_scalar_ae(expression, expr_arena);
            let lhs = create_physical_expr_inner(left, expr_arena, schema, state)?;
            let rhs = create_physical_expr_inner(right, expr_arena, schema, state)?;
            Ok(Arc::new(phys_expr::BinaryExpr::new(
                lhs,
                op,
                rhs,
                node_to_expr(expression, expr_arena),
                state.local.has_lit,
                state.allow_threading,
                is_scalar,
                output_field,
            )))
        },
        Column(column) => Ok(Arc::new(ColumnExpr::new(
            column.clone(),
            node_to_expr(expression, expr_arena),
            schema.clone(),
        ))),
        EvalColumn(column) => Ok(Arc::new(EvalColumnExpr::new(
            column.clone(),
            node_to_expr(expression, expr_arena),
        ))),
        Element => {
            let output_field = expr_arena
                .get(expression)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;

            Ok(Arc::new(ElementExpr::new(output_field)))
        },
        #[cfg(feature = "dtype-struct")]
        StructField(field) => {
            let output_field = expr_arena
                .get(expression)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;

            Ok(Arc::new(FieldExpr::new(
                field.clone(),
                node_to_expr(expression, expr_arena),
                output_field,
            )))
        },
        Sort { expr, options } => {
            let phys_expr = create_physical_expr_inner(expr, expr_arena, schema, state)?;
            Ok(Arc::new(SortExpr::new(
                phys_expr,
                options,
                node_to_expr(expression, expr_arena),
            )))
        },
        Gather {
            expr,
            idx,
            returns_scalar,
            null_on_oob,
        } => {
            let phys_expr = create_physical_expr_inner(expr, expr_arena, schema, state)?;
            let phys_idx = create_physical_expr_inner(idx, expr_arena, schema, state)?;
            Ok(Arc::new(GatherExpr {
                phys_expr,
                idx: phys_idx,
                expr: node_to_expr(expression, expr_arena),
                returns_scalar,
                null_on_oob,
            }))
        },
        SortBy {
            expr,
            by,
            sort_options,
        } => {
            let phys_expr = create_physical_expr_inner(expr, expr_arena, schema, state)?;
            let phys_by = create_physical_expressions_from_nodes(&by, expr_arena, schema, state)?;
            Ok(Arc::new(SortByExpr::new(
                phys_expr,
                phys_by,
                node_to_expr(expression, expr_arena),
                sort_options.clone(),
            )))
        },
        Filter { input, by } => {
            let phys_input = create_physical_expr_inner(input, expr_arena, schema, state)?;
            let phys_by = create_physical_expr_inner(by, expr_arena, schema, state)?;
            Ok(Arc::new(FilterExpr::new(
                phys_input,
                phys_by,
                node_to_expr(expression, expr_arena),
            )))
        },
        Agg(agg) => {
            let expr = agg.get_input().first();
            let input = create_physical_expr_inner(expr, expr_arena, schema, state)?;
            let allow_threading = state.allow_threading;

            let output_field = expr_arena
                .get(expression)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;

            let groupby = GroupByMethod::from(agg.clone());
            let propagate_nulls = matches!(
                agg,
                IRAggExpr::Min {
                    propagate_nulls: true,
                    ..
                } | IRAggExpr::Max {
                    propagate_nulls: true,
                    ..
                }
            );
            let agg_type = AggregationType {
                groupby,
                allow_threading,
                propagate_nulls,
            };

            Ok(Arc::new(AggregationExpr::new(
                input,
                agg_type,
                output_field,
            )))
        },
        Function {
            input,
            function: function @ (IRFunctionExpr::ArgMin | IRFunctionExpr::ArgMax),
            options: _,
        } => {
            let phys_input =
                create_physical_expr_inner(input[0].node(), expr_arena, schema, state)?;

            let mut output_field = expr_arena
                .get(expression)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;
            output_field = Field::new(output_field.name().clone(), IDX_DTYPE.clone());

            let groupby = match function {
                IRFunctionExpr::ArgMin => GroupByMethod::ArgMin,
                IRFunctionExpr::ArgMax => GroupByMethod::ArgMax,
                _ => unreachable!(), // guaranteed by pattern
            };

            let agg_type = AggregationType {
                groupby,
                allow_threading: state.allow_threading,
                propagate_nulls: false,
            };

            Ok(Arc::new(AggregationExpr::new(
                phys_input,
                agg_type,
                output_field,
            )))
        },
        Function {
            input: inputs,
            function: function @ (IRFunctionExpr::MinBy { .. } | IRFunctionExpr::MaxBy { .. }),
            options: _,
        } => {
            assert!(inputs.len() == 2);
            let input = create_physical_expr_inner(inputs[0].node(), expr_arena, schema, state)?;
            let by = create_physical_expr_inner(inputs[1].node(), expr_arena, schema, state)?;
            let expr = match function {
                IRFunctionExpr::MinBy { order } => AggMinMaxByExpr::new_min_by(input, by, order),
                IRFunctionExpr::MaxBy { order } => AggMinMaxByExpr::new_max_by(input, by, order),
                _ => unreachable!(), // guaranteed by pattern
            };
            return Ok(Arc::new(expr));
        },
        Cast {
            expr,
            dtype,
            options,
        } => {
            let phys_expr = create_physical_expr_inner(expr, expr_arena, schema, state)?;
            Ok(Arc::new(CastExpr {
                input: phys_expr,
                dtype: dtype.clone(),
                expr: node_to_expr(expression, expr_arena),
                options,
            }))
        },
        Ternary {
            predicate,
            truthy,
            falsy,
        } => {
            let is_scalar = is_scalar_ae(expression, expr_arena);
            let mut lit_count = 0u8;
            state.reset();
            let predicate_phys = create_physical_expr_inner(predicate, expr_arena, schema, state)?;
            lit_count += state.local.has_lit as u8;
            state.reset();
            let truthy_phys = create_physical_expr_inner(truthy, expr_arena, schema, state)?;
            lit_count += state.local.has_lit as u8;
            state.reset();
            let falsy_phys = create_physical_expr_inner(falsy, expr_arena, schema, state)?;
            lit_count += state.local.has_lit as u8;

            // `StructField` reads the whole struct from the execution state rather
            // than from the filtered columns.
            let is_struct_field = |ae: &AExpr| match ae {
                #[cfg(feature = "dtype-struct")]
                AExpr::StructField(_) => true,
                _ => false,
            };
            let filter_columns = |arm: Node| {
                let can_filter = is_elementwise_rec(arm, expr_arena)
                    && !matches!(expr_arena.get(arm), AExpr::Column(_) | AExpr::Literal(_))
                    && !expr_arena.iter(arm).any(|(_, ae)| is_struct_field(ae));
                if can_filter {
                    aexpr_to_leaf_names(arm, expr_arena)
                } else {
                    Vec::new()
                }
            };
            let arm_height = |arm: Node| {
                if is_input_independent_scalar_rec(arm, expr_arena) {
                    ArmHeight::Constant
                } else if is_scalar_ae(arm, expr_arena) {
                    ArmHeight::Scalar
                } else {
                    ArmHeight::Unknown
                }
            };
            let truthy_filter_columns = filter_columns(truthy);
            let falsy_filter_columns = filter_columns(falsy);
            // The condition guards against errors in the rows it doesn't select.
            let always_filter =
                is_fallible_rec(truthy, expr_arena) || is_fallible_rec(falsy, expr_arena);

            // The output dtype is the supertype of the arms, which normally is
            // resolved by the zip. As the ternary may return an arm as-is we
            // have to cast it to the output dtype ourselves.
            let output_dtype = expr_arena
                .get(expression)
                .to_dtype(&ToFieldContext::new(expr_arena, schema))
                .ok()
                .filter(|dtype| !dtype.is_unknown());

            Ok(Arc::new(TernaryExpr::new(
                predicate_phys,
                truthy_phys,
                falsy_phys,
                node_to_expr(expression, expr_arena),
                state.allow_threading && lit_count < 2,
                is_scalar,
                truthy_filter_columns,
                falsy_filter_columns,
                always_filter,
                always_filter && is_elementwise_rec(expression, expr_arena),
                arm_height(truthy),
                arm_height(falsy),
                output_dtype,
            )))
        },
        AExpr::AnonymousAgg {
            input,
            fmt_str: _,
            function,
        } => {
            let output_field = expr_arena
                .get(expression)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;

            let inputs = create_physical_expressions_from_irs(&input, expr_arena, schema, state)?;
            let grouped_reduction = function
                .clone()
                .materialize()?
                .as_any()
                .downcast_ref::<Box<dyn GroupedReduction>>()
                .unwrap()
                .new_empty();

            Ok(Arc::new(AnonymousAggregationExpr::new(
                inputs,
                grouped_reduction,
                output_field,
            )))
        },
        AnonymousFunction {
            input,
            function,
            options,
            fmt_str: _,
            output_field,
        } => {
            let is_scalar = is_scalar_ae(expression, expr_arena);
            let input = create_physical_expressions_from_irs(&input, expr_arena, schema, state)?;

            let function = function.clone().materialize()?;
            let function = function.into_inner().as_column_udf(output_field.dtype());

            Ok(Arc::new(ApplyExpr::new(
                input,
                SpecialEq::new(function),
                None,
                node_to_expr(expression, expr_arena),
                options,
                state.allow_threading,
                schema.clone(),
                Arc::unwrap_or_clone(output_field),
                is_scalar,
                true,
                false,
            )))
        },
        Eval {
            expr,
            evaluation,
            variant,
            columns,
        } => {
            let is_scalar = is_scalar_ae(expression, expr_arena);
            let evaluation_is_scalar = is_scalar_ae(evaluation, expr_arena);
            let inputs_are_elementwise = is_elementwise_rec(expr, expr_arena)
                && columns
                    .iter()
                    .all(|c| is_elementwise_rec(c.node(), expr_arena));
            let evaluation_is_fallible = is_fallible_rec(evaluation, expr_arena);
            let use_elementwise_path = is_elementwise_rec(evaluation, expr_arena)
                && !(evaluation_is_scalar && !columns.is_empty());
            // These make groups of their own, in which the columns are read from the rows of the
            // frame of the evaluation.
            let evaluation_has_subgroups = expr_arena.iter(evaluation).any(|(_, ae)| match ae {
                AExpr::Over { .. } => true,
                // A value per list is read from the rows if it is broadcast over the rows of a
                // nested evaluation.
                AExpr::Eval { expr, columns, .. } => {
                    !columns.is_empty() && !is_scalar_ae(*expr, expr_arena)
                },
                #[cfg(feature = "dynamic_group_by")]
                AExpr::Rolling { .. } => true,
                #[cfg(feature = "dtype-struct")]
                AExpr::StructEval { .. } => true,
                _ => false,
            });
            let reads_frame_rows = use_elementwise_path || evaluation_has_subgroups;

            let output_field = expr_arena
                .get(expression)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;
            let input_field = expr_arena
                .get(expr)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;
            let expr = create_physical_expr_inner(expr, expr_arena, schema, state)?;
            let element_dtype = variant.element_dtype(&input_field.dtype)?;
            let eval_schema = eval_schema(&columns, element_dtype, schema, expr_arena)?;
            let columns = columns
                .iter()
                .map(|c| create_physical_expr(c, expr_arena, schema, state))
                .collect::<PolarsResult<Vec<_>>>()?;
            let evaluation =
                create_physical_expr_inner(evaluation, expr_arena, &Arc::new(eval_schema), state)?;

            Ok(Arc::new(EvalExpr::new(
                expr,
                columns,
                evaluation,
                variant,
                node_to_expr(expression, expr_arena),
                output_field,
                is_scalar,
                evaluation_is_scalar,
                evaluation_is_fallible,
                use_elementwise_path,
                reads_frame_rows,
                inputs_are_elementwise,
            )))
        },
        #[cfg(feature = "dtype-struct")]
        StructEval {
            expr,
            evaluation,
            variant,
        } => {
            let is_scalar = is_scalar_ae(expression, expr_arena);
            let output_field = expr_arena
                .get(expression)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;
            let input_field = expr_arena
                .get(expr)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;

            let input = create_physical_expr_inner(expr, expr_arena, schema, state)?;

            let mut eval_schema = schema.as_ref().clone();
            eval_schema.with_column(get_pl_structfields_name(), input_field.dtype().clone());
            let eval_schema = Arc::new(eval_schema);

            let evaluation = evaluation
                .iter()
                .map(|e| create_physical_expr(e, expr_arena, &eval_schema, state))
                .collect::<PolarsResult<Vec<_>>>()?;

            Ok(Arc::new(StructEvalExpr::new(
                input,
                evaluation,
                node_to_expr(expression, expr_arena),
                variant,
                output_field,
                is_scalar,
                state.allow_threading,
            )))
        },
        #[cfg(feature = "dtype-union")]
        UnionMatch {
            expr,
            names,
            arms,
            default,
        } => create_union_match(
            expression, expr, &names, &arms, default, expr_arena, schema, state,
        ),
        Function {
            input,
            function,
            options,
        } => {
            let is_scalar = is_scalar_ae(expression, expr_arena);

            let output_field = expr_arena
                .get(expression)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;

            let udf = function_expr_to_udf(function.clone(), &input, expr_arena);
            let input = create_physical_expressions_from_irs(&input, expr_arena, schema, state)?;
            let is_fallible = expr_arena.get(expression).is_fallible_top_level(expr_arena);

            Ok(Arc::new(ApplyExpr::new(
                input,
                udf,
                function_expr_to_groups_udf(&function),
                node_to_expr(expression, expr_arena),
                options,
                state.allow_threading,
                schema.clone(),
                output_field,
                is_scalar,
                is_fallible,
                inputs_are_row_wise(&function),
            )))
        },

        Slice {
            input,
            offset,
            length,
        } => {
            let input = create_physical_expr_inner(input, expr_arena, schema, state)?;
            let offset = create_physical_expr_inner(offset, expr_arena, schema, state)?;
            let length = create_physical_expr_inner(length, expr_arena, schema, state)?;
            Ok(Arc::new(SliceExpr {
                input,
                offset,
                length,
                expr: node_to_expr(expression, expr_arena),
            }))
        },
        Explode { expr, options } => {
            let input = create_physical_expr_inner(expr, expr_arena, schema, state)?;
            let function = SpecialEq::new(Arc::new(
                move |c: &mut [polars_core::frame::column::Column]| c[0].explode(options),
            ) as Arc<dyn ColumnsUdf>);

            let output_field = expr_arena
                .get(expression)
                .to_field(&ToFieldContext::new(expr_arena, schema))?;

            Ok(Arc::new(ApplyExpr::new(
                vec![input],
                function,
                Some(explode_groups_udf(options)),
                node_to_expr(expression, expr_arena),
                FunctionOptions::groupwise(),
                state.allow_threading,
                schema.clone(),
                output_field,
                false,
                false,
                false,
            )))
        },
    }
}

/// Whether the per-group scalar inputs of `function` can be repeated over their groups
/// (`ApplyExpr::apply_multiple_scalar_broadcast`). Being elementwise is not enough:
/// - every output row must depend only on the same row of every input (not `is_in`, `replace`);
/// - the kernel must give the same values for a unit input as for its repeat (not `pow`);
/// - a full-length input must cost about as much as a call per group (not `str.contains`).
///
/// TODO: formalize as a `FunctionFlags` bit.
fn inputs_are_row_wise(function: &IRFunctionExpr) -> bool {
    use IRFunctionExpr as F;
    match function {
        F::FillNull
        | F::Coalesce
        | F::MaxHorizontal
        | F::MinHorizontal
        | F::SumHorizontal { .. }
        | F::MeanHorizontal { .. }
        | F::TruncArith(_) => true,
        #[cfg(feature = "round_series")]
        F::Clip { .. } => true,
        #[cfg(feature = "trigonometry")]
        F::Atan2 => true,
        #[cfg(feature = "log")]
        F::Log => true,
        #[cfg(feature = "dtype-decimal")]
        F::DecimalArith { .. } => true,
        #[cfg(feature = "is_between")]
        F::Boolean(IRBooleanFunction::IsBetween { .. }) => true,
        #[cfg(feature = "is_close")]
        F::Boolean(IRBooleanFunction::IsClose { .. }) => true,
        #[cfg(feature = "concat_str")]
        F::StringExpr(IRStringFunction::ConcatHorizontal { .. }) => true,
        _ => false,
    }
}

/// Plans `union.match` as an elementwise function of the union and of what its arms and default
/// read: columns, struct fields (`pl.field`) and the enclosing `pl.element()`.
#[cfg(feature = "dtype-union")]
#[allow(clippy::too_many_arguments)]
fn create_union_match(
    expression: Node,
    union: Node,
    names: &[PlSmallStr],
    arms: &[Node],
    default: Option<Node>,
    expr_arena: &mut Arena<AExpr>,
    schema: &Arc<Schema>,
    state: &mut ExpressionConversionState,
) -> PolarsResult<Arc<dyn PhysicalExpr>> {
    let ctx = ToFieldContext::new(expr_arena, schema);
    let output_field = expr_arena.get(expression).to_field(&ctx)?;
    let DataType::Union(fields) = expr_arena.get(union).to_dtype(&ctx)? else {
        polars_bail!(InvalidOperation: "`union.match` requires a Union dtype");
    };

    let mut reads = BranchReads::default();
    let arm_reads_values: Vec<bool> = arms
        .iter()
        .map(|arm| reads.collect(*arm, expr_arena))
        .collect();
    let reads_element = default.is_some_and(|d| reads.collect(d, expr_arena));
    let n_columns = reads.columns.len();
    let columns: Vec<PlSmallStr> = reads
        .columns
        .into_iter()
        .chain(reads.eval_columns)
        .collect();
    let struct_fields: Vec<PlSmallStr> = reads.fields.into_iter().collect();

    let mut branch_schema = Schema::with_capacity(columns.len() + 2);
    for name in &columns {
        branch_schema.with_column(name.clone(), schema.try_get(name)?.clone());
    }
    if let Some(dtype) = schema.get(&get_pl_structfields_name()) {
        branch_schema.with_column(get_pl_structfields_name(), dtype.clone());
    }
    let mut branch = |node: Node, element: Option<&DataType>, variant| {
        let mut schema = branch_schema.clone();
        if let Some(dtype) = element {
            schema.with_column(get_pl_element_name(), dtype.clone());
        }
        let expr = create_physical_expr_inner(node, expr_arena, &Arc::new(schema), state)?;
        PolarsResult::Ok(MatchBranch { expr, variant })
    };
    let arm_branches = names
        .iter()
        .zip(arms)
        .zip(arm_reads_values)
        .map(|((name, arm), reads_values)| {
            let t = fields.try_index_of(name)?;
            branch(
                *arm,
                Some(fields.variant(t).dtype()),
                Some((t, reads_values)),
            )
        })
        .collect::<PolarsResult<Vec<_>>>()?;
    let default_branch = default
        .map(|d| branch(d, schema.get(&get_pl_element_name()), None))
        .transpose()?;

    let mut input_nodes = vec![union];
    input_nodes.extend(columns.iter().enumerate().map(|(i, c)| {
        expr_arena.add(if i < n_columns {
            AExpr::Column(c.clone())
        } else {
            AExpr::EvalColumn(c.clone())
        })
    }));
    #[cfg(feature = "dtype-struct")]
    input_nodes.extend(
        struct_fields
            .iter()
            .map(|f| expr_arena.add(AExpr::StructField(f.clone()))),
    );
    if reads_element {
        input_nodes.push(expr_arena.add(AExpr::Element));
    }
    let inputs = input_nodes
        .into_iter()
        .map(|n| create_physical_expr_inner(n, expr_arena, schema, state))
        .collect::<PolarsResult<Vec<_>>>()?;

    let is_fallible = arms.iter().chain(&default).any(|node| {
        expr_arena
            .iter(*node)
            .any(|(_, ae)| ae.is_fallible_top_level(expr_arena))
    });
    let kernel = UnionMatchKernel {
        arms: arm_branches,
        default: default_branch,
        columns,
        fields: struct_fields,
        reads_element,
        dtype: output_field.dtype().clone(),
        allow_threading: state.allow_threading,
    };
    Ok(Arc::new(ApplyExpr::new(
        inputs,
        SpecialEq::new(Arc::new(kernel) as Arc<dyn ColumnsUdf>),
        None,
        node_to_expr(expression, expr_arena),
        FunctionOptions::elementwise(),
        state.allow_threading,
        schema.clone(),
        output_field,
        is_scalar_ae(expression, expr_arena),
        is_fallible,
        false,
    )))
}

/// What the arms and default of a `union.match` read of the frame it runs on.
#[cfg(feature = "dtype-union")]
#[derive(Default)]
struct BranchReads {
    columns: PlIndexSet<PlSmallStr>,
    /// The columns read through the `eval` this `union.match` is in.
    eval_columns: PlIndexSet<PlSmallStr>,
    fields: PlIndexSet<PlSmallStr>,
}

#[cfg(feature = "dtype-union")]
impl BranchReads {
    /// Records what `node` reads, and returns whether it reads the `pl.element()` of the scope it
    /// is in, skipping the scopes nested in it that rebind `pl.element()` or `pl.field`.
    fn collect(&mut self, node: Node, arena: &Arena<AExpr>) -> bool {
        let mut reads_element = false;
        // A node, and whether `pl.element()`, `pl.field` and the `EvalColumn`s there are those of
        // the scope.
        let mut stack = vec![(node, true, true, true)];
        let mut children = Vec::new();
        while let Some((node, element, field, eval_columns)) = stack.pop() {
            let ae = arena.get(node);
            match ae {
                AExpr::Column(name) => {
                    self.columns.insert(name.clone());
                },
                AExpr::EvalColumn(name) if eval_columns => {
                    self.eval_columns.insert(name.clone());
                },
                AExpr::Element => reads_element |= element,
                #[cfg(feature = "dtype-struct")]
                AExpr::StructField(name) if field => {
                    self.fields.insert(name.clone());
                },
                AExpr::Eval {
                    expr,
                    evaluation,
                    columns,
                    ..
                } => {
                    stack.push((*expr, element, field, eval_columns));
                    stack.extend(
                        columns
                            .iter()
                            .map(|c| (c.node(), element, field, eval_columns)),
                    );
                    // The evaluation rebinds `pl.element()` and its own columns, not `pl.field`.
                    stack.push((*evaluation, false, field, false));
                    continue;
                },
                #[cfg(feature = "dtype-struct")]
                AExpr::StructEval {
                    expr, evaluation, ..
                } => {
                    stack.push((*expr, element, field, eval_columns));
                    stack.extend(
                        evaluation
                            .iter()
                            .map(|e| (e.node(), element, false, eval_columns)),
                    );
                    continue;
                },
                AExpr::UnionMatch {
                    expr,
                    arms,
                    default,
                    ..
                } => {
                    stack.push((*expr, element, field, eval_columns));
                    stack.extend(default.map(|d| (d, element, field, eval_columns)));
                    stack.extend(arms.iter().map(|a| (*a, false, field, eval_columns)));
                    continue;
                },
                _ => {},
            }
            ae.children_rev(&mut children);
            stack.extend(
                children
                    .drain(..)
                    .map(|c| (c, element, field, eval_columns)),
            );
        }
        reads_element
    }
}
