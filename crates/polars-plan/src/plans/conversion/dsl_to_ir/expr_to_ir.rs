use super::functions::convert_functions;
use super::*;
use crate::constants::{get_pl_element_name, get_pl_structfields_name};
use crate::plans::iterator::ArenaExprIter;
use crate::plans::projection_height::{
    ExprHeightOptions, ExprProjectionHeight, aexpr_projection_height_rec,
    aexpr_projection_height_rec_with,
};

pub fn to_expr_ir(expr: &Expr, ctx: &mut ExprToIRContext) -> PolarsResult<ExprIR> {
    let (node, output_name) = to_aexpr_impl(expr, ctx)?;
    Ok(ExprIR::new(node, OutputName::Alias(output_name)))
}

pub fn to_expr_ir_materialized_lit(expr: &Expr, ctx: &mut ExprToIRContext) -> PolarsResult<ExprIR> {
    let (node, output_name) = to_aexpr_impl_materialized_lit(expr, ctx)?;
    Ok(ExprIR::new(node, OutputName::Alias(output_name)))
}

pub(super) fn to_expr_irs(input: &[Expr], ctx: &mut ExprToIRContext) -> PolarsResult<Vec<ExprIR>> {
    let original_with_fields = ctx.with_fields.clone();
    let mut out = Vec::with_capacity(input.len());
    for e in input {
        out.push(to_expr_ir(e, ctx)?);
        ctx.with_fields = original_with_fields.clone();
    }
    Ok(out)
}

fn to_aexpr_impl_materialized_lit(
    expr: &Expr,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<(Node, PlSmallStr)> {
    // Already convert `Lit Float and Lit Int` expressions that are not used in a binary / function expression.
    // This means they can be materialized immediately
    match expr {
        Expr::Literal(lv @ LiteralValue::Dyn(_)) => {
            to_aexpr_impl(&Expr::Literal(lv.clone().materialize()), ctx)
        },
        Expr::Alias(inner, name) if matches!(&**inner, Expr::Literal(LiteralValue::Dyn(_))) => {
            let (node, _) = to_aexpr_impl_materialized_lit(inner, ctx)?;
            Ok((node, name.clone()))
        },
        e => to_aexpr_impl(e, ctx),
    }
}

pub struct ExprToIRContext<'a> {
    pub(super) with_fields: Option<Arc<Schema>>,
    pub arena: &'a mut Arena<AExpr>,
    pub schema: &'a Schema,
    /// In a `union.match`, where `schema` holds the values that the arms read under internal
    /// names: the schema that column names and `pl.dtype_of` are resolved against.
    pub(super) user_schema: Option<&'a Schema>,

    pub allow_unknown: bool,
    /// Check whether mentioned column names exist in the schema.
    pub check_column_names: bool,
    /// In the evaluation of an `eval`: the columns it reads, by name, each with the expression
    /// that computes it in the enclosing scope.
    pub(super) eval_columns: Option<PlIndexMap<PlSmallStr, Expr>>,
    /// In the arms and default of a `union.match`: the values of the enclosing scope they read.
    #[cfg(feature = "dtype-union")]
    pub(super) union_match_inputs: Option<super::union_match::UnionMatchInputs>,
}

impl<'a> ExprToIRContext<'a> {
    pub fn new(arena: &'a mut Arena<AExpr>, schema: &'a Schema) -> Self {
        Self {
            with_fields: None,
            arena,
            schema,
            user_schema: None,
            allow_unknown: false,
            check_column_names: true,
            eval_columns: None,
            #[cfg(feature = "dtype-union")]
            union_match_inputs: None,
        }
    }

    /// If the `schema` is extended with an extra Struct schema field, use it to
    /// populate `with_fields`.
    pub fn new_with_fields(arena: &'a mut Arena<AExpr>, schema: &'a Schema) -> Self {
        let with_fields = match schema.get(&get_pl_structfields_name()) {
            #[cfg(feature = "dtype-struct")]
            Some(dtype) => {
                let DataType::Struct(fields) = &dtype else {
                    unreachable!()
                };
                Some(fields.clone())
            },
            _ => None,
        };

        Self {
            with_fields,
            arena,
            schema,
            user_schema: None,
            allow_unknown: false,
            check_column_names: true,
            eval_columns: None,
            #[cfg(feature = "dtype-union")]
            union_match_inputs: None,
        }
    }

    pub fn new_with_opt_eager(
        arena: &'a mut Arena<AExpr>,
        schema: &'a Schema,
        optflags: &OptFlags,
    ) -> Self {
        let mut ctx = Self::new(arena, schema);
        ctx.allow_unknown = optflags.contains(OptFlags::EAGER);
        ctx
    }

    pub fn new_no_verification(arena: &'a mut Arena<AExpr>, schema: &'a Schema) -> Self {
        let mut ctx = Self::new(arena, schema);
        ctx.allow_unknown = true;
        ctx.check_column_names = false;
        ctx
    }

    pub fn to_field_ctx<'b>(&'b self) -> ToFieldContext<'b> {
        ToFieldContext::new(self.arena, self.schema)
    }

    /// The schema that the column names and dtype expressions of the user are resolved against.
    pub(super) fn user_schema(&self) -> &'a Schema {
        self.user_schema.unwrap_or(self.schema)
    }
}

/// Converts expression to AExpr and adds it to the arena, which uses an arena (Vec) for allocation.
pub(super) fn to_aexpr_impl(
    expr: &Expr,
    ctx: &mut ExprToIRContext,
) -> PolarsResult<(Node, PlSmallStr)> {
    to_aexpr_impl_inner(expr, ctx).map_err(|e| e.with_expr_context(expr.to_string().into()))
}

#[recursive]
fn to_aexpr_impl_inner(expr: &Expr, ctx: &mut ExprToIRContext) -> PolarsResult<(Node, PlSmallStr)> {
    macro_rules! recurse {
        ($input:expr) => {
            to_aexpr_impl($input, ctx)
        };
    }

    macro_rules! to_aexpr_mat_lit {
        ($input:expr) => {
            to_aexpr_impl_materialized_lit($input, ctx)
        };
    }

    let (v, output_name) = match expr {
        Expr::Element => {
            #[cfg(feature = "dtype-union")]
            if let Some(input) = ctx.union_match_inputs.as_mut().and_then(|i| i.element()) {
                return Ok((ctx.arena.add(input), PlSmallStr::EMPTY));
            }
            (AExpr::Element, PlSmallStr::EMPTY)
        },
        Expr::Explode { input, options } => {
            let (expr, output_name) = recurse!(input)?;
            (
                AExpr::Explode {
                    expr,
                    options: *options,
                },
                output_name,
            )
        },
        Expr::Alias(e, name) => return Ok((recurse!(e)?.0, name.clone())),
        Expr::Literal(lv) => {
            let output_name = lv.output_column_name();
            (AExpr::Literal(lv.clone()), output_name)
        },
        Expr::Column(name) => {
            if ctx.check_column_names {
                ctx.user_schema().try_index_of(name)?;
            }
            #[cfg(feature = "dtype-union")]
            if let Some(input) = ctx.union_match_inputs.as_mut().and_then(|i| i.column(name)) {
                return Ok((ctx.arena.add(input), name.clone()));
            }
            if let Some(eval_columns) = &mut ctx.eval_columns {
                // In an arm of a `union.match` the `eval` holds the column under its internal
                // name, which the element does not shadow.
                #[cfg(feature = "dtype-union")]
                let column = match &ctx.union_match_inputs {
                    Some(_) => UnionMatchCapture::Column(name.clone()).local_name(),
                    None => name.clone(),
                };
                #[cfg(not(feature = "dtype-union"))]
                let column = name.clone();
                eval_columns
                    .entry(column.clone())
                    .or_insert_with(|| expr.clone());
                (AExpr::EvalColumn(column), name.clone())
            } else {
                (AExpr::Column(name.clone()), name.clone())
            }
        },
        Expr::BinaryExpr { left, op, right } => {
            let (l, output_name) = recurse!(left)?;
            let (r, _) = recurse!(right)?;
            (
                AExpr::BinaryExpr {
                    left: l,
                    op: *op,
                    right: r,
                },
                output_name,
            )
        },
        Expr::Cast {
            expr,
            dtype,
            options,
        } => {
            let (expr, output_name) = recurse!(expr)?;
            let dtype = dtype.clone().into_datatype(ctx.user_schema())?;

            // Casting to `Unknown(Any)` carries no information and
            // the engine treats it as a no-op (see `Series::cast_with_options`), so
            // don't create a cast node at all. This keeps the planner schema
            // consistent with the engine (GH issue #24431).
            if let DataType::Unknown(UnknownKind::Any) = dtype {
                return Ok((expr, output_name));
            }

            (
                AExpr::Cast {
                    expr,
                    dtype,
                    options: *options,
                },
                output_name,
            )
        },
        Expr::Gather {
            expr,
            idx,
            returns_scalar,
            null_on_oob,
        } => {
            let (expr, output_name) = recurse!(expr)?;
            let (idx, _) = to_aexpr_mat_lit!(idx)?;
            (
                AExpr::Gather {
                    expr,
                    idx,
                    returns_scalar: *returns_scalar || is_scalar_ae(idx, ctx.arena),
                    null_on_oob: *null_on_oob,
                },
                output_name,
            )
        },
        Expr::Sort { expr, options } => {
            let (expr, output_name) = recurse!(expr)?;
            (
                AExpr::Sort {
                    expr,
                    options: *options,
                },
                output_name,
            )
        },
        Expr::SortBy {
            expr,
            by,
            sort_options,
        } => {
            let (expr, output_name) = recurse!(expr)?;
            let by: Vec<Node> = by
                .iter()
                .map(|e| Ok(recurse!(e)?.0))
                .collect::<PolarsResult<_>>()?;
            let sort_options = sort_options.clone().expand_flags(by.len())?;

            (
                AExpr::SortBy {
                    expr,
                    by,
                    sort_options,
                },
                output_name,
            )
        },
        Expr::Filter { input, by } => {
            let (input, output_name) = recurse!(input)?;
            let (by, _) = recurse!(by)?;
            (AExpr::Filter { input, by }, output_name)
        },
        Expr::Agg(agg) => {
            let (a_agg, output_name) = match agg {
                AggExpr::Min {
                    input,
                    propagate_nans,
                } => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (
                        IRAggExpr::Min {
                            input,
                            propagate_nans: *propagate_nans,
                            propagate_nulls: false,
                        },
                        output_name,
                    )
                },
                AggExpr::Max {
                    input,
                    propagate_nans,
                } => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (
                        IRAggExpr::Max {
                            input,
                            propagate_nans: *propagate_nans,
                            propagate_nulls: false,
                        },
                        output_name,
                    )
                },
                AggExpr::Median(input) => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (IRAggExpr::Median(input), output_name)
                },
                AggExpr::NUnique(input) => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (IRAggExpr::NUnique(input), output_name)
                },
                AggExpr::First(input) => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (IRAggExpr::First(input), output_name)
                },
                AggExpr::FirstNonNull(input) => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (IRAggExpr::FirstNonNull(input), output_name)
                },
                AggExpr::Last(input) => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (IRAggExpr::Last(input), output_name)
                },
                AggExpr::LastNonNull(input) => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (IRAggExpr::LastNonNull(input), output_name)
                },
                AggExpr::Item { input, allow_empty } => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (
                        IRAggExpr::Item {
                            input,
                            allow_empty: *allow_empty,
                        },
                        output_name,
                    )
                },
                AggExpr::Mean(input) => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (IRAggExpr::Mean(input), output_name)
                },
                AggExpr::Implode {
                    input,
                    maintain_order,
                } => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (
                        IRAggExpr::Implode {
                            input,
                            maintain_order: *maintain_order,
                        },
                        output_name,
                    )
                },
                AggExpr::Count {
                    input,
                    include_nulls,
                } => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (
                        IRAggExpr::Count {
                            input,
                            include_nulls: *include_nulls,
                        },
                        output_name,
                    )
                },
                AggExpr::Sum(input) => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (
                        IRAggExpr::Sum {
                            input,
                            null_on_empty: false,
                        },
                        output_name,
                    )
                },
                AggExpr::Std(input, ddof) => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (IRAggExpr::Std(input, *ddof), output_name)
                },
                AggExpr::Var(input, ddof) => {
                    let (input, output_name) = to_aexpr_mat_lit!(input)?;
                    (IRAggExpr::Var(input, *ddof), output_name)
                },
            };
            (AExpr::Agg(a_agg), output_name)
        },
        Expr::Ternary {
            predicate,
            truthy,
            falsy,
        } => {
            let (p, _) = to_aexpr_mat_lit!(predicate)?;
            let (t, output_name) = recurse!(truthy)?;
            let (f, _) = recurse!(falsy)?;
            (
                AExpr::Ternary {
                    predicate: p,
                    truthy: t,
                    falsy: f,
                },
                output_name,
            )
        },
        Expr::AnonymousFunction {
            input,
            function,
            options,
            fmt_str,
        } => {
            let input = to_expr_irs(input, ctx)?;
            polars_ensure!(!input.is_empty(), ComputeError: "expression: '{}' didn't get any inputs", fmt_str);
            let output_name = input[0].output_name().clone();

            let fields = input
                .iter()
                .map(|e| e.field(ctx.schema, ctx.arena))
                .collect::<PolarsResult<Vec<_>>>()?;

            let function = function.clone().materialize()?;
            let mut output_field = function.get_field(ctx.user_schema(), &fields)?;
            output_field.dtype = output_field.dtype.materialize_unknown(true)?;
            polars_ensure!(
                output_field.dtype().is_known(),
                InvalidOperation: "could not resolve the output dtype '{:?}' of an anonymous function; set `return_dtype` to a known type",
                output_field.dtype()
            );

            (
                AExpr::AnonymousFunction {
                    input,
                    function: LazySerde::Deserialized(function),
                    options: *options,
                    fmt_str: fmt_str.clone(),
                    output_field: Arc::new(output_field),
                },
                output_name,
            )
        },
        Expr::Function { input, function } => {
            return convert_functions(input, function.clone(), ctx);
        },
        #[cfg(feature = "dynamic_group_by")]
        Expr::Rolling {
            function,
            index_column,
            period,
            offset,
            closed_window,
        } => {
            let (function, output_name) = recurse!(function)?;
            let (index_column, _) = to_aexpr_mat_lit!(index_column)?;
            (
                AExpr::Rolling {
                    function,
                    index_column,
                    period: *period,
                    offset: *offset,
                    closed_window: *closed_window,
                },
                output_name,
            )
        },
        Expr::Over {
            function,
            partition_by,
            order_by,
            mapping,
            may_reorder,
        } => {
            let (function, output_name) = recurse!(function)?;
            let order_by = if let Some((e, options)) = order_by {
                Some((recurse!(e)?.0, *options))
            } else {
                None
            };

            let partition_nodes = partition_by
                .iter()
                .map(|e| Ok(to_aexpr_impl_materialized_lit(e, ctx)?.0))
                .collect::<PolarsResult<_>>()?;

            (
                AExpr::Over {
                    function,
                    partition_by: partition_nodes,
                    order_by,
                    mapping: *mapping,
                    may_reorder: *may_reorder,
                },
                output_name,
            )
        },
        Expr::Slice {
            input,
            offset,
            length,
        } => {
            let (input, output_name) = recurse!(input)?;
            let (offset, _) = to_aexpr_mat_lit!(offset)?;
            let (length, _) = to_aexpr_mat_lit!(length)?;
            (
                AExpr::Slice {
                    input,
                    offset,
                    length,
                },
                output_name,
            )
        },
        #[cfg(feature = "dtype-union")]
        Expr::UnionMatch {
            expr,
            arms,
            default,
        } => {
            return super::union_match::lower_union_match(expr, arms, default.as_deref(), ctx);
        },
        Expr::Eval {
            expr,
            evaluation,
            variant,
        } => {
            let (expr, output_name) = recurse!(expr)?;
            let expr_dtype = ctx.arena.get(expr).to_dtype(&ctx.to_field_ctx())?;
            let element_dtype = variant.element_dtype(&expr_dtype)?;

            let mut evaluation_schema = ctx.schema.clone();
            evaluation_schema.with_column(get_pl_element_name(), element_dtype.clone());
            let evaluation_user_schema = ctx.user_schema.map(|schema| {
                let mut schema = schema.clone();
                schema.with_column(get_pl_element_name(), element_dtype.clone());
                schema
            });
            #[cfg(feature = "dtype-union")]
            let mut union_match_inputs = ctx.union_match_inputs.take();
            #[cfg(feature = "dtype-union")]
            let match_scope = union_match_inputs
                .as_mut()
                .map(|i| i.enter_eval(ctx.with_fields.as_deref(), &mut evaluation_schema));
            let mut evaluation_ctx = ExprToIRContext {
                with_fields: ctx.with_fields.clone(),
                schema: &evaluation_schema,
                user_schema: evaluation_user_schema.as_ref(),
                arena: ctx.arena,
                allow_unknown: ctx.allow_unknown,
                check_column_names: ctx.check_column_names,
                eval_columns: Some(PlIndexMap::new()),
                #[cfg(feature = "dtype-union")]
                union_match_inputs,
            };
            let evaluation = to_aexpr_impl(evaluation, &mut evaluation_ctx);
            let eval_columns = evaluation_ctx.eval_columns.unwrap();
            #[cfg(feature = "dtype-union")]
            {
                ctx.union_match_inputs = evaluation_ctx.union_match_inputs.map(|mut i| {
                    i.leave(match_scope.unwrap());
                    i
                });
            }
            let (evaluation, _) = evaluation?;
            // Read in the context of the `eval`, which may be the evaluation of another.
            let columns = eval_columns
                .into_iter()
                .map(|(name, e)| {
                    let (node, _) = to_aexpr_impl(&e, ctx)?;
                    Ok(ExprIR::new(node, OutputName::Alias(name)))
                })
                .collect::<PolarsResult<Vec<_>>>()?;

            match variant {
                EvalVariant::List | EvalVariant::ListAgg => {},
                EvalVariant::Array { as_list } => {
                    polars_ensure!(
                        *as_list ||
                        matches!(
                            aexpr_projection_height_rec(evaluation, ctx.arena, &mut Default::default(), &mut Default::default()),
                            ExprProjectionHeight::Column
                        ),
                        InvalidOperation: "`array.eval` is not allowed with non-length preserving expressions. Enable `as_list` if you want to output a variable amount of items per row."
                    )
                },
                EvalVariant::ArrayAgg => {},
                EvalVariant::Cumulative { .. } => {
                    polars_ensure!(
                        is_scalar_ae(evaluation, ctx.arena),
                        InvalidOperation: "`cumulative_eval` is not allowed with non-scalar output"
                    )
                },
            }

            (
                AExpr::Eval {
                    expr,
                    evaluation,
                    variant: *variant,
                    columns,
                },
                output_name,
            )
        },
        #[cfg(feature = "dtype-struct")]
        Expr::StructEval {
            expr,
            evaluation,
            variant,
        } => {
            let (expr, output_name) = recurse!(expr)?;
            let expr_dtype = ctx.arena.get(expr).to_dtype(&ctx.to_field_ctx())?;

            let DataType::Struct(fields) = &expr_dtype else {
                polars_bail!(op = variant.to_name(), expr_dtype);
            };

            let struct_fields = fields.clone();
            let mut eval_schema = ctx.schema.clone();
            eval_schema.with_column(get_pl_structfields_name(), expr_dtype.clone());
            let eval_user_schema = ctx.user_schema.map(|schema| {
                let mut schema = schema.clone();
                schema.with_column(get_pl_structfields_name(), expr_dtype.clone());
                schema
            });

            let mut eval_ir = Vec::with_capacity(evaluation.len());

            let mut field_names = PlIndexSet::new();
            // Its `pl.field` is a field of this struct, not one an arm reads.
            #[cfg(feature = "dtype-union")]
            let match_scope = ctx
                .union_match_inputs
                .as_mut()
                .map(|i| i.enter_struct_eval());
            for e in evaluation {
                let mut eval_ctx = ExprToIRContext {
                    with_fields: Some(struct_fields.clone()),
                    arena: ctx.arena,
                    schema: &eval_schema,
                    user_schema: eval_user_schema.as_ref(),
                    allow_unknown: ctx.allow_unknown,
                    check_column_names: ctx.check_column_names,
                    eval_columns: ctx.eval_columns.take(),
                    #[cfg(feature = "dtype-union")]
                    union_match_inputs: ctx.union_match_inputs.take(),
                };
                let exprir = to_expr_ir(e, &mut eval_ctx);
                ctx.eval_columns = eval_ctx.eval_columns;
                #[cfg(feature = "dtype-union")]
                {
                    ctx.union_match_inputs = eval_ctx.union_match_inputs;
                }
                let exprir = exprir?;

                // The evaluated fields are zipped back into the input struct, so they must have a
                // height that can be related to it. `StructField` references are the height of
                // that struct, scalars broadcast, and ranges are checked at runtime; anything
                // else (e.g. `explode`, `filter`, `slice`, `unique`) cannot line up.
                polars_ensure!(
                    !matches!(
                        aexpr_projection_height_rec_with(
                            exprir.node(),
                            ctx.arena,
                            &mut Default::default(),
                            &mut Default::default(),
                            ExprHeightOptions {
                                struct_field: ExprProjectionHeight::Column,
                                structural_unknowns_only: true,
                                ..Default::default()
                            },
                        ),
                        ExprProjectionHeight::Unknown
                    ),
                    InvalidOperation: "`{}` is not allowed with non-length preserving expressions", variant.to_name()
                );

                let field_name = exprir.output_name().clone();
                polars_ensure!(field_names.insert(field_name.clone()),
                    Duplicate: "field with name `{field_name}` has more than one occurrence");
                eval_ir.push(exprir);
            }
            #[cfg(feature = "dtype-union")]
            if let Some(i) = &mut ctx.union_match_inputs {
                i.leave(match_scope.unwrap());
            }

            (
                AExpr::StructEval {
                    expr,
                    evaluation: eval_ir,
                    variant: *variant,
                },
                output_name,
            )
        },
        Expr::Len => (AExpr::Len, get_len_name()),
        Expr::KeepName(expr) => {
            let (expr, _) = to_aexpr_impl(expr, ctx)?;
            #[cfg(feature = "dtype-union")]
            let in_union_match = ctx.union_match_inputs.is_some();
            let name = ArenaExprIter::iter(ctx.arena, expr).find_map(|e| match e.1 {
                // An `eval` in an arm of a `union.match` holds its columns under internal names.
                #[cfg(feature = "dtype-union")]
                AExpr::EvalColumn(name) if in_union_match => {
                    UnionMatchCapture::column_of_local_name(name).map(PlSmallStr::from_str)
                },
                AExpr::Column(name) | AExpr::EvalColumn(name) => Some(name.clone()),
                #[cfg(feature = "dtype-union")]
                AExpr::UnionMatchInput(UnionMatchCapture::Column(name)) => Some(name.clone()),
                _ => None,
            });
            let Some(name) = name else {
                polars_bail!(
                    InvalidOperation:
                    "`name.keep_name` expected at least one column name"
                );
            };
            return Ok((expr, name));
        },
        Expr::DataTypeFunction(f) => {
            super::datatype_fn_to_ir::datatype_fn_to_aexpr(f.clone(), ctx)?
        },
        Expr::RenameAlias { expr, function } => {
            let (expr, name) = to_aexpr_impl(expr, ctx)?;
            let name = function.call(&name)?;
            return Ok((expr, name));
        },
        // Normally resolved during expression expansion,
        // but some paths (e.g. `Expr::to_field`) convert without expanding.
        Expr::PipeWithDtype { input, callback } => {
            let mut dtypes = Vec::with_capacity(input.len());
            for e in input.iter() {
                let (node, _) = recurse!(e)?;
                let dtype = ctx
                    .arena
                    .get(node)
                    .to_dtype(&ctx.to_field_ctx())
                    .context("'pipe_with_dtype' failed to resolve its input dtype")?;
                dtypes.push(dtype);
            }
            return recurse!(&callback.call((input.clone(), dtypes))?);
        },
        #[cfg(feature = "dtype-struct")]
        Expr::Field(name) => {
            assert_eq!(
                name.len(),
                1,
                "should have been handled in expression expansion"
            );
            let name = &name[0];

            let Some(with_fields) = &ctx.with_fields else {
                polars_bail!(InvalidOperation: "`pl.field()` called outside of struct context");
            };

            if !with_fields.contains(name) {
                polars_bail!(
                    InvalidOperation: "field `{name}` does not exist on struct with fields {:?}",
                    with_fields.iter_names_cloned().collect::<Vec<_>>().as_slice()
                );
            }

            #[cfg(feature = "dtype-union")]
            if let Some(inputs) = &mut ctx.union_match_inputs {
                if let Some(input) = inputs.field(name) {
                    return Ok((ctx.arena.add(input), name.clone()));
                }
                if let Some(column) = inputs.eval_field(name) {
                    let eval_columns = ctx.eval_columns.as_mut().unwrap();
                    eval_columns
                        .entry(column.clone())
                        .or_insert_with(|| expr.clone());
                    return Ok((ctx.arena.add(AExpr::EvalColumn(column)), name.clone()));
                }
            }
            (AExpr::StructField(name.clone()), name.clone())
        },

        e @ Expr::SubPlan { .. } | e @ Expr::Selector(_) => {
            polars_bail!(InvalidOperation: "'Expr: {}' not allowed in this context/location", e)
        },
        // Should never go from IR -> DSL -> IR
        Expr::Display {
            inputs: _,
            fmt_str: _,
        } => {
            unreachable!()
        },
    };
    Ok((ctx.arena.add(v), output_name))
}
