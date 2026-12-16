#[cfg(feature = "dtype-decimal")]
use polars_compute::decimal::DEC128_MAX_PREC;
use polars_core::series::arithmetic::NumericListOp;
use polars_utils::format_pl_smallstr;
use recursive::recursive;

use super::*;
use crate::constants::{
    POLARS_ELEMENT, POLARS_STRUCTFIELDS, get_literal_name, get_pl_element_name,
    get_pl_structfields_name,
};

fn validate_expr(node: Node, ctx: &ToFieldContext) -> PolarsResult<()> {
    ctx.arena.get(node).to_field_impl(ctx).map(|_| ())
}

#[derive(Debug)]
pub struct ToFieldContext<'a> {
    arena: &'a Arena<AExpr>,
    schema: &'a Schema,
}

impl<'a> ToFieldContext<'a> {
    pub fn new(arena: &'a Arena<AExpr>, schema: &'a Schema) -> Self {
        Self { arena, schema }
    }
}

impl AExpr {
    pub fn to_dtype(&self, ctx: &ToFieldContext<'_>) -> PolarsResult<DataType> {
        self.to_field(ctx).map(|f| f.dtype)
    }

    /// Get Field result of the expression. The schema is the input data. The result will
    /// not be coerced (also known as auto-implode): this is the responsibility of the caller.
    pub fn to_field(&self, ctx: &ToFieldContext<'_>) -> PolarsResult<Field> {
        self.to_field_impl(ctx)
    }

    /// Get Field result of the expression. The schema is the input data.
    ///
    /// This is taken as `&mut bool` as for some expressions this is determined by the upper node
    /// (e.g. `alias`, `cast`).
    pub fn to_field_impl(&self, ctx: &ToFieldContext) -> PolarsResult<Field> {
        self.to_field_impl_inner(ctx).map_err(|e| {
            let expr = ExprIRDisplay::display_aexpr(self, ctx.arena).to_string();
            e.with_expr_context(expr.into())
        })
    }

    #[recursive]
    fn to_field_impl_inner(&self, ctx: &ToFieldContext) -> PolarsResult<Field> {
        use AExpr::*;
        use DataType::*;
        match self {
            Element => ctx
                .schema
                .get_field(POLARS_ELEMENT)
                .ok_or_else(|| polars_err!(invalid_element_use)),

            Len => Ok(Field::new(PlSmallStr::from_static(LEN), IDX_DTYPE)),
            #[cfg(feature = "dynamic_group_by")]
            Rolling { function, .. } => {
                let e = ctx.arena.get(*function);
                let mut field = e.to_field_impl(ctx)?;
                // Implicit implode
                if !is_scalar_ae(*function, ctx.arena) {
                    field.dtype = field.dtype.implode();
                }
                Ok(field)
            },
            Over {
                function,
                partition_by,
                order_by,
                mapping,
                may_reorder: _,
            } => {
                for node in partition_by {
                    validate_expr(*node, ctx)?;
                }
                if let Some((node, _)) = order_by {
                    validate_expr(*node, ctx)?;
                }

                let e = ctx.arena.get(*function);
                let mut field = e.to_field_impl(ctx)?;

                if matches!(mapping, WindowMapping::Join) && !is_scalar_ae(*function, ctx.arena) {
                    field.dtype = field.dtype.implode();
                }

                Ok(field)
            },
            Explode { expr, .. } => {
                let field = ctx.arena.get(*expr).to_field_impl(ctx)?;
                let field = match field.dtype() {
                    List(inner) => Field::new(field.name().clone(), *inner.clone()),
                    #[cfg(feature = "dtype-array")]
                    Array(inner, ..) => Field::new(field.name().clone(), *inner.clone()),
                    _ => field,
                };

                Ok(field)
            },
            Column(name) | EvalColumn(name) => ctx
                .schema
                .get_field(name)
                .ok_or_else(|| ctx.schema.column_not_found_err(name)),
            #[cfg(feature = "dtype-union")]
            UnionMatchInput(input) => match input {
                UnionMatchCapture::Column(name) => ctx
                    .schema
                    .get(&input.local_name())
                    .map(|dtype| Field::new(name.clone(), dtype.clone()))
                    .ok_or_else(|| ctx.schema.column_not_found_err(name)),
                #[cfg(feature = "dtype-struct")]
                UnionMatchCapture::Field(name) => StructField(name.clone()).to_field_impl(ctx),
                #[cfg(not(feature = "dtype-struct"))]
                UnionMatchCapture::Field(_) => Err(polars_err!(invalid_field_use)),
                UnionMatchCapture::Element => Element.to_field_impl(ctx),
            },
            #[cfg(feature = "dtype-struct")]
            StructField(name) => {
                let struct_field = ctx
                    .schema
                    .get_field(POLARS_STRUCTFIELDS)
                    .ok_or_else(|| polars_err!(invalid_field_use))?;
                let DataType::Struct(fields) = struct_field.dtype() else {
                    return Err(polars_err!(
                        InvalidOperation: "expected `Struct` dtype for `with_fields` Expr, got `{}`", 
                        struct_field.dtype()));
                };
                fields
                    .get_field(name)
                    .ok_or_else(|| PolarsError::StructFieldNotFound(name.to_string().into()))
            },
            Literal(sv) => Ok(match sv {
                LiteralValue::Series(s) => s.field().into_owned(),
                _ => Field::new(sv.output_column_name(), sv.get_datatype()),
            }),
            BinaryExpr { left, right, op } => {
                use DataType::*;

                let field = match op {
                    Operator::Lt
                    | Operator::Gt
                    | Operator::Eq
                    | Operator::NotEq
                    | Operator::LogicalAnd
                    | Operator::LtEq
                    | Operator::GtEq
                    | Operator::NotEqValidity
                    | Operator::EqValidity
                    | Operator::LogicalOr => {
                        let out_field;
                        let out_name = {
                            out_field = ctx.arena.get(*left).to_field_impl(ctx)?;
                            out_field.name()
                        };
                        Field::new(out_name.clone(), Boolean)
                    },
                    Operator::TrueDivide => get_truediv_field(*left, *right, ctx)?,
                    _ => get_arithmetic_field(*left, *right, *op, ctx)?,
                };

                Ok(field)
            },
            Sort { expr, .. } => ctx.arena.get(*expr).to_field_impl(ctx),
            Gather { expr, idx, .. } => {
                validate_expr(*idx, ctx)?;
                ctx.arena.get(*expr).to_field_impl(ctx)
            },
            SortBy { expr, .. } => ctx.arena.get(*expr).to_field_impl(ctx),
            Filter { input, by } => {
                validate_expr(*by, ctx)?;
                ctx.arena.get(*input).to_field_impl(ctx)
            },
            Agg(agg) => {
                use IRAggExpr::*;
                match agg {
                    Max { input: expr, .. } | Min { input: expr, .. } => {
                        let field = ctx.arena.get(*expr).to_field_impl(ctx)?;
                        let op = if matches!(agg, Min { .. }) {
                            "min"
                        } else {
                            "max"
                        };
                        polars_ensure!(
                            !field.dtype().is_object(),
                            InvalidOperation: "`{op}` operation not supported for dtype `{}`",
                            field.dtype()
                        );
                        Ok(field)
                    },
                    First(expr) | FirstNonNull(expr) | Last(expr) | LastNonNull(expr) => {
                        ctx.arena.get(*expr).to_field_impl(ctx)
                    },
                    Item { input: expr, .. } => ctx.arena.get(*expr).to_field_impl(ctx),
                    Sum { input: expr, .. } => {
                        let mut field = ctx.arena.get(*expr).to_field_impl(ctx)?;
                        let dt = field.dtype();
                        polars_ensure!(
                            dt.is_primitive_numeric()
                                || dt.is_decimal()
                                || matches!(dt, Boolean | Duration(_) | Null | Unknown(_)),
                            InvalidOperation: "`sum` operation not supported for dtype `{dt}`"
                        );
                        field.set_dtype(sum_output_dtype(dt));
                        Ok(field)
                    },
                    Median(expr) | Mean(expr) | Std(expr, _) | Var(expr, _) => {
                        let (op, allow_temporal) = match agg {
                            Median(_) => ("median", true),
                            Mean(_) => ("mean", true),
                            Std(..) => ("std", false),
                            Var(..) => ("var", false),
                            _ => unreachable!(),
                        };
                        let field = [ctx.arena.get(*expr).to_field_impl(ctx)?];
                        let mapper = FieldsMapper::new(&field);
                        mapper.ensure_moment_input(op, allow_temporal)?;
                        mapper.moment_dtype()
                    },
                    Implode {
                        input,
                        maintain_order: _,
                    } => {
                        let mut field = ctx.arena.get(*input).to_field_impl(ctx)?;
                        polars_ensure!(
                            !field.dtype().is_object(),
                            InvalidOperation: "cannot implode 'object' dtype; nested objects are not supported"
                        );
                        field.set_dtype(DataType::List(field.dtype().clone().into()));
                        Ok(field)
                    },
                    NUnique(expr) => {
                        let mut field = ctx.arena.get(*expr).to_field_impl(ctx)?;
                        field.set_dtype(IDX_DTYPE);
                        Ok(field)
                    },
                    Count { input, .. } => {
                        let mut field = ctx.arena.get(*input).to_field_impl(ctx)?;
                        field.set_dtype(IDX_DTYPE);
                        Ok(field)
                    },
                }
            },
            Cast { expr, dtype, .. } => {
                let field = ctx.arena.get(*expr).to_field_impl(ctx)?;
                field.dtype().ensure_union_cast(dtype)?;
                Ok(Field::new(field.name().clone(), dtype.clone()))
            },
            Ternary { truthy, falsy, .. } => {
                // During aggregation:
                // left: col(foo):              list<T>         nesting: 1
                // right; col(foo).first():     T               nesting: 0
                // col(foo) + col(foo).first() will have nesting 1 as we still maintain the groups list.
                let truthy_ae = ctx.arena.get(*truthy);
                let falsy_ae = ctx.arena.get(*falsy);
                let mut truthy = truthy_ae.to_field_impl(ctx)?;
                let falsy = falsy_ae.to_field_impl(ctx)?;

                let st = if let DataType::Null = *truthy.dtype() {
                    falsy.dtype().clone()
                } else {
                    let st = try_get_supertype(truthy.dtype(), falsy.dtype())?;
                    // Must match the output dtype chosen by type coercion.
                    crate::plans::conversion::type_coercion::modify_supertype(
                        st,
                        truthy_ae,
                        falsy_ae,
                        truthy.dtype(),
                        falsy.dtype(),
                    )
                };

                truthy.set_dtype(st);
                Ok(truthy)
            },
            AnonymousFunction { output_field, .. } => Ok(output_field.as_ref().clone()),
            AnonymousAgg {
                input,
                function,
                fmt_str,
                ..
            } => {
                let fields = func_args_to_fields(input, ctx)?;
                polars_ensure!(!fields.is_empty(), ComputeError: "expression: '{}' didn't get any inputs", fmt_str);
                let function = function.clone().materialize()?;
                let out = function.get_field(ctx.schema, &fields)?;
                Ok(out)
            },
            #[cfg(feature = "dtype-union")]
            UnionMatch {
                expr,
                names,
                arms,
                default,
                inputs,
            } => {
                let field = ctx.arena.get(*expr).to_field_impl(ctx)?;
                let DataType::Union(fields) = field.dtype() else {
                    polars_bail!(InvalidOperation: "`union.match` requires a Union dtype, got `{}`", field.dtype());
                };
                let match_schema = union_match_schema(inputs, ctx.schema, ctx.arena)?;
                let mut dtypes = Vec::with_capacity(arms.len() + 1);
                for (name, arm) in names.iter().zip(arms) {
                    let arm_schema = union_arm_schema(&match_schema, fields, name)?;
                    let dt = ctx
                        .arena
                        .get(*arm)
                        .to_field_impl(&ToFieldContext::new(ctx.arena, &arm_schema))?
                        .dtype;
                    dtypes.push((format!("variant `{name}`"), dt));
                }
                if let Some(default) = default {
                    let dt = ctx
                        .arena
                        .get(*default)
                        .to_field_impl(&ToFieldContext::new(ctx.arena, &match_schema))?
                        .dtype;
                    dtypes.push(("`default`".to_string(), dt));
                }
                Ok(Field::new(field.name, union_match_dtype(&dtypes)?))
            },
            Eval {
                expr,
                evaluation,
                variant,
                columns,
            } => {
                let field = ctx.arena.get(*expr).to_field_impl(ctx)?;

                let element_dtype = variant.element_dtype(field.dtype())?;
                let evaluation_schema = eval_schema(columns, element_dtype, ctx.schema, ctx.arena)?;
                let mut output_field = ctx
                    .arena
                    .get(*evaluation)
                    .to_field_impl(&ToFieldContext::new(ctx.arena, &evaluation_schema))?;
                output_field.dtype = output_field.dtype.materialize_unknown(false)?;
                let eval_is_scalar = is_scalar_ae(*evaluation, ctx.arena);

                output_field.dtype =
                    variant.output_dtype(field.dtype(), output_field.dtype, eval_is_scalar)?;
                output_field.name = field.name;

                Ok(output_field)
            },
            #[cfg(feature = "dtype-struct")]
            StructEval {
                expr,
                evaluation,
                variant,
            } => {
                let struct_field = ctx.arena.get(*expr).to_field_impl(ctx)?;
                let mut evaluation_schema = ctx.schema.clone();
                evaluation_schema
                    .with_column(get_pl_structfields_name(), struct_field.dtype().clone());

                let eval_fields = func_args_to_fields(
                    evaluation,
                    &ToFieldContext::new(ctx.arena, &evaluation_schema),
                )?;

                let DataType::Struct(expr_fields) = struct_field.dtype() else {
                    let dt = struct_field.dtype();
                    polars_bail!(op = variant.to_name(), got = dt, expected = "Struct")
                };

                let dtype = match variant {
                    // Merge the evaluation fields into the fields of the input Struct.
                    StructEvalVariant::WithFields => {
                        let mut fields_map =
                            PlIndexMap::with_capacity(expr_fields.len() + eval_fields.len());
                        for field in expr_fields.iter_field_refs() {
                            fields_map.insert(field.name(), field.dtype());
                        }
                        for field in &eval_fields {
                            fields_map.insert(field.name(), field.dtype());
                        }
                        DataType::new_struct(
                            fields_map
                                .iter()
                                .map(|(&name, &dtype)| Field::new(name.clone(), dtype.clone())),
                        )
                    },
                    // Drop the fields of the input Struct that are not selected.
                    StructEvalVariant::Select => DataType::try_new_struct(eval_fields)?,
                };

                let mut out = struct_field.clone();
                out.set_dtype(dtype);
                Ok(out)
            },
            Function {
                function,
                input,
                options: _,
            } => {
                #[cfg(feature = "strings")]
                {
                    if input.is_empty()
                        && matches!(
                            &function,
                            IRFunctionExpr::StringExpr(IRStringFunction::Format { .. })
                        )
                    {
                        return Ok(Field::new(get_literal_name(), DataType::String));
                    }
                }

                let fields = func_args_to_fields(input, ctx)?;
                polars_ensure!(!fields.is_empty(), ComputeError: "expression: '{}' didn't get any inputs", function);

                #[cfg(feature = "dtype-array")]
                if let IRFunctionExpr::ArrayExpr(IRArrayFunction::Get(false)) = function
                    && let DataType::Array(_, width) = fields[0].dtype()
                    && let AExpr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(index))) =
                        ctx.arena.get(input[1].node())
                {
                    polars_ensure!(*index < *width as i128 && *index >= -(*width as i128),
                        OutOfBounds: "get index {index:?} is out of bounds for array of width {width:?}"
                    )
                }

                let out = function.get_field(&fields)?;

                Ok(out)
            },
            Slice {
                input,
                offset,
                length,
            } => {
                validate_expr(*offset, ctx)?;
                validate_expr(*length, ctx)?;

                ctx.arena.get(*input).to_field_impl(ctx)
            },
        }
    }

    pub fn to_name(&self, expr_arena: &Arena<AExpr>) -> PlSmallStr {
        use AExpr::*;
        use IRAggExpr::*;
        match self {
            Element => PlSmallStr::EMPTY,
            Len => crate::constants::get_len_name(),
            #[cfg(feature = "dynamic_group_by")]
            Rolling {
                function,
                index_column: _,
                period: _,
                offset: _,
                closed_window: _,
            } => expr_arena.get(*function).to_name(expr_arena),
            Over {
                function: expr,
                partition_by: _,
                order_by: _,
                mapping: _,
                may_reorder: _,
            }
            | BinaryExpr { left: expr, .. }
            | Explode { expr, .. }
            | Sort { expr, .. }
            | Gather { expr, .. }
            | SortBy { expr, .. }
            | Filter { input: expr, .. }
            | Cast { expr, .. }
            | Ternary { truthy: expr, .. }
            | Eval { expr, .. }
            | Slice { input: expr, .. }
            | Agg(Min { input: expr, .. })
            | Agg(Max { input: expr, .. })
            | Agg(First(expr))
            | Agg(FirstNonNull(expr))
            | Agg(Last(expr))
            | Agg(LastNonNull(expr))
            | Agg(Item { input: expr, .. })
            | Agg(Sum { input: expr, .. })
            | Agg(Median(expr))
            | Agg(Mean(expr))
            | Agg(Implode { input: expr, .. })
            | Agg(Std(expr, _))
            | Agg(Var(expr, _))
            | Agg(NUnique(expr))
            | Agg(Count { input: expr, .. }) => expr_arena.get(*expr).to_name(expr_arena),
            AnonymousFunction { input, fmt_str, .. } | AnonymousAgg { input, fmt_str, .. } => {
                if input.is_empty() {
                    fmt_str.as_ref().clone()
                } else {
                    input[0].output_name().clone()
                }
            },
            #[cfg(feature = "dtype-struct")]
            StructEval { expr, .. } => expr_arena.get(*expr).to_name(expr_arena),
            #[cfg(feature = "dtype-union")]
            UnionMatch { expr, .. } => expr_arena.get(*expr).to_name(expr_arena),
            Function {
                input, function, ..
            } => match function.output_name().and_then(|v| v.into_inner()) {
                Some(name) => name,
                None if input.is_empty() => format_pl_smallstr!("{}", &function),
                None => input[0].output_name().clone(),
            },
            Column(name) | EvalColumn(name) => name.clone(),
            #[cfg(feature = "dtype-union")]
            UnionMatchInput(input) => match input {
                UnionMatchCapture::Column(name) | UnionMatchCapture::Field(name) => name.clone(),
                UnionMatchCapture::Element => PlSmallStr::EMPTY,
            },
            #[cfg(feature = "dtype-struct")]
            StructField(name) => name.clone(),
            Literal(lv) => lv.output_column_name().clone(),
        }
    }
}

/// The schema that the `evaluation` of an `Eval` is resolved against: `schema` with the outputs
/// of its `columns` and the element.
pub fn eval_schema(
    columns: &[ExprIR],
    element_dtype: &DataType,
    schema: &Schema,
    arena: &Arena<AExpr>,
) -> PolarsResult<Schema> {
    let mut out = schema.clone();
    for field in func_args_to_fields(columns, &ToFieldContext::new(arena, schema))? {
        out.with_column(field.name, field.dtype);
    }
    out.with_column(get_pl_element_name(), element_dtype.clone());
    Ok(out)
}

/// The schema that the `default` of a `union.match` is resolved against, which holds its
/// `inputs` only, under their [`UnionMatchCapture::local_name`].
#[cfg(feature = "dtype-union")]
pub fn union_match_schema(
    inputs: &[(UnionMatchCapture, Node)],
    schema: &Schema,
    arena: &Arena<AExpr>,
) -> PolarsResult<Schema> {
    let ctx = ToFieldContext::new(arena, schema);
    let mut out = Schema::with_capacity(inputs.len() + 1);
    let mut fields = Schema::default();
    for (capture, node) in inputs {
        let dtype = arena.get(*node).to_dtype(&ctx)?;
        match capture {
            UnionMatchCapture::Field(name) => fields.with_column(name.clone(), dtype),
            capture => out.with_column(capture.local_name(), dtype),
        };
    }
    #[cfg(feature = "dtype-struct")]
    if !fields.is_empty() {
        out.with_column(
            get_pl_structfields_name(),
            DataType::Struct(Arc::new(fields)),
        );
    }
    Ok(out)
}

/// The schema that the arm for the variant `name` of a `union.match` is resolved against:
/// `schema`, that of its `default`, with the variant as the element.
#[cfg(feature = "dtype-union")]
pub fn union_arm_schema(schema: &Schema, fields: &UnionFields, name: &str) -> PolarsResult<Schema> {
    let mut out = schema.clone();
    let variant = fields.variant(fields.try_index_of(name)?).dtype().clone();
    out.with_column(get_pl_element_name(), variant);
    Ok(out)
}

/// The output dtype of `union.match`, from a label and the dtype of each arm and the default.
#[cfg(feature = "dtype-union")]
fn union_match_dtype(branches: &[(String, DataType)]) -> PolarsResult<DataType> {
    let mut dtype = DataType::Null;
    for (i, b) in branches.iter().enumerate() {
        let Some(common) = union_match_common_dtype(&dtype, &b.1) else {
            let earlier = &branches[..i];
            let (a, a_dt) = earlier
                .iter()
                .find(|a| union_match_common_dtype(&a.1, &b.1).is_none())
                .unwrap_or(&earlier[0]);
            polars_bail!(
                SchemaMismatch: "the arms of `union.match` must have the same dtype, \
                but the arm for {a} gives `{a_dt}` and the arm for {} gives `{}`", b.0, b.1
            );
        };
        dtype = common;
    }
    dtype.materialize_unknown(false)
}

/// The dtype that two arms of `union.match` both take: they must be equal, except that `Null`
/// takes the other dtype and a dynamic literal one of its kind, also in a list, array or struct.
#[cfg(feature = "dtype-union")]
fn union_match_common_dtype(a: &DataType, b: &DataType) -> Option<DataType> {
    use DataType as D;
    Some(match (a, b) {
        (D::Null, dt) | (dt, D::Null) => dt.clone(),
        (D::Unknown(_), D::Unknown(_)) => polars_core::utils::get_supertype(a, b)?,
        (lit @ D::Unknown(_), dt) | (dt, lit @ D::Unknown(_)) => {
            union_literal_fits(lit, dt).then(|| dt.clone())?
        },
        (D::List(a), D::List(b)) => D::List(Box::new(union_match_common_dtype(a, b)?)),
        #[cfg(feature = "dtype-array")]
        (D::Array(a, a_width), D::Array(b, b_width)) if a_width == b_width => {
            D::Array(Box::new(union_match_common_dtype(a, b)?), *a_width)
        },
        #[cfg(feature = "dtype-struct")]
        (D::Struct(a), D::Struct(b)) if a.len() == b.len() => {
            let fields = a
                .iter()
                .zip(b.iter())
                .map(|((a_name, a), (b_name, b))| {
                    let dtype = (a_name == b_name).then(|| union_match_common_dtype(a, b))??;
                    Some(Field::new(a_name.clone(), dtype))
                })
                .collect::<Option<Vec<_>>>()?;
            D::Struct(Arc::new(Schema::from_iter(fields)))
        },
        _ => (a == b).then(|| a.clone())?,
    })
}

fn func_args_to_fields(input: &[ExprIR], ctx: &ToFieldContext) -> PolarsResult<Vec<Field>> {
    input
        .iter()
        .map(|e| {
            ctx.arena.get(e.node()).to_field_impl(ctx).map(|mut field| {
                field.name = e.output_name().clone();
                field
            })
        })
        .collect()
}

#[cfg(feature = "dtype-struct")]
pub(crate) fn get_struct_numeric_dtype(
    fields: &Schema,
    numeric: &DataType,
    op: Operator,
) -> PolarsResult<DataType> {
    fields
        .try_map_values(|field| {
            let dtype = match field.dtype() {
                DataType::Struct(fields) => get_struct_numeric_dtype(fields, numeric, op)?,
                DataType::Duration(_) if op == Operator::Multiply => field.dtype().clone(),
                dtype if dtype.is_list() || dtype.is_array() => {
                    let mut leaf = dtype;
                    while (dtype.is_list() && leaf.is_list())
                        || (dtype.is_array() && leaf.is_array())
                    {
                        leaf = leaf.inner_dtype().unwrap();
                    }
                    polars_ensure!(
                        leaf.is_supported_list_arithmetic_input(),
                        InvalidOperation:
                        "cannot {op} a struct with non-numeric field: (field: {}, dtype: {})",
                        field.name, dtype,
                    );
                    let list_op = match op {
                        Operator::Plus => NumericListOp::add(),
                        Operator::Minus => NumericListOp::sub(),
                        Operator::Multiply => NumericListOp::mul(),
                        Operator::TrueDivide | Operator::RustDivide => NumericListOp::div(),
                        Operator::FloorDivide => NumericListOp::floor_div(),
                        Operator::TruncDivide => NumericListOp::trunc_div(),
                        Operator::Modulus => NumericListOp::rem(),
                        _ => unreachable!(),
                    };
                    // List coercion narrows literals before the kernel resolves its supertype.
                    let numeric = if numeric.is_unknown() {
                        let narrowed = list_op.try_get_leaf_supertype(leaf, numeric)?;
                        if narrowed.is_unknown() {
                            numeric.clone().materialize_unknown(false)?
                        } else {
                            narrowed
                        }
                    } else {
                        numeric.clone()
                    };
                    dtype.cast_leaf(list_op.try_get_leaf_supertype(leaf, &numeric)?)
                },
                dtype if dtype.is_numeric() || dtype.is_null() || dtype.is_bool() => {
                    let numeric = if dtype.is_bool() {
                        numeric.clone().materialize_unknown(false)?
                    } else {
                        numeric.clone()
                    };
                    let dtype = dtype.cast_leaf(
                        try_get_supertype(dtype.leaf_dtype(), numeric.leaf_dtype())?
                            .materialize_unknown(false)?,
                    );
                    if op == Operator::TrueDivide {
                        get_truediv_dtype(&dtype, &dtype)?
                    } else {
                        dtype
                    }
                },
                dtype => polars_bail!(
                    InvalidOperation:
                    "cannot {op} a struct with non-numeric field: (field: {}, dtype: {})",
                    field.name,
                    dtype,
                ),
            };
            Ok(dtype)
        })
        .map(|fields| DataType::Struct(fields.into()))
}

#[allow(clippy::too_many_arguments)]
fn get_arithmetic_field(
    left: Node,
    right: Node,
    op: Operator,
    ctx: &ToFieldContext,
) -> PolarsResult<Field> {
    use DataType::*;

    let left_ae = ctx.arena.get(left);
    let right_ae = ctx.arena.get(right);

    // don't traverse tree until strictly needed. Can have terrible performance.
    // # 3210

    // take the left field as a whole.
    // don't take dtype and name separate as that splits the tree every node
    // leading to quadratic behavior. # 4736
    //
    // further right_type is only determined when needed.
    let mut left_field = left_ae.to_field_impl(ctx)?;
    let right_field = right_ae.to_field_impl(ctx)?;
    #[cfg(feature = "dtype-struct")]
    if let (DataType::Struct(fields), numeric) | (numeric, DataType::Struct(fields)) =
        (&left_field.dtype, &right_field.dtype)
        && numeric.is_primitive_numeric()
        && op.is_arithmetic()
    {
        left_field.set_dtype(get_struct_numeric_dtype(fields, numeric, op)?);
        return Ok(left_field);
    }

    let super_type = match op {
        Operator::Minus => {
            match (&left_field.dtype, &right_field.dtype) {
                #[cfg(feature = "dtype-struct")]
                (Struct(_), Struct(_)) => {
                    return Ok(left_field);
                },
                // This matches the engine output. TODO: revisit pending resolution of GH issue #23797
                #[cfg(feature = "dtype-struct")]
                (Struct(_), r) if r.is_numeric() => {
                    return Ok(left_field);
                },
                (Duration(_), Datetime(_, _))
                | (Datetime(_, _), Duration(_))
                | (Duration(_), Date)
                | (Date, Duration(_))
                | (Duration(_), Time)
                | (Time, Duration(_)) => try_get_supertype(left_field.dtype(), &right_field.dtype)?,
                (Datetime(tu, _), Date) | (Date, Datetime(tu, _)) => Duration(*tu),
                // T - T != T if T is a datetime / date
                (Datetime(tul, _), Datetime(tur, _)) => Duration(get_time_units(tul, tur)),
                (_, Datetime(_, _)) | (Datetime(_, _), _) => {
                    polars_bail!(InvalidOperation: "{} not allowed on {} and {}", op, left_field.dtype, right_field.dtype)
                },
                (Date, Date) => Duration(TimeUnit::Microseconds),
                (_, Date) | (Date, _) => {
                    polars_bail!(InvalidOperation: "{} not allowed on {} and {}", op, left_field.dtype, right_field.dtype)
                },
                (Duration(tul), Duration(tur)) => Duration(get_time_units(tul, tur)),
                (_, Duration(_)) | (Duration(_), _) => {
                    polars_bail!(InvalidOperation: "{} not allowed on {} and {}", op, left_field.dtype, right_field.dtype)
                },
                (Time, Time) => Duration(TimeUnit::Nanoseconds),
                (_, Time) | (Time, _) => {
                    polars_bail!(InvalidOperation: "{} not allowed on {} and {}", op, left_field.dtype, right_field.dtype)
                },
                (l @ List(a), r @ List(b))
                    if ![a, b]
                        .into_iter()
                        .all(|x| x.is_supported_list_arithmetic_input()) =>
                {
                    polars_bail!(
                        InvalidOperation:
                        "cannot {} two list columns with non-numeric inner types: (left: {}, right: {})",
                        "sub", l, r,
                    )
                },
                (list_dtype @ List(_), other_dtype) | (other_dtype, list_dtype @ List(_)) => {
                    // TODO: This should not use `try_get_supertype()`! It should instead recursively use the enclosing match block.
                    // Otherwise we will silently permit addition operations between logical types (see above).
                    // This currently doesn't cause any problems because the list arithmetic implementation checks and raises errors
                    // if the leaf types aren't numeric, but it means we don't raise an error until execution and the DSL schema
                    // may be incorrect.
                    list_dtype.cast_leaf(NumericListOp::sub().try_get_leaf_supertype(
                        list_dtype.leaf_dtype(),
                        other_dtype.leaf_dtype(),
                    )?)
                },
                #[cfg(feature = "dtype-array")]
                (list_dtype @ Array(..), other_dtype) | (other_dtype, list_dtype @ Array(..)) => {
                    list_dtype.cast_leaf(try_get_supertype(
                        list_dtype.leaf_dtype(),
                        other_dtype.leaf_dtype(),
                    )?)
                },
                #[cfg(feature = "dtype-decimal")]
                (Decimal(_, scale), dtype) | (dtype, Decimal(_, scale)) if dtype.is_integer() => {
                    Decimal(DEC128_MAX_PREC, *scale)
                },
                #[cfg(feature = "dtype-decimal")]
                (Decimal(_, scale_left), Decimal(_, scale_right)) => {
                    Decimal(DEC128_MAX_PREC, *scale_left.max(scale_right))
                },
                (left, right) => try_get_supertype(left, right)?,
            }
        },
        Operator::Plus => {
            match (&left_field.dtype, &right_field.dtype) {
                #[cfg(feature = "dtype-struct")]
                (Struct(_), Struct(_)) => {
                    return Ok(left_field);
                },
                // This matches the engine output. TODO: revisit pending resolution of GH issue #23797
                #[cfg(feature = "dtype-struct")]
                (Struct(_), r) if r.is_numeric() => {
                    return Ok(left_field);
                },
                (Duration(_), Datetime(_, _))
                | (Datetime(_, _), Duration(_))
                | (Duration(_), Date)
                | (Date, Duration(_))
                | (Duration(_), Time)
                | (Time, Duration(_)) => try_get_supertype(left_field.dtype(), &right_field.dtype)?,
                (_, Datetime(_, _))
                | (Datetime(_, _), _)
                | (_, Date)
                | (Date, _)
                | (Time, _)
                | (_, Time) => {
                    polars_bail!(InvalidOperation: "{} not allowed on {} and {}", op, left_field.dtype, right_field.dtype)
                },
                (Duration(tul), Duration(tur)) => Duration(get_time_units(tul, tur)),
                (_, Duration(_)) | (Duration(_), _) => {
                    polars_bail!(InvalidOperation: "{} not allowed on {} and {}", op, left_field.dtype, right_field.dtype)
                },
                (Boolean, Boolean) => IDX_DTYPE,
                (l @ List(a), r @ List(b))
                    if ![a, b]
                        .into_iter()
                        .all(|x| x.is_supported_list_arithmetic_input()) =>
                {
                    polars_bail!(
                        InvalidOperation:
                        "cannot {} two list columns with non-numeric inner types: (left: {}, right: {})",
                        "add", l, r,
                    )
                },
                (list_dtype @ List(_), other_dtype) | (other_dtype, list_dtype @ List(_)) => {
                    list_dtype.cast_leaf(NumericListOp::add().try_get_leaf_supertype(
                        list_dtype.leaf_dtype(),
                        other_dtype.leaf_dtype(),
                    )?)
                },
                #[cfg(feature = "dtype-array")]
                (list_dtype @ Array(..), other_dtype) | (other_dtype, list_dtype @ Array(..)) => {
                    list_dtype.cast_leaf(try_get_supertype(
                        list_dtype.leaf_dtype(),
                        other_dtype.leaf_dtype(),
                    )?)
                },
                #[cfg(feature = "dtype-decimal")]
                (Decimal(_, scale), dtype) | (dtype, Decimal(_, scale)) if dtype.is_integer() => {
                    Decimal(DEC128_MAX_PREC, *scale)
                },
                #[cfg(feature = "dtype-decimal")]
                (Decimal(_, scale_left), Decimal(_, scale_right)) => {
                    Decimal(DEC128_MAX_PREC, *scale_left.max(scale_right))
                },
                (left, right) => try_get_supertype(left, right)?,
            }
        },
        op @ (Operator::Or | Operator::And | Operator::Xor)
            if (left_field.dtype.is_bool() ^ right_field.dtype.is_bool())
                && (left_field.dtype.is_numeric() ^ right_field.dtype.is_numeric()) =>
        {
            polars_bail!(
                ComputeError:
                "{op} on {:?} and {:?} is not supported\n\
                Hint: cast the Boolean to {:?} using pl.Expr.cast().",
                left_field.dtype,
                right_field.dtype,
                try_get_supertype(&left_field.dtype, &right_field.dtype)?,
            );
        },
        // Boolean with integer is rejected by the arm above.
        op @ (Operator::Or | Operator::And | Operator::Xor)
            if ![&left_field.dtype, &right_field.dtype]
                .into_iter()
                .all(|dt| {
                    dt.is_bool()
                        || dt.is_integer()
                        || matches!(dt, Null | Unknown(UnknownKind::Any))
                }) =>
        {
            polars_bail!(InvalidOperation: "{} not allowed on {} and {}", op, left_field.dtype, right_field.dtype)
        },
        _ => {
            match (&left_field.dtype, &right_field.dtype) {
                #[cfg(feature = "dtype-struct")]
                (Struct(_), Struct(_)) => {
                    return Ok(left_field);
                },
                // This matches the engine output. TODO: revisit pending resolution of GH issue #23797
                #[cfg(feature = "dtype-struct")]
                (Struct(_), r) if r.is_numeric() => {
                    return Ok(left_field);
                },
                (Datetime(_, _), _)
                | (_, Datetime(_, _))
                | (Time, _)
                | (_, Time)
                | (Date, _)
                | (_, Date) => {
                    polars_bail!(InvalidOperation: "{} not allowed on {} and {}", op, left_field.dtype, right_field.dtype)
                },
                (Duration(_), Duration(_)) => {
                    // True divide handled somewhere else
                    polars_bail!(InvalidOperation: "{} not allowed on {} and {}", op, left_field.dtype, right_field.dtype)
                },
                (l, Duration(_)) if l.is_primitive_numeric() => match op {
                    Operator::Multiply => {
                        left_field.set_dtype(right_field.dtype);
                        return Ok(left_field);
                    },
                    _ => {
                        polars_bail!(InvalidOperation: "{} not allowed on {} and {}", op, left_field.dtype, right_field.dtype)
                    },
                },
                (Duration(_), r) if r.is_primitive_numeric() => match op {
                    Operator::Multiply => {
                        return Ok(left_field);
                    },
                    _ => {
                        polars_bail!(InvalidOperation: "{} not allowed on {} and {}", op, left_field.dtype, right_field.dtype)
                    },
                },
                #[cfg(feature = "dtype-decimal")]
                (Decimal(_, scale), dtype) | (dtype, Decimal(_, scale)) if dtype.is_integer() => {
                    let dtype = Decimal(DEC128_MAX_PREC, *scale);
                    left_field.set_dtype(dtype);
                    return Ok(left_field);
                },
                #[cfg(feature = "dtype-decimal")]
                (Decimal(_, scale_left), Decimal(_, scale_right)) => {
                    let dtype = Decimal(DEC128_MAX_PREC, *scale_left.max(scale_right));
                    left_field.set_dtype(dtype);
                    return Ok(left_field);
                },
                (l @ List(a), r @ List(b))
                    if ![a, b]
                        .into_iter()
                        .all(|x| x.is_supported_list_arithmetic_input()) =>
                {
                    polars_bail!(
                        InvalidOperation:
                        "cannot {} two list columns with non-numeric inner types: (left: {}, right: {})",
                        op, l, r,
                    )
                },
                // List<->primitive operations can be done directly after casting to the primitive
                // supertype for the primitive values on both sides.
                (list_dtype @ List(_), other_dtype) | (other_dtype, list_dtype @ List(_)) => {
                    let dtype = list_dtype.cast_leaf(try_get_supertype(
                        list_dtype.leaf_dtype(),
                        other_dtype.leaf_dtype(),
                    )?);
                    left_field.set_dtype(dtype);
                    return Ok(left_field);
                },
                #[cfg(feature = "dtype-array")]
                (list_dtype @ Array(..), other_dtype) | (other_dtype, list_dtype @ Array(..)) => {
                    let dtype = list_dtype.cast_leaf(try_get_supertype(
                        list_dtype.leaf_dtype(),
                        other_dtype.leaf_dtype(),
                    )?);
                    left_field.set_dtype(dtype);
                    return Ok(left_field);
                },
                _ => {},
            }

            try_get_supertype(&left_field.dtype, &right_field.dtype)?
        },
    };

    left_field.set_dtype(super_type);
    Ok(left_field)
}

fn get_truediv_field(left: Node, right: Node, ctx: &ToFieldContext) -> PolarsResult<Field> {
    let mut left_field = ctx.arena.get(left).to_field_impl(ctx)?;
    let right_field = ctx.arena.get(right).to_field_impl(ctx)?;
    let out_type = get_truediv_dtype(left_field.dtype(), right_field.dtype())?;
    left_field.set_dtype(out_type);
    Ok(left_field)
}

fn get_truediv_dtype(left_dtype: &DataType, right_dtype: &DataType) -> PolarsResult<DataType> {
    use DataType::*;

    // TODO: Re-investigate this. A lot of "_" is being used on the RHS match because this code
    // originally (mostly) only looked at the LHS dtype.
    let out_type = match (left_dtype, right_dtype) {
        (String, _) | (_, String) => polars_bail!(
            InvalidOperation: "division with 'String' datatypes is not allowed"
        ),
        (left, right) if (left.is_numeric() || left.is_bool()) && right.is_temporal() => {
            polars_bail!(
                InvalidOperation: "division of {} with {} is not allowed", left, right,
            )
        },
        #[cfg(feature = "dtype-decimal")]
        (Decimal(_, scale), dtype) | (dtype, Decimal(_, scale)) if dtype.is_primitive_numeric() => {
            if dtype.is_float() {
                Float64
            } else {
                Decimal(DEC128_MAX_PREC, *scale)
            }
        },
        #[cfg(feature = "dtype-struct")]
        (Struct(a), Struct(b)) => {
            polars_ensure!(a.len() == b.len() || b.len() == 1,
                InvalidOperation: "cannot {} two structs of different length (left: {}, right: {})",
                "div", a.len(), b.len()
            );
            let mut fields = Vec::with_capacity(a.len());
            // In case b.len() == 1, we broadcast the first field (b[0]).
            // Safety is assured by the constraints above.
            let b_iter = (0..a.len()).map(|i| b.field_at(i.min(b.len() - 1)).unwrap());
            for (left, right) in a.iter_field_refs().zip(b_iter) {
                let name = left.name.clone();
                let (left, right) = (left.dtype(), right.dtype());
                if !(left.is_numeric() && right.is_numeric()) {
                    polars_bail!(InvalidOperation:
                        "cannot {} two structs with non-numeric fields: (left: {}, right: {})",
                        "div", left, right,)
                };
                let field = Field::new(name, get_truediv_dtype(left, right)?);
                fields.push(field);
            }
            DataType::new_struct(fields)
        },
        #[cfg(feature = "dtype-struct")]
        (Struct(fields), numeric) | (numeric, Struct(fields)) if numeric.is_primitive_numeric() => {
            get_struct_numeric_dtype(fields, numeric, Operator::TrueDivide)?
        },
        (l @ List(a), r @ List(b))
            if ![a, b]
                .into_iter()
                .all(|x| x.is_supported_list_arithmetic_input()) =>
        {
            polars_bail!(
                InvalidOperation:
                "cannot {} two list columns with non-numeric inner types: (left: {}, right: {})",
                "div", l, r,
            )
        },
        (list_dtype @ List(_), other_dtype) | (other_dtype, list_dtype @ List(_)) => {
            let dtype = get_truediv_dtype(list_dtype.leaf_dtype(), other_dtype.leaf_dtype())?;
            list_dtype.cast_leaf(dtype)
        },
        #[cfg(feature = "dtype-array")]
        (list_dtype @ Array(..), other_dtype) | (other_dtype, list_dtype @ Array(..)) => {
            let dtype = get_truediv_dtype(list_dtype.leaf_dtype(), other_dtype.leaf_dtype())?;
            list_dtype.cast_leaf(dtype)
        },
        (Null, Null) => Float64,
        (Null, dt) => get_truediv_dtype(dt, dt)?,
        #[cfg(feature = "dtype-f16")]
        (Boolean, Float16) => Float16,
        (Boolean, Float32) => Float32,
        (Boolean, b) if b.is_numeric() => Float64,
        (Boolean, Boolean) => Float64,
        #[cfg(all(feature = "dtype-f16", feature = "dtype-u8"))]
        (Float16, UInt8 | Int8) => Float16,
        #[cfg(all(feature = "dtype-f16", feature = "dtype-u16"))]
        (Float16, UInt16 | Int16) => Float32,
        #[cfg(feature = "dtype-f16")]
        (Float16, Unknown(UnknownKind::Int(_))) | (Unknown(UnknownKind::Int(_)), Float16) => {
            Float16
        },
        #[cfg(feature = "dtype-f16")]
        (Float16, other) if other.is_integer() => Float64,
        #[cfg(feature = "dtype-f16")]
        (Float16, Float32) => Float32,
        #[cfg(feature = "dtype-f16")]
        (Float16, Float64) => Float64,
        #[cfg(feature = "dtype-f16")]
        (Float16, _) => Float16,
        #[cfg(feature = "dtype-u8")]
        (Float32, UInt8 | Int8) => Float32,
        #[cfg(feature = "dtype-u16")]
        (Float32, UInt16 | Int16) => Float32,
        (Float32, Unknown(UnknownKind::Int(_))) | (Unknown(UnknownKind::Int(_)), Float32) => {
            Float32
        },
        (Float32, other) if other.is_integer() => Float64,
        (Float32, Float64) => Float64,
        (Float32, _) => Float32,
        #[cfg(feature = "dtype-decimal")]
        (Decimal(_, scale_left), Decimal(_, scale_right)) => {
            Decimal(DEC128_MAX_PREC, *scale_left.max(scale_right))
        },
        #[cfg(all(feature = "dtype-u8", feature = "dtype-f16"))]
        (UInt8 | Int8, Float16) => Float16,
        #[cfg(all(feature = "dtype-u16", feature = "dtype-f16"))]
        (UInt16 | Int16, Float16) => Float32,
        #[cfg(feature = "dtype-u8")]
        (UInt8 | Int8, Float32) => Float32,
        #[cfg(feature = "dtype-u16")]
        (UInt16 | Int16, Float32) => Float32,
        (dt, _) if dt.is_primitive_numeric() => Float64,
        #[cfg(feature = "dtype-duration")]
        (Duration(_), Duration(_)) => Float64,
        #[cfg(feature = "dtype-duration")]
        (Duration(_), dt) if dt.is_primitive_numeric() => left_dtype.clone(),
        #[cfg(feature = "dtype-duration")]
        (Duration(_), dt) => {
            polars_bail!(InvalidOperation: "true division of {} with {} is not allowed", left_dtype, dt)
        },
        #[cfg(feature = "dtype-datetime")]
        (Datetime(_, _), _) => {
            polars_bail!(InvalidOperation: "division of 'Datetime' datatype is not allowed")
        },
        #[cfg(feature = "dtype-time")]
        (Time, _) => polars_bail!(InvalidOperation: "division of 'Time' datatype is not allowed"),
        #[cfg(feature = "dtype-date")]
        (Date, _) => polars_bail!(InvalidOperation: "division of 'Date' datatype is not allowed"),
        // we don't know what to do here, best return the dtype
        (dt, _) => dt.clone(),
    };
    Ok(out_type)
}
