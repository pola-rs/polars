mod binary;
#[cfg(all(
    feature = "range",
    any(feature = "dtype-date", feature = "dtype-datetime")
))]
mod datetime;
mod functions;
#[cfg(any(feature = "is_in", feature = "dtype-map"))]
mod membership;

use binary::process_binary;
#[cfg(all(
    feature = "range",
    any(feature = "dtype-date", feature = "dtype-datetime")
))]
use datetime::coerce_temporal_dt;
#[cfg(all(feature = "range", feature = "dtype-datetime"))]
use datetime::{ensure_datetime, ensure_int, temporal_range_output_type};
#[cfg(any(feature = "is_in", feature = "dtype-map"))]
use membership::MembershipForm;
use polars_core::chunked_array::cast::CastOptions;
#[cfg(any(
    all(
        feature = "range",
        any(feature = "dtype-date", feature = "dtype-datetime")
    ),
    feature = "is_in",
    feature = "dtype-map"
))]
use polars_core::utils::try_get_supertype;
use polars_core::utils::{
    check_is_valid_struct_cast, get_numeric_upcast_supertype_lossless, get_supertype,
    get_supertype_with_options, materialize_dyn_int,
};
use polars_utils::format_list;
use polars_utils::itertools::Itertools;

use super::*;

pub struct TypeCoercionRule {}

/// The strict casts that type coercion may run non-strict. A `false` or `Raise` field keeps
/// that kind of cast strict; it does not make the cast raise.
const RELAXED_CAST_POLICY: CastColumnsPolicy = CastColumnsPolicy {
    integer_upcast: true,
    integer_to_float_cast: false,
    float_upcast: true,
    float_downcast: true,
    datetime_nanoseconds_downcast: true,
    datetime_microseconds_downcast: true,
    // Increasing the time unit precision can overflow.
    datetime_milliseconds_upcast: false,
    datetime_microseconds_upcast: false,
    datetime_convert_timezone: true,
    null_upcast: true,
    categorical_to_string: true,
    missing_struct_fields: MissingColumnsPolicy::Insert,
    extra_struct_fields: ExtraColumnsPolicy::Raise,
};

macro_rules! unpack {
    ($packed:expr) => {
        match $packed {
            Some(payload) => payload,
            None => return Ok(None),
        }
    };
}
pub(super) use unpack;

/// determine if we use the supertype or not. For instance when we have a column Int64 and we compare with literal UInt32
/// it would be wasteful to cast the column instead of the literal.
pub(crate) fn modify_supertype(
    mut st: DataType,
    left: &AExpr,
    right: &AExpr,
    type_left: &DataType,
    type_right: &DataType,
) -> DataType {
    // TODO! This must be removed and dealt properly with dynamic str.
    use DataType::*;
    match (type_left, type_right, left, right) {
        // if we compare a categorical to a literal string we want to cast the literal to categorical
        #[cfg(feature = "dtype-categorical")]
        (dt @ Categorical(_, _), String | Unknown(UnknownKind::Str), _, AExpr::Literal(_))
        | (String | Unknown(UnknownKind::Str), dt @ Categorical(_, _), AExpr::Literal(_), _)
        | (dt @ Enum(_, _), String | Unknown(UnknownKind::Str), _, AExpr::Literal(_))
        | (String | Unknown(UnknownKind::Str), dt @ Enum(_, _), AExpr::Literal(_), _) => {
            st = dt.clone()
        },

        // when then expression literals can have a different list type.
        // so we cast the literal to the other hand side.
        (List(inner), List(other), _, AExpr::Literal(_))
        | (List(other), List(inner), AExpr::Literal(_), _)
            if inner != other =>
        {
            st = List(inner.clone())
        },
        // do nothing
        _ => {},
    }
    st
}

fn get_aexpr_and_type<'a>(
    expr_arena: &'a Arena<AExpr>,
    e: Node,
    input_schema: &Schema,
) -> Option<(&'a AExpr, DataType)> {
    let ae = expr_arena.get(e);
    Some((
        ae,
        ae.to_dtype(&ToFieldContext::new(expr_arena, input_schema))
            .ok()?,
    ))
}

fn try_get_dtype(expr_arena: &Arena<AExpr>, e: Node, schema: &Schema) -> PolarsResult<DataType> {
    expr_arena
        .get(e)
        .to_dtype(&ToFieldContext::new(expr_arena, schema))
}

fn materialize(aexpr: &AExpr) -> Option<AExpr> {
    match aexpr {
        AExpr::Literal(lv) => Some(AExpr::Literal(lv.clone().materialize())),
        _ => None,
    }
}

impl OptimizationRule for TypeCoercionRule {
    fn optimize_expr(
        &mut self,
        expr_arena: &mut Arena<AExpr>,
        expr_node: Node,
        schema: &Schema,
        ctx: OptimizeExprContext,
    ) -> PolarsResult<Option<AExpr>> {
        let expr = expr_arena.get(expr_node);
        let out = match *expr {
            ref ae @ AExpr::Cast { .. } => {
                let AExpr::Cast {
                    expr: input_expr,
                    dtype,
                    options,
                } = ae.clone()
                else {
                    unreachable!()
                };

                let input = expr_arena.get(input_expr).clone();
                if ctx.has_inputs {
                    if let CastOptions::Strict = options {
                        let cast_from = expr_arena
                            .get(input_expr)
                            .to_field(&ToFieldContext::new(expr_arena, schema))?
                            .dtype;
                        let cast_to = &dtype;

                        // A cast that changes struct fields stays strict, so it raises as in
                        // `Series.cast`.
                        let v = check_is_valid_struct_cast(&cast_from, cast_to, &PlSmallStr::EMPTY)
                            .and_then(|()| {
                                RELAXED_CAST_POLICY.should_cast_column("", cast_to, &cast_from)
                            });

                        match v {
                            // No casting needed
                            Ok(false) => {
                                return Ok(Some(expr_arena.get(input_expr).clone()));
                            },
                            // The policy accepts any unknown dtype, so the cast may be lossy.
                            Ok(true) if !cast_from.contains_unknown() => {
                                let options = if cast_from.is_primitive_numeric()
                                    && cast_to.is_primitive_numeric()
                                {
                                    CastOptions::Overflowing
                                } else {
                                    CastOptions::NonStrict
                                };

                                let dtype = cast_to.clone();

                                expr_arena.replace(
                                    expr_node,
                                    AExpr::Cast {
                                        expr: input_expr,
                                        dtype,
                                        options,
                                    },
                                );
                            },

                            Ok(true) | Err(_) => {},
                        }
                    }
                }

                inline_or_prune_cast(&input, &dtype, options, schema, expr_arena)?
            },
            AExpr::Agg(IRAggExpr::Implode {
                input,
                maintain_order: _,
            }) => inline_implode(input, expr_arena)?,
            AExpr::Explode {
                expr: input,
                options: _,
            } => {
                let (_, dtype) = unpack!(get_aexpr_and_type(expr_arena, input, schema));
                polars_ensure!(
                    !matches!(dtype, DataType::Unknown(UnknownKind::Any)),
                    opq = explode,
                    dtype
                );
                if dtype.is_list() || dtype.is_array() {
                    return Ok(None);
                }
                // Prevent exploded non-explodable scalars from broadcasting.
                if is_scalar_ae(input, expr_arena) {
                    let offset = expr_arena.add(AExpr::Literal(LiteralValue::new_idxsize(0)));
                    let length = expr_arena.add(AExpr::Literal(LiteralValue::new_idxsize(1)));
                    Some(AExpr::Slice {
                        input,
                        offset,
                        length,
                    })
                } else {
                    Some(expr_arena.get(input).clone())
                }
            },
            AExpr::Ternary {
                truthy: truthy_node,
                falsy: falsy_node,
                predicate,
            } => {
                let (truthy, type_true) =
                    unpack!(get_aexpr_and_type(expr_arena, truthy_node, schema));
                let (falsy, type_false) =
                    unpack!(get_aexpr_and_type(expr_arena, falsy_node, schema));

                if type_true == type_false {
                    return Ok(None);
                }
                let st = unpack!(get_supertype(&type_true, &type_false));
                let st = modify_supertype(st, truthy, falsy, &type_true, &type_false);

                // only cast if the type is not already the super type.
                // this can prevent an expensive flattening and subsequent aggregation
                // in a group_by context. To be able to cast the groups need to be
                // flattened
                let new_node_truthy = if type_true != st {
                    expr_arena.add(AExpr::Cast {
                        expr: truthy_node,
                        dtype: st.clone(),
                        options: supertype_cast_options(&type_true, &st),
                    })
                } else {
                    truthy_node
                };

                let new_node_falsy = if type_false != st {
                    let options = supertype_cast_options(&type_false, &st);
                    expr_arena.add(AExpr::Cast {
                        expr: falsy_node,
                        dtype: st,
                        options,
                    })
                } else {
                    falsy_node
                };

                Some(AExpr::Ternary {
                    truthy: new_node_truthy,
                    falsy: new_node_falsy,
                    predicate,
                })
            },
            AExpr::BinaryExpr {
                left: node_left,
                op,
                right: node_right,
            } => return process_binary(expr_arena, schema, node_left, op, node_right),
            #[cfg(feature = "is_between")]
            AExpr::Function {
                ref input,
                function: IRFunctionExpr::Boolean(IRBooleanFunction::IsBetween { closed }),
                options,
            } => {
                use CmpLiteralRhsRewrite::*;

                use crate::plans::type_coercion::binary::{
                    BoolValueAlways, CmpLiteralRhsRewrite, coerce_comparison_literal,
                    coerced_binop_dtype,
                };

                let [needle, low, high] = input.as_slice() else {
                    return Ok(None);
                };

                let needle = needle.clone();
                let low = low.clone();
                let high = high.clone();

                let mut new_low: Option<ExprIR> = None;
                let mut new_high: Option<ExprIR> = None;
                // Some(v):
                // * v @ false -> LHS only
                // * v @ true -> RHS only
                let mut one_side: Option<bool> = None;

                let cmp_op_low = match closed {
                    ClosedInterval::Both | ClosedInterval::Left => Operator::GtEq,
                    ClosedInterval::Right | ClosedInterval::None => Operator::Gt,
                };
                let cmp_op_high = match closed {
                    ClosedInterval::Both | ClosedInterval::Right => Operator::LtEq,
                    ClosedInterval::Left | ClosedInterval::None => Operator::Lt,
                };

                let needle_dtype = unpack!(try_get_dtype(expr_arena, needle.node(), schema).ok());

                // Rounding a fractional bound of an integer needle must not change how the
                // other bound is compared, nor drop a cast of it that can raise.
                let is_fractional_bound = |bound_dtype: &DataType| {
                    needle_dtype.is_integer()
                        && (bound_dtype.is_float() || bound_dtype.is_decimal())
                };
                let keeps_other_cmp = |bound_dtype: &DataType, other_dtype: &DataType| {
                    (bound_dtype.is_float() && other_dtype.is_float())
                        || (bound_dtype.is_decimal()
                            && (other_dtype == bound_dtype || *other_dtype == needle_dtype))
                };

                let (low_ae, low_dtype) =
                    unpack!(get_aexpr_and_type(expr_arena, low.node(), schema));
                let early_high_dtype = if is_fractional_bound(&low_dtype) {
                    Some(unpack!(try_get_dtype(expr_arena, high.node(), schema).ok()))
                } else {
                    None
                };

                if low_dtype != needle_dtype
                    && early_high_dtype
                        .as_ref()
                        .is_none_or(|high_dtype| keeps_other_cmp(&low_dtype, high_dtype))
                    && let AExpr::Literal(lv) = low_ae
                {
                    use crate::plans::type_coercion::binary::BoolValueAlways;

                    if let LiteralValue::Scalar(lit) = lv.clone().materialize()
                        && let Some(rewrite) = coerce_comparison_literal(
                            needle.node(),
                            &needle_dtype,
                            cmp_op_low,
                            lit,
                            expr_arena,
                        )
                    {
                        match rewrite {
                            ReplaceLit(new_lit) => {
                                new_low = Some(ExprIR::from_node(
                                    expr_arena.add(AExpr::Literal(LiteralValue::Scalar(new_lit))),
                                    expr_arena,
                                ));
                            },
                            NewAExpr {
                                aexpr,
                                output_constraint,
                            } => match output_constraint {
                                Some(BoolValueAlways::True | BoolValueAlways::TrueOrNull) => {
                                    one_side = Some(true)
                                },
                                Some(BoolValueAlways::FalseOrNull) => return Ok(Some(aexpr)),
                                None => return Ok(None),
                            },
                        }
                    }
                }

                let high_dtype = match early_high_dtype {
                    Some(high_dtype) => high_dtype,
                    None => unpack!(try_get_dtype(expr_arena, high.node(), schema).ok()),
                };
                let high_ae = expr_arena.get(high.node());

                if high_dtype != needle_dtype
                    && (!is_fractional_bound(&high_dtype)
                        || keeps_other_cmp(&high_dtype, &low_dtype))
                    && let AExpr::Literal(lv) = high_ae
                {
                    if let LiteralValue::Scalar(lit) = lv.clone().materialize()
                        && let Some(rewrite) = coerce_comparison_literal(
                            needle.node(),
                            &needle_dtype,
                            cmp_op_high,
                            lit,
                            expr_arena,
                        )
                    {
                        match rewrite {
                            ReplaceLit(new_lit) => {
                                new_high = Some(ExprIR::from_node(
                                    expr_arena.add(AExpr::Literal(LiteralValue::Scalar(new_lit))),
                                    expr_arena,
                                ));
                            },
                            NewAExpr {
                                aexpr,
                                output_constraint,
                            } => match output_constraint {
                                Some(BoolValueAlways::True | BoolValueAlways::TrueOrNull) => {
                                    one_side = Some(false)
                                },
                                Some(BoolValueAlways::FalseOrNull) => return Ok(Some(aexpr)),
                                None => return Ok(None),
                            },
                        }
                    }
                }

                let out = match one_side {
                    Some(false) => AExpr::BinaryExpr {
                        left: needle.node(),
                        op: cmp_op_low,
                        right: new_low.unwrap_or(low).node(),
                    },
                    Some(true) => AExpr::BinaryExpr {
                        left: needle.node(),
                        op: cmp_op_high,
                        right: new_high.unwrap_or(high).node(),
                    },
                    None => {
                        let CastingRules::Supertype(supertype_options) =
                            unpack!(options.cast_options)
                        else {
                            return Ok(None);
                        };
                        let mut low = new_low.unwrap_or(low);
                        let mut high = new_high.unwrap_or(high);

                        let low_dtype = unpack!(try_get_dtype(expr_arena, low.node(), schema).ok());
                        let high_dtype =
                            unpack!(try_get_dtype(expr_arena, high.node(), schema).ok());

                        let low_st = unpack!(coerced_binop_dtype(
                            expr_arena,
                            needle.node(),
                            &needle_dtype,
                            cmp_op_low,
                            low.node(),
                            &low_dtype,
                        )?);
                        let high_st = unpack!(coerced_binop_dtype(
                            expr_arena,
                            needle.node(),
                            &needle_dtype,
                            cmp_op_high,
                            high.node(),
                            &high_dtype,
                        )?);

                        let super_type = unpack!(get_supertype_with_options(
                            &low_st,
                            &high_st,
                            supertype_options,
                        ));

                        let mut needle = needle;
                        // TODO: NonStrict casts are what process_binary
                        // inserts for binops. cast_expr_ir always ignores
                        // the input CastOptions and sets strict casts.
                        // Should probably be consistent.
                        cast_expr_ir(
                            &mut needle,
                            &needle_dtype,
                            &super_type,
                            expr_arena,
                            CastOptions::NonStrict,
                        )?;
                        cast_expr_ir(
                            &mut low,
                            &low_dtype,
                            &super_type,
                            expr_arena,
                            CastOptions::NonStrict,
                        )?;
                        cast_expr_ir(
                            &mut high,
                            &high_dtype,
                            &super_type,
                            expr_arena,
                            CastOptions::NonStrict,
                        )?;
                        // We've already applied all the casts, so switch
                        // off casting for this newly rewritten isbetween
                        // node.
                        let mut options = options;
                        options.cast_options = None;
                        AExpr::Function {
                            input: vec![needle, low, high],
                            function: IRFunctionExpr::Boolean(IRBooleanFunction::IsBetween {
                                closed,
                            }),
                            options,
                        }
                    },
                };

                Some(out)
            },
            // `Null`s and dynamic literals take the variant's dtype; other values must match it.
            #[cfg(feature = "dtype-union")]
            AExpr::Function {
                function:
                    IRFunctionExpr::UnionExpr(IRUnionFunction::Value {
                        ref dtype,
                        ref variant,
                    }),
                ref input,
                options,
            } => {
                let DataType::Union(fields) = dtype else {
                    unreachable!()
                };
                let to = fields.variant(fields.try_index_of(variant)?).dtype();
                let from = try_get_dtype(expr_arena, input[0].node(), schema)?;
                if &from == to || !union_value_fits(&from, to) {
                    return Ok(None);
                }
                let to = to.clone();
                let function = IRFunctionExpr::UnionExpr(IRUnionFunction::Value {
                    dtype: dtype.clone(),
                    variant: variant.clone(),
                });
                let mut input = input.clone();
                cast_expr_ir(&mut input[0], &from, &to, expr_arena, CastOptions::Strict)?;
                Some(AExpr::Function {
                    function,
                    input,
                    options,
                })
            },
            // Map lookup must work without the `is_in` feature.
            #[cfg(feature = "dtype-map")]
            AExpr::Function {
                function:
                    IRFunctionExpr::MapExpr(
                        ref func @ (IRMapFunction::Get { .. } | IRMapFunction::ContainsKey { .. }),
                    ),
                ..
            } => {
                let op = match func {
                    IRMapFunction::Get { .. } => "map.get",
                    _ => "map.contains_key",
                };
                membership::coerce_is_in(
                    expr_node,
                    expr_arena,
                    schema,
                    MembershipForm::Contains,
                    |input, arena| membership::resolve_map_key(input, arena, schema, op),
                )?
            },
            #[cfg(feature = "is_in")]
            AExpr::Function { ref function, .. }
                if {
                    let mut matches = matches!(
                        function,
                        IRFunctionExpr::Boolean(IRBooleanFunction::IsIn { .. })
                            | IRFunctionExpr::ListExpr(IRListFunction::Contains { .. })
                    );
                    #[cfg(feature = "dtype-array")]
                    {
                        matches |= matches!(
                            function,
                            IRFunctionExpr::ArrayExpr(IRArrayFunction::Contains { .. })
                        );
                    }
                    matches
                } =>
            {
                let (op, form) = match function {
                    IRFunctionExpr::Boolean(IRBooleanFunction::IsIn { .. }) => {
                        ("is_in", MembershipForm::IsIn)
                    },
                    IRFunctionExpr::ListExpr(IRListFunction::Contains { .. }) => {
                        ("list.contains", MembershipForm::Contains)
                    },
                    #[cfg(feature = "dtype-array")]
                    IRFunctionExpr::ArrayExpr(IRArrayFunction::Contains { .. }) => {
                        ("arr.contains", MembershipForm::Contains)
                    },
                    _ => unreachable!(),
                };

                membership::coerce_is_in(expr_node, expr_arena, schema, form, |input, arena| {
                    membership::resolve_is_in(input, arena, schema, form, op)
                })?
            },
            AExpr::Function {
                ref function,
                ref input,
                options,
            } if matches!(
                function,
                IRFunctionExpr::Boolean(
                    IRBooleanFunction::Any { .. } | IRBooleanFunction::All { .. }
                )
            ) =>
            {
                // Ensure the input to boolean aggregations is boolean; try cast if possible.
                let (_, in_dtype) =
                    unpack!(get_aexpr_and_type(expr_arena, input[0].node(), schema));

                if in_dtype.is_bool() {
                    return Ok(None);
                }

                // If input cannot be cast to boolean, raise a error.
                polars_ensure!(
                    in_dtype.can_cast_to(&DataType::Boolean) != Some(false),
                    InvalidOperation: "expected boolean input for '{}()' (got {})",
                    function,
                    in_dtype
                );

                let function = function.clone();
                let mut input = input.clone();
                cast_expr_ir(
                    &mut input[0],
                    &in_dtype,
                    &DataType::Boolean,
                    expr_arena,
                    CastOptions::NonStrict,
                )?;

                Some(AExpr::Function {
                    function,
                    input,
                    options,
                })
            },
            // Not in the generic function path, as `n` must not be cast.
            AExpr::Function {
                function: IRFunctionExpr::ShiftAndFill,
                ref input,
                options,
            } => {
                let left_node = input[0].node();
                let fill_value_node = input[2].node();
                let (_, type_left) = unpack!(get_aexpr_and_type(expr_arena, left_node, schema));
                let (_, type_fill_value) =
                    unpack!(get_aexpr_and_type(expr_arena, fill_value_node, schema));

                unpack!(early_escape(&type_left, &type_fill_value));
                let is_any = |dt: &DataType| matches!(dt, DataType::Unknown(UnknownKind::Any));
                if is_any(&type_left) || is_any(&type_fill_value) {
                    return Ok(None);
                }

                let function = IRFunctionExpr::ShiftAndFill;
                let super_type = fill_supertype(&type_left, &type_fill_value, Some(&function));
                let Some(super_type) = super_type.filter(|st| !is_any(st)) else {
                    let inputs = [input[0].clone(), input[2].clone()];
                    raise_supertype(&function, &inputs, schema, expr_arena)?;
                    unreachable!()
                };

                let mut input = input.clone();
                let new_node_left = if type_left != super_type {
                    expr_arena.add(AExpr::Cast {
                        expr: left_node,
                        dtype: super_type.clone(),
                        options: CastOptions::NonStrict,
                    })
                } else {
                    left_node
                };

                let new_node_fill_value = if type_fill_value != super_type {
                    expr_arena.add(AExpr::Cast {
                        expr: fill_value_node,
                        dtype: super_type,
                        options: CastOptions::NonStrict,
                    })
                } else {
                    fill_value_node
                };

                input[0].set_node(new_node_left);
                input[2].set_node(new_node_fill_value);

                Some(AExpr::Function {
                    function: IRFunctionExpr::ShiftAndFill,
                    input,
                    options,
                })
            },
            #[cfg(feature = "ewma")]
            AExpr::Function {
                function:
                    ref ewm_variant @ IRFunctionExpr::EwmMean {
                        options: ewm_options,
                    }
                    | ref ewm_variant @ IRFunctionExpr::EwmVar {
                        options: ewm_options,
                    }
                    | ref ewm_variant @ IRFunctionExpr::EwmStd {
                        options: ewm_options,
                    }
                    | ref ewm_variant @ IRFunctionExpr::EwmSum {
                        options: ewm_options,
                    },
                ref input,
                options,
            } => {
                polars_ensure!(
                    (0.0..=1.0).contains(&ewm_options.alpha),
                    ComputeError: "alpha must be in [0; 1], got {}", ewm_options.alpha
                );

                let input_expr = match &input.as_slice() {
                    &[first] => first,
                    v => polars_bail!(
                        ComputeError:
                        "ewm_mean requires 1 input, got {} (input: {:?})",
                        v.len(),
                        v
                    ),
                };

                let (_, dtype) = get_aexpr_and_type(expr_arena, input_expr.node(), schema).unwrap();

                if dtype.is_float() {
                    return Ok(None);
                }
                polars_ensure!(!dtype.is_struct(), opq = ewm, dtype);

                let new_function = match ewm_variant {
                    IRFunctionExpr::EwmMean { .. } => IRFunctionExpr::EwmMean {
                        options: ewm_options,
                    },
                    IRFunctionExpr::EwmVar { .. } => IRFunctionExpr::EwmVar {
                        options: ewm_options,
                    },
                    IRFunctionExpr::EwmStd { .. } => IRFunctionExpr::EwmStd {
                        options: ewm_options,
                    },
                    IRFunctionExpr::EwmSum { .. } => IRFunctionExpr::EwmSum {
                        options: ewm_options,
                    },
                    _ => unreachable!(),
                };

                let input_expr = ExprIR::from_node(
                    expr_arena.add(AExpr::Cast {
                        expr: input_expr.node(),
                        dtype: DataType::Float64,
                        // TODO: Non-strict to match legacy execution behavior, but should be strict.
                        options: CastOptions::NonStrict,
                    }),
                    expr_arena,
                );

                Some(AExpr::Function {
                    function: new_function,
                    input: vec![input_expr],
                    options,
                })
            },
            // generic type coercion of any function.
            AExpr::Function {
                // only for `DataType::Unknown` as it still has to be set.
                ref function,
                ref input,
                mut options,
            } if options.cast_options.is_some() => {
                let casting_rules = options.cast_options.unwrap();

                let function = function.clone();
                let mut input = input.clone();

                if let Some(dtypes) =
                    functions::get_function_dtypes(&input, expr_arena, schema, &function)?
                {
                    let self_e = input[0].clone();
                    let (self_ae, type_self) =
                        unpack!(get_aexpr_and_type(expr_arena, self_e.node(), schema));
                    let mut super_type = type_self.clone();
                    match casting_rules {
                        CastingRules::Supertype(super_type_opts) => {
                            for other in &input[1..] {
                                let (other, type_other) =
                                    unpack!(get_aexpr_and_type(expr_arena, other.node(), schema));

                                let Some(new_st) = get_supertype_with_options(
                                    &super_type,
                                    &type_other,
                                    super_type_opts,
                                ) else {
                                    raise_supertype(&function, &input, schema, expr_arena)?;
                                    unreachable!()
                                };
                                if input.len() == 2 {
                                    // modify_supertype is a bit more conservative of casting columns
                                    // to literals
                                    super_type = modify_supertype(
                                        new_st,
                                        self_ae,
                                        other,
                                        &type_self,
                                        &type_other,
                                    )
                                } else {
                                    // when dealing with more than 1 argument, we simply find the supertypes
                                    super_type = new_st
                                }
                            }
                        },
                        CastingRules::FirstArgLossless => {
                            for other in &input[1..] {
                                let other = other.dtype(schema, expr_arena)?;
                                can_cast_to_lossless(&super_type, other)?;
                            }
                        },
                        CastingRules::FirstArgLosslessOrSupertypeWithWarning => {
                            for other in &input[1..] {
                                let other = other.dtype(schema, expr_arena)?;
                                let Some(st) = fill_supertype(&super_type, other, Some(&function))
                                else {
                                    raise_supertype(&function, &input, schema, expr_arena)?;
                                    unreachable!()
                                };
                                super_type = st;
                            }
                        },
                    }

                    if matches!(super_type, DataType::Unknown(UnknownKind::Any)) {
                        raise_supertype(&function, &input, schema, expr_arena)?;
                        unreachable!()
                    }

                    match super_type {
                        DataType::Unknown(UnknownKind::Float) => super_type = DataType::Float64,
                        DataType::Unknown(UnknownKind::Int(v)) => {
                            super_type = materialize_dyn_int(v).dtype()
                        },
                        _ => {},
                    }

                    // A decimal supertype may not hold every value, raise instead of
                    // producing nulls.
                    let literal_options = if super_type.leaf_dtype().is_decimal() {
                        CastOptions::Strict
                    } else {
                        CastOptions::NonStrict
                    };
                    for (e, dtype) in input.iter_mut().zip(dtypes) {
                        #[cfg(all(feature = "index_of", feature = "dtype-categorical"))]
                        if matches!(&function, IRFunctionExpr::IndexOf)
                            && (super_type.is_categorical() || super_type.is_enum())
                            && dtype.is_string()
                        {
                            continue;
                        }
                        cast_expr_ir(e, &dtype, &super_type, expr_arena, literal_options)?;
                    }
                }

                // Ensure we don't go through this on next iteration.
                options.cast_options = None;
                Some(AExpr::Function {
                    function,
                    input,
                    options,
                })
            },
            #[cfg(all(feature = "temporal", feature = "dtype-duration"))]
            AExpr::Function {
                function: IRFunctionExpr::TemporalExpr(IRTemporalFunction::Duration(_)),
                ..
            } => coerce_function_inputs(
                expr_node,
                expr_arena,
                schema,
                CastOptions::Strict,
                |i, dtype| match dtype {
                    DataType::Int64 | DataType::Float64 => Ok(None),
                    dt if dt.is_integer() || dt.is_null() => Ok(Some(DataType::Int64)),
                    dt if dt.is_float() => Ok(Some(DataType::Float64)),
                    dt => polars_bail!(
                        InvalidOperation: "expected integer or float dtype, (got {dt}) in input {i} of duration"
                    ),
                },
            )?,
            #[cfg(feature = "business")]
            AExpr::Function {
                function: IRFunctionExpr::Business(ref business_fn),
                ref input,
                options,
            } => {
                let holiday_arg_idx: usize = match business_fn {
                    IRBusinessFunction::AddBusinessDay { .. }
                    | IRBusinessFunction::BusinessDayCount { .. } => 2,
                    IRBusinessFunction::IsBusinessDay { .. } => 1,
                };

                let holiday_arg = unpack!(input.get(holiday_arg_idx));

                // We implode, only for literal Series(dtype=Date), as this is considered a valid
                // parameter on the Python API as an `Iterable[date]`.
                let new_lv_ae: AExpr = match expr_arena.get(holiday_arg.node()) {
                    AExpr::Literal(LiteralValue::Series(s)) if s.dtype() == &DataType::Date => {
                        AExpr::Literal(LiteralValue::Series(SpecialEq::new(
                            s.implode().unwrap().into_series(),
                        )))
                    },
                    ae => {
                        let dtype = ae.to_dtype(&ToFieldContext::new(expr_arena, schema))?;

                        let is_list_of_date = match &dtype {
                            DataType::List(inner) => inner.as_ref() == &DataType::Date,
                            _ => false,
                        };

                        polars_ensure!(
                            is_list_of_date,
                            ComputeError:
                            "dtype of holidays list must be List(Date), got {dtype:?} instead"
                        );

                        return Ok(None);
                    },
                };

                let mut input = input.clone();
                let function = IRFunctionExpr::Business(business_fn.clone());
                input[holiday_arg_idx].set_node(expr_arena.add(new_lv_ae));

                Some(AExpr::Function {
                    input,
                    function,
                    options,
                })
            },
            #[cfg(feature = "list_gather")]
            AExpr::Function {
                function: IRFunctionExpr::ListExpr(IRListFunction::Gather(_)),
                ref input,
                ..
            } => {
                let (_, type_left) =
                    unpack!(get_aexpr_and_type(expr_arena, input[0].node(), schema));
                let (_, type_other) =
                    unpack!(get_aexpr_and_type(expr_arena, input[1].node(), schema));

                let DataType::List(inner_dtype) = &type_other else {
                    polars_bail!(InvalidOperation: "`list.gather` indices must be a list of integers, not a flat {type_other}. Use `implode` to wrap the flat value into a list.");
                };

                polars_ensure!(
                    inner_dtype.is_integer(),
                    op = "list.gather",
                    type_left,
                    type_other
                );
                None
            },
            #[cfg(all(feature = "strings", feature = "find_many"))]
            AExpr::Function {
                function:
                    ref function @ IRFunctionExpr::StringExpr(
                        IRStringFunction::ContainsAny { .. }
                        | IRStringFunction::FindMany { .. }
                        | IRStringFunction::ExtractMany { .. },
                    ),
                ref input,
                ..
            } => {
                let (_, type_left) =
                    unpack!(get_aexpr_and_type(expr_arena, input[0].node(), schema));
                let (_, type_other) =
                    unpack!(get_aexpr_and_type(expr_arena, input[1].node(), schema));

                let DataType::List(inner_dtype) = &type_other else {
                    polars_bail!(InvalidOperation: "`{function}` with a flat string datatype is invalid. Use `implode` to wrap the string value into a list.");
                };

                polars_ensure!(
                    type_left.is_string() && inner_dtype.is_string(),
                    op = format!("{function}"),
                    type_left,
                    type_other
                );
                None
            },
            #[cfg(feature = "find_many")]
            AExpr::Function {
                function:
                    ref function @ IRFunctionExpr::BinaryExpr(IRBinaryFunction::FindMany { .. }),
                ref input,
                ..
            } => {
                let (_, type_left) =
                    unpack!(get_aexpr_and_type(expr_arena, input[0].node(), schema));
                let (_, type_other) =
                    unpack!(get_aexpr_and_type(expr_arena, input[1].node(), schema));

                let DataType::List(inner_dtype) = &type_other else {
                    polars_bail!(InvalidOperation: "`{function}` with a flat {type_other} datatype is invalid. Use `implode` to wrap the value into a list.");
                };

                polars_ensure!(
                    type_left.is_binary() && (inner_dtype.is_binary() || inner_dtype.is_string()),
                    op = format!("{function}"),
                    type_left,
                    type_other
                );
                None
            },

            #[cfg(feature = "string_pad")]
            AExpr::Function {
                function:
                    IRFunctionExpr::StringExpr(
                        IRStringFunction::PadStart { .. }
                        | IRStringFunction::PadEnd { .. }
                        | IRStringFunction::ZFill,
                    ),
                ..
            } => coerce_function_inputs(
                expr_node,
                expr_arena,
                schema,
                CastOptions::Strict,
                |i, _| Ok((i == 1).then_some(DataType::UInt64)), // length
            )?,

            #[cfg(all(feature = "strings", feature = "concat_str"))]
            AExpr::Function {
                function: IRFunctionExpr::StringExpr(IRStringFunction::ConcatHorizontal { .. }),
                ..
            } => coerce_function_inputs(
                expr_node,
                expr_arena,
                schema,
                CastOptions::NonStrict,
                |_, dtype| Ok((!dtype.is_string()).then_some(DataType::String)),
            )?,
            #[cfg(all(feature = "strings", feature = "find_many"))]
            AExpr::Function {
                function: IRFunctionExpr::StringExpr(IRStringFunction::ReplaceMany { .. }),
                ref input,
                ..
            } => {
                let (_, type_left) =
                    unpack!(get_aexpr_and_type(expr_arena, input[0].node(), schema));
                let (_, type_patterns) =
                    unpack!(get_aexpr_and_type(expr_arena, input[1].node(), schema));
                let (_, type_replace_with) =
                    unpack!(get_aexpr_and_type(expr_arena, input[2].node(), schema));

                let DataType::List(type_patterns_inner_dtype) = &type_patterns else {
                    polars_bail!(InvalidOperation: "`str.replace_many` with a flat {type_patterns} datatype as pattern is invalid. Use `implode` to wrap the string value into a list.");
                };
                let DataType::List(type_replace_with_inner_dtype) = &type_replace_with else {
                    polars_bail!(InvalidOperation: "`str.replace_many` with a flat {type_replace_with} datatype as replacement is invalid. Use `implode` to wrap the string value into a list.");
                };

                polars_ensure!(
                    type_left.is_string()
                        && type_patterns_inner_dtype.is_string()
                        && type_replace_with_inner_dtype.is_string(),
                    op = "str.replace_many",
                    type_left,
                    type_patterns,
                    type_replace_with
                );
                None
            },
            #[cfg(feature = "replace")]
            AExpr::Function {
                function:
                    ref function @ (IRFunctionExpr::Replace | IRFunctionExpr::ReplaceStrict { .. }),
                ref input,
                options,
            } => {
                let (_, type_in) = unpack!(get_aexpr_and_type(expr_arena, input[0].node(), schema));
                let (_, type_old) =
                    unpack!(get_aexpr_and_type(expr_arena, input[1].node(), schema));
                let (_, type_new) =
                    unpack!(get_aexpr_and_type(expr_arena, input[2].node(), schema));

                polars_ensure!(
                    !type_old.contains_objects() && !type_new.contains_objects(),
                    InvalidOperation: "`replace` does not support `old`/`new` values of object dtype"
                );

                let is_list_of = |dtype: &DataType, values_dtype: &DataType| {
                    dtype.is_list() && dtype != values_dtype
                };
                let old_is_list = is_list_of(&type_old, &type_in);
                let new_is_list = match function {
                    IRFunctionExpr::ReplaceStrict {
                        return_dtype: Some(dtype),
                    } => is_list_of(&type_new, dtype),
                    // The output dtype is inferred from `new`, so a list can't be told apart from
                    // a list of values; it is taken to be the latter.
                    IRFunctionExpr::ReplaceStrict { return_dtype: None } => type_new.is_list(),
                    _ => is_list_of(&type_new, &type_in),
                };
                let function = function.clone();
                let mut input = input.clone();
                let mut changed = false;
                use crate::plans::projection_height::{
                    ExprProjectionHeight, aexpr_projection_height_rec,
                };
                let mut deprecated = Vec::new();
                for (i, arg, is_list) in [(1, "old", old_is_list), (2, "new", new_is_list)] {
                    if !is_list {
                        // A single value or a literal is a list of values either way; a value per
                        // row of the frame could also be a list per row.
                        let height = aexpr_projection_height_rec(
                            input[i].node(),
                            expr_arena,
                            &mut Default::default(),
                            &mut Default::default(),
                        );
                        if matches!(
                            height,
                            ExprProjectionHeight::Column | ExprProjectionHeight::Unknown
                        ) {
                            deprecated.push(format!("`{arg}`"));
                        }
                        let imploded = expr_arena.add(AExpr::Agg(IRAggExpr::Implode {
                            input: input[i].node(),
                            maintain_order: true,
                        }));
                        input[i].set_node(imploded);
                        changed = true;
                    }
                }
                // @3.0: This needs to happen until 3.0 because we support
                // `pl.col.a.replace(pl.col.b, pl.col.c)`.
                if !deprecated.is_empty() {
                    polars_warn!(
                        Deprecation,
                        "`{function}` with a flat expression as {} uses all of its values, which is deprecated.
Please use `implode` to return to previous behavior.

See https://github.com/pola-rs/polars/issues/31645 for more information.",
                        deprecated.join(" and ")
                    );
                }
                changed.then_some(AExpr::Function {
                    function,
                    input,
                    options,
                })
            },
            #[cfg(feature = "range")]
            AExpr::Function {
                function:
                    ref
                    function @ IRFunctionExpr::Range(IRRangeFunction::IntRange { step: _, ref dtype }),
                ref input,
                options,
            } => {
                polars_ensure!(dtype.is_integer(), ComputeError: "non-integer `dtype` passed to `int_range`: {:?}", dtype);

                let (_, type_start) =
                    unpack!(get_aexpr_and_type(expr_arena, input[0].node(), schema));
                let (_, type_end) =
                    unpack!(get_aexpr_and_type(expr_arena, input[1].node(), schema));

                polars_ensure!(type_start.is_numeric() || type_start.is_null(), InvalidOperation: "`start` must be numeric for `int_range`, got {}", type_start);
                polars_ensure!(type_end.is_numeric() || type_end.is_null(), InvalidOperation: "`end` must be numeric for `int_range`, got {}", type_end);

                if [&type_start, &type_end]
                    .into_iter()
                    .all(|arg_dtype| arg_dtype == dtype)
                {
                    return Ok(None);
                }

                let function = function.clone();
                let dtype = dtype.clone();
                let mut input = input.clone();
                for (i, arg_dtype) in [type_start, type_end].into_iter().enumerate() {
                    cast_expr_ir(
                        &mut input[i],
                        &arg_dtype,
                        &dtype,
                        expr_arena,
                        CastOptions::Strict,
                    )?;
                }

                Some(AExpr::Function {
                    function,
                    input,
                    options,
                })
            },
            #[cfg(feature = "range")]
            AExpr::Function {
                function: IRFunctionExpr::Range(IRRangeFunction::IntRanges { .. }),
                ..
            } => coerce_function_inputs(
                expr_node,
                expr_arena,
                schema,
                CastOptions::Strict,
                |i, dtype| {
                    let name = ["start", "end", "step"][i];
                    polars_ensure!(
                        dtype.is_numeric() || dtype.is_null(),
                        InvalidOperation: "`{name}` must be numeric for `int_ranges`, got {dtype}"
                    );
                    Ok(Some(DataType::Int64))
                },
            )?,
            // The estimate casts the quantile to `Float64`, so give a dynamic literal
            // that dtype rather than leaving it unknown in the plan.
            #[cfg(feature = "approx_quantile")]
            AExpr::Function {
                function: IRFunctionExpr::ApproxQuantileEstimate { .. },
                ..
            } => coerce_function_inputs(
                expr_node,
                expr_arena,
                schema,
                CastOptions::Strict,
                |i, dtype| {
                    let is_dyn_number = matches!(
                        dtype,
                        DataType::Unknown(UnknownKind::Int(_) | UnknownKind::Float)
                    );
                    Ok((i == 1 && is_dyn_number).then_some(DataType::Float64))
                },
            )?,
            #[cfg(feature = "moment")]
            AExpr::Function {
                function: IRFunctionExpr::Skew(..) | IRFunctionExpr::Kurtosis(..),
                ..
            } => coerce_function_inputs(
                expr_node,
                expr_arena,
                schema,
                CastOptions::Strict,
                |i, _| Ok((i == 0).then_some(DataType::Float64)),
            )?,
            #[cfg(all(feature = "range", feature = "dtype-date"))]
            AExpr::Function {
                function:
                    ref function @ IRFunctionExpr::Range(IRRangeFunction::DateRange {
                        interval: _,
                        closed: _,
                        arg_type,
                    })
                    | ref function @ IRFunctionExpr::Range(IRRangeFunction::DateRanges {
                        interval: _,
                        closed: _,
                        arg_type,
                    }),
                ref input,
                options,
            } => {
                let (from_types, to_types) = match arg_type {
                    DateRangeArgs::StartEndInterval => {
                        let start = try_get_dtype(expr_arena, input[0].node(), schema)?;
                        let end = try_get_dtype(expr_arena, input[1].node(), schema)?;
                        ensure_datetime!(start);
                        ensure_datetime!(end);
                        let from_types = [Some(start), Some(end), None];
                        let to_types = [Some(DataType::Date), Some(DataType::Date), None];
                        (from_types, to_types)
                    },
                    DateRangeArgs::StartEndSamples => {
                        let start = try_get_dtype(expr_arena, input[0].node(), schema)?;
                        let end = try_get_dtype(expr_arena, input[1].node(), schema)?;
                        let num_samples = try_get_dtype(expr_arena, input[2].node(), schema)?;
                        ensure_datetime!(start);
                        ensure_datetime!(end);
                        ensure_int!(num_samples);
                        let from_types = [Some(start), Some(end), Some(num_samples)];
                        let to_types = [
                            Some(DataType::Date),
                            Some(DataType::Date),
                            Some(DataType::Int64),
                        ];
                        (from_types, to_types)
                    },
                    DateRangeArgs::StartIntervalSamples => {
                        let start = try_get_dtype(expr_arena, input[0].node(), schema)?;
                        let num_samples = try_get_dtype(expr_arena, input[1].node(), schema)?;
                        ensure_datetime!(start);
                        ensure_int!(num_samples);
                        let from_types = [Some(start), Some(num_samples), None];
                        let to_types = [Some(DataType::Date), Some(DataType::Int64), None];
                        (from_types, to_types)
                    },
                    DateRangeArgs::EndIntervalSamples => {
                        let end = try_get_dtype(expr_arena, input[0].node(), schema)?;
                        let num_samples = try_get_dtype(expr_arena, input[1].node(), schema)?;
                        ensure_datetime!(end);
                        ensure_int!(num_samples);
                        let from_types = [Some(end), Some(num_samples), None];
                        let to_types = [Some(DataType::Date), Some(DataType::Int64), None];
                        (from_types, to_types)
                    },
                };

                let from_iter = from_types.into_iter();
                let to_iter = to_types.into_iter();
                let mut input = input.clone();
                let function = function.clone();
                let mut modified = false;
                for (i, (from_dtype, to_dtype)) in from_iter.zip(to_iter).enumerate() {
                    if let (Some(from_dt), Some(to_dt)) = (from_dtype, to_dtype) {
                        if from_dt != to_dt {
                            modified = true;
                            coerce_temporal_dt(&from_dt, &to_dt, &mut input[i], expr_arena)?;
                        }
                    }
                }

                if modified {
                    Some(AExpr::Function {
                        function,
                        input,
                        options,
                    })
                } else {
                    return Ok(None);
                }
            },
            #[cfg(all(feature = "range", feature = "dtype-datetime"))]
            AExpr::Function {
                function:
                    ref function @ IRFunctionExpr::Range(IRRangeFunction::DatetimeRange {
                        ref interval,
                        closed: _,
                        time_unit: ref tu,
                        time_zone: ref tz,
                        arg_type,
                    })
                    | ref function @ IRFunctionExpr::Range(IRRangeFunction::DatetimeRanges {
                        ref interval,
                        closed: _,
                        time_unit: ref tu,
                        time_zone: ref tz,
                        arg_type,
                    }),
                ref input,
                options,
            } => {
                let (from_types, to_types) = match arg_type {
                    DateRangeArgs::StartEndInterval => {
                        let start = try_get_dtype(expr_arena, input[0].node(), schema)?;
                        let end = try_get_dtype(expr_arena, input[1].node(), schema)?;
                        ensure_datetime!(start);
                        ensure_datetime!(end);
                        let initial_st = try_get_supertype(&start, &end).unwrap();
                        let supertype = temporal_range_output_type(initial_st, tu, tz, interval)?;
                        let from_types = [Some(start), Some(end), None];
                        let to_types = [Some(supertype.clone()), Some(supertype), None];
                        (from_types, to_types)
                    },
                    DateRangeArgs::StartEndSamples => {
                        let start = try_get_dtype(expr_arena, input[0].node(), schema)?;
                        let end = try_get_dtype(expr_arena, input[1].node(), schema)?;
                        let num_samples = try_get_dtype(expr_arena, input[2].node(), schema)?;
                        ensure_datetime!(start);
                        ensure_datetime!(end);
                        ensure_int!(num_samples);
                        let initial_st = try_get_supertype(&start, &end)?;
                        let supertype = temporal_range_output_type(initial_st, tu, tz, interval)?;
                        let from_types = [Some(start), Some(end), Some(num_samples)];
                        let to_types = [
                            Some(supertype.clone()),
                            Some(supertype),
                            Some(DataType::Int64),
                        ];
                        (from_types, to_types)
                    },
                    DateRangeArgs::StartIntervalSamples => {
                        let start = try_get_dtype(expr_arena, input[0].node(), schema)?;
                        let num_samples = try_get_dtype(expr_arena, input[1].node(), schema)?;
                        ensure_datetime!(start);
                        ensure_int!(num_samples);
                        let supertype =
                            temporal_range_output_type(start.clone(), tu, tz, interval)?;
                        let from_types = [Some(start), Some(num_samples), None];
                        let to_types = [Some(supertype), Some(DataType::Int64), None];
                        (from_types, to_types)
                    },
                    DateRangeArgs::EndIntervalSamples => {
                        let end = try_get_dtype(expr_arena, input[0].node(), schema)?;
                        let num_samples = try_get_dtype(expr_arena, input[1].node(), schema)?;
                        ensure_datetime!(end);
                        ensure_int!(num_samples);
                        let supertype = temporal_range_output_type(end.clone(), tu, tz, interval)?;
                        let from_types = [Some(end), Some(num_samples), None];
                        let to_types = [Some(supertype), Some(DataType::Int64), None];
                        (from_types, to_types)
                    },
                };

                let from_iter = from_types.into_iter();
                let to_iter = to_types.into_iter();
                let mut input = input.clone();
                let function = function.clone();
                let mut modified = false;
                for (i, (from_dtype, to_dtype)) in from_iter.zip(to_iter).enumerate() {
                    if let (Some(from_dt), Some(to_dt)) = (from_dtype, to_dtype) {
                        if from_dt != to_dt {
                            modified = true;
                            coerce_temporal_dt(&from_dt, &to_dt, &mut input[i], expr_arena)?;
                        }
                    }
                }

                if modified {
                    Some(AExpr::Function {
                        function,
                        input,
                        options,
                    })
                } else {
                    return Ok(None);
                }
            },
            AExpr::Slice { offset, length, .. } => {
                let (_, offset_dtype) = unpack!(get_aexpr_and_type(expr_arena, offset, schema));
                polars_ensure!(offset_dtype.is_integer(), InvalidOperation: "offset must be integral for slice expression, not {}", offset_dtype);
                let (_, length_dtype) = unpack!(get_aexpr_and_type(expr_arena, length, schema));
                polars_ensure!(length_dtype.is_integer() || length_dtype.is_null(), InvalidOperation: "length must be integral for slice expression, not {}", length_dtype);
                None
            },
            _ => None,
        };
        Ok(out)
    }
}

fn inline_or_prune_cast(
    aexpr: &AExpr,
    dtype: &DataType,
    options: CastOptions,
    input_schema: &Schema,
    expr_arena: &Arena<AExpr>,
) -> PolarsResult<Option<AExpr>> {
    // Casting to `Unknown(Any)` carries no information and
    // the engine treats it as a no-op (see `Series::cast_with_options`), so
    // prune the cast entirely to keep planner and engine consistent.
    if let DataType::Unknown(UnknownKind::Any) = dtype {
        return Ok(Some(aexpr.clone()));
    }

    if !dtype.is_known() {
        return Ok(None);
    }

    let out = match aexpr {
        // PRUNE
        AExpr::BinaryExpr { op, .. } => {
            use Operator::*;

            match op {
                LogicalOr | LogicalAnd => {
                    let field = aexpr.to_field(&ToFieldContext::new(expr_arena, input_schema))?;
                    if field.dtype == *dtype {
                        return Ok(Some(aexpr.clone()));
                    }

                    None
                },
                Eq | EqValidity | NotEq | NotEqValidity | Lt | LtEq | Gt | GtEq => {
                    if dtype.is_bool() {
                        Some(aexpr.clone())
                    } else {
                        None
                    }
                },
                _ => None,
            }
        },
        // INLINE
        AExpr::Literal(lv) => try_inline_literal_cast(lv, dtype, options)?.map(AExpr::Literal),
        _ => None,
    };

    Ok(out)
}

fn try_inline_literal_cast(
    lv: &LiteralValue,
    dtype: &DataType,
    options: CastOptions,
) -> PolarsResult<Option<LiteralValue>> {
    let lv = match lv {
        LiteralValue::Series(s) => {
            let s = s.cast_with_options(dtype, options)?;
            LiteralValue::Series(SpecialEq::new(s))
        },
        LiteralValue::Dyn(dyn_value) => dyn_value
            .clone()
            .try_materialize_to_dtype(dtype, options)?
            .into(),
        lv if lv.is_null() => match dtype {
            DataType::Unknown(UnknownKind::Float | UnknownKind::Int(_) | UnknownKind::Str) => {
                LiteralValue::untyped_null()
            },
            _ => return Ok(None),
        },
        LiteralValue::Scalar(sc) => sc.clone().cast_with_options(dtype, options)?.into(),
        lv => {
            let Some(av) = lv.to_any_value() else {
                return Ok(None);
            };
            if dtype == &av.dtype() {
                return Ok(Some(lv.clone()));
            }
            match (av, dtype) {
                // casting null always remains null
                (AnyValue::Null, _) => return Ok(None),
                // series cast should do this one
                #[cfg(feature = "dtype-datetime")]
                (AnyValue::Datetime(_, _, _), DataType::Datetime(_, _)) => return Ok(None),
                #[cfg(feature = "dtype-duration")]
                (AnyValue::Duration(_, _), _) => return Ok(None),
                #[cfg(feature = "dtype-categorical")]
                (AnyValue::Categorical(_, _), _) | (_, DataType::Categorical(_, _)) => {
                    return Ok(None);
                },
                #[cfg(feature = "dtype-categorical")]
                (AnyValue::Enum(_, _), _) | (_, DataType::Enum(_, _)) => return Ok(None),
                #[cfg(feature = "dtype-struct")]
                (_, DataType::Struct(_)) => return Ok(None),
                (av, _) => {
                    let out = {
                        match av.strict_cast(dtype) {
                            Some(out) => out,
                            None => return Ok(None),
                        }
                    };
                    out.into()
                },
            }
        },
    };

    Ok(Some(lv))
}

/// Options for a cast to a supertype. It is strict, unless it changes struct fields in a way
/// [`RELAXED_CAST_POLICY`] allows: the strict cast would reject that change.
fn supertype_cast_options(from: &DataType, to: &DataType) -> CastOptions {
    if check_is_valid_struct_cast(from, to, &PlSmallStr::EMPTY).is_err()
        && RELAXED_CAST_POLICY.should_cast_column("", to, from).is_ok()
    {
        CastOptions::NonStrict
    } else {
        CastOptions::Strict
    }
}

/// Cast `e` to `to_dtype`. `options` applies to folding a literal; inserted casts use
/// [`supertype_cast_options`].
fn cast_expr_ir(
    e: &mut ExprIR,
    from_dtype: &DataType,
    to_dtype: &DataType,
    expr_arena: &mut Arena<AExpr>,
    options: CastOptions,
) -> PolarsResult<()> {
    if from_dtype == to_dtype {
        return Ok(());
    }

    check_cast(from_dtype, to_dtype)?;

    if let AExpr::Literal(lv) = expr_arena.get(e.node()) {
        if let Some(literal) = try_inline_literal_cast(lv, to_dtype, options)? {
            e.set_node(expr_arena.add(AExpr::Literal(literal)));
            e.set_dtype(to_dtype.clone());
            return Ok(());
        }
    }

    e.set_node(expr_arena.add(AExpr::Cast {
        expr: e.node(),
        dtype: to_dtype.clone(),
        options: supertype_cast_options(from_dtype, to_dtype),
    }));
    e.set_dtype(to_dtype.clone());

    Ok(())
}

fn coerce_function_inputs(
    node: Node,
    expr_arena: &mut Arena<AExpr>,
    schema: &Schema,
    cast_options: CastOptions,
    target_dtype: impl Fn(usize, &DataType) -> PolarsResult<Option<DataType>>,
) -> PolarsResult<Option<AExpr>> {
    let AExpr::Function {
        function,
        input,
        options,
    } = expr_arena.get(node)
    else {
        return Ok(None);
    };

    let mut needs_cast = false;
    for (i, e) in input.iter().enumerate() {
        let from = try_get_dtype(expr_arena, e.node(), schema)?;
        if target_dtype(i, &from)?.is_some_and(|to| to != from) {
            needs_cast = true;
            break;
        }
    }
    if !needs_cast {
        return Ok(None);
    }

    let function = function.clone();
    let options = *options;
    let mut input = input.to_vec();

    for (i, e) in input.iter_mut().enumerate() {
        let from = try_get_dtype(expr_arena, e.node(), schema)?;
        if let Some(to) = target_dtype(i, &from)?
            && to != from
        {
            cast_expr_ir(e, &from, &to, expr_arena, cast_options)?;
        }
    }

    Ok(Some(AExpr::Function {
        function,
        input,
        options,
    }))
}

fn check_cast(from: &DataType, to: &DataType) -> PolarsResult<()> {
    polars_ensure!(
        from.can_cast_to(to) != Some(false),
        InvalidOperation: "casting from {from:?} to {to:?} not supported"
    );
    Ok(())
}

fn early_escape(type_self: &DataType, type_other: &DataType) -> Option<()> {
    match (type_self, type_other) {
        (lhs, rhs) if lhs == rhs => None,
        _ => Some(()),
    }
}

fn raise_supertype(
    function: &IRFunctionExpr,
    inputs: &[ExprIR],
    input_schema: &Schema,
    expr_arena: &Arena<AExpr>,
) -> PolarsResult<()> {
    let dtypes = inputs
        .iter()
        .map(|e| e.dtype(input_schema, expr_arena).cloned())
        .collect::<PolarsResult<Vec<_>>>()?;

    let st = dtypes
        .iter()
        .cloned()
        .map(Some)
        .reduce(|a, b| get_supertype(&a?, &b?))
        .expect("always at least 2 inputs");
    // We could get a supertype with the default options, so the input types are not allowed for this
    // specific operation.
    if st.is_some() {
        polars_bail!(InvalidOperation: "got invalid or ambiguous dtypes: '{}' in expression '{}'\
                        \n\nConsider explicitly casting your input types to resolve potential ambiguity.", format_list!(&dtypes), function);
    } else {
        polars_bail!(InvalidOperation: "could not determine supertype of: {} in expression '{}'\
                        \n\nIt might also be the case that the type combination isn't allowed in this specific operation.", format_list!(&dtypes), function);
    }
}

fn inline_implode(expr: Node, expr_arena: &mut Arena<AExpr>) -> PolarsResult<Option<AExpr>> {
    let out = match expr_arena.get(expr) {
        // INLINE
        AExpr::Cast {
            expr,
            dtype,
            options,
        } => {
            let dtype = dtype.clone();
            let options = *options;
            inline_implode(*expr, expr_arena)?.map(|expr| {
                let expr = expr_arena.add(expr);
                AExpr::Cast {
                    expr,
                    dtype: DataType::List(Box::new(dtype)),
                    options,
                }
            })
        },
        AExpr::Literal(lv) => Some(AExpr::Literal(lv.clone().implode()?)),
        _ => None,
    };

    Ok(out)
}

/// The dtype that a fill operation casts its input and fill value to: the input dtype if the fill
/// value can be cast to it losslessly, otherwise their supertype. Except for a `Null` input, using
/// the supertype is deprecated and emits a warning if `function` is given.
pub(crate) fn fill_supertype(
    type_input: &DataType,
    type_fill: &DataType,
    function: Option<&IRFunctionExpr>,
) -> Option<DataType> {
    if can_cast_to_lossless(type_input, type_fill).is_ok() {
        return Some(type_input.clone());
    }
    // @3.0: Raise instead of casting to the supertype, unless the input is `Null`.
    let st = get_supertype(type_input, type_fill)?
        .materialize_unknown(true)
        .ok()?;
    if let Some(function) = function
        && st.is_known()
        && !type_input.is_null()
    {
        polars_warn!(
            Deprecation,
            "'{function}' casts the input ({type_input}) and fill value ({type_fill}) to their \
            supertype ({st}) because the fill value cannot be cast losslessly to the input type. \
            This is deprecated and will raise an error in 3.0. Cast the input or the fill value \
            explicitly."
        );
    }
    Some(st)
}

/// Whether an integer bound fits in a decimal's integer range.
#[cfg(feature = "dtype-decimal")]
fn integer_bound_fits_decimal(value: &AnyValue<'_>, bound: i128, is_upper: bool) -> bool {
    if let Some(v) = value.extract::<i128>() {
        return if is_upper { v <= bound } else { v >= bound };
    }
    if let Some(v) = value.extract::<u128>() {
        return if is_upper {
            bound >= 0 && v <= bound as u128
        } else {
            // Unsigned integers cannot represent values below zero.
            bound <= 0
        };
    }
    false
}

/// Whether every value of integer dtype `dt` fits in `Decimal(p_to, s_to)`.
#[cfg(feature = "dtype-decimal")]
fn integer_fits_decimal(dt: &DataType, p_to: usize, s_to: usize) -> bool {
    let max_int_value = 10i128.pow((p_to - s_to) as u32) - 1;
    let min_int_value = -max_int_value;

    let Ok(dtype_max) = dt.max() else {
        return false;
    };
    let Ok(dtype_min) = dt.min() else {
        return false;
    };

    integer_bound_fits_decimal(dtype_max.value(), max_int_value, true)
        && integer_bound_fits_decimal(dtype_min.value(), min_int_value, false)
}

/// Can we cast the `from` dtype to the `to` dtype without losing information?
fn can_cast_to_lossless(to: &DataType, from: &DataType) -> PolarsResult<()> {
    let can_cast = match (to, from) {
        #[cfg(feature = "dtype-union")]
        (DataType::Union(_), DataType::Union(_)) => from.widens_to(to),
        (a, b) if a == b => true,
        (_, DataType::Null) => true,
        // Here we know the exact value, so we can report it to the user if it
        // doesn't fit:
        (to, DataType::Unknown(UnknownKind::Int(value))) => match to {
            #[cfg(feature = "dtype-decimal")]
            DataType::Decimal(to_precision, to_scale)
                if {
                    let max = 10i128.pow((to_precision - to_scale) as u32);
                    let min = -max;
                    *value < max && *value > min
                } =>
            {
                true
            },
            to if to.is_integer() && to.value_within_range(AnyValue::Int128(*value)) => true,
            // For floats, make sure it's in range where all integers convert
            // losslessly; this isn't quite every possible value that can be
            // converted losslessly, but it's good enough:
            #[cfg(feature = "dtype-f16")]
            DataType::Float16 if (*value < 2i128.pow(11)) && (*value > -(2i128.pow(11))) => true,
            DataType::Float32 if (*value < 2i128.pow(24)) && (*value > -(2i128.pow(24))) => true,
            DataType::Float64 if (*value < 2i128.pow(53)) && (*value > -(2i128.pow(53))) => true,
            // Make sure we have error message that reports the value:
            _ => polars_bail!(InvalidOperation: "cannot cast {} losslessly to {}", value, to),
        },
        (DataType::Float16, DataType::UInt8 | DataType::Int8) => true,
        (
            DataType::Float32,
            DataType::UInt8 | DataType::UInt16 | DataType::Int8 | DataType::Int16,
        ) => true,
        (
            DataType::Float64,
            DataType::UInt8
            | DataType::UInt16
            | DataType::UInt32
            | DataType::Int8
            | DataType::Int16
            | DataType::Int32,
        ) => true,
        // A float literal has no fixed width, so it takes the width of any float type.
        (to, DataType::Unknown(UnknownKind::Float)) if to.is_float() => true,
        // Handles both String and UnknownKind::Str:
        (DataType::String, from) => from.is_string(),
        (to, from) if to.is_primitive_numeric() && from.is_primitive_numeric() => {
            if let Some(upcast) = get_numeric_upcast_supertype_lossless(to, from) {
                &upcast == to
            } else {
                false
            }
        },
        #[cfg(feature = "dtype-categorical")]
        (DataType::Enum(_, _), from) => from.is_string(),
        #[cfg(feature = "dtype-categorical")]
        (DataType::Categorical(_, _), from) => from.is_string(),
        #[cfg(feature = "dtype-decimal")]
        (DataType::Decimal(p_to, s_to), DataType::Decimal(p_from, s_from)) => {
            // 1. The numbers in `from` should fit in `to`'s range.
            // 2. The scale in `from` should fit in `to`'s scale.
            ((p_to - s_to) >= (p_from - s_from)) && (s_to >= s_from)
        },
        #[cfg(feature = "dtype-decimal")]
        (DataType::Decimal(p_to, s_to), dt) if dt.is_integer() => {
            integer_fits_decimal(dt, *p_to, *s_to)
        },
        // The target unit must be at least as fine as the source unit. A cast
        // between naive and time zone aware datetimes changes their meaning.
        (DataType::Datetime(to_unit, to_tz), DataType::Datetime(from_unit, from_tz)) => {
            to_unit <= from_unit && to_tz.is_some() == from_tz.is_some()
        },
        (DataType::Duration(to_unit), DataType::Duration(from_unit)) => to_unit <= from_unit,
        (DataType::List(to), DataType::List(from)) => return can_cast_to_lossless(to, from),
        #[cfg(feature = "dtype-array")]
        (DataType::List(to), DataType::Array(from, _)) => return can_cast_to_lossless(to, from),
        // If list doesn't fit array size it'll get handled when casting
        // actually happens.
        #[cfg(feature = "dtype-array")]
        (DataType::Array(to, _), DataType::List(from)) => return can_cast_to_lossless(to, from),
        #[cfg(feature = "dtype-array")]
        (DataType::Array(to, to_count), DataType::Array(from, from_count)) => {
            if from_count != to_count {
                false
            } else {
                return can_cast_to_lossless(to, from);
            }
        },
        #[cfg(feature = "dtype-struct")]
        (DataType::Struct(to_fields), DataType::Struct(from_fields)) => {
            if to_fields.len() != from_fields.len() {
                false
            } else {
                return to_fields
                    .iter_field_refs()
                    .zip(from_fields.iter_field_refs())
                    .try_for_each(|(to_field, from_field)| {
                        polars_ensure!(
                            to_field.name == from_field.name,
                            InvalidOperation:
                            "cannot cast losslessly from {} to {}",
                            from,
                            to
                        );
                        can_cast_to_lossless(to_field.dtype, from_field.dtype)
                    });
            }
        },
        _ => false,
    };
    if !can_cast {
        polars_bail!(InvalidOperation: "cannot cast losslessly from {} to {}", from, to)
    }
    Ok(())
}
