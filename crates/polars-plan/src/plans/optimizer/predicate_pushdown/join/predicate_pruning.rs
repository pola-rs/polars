use polars_core::chunked_array::cast::CastOptions;

use super::*;
use crate::plans::aexpr::{ExprPushdownGroup, is_elementwise_rec, is_inherently_nondeterministic};
use crate::plans::optimizer::join_predicate_fusion::can_fuse_predicate;

fn commutes_with_filter(predicate: &ExprIR, expr_arena: &Arena<AExpr>) -> bool {
    matches!(
        ExprPushdownGroup::Pushable.update_with_expr_rec(
            expr_arena.get(predicate.node()),
            expr_arena,
            None,
        ),
        ExprPushdownGroup::Pushable
    ) && !is_inherently_nondeterministic(predicate.node(), expr_arena)
}

/// ON conditions may filter the non-preserved input of an outer join. The entire
/// condition must commute with filtering, including the expressions used as keys.
#[allow(clippy::too_many_arguments)]
pub(super) fn push_down_join_condition(
    input_left: &mut Node,
    input_right: &mut Node,
    schema_left: &Schema,
    schema_right: &Schema,
    options: &mut Arc<JoinOptionsIR>,
    lp_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
) -> PolarsResult<()> {
    let JoinTypeOptionsIR::CrossAndFilter { predicate } = &options.options else {
        return Ok(());
    };
    if !matches!(options.args.how, JoinType::Left | JoinType::Right)
        || !commutes_with_filter(predicate, expr_arena)
    {
        return Ok(());
    }

    let lsuffix = options.args.lsuffix().map(|s| s.as_str());
    let rsuffix = options.args.rsuffix().map(|s| s.as_str());
    let mut local = Vec::new();
    let mut pushed = Vec::new();
    for node in MintermIter::new(predicate.node(), expr_arena) {
        let origin = ExprOrigin::get_expr_origin(
            node,
            expr_arena,
            schema_left,
            schema_right,
            lsuffix,
            rsuffix,
            None,
        )?;
        let pushable = matches!(
            (&options.args.how, origin),
            (JoinType::Left, ExprOrigin::Right) | (JoinType::Right, ExprOrigin::Left)
        );
        let predicate = ExprIR::from_node(node, expr_arena);
        if pushable {
            pushed.push(predicate);
        } else {
            local.push(predicate);
        }
    }
    if pushed.is_empty() {
        return Ok(());
    }

    let input = if options.args.how == JoinType::Left {
        for predicate in &mut pushed {
            remove_suffix(predicate, expr_arena, schema_right, rsuffix);
        }
        input_right
    } else {
        for predicate in &mut pushed {
            remove_suffix(predicate, expr_arena, schema_left, lsuffix);
        }
        input_left
    };
    *input = lp_arena.add(IR::Filter {
        input: *input,
        predicate: combine_predicates(pushed, expr_arena).unwrap(),
    });
    Arc::make_mut(options).options = if let Some(predicate) = combine_predicates(local, expr_arena)
    {
        JoinTypeOptionsIR::CrossAndFilter { predicate }
    } else {
        let node = expr_arena.add(AExpr::Literal(Scalar::from(true).into()));
        let key = ExprIR::from_node(node, expr_arena);
        JoinTypeOptionsIR::Equi {
            on: vec![(key.clone(), key)],
            fused_predicate: None,
        }
    };
    Ok(())
}

/// Changes that give both sides of a join key the same dtype.
#[derive(Default)]
struct JoinKeyCasts {
    lhs: Option<KeyCast>,
    rhs: Option<KeyCast>,
}

#[cfg_attr(not(feature = "dtype-decimal"), allow(dead_code))]
enum KeyCast {
    Dtype(DataType),
    /// Use the raw Int128 value of a Decimal, scaled up by `10^upscale`.
    #[cfg(all(feature = "dtype-decimal", feature = "round_series"))]
    DecimalPhysical {
        upscale: usize,
    },
}

impl JoinKeyCasts {
    /// Comparisons accept Decimals of different scales, but join keys must have the same dtype.
    /// Returns `None` if the sides can't be given the same dtype.
    fn new(lhs: &DataType, rhs: &DataType) -> Option<Self> {
        if lhs == rhs {
            return Some(Self::default());
        }
        match (lhs, rhs) {
            #[cfg(feature = "dtype-decimal")]
            (DataType::Decimal(lhs_prec, lhs_scale), DataType::Decimal(rhs_prec, rhs_scale)) => {
                let scale = *lhs_scale.max(rhs_scale);
                let prec = (lhs_prec - lhs_scale).max(rhs_prec - rhs_scale) + scale;
                if prec > polars_compute::decimal::DEC128_MAX_PREC {
                    // No Decimal holds both sides, so join on the raw values at the larger scale.
                    #[cfg(feature = "round_series")]
                    return Some(Self {
                        lhs: Some(KeyCast::DecimalPhysical {
                            upscale: scale - lhs_scale,
                        }),
                        rhs: Some(KeyCast::DecimalPhysical {
                            upscale: scale - rhs_scale,
                        }),
                    });
                    #[cfg(not(feature = "round_series"))]
                    return None;
                }
                let dtype = DataType::Decimal(prec, scale);
                Some(Self {
                    lhs: (*lhs != dtype).then(|| KeyCast::Dtype(dtype.clone())),
                    rhs: (*rhs != dtype).then_some(KeyCast::Dtype(dtype)),
                })
            },
            _ => None,
        }
    }

    fn apply(self, lhs: &mut Node, rhs: &mut Node, expr_arena: &mut Arena<AExpr>) {
        for (node, cast) in [(lhs, self.lhs), (rhs, self.rhs)] {
            let Some(cast) = cast else {
                continue;
            };
            *node = match cast {
                KeyCast::Dtype(dtype) => expr_arena.add(AExpr::Cast {
                    expr: *node,
                    dtype,
                    options: CastOptions::Overflowing,
                }),
                #[cfg(all(feature = "dtype-decimal", feature = "round_series"))]
                KeyCast::DecimalPhysical { upscale } => {
                    decimal_physical_key(*node, upscale, expr_arena)
                },
            };
        }
    }
}

/// The raw Int128 value of a Decimal, scaled up by `10^upscale`. Values that would need more
/// than 38 digits are larger than any Decimal on the other side, so they are capped there
/// instead of overflowing.
#[cfg(all(feature = "dtype-decimal", feature = "round_series"))]
fn decimal_physical_key(node: Node, upscale: usize, expr_arena: &mut Arena<AExpr>) -> Node {
    use polars_compute::decimal::DEC128_MAX_PREC;

    let physical = AExprBuilder::function(
        vec![ExprIR::from_node(node, expr_arena)],
        IRFunctionExpr::ToPhysical,
        expr_arena,
    );
    if upscale == 0 {
        return physical.node();
    }
    let bound = 10i128.pow((DEC128_MAX_PREC - upscale) as u32);
    let min = AExprBuilder::lit_scalar(Scalar::from(-bound), expr_arena);
    let max = AExprBuilder::lit_scalar(Scalar::from(bound), expr_arena);
    let factor = AExprBuilder::lit_scalar(Scalar::from(10i128.pow(upscale as u32)), expr_arena);
    AExprBuilder::function(
        vec![
            physical.expr_ir_retain_name(expr_arena),
            min.expr_ir_retain_name(expr_arena),
            max.expr_ir_retain_name(expr_arena),
        ],
        IRFunctionExpr::Clip {
            has_min: true,
            has_max: true,
        },
        expr_arena,
    )
    .multiply(factor, expr_arena)
    .node()
}

#[cfg(feature = "iejoin")]
/// Removes all inequality filters that can be used as iejoin conditions from `acc_predicates`.
pub fn take_iejoin_compatible_filters(
    acc_predicates: &mut PlIndexMap<PlSmallStr, ExprIR>,
    expr_arena: &mut Arena<AExpr>,
    schema_left: &Schema,
    schema_right: &Schema,
    output_schema: &Schema,
    lsuffix: Option<&str>,
    rsuffix: Option<&str>,
) -> PolarsResult<Vec<IEJoinCompatiblePredicate>> {
    let predicates = take_predicates_mut(acc_predicates, expr_arena, |ae, ae_node, expr_arena| {
        Ok(match ae {
            AExpr::BinaryExpr { left, op, right } => {
                if to_inequality_operator(op).is_none() {
                    return Ok(None);
                }

                let left_origin = ExprOrigin::get_expr_origin(
                    *left,
                    expr_arena,
                    schema_left,
                    schema_right,
                    lsuffix,
                    rsuffix,
                    None, // is_coalesced_to_right
                )?;

                let right_origin = ExprOrigin::get_expr_origin(
                    *right,
                    expr_arena,
                    schema_left,
                    schema_right,
                    lsuffix,
                    rsuffix,
                    None,
                )?;

                let (input_lhs, input_rhs, op) = match (left_origin, right_origin) {
                    (ExprOrigin::Left, ExprOrigin::Right) => (*left, *right, *op),
                    (ExprOrigin::Right, ExprOrigin::Left) => {
                        (*right, *left, op.swap_operands().unwrap())
                    },
                    _ => return Ok(None),
                };

                let ctx = ToFieldContext::new(expr_arena, output_schema);
                let dtype_lhs = expr_arena.get(input_lhs).to_dtype(&ctx)?;
                let dtype_rhs = expr_arena.get(input_rhs).to_dtype(&ctx)?;
                let is_supported_type = |dtype: &DataType| {
                    !dtype.is_nested()
                        && dtype.to_physical().is_primitive_numeric()
                        && !dtype.is_categorical()
                };

                // IEJoin only supports physical representations whose ordering matches the
                // logical dtype. Categorical codes are in first-appearance order, whereas
                // Categorical comparisons are lexical.
                if !is_supported_type(&dtype_lhs) || !is_supported_type(&dtype_rhs) {
                    return Ok(None);
                }
                let Some(casts) = JoinKeyCasts::new(&dtype_lhs, &dtype_rhs) else {
                    return Ok(None);
                };

                let pred = IEJoinCompatiblePredicate {
                    input_lhs,
                    input_rhs,
                    ie_op: to_inequality_operator(&op).unwrap(),
                    source_node: ae_node,
                };
                Some((pred, casts))
            },
            _ => None,
        })
    })?;

    return Ok(predicates
        .map(|(mut pred, casts)| {
            casts.apply(&mut pred.input_lhs, &mut pred.input_rhs, expr_arena);
            pred
        })
        .collect());

    fn to_inequality_operator(op: &Operator) -> Option<InequalityOperator> {
        match op {
            Operator::Lt => Some(InequalityOperator::Lt),
            Operator::LtEq => Some(InequalityOperator::LtEq),
            Operator::Gt => Some(InequalityOperator::Gt),
            Operator::GtEq => Some(InequalityOperator::GtEq),
            _ => None,
        }
    }
}

#[cfg(feature = "iejoin")]
pub fn take_double_bounded_range_join_filter(
    acc_predicates: &mut PlIndexMap<PlSmallStr, ExprIR>,
    expr_arena: &mut Arena<AExpr>,
    schema_left: &Schema,
    schema_right: &Schema,
    output_schema: &Schema,
    lsuffix: Option<&str>,
    rsuffix: Option<&str>,
    dedup: &mut PredicateDedupState,
) -> PolarsResult<Option<(IEJoinCompatiblePredicate, IEJoinCompatiblePredicate, bool)>> {
    use InequalityOperator::*;

    let ie_join_filters = take_iejoin_compatible_filters(
        acc_predicates,
        expr_arena,
        schema_left,
        schema_right,
        output_schema,
        lsuffix,
        rsuffix,
    )?;

    let (lower_idx, upper_idx, left_is_bounded_side) = 'bound_preds: {
        let mut l_stack = Vec::new();
        let mut r_stack = Vec::new();
        let mut exprs_eq = |e1, e2| {
            AExpr::is_expr_equal_to_amortized(e1, e2, expr_arena, &mut l_stack, &mut r_stack)
        };
        for (idx1, pred1) in ie_join_filters.iter().enumerate() {
            for (idx2, pred2) in ie_join_filters
                .iter()
                .enumerate()
                .take_while(|(idx2, _)| *idx2 < idx1)
            {
                let lhs_expr1 = expr_arena.get(pred1.input_lhs);
                let lhs_expr2 = expr_arena.get(pred2.input_lhs);
                let rhs_expr1 = expr_arena.get(pred1.input_rhs);
                let rhs_expr2 = expr_arena.get(pred2.input_rhs);
                let op1_is_less = matches!(pred1.ie_op, LtEq | Lt);
                let op2_is_less = matches!(pred2.ie_op, LtEq | Lt);
                let lhs_exprs_eq = exprs_eq(lhs_expr1, lhs_expr2);
                let rhs_exprs_eq = exprs_eq(rhs_expr1, rhs_expr2);
                if lhs_exprs_eq && !op1_is_less && op2_is_less {
                    break 'bound_preds (idx1, idx2, true);
                } else if lhs_exprs_eq && op1_is_less && !op2_is_less {
                    break 'bound_preds (idx2, idx1, true);
                } else if rhs_exprs_eq && op1_is_less && !op2_is_less {
                    break 'bound_preds (idx1, idx2, false);
                } else if rhs_exprs_eq && !op1_is_less && op2_is_less {
                    break 'bound_preds (idx2, idx1, false);
                }
            }
        }
        // No compatible filters found
        for pred in ie_join_filters.into_iter() {
            insert_predicate_dedup(
                acc_predicates,
                &ExprIR::from_node(pred.source_node, expr_arena),
                expr_arena,
                dedup,
            );
        }
        return Ok(None);
    };

    let mut bound_lower = None;
    let mut bound_upper = None;
    for (idx, pred) in ie_join_filters.into_iter().enumerate() {
        if idx == lower_idx {
            bound_lower = Some(pred);
        } else if idx == upper_idx {
            bound_upper = Some(pred);
        } else {
            insert_predicate_dedup(
                acc_predicates,
                &ExprIR::from_node(pred.source_node, expr_arena),
                expr_arena,
                dedup,
            );
        }
    }
    Ok(Some((
        bound_lower.unwrap(),
        bound_upper.unwrap(),
        left_is_bounded_side,
    )))
}

/// Removes all filters that can be used as nested loop join conditions from `acc_predicates`.
///
/// Note that filters that refer only to a single side are not removed so that they can be pushed
/// into the LHS/RHS tables.
pub fn take_nested_loop_join_compatible_filters(
    acc_predicates: &mut PlIndexMap<PlSmallStr, ExprIR>,
    expr_arena: &mut Arena<AExpr>,
    schema_left: &Schema,
    schema_right: &Schema,
    lsuffix: Option<&str>,
    rsuffix: Option<&str>,
) -> PolarsResult<indexmap::map::IntoValues<Node, Node>> {
    take_predicates_mut(acc_predicates, expr_arena, |_ae, ae_node, expr_arena| {
        Ok(
            match ExprOrigin::get_expr_origin(
                ae_node,
                expr_arena,
                schema_left,
                schema_right,
                lsuffix,
                rsuffix,
                None,
            )? {
                // Leave single-origin exprs as they get pushed to the left/right tables individually.
                ExprOrigin::Left | ExprOrigin::Right | ExprOrigin::None => None,
                _ => Some(ae_node),
            },
        )
    })
}

/// Removes predicates from the map according to a function.
pub fn take_predicates_mut<F, T>(
    acc_predicates: &mut PlIndexMap<PlSmallStr, ExprIR>,
    expr_arena: &mut Arena<AExpr>,
    take_predicate: F,
) -> PolarsResult<indexmap::map::IntoValues<Node, T>>
where
    F: Fn(&AExpr, Node, &Arena<AExpr>) -> PolarsResult<Option<T>>,
{
    let mut selected_predicates: PlIndexMap<Node, T> = init_indexmap(None);

    for predicate in acc_predicates.values() {
        for node in MintermIter::new(predicate.node(), expr_arena) {
            let ae = expr_arena.get(node);

            if let Some(t) = take_predicate(ae, node, expr_arena)? {
                selected_predicates.insert(node, t);
            }
        }
    }

    if !selected_predicates.is_empty() {
        remove_min_terms(acc_predicates, expr_arena, &|node| {
            selected_predicates.contains_key(node)
        });
    }

    return Ok(selected_predicates.into_values());

    #[inline(never)]
    fn remove_min_terms(
        acc_predicates: &mut PlIndexMap<PlSmallStr, ExprIR>,
        expr_arena: &mut Arena<AExpr>,
        should_remove: &dyn Fn(&Node) -> bool,
    ) {
        let mut remove_keys = PlIndexSet::new();
        let mut nodes_scratch = vec![];

        for (k, predicate) in acc_predicates.iter_mut() {
            let mut has_removed = false;

            nodes_scratch.clear();
            nodes_scratch.extend(
                MintermIter::new(predicate.node(), expr_arena).filter(|node| {
                    let remove = should_remove(node);
                    has_removed |= remove;
                    !remove
                }),
            );

            if nodes_scratch.is_empty() {
                remove_keys.insert(k.clone());
                continue;
            };

            if has_removed {
                let new_predicate_node = nodes_scratch
                    .drain(..)
                    .reduce(|left, right| {
                        expr_arena.add(AExpr::BinaryExpr {
                            left,
                            op: Operator::And,
                            right,
                        })
                    })
                    .unwrap();

                *predicate = ExprIR::from_node(new_predicate_node, expr_arena);
            }
        }

        for k in remove_keys {
            let v = acc_predicates.swap_remove(&k);
            assert!(v.is_some());
        }
    }
}

/// The side whose row must be present when `name`, an output column, is not null. A coalesced
/// key of a full join takes its value from either input, so it implies neither side.
pub(super) fn non_null_side_for_column(
    name: &str,
    schema_left: &Schema,
    schema_right: &Schema,
    options: &JoinOptionsIR,
) -> ExprOrigin {
    let coalesced_key = |name: &str| {
        options.args.should_coalesce() && options.options.left_on().any(|e| e.output_name() == name)
    };
    match options.args.how {
        JoinType::Full if coalesced_key(name) => ExprOrigin::None,
        JoinType::Right => ExprOrigin::get_column_origin(
            name,
            schema_left,
            schema_right,
            options.args.lsuffix().map(|s| s.as_str()),
            options.args.rsuffix().map(|s| s.as_str()),
            Some(&coalesced_key),
        )
        .unwrap(),
        _ => ExprOrigin::get_column_origin(
            name,
            schema_left,
            schema_right,
            options.args.lsuffix().map(|s| s.as_str()),
            options.args.rsuffix().map(|s| s.as_str()),
            None,
        )
        .unwrap(),
    }
}

/// Whether the join condition allows the join to become stricter. With a non-equality
/// component, `left_on`/`right_on` are not equality keys, so the coalesced key columns
/// can't be mapped to the new join type. A stricter join lets filters reach its inputs, so
/// the match condition must also give the same result on filtered inputs.
pub(super) fn join_condition_allows_downgrade(
    options: &JoinOptionsIR,
    expr_arena: &Arena<AExpr>,
) -> bool {
    if options.is_pure_equi() {
        return true;
    }
    if options.args.should_coalesce() || options.options.has_fused_predicate() {
        return false;
    }
    match &options.options {
        JoinTypeOptionsIR::CrossAndFilter { predicate } => {
            commutes_with_filter(predicate, expr_arena)
        },
        condition => condition
            .left_on()
            .chain(condition.right_on())
            .all(|e| commutes_with_filter(e, expr_arena)),
    }
}

/// The join sides on which `acc_predicates` drop the rows that are null.
fn non_null_side(
    acc_predicates: &PlIndexMap<PlSmallStr, ExprIR>,
    schema_left: &Schema,
    schema_right: &Schema,
    options: &JoinOptionsIR,
    expr_arena: &Arena<AExpr>,
) -> ExprOrigin {
    let mut non_null_side = ExprOrigin::None;
    for predicate in acc_predicates.values() {
        for node in MintermIter::new(predicate.node(), expr_arena) {
            predicate_non_null_column_outputs(node, expr_arena, &mut |non_null_column| {
                non_null_side |=
                    non_null_side_for_column(non_null_column, schema_left, schema_right, options);
            });
        }
    }
    non_null_side
}

/// Makes an outer join with a non-equi condition stricter when `acc_predicates` drop the rows
/// that are null on one side. This runs before the condition is pushed down and the join
/// algorithm is picked, so both see the new join type. The join keeps its columns, so the
/// output schema does not change. Joins that must be validated are left to
/// `try_rewrite_join_type`, as a cross join can't validate.
pub(super) fn try_downgrade_non_equi_join(
    schema_left: &Schema,
    schema_right: &Schema,
    options: &mut Arc<JoinOptionsIR>,
    acc_predicates: &PlIndexMap<PlSmallStr, ExprIR>,
    expr_arena: &Arena<AExpr>,
) {
    if options.is_pure_equi()
        || options.args.validation.needs_checks()
        || !join_condition_allows_downgrade(options, expr_arena)
    {
        return;
    }
    let side = non_null_side(
        acc_predicates,
        schema_left,
        schema_right,
        options,
        expr_arena,
    );
    let Some(new_join_type) = downgraded_join_type(&options.args.how, side) else {
        return;
    };
    let options = Arc::make_mut(options);
    options.args.how = match (new_join_type, &options.options) {
        // An inner join keeps its condition in this form.
        (JoinType::Inner, JoinTypeOptionsIR::CrossAndFilter { .. }) => JoinType::Cross,
        #[cfg(feature = "iejoin")]
        (JoinType::Inner, JoinTypeOptionsIR::IEJoin { .. }) => JoinType::IEJoin,
        #[cfg(feature = "iejoin")]
        (JoinType::Inner, JoinTypeOptionsIR::Range { .. }) => JoinType::Range,
        (new_join_type, _) => new_join_type,
    };
}

/// The stricter join an outer join becomes when a filter above it drops rows that are null
/// on `non_null_side`.
pub(super) fn downgraded_join_type(how: &JoinType, non_null_side: ExprOrigin) -> Option<JoinType> {
    match non_null_side {
        ExprOrigin::Both => Some(JoinType::Inner),

        ExprOrigin::Left => match how {
            JoinType::Full => Some(JoinType::Left),
            JoinType::Right => Some(JoinType::Inner),
            _ => None,
        },

        ExprOrigin::Right => match how {
            JoinType::Full => Some(JoinType::Right),
            JoinType::Left => Some(JoinType::Inner),
            _ => None,
        },

        ExprOrigin::None => None,
    }
}

/// Attempts to rewrite the join-type based on NULL-removing filters.
///
/// Changing between some join types may cause the output column order to change. If this is the
/// case, a Vec of column selectors will be returned that restore the original column order.
#[expect(clippy::too_many_arguments)]
pub fn try_rewrite_join_type(
    schema_left: &Arc<Schema>,
    schema_right: &Arc<Schema>,
    output_schema: &mut Arc<Schema>,
    options: &mut Arc<JoinOptionsIR>,
    left_on: &mut Vec<ExprIR>,
    right_on: &mut Vec<ExprIR>,
    acc_predicates: &mut PlIndexMap<PlSmallStr, ExprIR>,
    expr_arena: &mut Arena<AExpr>,
    streaming: bool,
    dedup: &mut PredicateDedupState,
) -> PolarsResult<Option<(Vec<ExprIR>, Arc<Schema>)>> {
    // A non-equi condition is attached directly to the join, so this must still run even
    // with nothing pushed down from above.
    let has_attached_predicate =
        matches!(&options.options, JoinTypeOptionsIR::CrossAndFilter { .. }) || {
            #[cfg(feature = "iejoin")]
            {
                matches!(
                    &options.options,
                    JoinTypeOptionsIR::IEJoin { .. } | JoinTypeOptionsIR::Range { .. }
                )
            }
            #[cfg(not(feature = "iejoin"))]
            {
                false
            }
        };
    if acc_predicates.is_empty() && !has_attached_predicate {
        return Ok(None);
    }

    let suffix = options.args.suffix().clone();

    // * Cross -> Inner | RangeJoin | IEJoin
    // * IEJoin -> Inner
    //
    // Note: The join rewrites here all maintain output column ordering, hence this does not need
    // to return any post-select (inserted inner joins will use JoinCoalesce::KeepColumns).
    (|| {
        // Outer ON conditions must be fully captured by the selected join algorithm.
        let is_outer_non_equi = matches!(
            options.args.how,
            JoinType::Left | JoinType::Right | JoinType::Full
        ) && options.is_non_equi();

        if is_outer_non_equi {
            if !try_rewrite_outer_equi_join(
                schema_left,
                schema_right,
                output_schema,
                options,
                left_on,
                right_on,
                expr_arena,
                streaming,
            )? {
                #[cfg(feature = "iejoin")]
                try_rewrite_outer_iejoin(
                    schema_left,
                    schema_right,
                    output_schema,
                    options,
                    left_on,
                    right_on,
                    expr_arena,
                )?;
            }
            return PolarsResult::Ok(());
        }

        let is_rewrite_candidate = match &options.options {
            // non-equi joins
            JoinTypeOptionsIR::CrossAndFilter { .. } => true,
            // Range joins
            #[cfg(feature = "iejoin")]
            JoinTypeOptionsIR::IEJoin { .. } | JoinTypeOptionsIR::Range { .. } => true,
            _ => options.args.how.is_cross(),
        };
        if !is_rewrite_candidate {
            return PolarsResult::Ok(());
        }

        let lsuffix = options.args.lsuffix().cloned();
        let rsuffix = options.args.rsuffix().cloned();

        if matches!(&options.options, JoinTypeOptionsIR::CrossAndFilter { .. }) {
            let JoinTypeOptionsIR::CrossAndFilter { predicate } =
                std::mem::take(&mut Arc::make_mut(options).options)
            else {
                unreachable!()
            };

            insert_predicate_dedup(acc_predicates, &predicate, expr_arena, dedup);
        }

        // We are in a cross join + filter
        // Try converting to inner join
        assert!(matches!(options.args.how, JoinType::Cross));
        for key_op in [Operator::Eq, Operator::EqValidity] {
            let equality_conditions = take_equi_join_keys(
                acc_predicates,
                expr_arena,
                schema_left,
                schema_right,
                output_schema,
                lsuffix.as_deref(),
                rsuffix.as_deref(),
                key_op,
            )?;

            if !equality_conditions.is_empty() {
                let join_options = Arc::make_mut(options);
                join_options.args.how = JoinType::Inner;
                join_options.args.coalesce = JoinCoalesce::KeepColumns;
                join_options.args.nulls_equal = key_op == Operator::EqValidity;
                push_equi_join_keys(
                    equality_conditions,
                    expr_arena,
                    schema_left,
                    schema_right,
                    lsuffix.as_deref(),
                    rsuffix.as_deref(),
                    left_on,
                    right_on,
                );
                return Ok(());
            }
        }

        // Try converting cross join to double-bounded RangeJoin.
        #[cfg(feature = "iejoin")]
        if streaming && matches!(options.args.maintain_order, MaintainOrderJoin::None) {
            assert!(left_on.is_empty());
            let range_predicate = take_double_bounded_range_join_filter(
                acc_predicates,
                expr_arena,
                schema_left,
                schema_right,
                output_schema,
                lsuffix.as_deref(),
                rsuffix.as_deref(),
                dedup,
            )?;
            if let Some((bound_lower, bound_upper, left_is_point)) = range_predicate {
                let mut lexpr_lower = ExprIR::from_node(bound_lower.input_lhs, expr_arena);
                remove_suffix(
                    &mut lexpr_lower,
                    expr_arena,
                    schema_left,
                    lsuffix.as_deref(),
                );
                left_on.push(lexpr_lower);
                let mut rexpr_lower = ExprIR::from_node(bound_lower.input_rhs, expr_arena);
                remove_suffix(
                    &mut rexpr_lower,
                    expr_arena,
                    schema_right,
                    rsuffix.as_deref(),
                );
                right_on.push(rexpr_lower);
                let expr_eq = |e1, e2| {
                    AExpr::is_expr_equal_to(expr_arena.get(e1), expr_arena.get(e2), expr_arena)
                };
                if left_is_point {
                    debug_assert!(expr_eq(bound_lower.input_lhs, bound_upper.input_lhs));
                    let mut rexpr_upper = ExprIR::from_node(bound_upper.input_rhs, expr_arena);
                    remove_suffix(
                        &mut rexpr_upper,
                        expr_arena,
                        schema_right,
                        rsuffix.as_deref(),
                    );
                    right_on.push(rexpr_upper);
                } else {
                    debug_assert!(expr_eq(bound_lower.input_rhs, bound_upper.input_rhs));
                    let mut lexpr_upper = ExprIR::from_node(bound_upper.input_lhs, expr_arena);
                    remove_suffix(
                        &mut lexpr_upper,
                        expr_arena,
                        schema_left,
                        lsuffix.as_deref(),
                    );
                    left_on.push(lexpr_upper);
                }

                let join_options = Arc::make_mut(options);
                join_options.args.how = JoinType::Range;
                join_options.options = JoinTypeOptionsIR::Range {
                    ie_options: IEJoinOptions {
                        operator1: bound_lower.ie_op,
                        operator2: Some(bound_upper.ie_op),
                    },
                    left_on: left_on.clone(),
                    right_on: right_on.clone(),
                };
                return Ok(());
            }
        }

        // Try converting cross join to IEJoin.
        #[cfg(feature = "iejoin")]
        if matches!(options.args.maintain_order, MaintainOrderJoin::None) {
            let ie_conditions = take_iejoin_compatible_filters(
                acc_predicates,
                expr_arena,
                schema_left,
                schema_right,
                output_schema,
                lsuffix.as_deref(),
                rsuffix.as_deref(),
            )?;

            // If there is only one predicate, prefer lowering to a single-bounded range-join
            if ie_conditions.len() == 1 && streaming {
                let pred = ie_conditions.into_iter().next().unwrap();
                let mut lexpr = ExprIR::from_node(pred.input_lhs, expr_arena);
                remove_suffix(&mut lexpr, expr_arena, schema_left, lsuffix.as_deref());
                left_on.push(lexpr);
                let mut rexpr = ExprIR::from_node(pred.input_rhs, expr_arena);
                remove_suffix(&mut rexpr, expr_arena, schema_right, rsuffix.as_deref());
                right_on.push(rexpr);

                let join_options = Arc::make_mut(options);
                join_options.args.how = JoinType::Range;
                join_options.options = JoinTypeOptionsIR::Range {
                    ie_options: IEJoinOptions {
                        operator1: pred.ie_op,
                        operator2: None,
                    },
                    left_on: left_on.clone(),
                    right_on: right_on.clone(),
                };
                return Ok(());
            }

            let mut ie_options = IEJoinOptions::default();

            for IEJoinCompatiblePredicate {
                input_lhs,
                input_rhs,
                ie_op,
                source_node,
            } in ie_conditions
            {
                let join_options = Arc::make_mut(options);
                join_options.args.how = JoinType::IEJoin;

                if left_on.len() >= IEJOIN_MAX_PREDICATES {
                    // Important: Place these back into acc_predicates.
                    insert_predicate_dedup(
                        acc_predicates,
                        &ExprIR::from_node(source_node, expr_arena),
                        expr_arena,
                        dedup,
                    );
                } else {
                    let mut lexpr = ExprIR::from_node(input_lhs, expr_arena);
                    remove_suffix(&mut lexpr, expr_arena, schema_left, lsuffix.as_deref());
                    left_on.push(lexpr);
                    let mut rexpr = ExprIR::from_node(input_rhs, expr_arena);
                    remove_suffix(&mut rexpr, expr_arena, schema_right, rsuffix.as_deref());
                    right_on.push(rexpr);

                    match left_on.len() {
                        1 => ie_options.operator1 = ie_op,
                        2 => ie_options.operator2 = Some(ie_op),
                        _ => unreachable!("{}", IEJOIN_MAX_PREDICATES),
                    };
                }
            }

            if options.args.how == JoinType::IEJoin {
                let join_options = Arc::make_mut(options);
                join_options.options = JoinTypeOptionsIR::IEJoin {
                    ie_options,
                    left_on: left_on.clone(),
                    right_on: right_on.clone(),
                };
                return Ok(());
            }
        }

        debug_assert_eq!(options.args.how, JoinType::Cross);

        if options.args.how != JoinType::Cross {
            return Ok(());
        }

        if streaming {
            return Ok(());
        }

        let Some(nested_loop_predicates) = take_nested_loop_join_compatible_filters(
            acc_predicates,
            expr_arena,
            schema_left,
            schema_right,
            lsuffix.as_deref(),
            rsuffix.as_deref(),
        )?
        .reduce(|left, right| {
            expr_arena.add(AExpr::BinaryExpr {
                left,
                op: Operator::And,
                right,
            })
        }) else {
            return Ok(());
        };

        let existing = std::mem::replace(
            &mut Arc::make_mut(options).options,
            JoinTypeOptionsIR::CrossAndFilter {
                predicate: ExprIR::from_node(nested_loop_predicates, expr_arena),
            },
        );
        // Important
        assert!(
            matches!(existing, JoinTypeOptionsIR::Equi { ref on, fused_predicate: None } if on.is_empty())
        );

        Ok(())
    })()?;

    // The rewrites below reason about `left_on`/`right_on` as equality keys, which does
    // not hold when the match condition has a non-equality component.
    if options.is_non_equi() {
        return Ok(None);
    }

    // Only equality keys reach here; the non-equi paths install their own condition above.
    Arc::make_mut(options)
        .options
        .set_keys(left_on.clone(), right_on.clone());

    if !matches!(
        &options.args.how,
        JoinType::Full | JoinType::Left | JoinType::Right
    ) {
        return Ok(None);
    }

    let should_coalesce = options.args.should_coalesce();

    /// Note: This may panic if `args.should_coalesce()` is false.
    macro_rules! lhs_input_column_keys_iter {
        () => {{
            left_on.iter().map(|expr| {
                let node = match expr_arena.get(expr.node()) {
                    AExpr::Cast {
                        expr,
                        dtype: _,
                        options: _,
                    } if should_coalesce => *expr,

                    _ => expr.node(),
                };

                let AExpr::Column(name) = expr_arena.get(node) else {
                    // All keys should be columns when coalesce=True
                    unreachable!()
                };

                name.clone()
            })
        }};
    }

    let mut coalesced_to_right: PlIndexSet<PlSmallStr> = Default::default();
    if options.args.should_coalesce() && matches!(options.args.how, JoinType::Right) {
        coalesced_to_right = lhs_input_column_keys_iter!().collect();
    }

    let side = non_null_side(
        acc_predicates,
        schema_left,
        schema_right,
        options,
        expr_arena,
    );
    let Some(new_join_type) = downgraded_join_type(&options.args.how, side) else {
        return Ok(None);
    };

    // Materialize JoinSpecific before changing the join type.
    let coalesce = if should_coalesce {
        JoinCoalesce::CoalesceColumns
    } else {
        JoinCoalesce::KeepColumns
    };
    let original_join_type = options.args.how.clone();

    // A coalescing right join keeps the right keys and drops the left keys, which can
    // introduce a suffix collision when changing to or from that join type.
    let new_output_schema = if matches!(original_join_type, JoinType::Right)
        || matches!(new_join_type, JoinType::Right)
    {
        let mut candidate = (**options).clone();
        candidate.args.how = new_join_type.clone();
        candidate.args.coalesce = coalesce;
        match det_join_schema(schema_left, schema_right, &candidate) {
            Err(PolarsError::Duplicate(_)) => return Ok(None),
            result => Some(result?),
        }
    } else {
        None
    };

    let options = Arc::make_mut(options);
    options.args.how = new_join_type.clone();
    options.args.coalesce = coalesce;
    let original_output_schema = match new_output_schema {
        Some(schema) => std::mem::replace(output_schema, schema),
        None => {
            debug_assert_eq!(
                output_schema,
                &det_join_schema(schema_left, schema_right, options).unwrap()
            );
            output_schema.clone()
        },
    };

    // Maps the original join output names to the new join output names (used for mapping column
    // references of the predicates).
    let mut original_to_new_names_map: PlIndexMap<PlSmallStr, PlSmallStr> = Default::default();
    // Original join output names whose new column has another dtype.
    let mut original_to_new_casts: PlIndexMap<PlSmallStr, DataType> = Default::default();
    // Projects the new join output table back into the original join output table.
    let mut project_to_original: Option<Vec<ExprIR>> = None;

    if options.args.should_coalesce() {
        // If we changed join types between a coalescing right-join, we need to do a select() to restore the column
        // order of the original join type. The column references in the predicates may also need to be changed.
        match (&original_join_type, &new_join_type) {
            (JoinType::Right, JoinType::Right) => unreachable!(),

            // Right-join rewritten to inner-join.
            //
            // E.g.
            // Left:  | a | b | c |
            // Right: | a | b | c |
            //
            // right_join(left_on='a', right_on='b'): |  b | c | a | *b_right | c_right |
            // inner_join(left_on='a', right_on='b'): | *a | b | c |  a_right | c_right |
            // note: '*' means coalesced key output column
            //
            // project_to_original: | col(b) | col(c) | col(a_right).alias(a) | col(a).alias(b_right) | col(c_right) |
            // original_to_new_names_map: {'a': 'a_right', 'b_right': 'a'}
            //
            (JoinType::Right, JoinType::Inner) => {
                let mut join_output_key_selectors = PlIndexMap::with_capacity(right_on.len());

                for (l, r) in left_on.iter().zip(right_on.iter()) {
                    // Unwrap any Cast expressions that may have been inserted for type coercion.
                    // For non full-joins coalesce can still insert casts into the key exprs.
                    let l_node = match expr_arena.get(l.node()) {
                        AExpr::Cast {
                            expr,
                            dtype: _,
                            options: _,
                        } if should_coalesce => *expr,
                        _ => l.node(),
                    };
                    let r_node = match expr_arena.get(r.node()) {
                        AExpr::Cast {
                            expr,
                            dtype: _,
                            options: _,
                        } if should_coalesce => *expr,
                        _ => r.node(),
                    };

                    let (AExpr::Column(lhs_input_key), AExpr::Column(rhs_input_key)) =
                        (expr_arena.get(l_node), expr_arena.get(r_node))
                    else {
                        // `should_coalesce() == true` should guarantee all are columns.
                        unreachable!()
                    };

                    let original_key_output_name: PlSmallStr = if let Some(rs) =
                        options.args.rsuffix()
                        && schema_left.contains(rhs_input_key.as_str())
                        && !coalesced_to_right.contains(rhs_input_key.as_str())
                    {
                        format_pl_smallstr!("{rhs_input_key}{rs}")
                    } else {
                        rhs_input_key.clone()
                    };

                    let new_key_output_name = lhs_input_key.clone();
                    let rhs_input_key = rhs_input_key.clone();

                    let mut node = expr_arena.add(AExpr::Column(new_key_output_name.clone()));
                    // The right-join outputs the right key, which can have another dtype.
                    let rhs_dtype = schema_right.get(&rhs_input_key).unwrap();
                    let dtypes_differ = schema_left.get(&new_key_output_name).unwrap() != rhs_dtype;
                    if dtypes_differ {
                        node = expr_arena.add(AExpr::Cast {
                            expr: node,
                            dtype: rhs_dtype.clone(),
                            options: CastOptions::Overflowing,
                        });
                        original_to_new_casts
                            .insert(original_key_output_name.clone(), rhs_dtype.clone());
                    }
                    let mut ae = ExprIR::from_node(node, expr_arena);

                    if original_key_output_name != new_key_output_name || dtypes_differ {
                        original_to_new_names_map.insert(
                            original_key_output_name.clone(),
                            new_key_output_name.clone(),
                        );
                    }
                    if original_key_output_name != new_key_output_name {
                        // E.g. left_on=col(a), right_on=col(b)
                        // rhs_output_key = 'b', lhs_input_key = 'a', the original right-join is supposed to output 'b'.
                        ae.set_alias(original_key_output_name)
                    }

                    join_output_key_selectors.insert(rhs_input_key, ae);
                }

                let mut column_selectors: Vec<ExprIR> = Vec::with_capacity(output_schema.len());

                for lhs_input_col in schema_left.iter_names() {
                    if coalesced_to_right.contains(lhs_input_col) {
                        continue;
                    }

                    let node = expr_arena.add(AExpr::Column(lhs_input_col.clone()));
                    column_selectors.push(ExprIR::from_node(node, expr_arena));
                }

                for rhs_input_col in schema_right.iter_names() {
                    let expr = if let Some(expr) = join_output_key_selectors.get(rhs_input_col) {
                        expr.clone()
                    } else if let Some(rs) = options.args.rsuffix()
                        && schema_left.contains(rhs_input_col)
                    {
                        let new_join_output_name = format_pl_smallstr!("{rhs_input_col}{rs}");

                        let node = expr_arena.add(AExpr::Column(new_join_output_name.clone()));
                        let mut expr = ExprIR::from_node(node, expr_arena);

                        // The column with the same name from the LHS is not projected in the original
                        // right-join, so we alias to remove the suffix that was added from the inner-join.
                        if coalesced_to_right.contains(rhs_input_col.as_str()) {
                            original_to_new_names_map
                                .insert(rhs_input_col.clone(), new_join_output_name);
                            expr.set_alias(rhs_input_col.clone());
                        }

                        expr
                    } else {
                        let node = expr_arena.add(AExpr::Column(rhs_input_col.clone()));
                        ExprIR::from_node(node, expr_arena)
                    };

                    column_selectors.push(expr)
                }

                assert_eq!(column_selectors.len(), output_schema.len());
                assert_eq!(column_selectors.len(), original_output_schema.len());

                if cfg!(debug_assertions) {
                    assert!(
                        column_selectors
                            .iter()
                            .zip(original_output_schema.iter_names())
                            .all(|(l, r)| l.output_name() == r)
                    )
                }

                project_to_original = Some(column_selectors)
            },

            // Full-join rewritten to right-join
            //
            // E.g.
            // Left:  | a | b | c |
            // Right: | a | b | c |
            //
            // full_join(left_on='a', right_on='b'):  | *a | b | c |  a_right | c_right |
            // right_join(left_on='a', right_on='b'): |  b | c | a | *b_right | c_right |
            // note: '*' means coalesced key output column
            //
            // project_to_original: | col(b_right).alias(a) | col(b) | col(c) | col(a).alias(a_right) | col(c_right) |
            // original_to_new_names_map: {'a': 'b_right', 'a_right': 'a'}
            //
            (JoinType::Full, JoinType::Right) => {
                let mut join_output_key_selectors = PlIndexMap::with_capacity(left_on.len());

                // The existing one is empty because the original join type was not a right-join.
                assert!(coalesced_to_right.is_empty());
                // LHS input key columns that are coalesced (i.e. not projected) for the right-join.
                let coalesced_to_right: PlIndexSet<PlSmallStr> =
                    lhs_input_column_keys_iter!().collect();
                // RHS input key columns that are coalesced (i.e. not projected) for the full-join.
                let mut coalesced_to_left: PlIndexSet<PlSmallStr> =
                    PlIndexSet::with_capacity(right_on.len());

                for (l, r) in left_on.iter().zip(right_on.iter()) {
                    // Unwrap any Cast expressions that may have been inserted for type coercion.
                    // For non full-joins coalesce can still insert casts into the key exprs.
                    let l_node = match expr_arena.get(l.node()) {
                        AExpr::Cast {
                            expr,
                            dtype: _,
                            options: _,
                        } if should_coalesce => *expr,
                        _ => l.node(),
                    };
                    let r_node = match expr_arena.get(r.node()) {
                        AExpr::Cast {
                            expr,
                            dtype: _,
                            options: _,
                        } if should_coalesce => *expr,
                        _ => r.node(),
                    };

                    let (AExpr::Column(lhs_input_key), AExpr::Column(rhs_input_key)) =
                        (expr_arena.get(l_node), expr_arena.get(r_node))
                    else {
                        // `should_coalesce() == true` should guarantee all columns.
                        unreachable!()
                    };

                    let new_key_output_name: PlSmallStr = if let Some(rs) = options.args.rsuffix()
                        && schema_left.contains(rhs_input_key.as_str())
                        && !coalesced_to_right.contains(rhs_input_key.as_str())
                    {
                        format_pl_smallstr!("{rhs_input_key}{rs}")
                    } else {
                        rhs_input_key.clone()
                    };

                    let lhs_input_key = lhs_input_key.clone();
                    let rhs_input_key = rhs_input_key.clone();
                    let original_key_output_name = &lhs_input_key;

                    coalesced_to_left.insert(rhs_input_key);

                    let node = expr_arena.add(AExpr::Column(new_key_output_name.clone()));

                    let mut ae = ExprIR::from_node(node, expr_arena);

                    // E.g. left_on=col(a), right_on=col(b)
                    // rhs_output_key = 'b', lhs_input_key = 'a'
                    if new_key_output_name != original_key_output_name {
                        original_to_new_names_map.insert(
                            original_key_output_name.clone(),
                            new_key_output_name.clone(),
                        );
                        ae.set_alias(original_key_output_name.clone())
                    }

                    join_output_key_selectors.insert(lhs_input_key.clone(), ae);
                }

                let mut column_selectors = Vec::with_capacity(output_schema.len());

                for lhs_input_col in schema_left.iter_names() {
                    let expr = if let Some(expr) = join_output_key_selectors.get(lhs_input_col) {
                        expr.clone()
                    } else {
                        let node = expr_arena.add(AExpr::Column(lhs_input_col.clone()));
                        ExprIR::from_node(node, expr_arena)
                    };

                    column_selectors.push(expr)
                }

                for rhs_input_col in schema_right.iter_names() {
                    if coalesced_to_left.contains(rhs_input_col) {
                        continue;
                    }

                    let mut original_output_name: Option<PlSmallStr> = None;

                    let new_join_output_name = if let Some(rs) = options.args.rsuffix()
                        && schema_left.contains(rhs_input_col)
                    {
                        let suffixed = format_pl_smallstr!("{rhs_input_col}{rs}");

                        if coalesced_to_right.contains(rhs_input_col) {
                            original_output_name = Some(suffixed);
                            rhs_input_col.clone()
                        } else {
                            suffixed
                        }
                    } else {
                        rhs_input_col.clone()
                    };

                    let node = expr_arena.add(AExpr::Column(new_join_output_name));

                    let mut expr = ExprIR::from_node(node, expr_arena);

                    if let Some(original_output_name) = original_output_name {
                        original_to_new_names_map
                            .insert(original_output_name.clone(), rhs_input_col.clone());
                        expr.set_alias(original_output_name);
                    }

                    column_selectors.push(expr);
                }

                assert_eq!(column_selectors.len(), output_schema.len());
                assert_eq!(column_selectors.len(), original_output_schema.len());

                if cfg!(debug_assertions) {
                    assert!(
                        column_selectors
                            .iter()
                            .zip(original_output_schema.iter_names())
                            .all(|(l, r)| l.output_name() == r)
                    )
                }

                project_to_original = Some(column_selectors)
            },

            (JoinType::Right, _) | (_, JoinType::Right) => unreachable!(),

            _ => {},
        }
    }

    if !original_to_new_names_map.is_empty() {
        assert!(project_to_original.is_some());

        for (_, predicate_expr) in acc_predicates.iter_mut() {
            map_column_references_with_casts(
                predicate_expr,
                expr_arena,
                &original_to_new_names_map,
                &original_to_new_casts,
            );
        }
    }

    // An outer join whose ON condition was fully pushed down keeps a `true == true` key.
    // Once inner, that key only costs a hash join over a single bucket.
    if new_join_type == JoinType::Inner
        && !options.args.should_coalesce()
        && !options.args.validation.needs_checks()
        && matches!(&options.options, JoinTypeOptionsIR::Equi { on, fused_predicate: None } if !on.is_empty())
        && left_on.iter().zip(right_on.iter()).all(|(l, r)| {
            matches!(
                (expr_arena.get(l.node()), expr_arena.get(r.node())),
                (AExpr::Literal(l), AExpr::Literal(r)) if l.bool() == Some(true) && r.bool() == Some(true)
            )
        })
    {
        options.args.how = JoinType::Cross;
        options.options = JoinTypeOptionsIR::Equi {
            on: Vec::new(),
            fused_predicate: None,
        };
        left_on.clear();
        right_on.clear();
    }

    Ok(project_to_original.map(|p| (p, original_output_schema)))
}

/// Recognize an equi join independently of inequality algorithm restrictions.
#[expect(clippy::too_many_arguments)]
fn try_rewrite_outer_equi_join(
    schema_left: &Arc<Schema>,
    schema_right: &Arc<Schema>,
    output_schema: &Schema,
    options: &mut Arc<JoinOptionsIR>,
    left_on: &mut Vec<ExprIR>,
    right_on: &mut Vec<ExprIR>,
    expr_arena: &mut Arena<AExpr>,
    streaming: bool,
) -> PolarsResult<bool> {
    let JoinTypeOptionsIR::CrossAndFilter { predicate } = &options.options else {
        return Ok(false);
    };
    if !commutes_with_filter(predicate, expr_arena) {
        return Ok(false);
    }
    let lsuffix = options.args.lsuffix().cloned();
    let rsuffix = options.args.rsuffix().cloned();
    let mut remaining = init_indexmap(None);
    let mut dedup = PredicateDedupState::default();
    insert_predicate_dedup(&mut remaining, predicate, expr_arena, &mut dedup);
    let mut nulls_equal = false;
    let mut keys = Vec::new();
    for key_op in [Operator::Eq, Operator::EqValidity] {
        keys = take_equi_join_keys(
            &mut remaining,
            expr_arena,
            schema_left,
            schema_right,
            output_schema,
            lsuffix.as_deref(),
            rsuffix.as_deref(),
            key_op,
        )?;
        if !keys.is_empty() {
            nulls_equal = key_op == Operator::EqValidity;
            break;
        }
    }
    if keys.is_empty() {
        return Ok(false);
    }
    let mut fused = Vec::new();
    if !remaining.is_empty() {
        let mut left_mask = None;
        let mut right_mask = None;
        // A condition on both inputs is checked by the join for each pair with equal keys. Only
        // the streaming engine supports this for outer joins.
        let can_fuse = streaming
            && options.args.maintain_order == MaintainOrderJoin::None
            && options.args.slice.is_none();
        let conditions: Vec<Node> = remaining
            .values()
            .flat_map(|p| MintermIter::new(p.node(), expr_arena))
            .collect();
        for node in conditions {
            if !is_elementwise_rec(node, expr_arena) {
                return Ok(false);
            }
            let origin = ExprOrigin::get_expr_origin(
                node,
                expr_arena,
                schema_left,
                schema_right,
                lsuffix.as_deref(),
                rsuffix.as_deref(),
                None,
            )?;
            let mask = match origin {
                ExprOrigin::Left | ExprOrigin::None => &mut left_mask,
                ExprOrigin::Right => &mut right_mask,
                _ if can_fuse && can_fuse_predicate(node, expr_arena) => {
                    fused.push(ExprIR::from_node(node, expr_arena));
                    continue;
                },
                _ => return Ok(false),
            };
            *mask = Some(match mask.take() {
                Some(m) => AExprBuilder::new_from_node(m).and(node, expr_arena).node(),
                None => node,
            });
        }
        // A condition on one input gives a null key to the rows where it does not hold, and a
        // null key matches nothing.
        if nulls_equal && (left_mask.is_some() || right_mask.is_some()) {
            return Ok(false);
        }
        let key = &mut keys[0];
        for (mask, key) in [
            (left_mask, &mut key.input_lhs),
            (right_mask, &mut key.input_rhs),
        ] {
            if let Some(mask) = mask {
                let dtype = expr_arena
                    .get(*key)
                    .to_dtype(&ToFieldContext::new(expr_arena, output_schema))?;
                let null = AExprBuilder::lit_scalar(Scalar::null(dtype), expr_arena);
                *key = AExprBuilder::when_then_otherwise(mask, *key, null, expr_arena).node();
            }
        }
    }
    let on = push_equi_join_keys(
        keys,
        expr_arena,
        schema_left,
        schema_right,
        lsuffix.as_deref(),
        rsuffix.as_deref(),
        left_on,
        right_on,
    );
    let options = Arc::make_mut(options);
    options.args.nulls_equal = nulls_equal;
    options.options = JoinTypeOptionsIR::Equi {
        on,
        fused_predicate: combine_predicates(fused, expr_arena),
    };
    Ok(true)
}

/// Convert an outer ON condition to IEJoin when it captures the whole predicate.
#[cfg(feature = "iejoin")]
fn try_rewrite_outer_iejoin(
    schema_left: &Arc<Schema>,
    schema_right: &Arc<Schema>,
    output_schema: &Schema,
    options: &mut Arc<JoinOptionsIR>,
    left_on: &mut Vec<ExprIR>,
    right_on: &mut Vec<ExprIR>,
    expr_arena: &mut Arena<AExpr>,
) -> PolarsResult<()> {
    let JoinTypeOptionsIR::CrossAndFilter { predicate } = &options.options else {
        return Ok(());
    };
    let predicate = predicate.clone();

    let lsuffix = options.args.lsuffix().cloned();
    let rsuffix = options.args.rsuffix().cloned();

    // IEJoin evaluates its keys per input, which is only valid for elementwise predicates.
    if matches!(options.args.maintain_order, MaintainOrderJoin::None)
        && is_elementwise_rec(predicate.node(), expr_arena)
    {
        let mut on_local: PlIndexMap<PlSmallStr, ExprIR> = init_indexmap(None);
        let mut local_dedup = PredicateDedupState::default();
        insert_predicate_dedup(&mut on_local, &predicate, expr_arena, &mut local_dedup);

        let ie_conditions = take_iejoin_compatible_filters(
            &mut on_local,
            expr_arena,
            schema_left,
            schema_right,
            output_schema,
            lsuffix.as_deref(),
            rsuffix.as_deref(),
        )?;

        if on_local.is_empty()
            && !ie_conditions.is_empty()
            && ie_conditions.len() <= IEJOIN_MAX_PREDICATES
        {
            let mut ie_options = IEJoinOptions::default();
            for (
                i,
                IEJoinCompatiblePredicate {
                    input_lhs,
                    input_rhs,
                    ie_op,
                    ..
                },
            ) in ie_conditions.into_iter().enumerate()
            {
                let mut lexpr = ExprIR::from_node(input_lhs, expr_arena);
                remove_suffix(&mut lexpr, expr_arena, schema_left, lsuffix.as_deref());
                left_on.push(lexpr);
                let mut rexpr = ExprIR::from_node(input_rhs, expr_arena);
                remove_suffix(&mut rexpr, expr_arena, schema_right, rsuffix.as_deref());
                right_on.push(rexpr);

                match i {
                    0 => ie_options.operator1 = ie_op,
                    1 => ie_options.operator2 = Some(ie_op),
                    _ => unreachable!("{}", IEJOIN_MAX_PREDICATES),
                }
            }

            Arc::make_mut(options).options = JoinTypeOptionsIR::IEJoin {
                ie_options,
                left_on: left_on.clone(),
                right_on: right_on.clone(),
            };
            return Ok(());
        }
    }

    Ok(())
}

struct EquiJoinKeys {
    input_lhs: Node,
    input_rhs: Node,
}

/// Append `keys` to `left_on`/`right_on` and return them as pairs.
fn push_equi_join_keys(
    keys: impl IntoIterator<Item = EquiJoinKeys>,
    expr_arena: &mut Arena<AExpr>,
    schema_left: &Schema,
    schema_right: &Schema,
    lsuffix: Option<&str>,
    rsuffix: Option<&str>,
    left_on: &mut Vec<ExprIR>,
    right_on: &mut Vec<ExprIR>,
) -> Vec<(ExprIR, ExprIR)> {
    keys.into_iter()
        .map(
            |EquiJoinKeys {
                 input_lhs,
                 input_rhs,
             }| {
                let mut left = ExprIR::from_node(input_lhs, expr_arena);
                let mut right = ExprIR::from_node(input_rhs, expr_arena);
                remove_suffix(&mut left, expr_arena, schema_left, lsuffix);
                remove_suffix(&mut right, expr_arena, schema_right, rsuffix);
                left_on.push(left.clone());
                right_on.push(right.clone());
                (left, right)
            },
        )
        .collect()
}

fn take_equi_join_keys(
    acc_predicates: &mut PlIndexMap<PlSmallStr, ExprIR>,
    expr_arena: &mut Arena<AExpr>,
    schema_left: &Schema,
    schema_right: &Schema,
    output_schema: &Schema,
    lsuffix: Option<&str>,
    rsuffix: Option<&str>,
    key_op: Operator,
) -> PolarsResult<Vec<EquiJoinKeys>> {
    let keys = take_predicates_mut(acc_predicates, expr_arena, |ae, _ae_node, expr_arena| {
        Ok(match ae {
            AExpr::BinaryExpr { left, op, right } if *op == key_op => {
                let left_origin = ExprOrigin::get_expr_origin(
                    *left,
                    expr_arena,
                    schema_left,
                    schema_right,
                    lsuffix,
                    rsuffix,
                    None, // is_coalesced_to_right
                )?;
                let right_origin = ExprOrigin::get_expr_origin(
                    *right,
                    expr_arena,
                    schema_left,
                    schema_right,
                    lsuffix,
                    rsuffix,
                    None,
                )?;

                let (input_lhs, input_rhs) = match (left_origin, right_origin) {
                    (ExprOrigin::Left, ExprOrigin::Right) => (*left, *right),
                    (ExprOrigin::Right, ExprOrigin::Left) => (*right, *left),
                    _ => return Ok(None),
                };

                let ctx = ToFieldContext::new(expr_arena, output_schema);
                let dtype_lhs = expr_arena.get(input_lhs).to_dtype(&ctx)?;
                let dtype_rhs = expr_arena.get(input_rhs).to_dtype(&ctx)?;
                let Some(casts) = JoinKeyCasts::new(&dtype_lhs, &dtype_rhs) else {
                    return Ok(None);
                };

                let keys = EquiJoinKeys {
                    input_lhs,
                    input_rhs,
                };
                Some((keys, casts))
            },
            _ => None,
        })
    })?;

    Ok(keys
        .map(|(mut keys, casts)| {
            casts.apply(&mut keys.input_lhs, &mut keys.input_rhs, expr_arena);
            keys
        })
        .collect())
}
