use polars_utils::format_pl_smallstr;

use super::*;
#[cfg(feature = "asof_join")]
mod asof;
mod predicate_pruning;
use hive::rewrite_hive;
use predicate_pruning::*;

use crate::plans::aexpr::or_factoring::or_implied_predicates;
use crate::plans::optimizer::join_utils::{join_right_output_to_input, remove_suffix};

const IEJOIN_MAX_PREDICATES: usize = 2;

#[allow(clippy::too_many_arguments)]
pub(super) fn process_join(
    opt: &mut PredicatePushDown,
    lp_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    mut input_left: Node,
    mut input_right: Node,
    mut schema: Arc<Schema>,
    mut options: Arc<JoinOptionsIR>,
    mut acc_predicates: PlIndexMap<PlSmallStr, ExprIR>,
    streaming: bool,
) -> PolarsResult<IR> {
    if options.args.slice.is_some() {
        let ir = rewrite_hive(
            IR::Join {
                input_left,
                input_right,
                schema,
                options,
            },
            opt,
            lp_arena,
            expr_arena,
        )?;
        // Ensures we don't trigger the hive rewrite again.
        if matches!(ir, IR::Union { .. }) {
            opt.hive_rewrite_active = true;
        }
        let result = opt.no_pushdown_restart_opt(ir, acc_predicates, lp_arena, expr_arena);
        return result;
    }

    let schema_left = lp_arena.get(input_left).schema(lp_arena).into_owned();
    let schema_right = lp_arena.get(input_right).schema(lp_arena).into_owned();

    try_downgrade_non_equi_join(
        &schema_left,
        &schema_right,
        &mut options,
        &acc_predicates,
        expr_arena,
    );

    push_down_join_condition(
        &mut input_left,
        &mut input_right,
        &schema_left,
        &schema_right,
        &mut options,
        lp_arena,
        expr_arena,
    )?;

    let mut opt_join_key_reduction_select = try_reduce_redundant_join_keys(
        opt,
        lp_arena,
        expr_arena,
        &mut input_left,
        &mut input_right,
        &schema_left,
        &schema_right,
        &mut schema,
        &mut options,
    )?;

    let (mut left_on, mut right_on) = options.options.key_vecs();

    let opt_post_select = try_rewrite_join_type(
        &schema_left,
        &schema_right,
        &mut schema,
        &mut options,
        &mut left_on,
        &mut right_on,
        &mut acc_predicates,
        expr_arena,
        streaming,
        &mut opt.dedup_state,
    )?;

    let (mut pushdown_left, mut pushdown_right) = key_non_null_predicates(
        opt,
        &options,
        &left_on,
        &right_on,
        input_left,
        input_right,
        lp_arena,
        expr_arena,
    )?;

    if match &options.args.how {
        // Full-join with no coalesce. We can only push filters if they do not remove NULLs, but
        // we don't have a reliable way to guarantee this.
        JoinType::Full => !options.args.should_coalesce(),

        _ => false,
    } || (acc_predicates.is_empty() && pushdown_left.is_empty() && pushdown_right.is_empty())
    {
        let lp = rewrite_hive(
            IR::Join {
                input_left,
                input_right,
                schema,
                options,
            },
            opt,
            lp_arena,
            expr_arena,
        )?;

        let rewrote_to_union = matches!(lp, IR::Union { .. });
        if rewrote_to_union {
            opt.hive_rewrite_active = true;
        }
        let lp =
            apply_join_key_reduction_select(lp, opt_join_key_reduction_select.take(), lp_arena);

        let result = opt.no_pushdown_restart_opt(lp, acc_predicates, lp_arena, expr_arena);
        return result;
    }

    let should_coalesce = options.args.should_coalesce();

    // AsOf has the equality join keys under `asof_options.left/right_by`. This code builds an
    // iterator to address these generically without creating a `Box<dyn Iterator>`.
    let get_lhs_column_keys_iter = || {
        let len = match &options.args.how {
            #[cfg(feature = "asof_join")]
            JoinType::AsOf(asof_options) => {
                asof_options.left_by.as_deref().unwrap_or_default().len()
            },
            _ => left_on.len(),
        };

        (0..len).map(|i| match &options.args.how {
            #[cfg(feature = "asof_join")]
            JoinType::AsOf(asof_options) => Some(
                asof_options
                    .left_by
                    .as_deref()
                    .unwrap_or_default()
                    .get(i)
                    .unwrap(),
            ),
            _ => {
                let expr = left_on.get(i).unwrap();

                // For non full-joins coalesce can still insert casts into the key exprs.
                let node = match expr_arena.get(expr.node()) {
                    AExpr::Cast {
                        expr,
                        dtype: _,
                        options: _,
                    } if should_coalesce => *expr,

                    _ => expr.node(),
                };

                if let AExpr::Column(name) = expr_arena.get(node) {
                    Some(name)
                } else {
                    None
                }
            },
        })
    };

    let get_rhs_column_keys_iter = || {
        let len = match &options.args.how {
            #[cfg(feature = "asof_join")]
            JoinType::AsOf(asof_options) => {
                asof_options.right_by.as_deref().unwrap_or_default().len()
            },
            _ => right_on.len(),
        };

        (0..len).map(|i| match &options.args.how {
            #[cfg(feature = "asof_join")]
            JoinType::AsOf(asof_options) => Some(
                asof_options
                    .right_by
                    .as_deref()
                    .unwrap_or_default()
                    .get(i)
                    .unwrap(),
            ),
            _ => {
                let expr = right_on.get(i).unwrap();

                // For non full-joins coalesce can still insert casts into the key exprs.
                let node = match expr_arena.get(expr.node()) {
                    AExpr::Cast {
                        expr,
                        dtype: _,
                        options: _,
                    } if should_coalesce => *expr,

                    _ => expr.node(),
                };

                if let AExpr::Column(name) = expr_arena.get(node) {
                    Some(name)
                } else {
                    None
                }
            },
        })
    };

    if cfg!(debug_assertions) && options.args.should_coalesce() {
        match &options.args.how {
            #[cfg(feature = "asof_join")]
            JoinType::AsOf(_) => {},

            _ => {
                assert!(get_lhs_column_keys_iter().len() > 0);
                assert!(get_rhs_column_keys_iter().len() > 0);
            },
        }

        assert!(get_lhs_column_keys_iter().all(|x| x.is_some()));
        assert!(get_rhs_column_keys_iter().all(|x| x.is_some()));
    }

    // Key columns of the left table that are coalesced into an output column of the right table.
    let coalesced_to_right: PlIndexSet<PlSmallStr> =
        if matches!(&options.args.how, JoinType::Right) && options.args.should_coalesce() {
            get_lhs_column_keys_iter()
                .map(|x| x.unwrap().clone())
                .collect()
        } else {
            Default::default()
        };

    // These maps encode that `left_on[i]` and `right_on[i]` hold equal values in the
    // output, which is only true for an equality match condition.
    let mut output_key_to_left_input_map: PlIndexMap<PlSmallStr, PlSmallStr> =
        PlIndexMap::with_capacity(get_lhs_column_keys_iter().len());
    let mut output_key_to_right_input_map: PlIndexMap<PlSmallStr, PlSmallStr> =
        PlIndexMap::with_capacity(get_rhs_column_keys_iter().len());

    // A predicate moved to the other key column is cast back to the dtype it was typed against.
    let mut output_key_to_left_input_casts: PlIndexMap<PlSmallStr, DataType> = Default::default();
    let mut output_key_to_right_input_casts: PlIndexMap<PlSmallStr, DataType> = Default::default();

    if options.is_pure_equi() {
        for (lhs_input_key, rhs_input_key) in
            get_lhs_column_keys_iter().zip(get_rhs_column_keys_iter())
        {
            let (Some(lhs_input_key), Some(rhs_input_key)) = (lhs_input_key, rhs_input_key) else {
                continue;
            };
            let lhs_dtype = schema_left.get(lhs_input_key).unwrap();
            let rhs_dtype = schema_right.get(rhs_input_key).unwrap();
            let dtypes_differ = lhs_dtype != rhs_dtype;

            // lhs_input_key: Column name within the left table.
            use JoinType::*;
            // Map output name of an LHS join key output to an input key column of the right table.
            // This will cause predicates referring to LHS join keys to also be pushed to the RHS table.
            if match &options.args.how {
                Left | Inner | Full => true,

                // Asof matches `by` keys on their physical values, so a cast to the other
                // logical dtype can change the value.
                #[cfg(feature = "asof_join")]
                AsOf(_) => !dtypes_differ,
                #[cfg(feature = "semi_anti_join")]
                Semi | Anti => true,

                // NOTE: Right-join is excluded.
                Right => false,

                #[cfg(feature = "iejoin")]
                IEJoin | Range => false,

                Cross => unreachable!(), // Cross left/right_on should be empty
            } {
                // Note: `lhs_input_key` maintains its name in the output column for all cases except
                // for a coalescing right-join.
                output_key_to_right_input_map.insert(lhs_input_key.clone(), rhs_input_key.clone());
                if dtypes_differ {
                    output_key_to_right_input_casts
                        .insert(lhs_input_key.clone(), lhs_dtype.clone());
                }
            }

            // Map output name of an RHS join key output to a key column of the left table.
            // This will cause predicates referring to RHS join keys to also be pushed to the LHS table.
            if match &options.args.how {
                JoinType::Right => true,
                // Non-coalesced output columns of an inner join are equivalent between LHS and RHS.
                JoinType::Inner => !options.args.should_coalesce(),
                _ => false,
            } {
                let rhs_output_key: PlSmallStr = if schema_left.contains(rhs_input_key.as_str())
                    && !coalesced_to_right.contains(rhs_input_key.as_str())
                {
                    format_pl_smallstr!("{}{}", rhs_input_key, options.args.suffix())
                } else {
                    rhs_input_key.clone()
                };

                assert!(schema.contains(&rhs_output_key));

                if dtypes_differ {
                    output_key_to_left_input_casts
                        .insert(rhs_output_key.clone(), rhs_dtype.clone());
                }
                output_key_to_left_input_map.insert(rhs_output_key, lhs_input_key.clone());
            }
        }
    }

    let mut output_to_right_input_map =
        join_right_output_to_input(&schema_left, &schema_right, &options)?;
    output_to_right_input_map.retain(|output, input| output != input);
    output_to_right_input_map.extend(
        output_key_to_right_input_map
            .iter()
            .map(|(output, input)| (output.clone(), input.clone())),
    );

    let mut local_predicates = Vec::with_capacity(acc_predicates.len());

    // A filter on the left key of an as-of join also bounds the right keys it can match.
    #[cfg(feature = "asof_join")]
    let asof_keys = match (&options.args.how, left_on.as_slice(), right_on.as_slice()) {
        (JoinType::AsOf(asof), [l], [r]) => {
            match (expr_arena.get(l.node()), expr_arena.get(r.node())) {
                (AExpr::Column(l), AExpr::Column(r))
                    if schema_left.get(l) == schema_right.get(r) =>
                {
                    Some((
                        asof,
                        l.clone(),
                        r.clone(),
                        schema_left.get(l).unwrap().clone(),
                    ))
                },
                _ => None,
            }
        },
        _ => None,
    };
    #[cfg(feature = "asof_join")]
    let mut asof_pushdown_right = Vec::new();

    // Which sides of the join a predicate can be pushed to, and whether it has to
    // stay above the join as well.
    struct Placement {
        push_left: bool,
        push_right: bool,
        keep_local: bool,
        #[cfg(feature = "asof_join")]
        uses_asof_key: bool,
    }
    let classify = |predicate: &ExprIR, expr_arena: &Arena<AExpr>| {
        let mut push_left = true;
        let mut push_right = true;
        #[cfg(feature = "asof_join")]
        let mut uses_asof_key = false;

        for col_name in aexpr_to_leaf_names_iter(predicate.node(), expr_arena) {
            #[cfg(feature = "asof_join")]
            {
                uses_asof_key |= asof_keys
                    .as_ref()
                    .is_some_and(|(_, left_key, ..)| left_key == col_name);
            }

            let origin: ExprOrigin = ExprOrigin::get_column_origin(
                col_name.as_str(),
                &schema_left,
                &schema_right,
                options.args.suffix(),
                Some(&|name| coalesced_to_right.contains(name)),
            )
            .unwrap();

            push_left &= matches!(origin, ExprOrigin::Left | ExprOrigin::None)
                || output_key_to_left_input_map.contains_key(col_name);

            push_right &= matches!(origin, ExprOrigin::Right | ExprOrigin::None)
                || output_key_to_right_input_map.contains_key(col_name);
        }

        // Note: If `push_left` and `push_right` are both `true`, it means the predicate refers only
        // to the join key columns, or the predicate does not refer any columns.

        let has_residual = match &options.args.how {
            // Pushing to a single side is enough to observe the full effect of the filter.
            JoinType::Inner => !(push_left || push_right),

            // Left-join: Pushing filters to the left table is enough to observe the effect of the
            // filter. Pushing filters to the right is optional, but can only be done if the
            // filter is also pushed to the left (if this is the case it means the filter only
            // references join key columns).
            JoinType::Left => {
                push_right &= push_left;
                !push_left
            },

            // Same as left-join, just flipped around.
            JoinType::Right => {
                push_left &= push_right;
                !push_right
            },

            // Full-join: Filters must strictly apply only to coalesced output key columns.
            JoinType::Full => {
                assert!(options.args.should_coalesce());

                let push = push_left && push_right;
                push_left = push;
                push_right = push;

                !push
            },

            JoinType::Cross => {
                // Predicate should only refer to a single side.
                assert!(output_key_to_left_input_map.is_empty());
                assert!(output_key_to_right_input_map.is_empty());
                !(push_left || push_right)
            },

            // Behaves similarly to left-join on "by" columns (takes a single match instead of
            // all matches according to asof strategy).
            #[cfg(feature = "asof_join")]
            JoinType::AsOf(_) => {
                push_right &= push_left;
                !push_left
            },

            // Same as inner-join.
            #[cfg(feature = "semi_anti_join")]
            JoinType::Semi => !(push_left || push_right),

            // Anti-join is an exclusion of key tuples that exist in the right table, meaning that
            // filters can only be pushed to the right table if they are also pushed to the left.
            #[cfg(feature = "semi_anti_join")]
            JoinType::Anti => {
                push_right &= push_left;
                !push_left
            },

            // Same as inner-join.
            #[cfg(feature = "iejoin")]
            JoinType::IEJoin | JoinType::Range => !(push_left || push_right),
        };

        Placement {
            push_left,
            push_right,
            keep_local: has_residual,
            #[cfg(feature = "asof_join")]
            uses_asof_key,
        }
    };

    let mut push = |predicate: ExprIR,
                    placement: &Placement,
                    expr_arena: &mut Arena<AExpr>,
                    opt: &mut PredicatePushDown| {
        if placement.push_left {
            let mut predicate = predicate.clone();
            map_column_references_with_casts(
                &mut predicate,
                expr_arena,
                &output_key_to_left_input_map,
                &output_key_to_left_input_casts,
            );
            insert_predicate_dedup(
                &mut pushdown_left,
                &predicate,
                expr_arena,
                &mut opt.dedup_state,
            );
        }

        if placement.push_right {
            let mut predicate = predicate;
            map_column_references_with_casts(
                &mut predicate,
                expr_arena,
                &output_to_right_input_map,
                &output_key_to_right_input_casts,
            );
            insert_predicate_dedup(
                &mut pushdown_right,
                &predicate,
                expr_arena,
                &mut opt.dedup_state,
            );
        }
    };

    // `a == b` for two columns that the join maps to the same non-null key.
    let drops_null_keys = matches!(options.args.how, JoinType::Inner)
        && options.is_pure_equi()
        && !options.args.nulls_equal;
    let implied_by_keys = |predicate: &ExprIR, expr_arena: &Arena<AExpr>| {
        let AExpr::BinaryExpr {
            left,
            op: Operator::Eq,
            right,
        } = expr_arena.get(predicate.node())
        else {
            return false;
        };
        let (AExpr::Column(a), AExpr::Column(b)) = (expr_arena.get(*left), expr_arena.get(*right))
        else {
            return false;
        };
        let same_key = |key_map: &PlIndexMap<PlSmallStr, PlSmallStr>,
                        casts: &PlIndexMap<PlSmallStr, DataType>| {
            key_map
                .get(a)
                .is_some_and(|key| key_map.get(b) == Some(key))
                && !casts.contains_key(a)
                && !casts.contains_key(b)
        };
        let left_key_of_right = |left: &PlSmallStr, right: &PlSmallStr| {
            output_key_to_left_input_map.get(right) == Some(left)
                && !output_key_to_left_input_casts.contains_key(right)
                && schema_left.contains(left)
        };
        drops_null_keys
            && (same_key(
                &output_key_to_left_input_map,
                &output_key_to_left_input_casts,
            ) || same_key(
                &output_key_to_right_input_map,
                &output_key_to_right_input_casts,
            ) || left_key_of_right(a, b)
                || left_key_of_right(b, a))
    };

    for (_, predicate) in acc_predicates {
        if implied_by_keys(&predicate, expr_arena) {
            continue;
        }
        let placement = classify(&predicate, expr_arena);
        #[cfg(feature = "asof_join")]
        if placement.uses_asof_key
            && !placement.push_right
            && let Some((asof, left_key, right_key, key_dtype)) = &asof_keys
        {
            asof_pushdown_right.extend(asof::asof_right_predicates(
                predicate.node(),
                asof,
                left_key,
                right_key,
                key_dtype,
                &schema_left,
                expr_arena,
            ));
        }
        if !placement.keep_local {
            push(predicate, &placement, expr_arena, opt);
            continue;
        }

        // A disjunction spanning both sides stays here, but what it implies about
        // either side alone can still go down.
        for derived in or_implied_predicates(predicate.node(), expr_arena) {
            let derived = ExprIR::from_node(derived, expr_arena);
            let placement = classify(&derived, expr_arena);
            if !placement.keep_local {
                push(derived, &placement, expr_arena, opt);
            }
        }
        local_predicates.push(predicate);
    }

    #[cfg(feature = "asof_join")]
    for node in asof_pushdown_right {
        let predicate = ExprIR::from_node(node, expr_arena);
        insert_predicate_dedup(
            &mut pushdown_right,
            &predicate,
            expr_arena,
            &mut opt.dedup_state,
        );
    }

    opt.pushdown_and_assign(input_left, pushdown_left, lp_arena, expr_arena)?;
    opt.pushdown_and_assign(input_right, pushdown_right, lp_arena, expr_arena)?;

    let lp = rewrite_hive(
        IR::Join {
            input_left,
            input_right,
            schema,
            options,
        },
        opt,
        lp_arena,
        expr_arena,
    )?;

    let lp = opt.optional_apply_predicate(lp, local_predicates, lp_arena, expr_arena);

    let lp = if let Some((projections, schema)) = opt_post_select {
        IR::Select {
            input: lp_arena.add(lp),
            expr: projections,
            schema,
            options: ProjectionOptions {
                run_parallel: false,
                duplicate_check: false,
                should_broadcast: false,
                maintain_dataframe_height: false,
            },
        }
    } else {
        lp
    };

    let lp = apply_join_key_reduction_select(lp, opt_join_key_reduction_select, lp_arena);

    Ok(lp)
}

/// `key.is_not_null()` for every join key whose null rows the join drops, but only for keys
/// that can turn an outer join below into a stricter join. The join drops those rows itself,
/// so the predicate is useless anywhere else.
#[expect(clippy::too_many_arguments)]
fn key_non_null_predicates(
    opt: &mut PredicatePushDown,
    options: &JoinOptionsIR,
    left_on: &[ExprIR],
    right_on: &[ExprIR],
    input_left: Node,
    input_right: Node,
    lp_arena: &Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
) -> PolarsResult<(
    PlIndexMap<PlSmallStr, ExprIR>,
    PlIndexMap<PlSmallStr, ExprIR>,
)> {
    let (left_keys_non_null, right_keys_non_null) = match options.args.how {
        _ if options.args.nulls_equal || options.is_non_equi() => (false, false),
        JoinType::Inner => (true, true),
        JoinType::Left => (false, true),
        JoinType::Right => (true, false),
        #[cfg(feature = "semi_anti_join")]
        JoinType::Semi => (true, true),
        #[cfg(feature = "semi_anti_join")]
        JoinType::Anti => (false, true),
        _ => (false, false),
    };

    let mut collect =
        |on: &[ExprIR], input: Node| -> PolarsResult<PlIndexMap<PlSmallStr, ExprIR>> {
            let mut out = init_indexmap(None);
            for key in on {
                let Some(name) = into_column(key.node(), expr_arena) else {
                    continue;
                };
                let column = ExprIR::new(key.node(), OutputName::ColumnLhs(name.clone()));
                let predicate = AExprBuilder::function(
                    vec![column],
                    IRFunctionExpr::Boolean(IRBooleanFunction::IsNotNull),
                    expr_arena,
                )
                .expr_ir_retain_name(expr_arena);
                if downgradable_outer_join_below(opt, input, &predicate, lp_arena, expr_arena)? {
                    insert_predicate_dedup(&mut out, &predicate, expr_arena, &mut opt.dedup_state);
                }
            }
            Ok(out)
        };

    let pushdown_left = if left_keys_non_null {
        collect(left_on, input_left)?
    } else {
        init_indexmap(None)
    };
    let pushdown_right = if right_keys_non_null {
        collect(right_on, input_right)?
    } else {
        init_indexmap(None)
    };
    Ok((pushdown_left, pushdown_right))
}

/// Whether `predicate`, `name.is_not_null()` for one column, pushed into `node` reaches an
/// outer join that becomes stricter because of it.
fn downgradable_outer_join_below(
    opt: &mut PredicatePushDown,
    mut node: Node,
    predicate: &ExprIR,
    lp_arena: &Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
) -> PolarsResult<bool> {
    let mut predicate = predicate.clone();
    loop {
        let IR::Join {
            input_left,
            input_right,
            options,
            schema,
        } = lp_arena.get(node)
        else {
            let Some(input) = push_past(
                node,
                &mut predicate,
                lp_arena,
                expr_arena,
                opt.nodes_scratch.get(),
                opt.maintain_errors,
            )?
            else {
                return Ok(false);
            };
            node = input;
            continue;
        };
        let name = aexpr_to_leaf_names_iter(predicate.node(), expr_arena)
            .next()
            .unwrap()
            .clone();
        if !schema.contains(&name) {
            return Ok(false);
        }
        let how = &options.args.how;
        let schema_left = lp_arena.get(*input_left).schema(lp_arena);
        let schema_right = lp_arena.get(*input_right).schema(lp_arena);
        let origin = non_null_side_for_column(&name, &schema_left, &schema_right, options);
        if join_condition_allows_downgrade(options, expr_arena)
            && downgraded_join_type(how, origin).is_some()
        {
            return Ok(true);
        }
        // Only the side whose rows the join keeps can take the predicate.
        node = match origin {
            ExprOrigin::Left if !matches!(how, JoinType::Right | JoinType::Full) => *input_left,
            ExprOrigin::Right
                if match how {
                    JoinType::Left | JoinType::Full => false,
                    #[cfg(feature = "asof_join")]
                    JoinType::AsOf(_) => false,
                    _ => true,
                } =>
            {
                remove_suffix(
                    &mut predicate,
                    expr_arena,
                    &schema_right,
                    options.args.suffix(),
                );
                *input_right
            },
            _ => return Ok(false),
        };
    }
}

fn apply_join_key_reduction_select(
    lp: IR,
    opt_select: Option<(Vec<ExprIR>, Arc<Schema>)>,
    lp_arena: &mut Arena<IR>,
) -> IR {
    if let Some((projections, schema)) = opt_select {
        IR::Select {
            input: lp_arena.add(lp),
            expr: projections,
            schema,
            options: ProjectionOptions {
                run_parallel: false,
                duplicate_check: false,
                should_broadcast: false,
                maintain_dataframe_height: false,
            },
        }
    } else {
        lp
    }
}

#[expect(clippy::too_many_arguments)]
fn try_reduce_redundant_join_keys(
    opt: &mut PredicatePushDown,
    lp_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    input_left: &mut Node,
    input_right: &mut Node,
    schema_left: &Arc<Schema>,
    schema_right: &Arc<Schema>,
    output_schema: &mut Arc<Schema>,
    options: &mut Arc<JoinOptionsIR>,
) -> PolarsResult<Option<(Vec<ExprIR>, Arc<Schema>)>> {
    if options.options.left_on_len() <= 1 {
        return Ok(None);
    }

    let (left_on, right_on) = options.options.key_vecs();

    // Only filter a side when removed rows from that side cannot contribute to the join output.
    let reduce_left = match options.args.how {
        JoinType::Inner | JoinType::Right => true,
        #[cfg(feature = "semi_anti_join")]
        JoinType::Semi => true,
        _ => false,
    };
    let reduce_right = match options.args.how {
        JoinType::Inner | JoinType::Left => true,
        #[cfg(feature = "semi_anti_join")]
        JoinType::Semi => true,
        _ => false,
    };

    if !(reduce_left || reduce_right) {
        return Ok(None);
    }

    let mut remove_key = vec![false; left_on.len()];
    let mut pushdown_left = init_indexmap(None);
    let mut pushdown_right = init_indexmap(None);

    if reduce_left {
        collect_redundant_join_key_filters(
            &left_on,
            &right_on,
            options.args.nulls_equal,
            &mut remove_key,
            &mut pushdown_left,
            expr_arena,
            &mut opt.dedup_state,
        );
    }

    if reduce_right {
        collect_redundant_join_key_filters(
            &right_on,
            &left_on,
            options.args.nulls_equal,
            &mut remove_key,
            &mut pushdown_right,
            expr_arena,
            &mut opt.dedup_state,
        );
    }

    if !remove_key.iter().any(|remove| *remove) {
        return Ok(None);
    }

    debug_assert!(remove_key.iter().any(|remove| !*remove));

    if !pushdown_left.is_empty() {
        opt.pushdown_and_assign(*input_left, pushdown_left, lp_arena, expr_arena)?;
    }
    if !pushdown_right.is_empty() {
        opt.pushdown_and_assign(*input_right, pushdown_right, lp_arena, expr_arena)?;
    }

    let original_schema = output_schema.clone();

    let mut new_left_on = Vec::with_capacity(left_on.len());
    let mut new_right_on = Vec::with_capacity(right_on.len());
    for (i, (l, r)) in left_on.iter().zip(right_on.iter()).enumerate() {
        if !remove_key[i] {
            new_left_on.push(l.clone());
            new_right_on.push(r.clone());
        }
    }
    Arc::make_mut(options)
        .options
        .set_keys(new_left_on, new_right_on);

    *output_schema = det_join_schema(schema_left, schema_right, options)?;

    let original_names = original_schema.iter_names().collect::<Vec<_>>();
    let new_names = output_schema.iter_names().collect::<Vec<_>>();
    if original_names == new_names {
        return Ok(None);
    }

    let projections = original_schema
        .iter_names()
        .map(|name| {
            let node = expr_arena.add(AExpr::Column(name.clone()));
            ExprIR::from_node(node, expr_arena)
        })
        .collect();

    Ok(Some((projections, original_schema)))
}

fn collect_redundant_join_key_filters(
    reduced_side_on: &[ExprIR],
    other_side_on: &[ExprIR],
    nulls_equal: bool,
    remove_key: &mut [bool],
    pushdown: &mut PlIndexMap<PlSmallStr, ExprIR>,
    expr_arena: &mut Arena<AExpr>,
    dedup: &mut PredicateDedupState,
) {
    let op = if nulls_equal {
        Operator::EqValidity
    } else {
        Operator::Eq
    };

    let mut l_stack = Vec::new();
    let mut r_stack = Vec::new();

    for group_start in 0..other_side_on.len() {
        let group_node = other_side_on[group_start].node();

        for i in group_start + 1..other_side_on.len() {
            if remove_key[i] {
                continue;
            }

            let other_node = other_side_on[i].node();
            if !expr_arena.get(group_node).is_expr_equal_to_amortized(
                expr_arena.get(other_node),
                expr_arena,
                &mut l_stack,
                &mut r_stack,
            ) {
                continue;
            }

            remove_key[i] = true;

            let lhs = reduced_side_on[group_start].node();
            let rhs = reduced_side_on[i].node();

            if expr_arena.get(lhs).is_expr_equal_to_amortized(
                expr_arena.get(rhs),
                expr_arena,
                &mut l_stack,
                &mut r_stack,
            ) {
                continue;
            }

            let predicate = expr_arena.add(AExpr::BinaryExpr {
                left: lhs,
                op,
                right: rhs,
            });
            let predicate = ExprIR::from_node(predicate, expr_arena);
            insert_predicate_dedup(pushdown, &predicate, expr_arena, dedup);
        }
    }
}

#[cfg(feature = "iejoin")]
#[derive(Debug, Clone)]
struct IEJoinCompatiblePredicate {
    input_lhs: Node,
    input_rhs: Node,
    ie_op: InequalityOperator,
    /// Original input node.
    source_node: Node,
}
