use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_plan::prelude::*;
use polars_utils::broadcast::broadcast_len;
use recursive::recursive;

use super::*;
use crate::expressions::{AggregationContext, PhysicalExpr};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ArmHeight {
    /// A scalar that doesn't depend on the input, which can be replaced by a null.
    Constant,
    /// A single value.
    Scalar,
    Unknown,
}

pub struct TernaryExpr {
    predicate: Arc<dyn PhysicalExpr>,
    truthy: Arc<dyn PhysicalExpr>,
    falsy: Arc<dyn PhysicalExpr>,
    expr: Expr,
    // Can be expensive on small data to run literals in parallel.
    run_par: bool,
    returns_scalar: bool,
    // The input columns of an elementwise arm, which can be evaluated on a
    // subset of the rows and has the height of these columns. Empty if the arm
    // must be evaluated on all rows.
    truthy_filter_columns: Vec<PlSmallStr>,
    falsy_filter_columns: Vec<PlSmallStr>,
    // Evaluate an arm with filter columns on only its selected rows, however
    // many rows it selects.
    always_filter: bool,
    // Evaluate on the rows rather than per group, so that a fallible arm only
    // sees the rows it selects.
    flat_on_groups: bool,
    // What is known about the height of an arm without evaluating it.
    truthy_height: ArmHeight,
    falsy_height: ArmHeight,
    // The dtype of this expression, which is the supertype of the arms and thus
    // can differ from the dtype of an individual arm.
    output_dtype: Option<DataType>,
}

impl TernaryExpr {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        predicate: Arc<dyn PhysicalExpr>,
        truthy: Arc<dyn PhysicalExpr>,
        falsy: Arc<dyn PhysicalExpr>,
        expr: Expr,
        run_par: bool,
        returns_scalar: bool,
        truthy_filter_columns: Vec<PlSmallStr>,
        falsy_filter_columns: Vec<PlSmallStr>,
        always_filter: bool,
        flat_on_groups: bool,
        truthy_height: ArmHeight,
        falsy_height: ArmHeight,
        output_dtype: Option<DataType>,
    ) -> Self {
        Self {
            predicate,
            truthy,
            falsy,
            expr,
            run_par,
            returns_scalar,
            truthy_filter_columns,
            falsy_filter_columns,
            always_filter,
            flat_on_groups,
            truthy_height,
            falsy_height,
            output_dtype,
        }
    }

    /// An empty output column, for when no arm is evaluated.
    fn empty_output(&self, schema: &Schema) -> PolarsResult<Column> {
        let field = self.to_field(schema)?;
        let dtype = match &self.output_dtype {
            Some(dtype) => dtype.clone(),
            None => field.dtype.materialize_unknown(true)?,
        };
        Ok(Column::new_empty(field.name, &dtype))
    }

    /// Casts an arm we return directly to the output dtype of this expression.
    fn cast_arm(&self, arm: Column) -> PolarsResult<Column> {
        match &self.output_dtype {
            Some(dtype) if arm.dtype() != dtype => arm.cast(dtype),
            _ => Ok(arm),
        }
    }
}

fn finish_as_iters<'a>(
    mut ac_truthy: AggregationContext<'a>,
    mut ac_falsy: AggregationContext<'a>,
    mut ac_mask: AggregationContext<'a>,
) -> PolarsResult<AggregationContext<'a>> {
    let ca = ac_truthy
        .iter_groups(false)
        .zip(ac_falsy.iter_groups(false))
        .zip(ac_mask.iter_groups(false))
        .map(|((truthy, falsy), mask)| {
            match (truthy, falsy, mask) {
                (Some(truthy), Some(falsy), Some(mask)) => Some(
                    truthy
                        .as_ref()
                        .zip_with(mask.as_ref().bool()?, falsy.as_ref()),
                ),
                _ => None,
            }
            .transpose()
        })
        .collect::<PolarsResult<ListChunked>>()?
        .with_name(ac_truthy.get_values().name().clone());

    // Aggregation leaves only a single chunk.
    let arr = ca.downcast_iter().next().unwrap();
    let list_vals_len = arr.values().len();

    let mut out = ca.into_column();
    if ac_truthy.arity_should_explode() && ac_falsy.arity_should_explode() && ac_mask.arity_should_explode() &&
        // Exploded list should be equal to groups length.
        list_vals_len == ac_truthy.groups.len()
    {
        out = out.explode(ExplodeOptions {
            empty_as_null: true,
            keep_nulls: true,
        })?
    }

    ac_truthy.with_agg_state(AggState::AggregatedList(out));
    ac_truthy.with_update_groups(UpdateGroups::WithSeriesLen);

    Ok(ac_truthy)
}

impl PhysicalExpr for TernaryExpr {
    fn as_expression(&self) -> Option<&Expr> {
        Some(&self.expr)
    }

    #[recursive]
    fn evaluate_impl(&self, df: &DataFrame, state: &ExecutionState) -> PolarsResult<Column> {
        let mut state = state.split();
        // Don't cache window functions as they run in parallel.
        state.remove_cache_window_flag();
        let mask_series = self.predicate.evaluate(df, &state)?;
        let mask = mask_series.bool()?;

        // Nulls count as false.
        let true_count = mask.num_trues();
        let false_count = mask.len() - true_count;

        // An elementwise arm has the height of its input columns.
        let arm_height =
            |names: &[PlSmallStr]| broadcast_len(names.iter().map(|n| df.column(n).unwrap()));

        // An empty mask selects no row of either arm, so an arm whose height is
        // known without evaluating it, and which may raise, is not evaluated.
        let mut falsy_height_known = false;
        if mask.is_empty() && self.always_filter {
            let known_height = |height: ArmHeight, names: &[PlSmallStr]| {
                PolarsResult::Ok(if height != ArmHeight::Unknown {
                    Some(1)
                } else if !names.is_empty() {
                    Some(arm_height(names)?)
                } else {
                    None
                })
            };
            let truthy_len = known_height(self.truthy_height, &self.truthy_filter_columns)?;
            let falsy_len = known_height(self.falsy_height, &self.falsy_filter_columns)?;
            for len in [truthy_len, falsy_len].into_iter().flatten() {
                polars_ensure!(len <= 1, ShapeMismatch: "mismatch between condition height (0) and arm height ({}) in when/then/otherwise", len);
            }
            if truthy_len.is_some() && falsy_len.is_some() {
                return self.empty_output(df.schema());
            }
            falsy_height_known = falsy_len.is_some();
        }

        // An arm that selects some but not all rows is evaluated on only those
        // rows if it selects at most a quarter of them or `always_filter` is set,
        // otherwise on all rows.
        let should_filter = |count: usize| {
            count > 0 && (count * 4 <= mask.len() || self.always_filter && count < mask.len())
        };
        let filter_truthy = !self.truthy_filter_columns.is_empty() && should_filter(true_count);
        let filter_falsy = !self.falsy_filter_columns.is_empty() && should_filter(false_count);

        let evaluate_filtered = |arm: &dyn PhysicalExpr,
                                 names: &[PlSmallStr],
                                 select_true: bool|
         -> PolarsResult<Column> {
            let selected = mask.rechunk().downcast_as_array().true_and_valid();
            let selection = if select_true { selected } else { !&selected };
            let height = selection.set_bits();
            let filter = BooleanChunked::from_bitmap(PlSmallStr::EMPTY, selection.clone());
            // Common subexpression elimination can add columns of another height,
            // of which only unit-length ones can be broadcast.
            let columns = names
                .iter()
                .map(|name| {
                    let c = df.column(name).unwrap();
                    if c.len() == selection.len() {
                        c.filter(&filter)
                    } else if c.len() == 1 {
                        Ok(c.clone())
                    } else {
                        polars_bail!(ShapeMismatch: "mismatch between condition height ({}) and height of column '{}' ({}) in when/then/otherwise", selection.len(), c.name(), c.len())
                    }
                })
                .collect::<PolarsResult<_>>()?;
            let out = arm.evaluate(&DataFrame::new_with_broadcast(height, columns)?, &state)?;
            polars_ensure!(out.len() == height, ShapeMismatch: "elementwise arm returned {} rows for {} selected rows in when/then/otherwise", out.len(), height);
            Ok(out.deposit(&selection))
        };
        let op_truthy = || {
            if filter_truthy {
                evaluate_filtered(self.truthy.as_ref(), &self.truthy_filter_columns, true)
            } else {
                self.truthy.evaluate(df, &state)
            }
        };
        let op_falsy = || {
            if filter_falsy {
                evaluate_filtered(self.falsy.as_ref(), &self.falsy_filter_columns, false)
            } else {
                self.falsy.evaluate(df, &state)
            }
        };

        let (truthy, falsy);
        if true_count == 0 && !falsy_height_known {
            falsy = op_falsy()?;
            match (mask.len(), falsy.len()) {
                (l, 1) if l != 1 => return self.cast_arm(falsy.new_from_index(0, l)),
                (1, r) if r != 1 => return self.cast_arm(falsy),
                (1, 1) if self.truthy_height != ArmHeight::Unknown => return self.cast_arm(falsy),
                (1, 1) if !self.truthy_filter_columns.is_empty() => {
                    let height = arm_height(&self.truthy_filter_columns)?;
                    return self.cast_arm(falsy.new_from_index(0, height));
                },
                (1, 1) => {}, // Forced to evaluate truthy to resolve broadcast height.
                (l, r) => {
                    polars_ensure!(l == r, ShapeMismatch: "mismatch between condition height ({}) and falsy height ({}) in when/then/otherwise", l, r);
                    return self.cast_arm(falsy);
                },
            }
            truthy = op_truthy()?;
        } else if false_count == 0 {
            truthy = op_truthy()?;
            match (mask.len(), truthy.len()) {
                (l, 1) if l != 1 => return self.cast_arm(truthy.new_from_index(0, l)),
                (1, r) if r != 1 => return self.cast_arm(truthy),
                (1, 1) if self.falsy_height != ArmHeight::Unknown => return self.cast_arm(truthy),
                (1, 1) if !self.falsy_filter_columns.is_empty() => {
                    let height = arm_height(&self.falsy_filter_columns)?;
                    return self.cast_arm(truthy.new_from_index(0, height));
                },
                (1, 1) => {}, // Forced to evaluate falsy to resolve broadcast height.
                (l, r) => {
                    polars_ensure!(l == r, ShapeMismatch: "mismatch between condition height ({}) and truthy height ({}) in when/then/otherwise", l, r);
                    return self.cast_arm(truthy);
                },
            }
            falsy = op_falsy()?; // Forced to evaluate falsy to resolve broadcast height.
        } else if self.run_par {
            let (t, f) = RAYON.install(|| rayon::join(op_truthy, op_falsy));
            truthy = t?;
            falsy = f?;
        } else {
            truthy = op_truthy()?;
            falsy = op_falsy()?;
        };

        truthy.zip_with(mask, &falsy)
    }

    fn to_field(&self, input_schema: &Schema) -> PolarsResult<Field> {
        self.truthy.to_field(input_schema)
    }

    #[allow(clippy::ptr_arg)]
    #[recursive]
    fn evaluate_on_groups_impl<'a>(
        &self,
        df: &DataFrame,
        groups: &'a GroupPositions,
        state: &ExecutionState,
    ) -> PolarsResult<AggregationContext<'a>> {
        if self.flat_on_groups {
            let out = self.evaluate(df, state)?;
            return Ok(if self.returns_scalar {
                AggregationContext::from_agg_state(
                    AggState::LiteralScalar(out),
                    Cow::Borrowed(groups),
                )
            } else {
                AggregationContext::new(out, Cow::Borrowed(groups), false)
            });
        }
        let op_mask = || self.predicate.evaluate_on_groups(df, groups, state);
        let op_truthy = || self.truthy.evaluate_on_groups(df, groups, state);
        let op_falsy = || self.falsy.evaluate_on_groups(df, groups, state);

        use AggState::*;

        let (mut ac_mask, mut ac_truthy, mut ac_falsy);
        if self.always_filter
            && (self.truthy_height == ArmHeight::Constant
                || self.falsy_height == ArmHeight::Constant)
        {
            // A constant arm that no row selects is replaced by a null, as it may raise.
            ac_mask = op_mask()?;
            let (true_count, len) = {
                let mask = ac_mask.flat_naive();
                (mask.bool()?.num_trues(), mask.len())
            };
            let arm_ac = |arm: &dyn PhysicalExpr, height, unselected: bool| {
                if height != ArmHeight::Constant || !unselected {
                    return arm.evaluate_on_groups(df, groups, state);
                }
                let field = arm.to_field(df.schema())?;
                let dtype = field.dtype.materialize_unknown(true)?;
                Ok(AggregationContext::from_agg_state(
                    LiteralScalar(Column::full_null(field.name, 1, &dtype)),
                    Cow::Borrowed(groups),
                ))
            };
            ac_truthy = arm_ac(self.truthy.as_ref(), self.truthy_height, true_count == 0)?;
            ac_falsy = arm_ac(self.falsy.as_ref(), self.falsy_height, true_count == len)?;
        } else {
            let (mask, (truthy, falsy)) = if self.run_par {
                RAYON.install(|| rayon::join(op_mask, || rayon::join(op_truthy, op_falsy)))
            } else {
                (op_mask(), (op_truthy(), op_falsy()))
            };
            (ac_mask, ac_truthy, ac_falsy) = (mask?, truthy?, falsy?);
        }

        // Check if there are any:
        // - non-unit literals
        // - AggregatedScalar or AggregatedList
        let mut has_non_unit_literal = false;
        let mut has_agg_scalar = false;
        let mut has_agg_list = false;
        let mut has_not_agg = false;
        let mut has_large_groups = false;
        // Unknown groups (rows and their positions do not match initial groups).
        let mut non_aggregated_unknown_groups = false;

        for ac in [&ac_mask, &ac_truthy, &ac_falsy].into_iter() {
            match ac.agg_state() {
                LiteralScalar(s) => {
                    has_non_unit_literal = s.len() != 1;

                    if has_non_unit_literal {
                        break;
                    }
                },
                NotAggregated(_) => {
                    has_not_agg = true;
                    has_large_groups |= ac.has_large_groups();
                    non_aggregated_unknown_groups |= !ac.original_groups;
                },
                AggregatedScalar(_) => has_agg_scalar = true,
                AggregatedList(_) => has_agg_list = true,
            }
        }
        let has_aggregated = has_agg_scalar || has_agg_list;

        if has_non_unit_literal {
            // finish_as_iters for non-unit literals to avoid materializing the
            // literal inputs per-group.
            if state.verbose() {
                eprintln!("ternary agg: finish as iters due to non-unit literal")
            }
            return finish_as_iters(ac_truthy, ac_falsy, ac_mask);
        }

        if !has_aggregated && !non_aggregated_unknown_groups {
            // Everything is flat (either NotAggregated or a unit literal).
            if state.verbose() {
                eprintln!("ternary agg: finish all not-aggregated or unit literal");
            }

            let out = ac_truthy
                .get_values()
                .zip_with(ac_mask.get_values().bool()?, ac_falsy.get_values())?;

            for ac in [&ac_mask, &ac_truthy, &ac_falsy].into_iter() {
                if matches!(ac.agg_state(), NotAggregated(_)) {
                    let ac_target = ac;

                    return Ok(AggregationContext {
                        state: NotAggregated(out),
                        groups: ac_target.groups.clone(),
                        update_groups: ac_target.update_groups,
                        original_groups: ac_target.original_groups,
                    });
                }
            }

            ac_truthy.with_agg_state(LiteralScalar(out));

            return Ok(ac_truthy);
        }

        let may_broadcast_scalars = has_agg_scalar
            && has_not_agg
            && !has_agg_list
            && !has_large_groups
            && !non_aggregated_unknown_groups
            && !groups.is_empty()
            && !groups.is_overlapping();
        if may_broadcast_scalars {
            // Zip once on all values, with the scalars repeated over their groups.
            let acs = [&mut ac_truthy, &mut ac_falsy, &mut ac_mask];
            let t = acs
                .iter()
                .position(|ac| matches!(ac.agg_state(), NotAggregated(_)))
                .unwrap();
            let aligned = acs.iter().all(|ac| match ac.agg_state() {
                NotAggregated(_) => ac.is_aligned_with(acs[t]),
                _ => true,
            });
            if aligned && let Some(target) = acs[t].flat_broadcast_target() {
                let [truthy, falsy, mask] = acs.each_ref().map(|ac| match ac.agg_state() {
                    AggregatedScalar(c) => target.repeat(c),
                    _ => Ok(ac.get_values().clone()),
                });
                let out = truthy?.zip_with(mask?.bool()?, &falsy?)?;
                acs[t].finish_broadcast(target, out)?;
                if state.verbose() {
                    eprintln!("ternary agg: finish NotAggregated with broadcast AggregatedScalar");
                }
                return Ok(match t {
                    0 => ac_truthy,
                    1 => ac_falsy,
                    _ => ac_mask,
                });
            }
        }

        for ac in [&mut ac_mask, &mut ac_truthy, &mut ac_falsy].into_iter() {
            if matches!(ac.agg_state(), NotAggregated(_)) {
                let _ = ac.aggregated();
            }
        }

        // At this point the input agg states are one of the following:
        // * `Literal` where `s.len() == 1`
        // * `AggregatedList`
        // * `AggregatedScalar`

        let mut non_literal_acs = Vec::<&AggregationContext>::with_capacity(3);

        // non_literal_acs will have at least 1 item because has_aggregated was
        // true from above.
        for ac in [&ac_mask, &ac_truthy, &ac_falsy].into_iter() {
            if !matches!(ac.agg_state(), LiteralScalar(_)) {
                non_literal_acs.push(ac);
            }
        }

        for (ac_l, ac_r) in non_literal_acs.iter().zip(non_literal_acs.iter().skip(1)) {
            if std::mem::discriminant(ac_l.agg_state()) != std::mem::discriminant(ac_r.agg_state())
            {
                // Mix of AggregatedScalar and AggregatedList is done per group,
                // as every row of the AggregatedScalar must be broadcasted to a
                // list of the same length as the corresponding AggregatedList
                // row.
                if state.verbose() {
                    eprintln!(
                        "ternary agg: finish as iters due to mix of AggregatedScalar and AggregatedList"
                    )
                }
                return finish_as_iters(ac_truthy, ac_falsy, ac_mask);
            }
        }

        // At this point, the possible combinations are:
        // * mix of unit literals and AggregatedScalar
        //   * `zip_with` can be called directly with the series
        // * mix of unit literals and AggregatedList
        //   * `zip_with` can be called with the flat values after the offsets
        //     have been checked for alignment
        let ac_target = non_literal_acs.first().unwrap();

        let agg_state_out = match ac_target.agg_state() {
            AggregatedList(_) => {
                // Ternary can be applied directly on the flattened series,
                // given that their offsets have been checked to be equal.
                if state.verbose() {
                    eprintln!("ternary agg: finish AggregatedList")
                }

                for (ac_l, ac_r) in non_literal_acs.iter().zip(non_literal_acs.iter().skip(1)) {
                    match (ac_l.agg_state(), ac_r.agg_state()) {
                        (AggregatedList(s_l), AggregatedList(s_r)) => {
                            let check = s_l.list().unwrap().offsets()?.as_slice()
                                == s_r.list().unwrap().offsets()?.as_slice();

                            polars_ensure!(
                                check,
                                ShapeMismatch: "shapes of `self`, `mask` and `other` are not suitable for `zip_with` operation"
                            );
                        },
                        _ => unreachable!(),
                    }
                }

                let truthy = if let AggregatedList(s) = ac_truthy.agg_state() {
                    s.list().unwrap().get_inner().into_column()
                } else {
                    ac_truthy.get_values().clone()
                };

                let falsy = if let AggregatedList(s) = ac_falsy.agg_state() {
                    s.list().unwrap().get_inner().into_column()
                } else {
                    ac_falsy.get_values().clone()
                };

                let mask = if let AggregatedList(s) = ac_mask.agg_state() {
                    s.list().unwrap().get_inner().into_column()
                } else {
                    ac_mask.get_values().clone()
                };

                let out = truthy.zip_with(mask.bool()?, &falsy)?;

                // The output series is guaranteed to be aligned with expected
                // offsets buffer of the result, so we construct the result
                // ListChunked directly from the 2.
                let out = out.rechunk();
                // @scalar-opt
                // @partition-opt
                let values = out.as_materialized_series().array_ref(0);
                let offsets = ac_target.get_values().list().unwrap().offsets()?;
                let arrow_dtype = LargeListArray::default_datatype(values.dtype().clone());

                // SAFETY: offsets are correct.
                let arr = LargeListArray::new(arrow_dtype, offsets, values.clone(), None);

                // SAFETY: the values are the chunk of `out`.
                let mut out = unsafe {
                    ListChunked::from_chunks_and_dtype(
                        truthy.name().clone(),
                        vec![arr.boxed()],
                        DataType::List(Box::new(out.dtype().clone())),
                    )
                };

                if ac_target.get_values().list().unwrap()._can_fast_explode() {
                    out.set_fast_explode();
                };

                let out = out.into_column();

                AggregatedList(out)
            },
            AggregatedScalar(_) => {
                if state.verbose() {
                    eprintln!("ternary agg: finish AggregatedScalar")
                }

                let out = ac_truthy
                    .get_values()
                    .zip_with(ac_mask.get_values().bool()?, ac_falsy.get_values())?;
                AggregatedScalar(out)
            },
            _ => {
                unreachable!()
            },
        };

        Ok(AggregationContext {
            state: agg_state_out,
            groups: ac_target.groups.clone(),
            update_groups: ac_target.update_groups,
            original_groups: ac_target.original_groups,
        })
    }

    fn is_scalar(&self) -> bool {
        self.returns_scalar
    }
}
