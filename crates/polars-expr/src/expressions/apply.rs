use std::borrow::Cow;

use polars_core::chunked_array::builder::get_list_builder;
use polars_core::chunked_array::from_iterator_par::{
    ChunkedCollectParIterExt, try_list_from_par_iter,
};
use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use rayon::prelude::*;

use super::*;
use crate::dispatch::GroupsUdf;
use crate::expressions::{AggState, AggregationContext, PhysicalExpr, UpdateGroups};

/// A function of columns that also needs the execution state of the expression calling it.
pub(crate) trait StatefulUdf: Send + Sync {
    fn call_udf_with_state(
        &self,
        inputs: &mut [Column],
        state: &ExecutionState,
    ) -> PolarsResult<Column>;
}

#[derive(Clone)]
pub struct ApplyExpr {
    inputs: Vec<Arc<dyn PhysicalExpr>>,
    function: SpecialEq<Arc<dyn ColumnsUdf>>,
    /// Called instead of `function` if set.
    stateful_function: Option<Arc<dyn StatefulUdf>>,
    groups_function: Option<SpecialEq<Arc<dyn GroupsUdf>>>,
    expr: Expr,
    flags: FunctionFlags,
    function_operates_on_scalar: bool,
    input_schema: Arc<Schema>,
    allow_threading: bool,
    check_lengths: bool,
    is_fallible: bool,
    /// Per-group scalar inputs may be broadcast, see `inputs_are_row_wise` in the planner.
    row_wise_inputs: bool,
    /// Equal rows may get different results in one call, so constant inputs are not evaluated once.
    varies_per_row: bool,

    /// Output field of the expression excluding potential aggregation.
    output_field: Field,
}

impl ApplyExpr {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        inputs: Vec<Arc<dyn PhysicalExpr>>,
        function: SpecialEq<Arc<dyn ColumnsUdf>>,
        groups_function: Option<SpecialEq<Arc<dyn GroupsUdf>>>,
        expr: Expr,
        options: FunctionOptions,
        allow_threading: bool,
        input_schema: Arc<Schema>,
        non_aggregated_output_field: Field,
        function_operates_on_scalar: bool,
        is_fallible: bool,
        row_wise_inputs: bool,
        varies_per_row: bool,
    ) -> Self {
        debug_assert!(
            !options.is_length_preserving()
                || !options.flags.contains(FunctionFlags::RETURNS_SCALAR),
            "expr {expr:?} is not implemented correctly. 'returns_scalar' and 'elementwise' are mutually exclusive",
        );

        Self {
            inputs,
            function,
            stateful_function: None,
            groups_function,
            expr,
            flags: options.flags,
            function_operates_on_scalar,
            input_schema,
            allow_threading,
            check_lengths: options.check_lengths(),
            output_field: non_aggregated_output_field,
            is_fallible,
            row_wise_inputs,
            varies_per_row,
        }
    }

    /// Calls `function` with the execution state, e.g. to run expressions under the query's
    /// cancellation token.
    pub(crate) fn with_stateful_function(mut self, function: Arc<dyn StatefulUdf>) -> Self {
        self.stateful_function = Some(function);
        self
    }

    #[allow(clippy::ptr_arg)]
    fn prepare_multiple_inputs<'a>(
        &self,
        df: &DataFrame,
        groups: &'a GroupPositions,
        state: &ExecutionState,
    ) -> PolarsResult<Vec<AggregationContext<'a>>> {
        let f = |e: &Arc<dyn PhysicalExpr>| e.evaluate_on_groups(df, groups, state);
        if self.allow_threading {
            RAYON.install(|| self.inputs.par_iter().map(f).collect())
        } else {
            self.inputs.iter().map(f).collect()
        }
    }

    fn finish_apply_groups<'a>(
        &self,
        mut ac: AggregationContext<'a>,
        ca: ListChunked,
    ) -> PolarsResult<AggregationContext<'a>> {
        let c = if self.is_scalar() {
            let out = ca
                .explode(ExplodeOptions {
                    empty_as_null: true,
                    keep_nulls: true,
                })
                .unwrap();
            // if the explode doesn't return the same len, it wasn't scalar.
            polars_ensure!(out.len() == ca.len(), InvalidOperation: "expected scalar for expr: {}, got {}", self.expr, &out);
            ac.update_groups = UpdateGroups::No;
            out.into_column()
        } else {
            ac.with_update_groups(UpdateGroups::WithSeriesLen);
            ca.into_series().into()
        };

        ac.with_values_and_args(c, true, None, false, self.is_scalar())?;

        Ok(ac)
    }

    fn get_input_schema(&self, _df: &DataFrame) -> Cow<'_, Schema> {
        Cow::Borrowed(self.input_schema.as_ref())
    }

    /// Evaluates and flattens `Option<Column>` to `Column`.
    fn eval_and_flatten(
        &self,
        inputs: &mut [Column],
        state: &ExecutionState,
    ) -> PolarsResult<Column> {
        self.call_udf(inputs, state)
    }

    fn call_udf(&self, inputs: &mut [Column], state: &ExecutionState) -> PolarsResult<Column> {
        match &self.stateful_function {
            Some(f) => f.call_udf_with_state(inputs, state),
            None => self.function.call_udf(inputs),
        }
    }

    fn apply_single_group_aware<'a>(
        &self,
        mut ac: AggregationContext<'a>,
        state: &ExecutionState,
    ) -> PolarsResult<AggregationContext<'a>> {
        // Fix up groups for AggregatedScalar, so that we can pretend they are just normal groups.
        ac.set_groups_for_undefined_agg_states();

        let name = ac.get_values().name().clone();
        let f = |opt_s: Option<Series>| match opt_s {
            None => Ok(None),
            Some(mut s) => {
                if self.flags.contains(FunctionFlags::PASS_NAME_TO_APPLY) {
                    s.rename(name.clone());
                }
                Ok(Some(
                    self.call_udf(&mut [Column::from(s)], state)?
                        .take_materialized_series(),
                ))
            },
        };

        // In case of overlapping (rolling) groups, we build groups in a lazy manner to avoid
        // memory explosion.
        // TODO: support Idx GroupsType.
        if matches!(ac.agg_state(), AggState::NotAggregated(_)) && ac.groups.is_overlapping() {
            let ca: ChunkedArray<_> = if self.allow_threading {
                ac.par_iter_groups_lazy()
                    .map(f)
                    .collect::<PolarsResult<_>>()?
            } else {
                ac.iter_groups_lazy().map(f).collect::<PolarsResult<_>>()?
            };
            return self.finish_apply_groups(ac, ca.with_name(name));
        }

        // At this point, calling aggregated() will not lead to memory explosion.
        let agg = match ac.agg_state() {
            AggState::AggregatedScalar(s) => s.to_unit_list(),
            _ => ac.aggregated(),
        };

        // Collection of empty list leads to a null dtype. See: #3687.
        if agg.is_empty() {
            // Create input for the function to determine the output dtype, see #3946.
            let agg = agg.list().unwrap();
            let input_dtype = agg.inner_dtype();
            let input = Column::full_null(name.clone(), 0, input_dtype);

            let output = self.eval_and_flatten(&mut [input], state)?;
            let ca = ListChunked::full(name, output.as_materialized_series(), 0);
            return self.finish_apply_groups(ac, ca);
        }

        let ca: ListChunked = if self.allow_threading {
            let lst = agg.list().unwrap();
            let iter = lst.par_iter().map(f);

            if self.output_field.dtype.is_known() {
                let dtype = self.output_field.dtype.clone();
                let dtype = dtype.implode();
                RAYON.install(|| {
                    iter.collect_ca_with_dtype::<PolarsResult<_>>(PlSmallStr::EMPTY, dtype)
                })?
            } else {
                RAYON.install(|| try_list_from_par_iter(iter, PlSmallStr::EMPTY))?
            }
        } else {
            agg.list()
                .unwrap()
                .series_iter()
                .map(f)
                .collect::<PolarsResult<_>>()?
        };

        self.finish_apply_groups(ac, ca.with_name(name))
    }

    /// Apply elementwise e.g. ignore the group/list indices.
    fn apply_single_elementwise<'a>(
        &self,
        mut ac: AggregationContext<'a>,
        state: &ExecutionState,
    ) -> PolarsResult<AggregationContext<'a>> {
        let (c, aggregated) = match ac.agg_state() {
            AggState::AggregatedList(c) => {
                let ca = c.list().unwrap();
                let out = ca.apply_to_inner(&|s| {
                    Ok(self
                        .eval_and_flatten(&mut [s.into_column()], state)?
                        .take_materialized_series())
                })?;
                (out.into_column(), true)
            },
            AggState::NotAggregated(c) => {
                let (out, aggregated) = (self.eval_and_flatten(&mut [c.clone()], state)?, false);
                check_map_output_len(c.len(), out.len(), &self.expr)?;
                (out, aggregated)
            },
            agg_state => {
                ac.with_agg_state(
                    agg_state.try_map(|s| self.eval_and_flatten(&mut [s.clone()], state))?,
                );
                return Ok(ac);
            },
        };

        ac.with_values_and_args(c, aggregated, Some(&self.expr), true, self.is_scalar())?;
        Ok(ac)
    }

    // Fast-path when every AggState is a LiteralScalar. This path avoids calling aggregated() or
    // groups(), and returns a LiteralScalar, on the implicit condition that the function is pure.
    fn apply_all_literal_elementwise<'a>(
        &self,
        mut acs: Vec<AggregationContext<'a>>,
        state: &ExecutionState,
    ) -> PolarsResult<AggregationContext<'a>> {
        let mut cols = acs
            .iter()
            .map(|ac| ac.get_values().clone())
            .collect::<Vec<_>>();
        let out = self.call_udf(&mut cols, state)?;
        polars_ensure!(
            out.len() == 1,
            ComputeError: "elementwise expression {:?} must return exactly 1 value on literals, got {}",
                &self.expr, out.len()
        );
        let mut ac = acs.pop().unwrap();
        ac.with_literal(out);
        Ok(ac)
    }

    fn apply_multiple_elementwise<'a>(
        &self,
        mut acs: Vec<AggregationContext<'a>>,
        must_aggregate: bool,
        state: &ExecutionState,
    ) -> PolarsResult<AggregationContext<'a>> {
        // At this stage, we either have (with or without LiteralScalars):
        // - one or more AggregatedList or NotAggregated ACs
        // - one or more AggregatedScalar ACs

        let mut previous = None;
        for ac in acs.iter_mut() {
            // TBD: If we want to be strict, we would check all groups
            if matches!(
                ac.state,
                AggState::LiteralScalar(_) | AggState::AggregatedScalar(_)
            ) {
                continue;
            }

            if must_aggregate {
                ac.aggregated();
            }

            if matches!(ac.state, AggState::AggregatedList(_)) {
                if let Some(p) = previous {
                    ac.groups().check_lengths(p)?;
                }
                previous = Some(ac.groups());
            }
        }

        // At this stage, we do not have both AggregatedList and NotAggregated ACs

        // The first non-LiteralScalar AC will be used as the base AC to retain the context
        let base_ac_idx = acs.iter().position(|ac| !ac.is_literal()).unwrap();

        match acs[base_ac_idx].agg_state() {
            AggState::AggregatedList(s) => {
                let aggregated = acs.iter().any(|ac| ac.is_aggregated());
                let ca = s.list().unwrap();
                let input_len = s.len();

                let out = ca.apply_to_inner(&|_| {
                    let mut cols = acs
                        .iter()
                        .map(|ac| ac.flat_naive().into_owned())
                        .collect::<Vec<_>>();
                    Ok(self
                        .call_udf(&mut cols, state)?
                        .as_materialized_series()
                        .clone())
                })?;

                let out = out.into_column();
                if self.check_lengths {
                    check_map_output_len(input_len, out.len(), &self.expr)?;
                }

                let mut ac = acs.swap_remove(base_ac_idx);
                ac.with_values_and_args(
                    out,
                    aggregated,
                    Some(&self.expr),
                    false,
                    self.is_scalar(),
                )?;
                Ok(ac)
            },
            _ => {
                let aggregated = acs.iter().any(|ac| ac.is_aggregated());
                debug_assert!(aggregated == self.is_scalar());

                let mut cols = acs
                    .iter()
                    .map(|ac| ac.flat_naive().into_owned())
                    .collect::<Vec<_>>();

                let input_len = cols[base_ac_idx].len();
                let out = self.call_udf(&mut cols, state)?;
                if self.check_lengths {
                    check_map_output_len(input_len, out.len(), &self.expr)?;
                }

                let mut ac = acs.swap_remove(base_ac_idx);
                ac.with_values_and_args(
                    out,
                    aggregated,
                    Some(&self.expr),
                    false,
                    self.is_scalar(),
                )?;
                Ok(ac)
            },
        }
    }

    fn apply_multiple_group_aware<'a>(
        &self,
        mut acs: Vec<AggregationContext<'a>>,
        df: &DataFrame,
        state: &ExecutionState,
    ) -> PolarsResult<AggregationContext<'a>> {
        let mut container = vec![Default::default(); acs.len()];
        let schema = self.get_input_schema(df);
        let field = self.to_field(&schema)?;
        // Without groups there is no output to take the dtype of a dynamic literal from.
        let dtype = field.dtype.clone().materialize_unknown(true)?;

        // Aggregate representation of the aggregation contexts,
        // then unpack the lists and finally create iterators from this list chunked arrays.
        let mut iters = acs
            .iter_mut()
            .map(|ac| ac.iter_groups(self.flags.contains(FunctionFlags::PASS_NAME_TO_APPLY)))
            .collect::<Vec<_>>();

        // Length of the items to iterate over.
        let len = iters[0].size_hint().0;

        let ca = if dtype.is_known() {
            let mut builder = get_list_builder(&dtype, len * 5, len, field.name);
            for _ in 0..len {
                container.clear();
                for iter in &mut iters {
                    match iter.next().unwrap() {
                        None => {
                            builder.append_null();
                        },
                        Some(s) => container.push(s.deep_clone().into()),
                    }
                }
                let out = self
                    .call_udf(&mut container, state)
                    .map(|c| c.take_materialized_series())?;

                builder.append_series(&out)?
            }
            builder.finish()
        } else {
            // We still need this branch to materialize unknown/ data dependent types in eager. :(
            (0..len)
                .map(|_| {
                    container.clear();
                    for iter in &mut iters {
                        match iter.next().unwrap() {
                            None => return Ok(None),
                            Some(s) => container.push(s.deep_clone().into()),
                        }
                    }
                    Ok(Some(
                        self.call_udf(&mut container, state)?
                            .take_materialized_series(),
                    ))
                })
                .collect::<PolarsResult<ListChunked>>()?
                .with_name(field.name.clone())
        };
        #[cfg(debug_assertions)]
        {
            let inner = ca.dtype().inner_dtype().unwrap();
            if dtype.is_known() {
                assert_eq!(inner, &dtype);
            }
        }

        drop(iters);

        // Take the first aggregation context as that is the input series.
        let ac = acs.swap_remove(0);
        self.finish_apply_groups(ac, ca)
    }

    /// Calls the function once on all values, with every per-group scalar repeated over its
    /// group. Falls back to `apply_multiple_group_aware` for unaligned values.
    fn apply_multiple_scalar_broadcast<'a>(
        &self,
        mut acs: Vec<AggregationContext<'a>>,
        df: &DataFrame,
        state: &ExecutionState,
    ) -> PolarsResult<AggregationContext<'a>> {
        let is_values = |ac: &AggregationContext| !ac.is_literal() && !ac.agg_state().is_scalar();
        let values_inputs = (0..acs.len())
            .filter(|&i| is_values(&acs[i]))
            .collect::<Vec<_>>();
        let base = values_inputs[0];
        let target = if values_inputs.len() == 1 {
            Some(acs[base].broadcast_target()?)
        } else if values_inputs
            .iter()
            .all(|&i| acs[i].is_aligned_with(&acs[base]))
        {
            // The other value inputs are aligned with the flat values only.
            acs[base].flat_broadcast_target()
        } else {
            None
        };
        let Some(target) = target else {
            return self.apply_multiple_group_aware(acs, df, state);
        };

        let mut cols = acs
            .iter()
            .enumerate()
            .map(|(i, ac)| match ac.agg_state() {
                // Before the other arms: in the list variant the base context holds the lists.
                _ if i == base => Ok(target.values.clone()),
                AggState::AggregatedScalar(c) => target.repeat(c),
                // Unit literals and aligned value inputs.
                _ => Ok(ac.get_values().clone()),
            })
            .collect::<PolarsResult<Vec<_>>>()?;
        let out = self.call_udf(&mut cols, state)?;

        let mut ac = acs.swap_remove(base);
        ac.finish_broadcast(target, out.with_name(self.output_field.name().clone()))?;
        Ok(ac)
    }
}

fn check_map_output_len(input_len: usize, output_len: usize, expr: &Expr) -> PolarsResult<()> {
    polars_ensure!(
        input_len == output_len, expr = expr, InvalidOperation:
        "output length of `map` ({}) must be equal to the input length ({}); \
        consider using `apply` instead", output_len, input_len
    );
    Ok(())
}

/// Whether the first input is dictionary-coded and every other input is a constant that can
/// broadcast to its length.
fn first_input_is_dictionary(inputs: &[Column]) -> bool {
    let Some((first, rest)) = inputs.split_first() else {
        return false;
    };
    first.as_dictionary_column().is_some()
        && rest
            .iter()
            .all(|c| c.len() == 1 || (c.len() == first.len() && c.as_scalar_column().is_some()))
}

fn can_evaluate_on_dictionary(expr: &Expr) -> bool {
    match expr {
        Expr::AnonymousFunction { .. }
        | Expr::Function {
            function: FunctionExpr::SetSortedFlag(_),
            ..
        } => false,
        #[cfg(feature = "ffi_plugin")]
        Expr::Function {
            function: FunctionExpr::FfiPlugin { .. },
            ..
        } => false,
        _ => true,
    }
}

impl PhysicalExpr for ApplyExpr {
    fn as_expression(&self) -> Option<&Expr> {
        Some(&self.expr)
    }

    fn evaluate_impl(&self, df: &DataFrame, state: &ExecutionState) -> PolarsResult<Column> {
        let f = |e: &Arc<dyn PhysicalExpr>| e.evaluate(df, state);
        let mut inputs = if self.allow_threading && self.inputs.len() > 1 {
            RAYON.install(|| {
                self.inputs
                    .par_iter()
                    .map(f)
                    .collect::<PolarsResult<Vec<_>>>()
            })
        } else {
            self.inputs.iter().map(f).collect::<PolarsResult<Vec<_>>>()
        }?;

        // If the function is elementwise and all columns are scalar
        // we can only evaluate once and then broadcast.
        let constant_len = if self.flags.is_elementwise() && !self.varies_per_row {
            constant_broadcast_len(&inputs)
        } else {
            None
        };
        if constant_len.is_some() {
            for c in inputs.iter_mut() {
                if c.len() > 1 {
                    *c = c.new_from_index(0, 1);
                }
            }
        }

        // An elementwise function of a dictionary-coded column (and constants) is evaluated once
        // per dictionary value the rows use. User functions (including plugins) may depend on
        // row order or count, and `set_sorted` describes the order of the rows.
        if constant_len.is_none()
            && self.flags.is_elementwise()
            && can_evaluate_on_dictionary(&self.expr)
            && first_input_is_dictionary(&inputs)
        {
            let dict_col = inputs[0].as_dictionary_column().unwrap().clone();
            let in_name = inputs[0].name().clone();
            let out = dict_col.apply_elementwise(|values| {
                let n = values.len();
                let mut value_inputs = inputs
                    .iter()
                    .enumerate()
                    .map(|(i, c)| {
                        if i == 0 {
                            values.clone().into_column()
                        } else if c.len() == 1 {
                            // Some kernels require a length-1 argument, e.g. `replace`'s mapping.
                            c.clone()
                        } else {
                            c.new_from_index(0, n)
                        }
                    })
                    .collect::<Vec<_>>();
                Ok(self
                    .eval_and_flatten(&mut value_inputs, state)?
                    .take_materialized_series())
            })?;
            // A function that infers its output dtype from the values (e.g. `str.to_decimal`)
            // may infer another one from the distinct values; then evaluate it per row.
            if out.dtype() == self.output_field.dtype() {
                return Ok(if self.flags.contains(FunctionFlags::ALLOW_RENAME) {
                    out
                } else {
                    out.with_name(in_name)
                });
            }
        }

        let out = if self.flags.contains(FunctionFlags::ALLOW_RENAME) {
            self.eval_and_flatten(&mut inputs, state)?
        } else {
            let in_name = inputs[0].name().clone();
            self.eval_and_flatten(&mut inputs, state)?
                .with_name(in_name)
        };

        Ok(match constant_len {
            Some(len) => {
                debug_assert_eq!(out.len(), 1);
                out.new_from_index(0, len)
            },
            None => out,
        })
    }

    #[allow(clippy::ptr_arg)]
    fn evaluate_on_groups_impl<'a>(
        &self,
        df: &DataFrame,
        groups: &'a GroupPositions,
        state: &ExecutionState,
    ) -> PolarsResult<AggregationContext<'a>> {
        // Some function have specialized implementation.
        if let Some(groups_function) = self.groups_function.as_ref() {
            return groups_function.evaluate_on_groups(&self.inputs, df, groups, state);
        }

        if self.inputs.len() == 1 {
            let mut ac = self.inputs[0].evaluate_on_groups(df, groups, state)?;

            if self.flags.is_elementwise() && (!self.is_fallible || ac.groups_cover_all_values()) {
                self.apply_single_elementwise(ac, state)
            } else {
                self.apply_single_group_aware(ac, state)
            }
        } else {
            let mut acs = self.prepare_multiple_inputs(df, groups, state)?;

            match self.flags.is_elementwise() {
                false => self.apply_multiple_group_aware(acs, df, state),
                true => {
                    // Implementation dispatch:
                    // The current implementation of `apply_multiple_elementwise` requires the
                    // multiple inputs to have a compatible data layout as it invokes `flat_naive()`.
                    // Compatible means matching as-is, or possibly matching after aggregation,
                    // or matching after an implicit broadcast by the function.

                    // The dispatch logic between the implementations depends on the combination of aggstates:
                    // - Any presence of LiteralScalar is immaterial as it gets broadcasted in the UDF.
                    // - Combination of AggregatedScalar and AggregatedList => NOT compatible.
                    // - Combination of AggregatedScalar and NotAggregated => NOT compatible.
                    // - Any other combination => compatible, and therefore allowed for elementwise.
                    //   In this case, aggregated() on NotAggregated may be required; however, it can be
                    //   prohibitively memory expensive when dealing with overlapping (e.g., rolling) groups,
                    //   in which case we fall-back to group_aware.

                    // Consequently, these may follow the elementwise path (not exhaustive):
                    // - All AggregatedScalar
                    // - A combination of AggregatedList(s) and NotAggregated(s) without expensive aggregation.
                    // - Either of the above with or without LiteralScalar

                    // Visually, in the case of 2 aggstates:
                    // Legend:
                    // - el = elementwise, no need to aggregate() NotAgg
                    // - el + agg = elementwise, but must aggregate() NotAgg
                    // - ga = group_aware
                    // - sb = scalar broadcast, may fall back to group_aware
                    // - alit = all_literal
                    // - * = broadcast falls back to group_aware
                    // - ~ = same as mirror pair (symmetric)
                    //
                    //              | AggList | NotAgg   | AggScalar | LitScalar
                    //   --------------------------------------------------------
                    //    AggList   |   el*   | depends* |    sb     |     el
                    //    NotAgg    |    ~    | depends* |    sb     |     el
                    //    AggScalar |    ~    |    ~     |    el     |     el
                    //    LitScalar |    ~    |    ~     |     ~     |    alit
                    //
                    // In case it depends, extending to any combination of multiple aggstates
                    // (a) Multiple NotAggs, w/o AggList
                    //
                    //                   | !has_rolling | has_rolling
                    //   -------------------------------------------------
                    //    groups match   |      el      |     el
                    //    groups_diverge |    el+agg    |     ga
                    //
                    // (b) Multiple NotAggs, with at least 1 AggList
                    //
                    //                   | !has_rolling | has_rolling
                    //   -------------------------------------------------
                    //    groups match   |    el+agg    |     ga
                    //    groups diverge |    el+agg    |     ga
                    //
                    //  * Finally, when broadcast is required in non-scalar we switch to group_aware

                    broadcast_uniform_lists(&mut acs);

                    // Collect statistics on input aggstates
                    let mut has_agg_list = false;
                    let mut has_agg_scalar = false;
                    let mut has_not_agg = false;
                    let mut has_not_agg_with_overlapping_groups = false;
                    let mut not_agg_groups_may_diverge = false;
                    let mut has_non_unit_literal = false;
                    let mut has_large_groups = false;
                    let mut has_objects = false;

                    let mut previous: Option<&AggregationContext<'_>> = None;
                    for ac in &acs {
                        has_objects |= ac.get_values().dtype().contains_objects();
                        match ac.state {
                            AggState::AggregatedList(_) => {
                                has_agg_list = true;
                                has_large_groups |= ac.has_large_groups();
                            },
                            AggState::AggregatedScalar(_) => has_agg_scalar = true,
                            AggState::NotAggregated(_) => {
                                has_not_agg = true;
                                has_large_groups |= ac.has_large_groups();
                                if let Some(p) = previous {
                                    not_agg_groups_may_diverge |=
                                        !std::ptr::eq(p.groups.as_ref(), ac.groups.as_ref());
                                }
                                previous = Some(ac);
                                if ac.groups.is_overlapping() {
                                    has_not_agg_with_overlapping_groups = true;
                                }
                            },
                            AggState::LiteralScalar(_) => {
                                has_non_unit_literal |= ac.get_values().len() != 1;
                            },
                        }
                    }

                    let all_literal = !(has_agg_list || has_agg_scalar || has_not_agg);
                    let elementwise_must_aggregate =
                        has_not_agg && (has_agg_list || not_agg_groups_may_diverge);
                    let mixes_scalars_and_values = has_agg_scalar && (has_agg_list || has_not_agg);
                    // The per-group loop matches a non-unit literal to each group's values. Object
                    // values keep it as well: repeating the scalars over them would rechunk them or
                    // rebuild lists from their inner values, which Object does not support.
                    let may_broadcast_scalars = mixes_scalars_and_values
                        && self.row_wise_inputs
                        && !self.is_scalar()
                        && !has_non_unit_literal
                        && !has_objects
                        && !has_large_groups
                        && !has_not_agg_with_overlapping_groups
                        && !groups.is_empty();

                    if all_literal {
                        // Fast path
                        self.apply_all_literal_elementwise(acs, state)
                    } else if may_broadcast_scalars
                        && (!self.is_fallible
                            || acs.iter_mut().all(|ac| ac.groups_cover_all_values()))
                    {
                        // A fallible function must not see values outside the groups.
                        self.apply_multiple_scalar_broadcast(acs, df, state)
                    } else if mixes_scalars_and_values {
                        // Not compatible
                        self.apply_multiple_group_aware(acs, df, state)
                    } else if elementwise_must_aggregate && has_not_agg_with_overlapping_groups {
                        // Compatible but calling aggregated() is too expensive
                        self.apply_multiple_group_aware(acs, df, state)
                    } else if self.is_fallible
                        && acs.iter_mut().any(|ac| !ac.groups_cover_all_values())
                    {
                        // Fallible expression and there are elements that are masked out.
                        self.apply_multiple_group_aware(acs, df, state)
                    } else {
                        // Broadcast in NotAgg or AggList requires group_aware
                        acs.iter_mut().filter(|ac| !ac.is_literal()).for_each(|ac| {
                            ac.groups();
                        });
                        let has_broadcast =
                            if let Some(base_ac_idx) = acs.iter().position(|ac| !ac.is_literal()) {
                                acs.iter()
                                    .enumerate()
                                    .filter(|(i, ac)| *i != base_ac_idx && !ac.is_literal())
                                    .any(|(_, ac)| {
                                        acs[base_ac_idx].groups.iter().zip(ac.groups.iter()).any(
                                            |(l, r)| {
                                                l.len() != r.len() && (l.len() == 1 || r.len() == 1)
                                            },
                                        )
                                    })
                            } else {
                                false
                            };
                        if has_broadcast {
                            //  Broadcast fall-back.
                            self.apply_multiple_group_aware(acs, df, state)
                        } else {
                            self.apply_multiple_elementwise(acs, elementwise_must_aggregate, state)
                        }
                    }
                },
            }
        }
    }

    fn to_field(&self, _input_schema: &Schema) -> PolarsResult<Field> {
        Ok(self.output_field.clone())
    }
    fn is_scalar(&self) -> bool {
        self.flags.returns_scalar()
            || (self.function_operates_on_scalar && self.flags.is_length_preserving())
    }
}

fn constant_broadcast_len(inputs: &[Column]) -> Option<usize> {
    let len = inputs.iter().map(|c| c.len()).max()?;
    if len <= 1 {
        return None;
    }
    // Only a single row, or a scalar already at the full length, can be repeated.
    inputs
        .iter()
        .all(|c| c.len() == 1 || (c.len() == len && matches!(c, Column::Scalar(_))))
        .then_some(len)
}

#[cfg(test)]
mod tests {
    use polars_arrow::array::Utf8ViewArray;
    use polars_core::frame::column::{DictionaryColumn, SharedDictionary};

    use super::*;

    #[test]
    fn dictionary_apply_accepts_only_broadcastable_scalar_lengths() {
        let dict = SharedDictionary::new(Utf8ViewArray::from_slice_values(["a", "b"]));
        let codes = UInt32Chunked::from_vec(PlSmallStr::EMPTY, [0, 1].repeat(128));
        let coded: Column = DictionaryColumn::try_new("s".into(), dict, codes)
            .unwrap()
            .into();
        for len in [0, 1, 2, 256, 257] {
            let scalar = Column::new_scalar(
                "constant".into(),
                Scalar::new(DataType::String, AnyValue::StringOwned("x".into())),
                len,
            );
            assert!(scalar.as_scalar_column().is_some());
            for dict_idx in [0, 1] {
                let mut inputs = [coded.clone(), scalar.clone()];
                inputs.swap(0, dict_idx);
                assert!(inputs[dict_idx].as_dictionary_column().is_some());
                assert_eq!(
                    first_input_is_dictionary(&inputs),
                    dict_idx == 0 && matches!(len, 1 | 256)
                );
            }
        }
    }

    #[cfg(feature = "ffi_plugin")]
    #[test]
    fn dictionary_apply_excludes_all_ffi_plugins() {
        for is_deterministic in [false, true] {
            let expr = Expr::Function {
                input: vec![Expr::Column("s".into())],
                function: FunctionExpr::FfiPlugin {
                    flags: FunctionOptions::elementwise(),
                    is_deterministic,
                    lib: polars_plan::plans::plugin::PluginLib::Path("test-plugin".into()),
                    symbol: "test-function".into(),
                    kwargs: Arc::default(),
                },
            };
            assert!(!can_evaluate_on_dictionary(&expr));
        }
    }
}
