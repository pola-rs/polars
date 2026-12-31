use polars_core::prelude::*;
use polars_core::runtime::RAYON;
use polars_expr::state::ExecutionState;
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::prelude::sink::CallbackSinkType;
use polars_utils::unique_id::UniqueId;
use rayon::iter::{IndexedParallelIterator as _, IntoParallelIterator as _, ParallelIterator as _};
use recursive::recursive;

#[cfg(feature = "python")]
use self::python_dsl::PythonScanSource;
use super::*;
use crate::executors::{self, CachePrefiller, Executor, GroupByStreamingExec, SinkExecutor};
use crate::scan_predicate::functions::create_scan_predicate;

pub type StreamingExecutorBuilder =
    fn(Node, &mut Arena<IR>, &mut Arena<AExpr>) -> PolarsResult<Box<dyn Executor>>;

fn partitionable_gb(
    keys: &[ExprIR],
    aggs: &[ExprIR],
    input_schema: &Schema,
    expr_arena: &Arena<AExpr>,
    apply: &Option<PlanCallback<DataFrame, DataFrame>>,
) -> bool {
    // checks:
    //      1. complex expressions in the group_by itself are also not partitionable
    //          in this case anything more than col("foo")
    //      2. a custom function cannot be partitioned
    //      3. we don't bother with more than 2 keys, as the cardinality likely explodes
    //         by the combinations
    if !keys.is_empty() && keys.len() < 3 && apply.is_none() {
        // complex expressions in the group_by itself are also not partitionable
        // in this case anything more than col("foo")
        for key in keys {
            if (expr_arena).iter(key.node()).count() > 1
                || has_aexpr(key.node(), expr_arena, |ae| match ae {
                    AExpr::Literal(lv) => !lv.is_scalar(),
                    _ => false,
                })
            {
                return false;
            }
        }

        can_pre_agg_exprs(aggs, expr_arena, input_schema)
    } else {
        false
    }
}

#[derive(Clone)]
struct ConversionState {
    has_cache_child: bool,
    has_cache_parent: bool,
}

impl ConversionState {
    fn new() -> PolarsResult<Self> {
        Ok(ConversionState {
            has_cache_child: false,
            has_cache_parent: false,
        })
    }

    fn with_new_branch<K, F: FnOnce(&mut Self) -> K>(&mut self, func: F) -> K {
        let mut new_state = self.clone();
        new_state.has_cache_child = false;
        let out = func(&mut new_state);
        self.has_cache_child = new_state.has_cache_child;
        out
    }
}

pub fn create_physical_plan(
    root: Node,
    lp_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    build_streaming_executor: Option<StreamingExecutorBuilder>,
) -> PolarsResult<Box<dyn Executor>> {
    let mut state = ConversionState::new()?;
    let mut cache_nodes = Default::default();
    let plan = create_physical_plan_impl(
        root,
        lp_arena,
        expr_arena,
        &mut state,
        &mut cache_nodes,
        build_streaming_executor,
    )?;

    if cache_nodes.is_empty() {
        Ok(plan)
    } else {
        Ok(Box::new(CachePrefiller {
            caches: cache_nodes,
            phys_plan: plan,
        }))
    }
}

pub struct MultiplePhysicalPlans {
    pub cache_prefiller: Option<Box<dyn Executor>>,
    pub physical_plans: Vec<Box<dyn Executor>>,
}

impl MultiplePhysicalPlans {
    pub fn execute(mut self) -> PolarsResult<Vec<DataFrame>> {
        let mut state = ExecutionState::new();
        if let Some(mut cache_prefiller) = self.cache_prefiller {
            cache_prefiller.execute(&mut state)?;
        }
        // Chunked iter to avoid rayon stack overflow.
        let out = RAYON.install(|| {
            self.physical_plans
                .chunks_mut(RAYON.current_num_threads() * 3)
                .map(|chunk| {
                    chunk
                        .into_par_iter()
                        .enumerate()
                        .map(|(idx, input)| {
                            let mut input = std::mem::take(input);
                            let mut state = state.split();
                            state.branch_idx += idx;

                            let df = input.execute(&mut state)?;
                            Ok(df)
                        })
                        .collect::<PolarsResult<Vec<_>>>()
                })
                .collect::<PolarsResult<Vec<_>>>()
        });
        Ok(out?.into_iter().flatten().collect())
    }
}

pub fn create_multiple_physical_plans(
    roots: &[Node],
    lp_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    build_streaming_executor: Option<StreamingExecutorBuilder>,
) -> PolarsResult<MultiplePhysicalPlans> {
    let mut state = ConversionState::new()?;
    let mut cache_nodes = Default::default();
    let plans = state.with_new_branch(|new_state| {
        roots
            .iter()
            .map(|&node| {
                create_physical_plan_impl(
                    node,
                    lp_arena,
                    expr_arena,
                    new_state,
                    &mut cache_nodes,
                    build_streaming_executor,
                )
            })
            .collect::<PolarsResult<Vec<_>>>()
    })?;

    let cache_prefiller = (!cache_nodes.is_empty()).then(|| {
        struct Empty;
        impl Executor for Empty {
            fn execute(&mut self, _cache: &mut ExecutionState) -> PolarsResult<DataFrame> {
                Ok(DataFrame::empty())
            }
        }
        Box::new(CachePrefiller {
            caches: cache_nodes,
            phys_plan: Box::new(Empty),
        }) as _
    });

    Ok(MultiplePhysicalPlans {
        cache_prefiller,
        physical_plans: plans,
    })
}

#[cfg(feature = "python")]
#[allow(clippy::type_complexity)]
pub fn python_scan_predicate(
    options: &mut PythonOptions,
    expr_arena: &mut Arena<AExpr>,
    state: &mut ExpressionConversionState,
) -> PolarsResult<(
    Option<Arc<dyn polars_expr::prelude::PhysicalExpr>>,
    Option<Vec<u8>>,
)> {
    let mut predicate_serialized = None;
    let predicate = if let PythonPredicate::Polars(e) = &options.predicate {
        // Clone the expression so we can release the borrow on `options`
        // before mutating `options.predicate` below.
        let e = e.clone();

        //  Convert to pyarrow expression if possible
        if matches!(options.python_source, PythonScanSource::Pyarrow) {
            use polars_core::config::verbose_print_sensitive;
            use polars_plan::plans::MintermIter;
            use polars_plan::plans::python::ArrowPredicate;
            use polars_plan::plans::python::pyarrow::aexpr_to_pyarrow;
            use polars_utils::python_function::PythonObject;
            use pyo3::prelude::*;

            // If there is a `head`, that comes before the filter and we post-apply
            // the predicate in the engine.
            let residual_predicate_expr_ir = if options.n_rows.is_none() {
                let mut residual_predicate_nodes: Vec<Node> = vec![];
                let mut convertible_nodes: Vec<Node> = vec![];

                // Try converting all the nodes arena style
                let pyarrow_predicate: Option<PythonObject> = polars_utils::python_stack::attach(
                    |py| -> PolarsResult<Option<PythonObject>> {
                        let pc = py.import("pyarrow.compute").map_err(
                            |e| polars_err!(ComputeError: "could not import pyarrow.compute: {}", e),
                        )?;
                        let mut combined: Option<Bound<'_, PyAny>> = None;
                        for node in MintermIter::new(e.node(), expr_arena) {
                            if let Some(pa) =
                                aexpr_to_pyarrow(py, &pc, node, expr_arena, &options.schema)
                            {
                                convertible_nodes.push(node);
                                // Combine with and operator:
                                // Need to catch error to satisfy rust, but I'm not sure how this would fail without
                                // patching the and overload.
                                combined = Some(match combined {
                                    None => pa,
                                    Some(prev) => prev.call_method1("__and__", (pa,)).map_err(
                                        |e| polars_err!(ComputeError: "pyarrow __and__ failed: {}", e),
                                    )?,
                                });
                            } else {
                                residual_predicate_nodes.push(node);
                            }
                        }
                        Ok(combined.map(|b| PythonObject(b.unbind())))
                    },
                )?;

                if let Some(pyarrow_predicate) = pyarrow_predicate {
                    let combined_node = convertible_nodes
                        .into_iter()
                        .reduce(|acc, node| {
                            expr_arena.add(AExpr::BinaryExpr {
                                left: acc,
                                op: Operator::And,
                                right: node,
                            })
                        })
                        .unwrap();
                    let predicate_expr_ir = ExprIR::from_node(combined_node, expr_arena);

                    let has_residual = !residual_predicate_nodes.is_empty();
                    options.predicate = PythonPredicate::PyArrow(ArrowPredicate {
                        predicate: predicate_expr_ir,
                        pyarrow_predicate,
                        has_residual,
                    });

                    residual_predicate_nodes
                        .into_iter()
                        .fold(None, |acc, node| {
                            Some(acc.map_or(node, |acc_node| {
                                expr_arena.add(AExpr::BinaryExpr {
                                    left: acc_node,
                                    op: Operator::And,
                                    right: node,
                                })
                            }))
                        })
                        .map(|node| ExprIR::from_node(node, expr_arena))
                } else {
                    Some(e.clone())
                }
            } else {
                Some(e.clone())
            };

            verbose_print_sensitive(|| {
                let predicate_pa_verbose_msg = match &options.predicate {
                    PythonPredicate::PyArrow(p) => polars_utils::python_stack::attach(|py| {
                        p.pyarrow_predicate
                            .bind(py)
                            .repr()
                            .ok()
                            .and_then(|s| s.extract::<String>().ok())
                            .unwrap_or_else(|| "<repr failed>".to_string())
                    }),
                    _ => "<conversion failed>".to_string(),
                };

                format!(
                    "python_scan_predicate: \
                    predicate node: {}, \
                    converted pyarrow predicate: {}, \
                    residual predicate: {:?}",
                    ExprIRDisplay::display_node(e.node(), expr_arena),
                    predicate_pa_verbose_msg,
                    residual_predicate_expr_ir
                        .as_ref()
                        .map(|e| ExprIRDisplay::display_node(e.node(), expr_arena)),
                )
            });

            residual_predicate_expr_ir
                .map(|expr_ir| create_physical_expr(&expr_ir, expr_arena, &options.schema, state))
                .transpose()?
        }
        // Convert to physical expression for the case the reader cannot consume the predicate.
        else {
            let dsl_expr = e.to_expr(expr_arena);
            predicate_serialized = polars_plan::plans::python::predicate::serialize(&dsl_expr)?;

            Some(create_physical_expr(
                &e,
                expr_arena,
                &options.schema,
                state,
            )?)
        }
    } else {
        None
    };

    Ok((predicate, predicate_serialized))
}

/// CSE adds its columns with a non-broadcasting `HStack`. If these columns can be
/// shorter than the DataFrame, the DataFrame cannot be split by chunks.
fn has_short_cse_input(input: Node, lp_arena: &Arena<IR>, expr_arena: &Arena<AExpr>) -> bool {
    match lp_arena.get(input) {
        IR::HStack { exprs, options, .. } if !options.should_broadcast => {
            !exprs.iter().all(|e| e.is_length_preserving(expr_arena))
        },
        _ => false,
    }
}

/// If `node` only drops columns of the join it reads, returns the join and the columns it keeps.
///
/// Drops of a join shared by multiple consumers are not fused, as these read an `IR::Cache`.
fn drop_on_join(node: Node, lp_arena: &Arena<IR>) -> Option<(Node, Arc<Schema>)> {
    let IR::SimpleProjection { input, columns } = lp_arena.get(node) else {
        return None;
    };
    let IR::Join { schema, .. } = lp_arena.get(*input) else {
        return None;
    };
    // Leave empty projections on their existing execution path.
    if columns.is_empty() || columns.len() >= schema.len() {
        return None;
    }
    // The join outputs its columns in a fixed order.
    let in_order = schema
        .iter_names()
        .filter(|name| columns.contains(name))
        .eq(columns.iter_names());
    in_order.then(|| (*input, columns.clone()))
}

#[recursive]
fn create_physical_plan_impl(
    mut root: Node,
    lp_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    state: &mut ConversionState,
    // Cache nodes in order of discovery
    cache_nodes: &mut PlIndexMap<UniqueId, executors::CachePrefill>,
    build_streaming_executor: Option<StreamingExecutorBuilder>,
) -> PolarsResult<Box<dyn Executor>> {
    use IR::*;

    let get_streaming_executor_builder = || {
        build_streaming_executor.expect(
            "get_streaming_executor_builder() failed (hint: missing feature new-streaming?)",
        )
    };

    macro_rules! recurse {
        ($node:expr, $state: expr) => {
            create_physical_plan_impl(
                $node,
                lp_arena,
                expr_arena,
                $state,
                cache_nodes,
                build_streaming_executor,
            )
        };
    }

    // Fuse a drop of columns into the join it reads, so the join does not gather those columns.
    let mut join_projection = None;
    if let Some((join, columns)) = drop_on_join(root, lp_arena) {
        root = join;
        join_projection = Some(columns);
    }

    // A slice that wasn't pushed into a scan runs on the streaming engine with it, so that
    // only the sliced rows are collected.
    let slice_of_streaming_scan = matches!(
        lp_arena.get(root),
        IR::Slice { input, .. } if matches!(
            lp_arena.get(*input),
            IR::Scan { scan_type, .. } if matches!(
                scan_type.as_ref(),
                FileScanIR::ExternalReaderBuilder { .. }
            )
        )
    );

    let logical_plan = if state.has_cache_parent
        || slice_of_streaming_scan
        || matches!(
            lp_arena.get(root),
            IR::Scan { .. } // Needed for the streaming impl
                | IR::Cache { .. } // Needed for plans branching from the same cache node
                | IR::GroupBy { .. } // Needed for the streaming impl
                | IR::Recursive { .. } // Needed for the streaming impl
                | IR::Sink { // Needed for the streaming impl
                    payload:
                        SinkTypeIR::File(_) | SinkTypeIR::Partitioned { .. },
                    ..
                }
        ) {
        lp_arena.get(root).clone()
    } else {
        lp_arena.take(root)
    };

    match logical_plan {
        #[cfg(feature = "python")]
        PythonScan { mut options } => {
            let mut expr_conv_state = ExpressionConversionState::new(true);
            let (predicate, predicate_serialized) =
                python_scan_predicate(&mut options, expr_arena, &mut expr_conv_state)?;
            Ok(Box::new(executors::PythonScanExec {
                options,
                predicate,
                predicate_serialized,
            }))
        },
        Sink { input, payload } => match payload {
            SinkTypeIR::Memory { .. } => Ok(Box::new(SinkExecutor {
                input: recurse!(input, state)?,
                name: PlSmallStr::from_static("mem"),
                f: Box::new(move |df, _state| Ok(Some(df))),
            })),
            SinkTypeIR::Callback(CallbackSinkType {
                function,
                maintain_order: _,
                chunk_size,
            }) => {
                let chunk_size = chunk_size.map_or(usize::MAX, Into::into);

                Ok(Box::new(SinkExecutor {
                    input: recurse!(input, state)?,
                    name: PlSmallStr::from_static("batches"),
                    f: Box::new(move |mut buffer, _state| {
                        while buffer.height() > 0 {
                            let df;
                            (df, buffer) = buffer.split_at(buffer.height().min(chunk_size) as i64);
                            let should_stop = function.call(df)?;
                            if should_stop {
                                break;
                            }
                        }
                        Ok(Some(DataFrame::empty()))
                    }),
                }))
            },
            SinkTypeIR::File(_) | SinkTypeIR::Partitioned { .. } => {
                get_streaming_executor_builder()(root, lp_arena, expr_arena)
            },
        },
        SinkMultiple { .. } => {
            polars_bail!(InvalidOperation: "lazy multisinks only supported on streaming engine")
        },
        Union { inputs, options } => {
            let inputs = state.with_new_branch(|new_state| {
                inputs
                    .into_iter()
                    .map(|node| recurse!(node, new_state))
                    .collect::<PolarsResult<Vec<_>>>()
            });
            let inputs = inputs?;
            Ok(Box::new(executors::UnionExec { inputs, options }))
        },
        HConcat {
            inputs, options, ..
        } => {
            let inputs = state.with_new_branch(|new_state| {
                inputs
                    .into_iter()
                    .map(|node| recurse!(node, new_state))
                    .collect::<PolarsResult<Vec<_>>>()
            });

            let inputs = inputs?;

            Ok(Box::new(executors::HConcatExec { inputs, options }))
        },
        Slice { .. } if slice_of_streaming_scan => {
            get_streaming_executor_builder()(root, lp_arena, expr_arena)
        },
        Slice { input, slice } => {
            let input = recurse!(input, state)?;
            Ok(Box::new(executors::SliceExec { input, slice }))
        },
        Filter { input, predicate } => {
            // Only a predicate with the frame height can be evaluated per chunk.
            let streamable = is_elementwise_rec(predicate.node(), expr_arena)
                && predicate.is_length_preserving(expr_arena);
            let input_schema = lp_arena.get(input).schema(lp_arena).into_owned();
            let input = recurse!(input, state)?;
            let mut state = ExpressionConversionState::new(true);
            let predicate =
                create_physical_expr(&predicate, expr_arena, &input_schema, &mut state)?;
            Ok(Box::new(executors::FilterExec::new(
                predicate,
                input,
                state.has_windows,
                streamable,
            )))
        },
        #[allow(unused_variables)]
        Scan {
            sources,
            file_info,
            hive_parts,
            output_schema,
            scan_type,
            predicate,
            predicate_file_skip_applied,
            unified_scan_args,
            maintain_order: _,
        } => {
            let mut expr_conversion_state = ExpressionConversionState::new(true);

            let mut create_skip_batch_predicate = unified_scan_args.table_statistics.is_some();
            #[cfg(feature = "parquet")]
            {
                if let FileScanIR::Parquet { options, .. } = scan_type.as_ref() {
                    create_skip_batch_predicate |= options.use_statistics;
                }
            }

            let predicate = predicate
                .map(|predicate| {
                    create_scan_predicate(
                        &predicate,
                        expr_arena,
                        output_schema.as_ref().unwrap_or(&file_info.schema),
                        None, // hive_schema
                        None, // file_path_col
                        &mut expr_conversion_state,
                        create_skip_batch_predicate,
                        false,
                        false,
                    )
                })
                .transpose()?;

            match *scan_type {
                FileScanIR::Anonymous { function, .. } => {
                    Ok(Box::new(executors::AnonymousScanExec {
                        function,
                        predicate,
                        unified_scan_args,
                        file_info,
                        output_schema,
                        predicate_has_windows: expr_conversion_state.has_windows,
                    }))
                },
                #[cfg_attr(
                    not(any(
                        feature = "parquet",
                        feature = "ipc",
                        feature = "csv",
                        feature = "json",
                        feature = "scan_lines"
                    )),
                    expect(unreachable_patterns)
                )]
                _ => get_streaming_executor_builder()(root, lp_arena, expr_arena),
            }
        },

        Select {
            expr,
            input,
            schema: _schema,
            options,
            ..
        } => {
            let input_schema = lp_arena.get(input).schema(lp_arena).into_owned();
            let short_cse_input = has_short_cse_input(input, lp_arena, expr_arena);
            let input = recurse!(input, state)?;
            let mut state =
                ExpressionConversionState::new(RAYON.current_num_threads() > expr.len());
            let phys_expr =
                create_physical_expressions_from_irs(&expr, expr_arena, &input_schema, &mut state)?;

            let allow_vertical_parallelism = options.should_broadcast
                && !short_cse_input
                && expr.iter().all(|e| is_elementwise_rec(e.node(), expr_arena))
                // Splitting by chunks keeps the height only if some column has the frame height.
                && expr.iter().any(|e| e.is_length_preserving(expr_arena));

            Ok(Box::new(executors::ProjectionExec {
                input,
                expr: phys_expr,
                has_windows: state.has_windows,
                #[cfg(test)]
                schema: _schema,
                options,
                allow_vertical_parallelism,
            }))
        },
        DataFrameScan {
            df, output_schema, ..
        } => Ok(Box::new(executors::DataFrameExec {
            df,
            projection: output_schema.map(|s| s.iter_names_cloned().collect()),
        })),
        Sort {
            input,
            by_column,
            slice,
            sort_options,
        } => {
            debug_assert!(!by_column.is_empty());
            let input_schema = lp_arena.get(input).schema(lp_arena);
            let by_column = create_physical_expressions_from_irs(
                &by_column,
                expr_arena,
                input_schema.as_ref(),
                &mut ExpressionConversionState::new(true),
            )?;
            let input = recurse!(input, state)?;
            Ok(Box::new(executors::SortExec {
                input,
                by_column,
                slice: slice.map(|(slice, _dp)| slice),
                sort_options,
            }))
        },
        Cache { input, id } => {
            state.has_cache_parent = true;
            state.has_cache_child = true;

            if let Some(cache) = cache_nodes.get_mut(&id) {
                Ok(Box::new(cache.make_exec()))
            } else {
                let input = recurse!(input, state)?;

                let mut prefill = executors::CachePrefill::new_cache(input, id);
                let exec = prefill.make_exec();

                cache_nodes.insert(id, prefill);

                Ok(Box::new(exec))
            }
        },
        Distinct { input, options } => {
            let input = recurse!(input, state)?;
            Ok(Box::new(executors::UniqueExec { input, options }))
        },
        GroupBy {
            input,
            keys,
            aggs,
            apply,
            schema: output_schema,
            maintain_order,
            options,
        } => {
            let input_schema = lp_arena.get(input).schema(lp_arena).into_owned();
            let options = Arc::try_unwrap(options).unwrap_or_else(|options| (*options).clone());
            let phys_keys = create_physical_expressions_from_irs(
                &keys,
                expr_arena,
                &input_schema,
                &mut ExpressionConversionState::new(true),
            )?;
            let phys_aggs = create_physical_expressions_from_irs(
                &aggs,
                expr_arena,
                &input_schema,
                &mut ExpressionConversionState::new(true),
            )?;

            let _slice = options.slice;
            #[cfg(feature = "dynamic_group_by")]
            if let Some(options) = options.dynamic {
                let input = recurse!(input, state)?;
                return Ok(Box::new(executors::GroupByDynamicExec {
                    input,
                    keys: phys_keys,
                    aggs: phys_aggs,
                    options,
                    output_schema,
                    slice: _slice,
                    apply,
                }));
            }

            #[cfg(feature = "dynamic_group_by")]
            if let Some(options) = options.rolling {
                let input = recurse!(input, state)?;
                return Ok(Box::new(executors::GroupByRollingExec {
                    input,
                    keys: phys_keys,
                    aggs: phys_aggs,
                    options,
                    output_schema,
                    slice: _slice,
                    apply,
                }));
            }

            // We first check if we can partition the group_by on the latest moment.
            let partitionable = partitionable_gb(&keys, &aggs, &input_schema, expr_arena, &apply);
            if partitionable && build_streaming_executor.is_some() {
                let from_partitioned_ds = lp_arena.iter(input).any(|(_, lp)| {
                    if let Union { options, .. } = lp {
                        options.from_partitioned_ds
                    } else {
                        false
                    }
                });
                let builder = get_streaming_executor_builder();

                let input = recurse!(input, state)?;

                let gb_root = if state.has_cache_parent {
                    lp_arena.add(lp_arena.get(root).clone())
                } else {
                    root
                };

                let executor = Box::new(GroupByStreamingExec::new(
                    input,
                    builder,
                    gb_root,
                    lp_arena,
                    expr_arena,
                    phys_keys,
                    phys_aggs,
                    maintain_order,
                    output_schema,
                    _slice,
                    from_partitioned_ds,
                ));

                Ok(executor)
            } else {
                let input = recurse!(input, state)?;
                Ok(Box::new(executors::GroupByExec::new(
                    input,
                    phys_keys,
                    phys_aggs,
                    apply,
                    maintain_order,
                    output_schema,
                    options.slice,
                )))
            }
        },
        Join {
            input_left,
            input_right,
            options,
            schema,
            ..
        } => {
            options.ensure_executable()?;

            let schema_left = lp_arena.get(input_left).schema(lp_arena).into_owned();
            let schema_right = lp_arena.get(input_right).schema(lp_arena).into_owned();

            let (input_left, input_right) = state.with_new_branch(|new_state| {
                (
                    recurse!(input_left, new_state),
                    recurse!(input_right, new_state),
                )
            });
            let input_left = input_left?;
            let input_right = input_right?;

            // Todo! remove the force option. It can deadlock.
            let parallel = if options.force_parallel {
                true
            } else {
                options.allow_parallel
            };

            let (key_left, key_right) = options.options.key_vecs();
            let left_on = create_physical_expressions_from_irs(
                &key_left,
                expr_arena,
                &schema_left,
                &mut ExpressionConversionState::new(true),
            )?;
            let right_on = create_physical_expressions_from_irs(
                &key_right,
                expr_arena,
                &schema_right,
                &mut ExpressionConversionState::new(true),
            )?;
            let options = Arc::try_unwrap(options).unwrap_or_else(|options| (*options).clone());

            // Convert the join options, to the physical join options. This requires the physical
            // planner, so we do this last minute.
            let join_type_options = options.options.compile(|e| {
                let phys_expr = create_physical_expr(
                    e,
                    expr_arena,
                    &schema,
                    &mut ExpressionConversionState::new(false),
                )?;

                let execution_state = ExecutionState::default();

                Ok(Arc::new(move |df: &DataFrame| {
                    let mask = phys_expr.evaluate(df, &execution_state)?;
                    let mask = mask.as_materialized_series();
                    PolarsResult::Ok(mask.bool()?.clone())
                }))
            })?;

            Ok(Box::new(executors::JoinExec::new(
                input_left,
                input_right,
                left_on,
                right_on,
                parallel,
                options.args,
                join_type_options,
                join_projection
                    .map(|columns| (columns.iter_names_cloned().collect(), schema.len())),
            )))
        },
        Gather {
            input,
            idxs,
            null_on_oob,
        } => {
            let input = recurse!(input, state)?;
            let idxs = recurse!(idxs, state)?;
            Ok(Box::new(executors::GatherExec::new(
                input,
                idxs,
                null_on_oob,
            )))
        },
        HStack {
            input,
            exprs,
            schema: output_schema,
            options,
        } => {
            let input_schema = lp_arena.get(input).schema(lp_arena).into_owned();
            let short_cse_input = has_short_cse_input(input, lp_arena, expr_arena);
            let input = recurse!(input, state)?;

            let allow_vertical_parallelism = options.should_broadcast
                && !short_cse_input
                && exprs
                    .iter()
                    .all(|e| is_elementwise_rec(e.node(), expr_arena));

            let mut state =
                ExpressionConversionState::new(RAYON.current_num_threads() > exprs.len());

            let phys_exprs = create_physical_expressions_from_irs(
                &exprs,
                expr_arena,
                &input_schema,
                &mut state,
            )?;
            Ok(Box::new(executors::StackExec {
                input,
                has_windows: state.has_windows,
                exprs: phys_exprs,
                output_schema,
                options,
                allow_vertical_parallelism,
            }))
        },
        Window {
            input,
            exprs,
            schema: output_schema,
            ..
        } => {
            let input_schema = lp_arena.get(input).schema(lp_arena).into_owned();
            let input = recurse!(input, state)?;

            let mut state =
                ExpressionConversionState::new(RAYON.current_num_threads() > exprs.len());

            let phys_exprs = create_physical_expressions_from_irs(
                &exprs,
                expr_arena,
                &input_schema,
                &mut state,
            )?;
            Ok(Box::new(executors::StackExec {
                input,
                has_windows: state.has_windows,
                exprs: phys_exprs,
                output_schema,
                options: ProjectionOptions::default(),
                allow_vertical_parallelism: false,
            }))
        },
        MapFunction {
            input, function, ..
        } => {
            let input = recurse!(input, state)?;
            Ok(Box::new(executors::UdfExec { input, function }))
        },
        SimpleProjection { input, columns } => {
            let input = recurse!(input, state)?;
            let exec = executors::ProjectionSimple { input, columns };
            Ok(Box::new(exec))
        },
        #[cfg(feature = "merge_sorted")]
        MergeSorted {
            input_left,
            input_right,
            key,
            // In the in-memory engine, merge_sorted is always order-maintaining.
            maintain_order: _,
        } => {
            let (input_left, input_right) = state.with_new_branch(|new_state| {
                (
                    recurse!(input_left, new_state),
                    recurse!(input_right, new_state),
                )
            });
            let input_left = input_left?;
            let input_right = input_right?;

            let exec = executors::MergeSorted {
                input_left,
                input_right,
                key,
            };
            Ok(Box::new(exec))
        },
        UnoptimizedDispatch { .. } => get_streaming_executor_builder()(root, lp_arena, expr_arena),
        Recursive { .. } => get_streaming_executor_builder()(root, lp_arena, expr_arena),
        // Only in the step of a `Recursive`, which runs on the streaming engine.
        WorkingTableScan { .. } => unreachable!(),
        Resolver { resolved_ir, .. } => {
            let node = resolved_ir.expect("IR::Resolver not resolved at create_physical_plan_impl");
            recurse!(node, state)
        },
        Invalid => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use polars_core::df;
    use polars_defs::join::{JoinArgs, JoinType, MaintainOrderJoin};
    use polars_utils::slice_enum::Slice;

    use super::*;

    #[test]
    fn test_create_multiple_physical_plans_reused_cache() {
        // Check that reusing the same cache node doesn't panic.
        // CSE creates duplicate cache nodes with the same ID, but cloud reuses them.

        let mut ir = Arena::new();

        let schema = Schema::from_iter([(PlSmallStr::from_static("x"), DataType::Float32)]);
        let scan = ir.add(IR::DataFrameScan {
            df: Arc::new(DataFrame::empty_with_schema(&schema)),
            schema: Arc::new(schema),
            output_schema: None,
        });

        let cache = ir.add(IR::Cache {
            input: scan,
            id: UniqueId::new(),
        });

        let left_sink = ir.add(IR::Sink {
            input: cache,
            payload: SinkTypeIR::Memory {
                maintain_order: true,
            },
        });
        let right_sink = ir.add(IR::Sink {
            input: cache,
            payload: SinkTypeIR::Memory {
                maintain_order: true,
            },
        });

        let _multiplan = create_multiple_physical_plans(
            &[left_sink, right_sink],
            &mut ir,
            &mut Arena::new(),
            None,
        )
        .unwrap();
    }

    fn scan(df: DataFrame, ir: &mut Arena<IR>) -> Node {
        ir.add(IR::DataFrameScan {
            schema: df.schema().clone(),
            df: Arc::new(df),
            output_schema: None,
        })
    }

    /// An inner join on `k` with output `[k, x, y]`.
    fn join(ir: &mut Arena<IR>, exprs: &mut Arena<AExpr>) -> Node {
        let left = df!("k" => [1, 2, 3], "x" => ["a", "b", "c"]).unwrap();
        let right = df!("k" => [2, 3, 4], "y" => [5, 6, 7]).unwrap();
        let schema = Schema::from_iter([
            ("k".into(), DataType::Int32),
            ("x".into(), DataType::String),
            ("y".into(), DataType::Int32),
        ]);
        let on = ExprIR::from_column_name("k".into(), exprs);
        let input_left = scan(left, ir);
        let input_right = scan(right, ir);
        ir.add(IR::Join {
            input_left,
            input_right,
            schema: Arc::new(schema),
            options: Arc::new(JoinOptionsIR {
                allow_parallel: true,
                force_parallel: false,
                args: JoinArgs::new(JoinType::Inner).with_maintain_order(MaintainOrderJoin::Left),
                options: JoinTypeOptionsIR::Equi {
                    on: vec![(on.clone(), on)],
                    fused_predicate: None,
                },
                runtime_filters: Vec::new(),
                estimated_rows: None,
            }),
        })
    }

    fn project(input: Node, names: &[&str], ir: &mut Arena<IR>) -> Node {
        let schema = ir.get(input).schema(ir).into_owned();
        let columns = names
            .iter()
            .map(|name| {
                let dtype = schema.get(name).cloned().unwrap_or(DataType::Null);
                (PlSmallStr::from_str(name), dtype)
            })
            .collect::<Schema>();
        ir.add(IR::SimpleProjection {
            input,
            columns: Arc::new(columns),
        })
    }

    fn plan(root: Node, ir: &mut Arena<IR>, exprs: &mut Arena<AExpr>) -> Box<dyn Executor> {
        create_physical_plan(root, ir, exprs, None).unwrap()
    }

    /// The size identifies the concrete executor behind the trait object.
    fn is_join(executor: &dyn Executor) -> bool {
        assert_ne!(
            size_of::<executors::JoinExec>(),
            size_of::<executors::ProjectionSimple>()
        );
        size_of_val(executor) == size_of::<executors::JoinExec>()
    }

    #[test]
    fn test_fuse_drop_into_join() {
        let expected = df!("k" => [2, 3], "x" => ["b", "c"], "y" => [5, 6]).unwrap();

        for (names, fused) in [
            (vec!["x", "y"], true),
            (vec!["k", "y"], true),
            (vec!["k", "x"], true),
            (vec!["y"], true),
            // Nothing is dropped.
            (vec!["k", "x", "y"], false),
            // Reordered.
            (vec!["y", "x"], false),
            (vec!["y", "k", "x"], false),
        ] {
            let (mut ir, mut exprs) = (Arena::new(), Arena::new());
            let join = join(&mut ir, &mut exprs);
            let root = project(join, &names, &mut ir);
            assert_eq!(drop_on_join(root, &ir).is_some(), fused, "{names:?}");

            let mut executor = plan(root, &mut ir, &mut exprs);
            assert_eq!(is_join(&*executor), fused, "{names:?}");
            let out = executor.execute(&mut ExecutionState::new()).unwrap();
            assert_eq!(out, expected.select(names).unwrap());
        }

        let (mut ir, mut exprs) = (Arena::new(), Arena::new());
        let join = join(&mut ir, &mut exprs);
        // No columns, and a name that is not an output of the join.
        for names in [vec![], vec!["renamed"], vec!["x", "renamed"]] {
            let root = project(join, &names, &mut ir);
            assert!(drop_on_join(root, &ir).is_none(), "{names:?}");
        }
        // Not directly on the join.
        let slice = ir.add(IR::Slice {
            input: join,
            slice: Slice::Positive { offset: 0, len: 1 },
        });
        let root = project(slice, &["x"], &mut ir);
        assert!(drop_on_join(root, &ir).is_none());
    }

    #[test]
    fn test_no_fuse_drop_into_shared_join() {
        let expected = df!("k" => [2, 3], "x" => ["b", "c"], "y" => [5, 6]).unwrap();

        // A join read through a cache keeps all of its columns.
        let (mut ir, mut exprs) = (Arena::new(), Arena::new());
        let input = join(&mut ir, &mut exprs);
        let id = UniqueId::new();
        let roots = [vec!["x"], vec!["k", "y"], vec!["k", "x", "y"]].map(|names| {
            let cache = ir.add(IR::Cache { input, id });
            let root = project(cache, &names, &mut ir);
            assert!(drop_on_join(root, &ir).is_none());
            root
        });
        let out = create_multiple_physical_plans(&roots, &mut ir, &mut exprs, None)
            .unwrap()
            .execute()
            .unwrap();
        assert_eq!(out[0], expected.select(["x"]).unwrap());
        assert_eq!(out[1], expected.select(["k", "y"]).unwrap());
        assert_eq!(out[2], expected);

        // Below a cache nodes can be read more than once, narrowing one use of the join does not
        // affect the others.
        let (mut ir, mut exprs) = (Arena::new(), Arena::new());
        let input = join(&mut ir, &mut exprs);
        let roots = [vec!["x"], vec!["k", "y"]].map(|names| {
            let input = project(input, &names, &mut ir);
            assert!(drop_on_join(input, &ir).is_some());
            let id = UniqueId::new();
            ir.add(IR::Cache { input, id })
        });
        let out = create_multiple_physical_plans(&roots, &mut ir, &mut exprs, None)
            .unwrap()
            .execute()
            .unwrap();
        assert_eq!(out[0], expected.select(["x"]).unwrap());
        assert_eq!(out[1], expected.select(["k", "y"]).unwrap());
    }
}
