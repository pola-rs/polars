use std::sync::Arc;

use num_traits::AsPrimitive;
use parking_lot::Mutex;
use polars_core::config;
use polars_core::prelude::{InitHashMaps, PlHashSet, PlIndexSet, PlRandomState};
use polars_core::schema::Schema;
use polars_error::{PolarsResult, polars_ensure, polars_err};
use polars_expr::hash_keys::KeyEncoder;
use polars_expr::planner::{ExpressionConversionState, create_physical_expr, create_window_expr};
use polars_expr::reduce::into_reduction;
use polars_expr::state::ExecutionState;
use polars_mem_engine::create_physical_plan;
use polars_mem_engine::scan_predicate::create_scan_predicate;
use polars_plan::dsl::{
    FileSinkOptions, PartitionStrategyIR, PartitionedSinkOptionsIR, ScanSources, SourceMetadata,
};
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::plans::options::JoinOptionsIR;
use polars_plan::plans::{AExpr, ArenaExprIter, IR, IRAggExpr};
use polars_plan::prelude::FunctionFlags;
use polars_plan::utils::aexpr_to_leaf_names_iter;
use polars_utils::arena::{Arena, Node};
use polars_utils::format_pl_smallstr;
use polars_utils::itertools::Itertools;
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;
use polars_utils::slice_enum::Slice;
use recursive::recursive;
use slotmap::{DenseSlotMap, SecondaryMap};

use super::scalar_window::scalar_window_params;
use super::{PhysNode, PhysNodeKey, PhysNodeKind};
use crate::execute::StreamingExecutionState;
use crate::expression::StreamExpr;
use crate::graph::{Graph, GraphNodeKey};
use crate::metrics::{GraphMetrics, NodeMetricsRegistry};
use crate::morsel::{MorselSeq, get_ideal_morsel_size};
use crate::nodes;
use crate::nodes::ComputeNode;
use crate::nodes::io_sources::multi_scan;
use crate::nodes::io_sources::multi_scan::config::MultiScanConfig;
use crate::nodes::io_sources::multi_scan::reader_interface::builder::FileReaderBuilder;
use crate::nodes::io_sources::multi_scan::reader_interface::capabilities::ReaderCapabilities;
use crate::nodes::joins::cross_join::{CrossJoinColumn, CrossJoinNode, CrossJoinPredicate};
use crate::nodes::joins::merge_join::MergeJoinNode;
use crate::physical_plan::lower_expr::compute_output_schema;
use crate::physical_plan::lower_group_by::augmented_group_by_input_schema;
use crate::utils::late_materialized_df::LateMaterializedDataFrame;

fn has_potential_recurring_entrance(node: Node, arena: &Arena<AExpr>) -> bool {
    arena.iter(node).any(|(_n, ae)| match ae {
        AExpr::Function { options, .. } | AExpr::AnonymousFunction { options, .. } => {
            options.flags.contains(FunctionFlags::OPTIONAL_RE_ENTRANT)
        },
        _ => false,
    })
}

fn create_stream_expr(
    expr_ir: &ExprIR,
    ctx: &mut GraphConversionContext<'_>,
    schema: &Arc<Schema>,
) -> PolarsResult<StreamExpr> {
    let reentrant = has_potential_recurring_entrance(expr_ir.node(), ctx.expr_arena);
    let phys = create_physical_expr(
        expr_ir,
        ctx.expr_arena,
        schema,
        &mut ctx.expr_conversion_state,
    )?;
    Ok(StreamExpr::new(phys, reentrant))
}

struct GraphConversionContext<'a> {
    phys_sm: &'a DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_arena: &'a mut Arena<AExpr>,
    graph: Graph,
    phys_to_graph: SecondaryMap<PhysNodeKey, GraphNodeKey>,
    expr_conversion_state: ExpressionConversionState,
    num_pipelines: usize,
    metrics: Option<Arc<Mutex<GraphMetrics>>>,
}

impl GraphConversionContext<'_> {
    fn add_node_with_metrics<N: ComputeNode + 'static>(
        &mut self,
        node: impl FnOnce(NodeMetricsRegistry) -> N,
        inputs: impl IntoIterator<Item = (GraphNodeKey, usize)>,
    ) -> GraphNodeKey {
        self.try_add_node_with_metrics(|registry| Ok(node(registry)), inputs)
            .unwrap()
    }

    /// [`Self::add_node_with_metrics`], for a node whose construction can fail.
    fn try_add_node_with_metrics<N: ComputeNode + 'static>(
        &mut self,
        node: impl FnOnce(NodeMetricsRegistry) -> PolarsResult<N>,
        inputs: impl IntoIterator<Item = (GraphNodeKey, usize)>,
    ) -> PolarsResult<GraphNodeKey> {
        self.graph.try_add_node_with_key(
            |graph_key| {
                node({
                    NodeMetricsRegistry {
                        graph_key,
                        graph_metrics: self.metrics.clone(),
                    }
                })
            },
            inputs,
        )
    }
}

pub fn physical_plan_to_graph(
    root: PhysNodeKey,
    phys_sm: &DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_arena: &mut Arena<AExpr>,
    metrics: Option<Arc<Mutex<GraphMetrics>>>,
    num_pipelines: usize,
) -> PolarsResult<(Graph, SecondaryMap<PhysNodeKey, GraphNodeKey>)> {
    let mut ctx = GraphConversionContext {
        phys_sm,
        expr_arena,
        graph: Graph::with_capacity(phys_sm.len()),
        phys_to_graph: SecondaryMap::with_capacity(phys_sm.len()),
        expr_conversion_state: ExpressionConversionState::new(false),
        num_pipelines,
        metrics,
    };

    to_graph_rec(root, &mut ctx)?;

    Ok((ctx.graph, ctx.phys_to_graph))
}

#[recursive]
fn to_graph_rec<'a>(
    phys_node_key: PhysNodeKey,
    ctx: &mut GraphConversionContext<'a>,
) -> PolarsResult<GraphNodeKey> {
    // This will ensure we create a proper acyclic directed graph instead of a tree.
    if let Some(graph_key) = ctx.phys_to_graph.get(phys_node_key) {
        return Ok(*graph_key);
    }

    use PhysNodeKind::*;
    let node = &ctx.phys_sm[phys_node_key];
    let graph_key = match &node.kind {
        InMemorySource {
            df,
            disable_morsel_split,
        } => ctx.graph.add_node(
            if *disable_morsel_split {
                nodes::in_memory_source::InMemorySourceNode::new_no_morsel_split(
                    df.clone(),
                    MorselSeq::default(),
                )
            } else {
                nodes::in_memory_source::InMemorySourceNode::new(df.clone(), MorselSeq::default())
            },
            [],
        ),
        SinkMultiple { sinks } => {
            // @NOTE: This is always the root node and gets ignored by the physical_plan anyway so
            // we give one of the inputs back.
            let node = to_graph_rec(sinks[0], ctx)?;
            for sink in &sinks[1..] {
                to_graph_rec(*sink, ctx)?;
            }
            return Ok(node);
        },

        StreamingSlice { input, slice } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::streaming_slice::StreamingSliceNode::new(Some(*slice)),
                [(input_key, input.port)],
            )
        },

        Reverse { input } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.add_node_with_metrics(
                |registry| nodes::reverse::ReverseNode::new(registry.task_metrics()),
                [(input_key, input.port)],
            )
        },

        NegativeSlice {
            input,
            offset_from_end,
            length,
        } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::negative_slice::NegativeSliceNode::new(
                        Slice::tail(*offset_from_end).to_signed_offset_len().0,
                        *length,
                        registry.task_metrics(),
                    )
                },
                [(input_key, input.port)],
            )
        },

        DynamicSlice {
            input,
            offset,
            length,
        } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let offset_key = to_graph_rec(offset.node, ctx)?;
            let length_key = to_graph_rec(length.node, ctx)?;
            let offset_schema = offset.output_schema(ctx.phys_sm).clone();
            let length_schema = length.output_schema(ctx.phys_sm).clone();
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::dynamic_slice::DynamicSliceNode::new(
                        offset_schema,
                        length_schema,
                        registry.task_metrics(),
                    )
                },
                [
                    (input_key, input.port),
                    (offset_key, offset.port),
                    (length_key, length.port),
                ],
            )
        },

        Shift {
            input,
            offset,
            fill,
        } => {
            let input_schema = input.output_schema(ctx.phys_sm).clone();
            let offset_schema = offset.output_schema(ctx.phys_sm).clone();
            let input_key = to_graph_rec(input.node, ctx)?;
            let offset_key = to_graph_rec(offset.node, ctx)?;
            if let Some(fill) = fill {
                let fill_key = to_graph_rec(fill.node, ctx)?;
                ctx.add_node_with_metrics(
                    |registry| {
                        nodes::shift::ShiftNode::new(
                            input_schema,
                            offset_schema,
                            true,
                            registry.task_metrics(),
                        )
                    },
                    [
                        (input_key, input.port),
                        (offset_key, offset.port),
                        (fill_key, fill.port),
                    ],
                )
            } else {
                ctx.add_node_with_metrics(
                    |registry| {
                        nodes::shift::ShiftNode::new(
                            input_schema,
                            offset_schema,
                            false,
                            registry.task_metrics(),
                        )
                    },
                    [(input_key, input.port), (offset_key, offset.port)],
                )
            }
        },

        Filter {
            predicate,
            input,
            projection,
        } => {
            let input_schema = input.output_schema(ctx.phys_sm);
            let phys_predicate_expr = create_stream_expr(predicate, ctx, input_schema)?;
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::filter::FilterNode::new(
                    phys_predicate_expr,
                    projection.as_ref().map(|(x, _)| {
                        x.iter()
                            .map(|name| input_schema.index_of(name).unwrap())
                            .collect()
                    }),
                ),
                [(input_key, input.port)],
            )
        },

        Select {
            selectors,
            input,
            extend_original,
            rechunk_input,
        } => {
            let input_schema = input.output_schema(ctx.phys_sm);
            let phys_selectors = selectors
                .iter()
                .map(|selector| create_stream_expr(selector, ctx, input_schema))
                .collect::<PolarsResult<_>>()?;
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::select::SelectNode::new(
                    phys_selectors,
                    node.output_schema(0).clone(),
                    *extend_original,
                    *rechunk_input,
                ),
                [(input_key, input.port)],
            )
        },

        WithRowIndex {
            input,
            name,
            offset,
        } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::with_row_index::WithRowIndexNode::new(name.clone(), *offset),
                [(input_key, input.port)],
            )
        },

        InputIndependentSelect { selectors } => {
            let empty_schema = Default::default();
            let phys_selectors = selectors
                .iter()
                .map(|selector| create_stream_expr(selector, ctx, &empty_schema))
                .collect::<PolarsResult<_>>()?;
            ctx.graph.add_node(
                nodes::input_independent_select::InputIndependentSelectNode::new(phys_selectors),
                [],
            )
        },

        Reduce { input, exprs } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let input_schema = input.output_schema(ctx.phys_sm);

            let mut reductions = Vec::with_capacity(exprs.len());
            let mut inputs = Vec::with_capacity(reductions.len());

            for e in exprs {
                let (red, input_nodes) =
                    into_reduction(e.node(), ctx.expr_arena, input_schema, false)?;
                reductions.push(red);

                let input_phys_exprs = input_nodes
                    .iter()
                    .map(|node| {
                        create_stream_expr(
                            &ExprIR::from_node(*node, ctx.expr_arena),
                            ctx,
                            input_schema,
                        )
                    })
                    .try_collect_vec()?;

                inputs.push(input_phys_exprs)
            }

            ctx.graph.add_node(
                nodes::reduce::ReduceNode::new(inputs, reductions, node.output_schema(0).clone()),
                [(input_key, input.port)],
            )
        },
        SimpleProjection { input, columns } => {
            let input_schema = input.output_schema(ctx.phys_sm).clone();
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::simple_projection::SimpleProjectionNode::new(columns.clone(), input_schema),
                [(input_key, input.port)],
            )
        },

        InMemorySink { input } => {
            let input_schema = input.output_schema(ctx.phys_sm).clone();
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::in_memory_sink::InMemorySinkNode::new(
                        input_schema,
                        registry.task_metrics(),
                    )
                },
                [(input_key, input.port)],
            )
        },

        CallbackSink {
            input,
            function,
            maintain_order,
            chunk_size,
        } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::callback_sink::CallbackSinkNode::new(
                    function.clone(),
                    *maintain_order,
                    *chunk_size,
                ),
                [(input_key, input.port)],
            )
        },

        FileSink {
            input,
            options:
                FileSinkOptions {
                    target,
                    file_format,
                    unified_sink_args,
                },
        } => {
            use crate::nodes::io_sinks::IOSinkNode;
            use crate::nodes::io_sinks::config::{IOSinkNodeConfig, IOSinkTarget};

            let input_schema = input.output_schema(ctx.phys_sm).clone();
            let input_key = to_graph_rec(input.node, ctx)?;

            let target = IOSinkTarget::File(target.clone());

            let config = IOSinkNodeConfig {
                file_format: file_format.clone(),
                target,
                unified_sink_args: unified_sink_args.clone(),
                input_schema,
            };

            ctx.add_node_with_metrics(
                |registry| IOSinkNode::new(config, registry),
                [(input_key, input.port)],
            )
        },

        PartitionedSink {
            input,
            options:
                PartitionedSinkOptionsIR {
                    base_path,
                    file_path_provider,
                    partition_strategy,
                    file_format,
                    unified_sink_args,
                    max_rows_per_file,
                    approximate_bytes_per_file,
                },
        } => {
            use crate::nodes::io_sinks::IOSinkNode;
            use crate::nodes::io_sinks::components::exclude_keys_projection::ExcludeKeysProjection;
            use crate::nodes::io_sinks::components::hstack_columns::HStackColumns;
            use crate::nodes::io_sinks::components::partitioner::{KeyedPartitioner, Partitioner};
            use crate::nodes::io_sinks::components::size::{
                NonZeroRowCountAndSize, RowCountAndSize,
            };
            use crate::nodes::io_sinks::config::{
                IOSinkNodeConfig, IOSinkTarget, PartitionedTarget,
            };

            let input_schema = input.output_schema(ctx.phys_sm).clone();
            let input_key = to_graph_rec(input.node, ctx)?;

            let file_schema: Arc<Schema>;
            let mut hstack_keys: Option<HStackColumns> = None;
            let mut include_keys_in_file = false;

            let partitioner: Partitioner = match partition_strategy {
                PartitionStrategyIR::Keyed {
                    keys,
                    include_keys,
                    keys_pre_grouped: _,
                } => {
                    include_keys_in_file = *include_keys;

                    let mut key_schema = Schema::with_capacity(keys.len());

                    let key_exprs = keys
                        .iter()
                        .map(|e| {
                            let field = e.field(input_schema.as_ref(), ctx.expr_arena)?;
                            key_schema.try_insert(field.name, field.dtype)?;

                            create_stream_expr(e, ctx, &input_schema)
                        })
                        .collect::<PolarsResult<_>>()?;

                    let exclude_keys_projection: Arc<[usize]> = input_schema
                        .iter_names()
                        .enumerate()
                        .filter_map(|(i, name)| (!key_schema.contains(name)).then_some(i))
                        .collect::<Arc<[_]>>();

                    let exclude_keys_projection =
                        if exclude_keys_projection.len() == input_schema.len() {
                            ExcludeKeysProjection::Width(exclude_keys_projection.len())
                        } else {
                            ExcludeKeysProjection::Indices(exclude_keys_projection)
                        };

                    let schema_excluding_keys: Schema = exclude_keys_projection
                        .iter_indices()
                        .map(|i| {
                            let (name, dtype) = input_schema.get_at_index(i).unwrap();
                            (name.clone(), dtype.clone())
                        })
                        .collect();

                    let mut schema_including_keys = Arc::unwrap_or_clone(input_schema.clone());

                    for (name, dtype) in key_schema.iter() {
                        schema_including_keys.with_column(name.clone(), dtype.clone());
                    }

                    let schema_including_keys = Arc::new(schema_including_keys);

                    hstack_keys = Some(HStackColumns::new(
                        &schema_including_keys,
                        &schema_excluding_keys,
                        &key_schema,
                    ));

                    file_schema = if *include_keys {
                        Arc::clone(&schema_including_keys)
                    } else {
                        Arc::new(schema_excluding_keys)
                    };

                    let keyed = KeyedPartitioner {
                        key_exprs,
                        exclude_keys_projection: Some(exclude_keys_projection),
                    };

                    Partitioner::Keyed(keyed)
                },
                PartitionStrategyIR::FileSize => {
                    file_schema = input_schema.clone();
                    Partitioner::FileSize
                },
            };

            let mut file_size_limit = RowCountAndSize::MAX;

            if *max_rows_per_file > 0 {
                file_size_limit.num_rows = *max_rows_per_file
            }

            if *approximate_bytes_per_file > 0 {
                file_size_limit.num_bytes = *approximate_bytes_per_file
            }

            let file_size_limit = (file_size_limit != RowCountAndSize::MAX)
                .then_some(NonZeroRowCountAndSize::new(file_size_limit).unwrap());

            let target = IOSinkTarget::Partitioned(Box::new(PartitionedTarget {
                base_path: base_path.clone(),
                file_path_provider: file_path_provider.clone(),
                partitioner,
                hstack_keys,
                include_keys_in_file,
                file_schema,
                file_size_limit,
            }));

            let config = IOSinkNodeConfig {
                file_format: file_format.clone(),
                target,
                unified_sink_args: unified_sink_args.clone(),
                input_schema,
            };

            ctx.add_node_with_metrics(
                |registry| IOSinkNode::new(config, registry),
                [(input_key, input.port)],
            )
        },

        InMemoryMap {
            input,
            map,
            format_str: _,
        } => {
            let input_schema = input.output_schema(ctx.phys_sm).clone();
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::in_memory_map::InMemoryMapNode::new(
                        input_schema,
                        map.clone(),
                        registry.task_metrics(),
                    )
                },
                [(input_key, input.port)],
            )
        },

        Window {
            input,
            partition_by,
            order_by,
            exprs,
            ordered_eval,
            maintain_order,
            scalar,
        } => {
            let input_schema = input.output_schema(ctx.phys_sm).clone();
            let output_schema = node.output_schema(0).clone();
            if *scalar {
                let params = scalar_window_params(
                    partition_by,
                    exprs,
                    &input_schema,
                    output_schema,
                    ctx.expr_arena,
                )?;
                let input_key = to_graph_rec(input.node, ctx)?;
                let num_pipelines = ctx.num_pipelines;
                ctx.add_node_with_metrics(
                    |registry| {
                        nodes::scalar_window::ScalarWindowNode::new(
                            Arc::new(params),
                            num_pipelines,
                            registry.task_metrics(),
                        )
                    },
                    [(input_key, input.port)],
                )
            } else {
                let window_exprs = exprs
                    .iter()
                    .map(|e| {
                        let expr = create_window_expr(
                            e.node(),
                            ctx.expr_arena,
                            &input_schema,
                            &mut ctx.expr_conversion_state,
                        )?;
                        PolarsResult::Ok((e.output_name().clone(), expr))
                    })
                    .try_collect_vec()?;
                let mut read = PlHashSet::new();
                for e in exprs {
                    read.extend(aexpr_to_leaf_names_iter(e.node(), ctx.expr_arena).cloned());
                }
                let read_schema: Schema = input_schema
                    .iter()
                    .filter(|(name, _)| read.contains(*name))
                    .map(|(name, dtype)| (name.clone(), dtype.clone()))
                    .collect();
                let params = nodes::window::WindowParams::new(
                    partition_by.clone(),
                    order_by.clone(),
                    window_exprs,
                    &input_schema,
                    read_schema,
                    output_schema,
                    *ordered_eval,
                    *maintain_order,
                );
                let input_key = to_graph_rec(input.node, ctx)?;
                let num_pipelines = ctx.num_pipelines;
                ctx.add_node_with_metrics(
                    |registry| {
                        nodes::window::WindowNode::new(
                            Arc::new(params),
                            num_pipelines,
                            registry.task_metrics(),
                        )
                    },
                    [(input_key, input.port)],
                )
            }
        },

        Map {
            input,
            map,
            format_str: _,
        } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::map::MapNode::new(map.clone()),
                [(input_key, input.port)],
            )
        },

        ColumnarFunction {
            inputs,
            func,
            output_name,
            arg_map,
            format_str: _,
        } => {
            let input_schemas = inputs
                .iter()
                .map(|i| i.output_schema(ctx.phys_sm).clone())
                .collect_vec();
            let input_keys = inputs
                .iter()
                .map(|i| PolarsResult::Ok((to_graph_rec(i.node, ctx)?, i.port)))
                .try_collect_vec()?;
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::columnar_function::ColumnarFunctionNode::new(
                        input_schemas,
                        func.clone(),
                        arg_map.clone(),
                        output_name.clone(),
                        registry.task_metrics(),
                    )
                },
                input_keys,
            )
        },

        RollingFixedWindowFunction {
            input,
            func,
            window,
            output_name,
            format_str: _,
        } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let input_schema = input.output_schema(ctx.phys_sm).clone();
            ctx.graph.add_node(
                nodes::rolling_fixed_window::RollingFixedWindowNode::new(
                    func.clone(),
                    *window,
                    output_name.clone(),
                    input_schema,
                ),
                [(input_key, input.port)],
            )
        },

        #[cfg(any(
            feature = "dtype-date",
            feature = "dtype-datetime",
            feature = "dtype-time"
        ))]
        StrptimeInfer {
            input,
            dtype,
            options,
            input_name,
            ambiguous_is_raise,
        } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::strptime_infer::StrptimeInferNode::new(
                    dtype.clone(),
                    options.clone(),
                    input_name.clone(),
                    *ambiguous_is_raise,
                ),
                [(input_key, input.port)],
            )
        },

        SortedGroupBy {
            input,
            key,
            aggs,
            slice,
        } => {
            let input_schema = input.output_schema(ctx.phys_sm).clone();
            let input_key = to_graph_rec(input.node, ctx)?;
            let aggs = aggs
                .iter()
                .map(|e| {
                    Ok((
                        e.output_name().clone(),
                        create_stream_expr(e, ctx, &input_schema)?,
                    ))
                })
                .collect::<PolarsResult<Arc<[_]>>>()?;

            ctx.graph.add_node(
                nodes::sorted_group_by::SortedGroupBy::new(key.clone(), aggs, *slice, input_schema),
                [(input_key, input.port)],
            )
        },

        Sort {
            input,
            by_column,
            slice,
            sort_options,
            projection,
        } => {
            let input_schema = input.output_schema(ctx.phys_sm).clone();
            let projection = projection.as_ref().map(|(names, _)| names.to_vec());
            let [by] = by_column.as_slice() else {
                unreachable!()
            };
            let AExpr::Column(key) = ctx.expr_arena.get(by.node()) else {
                unreachable!()
            };
            let key = key.clone();

            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::sort::SortNode::new(
                        key,
                        input_schema,
                        projection,
                        *slice,
                        sort_options.clone(),
                        registry.task_metrics(),
                    )
                },
                [(input_key, input.port)],
            )
        },

        TopK {
            input,
            k,
            by_column,
            reverse,
            nulls_last,
            dyn_pred,
        } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let k_key = to_graph_rec(k.node, ctx)?;

            let k_schema = k.output_schema(ctx.phys_sm).clone();
            let input_schema = input.output_schema(ctx.phys_sm);

            // Keys are used by position and may have duplicate names, so give them unique names.
            let unique_by_column = by_column
                .iter()
                .enumerate()
                .map(|(i, expr)| expr.with_alias(format_pl_smallstr!("__POLARS_KEYCOL_{i}")))
                .collect_vec();
            let key_schema =
                compute_output_schema(input_schema, &unique_by_column, ctx.expr_arena)?;

            let key_selectors = unique_by_column
                .iter()
                .map(|e| create_stream_expr(e, ctx, input_schema))
                .try_collect_vec()?;

            ctx.add_node_with_metrics(
                |registry| {
                    nodes::top_k::TopKNode::new(
                        k_schema,
                        reverse.clone(),
                        nulls_last.clone(),
                        key_schema,
                        key_selectors,
                        dyn_pred.clone(),
                        registry.task_metrics(),
                    )
                },
                [(input_key, input.port), (k_key, k.port)],
            )
        },

        Repeat { value, repeats } => {
            let value_key = to_graph_rec(value.node, ctx)?;
            let repeats_key = to_graph_rec(repeats.node, ctx)?;
            let value_schema = value.output_schema(ctx.phys_sm).clone();
            let repeats_schema = repeats.output_schema(ctx.phys_sm).clone();
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::repeat::RepeatNode::new(
                        value_schema,
                        repeats_schema,
                        registry.task_metrics(),
                    )
                },
                [(value_key, value.port), (repeats_key, repeats.port)],
            )
        },

        #[cfg(feature = "range")]
        IntRange {
            start,
            end,
            step,
            dtype,
        } => {
            let name = node.output_schema(0).get_at_index(0).unwrap().0.clone();
            let start_key = to_graph_rec(start.node, ctx)?;
            let end_key = to_graph_rec(end.node, ctx)?;
            let start_schema = start.output_schema(ctx.phys_sm).clone();
            let end_schema = end.output_schema(ctx.phys_sm).clone();
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::int_range::IntRangeNode::new(
                        name,
                        dtype.clone(),
                        *step,
                        start_schema,
                        end_schema,
                        registry.task_metrics(),
                    )
                },
                [(start_key, start.port), (end_key, end.port)],
            )
        },

        #[cfg(feature = "cum_agg")]
        CumAgg { input, kind } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let (_, dtype) = node.output_schema(0).get_at_index(0).unwrap();
            ctx.graph.add_node(
                nodes::cum_agg::CumAggNode::new(*kind, dtype.clone()),
                [(input_key, input.port)],
            )
        },

        GatherEvery { input, n, offset } => {
            let (n, offset) = (*n, *offset);
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::gather_every::GatherEveryNode::new(n, offset)?,
                [(input_key, input.port)],
            )
        },

        Rle(input) => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let input_schema = input.output_schema(ctx.phys_sm);
            assert_eq!(input_schema.len(), 1);
            let (name, dtype) = input_schema.get_at_index(0).unwrap();
            ctx.graph.add_node(
                nodes::rle::RleNode::new(name.clone(), dtype.clone()),
                [(input_key, input.port)],
            )
        },

        RleId(input) => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let input_schema = input.output_schema(ctx.phys_sm);
            assert_eq!(input_schema.len(), 1);
            let (_, dtype) = input_schema.get_at_index(0).unwrap();
            ctx.graph.add_node(
                nodes::rle_id::RleIdNode::new(dtype.clone()),
                [(input_key, input.port)],
            )
        },

        UniqueLast { input, keys, slice } => {
            let input_schema = input.output_schema(ctx.phys_sm).clone();
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::unique_last::UniqueLastNode::new(
                    input_schema,
                    keys,
                    *slice,
                    ctx.num_pipelines,
                )?,
                [(input_key, input.port)],
            )
        },

        SortedUnique { input, keys } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let input_schema = input.output_schema(ctx.phys_sm);
            ctx.graph.add_node(
                nodes::sorted_unique::SortedUnique::new(keys, input_schema),
                [(input_key, input.port)],
            )
        },

        ForwardFill { input, limit } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let input_schema = input.output_schema(ctx.phys_sm);
            assert_eq!(input_schema.len(), 1);
            let (_, dtype) = input_schema.get_at_index(0).unwrap();
            ctx.graph.add_node(
                nodes::forward_fill::ForwardFillNode::new(*limit, dtype.clone()),
                [(input_key, input.port)],
            )
        },

        BackwardFill { input, limit } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let input_schema = input.output_schema(ctx.phys_sm);
            assert_eq!(input_schema.len(), 1);
            let (name, dtype) = input_schema.get_at_index(0).unwrap();
            ctx.graph.add_node(
                nodes::backward_fill::BackwardFillNode::new(*limit, dtype.clone(), name.clone()),
                [(input_key, input.port)],
            )
        },

        #[cfg(feature = "interpolate")]
        Interpolate { input, method } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let input_schema = input.output_schema(ctx.phys_sm);
            assert_eq!(input_schema.len(), 1);
            let (name, input_dtype) = input_schema.get_at_index(0).unwrap();
            let output_schema = node.output_schema(0);
            let (_, output_dtype) = output_schema.get_at_index(0).unwrap();
            ctx.graph.add_node(
                nodes::interpolate::InterpolateNode::new(
                    *method,
                    input_dtype.clone(),
                    output_dtype.clone(),
                    name.clone(),
                ),
                [(input_key, input.port)],
            )
        },

        PeakMinMax { input, is_peak_max } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::peak_minmax::PeakMinMaxNode::new(*is_peak_max),
                [(input_key, input.port)],
            )
        },

        IsSorted {
            input,
            descending,
            nulls_last,
            output_name,
        } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::is_sorted::IsSortedNode::new(*descending, *nulls_last, output_name.clone()),
                [(input_key, input.port)],
            )
        },

        SpillFrameSource { frames, schema } => ctx.graph.add_node(
            nodes::spill_frame_source::SpillFrameSourceNode::new(
                vec![frames.clone()],
                schema.clone(),
            ),
            [],
        ),

        Recursive {
            anchor,
            externals,
            step,
        } => {
            let anchor_schema = anchor.output_schema(ctx.phys_sm).clone();
            let external_schemas = externals
                .iter()
                .map(|i| i.output_schema(ctx.phys_sm).clone())
                .collect();
            let input_keys = std::iter::once(anchor)
                .chain(externals)
                .map(|i| PolarsResult::Ok((to_graph_rec(i.node, ctx)?, i.port)))
                .try_collect_vec()?;
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::recursive::RecursiveNode::new(
                        anchor_schema,
                        external_schemas,
                        step.clone(),
                        registry.task_metrics(),
                    )
                },
                input_keys,
            )
        },

        OrderedUnion { inputs } => {
            let input_keys = inputs
                .iter()
                .map(|i| PolarsResult::Ok((to_graph_rec(i.node, ctx)?, i.port)))
                .try_collect_vec()?;
            ctx.graph.add_node(
                nodes::ordered_union::OrderedUnionNode::new(node.output_schema(0).clone()),
                input_keys,
            )
        },

        UnorderedUnion { inputs } => {
            let input_keys = inputs
                .iter()
                .map(|i| PolarsResult::Ok((to_graph_rec(i.node, ctx)?, i.port)))
                .try_collect_vec()?;
            ctx.graph.add_node(
                nodes::unordered_union::UnorderedUnionNode::new(node.output_schema(0).clone()),
                input_keys,
            )
        },

        Zip {
            inputs,
            zip_behavior,
        } => {
            let input_schemas = inputs
                .iter()
                .map(|i| i.output_schema(ctx.phys_sm).clone())
                .collect_vec();
            let input_keys = inputs
                .iter()
                .map(|i| PolarsResult::Ok((to_graph_rec(i.node, ctx)?, i.port)))
                .try_collect_vec()?;
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::zip::ZipNode::new(*zip_behavior, input_schemas, registry.task_metrics())
                },
                input_keys,
            )
        },

        Multiplexer { input } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::multiplexer::MultiplexerNode::new(),
                [(input_key, input.port)],
            )
        },

        MultiScan {
            scan_sources,
            bytes_per_source: _,
            file_reader_builder,
            cloud_options,
            file_projection_builder,
            output_schema,
            output_schema_after_predicate,
            row_index,
            pre_slice,
            predicate,
            predicate_file_skip_applied,
            hive_parts,
            extra_columns_policy,
            missing_columns_policy,
            cast_columns_policy,
            include_file_paths,
            file_row_position,
            source_metadata,
            forbid_extra_columns,
            deletion_files,
            table_statistics,
            file_schema,
            disable_morsel_split,
            maintain_order,
        } => {
            let hive_parts = hive_parts.clone();

            let predicate_is_fallible = predicate.as_ref().is_some_and(|pred| {
                !polars_plan::plans::is_infallible_predicate_rec(
                    pred.node(),
                    ctx.expr_arena,
                    output_schema,
                )
            });
            let predicate = predicate
                .as_ref()
                .map(|pred| {
                    create_scan_predicate(
                        pred,
                        ctx.expr_arena,
                        output_schema,
                        hive_parts.as_ref().map(|hp| hp.df().schema().as_ref()),
                        include_file_paths.as_deref(),
                        &mut ctx.expr_conversion_state,
                        true, // create_skip_batch_predicate
                        file_reader_builder
                            .reader_capabilities()?
                            .contains(ReaderCapabilities::PARTIAL_FILTER), // create_column_predicates
                        file_reader_builder.is_external_python_reader_with_filter_support()?, // create_minterm_eirs
                    )
                })
                .transpose()
                .and_then(|p| {
                    let Some(p) = p else { return Ok(None) };

                    let (scan_io_predicate, minterm_eirs) = p.to_io(None, file_schema.clone());

                    #[cfg(feature = "python")]
                    let py_filter_exprs = if let Some(minterm_eirs) = minterm_eirs {
                        polars_async::ASYNC.block_in_place(|| {
                            pyo3::Python::attach(|py| {
                                let pyarrow_compute = py.import("pyarrow.compute");
                                let py_dsl_filters = pyo3::types::PyList::empty(py);

                                for eir in minterm_eirs.iter() {
                                    let expr = polars_plan::plans::node_to_expr(
                                        eir.node(),
                                        ctx.expr_arena,
                                    );

                                    pyo3::types::PyListMethods::append(
                                        &py_dsl_filters,
                                        polars_plan::dsl::dsl_resolver::python::expr_to_py_filter_expr(
                                            py,
                                            &expr,
                                            eir.node(),
                                            ctx.expr_arena,
                                            &pyarrow_compute,
                                            output_schema.as_ref(),
                                        )?,
                                    )?;
                                }

                                PolarsResult::Ok(Some(Arc::new(
                                    pyo3::IntoPyObjectExt::into_py_any(py_dsl_filters, py)?,
                                )))
                            })
                        })?
                    } else {
                        None
                    };

                    Ok(Some(multi_scan::components::predicate::Predicate {
                        scan_io_predicate,
                        fallible: predicate_is_fallible,
                        #[cfg(feature = "python")]
                        py_filter_exprs,
                    }))
                })?;
            let predicate_file_skip_applied = *predicate_file_skip_applied;

            let sources = scan_sources.clone();
            let file_reader_builder = file_reader_builder.clone();
            let cloud_options = cloud_options.clone();

            let final_output_schema = output_schema.clone();
            let output_schema_after_predicate = output_schema_after_predicate.clone();
            let file_projection_builder = file_projection_builder.clone();

            let row_index = row_index.clone();
            let pre_slice = *pre_slice;
            let hive_parts = hive_parts.map(Arc::new);
            let include_file_paths = include_file_paths.clone();
            let file_row_position = file_row_position.clone();
            let source_metadata = source_metadata.as_ref().clone();
            let extra_columns_policy = *extra_columns_policy;
            let missing_columns_policy = *missing_columns_policy;
            let forbid_extra_columns = forbid_extra_columns.clone();
            let cast_columns_policy = cast_columns_policy.clone();
            let deletion_files = deletion_files.clone();
            let table_statistics = table_statistics.clone();
            let disable_morsel_split = *disable_morsel_split;
            let maintain_order = *maintain_order;

            let verbose = config::verbose();
            let reader_name = file_reader_builder.reader_name()?;

            ctx.add_node_with_metrics(
                |registry| {
                    nodes::io_sources::multi_scan::MultiScan::new(
                        Arc::new(MultiScanConfig {
                            sources,
                            file_reader_builder,
                            cloud_options,
                            final_output_schema,
                            output_schema_after_predicate,
                            file_projection_builder,
                            row_index,
                            pre_slice,
                            predicate,
                            predicate_file_skip_applied,
                            hive_parts,
                            include_file_paths,
                            file_row_position,
                            source_metadata,
                            extra_columns_policy,
                            missing_columns_policy,
                            forbid_extra_columns,
                            cast_columns_policy,
                            deletion_files,
                            table_statistics,
                            // Initialized later
                            num_pipelines: RelaxedCell::new_usize(0),
                            n_readers_pre_init: RelaxedCell::new_usize(0),
                            max_concurrent_scans: RelaxedCell::new_usize(0),
                            disable_morsel_split,
                            maintain_order,
                            verbose,
                        }),
                        registry,
                        reader_name,
                    )
                },
                [],
            )
        },

        GroupBy {
            inputs,
            key_per_input,
            fused_agg_inputs_per_input,
            aggs_per_input,
            key_ranges,
        } => {
            let mut key_ports = Vec::new();
            let mut key_schema_per_input = Vec::new();
            let mut key_selectors_per_input = Vec::new();
            let mut reductions_per_input = Vec::new();
            let mut grouped_reductions = Vec::new();
            let mut grouped_reduction_cols = Vec::new();
            let mut payload_per_input = Vec::new();
            let mut has_order_sensitive_agg = false;
            for (((input, key), fused), aggs) in inputs
                .iter()
                .zip(key_per_input)
                .zip(fused_agg_inputs_per_input)
                .zip(aggs_per_input)
            {
                let input_key = to_graph_rec(input.node, ctx)?;
                key_ports.push((input_key, input.port));

                let input_schema = input.output_schema(ctx.phys_sm);
                let key_schema = compute_output_schema(input_schema, key, ctx.expr_arena)?;
                key_schema_per_input.push(key_schema);

                let key_selectors = key
                    .iter()
                    .map(|e| create_stream_expr(e, ctx, input_schema))
                    .try_collect_vec()?;
                key_selectors_per_input.push(key_selectors);

                let augmented_schema =
                    augmented_group_by_input_schema(input_schema, fused, ctx.expr_arena)?;
                let fused_names: PlHashSet<PlSmallStr> =
                    fused.iter().map(|e| e.output_name().clone()).collect();

                let mut reductions_for_this_input = Vec::new();
                for agg in aggs {
                    has_order_sensitive_agg |= matches!(
                        ctx.expr_arena.get(agg.node()),
                        AExpr::Agg(
                            IRAggExpr::First(_)
                                | IRAggExpr::FirstNonNull(_)
                                | IRAggExpr::Last(_)
                                | IRAggExpr::LastNonNull(_)
                        )
                    );
                    let (reduction, input_nodes) =
                        into_reduction(agg.node(), ctx.expr_arena, &augmented_schema, true)?;
                    let cols: Vec<PlSmallStr> = input_nodes
                        .iter()
                        .map(|node| {
                            let AExpr::Column(col) = ctx.expr_arena.get(*node) else {
                                unreachable!()
                            };
                            col.clone()
                        })
                        .collect();
                    reductions_for_this_input.push(grouped_reductions.len());
                    grouped_reductions.push(reduction);
                    grouped_reduction_cols.push(cols);
                }

                // Columns of the input which must be kept (and spilled): every non-fused
                // reduction input, plus the leaves the fused expressions are computed from.
                let mut stored_cols = PlIndexSet::new();
                let mut gather_cols = PlIndexSet::new();
                let mut direct_reductions = Vec::new();
                let mut fused_reductions = Vec::new();
                for red_idx in &reductions_for_this_input {
                    let cols = &grouped_reduction_cols[*red_idx];
                    let touches_fused = cols.iter().any(|c| fused_names.contains(c));
                    if touches_fused {
                        fused_reductions.push(*red_idx);
                    } else {
                        direct_reductions.push(*red_idx);
                    }
                    for col in cols {
                        if fused_names.contains(col) {
                            continue;
                        }
                        stored_cols.insert(col.clone());
                        if touches_fused {
                            gather_cols.insert(col.clone());
                        }
                    }
                }
                for e in fused {
                    for leaf in aexpr_to_leaf_names_iter(e.node(), ctx.expr_arena) {
                        if !fused_names.contains(leaf) {
                            stored_cols.insert(leaf.clone());
                            gather_cols.insert(leaf.clone());
                        }
                    }
                }

                // Each fused selector sees the outputs of those before it.
                let gather_cols: Vec<PlSmallStr> = gather_cols.into_iter().collect();
                let mut eval_schema = input_schema.try_project(gather_cols.iter())?;
                let mut fused_selectors = Vec::with_capacity(fused.len());
                for e in fused {
                    fused_selectors.push(create_stream_expr(
                        e,
                        ctx,
                        &Arc::new(eval_schema.clone()),
                    )?);
                    let name = e.output_name();
                    eval_schema
                        .with_column(name.clone(), augmented_schema.get(name).unwrap().clone());
                }

                payload_per_input.push(nodes::group_by::InputPayload {
                    stored_cols: stored_cols.into_iter().collect(),
                    direct_reductions,
                    fused_selectors,
                    gather_cols,
                    fused_reductions,
                });
                reductions_per_input.push(reductions_for_this_input);
            }

            let key_schema = key_schema_per_input.swap_remove(0);
            assert!(key_schema_per_input.iter().all(|s| **s == *key_schema));

            let key_encoder = KeyEncoder::new(key_schema, true, key_ranges);
            if config::verbose()
                && let Some(layout) = key_encoder.describe_packed()
            {
                eprintln!("group-by packed keys: {layout}");
            }
            let output_schema = node.output_schema(0).clone();
            let num_pipelines = ctx.num_pipelines;
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::group_by::GroupByNode::new(
                        key_encoder,
                        key_selectors_per_input,
                        reductions_per_input,
                        grouped_reduction_cols,
                        payload_per_input,
                        grouped_reductions,
                        output_schema,
                        PlRandomState::default(),
                        num_pipelines,
                        has_order_sensitive_agg,
                        registry,
                    )
                },
                key_ports,
            )
        },

        #[cfg(feature = "dynamic_group_by")]
        DynamicGroupBy {
            input,
            options,
            aggs,
            slice,
        } => {
            let input_schema = input.output_schema(ctx.phys_sm);
            let input_key = to_graph_rec(input.node, ctx)?;
            let aggs = aggs
                .iter()
                .map(|e| {
                    Ok((
                        e.output_name().clone(),
                        create_stream_expr(e, ctx, input_schema)?,
                    ))
                })
                .collect::<PolarsResult<Arc<[_]>>>()?;
            ctx.graph.add_node(
                nodes::dynamic_group_by::DynamicGroupBy::new(
                    input_schema.clone(),
                    options.clone(),
                    aggs,
                    *slice,
                )?,
                [(input_key, input.port)],
            )
        },
        #[cfg(feature = "dynamic_group_by")]
        RollingGroupBy {
            input,
            index_column,
            period,
            offset,
            closed,
            placement,
            slice,
            aggs,
        } => {
            let input_schema = input.output_schema(ctx.phys_sm);
            let input_key = to_graph_rec(input.node, ctx)?;
            let aggs = aggs
                .iter()
                .map(|e| {
                    Ok((
                        e.output_name().clone(),
                        create_stream_expr(e, ctx, input_schema)?,
                    ))
                })
                .collect::<PolarsResult<Arc<[_]>>>()?;
            ctx.graph.add_node(
                nodes::rolling_group_by::RollingGroupBy::new(
                    input_schema.clone(),
                    index_column.clone(),
                    *period,
                    *offset,
                    *closed,
                    *placement,
                    *slice,
                    aggs,
                )?,
                [(input_key, input.port)],
            )
        },

        #[cfg(feature = "is_first_distinct")]
        IsFirstDistinct {
            input,
            out_name,
            columns,
        } => {
            let input_schema = input.output_schema(ctx.phys_sm);
            let input_key = to_graph_rec(input.node, ctx)?;
            ctx.graph.add_node(
                nodes::is_first_distinct::IsFirstDistinctNode::new(
                    Arc::new(input_schema.try_project(columns)?),
                    out_name.clone(),
                    PlRandomState::default(),
                ),
                [(input_key, input.port)],
            )
        },

        InMemoryJoin {
            input_left,
            input_right,
            args,
            options,
        } => {
            let left_input_key = to_graph_rec(input_left.node, ctx)?;
            let right_input_key = to_graph_rec(input_right.node, ctx)?;
            let left_input_schema = input_left.output_schema(ctx.phys_sm).clone();
            let right_input_schema = input_right.output_schema(ctx.phys_sm).clone();

            let mut lp_arena = Arena::default();
            let left_lmdf = Arc::new(LateMaterializedDataFrame::default());
            let right_lmdf = Arc::new(LateMaterializedDataFrame::default());

            let left_node = lp_arena.add(left_lmdf.clone().as_ir_node(left_input_schema.clone()));
            let right_node =
                lp_arena.add(right_lmdf.clone().as_ir_node(right_input_schema.clone()));
            let join_node = lp_arena.add(IR::Join {
                input_left: left_node,
                input_right: right_node,
                schema: node.output_schema(0).clone(),
                options: Arc::new(JoinOptionsIR {
                    allow_parallel: true,
                    force_parallel: false,
                    args: args.clone(),
                    options: options.clone(),
                    runtime_filters: Vec::new(),
                    estimated_rows: None,
                }),
            });

            let executor = Mutex::new(create_physical_plan(
                join_node,
                &mut lp_arena,
                ctx.expr_arena,
                Some(crate::dispatch::build_streaming_query_executor),
            )?);

            ctx.add_node_with_metrics(
                |registry| {
                    nodes::joins::in_memory::InMemoryJoinNode::new(
                        left_input_schema,
                        right_input_schema,
                        Arc::new(move |left, right| {
                            left_lmdf.set_materialized_dataframe(left);
                            right_lmdf.set_materialized_dataframe(right);
                            let mut state = ExecutionState::new();
                            executor.lock().execute(&mut state)
                        }),
                        registry.task_metrics(),
                    )
                },
                [
                    (left_input_key, input_left.port),
                    (right_input_key, input_right.port),
                ],
            )
        },

        EquiJoin {
            input_left,
            input_right,
            left_on,
            right_on,
            args,
            fused_predicate: _,
            runtime_filters: _,
            estimated_rows: _,
            key_ranges,
            pre_drop_schema: _,
        }
        | SemiAntiJoin {
            input_left,
            input_right,
            left_on,
            right_on,
            args,
            output_bool: _,
            runtime_filters: _,
            estimated_rows: _,
            key_ranges,
            pre_drop_schema: _,
        } => {
            let args = args.clone();
            let output_schema = node.output_schema(0).clone();
            let left_input_key = to_graph_rec(input_left.node, ctx)?;
            let right_input_key = to_graph_rec(input_right.node, ctx)?;
            let left_input_schema = input_left.output_schema(ctx.phys_sm).clone();
            let right_input_schema = input_right.output_schema(ctx.phys_sm).clone();

            let left_key_names: PlIndexSet<PlSmallStr> =
                left_on.iter().map(|e| e.output_name().clone()).collect();
            let right_key_names: PlIndexSet<PlSmallStr> =
                right_on.iter().map(|e| e.output_name().clone()).collect();

            // We want to make sure here that the key types match, otherwise we get garbage out
            // since the hashes will be calculated differently.
            polars_ensure!(
                left_on.len() == right_on.len() &&
                left_on.iter().zip(right_on.iter()).all(|(l, r)| {
                    let l_dtype = l.dtype(&left_input_schema, ctx.expr_arena).unwrap();
                    let r_dtype = r.dtype(&right_input_schema, ctx.expr_arena).unwrap();
                    l_dtype == r_dtype
                }),
                SchemaMismatch: "join received different key types on left and right side"
            );

            // We use key columns entirely by position, and allow duplicate names in key selectors,
            // so just assign arbitrary unique names for the selectors.
            let unique_left_on = left_on
                .iter()
                .enumerate()
                .map(|(i, expr)| expr.with_alias(format_pl_smallstr!("__POLARS_KEYCOL_{i}")))
                .collect_vec();
            let unique_right_on = right_on
                .iter()
                .enumerate()
                .map(|(i, expr)| expr.with_alias(format_pl_smallstr!("__POLARS_KEYCOL_{i}")))
                .collect_vec();

            let left_key_selectors = unique_left_on
                .iter()
                .map(|e| create_stream_expr(e, ctx, &left_input_schema))
                .try_collect_vec()?;
            let right_key_selectors = unique_right_on
                .iter()
                .map(|e| create_stream_expr(e, ctx, &right_input_schema))
                .try_collect_vec()?;

            let unique_key_schema =
                compute_output_schema(&left_input_schema, &unique_left_on, ctx.expr_arena)?;
            // The size estimates of an anti join hash its left keys with nulls as valid keys.
            let nulls_in_key = args.nulls_equal || args.how.is_anti();
            let key_encoder = KeyEncoder::new(unique_key_schema, nulls_in_key, key_ranges);
            if config::verbose()
                && let Some(layout) = key_encoder.describe_packed()
            {
                eprintln!("join packed keys: {layout}");
            }
            let num_pipelines = ctx.num_pipelines;

            match node.kind {
                #[cfg(feature = "semi_anti_join")]
                SemiAntiJoin {
                    output_bool,
                    ref runtime_filters,
                    estimated_rows,
                    ..
                } => ctx.try_add_node_with_metrics(
                    |registry| {
                        nodes::joins::semi_anti_join::SemiAntiJoinNode::new(
                            key_encoder,
                            output_schema,
                            left_key_selectors,
                            right_key_selectors,
                            runtime_filters.clone(),
                            estimated_rows,
                            args,
                            output_bool,
                            num_pipelines,
                            registry.task_metrics(),
                        )
                    },
                    [
                        (left_input_key, input_left.port),
                        (right_input_key, input_right.port),
                    ],
                )?,
                EquiJoin {
                    ref fused_predicate,
                    ref runtime_filters,
                    estimated_rows,
                    ref pre_drop_schema,
                    ..
                } => {
                    // The predicate reads columns a fused drop does not output.
                    let candidate_schema = pre_drop_schema
                        .clone()
                        .filter(|_| fused_predicate.is_some());
                    let predicate_input_schema =
                        candidate_schema.as_ref().unwrap_or(&output_schema);

                    // Compiled against a narrow frame of exactly the columns it reads, in
                    // the order the node gathers them.
                    let fused_predicate = fused_predicate
                        .as_ref()
                        .map(|fused_predicate| {
                            let mut names =
                                aexpr_to_leaf_names_iter(fused_predicate.node(), ctx.expr_arena)
                                    .cloned()
                                    .collect::<Vec<_>>();
                            names.sort_unstable();
                            names.dedup();

                            let fused_predicate_schema =
                                Arc::new(predicate_input_schema.try_project(names.iter())?);
                            PolarsResult::Ok((
                                create_stream_expr(fused_predicate, ctx, &fused_predicate_schema)?,
                                fused_predicate_schema,
                            ))
                        })
                        .transpose()?;

                    ctx.try_add_node_with_metrics(
                        |registry| {
                            nodes::joins::equi_join::EquiJoinNode::new(
                                left_input_schema,
                                right_input_schema,
                                left_key_names,
                                right_key_names,
                                key_encoder,
                                output_schema,
                                candidate_schema,
                                left_key_selectors,
                                right_key_selectors,
                                fused_predicate,
                                runtime_filters.clone(),
                                estimated_rows,
                                args,
                                num_pipelines,
                                registry.task_metrics(),
                            )
                        },
                        [
                            (left_input_key, input_left.port),
                            (right_input_key, input_right.port),
                        ],
                    )?
                },
                _ => unreachable!(),
            }
        },

        MergeJoin {
            input_left,
            input_right,
            left_on,
            right_on,
            tmp_left_key_col,
            tmp_right_key_col,
            descending,
            nulls_last,
            keys_row_encoded,
            args,
            pre_drop_schema,
        } => {
            let args = args.clone();
            let left_input_key = to_graph_rec(input_left.node, ctx)?;
            let right_input_key = to_graph_rec(input_right.node, ctx)?;
            let left_input_schema = input_left.output_schema(ctx.phys_sm).clone();
            let right_input_schema = input_right.output_schema(ctx.phys_sm).clone();
            let output_schema = node.output_schema(0).clone();

            ctx.try_add_node_with_metrics(
                |registry| {
                    MergeJoinNode::new(
                        left_input_schema,
                        right_input_schema,
                        output_schema,
                        pre_drop_schema.clone(),
                        left_on.clone(),
                        right_on.clone(),
                        tmp_left_key_col.clone(),
                        tmp_right_key_col.clone(),
                        *descending,
                        *nulls_last,
                        *keys_row_encoded,
                        args,
                        registry.task_metrics(),
                    )
                },
                [
                    (left_input_key, input_left.port),
                    (right_input_key, input_right.port),
                ],
            )?
        },

        CrossJoin {
            input_left,
            input_right,
            args,
            fused_predicate,
        } => {
            let args = args.clone();
            let left_input_key = to_graph_rec(input_left.node, ctx)?;
            let right_input_key = to_graph_rec(input_right.node, ctx)?;
            let left_input_schema = input_left.output_schema(ctx.phys_sm).clone();
            let right_input_schema = input_right.output_schema(ctx.phys_sm).clone();
            let fused_predicate = if let Some((predicate, joined_schema)) = fused_predicate {
                let left_width = left_input_schema.len();
                let column = |name: &PlSmallStr| {
                    // A cross join emits every left column, then every right column
                    // under its joined name, including any suffix.
                    let index = joined_schema.index_of(name).unwrap();
                    CrossJoinColumn {
                        is_left: index < left_width,
                        index: if index < left_width {
                            index
                        } else {
                            index - left_width
                        },
                        name: name.clone(),
                    }
                };
                let predicate_schema = {
                    let names: PlHashSet<_> =
                        aexpr_to_leaf_names_iter(predicate.node(), ctx.expr_arena).collect();
                    let operand_names = joined_schema
                        .iter_names()
                        .filter(|name| names.contains(name));
                    Arc::new(joined_schema.try_project(operand_names)?)
                };
                let expr = create_stream_expr(predicate, ctx, &predicate_schema)?;
                let mut output_only = Vec::new();
                let output_operand_indices = node
                    .output_schema(0)
                    .iter_names()
                    .map(|name| {
                        let operand = predicate_schema.index_of(name);
                        if operand.is_none() {
                            output_only.push(column(name));
                        }
                        operand
                    })
                    .collect();
                Some(CrossJoinPredicate {
                    expr,
                    operands: predicate_schema.iter_names().map(column).collect(),
                    output: node.output_schema(0).iter_names().map(column).collect(),
                    output_operand_indices,
                    output_only,
                })
            } else {
                None
            };

            ctx.add_node_with_metrics(
                |registry| {
                    CrossJoinNode::new(
                        left_input_schema,
                        right_input_schema,
                        &args,
                        fused_predicate,
                        registry.task_metrics(),
                    )
                },
                [
                    (left_input_key, input_left.port),
                    (right_input_key, input_right.port),
                ],
            )
        },

        AsOfJoin {
            input_left,
            input_right,
            left_on,
            right_on,
            tmp_left_key_col,
            tmp_right_key_col,
            by_descending,
            by_nulls_last,
            args,
            pre_drop_schema,
        } => {
            let args = args.clone();
            let left_input_key = to_graph_rec(input_left.node, ctx)?;
            let right_input_key = to_graph_rec(input_right.node, ctx)?;
            let left_input_schema = input_left.output_schema(ctx.phys_sm).clone();
            let right_input_schema = input_right.output_schema(ctx.phys_sm).clone();

            #[cfg(feature = "asof_join")]
            {
                ctx.add_node_with_metrics(
                    |registry| {
                        nodes::joins::asof_join::AsOfJoinNode::new(
                            left_input_schema,
                            right_input_schema,
                            pre_drop_schema.as_ref().map(|_| node.output_schema(0)),
                            left_on.clone(),
                            right_on.clone(),
                            tmp_left_key_col.clone(),
                            tmp_right_key_col.clone(),
                            by_descending.clone(),
                            by_nulls_last.clone(),
                            args,
                            registry.task_metrics(),
                        )
                    },
                    [
                        (left_input_key, input_left.port),
                        (right_input_key, input_right.port),
                    ],
                )
            }
            #[cfg(not(feature = "asof_join"))]
            {
                unreachable!("asof_join feature is disabled")
            }
        },

        #[cfg(feature = "iejoin")]
        RangeJoin {
            input_left,
            input_right,
            left_on,
            right_on,
            tmp_left_key_cols,
            tmp_right_key_cols,
            descending,
            args,
            pre_drop_schema,
            options,
        } => {
            let args = args.clone();
            let options = options.clone();
            let left_input_key = to_graph_rec(input_left.node, ctx)?;
            let right_input_key = to_graph_rec(input_right.node, ctx)?;
            let left_input_schema = input_left.output_schema(ctx.phys_sm).clone();
            let right_input_schema = input_right.output_schema(ctx.phys_sm).clone();
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::joins::range_join::RangeJoinNode::new(
                        left_input_schema,
                        right_input_schema,
                        pre_drop_schema.as_ref().map(|_| node.output_schema(0)),
                        left_on.clone(),
                        right_on.clone(),
                        tmp_left_key_cols.clone(),
                        tmp_right_key_cols.clone(),
                        *descending,
                        args,
                        options,
                        registry.task_metrics(),
                    )
                },
                [
                    (left_input_key, input_left.port),
                    (right_input_key, input_right.port),
                ],
            )
        },

        #[cfg(feature = "merge_sorted")]
        MergeSorted {
            input_left,
            input_right,
            maintain_order,
        } => {
            let left_input_key = to_graph_rec(input_left.node, ctx)?;
            let right_input_key = to_graph_rec(input_right.node, ctx)?;
            ctx.graph.add_node(
                nodes::merge_sorted::MergeSortedNode::new(*maintain_order),
                [
                    (left_input_key, input_left.port),
                    (right_input_key, input_right.port),
                ],
            )
        },

        Gather {
            input,
            idxs,
            null_on_oob,
        } => {
            let input_key = to_graph_rec(input.node, ctx)?;
            let input_schema = input.output_schema(ctx.phys_sm).clone();
            let idxs_key = to_graph_rec(idxs.node, ctx)?;
            ctx.add_node_with_metrics(
                |registry| {
                    nodes::gather::GatherNode::new(
                        input_schema,
                        *null_on_oob,
                        registry.task_metrics(),
                    )
                },
                [(input_key, input.port), (idxs_key, idxs.port)],
            )
        },

        #[cfg(feature = "python")]
        PythonScan { options } => {
            use polars_buffer::Buffer;
            use polars_plan::dsl::python_dsl::PythonScanSource as S;
            use polars_plan::plans::PythonPredicate;
            use polars_utils::relaxed_cell::RelaxedCell;
            use pyo3::exceptions::PyStopIteration;
            use pyo3::prelude::*;
            use pyo3::types::{PyBytes, PyNone};
            use pyo3::{IntoPyObjectExt, PyTypeInfo, intern};

            let mut options = options.clone();

            let (pl_predicate, predicate_serialized) = polars_mem_engine::python_scan_predicate(
                &mut options,
                ctx.expr_arena,
                &mut ctx.expr_conversion_state,
            )?;

            let with_columns = options.with_columns.take();
            let n_rows = options.n_rows.take();

            let python_scan_function = options.scan_fn.take().unwrap().0;

            let with_columns = with_columns.map(|cols| cols.iter().cloned().collect::<Vec<_>>());

            let output_schema = options.output_schema.unwrap_or(options.schema);
            let validate_schema = options.validate_schema;

            let simple_projection = with_columns.as_ref().and_then(|with_columns| {
                (with_columns
                    .iter()
                    .zip(output_schema.iter_names())
                    .any(|(a, b)| a != b))
                .then(|| output_schema.clone())
            });

            let (name, get_batch_fn) = match options.python_source {
                S::Cuda => unreachable!(),
                S::IOPlugin | S::Pyarrow => {
                    let batch_size = Some(get_ideal_morsel_size());
                    let output_schema = output_schema.clone();

                    let with_columns = with_columns.map(|x| {
                        x.into_iter()
                            .map(|x| x.to_string())
                            .collect::<Vec<String>>()
                    });

                    // Setup the IO plugin generator.
                    let (generator, can_parse_predicate) = {
                        Python::attach(|py| {
                            let python_scan_function = python_scan_function.bind(py);

                            let mut could_serialize_predicate = true;
                            let predicate = match &options.predicate {
                                PythonPredicate::PyArrow(pred) => {
                                    if pred.has_residual {
                                        // Ensure the engine post-applies the residual predicate.
                                        could_serialize_predicate = false;
                                    }
                                    pred.pyarrow_predicate.bind(py).clone()
                                },
                                PythonPredicate::None => None::<()>.into_bound_py_any(py).unwrap(),
                                PythonPredicate::Polars(_) => {
                                    assert!(pl_predicate.is_some(), "should be set");
                                    match &predicate_serialized {
                                        None => {
                                            could_serialize_predicate = false;
                                            PyNone::get(py).to_owned().into_any()
                                        },
                                        Some(buf) => PyBytes::new(py, buf).into_any(),
                                    }
                                },
                            };

                            let args = (with_columns, predicate, n_rows, batch_size);

                            let generator_init = python_scan_function.call1(args)?;
                            let generator = generator_init.get_item(0).map_err(
                                |_| polars_err!(ComputeError: "expected tuple got {generator_init}"),
                            )?;
                            let can_parse_predicate = generator_init.get_item(1).map_err(
                                |_| polars_err!(ComputeError: "expected tuple got {generator}"),
                            )?;
                            let can_parse_predicate = can_parse_predicate.extract::<bool>().map_err(
                                |_| polars_err!(ComputeError: "expected bool got {can_parse_predicate}"),
                            )? && could_serialize_predicate;

                            let generator = generator.into_py_any(py).map_err(
                                |_| polars_err!(ComputeError: "unable to grab reference to IO plugin generator"),
                            )?;

                            PolarsResult::Ok((generator, can_parse_predicate))
                        })
                    }?;

                    let get_batch_fn = Box::new(move |state: &StreamingExecutionState| {
                        let df = Python::attach(|py| {
                            match generator.bind(py).call_method0(intern!(py, "__next__")) {
                                Ok(out) => polars_plan::plans::python_df_to_rust(py, out).map(Some),
                                Err(err)
                                    if err.matches(py, PyStopIteration::type_object(py))? =>
                                {
                                    Ok(None)
                                },
                                Err(err) => Err(err.into()),
                            }
                        })?;

                        let Some(mut df) = df else { return Ok(None) };

                        if let Some(simple_projection) = &simple_projection {
                            df = unsafe {
                                df.select_unchecked(simple_projection.iter_names())?
                                    .with_schema(simple_projection.clone())
                            };
                        }

                        if validate_schema {
                            polars_ensure!(
                                df.schema() == &output_schema,
                                SchemaMismatch: "user provided schema: {:?} doesn't match the DataFrame schema: {:?}",
                                output_schema, df.schema()
                            );
                        }

                        // TODO: Move this to a FilterNode so that it happens in parallel. We may need
                        // to move all of the enclosing code to `lower_ir` for this.
                        if let (Some(pred), false) = (&pl_predicate, can_parse_predicate) {
                            let mask = pred.evaluate(&df, &state.in_memory_exec_state)?;
                            df = df.filter(mask.bool()?)?;
                        }

                        Ok(Some(df))
                    }) as Box<_>;

                    (PlSmallStr::from_static("io_plugin"), get_batch_fn)
                },
            };

            use polars_plan::dsl::{CastColumnsPolicy, ExtraColumnsPolicy, MissingColumnsPolicy};

            use crate::nodes::io_sources::batch::builder::BatchFnReaderBuilder;
            use crate::nodes::io_sources::batch::{BatchFnReader, GetBatchState};
            use crate::nodes::io_sources::multi_scan::components::projection::builder::ProjectionBuilder;

            let reader = BatchFnReader {
                name: name.clone(),
                // If validate_schema is false, the schema of the morsels may not match the
                // configured schema. In this case we set this to `None` and the reader will
                // retrieve the schema from the first morsel.
                output_schema: validate_schema.then(|| output_schema.clone()),
                get_batch_state: Some(GetBatchState::from(get_batch_fn)),
                execution_state: None,
                verbose: config::verbose(),
            };

            let file_reader_builder = Arc::new(BatchFnReaderBuilder {
                name,
                reader: std::sync::Mutex::new(Some(reader)),
                execution_state: Default::default(),
            }) as Arc<dyn FileReaderBuilder>;

            // Give multiscan a single scan source. (It doesn't actually read from this).
            let sources = ScanSources::Paths(Buffer::from_iter([PlRefPath::new("python-scan-0")]));
            let cloud_options = None;
            let final_output_schema = output_schema.clone();
            let output_schema_after_predicate = None;
            let file_projection_builder = ProjectionBuilder::new(output_schema, None, None, None);
            let row_index = None;
            let pre_slice = None;
            let predicate = None;
            let predicate_file_skip_applied = None;
            let hive_parts = None;
            let include_file_paths = None;
            let file_row_position = None;
            let source_metadata = SourceMetadata::default();
            let extra_columns_policy = ExtraColumnsPolicy::Raise;
            let missing_columns_policy = MissingColumnsPolicy::Raise;
            let forbid_extra_columns = None;
            let cast_columns_policy = CastColumnsPolicy::ERROR_ON_MISMATCH;
            let deletion_files = None;
            let table_statistics = None;
            let disable_morsel_split = false;
            let maintain_order = true;
            let verbose = config::verbose();
            let reader_name = file_reader_builder.reader_name()?;

            ctx.add_node_with_metrics(
                |registry| {
                    nodes::io_sources::multi_scan::MultiScan::new(
                        Arc::new(MultiScanConfig {
                            sources,
                            file_reader_builder,
                            cloud_options,
                            final_output_schema,
                            output_schema_after_predicate,
                            file_projection_builder,
                            row_index,
                            pre_slice,
                            predicate,
                            predicate_file_skip_applied,
                            hive_parts,
                            include_file_paths,
                            file_row_position,
                            source_metadata,
                            extra_columns_policy,
                            missing_columns_policy,
                            forbid_extra_columns,
                            cast_columns_policy,
                            deletion_files,
                            table_statistics,
                            // Initialized later
                            num_pipelines: RelaxedCell::new_usize(0),
                            n_readers_pre_init: RelaxedCell::new_usize(0),
                            max_concurrent_scans: RelaxedCell::new_usize(0),
                            disable_morsel_split,
                            maintain_order,
                            verbose,
                        }),
                        registry,
                        reader_name,
                    )
                },
                [],
            )
        },

        #[cfg(feature = "ewma")]
        ewm_variant @ EwmMean { input, options }
        | ewm_variant @ EwmSum { input, options }
        | ewm_variant @ EwmVar { input, options }
        | ewm_variant @ EwmStd { input, options } => {
            use nodes::ewm::EwmNode;
            use polars_compute::ewm::mean::EwmMeanState;
            use polars_compute::ewm::sum::EwmSumState;
            use polars_compute::ewm::{EwmCovState, EwmStateUpdate, EwmStdState, EwmVarState};
            use polars_core::with_match_physical_float_type;

            let input_key = to_graph_rec(input.node, ctx)?;
            let input_schema = input.output_schema(ctx.phys_sm);
            let (_, dtype) = input_schema.get_at_index(0).unwrap();

            let state: Box<dyn EwmStateUpdate + Send> = match ewm_variant {
                EwmMean { .. } => {
                    with_match_physical_float_type!(dtype, |$T| {
                        let state: EwmMeanState<$T> = EwmMeanState::new(
                            AsPrimitive::<$T>::as_(options.alpha),
                            options.adjust,
                            options.min_samples,
                            options.ignore_nulls,
                        );

                        Box::new(state)
                    })
                },
                EwmSum { .. } => {
                    with_match_physical_float_type!(dtype, |$T| {
                        let state: EwmSumState<$T> = EwmSumState::new(
                            AsPrimitive::<$T>::as_(options.alpha),
                            options.min_samples,
                            options.ignore_nulls,
                        );

                        Box::new(state)
                    })
                },
                _ => with_match_physical_float_type!(dtype, |$T| {
                    let state: EwmCovState<$T> = EwmCovState::new(
                        AsPrimitive::<$T>::as_(options.alpha),
                        options.adjust,
                        options.bias,
                        options.min_samples,
                        options.ignore_nulls,
                    );

                    match ewm_variant {
                        EwmVar { .. } => Box::new(EwmVarState::new(state)),
                        EwmStd { .. } => Box::new(EwmStdState::new(state)),
                        _ => unreachable!(),
                    }
                }),
            };

            let name = match ewm_variant {
                EwmMean { .. } => "ewm-mean",
                EwmSum { .. } => "ewm-sum",
                EwmVar { .. } => "ewm-var",
                EwmStd { .. } => "ewm-std",
                _ => unreachable!(),
            };

            let node = EwmNode::new(name, state);

            ctx.graph.add_node(node, [(input_key, input.port)])
        },
    };

    ctx.phys_to_graph.insert(phys_node_key, graph_key);
    Ok(graph_key)
}
