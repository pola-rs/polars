use std::sync::Arc;

use parking_lot::Mutex;
use polars_arrow::array::{MutableBinaryViewArray, Utf8ViewArray};
use polars_arrow::datatypes::ArrowDataType;
use polars_async::executor::ALLOW_RAYON_THREADS;
use polars_core::frame::{DataFrame, UniqueKeepStrategy};
use polars_core::prelude::{
    DataType, ExplodeOptions, IntoColumn, PlHashMap, PlHashSet, SortMultipleOptions,
};
use polars_core::scalar::Scalar;
use polars_core::schema::Schema;
use polars_core::series::Series;
use polars_core::{SchemaExtPl, config};
use polars_defs::join::{JoinType, MaintainOrderJoin};
use polars_error::{PolarsResult, polars_bail, polars_ensure};
use polars_expr::dispatch::function_expr_to_udf;
use polars_expr::hash_keys::KeyRange;
use polars_expr::state::ExecutionState;
use polars_io::external_reader::ExternalReaderBuilder;
use polars_mem_engine::create_physical_plan;
use polars_plan::constants::get_literal_name;
use polars_plan::dsl::default_values::DefaultFieldValues;
use polars_plan::dsl::deletion::DeletionFilesList;
use polars_plan::dsl::{CallbackSinkType, ExtraColumnsPolicy, FileScanIR, SinkTypeIR};
#[cfg(feature = "asof_join")]
use polars_plan::plans::asof_join_sorts_inputs;
use polars_plan::plans::expr_ir::{ExprIR, OutputName};
use polars_plan::plans::prune::prune_plan;
use polars_plan::plans::{
    AExpr, DynamicPred, FunctionIR, IR, IRAggExpr, LiteralValue, RowGroupStarts,
    column_row_group_starts, column_value_range, into_column, window_exprs_match_keys,
    write_ir_non_recursive,
};
use polars_plan::prelude::*;
use polars_utils::aliases::{PlIndexMap, PlIndexSet};
use polars_utils::arena::{Arena, Node};
use polars_utils::itertools::Itertools;
use polars_utils::pl_str::PlSmallStr;
#[cfg(feature = "python")]
use polars_utils::python_thread_pool::PyThreadPool;
#[cfg(any(feature = "parquet", feature = "csv", feature = "json"))]
use polars_utils::relaxed_cell::RelaxedCell;
use polars_utils::row_counter::RowCounter;
use polars_utils::slice_enum::Slice;
use polars_utils::unique_id::UniqueId;
use polars_utils::{IdxSize, format_pl_smallstr};
use slotmap::{DenseSlotMap, SecondaryMap};

use super::lower_expr::{build_hstack_stream, build_sort_stream};
use super::scalar_window::is_reducible_windows;
use super::{PhysNode, PhysNodeKey, PhysNodeKind, PhysStream};
#[cfg(feature = "python")]
use crate::nodes::io_sources;
use crate::nodes::io_sources::multi_scan;
use crate::nodes::io_sources::multi_scan::components::forbid_extra_columns::ForbidExtraColumns;
use crate::nodes::io_sources::multi_scan::components::projection::builder::ProjectionBuilder;
use crate::nodes::io_sources::multi_scan::reader_interface::builder::FileReaderBuilder;
use crate::nodes::recursive::{RecursiveInputs, RecursiveStep};
use crate::physical_plan::ZipBehavior;
use crate::physical_plan::lower_expr::{
    LowerExprContext, build_hstack_stream_with_ctx, build_select_stream, input_height_expr,
    lower_exprs,
};
use crate::physical_plan::lower_group_by::build_group_by_stream_with_key_ranges;
use crate::unique_column_name;
use crate::utils::late_materialized_df::LateMaterializedDataFrame;

/// Creates a new PhysStream which outputs a slice of the input stream.
pub fn build_slice_stream(
    input: PhysStream,
    slice: Slice,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
) -> PhysStream {
    let kind = if let Slice::Negative {
        offset_from_end, ..
    } = slice
    {
        PhysNodeKind::NegativeSlice {
            input,
            offset_from_end,
            length: slice.len().unwrap(),
        }
    } else {
        PhysNodeKind::StreamingSlice { input, slice }
    };
    PhysStream::first(phys_sm.insert(PhysNode::new(input.output_schema(phys_sm).clone(), kind)))
}

/// Creates a new PhysStream which filters the input stream.
pub fn build_filter_stream(
    input: PhysStream,
    predicate: ExprIR,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_props: &mut ExprProperties,
    ctx: StreamingLowerIRContext<'_>,
) -> PolarsResult<PhysStream> {
    let mut ctx = LowerExprContext {
        expr_arena,
        phys_sm,
        expr_props,
        prepare_visualization: ctx.prepare_visualization,
        sortedness: ctx.sortedness,
    };
    build_filter_stream_with_ctx(input, predicate, &mut ctx)
}

pub(crate) fn build_filter_stream_with_ctx(
    input: PhysStream,
    predicate: ExprIR,
    ctx: &mut LowerExprContext,
) -> PolarsResult<PhysStream> {
    let input_schema = input.output_schema(ctx.phys_sm).clone();

    if ctx
        .expr_props
        .is_elementwise(predicate.node(), ctx.expr_arena)
    {
        let kind = PhysNodeKind::Filter {
            input,
            predicate,
            projection: None,
        };
        return Ok(PhysStream::first(
            ctx.phys_sm.insert(PhysNode::new(input_schema, kind)),
        ));
    }

    let pred_name = unique_column_name();
    let with_pred =
        build_hstack_stream_with_ctx(input, &[predicate.with_alias(pred_name.clone())], ctx)?;

    let kind = PhysNodeKind::Filter {
        input: with_pred,
        predicate: ExprIR::from_column_name(pred_name, ctx.expr_arena),
        projection: Some((
            input_schema.iter_names_cloned().collect(),
            input_schema.len() + 1,
        )),
    };
    Ok(PhysStream::first(
        ctx.phys_sm.insert(PhysNode::new(input_schema, kind)),
    ))
}

/// Creates a new PhysStream with row index attached with the given name.
pub fn build_row_idx_stream(
    input: PhysStream,
    name: PlSmallStr,
    offset: Option<IdxSize>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
) -> PhysStream {
    let input_schema = input.output_schema(phys_sm);
    let mut output_schema = (**input_schema).clone();
    output_schema
        .insert_at_index(0, name.clone(), DataType::IDX_DTYPE)
        .unwrap();
    let kind = PhysNodeKind::WithRowIndex {
        input,
        name,
        offset,
    };
    let with_row_idx_node_key = phys_sm.insert(PhysNode::new(Arc::new(output_schema), kind));
    PhysStream::first(with_row_idx_node_key)
}

pub fn build_explode_stream(
    input: PhysStream,
    columns: Arc<[PlSmallStr]>,
    options: ExplodeOptions,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
) -> PolarsResult<PhysStream> {
    let function = FunctionIR::Explode {
        columns: columns.clone(),
        options,
        schema: Default::default(),
    };
    let output_schema = function.schema(input.output_schema(phys_sm))?.into_owned();
    let kind = PhysNodeKind::Explode {
        input,
        columns,
        options,
    };
    Ok(PhysStream::first(
        phys_sm.insert(PhysNode::new(output_schema, kind)),
    ))
}

/// Adds a row index as the last sort key, so that a top-k node (which is not stable) keeps the
/// order of equal rows. The sort itself then no longer needs to keep the order.
pub(crate) fn add_row_idx_sort_key(
    input: PhysStream,
    by_column: &mut Vec<ExprIR>,
    sort_options: &mut SortMultipleOptions,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
) -> PhysStream {
    let row_idx_name = unique_column_name();
    let stream = build_row_idx_stream(input, row_idx_name.clone(), None, phys_sm);

    let row_idx_node = expr_arena.add(AExpr::Column(row_idx_name.clone()));
    by_column.push(ExprIR::new(
        row_idx_node,
        OutputName::ColumnLhs(row_idx_name),
    ));
    sort_options.descending.push(false);
    sort_options.nulls_last.push(true);
    sort_options.maintain_order = false;
    stream
}

/// Keeps the first `k` rows in sort order, in no particular order.
pub(crate) fn build_top_k_stream(
    input: PhysStream,
    by_column: Vec<ExprIR>,
    sort_options: &SortMultipleOptions,
    k: u64,
    dyn_pred: Option<DynamicPred>,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
) -> PhysStream {
    let k_node = expr_arena.add(AExpr::Literal(LiteralValue::Scalar(Scalar::from(k))));
    let k_selector = ExprIR::from_node(k_node, expr_arena);
    let k_output_schema = Schema::from_iter([(get_literal_name(), DataType::UInt64)]);
    let k_node = phys_sm.insert(PhysNode::new(
        Arc::new(k_output_schema),
        PhysNodeKind::InputIndependentSelect {
            selectors: vec![k_selector],
        },
    ));

    PhysStream::first(phys_sm.insert(PhysNode::new(
        input.output_schema(phys_sm).clone(),
        PhysNodeKind::TopK {
            input,
            k: PhysStream::first(k_node),
            by_column,
            reverse: sort_options.descending.iter().map(|x| !x).collect(),
            nulls_last: sort_options.nulls_last.clone(),
            dyn_pred,
        },
    )))
}

#[derive(Clone, Copy)]
pub struct StreamingLowerIRContext<'a> {
    pub prepare_visualization: bool,
    pub sortedness: &'a IRPlanSorted,
    /// The working tables and caches whose values a recursive query holds in this round.
    pub recursive_inputs: Option<&'a RecursiveInputs>,
}

#[recursive::recursive]
#[allow(clippy::too_many_arguments)]
pub fn lower_ir(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    phys_to_ir: &mut SecondaryMap<PhysNodeKey, Node>,
    original_ir_len: usize,
    schema_cache: &mut PlHashMap<Node, Arc<Schema>>,
    expr_props: &mut ExprProperties,
    cache_nodes: &mut PlHashMap<UniqueId, PhysStream>,
    ctx: StreamingLowerIRContext<'_>,
    disable_morsel_split: Option<bool>,
) -> PolarsResult<PhysStream> {
    // Every key at or beyond this position was inserted by lowering `node` or one of its inputs.
    let len_before = phys_sm.len();
    let out = lower_ir_inner(
        node,
        ir_arena,
        expr_arena,
        phys_sm,
        phys_to_ir,
        original_ir_len,
        schema_cache,
        expr_props,
        cache_nodes,
        ctx,
        disable_morsel_split,
    )?;

    if node.0 < original_ir_len {
        let (keys, _) = phys_sm.as_slices();
        for &key in &keys[len_before..] {
            // If the key is already present it was already claimed by a nested `lower_ir` call,
            // so we shouldn't overwrite it.
            if !phys_to_ir.contains_key(key) {
                phys_to_ir.insert(key, node);
            }
        }
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
fn lower_ir_inner(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    phys_to_ir: &mut SecondaryMap<PhysNodeKey, Node>,
    original_ir_len: usize,
    schema_cache: &mut PlHashMap<Node, Arc<Schema>>,
    expr_props: &mut ExprProperties,
    cache_nodes: &mut PlHashMap<UniqueId, PhysStream>,
    ctx: StreamingLowerIRContext<'_>,
    mut disable_morsel_split: Option<bool>,
) -> PolarsResult<PhysStream> {
    // Helper macro to simplify recursive calls.
    macro_rules! lower_ir {
        ($input:expr) => {{
            // Disable for remaining execution graph if it wasn't explicitly set
            // by the current IR.
            disable_morsel_split.get_or_insert(false);

            lower_ir(
                $input,
                ir_arena,
                expr_arena,
                phys_sm,
                phys_to_ir,
                original_ir_len,
                schema_cache,
                expr_props,
                cache_nodes,
                ctx,
                disable_morsel_split,
            )
        }};
    }

    // Require the code below to explicitly set this to `true`
    if disable_morsel_split == Some(true) {
        disable_morsel_split.take();
    }

    let ir_node = ir_arena.get(node);
    let output_schema = IR::schema_with_cache(node, ir_arena, schema_cache);

    let node_kind = match ir_node {
        IR::SimpleProjection { input, columns } => {
            disable_morsel_split.get_or_insert(true);
            let columns = columns
                .iter_names_cloned()
                .map(|c| (c.clone(), c))
                .collect();
            let phys_input = lower_ir!(*input)?;
            PhysNodeKind::SimpleProjection {
                input: phys_input,
                columns,
            }
        },

        IR::Select { input, expr, .. } => {
            let selectors = expr.clone();

            if selectors.iter().all(|e| {
                matches!(
                    expr_arena.get(e.node()),
                    AExpr::Len | AExpr::Column(_) | AExpr::Eval { .. } | AExpr::StructField(_)
                )
            }) {
                disable_morsel_split.get_or_insert(true);
            }

            let phys_input = lower_ir!(*input)?;
            return build_select_stream(
                phys_input, &selectors, expr_arena, phys_sm, expr_props, ctx,
            );
        },

        IR::Window {
            input,
            partition_by,
            order_by,
            exprs,
            schema,
            maintain_order,
            ordered_eval,
            top_k,
        } if (!is_scalar_window(exprs, order_by.is_some(), expr_arena)
            || is_reducible_windows(
                exprs,
                &IR::schema_with_cache(*input, ir_arena, schema_cache),
                expr_arena,
            ))
            // Objects cannot be hashed or gathered by the window node.
            && !schema.iter_values().any(|dtype| dtype.contains_objects()) =>
        {
            // The node partitions and sorts on the keys of the IR, not on those of the exprs.
            debug_assert!(window_exprs_match_keys(
                exprs,
                partition_by,
                order_by.as_ref(),
                expr_arena
            ));
            let input = *input;
            let partition_by = partition_by.clone();
            let order_by = order_by.clone();
            let exprs = exprs.clone();
            let ordered_eval = *ordered_eval;
            let maintain_order = *maintain_order;
            let top_k = top_k.clone();
            let phys_input = lower_ir!(input)?;
            let scalar =
                is_reducible_windows(&exprs, phys_input.output_schema(phys_sm), expr_arena);
            PhysNodeKind::Window {
                input: phys_input,
                partition_by,
                order_by,
                exprs,
                ordered_eval,
                maintain_order,
                scalar,
                top_k,
            }
        },

        IR::HStack { input, exprs, .. } | IR::Window { input, exprs, .. } => {
            let exprs = exprs.to_vec();
            let phys_input = lower_ir!(*input)?;
            return build_hstack_stream(phys_input, &exprs, expr_arena, phys_sm, expr_props, ctx);
        },

        IR::Slice { input, slice } => {
            let slice = *slice;
            let phys_input = lower_ir!(*input)?;
            return Ok(build_slice_stream(phys_input, slice, phys_sm));
        },

        IR::Filter { input, predicate } => {
            let predicate = predicate.clone();
            let phys_input = lower_ir!(*input)?;
            return build_filter_stream(
                phys_input, predicate, expr_arena, phys_sm, expr_props, ctx,
            );
        },

        IR::DataFrameScan {
            df,
            output_schema: projection,
            schema,
            ..
        } => {
            let schema = schema.clone(); // This is initially the schema of df, but can change with the projection.
            let mut node_kind = PhysNodeKind::InMemorySource {
                df: df.clone(),
                disable_morsel_split: disable_morsel_split.unwrap_or(true),
            };

            // Do we need to apply a projection?
            if let Some(projection_schema) = projection {
                if projection_schema.len() != schema.len()
                    || projection_schema
                        .iter_names()
                        .zip(schema.iter_names())
                        .any(|(l, r)| l != r)
                {
                    let phys_input = phys_sm.insert(PhysNode::new(schema, node_kind));
                    let columns = projection_schema
                        .iter_names_cloned()
                        .map(|c| (c.clone(), c))
                        .collect();
                    node_kind = PhysNodeKind::SimpleProjection {
                        input: PhysStream::first(phys_input),
                        columns,
                    };
                }
            }

            node_kind
        },

        IR::Sink { input, payload } => match payload {
            SinkTypeIR::Memory { .. } => {
                disable_morsel_split.get_or_insert(true);
                let phys_input = lower_ir!(*input)?;
                PhysNodeKind::InMemorySink { input: phys_input }
            },
            SinkTypeIR::Callback(CallbackSinkType {
                function,
                maintain_order,
                chunk_size,
            }) => {
                disable_morsel_split.get_or_insert(true);
                let function = function.clone();
                let maintain_order = *maintain_order;
                let chunk_size = *chunk_size;
                let phys_input = lower_ir!(*input)?;
                PhysNodeKind::CallbackSink {
                    input: phys_input,
                    function,
                    maintain_order,
                    chunk_size,
                }
            },

            SinkTypeIR::File(options) => {
                // Defer to the chunk-aware morsel splitting strategy in morsel_resize_pipeline.
                // This cannot currently be done by the InMemorySource as the morsel splitting
                // is done against a configured TargetSinkMorselSize.
                disable_morsel_split.get_or_insert(true);
                let options = options.clone();
                let input = lower_ir!(*input)?;
                PhysNodeKind::FileSink { input, options }
            },

            SinkTypeIR::Partitioned(options) => {
                let options = options.clone();
                let input = lower_ir!(*input)?;
                PhysNodeKind::PartitionedSink { input, options }
            },
        },

        IR::SinkMultiple { inputs } => {
            disable_morsel_split.get_or_insert(true);
            let mut sinks = Vec::with_capacity(inputs.len());
            for input in inputs.clone() {
                let phys_node_stream = match ir_arena.get(input) {
                    IR::Sink { .. } => lower_ir!(input)?,
                    _ => lower_ir!(ir_arena.add(IR::Sink {
                        input,
                        payload: SinkTypeIR::Memory {
                            maintain_order: true
                        }
                    }))?,
                };
                sinks.push(phys_node_stream.node);
            }
            PhysNodeKind::SinkMultiple { sinks }
        },

        IR::Recursive {
            anchor,
            step,
            id,
            round_local_caches,
        } => {
            let anchor = *anchor;
            let step = *step;
            let id = *id;
            let external_cache_nodes =
                recursive_step_external_caches(step, round_local_caches.clone(), ir_arena);
            let step_plan = round_plan(step, &external_cache_nodes, ir_arena, expr_arena);
            let mut external_caches = Vec::new();
            let mut externals = Vec::new();
            for node in external_cache_nodes {
                let IR::Cache { id, .. } = ir_arena.get(node) else {
                    unreachable!()
                };
                if !external_caches.contains(id) {
                    external_caches.push(*id);
                    externals.push(node);
                }
            }

            let anchor = lower_ir!(anchor)?;
            let externals = externals
                .into_iter()
                .map(|node| lower_ir!(node))
                .collect::<PolarsResult<Vec<_>>>()?;
            PhysNodeKind::Recursive {
                anchor,
                externals,
                step: Arc::new(RecursiveStep {
                    id,
                    root: step_plan.lp_top,
                    ir_arena: step_plan.lp_arena,
                    expr_arena: step_plan.expr_arena,
                    external_caches,
                    outer_inputs: ctx.recursive_inputs.cloned().unwrap_or_default(),
                }),
            }
        },

        IR::WorkingTableScan { id, .. } => match ctx.recursive_inputs.and_then(|i| i.get(id)) {
            Some(frames) => PhysNodeKind::SpillFrameSource {
                frames: frames.clone(),
                schema: output_schema.clone(),
            },
            None => {
                polars_bail!(ComputeError: "working table read outside of its recursive query")
            },
        },

        #[cfg(feature = "merge_sorted")]
        IR::MergeSorted {
            input_left,
            input_right,
            key,
            maintain_order,
        } => {
            let input_left = *input_left;
            let input_right = *input_right;
            let key = key.clone();
            let maintain_order = *maintain_order;

            let mut phys_left = lower_ir!(input_left)?;
            let mut phys_right = lower_ir!(input_right)?;

            let left_schema = phys_left.output_schema(phys_sm);
            let right_schema = phys_right.output_schema(phys_sm);

            left_schema.ensure_is_exact_match(right_schema).unwrap();

            let key_dtypes = key
                .iter()
                .map(|k| left_schema.try_get(k.as_str()).cloned())
                .try_collect_vec()?;

            let key_name = unique_column_name();
            use polars_plan::plans::{AExprBuilder, RowEncodingVariant};

            // The merge order is decided on a single trailing key column. With a
            // single non-nested key we can use it directly, otherwise we row
            // encode all key columns into one ordered binary column so the
            // lexicographic order over all keys is respected.
            let needs_row_encode = key.len() > 1 || key_dtypes.iter().any(|dt| dt.is_nested());

            // Add the key column as the last column for both inputs.
            for s in [&mut phys_left, &mut phys_right] {
                let key_expr = if needs_row_encode {
                    let exprs = key
                        .iter()
                        .map(|k| AExprBuilder::col(k.clone(), expr_arena).expr_ir(k.clone()))
                        .collect();
                    AExprBuilder::row_encode(
                        exprs,
                        key_dtypes.clone(),
                        RowEncodingVariant::Ordered {
                            descending: None,
                            nulls_last: None,
                        },
                        false,
                        expr_arena,
                    )
                    .expr_ir(key_name.clone())
                } else {
                    AExprBuilder::col(key[0].clone(), expr_arena).expr_ir(key_name.clone())
                };

                *s = build_hstack_stream(*s, &[key_expr], expr_arena, phys_sm, expr_props, ctx)?;
            }

            PhysNodeKind::MergeSorted {
                input_left: phys_left,
                input_right: phys_right,
                maintain_order,
            }
        },

        IR::MapFunction { input, function } => {
            let function = function.clone();
            let phys_input = lower_ir!(*input)?;

            match function {
                FunctionIR::RowIndex {
                    name,
                    offset,
                    schema: _,
                } => PhysNodeKind::WithRowIndex {
                    input: phys_input,
                    name,
                    offset,
                },

                FunctionIR::Explode {
                    columns,
                    options,
                    schema: _,
                } => PhysNodeKind::Explode {
                    input: phys_input,
                    columns,
                    options,
                },

                function if function.is_streamable() => {
                    let map = Arc::new(move |df| {
                        polars_mem_engine::function_ir::evaluate_function_ir(&function, df)
                    });
                    let format_str = ctx.prepare_visualization.then(|| {
                        let mut buffer = String::new();
                        write_ir_non_recursive(
                            &mut buffer,
                            ir_arena.get(node),
                            expr_arena,
                            phys_input.output_schema(phys_sm),
                            0,
                        )
                        .unwrap();
                        buffer
                    });
                    PhysNodeKind::Map {
                        input: phys_input,
                        map,
                        format_str,
                    }
                },

                function => {
                    let format_str = ctx.prepare_visualization.then(|| {
                        let mut buffer = String::new();
                        write_ir_non_recursive(
                            &mut buffer,
                            ir_arena.get(node),
                            expr_arena,
                            phys_input.output_schema(phys_sm),
                            0,
                        )
                        .unwrap();
                        buffer
                    });

                    let non_reentrant = match &function {
                        FunctionIR::Opaque { .. } => false,
                        #[cfg(feature = "python")]
                        FunctionIR::OpaquePython { .. } => false,
                        _ => true,
                    };

                    let map = Arc::new(move |df| {
                        let _guard = RestoreGuard(ALLOW_RAYON_THREADS.replace(non_reentrant));

                        struct RestoreGuard(bool);

                        impl Drop for RestoreGuard {
                            fn drop(&mut self) {
                                ALLOW_RAYON_THREADS.set(self.0)
                            }
                        }

                        polars_mem_engine::function_ir::evaluate_function_ir(&function, df)
                    });
                    PhysNodeKind::InMemoryMap {
                        input: phys_input,
                        map,
                        format_str,
                    }
                },
            }
        },

        IR::Sort {
            input,
            by_column,
            slice,
            sort_options,
        } => {
            let slice = slice.clone();
            let mut by_column = by_column.clone();
            let mut sort_options = sort_options.clone();
            let phys_input = lower_ir!(*input)?;

            // See if we can insert a top k.
            let (mut limit, is_from_end) = match slice.as_ref().map(|(slice, _)| *slice) {
                Some(slice) if slice.is_positive() => (slice.end_position(), false),
                // The limit applies before the slice, so it does not commute with keeping the tail.
                Some(Slice::Negative {
                    offset_from_end, ..
                }) if sort_options.limit.is_none() => (Some(offset_from_end), true),
                _ => (None, false),
            };
            if let Some(l) = sort_options.limit {
                let l = l as usize;
                limit = Some(limit.map_or(l, |limit| usize::min(limit, l)));
            };
            // Such a top k keeps every row.
            let limit = limit.filter(|&l| l < IdxSize::MAX as usize);

            let mut stream = phys_input;

            if sort_options.maintain_order && limit.is_some() {
                stream = add_row_idx_sort_key(
                    stream,
                    &mut by_column,
                    &mut sort_options,
                    expr_arena,
                    phys_sm,
                );
            }

            let mut output_exprs: Vec<_> = output_schema
                .iter_names()
                .map(|name| {
                    let node = expr_arena.add(AExpr::Column(name.clone()));
                    ExprIR::new(node, OutputName::ColumnLhs(name.clone()))
                })
                .collect();
            let trans_by_column = if by_column
                .iter()
                .any(|e| !matches!(expr_arena.get(e.node()), AExpr::Column(_)))
            {
                let mut exprs = Vec::new();
                exprs.extend(output_exprs.iter().cloned());
                exprs.extend(by_column.iter().enumerate().map(|(i, expr)| {
                    expr.with_alias(format_pl_smallstr!("__POLARS_KEYCOL_{}", i))
                }));
                let trans_exprs;
                (stream, trans_exprs) =
                    lower_exprs(stream, &exprs, expr_arena, phys_sm, expr_props, ctx)?;
                output_exprs = trans_exprs[..output_exprs.len()].to_vec();
                trans_exprs[output_exprs.len()..].to_vec()
            } else {
                by_column.clone()
            };

            if let Some(limit) = limit {
                let mut top_k_options = sort_options.clone();
                if is_from_end {
                    top_k_options = top_k_options.with_order_reversed();
                    top_k_options.nulls_last.iter_mut().for_each(|x| *x = !*x);
                }
                stream = build_top_k_stream(
                    stream,
                    trans_by_column.clone(),
                    &top_k_options,
                    limit as u64,
                    slice.as_ref().and_then(|t| t.1.clone()),
                    expr_arena,
                    phys_sm,
                );
            }

            stream = build_sort_stream(
                stream,
                trans_by_column,
                slice.as_ref().map(|t| t.0),
                sort_options,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )?;

            // Remove any temporary columns we may have added.
            stream =
                build_select_stream(stream, &output_exprs, expr_arena, phys_sm, expr_props, ctx)?;

            return Ok(stream);
        },
        IR::Union { inputs, options } => {
            let options = *options;

            let inputs = inputs
                .clone() // Needed to borrow ir_arena mutably.
                .into_iter()
                .map(|input| lower_ir!(input))
                .collect::<Result<_, _>>()?;

            let kind = if options.maintain_order {
                PhysNodeKind::OrderedUnion { inputs }
            } else {
                PhysNodeKind::UnorderedUnion { inputs }
            };

            let node = phys_sm.insert(PhysNode::new(output_schema, kind));
            let mut stream = PhysStream::first(node);

            if let Some(slice) = options.slice {
                stream = build_slice_stream(stream, slice, phys_sm);
            }

            return Ok(stream);
        },

        IR::HConcat {
            inputs,
            schema: _,
            options,
        } => {
            let zip_behavior = if options.strict {
                ZipBehavior::Strict
            } else if options.broadcast_unit_length {
                ZipBehavior::Broadcast
            } else {
                ZipBehavior::NullExtend
            };
            let inputs = inputs
                .clone() // Needed to borrow ir_arena mutably.
                .into_iter()
                .map(|input| lower_ir!(input))
                .collect::<Result<_, _>>()?;
            PhysNodeKind::Zip {
                inputs,
                zip_behavior,
            }
        },

        v @ IR::Scan { .. } => {
            let IR::Scan {
                sources: scan_sources,
                file_info,
                mut hive_parts,
                output_schema: _,
                scan_type,
                predicate,
                predicate_file_skip_applied,
                unified_scan_args,
                maintain_order,
            } = v.clone()
            else {
                unreachable!();
            };

            if (scan_sources.is_empty()
                && !matches!(
                    scan_type.as_ref(),
                    FileScanIR::Anonymous { .. } | FileScanIR::ExternalReaderBuilder { .. }
                ))
                || unified_scan_args
                    .pre_slice
                    .as_ref()
                    .is_some_and(|slice| slice.is_empty())
            {
                if config::verbose() {
                    eprintln!("lower_ir: scan IR lowered as empty InMemorySource")
                }

                // If there are no sources, just provide an empty in-memory source with the right
                // schema.
                PhysNodeKind::InMemorySource {
                    df: Arc::new(DataFrame::empty_with_schema(output_schema.as_ref())),
                    disable_morsel_split: disable_morsel_split.unwrap_or(true),
                }
            } else if output_schema.is_empty()
                && let Some((physical_rows, deleted_rows)) = unified_scan_args.row_count
                && unified_scan_args.pre_slice.is_none()
                && predicate.is_none()
                && !unified_scan_args
                    .deletion_files
                    .as_ref()
                    .is_some_and(DeletionFilesList::has_equality_deletes)
            {
                // Fast-count for scan_iceberg will hit here.
                //
                // The deleted row count sums the record counts of the delete files, which
                // can exceed the physical rows when several delete files delete the same
                // rows (`fast_deletion_count` documents that the count can be off then).
                let row_counter = RowCounter::new(physical_rows, deleted_rows.min(physical_rows));
                row_counter.num_rows_idxsize()?;
                let num_rows = row_counter.num_rows()?;

                if config::verbose() {
                    eprintln!(
                        "lower_ir: scan IR lowered as 0-width InMemorySource with height {} ({:?})",
                        num_rows, row_counter
                    )
                }

                PhysNodeKind::InMemorySource {
                    df: Arc::new(DataFrame::empty_with_height(num_rows)),
                    disable_morsel_split: disable_morsel_split.unwrap_or(true),
                }
            } else if let FileScanIR::ExpandedPaths { name: _ } = &*scan_type {
                let unsupported_parameter = if unified_scan_args.pre_slice.is_some() {
                    "pre_slice"
                } else if unified_scan_args.include_file_paths.is_some() {
                    "include_file_paths"
                } else if unified_scan_args.derived_columns().next().is_some() {
                    "scan-derived columns"
                } else if unified_scan_args.row_index.is_some() {
                    "row_index"
                } else if predicate.is_some() {
                    "predicate"
                } else if hive_parts.is_some() {
                    "hive_parts"
                } else {
                    ""
                };

                polars_ensure!(
                    unsupported_parameter.is_empty(),
                    ComputeError:
                    "unsupported parameter for ExpandedPaths scan: '{unsupported_parameter}'"
                );

                assert!(output_schema.len() <= 1);

                let df = if let Some((name, dtype)) = output_schema.get_at_index(0) {
                    polars_ensure!(
                        dtype.is_string(),
                        ComputeError:
                        "non-string dtype for ExpandedPaths scan"
                    );

                    let mut builder = MutableBinaryViewArray::with_capacity(
                        scan_sources.len().wrapping_mul(
                            scan_sources
                                .first()
                                .map_or(0, |x| x.to_include_path_name().len()),
                        ),
                    );

                    for source in scan_sources.iter() {
                        builder.push_value_ignore_validity(source.to_include_path_name());
                    }

                    let array: Utf8ViewArray = builder.freeze_with_dtype(ArrowDataType::Utf8View);
                    let c = Series::from_arrow(name.clone(), Box::new(array))
                        .unwrap()
                        .into_column();

                    DataFrame::new(scan_sources.len(), vec![c]).unwrap()
                } else {
                    DataFrame::empty_with_height(scan_sources.len())
                };

                PhysNodeKind::InMemorySource {
                    df: Arc::new(df),
                    disable_morsel_split: disable_morsel_split.unwrap_or(true),
                }
            } else {
                let file_reader_builder: Arc<dyn FileReaderBuilder> = match &*scan_type {
                    #[cfg(feature = "parquet")]
                    FileScanIR::Parquet {
                        options,
                        // The streaming reader reads per-file footers at scan
                        // time; it only takes source 0's footer as its
                        // initial hint.
                        metadata_per_source,
                        bytes_per_source,
                    } => {
                        // With a column mapping, the fields to read are resolved per file from
                        // the mapped projection instead.
                        let unmapped = unified_scan_args.column_mapping.is_none();
                        let prune_to_scan_schema = unmapped
                            && unified_scan_args.cast_columns_policy.extra_struct_fields
                                == polars_plan::dsl::ExtraColumnsPolicy::Ignore;
                        Arc::new(
                            crate::nodes::io_sources::parquet::builder::ParquetReaderBuilder {
                                options: Arc::new(options.clone()),
                                field_selection: unified_scan_args
                                    .field_selection
                                    .clone()
                                    .filter(|_| unmapped),
                                scan_schema: ((unified_scan_args.field_selection.is_some()
                                    && unmapped)
                                    || prune_to_scan_schema)
                                    .then(|| file_info.schema.clone()),
                                prune_to_scan_schema,
                                first_metadata: metadata_per_source.first_metadata().cloned(),
                                bytes_per_source: bytes_per_source.clone(),
                                pipeline_budget: std::sync::OnceLock::new(),
                                shared_prefetch_wait_group_slot: Default::default(),
                                scan_passes: Default::default(),
                                file_read_context: std::sync::OnceLock::new(),
                                io_metrics: std::sync::OnceLock::new(),
                                task_metrics: std::sync::OnceLock::new(),
                            },
                        ) as _
                    },

                    #[cfg(feature = "ipc")]
                    FileScanIR::Ipc {
                        options,
                        metadata: first_metadata,
                        footer_read_size,
                    } => Arc::new(crate::nodes::io_sources::ipc::builder::IpcReaderBuilder {
                        options: Arc::new(options.clone()),
                        footer_read_size: *footer_read_size,
                        field_selection: unified_scan_args.field_selection.clone(),
                        scan_schema: unified_scan_args
                            .field_selection
                            .is_some()
                            .then(|| file_info.schema.clone()),
                        first_metadata: first_metadata.clone(),
                        pipeline_budget: std::sync::OnceLock::new(),
                        shared_prefetch_wait_group_slot: Default::default(),
                        io_metrics: std::sync::OnceLock::new(),
                        task_metrics: std::sync::OnceLock::new(),
                    }) as _,

                    #[cfg(feature = "csv")]
                    FileScanIR::Csv { options } => {
                        Arc::new(crate::nodes::io_sources::csv::builder::CsvReaderBuilder {
                            options: options.clone(),
                            prefetch_limit: RelaxedCell::new_usize(0),
                            prefetch_semaphore: std::sync::OnceLock::new(),
                            shared_prefetch_wait_group_slot: Default::default(),
                            progressive_carry: Default::default(),
                            file_read_context: std::sync::OnceLock::new(),
                            io_metrics: std::sync::OnceLock::new(),
                            task_metrics: std::sync::OnceLock::new(),
                        }) as _
                    },
                    #[cfg(feature = "json")]
                    FileScanIR::NDJson { options } => Arc::new(
                        crate::nodes::io_sources::ndjson::builder::NDJsonReaderBuilder {
                            options: Arc::new(options.clone()),
                            file_schema: {
                                // The IR schema also holds the row index and file path columns.
                                let mut schema = file_info.schema.as_ref().clone();
                                let row_index = unified_scan_args.row_index.as_ref();
                                (row_index.map(|ri| &ri.name).into_iter())
                                    .chain(&unified_scan_args.include_file_paths)
                                    .for_each(|name| _ = schema.shift_remove(name));
                                Arc::new(schema)
                            },
                            extra_columns_policy: unified_scan_args.extra_columns_policy,
                            prefetch_limit: RelaxedCell::new_usize(0),
                            prefetch_semaphore: std::sync::OnceLock::new(),
                            shared_prefetch_wait_group_slot: Default::default(),
                            progressive_carry: Default::default(),
                            io_metrics: std::sync::OnceLock::new(),
                            task_metrics: std::sync::OnceLock::new(),
                        },
                    ) as _,
                    #[cfg(feature = "python")]
                    FileScanIR::Dataset {
                        dataset: _,
                        cached_ir,
                    } => {
                        use crate::physical_plan::io::python_dataset::python_dataset_scan_to_reader_builder;
                        let guard = cached_ir.lock().unwrap();

                        let expanded_scan = guard
                            .as_ref()
                            .expect("python dataset should be resolved")
                            .python_scan()
                            .expect("should be python scan");

                        python_dataset_scan_to_reader_builder(expanded_scan)
                    },
                    #[cfg(not(feature = "python"))]
                    FileScanIR::Dataset { .. } => {
                        polars_bail!(ComputeError: "dataset scan was not expanded")
                    },

                    #[cfg(feature = "scan_lines")]
                    FileScanIR::Lines { name: _ } => {
                        Arc::new(crate::nodes::io_sources::lines::LineReaderBuilder {
                            prefetch_limit: RelaxedCell::new_usize(0),
                            prefetch_semaphore: std::sync::OnceLock::new(),
                            shared_prefetch_wait_group_slot: Default::default(),
                            progressive_carry: Default::default(),
                            io_metrics: std::sync::OnceLock::new(),
                            task_metrics: std::sync::OnceLock::new(),
                            file_read_context: std::sync::OnceLock::new(),
                        }) as _
                    },

                    FileScanIR::ExpandedPaths { name: _ } => unreachable!(),

                    FileScanIR::ExternalReaderBuilder { external } => match external {
                        #[cfg(feature = "python")]
                        ExternalReaderBuilder::Python(builder) => {
                            use pyo3::types::PyDict;

                            let py_multi_scan_context = polars_utils::python_stack::attach(|py| {
                                Arc::new(PyDict::new(py).unbind())
                            });

                            Arc::new(io_sources::external_python::PythonFileReaderBuilder::new(
                                builder.clone(),
                                Arc::new(PyThreadPool::new_unbounded()),
                                py_multi_scan_context,
                            )) as _
                        },
                        #[cfg(feature = "io_plugin_ffi")]
                        ExternalReaderBuilder::Ffi(builder) => Arc::new(
                            io_sources::external_ffi::FfiFileReaderBuilder::new(builder.clone())?,
                        ) as _,
                        ExternalReaderBuilder::Rust(()) => unimplemented!(),
                    },

                    FileScanIR::Anonymous { .. } => {
                        return lower_subtree_to_inmem_engine(
                            node,
                            output_schema,
                            ir_arena,
                            expr_arena,
                            phys_sm,
                            ctx,
                        );
                    },
                };

                {
                    let cloud_options = unified_scan_args.cloud_options.clone().map(Arc::new);
                    let file_schema = file_info.schema;

                    let derived_columns: Vec<&str> = unified_scan_args
                        .unread_derived_columns()
                        .map(|name| name.as_str())
                        .collect();
                    let (projected_schema, file_schema) =
                        multi_scan::functions::resolve_projections::resolve_projections(
                            &output_schema,
                            &file_schema,
                            unified_scan_args.field_selection.as_deref(),
                            &mut hive_parts,
                            unified_scan_args
                                .row_index
                                .as_ref()
                                .map(|ri| ri.name.as_str()),
                            unified_scan_args
                                .include_file_paths
                                .as_ref()
                                .map(|x| x.as_str()),
                            &derived_columns,
                        );

                    let file_projection_builder = ProjectionBuilder::new(
                        projected_schema,
                        unified_scan_args.column_mapping.as_ref(),
                        unified_scan_args
                            .default_values
                            .filter(|DefaultFieldValues::Iceberg(v)| !v.is_empty())
                            .map(|DefaultFieldValues::Iceberg(v)| v),
                        unified_scan_args.field_selection.as_deref(),
                    );

                    // TODO: We ignore the parameter for some scan types to maintain old behavior,
                    // as they currently don't expose an API for it to be configured.
                    let extra_columns_policy = match &*scan_type {
                        #[cfg(feature = "parquet")]
                        FileScanIR::Parquet { .. } => unified_scan_args.extra_columns_policy,
                        #[cfg(feature = "csv")]
                        FileScanIR::Csv { .. } => unified_scan_args.extra_columns_policy,
                        #[cfg(feature = "json")]
                        FileScanIR::NDJson { .. } => unified_scan_args.extra_columns_policy,

                        _ => {
                            if unified_scan_args.projection.is_some() {
                                ExtraColumnsPolicy::Ignore
                            } else {
                                ExtraColumnsPolicy::Raise
                            }
                        },
                    };

                    let forbid_extra_columns = ForbidExtraColumns::opt_new(
                        &extra_columns_policy,
                        &file_schema,
                        unified_scan_args.column_mapping.as_ref(),
                    );

                    let pre_slice = unified_scan_args.pre_slice;
                    let disable_morsel_split = disable_morsel_split.unwrap_or(true);

                    // Set to None if empty for performance.
                    let deletion_files = unified_scan_args
                        .deletion_files
                        .and_then(|files| DeletionFilesList::filter_empty(Some(files)));

                    let bytes_per_source = match &*scan_type {
                        #[cfg(feature = "parquet")]
                        FileScanIR::Parquet {
                            bytes_per_source, ..
                        } => bytes_per_source.clone(),
                        _ => None,
                    };

                    let mut multi_scan_node = PhysNodeKind::MultiScan {
                        scan_sources,
                        bytes_per_source,
                        file_reader_builder,
                        cloud_options,
                        file_projection_builder,
                        output_schema: output_schema.clone(),
                        output_schema_after_predicate: None,
                        row_index: None,
                        pre_slice,
                        predicate,
                        predicate_file_skip_applied,
                        hive_parts,
                        cast_columns_policy: unified_scan_args.cast_columns_policy,
                        extra_columns_policy: unified_scan_args.extra_columns_policy,
                        missing_columns_policy: unified_scan_args.missing_columns_policy,
                        forbid_extra_columns,
                        include_file_paths: unified_scan_args.include_file_paths,
                        file_row_position: unified_scan_args.file_row_position,
                        source_metadata: Box::new(unified_scan_args.source_metadata),
                        deletion_files,
                        table_statistics: unified_scan_args.table_statistics,
                        file_schema,
                        disable_morsel_split,
                        maintain_order,
                    };

                    let PhysNodeKind::MultiScan {
                        output_schema: multi_scan_output_schema,
                        row_index: row_index_to_multiscan,
                        pre_slice: pre_slice_to_multiscan,
                        predicate: predicate_to_multiscan,
                        maintain_order: maintain_order_to_multiscan,
                        ..
                    } = &mut multi_scan_node
                    else {
                        unreachable!()
                    };

                    let mut row_index_post = unified_scan_args.row_index;

                    // * If a predicate was pushed then we always push row index
                    if predicate_to_multiscan.is_some()
                        || matches!(pre_slice_to_multiscan, Some(Slice::Negative { .. }))
                    {
                        *row_index_to_multiscan = row_index_post.take();
                    }

                    // The row index node below needs the scan order.
                    *maintain_order_to_multiscan |= row_index_post.is_some();

                    // Projection pushdown should not have changed the row-index column position.
                    if let Some(ri) = row_index_post.as_ref() {
                        debug_assert_eq!(multi_scan_output_schema.index_of(&ri.name).unwrap(), 0);
                        // Row index is not inserted by the multiscan itself; remove it from the
                        // multiscan schema (it will be added back by the WithRowIndex node below).
                        Arc::make_mut(multi_scan_output_schema).shift_remove_index(0);
                    }

                    // If we have no predicate and no slice or positive slice, we can reorder the row index to after
                    // the slice by adjusting the offset. This can remove a serial synchronization step in multiscan
                    // and allow the reader to still skip rows.
                    if let Some(row_index) = row_index_post.as_mut() {
                        let positive_offset =
                            pre_slice_to_multiscan.map_or(0, |s| s.positive_offset());
                        row_index.offset = row_index.offset.saturating_add(
                            IdxSize::try_from(positive_offset).unwrap_or(IdxSize::MAX),
                        );
                    }

                    let mut stream = {
                        let node_key = phys_sm.insert(PhysNode::new(
                            multi_scan_output_schema.clone(),
                            multi_scan_node,
                        ));
                        PhysStream::first(node_key)
                    };

                    if let Some(ri) = row_index_post {
                        let node = PhysNodeKind::WithRowIndex {
                            input: stream,
                            name: ri.name,
                            offset: Some(ri.offset),
                        };

                        let node_key = phys_sm.insert(PhysNode::new(output_schema.clone(), node));

                        stream = PhysStream::first(node_key);
                    }
                    return Ok(stream);
                }
            }
        },

        #[cfg(feature = "python")]
        IR::PythonScan { options } => PhysNodeKind::PythonScan {
            options: options.clone(),
        },
        IR::Cache { input, id } => {
            let id = *id;
            if let Some(cached) = cache_nodes.get(&id) {
                return Ok(*cached);
            }

            let phys_input = lower_ir!(*input)?;
            cache_nodes.insert(id, phys_input);
            return Ok(phys_input);
        },

        IR::GroupBy {
            input,
            keys,
            aggs,
            schema: output_schema,
            apply,
            maintain_order,
            options,
        } => {
            let input = *input;
            let keys = keys.clone();
            let aggs = aggs.clone();
            let output_schema = output_schema.clone();
            let apply = apply.clone();
            let maintain_order = *maintain_order;
            let options = options.clone();
            let key_ranges = key_value_ranges(input, &keys, ir_arena, expr_arena);
            let clusters = key_clusters(input, &keys, &aggs, ir_arena, expr_arena)
                .filter(|_| !maintain_order && options.slice.is_none());
            if clusters.is_some() {
                keep_scan_order(input, ir_arena);
            }

            let phys_input = lower_ir!(input)?;

            let input_schema = phys_input.output_schema(phys_sm);
            let are_keys_sorted = ctx
                .sortedness
                .are_keys_sorted_any(input, &keys, expr_arena, input_schema)
                .is_some();

            return build_group_by_stream_with_key_ranges(
                phys_input,
                &keys,
                &aggs,
                output_schema,
                maintain_order,
                options,
                apply,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
                are_keys_sorted,
                &key_ranges,
                clusters,
            );
        },
        IR::Join {
            input_left,
            input_right,
            schema: _,
            options,
        } => {
            #[cfg(feature = "iejoin")]
            const RANGE_JOIN_PREFER_DESCENDING: bool = false;

            options.ensure_executable()?;

            #[allow(unused_mut)]
            let (mut input_left, mut input_right) = (*input_left, *input_right);
            let input_left_schema = IR::schema_with_cache(input_left, ir_arena, schema_cache);
            let input_right_schema = IR::schema_with_cache(input_right, ir_arena, schema_cache);
            let (left_on, right_on) = options.options.key_vecs();
            // Both sides are packed with one layout, so a range must hold the keys of both.
            let key_ranges: Vec<_> = key_value_ranges(input_left, &left_on, ir_arena, expr_arena)
                .into_iter()
                .zip(key_value_ranges(
                    input_right,
                    &right_on,
                    ir_arena,
                    expr_arena,
                ))
                .map(|(l, r)| {
                    let ((l_min, l_max), (r_min, r_max)) = (l?, r?);
                    Some((l_min.min(r_min), l_max.max(r_max)))
                })
                .collect();
            let get_expr_name = |e: &ExprIR| e.output_name().clone();
            let left_on_names = left_on.iter().map(get_expr_name).collect_vec();
            let right_on_names = right_on.iter().map(get_expr_name).collect_vec();
            let mut tmp_left_col_names: Vec<Option<PlSmallStr>> = Vec::new();
            let mut tmp_right_col_names: Vec<Option<PlSmallStr>> = Vec::new();
            #[allow(unused_mut)]
            let mut args = options.args.clone();
            let runtime_filters = options.runtime_filters.clone();
            let estimated_rows = options.estimated_rows;
            let options = options.options.clone();
            // Only the hash equi join evaluates a fused predicate natively; other strategies get
            // a `Filter` on top, and the in-memory fallback applies it from `options`.
            let mut fused_predicate = options.fused_predicate().cloned();
            #[cfg(feature = "asof_join")]
            let asof_options = || match args.how {
                JoinType::AsOf(ref asof_options) => asof_options,
                _ => unreachable!(),
            };

            #[cfg(feature = "iejoin")]
            let mut range_point_descending = None;
            #[cfg(feature = "iejoin")]
            if args.how.is_range() {
                use crate::nodes::joins::range_join;

                // Check this before adding the key columns, the new nodes have no known sortedness.
                let left_is_point = range_join::left_is_point(&left_on, &right_on, &args);
                range_point_descending = if left_is_point {
                    ctx.sortedness.is_expr_sorted(
                        input_left,
                        &left_on[0],
                        expr_arena,
                        &input_left_schema,
                    )
                } else {
                    ctx.sortedness.is_expr_sorted(
                        input_right,
                        &right_on[0],
                        expr_arena,
                        &input_right_schema,
                    )
                }
                .and_then(|s| s.descending);

                let key_expr_is_trivial = |c: &ExprIR, ea: &mut Arena<AExpr>| {
                    matches!(ea.get(c.node()), AExpr::Column(_))
                };

                // If the key column is not trivial, evaluate it and append it to the dataframe
                for (input, on, tmp_col_names) in [
                    (&mut input_left, &left_on, &mut tmp_left_col_names),
                    (&mut input_right, &right_on, &mut tmp_right_col_names),
                ] {
                    let mut hstack_exprs: Vec<ExprIR> = Vec::new();
                    let mut hstack_schema =
                        (*IR::schema_with_cache(*input, ir_arena, schema_cache)).clone();
                    for on_expr in on.iter() {
                        if key_expr_is_trivial(on_expr, expr_arena) {
                            tmp_col_names.push(None);
                        } else {
                            let tmp_name = unique_column_name();
                            tmp_col_names.push(Some(tmp_name.clone()));
                            let dtype = on_expr
                                .dtype(&hstack_schema, expr_arena)?
                                .clone()
                                .materialize_unknown(false)?;
                            hstack_schema.with_column(tmp_name.clone(), dtype);
                            hstack_exprs.push(on_expr.with_alias(tmp_name));
                        }
                    }
                    if !hstack_exprs.is_empty() {
                        *input = ir_arena.add(IR::HStack {
                            input: *input,
                            exprs: hstack_exprs,
                            schema: hstack_schema.into(),
                            options: ProjectionOptions::default(),
                        })
                    }
                }

                // The streaming range join node needs its point side to be sorted
                if range_point_descending.is_none() {
                    let (input, on) = if left_is_point {
                        (&mut input_left, &left_on[0])
                    } else {
                        (&mut input_right, &right_on[0])
                    };
                    *input = ir_arena.add(IR::Sort {
                        input: *input,
                        by_column: vec![on.clone()],
                        slice: None,
                        sort_options: SortMultipleOptions::default()
                            .with_order_descending(RANGE_JOIN_PREFER_DESCENDING),
                    });
                }
            }

            let phys_left = lower_ir!(input_left)?;
            let phys_right = lower_ir!(input_right)?;

            let left_on_sorted = ctx.sortedness.are_keys_sorted_any(
                input_left,
                &left_on,
                expr_arena,
                &input_left_schema,
            );
            let right_on_sorted = ctx.sortedness.are_keys_sorted_any(
                input_right,
                &right_on,
                expr_arena,
                &input_right_schema,
            );
            let join_keys_sorted_together =
                Option::zip(left_on_sorted.as_ref(), right_on_sorted.as_ref())
                    .is_some_and(|(ls, rs)| ls == rs);
            let mut key_descending = left_on_sorted
                .as_ref()
                .and_then(|v| v.first())
                .and_then(|s| s.descending);
            let key_nulls_last = left_on_sorted
                .as_ref()
                .and_then(|v| v.first())
                .and_then(|s| s.nulls_last);
            // Only the hash join evaluates the fused predicate of an outer join.
            let use_streaming_merge_join = args.how.is_equi()
                && join_keys_sorted_together
                && key_descending.is_some()
                && key_nulls_last.is_some()
                && (fused_predicate.is_none() || args.how.is_inner());

            #[cfg(feature = "asof_join")]
            let (mut by_descending, mut by_nulls_last) = (Default::default(), Default::default());
            #[cfg(feature = "asof_join")]
            let use_streaming_asof_join = 'use_asof_join: {
                if !args.how.is_asof() {
                    break 'use_asof_join false;
                }
                let (Some(left_by), Some(right_by)) =
                    (&asof_options().left_by, &asof_options().right_by)
                else {
                    break 'use_asof_join true;
                };
                let col = |by: &PlSmallStr, ea: &mut Arena<AExpr>| {
                    AExprBuilder::col(by.clone(), ea).expr_ir_retain_name(ea)
                };
                let mut by_sorted = |by: &Vec<_>, input, input_schema| {
                    let by_expr = by.iter().map(|s| col(s, expr_arena)).collect_vec();
                    ctx.sortedness
                        .are_keys_sorted_any(input, &by_expr, expr_arena, input_schema)
                };
                let left_by_sorted = by_sorted(left_by, input_left, &input_left_schema);
                let right_by_sorted = by_sorted(right_by, input_right, &input_right_schema);
                let use_streaming_asof_join = match (&left_by_sorted, &right_by_sorted) {
                    (Some(lbs), Some(rbs)) => lbs == rbs,
                    _ => break 'use_asof_join false,
                };
                by_descending = left_by_sorted
                    .as_ref()
                    .map(|v| v.iter().map(|s| s.descending.unwrap()).collect_vec());
                by_nulls_last = left_by_sorted
                    .as_ref()
                    .map(|v| v.iter().map(|s| s.nulls_last.unwrap()).collect_vec());
                use_streaming_asof_join
            };
            #[cfg(feature = "asof_join")]
            let sort_asof_inputs = args.how.is_asof()
                && !use_streaming_asof_join
                && asof_join_sorts_inputs(
                    input_left,
                    input_right,
                    &left_on_names[0],
                    &right_on_names[0],
                    &args,
                    false,
                    ir_arena,
                    expr_arena,
                );
            #[cfg(feature = "asof_join")]
            if sort_asof_inputs {
                let n_by = asof_options().left_by.as_ref().unwrap().len();
                by_descending = Some(vec![false; n_by]);
                by_nulls_last = Some(vec![false; n_by]);
            }
            #[cfg(feature = "asof_join")]
            let use_streaming_asof_join = use_streaming_asof_join || sort_asof_inputs;
            #[cfg(not(feature = "asof_join"))]
            let use_streaming_asof_join = false;

            // A non-equality match condition is native to the range-join node, and to the
            // equi join as a fused predicate; anything else falls back to the in-memory engine.
            let match_condition_supported =
                options.is_pure_equi() || options.has_fused_predicate() || args.how.is_range();

            if (args.how.is_equi()
                || args.how.is_semi_anti()
                || args.how.is_cross()
                || use_streaming_asof_join
                || args.how.is_range())
                && match_condition_supported
                && !args.validation.needs_checks()
            {
                // When lowering the expressions for the keys we need to ensure we keep around the
                // payload columns, otherwise the input nodes can get replaced by input-independent
                // nodes since the lowering code does not see we access any non-literal expressions.
                // So we add dummy expressions before lowering and remove them afterwards. An input
                // without columns gets an expression that keeps its height.
                let mut augment_keys = |on: &Vec<ExprIR>, input: PhysStream| {
                    let mut aug_on = on.clone();
                    let input_schema = input.output_schema(phys_sm);
                    for name in input_schema.iter_names() {
                        let col_expr = expr_arena.add(AExpr::Column(name.clone()));
                        aug_on.push(ExprIR::new(col_expr, OutputName::ColumnLhs(name.clone())));
                    }
                    if input_schema.is_empty() {
                        let height = input_height_expr(input_schema, expr_arena);
                        aug_on.push(ExprIR::new(height, OutputName::Alias(unique_column_name())));
                    }
                    aug_on
                };
                let aug_left_on = augment_keys(&left_on, phys_left);
                let aug_right_on = augment_keys(&right_on, phys_right);

                let (mut trans_input_left, mut trans_left_on) = lower_exprs(
                    phys_left,
                    &aug_left_on,
                    expr_arena,
                    phys_sm,
                    expr_props,
                    ctx,
                )?;
                let (mut trans_input_right, mut trans_right_on) = lower_exprs(
                    phys_right,
                    &aug_right_on,
                    expr_arena,
                    phys_sm,
                    expr_props,
                    ctx,
                )?;

                trans_left_on.drain(left_on.len()..);
                trans_right_on.drain(right_on.len()..);

                let mut key_is_row_encoded = false;
                if use_streaming_merge_join || use_streaming_asof_join {
                    let (tmp_left_key_col, tmp_right_key_col, right_is_row_encoded);
                    (
                        trans_input_left,
                        trans_left_on,
                        tmp_left_key_col,
                        key_is_row_encoded,
                    ) = append_sorted_key_column(
                        trans_input_left,
                        trans_left_on,
                        left_on_sorted.as_ref(),
                        !args.nulls_equal,
                        expr_arena,
                        phys_sm,
                        expr_props,
                        ctx,
                    )?;
                    (
                        trans_input_right,
                        trans_right_on,
                        tmp_right_key_col,
                        right_is_row_encoded,
                    ) = append_sorted_key_column(
                        trans_input_right,
                        trans_right_on,
                        right_on_sorted.as_ref(),
                        !args.nulls_equal,
                        expr_arena,
                        phys_sm,
                        expr_props,
                        ctx,
                    )?;
                    debug_assert_eq!(key_is_row_encoded, right_is_row_encoded);
                    tmp_left_col_names.push(tmp_left_key_col);
                    tmp_right_col_names.push(tmp_right_key_col);
                }

                #[cfg(feature = "asof_join")]
                let mut asof_row_idx = None;
                #[cfg(feature = "asof_join")]
                if sort_asof_inputs {
                    // The slice is on the left rows in input order.
                    if let Some(slice) = args.slice.take() {
                        trans_input_left = build_slice_stream(trans_input_left, slice, phys_sm);
                    }
                    if args.maintain_order != MaintainOrderJoin::None {
                        let name = unique_column_name();
                        trans_input_left =
                            build_row_idx_stream(trans_input_left, name.clone(), None, phys_sm);
                        asof_row_idx = Some(name);
                    }
                    let JoinType::AsOf(asof_options) = &mut args.how else {
                        unreachable!()
                    };
                    asof_options.check_sortedness = false;

                    let left_key = tmp_left_col_names[0].as_ref().unwrap_or(&left_on_names[0]);
                    let right_key = tmp_right_col_names[0]
                        .as_ref()
                        .unwrap_or(&right_on_names[0]);
                    let mut sort_input = |input, by: &Option<Vec<_>>, key, maintain_order| {
                        let columns = by
                            .iter()
                            .flatten()
                            .chain([key])
                            .map(|name: &PlSmallStr| {
                                AExprBuilder::col(name.clone(), expr_arena).expr_ir(name.clone())
                            })
                            .collect_vec();
                        let sort_options = SortMultipleOptions::default()
                            .with_order_descending_multi(vec![false; columns.len()])
                            .with_nulls_last_multi(vec![false; columns.len()])
                            .with_maintain_order(maintain_order);
                        build_sort_stream(
                            input,
                            columns,
                            None,
                            sort_options,
                            expr_arena,
                            phys_sm,
                            expr_props,
                            ctx,
                        )
                    };
                    trans_input_left =
                        sort_input(trans_input_left, &asof_options.left_by, left_key, false)?;
                    // The order of right rows with equal keys decides which one matches.
                    trans_input_right =
                        sort_input(trans_input_right, &asof_options.right_by, right_key, true)?;
                }

                let node = match () {
                    _ if use_streaming_merge_join => {
                        // A row-encoded key sorts ascending.
                        if key_is_row_encoded {
                            key_descending = Some(false);
                        }
                        // Only a multi-column key is read past its validity.
                        let is_multi_column_key = left_on_names.len() > 1;
                        phys_sm.insert(PhysNode::new(
                            output_schema,
                            PhysNodeKind::MergeJoin {
                                input_left: trans_input_left,
                                input_right: trans_input_right,
                                left_on: left_on_names,
                                right_on: right_on_names,
                                tmp_left_key_col: tmp_left_col_names.pop().unwrap(),
                                tmp_right_key_col: tmp_right_col_names.pop().unwrap(),
                                keys_row_encoded: is_multi_column_key,
                                descending: key_descending.unwrap(),
                                nulls_last: key_nulls_last.unwrap(),
                                args: args.clone(),
                                pre_drop_schema: None,
                            },
                        ))
                    },
                    #[cfg(feature = "iejoin")]
                    _ if args.how.is_range() => {
                        let JoinTypeOptionsIR::Range {
                            ie_options: range_options,
                            ..
                        } = options
                        else {
                            unreachable!()
                        };

                        // If the join key is not sorted, then we added a Sort IR node to sort it
                        let descending =
                            range_point_descending.unwrap_or(RANGE_JOIN_PREFER_DESCENDING);
                        phys_sm.insert(PhysNode::new(
                            output_schema,
                            PhysNodeKind::RangeJoin {
                                input_left: trans_input_left,
                                input_right: trans_input_right,
                                left_on: left_on_names,
                                right_on: right_on_names,
                                tmp_left_key_cols: tmp_left_col_names,
                                tmp_right_key_cols: tmp_right_col_names,
                                descending,
                                args: args.clone(),
                                options: range_options,
                                pre_drop_schema: None,
                            },
                        ))
                    },
                    #[cfg(feature = "asof_join")]
                    _ if use_streaming_asof_join => {
                        assert!(left_on_names.len() == 1 && right_on_names.len() == 1);
                        let tmp_right_key_col = tmp_right_col_names.pop().unwrap();
                        // Right rows with a null key never match, and the binary searches in
                        // the node rely on a key without nulls.
                        let right_key = tmp_right_key_col
                            .clone()
                            .unwrap_or_else(|| right_on_names[0].clone());
                        let predicate = AExprBuilder::col(right_key, expr_arena)
                            .is_not_null(expr_arena)
                            .expr_ir_unnamed();
                        let input_right = build_filter_stream(
                            trans_input_right,
                            predicate,
                            expr_arena,
                            phys_sm,
                            expr_props,
                            ctx,
                        )?;
                        let mut join_schema = output_schema.clone();
                        if let Some(name) = &asof_row_idx {
                            Arc::make_mut(&mut join_schema).insert_at_index(
                                0,
                                name.clone(),
                                DataType::IDX_DTYPE,
                            )?;
                        }
                        phys_sm.insert(PhysNode::new(
                            join_schema,
                            PhysNodeKind::AsOfJoin {
                                input_left: trans_input_left,
                                input_right,
                                left_on: left_on_names[0].clone(),
                                right_on: right_on_names[0].clone(),
                                tmp_left_key_col: tmp_left_col_names.pop().unwrap(),
                                tmp_right_key_col,
                                by_descending,
                                by_nulls_last,
                                args: args.clone(),
                                pre_drop_schema: None,
                            },
                        ))
                    },
                    #[cfg(feature = "semi_anti_join")]
                    _ if args.how.is_semi_anti() => phys_sm.insert(PhysNode::new(
                        output_schema,
                        PhysNodeKind::SemiAntiJoin {
                            input_left: trans_input_left,
                            input_right: trans_input_right,
                            left_on: trans_left_on,
                            right_on: trans_right_on,
                            args: args.clone(),
                            output_bool: false,
                            runtime_filters: runtime_filters.clone(),
                            estimated_rows,
                            key_ranges: key_ranges.clone(),
                            pre_drop_schema: None,
                        },
                    )),
                    _ if args.how.is_equi() => {
                        // Only the unordered probe evaluates a fused predicate in bulk.
                        let native = match args.maintain_order {
                            MaintainOrderJoin::None => fused_predicate.take(),
                            _ => None,
                        };
                        phys_sm.insert(PhysNode::new(
                            output_schema,
                            PhysNodeKind::EquiJoin {
                                input_left: trans_input_left,
                                input_right: trans_input_right,
                                left_on: trans_left_on,
                                right_on: trans_right_on,
                                args: args.clone(),
                                fused_predicate: native,
                                runtime_filters: runtime_filters.clone(),
                                estimated_rows,
                                key_ranges: key_ranges.clone(),
                                pre_drop_schema: None,
                            },
                        ))
                    },
                    _ if args.how.is_cross() => phys_sm.insert(PhysNode::new(
                        output_schema,
                        PhysNodeKind::CrossJoin {
                            input_left: phys_left,
                            input_right: phys_right,
                            args: args.clone(),
                            fused_predicate: None,
                        },
                    )),
                    _ => unreachable!(),
                };
                let mut stream = PhysStream::first(node);
                #[cfg(feature = "asof_join")]
                if let Some(name) = asof_row_idx {
                    let row_idx = AExprBuilder::col(name.clone(), expr_arena).expr_ir(name.clone());
                    stream = build_sort_stream(
                        stream,
                        vec![row_idx],
                        None,
                        SortMultipleOptions::default(),
                        expr_arena,
                        phys_sm,
                        expr_props,
                        ctx,
                    )?;
                    let exprs = stream
                        .output_schema(phys_sm)
                        .iter_names()
                        .filter(|output_name| **output_name != name)
                        .map(|name| {
                            AExprBuilder::col(name.clone(), expr_arena).expr_ir(name.clone())
                        })
                        .collect_vec();
                    stream =
                        build_select_stream(stream, &exprs, expr_arena, phys_sm, expr_props, ctx)?;
                }
                // Anything the join did not take over is applied as a filter instead.
                if let Some(fused_predicate) = fused_predicate {
                    // A fused predicate join never carries a slice, and a filter after the
                    // join would drop the unmatched rows of an outer join.
                    debug_assert!(args.slice.is_none() && args.how.is_inner());
                    stream = build_filter_stream(
                        stream,
                        fused_predicate,
                        expr_arena,
                        phys_sm,
                        expr_props,
                        ctx,
                    )?;
                }
                if let Some(slice) = args.slice {
                    stream = build_slice_stream(stream, slice, phys_sm);
                }
                return Ok(stream);
            } else {
                PhysNodeKind::InMemoryJoin {
                    input_left: phys_left,
                    input_right: phys_right,
                    args,
                    options,
                }
            }
        },

        IR::Gather {
            input,
            idxs,
            null_on_oob,
        } => {
            let input = *input;
            let idxs = *idxs;
            let null_on_oob = *null_on_oob;
            let phys_input = lower_ir!(input)?;
            let phys_idxs = lower_ir!(idxs)?;
            PhysNodeKind::Gather {
                input: phys_input,
                idxs: phys_idxs,
                null_on_oob,
            }
        },

        IR::Distinct { input, options } => {
            let input = *input;
            let options = options.clone();
            let phys_input = lower_ir!(input)?;

            // We don't have a dedicated distinct operator (yet), lower to group
            // by with an aggregate for each column.
            let input_schema = phys_input.output_schema(phys_sm);
            if input_schema.is_empty() {
                // With zero width every row is identical to every other row, so
                // at most a single row remains. This matches the zero-width case
                // of `DataFrame::unique_impl`.
                let mut stream = build_slice_stream(phys_input, Slice::head(1), phys_sm);
                if let Some(slice) = options.slice {
                    stream = build_slice_stream(stream, slice, phys_sm);
                }
                return Ok(stream);
            }

            // Create the key expressions.
            let all_col_names = input_schema.iter_names().cloned().collect_vec();
            let key_names = if let Some(subset) = &options.subset {
                subset
                    .iter()
                    .cloned()
                    .collect::<PlIndexSet<_>>()
                    .into_iter()
                    .collect_vec()
            } else {
                all_col_names.clone()
            };
            let key_name_set: PlHashSet<_> = key_names.iter().cloned().collect();
            let mut group_by_output_schema = Schema::with_capacity(all_col_names.len() + 1);
            let keys = key_names
                .iter()
                .map(|name| {
                    group_by_output_schema
                        .with_column(name.clone(), input_schema.get(name).unwrap().clone());
                    ExprIR::from_column_name(name.clone(), expr_arena)
                })
                .collect_vec();
            let orig_col_exprs = all_col_names
                .iter()
                .map(|name| ExprIR::from_column_name(name.clone(), expr_arena))
                .collect_vec();

            // Sorted unique node, the fastest strategy.
            let are_keys_sorted = ctx
                .sortedness
                .are_keys_sorted_any(input, &keys, expr_arena, input_schema.as_ref())
                .is_some();
            if are_keys_sorted
                && matches!(
                    options.keep_strategy,
                    UniqueKeepStrategy::First | UniqueKeepStrategy::Any
                )
            {
                let sorted_uniq_node = phys_sm.insert(PhysNode::new(
                    input_schema.clone(),
                    PhysNodeKind::SortedUnique {
                        input: phys_input,
                        keys: key_name_set.into_iter().collect(),
                    },
                ));

                let mut stream = PhysStream::first(sorted_uniq_node);
                if let Some(slice) = options.slice {
                    stream = build_slice_stream(stream, slice, phys_sm);
                }
                return Ok(stream);
            }

            // Lower memory pressure option using is_first_distinct + filter.
            #[cfg(feature = "is_first_distinct")]
            if options.maintain_order
                && matches!(
                    options.keep_strategy,
                    UniqueKeepStrategy::First | UniqueKeepStrategy::Any
                )
            {
                let distinct_name = unique_column_name();
                let mut distinct_out_schema = (**input_schema).clone();
                distinct_out_schema.with_column(distinct_name.clone(), DataType::Boolean);
                let is_first_distinct_node = phys_sm.insert(PhysNode::new(
                    Arc::new(distinct_out_schema),
                    PhysNodeKind::IsFirstDistinct {
                        input: phys_input,
                        out_name: distinct_name.clone(),
                        columns: key_names,
                    },
                ));

                let predicate = ExprIR::from_column_name(distinct_name.clone(), expr_arena);
                let mut stream = PhysStream::first(is_first_distinct_node);
                stream =
                    build_filter_stream(stream, predicate, expr_arena, phys_sm, expr_props, ctx)?;
                stream = build_select_stream(
                    stream,
                    &orig_col_exprs,
                    expr_arena,
                    phys_sm,
                    expr_props,
                    ctx,
                )?;
                if let Some(slice) = options.slice {
                    stream = build_slice_stream(stream, slice, phys_sm);
                }
                return Ok(stream);
            }

            if options.maintain_order && options.keep_strategy == UniqueKeepStrategy::Last {
                // Unfortunately the order-preserving groupby always orders by the first occurrence
                // of the group so we can't lower this and have to fallback.
                let input_schema = phys_input.output_schema(phys_sm).clone();
                let lmdf = Arc::new(LateMaterializedDataFrame::default());
                let mut lp_arena = Arena::default();
                let input_lp_node = lp_arena.add(lmdf.clone().as_ir_node(input_schema));
                let distinct_lp_node = lp_arena.add(IR::Distinct {
                    input: input_lp_node,
                    options,
                });
                let executor = Mutex::new(create_physical_plan(
                    distinct_lp_node,
                    &mut lp_arena,
                    expr_arena,
                    Some(crate::dispatch::build_streaming_query_executor),
                )?);

                let format_str = ctx.prepare_visualization.then(|| {
                    let mut buffer = String::new();
                    write_ir_non_recursive(
                        &mut buffer,
                        ir_arena.get(node),
                        expr_arena,
                        phys_input.output_schema(phys_sm),
                        0,
                    )
                    .unwrap();
                    buffer
                });
                let distinct_node = PhysNode::new(
                    output_schema,
                    PhysNodeKind::InMemoryMap {
                        input: phys_input,
                        map: Arc::new(move |df| {
                            lmdf.set_materialized_dataframe(df);
                            let mut state = ExecutionState::new();
                            executor.lock().execute(&mut state)
                        }),
                        format_str,
                    },
                );

                return Ok(PhysStream::first(phys_sm.insert(distinct_node)));
            }

            // Create aggregate expressions.
            let mut aggs = all_col_names
                .iter()
                .filter(|name| !key_name_set.contains(*name))
                .map(|name| {
                    group_by_output_schema
                        .with_column(name.clone(), input_schema.get(name).unwrap().clone());
                    let col_expr = expr_arena.add(AExpr::Column(name.clone()));
                    use UniqueKeepStrategy::*;
                    let agg_expr = match options.keep_strategy {
                        First | None | Any => {
                            expr_arena.add(AExpr::Agg(IRAggExpr::First(col_expr)))
                        },
                        Last => expr_arena.add(AExpr::Agg(IRAggExpr::Last(col_expr))),
                    };
                    ExprIR::new(agg_expr, OutputName::ColumnLhs(name.clone()))
                })
                .collect_vec();

            if options.keep_strategy == UniqueKeepStrategy::None {
                // Track the length so we can filter out non-unique keys later.
                let name = unique_column_name();
                group_by_output_schema.with_column(name.clone(), DataType::IDX_DTYPE);
                aggs.push(ExprIR::new(
                    expr_arena.add(AExpr::Len),
                    OutputName::Alias(name),
                ));
            }

            let mut stream = build_group_by_stream_with_key_ranges(
                phys_input,
                &keys,
                &aggs,
                Arc::new(group_by_output_schema),
                options.maintain_order,
                Arc::new(GroupbyOptionsIR::default()),
                None,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
                are_keys_sorted,
                &key_value_ranges(input, &keys, ir_arena, expr_arena),
                None,
            )?;

            if options.keep_strategy == UniqueKeepStrategy::None {
                // Filter to keep only those groups with length 1.
                let unique_name = aggs.last().unwrap().output_name();
                let left = expr_arena.add(AExpr::Column(unique_name.clone()));
                let right = expr_arena.add(AExpr::Literal(LiteralValue::new_idxsize(1)));
                let predicate_aexpr = expr_arena.add(AExpr::BinaryExpr {
                    left,
                    op: polars_plan::dsl::Operator::Eq,
                    right,
                });
                let predicate =
                    ExprIR::new(predicate_aexpr, OutputName::ColumnLhs(unique_name.clone()));
                stream =
                    build_filter_stream(stream, predicate, expr_arena, phys_sm, expr_props, ctx)?;
            }

            // Restore column order and drop the temporary length column if any.
            stream = build_select_stream(
                stream,
                &orig_col_exprs,
                expr_arena,
                phys_sm,
                expr_props,
                ctx,
            )?;

            // We didn't pass the slice earlier to build_group_by_stream because
            // we might have the intermediate keep = "none" filter.
            if let Some(slice) = options.slice {
                stream = build_slice_stream(stream, slice, phys_sm);
            }

            return Ok(stream);
        },
        IR::UnoptimizedDispatch {
            inputs,
            arg_map,
            operation,
        } => {
            let operation = operation.clone();
            let inputs = inputs.clone();
            let arg_map = arg_map.clone();

            let trans_inputs: Vec<_> =
                inputs.iter().map(|input| lower_ir!(*input)).try_collect()?;

            let trans_schemas: Vec<Arc<Schema>> = trans_inputs
                .iter()
                .map(|i| i.output_schema(phys_sm).clone())
                .collect();

            match operation {
                UnoptimizedOperation::ColumnarFunction {
                    function,
                    options,
                    output_name,
                } => {
                    if trans_inputs.len() == 1 {
                        // Single input, can directly dispatch through a select.
                        let expr_input =
                            arg_map.arg_selectors(&trans_schemas, expr_arena).collect();
                        let expr = ExprIR::from_node(
                            expr_arena.add(AExpr::Function {
                                input: expr_input,
                                function,
                                options,
                            }),
                            expr_arena,
                        )
                        .with_alias(output_name);
                        return build_select_stream(
                            trans_inputs[0],
                            &[expr],
                            expr_arena,
                            phys_sm,
                            expr_props,
                            ctx,
                        );
                    } else if options.is_row_separable() {
                        // We can zip the inputs together and dispatch through a select.

                        let zip_schema = {
                            let mut zip_schema = Schema::default();
                            for schema in &trans_schemas {
                                // Will panic on column name collision
                                zip_schema.hstack_mut(schema.as_ref().clone())?;
                            }
                            Arc::new(zip_schema)
                        };

                        let zip_node = phys_sm.insert(PhysNode::new(
                            zip_schema,
                            PhysNodeKind::Zip {
                                inputs: trans_inputs,
                                zip_behavior: ZipBehavior::Broadcast,
                            },
                        ));

                        let expr_input =
                            arg_map.arg_selectors(&trans_schemas, expr_arena).collect();
                        let expr = ExprIR::from_node(
                            expr_arena.add(AExpr::Function {
                                input: expr_input,
                                function,
                                options,
                            }),
                            expr_arena,
                        )
                        .with_alias(output_name);
                        return build_select_stream(
                            PhysStream::first(zip_node),
                            &[expr],
                            expr_arena,
                            phys_sm,
                            expr_props,
                            ctx,
                        );
                    } else {
                        let func =
                            function_expr_to_udf(function.clone(), &[], expr_arena).into_inner();
                        let format_str = Some(format!("COLUMNAR {function}"));
                        PhysNodeKind::ColumnarFunction {
                            inputs: trans_inputs,
                            func,
                            arg_map: Some(arg_map),
                            output_name,
                            format_str,
                        }
                    }
                },

                UnoptimizedOperation::AnonymousColumnsUdf {
                    function,
                    options: _,
                    output_name,
                    fmt_str,
                    ctx_schema: _,
                } => {
                    let func = function
                        .materialize()
                        .unwrap()
                        .into_inner()
                        .as_column_udf(output_schema.get(&output_name).unwrap());
                    let format_str = Some(format!("ANONYMOUS {fmt_str}"));
                    PhysNodeKind::ColumnarFunction {
                        inputs: trans_inputs,
                        func,
                        arg_map: Some(arg_map),
                        output_name,
                        format_str,
                    }
                },

                UnoptimizedOperation::DynamicSlice { output_name } => {
                    let (input_name, dtype) = {
                        let (input_idx, col_idx, _) = arg_map.iter().next().unwrap();
                        trans_schemas[input_idx].get_at_index(col_idx).unwrap()
                    };
                    let slice = {
                        let &[input, offset, length] = trans_inputs.as_array().unwrap();
                        phys_sm.insert(PhysNode::new(
                            Arc::new(Schema::from_iter([(input_name.clone(), dtype.clone())])),
                            PhysNodeKind::DynamicSlice {
                                input,
                                offset,
                                length,
                            },
                        ))
                    };

                    // Rename the output
                    PhysNodeKind::SimpleProjection {
                        input: PhysStream::first(slice),
                        columns: PlIndexMap::from_iter([(output_name.clone(), input_name.clone())]),
                    }
                },
            }
        },
        IR::Resolver { resolved_ir, .. } => {
            let node = resolved_ir.expect("IR::Resolver not resolved at lower_ir");
            return lower_ir!(node);
        },
        IR::Invalid => unreachable!(),
    };

    let node_key = phys_sm.insert(PhysNode::new(output_schema, node_kind));
    Ok(PhysStream::first(node_key))
}

/// Whether all windows compute one value per partition without ordering, these are lowered to a
/// group-by and a join.
fn is_scalar_window(exprs: &[ExprIR], has_order_by: bool, expr_arena: &Arena<AExpr>) -> bool {
    !has_order_by
        && exprs.iter().all(|e| match expr_arena.get(e.node()) {
            AExpr::Over { function, .. } => is_scalar_ae(*function, expr_arena),
            _ => false,
        })
}

/// Append a sorted key column to the DataFrame.
///
/// If keys_sorted is None, the sortedness of the key will be decided by the
/// default sortedness behavior of RowEncodingVariant::Ordered.
///
/// Also returns whether the key column is a row encoding.
#[allow(clippy::too_many_arguments)]
fn append_sorted_key_column(
    phys_input: PhysStream,
    mut key_exprs: Vec<ExprIR>,
    keys_sorted: Option<&Vec<AExprSorted>>,
    propagate_nulls: bool,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    expr_props: &mut ExprProperties,
    ctx: StreamingLowerIRContext<'_>,
) -> PolarsResult<(PhysStream, Vec<ExprIR>, Option<PlSmallStr>, bool)> {
    let input_schema = phys_input.output_schema(phys_sm);
    let use_row_encoding =
        key_exprs.len() > 1 || key_exprs[0].dtype(input_schema, expr_arena)?.is_nested();
    let key_expr_is_trivial =
        |c: &ExprIR, ea: &mut Arena<AExpr>| matches!(ea.get(c.node()), AExpr::Column(_));
    let (phys_output, key_col_name) = if use_row_encoding {
        let key_col_name = unique_column_name();
        let tfc = ToFieldContext::new(expr_arena, input_schema);
        let sorted_descending =
            keys_sorted.and_then(|v| v.iter().map(|s| s.descending).collect::<Option<Vec<_>>>());
        let sorted_nulls_last =
            keys_sorted.and_then(|v| v.iter().map(|s| s.nulls_last).collect::<Option<Vec<_>>>());
        let expr_dtype = |e: &ExprIR| expr_arena.get(e.node()).to_dtype(&tfc);
        let row_encode_col_expr = AExprBuilder::row_encode(
            key_exprs.clone(),
            key_exprs.iter().map(expr_dtype).try_collect_vec()?,
            RowEncodingVariant::Ordered {
                descending: sorted_descending,
                nulls_last: sorted_nulls_last,
            },
            propagate_nulls,
            expr_arena,
        )
        .expr_ir(key_col_name.clone());
        key_exprs.clear();
        key_exprs.push(row_encode_col_expr);
        let output =
            build_hstack_stream(phys_input, &key_exprs, expr_arena, phys_sm, expr_props, ctx)?;
        (output, Some(key_col_name))
    } else if !key_expr_is_trivial(&key_exprs[0], expr_arena) {
        let key_col_name = unique_column_name();
        key_exprs[0] = key_exprs[0].with_alias(key_col_name.clone());
        let output =
            build_hstack_stream(phys_input, &key_exprs, expr_arena, phys_sm, expr_props, ctx)?;
        (output, Some(key_col_name))
    } else {
        (phys_input, None)
    };
    Ok((phys_output, key_exprs, key_col_name, use_row_encoding))
}

/// Lowers the IR tree rooted at `ir_node` to the in-memory engine.
fn lower_subtree_to_inmem_engine(
    ir_node: Node,
    ir_node_output_schema: Arc<Schema>,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    phys_sm: &mut DenseSlotMap<PhysNodeKey, PhysNode>,
    ctx: StreamingLowerIRContext<'_>,
) -> PolarsResult<PhysStream> {
    let mem_engine_executor = create_physical_plan(
        ir_node,
        ir_arena,
        expr_arena,
        Some(crate::dispatch::build_streaming_query_executor),
    )?;

    let input = phys_sm.insert(PhysNode::new(
        Arc::new(Default::default()),
        PhysNodeKind::InMemorySource {
            df: Arc::new(DataFrame::empty_with_height(1)),
            disable_morsel_split: true,
        },
    ));

    let format_str = ctx.prepare_visualization.then(|| {
        format!(
            "{}",
            IRPlanRef {
                lp_top: ir_node,
                lp_arena: ir_arena,
                expr_arena,
            }
            .display()
        )
    });

    let exec = parking_lot::Mutex::new(Some(mem_engine_executor));

    Ok(PhysStream::first(phys_sm.insert(PhysNode::new(
        ir_node_output_schema,
        PhysNodeKind::InMemoryMap {
            input: PhysStream::first(input),
            map: Arc::new(move |_| {
                exec.lock()
                    .take()
                    .unwrap()
                    .execute(&mut ExecutionState::new())
            }),
            format_str,
        },
    ))))
}

/// The reads of the caches in the step of a recursive query that are computed once for the whole
/// query. A cache is computed again in every round if a recursive query around it lists it in its
/// `round_local_caches`.
fn recursive_step_external_caches(
    step: Node,
    round_local_caches: Arc<[UniqueId]>,
    ir_arena: &Arena<IR>,
) -> Vec<Node> {
    let mut out = Vec::new();
    let mut seen_caches = PlHashSet::default();
    let mut seen_reads = PlHashSet::default();
    let mut stack = vec![(step, vec![round_local_caches])];
    while let Some((node, owners)) = stack.pop() {
        match ir_arena.get(node) {
            IR::Cache { input, id } => {
                if !owners.iter().any(|caches| caches.contains(id)) {
                    if seen_reads.insert(node) {
                        out.push(node);
                    }
                } else if seen_caches.insert(*id) {
                    stack.push((*input, owners));
                }
            },
            IR::Recursive {
                anchor,
                step,
                round_local_caches,
                ..
            } => {
                stack.push((*anchor, owners.clone()));
                let mut owners = owners;
                owners.push(round_local_caches.clone());
                stack.push((*step, owners));
            },
            ir => stack.extend(ir.inputs().map(|input| (input, owners.clone()))),
        }
    }
    out
}

/// Copies the step of a recursive query for its rounds. The caches that are computed once become
/// reads of their values, so the plans that compute them are not copied into every round.
fn round_plan(
    step: Node,
    external_cache_nodes: &[Node],
    ir_arena: &mut Arena<IR>,
    expr_arena: &Arena<AExpr>,
) -> IRPlan {
    let caches: Vec<IR> = external_cache_nodes
        .iter()
        .map(|&node| {
            let IR::Cache { id, input } = ir_arena.get(node) else {
                unreachable!()
            };
            let read = IR::WorkingTableScan {
                id: *id,
                schema: ir_arena.get(*input).schema(ir_arena).into_owned(),
            };
            ir_arena.replace(node, read)
        })
        .collect();
    let plan = prune_plan(IRPlanRef {
        lp_top: step,
        lp_arena: ir_arena,
        expr_arena,
    });
    for (&node, cache) in external_cache_nodes.iter().zip(caches) {
        ir_arena.replace(node, cache);
    }
    plan
}

/// The value range of each key that reads a column of `input`, see
/// `column_value_range`.
fn key_value_ranges(
    input: Node,
    keys: &[ExprIR],
    ir_arena: &Arena<IR>,
    expr_arena: &Arena<AExpr>,
) -> Vec<KeyRange> {
    keys.iter()
        .map(|k| {
            let name = into_column(k.node(), expr_arena)?;
            column_value_range(input, name, ir_arena, expr_arena)
        })
        .collect()
}

/// Makes the scan that `node` reads through filters and projections send its rows in order.
fn keep_scan_order(mut node: Node, ir_arena: &mut Arena<IR>) {
    loop {
        match ir_arena.get_mut(node) {
            IR::Scan { maintain_order, .. } => {
                *maintain_order = true;
                return;
            },
            ir => node = ir.inputs().next().unwrap(),
        }
    }
}

/// The fewest integers that the keys of a clustered group-by span. With fewer groups a hash
/// table fits in the cache.
const MIN_CLUSTERED_KEY_SPAN: i128 = 1 << 20;

/// The rows of the clusters in flight may take the memory budget divided by this.
const CLUSTERS_BUDGET_DIVISOR: u64 = 8;

/// The bytes one value takes in memory, or a high guess for types without a fixed width.
fn estimated_value_bytes(dtype: &DataType) -> u64 {
    match dtype.byte_width() {
        Some(width) => width.ceil() as u64,
        None if dtype.is_nested() => 128,
        None => 48,
    }
}

/// The clusters of the only key of a group-by, if aggregating them one by one is likely
/// faster than a hash table.
fn key_clusters(
    input: Node,
    keys: &[ExprIR],
    aggs: &[ExprIR],
    ir_arena: &Arena<IR>,
    expr_arena: &Arena<AExpr>,
) -> Option<Arc<RowGroupStarts>> {
    let [key] = keys else {
        return None;
    };
    let is_cheap = |agg: &ExprIR| {
        let mut is_cheap = true;
        for (_, ae) in expr_arena.iter(agg.node()) {
            is_cheap &= match ae {
                AExpr::Len => true,
                AExpr::Agg(agg) => matches!(
                    agg,
                    IRAggExpr::Sum { .. }
                        | IRAggExpr::Mean(_)
                        | IRAggExpr::Min { .. }
                        | IRAggExpr::Max { .. }
                        | IRAggExpr::First(_)
                        | IRAggExpr::Last(_)
                        | IRAggExpr::Count { .. }
                ),
                ae => ae.is_elementwise_top_level(),
            };
        }
        is_cheap
    };
    if !aggs.iter().all(is_cheap) {
        return None;
    }
    let name = into_column(key.node(), expr_arena)?;
    let clusters = column_row_group_starts(input, name, ir_arena, expr_arena)?;
    let span = clusters.end - clusters.starts[0] + 1;
    if span < MIN_CLUSTERED_KEY_SPAN {
        return None;
    }
    // Each pipeline holds a cluster, and another one waits for it.
    let schema = ir_arena.get(input).schema(ir_arena);
    let row_bytes: u64 = schema.iter_values().map(estimated_value_bytes).sum();
    let rows = 2 * polars_config::config().max_threads() as u64 * clusters.max_rows;
    let max_bytes = polars_config::config().ooc_memory_budget_bytes() / CLUSTERS_BUDGET_DIVISOR;
    (rows.saturating_mul(row_bytes) <= max_bytes).then_some(clusters)
}
