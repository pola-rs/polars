#![allow(unused)] // TODO: remove me
use std::cmp::Reverse;
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use polars_core::prelude::*;
use polars_core::query_result::QueryResult;
use polars_core::runtime::RAYON;
use polars_descriptions::MetricUnit;
use polars_expr::planner::{ExpressionConversionState, create_physical_expr, get_expr_depth_limit};
use polars_observer::{PlannedQuery, QueryObserver};
use polars_plan::plans::{IR, IRPlan, IRPlanSorted};
use polars_plan::prelude::expr_ir::ExprIR;
use polars_plan::prelude::{AExpr, ir_plan_to_description};
use polars_utils::arena::{Arena, Node};
use polars_utils::relaxed_cell::RelaxedCell;
use slotmap::{DenseSlotMap, SecondaryMap};

use crate::graph::{Graph, GraphNodeKey};
use crate::metrics::GraphMetrics;
use crate::nodes::recursive::RecursiveInputs;
use crate::observer_metrics::StreamingQueryMetricsSnapshotter;
use crate::physical_plan::{
    PhysNode, PhysNodeKey, PhysNodeKind, StreamingLowerIRContext, physical_plan_to_description,
};

/// Executes the IR with the streaming engine.
///
/// Unsupported operations can fall back to the in-memory engine.
///
/// Returns:
/// - `Ok(QueryResult::Single(DataFrame))` when collecting to a single sink.
/// - `Ok(QueryResult::Multiple(Vec<DataFrame>))` when collecting to multiple sinks.
/// - `Err` if the IR can't be executed.
///
/// Returned `DataFrame`s contain data only for memory sinks,
/// `DataFrame`s corresponding to file sinks are empty.
pub fn run_query(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    observer: Option<Box<dyn QueryObserver>>,
) -> PolarsResult<QueryResult> {
    let query = StreamingQuery::build(
        node,
        ir_arena,
        expr_arena,
        observer.is_some(),
        polars_config::config().max_threads(),
        None,
    )
    .inspect_err(|err| {
        if let Some(o) = observer.as_ref() {
            o.on_query_failed(err)
        }
    })?;

    /// if the query fails, [`observer::on_query_failed`] needs to be called before [`_guard`] is dropped
    let _guard = observer
        .as_ref()
        .map(|o| o.on_query_planned(query.to_planned_query(node, ir_arena, expr_arena)));

    query.execute().inspect_err(|err| {
        if let Some(o) = observer.as_ref() {
            o.on_query_failed(err)
        }
    })
}

impl StreamingQuery {
    pub fn to_planned_query(
        &self,
        ir_node: Node,
        ir_arena: &Arena<IR>,
        expr_arena: &Arena<AExpr>,
    ) -> PlannedQuery {
        let ir = ir_plan_to_description(&[ir_node], ir_arena, expr_arena);
        let physical = physical_plan_to_description(
            &[self.root_phys_node],
            &self.phys_sm,
            &self.phys_to_ir,
            expr_arena,
        );
        let mut query = PlannedQuery::new(ir).with_physical(physical);
        if let Some(snapshotter) = StreamingQueryMetricsSnapshotter::from_query(self) {
            query = query.with_metrics_snapshotter(snapshotter);
        }
        query
    }
}

/// Visualizes the physical plan as a dot graph.
pub fn visualize_physical_plan(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
) -> PolarsResult<String> {
    let sortedness = IRPlanSorted::resolve(node, ir_arena, expr_arena);

    let ctx = StreamingLowerIRContext {
        prepare_visualization: true,
        sortedness: &sortedness,
        recursive_inputs: None,
    };
    let mut phys_sm = DenseSlotMap::with_capacity_and_key(ir_arena.len());
    let (root_phys_node, _phys_to_ir) =
        crate::physical_plan::build_physical_plan(node, ir_arena, expr_arena, &mut phys_sm, ctx)?;

    let out = crate::physical_plan::visualize_plan(root_phys_node, &phys_sm, expr_arena);

    Ok(out)
}

pub struct StreamingQuery {
    top_ir: IR,
    pub graph: Graph,
    pub root_phys_node: PhysNodeKey,
    pub phys_sm: DenseSlotMap<PhysNodeKey, PhysNode>,
    pub phys_to_ir: SecondaryMap<PhysNodeKey, Node>,
    pub phys_to_graph: SecondaryMap<PhysNodeKey, GraphNodeKey>,
    pub metrics: Option<Arc<Mutex<GraphMetrics>>>,
    pub num_pipelines: usize,
}

/// Configures if IR lowering creates the `format_str` for `InMemoryMap`.
pub static PREPARE_VISUALIZATION_DATA: RelaxedCell<bool> = RelaxedCell::new_bool(false);

/// Sets config to ensure IR lowering always creates the `format_str` for `InMemoryMap`.
pub fn always_prepare_visualization_data() {
    PREPARE_VISUALIZATION_DATA.store(true);
}

fn cfg_prepare_visualization_data() -> bool {
    if !PREPARE_VISUALIZATION_DATA.load() {
        PREPARE_VISUALIZATION_DATA.fetch_or(
            std::env::var("POLARS_STREAM_ALWAYS_PREPARE_VISUALIZATION_DATA").as_deref() == Ok("1"),
        );
    }

    PREPARE_VISUALIZATION_DATA.load()
}

impl StreamingQuery {
    pub fn build(
        node: Node,
        ir_arena: &mut Arena<IR>,
        expr_arena: &mut Arena<AExpr>,
        observe: bool,
        num_pipelines: usize,
        recursive_inputs: Option<&RecursiveInputs>,
    ) -> PolarsResult<Self> {
        if let Ok(visual_path) = std::env::var("POLARS_VISUALIZE_IR") {
            let plan = IRPlan {
                lp_top: node,
                lp_arena: ir_arena.clone(),
                expr_arena: expr_arena.clone(),
            };
            let visualization = plan.display_dot().to_string();
            std::fs::write(visual_path, visualization).unwrap();
        }
        let sortedness = IRPlanSorted::resolve(node, ir_arena, expr_arena);
        let ctx = StreamingLowerIRContext {
            prepare_visualization: cfg_prepare_visualization_data(),
            sortedness: &sortedness,
            recursive_inputs,
        };
        let mut phys_sm = DenseSlotMap::with_capacity_and_key(ir_arena.len());
        let (root_phys_node, phys_to_ir) = crate::physical_plan::build_physical_plan(
            node,
            ir_arena,
            expr_arena,
            &mut phys_sm,
            ctx,
        )?;
        if let Ok(visual_path) = std::env::var("POLARS_VISUALIZE_PHYSICAL_PLAN") {
            let visualization =
                crate::physical_plan::visualize_plan(root_phys_node, &phys_sm, expr_arena);
            std::fs::write(visual_path, visualization).unwrap();
        }

        let metrics = if std::env::var("POLARS_TRACK_METRICS").as_deref() == Ok("1")
            || std::env::var("POLARS_LOG_METRICS").as_deref() == Ok("1")
            || observe
        {
            Some(Arc::new(Mutex::new(GraphMetrics::new(num_pipelines))))
        } else {
            None
        };

        let (mut graph, phys_to_graph) = crate::physical_plan::physical_plan_to_graph(
            root_phys_node,
            &phys_sm,
            expr_arena,
            metrics.clone(),
            num_pipelines,
        )?;

        let top_ir = ir_arena.get(node).clone();

        let out = StreamingQuery {
            top_ir,
            graph,
            root_phys_node,
            phys_sm,
            phys_to_ir,
            phys_to_graph,
            metrics,
            num_pipelines,
        };

        Ok(out)
    }

    pub fn execute(self) -> PolarsResult<QueryResult> {
        let StreamingQuery {
            top_ir,
            mut graph,
            root_phys_node,
            phys_sm,
            phys_to_ir: _,
            phys_to_graph,
            metrics,
            num_pipelines,
        } = self;

        let query_start = Instant::now();
        // Callbacks in the query may need Rayon, so don't block a Rayon worker while it runs.
        let mut results = RAYON.block_on(|| {
            crate::execute::execute_graph(&mut graph, metrics.clone(), num_pipelines)
        })?;
        let query_elapsed = query_start.elapsed();

        // Print metrics.
        if let Some(lock) = metrics
            && std::env::var("POLARS_LOG_METRICS").as_deref() == Ok("1")
        {
            let mut m = lock.lock().clone();
            m.flush(&graph.pipes);

            let mut total_query_ns = 0;
            let mut total_poll_ns = 0;
            let mut lines = Vec::new();
            for phys_node_key in phys_sm.keys() {
                let Some(graph_node_key) = phys_to_graph.get(phys_node_key) else {
                    continue;
                };
                let Some(node_metrics) = m.get(*graph_node_key) else {
                    continue;
                };
                let name = graph.nodes[*graph_node_key].compute.name();
                let total_ns =
                    node_metrics.total_poll_time_ns + node_metrics.total_state_update_time_ns;
                let total_time = Duration::from_nanos(total_ns);
                let active = match node_metrics.poll_span_ns {
                    Some((first, last)) => {
                        let span_ns = last - first;
                        format!(
                            "active({:.2?}, threads={:.1}), ",
                            Duration::from_nanos(span_ns),
                            threads_busy(node_metrics.total_poll_time_ns, span_ns)
                        )
                    },
                    None => String::new(),
                };
                let poll_time = Duration::from_nanos(node_metrics.total_poll_time_ns);
                let update_time = Duration::from_nanos(node_metrics.total_state_update_time_ns);
                let max_poll_time = Duration::from_nanos(node_metrics.max_poll_time_ns);
                let max_update_time = Duration::from_nanos(node_metrics.max_state_update_time_ns);
                let total_polls = node_metrics.total_polls;
                let total_updates = node_metrics.total_state_updates;
                let perc_stolen = node_metrics.total_stolen_polls as f64
                    / node_metrics.total_polls as f64
                    * 100.0;

                let rows_received = node_metrics.rows_received;
                let morsels_received = node_metrics.morsels_received;
                let max_received = node_metrics.largest_morsel_received;
                let rows_sent = node_metrics.rows_sent;
                let morsels_sent = node_metrics.morsels_sent;
                let max_sent = node_metrics.largest_morsel_sent;

                let io_total_active_time = Duration::from_nanos(node_metrics.io_total_active_ns);
                let io_total_bytes_requested = node_metrics.io_total_bytes_requested;
                let io_total_bytes_received = node_metrics.io_total_bytes_received;
                let io_total_bytes_sent = node_metrics.io_total_bytes_sent;

                let custom = node_metrics
                    .custom
                    .iter()
                    .map(|metric| {
                        let Some(value) = metric.value else {
                            return format!(", {}=[UNSET]", metric.key);
                        };

                        match metric.unit {
                            MetricUnit::Unit => format!(", {}={}", metric.key, value),
                            MetricUnit::Bytes => format!(", {}={}B", metric.key, value),
                            MetricUnit::DurationNs => format!(
                                ", {}={}{:.2?}",
                                metric.key,
                                if value < 0 { "-" } else { "" },
                                Duration::from_nanos(value.unsigned_abs())
                            ),
                        }
                    })
                    .collect::<String>();

                let spill = node_metrics
                    .spill
                    .iter()
                    .map(|s| {
                        format!(
                            ", spill({}, spilled={}B, unspilled={}B, spill_time={:.2?}, unspill_time={:.2?})",
                            s.name,
                            s.bytes_spilled,
                            s.bytes_unspilled,
                            Duration::from_nanos(s.spill_time_ns),
                            Duration::from_nanos(s.unspill_time_ns),
                        )
                    })
                    .collect::<String>();

                lines.push(
                    (total_time, format!(
                        "{name}: tot({total_time:.2?}), {active}\
                                 poll({poll_time:.2?}, n={total_polls}, max={max_poll_time:.2?}, stolen={perc_stolen:.1}%), \
                                 update({update_time:.2?}, n={total_updates}, max={max_update_time:.2?}), \
                                 recv(row={rows_received}, morsel={morsels_received}, max={max_received}), \
                                 sent(row={rows_sent}, morsel={morsels_sent}, max={max_sent}), \
                                 io(\
                                    total_active_time={io_total_active_time:.2?}, \
                                    total_bytes_requested={io_total_bytes_requested}, \
                                    total_bytes_received={io_total_bytes_received}, \
                                    total_bytes_sent={io_total_bytes_sent})\
                                 {custom}{spill}"))
                );

                total_query_ns += total_ns;
                total_poll_ns += node_metrics.total_poll_time_ns;
            }
            lines.sort_by_key(|(tot, _)| Reverse(*tot));

            let total_query_time = Duration::from_nanos(total_query_ns);
            let query_metrics = m.query();
            let io_total = Duration::from_nanos(query_metrics.io_total_active_ns);
            let io_rx = Duration::from_nanos(query_metrics.io_rx_active_ns);
            let io_tx = Duration::from_nanos(query_metrics.io_tx_active_ns);
            let num_threads = query_metrics.num_threads;
            let busy = threads_busy(total_poll_ns, query_metrics.wall_time_ns);
            eprintln!(
                "Streaming query took {query_elapsed:.2?} ({total_query_time:.2?} CPU on {num_threads} threads, {busy:.1} busy, {io_total:.2?} IO active: {io_rx:.2?} rx, {io_tx:.2?} tx), detailed breakdown:"
            );
            for (_tot, line) in lines {
                eprintln!("{line}");
            }
            eprintln!();
        }

        match top_ir {
            IR::SinkMultiple { inputs } => {
                let phys_node = &phys_sm[root_phys_node];
                let PhysNodeKind::SinkMultiple { sinks } = phys_node.kind() else {
                    unreachable!();
                };

                Ok(QueryResult::Multiple(
                    sinks
                        .iter()
                        .map(|phys_node_key| {
                            results
                                .remove(phys_to_graph[*phys_node_key])
                                .unwrap_or_else(DataFrame::empty)
                        })
                        .collect(),
                ))
            },
            _ => Ok(QueryResult::Single(
                results
                    .remove(phys_to_graph[root_phys_node])
                    .unwrap_or_else(DataFrame::empty),
            )),
        }
    }
}

/// The average number of threads that polled tasks during `wall_ns`.
fn threads_busy(poll_ns: u64, wall_ns: u64) -> f64 {
    if wall_ns == 0 {
        return 0.0;
    }
    poll_ns as f64 / wall_ns as f64
}
