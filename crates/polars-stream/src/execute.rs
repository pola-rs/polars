use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::Arc;

use crossbeam_channel::Sender;
use futures::StreamExt;
use futures::stream::FuturesUnordered;
use parking_lot::Mutex;
use polars_async::executor::{self, TaskMetricAggregator};
use polars_async::primitives::wait_group::{WaitGroup, WaitToken};
use polars_core::frame::DataFrame;
use polars_core::runtime::ASYNC;
use polars_error::PolarsResult;
use polars_expr::state::ExecutionState;
use polars_ooc::SpillMetricAggregator;
use polars_utils::aliases::PlHashSet;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::relaxed_cell::RelaxedCell;
use polars_utils::vec::reuse_vec;
use slotmap::{SecondaryMap, SparseSecondaryMap};
use tokio::task::JoinHandle;

use crate::execution_order::choose_accumulating_node;
use crate::graph::{Graph, GraphNode, GraphNodeKey, LogicalPipeKey, PortState};
use crate::metrics::GraphMetrics;
use crate::nodes::NodeMemoryUsage;
use crate::pipe::PhysicalPipe;

#[derive(Clone)]
pub struct StreamingExecutionState {
    /// The number of parallel pipelines we have within each stream.
    pub num_pipelines: usize,

    /// The ExecutionState passed to any non-streaming operations.
    pub in_memory_exec_state: ExecutionState,

    /// The aggregator for the metrics of tasks spawned by the node this state
    /// belongs to.
    pub task_metrics: Option<Arc<TaskMetricAggregator>>,

    /// The aggregator for the metrics of the spill contexts of the node this
    /// state belongs to.
    pub spill_metrics: Option<Arc<SpillMetricAggregator>>,

    query_tasks_send: Sender<JoinHandle<PolarsResult<()>>>,
    subphase_tasks_send: Sender<JoinHandle<PolarsResult<()>>>,
}

impl StreamingExecutionState {
    pub fn task_metrics(&self) -> Option<&TaskMetricAggregator> {
        self.task_metrics.as_deref()
    }

    /// Creates a spill context with `new` that reports to the metrics of this
    /// state's node.
    pub fn spill_context<C>(
        &self,
        name: PlSmallStr,
        new: impl FnOnce(
            PlSmallStr,
            Option<Arc<TaskMetricAggregator>>,
            Option<&SpillMetricAggregator>,
        ) -> C,
    ) -> C {
        new(
            name,
            self.task_metrics.clone(),
            self.spill_metrics.as_deref(),
        )
    }

    /// Spawns a task which is awaited at the end of the query. Spawned once the query has ended
    /// (or failed), it runs without anything awaiting it.
    pub fn spawn_query_task<F: Future<Output = PolarsResult<()>> + Send + 'static>(&self, fut: F) {
        let _ = self.query_tasks_send.send(ASYNC.spawn(fut));
    }

    /// Returns a token that the query waits for: it only returns once the token and all its clones
    /// are dropped, also if it fails.
    pub fn query_token(&self) -> WaitToken {
        let wait_group = WaitGroup::default();
        let token = wait_group.token();
        self.spawn_query_task(async move {
            wait_group.wait().await;
            Ok(())
        });
        token
    }

    /// Spawns a task which is awaited at the end of the current subphase. That is
    /// if called inside `update_state` it is awaited after the state update, and
    /// if called inside `spawn` it is awaited after the execution of that phase is
    /// complete.
    pub fn spawn_subphase_task<F: Future<Output = PolarsResult<()>> + Send + 'static>(
        &self,
        fut: F,
    ) {
        self.subphase_tasks_send.send(ASYNC.spawn(fut)).unwrap();
    }
}

/// Finds all runnable phase sinks, that is, nodes which:
///  - Only have blocked output ports.
///  - Have at least one ready input port connected to a ready output port.
fn find_runnable_phase_sinks(graph: &Graph) -> Vec<GraphNodeKey> {
    let mut phase_sinks = Vec::new();
    for (node_key, node) in graph.nodes.iter() {
        // TODO: how does the multiplexer fit into this?
        let only_has_blocked_outputs = node
            .outputs
            .iter()
            .all(|o| graph.pipes[*o].send_state == PortState::Blocked);
        if !only_has_blocked_outputs {
            continue;
        }

        let has_input_ready = node.inputs.iter().any(|i| {
            graph.pipes[*i].send_state == PortState::Ready
                && graph.pipes[*i].recv_state == PortState::Ready
        });
        if has_input_ready {
            phase_sinks.push(node_key);
        }
    }
    phase_sinks
}

/// Given a set of nodes expand this set with all nodes which are inputs to the
/// set and whose connecting pipe is ready on both sides, recursively.
///
/// Returns the set of nodes as well as the pipes connecting them.
fn expand_ready_subgraph(
    graph: &Graph,
    mut nodes: Vec<GraphNodeKey>,
) -> (PlHashSet<GraphNodeKey>, Vec<LogicalPipeKey>) {
    let mut in_subgraph: PlHashSet<GraphNodeKey> = nodes.iter().copied().collect();
    let mut pipes = Vec::with_capacity(nodes.len());
    while let Some(node_key) = nodes.pop() {
        let node = &graph.nodes[node_key];
        for input_pipe_key in &node.inputs {
            let input_pipe = &graph.pipes[*input_pipe_key];
            if input_pipe.send_state == PortState::Ready
                && input_pipe.recv_state == PortState::Ready
            {
                pipes.push(*input_pipe_key);
                if in_subgraph.insert(input_pipe.sender) {
                    nodes.push(input_pipe.sender);
                }
            }
        }
    }

    (in_subgraph, pipes)
}

/// Finds a part of the graph which we can run.
fn find_runnable_subgraph(graph: &mut Graph) -> (PlHashSet<GraphNodeKey>, Vec<LogicalPipeKey>) {
    // Find phase sinks, choose a subset with at most one accumulating node, and
    // return the subgraph needed to feed them.
    let phase_sinks = find_runnable_phase_sinks(graph);
    let (accumulating, mut to_run): (Vec<_>, Vec<_>) = phase_sinks
        .into_iter()
        .partition(|n| graph.nodes[*n].compute.memory_usage() == NodeMemoryUsage::Accumulating);

    // If all accumulating nodes left are sinks (InMemorySink), we're not gaining
    // anything by only running a subset.
    let only_accumulating_sinks_left = accumulating
        .iter()
        .all(|node_key| graph.nodes[*node_key].outputs.is_empty());

    if only_accumulating_sinks_left {
        to_run.extend(accumulating);
    } else {
        to_run.push(choose_accumulating_node(graph, &accumulating));
    }

    expand_ready_subgraph(graph, to_run)
}

/// Orders the nodes of a subgraph such that each node comes after the nodes it sends to in the
/// subgraph, as the receive port of a physical pipe must be initialized before its send port.
fn spawn_order(
    graph: &Graph,
    nodes: &PlHashSet<GraphNodeKey>,
    physical_pipes: &SecondaryMap<LogicalPipeKey, PhysicalPipe>,
) -> Vec<GraphNodeKey> {
    let mut ready = Vec::new();
    let mut num_send_ports_not_yet_ready = SparseSecondaryMap::new();
    for node_key in nodes {
        let num_outputs_in_subgraph = graph.nodes[*node_key]
            .outputs
            .iter()
            .filter(|o| physical_pipes.contains_key(**o))
            .count();
        num_send_ports_not_yet_ready.insert(*node_key, num_outputs_in_subgraph);
        if num_outputs_in_subgraph == 0 {
            ready.push(*node_key);
        }
    }

    let mut order = Vec::with_capacity(nodes.len());
    while let Some(node_key) = ready.pop() {
        order.push(node_key);
        for input in &graph.nodes[node_key].inputs {
            if physical_pipes.contains_key(*input) {
                let sender = graph.pipes[*input].sender;
                let count = &mut num_send_ports_not_yet_ready[sender];
                *count -= 1;
                if *count == 0 {
                    ready.push(sender);
                }
            }
        }
    }
    order
}

/// Runs the given subgraph. Assumes the set of pipes is correct for the subgraph.
fn run_subgraph(
    graph: &mut Graph,
    nodes: &PlHashSet<GraphNodeKey>,
    pipes: &[LogicalPipeKey],
    pipe_seq_offsets: &mut SecondaryMap<LogicalPipeKey, Arc<RelaxedCell<u64>>>,
    state: &StreamingExecutionState,
    node_states: &SecondaryMap<GraphNodeKey, StreamingExecutionState>,
    metrics: Option<Arc<Mutex<GraphMetrics>>>,
) -> PolarsResult<()> {
    // Construct physical pipes for the logical pipes we'll use.
    let mut physical_pipes = SecondaryMap::new();
    for pipe_key in pipes.iter().copied() {
        let seq_offset = pipe_seq_offsets
            .entry(pipe_key)
            .unwrap()
            .or_default()
            .clone();
        physical_pipes.insert(
            pipe_key,
            PhysicalPipe::new(state.num_pipelines, pipe_key, seq_offset, metrics.clone()),
        );
    }

    // Detach the nodes from the graph so we can mutably borrow all of them at once.
    let mut detached: Vec<(GraphNodeKey, GraphNode)> = spawn_order(graph, nodes, &physical_pipes)
        .into_iter()
        .map(|key| (key, graph.nodes.detach(key).unwrap()))
        .collect();

    let result = executor::task_scope(None, |scope| {
        // Initialize tasks.
        let mut join_handles = Vec::new();
        let mut input_pipes = Vec::new();
        let mut output_pipes = Vec::new();
        let mut recv_ports = Vec::new();
        let mut send_ports = Vec::new();
        for (node_key, node) in &mut detached {
            let node_key = *node_key;

            // Temporarily remove the physical pipes from the SecondaryMap so that we can mutably
            // borrow them simultaneously.
            for input in &node.inputs {
                input_pipes.push(physical_pipes.remove(*input));
            }
            for output in &node.outputs {
                output_pipes.push(physical_pipes.remove(*output));
            }

            // Construct the receive/send ports.
            for input_pipe in &mut input_pipes {
                recv_ports.push(input_pipe.as_mut().map(|p| p.recv_port()));
            }
            for output_pipe in &mut output_pipes {
                send_ports.push(output_pipe.as_mut().map(|p| p.send_port()));
            }

            // Spawn the tasks.
            let node_state = &node_states[node_key];
            scope.set_task_metrics(node_state.task_metrics());
            node.compute.spawn(
                scope,
                &mut recv_ports[..],
                &mut send_ports[..],
                node_state,
                &mut join_handles,
            );

            // Ensure the ports were consumed.
            assert!(recv_ports.iter().all(|p| p.is_none()));
            assert!(send_ports.iter().all(|p| p.is_none()));

            // Reuse the port vectors, clearing the borrow it has on input_/output_pipes.
            recv_ports = reuse_vec(recv_ports);
            send_ports = reuse_vec(send_ports);

            // Re-insert the physical pipes into the SecondaryMap.
            for (input, input_pipe) in node.inputs.iter().zip(input_pipes.drain(..)) {
                if let Some(pipe) = input_pipe {
                    physical_pipes.insert(*input, pipe);
                }
            }
            for (output, output_pipe) in node.outputs.iter().zip(output_pipes.drain(..)) {
                if let Some(pipe) = output_pipe {
                    physical_pipes.insert(*output, pipe);
                }
            }

            // Reuse the pipe vectors, clearing the borrow it has for next iteration.
            input_pipes = reuse_vec(input_pipes);
            output_pipes = reuse_vec(output_pipes);
        }

        // Spawn tasks for all the physical pipes (no-op on most, but needed for
        // those with distributors or linearizers).
        for (pipe_key, pipe) in physical_pipes.iter_mut() {
            let receiver = graph.pipes[pipe_key].receiver;
            scope.set_task_metrics(node_states[receiver].task_metrics());
            pipe.spawn(scope, &mut join_handles);
        }

        // Wait until all tasks are done. The first error returns at once: leaving the scope
        // cancels the remaining tasks, which may wait for a slow source.
        ASYNC.block_in_place_on(async move {
            let mut join_handles: FuturesUnordered<_> = join_handles.into_iter().collect();
            while let Some(result) = join_handles.next().await {
                result?;
            }
            PolarsResult::Ok(())
        })
    });

    for (key, node) in detached {
        graph.nodes.reattach(key, node);
    }
    result
}

pub fn execute_graph(
    graph: &mut Graph,
    metrics: Option<Arc<Mutex<GraphMetrics>>>,
    num_pipelines: usize,
) -> PolarsResult<SparseSecondaryMap<GraphNodeKey, DataFrame>> {
    let (query_tasks_send, query_tasks_recv) = crossbeam_channel::unbounded();
    let (subphase_tasks_send, subphase_tasks_recv) = crossbeam_channel::unbounded();

    let state = StreamingExecutionState {
        num_pipelines,
        in_memory_exec_state: ExecutionState::default(),
        query_tasks_send,
        subphase_tasks_send,
        task_metrics: None,
        spill_metrics: None,
    };
    let node_states: SecondaryMap<GraphNodeKey, StreamingExecutionState> = graph
        .nodes
        .keys()
        .map(|key| {
            let mut node_state = state.clone();
            if let Some(metrics) = &metrics {
                let mut metrics = metrics.lock();
                node_state.task_metrics = Some(metrics.node_task_metrics(key));
                node_state.spill_metrics = Some(metrics.node_spill_metrics(key));
            }
            (key, node_state)
        })
        .collect();

    // Ensure everything is properly connected.
    for (node_key, node) in &graph.nodes {
        for (i, input) in node.inputs.iter().enumerate() {
            assert!(graph.pipes[*input].receiver == node_key);
            assert!(graph.pipes[*input].recv_port == i);
        }
        for (i, output) in node.outputs.iter().enumerate() {
            assert!(graph.pipes[*output].sender == node_key);
            assert!(graph.pipes[*output].send_port == i);
        }
    }

    // An interrupt of the query is a panic.
    let result = catch_unwind(AssertUnwindSafe(|| {
        run_graph(graph, &state, &node_states, metrics, &subphase_tasks_recv)
    }));
    if !matches!(result, Ok(Ok(()))) {
        // The failed query's nodes, and the background tasks they hold, are dropped first: work
        // they hand to the query on drop (a source's cleanup) can then end, and ends before the
        // error is returned.
        drop(std::mem::take(&mut graph.nodes));
        ASYNC.block_in_place_on(async {
            while let Ok(handle) = query_tasks_recv.try_recv() {
                let _ = handle.await;
            }
        });
    }
    result.unwrap_or_else(|panic| resume_unwind(panic))?;

    // Finalize query tasks.
    ASYNC.block_in_place_on(async {
        // TODO: track this in metrics.
        while let Ok(handle) = query_tasks_recv.try_recv() {
            handle.await.unwrap()?;
        }
        PolarsResult::Ok(())
    })?;

    // Extract output from in-memory nodes.
    let mut out = SparseSecondaryMap::new();
    for (node_key, node) in graph.nodes.iter_mut() {
        if let Some(df) = node.compute.get_output()? {
            out.insert(node_key, df);
        }
    }

    Ok(out)
}

/// Runs the graph's phases until every pipe is done.
fn run_graph(
    graph: &mut Graph,
    state: &StreamingExecutionState,
    node_states: &SecondaryMap<GraphNodeKey, StreamingExecutionState>,
    metrics: Option<Arc<Mutex<GraphMetrics>>>,
    subphase_tasks_recv: &crossbeam_channel::Receiver<JoinHandle<PolarsResult<()>>>,
) -> PolarsResult<()> {
    let mut pipe_seq_offsets = SecondaryMap::new();
    loop {
        // Update the states.
        if polars_core::config::verbose() {
            eprintln!("polars-stream: updating graph state");
        }
        graph.update_all_states(node_states, metrics.as_deref())?;

        if let Some(m) = metrics.as_ref() {
            m.lock().flush(&graph.pipes);
        }

        ASYNC.block_in_place_on(async {
            // TODO: track this in metrics.
            while let Ok(handle) = subphase_tasks_recv.try_recv() {
                handle.await.unwrap()?;
            }
            PolarsResult::Ok(())
        })?;

        // Find a subgraph to run.
        let (nodes, pipes) = find_runnable_subgraph(graph);
        if polars_core::config::verbose() {
            for node in &nodes {
                eprintln!(
                    "polars-stream: running {} in subgraph",
                    graph.nodes[*node].compute.name()
                );
            }
        }

        if nodes.is_empty() {
            break;
        }

        // Run the subgraph until phase completion.
        run_subgraph(
            graph,
            &nodes,
            &pipes,
            &mut pipe_seq_offsets,
            state,
            node_states,
            metrics.clone(),
        )?;
        ASYNC.block_in_place_on(async {
            // TODO: track this in metrics.
            while let Ok(handle) = subphase_tasks_recv.try_recv() {
                handle.await.unwrap()?;
            }
            PolarsResult::Ok(())
        })?;
        if polars_core::config::verbose() {
            eprintln!("polars-stream: done running graph phase");
        }
    }

    // Ensure everything is done.
    for pipe in graph.pipes.values() {
        assert!(pipe.send_state == PortState::Done && pipe.recv_state == PortState::Done);
    }
    Ok(())
}
