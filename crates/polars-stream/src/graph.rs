use std::collections::BTreeSet;
use std::time::Instant;

use parking_lot::Mutex;
use polars_error::PolarsResult;
use polars_utils::aliases::PlHashSet;
use slotmap::{Key, SecondaryMap, SlotMap};

use crate::execute::StreamingExecutionState;
use crate::metrics::GraphMetrics;
use crate::nodes::ComputeNode;

slotmap::new_key_type! {
    pub struct GraphNodeKey;
    pub struct LogicalPipeKey;
}

/// Represents the compute graph.
///
/// The `nodes` perform computation and the `pipes` form the connections between nodes
/// that data is sent through.
#[derive(Default)]
pub struct Graph {
    pub nodes: SlotMap<GraphNodeKey, GraphNode>,
    pub pipes: SlotMap<LogicalPipeKey, LogicalPipe>,
}

impl Graph {
    /// Allocate the needed `capacity` for the `Graph`.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            nodes: SlotMap::with_capacity_and_key(capacity),
            pipes: SlotMap::with_capacity_and_key(capacity),
        }
    }

    /// Add a new `GraphNode` to the `Graph` and connect the inputs and outputs
    /// to their respective `LogicalPipe`s.
    pub fn add_node<N: ComputeNode + 'static>(
        &mut self,
        node: N,
        inputs: impl IntoIterator<Item = (GraphNodeKey, usize)>,
    ) -> GraphNodeKey {
        self.add_node_with_key(|_| node, inputs)
    }

    /// [`add_node`], for a node that needs its own key to construct
    pub fn add_node_with_key<N: ComputeNode + 'static>(
        &mut self,
        node: impl FnOnce(GraphNodeKey) -> N,
        inputs: impl IntoIterator<Item = (GraphNodeKey, usize)>,
    ) -> GraphNodeKey {
        self.try_add_node_with_key(|key| Ok(node(key)), inputs)
            .unwrap()
    }

    /// [`Self::add_node_with_key`], for a node whose construction can fail.
    pub fn try_add_node_with_key<N: ComputeNode + 'static>(
        &mut self,
        node: impl FnOnce(GraphNodeKey) -> PolarsResult<N>,
        inputs: impl IntoIterator<Item = (GraphNodeKey, usize)>,
    ) -> PolarsResult<GraphNodeKey> {
        // Add the GraphNode.
        let node_key = self.nodes.try_insert_with_key(|node_key| {
            PolarsResult::Ok(GraphNode {
                compute: Box::new(node(node_key)?),
                inputs: Vec::new(),
                outputs: Vec::new(),
            })
        })?;

        // Create and add pipes that connect input to output.
        for (recv_port, (sender, send_port)) in inputs.into_iter().enumerate() {
            let pipe = LogicalPipe {
                sender,
                send_port,
                send_state: PortState::Blocked,
                receiver: node_key,
                recv_port,
                recv_state: PortState::Blocked,
            };

            // Add the pipe.
            let pipe_key = self.pipes.insert(pipe);

            // And connect input to output.
            self.nodes[node_key].inputs.push(pipe_key);
            if self.nodes[sender].outputs.len() <= send_port {
                self.nodes[sender]
                    .outputs
                    .resize(send_port + 1, LogicalPipeKey::null());
            }
            assert!(self.nodes[sender].outputs[send_port].is_null());
            self.nodes[sender].outputs[send_port] = pipe_key;
        }

        Ok(node_key)
    }

    /// Updates the states of the `seed` nodes, and of the nodes whose neighbouring port states
    /// change as a result, until a fixed point is reached. Returns the nodes whose state was
    /// updated.
    ///
    /// Pending nodes are updated in topological order, so that a node sees the updated states of
    /// its inputs.
    pub fn update_states(
        &mut self,
        seed: &PlHashSet<GraphNodeKey>,
        topo_index: &SecondaryMap<GraphNodeKey, usize>,
        node_states: &SecondaryMap<GraphNodeKey, StreamingExecutionState>,
        metrics: Option<&Mutex<GraphMetrics>>,
    ) -> PolarsResult<PlHashSet<GraphNodeKey>> {
        let mut to_update: BTreeSet<_> = seed.iter().map(|k| (topo_index[*k], *k)).collect();
        let mut updated = PlHashSet::default();

        let verbose = polars_config::config().verbose();

        let mut recv_state = Vec::new();
        let mut send_state = Vec::new();
        while let Some((_, node_key)) = to_update.pop_first() {
            updated.insert(node_key);
            let node = &mut self.nodes[node_key];

            // Get the states of nodes this node is connected to.
            recv_state.clear();
            send_state.clear();
            recv_state.extend(node.inputs.iter().map(|i| self.pipes[*i].send_state));
            send_state.extend(node.outputs.iter().map(|o| self.pipes[*o].recv_state));

            // Compute the new state of this node given its environment.
            if verbose {
                eprintln!(
                    "updating {}, before: {recv_state:?} {send_state:?}",
                    node.compute.name()
                );
            }
            let start = (metrics.is_some() || verbose).then(Instant::now);
            if let Some(lock) = metrics {
                lock.lock().start_state_update(node_key);
            }

            node.compute
                .update_state(&mut recv_state, &mut send_state, &node_states[node_key])?;
            let elapsed = start.map(|s| s.elapsed());
            if let Some(lock) = metrics {
                let is_done = recv_state.iter().all(|s| *s == PortState::Done)
                    && send_state.iter().all(|s| *s == PortState::Done);
                lock.lock()
                    .stop_state_update(node_key, elapsed.unwrap(), is_done);
            }
            if verbose {
                eprintln!(
                    "updating {}, after: {recv_state:?} {send_state:?} (took {:?})",
                    node.compute.name(),
                    elapsed.unwrap()
                );
            }

            // Propagate information.
            for (input, state) in node.inputs.iter().zip(recv_state.iter()) {
                let pipe = &mut self.pipes[*input];
                if pipe.recv_state != *state {
                    assert!(
                        pipe.recv_state != PortState::Done,
                        "implementation error: state transition from Done to Blocked/Ready attempted"
                    );
                    pipe.recv_state = *state;
                    to_update.insert((topo_index[pipe.sender], pipe.sender));
                }
            }

            for (output, state) in node.outputs.iter().zip(send_state.iter()) {
                let pipe = &mut self.pipes[*output];
                if pipe.send_state != *state {
                    assert!(
                        pipe.send_state != PortState::Done,
                        "implementation error: state transition from Done to Blocked/Ready attempted"
                    );
                    pipe.send_state = *state;
                    to_update.insert((topo_index[pipe.receiver], pipe.receiver));
                }
            }
        }
        Ok(updated)
    }
}

/// A node in the graph represents a computation performed on the stream of morsels
/// that flow through it.
pub struct GraphNode {
    pub compute: Box<dyn ComputeNode>,
    pub inputs: Vec<LogicalPipeKey>,
    pub outputs: Vec<LogicalPipeKey>,
}

/// A pipe sends data between nodes.
#[allow(unused)] // TODO: remove.
#[derive(Clone)]
pub struct LogicalPipe {
    // Node that we send data to.
    pub sender: GraphNodeKey,
    // Output location:
    // graph[x].output[i].send_port == i
    pub send_port: usize,
    pub send_state: PortState,

    // Node that we receive data from.
    pub receiver: GraphNodeKey,
    // Input location:
    // graph[x].inputs[i].recv_port == i
    pub recv_port: usize,
    pub recv_state: PortState,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug, PartialOrd, Ord)]
pub enum PortState {
    Blocked,
    Ready,
    Done,
}
