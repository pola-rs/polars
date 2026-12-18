use std::collections::BTreeSet;

use polars_utils::aliases::PlHashSet;
use slotmap::SecondaryMap;

use crate::graph::{Graph, GraphNodeKey, PortState};
use crate::nodes::NodeMemoryUsage;

/// How much we prefer to run an accumulating node, compared in order:
/// 1. the number of its outputs ready to be consumed, so the result is not held;
/// 2. the number of nodes holding data it reads from (see [`PhaseScheduler::held_upstream`]), so
///    that data can be released;
/// 3. the number of non-bounded nodes downstream (see
///    [`PhaseScheduler::non_bounded_downstream`]), so a short branch does not hold its result
///    while a long branch is processed;
/// 4. its number of outputs, so in-memory sinks (which have none) run last.
type Preference = (usize, usize, usize, usize);

/// Tracks which nodes can run in the next phase.
///
/// It is updated after every round of state updates, for only the nodes whose state was updated.
pub struct PhaseScheduler {
    topo_index: SecondaryMap<GraphNodeKey, usize>,

    /// For each node, the number of [`NodeMemoryUsage::HoldingUntilDone`] or
    /// [`NodeMemoryUsage::Draining`] nodes among itself and its inputs through pipes ready on both
    /// sides, recursively. A node reachable through several such paths is counted once per path.
    held_upstream: SecondaryMap<GraphNodeKey, usize>,

    /// For each node, the largest number of nodes that are not [`NodeMemoryUsage::Bounded`] on a
    /// path from that node (inclusive) to a node without outputs.
    non_bounded_downstream: SecondaryMap<GraphNodeKey, usize>,

    /// The runnable phase sinks, that is nodes which only have blocked output ports and have at
    /// least one input pipe that is ready on both sides.
    other_sinks: BTreeSet<GraphNodeKey>,
    accumulating_sinks: BTreeSet<(Preference, GraphNodeKey)>,
    accumulating_preference: SecondaryMap<GraphNodeKey, Preference>,
    num_accumulating_sinks_with_outputs: usize,
}

impl PhaseScheduler {
    pub fn new(graph: &Graph) -> Self {
        Self {
            topo_index: topological_index(graph),
            held_upstream: SecondaryMap::new(),
            non_bounded_downstream: SecondaryMap::new(),
            other_sinks: BTreeSet::new(),
            accumulating_sinks: BTreeSet::new(),
            accumulating_preference: SecondaryMap::new(),
            num_accumulating_sinks_with_outputs: 0,
        }
    }

    /// Numbers the nodes such that every node comes after the nodes it reads from.
    pub fn topo_index(&self) -> &SecondaryMap<GraphNodeKey, usize> {
        &self.topo_index
    }

    /// Updates the tracked state after the states of the given nodes were updated. Must be called
    /// with all nodes the first time.
    pub fn update(&mut self, graph: &Graph, updated: &PlHashSet<GraphNodeKey>) {
        let mut changed = updated.clone();
        self.update_held_upstream(graph, updated, &mut changed);
        self.update_non_bounded_downstream(graph, updated, &mut changed);
        for node_key in changed {
            self.update_phase_sink(graph, node_key);
        }
    }

    /// Returns the phase sinks to run in the next phase: all of them, except that at most one
    /// accumulating node is chosen, unless all accumulating nodes left are sinks (in-memory sinks):
    /// we gain nothing by only running a subset of those.
    pub fn phase_sinks_to_run(&self) -> Vec<GraphNodeKey> {
        let mut to_run: Vec<_> = self.other_sinks.iter().copied().collect();
        if self.num_accumulating_sinks_with_outputs == 0 {
            to_run.extend(self.accumulating_sinks.iter().map(|(_, k)| *k));
        } else {
            to_run.push(self.accumulating_sinks.last().unwrap().1);
        }
        to_run
    }

    /// Recomputes [`Self::held_upstream`] in topological order, so that each node is recomputed
    /// at most once, after all its inputs. Adds the nodes whose count changed to `changed`.
    fn update_held_upstream(
        &mut self,
        graph: &Graph,
        updated: &PlHashSet<GraphNodeKey>,
        changed: &mut PlHashSet<GraphNodeKey>,
    ) {
        let mut queue: BTreeSet<_> = updated.iter().map(|k| (self.topo_index[*k], *k)).collect();
        while let Some((_, key)) = queue.pop_first() {
            let node = &graph.nodes[key];
            let mut n = matches!(
                node.compute.memory_usage(),
                NodeMemoryUsage::HoldingUntilDone | NodeMemoryUsage::Draining
            ) as usize;
            for pipe_key in &node.inputs {
                let pipe = &graph.pipes[*pipe_key];
                if pipe.send_state == PortState::Ready && pipe.recv_state == PortState::Ready {
                    n = n.saturating_add(self.held_upstream[pipe.sender]);
                }
            }

            if self.held_upstream.insert(key, n) != Some(n) {
                changed.insert(key);
                for pipe_key in &node.outputs {
                    let receiver = graph.pipes[*pipe_key].receiver;
                    queue.insert((self.topo_index[receiver], receiver));
                }
            }
        }
    }

    /// Recomputes [`Self::non_bounded_downstream`] in reverse topological order, so that each node
    /// is recomputed at most once, after all its outputs. Adds the nodes whose count changed to
    /// `changed`.
    fn update_non_bounded_downstream(
        &mut self,
        graph: &Graph,
        updated: &PlHashSet<GraphNodeKey>,
        changed: &mut PlHashSet<GraphNodeKey>,
    ) {
        let mut queue: BTreeSet<_> = updated.iter().map(|k| (self.topo_index[*k], *k)).collect();
        while let Some((_, key)) = queue.pop_last() {
            let node = &graph.nodes[key];
            let mut d = 0;
            for pipe_key in &node.outputs {
                d = d.max(self.non_bounded_downstream[graph.pipes[*pipe_key].receiver]);
            }
            d += (node.compute.memory_usage() != NodeMemoryUsage::Bounded) as usize;

            if self.non_bounded_downstream.insert(key, d) != Some(d) {
                changed.insert(key);
                for pipe_key in &node.inputs {
                    let sender = graph.pipes[*pipe_key].sender;
                    queue.insert((self.topo_index[sender], sender));
                }
            }
        }
    }

    fn update_phase_sink(&mut self, graph: &Graph, node_key: GraphNodeKey) {
        let node = &graph.nodes[node_key];
        self.other_sinks.remove(&node_key);
        if let Some(preference) = self.accumulating_preference.remove(node_key) {
            self.accumulating_sinks.remove(&(preference, node_key));
            self.num_accumulating_sinks_with_outputs -= !node.outputs.is_empty() as usize;
        }

        // TODO: how does the multiplexer fit into this?
        let only_has_blocked_outputs = node
            .outputs
            .iter()
            .all(|o| graph.pipes[*o].send_state == PortState::Blocked);
        let has_input_ready = node.inputs.iter().any(|i| {
            graph.pipes[*i].send_state == PortState::Ready
                && graph.pipes[*i].recv_state == PortState::Ready
        });
        if !only_has_blocked_outputs || !has_input_ready {
            return;
        }

        if node.compute.memory_usage() == NodeMemoryUsage::Accumulating {
            let num_outputs_ready_to_recv = node
                .outputs
                .iter()
                .filter(|o| graph.pipes[**o].recv_state == PortState::Ready)
                .count();
            let preference = (
                num_outputs_ready_to_recv,
                self.held_upstream[node_key],
                self.non_bounded_downstream[node_key],
                node.outputs.len(),
            );
            self.accumulating_sinks.insert((preference, node_key));
            self.accumulating_preference.insert(node_key, preference);
            self.num_accumulating_sinks_with_outputs += !node.outputs.is_empty() as usize;
        } else {
            self.other_sinks.insert(node_key);
        }
    }
}

/// Numbers the nodes such that every node comes after the nodes it reads from.
fn topological_index(graph: &Graph) -> SecondaryMap<GraphNodeKey, usize> {
    let mut num_inputs_left: SecondaryMap<GraphNodeKey, usize> = graph
        .nodes
        .iter()
        .map(|(k, n)| (k, n.inputs.len()))
        .collect();
    let mut ready: Vec<_> = graph
        .nodes
        .iter()
        .filter(|(_, n)| n.inputs.is_empty())
        .map(|(k, _)| k)
        .collect();
    let mut index = SecondaryMap::new();
    while let Some(key) = ready.pop() {
        index.insert(key, index.len());
        for pipe_key in &graph.nodes[key].outputs {
            let receiver = graph.pipes[*pipe_key].receiver;
            let left = &mut num_inputs_left[receiver];
            *left -= 1;
            if *left == 0 {
                ready.push(receiver);
            }
        }
    }
    assert!(
        index.len() == graph.nodes.len(),
        "streaming graph has a cycle"
    );
    index
}
