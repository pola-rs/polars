pub mod expr;
pub mod ir_graph;
pub mod ir_node_key;

use std::sync::Arc;

use ir_graph::{IRNodeEdgeKeys, build_ir_traversal_graph, unpack_edges_mut};
use polars_core::frame::UniqueKeepStrategy;
use polars_core::prelude::{PlIndexMap, PlIndexSet};
use polars_utils::arena::{Arena, Node};
use polars_utils::scratch_vec::ScratchVec;
use slotmap::{SlotMap, new_key_type};

use crate::dsl::{SinkTypeIR, UnionOptions};
use crate::plans::simplify_ordering::expr::{
    ExprOrderSimplifier, ObservableOrders, flags_at, is_order_insensitive_window, non_scalar_keys,
};
use crate::plans::simplify_ordering::ir_node_key::IRNodeKey;
use crate::plans::{FactPath, IRAggExpr, IRPlanSorted, is_scalar_ae};
use crate::prelude::{AExpr, IR};

#[derive(Default, Debug, Clone)]
pub enum Edge {
    #[default]
    Ordered,
    /// Only the query result observes the order. Windows that may reorder their rows (see
    /// `Expr::Over`) do not keep it, other nodes treat it as ordered.
    ResultOrdered,
    Unordered,
}

impl Edge {
    pub fn is_unordered(&self) -> bool {
        matches!(self, Self::Unordered)
    }

    pub fn is_result_ordered(&self) -> bool {
        matches!(self, Self::ResultOrdered)
    }

    /// Marks an ordered input edge as only observed by the result if the output edge is.
    fn pass_result_order(&mut self, out_edge: &Edge) {
        if out_edge.is_result_ordered() && matches!(self, Self::Ordered) {
            *self = Self::ResultOrdered;
        }
    }
}

new_key_type! {
    pub struct EdgeKey;
}

type EdgesMap = SlotMap<EdgeKey, Edge>;

pub fn simplify_and_fetch_orderings(
    roots: &[Node],
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
) -> (
    PlIndexMap<IRNodeKey, IRNodeEdgeKeys<EdgeKey>>,
    SlotMap<EdgeKey, Edge>,
) {
    let (mut ir_nodes_stack, mut ir_node_to_edges_map, mut all_edges_map, cache_updater) =
        build_ir_traversal_graph(roots, ir_arena);

    // Only plans where a node could take a fact path, and a scan could give the facts, need the
    // check after the pass.
    let fact_path_possible = fact_path_possible(&ir_nodes_stack, ir_arena);
    let all_nodes = fact_path_possible.then(|| ir_nodes_stack.clone());

    let eos_revisit_cache = &mut PlIndexMap::default();
    let ae_nodes_scratch = &mut ScratchVec::default();
    let mut deleted_idxs = vec![];

    let mut simplifier = SimplifyIRNodeOrder {
        ir_node_to_edges_map: &mut ir_node_to_edges_map,
        all_edges_map: &mut all_edges_map,
        ir_arena,
        expr_arena,
        eos_revisit_cache,
        ae_nodes_scratch,
    };

    for (i, node) in ir_nodes_stack.iter().copied().enumerate() {
        if simplifier.simplify_ir_node_orders(node) {
            deleted_idxs.push(i)
        }
    }

    for (i, node) in ir_nodes_stack.drain(..).enumerate().rev() {
        if deleted_idxs.last() == Some(&i) {
            deleted_idxs.pop();
            continue;
        }

        simplifier.simplify_ir_node_orders(node);
    }

    cache_updater.update_cache_nodes(ir_arena);

    // Scans whose output order is not observed may read out of order.
    for (key, edges) in ir_node_to_edges_map.iter() {
        if let Some(node) = key.node()
            && let IR::Scan { maintain_order, .. } = ir_arena.get_mut(node)
            && !edges.out_edges.is_empty()
            && edges
                .out_edges
                .iter()
                .all(|k| all_edges_map.get(*k).unwrap().is_unordered())
        {
            *maintain_order = false;
        }
    }

    // Rule (b) of the order rule (see `IRPlanSorted`): the scans a fact path needs the order of.
    // Decided on the flags this pass left, so it never keeps the order of anything else.
    if let Some(all_nodes) = all_nodes {
        pin_scans_for_fact_paths(roots, &all_nodes, ir_arena, expr_arena);
    }

    (ir_node_to_edges_map, all_edges_map)
}

struct SimplifyIRNodeOrder<'a> {
    ir_node_to_edges_map: &'a mut PlIndexMap<IRNodeKey, IRNodeEdgeKeys<EdgeKey>>,
    all_edges_map: &'a mut EdgesMap,
    ir_arena: &'a mut Arena<IR>,
    expr_arena: &'a mut Arena<AExpr>,
    eos_revisit_cache: &'a mut PlIndexMap<Node, ObservableOrders>,
    ae_nodes_scratch: &'a mut ScratchVec<Node>,
}

/// Could a node take a fact path, and a scan give it the facts?
fn fact_path_possible(nodes: &[Node], ir_arena: &Arena<IR>) -> bool {
    nodes
        .iter()
        .any(|n| matches!(ir_arena.get(*n), IR::Distinct { .. } | IR::GroupBy { .. }))
        && nodes
            .iter()
            .any(|n| matches!(ir_arena.get(*n), IR::Scan { .. }))
}

/// Turn on `maintain_order` for the scans that give a node its fact path, and only those.
///
/// A fact path needs a fact that depends on the order of a scan. Whether the fact holds depends
/// on the flags of the operators between (a join or distinct that keeps its order, say), which
/// the order pass has already set to what the plan observes. The pin never changes them: if the
/// fact needs an order that nothing else observes, the node stays on its general path rather
/// than keeping that order, which costs more than the path saves. Only the scans' flags change,
/// so lowering finds the same facts. A fact that holds without any scan's order (a sort, a
/// group_by output) needs no pin.
fn pin_scans_for_fact_paths(
    roots: &[Node],
    nodes: &[Node],
    ir_arena: &mut Arena<IR>,
    expr_arena: &Arena<AExpr>,
) {
    let as_flagged = IRPlanSorted::resolve_all(roots, ir_arena, expr_arena, false);
    let with_scans_ordered = IRPlanSorted::resolve_all(roots, ir_arena, expr_arena, true);
    let mut scans = PlIndexSet::default();
    let mut seen = PlIndexSet::default();
    for &n in nodes {
        let ir = ir_arena.get(n);
        if FactPath::select(ir, ir_arena, expr_arena, &with_scans_ordered).is_some()
            && FactPath::select(ir, ir_arena, expr_arena, &as_flagged).is_none()
        {
            collect_fact_scans(n, ir_arena, &mut seen, &mut scans);
        }
    }
    for node in scans {
        if let IR::Scan { maintain_order, .. } = ir_arena.get_mut(node) {
            *maintain_order = true;
        }
    }
}

/// The scans below `node` whose order its facts can come from.
fn collect_fact_scans(
    node: Node,
    ir_arena: &Arena<IR>,
    seen: &mut PlIndexSet<Node>,
    scans: &mut PlIndexSet<Node>,
) {
    use polars_defs::join::{JoinType, MaintainOrderJoin as MO};

    if !seen.insert(node) {
        return;
    }
    let ir = ir_arena.get(node);
    match ir {
        IR::Scan { .. } => {
            scans.insert(node);
        },
        // The rows are permuted: only the facts that don't depend on the order remain.
        IR::Sort { .. } => {},
        // The output rows follow one side.
        IR::Join {
            input_left,
            input_right,
            options,
            ..
        } => {
            let args = &options.args;
            let from_right = matches!(args.maintain_order, MO::Right | MO::RightLeft)
                && matches!(args.how, JoinType::Inner | JoinType::Right);
            collect_fact_scans(
                if from_right {
                    *input_right
                } else {
                    *input_left
                },
                ir_arena,
                seen,
                scans,
            );
        },
        _ => {
            for input in ir.inputs() {
                collect_fact_scans(input, ir_arena, seen, scans);
            }
        },
    }
}

impl SimplifyIRNodeOrder<'_> {
    /// Returns if the node was deleted.
    fn simplify_ir_node_orders(&mut self, current_ir_node: Node) -> bool {
        use ObservableOrders as O;

        let current_ir_node_edges = self
            .ir_node_to_edges_map
            .get(&IRNodeKey::new(current_ir_node, self.ir_arena))
            .unwrap();

        let IRNodeEdgeKeys {
            in_edges,
            out_edges,
            out_nodes: _,
        } = current_ir_node_edges;

        macro_rules! get_edge {
            ($edge_key:expr) => {
                self.all_edges_map.get($edge_key).unwrap()
            };
        }

        macro_rules! get_edge_mut {
            ($edge_key:expr) => {
                self.all_edges_map.get_mut($edge_key).unwrap()
            };
        }

        macro_rules! unpack_edges {
            ($total:literal) => {
                unpack_edges_mut::<EdgeKey, Edge, _, _, $total>(
                    current_ir_node_edges,
                    self.all_edges_map,
                )
                .unwrap()
            };
        }

        macro_rules! expr_order_simplifier {
            () => {{
                self.eos_revisit_cache.clear();
                ExprOrderSimplifier::new(self.expr_arena, self.eos_revisit_cache)
            }};
        }

        match self.ir_arena.get_mut(current_ir_node) {
            IR::Select { .. } | IR::HStack { .. } => {
                let (exprs, is_hstack) = match self.ir_arena.get_mut(current_ir_node) {
                    IR::Select { expr, .. } => (expr, false),
                    IR::HStack { exprs, schema, .. } => {
                        let v = schema.len() != exprs.len();
                        (exprs, v)
                    },
                    _ => unreachable!(),
                };

                let ([in_edge], [out_edge]) = unpack_edges!(2);

                let mut eos = expr_order_simplifier!();
                let ae_nodes_scratch = self.ae_nodes_scratch.get();

                ae_nodes_scratch.extend(exprs.iter().map(|eir| eir.node()));

                let exprs_observable_orders = eos.simplify_projected_exprs(
                    ae_nodes_scratch,
                    out_edge.is_unordered() && (in_edge.is_unordered() || !is_hstack),
                );

                let input_order_observe = ((exprs_observable_orders.contains(O::COLUMN)
                    || is_hstack)
                    && !out_edge.is_unordered())
                    || (is_hstack && exprs_observable_orders.contains(O::INDEPENDENT))
                    || eos.internally_observed_orders().contains(O::COLUMN);

                if !input_order_observe {
                    *in_edge = Edge::Unordered;
                } else if !((is_hstack && exprs_observable_orders.contains(O::INDEPENDENT))
                    || eos.internally_observed_orders().contains(O::COLUMN))
                {
                    in_edge.pass_result_order(out_edge);
                }

                if !exprs_observable_orders.contains(O::INDEPENDENT)
                    && (in_edge.is_unordered()
                        || !(is_hstack || exprs_observable_orders.contains(O::COLUMN)))
                {
                    *out_edge = Edge::Unordered;
                }
            },

            IR::Sort {
                input,
                by_column,
                slice,
                sort_options,
            } => {
                let ([in_edge], [out_edge]) = unpack_edges!(2);

                if let Some(kept) =
                    non_scalar_keys(by_column.iter().map(|e| e.node()), self.expr_arena)
                {
                    if kept.is_empty() {
                        let input = *input;
                        let Some((slice, _)) = *slice else {
                            *in_edge = out_edge.clone();
                            return self.unlink_node(current_ir_node, input);
                        };
                        *self.ir_arena.get_mut(current_ir_node) = IR::Slice { input, slice };
                        return self.simplify_ir_node_orders(current_ir_node);
                    }
                    *by_column = kept.iter().map(|&i| by_column[i].clone()).collect();
                    sort_options.descending = flags_at(&sort_options.descending, &kept);
                    sort_options.nulls_last = flags_at(&sort_options.nulls_last, &kept);
                }

                if out_edge.is_unordered() && slice.is_none() {
                    *in_edge = out_edge.clone();
                    let input = *input;
                    return self.unlink_node(current_ir_node, input);
                }

                let mut eos = expr_order_simplifier!();
                let ae_nodes_scratch = self.ae_nodes_scratch.get();

                ae_nodes_scratch.extend(by_column.iter().map(|eir| eir.node()));

                let key_exprs_observable_orders =
                    eos.simplify_projected_exprs(ae_nodes_scratch, false);

                if in_edge.is_unordered()
                    || !(sort_options.maintain_order
                        || eos.internally_observed_orders().contains(O::COLUMN)
                        || key_exprs_observable_orders.contains(O::INDEPENDENT))
                {
                    *in_edge = Edge::Unordered;
                    sort_options.maintain_order = false;
                }
            },

            IR::Filter {
                input: _,
                predicate,
            } => {
                let ([in_edge], [out_edge]) = unpack_edges!(2);

                let mut eos = expr_order_simplifier!();
                let predicate_observable_orders =
                    eos.simplify_projected_exprs(&[predicate.node()], false);

                if !(eos.internally_observed_orders().contains(O::COLUMN)
                    || predicate_observable_orders.contains(O::INDEPENDENT))
                {
                    if out_edge.is_unordered() {
                        *in_edge = Edge::Unordered;
                    } else {
                        in_edge.pass_result_order(out_edge);
                    }
                }

                if in_edge.is_unordered() {
                    *out_edge = Edge::Unordered;
                }
            },

            IR::GroupBy {
                input: _,
                keys,
                aggs,
                schema: _,
                maintain_order,
                options,
                apply,
            } => {
                let ([in_edge], [out_edge]) = unpack_edges!(2);

                // Put the implode in for the expr order optimizer.
                for agg in aggs.iter_mut() {
                    if !is_scalar_ae(agg.node(), self.expr_arena) {
                        agg.set_node(self.expr_arena.add(AExpr::Agg(IRAggExpr::Implode {
                            input: agg.node(),
                            maintain_order: true,
                        })));
                    }
                }

                let mut eos = expr_order_simplifier!();
                let ae_nodes_scratch = self.ae_nodes_scratch.get();

                ae_nodes_scratch.extend(keys.iter().map(|eir| eir.node()));
                let keys_observable = eos.simplify_projected_exprs(
                    ae_nodes_scratch,
                    in_edge.is_unordered() && !*maintain_order,
                );

                ae_nodes_scratch.clear();
                ae_nodes_scratch.extend(aggs.iter().map(|eir| eir.node()));
                eos.simplify_projected_exprs(ae_nodes_scratch, false);

                let order_observing_options =
                    apply.is_some() || options.is_dynamic() || options.is_rolling();

                if !(order_observing_options
                    || keys_observable.contains(O::INDEPENDENT)
                    || eos.internally_observed_orders().contains(O::COLUMN)
                    || (*maintain_order
                        && keys_observable.contains(O::COLUMN)
                        && (!out_edge.is_unordered() || options.slice.is_some())))
                {
                    *in_edge = Edge::Unordered;
                }

                if (out_edge.is_unordered() && options.slice.is_none())
                    || !*maintain_order
                    || (in_edge.is_unordered() && !keys_observable.contains(O::INDEPENDENT))
                {
                    *out_edge = Edge::Unordered;
                    *maintain_order = false;
                }
            },

            // The out edge is never marked unordered here: a reordered result can still expose
            // the order in which the rows were evaluated.
            IR::Window {
                order_by,
                exprs,
                maintain_order,
                ordered_eval,
                ..
            } => {
                let may_reorder = exprs.iter().all(|e| {
                    matches!(
                        self.expr_arena.get(e.node()),
                        AExpr::Over {
                            may_reorder: true,
                            ..
                        }
                    )
                });
                let ([in_edge], [out_edge]) = unpack_edges!(2);

                // Without `maintain_order` on the order key, rows with equal keys may be
                // evaluated in any order.
                let ties_in_input_order = order_by
                    .as_ref()
                    .is_none_or(|(_, options)| options.maintain_order);
                let observes = ties_in_input_order
                    && exprs
                        .iter()
                        .any(|e| !is_order_insensitive_window(e.node(), self.expr_arena));

                if out_edge.is_unordered() || (may_reorder && out_edge.is_result_ordered()) {
                    *maintain_order = false;
                }
                *ordered_eval = observes;

                if !observes {
                    if *maintain_order {
                        in_edge.pass_result_order(out_edge);
                    } else {
                        *in_edge = Edge::Unordered;
                    }
                }
            },

            IR::Distinct { input: _, options } => {
                use UniqueKeepStrategy as K;

                let ([in_edge], [out_edge]) = unpack_edges!(2);

                if !options.maintain_order || (out_edge.is_unordered() && options.slice.is_none()) {
                    options.maintain_order = false;
                    *out_edge = Edge::Unordered;
                }

                if in_edge.is_unordered()
                    || (!options.maintain_order
                        && match options.keep_strategy {
                            K::First | K::Last => false,
                            K::Any | K::None => true,
                        })
                {
                    options.maintain_order = false;

                    match options.keep_strategy {
                        K::First | K::Last => options.keep_strategy = K::Any,
                        K::Any | K::None => {},
                    };

                    *in_edge = Edge::Unordered;
                }
            },

            IR::Join {
                input_left: _,
                input_right: _,
                schema: _,
                options,
            } => {
                use polars_defs::join::JoinType;

                let ([in_edge_lhs, in_edge_rhs], [out_edge]) = unpack_edges!(3);

                let ae_nodes_scratch = self.ae_nodes_scratch.get();

                let mut eos = expr_order_simplifier!();
                ae_nodes_scratch.extend(options.options.left_on().map(|eir| eir.node()));
                let left_keys_observable = eos.simplify_projected_exprs(ae_nodes_scratch, false);
                // Sortedness hints on the keys pin the input order.
                let left_keys_pin_order = eos.internally_observed_orders().contains(O::COLUMN);

                ae_nodes_scratch.clear();
                let mut eos = expr_order_simplifier!();
                ae_nodes_scratch.extend(options.options.right_on().map(|eir| eir.node()));
                let right_keys_observable = eos.simplify_projected_exprs(ae_nodes_scratch, false);
                let right_keys_pin_order = eos.internally_observed_orders().contains(O::COLUMN);

                // Join keys should be elementwise.
                assert!(!(left_keys_observable | right_keys_observable).contains(O::INDEPENDENT));

                // Deliberately overrides the unordered edges set above.
                macro_rules! pin_key_orders {
                    () => {
                        if left_keys_pin_order {
                            *in_edge_lhs = Edge::Ordered;
                        }
                        if right_keys_pin_order {
                            *in_edge_rhs = Edge::Ordered;
                        }
                    };
                }

                #[cfg(feature = "asof_join")]
                if let JoinType::AsOf(_) = &options.args.how {
                    if in_edge_lhs.is_unordered()
                        || (out_edge.is_unordered()
                            && options.args.slice.is_none()
                            && in_edge_rhs.is_unordered())
                    {
                        *in_edge_lhs = Edge::Unordered;
                        *in_edge_rhs = Edge::Unordered;
                        *out_edge = Edge::Unordered;
                    }

                    pin_key_orders!();
                    return false;
                }

                use polars_defs::join::MaintainOrderJoin as JO;

                if (out_edge.is_unordered() && options.args.slice.is_none())
                    || options.args.maintain_order == JO::None
                {
                    *out_edge = Edge::Unordered;
                    *in_edge_lhs = Edge::Unordered;
                    *in_edge_rhs = Edge::Unordered;
                    Arc::make_mut(options).args.maintain_order = JO::None;
                }

                if in_edge_lhs.is_unordered() || options.args.maintain_order == JO::Right {
                    *in_edge_lhs = Edge::Unordered;

                    match options.args.maintain_order {
                        JO::Left => Arc::make_mut(options).args.maintain_order = JO::None,
                        JO::LeftRight | JO::RightLeft => {
                            Arc::make_mut(options).args.maintain_order = JO::Right
                        },
                        JO::None | JO::Right => {},
                    }
                }

                if in_edge_rhs.is_unordered()
                    || options.args.maintain_order == JO::Left
                    || match &options.args.how {
                        #[cfg(feature = "semi_anti_join")]
                        JoinType::Semi | JoinType::Anti => true,
                        _ => false,
                    }
                {
                    *in_edge_rhs = Edge::Unordered;

                    match options.args.maintain_order {
                        JO::Right => Arc::make_mut(options).args.maintain_order = JO::None,
                        JO::RightLeft | JO::LeftRight => {
                            Arc::make_mut(options).args.maintain_order = JO::Left
                        },
                        JO::None | JO::Left => {},
                    }
                }

                pin_key_orders!();
            },

            IR::Gather { .. } => {
                // Target is always order-sensitive.
                let ([_input_edge, idxs_edge], [out_edge]) = unpack_edges!(3);
                if out_edge.is_unordered() {
                    *idxs_edge = Edge::Unordered;
                }

                if idxs_edge.is_unordered() {
                    *out_edge = Edge::Unordered;
                }
            },

            IR::Union { inputs: _, options } => {
                assert_eq!(out_edges.len(), 1);

                let out_edge_key = *out_edges.first().unwrap();

                if !options.maintain_order
                    || (get_edge!(out_edge_key).is_unordered() && options.slice.is_none())
                {
                    options.maintain_order = false;
                    *get_edge_mut!(out_edge_key) = Edge::Unordered;
                    for k in in_edges.iter() {
                        *get_edge_mut!(*k) = Edge::Unordered;
                    }
                }

                // Note, having no ordered inputs still cannot de-order the out edge, since the rows
                // of each input are still ordered to fully appear before the next input.
            },

            #[cfg(feature = "merge_sorted")]
            IR::MergeSorted {
                input_left,
                input_right,
                ..
            } => {
                let ([in_edge_lhs, in_edge_rhs], [out_edge]) = unpack_edges!(3);

                if out_edge.is_unordered()
                    || (in_edge_lhs.is_unordered() && in_edge_rhs.is_unordered())
                {
                    *out_edge = Edge::Unordered;
                    *in_edge_lhs = Edge::Unordered;
                    *in_edge_rhs = Edge::Unordered;

                    let input_left = *input_left;
                    let input_right = *input_right;

                    self.ir_arena.replace(
                        current_ir_node,
                        IR::Union {
                            inputs: vec![input_left, input_right],
                            options: UnionOptions {
                                maintain_order: false,
                                ..Default::default()
                            },
                        },
                    );
                }
            },

            IR::MapFunction { input: _, function } => {
                let ([in_edge], [out_edge]) = unpack_edges!(2);

                if !function.observes_input_order()
                    && (!function.has_equal_order() || out_edge.is_unordered())
                {
                    *in_edge = Edge::Unordered;
                }

                if !function.is_order_producing(!in_edge.is_unordered())
                    && (in_edge.is_unordered() || !function.has_equal_order())
                {
                    *out_edge = Edge::Unordered;
                }
            },

            IR::HConcat { .. } | IR::Slice { .. } => {
                if in_edges.iter().all(|k| get_edge!(*k).is_unordered()) {
                    for k in out_edges.iter() {
                        *get_edge_mut!(*k) = Edge::Unordered
                    }
                }
            },

            IR::SimpleProjection { .. } => {
                let ([in_edge], [out_edge]) = unpack_edges!(2);

                if in_edge.is_unordered() || out_edge.is_unordered() {
                    *in_edge = Edge::Unordered;
                    *out_edge = Edge::Unordered;
                } else {
                    in_edge.pass_result_order(out_edge);
                }
            },

            IR::Cache { .. } => {
                assert_eq!(in_edges.len(), 1);

                if get_edge!(in_edges[0]).is_unordered() {
                    for k in out_edges.iter() {
                        *get_edge_mut!(*k) = Edge::Unordered
                    }
                } else if out_edges.iter().all(|k| get_edge!(*k).is_unordered()) {
                    *get_edge_mut!(in_edges[0]) = Edge::Unordered
                }
            },

            IR::Sink { input: _, payload } => {
                let ([in_edge], []) = unpack_edges!(1);

                let mut keys_pin_order = false;
                if let SinkTypeIR::Partitioned(options) = payload {
                    let mut eos = expr_order_simplifier!();
                    let ae_nodes_scratch = self.ae_nodes_scratch.get();

                    ae_nodes_scratch.extend(options.expr_irs_iter().map(|eir| eir.node()));
                    let observable = eos.simplify_projected_exprs(ae_nodes_scratch, false);

                    // Partition key exprs should be elementwise
                    assert!(!observable.contains(O::INDEPENDENT));
                    // Sortedness hints on the keys pin the input order.
                    keys_pin_order = eos.internally_observed_orders().contains(O::COLUMN);
                }

                if !keys_pin_order && (!payload.maintain_order() || in_edge.is_unordered()) {
                    *in_edge = Edge::Unordered;
                    payload.set_maintain_order(false);
                } else if !keys_pin_order && matches!(in_edge, Edge::Ordered) {
                    *in_edge = Edge::ResultOrdered;
                }
            },

            #[cfg(feature = "python")]
            IR::PythonScan { .. } => {},

            IR::Scan { .. }
            | IR::DataFrameScan { .. }
            | IR::UnoptimizedDispatch { .. }
            | IR::Recursive { .. }
            | IR::WorkingTableScan { .. }
            | IR::Resolver { .. } => {},
            IR::SinkMultiple { .. } | IR::Invalid => unreachable!(),
        };

        false
    }

    fn unlink_node(&mut self, current_ir_node: Node, input_to_current_ir_node: Node) -> bool {
        let current_ir_node_edges = self
            .ir_node_to_edges_map
            .get(&IRNodeKey::new(current_ir_node, self.ir_arena))
            .unwrap();

        let IRNodeEdgeKeys {
            out_nodes,
            in_edges,
            ..
        } = current_ir_node_edges;

        assert_eq!(out_nodes.len(), 1);
        assert_eq!(in_edges.len(), 1);

        let current_in_edge_key = in_edges[0];

        let consumer_node = out_nodes[0];

        let mut iter = self
            .ir_arena
            .get_mut(consumer_node)
            .inputs_mut()
            .enumerate()
            .filter(|(_, node)| **node == current_ir_node);

        let (consumer_node_input_idx, node) = iter.next().unwrap();
        *node = input_to_current_ir_node;
        assert!(iter.next().is_none());
        drop(iter);

        let [
            Some(IRNodeEdgeKeys {
                in_edges: consumer_node_in_edges,
                ..
            }),
            Some(IRNodeEdgeKeys {
                out_edges: out_edges_of_new_input_node,
                out_nodes: out_nodes_of_new_input_node,
                ..
            }),
        ] = self.ir_node_to_edges_map.get_disjoint_mut([
            &IRNodeKey::new(consumer_node, self.ir_arena),
            &IRNodeKey::new(input_to_current_ir_node, self.ir_arena),
        ])
        else {
            unreachable!()
        };

        let out_edge_idx_in_new_input_node = out_edges_of_new_input_node
            .iter()
            .position(|k| *k == current_in_edge_key)
            .unwrap();

        out_edges_of_new_input_node[out_edge_idx_in_new_input_node] =
            consumer_node_in_edges[consumer_node_input_idx];
        out_nodes_of_new_input_node[out_edge_idx_in_new_input_node] = consumer_node;

        true
    }
}
