#[cfg(feature = "python")]
use std::cell::LazyCell;
use std::ops::ControlFlow;
use std::pin::Pin;
use std::sync::Arc;

use futures::StreamExt;
use futures::stream::FuturesUnordered;
use polars_core::config::verbose;
use polars_core::error::PolarsResult;
use polars_core::runtime::ASYNC;
use polars_error::{polars_bail, polars_ensure};
use polars_utils::aliases::PlIndexSet;
use polars_utils::arena::{Arena, Node};
use polars_utils::async_utils::tokio_handle_ext::AbortOnDropHandle;
use polars_utils::pl_str::PlSmallStr;
#[cfg(feature = "python")]
use polars_utils::python_thread_pool::PyThreadPool;
use polars_utils::scratch_vec::ScratchVec;
use polars_utils::slice_enum::Slice;

use crate::dsl::dsl_resolver::{DslResolverTrait as _, ResolveDslArgs, ResolvedDsl};
use crate::plans::iterator::ArenaLpIter as _;
use crate::plans::optimizer::ir_traversal::ir_graph_traversal;
use crate::plans::optimizer::predicate_pushdown::combine_predicates;
use crate::plans::{AExpr, ExecutionHooks, IR, OptFlags, node_to_expr, optimize, to_alp};
use crate::traversal::visitor::{FnVisitors, SubtreeVisit};
use crate::utils::aexpr_to_leaf_names_iter;

pub(super) fn call_dsl_resolvers(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    opt_flags: OptFlags,
    hooks: ExecutionHooks,
) -> PolarsResult<()> {
    let mut resolve_tasks: FuturesUnordered<Pin<Box<dyn Future<Output = _> + Send>>> =
        FuturesUnordered::new();
    // We can have same args pointing to same cache. This means the same resolver was referenced
    // multiple times in the plan, but were not CSE'd, so we must split the caches.
    #[expect(clippy::disallowed_types)]
    let mut deshare_caches = polars_utils::aliases::PlHashSet::default();
    let mut deshared_cache_count: usize = 0;

    #[cfg(feature = "python")]
    let py_lazyframe_resolve_threadpool: LazyCell<Arc<PyThreadPool>> =
        LazyCell::new(|| Arc::new(PyThreadPool::new_scan_resolve_thread_pool()));

    let expr_arena_ref = &*expr_arena;

    match ir_graph_traversal(
        root,
        &mut FnVisitors::new(
            || (),
            |key, storage: &mut Arena<IR>, _| {
                let expr_arena = expr_arena_ref;

                match (|| {
                    let IR::Resolver {
                        resolver,
                        resolver_schema,
                        projection,
                        slice,
                        filters,
                        filter_drop_columns_idx,
                        resolved_dsl,
                        resolved_ir,
                    } = storage.get_mut(key)
                    else {
                        return Ok(());
                    };

                    let filter_drop_columns_idx = *filter_drop_columns_idx;

                    let args = ResolveDslArgs {
                        projection: projection.clone(),
                        slice: *slice,
                        filters: filters
                            .iter()
                            .map(|eir| node_to_expr(eir.node(), expr_arena))
                            .collect(),
                        filter_columns: filters
                            .iter()
                            .flat_map(|eir| aexpr_to_leaf_names_iter(eir.node(), expr_arena))
                            .collect::<PlIndexSet<&PlSmallStr>>()
                            .into_iter()
                            .cloned()
                            .collect(),
                        filter_drop_columns_idx,
                    };

                    let resolved_dsl_guard = resolved_dsl.lock().unwrap();
                    let prev_resolved_dsl = resolved_dsl_guard.get(&args);

                    if let Some(
                        prev_resolved_dsl @ ResolvedDsl {
                            version_key: None, ..
                        },
                    ) = prev_resolved_dsl
                    {
                        if resolved_ir.is_none() {
                            resolve_tasks.push(Box::pin(std::future::ready((
                                key,
                                args,
                                Ok(prev_resolved_dsl.clone()),
                            ))))
                        }

                        return Ok(());
                    }

                    let mut existing_resolved_version_key: Option<PlSmallStr> =
                        prev_resolved_dsl.and_then(|x| x.version_key.clone());

                    drop(resolved_dsl_guard);

                    if !deshare_caches
                        .insert((Arc::as_ptr(resolved_dsl) as *const _ as usize, args.clone()))
                    {
                        deshared_cache_count += 1;
                        existing_resolved_version_key = None;
                        *resolved_dsl = Default::default();

                        deshare_caches
                            .insert((Arc::as_ptr(resolved_dsl) as *const _ as usize, args.clone()));
                    }

                    let resolver = Arc::clone(resolver);

                    let resolve_fut = resolver.resolve_dsl(
                        args.clone(),
                        filters.clone(),
                        existing_resolved_version_key,
                        expr_arena,
                        resolver_schema.clone(),
                        #[cfg(feature = "python")]
                        Arc::clone(&py_lazyframe_resolve_threadpool),
                    )?;

                    let resolve_fut = AbortOnDropHandle(ASYNC.spawn(resolve_fut));
                    let resolve_fut =
                        Box::pin(async move { (key, args, resolve_fut.await.unwrap()) });

                    resolve_tasks.push(resolve_fut);

                    PolarsResult::Ok(())
                })() {
                    Ok(()) => ControlFlow::Continue(SubtreeVisit::Visit),
                    Err(err) => ControlFlow::Break(err),
                }
            },
            |_, _, _| ControlFlow::Continue(()),
        ),
        &mut vec![],
        &mut vec![],
        ir_arena,
    ) {
        ControlFlow::Continue(()) => {},
        ControlFlow::Break(err) => {
            drain_resolve_tasks(&mut resolve_tasks);
            return Err(err);
        },
    }

    let verbose = verbose();

    if verbose && deshared_cache_count > 0 {
        eprintln!("call_dsl_resolvers: split shared memory caches (n = {deshared_cache_count})")
    }

    if !resolve_tasks.is_empty() {
        if verbose {
            let n = resolve_tasks.len();
            eprintln!("call_dsl_resolvers: n_resolvers: {n}")
        }

        let out = ASYNC.block_in_place_on(async {
            let mut optimize_scratch = ScratchVec::default();

            while let Some((node, args, resolved)) = resolve_tasks.next().await {
                let resolved = resolved?;

                let IR::Resolver {
                    resolver: _,
                    resolver_schema,
                    projection,
                    slice,
                    filters,
                    filter_drop_columns_idx,
                    resolved_dsl,
                    resolved_ir,
                } = ir_arena.get(node)
                else {
                    unreachable!()
                };
                let resolver_schema = Arc::clone(resolver_schema);
                let projection = projection.clone();
                let slice = *slice;
                let filters = filters.clone();
                let filter_drop_columns_idx = *filter_drop_columns_idx;

                let ResolvedDsl {
                    dsl: Some(dsl),
                    version_key: _,
                    applied_filters,
                    slice_offset_applied,
                } = (if resolved.dsl.is_some() {
                    resolved_dsl
                        .lock()
                        .unwrap()
                        .insert(args.clone(), resolved.clone());
                    resolved
                } else {
                    let version_key = resolved.version_key.as_ref();
                    let guard = resolved_dsl.lock().unwrap();
                    let existing_resolved_dsl = guard.get(&args);
                    let existing_resolved_version_keys: PlIndexSet<PlSmallStr> = {
                        guard
                            .values()
                            .filter_map(|x| x.version_key.as_ref())
                            .chain(existing_resolved_dsl.and_then(|x| x.version_key.as_ref()))
                            .cloned()
                            .collect()
                    };

                    polars_ensure!(
                        existing_resolved_dsl
                        .as_ref()
                        .zip(version_key)
                        .is_some_and(|(l, r)| l.version_key.as_ref()  == Some(r)),
                        ComputeError:
                        "LazyFrame resolver returned None for the LazyFrame, \
                        and version key does not match or was not found: \
                        version_key: {version_key:?}, \
                        existing_resolved_version_keys: \
                        {existing_resolved_version_keys:?}"
                    );

                    if resolved_ir.is_some() {
                        if verbose {
                            eprintln!("call_dsl_resolvers: use existing version: {version_key:?}");
                        }
                        continue;
                    };

                    existing_resolved_dsl.unwrap().clone()
                })
                else {
                    unreachable!()
                };

                if let Some(&i) = applied_filters.iter().find(|&&i| i >= filters.len()) {
                    let n_filters = filters.len();
                    polars_bail!(
                        ShapeMismatch:
                        "index (i = {i}) contained in `applied_filters` out of bounds \
                        for n_filters = {n_filters}"
                    )
                }

                let mut ir_node = {
                    let mut opt_flags = opt_flags;
                    to_alp(dsl, expr_arena, ir_arena, &mut opt_flags)?
                };

                polars_ensure!(
                    !matches!(
                        ir_arena.get(ir_node),
                        IR::Sink { .. } | IR::SinkMultiple { .. }
                    ),
                    InvalidOperation: "LazyFrame resolver cannot return a sink"
                );

                let ir_node_schema = ir_arena.get(ir_node).schema(ir_arena).into_owned();

                // The resolver is only handed a `limit` (= offset + len), never the
                // offset, so it can never apply a non-zero offset itself. Predicate
                // pushdown therefore refuses to place filters on a resolver that already
                // carries a slice, which means we can always apply the slice here.
                debug_assert!(slice.is_none() || filters.is_empty());

                let slice = match slice {
                    Some(slice) if slice_offset_applied => slice.len().map(Slice::head),
                    slice => slice,
                };

                if let Some(slice) = slice {
                    ir_node = ir_arena.add(IR::Slice {
                        input: ir_node,
                        slice,
                    });
                }

                if let Some(eir) = combine_predicates(
                    filters
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| !applied_filters.contains(i))
                        .map(|(_, x)| x)
                        .cloned(),
                    expr_arena,
                ) {
                    ir_node = ir_arena.add(IR::Filter {
                        input: ir_node,
                        predicate: eir,
                    });
                }

                if let Some(mut projection) = projection.as_deref() {
                    if let Some(filter_drop_columns_idx) = filter_drop_columns_idx {
                        projection = &projection[..filter_drop_columns_idx];
                    }

                    let schema = ir_arena
                        .get(ir_node)
                        .schema(ir_arena)
                        .try_project(projection)?;

                    ir_node = ir_arena.add(IR::SimpleProjection {
                        input: ir_node,
                        columns: Arc::new(schema),
                    });
                } else {
                    if let Some(name) = resolver_schema
                        .iter_names()
                        .find(|name| !ir_node_schema.contains(name))
                    {
                        polars_bail!(
                            SchemaMismatch:
                            "column name '{name}' declared in the schema of the resolver \
                            is missing from the resolved plan \
                            (resolver_schema: {resolver_schema:?})"
                        )
                    }

                    if let Some(name) = ir_node_schema
                        .iter_names()
                        .find(|name| !resolver_schema.contains(name))
                    {
                        polars_bail!(
                            SchemaMismatch:
                            "encountered column name '{name}' in resolved plan that \
                            was not declared in the schema of the resolver \
                            (resolver_schema: {resolver_schema:?})"
                        )
                    }
                }

                ir_node = optimize(
                    ir_node,
                    opt_flags,
                    ir_arena,
                    expr_arena,
                    optimize_scratch.get(),
                    hooks,
                )?;

                let IR::Resolver { resolved_ir, .. } = ir_arena.get_mut(node) else {
                    unreachable!()
                };

                *resolved_ir = Some(ir_node);
            }

            PolarsResult::Ok(())
        });
        if out.is_err() {
            drain_resolve_tasks(&mut resolve_tasks);
        }
        out?;
    }

    Ok(())
}

/// Puts the resolved plan of every resolver in the place of its `IR::Resolver`, as
/// `expand_datasets` does for the scans of datasets.
///
/// For planners that only know the nodes that run, such as a distributed one. Call it on an
/// optimized plan: resolvers that are not resolved yet are left as they are.
pub fn inline_resolved(root: Node, ir_arena: &mut Arena<IR>) {
    let resolved: Vec<(Node, Node)> = ir_arena
        .iter(root)
        .filter_map(|(node, ir)| match ir {
            IR::Resolver {
                resolved_ir: Some(resolved),
                ..
            } => Some((node, *resolved)),
            _ => None,
        })
        .collect();

    // Parents come before their inputs. Go backwards, for a resolver that resolved to another.
    for (node, resolved) in resolved.into_iter().rev() {
        let ir = ir_arena.get(resolved).clone();
        ir_arena.replace(node, ir);
    }
}

/// Waits (a bounded time, [`crate::utils::RESOLVER_DRAIN_TIMEOUT`]) for the resolvers still running
/// when another one failed. A resolver may call a plugin on a blocking thread, which can't be
/// aborted: it should not keep running after the query has returned its error, but one that never
/// returns must not hang the error.
fn drain_resolve_tasks<T>(
    resolve_tasks: &mut FuturesUnordered<Pin<Box<dyn Future<Output = T> + Send>>>,
) {
    if !resolve_tasks.is_empty()
        && ASYNC.block_in_place_on(crate::utils::drain_bounded(resolve_tasks))
        && verbose()
    {
        eprintln!("call_dsl_resolvers: gave up waiting for resolvers still running after an error");
    }
}

#[cfg(test)]
mod tests {
    use polars_buffer::Buffer;
    use polars_core::df;
    use polars_core::schema::Schema;

    use super::*;
    use crate::dsl::UnionOptions;
    use crate::dsl::dsl_resolver::DslResolver;

    /// A scan of one row, `a` = `value`.
    fn scan(value: i64, ir_arena: &mut Arena<IR>) -> Node {
        let df = df!("a" => [value]).unwrap();
        ir_arena.add(IR::DataFrameScan {
            schema: df.schema().clone(),
            df: Arc::new(df),
            output_schema: None,
        })
    }

    fn head(input: Node, len: usize, ir_arena: &mut Arena<IR>) -> Node {
        ir_arena.add(IR::Slice {
            input,
            slice: Slice::head(len),
        })
    }

    fn union(inputs: Vec<Node>, ir_arena: &mut Arena<IR>) -> Node {
        ir_arena.add(IR::Union {
            inputs,
            options: UnionOptions::default(),
        })
    }

    fn resolver(resolved_ir: Option<Node>, ir_arena: &mut Arena<IR>) -> Node {
        let resolver_schema = df!("a" => [0i64]).unwrap().schema().clone();
        ir_arena.add(IR::Resolver {
            resolver: Arc::new(DslResolver::placeholder()),
            resolver_schema,
            projection: None,
            slice: None,
            filters: Buffer::new(),
            filter_drop_columns_idx: None,
            resolved_dsl: Default::default(),
            resolved_ir,
        })
    }

    /// The plan below `node`, e.g. `union(scan 1, head 2(scan 3))`.
    fn plan(node: Node, ir_arena: &Arena<IR>) -> String {
        let ir = ir_arena.get(node);
        let name = match ir {
            IR::DataFrameScan { df, .. } => {
                let value = df.column("a").unwrap().i64().unwrap().get(0).unwrap();
                return format!("scan {value}");
            },
            IR::Slice { slice, .. } => format!("head {}", slice.len().unwrap()),
            IR::Union { .. } => "union".to_string(),
            IR::Resolver { .. } => "resolver".to_string(),
            ir => panic!("unexpected node: {}", ir.name()),
        };
        let inputs: Vec<String> = ir.inputs().map(|input| plan(input, ir_arena)).collect();
        format!("{name}({})", inputs.join(", "))
    }

    fn schema(node: Node, ir_arena: &Arena<IR>) -> Arc<Schema> {
        ir_arena.get(node).schema(ir_arena).into_owned()
    }

    /// Checks the plan before and after inlining, and that the schema stays the same.
    #[track_caller]
    fn check(root: Node, ir_arena: &mut Arena<IR>, before: &str, after: &str) {
        assert_eq!(plan(root, ir_arena), before);
        let schema_before = schema(root, ir_arena);

        inline_resolved(root, ir_arena);

        assert_eq!(plan(root, ir_arena), after);
        assert_eq!(schema(root, ir_arena), schema_before);
    }

    #[test]
    fn inline_resolved_at_the_root() {
        let ir_arena = &mut Arena::new();
        let resolved = scan(1, ir_arena);
        let resolved = head(resolved, 5, ir_arena);
        let root = resolver(Some(resolved), ir_arena);

        check(root, ir_arena, "resolver(head 5(scan 1))", "head 5(scan 1)");
    }

    #[test]
    fn inline_resolved_below_other_nodes() {
        let ir_arena = &mut Arena::new();
        let resolved = scan(1, ir_arena);
        let left = resolver(Some(resolved), ir_arena);
        let left = head(left, 5, ir_arena);
        let right = scan(2, ir_arena);
        let root = union(vec![left, right], ir_arena);

        check(
            root,
            ir_arena,
            "union(head 5(resolver(scan 1)), scan 2)",
            "union(head 5(scan 1), scan 2)",
        );
    }

    #[test]
    fn inline_resolved_nested() {
        let ir_arena = &mut Arena::new();
        let mut root = scan(1, ir_arena);
        for _ in 0..3 {
            root = resolver(Some(root), ir_arena);
        }
        check(
            root,
            ir_arena,
            "resolver(resolver(resolver(scan 1)))",
            "scan 1",
        );

        // Also with a node between the resolvers.
        let inner = scan(1, ir_arena);
        let inner = resolver(Some(inner), ir_arena);
        let between = head(inner, 5, ir_arena);
        let root = resolver(Some(between), ir_arena);
        check(
            root,
            ir_arena,
            "resolver(head 5(resolver(scan 1)))",
            "head 5(scan 1)",
        );
    }

    #[test]
    fn inline_resolved_with_two_parents() {
        // The inner resolver is reached on its own and through the outer one, in both orders.
        for outer_first in [true, false] {
            let ir_arena = &mut Arena::new();
            let resolved = scan(1, ir_arena);
            let inner = resolver(Some(resolved), ir_arena);
            let outer = resolver(Some(inner), ir_arena);
            let sliced = head(inner, 5, ir_arena);

            let (inputs, before, after) = if outer_first {
                (
                    vec![outer, sliced],
                    "union(resolver(resolver(scan 1)), head 5(resolver(scan 1)))",
                    "union(scan 1, head 5(scan 1))",
                )
            } else {
                (
                    vec![sliced, outer],
                    "union(head 5(resolver(scan 1)), resolver(resolver(scan 1)))",
                    "union(head 5(scan 1), scan 1)",
                )
            };
            let root = union(inputs, ir_arena);

            check(root, ir_arena, before, after);
        }
    }

    #[test]
    fn inline_resolved_keeps_unresolved() {
        let ir_arena = &mut Arena::new();
        let unresolved = resolver(None, ir_arena);
        check(unresolved, ir_arena, "resolver()", "resolver()");

        // Next to a resolved one, and as what another one resolved to.
        let resolved = scan(1, ir_arena);
        let resolved = resolver(Some(resolved), ir_arena);
        let outer = resolver(Some(unresolved), ir_arena);
        let root = union(vec![unresolved, resolved, outer], ir_arena);
        check(
            root,
            ir_arena,
            "union(resolver(), resolver(scan 1), resolver(resolver()))",
            "union(resolver(), scan 1, resolver())",
        );
    }
}
