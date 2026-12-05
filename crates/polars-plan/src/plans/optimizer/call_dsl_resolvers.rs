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

use crate::dsl::dsl_resolver::{DslResolver, DslResolverTrait as _, ResolveDslArgs, ResolvedDsl};
use crate::plans::optimizer::ir_traversal::ir_graph_traversal;
use crate::plans::optimizer::predicate_pushdown::combine_predicates;
use crate::plans::{AExpr, ExecutionHooks, IR, OptFlags, node_to_expr, optimize, to_alp};
use crate::traversal::visitor::{FnVisitors, SubtreeVisit};
use crate::utils::aexpr_to_leaf_names_iter;

/// The unresolved resolver nodes reached only under joins that opt in to being resolved before join ordering.
#[expect(clippy::disallowed_types)]
pub(super) fn resolvers_before_join_order(
    root: Node,
    ir_arena: &Arena<IR>,
) -> PolarsResult<polars_utils::aliases::PlHashSet<Node>> {
    #[expect(clippy::disallowed_types)]
    let mut visited = polars_utils::aliases::PlHashSet::<(Node, bool)>::default();
    let mut selected = polars_utils::aliases::PlHashSet::default();
    let mut rejected = polars_utils::aliases::PlHashSet::<Node>::default();
    let mut stack = vec![(root, false)];
    let mut inputs = vec![];
    // Every resolver node reached, with the address of its cache of resolved plans.
    let mut resolver_caches = vec![];

    while let Some((node, under_join)) = stack.pop() {
        if !visited.insert((node, under_join)) {
            continue;
        }
        let ir = ir_arena.get(node);
        if let IR::Resolver { resolved_dsl, .. } = ir {
            resolver_caches.push((node, Arc::as_ptr(resolved_dsl) as *const () as usize));
        }
        if under_join
            && let IR::Resolver {
                resolver,
                resolved_ir: None,
                ..
            } = ir
            && !selected.contains(&node)
            && !rejected.contains(&node)
        {
            if resolver.resolve_before_join_order()? {
                selected.insert(node);
            } else {
                rejected.insert(node);
            }
        }
        let under_join = under_join || matches!(ir, IR::Join { .. });
        inputs.clear();
        ir.copy_inputs(&mut inputs);
        stack.extend(inputs.iter().map(|&input| (input, under_join)));
    }

    // A node also reached outside a join would be resolved (without projection) for that parent
    // too, so resolve it late with the rest. So would one that shares its cache of resolved plans
    // with such a node: they were not CSE'd, and the cache must not make them one call. Neither
    // applies to a resolver that is CSE-equal to itself: it declares one result valid for all.
    let mut shareable = polars_utils::aliases::PlHashSet::default();
    for &node in selected.iter() {
        if let IR::Resolver { resolver, .. } = ir_arena.get(node)
            && resolver.cse_eq(resolver)?
        {
            shareable.insert(node);
        }
    }
    selected.retain(|node| shareable.contains(node) || !visited.contains(&(*node, false)));
    let shared: polars_utils::aliases::PlHashSet<usize> = resolver_caches
        .iter()
        .filter(|(node, _)| !selected.contains(node))
        .map(|&(_, cache)| cache)
        .collect();
    selected.retain(|node| {
        shareable.contains(node)
            || resolver_caches
                .iter()
                .all(|&(n, cache)| n != *node || !shared.contains(&cache))
    });
    Ok(selected)
}

/// The versioned resolved plans kept per resolver cache (one per distinct set of arguments).
/// Unversioned ones are never evicted: the resolver returned them once and is not called again.
const MAX_CACHED_RESOLVES: usize = 64;

thread_local! {
    static DEFERRED_AFTER_RESOLVE: std::cell::RefCell<Option<Vec<Arc<DslResolver>>>> =
        const { std::cell::RefCell::new(None) };
}

/// Puts the deferred resolvers of a thread back, also when unwinding.
struct RestoreDeferred(Option<Vec<Arc<DslResolver>>>);

impl Drop for RestoreDeferred {
    fn drop(&mut self) {
        DEFERRED_AFTER_RESOLVE.set(self.0.take());
    }
}

/// Runs `plan`, collecting the resolvers that would be notified once they ran (see
/// [`notify_resolvers`]) instead of notifying them on this thread: the caller does it, on its own.
pub fn defer_after_resolve<T>(plan: impl FnOnce() -> T) -> (T, Vec<Arc<DslResolver>>) {
    let _restore = RestoreDeferred(DEFERRED_AFTER_RESOLVE.replace(Some(vec![])));
    let out = plan();
    let deferred = DEFERRED_AFTER_RESOLVE.take().unwrap_or_default();
    (out, deferred)
}

/// Runs `f` as a planning entry of its own: what it plans notifies its resolvers itself, not
/// through the deferral of a query that is planning on this thread (a plan-time callback that
/// collects another query).
pub fn without_deferred_after_resolve<T>(f: impl FnOnce() -> T) -> T {
    let _restore = RestoreDeferred(DEFERRED_AFTER_RESOLVE.take());
    f()
}

/// Tells the resolvers that the resolvers of a plan have run, on this thread. An error stops the
/// query before it has any effect.
pub fn notify_resolvers(resolvers: &[Arc<DslResolver>]) -> PolarsResult<()> {
    let mut notified = PlIndexSet::default();
    for resolver in resolvers {
        if notified.insert(Arc::as_ptr(resolver)) {
            resolver.after_resolve()?;
        }
    }
    Ok(())
}

/// [`notify_resolvers`] on this thread, or, inside [`defer_after_resolve`], at its caller's.
pub fn notify_or_defer_resolvers(resolvers: &[Arc<DslResolver>]) -> PolarsResult<()> {
    let deferred = DEFERRED_AFTER_RESOLVE.with_borrow_mut(|d| match d {
        Some(d) => {
            d.extend(resolvers.iter().cloned());
            true
        },
        None => false,
    });
    if deferred {
        Ok(())
    } else {
        notify_resolvers(resolvers)
    }
}

/// Calls the resolvers. With `only`, just those nodes.
#[expect(clippy::disallowed_types)]
pub(super) fn call_dsl_resolvers(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    opt_flags: OptFlags,
    hooks: ExecutionHooks,
    only: Option<&polars_utils::aliases::PlHashSet<Node>>,
) -> PolarsResult<()> {
    let mut resolve_tasks: FuturesUnordered<Pin<Box<dyn Future<Output = _>>>> =
        FuturesUnordered::new();
    // We can have same args pointing to same cache. This means the same resolver was referenced
    // multiple times in the plan, but were not CSE'd, so we must split the caches.
    #[expect(clippy::disallowed_types)]
    let mut deshare_caches = polars_utils::aliases::PlHashSet::default();
    let mut deshared_cache_count: usize = 0;

    #[cfg(feature = "python")]
    let py_lazyframe_resolve_threadpool: LazyCell<Arc<PyThreadPool>> =
        LazyCell::new(|| Arc::new(PyThreadPool::new_scan_resolve_thread_pool()));

    let mut resolvers_ran = vec![];

    let expr_arena_ref = &*expr_arena;

    match ir_graph_traversal(
        root,
        &mut FnVisitors::new(
            || (),
            |key, storage: &mut Arena<IR>, _| {
                let expr_arena = expr_arena_ref;

                match (|| {
                    if only.is_some_and(|only| !only.contains(&key)) {
                        return Ok(());
                    }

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

                    // Resolved by the pass before join ordering.
                    if resolved_ir.is_some() {
                        return Ok(());
                    }

                    let filter_drop_columns_idx = *filter_drop_columns_idx;

                    resolvers_ran.push(Arc::clone(resolver));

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
                                None,
                            ))))
                        }

                        return Ok(());
                    }

                    let mut existing_resolved_version_key: Option<PlSmallStr> =
                        prev_resolved_dsl.and_then(|x| x.version_key.clone());

                    // Kept for the completion below: the cache may evict it meanwhile.
                    let prior_resolved_dsl = prev_resolved_dsl.cloned();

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
                    let resolve_fut = Box::pin(async move {
                        (key, args, resolve_fut.await.unwrap(), prior_resolved_dsl)
                    });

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

            while let Some((node, args, resolved, prior_resolved_dsl)) = resolve_tasks.next().await
            {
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
                    let mut cache = resolved_dsl.lock().unwrap();
                    // Re-insert to make it the newest, then drop the oldest versioned ones: a
                    // scan reused for many filter values must not retain all their plans.
                    cache.shift_remove(&args);
                    let inserted_versioned = resolved.version_key.is_some();
                    cache.insert(args.clone(), resolved.clone());
                    // Eviction keeps at most `MAX_CACHED_RESOLVES` versioned entries, so only
                    // inserting a versioned one can exceed it, by one: count only then (an
                    // unversioned resolver inserts without scanning the cache).
                    if inserted_versioned && cache.len() > MAX_CACHED_RESOLVES {
                        let n_versioned =
                            cache.values().filter(|x| x.version_key.is_some()).count();
                        if n_versioned > MAX_CACHED_RESOLVES {
                            let idx = cache
                                .values()
                                .position(|x| x.version_key.is_some())
                                .unwrap();
                            cache.shift_remove_index(idx);
                        }
                    }
                    drop(cache);
                    resolved
                } else {
                    let version_key = resolved.version_key.as_ref();
                    let guard = resolved_dsl.lock().unwrap();
                    let existing_resolved_dsl = prior_resolved_dsl.as_ref().or(guard.get(&args));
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

                    // Parents have cached the schema of the resolver, which a plan that
                    // orders the columns differently must not change.
                    if !ir_node_schema.iter_names().eq(resolver_schema.iter_names()) {
                        let columns = ir_node_schema.try_project(resolver_schema.iter_names())?;
                        ir_node = ir_arena.add(IR::SimpleProjection {
                            input: ir_node,
                            columns: Arc::new(columns),
                        });
                    }
                }

                // Common subexpression elimination must run once, in the outermost `optimize`,
                // after the late projection pushdown. Run here, it would leave CSE temporaries in
                // the resolved plan, which that pass treats as frame-height columns (`len()`
                // pushed to the scan). The outer pass descends into `resolved_ir`. Clearing it
                // here also covers nested resolvers and keeps the temporary names unique.
                let nested_opt_flags = opt_flags & !OptFlags::COMM_SUBEXPR_ELIM;

                ir_node = optimize(
                    ir_node,
                    nested_opt_flags,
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

    // Let the resolvers react to what the others did (a Python one issues its queued warnings),
    // before anything executes: an error stops the query before it has any effect, such as
    // writing a sink. A planner that runs off the caller's thread defers this to it.
    notify_or_defer_resolvers(&resolvers_ran)?;

    Ok(())
}

/// Waits (a bounded time, [`crate::utils::RESOLVER_DRAIN_TIMEOUT`]) for the resolvers still running
/// when another one failed. A resolver may call a plugin on a blocking thread, which can't be
/// aborted: it should not keep running after the query has returned its error, but one that never
/// returns must not hang the error.
fn drain_resolve_tasks<T>(resolve_tasks: &mut FuturesUnordered<Pin<Box<dyn Future<Output = T>>>>) {
    if !resolve_tasks.is_empty()
        && ASYNC.block_in_place_on(crate::utils::drain_bounded(resolve_tasks))
        && verbose()
    {
        eprintln!("call_dsl_resolvers: gave up waiting for resolvers still running after an error");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deferral_is_restored_after_a_panic_and_a_nested_entry() {
        let panicked = std::panic::catch_unwind(|| defer_after_resolve(|| panic!("planning")));
        assert!(panicked.is_err());
        assert!(DEFERRED_AFTER_RESOLVE.with_borrow(|d| d.is_none()));

        defer_after_resolve(|| {
            without_deferred_after_resolve(|| {
                assert!(DEFERRED_AFTER_RESOLVE.with_borrow(|d| d.is_none()))
            });
            assert!(DEFERRED_AFTER_RESOLVE.with_borrow(|d| d.is_some()));
        });
        assert!(DEFERRED_AFTER_RESOLVE.with_borrow(|d| d.is_none()));
    }
}
