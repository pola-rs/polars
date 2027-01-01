use std::fmt::Debug;
use std::ops::ControlFlow;
use std::sync::Arc;
#[cfg(feature = "python")]
use std::sync::{LazyLock, Mutex};

use either::Either;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream::FuturesUnordered;
use polars_core::config;
use polars_core::error::{PolarsResult, polars_bail, polars_ensure};
use polars_core::runtime::ASYNC;
use polars_core::schema::Schema;
use polars_utils::aliases::{InitHashMaps, PlIndexSet};
use polars_utils::arena::{Arena, Node};
use polars_utils::async_utils::tokio_handle_ext::AbortOnDropHandle;
use polars_utils::format_pl_smallstr;
use polars_utils::pl_str::PlSmallStr;
#[cfg(feature = "python")]
use polars_utils::python_function::PythonObject;

#[cfg(feature = "parquet")]
use crate::dsl::MetadataPerSource::Unresolved;
#[cfg(feature = "python")]
use crate::dsl::python_dsl::PythonScanSource;
use crate::dsl::{
    Dataset, DslPlan, FileScanDsl, FileScanIR, ScanRequest, ScanResponse, UnifiedScanArgs,
};
use crate::plans::hive::HivePartitionsDf;
use crate::plans::iterator::ArenaLpIter;
use crate::plans::optimizer::ApplyScanPredicateFn;
use crate::plans::optimizer::ir_traversal::ir_graph_traversal;
use crate::plans::optimizer::projection_pushdown::narrow_expanded_dataset_scan;
use crate::plans::stats::dataset_scan_stats;
use crate::plans::{AExpr, Card, IR, is_elementwise_rec, is_inherently_nondeterministic};
use crate::traversal::visitor::{FnVisitors, SubtreeVisit};
use crate::utils::aexpr_to_leaf_names_iter;

#[cfg(feature = "python")]
pub type PyScanResolveThreadPool = polars_utils::python_thread_pool::PyThreadPool;

/// What the expansions of one pass share.
#[derive(Clone)]
struct ExpansionContext {
    /// Created on first use: other datasets work without an interpreter.
    #[cfg(feature = "python")]
    py_scan_resolve_threadpool: Arc<LazyLock<PyScanResolveThreadPool>>,
}

impl ExpansionContext {
    fn new() -> Self {
        Self {
            #[cfg(feature = "python")]
            py_scan_resolve_threadpool: Arc::new(LazyLock::new(
                PyScanResolveThreadPool::new_scan_resolve_thread_pool,
            )),
        }
    }
}

pub(super) fn expand_datasets(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    prune_hive_filters: bool,
    apply_scan_predicate_to_scan_ir: ApplyScanPredicateFn,
) -> PolarsResult<()> {
    let mut expansion_tasks: FuturesUnordered<BoxFuture<'static, (Node, PolarsResult<IR>)>> =
        FuturesUnordered::new();
    let mut hive_filter_nodes = Vec::new();

    let context = ExpansionContext::new();

    match ir_graph_traversal(
        root,
        &mut FnVisitors::new(
            || (),
            |key, storage: &mut Arena<IR>, _| match (|| {
                let IR::Scan { scan_type, .. } = storage.get(key) else {
                    return Ok(());
                };

                match scan_type.as_ref() {
                    FileScanIR::Dataset { .. } => {
                        let args = DatasetScanArgs::new(storage.get(key), expr_arena)?;
                        let ir = storage.take(key);

                        expansion_tasks.push(spawn_expansion(key, ir, args, context.clone()));
                    },

                    _ => apply_scan_predicate_to_scan_ir(key, storage, expr_arena)?,
                };
                PolarsResult::Ok(())
            })() {
                Ok(()) => ControlFlow::Continue(SubtreeVisit::Visit),
                Err(err) => ControlFlow::Break(err),
            },
            |key, storage, _| {
                if prune_hive_filters && matches!(storage.get(key), IR::Filter { .. }) {
                    hive_filter_nodes.push(key);
                }
                ControlFlow::Continue(())
            },
        ),
        &mut vec![],
        &mut vec![],
        ir_arena,
    ) {
        ControlFlow::Continue(()) => {},
        ControlFlow::Break(err) => return Err(err),
    }

    if !expansion_tasks.is_empty() {
        ASYNC.block_in_place_on(async {
            while let Some((node, ir)) = expansion_tasks.next().await {
                ir_arena.replace(node, ir?);
                apply_scan_predicate_to_scan_ir(node, ir_arena, expr_arena)?;
                narrow_expanded_dataset_scan(node, ir_arena, expr_arena);
            }

            PolarsResult::Ok(())
        })?;
    }

    for node in hive_filter_nodes {
        prune_hive_filter(node, ir_arena, expr_arena, apply_scan_predicate_to_scan_ir);
    }

    Ok(())
}

/// What [`expand_datasets_early`] does with the dataset scans.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum EarlyExpansion {
    /// Expand the dataset scans that resolve to a native scan, so that join ordering
    /// sees their row counts and the statistics of their join keys and filtered columns.
    ///
    /// Files are only skipped by what the provider is sent here; skipping by statistics is left
    /// to [`expand_datasets`]. A scan that falls back to a Python scan stays unexpanded, as that
    /// scan binds its projection when it is built.
    ForJoinOrder,
    /// Only give the dataset scans the statistics of their expansion, so that
    /// estimates can be made before the scans are expanded. The scans stay
    /// unexpanded, as the filters that let their expansion skip files are pushed into
    /// them later. Scans that already have a row count are left alone.
    ///
    /// This is best effort: a scan that fails to expand gets no statistics. Without
    /// its filters, the expansion may read metadata that the query never needs.
    StatisticsOnly,
}

/// Give the dataset scans below `root` the statistics of their expansion, so that
/// [`node_stats`](crate::plans::node_stats) can estimate a plan before it is
/// optimized. The scans stay unexpanded. This is best effort, see
/// [`EarlyExpansion::StatisticsOnly`].
pub fn attach_dataset_scan_statistics(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &Arena<AExpr>,
) {
    if let Err(err) =
        expand_datasets_early(root, ir_arena, expr_arena, EarlyExpansion::StatisticsOnly)
        && config::verbose()
    {
        eprintln!("attach_dataset_scan_statistics(): {err}");
    }
}

pub(super) fn expand_datasets_early(
    root: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &Arena<AExpr>,
    mode: EarlyExpansion,
) -> PolarsResult<()> {
    let mut key_and_filter_names: PlIndexSet<PlSmallStr> = PlIndexSet::new();
    let mut dataset_scans: PlIndexSet<Node> = PlIndexSet::new();

    let statistics_only = mode == EarlyExpansion::StatisticsOnly;
    let is_dataset_scan = |ir: &IR| match ir {
        IR::Scan {
            scan_type,
            file_info,
            ..
        } => {
            matches!(scan_type.as_ref(), FileScanIR::Dataset { .. })
                && !(statistics_only && file_info.stats.rows.value().is_some())
        },
        _ => false,
    };

    for (node, ir) in ir_arena.iter(root) {
        match ir {
            IR::Join { options, .. } => {
                for e in options.options.left_on().chain(options.options.right_on()) {
                    key_and_filter_names
                        .extend(aexpr_to_leaf_names_iter(e.node(), expr_arena).cloned());
                }
            },
            IR::Filter { predicate, .. } => {
                key_and_filter_names
                    .extend(aexpr_to_leaf_names_iter(predicate.node(), expr_arena).cloned());
            },
            ir if is_dataset_scan(ir) => {
                dataset_scans.insert(node);
            },
            _ => {},
        }
    }

    if dataset_scans.is_empty() {
        return Ok(());
    }

    let scans = dataset_scans
        .into_iter()
        .map(|node| {
            let columns = statistics_columns(ir_arena.get(node), &key_and_filter_names);
            (node, columns)
        })
        .collect();

    expand_concurrently(scans, ir_arena, expr_arena, |ir_arena, node, ir| {
        let ir = match ir {
            Ok(ir) => ir,
            Err(err) if statistics_only => {
                if config::verbose() {
                    eprintln!("expand_datasets_early(): no statistics: {err}");
                }
                return Ok(());
            },
            Err(err) => return Err(err),
        };
        if is_dataset(&ir) {
            return Ok(());
        }
        match mode {
            EarlyExpansion::ForJoinOrder => {
                ir_arena.replace(node, ir);
            },
            EarlyExpansion::StatisticsOnly => {
                let IR::Scan { file_info, .. } = ir else {
                    unreachable!()
                };
                let IR::Scan {
                    file_info: dataset_file_info,
                    ..
                } = ir_arena.get_mut(node)
                else {
                    unreachable!()
                };
                dataset_file_info.stats = file_info.stats;
            },
        }
        Ok(())
    })
}

/// Expands the dataset scans at the given nodes in place, each with statistics for its
/// columns. A scan that falls back to a Python scan stays as it was.
pub(super) fn expand_dataset_scans_with_statistics(
    scans: Vec<(Node, Arc<[PlSmallStr]>)>,
    ir_arena: &mut Arena<IR>,
    expr_arena: &Arena<AExpr>,
) -> PolarsResult<()> {
    let scans = scans
        .into_iter()
        .map(|(node, columns)| (node, Some(columns)))
        .collect();
    expand_concurrently(scans, ir_arena, expr_arena, |ir_arena, node, ir| {
        let ir = ir?;
        if !is_dataset(&ir) {
            ir_arena.replace(node, ir);
        }
        Ok(())
    })
}

/// Expands the dataset scans at the given nodes concurrently, each with statistics for
/// its columns, and passes each result to `on_expanded`.
fn expand_concurrently(
    scans: Vec<(Node, Option<Arc<[PlSmallStr]>>)>,
    ir_arena: &mut Arena<IR>,
    expr_arena: &Arena<AExpr>,
    mut on_expanded: impl FnMut(&mut Arena<IR>, Node, PolarsResult<IR>) -> PolarsResult<()> + Send,
) -> PolarsResult<()> {
    let context = ExpansionContext::new();
    let mut expansion_tasks: FuturesUnordered<BoxFuture<'static, (Node, PolarsResult<IR>)>> =
        FuturesUnordered::new();

    for (node, columns) in scans {
        let ir = ir_arena.get(node).clone();
        let mut args = DatasetScanArgs::new(&ir, expr_arena)?;
        args.request.statistics_columns = columns;
        args.derive_stats = true;

        expansion_tasks.push(spawn_expansion(node, ir, args, context.clone()));
    }

    ASYNC.block_in_place_on(async {
        while let Some((node, ir)) = expansion_tasks.next().await {
            on_expanded(ir_arena, node, ir)?;
        }
        Ok(())
    })
}

fn is_dataset(ir: &IR) -> bool {
    let IR::Scan { scan_type, .. } = ir else {
        unreachable!()
    };
    matches!(scan_type.as_ref(), FileScanIR::Dataset { .. })
}

/// The join keys and filtered columns of a dataset scan, to ask its provider for
/// statistics on.
fn statistics_columns(
    scan_ir: &IR,
    key_and_filter_names: &PlIndexSet<PlSmallStr>,
) -> Option<Arc<[PlSmallStr]>> {
    let IR::Scan {
        file_info,
        unified_scan_args,
        ..
    } = scan_ir
    else {
        unreachable!()
    };

    let columns: Arc<[PlSmallStr]> = file_info
        .schema
        .iter_names()
        .filter(|name| {
            key_and_filter_names.contains(*name)
                && unified_scan_args
                    .row_index
                    .as_ref()
                    .is_none_or(|ri| ri.name != **name)
        })
        .cloned()
        .collect();

    (!columns.is_empty()).then_some(columns)
}

/// What a dataset provider is asked to expand. A cached expansion serves requests it covers.
#[derive(Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
struct DatasetScanRequest {
    limit: Option<usize>,
    projection: Option<Arc<[PlSmallStr]>>,
    live_filter_columns: Option<Arc<[PlSmallStr]>>,
    /// Columns to load statistics for, in addition to `live_filter_columns`.
    statistics_columns: Option<Arc<[PlSmallStr]>>,
    /// The filter as the provider takes it: PyArrow code for Python, else the text of
    /// [`TableFormat`](crate::dsl::TableFormat). Equal texts give equal expansions.
    filter: Option<String>,
    /// The filter as an Iceberg expression, for `scan_iceberg` with the plugin. If it falls back
    /// to PyIceberg, that uses `filter`.
    table_filter: Option<String>,
}

impl DatasetScanRequest {
    /// Whether an expansion for `self` serves `other`.
    /// Same request, but `self` may have statistics for more columns.
    fn covers(&self, other: &Self) -> bool {
        let statistics_cover = match (&self.statistics_columns, &other.statistics_columns) {
            (_, None) => true,
            (None, Some(_)) => false,
            (Some(have), Some(want)) => want.iter().all(|c| have.contains(c)),
        };
        statistics_cover
            && self.limit == other.limit
            && self.projection == other.projection
            && self.live_filter_columns == other.live_filter_columns
            && self.filter == other.filter
            && self.table_filter == other.table_filter
    }
}

struct DatasetScanArgs {
    request: DatasetScanRequest,
    row_index_in_live_filter: bool,
    /// Derive the scan statistics of a native expansion from its table statistics.
    derive_stats: bool,
}

impl DatasetScanArgs {
    fn new(scan_ir: &IR, expr_arena: &Arena<AExpr>) -> PolarsResult<Self> {
        let IR::Scan {
            unified_scan_args,
            scan_type,
            file_info,
            predicate,
            ..
        } = scan_ir
        else {
            unreachable!()
        };
        let FileScanIR::Dataset { dataset, .. } = scan_type.as_ref() else {
            unreachable!()
        };

        let mut projection = unified_scan_args.projection.clone();

        if let Some(row_index) = &unified_scan_args.row_index
            && let Some(projection) = projection.as_mut()
        {
            *projection = projection
                .iter()
                .filter(|x| *x != &row_index.name)
                .cloned()
                .collect();
        }

        let limit = unified_scan_args
            .pre_slice
            .and_then(|slice| slice.end_position());

        // Note
        // row_index is removed from projection/live_columns set, and is therefore not
        // considered when comparing cached expansion equality. This is safe as the
        // `row_index_in_live_filter` variable does not depend on the cached values.

        let mut row_index_in_live_filter = false;

        let live_filter_columns: Option<Arc<[PlSmallStr]>> = predicate.as_ref().map(|x| {
            let mut out: Arc<[PlSmallStr]> =
                PlIndexSet::from_iter(aexpr_to_leaf_names_iter(x.node(), expr_arena))
                    .into_iter()
                    .filter(|&live_col| {
                        if unified_scan_args
                            .row_index
                            .as_ref()
                            .is_some_and(|ri| live_col == &ri.name)
                        {
                            row_index_in_live_filter = true;
                            false
                        } else {
                            true
                        }
                    })
                    .cloned()
                    .collect();

            Arc::get_mut(&mut out).unwrap().sort_unstable();

            out
        });

        let predicate = predicate
            .as_ref()
            .filter(|_| !unified_scan_args.has_row_index_or_slice());
        let table_filter = match (dataset, predicate) {
            #[cfg(feature = "python")]
            (Dataset::Python(provider), Some(predicate)) => provider
                .pruning_filter()?
                .and_then(|filter| filter(predicate.node(), expr_arena, &file_info.schema)),
            _ => None,
        };
        let filter = predicate.and_then(|predicate| match dataset {
            Dataset::Table(table) => {
                table
                    .format()
                    .pruning_filter(predicate.node(), expr_arena, &file_info.schema)
            },
            #[cfg(feature = "python")]
            Dataset::Python(_) => pyarrow_filter(predicate.node(), expr_arena, &file_info.schema),
        });

        Ok(DatasetScanArgs {
            request: DatasetScanRequest {
                limit,
                projection,
                live_filter_columns,
                statistics_columns: None,
                filter,
                table_filter,
            },
            row_index_in_live_filter,
            derive_stats: false,
        })
    }
}

/// PyArrow code for the parts of an `AND` that can be converted.
#[cfg(feature = "python")]
fn pyarrow_filter(filter: Node, expr_arena: &Arena<AExpr>, schema: &Schema) -> Option<String> {
    use crate::plans::aexpr::MintermIter;
    use crate::plans::python::pyarrow::predicate_to_pa;

    let parts: Vec<String> = MintermIter::new(filter, expr_arena)
        .filter_map(|node| predicate_to_pa(node, expr_arena, schema))
        .collect();
    match parts.len() {
        0 => None,
        1 => Some(parts.into_iter().next().unwrap()),
        _ => Some(format!("({})", parts.join(" & "))),
    }
}

/// Expand a dataset scan on a blocking thread, then resolve its heavy-source footers.
fn spawn_expansion(
    key: Node,
    ir: IR,
    args: DatasetScanArgs,
    context: ExpansionContext,
) -> BoxFuture<'static, (Node, PolarsResult<IR>)> {
    assert!(matches!(ir, IR::Scan { .. }));

    let handle =
        AbortOnDropHandle(ASYNC.spawn_blocking(move || (key, expand_dataset(ir, args, &context))));

    // Resolve before filtering, concurrently with other datasets.
    Box::pin(resolve_after_expansion(handle))
}

/// Apply a retained filter to the Hive values after the scan's own predicate has pruned files.
/// This runs after Hive rewriting so each branch evaluates only its surviving partitions,
/// and removing all partitions cannot cause the rewrite to construct an empty union.
/// Remove the row filter if pruning fully evaluates it.
fn prune_hive_filter(
    node: Node,
    ir_arena: &mut Arena<IR>,
    expr_arena: &mut Arena<AExpr>,
    apply_scan_predicate_to_scan_ir: ApplyScanPredicateFn,
) {
    let IR::Filter { input, predicate } = ir_arena.get(node) else {
        return;
    };
    let input = *input;
    let mut scan_node = input;
    let filter_predicate = predicate.clone();
    // Projection pushdown can insert a projection to drop columns used only by the
    // scan predicate. It does not change the rows or names seen by the retained filter.
    while let IR::SimpleProjection { input, .. } = ir_arena.get(scan_node) {
        scan_node = *input;
    }

    let IR::Scan {
        hive_parts: Some(hive_parts),
        predicate,
        predicate_file_skip_applied,
        unified_scan_args,
        ..
    } = ir_arena.get_mut(scan_node)
    else {
        return;
    };

    if hive_parts.df().height() == 0
        || unified_scan_args.has_row_index_or_slice()
        || !aexpr_to_leaf_names_iter(filter_predicate.node(), expr_arena)
            .all(|name| hive_parts.df().schema().contains(name))
        || !is_elementwise_rec(filter_predicate.node(), expr_arena)
        || is_inherently_nondeterministic(filter_predicate.node(), expr_arena)
    {
        return;
    }

    let scan_predicate = predicate.replace(filter_predicate);
    let scan_file_skip = predicate_file_skip_applied.take();
    let result = apply_scan_predicate_to_scan_ir(scan_node, ir_arena, expr_arena);

    let IR::Scan {
        predicate,
        predicate_file_skip_applied,
        ..
    } = ir_arena.get_mut(scan_node)
    else {
        unreachable!()
    };
    // A successful call can also be a no-op. Only remove the filter when pruning
    // confirms that the entire predicate has been applied to the surviving files.
    let filter_applied = result.is_ok()
        && predicate_file_skip_applied.is_some_and(|skip| skip.no_residual_predicate);
    *predicate = scan_predicate;
    // This metadata describes the original scan predicate, not the retained filter.
    *predicate_file_skip_applied = scan_file_skip;

    if filter_applied {
        ir_arena.replace(node, ir_arena.get(input).clone());
    }
}

/// Await one dataset expansion, then read the footers that planning needs.
async fn resolve_after_expansion(
    handle: AbortOnDropHandle<(Node, PolarsResult<IR>)>,
) -> (Node, PolarsResult<IR>) {
    let (key, ir) = handle.await.unwrap();
    let ir = async {
        let mut ir = ir?;
        resolve_planning_footers(&mut ir, polars_config::config().scan_chunk_statistics()).await?;
        PolarsResult::Ok(ir)
    }
    .await;
    (key, ir)
}

/// Resolve the footers that distributed planning needs, and add their column statistics
/// to the scan's statistics. These are the heavy-source footers, to split the scan by row
/// group, and with `statistics`, a sample of the other footers.
///
/// Dataset expansion runs after the usual DSL-to-IR footer resolution.
/// Enabled by [`UnifiedScanArgs::resolve_heavy_sources`].
#[cfg(feature = "parquet")]
async fn resolve_planning_footers(scan_ir: &mut IR, statistics: bool) -> PolarsResult<()> {
    use crate::dsl::MetadataPerSource;
    use crate::plans::conversion::planning_footers;

    let IR::Scan {
        sources,
        scan_type,
        unified_scan_args,
        file_info,
        ..
    } = scan_ir
    else {
        return Ok(());
    };

    let FileScanIR::Parquet {
        options,
        metadata_per_source,
        bytes_per_source,
    } = scan_type.as_mut()
    else {
        return Ok(());
    };
    if !matches!(metadata_per_source, MetadataPerSource::Unresolved) {
        return Ok(());
    }

    let (metadata, columns) = planning_footers(
        sources,
        bytes_per_source.as_deref(),
        unified_scan_args,
        &file_info.schema,
        options.decryption.as_ref(),
        statistics,
    )
    .await;
    *metadata_per_source = metadata;
    file_info.stats = std::mem::take(&mut file_info.stats).with_footer_columns(columns);

    Ok(())
}

#[cfg(not(feature = "parquet"))]
async fn resolve_planning_footers(_scan_ir: &mut IR, _statistics: bool) -> PolarsResult<()> {
    Ok(())
}

/// Drops the computed columns not in `output_schema` and returns the names the file does not store.
fn drop_unprojected_computed_columns(
    args: &mut UnifiedScanArgs,
    output_schema: &polars_core::schema::Schema,
) -> Vec<PlSmallStr> {
    let file_row_position = args
        .file_row_position
        .take_if(|name| !output_schema.contains(name));
    let file_ids = (args.source_metadata.file_ids.as_ref())
        .map(|f| f.name.clone())
        .filter(|name| !output_schema.contains(name));
    // Files can store lineage columns: their names stay in the file schema.
    (args.source_metadata).retain_columns(|name| output_schema.contains(name));
    file_row_position.into_iter().chain(file_ids).collect()
}

/// Rebuild the outer scan from a dataset expansion, leaving footers unresolved.
fn rebuild_scan_from_expanded(
    scan_ir: &mut IR,
    expanded_dsl: &DslPlan,
    row_index_in_live_filter: bool,
) -> PolarsResult<()> {
    let IR::Scan {
        sources,
        scan_type,
        unified_scan_args,

        file_info,
        hive_parts,
        predicate: _,
        predicate_file_skip_applied: _,
        output_schema,
        maintain_order: _,
    } = scan_ir
    else {
        unreachable!()
    };

    let DslPlan::Scan {
        sources: resolved_sources,
        unified_scan_args: resolved_unified_scan_args,
        scan_type: resolved_scan_type,
        cached_ir: _,
    } = expanded_dsl
    else {
        unreachable!()
    };

    // Copy provider-owned options; query-specific options stay on the outer scan.
    let UnifiedScanArgs {
        schema: _,
        cloud_options,
        hive_options,
        rechunk,
        cache,
        glob: _,
        expand_paths: _,
        hidden_file_prefix: _hidden_file_prefix @ None,
        projection: _projection @ None,
        field_selection: _field_selection @ None,
        column_mapping,
        default_values,
        row_index: _row_index @ None,
        pre_slice: _pre_slice @ None,
        cast_columns_policy,
        missing_columns_policy,
        extra_columns_policy,
        include_file_paths: _include_file_paths @ None,
        file_row_position,
        source_metadata,
        deletion_files,
        table_statistics,
        hive_partitions,
        row_count,
        source_sizes,
        resolve_heavy_sources: _,
    } = resolved_unified_scan_args.as_ref()
    else {
        panic!(
            "invalid scan args from dataset expansion: {:?}",
            resolved_unified_scan_args
        )
    };

    unified_scan_args.cloud_options = cloud_options.clone();
    unified_scan_args.rechunk = *rechunk;
    unified_scan_args.cache = *cache;
    unified_scan_args.cast_columns_policy = cast_columns_policy.clone();
    unified_scan_args.missing_columns_policy = *missing_columns_policy;
    unified_scan_args.extra_columns_policy = *extra_columns_policy;
    unified_scan_args.column_mapping = column_mapping.clone();
    unified_scan_args.default_values = default_values.clone();
    unified_scan_args.deletion_files = deletion_files.clone();
    unified_scan_args.table_statistics = table_statistics.clone();
    unified_scan_args.row_count = *row_count;
    unified_scan_args.normalize_deletes(resolved_sources.len())?;
    unified_scan_args.file_row_position = file_row_position.clone();
    unified_scan_args.source_metadata = source_metadata.clone();
    // Also the values of columns pruned below.
    (unified_scan_args.source_metadata).validate(resolved_sources.len())?;
    // After projection pushdown, keep only the computed columns it kept.
    if let Some(output_schema) = output_schema.as_ref() {
        for name in drop_unprojected_computed_columns(unified_scan_args, output_schema) {
            // Not a file column either: a file column of that name is extra.
            Arc::make_mut(&mut file_info.schema).shift_remove(&name);
        }
    }

    // Without statistics (e.g. `use_metadata_statistics=False`) no files are skipped.
    if row_index_in_live_filter
        && let Some(table_statistics) = unified_scan_args.table_statistics.as_mut()
    {
        use polars_core::prelude::{Column, DataType, IdxCa, IntoColumn};
        use polars_core::series::IntoSeries;

        let row_index_name = &unified_scan_args.row_index.as_ref().unwrap().name;

        let statistics_df = Arc::make_mut(&mut table_statistics.0);
        assert!(
            !statistics_df
                .schema()
                .contains(&format_pl_smallstr!("{}_nc", row_index_name))
        );

        let height = statistics_df.height();

        unsafe { statistics_df.columns_mut() }.extend([
            IdxCa::from_vec(format_pl_smallstr!("{}_nc", row_index_name), vec![0])
                .into_series()
                .into_column()
                .new_from_index(0, height),
            Column::full_null(
                format_pl_smallstr!("{}_min", row_index_name),
                height,
                &DataType::IDX_DTYPE,
            ),
            Column::full_null(
                format_pl_smallstr!("{}_max", row_index_name),
                height,
                &DataType::IDX_DTYPE,
            ),
        ]);
    }

    if let Some(source_sizes) = source_sizes {
        polars_ensure!(
            source_sizes.len() == resolved_sources.len(),
            ShapeMismatch:
            "number of source sizes ({}) does not match number of scan sources ({})",
            source_sizes.len(),
            resolved_sources.len(),
        );
    }

    *sources = resolved_sources.clone();
    // The sampled row groups index the sources they were read from, e.g. by an earlier
    // expansion for statistics only.
    file_info.stats.drop_row_groups();

    **scan_type = match *resolved_scan_type.clone() {
        #[cfg(feature = "csv")]
        FileScanDsl::Csv { options } => FileScanIR::Csv { options },

        #[cfg(feature = "ipc")]
        FileScanDsl::Ipc { options } => FileScanIR::Ipc {
            options,
            metadata: None,
            footer_read_size: None,
        },

        #[cfg(feature = "parquet")]
        FileScanDsl::Parquet { options } => FileScanIR::Parquet {
            options,
            // Heavy-source footers are resolved after expansion, if requested.
            metadata_per_source: Unresolved,
            bytes_per_source: source_sizes.clone(),
        },

        #[cfg(feature = "json")]
        FileScanDsl::NDJson { options } => FileScanIR::NDJson { options },

        #[cfg(feature = "python")]
        FileScanDsl::PythonDataset { dataset_object } => FileScanIR::Dataset {
            dataset: Dataset::Python(dataset_object),
            cached_ir: Default::default(),
        },

        FileScanDsl::TableDataset { table } => FileScanIR::Dataset {
            dataset: Dataset::Table(table),
            cached_ir: Default::default(),
        },

        #[cfg(feature = "scan_lines")]
        FileScanDsl::Lines { name } => FileScanIR::Lines { name },

        FileScanDsl::ExpandedPaths { name } => FileScanIR::ExpandedPaths { name },

        FileScanDsl::ExternalReaderBuilder { external } => {
            FileScanIR::ExternalReaderBuilder { external }
        },

        FileScanDsl::Anonymous {
            options,
            function,
            file_info: _,
        } => FileScanIR::Anonymous { options, function },
    };

    if let Some(hive_partitions) = hive_partitions {
        *hive_parts = Some(HivePartitionsDf::try_new(hive_partitions, sources.len())?);
    } else if hive_options.enabled == Some(true)
        && let Some(paths) = sources.as_paths()
    {
        use polars_arrow::Either;

        use crate::plans::hive::hive_partitions_from_paths;

        let owned;

        *hive_parts = hive_partitions_from_paths(
            paths,
            hive_options.hive_start_idx,
            hive_options.schema.clone(),
            match file_info.reader_schema.as_ref().unwrap() {
                Either::Left(v) => {
                    use polars_core::schema::{Schema, SchemaExt as _};

                    owned = Some(Schema::from_arrow_schema(v.as_ref())?);
                    owned.as_ref().unwrap()
                },
                Either::Right(v) => v.as_ref(),
            },
            hive_options.try_parse_dates,
        )?;
    }

    if unified_scan_args.derived_columns().next().is_some() {
        #[cfg(feature = "parquet")]
        let is_parquet = matches!(**resolved_scan_type, FileScanDsl::Parquet { .. });
        #[cfg(not(feature = "parquet"))]
        let is_parquet = false;
        // Hive columns, given or parsed from the paths, hold other values.
        let hive_schema = hive_parts.as_ref().map(|h| h.schema().clone());
        let hive_names: Vec<&str> = hive_schema
            .iter()
            .flat_map(|s| s.iter_names().map(|n| n.as_str()))
            .collect();
        unified_scan_args.resolve_derived_columns(
            is_parquet,
            sources.len(),
            Arc::make_mut(&mut file_info.schema),
            true,
            &hive_names,
        )?;
        // The provider's request kept these names: the scan computes them.
        let derived: Vec<PlSmallStr> = unified_scan_args
            .unread_derived_columns()
            .cloned()
            .collect();
        if let Some(projection) = unified_scan_args.projection.as_mut() {
            *projection = projection
                .iter()
                .filter(|n| !derived.contains(n))
                .cloned()
                .collect();
        }
    }
    Ok(())
}

/// Asks `dataset` for the scan that answers `request`. `None` if the expansion with the
/// given version is still current.
#[cfg_attr(not(feature = "python"), expect(unused_variables))]
fn to_dataset_scan(
    dataset: &Dataset,
    existing_resolved_version_key: Option<&str>,
    request: &DatasetScanRequest,
    reader_schema: Option<&Schema>,
    context: &ExpansionContext,
) -> PolarsResult<Option<(DslPlan, PlSmallStr)>> {
    match dataset {
        Dataset::Table(table) => {
            table.open()?.on_scan()?;
            // An open table never changes.
            if existing_resolved_version_key.is_some() {
                return Ok(None);
            }
            let request = ScanRequest {
                limit: request.limit,
                projection: request.projection.as_deref(),
                filter: request.filter.as_deref(),
                filter_columns: request.live_filter_columns.as_deref(),
                statistics_columns: request.statistics_columns.as_deref(),
            };
            let ScanResponse { scan } = table.plan(&request, reader_schema)?;
            Ok(Some((scan, PlSmallStr::EMPTY)))
        },
        #[cfg(feature = "python")]
        Dataset::Python(provider) => provider.to_dataset_scan(
            existing_resolved_version_key,
            request.limit,
            request.projection.as_deref(),
            request.live_filter_columns.as_deref(),
            request.statistics_columns.as_deref(),
            request.filter.as_deref(),
            request.table_filter.as_deref(),
            &context.py_scan_resolve_threadpool,
        ),
    }
}

fn expand_dataset(
    mut scan_ir: IR,
    args: DatasetScanArgs,
    context: &ExpansionContext,
) -> PolarsResult<IR> {
    let DatasetScanArgs {
        request,
        row_index_in_live_filter,
        derive_stats,
    } = args;

    let IR::Scan {
        scan_type,
        file_info,
        ..
    } = &mut scan_ir
    else {
        unreachable!()
    };
    let reader_schema = match &file_info.reader_schema {
        Some(Either::Right(schema)) => Some(schema.as_ref()),
        _ => None,
    };

    let FileScanIR::Dataset { dataset, cached_ir } = scan_type.as_mut() else {
        unreachable!()
    };

    let shared_cached_ir = Arc::clone(cached_ir);
    let mut guard = shared_cached_ir.lock().unwrap();

    if config::verbose() {
        eprintln!(
            "expand_datasets(): {}[{}]: limit: {:?}, project: {}",
            match dataset {
                #[cfg(feature = "python")]
                Dataset::Python(_) => "python",
                Dataset::Table(_) => "table",
            },
            dataset.name(),
            request.limit,
            request.projection.as_ref().map_or(
                PlSmallStr::from_static("all"),
                |x| format_pl_smallstr!("{}", x.len())
            )
        )
    }

    let existing_resolved_version_key = guard
        .as_ref()
        .filter(|resolved| resolved.request.covers(&request))
        .map(|resolved| resolved.version.as_str());

    if let Some((expanded_dsl, version)) = to_dataset_scan(
        dataset,
        existing_resolved_version_key,
        &request,
        reader_schema,
        context,
    )? {
        *guard = Some(ExpandedDataset {
            version,
            request,
            expanded_dsl,
            #[cfg(feature = "python")]
            python_scan: None,
        })
    }

    // The `dataset` borrow of `scan_ir` must end before the rebuild below.
    #[cfg(feature = "python")]
    let dataset_name = dataset.name();

    let ExpandedDataset {
        version: _,
        request: _,
        expanded_dsl,
        #[cfg(feature = "python")]
        python_scan,
    } = guard.as_mut().unwrap();

    match expanded_dsl {
        DslPlan::Scan { .. } => {
            rebuild_scan_from_expanded(&mut scan_ir, expanded_dsl, row_index_in_live_filter)?
        },

        #[cfg(feature = "python")]
        DslPlan::PythonScan { options } => {
            *python_scan = Some(ExpandedPythonScan {
                name: dataset_name,
                scan_fn: options.scan_fn.clone().unwrap(),
                variant: options.python_source.clone(),
            });
            *cached_ir = Arc::new(Mutex::new((*guard).clone()));
        },

        dsl => {
            polars_bail!(
                ComputeError:
                "unknown DSL when resolving dataset scan: {}",
                dsl.display()?
            )
        },
    };

    let IR::Scan {
        sources,
        scan_type,
        unified_scan_args,
        file_info,
        ..
    } = &mut scan_ir
    else {
        unreachable!()
    };

    if let Some((physical, deleted)) = unified_scan_args.row_count {
        file_info.stats.rows = Card::Exact(u64::saturating_sub(physical, deleted));
    }

    if derive_stats && !matches!(scan_type.as_ref(), FileScanIR::Dataset { .. }) {
        file_info.stats = dataset_scan_stats(
            sources.len(),
            file_info.stats.rows,
            unified_scan_args,
            &file_info.schema,
        );
    }

    Ok(scan_ir)
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct ExpandedDataset {
    version: PlSmallStr,
    request: DatasetScanRequest,
    expanded_dsl: DslPlan,

    /// Fallback python scan
    #[cfg(feature = "python")]
    python_scan: Option<ExpandedPythonScan>,
}

#[cfg(feature = "python")]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
#[derive(Clone)]
pub struct ExpandedPythonScan {
    pub name: PlSmallStr,
    pub scan_fn: PythonObject,
    pub variant: PythonScanSource,
}

impl ExpandedDataset {
    #[cfg(feature = "python")]
    pub fn python_scan(&self) -> Option<&ExpandedPythonScan> {
        self.python_scan.as_ref()
    }
}

impl Debug for ExpandedDataset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let ExpandedDataset {
            version,
            request:
                DatasetScanRequest {
                    limit,
                    projection,
                    live_filter_columns,
                    statistics_columns,
                    filter,
                    table_filter,
                },
            expanded_dsl,

            #[cfg(feature = "python")]
            python_scan,
        } = self;

        return display::ExpandedDataset {
            version,
            limit,
            projection,
            live_filter_columns,
            statistics_columns,
            expanded_dsl: &match expanded_dsl.display() {
                Ok(v) => v.to_string(),
                Err(e) => e.to_string(),
            },
            filter: if filter.is_some() || table_filter.is_some() {
                "Some(<redacted>)"
            } else {
                "None"
            },
            #[cfg(feature = "python")]
            python_scan: python_scan.as_ref().map(
                |ExpandedPythonScan {
                     name,
                     scan_fn: _,
                     variant,
                 }| {
                    format_pl_smallstr!("streaming-python-scan[{} @ {:?}]", name, variant)
                },
            ),
        }
        .fmt(f);

        mod display {
            use std::fmt::Debug;
            use std::sync::Arc;

            use polars_utils::pl_str::PlSmallStr;

            #[allow(dead_code)]
            #[derive(Debug)]
            pub struct ExpandedDataset<'a> {
                pub version: &'a str,
                pub limit: &'a Option<usize>,
                pub projection: &'a Option<Arc<[PlSmallStr]>>,
                pub live_filter_columns: &'a Option<Arc<[PlSmallStr]>>,
                pub statistics_columns: &'a Option<Arc<[PlSmallStr]>>,
                pub filter: &'static str,
                pub expanded_dsl: &'a str,

                #[cfg(feature = "python")]
                pub python_scan: Option<PlSmallStr>,
            }
        }
    }
}

#[cfg(all(test, feature = "parquet"))]
mod tests {
    use std::num::NonZeroU32;
    use std::sync::Mutex;

    use polars_buffer::Buffer;
    use polars_core::prelude::*;
    use polars_io::prelude::ParquetOptions;
    use polars_utils::pl_path::PlRefPath;

    use super::*;
    use crate::dsl::{FileScanDsl, FileScanIR, MetadataPerSource, ScanSources, UnifiedScanArgs};
    use crate::plans::{FileInfo, ScanStats};

    /// Three files whose middle one holds nearly all the bytes.
    fn write_sources(dir: &std::path::Path) -> (ScanSources, Buffer<u64>) {
        write_files(dir, &[20, 4000, 20])
    }

    /// One file per entry of `rows`, holding `x` = 0..rows in row groups of 500 rows.
    fn write_files(dir: &std::path::Path, rows: &[i64]) -> (ScanSources, Buffer<u64>) {
        use polars_io::prelude::ParquetWriter;

        let mut paths = Vec::new();
        let mut sizes = Vec::new();

        for (i, &n) in rows.iter().enumerate() {
            let path = dir.join(format!("{i}.parquet"));
            let mut df = df!("x" => (0..n).collect::<Vec<_>>()).unwrap();
            let file = std::fs::File::create(&path).unwrap();
            ParquetWriter::new(file)
                .with_row_group_size(Some(500))
                .finish(&mut df)
                .unwrap();
            sizes.push(std::fs::metadata(&path).unwrap().len());
            paths.push(PlRefPath::try_from_pathbuf(path).unwrap());
        }

        (
            ScanSources::Paths(Buffer::from_owner(paths)),
            Buffer::from_owner(sizes),
        )
    }

    fn expanded_scan_dsl(sources: ScanSources, sizes: Buffer<u64>) -> DslPlan {
        let mut args = UnifiedScanArgs::default();
        args.hive_options.enabled = Some(false);
        args.source_sizes = Some(sizes);

        DslPlan::Scan {
            sources,
            unified_scan_args: Box::new(args),
            scan_type: Box::new(FileScanDsl::Parquet {
                options: ParquetOptions::default(),
            }),
            cached_ir: Arc::new(Mutex::new(None)),
        }
    }

    /// Outer scan before dataset expansion.
    fn outer_scan_ir(resolve_heavy_sources: Option<NonZeroU32>) -> IR {
        let schema = Arc::new(Schema::from_iter([Field::new("x".into(), DataType::Int64)]));

        let mut args = UnifiedScanArgs::default();
        args.hive_options.enabled = Some(false);
        args.resolve_heavy_sources = resolve_heavy_sources;

        IR::Scan {
            sources: ScanSources::default(),
            file_info: FileInfo::new(schema.clone(), None, ScanStats::unknown()),
            hive_parts: None,
            predicate: None,
            predicate_file_skip_applied: None,
            output_schema: None,
            scan_type: Box::new(FileScanIR::Parquet {
                options: ParquetOptions::default(),
                metadata_per_source: MetadataPerSource::Unresolved,
                bytes_per_source: None,
            }),
            unified_scan_args: Box::new(args),
            maintain_order: true,
        }
    }

    fn retained(scan_ir: &IR) -> Vec<(usize, usize)> {
        let IR::Scan { scan_type, .. } = scan_ir else {
            unreachable!()
        };
        let FileScanIR::Parquet {
            metadata_per_source,
            ..
        } = scan_type.as_ref()
        else {
            unreachable!()
        };
        metadata_per_source
            .iter_resolved()
            .map(|(i, md)| (i, md.row_groups.len()))
            .collect()
    }

    /// Reusing a cached expansion must still honor the outer scan's resolution flag.
    #[test]
    fn cached_expansion_resolves_heavy_footers_when_the_flag_is_added() {
        let dir = tempfile::tempdir().unwrap();
        let (sources, sizes) = write_sources(dir.path());
        // Three sources fit the default footer budget.
        let expanded_dsl = expanded_scan_dsl(sources, sizes);

        let mut without = outer_scan_ir(None);
        let mut with = outer_scan_ir(NonZeroU32::new(4));

        ASYNC
            .block_on(async {
                for ir in [&mut without, &mut with] {
                    rebuild_scan_from_expanded(ir, &expanded_dsl, false)?;
                    resolve_planning_footers(ir, false).await?;
                }
                PolarsResult::Ok(())
            })
            .unwrap();

        assert_eq!(retained(&without), []);
        // Partial metadata requires source 0; source 1 is heavy.
        assert_eq!(retained(&with), [(0, 1), (1, 8)]);
    }

    /// With statistics, the scan also reads a sample of the other footers. The three
    /// sources fit the default footer budget, so it reads them all.
    #[test]
    fn planning_footers_sampled_with_statistics() {
        let dir = tempfile::tempdir().unwrap();
        let (sources, sizes) = write_sources(dir.path());
        let expanded_dsl = expanded_scan_dsl(sources, sizes);

        let with = resolve_with(&expanded_dsl, true, |_| {});
        assert_eq!(retained(&with), [(0, 1), (1, 8), (2, 1)]);
        let x = scan_stats(&with).column("x").unwrap();
        assert_eq!(x.int_range, Some((0, 3999)));
        assert!(!x.int_range_partial);

        let without = resolve_with(&expanded_dsl, false, |_| {});
        assert_eq!(retained(&without), [(0, 1), (1, 8)]);
        assert!(scan_stats(&without).column("x").is_none());
    }

    /// The outer scan once the footers of `expanded_dsl` are resolved to plan it over four
    /// partitions, with `statistics` as given. `outer` first sets up the outer scan's file
    /// info.
    fn resolve_with(
        expanded_dsl: &DslPlan,
        statistics: bool,
        outer: impl FnOnce(&mut FileInfo),
    ) -> IR {
        let mut ir = outer_scan_ir(NonZeroU32::new(4));
        let IR::Scan { file_info, .. } = &mut ir else {
            unreachable!()
        };
        outer(file_info);
        ASYNC
            .block_on(async {
                rebuild_scan_from_expanded(&mut ir, expanded_dsl, false)?;
                resolve_planning_footers(&mut ir, statistics).await
            })
            .unwrap();
        ir
    }

    fn scan_stats(ir: &IR) -> &ScanStats {
        let IR::Scan { file_info, .. } = ir else {
            unreachable!()
        };
        &file_info.stats
    }

    /// Twenty files, the second of which is heavy, are more than the footer budget of
    /// 16. The sample then misses some files, so the statistics are partial.
    #[test]
    fn planning_footers_partial_sample() {
        let dir = tempfile::tempdir().unwrap();
        let mut rows = [20i64; 20];
        rows[1] = 4000;
        let (sources, sizes) = write_files(dir.path(), &rows);
        let ir = resolve_with(&expanded_scan_dsl(sources, sizes), true, |_| {});

        let retained = retained(&ir);
        assert_eq!(retained.len(), 16);
        assert!(retained.contains(&(1, 8)));
        let x = scan_stats(&ir).column("x").unwrap();
        assert!(x.int_range_partial);
        assert_eq!(x.null_count, Card::Unknown);
    }

    /// Through a column mapping, the files' `x` is read as the table's `y`. The scan's
    /// statistics of `y`, taken from table metadata, keep their null count and integer
    /// range, and take the footers' byte width.
    #[test]
    fn planning_footers_mapped_into_metadata_stats() {
        use polars_arrow::datatypes::{ArrowDataType, Field as ArrowField, Metadata};
        use polars_core::schema::iceberg::IcebergSchema;

        use crate::dsl::ColumnMapping;
        use crate::plans::ScanColumnStats;

        let dir = tempfile::tempdir().unwrap();
        let (sources, sizes) = write_sources(dir.path());
        let mut expanded_dsl = expanded_scan_dsl(sources, sizes);
        let id = Metadata::from([("PARQUET:field_id".into(), "1".into())]);
        let y = ArrowField::new("y".into(), ArrowDataType::Int64, true).with_metadata(id);
        let mut table = IcebergSchema::try_from_arrow_fields_iter([&y]).unwrap();
        table.apply_name_mapping(&[(1, vec!["x".into()])].into_iter().collect());
        let DslPlan::Scan {
            unified_scan_args, ..
        } = &mut expanded_dsl
        else {
            unreachable!()
        };
        unified_scan_args.column_mapping = Some(ColumnMapping::Iceberg {
            schema: Arc::new(table),
            has_name_mapping: true,
        });

        let from_metadata = ScanColumnStats {
            null_count: Card::Exact(7),
            int_range: Some((0, 3999)),
            ..Default::default()
        };
        let ir = resolve_with(&expanded_dsl, true, |file_info| {
            file_info.schema =
                Arc::new(Schema::from_iter([Field::new("y".into(), DataType::Int64)]));
            file_info.stats = ScanStats::unknown()
                .with_columns([("y".into(), from_metadata)].into_iter().collect());
        });

        let stats = scan_stats(&ir);
        assert!(stats.column("x").is_none());
        let y = stats.column("y").unwrap();
        assert_eq!(y.null_count, Card::Exact(7));
        assert_eq!(y.int_range, Some((0, 3999)));
        assert!(y.avg_byte_width.is_some());
    }

    /// The outer scan holds row groups of `k` from an earlier expansion over other sources,
    /// e.g. one for statistics only. The new sources lack `k`, so those row groups are
    /// dropped rather than indexing the wrong sources.
    #[test]
    fn expansion_drops_stale_row_groups() {
        use crate::plans::{RowGroupStats, ScanColumnStats, ValueWidth};

        let dir = tempfile::tempdir().unwrap();
        let (sources, sizes) = write_sources(dir.path());
        let stale = RowGroupStats {
            source: 7,
            rows: 10_000,
            null_count: Some(0),
            distinct_count: None,
            value_width: ValueWidth::Fixed(8),
            uncompressed_size: 80_000,
            dictionary_page_size: None,
            dictionary_fallback: None,
            unencoded_byte_array_size: None,
            bounds: None,
        };
        let k = ScanColumnStats {
            sampled_row_groups: Some([stale].into()),
            ..Default::default()
        };
        let ir = resolve_with(&expanded_scan_dsl(sources, sizes), true, |file_info| {
            file_info.stats =
                ScanStats::unknown().with_columns([("k".into(), k)].into_iter().collect());
        });

        let stats = scan_stats(&ir);
        assert!(stats.column("x").unwrap().sampled_row_groups.is_some());
        assert!(stats.column("k").unwrap().sampled_row_groups.is_none());
    }
}
