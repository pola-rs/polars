use std::sync::Arc;

use components::bridge::BridgeRecvPort;
use components::row_deletions::{ExternalFilterMask, RowDeletionsInit};
use futures::StreamExt;
use futures::stream::BoxStream;
use polars_async::executor::{self, AbortOnDropHandle, TaskPriority};
use polars_async::primitives::oneshot_channel;
use polars_async::primitives::wait_group::WaitGroup;
use polars_core::config::verbose_print_sensitive;
use polars_core::prelude::{AnyValue, DataType};
use polars_core::scalar::Scalar;
use polars_core::schema::Schema;
use polars_core::schema::iceberg::IcebergSchema;
use polars_error::{PolarsResult, polars_ensure, polars_err};
use polars_io::RowIndex;
use polars_mem_engine::scan_predicate::skip_files_mask::SkipFilesMask;
use polars_plan::dsl::{MissingColumnsPolicy, ScanSource};
use polars_utils::IdxSize;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::row_counter::RowCounter;
use polars_utils::slice_enum::Slice;
use tokio::sync::Semaphore;

use crate::nodes::io_sources::multi_scan::components;
use crate::nodes::io_sources::multi_scan::components::apply_extra_ops::ApplyExtraOps;
use crate::nodes::io_sources::multi_scan::components::equality_keys::{
    EqualityProbeInit, EqualityProbeRead,
};
use crate::nodes::io_sources::multi_scan::components::errors::missing_column_err;
use crate::nodes::io_sources::multi_scan::components::physical_position::{
    DerivedColumn, DerivedColumns, DerivedKind, PhysicalPosition, hidden_position_name,
    validate_row_ids,
};
use crate::nodes::io_sources::multi_scan::components::physical_slice::PhysicalSlice;
use crate::nodes::io_sources::multi_scan::components::projection::builder::ProjectionBuilder;
use crate::nodes::io_sources::multi_scan::components::reader_operation_pushdown::ReaderOperationPushdown;
use crate::nodes::io_sources::multi_scan::pipeline::models::{
    ExtraOperations, ReadBytesLimit, StartReaderArgsConstant, StartReaderArgsPerFile,
    StartedReader, StartedReaderOutput, StartedReaderState, UnorderedFiles,
};
use crate::nodes::io_sources::multi_scan::pipeline::tasks::post_apply_extra_ops::PostApplyExtraOps;
use crate::nodes::io_sources::multi_scan::reader_interface::capabilities::ReaderCapabilities;
use crate::nodes::io_sources::multi_scan::reader_interface::{
    BeginReadArgs, FetchStrategy, FileReader, FileReaderCallbacks, Projection,
};

/// Starts readers, potentially multiple at the same time if it can.
pub struct ReaderStarter {
    pub reader_capabilities: ReaderCapabilities,
    pub readers_init_iter: BoxStream<'static, PolarsResult<InitializedReaderState>>,
    pub n_sources: usize,
    pub started_reader_tx: tokio::sync::mpsc::Sender<StartedReader>,
    pub max_concurrent_scans: usize,
    pub read_bytes_limit: ReadBytesLimit,
    pub unordered_files: Option<UnorderedFiles>,
    /// In ordered mode, when the reader caps its concurrency: a slot per started reader,
    /// held until it is joined.
    pub ordered_reader_slots: Option<Arc<Semaphore>>,
    pub skip_files_mask: Option<SkipFilesMask>,
    pub extra_ops: ExtraOperations,
    pub constant_args: StartReaderArgsConstant,
    pub verbose: bool,
}

pub struct InitializedReaderState {
    pub scan_source_idx: usize,
    pub scan_source: ScanSource,
    pub reader: Box<dyn FileReader>,
    pub n_rows_in_file: Option<RowCounter>,
    pub row_deletions: Option<RowDeletionsInit>,
    pub equality_probe: Option<EqualityProbeInit>,
}

impl ReaderStarter {
    pub async fn run(self) -> PolarsResult<()> {
        let ReaderStarter {
            reader_capabilities,
            mut readers_init_iter,
            n_sources,
            started_reader_tx,
            max_concurrent_scans,
            read_bytes_limit,
            unordered_files,
            ordered_reader_slots,
            skip_files_mask,
            extra_ops,
            constant_args,
            verbose,
        } = self;

        // Notes:
        // * This is unused if we aren't slicing or row indexing.
        let mut current_row_position: Option<RowCounter> = extra_ops
            .has_row_index_or_slice()
            .then_some(RowCounter::default());

        let wait_group = WaitGroup::default();

        loop {
            // Note: This loop should only do basic bookkeeping (e.g. slice position) and reader initialization.
            // It should avoid doing compute as much as possible - those should instead be deferred to spawned tasks.

            let pre_slice_this_file = extra_ops
                .pre_slice
                .map(|x| {
                    PolarsResult::Ok(if x.is_negative() {
                        Some(x)
                    } else {
                        x.offsetted(current_row_position.unwrap().num_rows()?)
                    })
                })
                .transpose()?
                .flatten();

            if current_row_position.is_some() && verbose {
                eprintln!(
                    "[ReaderStarter]: \
                    current_row_position: {current_row_position:?}, \
                    pre_slice_this_file: {pre_slice_this_file:?}"
                )
            }

            if pre_slice_this_file.as_ref().is_some_and(|x| x.is_empty()) {
                if verbose {
                    eprintln!("[ReaderStarter]: Stopping (pre_slice)")
                }
                break;
            }

            let Some(InitializedReaderState {
                scan_source_idx,
                scan_source,
                mut reader,
                mut n_rows_in_file,
                row_deletions,
                equality_probe,
            }) = readers_init_iter.next().await.transpose()?
            else {
                if verbose {
                    eprintln!("[ReaderStarter]: Stopping (no more readers)")
                }
                break;
            };

            if verbose {
                eprintln!("[ReaderStarter]: scan_source_idx: {scan_source_idx}")
            }

            // Note: We `.await` here for the row deletions to be fully loaded.
            //       For this reason it's important that we already spawn background tasks to fully
            //       load them at the reader pre-initialization stage.
            // An Iceberg mask that deletes nothing would only block pushdown into the reader.
            // Delta masks may hold nulls, which `num_deleted_rows` does not count.
            let external_filter_mask = if let Some(row_deletions) = row_deletions {
                Some(row_deletions.into_external_filter_mask().await?).filter(|mask| {
                    !matches!(mask, ExternalFilterMask::Iceberg { .. })
                        || mask.num_deleted_rows(mask.len()) > 0
                })
            } else {
                None
            };

            // Awaited before any skip, so that errors from building the key maps still raise.
            let equality_probe = match equality_probe {
                Some(init) => Some(init.into_read().await?),
                None => None,
            };

            // * This translates the `pre_slice` to physical offsets (i.e. apply before deleting rows).
            //   The slice remains the same if there are no row deletions.
            let pre_slice_this_file: Option<PhysicalSlice> = pre_slice_this_file.map(|pre_slice| {
                if pre_slice.is_positive() {
                    PhysicalSlice::new(pre_slice, external_filter_mask.as_ref())
                } else {
                    // This is hit here for NDJSON single file negative slice, we just passthrough
                    // in this case.
                    if external_filter_mask.is_some() {
                        unimplemented!(
                            "{pre_slice:?} {}",
                            ExternalFilterMask::log_display(external_filter_mask.as_ref())
                        )
                    }

                    assert!(
                        (extra_ops.row_index.is_none()
                            || reader_capabilities.contains(ReaderCapabilities::ROW_INDEX))
                            && (external_filter_mask.is_none()
                                || reader_capabilities
                                    .contains(ReaderCapabilities::EXTERNAL_FILTER_MASK))
                    );

                    PhysicalSlice {
                        slice: pre_slice,
                        // Note, this is not the correct starting position. The assertion above
                        // should ensure this value is not used in post-apply.
                        slice_start_position: RowCounter::default(),
                    }
                }
            });

            let row_index_this_file = {
                let current_row_position = if let Some(current_row_position) = current_row_position
                {
                    current_row_position.num_rows_idxsize_saturating()?
                } else {
                    IdxSize::MAX
                };

                extra_ops.row_index.clone().map(|mut ri| {
                    ri.offset = ri.offset.saturating_add(current_row_position);
                    ri
                })
            };

            let extra_ops_this_file = ExtraOperations {
                row_index: row_index_this_file,
                pre_slice: pre_slice_this_file
                    .as_ref()
                    .map(|phys_slice: &PhysicalSlice| phys_slice.slice),
                // Other operations don't need updating per file
                ..extra_ops.clone()
            };

            // &str that holds the reason
            let mut skip_read_reason: Option<&'static str> = skip_files_mask
                .as_ref()
                .is_some_and(|x| x.is_skipped_file(scan_source_idx))
                .then_some("skip_files_mask");

            if skip_read_reason.is_some() {
                // If this is not the case then the reader does not need to be sent here.
                debug_assert!(extra_ops.has_row_index_or_slice())
            }

            // `fast_n_rows_in_file()` or negative slice, we know the exact row count here already.
            // After this point, if n_rows_in_file is `Some`, it should contain the exact physical
            // and deleted row counts.
            if let Some(n_rows_in_file) = n_rows_in_file.as_mut() {
                if let Some(external_filter_mask) = external_filter_mask.as_ref() {
                    unsafe {
                        n_rows_in_file.set_deleted_rows(
                            external_filter_mask
                                .num_deleted_rows(n_rows_in_file.num_physical_rows()),
                        )
                    }
                }

                // Only deletes known before the read can skip it, so a single-pass file is read
                // even if all its rows are deleted.
                if n_rows_in_file.num_rows()? == 0 {
                    skip_read_reason = Some("0 rows")
                } else if pre_slice_this_file.as_ref().is_some_and(|phys_slice| {
                    phys_slice
                        .slice
                        .resolve(n_rows_in_file.num_physical_rows())
                        .is_empty()
                }) {
                    skip_read_reason = Some("0 rows after slice")
                }
            }

            let should_update_row_position =
                extra_ops.has_row_index_or_slice() && n_sources - scan_source_idx > 1;

            if let Some(skip_read_reason) = skip_read_reason {
                if verbose {
                    eprintln!(
                        "[ReaderStarter]: scan_source_idx: {scan_source_idx}: \
                        skip read ({skip_read_reason}): \
                        n_rows_in_file: {n_rows_in_file:?}, \
                        pre_slice: {pre_slice_this_file:?}"
                    );
                    if let Some(read) = &equality_probe {
                        read.probe.log_counts();
                    }
                }

                if started_reader_tx.is_closed() {
                    break;
                }

                // We are tracking the row position so we need the row count from this file even if it's skipped.
                if should_update_row_position {
                    let Some(current_row_position) = current_row_position.as_mut() else {
                        panic!()
                    };

                    let pre_slice_this_file =
                        pre_slice_this_file.map(|phys_slice| phys_slice.slice);

                    // Should never: Negative slice should only hit this loop in the case:
                    // * Single NDJSON file that is not filtered out.
                    if let Some(Slice::Negative { .. }) = pre_slice_this_file {
                        panic!();
                    }

                    let slice_end = pre_slice_this_file.as_ref().and_then(Slice::end_position);

                    let get_row_count = async {
                        let num_physical_rows =
                            reader.row_position_after_slice(pre_slice_this_file).await?;

                        let num_deleted_rows = external_filter_mask.as_ref().map_or(0, |mask| {
                            mask.num_deleted_rows(usize::try_from(num_physical_rows).unwrap())
                        });

                        let file_row_count = RowCounter::new(num_physical_rows, num_deleted_rows);

                        if verbose {
                            eprintln!(
                                "[ReaderStarter]: scan_source_idx: {scan_source_idx}: \
                                file_row_count: {file_row_count:?}"
                            )
                        }

                        PolarsResult::Ok(file_row_count)
                    };

                    if let Some(n_rows_in_file) = n_rows_in_file
                        && cfg!(debug_assertions)
                    {
                        let row_count = get_row_count.await?;

                        // `row_position_after_slice` may stop counting at the end of the slice
                        // (external readers may also return a full count cached from an earlier
                        // call), so it is only guaranteed to be the full row count if the slice
                        // does not end inside this file. Advancing by either count is fine: if
                        // the slice ends here, no rows of later files are read.
                        if slice_end.is_none_or(|end| end >= n_rows_in_file.num_physical_rows()) {
                            assert_eq!(n_rows_in_file, row_count)
                        } else {
                            let end = slice_end.unwrap();
                            let n = row_count.num_physical_rows();
                            assert!(
                                (end..=n_rows_in_file.num_physical_rows()).contains(&n),
                                "row_position_after_slice: {n}, slice end: {end}, \
                                n_rows_in_file: {n_rows_in_file:?}"
                            )
                        }
                    } else {
                        n_rows_in_file = Some(get_row_count.await?)
                    }

                    *current_row_position = current_row_position.add(n_rows_in_file.unwrap());
                }

                continue;
            }

            let (row_position_on_end_tx, row_position_on_end_rx) =
                if should_update_row_position && n_rows_in_file.is_none() {
                    let (tx, rx) = oneshot_channel::channel();
                    (Some(tx), Some(rx))
                } else {
                    (None, None)
                };

            let callbacks = FileReaderCallbacks {
                row_position_on_end_tx,
                ..Default::default()
            };

            let slot = match (&unordered_files, &ordered_reader_slots) {
                (Some(u), _) => Some(u.reader_slots.clone().acquire_owned().await.unwrap()),
                (None, Some(slots)) => Some(slots.clone().acquire_owned().await.unwrap()),
                (None, None) => None,
            };
            let read_bytes = match reader.local_read_size() {
                Some(bytes) => {
                    let permit = read_bytes_limit.acquire(bytes).await;
                    if verbose {
                        eprintln!(
                            "[ReaderStarter]: acquired read bytes \
                            (scan_source_idx: {scan_source_idx}, KiB: {})",
                            permit.num_permits()
                        )
                    }
                    Some(permit)
                },
                None => None,
            };

            reader.prepare_read()?;

            // A bounded slice may stop early. One that reaches the known end reads the whole file.
            let fetch_strategy = match pre_slice_this_file.as_ref().map(|x| x.slice) {
                Some(slice @ Slice::Positive { .. })
                    if n_rows_in_file.as_ref().is_none_or(|n| {
                        slice
                            .end_position()
                            .is_some_and(|end| end < n.num_physical_rows())
                    }) =>
                {
                    FetchStrategy::Progressive
                },
                _ => FetchStrategy::Eager,
            };

            let start_args_this_file = StartReaderArgsPerFile {
                scan_source,
                scan_source_idx,
                reader,
                pre_slice_this_file,
                extra_ops_this_file,
                callbacks,
                external_filter_mask: external_filter_mask.clone(),
                equality_probe,
                fetch_strategy,
            };

            let reader_start_task_handle = AbortOnDropHandle::new(executor::spawn(
                TaskPriority::Low,
                constant_args.task_metrics.as_deref(),
                start_reader_impl(constant_args.clone(), start_args_this_file),
            ));

            if started_reader_tx
                .send(StartedReader {
                    handle: reader_start_task_handle,
                    wait_token: wait_group.token(),
                    slot,
                    read_bytes,
                })
                .await
                .is_err()
            {
                break;
            };

            // If we have row index or slice, we must wait for the row position callback before
            // we can start the next reader. This will be very fast for e.g. Parquet / IPC, but
            // for CSV / NDJSON this will be slower.
            //
            // Note: If this reader ends early due to an error, we may start the next reader with an incorrect
            // row position. But downstream will never connect the next reader to the bridge as it should join
            // on this reader and already exit from the error.
            //
            // TODO:
            // * Parallelize the CSV row count
            // * NDJSON skips rows (i.e. non-zero offset) in a single-threaded manner.
            if let Some(current_row_position) = current_row_position.as_mut() {
                let mut row_position_this_file = RowCounter::default();

                'set_row_position_this_file: {
                    if let Some(v) = n_rows_in_file {
                        row_position_this_file = v;
                        break 'set_row_position_this_file;
                    };

                    // Note, can be None on the last scan source.
                    let Some(rx) = row_position_on_end_rx else {
                        break 'set_row_position_this_file;
                    };

                    let Ok(num_physical_rows) = rx.recv().await else {
                        break 'set_row_position_this_file;
                    };

                    let num_deleted_rows = external_filter_mask.map_or(0, |external_filter_mask| {
                        external_filter_mask
                            .num_deleted_rows(usize::try_from(num_physical_rows).unwrap())
                    });

                    row_position_this_file = RowCounter::new(num_physical_rows, num_deleted_rows);
                }

                *current_row_position = current_row_position.add(row_position_this_file);
            }

            if skip_read_reason.is_none() && max_concurrent_scans == 1 {
                if verbose {
                    eprintln!("[ReaderStarter]: max_concurrent_scans is 1, waiting..")
                }

                wait_group.wait().await;
            }
        }

        Ok(())
    }
}

/// This function gets run in a spawned task to avoid blocking the ReaderStarter's loop.
async fn start_reader_impl(
    constant_args: StartReaderArgsConstant,
    args_this_file: StartReaderArgsPerFile,
) -> PolarsResult<StartedReaderState> {
    let StartReaderArgsConstant {
        file_row_position,
        source_metadata,
        hive_parts,
        final_output_schema,
        output_schema_after_predicate,
        reader_capabilities,
        file_projection_builder: scan_projection_builder,
        cast_columns_policy,
        extra_columns_policy,
        missing_columns_policy,
        forbid_extra_columns,
        num_pipelines,
        disable_morsel_split,
        maintain_order,
        last_morsel_pipelines,
        verbose,
        task_metrics: _,
    } = constant_args;

    let StartReaderArgsPerFile {
        scan_source,
        scan_source_idx,
        mut reader,
        pre_slice_this_file,
        extra_ops_this_file,
        mut callbacks,
        external_filter_mask,
        equality_probe,
        fetch_strategy,
    } = args_this_file;

    // Extra columns are checked against the scan's projection without the hidden keys. Under a
    // name mapping, a hidden key would map a file column to a table field.
    let forbid_file_iceberg_schema = match (&equality_probe, &forbid_extra_columns) {
        (Some(_), Some(_)) => {
            resolve_file_iceberg_schema(reader.as_mut(), &scan_projection_builder).await?
        },
        _ => None,
    };

    // A file with an equality probe also reads the key columns the scan does not project.
    let (mut file_projection_builder, hidden_columns, mut equality_probe) = match equality_probe {
        Some(EqualityProbeRead {
            projection_builder,
            hidden_columns,
            probe,
        }) => (projection_builder, Some(hidden_columns), Some(probe)),
        None => (scan_projection_builder, None, None),
    };

    let file_iceberg_schema =
        resolve_file_iceberg_schema(reader.as_mut(), &file_projection_builder).await?;

    // The probe does not track the positions of deleted rows, which a slice or row index needs.
    polars_ensure!(
        equality_probe.is_none() || !extra_ops_this_file.has_row_index_or_slice(),
        ComputeError: "iceberg equality deletes: key probe with a slice or row index"
    );

    let mut extra_ops_post = extra_ops_this_file;

    let mut derived = Vec::new();
    if let Some(name) = file_row_position.filter(|name| final_output_schema.contains(name)) {
        derived.push(DerivedColumn {
            name,
            kind: DerivedKind::Position,
        });
    }
    if let Some(file_ids) = source_metadata
        .file_ids
        .filter(|f| final_output_schema.contains(&f.name))
    {
        derived.push(DerivedColumn {
            kind: DerivedKind::FileId(file_ids.ids[scan_source_idx]),
            name: file_ids.name,
        });
    }
    if let Some(lineage) = &source_metadata.row_lineage {
        let row_id = (lineage.row_id.as_ref()).filter(|n| final_output_schema.contains(n));
        let sequence = (lineage.last_updated_sequence_number.as_ref())
            .filter(|n| final_output_schema.contains(n));
        let file_lineage = (row_id.is_some() || sequence.is_some())
            .then(|| lineage.sources[scan_source_idx])
            .flatten();
        let projects = |name: &PlSmallStr| file_projection_builder.projects_column(name);

        // An output column reads its stored field if the file has a first row ID and holds it.
        let mut reads_stored: Vec<&PlSmallStr> = [row_id, sequence]
            .into_iter()
            .flatten()
            .filter(|name| file_lineage.is_some() && projects(name))
            .collect();
        if !reads_stored.is_empty() {
            let file_schema = reader.file_schema().await?;
            reads_stored.retain(|name| {
                file_projection_builder.file_holds_column(
                    name,
                    &file_schema,
                    file_iceberg_schema.as_ref(),
                )
            });
        }

        if let Some(name) = row_id {
            let first_row_id = file_lineage.map(|f| f.first_row_id);
            if let Some(first_row_id) = first_row_id {
                validate_row_ids(first_row_id, reader.n_rows_in_file().await?)?;
            }
            derived.push(DerivedColumn {
                name: name.clone(),
                kind: DerivedKind::RowId {
                    first_row_id,
                    reads_stored: reads_stored.contains(&name),
                },
            });
        }
        if let Some(name) = sequence {
            let inherited = file_lineage
                .map(|f| {
                    f.data_sequence_number.ok_or_else(|| {
                        let source = scan_source.as_scan_source_ref();
                        let path = source.to_include_path_name();
                        polars_err!(InvalidOperation:
                            "row lineage: '{name}' requires a data sequence number for file '{path}'")
                    })
                })
                .transpose()?;
            derived.push(DerivedColumn {
                name: name.clone(),
                kind: DerivedKind::LastUpdatedSequenceNumber {
                    inherited,
                    reads_stored: reads_stored.contains(&name),
                },
            });
        }

        // Drop lineage fields that no output column or equality key reads, before casts and
        // missing-column checks.
        let probe_keys = equality_probe.as_ref().map_or(&[][..], |p| p.key_names());
        let unread: Vec<PlSmallStr> = (lineage.column_names())
            .filter(|name| {
                projects(name) && !reads_stored.contains(name) && !probe_keys.contains(*name)
            })
            .cloned()
            .collect();
        if !unread.is_empty() {
            file_projection_builder = file_projection_builder.without_columns(&unread);
        }
    }

    let file_projection = file_projection_builder.build_projection(
        None,
        file_iceberg_schema.as_ref(),
        cast_columns_policy.clone(),
        scan_source_idx,
    )?;

    // The position takes the reader's row-index slot if it has one, else post attaches it.
    let mut physical_position = None;
    let position = if derived.iter().any(|d| d.kind.needs_position()) {
        let physical_schema = reader.file_schema().await?;
        let name = hidden_position_name(|name| {
            physical_schema.contains(name)
                || final_output_schema.contains(name)
                || equality_probe
                    .as_ref()
                    .is_some_and(|p| p.key_names().iter().any(|k| k.as_str() == name))
        });
        Some(
            if reader_capabilities.contains(ReaderCapabilities::ROW_INDEX) {
                physical_position = Some(RowIndex {
                    name: name.clone(),
                    offset: 0,
                });
                PhysicalPosition::Reader(name)
            } else {
                PhysicalPosition::Post(name)
            },
        )
    } else {
        None
    };
    let position_in_post = position.as_ref().is_some_and(|p| p.is_post());
    let derived_columns = (!derived.is_empty()).then_some(DerivedColumns {
        position,
        columns: derived,
    });

    // Derived columns exist only in post.
    let predicate_reads_derived = derived_columns.as_ref().is_some_and(|c| {
        c.columns.iter().any(|d| {
            extra_ops_post
                .predicate
                .as_ref()
                .is_some_and(|p| p.scan_io_predicate.reads_column(&d.name))
        })
    });
    // With a probe, the reader may only run an infallible predicate, as it sees deleted rows.
    let fallible_with_probe = equality_probe.is_some()
        && extra_ops_post
            .predicate
            .as_ref()
            .is_some_and(|p| p.fallible);
    // A reader filter would drop rows before post attaches the position.
    let keep_predicate_in_post = predicate_reads_derived || position_in_post || fallible_with_probe;

    let (
        mut projection_to_reader,
        projection_to_post,
        row_index,
        pre_slice,
        mut predicate,
        external_filter_mask,
    ) = ReaderOperationPushdown {
        file_projection: file_projection.clone(),
        physical_position,
        reader_capabilities,
        external_filter_mask: external_filter_mask.clone(),
        keep_predicate_in_post,
        extra_ops_post: &mut extra_ops_post,
    }
    .push_operations();

    if let Some(probe) = &mut equality_probe {
        probe.filter = match (predicate.is_some(), extra_ops_post.predicate.is_some()) {
            (false, false) => None,
            (true, false) => Some("reader"),
            (true, true) => Some("reader and after probe"),
            (false, true) if fallible_with_probe => Some("after probe (fallible)"),
            (false, true) => Some("after probe"),
        };
    }

    // Columns that are only read to evaluate the predicate.
    //
    // * If the reader got the predicate and it is not evaluated in post, the reader (which
    //   evaluates it, and has checked the predicate columns exist) need not emit them. The
    //   post-applied operations produce the narrowed schema plus the key columns of the probe.
    //   The reader can still use the row index and file path to evaluate its predicate.
    // * Otherwise the post-applied operations keep the wide schema (so that a post-applied
    //   predicate has its columns, and missing columns are still reported), and narrow it after.
    let mut final_output_schema = final_output_schema;
    let mut output_schema_after_predicate = output_schema_after_predicate;
    let mut drop_columns_after_predicate = Default::default();

    if extra_ops_post.predicate.is_none()
        && extra_ops_post.row_index.is_none()
        && predicate.is_some()
        && let Some(narrow) = output_schema_after_predicate.as_ref()
    {
        let narrow = narrow.clone();
        // The probe runs after the reader and needs the key columns.
        let probe_keys = equality_probe.as_ref().map_or(&[][..], |p| p.key_names());

        // The path name is still needed below for the predicate's external constants.
        drop_columns_after_predicate = final_output_schema
            .iter_names()
            .enumerate()
            .filter(|(idx, name)| {
                *idx != extra_ops_post.row_index_col_idx
                    && *idx != extra_ops_post.file_path_col_idx
                    && !narrow.contains(name)
                    && !probe_keys.contains(name)
            })
            .map(|(_, name)| name.clone())
            .collect();

        // Key columns outside `narrow` are appended, and dropped after the probe.
        let is_key_outside =
            |name: &PlSmallStr| !narrow.contains(name) && probe_keys.contains(name);
        let post_schema = if final_output_schema.iter_names().any(is_key_outside) {
            let post_schema: Schema = narrow
                .iter()
                .chain(
                    final_output_schema
                        .iter()
                        .filter(|(name, _)| is_key_outside(name)),
                )
                .map(|(name, dtype)| (name.clone(), dtype.clone()))
                .collect();
            Arc::new(post_schema)
        } else {
            narrow.clone()
        };

        // A synthetic column may be absent from either schema.
        extra_ops_post.row_index_col_idx = remap_col_idx(
            &final_output_schema,
            &post_schema,
            extra_ops_post.row_index_col_idx,
        );
        extra_ops_post.file_path_col_idx = remap_col_idx(
            &final_output_schema,
            &post_schema,
            extra_ops_post.file_path_col_idx,
        );

        output_schema_after_predicate = (post_schema.len() > narrow.len()).then_some(narrow);
        final_output_schema = post_schema;
    }

    // Key columns read for the probe only are dropped after the predicate.
    if let Some(hidden) = hidden_columns.filter(|x| !x.is_empty()) {
        let (wide, narrow) = with_hidden_columns(
            &final_output_schema,
            output_schema_after_predicate.as_ref(),
            &hidden,
        );
        extra_ops_post.row_index_col_idx = remap_col_idx(
            &final_output_schema,
            &wide,
            extra_ops_post.row_index_col_idx,
        );
        extra_ops_post.file_path_col_idx = remap_col_idx(
            &final_output_schema,
            &wide,
            extra_ops_post.file_path_col_idx,
        );
        final_output_schema = wide;
        output_schema_after_predicate = Some(narrow);
    }

    // Position of the first morsel sent by the reader.
    let first_morsel_position = if pre_slice.is_some() {
        // Pre-slice was pushed to reader.
        let Some(PhysicalSlice {
            slice: _,
            slice_start_position,
        }) = pre_slice_this_file
        else {
            panic!("{pre_slice_this_file:?}")
        };

        slice_start_position
    } else {
        RowCounter::default()
    };

    if verbose {
        eprintln!(
            "[ReaderStarter]: \
            scan_source_idx: {scan_source_idx}: \
            pre_slice_to_reader: {:?}, \
            fetch_strategy: {:?}, \
            external_filter_mask: {}, \
            file_iceberg_schema: {:?}",
            pre_slice,
            fetch_strategy,
            ExternalFilterMask::log_display(external_filter_mask.as_ref()),
            file_iceberg_schema,
        )
    }

    verbose_print_sensitive(|| {
        format!(
            "[ReaderStarter]: \
            projection_to_reader: {projection_to_reader:?}, \
            projection_to_post: {projection_to_post:?}"
        )
    });

    let file_schema_rx = if forbid_extra_columns.is_some() {
        // Upstream should not have any reason to attach this.
        assert!(callbacks.file_schema_tx.is_none());
        let (tx, rx) = oneshot_channel::channel();
        callbacks.file_schema_tx = Some(tx);
        Some(rx)
    } else {
        None
    };

    // Should not have both of these set, as the `n_rows_in_file` will cause the `row_position_on_end`
    // callback to be unnecessarily blocked in CSV and NDJSON.
    debug_assert!(
        !(callbacks.row_position_on_end_tx.is_some() && callbacks.n_rows_in_file_tx.is_some()),
    );

    if let Some(predicate) = predicate.as_mut() {
        assert!(!projection_to_post.has_projection_transforms());

        let reader_file_schema = reader.file_schema().await?;

        // If we are sending a filter into the reader, fully initialize and resolve the projection
        // here (i.e. column renaming / casting).
        projection_to_reader = match projection_to_reader {
            Projection::Plain(projected_schema) => {
                assert!(file_iceberg_schema.is_none());
                assert!(matches!(
                    file_projection_builder,
                    ProjectionBuilder::Plain(_)
                ));
                assert!(matches!(projection_to_post, Projection::Plain(_)));

                ProjectionBuilder::new(projected_schema, None, None, None).build_projection(
                    Some(reader_file_schema.as_ref()),
                    None,
                    cast_columns_policy.clone(),
                    scan_source_idx,
                )?
            },
            Projection::Mapped { .. } => projection_to_reader,
        };

        let mut external_predicate_cols = Vec::with_capacity(
            hive_parts.as_ref().map_or(0, |x| x.df().width())
                + extra_ops_post.include_file_paths.is_some() as usize
                + projection_to_reader.num_missing_columns().unwrap_or(0),
        );

        if let Some(hp) = &hive_parts {
            external_predicate_cols.extend(
                hp.df()
                    .columns()
                    .iter()
                    .filter(|c| predicate.scan_io_predicate.reads_column(c.name()))
                    .map(|c| {
                        (
                            c.name().clone(),
                            Scalar::new(
                                c.dtype().clone(),
                                c.get(scan_source_idx).unwrap().into_static(),
                            ),
                        )
                    }),
            );
        }

        if let Some(col_name) = extra_ops_post.include_file_paths.clone() {
            external_predicate_cols.push((
                col_name,
                Scalar::new(
                    DataType::String,
                    AnyValue::StringOwned(
                        scan_source
                            .as_scan_source_ref()
                            .to_include_path_name()
                            .into(),
                    ),
                ),
            ))
        }

        for (missing_col_name, dtype, default_value) in
            file_projection.iter_missing_columns(Some(&reader_file_schema))?
        {
            match &missing_columns_policy {
                MissingColumnsPolicy::Insert => {
                    if predicate.scan_io_predicate.reads_column(missing_col_name) {
                        external_predicate_cols.push((
                            missing_col_name.clone(),
                            default_value
                                .cloned()
                                .unwrap_or_else(|| Scalar::null(dtype.clone())),
                        ));
                    }
                },
                MissingColumnsPolicy::Raise => return Err(missing_column_err(missing_col_name)),
            }
        }

        predicate
            .scan_io_predicate
            .set_external_constant_columns(external_predicate_cols);
    }

    // Post-applied row index, slice and row deletions depend on the row position.
    let maintain_order = maintain_order
        || position_in_post
        || extra_ops_post.row_index.is_some()
        || extra_ops_post.pre_slice.is_some()
        || external_filter_mask.is_some();

    let begin_read_args = BeginReadArgs {
        projection: projection_to_reader,
        row_index,
        pre_slice,
        predicate,
        drop_columns_after_predicate,
        cast_columns_policy: cast_columns_policy.clone(),
        missing_columns_policy,
        extra_columns_policy,
        num_pipelines,
        disable_morsel_split,
        maintain_order,
        last_morsel_pipelines,
        fetch_strategy,
        callbacks,
    };

    let disjoint_view_ranges = reader.disjoint_view_ranges();
    let (mut reader_output_port, reader_handle) = reader.begin_read(begin_read_args)?;

    let reader_handle = AbortOnDropHandle::new(reader_handle);

    if let Some(forbid_extra_columns) = forbid_extra_columns {
        if let Ok(this_file_schema) = file_schema_rx.unwrap().recv().await {
            forbid_extra_columns.check_file_schema(
                &this_file_schema,
                forbid_file_iceberg_schema
                    .as_ref()
                    .or(file_iceberg_schema.as_ref()),
                scan_source.as_scan_source_ref().to_include_path_name(),
            )?;
        } else {
            drop(reader_output_port);
            return Err(reader_handle.await.unwrap_err());
        }
    }

    let first_morsel = reader_output_port.recv().await.ok();

    let ops_applier = if let Some(first_morsel) = &first_morsel {
        let final_output_schema = final_output_schema.clone();
        let extra_ops = extra_ops_post;

        if verbose {
            eprintln!(
                "start_reader_impl: \
                scan_source_idx: {scan_source_idx}, \
                first_morsel_position: {first_morsel_position:?}"
            )
        }

        ApplyExtraOps::Uninitialized {
            derived_columns,
            final_output_schema,
            projection: projection_to_post,
            cast_columns_policy,
            missing_columns_policy,
            output_schema_after_predicate,
            extra_ops,
            scan_source: scan_source.clone(),
            scan_source_idx,
            hive_parts,
            external_filter_mask,
            equality_probe,
            disjoint_view_ranges,
        }
        .initialize(first_morsel.df().await.schema())?
    } else {
        if verbose && let Some(probe) = &equality_probe {
            probe.log_counts();
        }
        ApplyExtraOps::Noop
    };

    // Note: We assume that if we have an Initialized ops_applier, then the first_morsel is Some(_).

    if verbose {
        eprintln!(
            "start_reader_impl: \
            scan_source_idx: {scan_source_idx}, \
            ApplyExtraOps::{}, \
            first_morsel_position: {first_morsel_position:?}",
            ops_applier.variant_name(),
        );
    }

    let output = match ops_applier {
        ApplyExtraOps::Initialized { .. } => {
            let ops_applier = Arc::new(ops_applier);
            let first_morsel = first_morsel.unwrap();

            StartedReaderOutput::PostWork(PostApplyExtraOps {
                reader_output_port,
                ops_applier,
                first_morsel,
                first_morsel_position,
            })
        },

        ApplyExtraOps::Columns(columns) => StartedReaderOutput::Bridge {
            bridge_recv_port: BridgeRecvPort::Direct {
                rx: reader_output_port,
                first_morsel,
                columns: Some(columns),
            },
        },

        ApplyExtraOps::Noop => StartedReaderOutput::Bridge {
            bridge_recv_port: BridgeRecvPort::Direct {
                rx: reader_output_port,
                first_morsel,
                columns: None,
            },
        },

        ApplyExtraOps::Uninitialized { .. } => unreachable!(),
    };

    let state = StartedReaderState {
        output,
        reader_handle,
    };

    Ok(state)
}

/// The Iceberg schema of a data file. A file without field IDs takes them from the name mapping.
async fn resolve_file_iceberg_schema(
    reader: &mut dyn FileReader,
    builder: &ProjectionBuilder,
) -> PolarsResult<Option<IcebergSchema>> {
    let ProjectionBuilder::Iceberg {
        projected_iceberg_schema,
        table_has_name_mapping,
        ..
    } = builder
    else {
        return Ok(None);
    };
    reader
        .file_arrow_schema()
        .await?
        .map(|x| {
            IcebergSchema::from_arrow_schema_with_name_mapping(
                x.as_ref(),
                projected_iceberg_schema,
                *table_has_name_mapping,
            )
        })
        .transpose()
}

/// The index in `to` of the column at `idx` in `from`, or `usize::MAX`.
fn remap_col_idx(from: &Schema, to: &Schema, idx: usize) -> usize {
    from.get_at_index(idx)
        .and_then(|(name, _)| to.index_of(name))
        .unwrap_or(usize::MAX)
}

/// Appends the `hidden` key columns to `wide`. The schema after the predicate leaves them out.
fn with_hidden_columns(
    wide: &Arc<Schema>,
    narrow: Option<&Arc<Schema>>,
    hidden: &Schema,
) -> (Arc<Schema>, Arc<Schema>) {
    let mut post_wide = wide.as_ref().clone();
    post_wide.extend(
        hidden
            .iter()
            .map(|(name, dtype)| (name.clone(), dtype.clone())),
    );
    debug_assert_eq!(post_wide.len(), wide.len() + hidden.len());
    (Arc::new(post_wide), narrow.unwrap_or(wide).clone())
}
