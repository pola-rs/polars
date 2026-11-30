use std::sync::{Arc, OnceLock};

#[cfg(feature = "python")]
use polars_arrow::array::ListArray;
use polars_arrow::array::{Array, BooleanArray};
use polars_arrow::bitmap::bitmask::BitMask;
use polars_arrow::bitmap::{Bitmap, MutableBitmap};
use polars_async::executor::{self, AbortOnDropHandle, TaskMetricAggregator, TaskPriority};
use polars_buffer::Buffer;
use polars_core::frame::DataFrame;
use polars_core::prelude::{BooleanChunked, ChunkAgg, DataType, NamedFrom};
use polars_core::schema::{Schema, SchemaRef};
use polars_core::series::Series;
use polars_core::utils::accumulate_dataframes_vertical_unchecked;
use polars_error::{PolarsResult, feature_gated, polars_bail, polars_err};
use polars_io::cloud::CloudOptions;
use polars_io::cloud::concurrency_config::FetchConfig;
use polars_io::utils::byte_source::{ByteSource, DynByteSourceBuilder};
use polars_plan::dsl::deletion::DeletionFilesList;
#[cfg(feature = "python")]
use polars_plan::dsl::deletion::DeltaDeletionVectorProvider;
use polars_plan::dsl::{CastColumnsPolicy, ScanSource, ScanSources};
#[cfg(feature = "parquet")]
use polars_utils::aliases::PlHashSet;
use polars_utils::aliases::{InitHashMaps, PlHashMap};
use polars_utils::format_pl_smallstr;
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::slice_enum::Slice;

use crate::metrics::IOMetrics;
#[cfg(feature = "parquet")]
use crate::nodes::io_sources::multi_scan::components::equality_deletes::{
    EqualityDeletes, SinglePassScan,
};
use crate::nodes::io_sources::multi_scan::components::equality_keys::EqualityProbeInit;
#[cfg(feature = "parquet")]
use crate::nodes::io_sources::multi_scan::components::projection::builder::ProjectionBuilder;
use crate::nodes::io_sources::multi_scan::config::MultiScanConfig;
use crate::nodes::io_sources::multi_scan::reader_interface::builder::FileReaderBuilder;
use crate::nodes::io_sources::multi_scan::reader_interface::{BeginReadArgs, FileReaderCallbacks};
#[cfg(feature = "parquet")]
use crate::nodes::io_sources::parquet::builder::ParquetReaderBuilder;

#[allow(clippy::large_enum_variant)]
#[derive(Clone)]
pub enum DeletionFilesProvider {
    None,

    #[cfg(feature = "parquet")]
    Iceberg {
        data_paths: Buffer<PlRefPath>,
        deletes: Arc<polars_plan::dsl::deletion::IcebergDeletionFiles>,
        /// Present if a source has equality deletes.
        equality: Option<Arc<EqualityDeletes>>,
        // Amortized allocations
        reader_builder: Box<ParquetReaderBuilder>,
        projected_schema: SchemaRef,
        deletion_load_tasks: Arc<
            parking_lot::Mutex<
                PlHashMap<PlRefPath, Arc<tokio::sync::OnceCell<PuffinDeletionVectors>>>,
            >,
        >,
    },
    #[cfg(feature = "python")]
    DeltaDeletionVector {
        provider: DeltaDeletionVectorProvider,
        selected_paths: Buffer<PlRefPath>,
        cache: Arc<tokio::sync::OnceCell<Option<ListArray<i64>>>>,
        task_metrics: Option<Arc<TaskMetricAggregator>>,
    },
}

impl DeletionFilesProvider {
    pub fn try_new(
        config: &MultiScanConfig,
        execution_state: &crate::execute::StreamingExecutionState,
        io_metrics: Option<Arc<IOMetrics>>,
    ) -> PolarsResult<Self> {
        let selected_sources = config.sources.clone();
        match config.deletion_files.clone() {
            Some(DeletionFilesList::Iceberg(deletes)) => feature_gated!("parquet", {
                deletes.validate(Some(selected_sources.len()))?;

                let reader_builder = delete_reader_builder(
                    Some(Arc::new(Schema::from_iter([
                        (PlSmallStr::from_static("file_path"), DataType::String),
                        (PlSmallStr::from_static("pos"), DataType::Int64),
                    ]))),
                    execution_state,
                    io_metrics.clone(),
                );

                let equality = if deletes.has_equality_deletes() {
                    let ProjectionBuilder::Iceberg {
                        default_values,
                        table_has_name_mapping,
                        ..
                    } = &config.file_projection_builder
                    else {
                        polars_bail!(
                            ComputeError:
                            "iceberg equality deletes require an iceberg column mapping"
                        )
                    };
                    Some(Arc::new(EqualityDeletes::try_new(
                        deletes.clone(),
                        Box::new(delete_reader_builder(None, execution_state, io_metrics)),
                        config.reader_capabilities()?,
                        config.cast_columns_policy.clone(),
                        default_values.clone(),
                        *table_has_name_mapping,
                        single_pass_scan(config)?,
                        config.verbose,
                    )?))
                } else {
                    None
                };

                let ScanSources::Paths(data_paths) = selected_sources else {
                    polars_bail!(
                        ComputeError:
                        "cannot use iceberg deletion files with non-paths sources"
                    )
                };

                Ok(Self::Iceberg {
                    data_paths,
                    deletes,
                    equality,
                    reader_builder: Box::new(reader_builder),
                    projected_schema: Arc::new(Schema::from_iter([
                        (PlSmallStr::from_static("file_path"), DataType::String),
                        (PlSmallStr::from_static("pos"), DataType::Int64),
                    ])),
                    deletion_load_tasks: Default::default(),
                })
            }),
            #[cfg(feature = "python")]
            Some(DeletionFilesList::Delta(provider)) => {
                let ScanSources::Paths(selected_paths) = selected_sources else {
                    polars_bail!(ComputeError: "delta deletion vectors require path-based scan sources");
                };

                Ok(Self::DeltaDeletionVector {
                    provider,
                    selected_paths,
                    cache: Arc::new(tokio::sync::OnceCell::new()),
                    task_metrics: execution_state.task_metrics.clone(),
                })
            },
            None => Ok(Self::None),
        }
    }

    pub fn spawn_row_deletions_init(
        &self,
        scan_source_idx: usize,
        cloud_options: Option<Arc<CloudOptions>>,
        num_pipelines: usize,
        verbose: bool,
    ) -> FileDeletesInit {
        match self {
            Self::None => FileDeletesInit::default(),

            #[cfg(feature = "parquet")]
            Self::Iceberg {
                data_paths,
                deletes,
                equality,
                reader_builder,
                projected_schema,
                deletion_load_tasks,
            } => {
                use polars_plan::dsl::deletion::IcebergPositionDeletes;
                use polars_plan::dsl::{ExtraColumnsPolicy, MissingColumnsPolicy};

                let Some(file_deletes) = deletes.by_source.get(&scan_source_idx) else {
                    return FileDeletesInit::default();
                };
                // `None` if all equality deletes are older than the data file.
                let file_equality = file_deletes.equality.as_ref().filter(|refs| {
                    equality
                        .as_ref()
                        .expect("built when a source has equality deletes")
                        .applies(refs)
                });
                if file_deletes.position.is_none() && file_equality.is_none() {
                    return FileDeletesInit::default();
                }
                let task_metrics = reader_builder.task_metrics.get().map(Arc::as_ref);

                if let Some(refs) = file_equality {
                    let probe = if file_deletes.position.is_some() {
                        Err("position deletes")
                    } else {
                        equality
                            .as_ref()
                            .expect("built when a source has equality deletes")
                            .probe_init(
                                scan_source_idx,
                                refs,
                                cloud_options.clone(),
                                num_pipelines,
                                task_metrics,
                            )
                    };
                    match probe {
                        Ok(probe) => {
                            if verbose {
                                eprintln!(
                                    "[EqualityDeletes]: scan_source_idx: {scan_source_idx}, \
                                    single pass, keys: {:?}, hidden: {:?}",
                                    probe.key_names,
                                    probe.hidden_columns.iter_names().collect::<Vec<_>>(),
                                );
                            }
                            return FileDeletesInit {
                                mask: None,
                                equality_probe: Some(probe),
                            };
                        },
                        Err(reason) => {
                            if verbose {
                                eprintln!(
                                    "[EqualityDeletes]: scan_source_idx: {scan_source_idx}, \
                                    two passes ({reason})"
                                );
                            }
                        },
                    }
                }

                let position_fut = file_deletes.position.as_ref().map(|paths| {
                if verbose {
                    let s = if paths.len() == 1 { "" } else { "s" };
                    eprintln!(
                        "[DeletionFilesProvider[Iceberg]]: scan_source_idx: {}, {} file{s}",
                        scan_source_idx,
                        paths.len(),
                    )
                }

                let fut: MaskFuture = match paths {
                    IcebergPositionDeletes::PositionDeletes(paths) => {
                        let file_readers = paths
                            .iter()
                            .enumerate()
                            .map(|(deletion_file_idx, path)| {
                                let source = ScanSource::Path(path.clone());
                                let reader = reader_builder.build_file_reader(
                                    source,
                                    cloud_options.clone(),
                                    deletion_file_idx,
                                );

                                if verbose {
                                    eprintln!(
                                        "[DeletionFilesProvider[Iceberg]]: \
                                        scan_source_idx: {scan_source_idx}, \
                                        deletion_file_idx: {deletion_file_idx}, \
                                        deletion_file_path: {path}, \
                                        deletion_file_type: position-delete"
                                    )
                                }

                                AbortOnDropHandle::new(executor::spawn(
                                    TaskPriority::Low,
                                    task_metrics,
                                    async move {
                                        let mut reader = reader?;
                                        reader.initialize().await?;
                                        PolarsResult::Ok(reader)
                                    },
                                ))
                            })
                            .collect::<Vec<_>>();

                        let projected_schema = projected_schema.clone();
                        let read_task_metrics = reader_builder.task_metrics.get().cloned();

                        // We choose to load deletion files immediately during the initialization phase -
                        // the main driver loop of the multi file may need to serially `.await` on this
                        // between initializing readers when there is a slice.
                        //
                        // This does mean deletion file loads are tied to `NUM_READERS_PRE_INIT`, but this
                        // should be fine as the size of the data should not be too big.

                        Box::pin(async move {
                            let mut handles = Vec::with_capacity(file_readers.len());

                            for init_fut in file_readers {
                                let mut reader = init_fut.await?;

                                use crate::nodes::io_sources::multi_scan::components::projection::Projection;

                                let begin_read_args = BeginReadArgs {
                                    projection: Projection::Plain(projected_schema.clone()),
                                    row_index: None,
                                    pre_slice: None,
                                    predicate: None,
                                    drop_columns_after_predicate: Default::default(),
                                    cast_columns_policy: CastColumnsPolicy::ERROR_ON_MISMATCH,
                                    extra_columns_policy: ExtraColumnsPolicy::Raise,
                                    missing_columns_policy: MissingColumnsPolicy::Raise,
                                    num_pipelines,
                                    disable_morsel_split: false,
                                    maintain_order: true,
                                    last_morsel_pipelines: 1,
                                    callbacks: FileReaderCallbacks {
                                        file_schema_tx: None,
                                        n_rows_in_file_tx: None,
                                        row_position_on_end_tx: None,
                                    },
                                };

                                let projected_schema = projected_schema.clone();

                                handles.push(AbortOnDropHandle::new(executor::spawn(
                                    TaskPriority::Low,
                                    read_task_metrics.as_deref(),
                                    async move {
                                        let (mut rx, handle) =
                                            reader.begin_read(begin_read_args)?;

                                        let mut dfs = vec![];

                                        while let Ok(morsel) = rx.recv().await {
                                            dfs.push(morsel.into_df().await);
                                        }

                                        handle.await?;

                                        // An empty file sends no morsels.
                                        if dfs.is_empty() {
                                            dfs.push(DataFrame::empty_with_schema(
                                                &projected_schema,
                                            ));
                                        }

                                        let df = accumulate_dataframes_vertical_unchecked(dfs);

                                        // Some quick testing on AWS Athena showed that it doesn't
                                        // write deletion files that reference multiple distinct
                                        // file paths, so we don't handle that for now.
                                        assert!(
                                            df.column("file_path")?.n_unique()? <= 1,
                                            "assertion failed: iceberg position delete file: \
                                            n_unique(data_file_paths) <= 1. \
                                            This is a bug, please open an issue"
                                        );

                                        let positions_col = df.column("pos")?.clone();
                                        let max_idx = usize::try_from(
                                            positions_col
                                                .as_materialized_series_maintain_scalar()
                                                .i64()
                                                .unwrap()
                                                .max()
                                                .unwrap_or(0),
                                        )
                                        .unwrap();

                                        PolarsResult::Ok((positions_col, max_idx))
                                    },
                                )))
                            }

                            let mut position_columns = Vec::with_capacity(handles.len());
                            let mut filter_mask_len: usize = 0;

                            for handle in handles {
                                let (positions_col, max_idx) = handle.await?;
                                filter_mask_len = filter_mask_len.max(max_idx.saturating_add(1));
                                position_columns.push(positions_col);
                            }

                            let mut filter_mask = MutableBitmap::from_len_set(filter_mask_len);

                            for c in position_columns {
                                for idx in c
                                    .as_materialized_series_maintain_scalar()
                                    .i64()
                                    .unwrap()
                                    .iter()
                                {
                                    let idx = usize::try_from(idx.unwrap()).unwrap();
                                    filter_mask.set(idx, false);
                                }
                            }

                            let bitmap = filter_mask.freeze();

                            // Also trigger the bitcount to reduce blocking later down.
                            bitmap.unset_bits();
                            debug_assert!(bitmap.lazy_unset_bits().is_some());

                            let mask = BooleanChunked::from_bitmap(PlSmallStr::EMPTY, bitmap);
                            let mask = ExternalFilterMask::Iceberg { mask };

                            Ok(mask)
                        })
                    },

                    IcebergPositionDeletes::DeletionVector {
                        path,
                        content_offset,
                    } => {
                        use polars_async::ASYNC;
                        use polars_utils::async_utils::tokio_handle_ext;

                        let deletion_load_tasks = Arc::clone(deletion_load_tasks);
                        let data_path = data_paths[scan_source_idx].clone();
                        let path = path.clone();
                        let content_offset = *content_offset;
                        let cloud_options = cloud_options.clone();
                        let io_metrics = reader_builder.io_metrics.get().cloned();

                        Box::pin(async move {
                            let deletions = {
                                let mut tasks = deletion_load_tasks.lock();
                                Arc::clone(tasks.entry(path.clone()).or_default())
                            };
                            let dv_path = path.clone();

                            deletions
                                .get_or_try_init(|| async move {
                                    let fetch_bytes_handle =
                                        tokio_handle_ext::AbortOnDropHandle(ASYNC.spawn({
                                            async move {
                                                let byte_source =
                                                    DynByteSourceBuilder::ObjectStore(
                                                        FetchConfig::streaming(),
                                                    )
                                                    .try_build_from_path(
                                                        path,
                                                        cloud_options.as_deref(),
                                                        io_metrics,
                                                    )
                                                    .await?;
                                                let len = byte_source.get_size().await?;

                                                byte_source.get_range(0..len).await
                                            }
                                        }));

                                    let puffin_bytes = fetch_bytes_handle.await.unwrap()?;
                                    load_iceberg_puffin_deletes(puffin_bytes)
                                })
                                .await?
                                .get(&dv_path, &data_path, content_offset)
                        })
                    },
                };
                fut
                });

                let deletion_files_init_fut: MaskFuture = match file_equality {
                    None => match position_fut {
                        Some(fut) => fut,
                        None => return FileDeletesInit::default(),
                    },
                    Some(refs) => {
                        let equality = equality
                            .clone()
                            .expect("built when a source has equality deletes");
                        let refs = refs.clone();
                        let data_path = data_paths[scan_source_idx].clone();
                        let cloud_options = cloud_options.clone();

                        // Position deletes load concurrently with the equality key read.
                        let position = position_fut.map(|fut| {
                            AbortOnDropHandle::new(executor::spawn(
                                TaskPriority::Low,
                                task_metrics,
                                fut,
                            ))
                        });

                        Box::pin(async move {
                            let keep = equality
                                .keep_mask(
                                    data_path,
                                    scan_source_idx,
                                    &refs,
                                    cloud_options,
                                    num_pipelines,
                                )
                                .await?;
                            let position = match position {
                                Some(handle) => Some(handle.await?),
                                None => None,
                            };
                            Ok(match keep {
                                Some(keep) => combine_masks(position.as_ref(), keep),
                                None => position.unwrap_or_default(),
                            })
                        })
                    },
                };

                let handle = AbortOnDropHandle::new(executor::spawn(
                    TaskPriority::Low,
                    task_metrics,
                    async move {
                        let mask = deletion_files_init_fut.await?;

                        if verbose {
                            let num_deleted_rows = mask.num_deleted_rows(mask.len());
                            let max_index = mask.len().checked_sub(1);

                            eprintln!(
                                "[DeletionFilesProvider[Iceberg]]: \
                                scan_source_idx: {scan_source_idx}, \
                                num_deleted_rows: {num_deleted_rows}, \
                                max_index: {max_index:?}",
                            )
                        }

                        Ok(mask)
                    },
                ));

                FileDeletesInit::mask(RowDeletionsInit::Initializing(handle))
            },

            #[cfg(feature = "python")]
            Self::DeltaDeletionVector {
                provider,
                selected_paths,
                cache,
                task_metrics,
            } => {
                let cache = cache.clone();
                let provider = provider.clone();
                let selected_paths = selected_paths.clone();

                let handle = AbortOnDropHandle::new(executor::spawn(
                    TaskPriority::Low,
                    task_metrics.as_deref(),
                    async move {
                        let deletion_vectors = cache
                            .get_or_try_init(|| async {
                                let provider = provider.clone();
                                let selected_paths = selected_paths.clone();
                                polars_core::runtime::ASYNC
                                    .spawn_blocking(move || provider.call(selected_paths))
                                    .await
                                    .unwrap()
                            })
                            .await?;

                        let empty_mask = BooleanChunked::new(PlSmallStr::EMPTY, [] as [bool; 0]);

                        let mask = match deletion_vectors {
                            None => empty_mask,
                            Some(list) if list.is_null(scan_source_idx) => empty_mask,
                            Some(list) => {
                                let arr = list.value(scan_source_idx);
                                let bool_arr = arr
                                    .as_any()
                                    .downcast_ref::<BooleanArray>()
                                    .ok_or_else(|| {
                                        polars_err!(ComputeError:
                                            "expected boolean array in Delta deletion vector")
                                    })?;
                                unsafe {
                                    BooleanChunked::from_chunks(
                                        PlSmallStr::EMPTY,
                                        vec![Box::new(bool_arr.clone())],
                                    )
                                }
                            },
                        };

                        Ok(ExternalFilterMask::DeltaDeletionVector { mask })
                    },
                ));

                FileDeletesInit::mask(RowDeletionsInit::Initializing(handle))
            },
        }
    }
}

#[cfg(feature = "parquet")]
type MaskFuture = std::pin::Pin<Box<dyn Future<Output = PolarsResult<ExternalFilterMask>> + Send>>;

/// The scan's projection for data files read in one pass with their equality deletes, or the
/// reason all are read with a mask.
#[cfg(feature = "parquet")]
fn single_pass_scan(
    config: &MultiScanConfig,
) -> PolarsResult<Result<SinglePassScan, &'static str>> {
    use polars_plan::dsl::MissingColumnsPolicy;

    // A slice or row index counts the deleted rows of a file by position. Missing keys are
    // inserted.
    let reason = if config.pre_slice.is_some() {
        Some("slice")
    } else if config.row_index.is_some() {
        Some("row index")
    } else if !matches!(config.missing_columns_policy, MissingColumnsPolicy::Insert) {
        Some("missing columns policy")
    } else if config.file_reader_builder.reader_name()? != "parquet" {
        Some("reader")
    } else {
        None
    };
    if let Some(reason) = reason {
        return Ok(Err(reason));
    }

    let mut used_names: PlHashSet<PlSmallStr> =
        config.final_output_schema.iter_names().cloned().collect();
    if let Some(hive_parts) = &config.hive_parts {
        used_names.extend(hive_parts.df().columns().iter().map(|c| c.name().clone()));
    }
    Ok(Ok(SinglePassScan {
        projection_builder: config.file_projection_builder.clone(),
        used_names,
    }))
}

/// A builder for reading delete files and key columns, with a fixed byte window.
#[cfg(feature = "parquet")]
fn delete_reader_builder(
    schema: Option<SchemaRef>,
    execution_state: &crate::execute::StreamingExecutionState,
    io_metrics: Option<Arc<IOMetrics>>,
) -> ParquetReaderBuilder {
    let mut reader_builder = ParquetReaderBuilder {
        bytes_per_source: None,
        first_metadata: None,
        field_selection: None,
        scan_schema: None,
        prune_to_scan_schema: false,
        options: Arc::new(polars_io::prelude::ParquetOptions {
            schema,
            parallel: polars_io::prelude::ParallelStrategy::Auto,
            low_memory: false,
            use_statistics: false,
            decryption: None,
        }),
        pipeline_budget: std::sync::OnceLock::new(),
        shared_prefetch_wait_group_slot: Default::default(),
        file_read_context: std::sync::OnceLock::new(),
        io_metrics: io_metrics.map(OnceLock::from).unwrap_or_default(),
        task_metrics: std::sync::OnceLock::new(),
    };

    reader_builder.set_execution_state(execution_state);
    // Deletion files keep a fixed byte window: no growth, no pool draw.
    let pipeline_budget = reader_builder.pipeline_budget.take().unwrap();
    reader_builder
        .pipeline_budget
        .set(pipeline_budget.with_fixed_kbytes())
        .unwrap();
    reader_builder
}

/// `keep` with the rows that `position` deletes unset. `position` may end before or past the
/// end of the file.
#[cfg(feature = "parquet")]
fn combine_masks(
    position: Option<&ExternalFilterMask>,
    mut keep: MutableBitmap,
) -> ExternalFilterMask {
    if let Some(position) = position {
        let n = keep.len();
        for (i, kept) in position.get_mask().iter().take(n).enumerate() {
            if !kept {
                keep.set(i, false);
            }
        }
    }
    let bitmap = keep.freeze();
    // Also trigger the bitcount to reduce blocking later down.
    bitmap.unset_bits();
    ExternalFilterMask::Iceberg {
        mask: BooleanChunked::from_bitmap(PlSmallStr::EMPTY, bitmap),
    }
}

/// The deletes of a data file, as they load.
#[derive(Default)]
pub struct FileDeletesInit {
    /// Applied by row position.
    pub mask: Option<RowDeletionsInit>,
    /// Iceberg equality deletes applied by key in the read of the file.
    pub equality_probe: Option<EqualityProbeInit>,
}

impl FileDeletesInit {
    pub fn mask(mask: RowDeletionsInit) -> Self {
        Self {
            mask: Some(mask),
            equality_probe: None,
        }
    }
}

pub enum RowDeletionsInit {
    Initializing(AbortOnDropHandle<PolarsResult<ExternalFilterMask>>),

    /// If negative slice resolution happens we will already have the initialized filter mask
    /// much earlier in the pipeline, but the channel interface still requires a `RowDeletionsInit`,
    /// so this enum variant is used to hold the initialized mask.
    Initialized(ExternalFilterMask),
}

impl RowDeletionsInit {
    /// Loads the deletion information into a filter mask.
    pub async fn into_external_filter_mask(self) -> PolarsResult<ExternalFilterMask> {
        match self {
            Self::Initializing(handle) => handle.await,
            Self::Initialized(v) => Ok(v),
        }
    }
}

#[derive(Debug, Clone)]
pub enum ExternalFilterMask {
    /// Note: Iceberg positional deletes can have a mask length shorter than the actual data.
    Iceberg { mask: BooleanChunked },
    /// Delta deletion vector.
    /// Note: technically this is a selection vector, i.e. true = keep, false = drop.
    DeltaDeletionVector { mask: BooleanChunked },
}

impl Default for ExternalFilterMask {
    fn default() -> Self {
        Self::Iceberg {
            mask: BooleanChunked::default(),
        }
    }
}

impl ExternalFilterMask {
    pub fn variant_name(&self) -> &'static str {
        use ExternalFilterMask::*;
        match self {
            Iceberg { .. } => "Iceberg",
            DeltaDeletionVector { .. } => "DeltaDeletionVector",
        }
    }

    /// Human-friendly verbose log display.
    pub fn log_display(this: Option<&Self>) -> PlSmallStr {
        match this {
            None => PlSmallStr::from_static("None"),
            Some(mask) => {
                let mask_variant = mask.variant_name();
                let n = mask.num_deleted_rows(mask.len());
                let s = if n == 1 { "" } else { "s" };
                format_pl_smallstr!("{mask_variant}(<{n} deletion{s}>)")
            },
        }
    }

    pub fn filter_df(&self, df: &mut DataFrame) -> PolarsResult<()> {
        match self {
            Self::Iceberg { mask } => {
                if !mask.is_empty() {
                    *df = if mask.len() < df.height() {
                        accumulate_dataframes_vertical_unchecked([
                            df.slice(Slice::head(mask.len())).filter_seq(mask)?,
                            df.slice((mask.len(), df.height() - mask.len())),
                        ])
                    } else {
                        df.filter_seq(mask)?
                    }
                }
            },
            Self::DeltaDeletionVector { mask } => {
                if !mask.is_empty() {
                    *df = if mask.len() < df.height() {
                        accumulate_dataframes_vertical_unchecked([
                            df.slice(Slice::head(mask.len())).filter_seq(mask)?,
                            df.slice((mask.len(), df.height() - mask.len())),
                        ])
                    } else {
                        df.filter_seq(mask)?
                    }
                }
            },
        }

        Ok(())
    }

    pub fn slice(&self, offset: usize, len: usize) -> Self {
        match self {
            Self::Iceberg { mask } => {
                // This is not a valid offset, it's also a sentinel value from `RowCounter::MAX`.
                assert_ne!(offset, usize::MAX);
                let offset = offset.min(mask.len());
                let len = len.min(mask.len() - offset);

                let mask = mask.slice((offset, len));

                Self::Iceberg { mask }
            },
            Self::DeltaDeletionVector { mask } => {
                // This is not a valid offset, it's also a sentinel value from `RowCounter::MAX`.
                assert_ne!(offset, usize::MAX);
                let offset = offset.min(mask.len());
                let len = len.min(mask.len() - offset);

                let mask = mask.slice((offset, len));

                Self::DeltaDeletionVector { mask }
            },
        }
    }

    /// Number of deleted rows within the first `num_physical_rows` rows.
    ///
    /// Iceberg position deletes can reference positions past the end of the data file, these must
    /// not be counted as deleted rows.
    pub fn num_deleted_rows(&self, num_physical_rows: usize) -> usize {
        let mask = self.get_mask();

        if num_physical_rows >= mask.len() {
            mask.unset_bits()
        } else {
            mask.sliced(0, num_physical_rows).unset_bits()
        }
    }

    /// Calculates the physical pre_slice that can be applied before performing row deletions.
    ///
    /// By default, a `pre_slice` is applied after rows are deleted. This function takes a `pre_slice`
    /// and translates it to `physical` positions (i.e. one that can be applied before row deletions).
    /// This is done by expanding the range of the slice to account for the deleted rows.
    ///
    /// This involves 2 `nth_set_bit` searches for offset and length.
    ///
    /// # Panics
    /// Panics if `slice` is negative.
    pub fn calc_physical_slice(&self, slice: Slice) -> Slice {
        let mask = self.get_mask();

        let phys_slice = match slice {
            Slice::Positive { offset, len } => {
                let phys_offset = nth_set_bit_extend(&mask, offset);

                let phys_len = if phys_offset >= mask.len() || len == 0 {
                    // We are past any row deletions
                    len
                } else {
                    let mask = mask.clone().sliced(phys_offset, mask.len() - phys_offset);
                    nth_set_bit_extend(&mask, len - 1).saturating_add(1)
                };

                Slice::Positive {
                    offset: phys_offset,
                    len: phys_len,
                }
            },

            Slice::PositiveUnbounded { offset } => {
                Slice::skip(nth_set_bit_extend(&mask, offset.get())).unwrap()
            },

            // We cannot calculate the physical slice for the negative case because we don't know
            // the total length of the file.
            //
            // TODO: Bitmap-based deletion vectors (e.g. Delta, Iceberg V3) are sized as the exact
            // row-count, so the slice can be normalized to positive before reaching here.
            Slice::Negative { .. } => {
                panic!()
            },
        };

        assert!(phys_slice.len() >= slice.len());

        phys_slice
    }

    fn get_mask(&self) -> Bitmap {
        match self {
            Self::Iceberg { mask } => mask.rechunk().downcast_get(0).unwrap().values().clone(),
            Self::DeltaDeletionVector { mask } => {
                mask.rechunk().downcast_get(0).unwrap().values().clone()
            },
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Self::Iceberg { mask } => mask.len(),
            Self::DeltaDeletionVector { mask } => mask.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Calculates the nth set bit as though `mask` were extended infinitely with trues.
fn nth_set_bit_extend(mask: &Bitmap, n: usize) -> usize {
    if let Some(n_additional) = n.checked_sub(mask.set_bits()) {
        mask.len().saturating_add(n_additional)
    } else {
        BitMask::from_bitmap(mask).nth_set_bit_idx(n, 0).unwrap()
    }
}

/// `file://C:/x` → `file:///C:/x`, as data file paths are normalized when the scan is
/// resolved, so that deletion vectors are found by their referenced data file.
#[cfg(feature = "python")]
fn normalize_windows_file_uri(path: &str) -> std::borrow::Cow<'_, str> {
    match path.strip_prefix("file://") {
        Some(rest) if matches!(rest.as_bytes(), [d, b':', ..] if d.is_ascii_alphabetic()) => {
            format!("file:///{rest}").into()
        },
        _ => path.into(),
    }
}

/// The deletion vectors of a Puffin file.
pub struct PuffinDeletionVectors {
    /// `(referenced data file, mask)` by blob offset.
    by_offset: PlHashMap<u64, (PlRefPath, ExternalFilterMask)>,
    /// Blob offsets by referenced data file.
    offsets_by_data_path: PlHashMap<PlRefPath, Vec<u64>>,
}

impl PuffinDeletionVectors {
    fn get(
        &self,
        dv_path: &PlRefPath,
        data_path: &PlRefPath,
        content_offset: Option<u64>,
    ) -> PolarsResult<ExternalFilterMask> {
        let offset = match content_offset {
            Some(offset) => offset,
            None => match self.offsets_by_data_path.get(data_path).map(Vec::as_slice) {
                Some(&[offset]) => offset,
                Some([]) | None => polars_bail!(
                    ComputeError:
                    "iceberg: deletion vector file {} has no deletion vector for data file {}",
                    dv_path, data_path
                ),
                Some(_) => polars_bail!(
                    ComputeError:
                    "iceberg: deletion vector file {} has several deletion vectors for data \
                    file {}, and the delete file entry has no content offset",
                    dv_path, data_path
                ),
            },
        };

        match self.by_offset.get(&offset) {
            Some((referenced, mask)) if referenced == data_path => Ok(mask.clone()),
            Some((referenced, _)) => polars_bail!(
                ComputeError:
                "iceberg: deletion vector at offset {} of {} is of data file {}, expected {}",
                offset, dv_path, referenced, data_path
            ),
            None => polars_bail!(
                ComputeError:
                "iceberg: deletion vector file {} has no deletion vector at offset {}",
                dv_path, offset
            ),
        }
    }
}

fn load_iceberg_puffin_deletes(puffin_bytes: Buffer<u8>) -> PolarsResult<PuffinDeletionVectors> {
    #[cfg(feature = "python")]
    {
        use std::sync::LazyLock;

        use polars_arrow::array::UInt64Array;
        use polars_error::constants::LENGTH_LIMIT_MSG;
        use polars_error::polars_ensure;
        use polars_utils::index::idxsize_try_from;
        use pyo3::{Py, PyAny, Python};

        let deletions: Vec<(u64, PlRefPath, Series)> = Python::attach(|py| {
            use pyo3::pybacked::PyBackedStr;
            use pyo3::types::{PyAnyMethods, PyTuple};

            if LazyLock::get(&LOAD_FROM_BYTES_FN).is_none() {
                py.detach(|| LazyLock::force(&LOAD_FROM_BYTES_FN));
            }

            // `[(offset, referenced data file, positions)]`
            let blobs = LOAD_FROM_BYTES_FN.call1(py, (puffin_bytes.as_slice(),))?;
            let blobs = blobs.bind(py);

            blobs
                .try_iter()?
                .map(|blob| {
                    let blob = blob?;
                    let blob = blob.cast::<PyTuple>()?;
                    Ok((
                        blob.get_item(0)?.extract::<u64>()?,
                        PlRefPath::new(&*normalize_windows_file_uri(
                            &blob.get_item(1)?.extract::<PyBackedStr>()?,
                        )),
                        *(polars_utils::python_convert_registry::get_python_convert_registry()
                            .from_py
                            .series)(
                            blob.get_item(2)?.getattr("_s")?.into()
                        )
                        .unwrap()
                        .downcast::<Series>()
                        .unwrap(),
                    ))
                })
                .collect::<PolarsResult<Vec<(u64, PlRefPath, Series)>>>()
        })?;

        let mut out = PuffinDeletionVectors {
            by_offset: PlHashMap::with_capacity(deletions.len()),
            offsets_by_data_path: PlHashMap::with_capacity(deletions.len()),
        };

        for (offset, data_path, indices) in deletions {
            let filter_mask_len = indices.max::<u64>()?.map_or(0, |x| x.saturating_add(1));

            polars_ensure!(
                idxsize_try_from(filter_mask_len).is_ok(),
                ComputeError: LENGTH_LIMIT_MSG
            );

            let indices = indices.rechunk();
            let indices: &UInt64Array = indices.chunks()[0].as_any().downcast_ref().unwrap();

            let mut filter_mask = MutableBitmap::from_len_set(filter_mask_len as usize);

            for idx in indices.non_null_values_iter() {
                let idx = usize::try_from(idx).unwrap();
                filter_mask.set(idx, false);
            }

            let bitmap = filter_mask.freeze();

            // Also trigger the bitcount to reduce blocking later down.
            bitmap.unset_bits();

            let mask = BooleanChunked::from_bitmap(PlSmallStr::EMPTY, bitmap);
            let mask = ExternalFilterMask::Iceberg { mask };

            out.offsets_by_data_path
                .entry(data_path.clone())
                .or_default()
                .push(offset);
            out.by_offset.insert(offset, (data_path, mask));
        }

        return Ok(out);

        static LOAD_FROM_BYTES_FN: LazyLock<Py<PyAny>> = LazyLock::new(|| {
            Python::attach(|py| {
                use pyo3::types::PyAnyMethods;

                py.import("polars.io.iceberg._utils")
                    .unwrap()
                    .getattr("load_puffin_deletion_file")
                    .unwrap()
                    .unbind()
            })
        });
    }
    #[cfg(not(feature = "python"))]
    {
        panic!("failed to load iceberg deletion vector: 'python' feature not enabled")
    }
}

#[cfg(test)]
mod tests {
    use polars_utils::slice_enum::Slice;

    use super::ExternalFilterMask;

    fn split_mask<I>(mask: I, slice: Slice) -> (Vec<bool>, Slice)
    where
        I: IntoIterator<Item = bool>,
    {
        let mask = ExternalFilterMask::Iceberg {
            mask: mask.into_iter().collect(),
        };

        let slice = mask.calc_physical_slice(slice);

        let mask = {
            let range = slice.resolve(mask.get_mask().len());
            mask.get_mask().sliced(range.start, range.len())
        };

        (mask.into_iter().collect(), slice)
    }

    #[test]
    fn test_split_slice_positive() {
        const T: bool = true;
        const F: bool = false;

        {
            let mask = [];
            let slice = Slice::Positive { offset: 0, len: 0 };
            let (mask, slice) = split_mask(mask, slice);

            assert!(mask.is_empty());
            assert_eq!(slice, Slice::Positive { offset: 0, len: 0 });
        }

        {
            let mask = [];
            let slice = Slice::Positive { offset: 1, len: 1 };
            let (mask, slice) = split_mask(mask, slice);

            assert!(mask.is_empty());
            assert_eq!(slice, Slice::Positive { offset: 1, len: 1 });
        }

        {
            let mask = [F, T];
            let slice = Slice::Positive { offset: 0, len: 0 };
            let (mask, slice) = split_mask(mask, slice);

            assert!(mask.is_empty());
            assert_eq!(slice, Slice::Positive { offset: 1, len: 0 });
        }

        {
            let mask = [F, T];
            let slice = Slice::Positive {
                offset: usize::MAX,
                len: 0,
            };
            let (mask, slice) = split_mask(mask, slice);

            assert!(mask.is_empty());
            assert_eq!(
                slice,
                Slice::Positive {
                    offset: usize::MAX,
                    len: 0
                }
            );
        }

        {
            let mask = [F, T, F, F, T, F, T, F, T];
            //       true_index :     0        1     2     3  (index after deletion)
            //       phys_index :  0, 1, 2, 3, 4, 5, 6, 7, 8
            //           offset :              ^              = 4
            //              len :              ^^^^^^^        = 3 items

            let slice = Slice::Positive { offset: 1, len: 2 };
            let (mask, slice) = split_mask(mask, slice);

            assert_eq!(mask.as_slice(), &[T, F, T]);
            assert_eq!(slice, Slice::Positive { offset: 4, len: 3 });
        }

        {
            let mask = [T, F];
            let slice = Slice::Positive { offset: 0, len: 2 };
            let (mask, slice) = split_mask(mask, slice);

            assert_eq!(mask.as_slice(), &[T, F]);
            assert_eq!(slice, Slice::Positive { offset: 0, len: 3 });
        }

        {
            let mask = [T, F];
            let slice = Slice::Positive {
                offset: 100,
                len: 50,
            };
            let (mask, slice) = split_mask(mask, slice);

            assert!(mask.is_empty());
            assert_eq!(
                slice,
                Slice::Positive {
                    offset: 101,
                    len: 50
                }
            );
        }

        {
            let mask = [T, F];
            let slice = Slice::Positive { offset: 0, len: 50 };
            let (mask, slice) = split_mask(mask, slice);

            assert_eq!(mask.as_slice(), &[T, F]);
            assert_eq!(slice, Slice::Positive { offset: 0, len: 51 });
        }

        {
            let mask = [T, F, F, T, F];
            let slice = Slice::Positive { offset: 0, len: 50 };
            let (mask, slice) = split_mask(mask, slice);

            assert_eq!(mask.as_slice(), &[T, F, F, T, F]);
            assert_eq!(slice, Slice::Positive { offset: 0, len: 53 });
        }
    }
}
