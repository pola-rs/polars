//! Interface for single-file readers

pub mod builder;
pub mod capabilities;
pub mod output;

use std::sync::Arc;

use async_trait::async_trait;
use output::FileReaderOutputRecv;
use polars_arrow::datatypes::ArrowSchemaRef;
use polars_async::executor::JoinHandle;
use polars_async::primitives::oneshot_channel;
use polars_core::schema::Schema;
use polars_error::PolarsResult;
use polars_io::RowIndex;
use polars_plan::dsl::{CastColumnsPolicy, ExtraColumnsPolicy, MissingColumnsPolicy};
use polars_utils::IdxSize;
use polars_utils::aliases::PlHashSet;
use polars_utils::pl_str::PlSmallStr;
use polars_utils::slice_enum::Slice;

use crate::nodes::io_sources::multi_scan::components::predicate::Predicate;
pub use crate::nodes::io_sources::multi_scan::components::projection::Projection;

/// Interface to read a single file
#[async_trait]
pub trait FileReader: Send + Sync {
    /// Initialize this FileReader. Intended to allow the reader to pre-fetch metadata.
    ///
    /// This must be called before calling any other functions of the FileReader.
    async fn initialize(&mut self) -> PolarsResult<()>;

    /// When reading a files list, `prepare_read()` will be called sequentially for each reader in
    /// the order in which the files are read.
    ///
    /// This can be used e.g. to synchronize data fetches such that they happen in order.
    fn prepare_read(&mut self) -> PolarsResult<()> {
        Ok(())
    }

    /// Size in bytes of a local, uncompressed file that this reader splits over all pipelines.
    /// The multi-file scan limits how many of these bytes are read at the same time.
    ///
    /// This FileReader must be initialized before calling this.
    fn local_read_size(&self) -> Option<usize> {
        None
    }

    /// Begin reading the file into morsels.
    fn begin_read(
        &mut self,
        args: BeginReadArgs,
    ) -> PolarsResult<(FileReaderOutputRecv, JoinHandle<PolarsResult<()>>)>;

    /// Whether the reader uses a predicate on this file, e.g. to skip batches by statistics. A
    /// reader that does not is given no predicate, and the rows are filtered after the read.
    ///
    /// This FileReader must be initialized before calling this.
    fn uses_predicate(&self) -> bool {
        true
    }

    /// Schema of the file.
    async fn file_schema(&mut self) -> PolarsResult<Arc<Schema>> {
        // Currently only gets called if the reader is taking predicates.
        unimplemented!()
    }

    /// Returns the arrow schema for file formats that contain one. Returns None otherwise.
    async fn file_arrow_schema(&mut self) -> PolarsResult<Option<ArrowSchemaRef>> {
        Ok(None)
    }

    /// This FileReader must be initialized before calling this.
    ///
    /// Note: The default implementation of this dispatches to `begin_read`, so should not be
    /// called from there.
    async fn n_rows_in_file(&mut self) -> PolarsResult<IdxSize> {
        let (tx, rx) = oneshot_channel::channel();

        let (morsel_receivers, handle) = self.begin_read(BeginReadArgs {
            // Passing 0-0 slice indicates to the reader that we want the full row count, but it can
            // skip actually reading the data if it is able to.
            pre_slice: Some(Slice::Positive { offset: 0, len: 0 }),
            callbacks: FileReaderCallbacks {
                n_rows_in_file_tx: Some(tx),
                ..Default::default()
            },
            ..Default::default()
        })?;

        drop(morsel_receivers);

        match rx.recv().await {
            Ok(v) => Ok(v),
            // It is an impl error if nothing is returned on a non-error case.
            Err(_) => Err(handle.await.unwrap_err()),
        }
    }

    /// Returns `Some(_)` if the row count is cheaply retrievable.
    async fn fast_n_rows_in_file(&mut self) -> PolarsResult<Option<IdxSize>> {
        Ok(None)
    }

    /// Returns the row position after applying a slice.
    ///
    /// This is essentially `n_rows_in_file`, but potentially with early stopping.
    async fn row_position_after_slice(
        &mut self,
        pre_slice: Option<Slice>,
    ) -> PolarsResult<IdxSize> {
        // Normalize positive slices, as some row-skipping codepaths are single-threaded (e.g. NDJSON).
        let pre_slice = match pre_slice {
            Some(v) if v.is_positive() => v.end_position().map(Slice::head),
            v => v,
        };

        let Some(pre_slice) = pre_slice else {
            return self.n_rows_in_file().await;
        };

        let (tx, rx) = oneshot_channel::channel();

        let (mut morsel_receivers, handle) = self.begin_read(BeginReadArgs {
            pre_slice: Some(pre_slice),
            callbacks: FileReaderCallbacks {
                row_position_on_end_tx: Some(tx),
                ..Default::default()
            },
            ..Default::default()
        })?;

        // We are using the `row_position_on_end` callback, this means we must fully consume all of
        // the morsels sent by the reader.
        //
        // Note:
        // * Readers that don't rely on this should implement this function.
        // * It is not correct to rely on summing the morsel heights here, as the reader could begin
        //   from a non-zero offset.
        while morsel_receivers.recv().await.is_ok() {}

        match rx.recv().await {
            Ok(v) => Ok(v),
            // It is an impl error if nothing is returned on a non-error case.
            Err(_) => Err(handle.await.unwrap_err()),
        }
    }
}

/// How a sequential reader (CSV, NDJSON, lines) reads ahead of its consumer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FetchStrategy {
    /// Fill the read-ahead window from the start.
    #[default]
    Eager,
    /// Start small and grow read-ahead with the bytes received. Local files only.
    Progressive,
}

#[derive(Debug)]
pub struct BeginReadArgs {
    /// Columns to project from the file.
    pub projection: Projection,

    pub row_index: Option<RowIndex>,
    pub pre_slice: Option<Slice>,
    pub predicate: Option<Predicate>,
    /// Columns that are only in `projection` to evaluate `predicate`, which the reader fully
    /// applies. The reader may omit them from the morsels it emits (they are not read by
    /// anything after the predicate), and need not gather them. It may also ignore this, as
    /// anything emitted for them is dropped in post.
    pub drop_columns_after_predicate: PlHashSet<PlSmallStr>,

    /// User-configured policy for when datatypes do not match.
    ///
    /// A reader may wish to use this if it is applying predicates.
    ///
    /// This can be ignored by the reader, as the policy is also applied in post.
    pub cast_columns_policy: CastColumnsPolicy,
    pub extra_columns_policy: ExtraColumnsPolicy,
    pub missing_columns_policy: MissingColumnsPolicy,

    pub num_pipelines: usize,
    pub disable_morsel_split: bool,
    /// If false, the reader may emit rows in any order.
    pub maintain_order: bool,
    /// Minimum number of pieces a reader should split a file's last morsel into, to keep
    /// downstream pipelines busy. The multi-scan layer precomputes this so the per-file
    /// budget is shared across files in the same scan. When many files are concurrent,
    /// file-level parallelism already saturates the pipeline and per-file last-morsel
    /// splitting just inflates metadata overhead.
    pub last_morsel_pipelines: usize,
    /// The read-ahead the multi-scan asks for. Only local files read with `pread` apply it.
    pub fetch_strategy: FetchStrategy,
    pub callbacks: FileReaderCallbacks,
    // TODO
    // We could introduce dynamic `Option<Box<dyn Any>>` for the reader to use. That would help
    // with e.g. synchronizing row group prefetches across multiple files in Parquet. Currently
    // every reader started concurrently will prefetch up to the row group prefetch limit.
}

impl Default for BeginReadArgs {
    fn default() -> Self {
        BeginReadArgs {
            projection: Projection::Plain(Arc::default()),
            row_index: None,
            pre_slice: None,
            predicate: None,
            drop_columns_after_predicate: Default::default(),
            // TODO: Use less restrictive default
            cast_columns_policy: CastColumnsPolicy::ERROR_ON_MISMATCH,
            extra_columns_policy: ExtraColumnsPolicy::Raise,
            missing_columns_policy: MissingColumnsPolicy::Raise,
            num_pipelines: 1,
            disable_morsel_split: false,
            maintain_order: true,
            last_morsel_pipelines: 1,
            fetch_strategy: FetchStrategy::Eager,
            callbacks: FileReaderCallbacks::default(),
        }
    }
}

/// Note, these are oneshot, but we are using the connector as tokio's oneshot channel deadlocks
/// on our async runtime. Not sure exactly why - a task wakeup seems to be lost somewhere.
/// (See https://github.com/pola-rs/polars/pull/21916).
#[derive(Default)]
pub struct FileReaderCallbacks {
    /// Full file schema
    pub file_schema_tx: Option<oneshot_channel::Sender<Arc<Schema>>>,

    /// Callback for full physical row count. Avoid using this as it can trigger a full row count
    /// on the source. Prefer instead to use `row_position_on_end_tx`, which can be much faster.
    ///
    /// Notes:
    /// * The reader must ensure that this count is sent if requested, even if the output port
    ///   closes prematurely, or a slice is sent. This is unless the reader encounters an error.
    /// * Some readers will only send this after their output morsels to be fully consumed (or if
    ///   their output port is dropped), so you should not block morsel consumption on waiting for this.
    pub n_rows_in_file_tx: Option<oneshot_channel::Sender<IdxSize>>,

    /// Callback for the physical (i.e. without accounting for deleted rows) row position this
    /// reader will have reached upon finishing.
    ///
    /// This callback should be sent as soon as possible, as it can be a serial dependency for the
    /// next reader. The returned value is allowed to exceed the slice limit (if provided), but must
    /// not exceed the total number of rows in the file.
    ///
    /// Readers that know their total row count upfront can simply send this value immediately.
    /// Readers that don't have this information may instead track their position in the file during
    /// reading and send this value after finishing.
    ///
    /// The returned value is useful for determining how much of a requested slice is consumed by a reader.
    /// It is more efficient than `n_rows_in_file_tx`, as it does not unnecessarily require the reader to
    /// fully consume the file.
    pub row_position_on_end_tx: Option<oneshot_channel::Sender<IdxSize>>,
}

impl std::fmt::Debug for FileReaderCallbacks {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let FileReaderCallbacks {
            file_schema_tx,
            n_rows_in_file_tx,
            row_position_on_end_tx,
        } = self;

        f.write_str(&format!(
            "\
            FileReaderCallbacks: \
            file_schema_tx: {:?}, \
            n_rows_in_file_tx: {:?}, \
            row_position_on_end_tx: {:?} \
            ",
            file_schema_tx.as_ref().map(|_| ""),
            n_rows_in_file_tx.as_ref().map(|_| ""),
            row_position_on_end_tx.as_ref().map(|_| "")
        ))
    }
}

/// Calculate from a known total row count.
pub fn calc_row_position_after_slice(n_rows_in_file: IdxSize, pre_slice: Option<Slice>) -> IdxSize {
    let n_rows_in_file = usize::try_from(n_rows_in_file).unwrap();

    let out = match pre_slice {
        None => n_rows_in_file,
        Some(v) => v.resolve(n_rows_in_file).end,
    };

    IdxSize::try_from(out).unwrap_or(IdxSize::MAX)
}
