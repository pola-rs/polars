use std::num::NonZeroUsize;
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;

use polars_async::primitives::wait_group::{WaitGroup, WaitToken};
use polars_buffer::Buffer;
use polars_core::runtime::ASYNC;
use polars_error::PolarsResult;
use polars_io::cloud::CloudOptions;
use polars_io::cloud::concurrency_config::FetchConfig;
use polars_io::metrics::OptIOMetrics;
use polars_io::utils::byte_source::{ByteSource, DynByteSource, DynByteSourceBuilder};
use polars_io::utils::compression::SupportedCompression;
use polars_plan::dsl::ScanSource;

/// Number of bytes fetched from the start of a cloud file during initialization. Files up to this
/// size are fetched entirely by a single request, larger files continue reading after it.
///
/// The object size is unknown upfront, so each request reserves this many bytes of the in-flight
/// byte budget. With default settings, `CLOUD_PRE_INIT_LIMIT` readers initializing concurrently
/// reserve 32 MiB, which is the minimum initial byte budget.
const CLOUD_INIT_FETCH_SIZE: usize = 256 * 1024;

/// Preferred number of cloud readers to initialize concurrently. Initialization is a single
/// request of at most `CLOUD_INIT_FETCH_SIZE` bytes in the common case, so this is latency-bound.
pub(crate) const CLOUD_PRE_INIT_LIMIT: usize = 128;

/// State of a line-based file (CSV, NDJSON) after initialization.
#[derive(Clone)]
pub struct InitializedState {
    pub(crate) file_size: usize,
    pub(crate) compression: Option<SupportedCompression>,
    pub(crate) byte_source: Arc<DynByteSource>,
    /// Start of a cloud file fetched during initialization, if the file is larger than it.
    pub(crate) prefix: Option<Buffer<u8>>,
}

impl InitializedState {
    pub(crate) async fn initialize(
        scan_source: ScanSource,
        byte_source_builder: DynByteSourceBuilder,
        cloud_options: Option<Arc<CloudOptions>>,
        io_metrics: OptIOMetrics,
    ) -> PolarsResult<Self> {
        let byte_source = ASYNC
            .spawn(async move {
                scan_source
                    .as_scan_source_ref()
                    .to_dyn_byte_source(
                        &byte_source_builder,
                        cloud_options.as_deref(),
                        io_metrics.0,
                    )
                    .await
            })
            .await
            .unwrap()?;
        let byte_source = Arc::new(byte_source);

        // Fetch the file size and the compression magic bytes in a single request. For cloud
        // sources the request also covers small files entirely, so that these are read from
        // memory without further requests. Scans over many small files are latency-bound.
        // @TODO: Refactor FileInfo so we can re-use the file_size value from the planning stage.
        let is_cloud = byte_source.is_cloud();
        let prefix_len = if is_cloud { CLOUD_INIT_FETCH_SIZE } else { 4 };
        let (prefix, file_size) = {
            // A single small request per file is latency-bound. It is admitted by the bytes-based
            // controller, which allows many concurrent requests, while data reads keep the
            // configured strategy.
            let prefix_source = byte_source
                .with_fetch_config(FetchConfig::random_access())
                .map_or_else(|| byte_source.clone(), Arc::new);
            ASYNC
                .spawn(async move { prefix_source.get_prefix(prefix_len).await })
                .await
                .unwrap()?
        };

        let compression = SupportedCompression::check(&prefix);

        let (byte_source, prefix) = if !is_cloud {
            (byte_source, None)
        } else if prefix.len() == file_size {
            (Arc::new(DynByteSource::from(prefix)), None)
        } else {
            (byte_source, Some(prefix))
        };

        Ok(Self {
            file_size,
            compression,
            byte_source,
            prefix,
        })
    }

    /// Whether the file is read through the async prefetch pipeline. Uncompressed in-memory data
    /// (in-memory or memory-mapped input, or small cloud files fetched during initialization) is
    /// read directly.
    pub(crate) fn uses_async_prefetch(&self) -> bool {
        !(matches!(self.byte_source.as_ref(), DynByteSource::Buffer(_))
            && self.compression.is_none())
    }

    /// Size of the file if it is local and uncompressed, see [`FileReader::local_read_size`].
    ///
    /// [`FileReader::local_read_size`]: crate::nodes::io_sources::multi_scan::reader_interface::FileReader::local_read_size
    pub(crate) fn local_read_size(&self) -> Option<usize> {
        (!self.byte_source.is_cloud() && self.compression.is_none()).then_some(self.file_size)
    }
}

/// Chunks in flight per local file by default, `POLARS_LOCAL_CHUNK_PREFETCH_LIMIT` sets it: 1 GiB
/// at the default chunk size. 16 was up to 1.5x slower on one fast NVMe drive. More was not
/// faster at the default chunk size and read concurrency, and holds more memory.
// @TODO: Hold less. A chunk read as concurrent 2-16 MiB reads kept the speed with a 64-256 MiB
// window on one NVMe drive, but was more than 2x slower on md RAID0 at 128 threads.
const LOCAL_PREFETCH_LIMIT: usize = 32;

/// The scan's prefetch limit, `env_var` or 2 per pipeline, and the one per local file, at most the
/// scan's: `POLARS_LOCAL_CHUNK_PREFETCH_LIMIT` or [`LOCAL_PREFETCH_LIMIT`].
pub(crate) fn prefetch_limits(env_var: &str, num_pipelines: usize) -> (usize, usize) {
    let parse = |var: &str| {
        std::env::var(var).ok().map(|x| {
            x.parse::<NonZeroUsize>()
                .unwrap_or_else(|_| panic!("invalid value for {var}: {x}"))
                .get()
        })
    };
    let scan = parse(env_var)
        .unwrap_or(num_pipelines.saturating_mul(2))
        .max(1);
    let local = parse("POLARS_LOCAL_CHUNK_PREFETCH_LIMIT").unwrap_or(LOCAL_PREFETCH_LIMIT);
    (scan, scan.min(local))
}

pub struct ChunkPrefetchSync {
    /// Chunks in flight across the scan's files: the permits of `prefetch_semaphore`.
    pub(crate) prefetch_limit: usize,
    /// Chunks in flight per local file (`DynByteSource::File`), at most `prefetch_limit`.
    pub(crate) local_prefetch_limit: usize,
    pub(crate) prefetch_semaphore: Arc<tokio::sync::Semaphore>,
    pub(crate) shared_prefetch_wait_group_slot: Arc<std::sync::Mutex<Option<WaitGroup>>>,

    /// Waits for the previous reader to finish spawning prefetches.
    pub(crate) prev_all_spawned: Option<WaitGroup>,
    /// Dropped once the current reader has finished spawning prefetches.
    pub(crate) current_all_spawned: Option<WaitToken>,
    /// Bytes of files that Progressive fetches spawned to the end. A later file starts its window
    /// there, so a slice over many files does not start small in each.
    pub(crate) progressive_carry: Arc<AtomicUsize>,
}

impl ChunkPrefetchSync {
    /// Takes this reader's place in the prefetch order, called from `prepare_read`.
    ///
    /// Prefetches of consecutive readers are spawned in order. A reader without prefetches stays
    /// out of that order, otherwise the next reader could start before the previous one finished
    /// spawning its prefetches.
    pub(crate) fn prepare_read(&mut self, init_data: &InitializedState) {
        if !init_data.uses_async_prefetch() {
            return;
        }

        let wait_group_this_reader = WaitGroup::default();
        let prefetch_all_spawned_token = wait_group_this_reader.token();

        let prev_wait_group: Option<WaitGroup> = self
            .shared_prefetch_wait_group_slot
            .try_lock()
            .unwrap()
            .replace(wait_group_this_reader);

        self.prev_all_spawned = prev_wait_group;
        self.current_all_spawned = Some(prefetch_all_spawned_token);
    }
}
