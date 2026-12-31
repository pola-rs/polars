use std::fmt::Display;
use std::ops::Range;
use std::sync::Arc;
use std::time::Instant;

use futures::{Stream, StreamExt as _, TryStreamExt as _};
use hashbrown::hash_map::RawEntryMut;
use object_store::client::{HttpError, HttpErrorKind};
use object_store::path::Path;
use object_store::{ObjectMeta, ObjectStore, ObjectStoreExt};
use polars_buffer::Buffer;
use polars_core::config;
use polars_core::prelude::{InitHashMaps, PlHashMap};
use polars_error::{PolarsError, PolarsResult};
use polars_utils::pl_path::PlRefPath;
use tokio::io::AsyncWriteExt;

use super::concurrency::{ConcurrencyController, IoSample};
use super::concurrency_config::{ConcurrencyStrategy, FetchConfig, get_download_chunk_size};
use crate::pl_async::{
    self, MAX_BUDGET_PER_REQUEST, get_concurrency_limit, tune_with_concurrency_budget,
    with_concurrency_budget,
};

#[derive(Debug)]
pub struct PolarsObjectStoreError {
    /// The URL of the failing object or of the store being built. Empty on a rebuild.
    pub base_url: PlRefPath,
    pub source: object_store::Error,
}

impl Display for PolarsObjectStoreError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "object-store error: {}", self.source)?;
        if !self.base_url.as_str().is_empty() {
            write!(f, " (path: {})", self.base_url)?;
        }
        Ok(())
    }
}

impl std::error::Error for PolarsObjectStoreError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}

/// The `io::ErrorKind` for an `object_store::Error`, taken from the error
/// variant or from the innermost `io::Error` in its source chain.
pub fn object_store_error_kind(source: &object_store::Error) -> std::io::ErrorKind {
    use std::io::ErrorKind::*;

    match source {
        object_store::Error::NotFound { .. } => NotFound,
        object_store::Error::PermissionDenied { .. }
        | object_store::Error::Unauthenticated { .. } => PermissionDenied,
        _ => io_error_kind_from_source(source),
    }
}

/// The kind of the innermost `io::Error` in the source chain of `error`,
/// falling back to the kind of the innermost `HttpError`, or `Other`.
pub fn io_error_kind_from_source(error: &(dyn std::error::Error + 'static)) -> std::io::ErrorKind {
    use std::io::ErrorKind::*;

    let mut kind = Other;
    let mut http_kind = None;
    let mut cur = Some(error);
    while let Some(e) = cur {
        if let Some(io) = e.downcast_ref::<std::io::Error>()
            && io.kind() != Other
        {
            kind = io.kind();
        } else if let Some(http) = e.downcast_ref::<HttpError>() {
            http_kind = Some(http.kind());
        }
        cur = e.source();
    }
    if kind == Other {
        // object_store maps this in its private `From<RetryError> for io::Error`,
        // but the kind is lost when the error is boxed into `Error::Generic`.
        kind = match http_kind {
            Some(HttpErrorKind::Timeout) => TimedOut,
            Some(HttpErrorKind::Connect) => NotConnected,
            Some(HttpErrorKind::Interrupted) => ConnectionAborted,
            _ => Other,
        };
    }
    kind
}

impl From<PolarsObjectStoreError> for std::io::Error {
    fn from(value: PolarsObjectStoreError) -> Self {
        let kind = object_store_error_kind(&value.source);
        std::io::Error::new(kind, value)
    }
}

impl From<PolarsObjectStoreError> for PolarsError {
    fn from(value: PolarsObjectStoreError) -> Self {
        PolarsError::IO {
            error: Arc::new(value.into()),
            msg: None,
        }
    }
}

mod inner {

    use std::borrow::Cow;
    use std::future::Future;
    use std::sync::Arc;

    use object_store::ObjectStore;
    use object_store::path::Path;
    use polars_core::config;
    use polars_error::{PolarsError, PolarsResult};
    use polars_utils::pl_path::PlRefPath;
    use polars_utils::relaxed_cell::RelaxedCell;

    use crate::cloud::concurrency::{ConcurrencyController, ControllerConfig};
    use crate::cloud::{ObjectStoreErrorContext, PolarsObjectStoreBuilder};
    use crate::metrics::{IOMetrics, OptIOMetrics};

    #[derive(Debug)]
    struct Inner {
        store: tokio::sync::RwLock<Arc<dyn ObjectStore>>,
        builder: PolarsObjectStoreBuilder,
        rebuilt: RelaxedCell<bool>,
        suffix_range_supported: RelaxedCell<bool>,
    }

    /// Polars wrapper around [`ObjectStore`] functionality. This struct is cheaply cloneable.
    #[derive(Clone, Debug)]
    pub struct PolarsObjectStore {
        inner: Arc<Inner>,
        /// The URL the store is rooted at, as this caller spelled it.
        base_url: PlRefPath,
        /// Avoid contending the Mutex `lock()` until the first re-build.
        initial_store: std::sync::Arc<dyn ObjectStore>,
        io_metrics: OptIOMetrics,
        /// In-flight concurrency control using the (new) BDP model.
        concurrency: Arc<std::sync::OnceLock<Arc<ConcurrencyController>>>,
    }

    impl PolarsObjectStore {
        pub(crate) fn new_from_inner(
            store: Arc<dyn ObjectStore>,
            builder: PolarsObjectStoreBuilder,
        ) -> Self {
            let initial_store = store.clone();
            // Azure accepts only `bytes=start-` and `bytes=start-end`, so never attempt a
            // suffix range there: https://learn.microsoft.com/en-us/rest/api/storageservices/specifying-the-range-header-for-blob-service-operations
            let suffix_range_supported = RelaxedCell::from(!builder.is_azure());
            Self {
                base_url: builder.base_url(),
                inner: Arc::new(Inner {
                    store: tokio::sync::RwLock::new(store),
                    builder,
                    rebuilt: RelaxedCell::from(false),
                    suffix_range_supported,
                }),
                initial_store,
                io_metrics: OptIOMetrics(None),
                concurrency: Arc::new(std::sync::OnceLock::new()),
            }
        }

        pub(crate) fn with_base_url(mut self, base_url: PlRefPath) -> Self {
            self.base_url = base_url;
            self
        }

        pub fn set_io_metrics(&mut self, io_metrics: Option<Arc<IOMetrics>>) -> &mut Self {
            self.io_metrics = OptIOMetrics(io_metrics);
            self
        }

        pub fn io_metrics(&self) -> &OptIOMetrics {
            &self.io_metrics
        }

        pub fn get_or_init_concurrency(&self) -> &Arc<ConcurrencyController> {
            self.concurrency.get_or_init(|| {
                // Valid across rebuilds: the signal wraps the stable cell.
                let signal = self.inner.builder.rate_limit_signal();
                Arc::new(ConcurrencyController::new(
                    ControllerConfig::default(),
                    signal,
                ))
            })
        }

        /// Gets the underlying [`ObjectStore`] implementation.
        pub async fn to_dyn_object_store(&self) -> Cow<'_, Arc<dyn ObjectStore>> {
            if !self.inner.rebuilt.load() {
                Cow::Borrowed(&self.initial_store)
            } else {
                Cow::Owned(self.inner.store.read().await.clone())
            }
        }

        pub async fn rebuild_inner(
            &self,
            from_version: &Arc<dyn ObjectStore>,
        ) -> PolarsResult<Arc<dyn ObjectStore>> {
            let mut current_store = self.inner.store.write().await;

            // If this does not eq, then `inner` was already re-built by another thread.
            if Arc::ptr_eq(&*current_store, from_version) {
                *current_store =
                    self.inner
                        .builder
                        .clone()
                        .build_impl(true)
                        .await
                        .map_err(|e| {
                            let url = self.inner.builder.path();
                            e.wrap_msg(|e| {
                                format!(
                                    "attempt to rebuild object store failed: {e} \
                                     (store built for: {url})"
                                )
                            })
                        })?;
            }

            self.inner.rebuilt.store(true);

            Ok((*current_store).clone())
        }

        /// `path` is the object `func` addresses.
        pub async fn exec_with_rebuild_retry_on_err<'s, 'f, Fn, Fut, O>(
            &'s self,
            path: &Path,
            mut func: Fn,
        ) -> PolarsResult<O>
        where
            Fn: FnMut(Cow<'s, Arc<dyn ObjectStore>>) -> Fut + 'f,
            Fut: Future<Output = object_store::Result<O>>,
        {
            let store = self.to_dyn_object_store().await;

            let out = func(store.clone()).await;

            let orig_err = match out {
                Ok(v) => return Ok(v),
                Err(e) => e,
            };

            let rebuild = self.inner.builder.rebuild_on_error();
            let vended = self.inner.builder.vended();
            // An error of the storage may quote the credentials.
            let redact = async |text: String| match vended {
                Some(storage) => storage.redact(&text).await,
                None => text,
            };

            if config::verbose() {
                eprintln!(
                    "[PolarsObjectStore]: got error: {}, will {}retry",
                    redact(orig_err.to_string()).await,
                    if rebuild { "rebuild store and " } else { "" }
                );
            }

            // S3 answers 400 to expired credentials, which is a generic error.
            if let Some(storage) = vended
                && matches!(
                    orig_err,
                    object_store::Error::PermissionDenied { .. }
                        | object_store::Error::Unauthenticated { .. }
                        | object_store::Error::Generic { .. }
                )
            {
                storage.renew_next().await;
            }

            let store = if rebuild {
                match self.rebuild_inner(&store).await {
                    Ok(store) => Cow::Owned(store),
                    Err(e) => {
                        // The failing request first, then the rebuild error.
                        let orig_err = self.error_context(path).attach_err_info(orig_err);
                        let orig_err = redact(orig_err.to_string()).await;
                        return Err(e.wrap_msg(|e| format!("{orig_err}; {e}")));
                    },
                }
            } else {
                store
            };
            // It may hold the answer of the server.
            drop(orig_err);

            let result = func(store).await;
            if let Some(storage) = vended {
                let e = match result {
                    Ok(v) => return Ok(v),
                    Err(e) => e,
                };
                let kind = crate::cloud::object_store_error_kind(&e);
                let e = self.error_context(path).attach_err_info(e);
                // Without `e` as the source, as its text may quote the credentials.
                let mut text = e.to_string();
                let mut source = std::error::Error::source(&e);
                while let Some(e) = source {
                    let cause = e.to_string();
                    if !text.contains(&cause) {
                        text.push_str(&format!(": {cause}"));
                    }
                    source = e.source();
                }
                let e = std::io::Error::new(kind, redact(text).await);
                return Err(PolarsError::from(e).with_hint(storage.hint()));
            }

            result.map_err(|e| {
                let e: PolarsError = self.error_context(path).attach_err_info(e).into();

                if self.inner.builder.is_azure()
                    && std::env::var("POLARS_AUTO_USE_AZURE_STORAGE_ACCOUNT_KEY").as_deref()
                        != Ok("1")
                {
                    // Note: This error is intended for Python audiences. The logic for retrieving
                    // these keys exist only on the Python side.
                    e.wrap_msg(|e| {
                        format!(
                            "{e}; note: if you are using Python, consider setting \
POLARS_AUTO_USE_AZURE_STORAGE_ACCOUNT_KEY=1 if you would like polars to try to retrieve \
and use the storage account keys from Azure CLI to authenticate"
                        )
                    })
                } else {
                    e
                }
            })
        }

        pub(crate) fn suffix_range_supported(&self) -> bool {
            self.inner.suffix_range_supported.load()
        }

        pub(crate) fn disable_suffix_range(&self) {
            self.inner.suffix_range_supported.store(false);
        }

        /// Context for an error of a request to `path`.
        pub fn error_context(&self, path: &Path) -> ObjectStoreErrorContext {
            ObjectStoreErrorContext::new(self.base_url.clone()).with_path(path.clone())
        }
    }
}

#[derive(Clone)]
pub struct ObjectStoreErrorContext {
    base_url: PlRefPath,
    path: Option<Path>,
}

impl ObjectStoreErrorContext {
    pub fn new(base_url: PlRefPath) -> Self {
        Self {
            base_url,
            path: None,
        }
    }

    /// Context for building a store for `url`. Empty on a rebuild, whose error names `url`.
    pub fn for_build(url: PlRefPath, rebuild: bool) -> Self {
        Self::new(if rebuild { PlRefPath::new("") } else { url })
    }

    pub fn with_path(mut self, path: Path) -> Self {
        self.path = Some(path);
        self
    }

    pub fn attach_err_info(self, err: object_store::Error) -> PolarsObjectStoreError {
        let ObjectStoreErrorContext { base_url, path } = self;

        let base_url = match path {
            Some(path) if !path.as_ref().is_empty() => {
                // An empty base URL is a local path, which on Windows starts with its drive.
                let sep = if base_url.as_str().is_empty() && cfg!(windows) {
                    ""
                } else {
                    "/"
                };
                PlRefPath::new(format!("{base_url}{sep}{path}"))
            },
            // The root of a local filesystem.
            Some(_) if base_url.scheme().is_none_or(|s| s.is_file()) => {
                PlRefPath::new(format!("{base_url}/"))
            },
            _ => base_url,
        };

        PolarsObjectStoreError {
            base_url,
            source: err,
        }
    }
}

pub use inner::PolarsObjectStore;

/// `GetResult::bytes` for a streamed body of `len` bytes (the returned range) that reports arrived
/// bytes to the controller as they come in, per `ARRIVAL_FLUSH_BYTES`.
async fn collect_body(
    stream: futures::stream::BoxStream<'static, object_store::Result<bytes::Bytes>>,
    len: u64,
    controller: &ConcurrencyController,
) -> object_store::Result<bytes::Bytes> {
    const ARRIVAL_FLUSH_BYTES: u64 = 64 * 1024;

    let mut pending = 0;
    let out = object_store::collect_bytes(
        stream.inspect_ok(|chunk| {
            pending += chunk.len() as u64;
            if pending >= ARRIVAL_FLUSH_BYTES {
                controller.record_arrived(std::mem::take(&mut pending));
            }
        }),
        Some(len),
    )
    .await;
    controller.record_arrived(pending);
    out
}

pub type ObjectStorePath = object_store::path::Path;

impl PolarsObjectStore {
    pub fn build_buffered_ranges_stream<'a, T: Iterator<Item = Range<usize>>>(
        &'a self,
        path: &'a Path,
        ranges: T,
        strategy: ConcurrencyStrategy,
    ) -> impl Stream<Item = PolarsResult<Buffer<u8>>> + use<'a, T> {
        let controller = match strategy {
            ConcurrencyStrategy::BytesBased => Some(self.get_or_init_concurrency().clone()),
            ConcurrencyStrategy::Unbounded | ConcurrencyStrategy::Legacy => None,
        };

        let n_buffered = match strategy {
            // In case of bytes-based concurrency, the concurrency is controlled by the
            // admission semaphore in the pipeline.
            // The buffered size is set to a large constant as a backstop. Once all
            // callsites are verified to pass finite, metadata-derived ranges, this can be
            // set to usize::MAX.
            ConcurrencyStrategy::BytesBased => 4096,
            ConcurrencyStrategy::Unbounded | ConcurrencyStrategy::Legacy => {
                get_concurrency_limit() as usize
            },
        };

        futures::stream::iter(ranges.map(move |range| {
            let controller = controller.clone();
            async move {
                if range.is_empty() {
                    return Ok(Buffer::new());
                }
                let bytes_req = range.len() as u64;

                // Held until end of block to bound in-flight bytes.
                let _permit = match &controller {
                    Some(controller) => Some(controller.acquire(bytes_req).await),
                    None => None,
                };
                let t_start = Instant::now();

                let controller_ref = controller.as_deref();
                let (out, ttfb) = self
                    .io_metrics()
                    .record_io_read(
                        bytes_req,
                        self.exec_with_rebuild_retry_on_err(path, |s| async move {
                            let t0 = Instant::now();
                            let response = s
                                .get_opts(
                                    path,
                                    object_store::GetOptions {
                                        range: Some((range.start as u64..range.end as u64).into()),
                                        ..Default::default()
                                    },
                                )
                                .await?;
                            let ttfb = t0.elapsed();
                            let out = match controller_ref {
                                Some(controller)
                                    if matches!(
                                        response.payload,
                                        object_store::GetResultPayload::Stream(_)
                                    ) =>
                                {
                                    let len = response.range.end - response.range.start;
                                    collect_body(response.into_stream(), len, controller).await?
                                },
                                _ => {
                                    let out = response.bytes().await?;
                                    // Not streamed (local files): the bytes arrive at completion.
                                    if let Some(controller) = controller_ref {
                                        controller.record_arrived(out.len() as u64);
                                    }
                                    out
                                },
                            };

                            Ok((out, ttfb))
                        }),
                    )
                    .await?;

                if let Some(controller) = &controller {
                    let completion_time = Instant::now();
                    controller.record_io(IoSample {
                        n_bytes: out.len() as u64,
                        ttfb,
                        ttlb: completion_time - t_start,
                        completion_time,
                    });
                }

                Ok(Buffer::from_owner(out))
            }
        }))
        .buffered(n_buffered)
    }

    pub async fn get_range(
        &self,
        path: &Path,
        range: Range<usize>,
        config: FetchConfig,
    ) -> PolarsResult<Buffer<u8>> {
        if range.is_empty() {
            return Ok(Buffer::new());
        }

        let parts = split_range(range.clone(), Some(config.chunk_size));

        match config.strategy {
            ConcurrencyStrategy::Legacy => self.get_range_legacy(path, range).await,
            ConcurrencyStrategy::Unbounded | ConcurrencyStrategy::BytesBased => self
                .build_buffered_ranges_stream(path, parts, config.strategy)
                .try_collect::<Vec<_>>()
                .await
                .map(|parts| {
                    if parts.len() == 1 {
                        return parts.into_iter().next().unwrap();
                    }
                    let mut combined = Vec::with_capacity(range.len());
                    for part in parts {
                        combined.extend_from_slice(&part);
                    }
                    assert_eq!(combined.len(), range.len());
                    Buffer::from_vec(combined)
                }),
        }
    }

    async fn get_range_legacy(&self, path: &Path, range: Range<usize>) -> PolarsResult<Buffer<u8>> {
        if range.is_empty() {
            return Ok(Buffer::new());
        }

        let parts = split_range(range.clone(), None);

        if parts.len() == 1 {
            let out = tune_with_concurrency_budget(1, move || async move {
                let bytes = self
                    .io_metrics()
                    .record_io_read(
                        range.len() as u64,
                        self.exec_with_rebuild_retry_on_err(path, |s| async move {
                            s.get_range(path, range.start as u64..range.end as u64)
                                .await
                        }),
                    )
                    .await?;

                PolarsResult::Ok(Buffer::from_owner(bytes))
            })
            .await?;

            Ok(out)
        } else {
            let parts = tune_with_concurrency_budget(
                parts.len().clamp(0, MAX_BUDGET_PER_REQUEST) as u32,
                || {
                    self.build_buffered_ranges_stream(path, parts, ConcurrencyStrategy::Legacy)
                        .try_collect::<Vec<Buffer<u8>>>()
                },
            )
            .await?;

            let mut combined = Vec::with_capacity(range.len());

            for part in parts {
                combined.extend_from_slice(&part)
            }

            assert_eq!(combined.len(), range.len());

            PolarsResult::Ok(Buffer::from_vec(combined))
        }
    }

    pub async fn get_ranges_sort(
        &self,
        path: &Path,
        ranges: &mut [Range<usize>],
        config: FetchConfig,
    ) -> PolarsResult<PlHashMap<usize, Buffer<u8>>> {
        if ranges.is_empty() {
            return Ok(Default::default());
        }

        ranges.sort_unstable_by_key(|x| x.start);

        let ranges_len = ranges.len();
        let (merged_ranges, merged_ends): (Vec<_>, Vec<_>) =
            merge_ranges(ranges, Some(config.chunk_size)).unzip();

        let mut out = PlHashMap::with_capacity(ranges_len);

        // Build an inflight admission-aware stream over the merged ranges.
        let mut stream =
            self.build_buffered_ranges_stream(path, merged_ranges.iter().cloned(), config.strategy);

        let mut current_offset = 0;
        let mut ends_iter = merged_ends.iter();
        let mut splitted_parts: Vec<Buffer<u8>> = vec![];

        while let Some(bytes) = stream.try_next().await? {
            let end = *ends_iter.next().unwrap();

            if end == 0 {
                splitted_parts.push(bytes);
                continue;
            }

            let full_range = ranges[current_offset..end]
                .iter()
                .cloned()
                .reduce(|l, r| l.start.min(r.start)..l.end.max(r.end))
                .unwrap();

            let bytes = if splitted_parts.is_empty() {
                bytes
            } else {
                let mut out = Vec::with_capacity(full_range.len());
                for x in splitted_parts.drain(..) {
                    out.extend_from_slice(&x);
                }
                out.extend_from_slice(&bytes);
                Buffer::from(out)
            };

            assert_eq!(bytes.len(), full_range.len());

            for range in &ranges[current_offset..end] {
                let slice = bytes
                    .clone()
                    .sliced(range.start - full_range.start..range.end - full_range.start);

                match out.raw_entry_mut().from_key(&range.start) {
                    RawEntryMut::Vacant(slot) => {
                        slot.insert(range.start, slice);
                    },
                    RawEntryMut::Occupied(mut slot) => {
                        if slot.get_mut().len() < slice.len() {
                            *slot.get_mut() = slice;
                        }
                    },
                }
            }

            current_offset = end;
        }

        assert!(splitted_parts.is_empty());

        Ok(out)
    }

    // TODO: Refactor for updated concurrency strategy.
    pub async fn download(&self, path: &Path, file: &mut tokio::fs::File) -> PolarsResult<()> {
        let size = self.head(path, ConcurrencyStrategy::Unbounded).await?.size;
        let parts = split_range(0..size as usize, None);

        // TODO: Replace the legacy concurrency_budget call and switch to BytesBased inflight
        // admission control.
        tune_with_concurrency_budget(
            parts.len().clamp(0, MAX_BUDGET_PER_REQUEST) as u32,
            || async {
                let mut stream =
                    self.build_buffered_ranges_stream(path, parts, ConcurrencyStrategy::Unbounded);
                let mut len = 0;
                while let Some(bytes) = stream.try_next().await? {
                    len += bytes.len();
                    file.write_all(&bytes).await?;
                }

                assert_eq!(len, size as usize);

                PolarsResult::Ok(pl_async::Size::from(len as u64))
            },
        )
        .await?;

        // Dropping is delayed for tokio async files so we need to explicitly
        // flush here (https://github.com/tokio-rs/tokio/issues/2307#issuecomment-596336451).
        file.sync_all().await.map_err(PolarsError::from)?;

        Ok(())
    }

    /// Fetch the last `n` bytes of the object, and the total size of the object. Returns fewer
    /// than `n` bytes if the object is smaller than `n`.
    ///
    /// A suffix range request (`Range: bytes=-n`) carries the object size in its `Content-Range`,
    /// saving a HEAD. Backends rejecting them (e.g. Azure) fall back to HEAD + bounded range.
    pub async fn get_suffix(
        &self,
        path: &Path,
        n: usize,
        config: FetchConfig,
    ) -> PolarsResult<(Buffer<u8>, usize)> {
        let mut suffix_rejected = false;

        if n > 0 && self.suffix_range_supported() {
            match self
                .try_get_with_size(path, SizedRange::Suffix(n), config.strategy)
                .await
            {
                Ok(v) => return Ok(v),
                Err(e) if is_suffix_range_rejection(&e) => {
                    suffix_rejected = true;

                    if config::verbose() {
                        eprintln!(
                            "[PolarsObjectStore]: suffix range request rejected ({e}), \
                            falling back to head + range request"
                        );
                    }
                },
                Err(e) => return Err(e),
            }
        }

        let size = self.head(path, config.strategy).await?.size as usize;

        // An empty object is rejected regardless of backend support, so it proves nothing.
        if suffix_rejected && size > 0 {
            self.disable_suffix_range();
        }

        let bytes = self
            .get_range(path, size.saturating_sub(n)..size, config)
            .await?;

        Ok((bytes, size))
    }

    /// Fetch the first `n` bytes of the object, and the total size of the object. Returns fewer
    /// than `n` bytes if the object is smaller than `n`.
    ///
    /// A bounded range request carries the object size in its `Content-Range`, saving a HEAD.
    /// Empty objects and backends ignoring the range fall back to HEAD + bounded range.
    pub async fn get_prefix(
        &self,
        path: &Path,
        n: usize,
        config: FetchConfig,
    ) -> PolarsResult<(Buffer<u8>, usize)> {
        if n > 0 {
            match self
                .try_get_with_size(path, SizedRange::Prefix(n), config.strategy)
                .await
            {
                Err(e) if is_prefix_range_rejection(&e) => {},
                out => return out,
            }
        }

        let size = self.head(path, config.strategy).await?.size as usize;
        let bytes = self.get_range(path, 0..n.min(size), config).await?;

        Ok((bytes, size))
    }

    /// Fetch the whole object in a single request, without a HEAD for its size.
    ///
    /// Empty objects and backends ignoring the range fall back to HEAD + bounded range.
    pub async fn get_all(&self, path: &Path, config: FetchConfig) -> PolarsResult<Buffer<u8>> {
        match self
            .try_get_with_size(path, SizedRange::Full, config.strategy)
            .await
        {
            Err(e) if is_prefix_range_rejection(&e) => {},
            out => return out.map(|(bytes, _)| bytes),
        }

        let size = self.head(path, config.strategy).await?.size as usize;
        self.get_range(path, 0..size, config).await
    }

    /// Range request that also returns the total object size.
    async fn try_get_with_size(
        &self,
        path: &Path,
        range: SizedRange,
        strategy: ConcurrencyStrategy,
    ) -> PolarsResult<(Buffer<u8>, usize)> {
        match strategy {
            ConcurrencyStrategy::BytesBased => {
                let controller = self.get_or_init_concurrency();
                let _permit = controller.acquire(range.len() as u64).await;
                self.try_get_with_size_inner(path, range, Some(&**controller))
                    .await
            },
            ConcurrencyStrategy::Legacy => {
                with_concurrency_budget(1, || self.try_get_with_size_inner(path, range, None)).await
            },
            ConcurrencyStrategy::Unbounded => self.try_get_with_size_inner(path, range, None).await,
        }
    }

    async fn try_get_with_size_inner(
        &self,
        path: &Path,
        range: SizedRange,
        controller: Option<&ConcurrencyController>,
    ) -> PolarsResult<(Buffer<u8>, usize)> {
        let metrics = self.io_metrics();

        // The bytes of a prefix or full range depend on the object size, so they are accounted for
        // once the response carries the size, once across retries.
        if let SizedRange::Suffix(n) = range {
            metrics.add_bytes_requested(n as u64);
        }
        let requested_recorded = &std::sync::atomic::AtomicBool::new(false);

        let io_session = metrics.start_rx_session();

        let t_start = Instant::now();
        let out = self
            .exec_with_rebuild_retry_on_err(path, |s| async move {
                let t0 = Instant::now();
                let response = s
                    .get_opts(
                        path,
                        object_store::GetOptions {
                            range: Some(range.into()),
                            ..Default::default()
                        },
                    )
                    .await?;
                let ttfb = t0.elapsed();
                // `get_opts()` rewrites this from `Content-Range`: the full object size.
                let size = response.meta.size as usize;

                let requested = match range {
                    SizedRange::Full => Some(size),
                    SizedRange::Prefix(n) => Some(n.min(size)),
                    SizedRange::Suffix(_) => None,
                };
                if let Some(n) = requested
                    && !requested_recorded.swap(true, std::sync::atomic::Ordering::Relaxed)
                {
                    metrics.add_bytes_requested(n as u64);
                }

                let bytes = response.bytes().await?;

                if let Some(controller) = controller {
                    controller.record_arrived(bytes.len() as u64);
                    let completion_time = Instant::now();
                    controller.record_io(IoSample {
                        n_bytes: bytes.len() as u64,
                        ttfb,
                        ttlb: completion_time - t_start,
                        completion_time,
                    });
                }

                Ok((Buffer::from_owner(bytes), size))
            })
            .await;

        drop(io_session);

        let (bytes, size) = out?;

        // The response is short when the object is smaller than the range.
        metrics.add_bytes_received(bytes.len() as u64);

        Ok((bytes, size))
    }

    /// Fetch the object metadata with a HEAD request, do not memoize it.
    pub async fn head(
        &self,
        path: &Path,
        strategy: ConcurrencyStrategy,
    ) -> PolarsResult<ObjectMeta> {
        match strategy {
            ConcurrencyStrategy::BytesBased => {
                let controller = self.get_or_init_concurrency();
                let _permit = controller.acquire(0).await;
                self.head_inner(path, Some(&**controller)).await
            },
            ConcurrencyStrategy::Legacy => {
                with_concurrency_budget(1, || self.head_inner(path, None)).await
            },
            ConcurrencyStrategy::Unbounded => self.head_inner(path, None).await,
        }
    }

    async fn head_inner(
        &self,
        path: &Path,
        controller: Option<&ConcurrencyController>,
    ) -> PolarsResult<ObjectMeta> {
        self.exec_with_rebuild_retry_on_err(path, |s| {
            async move {
                let t0 = Instant::now();
                let head_result = self.io_metrics().record_io_read(0, s.head(path)).await;

                if head_result.is_err() {
                    let t0 = Instant::now();

                    // Pre-signed URLs forbid the HEAD method, but we can still retrieve the header
                    // information with a range 0-1 request.
                    let get_range_0_1_result = self
                        .io_metrics()
                        .record_io_read(
                            0,
                            s.get_opts(
                                path,
                                object_store::GetOptions {
                                    range: Some((0..1).into()),
                                    ..Default::default()
                                },
                            ),
                        )
                        .await;

                    if let Ok(v) = get_range_0_1_result {
                        if let Some(controller) = controller {
                            controller.record_head_rtt(t0.elapsed());
                        }
                        return Ok(v.meta);
                    }
                }

                let out = head_result?;

                if let Some(controller) = controller {
                    controller.record_head_rtt(t0.elapsed());
                }

                Ok(out)
            }
        })
        .await
    }
}

/// Whether the error is about the suffix range rather than the object. Azure rejects them
/// client-side, backends ignoring the header answer 200 instead of 206, strict ones answer 416.
fn is_suffix_range_rejection(err: &PolarsError) -> bool {
    let msg = err.to_string();

    msg.contains("does not support suffix range requests")
        || msg.contains("Received non-partial response")
        || msg.contains("416 Range Not Satisfiable")
}

/// Range request forms whose response carries the total object size in its `Content-Range`.
#[derive(Clone, Copy, Debug)]
enum SizedRange {
    /// The whole object.
    Full,
    /// The first `n` bytes.
    Prefix(usize),
    /// The last `n` bytes.
    Suffix(usize),
}

impl SizedRange {
    /// Number of bytes requested, 0 if unknown.
    fn len(self) -> usize {
        match self {
            Self::Full => 0,
            Self::Prefix(n) | Self::Suffix(n) => n,
        }
    }
}

impl From<SizedRange> for object_store::GetRange {
    fn from(value: SizedRange) -> Self {
        match value {
            // Not a GET without a range: the stall timer does not cover those.
            SizedRange::Full => Self::Offset(0),
            SizedRange::Prefix(n) => Self::Bounded(0..n as u64),
            SizedRange::Suffix(n) => Self::Suffix(n as u64),
        }
    }
}

/// Whether a prefix or full range request was rejected rather than the object. Empty objects have
/// no satisfiable range: the backend answers 416, or `object_store` rejects the range against the
/// size. Backends ignoring the range answer 200 instead of 206, the HEAD fallback then decides
/// (e.g. an empty object needs no further request).
///
/// The rejection can be nested in the source chain, e.g. for the local file system store.
fn is_prefix_range_rejection(err: &PolarsError) -> bool {
    std::iter::successors(Some(err as &dyn std::error::Error), |e| e.source()).any(|e| {
        let msg = e.to_string();

        msg.contains("416 Range Not Satisfiable")
            || msg.contains("Wanted range starting at")
            || msg.contains("Received non-partial response")
            // `object_store` HTTP store.
            || msg.contains("Range request not supported")
    })
}

/// Splits a single range into multiple smaller ranges, which can be downloaded concurrently for
/// much higher throughput.
fn split_range(
    range: Range<usize>,
    chunk_size: Option<usize>,
) -> impl ExactSizeIterator<Item = Range<usize>> {
    let chunk_size = chunk_size.unwrap_or_else(get_download_chunk_size);

    // Calculate n_parts such that we are as close as possible to the `chunk_size`.
    let n_parts = [
        (range.len().div_ceil(chunk_size)).max(1),
        (range.len() / chunk_size).max(1),
    ]
    .into_iter()
    .min_by_key(|x| (range.len() / *x).abs_diff(chunk_size))
    .unwrap();

    let chunk_size = (range.len() / n_parts).max(1);

    assert_eq!(n_parts, (range.len() / chunk_size).max(1));
    let bytes_rem = range.len() % chunk_size;

    (0..n_parts).map(move |part_no| {
        let (start, end) = if part_no == 0 {
            // Download remainder length in the first chunk since it starts downloading first.
            let end = range.start + chunk_size + bytes_rem;
            let end = if end > range.end { range.end } else { end };
            (range.start, end)
        } else {
            let start = bytes_rem + range.start + part_no * chunk_size;
            (start, start + chunk_size)
        };

        start..end
    })
}

/// Note: For optimal performance, `ranges` should be sorted. More generally,
/// ranges placed next to each other should also be close in range value.
///
/// # Returns
/// `[(range1, end1), (range2, end2)]`, where:
/// * `range1` contains bytes for the ranges from `ranges[0..end1]`
/// * `range2` contains bytes for the ranges from `ranges[end1..end2]`
/// * etc..
///
/// Note that if an end value is 0, it means the range is a splitted part and should be combined.
fn merge_ranges(
    ranges: &[Range<usize>],
    chunk_size: Option<usize>,
) -> impl Iterator<Item = (Range<usize>, usize)> + '_ {
    let chunk_size = chunk_size.unwrap_or_else(get_download_chunk_size);

    let mut current_merged_range = ranges.first().map_or(0..0, Clone::clone);
    // Number of fetched bytes excluding excess.
    let mut current_n_bytes = current_merged_range.len();

    (0..ranges.len())
        .filter_map(move |current_idx| {
            let current_idx = 1 + current_idx;

            if current_idx == ranges.len() {
                // No more items - flush current state.
                Some((current_merged_range.clone(), current_idx))
            } else {
                let range = ranges[current_idx].clone();

                let new_merged = current_merged_range.start.min(range.start)
                    ..current_merged_range.end.max(range.end);

                // E.g.:
                // |--------|
                //  oo        // range1
                //       oo   // range2
                //    ^^^     // distance = 3, is_overlapping = false
                // E.g.:
                // |--------|
                //  ooooo     // range1
                //     ooooo  // range2
                //     ^^     // distance = 2, is_overlapping = true
                let (distance, is_overlapping) = {
                    let l = current_merged_range.end.min(range.end);
                    let r = current_merged_range.start.max(range.start);

                    (r.abs_diff(l), r < l)
                };

                let should_merge = is_overlapping || {
                    let leq_current_len_dist_to_chunk_size = new_merged.len().abs_diff(chunk_size)
                        <= current_merged_range.len().abs_diff(chunk_size);
                    let gap_tolerance =
                        (current_n_bytes.max(range.len()) / 8).clamp(1024 * 1024, 8 * 1024 * 1024);

                    leq_current_len_dist_to_chunk_size && distance <= gap_tolerance
                };

                if should_merge {
                    // Merge to existing range
                    current_merged_range = new_merged;
                    current_n_bytes += if is_overlapping {
                        range.len() - distance
                    } else {
                        range.len()
                    };
                    None
                } else {
                    let out = (current_merged_range.clone(), current_idx);
                    current_merged_range = range;
                    current_n_bytes = current_merged_range.len();
                    Some(out)
                }
            }
        })
        .flat_map(move |x| {
            // Split large individual ranges within the list of ranges.
            let (range, end) = x;
            let split = split_range(range, Some(chunk_size));
            let len = split.len();

            split
                .enumerate()
                .map(move |(i, range)| (range, if 1 + i == len { end } else { 0 }))
        })
}

#[cfg(test)]
mod tests {

    #[test]
    fn test_split_range() {
        use super::{get_download_chunk_size, split_range};

        let chunk_size = get_download_chunk_size();

        assert_eq!(chunk_size, 64 * 1024 * 1024);

        #[allow(clippy::single_range_in_vec_init)]
        {
            // Round-trip empty ranges.
            assert_eq!(split_range(0..0, None).collect::<Vec<_>>(), [0..0]);
            assert_eq!(split_range(3..3, None).collect::<Vec<_>>(), [3..3]);
        }

        // Threshold to start splitting to 2 ranges
        //
        // n - chunk_size == chunk_size - n / 2
        // n + n / 2 == 2 * chunk_size
        // 3 * n == 4 * chunk_size
        // n = 4 * chunk_size / 3
        let n = 4 * chunk_size / 3;

        #[allow(clippy::single_range_in_vec_init)]
        {
            assert_eq!(split_range(0..n, None).collect::<Vec<_>>(), [0..89478485]);
        }

        assert_eq!(
            split_range(0..n + 1, None).collect::<Vec<_>>(),
            [0..44739243, 44739243..89478486]
        );

        // Threshold to start splitting to 3 ranges
        //
        // n / 2 - chunk_size == chunk_size - n / 3
        // n / 2 + n / 3 == 2 * chunk_size
        // 5 * n == 12 * chunk_size
        // n == 12 * chunk_size / 5
        let n = 12 * chunk_size / 5;

        assert_eq!(
            split_range(0..n, None).collect::<Vec<_>>(),
            [0..80530637, 80530637..161061273]
        );

        assert_eq!(
            split_range(0..n + 1, None).collect::<Vec<_>>(),
            [0..53687092, 53687092..107374183, 107374183..161061274]
        );
    }

    #[test]
    fn test_merge_ranges() {
        use super::{get_download_chunk_size, merge_ranges};

        let chunk_size = get_download_chunk_size();

        assert_eq!(chunk_size, 64 * 1024 * 1024);

        // Round-trip empty slice
        assert_eq!(merge_ranges(&[], None).collect::<Vec<_>>(), []);

        // We have 1 tiny request followed by 1 huge request. They are combined as it reduces the
        // `abs_diff()` to the `chunk_size`, but afterwards they are split to 2 evenly sized
        // requests.
        assert_eq!(
            merge_ranges(&[0..1, 1..127 * 1024 * 1024], None).collect::<Vec<_>>(),
            [(0..66584576, 0), (66584576..133169152, 2)]
        );

        // <= 1MiB gap, merge
        assert_eq!(
            merge_ranges(&[0..1, 1024 * 1024 + 1..1024 * 1024 + 2], None).collect::<Vec<_>>(),
            [(0..1048578, 2)]
        );

        // > 1MiB gap, do not merge
        assert_eq!(
            merge_ranges(&[0..1, 1024 * 1024 + 2..1024 * 1024 + 3], None).collect::<Vec<_>>(),
            [(0..1, 1), (1048578..1048579, 2)]
        );

        // <= 12.5% gap, merge
        assert_eq!(
            merge_ranges(&[0..8, 10..11], None).collect::<Vec<_>>(),
            [(0..11, 2)]
        );

        // <= 12.5% gap relative to RHS, merge
        assert_eq!(
            merge_ranges(&[0..1, 3..11], None).collect::<Vec<_>>(),
            [(0..11, 2)]
        );

        // Overlapping range, merge
        assert_eq!(
            merge_ranges(
                &[0..80 * 1024 * 1024, 10 * 1024 * 1024..70 * 1024 * 1024],
                None
            )
            .collect::<Vec<_>>(),
            [(0..80 * 1024 * 1024, 2)]
        );
    }
}
