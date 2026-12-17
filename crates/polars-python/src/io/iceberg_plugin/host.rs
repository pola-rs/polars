//! Host functions of the Iceberg plugin contracts (`iceberg.v2` uses those of `iceberg.v1`):
//! storage over `PolarsObjectStore`, executed on the Polars IO runtime, and the call of a plugin.
use std::ffi::c_void;
use std::future::Future;
use std::panic::AssertUnwindSafe;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};

use object_store::ObjectStoreExt;
use polars_core::runtime::ASYNC;
use polars_error::{PolarsError, PolarsResult, polars_err};
use polars_io::cloud::concurrency_config::ConcurrencyStrategy;
use polars_io::cloud::{
    CloudLocation, CloudOptions, PolarsObjectStore, build_object_store, object_path_from_str,
};
use polars_io_ext_ffi::common::{
    FfiBuf, FfiError, FfiErrorKind, FfiFuture, FfiResult, FfiStr, FutureExt,
};
use polars_io_ext_ffi::iceberg_v1::{Host, StorageHandle};
use polars_utils::async_utils::tokio_handle_ext::AbortOnDropHandle;
use polars_utils::pl_path::{CloudScheme, PlRefPath};

use crate::io::iceberg_plugin::metadata_cache::{ScopedMetadataCache, is_cacheable};

/// State shared with the plugin for the duration of one `plan` call; [`Host::ctx`] points to it.
struct HostCtx {
    /// `storage_options` and credential provider of the scan.
    pub cloud_options: Option<CloudOptions>,
    pub metadata_cache: Option<ScopedMetadataCache>,
    pub io_error_kinds: IoErrorKinds,
}

impl HostCtx {
    /// The host functions. `self` must outlive the plugin call.
    pub fn host(&self) -> Host {
        Host {
            ctx: self as *const Self as *const c_void,
            get_storage: host_get_storage,
            storage_get,
            storage_head,
            storage_release,
            log: host_log,
        }
    }
}

/// Kinds of the IO errors of the scan's storage calls, by message. The contract only
/// distinguishes `NOT_FOUND` and `IO`; this restores e.g. `PermissionDenied` when the plugin
/// fails with one of them.
#[derive(Clone, Default)]
pub(in crate::io) struct IoErrorKinds(Arc<Mutex<Vec<(String, std::io::ErrorKind)>>>);

impl IoErrorKinds {
    /// The kind of the storage error a plugin error message was made from: the plugin adds
    /// context around the message.
    pub fn kind_of(&self, plugin_msg: &str) -> Option<std::io::ErrorKind> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .filter(|(msg, _)| plugin_msg.contains(msg.as_str()))
            .max_by_key(|(msg, _)| msg.len())
            .map(|(_, kind)| *kind)
    }

    pub(in crate::io) fn to_ffi_err(&self, e: PolarsError) -> FfiError {
        let e = polars_to_ffi_err_kind(e);
        if let Some(kind) = e.1 {
            self.0
                .lock()
                .unwrap()
                .push((e.0.message().to_string(), kind));
        }
        e.0
    }
}

pub(in crate::io) fn polars_to_ffi_err(e: PolarsError) -> FfiError {
    polars_to_ffi_err_kind(e).0
}

/// Also returns the kind of an IO error.
fn polars_to_ffi_err_kind(e: PolarsError) -> (FfiError, Option<std::io::ErrorKind>) {
    let io_kind = match &e {
        PolarsError::IO { error, .. } => Some(error.kind()),
        _ => None,
    };
    let kind = match io_kind {
        Some(std::io::ErrorKind::NotFound) => FfiErrorKind::NOT_FOUND,
        Some(_) => FfiErrorKind::IO,
        None => FfiErrorKind::OTHER,
    };
    (FfiError::new(kind, e.to_string()), io_kind)
}

pub(in crate::io) fn str_arg(s: FfiStr) -> Result<String, FfiError> {
    s.as_str().map(str::to_owned).map_err(|e| {
        FfiError::new(
            FfiErrorKind::INVALID_ARGUMENT,
            format!("argument is not UTF-8: {e}"),
        )
    })
}

/// Run `fut` on the Polars IO runtime. Dropping the returned future aborts the task.
pub(in crate::io) fn spawn_io<T: Send + 'static>(
    fut: impl Future<Output = Result<T, FfiError>> + Send + 'static,
) -> FfiFuture<FfiResult<T>> {
    let handle = AbortOnDropHandle(ASYNC.spawn(fut));

    async move {
        match handle.await {
            Ok(result) => result.into(),
            Err(join_err) => FfiResult::Err(FfiError::new(
                FfiErrorKind::OTHER,
                format!("host IO task failed: {join_err}"),
            )),
        }
    }
    .into_ffi()
}

fn ready<T: Send + 'static>(result: Result<T, FfiError>) -> FfiFuture<FfiResult<T>> {
    async move { FfiResult::from(result) }.into_ffi()
}

// `extern "C"` entry points called by the plugin. Unwinding across them would abort the process,
// so panics are turned into errors. Panics inside the returned futures are caught by the IO task
// (`spawn_io`).
pub(in crate::io) fn guard_future<T: Send + 'static>(
    name: &'static str,
    f: impl FnOnce() -> FfiFuture<FfiResult<T>>,
) -> FfiFuture<FfiResult<T>> {
    std::panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| {
        ready(Err(FfiError::new(
            FfiErrorKind::PANIC,
            format!("Polars host function '{name}' panicked"),
        )))
    })
}

unsafe fn host_ctx<'a>(ctx: *const c_void) -> &'a HostCtx {
    // SAFETY: `ctx` is the `HostCtx` of the current plugin call, which the caller keeps alive
    // until the call returns.
    unsafe { &*(ctx as *const HostCtx) }
}

unsafe extern "C" fn host_get_storage(
    ctx: *const c_void,
    url: FfiStr,
) -> FfiFuture<FfiResult<StorageHandle>> {
    guard_future("get_storage", || {
        let ctx = unsafe { host_ctx(ctx) };
        ready((|| {
            // Validated here so that errors surface at `get_storage` rather than at first use.
            let url = str_arg(url)?;
            PlRefPath::new(&url)
                .to_absolute_path()
                .map_err(polars_to_ffi_err)?;

            let storage = Arc::new(HostStorage {
                cloud_options: ctx.cloud_options.clone(),
                metadata_cache: ctx.metadata_cache.clone(),
                io_error_kinds: ctx.io_error_kinds.clone(),
            });
            Ok(StorageHandle(Arc::into_raw(storage) as *const c_void))
        })())
    })
}

pub(in crate::io) unsafe extern "C" fn host_log(_ctx: *const c_void, msg: FfiStr) {
    // Logging must never unwind into the plugin.
    let _ = std::panic::catch_unwind(AssertUnwindSafe(|| {
        eprintln!("{}", msg.as_str().unwrap_or("<non-UTF-8 message>"));
    }));
}

struct HostStorage {
    cloud_options: Option<CloudOptions>,
    metadata_cache: Option<ScopedMetadataCache>,
    io_error_kinds: IoErrorKinds,
}

pub(in crate::io) struct ResolvedLocation {
    pub(in crate::io) store: PolarsObjectStore,
    pub(in crate::io) path: object_store::path::Path,
}

impl HostStorage {
    async fn resolve(&self, url: &str) -> PolarsResult<ResolvedLocation> {
        let url = PlRefPath::new(url);
        let (CloudLocation { prefix, .. }, store) =
            build_object_store(url.clone(), self.cloud_options.as_ref(), false).await?;
        locate(&url, &prefix, store)
    }
}

/// `prefix`, the path of `url` below its store's root, as a key of `store`.
pub(in crate::io) fn locate(
    url: &PlRefPath,
    prefix: &str,
    store: PolarsObjectStore,
) -> PolarsResult<ResolvedLocation> {
    let is_local = matches!(
        url.scheme(),
        None | Some(CloudScheme::File | CloudScheme::FileNoHostname)
    );
    // Object store paths have no `.`, `..` or empty segments, which local paths (e.g.
    // `/wh/./t/metadata/...` from a table location) can have. Object keys are kept as they
    // are: `a//b` is another key than `a/b`.
    let path = if is_local {
        object_path_from_str(&resolve_local_path(prefix)?)?
    } else {
        object_path_from_str(prefix)?
    };

    Ok(ResolvedLocation { store, path })
}

/// `path` with its `..` segments applied as the filesystem applies them. On Unix, `link/..` is
/// the parent of the symlink's target rather than the directory holding `link`, so a path with
/// `..` is resolved by the filesystem. A path that does not resolve (e.g. a missing file) is an
/// error: its lexical normalization can name another, existing file.
fn resolve_local_path(path: &str) -> PolarsResult<String> {
    #[cfg(unix)]
    if path.split('/').any(|s| s == "..") {
        let resolved = std::fs::canonicalize(path).map_err(|e| PolarsError::IO {
            msg: Some(format!("{e}: {path}").into()),
            error: Arc::new(e),
        })?;
        return resolved
            .into_os_string()
            .into_string()
            .map_err(|p| polars_err!(ComputeError: "resolved path is not UTF-8: {}", p.display()));
    }

    Ok(normalize_local_path(path))
}

/// `path` without `.` and empty segments, and with `..` segments applied lexically, as Windows
/// applies them.
fn normalize_local_path(path: &str) -> String {
    let mut segments: Vec<&str> = Vec::new();

    for segment in path.split('/') {
        match segment {
            "" | "." => {},
            ".." => {
                segments.pop();
            },
            segment => segments.push(segment),
        }
    }

    let mut out = segments.join("/");

    if path.starts_with('/') {
        out.insert(0, '/');
    }

    out
}

unsafe fn storage_arc(storage: StorageHandle) -> Arc<HostStorage> {
    // SAFETY: The handle comes from `Arc::into_raw` in `host_get_storage` and has not been
    // released.
    unsafe {
        Arc::increment_strong_count(storage.0 as *const HostStorage);
        Arc::from_raw(storage.0 as *const HostStorage)
    }
}

unsafe extern "C" fn storage_release(storage: StorageHandle) {
    unsafe { Arc::decrement_strong_count(storage.0 as *const HostStorage) };
}

unsafe extern "C" fn storage_get(
    storage: StorageHandle,
    url: FfiStr,
) -> FfiFuture<FfiResult<FfiBuf>> {
    guard_future("storage_get", || {
        let storage = unsafe { storage_arc(storage) };
        let url = str_arg(url);

        spawn_io(async move {
            let url = url?;
            let fetch = || async {
                let to_ffi_err = |e| storage.io_error_kinds.to_ffi_err(e);
                let loc = storage.resolve(&url).await.map_err(to_ffi_err)?;
                let path = &loc.path;

                loc.store
                    .exec_with_rebuild_retry_on_err(path, |s| async move {
                        s.get(path).await?.bytes().await
                    })
                    .await
                    .map_err(to_ffi_err)
            };

            let bytes = match &storage.metadata_cache {
                Some(c) if is_cacheable(&url) => {
                    let key = format!("{}:{url}", c.scope);
                    c.cache.get_or_fetch(&key, &c.stats, fetch).await?
                },
                _ => fetch().await?,
            };

            Ok(FfiBuf::from_owner(bytes))
        })
    })
}

unsafe extern "C" fn storage_head(
    storage: StorageHandle,
    url: FfiStr,
) -> FfiFuture<FfiResult<u64>> {
    guard_future("storage_head", || {
        let storage = unsafe { storage_arc(storage) };
        let url = str_arg(url);

        spawn_io(async move {
            let to_ffi_err = |e| storage.io_error_kinds.to_ffi_err(e);
            let loc = storage.resolve(&url?).await.map_err(to_ffi_err)?;

            let meta = loc
                .store
                .head(&loc.path, ConcurrencyStrategy::BytesBased)
                .await
                .map_err(to_ffi_err)?;

            Ok(meta.size)
        })
    })
}

/// Call a plugin's `plan` with the host functions. Blocks; must be called without the GIL.
pub(super) fn call_plugin<O>(
    plugin_name: &str,
    verbose: bool,
    cloud_options: Option<CloudOptions>,
    metadata_cache: Option<ScopedMetadataCache>,
    plan: impl FnOnce(&Host) -> FfiResult<O>,
) -> PolarsResult<O> {
    let ctx = HostCtx {
        cloud_options,
        metadata_cache,
        io_error_kinds: Default::default(),
    };
    let host = ctx.host();

    let output = plan(&host).into_result().map_err(|e| {
        let io_kind = ctx.io_error_kinds.kind_of(&e.message());
        ffi_to_polars_err(e, plugin_name, io_kind)
    })?;

    if verbose && let Some(c) = &ctx.metadata_cache {
        // Same message as the PyIceberg planner.
        eprintln!(
            "IcebergScanResolver: to_dataset_scan(): metadata file cache: hits: {}, misses: {}, \
            cached bytes: {}",
            c.stats.hits.load(Ordering::Relaxed),
            c.stats.misses.load(Ordering::Relaxed),
            c.cache.total_bytes(),
        );
    }

    Ok(output)
}

fn ffi_to_polars_err(
    e: FfiError,
    plugin: &str,
    io_kind: Option<std::io::ErrorKind>,
) -> PolarsError {
    if e.kind() == FfiErrorKind::INVALID_INPUT {
        // Invalid user input (e.g. an unknown snapshot ID) is reported as a `ValueError` with the
        // plugin's message, like the parameter errors of the PyIceberg planner.
        return pyo3::exceptions::PyValueError::new_err(e.message()).into();
    }
    if e.kind() == FfiErrorKind::NOT_IMPLEMENTED {
        // Unsupported table features (e.g. non-Parquet files) are raised as `NotImplementedError`,
        // on which `IcebergScanResolver` falls back to PyIceberg unless the plugin is required.
        return pyo3::exceptions::PyNotImplementedError::new_err(format!(
            "{plugin}: {}",
            e.message()
        ))
        .into();
    }
    let io_kind = match e.kind() {
        FfiErrorKind::NOT_FOUND => Some(std::io::ErrorKind::NotFound),
        // Storage errors keep their Python exception type (e.g. `PermissionError`), as with the
        // PyIceberg planner.
        FfiErrorKind::IO => Some(
            io_kind
                .filter(|k| *k != std::io::ErrorKind::NotFound)
                .unwrap_or(std::io::ErrorKind::Other),
        ),
        _ => None,
    };
    if let Some(kind) = io_kind {
        return std::io::Error::new(kind, format!("{plugin}: {}", e.message())).into();
    }
    polars_err!(
        ComputeError: "{} failed ({}): {}",
        plugin, e.kind().name(), e.message()
    )
}
