//! Iceberg plugin storage callbacks and plan dispatch.
use std::ffi::c_void;
use std::sync::atomic::Ordering;
use std::sync::{Arc, OnceLock};

use bytes::Bytes;
use object_store::ObjectStoreExt;
use polars_async::ASYNC;
use polars_error::{PolarsError, PolarsResult, polars_err};
use polars_io::cloud::concurrency_config::ConcurrencyStrategy;
use polars_io::cloud::{CloudLocation, PolarsObjectStore, build_object_store};
use polars_io_ext_ffi::common::{FfiBuf, FfiError, FfiErrorKind, FfiFuture, FfiResult, FfiStr};
use polars_io_ext_ffi::iceberg_v1::{Host, StorageHandle};
use polars_io_ext_ffi::iceberg_v2::path_to_open;
use polars_io_ext_host::{
    IoErrorKinds, guard_future, host_log, is_local_url, object_path, polars_to_ffi_err, ready,
    spawn_io_for, str_arg,
};
use polars_utils::pl_path::PlRefPath;

use crate::metadata_cache::{ScopedMetadataCache, is_cacheable};
use crate::name_mapping::view_error;
use crate::{HostError, HostResult, PLUGIN_NAME, StorageOptions};

/// State shared with the plugin for the duration of one `plan` call; [`Host::ctx`] points to it.
struct HostCtx {
    pub storage: StorageOptions,
    pub metadata_cache: Option<ScopedMetadataCache>,
    pub metadata_file: Option<Arc<MetadataFile>>,
    pub io_error_kinds: IoErrorKinds,
}

/// A table metadata file. Its bytes are kept from the first read.
pub struct MetadataFile {
    location: String,
    bytes: Arc<OnceLock<Bytes>>,
}

impl MetadataFile {
    pub fn new(location: String) -> Self {
        Self::with_bytes(location, Default::default())
    }

    /// A file whose bytes are shared with others that read it, and may be read already.
    pub fn with_bytes(location: String, bytes: Arc<OnceLock<Bytes>>) -> Self {
        Self { location, bytes }
    }

    pub(crate) fn location(&self) -> &str {
        &self.location
    }

    pub(crate) fn bytes(&self) -> Option<&Bytes> {
        self.bytes.get()
    }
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
                options: ctx.storage.clone(),
                metadata_cache: ctx.metadata_cache.clone(),
                metadata_file: ctx.metadata_file.clone(),
                io_error_kinds: ctx.io_error_kinds.clone(),
            });
            Ok(StorageHandle(Arc::into_raw(storage) as *const c_void))
        })())
    })
}

struct HostStorage {
    options: StorageOptions,
    metadata_cache: Option<ScopedMetadataCache>,
    metadata_file: Option<Arc<MetadataFile>>,
    io_error_kinds: IoErrorKinds,
}

struct ResolvedLocation {
    store: PolarsObjectStore,
    path: object_store::path::Path,
}

impl HostStorage {
    async fn resolve(&self, url: &str) -> PolarsResult<ResolvedLocation> {
        let url = PlRefPath::new(url);
        let options = self.options.for_paths(std::iter::once(&url))?;
        if let Some(options) = &options {
            options.check_locations([&url])?;
        }
        let (CloudLocation { prefix, .. }, store) =
            build_object_store(url.clone(), options.as_deref(), false).await?;
        let path = object_path(&url, &prefix)?;

        Ok(ResolvedLocation { store, path })
    }

    /// The bytes of a file, through the metadata cache if it is immutable.
    async fn get(&self, url: &str) -> Result<Bytes, FfiError> {
        let fetch = || async {
            let to_ffi_err = |e| self.io_error_kinds.to_ffi_err(e);
            let loc = self.resolve(url).await.map_err(to_ffi_err)?;
            let path = &loc.path;

            loc.store
                .exec_with_rebuild_retry_on_err(path, |s| async move {
                    s.get(path).await?.bytes().await
                })
                .await
                .map_err(to_ffi_err)
        };

        match &self.metadata_cache {
            Some(c) if is_cacheable(url) => {
                let key = format!("{}:{url}", c.scope);
                c.cache.get_or_fetch(&key, &c.stats, fetch).await
            },
            _ => fetch().await,
        }
    }
}

/// Reads a metadata file, unless its bytes are known. Blocking.
pub(crate) fn read_metadata_file(
    file: &MetadataFile,
    options: StorageOptions,
    metadata_cache: Option<ScopedMetadataCache>,
) -> HostResult<()> {
    if file.bytes().is_some() {
        return Ok(());
    }
    let storage = Arc::new(HostStorage {
        options,
        metadata_cache,
        metadata_file: None,
        io_error_kinds: Default::default(),
    });
    let location = path_to_open(file.location()).into_owned();
    let local = is_local_url(&location);
    let read = {
        let storage = storage.clone();
        spawn_io_for(local, async move { storage.get(&location).await })
    };
    let bytes = ASYNC.block_in_place_on(read).into_result().map_err(|e| {
        let io_kind = storage.io_error_kinds.kind_of(&e.message());
        ffi_to_host_err(e, PLUGIN_NAME, io_kind)
    })?;
    file.bytes.get_or_init(|| bytes);
    Ok(())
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
        let local = url.as_deref().is_ok_and(is_local_url);

        spawn_io_for(local, async move {
            let url = url?;
            let metadata_file = storage
                .metadata_file
                .as_ref()
                .filter(|file| path_to_open(&url) == path_to_open(&file.location));
            if let Some(bytes) = metadata_file.and_then(|file| file.bytes()) {
                return Ok(FfiBuf::from_owner(bytes.clone()));
            }
            let mut bytes = storage.get(&url).await?;
            // Another read may have been first, and all of them have to see the same bytes.
            if let Some(file) = metadata_file {
                bytes = file.bytes.get_or_init(|| bytes).clone();
            }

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
        let local = url.as_deref().is_ok_and(is_local_url);

        spawn_io_for(local, async move {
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

/// Call a plugin's `plan` with the host functions.
pub(crate) fn call_plugin<O>(
    plugin_name: &str,
    verbose: bool,
    storage: StorageOptions,
    metadata_cache: Option<ScopedMetadataCache>,
    metadata_file: Option<Arc<MetadataFile>>,
    plan: impl FnOnce(&Host) -> FfiResult<O>,
) -> HostResult<O> {
    let ctx = HostCtx {
        storage,
        metadata_cache,
        metadata_file,
        io_error_kinds: Default::default(),
    };
    let host = ctx.host();

    let output = plan(&host).into_result().map_err(|e| {
        // The plugin's error on a view does not say that it is one.
        if let Some(e) = ctx.metadata_file.as_deref().and_then(view_error) {
            return e.into();
        }
        let io_kind = ctx.io_error_kinds.kind_of(&e.message());
        ffi_to_host_err(e, plugin_name, io_kind)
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

fn ffi_to_host_err(e: FfiError, plugin: &str, io_kind: Option<std::io::ErrorKind>) -> HostError {
    if e.kind() == FfiErrorKind::INVALID_INPUT {
        // Reported with the plugin's message, like the parameter errors of the PyIceberg planner.
        return HostError::InvalidInput(e.message());
    }
    if e.kind() == FfiErrorKind::NOT_IMPLEMENTED {
        // Unsupported table features, e.g. non-Parquet files.
        return HostError::NotImplemented(format!("{plugin}: {}", e.message()));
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
        let e = std::io::Error::new(kind, format!("{plugin}: {}", e.message()));
        return PolarsError::from(e).into();
    }
    polars_err!(
        ComputeError: "{} failed ({}): {}",
        plugin, e.kind().name(), e.message()
    )
    .into()
}
