//! Host storage callbacks for the Delta I/O plugin contract (`delta.v1`).
use std::ffi::c_void;
use std::future::Future;
use std::ops::Range;
use std::sync::{Arc, LazyLock, Mutex};

use futures::TryStreamExt;
use object_store::path::Path;
use object_store::{GetOptions, ObjectStore, ObjectStoreExt};
use polars_error::{PolarsError, PolarsResult, polars_bail};
use polars_io::cloud::{
    CloudLocation, CloudOptions, PolarsObjectStore, build_object_store, object_path_from_str,
};
use polars_io_ext_ffi::common::{
    FfiBuf, FfiError, FfiErrorKind, FfiFuture, FfiOption, FfiResult, FfiStr, FfiVec, FutureExt,
};
use polars_io_ext_ffi::delta_v1::{Host, ListEntry, RangeRead, StorageHandle};
use polars_utils::aliases::PlHashMap;
use polars_utils::async_utils::tokio_handle_ext::AbortOnDropHandle;
use polars_utils::pl_path::{CloudScheme, PlRefPath};

use crate::host::{
    IoErrorKinds, guard_future, host_log, object_path, polars_to_ffi_err, ready, spawn_io, str_arg,
};

/// The storage and error log for one plugin call. Reuse the table storage for later calls.
pub struct HostCtx {
    storage: Arc<DeltaStorage>,
    io_error_kinds: IoErrorKinds,
}

impl HostCtx {
    pub fn new(storage: Arc<DeltaStorage>) -> Self {
        Self {
            storage,
            io_error_kinds: IoErrorKinds::default(),
        }
    }

    pub fn io_error_kind(&self, plugin_message: &str) -> Option<std::io::ErrorKind> {
        self.io_error_kinds.kind_of(plugin_message)
    }

    /// The host functions. The context must outlive the plugin call.
    pub fn host(&self) -> Host {
        Host {
            ctx: self as *const Self as *const c_void,
            get_storage,
            storage_get,
            storage_get_range,
            storage_head,
            storage_list,
            storage_release,
            log: host_log,
        }
    }
}

unsafe extern "C" fn get_storage(
    ctx: *const c_void,
    url: FfiStr,
) -> FfiFuture<FfiResult<StorageHandle>> {
    guard_future("get_storage", || {
        // SAFETY: `ctx` is the `HostCtx` of the current call.
        let ctx = unsafe { &*(ctx as *const HostCtx) };
        let storage = (|| {
            let url = PlRefPath::new(decode_url_path(&str_arg(url)?)?);
            let url = url.to_absolute_path().map_err(polars_to_ffi_err)?;
            ctx.storage
                .check_location(&url)
                .map_err(polars_to_ffi_err)?;
            Ok(Arc::new(CallStorage {
                table: ctx.storage.clone(),
                io_error_kinds: ctx.io_error_kinds.clone(),
            }))
        })();
        // The future owns the reference until it is polled: a future dropped before that frees
        // it (`storage_release` frees the handle it hands out).
        async move {
            FfiResult::from(storage.map(|s| StorageHandle(Arc::into_raw(s) as *const c_void)))
        }
        .into_ffi()
    })
}

/// The storage of one Delta table, shared across plugin calls.
pub struct DeltaStorage {
    table_url: PlRefPath,
    cloud_options: Option<CloudOptions>,
    store: tokio::sync::OnceCell<Arc<StableStore>>,
    e_tags: Mutex<EntityTags>,
}

#[derive(Default)]
struct EntityTags {
    per_key: PlHashMap<Path, String>,
    // An identical Unix path containing `..` may resolve to a different key after a symlink swap.
    canonicalized_urls: PlHashMap<PlRefPath, String>,
}

struct StableStore {
    wrapper: PolarsObjectStore,
    inner: Arc<dyn ObjectStore>,
}

struct Resolved {
    store: Arc<StableStore>,
    path: Path,
    canonicalized_url: Option<PlRefPath>,
}

impl DeltaStorage {
    /// Bind storage options to the host's table URI. The store is opened on the first read.
    /// `table_url` is an absolute Delta table URI with a percent-encoded path.
    pub fn new(table_url: &str, cloud_options: Option<CloudOptions>) -> Result<Self, FfiError> {
        let table_url = PlRefPath::new(decode_url_path(table_url)?);
        let table_url = table_url.to_absolute_path().map_err(polars_to_ffi_err)?;
        Ok(Self {
            table_url: with_bucket_separator(table_url.into_owned()),
            cloud_options,
            store: tokio::sync::OnceCell::new(),
            e_tags: Default::default(),
        })
    }

    /// Compare range responses for the same key to detect object replacement.
    fn check_unchanged(
        &self,
        path: &Path,
        canonicalized_url: Option<&PlRefPath>,
        e_tag: Option<&str>,
    ) -> Result<(), String> {
        let Some(e_tag) = e_tag else { return Ok(()) };
        let mut tags = self.e_tags.lock().unwrap();
        let for_key = tags.per_key.get(path);
        let for_url = canonicalized_url.and_then(|url| tags.canonicalized_urls.get(url));
        if for_key.is_some_and(|known| known != e_tag)
            || for_url.is_some_and(|known| known != e_tag)
        {
            let name = canonicalized_url.map_or(path.as_ref(), PlRefPath::as_str);
            return Err(format!("{name} changed while it was being read"));
        }
        let record_url = for_url.is_none();
        if for_key.is_none() {
            tags.per_key.insert(path.clone(), e_tag.to_owned());
        }
        if let Some(url) = canonicalized_url.filter(|_| record_url) {
            tags.canonicalized_urls
                .insert(url.clone(), e_tag.to_owned());
        }
        Ok(())
    }

    fn check_location(&self, url: &PlRefPath) -> PolarsResult<()> {
        let authority = &url.as_str()[..url.authority_end_position()];
        let table_authority = &self.table_url.as_str()[..self.table_url.authority_end_position()];
        if authority != table_authority {
            polars_bail!(ComputeError: "storage requested for {url}, whose scheme or authority differs from the table's");
        }
        Ok(())
    }

    async fn resolve(&self, url: &str, is_list: bool) -> PolarsResult<Option<Resolved>> {
        let url = PlRefPath::new(url);
        let url = url.to_absolute_path()?.into_owned();
        self.check_location(&url)?;
        let url = if is_list {
            with_bucket_separator(url)
        } else {
            url
        };
        let CloudLocation { prefix, .. } = CloudLocation::new(url.clone(), false)?;
        let is_http = matches!(url.scheme(), Some(CloudScheme::Http | CloudScheme::Https));
        let is_local = matches!(
            url.scheme(),
            None | Some(CloudScheme::File | CloudScheme::FileNoHostname)
        );
        // On an HTTP origin the empty key addresses the root. CloudLocation also returns an
        // empty prefix for URLs that need their own store. Reject those instead of reading root.
        if is_http
            && prefix.is_empty()
            && !matches!(&url.as_str()[url.authority_end_position()..], "" | "/")
        {
            polars_bail!(ComputeError: "storage URL cannot be addressed on the table's HTTP origin: {url}");
        }
        let path = match object_path(&url, &prefix) {
            Err(PolarsError::IO { error, .. })
                if is_list && is_local && error.kind() == std::io::ErrorKind::NotFound =>
            {
                return Ok(None);
            },
            other => other?,
        };
        if !is_local
            && path.as_ref() != prefix
            && !(is_list
                && !prefix.starts_with('/')
                && prefix.strip_suffix('/') == Some(path.as_ref()))
        {
            polars_bail!(ComputeError: "storage URL cannot be addressed without changing its object key: {url}");
        }
        let canonicalized_url =
            (cfg!(unix) && is_local && prefix.split('/').any(|part| part == "..")).then_some(url);
        let store = self
            .store
            .get_or_try_init(|| async {
                // HTTP stores for exact URLs cannot serve other paths on the same origin.
                let store_url = if is_http {
                    self.table_url
                        .sliced(0..self.table_url.authority_end_position())
                } else {
                    self.table_url.clone()
                };
                let (_, wrapper) =
                    build_object_store(store_url, self.cloud_options.as_ref(), false).await?;
                // Between opens, store reuse follows the normal Polars cache rules.
                // The cached wrapper can be rebuilt by another scan. Keep the underlying store
                // alive so that every read for this table uses the same endpoint and options.
                let inner = wrapper.to_dyn_object_store().await.into_owned();
                PolarsResult::Ok(Arc::new(StableStore { wrapper, inner }))
            })
            .await?;
        Ok(Some(Resolved {
            store: store.clone(),
            path,
            canonicalized_url,
        }))
    }
}

/// CloudLocation requires a slash to separate a bucket from its possibly empty key.
fn with_bucket_separator(url: PlRefPath) -> PlRefPath {
    if url.has_scheme()
        && url.strip_scheme_split_authority().is_none()
        && !matches!(url.scheme(), Some(CloudScheme::Http | CloudScheme::Https))
    {
        PlRefPath::new(format!("{url}/"))
    } else {
        url
    }
}

/// Each handle uses the table's store and entity tags, and records errors only for its own call.
struct CallStorage {
    table: Arc<DeltaStorage>,
    io_error_kinds: IoErrorKinds,
}

unsafe fn storage_arc(storage: StorageHandle) -> Arc<CallStorage> {
    // SAFETY: The handle comes from `Arc::into_raw` in `get_storage` and has not been released.
    unsafe {
        Arc::increment_strong_count(storage.0 as *const CallStorage);
        Arc::from_raw(storage.0 as *const CallStorage)
    }
}

unsafe extern "C" fn storage_release(storage: StorageHandle) {
    unsafe { Arc::decrement_strong_count(storage.0 as *const CallStorage) };
}

/// Resolve `url` and run the callback on the IO runtime, then convert any error.
fn on_store<T: Send + 'static, Fut: Future<Output = PolarsResult<T>> + Send + 'static>(
    storage: StorageHandle,
    url: FfiStr,
    missing_local_path: Option<fn() -> T>,
    f: impl FnOnce(Arc<DeltaStorage>, Resolved) -> Fut + Send + 'static,
) -> FfiFuture<FfiResult<T>> {
    let storage = unsafe { storage_arc(storage) };
    let url = str_arg(url).and_then(|u| decode_url_path(&u));
    let local = url.as_ref().is_ok_and(|u| {
        matches!(
            PlRefPath::new(u).scheme(),
            None | Some(CloudScheme::File | CloudScheme::FileNoHostname)
        )
    });
    let task = async move {
        let to_ffi_err = |e| storage.io_error_kinds.to_ffi_err(e);
        let url = url?;
        let loc = storage
            .table
            .resolve(&url, missing_local_path.is_some())
            .await
            .map_err(to_ffi_err)?;
        match loc {
            Some(loc) => f(storage.table.clone(), loc).await.map_err(to_ffi_err),
            None => Ok(missing_local_path.unwrap()()),
        }
    };
    if local {
        spawn_local_io(task)
    } else {
        spawn_io(task)
    }
}

/// The runtime of local file reads. `LocalFileSystem` reads on its runtime's blocking pool
/// (`spawn_blocking`). The caller of a plan call may itself hold a slot of the Polars runtime's
/// bounded blocking pool (`POLARS_MAX_BLOCKING_THREAD_COUNT`: the callback of `sink_batches`, a
/// `collect_async` query) and wait for the read: on that pool the two wait for each other. This
/// runtime has a blocking pool of its own.
static LOCAL_IO: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("polars-delta-local-io")
        .build()
        .expect("cannot start the runtime of local Delta reads")
});

/// `spawn_io` on the runtime of local reads.
fn spawn_local_io<T: Send + 'static>(
    fut: impl Future<Output = Result<T, FfiError>> + Send + 'static,
) -> FfiFuture<FfiResult<T>> {
    let handle = AbortOnDropHandle(LOCAL_IO.spawn(fut));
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

/// The store handles its configured retries. The table keeps the same store on errors.
async fn exec_once<'s, O, Fut>(
    store: &'s StableStore,
    path: &Path,
    func: impl FnOnce(&'s dyn ObjectStore) -> Fut,
) -> PolarsResult<O>
where
    Fut: Future<Output = object_store::Result<O>>,
{
    func(store.inner.as_ref())
        .await
        .map_err(|e| store.wrapper.error_context(path).attach_err_info(e).into())
}

unsafe extern "C" fn storage_get(
    storage: StorageHandle,
    url: FfiStr,
) -> FfiFuture<FfiResult<FfiBuf>> {
    guard_future("storage_get", || {
        on_store(storage, url, None, move |_, loc| async move {
            let path = &loc.path;
            let bytes = exec_once(&loc.store, path, |s| async move {
                s.get(path).await?.bytes().await
            })
            .await?;
            Ok(FfiBuf::from_owner(bytes))
        })
    })
}

unsafe extern "C" fn storage_get_range(
    storage: StorageHandle,
    url: FfiStr,
    offset: u64,
    length: u64,
) -> FfiFuture<FfiResult<RangeRead>> {
    guard_future("storage_get_range", || {
        on_store(storage, url, None, move |storage, loc| async move {
            let path = &loc.path;
            let range: Range<u64> = offset..offset.saturating_add(length);
            let storage = &storage;
            let canonicalized_url = loc.canonicalized_url.as_ref();
            // What `ObjectStoreExt::get_range` does, keeping the response's meta: its `size` is
            // the whole object's.
            let (bytes, size) = exec_once(&loc.store, path, |s| {
                let options = GetOptions::new().with_range(Some(range.clone()));
                async move {
                    let got = s.get_opts(path, options).await?;
                    storage
                        .check_unchanged(path, canonicalized_url, got.meta.e_tag.as_deref())
                        .map_err(|e| object_store::Error::Generic {
                            store: "delta",
                            source: e.into(),
                        })?;
                    let size = got.meta.size;
                    Ok((got.bytes().await?, size))
                }
            })
            .await?;
            Ok(RangeRead {
                bytes: FfiBuf::from_owner(bytes),
                size,
            })
        })
    })
}

unsafe extern "C" fn storage_head(
    storage: StorageHandle,
    url: FfiStr,
) -> FfiFuture<FfiResult<u64>> {
    guard_future("storage_head", || {
        on_store(storage, url, None, move |_, loc| async move {
            let path = &loc.path;
            let size = exec_once(&loc.store, path, |s| async move {
                match s.head(path).await {
                    Ok(meta) => Ok(meta.size),
                    // Pre-signed URLs forbid HEAD: a one-byte range read carries the size.
                    Err(e) => match s
                        .get_opts(path, GetOptions::new().with_range(Some(0..1)))
                        .await
                    {
                        Ok(got) => Ok(got.meta.size),
                        Err(_) => Err(e),
                    },
                }
            })
            .await?;
            Ok(size)
        })
    })
}

unsafe extern "C" fn storage_list(
    storage: StorageHandle,
    prefix: FfiStr,
    after: FfiOption<FfiStr>,
) -> FfiFuture<FfiResult<FfiVec<ListEntry>>> {
    guard_future("storage_list", || {
        // The offset is a key of the same store. Validate it before resolving a missing prefix.
        let after = after
            .into_option()
            .map(|a| object_path_from_str(&str_arg(a)?).map_err(polars_to_ffi_err))
            .transpose();
        let after = match after {
            Ok(after) => after,
            Err(error) => return ready(Err(error)),
        };
        on_store(
            storage,
            prefix,
            Some(|| FfiVec::from_vec(Vec::new())),
            move |_, loc| async move {
                let (prefix, after) = (&loc.path, &after);
                let metas = exec_once(&loc.store, prefix, |s| async move {
                    match after {
                        Some(after) => s.list_with_offset(Some(prefix), after),
                        None => s.list(Some(prefix)),
                    }
                    .try_collect::<Vec<_>>()
                    .await
                })
                .await?;

                Ok(FfiVec::from_vec(
                    metas
                        .into_iter()
                        .map(|m| ListEntry {
                            path: FfiBuf::from_string(m.location.to_string()),
                            size: m.size,
                            last_modified_ms: m.last_modified.timestamp_millis(),
                        })
                        .collect(),
                ))
            },
        )
    })
}

/// The URL the plugin sends names an object by its percent-encoded path; the host resolves
/// object keys, which are the decoded segments (`has space`, not `has%20space`), as
/// `object_store::path::Path::from_url_path` does.
fn decode_url_path(url: &str) -> Result<String, FfiError> {
    // HTTP paths are sent to the origin as URL paths, including their percent encoding.
    if matches!(
        CloudScheme::from_path(url),
        Some(CloudScheme::Http | CloudScheme::Https)
    ) {
        return Ok(url.to_owned());
    }
    let path_start = url.find("://").map_or(0, |i| {
        url[i + 3..].find('/').map_or(url.len(), |j| i + 3 + j)
    });
    let (head, path) = url.split_at(path_start);
    let bytes = path.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |b: u8| (b as char).to_digit(16);
        match (
            bytes[i],
            bytes.get(i + 1).and_then(|&b| hex(b)),
            bytes.get(i + 2).and_then(|&b| hex(b)),
        ) {
            (b'%', Some(h), Some(l)) => {
                out.push((h * 16 + l) as u8);
                i += 3;
            },
            (b, ..) => {
                out.push(b);
                i += 1;
            },
        }
    }
    let path = String::from_utf8(out).map_err(|_| {
        FfiError::new(
            polars_io_ext_ffi::common::FfiErrorKind::OTHER,
            format!("the path of {url} is not UTF-8 once decoded"),
        )
    })?;
    Ok(format!("{head}{path}"))
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::Path as FsPath;
    use std::time::Duration;

    use polars_utils::pl_path::format_file_uri;

    use super::*;

    #[test]
    fn urls_are_decoded_to_object_keys() {
        let d = |u| decode_url_path(u).unwrap();
        assert_eq!(
            d("file:///tmp/has%20space/_delta_log/"),
            "file:///tmp/has space/_delta_log/"
        );
        assert_eq!(d("file:///tmp/has%2520space"), "file:///tmp/has%20space");
        assert_eq!(d("s3://b%20k/a%C3%A9/x"), "s3://b%20k/a\u{e9}/x");
        assert_eq!(d("s3://bucket"), "s3://bucket");
        assert_eq!(d("/tmp/100%"), "/tmp/100%");
        assert!(decode_url_path("file:///tmp/%FF").is_err());
    }

    fn replace_file(file: &FsPath) {
        let replacement = file.with_extension("new");
        let original_mtime = file.metadata().unwrap().modified().unwrap();
        {
            let mut new_file = std::fs::File::create(&replacement).unwrap();
            new_file.write_all(b"abcdefgh").unwrap();
            new_file
                .set_modified(original_mtime - Duration::from_secs(60))
                .unwrap();
        }
        std::fs::rename(replacement, file).unwrap();
    }

    #[test]
    fn a_range_read_after_a_swap_is_an_error() {
        let dir = std::env::temp_dir().join(format!("polars-delta-etag-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("x.parquet");
        std::fs::write(&file, b"01234567").unwrap();
        let url = format_file_uri(file.to_str().unwrap());
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let ctx = HostCtx::new(Arc::new(DeltaStorage::new(url.as_str(), None).unwrap()));
        let ctx_ptr = &ctx as *const HostCtx as *const c_void;
        let handle = rt
            .block_on(unsafe { get_storage(ctx_ptr, FfiStr::new(url.as_str())) })
            .into_result()
            .unwrap();
        let alias = format_file_uri(dir.join("./x.parquet").to_str().unwrap());
        let read = |url: &str, offset| {
            rt.block_on(unsafe { storage_get_range(handle, FfiStr::new(url), offset, 4) })
                .into_result()
        };
        assert_eq!(read(url.as_str(), 0).unwrap().bytes.as_slice(), b"0123");
        assert_eq!(read(url.as_str(), 4).unwrap().bytes.as_slice(), b"4567");
        // Another object of the same length takes its place.
        replace_file(&file);
        let err = read(alias.as_str(), 4).err().unwrap();
        assert!(err.message().contains("changed while"), "{}", err.message());
        assert!(err.message().contains("x.parquet"), "{}", err.message());
        unsafe { storage_release(handle) };
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_range_read_after_a_symlink_swap_is_an_error() {
        use std::os::unix::fs::symlink;

        let dir = std::env::temp_dir().join(format!("polars-delta-symlink-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("nested")).unwrap();
        let first = dir.join("first");
        std::fs::write(&first, b"01234567").unwrap();
        let mut second = std::fs::File::create(dir.join("second")).unwrap();
        second.write_all(b"abcdefgh").unwrap();
        second
            .set_modified(first.metadata().unwrap().modified().unwrap() - Duration::from_secs(60))
            .unwrap();
        drop(second);
        let link = dir.join("current.parquet");
        symlink("first", &link).unwrap();
        let root = format_file_uri(dir.to_str().unwrap());
        let url = format_file_uri(dir.join("nested/../current.parquet").to_str().unwrap());
        let ctx = HostCtx::new(Arc::new(DeltaStorage::new(root.as_str(), None).unwrap()));
        let host = ctx.host();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let handle = rt
            .block_on(unsafe { (host.get_storage)(host.ctx, FfiStr::new(root.as_str())) })
            .into_result()
            .unwrap();
        let read = |offset| {
            rt.block_on(unsafe {
                (host.storage_get_range)(handle, FfiStr::new(url.as_str()), offset, 4)
            })
            .into_result()
        };
        assert_eq!(read(0).unwrap().bytes.as_slice(), b"0123");
        std::fs::remove_file(&link).unwrap();
        symlink("second", &link).unwrap();
        let err = read(4).err().unwrap();
        assert_eq!(err.kind(), FfiErrorKind::IO);
        assert!(
            err.message().contains("current.parquet changed"),
            "{}",
            err.message()
        );
        unsafe { (host.storage_release)(handle) };
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn get_storage_hands_out_the_one_storage_of_the_table() {
        let dir = std::env::temp_dir().join(format!("polars-delta-reuse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("x.parquet");
        std::fs::write(&file, b"01234567").unwrap();
        let root = format_file_uri(dir.to_str().unwrap());
        let url = format_file_uri(file.to_str().unwrap());
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let get = |ctx: &HostCtx, url: &str| {
            let ctx = ctx as *const HostCtx as *const c_void;
            rt.block_on(unsafe { get_storage(ctx, FfiStr::new(url)) })
                .into_result()
        };
        let read = |h: StorageHandle, offset| {
            rt.block_on(unsafe { storage_get_range(h, FfiStr::new(url.as_str()), offset, 4) })
                .into_result()
        };

        let kept = Arc::new(DeltaStorage::new(root.as_str(), None).unwrap());
        let plan_ctx = HostCtx::new(kept.clone());
        let first = get(&plan_ctx, root.as_str()).unwrap();
        assert!(Arc::ptr_eq(&unsafe { storage_arc(first) }.table, &kept));
        assert_eq!(read(first, 0).unwrap().bytes.as_slice(), b"0123");
        let pinned = kept.store.get().expect("the first read builds the store");
        let rebuilt = rt
            .block_on(pinned.wrapper.rebuild_inner(&pinned.inner))
            .unwrap();
        assert!(!Arc::ptr_eq(&rebuilt, &pinned.inner));
        let resolved = rt
            .block_on(kept.resolve(url.as_str(), false))
            .unwrap()
            .unwrap();
        assert!(Arc::ptr_eq(&resolved.store.inner, &pinned.inner));

        // `dv_masks`: a context that starts with it hands out the same storage again.
        let dv_ctx = HostCtx::new(kept.clone());
        let second = get(&dv_ctx, root.as_str()).unwrap();
        assert!(Arc::ptr_eq(&unsafe { storage_arc(second) }.table, &kept));
        // Four strong counts besides `kept`'s own: the two contexts and one per handle.
        assert_eq!(Arc::strong_count(&kept), 1 + 2 + 2);
        // The `e_tag` record is shared: a swap after the read through `first` shows in `second`.
        replace_file(&file);
        let err = read(second, 4).err().unwrap();
        assert!(err.message().contains("changed while"), "{}", err.message());

        let missing = dir.join("missing");
        let missing = format_file_uri(missing.to_str().unwrap());
        let err = rt
            .block_on(unsafe { storage_get(second, FfiStr::new(missing.as_str())) })
            .into_result()
            .err()
            .unwrap();
        assert_eq!(err.kind(), FfiErrorKind::NOT_FOUND);
        assert_eq!(
            dv_ctx.io_error_kind(&err.message()),
            Some(std::io::ErrorKind::NotFound)
        );
        assert_eq!(plan_ctx.io_error_kind(&err.message()), None);

        // Credentials of the table's scheme are not lent for another.
        let err = get(&dv_ctx, "s3://bucket/t/").err().unwrap();
        assert_eq!(err.kind(), FfiErrorKind::OTHER);
        assert_eq!(
            Arc::strong_count(&kept),
            1 + 2 + 2,
            "a refused request gives no handle"
        );

        // Every handle is released once.
        unsafe { storage_release(first) };
        unsafe { storage_release(second) };
        assert_eq!(Arc::strong_count(&kept), 1 + 2);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn refuses_another_authority_or_scheme_before_opening_the_store() {
        let table = Arc::new(DeltaStorage::new("s3://bucket", None).unwrap());
        let location = CloudLocation::new(table.table_url.clone(), false).unwrap();
        assert_eq!(location.bucket.as_str(), "bucket");
        assert!(location.prefix.is_empty());
        let ctx = HostCtx::new(table);
        let host = ctx.host();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let get = |url: &str| {
            rt.block_on(unsafe { (host.get_storage)(host.ctx, FfiStr::new(url)) })
                .into_result()
        };
        assert!(
            get("s3://other/t/").is_err(),
            "the first request cannot pick a bucket"
        );
        let handle = get("s3://bucket/t/").unwrap();
        for url in ["s3://other/t/x", "file:///tmp/x"] {
            assert!(get(url).is_err(), "{url}");
            let error = rt
                .block_on(unsafe { (host.storage_get)(handle, FfiStr::new(url)) })
                .into_result()
                .err()
                .unwrap();
            assert!(
                error.message().contains("scheme or authority differs"),
                "{}",
                error.message()
            );
        }
        for url in ["s3://bucket//x", "s3://bucket/%2Fx", "s3://bucket/x/"] {
            let error = rt
                .block_on(unsafe { (host.storage_get)(handle, FfiStr::new(url)) })
                .into_result()
                .err()
                .unwrap();
            assert!(
                error.message().contains("changing its object key"),
                "{}",
                error.message()
            );
        }
        assert!(ctx.storage.store.get().is_none());
        // A bare bucket also works as a list prefix. Use an empty in-memory store so the
        // test can exercise the callback without connecting to S3.
        let (_, wrapper) = rt
            .block_on(build_object_store(PlRefPath::new("file:///"), None, false))
            .unwrap();
        assert!(
            ctx.storage
                .store
                .set(Arc::new(StableStore {
                    wrapper,
                    inner: Arc::new(object_store::memory::InMemory::new()),
                }))
                .is_ok()
        );
        let result = rt
            .block_on(unsafe {
                (host.storage_list)(handle, FfiStr::new("s3://bucket"), None.into())
            })
            .into_result()
            .unwrap();
        assert!(result.as_slice().is_empty());
        unsafe { (host.storage_release)(handle) };
    }

    #[test]
    fn list_returns_metadata_and_excludes_the_offset() {
        let dir = std::env::temp_dir().join(format!("polars-delta-list-{}", std::process::id()));
        let nested = dir.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::write(dir.join("a"), b"abc").unwrap();
        let b = nested.join("b");
        std::fs::write(&b, b"defgh").unwrap();

        let root = format_file_uri(dir.to_str().unwrap());
        let ctx = HostCtx::new(Arc::new(DeltaStorage::new(root.as_str(), None).unwrap()));
        let host = ctx.host();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let handle = rt
            .block_on(unsafe { (host.get_storage)(host.ctx, FfiStr::new(root.as_str())) })
            .into_result()
            .unwrap();
        let list = |prefix: &str, after: Option<&str>| {
            rt.block_on(unsafe {
                (host.storage_list)(handle, FfiStr::new(prefix), after.map(FfiStr::new).into())
            })
            .into_result()
            .unwrap()
        };
        let all = list(root.as_str(), None);
        let mut entries: Vec<_> = all.as_slice().iter().collect();
        entries.sort_by_key(|e| e.path.as_slice());
        assert_eq!(entries.len(), 2);
        let a = std::str::from_utf8(entries[0].path.as_slice()).unwrap();
        assert!(a.ends_with("/a"), "{a}");
        assert_eq!(entries[0].size, 3);
        let filtered = list(root.as_str(), Some(a));
        let [entry] = filtered.as_slice() else {
            panic!("expected exactly one result")
        };
        assert!(entry.path.as_slice().ends_with(b"/nested/b"));
        assert_eq!(entry.size, 5);
        let mtime = b.metadata().unwrap().modified().unwrap();
        assert_eq!(
            entry.last_modified_ms,
            mtime
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_millis() as i64
        );
        let missing = format_file_uri(dir.join("nested/../missing").to_str().unwrap());
        assert!(list(missing.as_str(), None).as_slice().is_empty());

        unsafe { (host.storage_release)(handle) };
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn e_tags_are_compared_per_object_and_a_missing_one_is_skipped() {
        let s = DeltaStorage::new("s3://b/t/", None).unwrap();
        assert!(s.check_unchanged(&Path::from("k"), None, Some("a")).is_ok());
        assert!(s.check_unchanged(&Path::from("k"), None, Some("a")).is_ok());
        assert!(s.check_unchanged(&Path::from("k"), None, None).is_ok());
        assert!(
            s.check_unchanged(&Path::from("k"), None, Some("b"))
                .is_err()
        );
        // Another object has its own.
        assert!(
            s.check_unchanged(&Path::from("other"), None, Some("b"))
                .is_ok()
        );
        assert!(s.check_unchanged(&Path::from("new"), None, None).is_ok());
        assert!(
            s.check_unchanged(&Path::from("new"), None, Some("c"))
                .is_ok()
        );
    }
}
