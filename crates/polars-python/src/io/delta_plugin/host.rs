//! Host functions of `delta.v1`: storage over `PolarsObjectStore` on the Polars IO runtime.
//!
//! Reuses the Iceberg host's helpers (`iceberg_plugin::host`): URL resolution, the IO task
//! and error plumbing. Each function maps to the `ObjectStore` method named in the contract.
use std::ffi::c_void;
use std::future::Future;
use std::ops::Range;
use std::sync::{Arc, LazyLock, OnceLock};

use futures::TryStreamExt;
use object_store::{GetOptions, ObjectStore, ObjectStoreExt};
use polars_error::PolarsResult;
use polars_io::cloud::credential_provider::CredentialRenewal;
use polars_io::cloud::{
    CloudLocation, CloudOptions, PolarsObjectStore, build_object_store,
    build_object_store_uncached, object_path_from_str,
};
use polars_io_ext_ffi::common::{
    FfiBuf, FfiError, FfiErrorKind, FfiFuture, FfiOption, FfiResult, FfiStr, FfiVec, FutureExt,
};
use polars_io_ext_ffi::delta_v1::{Host, ListEntry, RangeRead, StorageHandle};
use polars_utils::async_utils::tokio_handle_ext::AbortOnDropHandle;
use polars_utils::pl_path::{CloudScheme, PlRefPath};

use crate::io::iceberg_plugin::host::{
    IoErrorKinds, guard_future, host_log, locate, polars_to_ffi_err, spawn_io, str_arg,
};

/// What the host functions of a call know ([`Host::ctx`]): the error log, the storage options
/// (resolved credentials) of the table, and the table's storage. Valid only for its own call.
///
/// The storage is made by the first `get_storage` of a `plan` call and kept here, so the host
/// can keep it for later calls; a `dv_masks` call starts with it set, and every `get_storage`
/// then hands out another reference to it: its object store, options and `e_tag` record are
/// reused, nothing is rebuilt. It serves one table: a request for another scheme is an error.
#[derive(Default)]
pub(super) struct HostCtx {
    pub io_error_kinds: IoErrorKinds,
    pub storage_options: Vec<(String, String)>,
    pub credential_renewal: Option<CredentialRenewal>,
    pub storage: OnceLock<Arc<DeltaStorage>>,
}

/// The host functions, for one call. They keep no state besides the storage objects.
pub(super) fn host(ctx: &HostCtx) -> Host {
    Host {
        ctx: ctx as *const HostCtx as *const c_void,
        get_storage,
        storage_get,
        storage_get_range,
        storage_head,
        storage_list,
        storage_release,
        log: host_log,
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
            let url = str_arg(url)?;
            let url = PlRefPath::new(&url);
            url.to_absolute_path().map_err(polars_to_ffi_err)?;
            let scheme = url.scheme();
            let storage = match ctx.storage.get() {
                Some(storage) => Arc::clone(storage),
                None => {
                    let cloud_options = (!ctx.storage_options.is_empty())
                        .then(|| {
                            CloudOptions::from_untyped_config(scheme, ctx.storage_options.clone())
                        })
                        .transpose()
                        .map_err(polars_to_ffi_err)?;
                    Arc::clone(ctx.storage.get_or_init(|| {
                        Arc::new(DeltaStorage {
                            scheme,
                            cloud_options,
                            credential_renewal: ctx.credential_renewal.clone(),
                            store: tokio::sync::OnceCell::new(),
                            e_tags: Default::default(),
                        })
                    }))
                },
            };
            // The credentials belong to the table's scheme: never lend them to another.
            if storage.scheme != scheme {
                return Err(FfiError::new(
                    FfiErrorKind::OTHER,
                    format!("storage requested for {url}, whose scheme differs from the table's"),
                ));
            }
            Ok(Arc::new(CallStorage {
                table: storage,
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

/// The storage of one resolved table: its static options, and the object store of its URL's
/// bucket, built on the first request and used by every later one. The store is built outside
/// Polars' store cache, from the options and the environment of that first request (the cache is
/// keyed on the URL and the options, not the environment: a table opened after
/// `AWS_ENDPOINT_URL` changed would get a store built for the old one), and lives as long as
/// the storage does, so a request does no lookup.
pub(super) struct DeltaStorage {
    /// The scheme of the table's URL: the options were checked for it.
    scheme: Option<CloudScheme>,
    cloud_options: Option<CloudOptions>,
    credential_renewal: Option<CredentialRenewal>,
    /// The authority (bucket) the store was built for, and the store.
    store: tokio::sync::OnceCell<(String, PolarsObjectStore)>,
    /// The first `e_tag` a range response gave, per object URL.
    e_tags: std::sync::Mutex<std::collections::HashMap<String, String>>,
}

impl DeltaStorage {
    /// Remember the first `e_tag` of a range read of `url`; a later one that differs means the
    /// object was replaced between two reads of it. A response without one is not checked.
    fn check_unchanged(&self, url: &str, e_tag: Option<&str>) -> Result<(), String> {
        use std::collections::hash_map::Entry;
        let Some(e_tag) = e_tag else { return Ok(()) };
        match self.e_tags.lock().unwrap().entry(url.to_string()) {
            Entry::Vacant(v) => {
                v.insert(e_tag.to_string());
                Ok(())
            },
            Entry::Occupied(o) if o.get() == e_tag => Ok(()),
            Entry::Occupied(_) => Err(format!("{url} changed while it was being read")),
        }
    }

    async fn resolve(&self, url: &str) -> PolarsResult<Resolved> {
        let url = PlRefPath::new(url);
        let abs = url.to_absolute_path()?.into_owned();
        let authority = abs.as_str()[..abs.authority_end_position()].to_string();
        let options = self.cloud_options.as_ref();
        let (built_for, store) = self
            .store
            .get_or_try_init(|| async {
                let (_, store) = build_object_store_uncached(
                    abs.clone(),
                    options,
                    false,
                    self.credential_renewal.clone(),
                )
                .await?;
                PolarsResult::Ok((authority.clone(), store))
            })
            .await?;
        let CloudLocation { prefix, .. } = CloudLocation::new(abs.clone(), false)?;
        if *built_for == authority {
            return locate(&url, &prefix, store.clone());
        }
        // Another bucket than the table's (the plugin reads only below the table root): the
        // shared cache, as for any other store.
        let (_, store) = build_object_store(abs, options, false).await?;
        locate(&url, &prefix, store)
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

type Resolved = crate::io::iceberg_plugin::host::ResolvedLocation;

/// Resolve `url` on the IO runtime, run `f` on it and convert the error. `f` also gets the URL.
fn on_store<T: Send + 'static, Fut: Future<Output = PolarsResult<T>> + Send + 'static>(
    storage: StorageHandle,
    name: &'static str,
    url: FfiStr,
    f: impl FnOnce(Arc<DeltaStorage>, Resolved, String) -> Fut + Send + 'static,
) -> FfiFuture<FfiResult<T>> {
    guard_future(name, || {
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
            let loc = storage.table.resolve(&url).await.map_err(to_ffi_err)?;
            f(storage.table.clone(), loc, url).await.map_err(to_ffi_err)
        };
        if local {
            spawn_local_io(task)
        } else {
            spawn_io(task)
        }
    })
}

/// The runtime of local file reads. `LocalFileSystem` reads on its runtime's blocking pool
/// (`spawn_blocking`). The caller of a plan call may itself hold a slot of the Polars runtime's
/// bounded blocking pool (`POLARS_MAX_BLOCKING_THREAD_COUNT`: the callback of `sink_batches`, a
/// `collect_async` query) and wait for the read: on that pool the two wait for each other. This
/// runtime has a blocking pool of its own, shared with credential refresh callbacks.
static LOCAL_IO: LazyLock<tokio::runtime::Runtime> = LazyLock::new(|| {
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_name("polars-delta-local-io")
        .build()
        .expect("cannot start the runtime of local Delta reads")
});

pub(super) fn credential_refresh_runtime() -> tokio::runtime::Handle {
    LOCAL_IO.handle().clone()
}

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

/// One call of `func` on the store as it is: no rebuild and no retry. The retry of
/// `PolarsObjectStore::exec_with_rebuild_retry_on_err` rebuilds the store from the environment as
/// it is by then, which can name another endpoint than the one the scan opened on, so a failed
/// read would be answered by another store's object. A failure is an error, as with main's
/// deltalake reads; `NotFound` of optional files (`_last_checkpoint`) is the kernel's to handle.
async fn exec_once<'s, O, Fut>(
    store: &'s polars_io::cloud::PolarsObjectStore,
    path: &object_store::path::Path,
    func: impl FnOnce(std::borrow::Cow<'s, Arc<dyn ObjectStore>>) -> Fut,
) -> PolarsResult<O>
where
    Fut: Future<Output = object_store::Result<O>>,
{
    let s = store.to_dyn_object_store().await;
    func(s)
        .await
        .map_err(|e| store.error_context(path).attach_err_info(e).into())
}

unsafe extern "C" fn storage_get(
    storage: StorageHandle,
    url: FfiStr,
) -> FfiFuture<FfiResult<FfiBuf>> {
    on_store(storage, "storage_get", url, move |_, loc, _| async move {
        let path = &loc.path;
        let bytes = exec_once(&loc.store, path, |s| async move {
            s.get(path).await?.bytes().await
        })
        .await?;
        Ok(FfiBuf::from_owner(bytes))
    })
}

unsafe extern "C" fn storage_get_range(
    storage: StorageHandle,
    url: FfiStr,
    offset: u64,
    length: u64,
) -> FfiFuture<FfiResult<RangeRead>> {
    on_store(
        storage,
        "storage_get_range",
        url,
        move |storage, loc, url| async move {
            let path = &loc.path;
            let range: Range<u64> = offset..offset.saturating_add(length);
            let (storage, url) = (&storage, &url);
            // What `ObjectStoreExt::get_range` does, keeping the response's meta: its `size` is
            // the whole object's.
            let (bytes, size) = exec_once(&loc.store, path, |s| {
                let options = GetOptions::new().with_range(Some(range.clone()));
                async move {
                    let got = s.get_opts(path, options).await?;
                    storage
                        .check_unchanged(url, got.meta.e_tag.as_deref())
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
        },
    )
}

unsafe extern "C" fn storage_head(
    storage: StorageHandle,
    url: FfiStr,
) -> FfiFuture<FfiResult<u64>> {
    on_store(storage, "storage_head", url, move |_, loc, _| async move {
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
}

unsafe extern "C" fn storage_list(
    storage: StorageHandle,
    prefix: FfiStr,
    after: FfiOption<FfiStr>,
) -> FfiFuture<FfiResult<FfiVec<ListEntry>>> {
    let after = after
        .into_option()
        .map(|a| str_arg(a).map_err(ffi_to_polars));
    on_store(storage, "storage_list", prefix, |_, loc, _| async move {
        // The offset is a key of the same store.
        let after = after.map(|a| object_path_from_str(&a?)).transpose()?;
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
    })
}

fn ffi_to_polars(e: FfiError) -> polars_error::PolarsError {
    polars_error::polars_err!(ComputeError: "{}", e.message())
}

/// The URL the plugin sends names an object by its percent-encoded path; the host resolves
/// object keys, which are the decoded segments (`has space`, not `has%20space`), as
/// `object_store::path::Path::from_url_path` does.
fn decode_url_path(url: &str) -> Result<String, FfiError> {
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
    use std::path::Path;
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

    fn storage() -> DeltaStorage {
        DeltaStorage {
            scheme: None,
            cloud_options: None,
            credential_renewal: None,
            store: tokio::sync::OnceCell::new(),
            e_tags: Default::default(),
        }
    }

    fn replace_file(file: &Path) {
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
        let ctx = HostCtx::default();
        let ctx_ptr = &ctx as *const HostCtx as *const c_void;
        let handle = rt
            .block_on(unsafe { get_storage(ctx_ptr, FfiStr::new(url.as_str())) })
            .into_result()
            .unwrap();
        let read = |offset| {
            rt.block_on(unsafe { storage_get_range(handle, FfiStr::new(url.as_str()), offset, 4) })
                .into_result()
        };
        assert_eq!(read(0).unwrap().bytes.as_slice(), b"0123");
        assert_eq!(read(4).unwrap().bytes.as_slice(), b"4567");
        // Another object of the same length takes its place.
        replace_file(&file);
        let err = read(4).err().unwrap();
        assert!(err.message().contains("changed while"), "{}", err.message());
        assert!(err.message().contains("x.parquet"), "{}", err.message());
        unsafe { storage_release(handle) };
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

        // `plan`: the first request makes the storage and the context keeps it.
        let plan_ctx = HostCtx::default();
        let first = get(&plan_ctx, root.as_str()).unwrap();
        let kept = plan_ctx.storage.get().unwrap().clone();
        assert!(Arc::ptr_eq(&unsafe { storage_arc(first) }.table, &kept));
        assert_eq!(read(first, 0).unwrap().bytes.as_slice(), b"0123");
        assert!(
            kept.store.get().is_some(),
            "the store is built by the first read"
        );

        // `dv_masks`: a context that starts with it hands out the same storage again.
        let dv_ctx = HostCtx {
            storage: OnceLock::from(kept.clone()),
            ..Default::default()
        };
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
            dv_ctx.io_error_kinds.kind_of(&err.message()),
            Some(std::io::ErrorKind::NotFound)
        );
        assert_eq!(plan_ctx.io_error_kinds.kind_of(&err.message()), None);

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
    fn e_tags_are_compared_per_object_and_a_missing_one_is_skipped() {
        let s = storage();
        assert!(s.check_unchanged("s3://b/k", Some("a")).is_ok());
        assert!(s.check_unchanged("s3://b/k", Some("a")).is_ok());
        assert!(s.check_unchanged("s3://b/k", None).is_ok());
        assert!(s.check_unchanged("s3://b/k", Some("b")).is_err());
        // Another object has its own.
        assert!(s.check_unchanged("s3://b/other", Some("b")).is_ok());
        assert!(s.check_unchanged("s3://b/new", None).is_ok());
        assert!(s.check_unchanged("s3://b/new", Some("c")).is_ok());
    }
}
