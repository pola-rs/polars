//! Host side of the Delta I/O plugin contract (`delta.v1`).
mod plan;

use std::ffi::c_void;
use std::future::Future;
use std::sync::{Arc, LazyLock};

pub use plan::{Plan, PlanError, plan};
use polars_error::PolarsResult;
use polars_io::cloud::{CloudOptions, object_path_from_str};
use polars_io_ext_ffi::common::{
    FfiBuf, FfiError, FfiErrorKind, FfiFuture, FfiOption, FfiResult, FfiStr, FfiVec, FutureExt,
};
use polars_io_ext_ffi::delta_v1::{Host, ListEntry, RangeRead, StorageHandle};
use polars_utils::pl_path::{CloudScheme, PlRefPath};

use crate::error::storage_refusal;
use crate::ffi::spawn_on;
use crate::path::is_local;
use crate::storage::TableStorage;
use crate::{IoErrorKinds, guard_future, host_log, polars_to_ffi_err, ready, spawn_io, str_arg};

/// The storage of one Delta table, shared across plugin calls.
pub struct DeltaStorage(TableStorage);

impl DeltaStorage {
    /// Bind storage options to the table URI. The store is opened on the first read.
    pub fn new(table_url: &str, cloud_options: Option<CloudOptions>) -> Result<Self, FfiError> {
        if matches!(
            CloudScheme::from_path(table_url),
            Some(CloudScheme::Http | CloudScheme::Https)
        ) {
            return Err(FfiError::new(
                FfiErrorKind::INVALID_OPERATION,
                "Delta tables over HTTP(S) are unsupported: HTTP storage cannot list the transaction log"
                    .to_owned(),
            ));
        }
        let table_url = decode_url_path(table_url)
            .map_err(|error| FfiError::new(FfiErrorKind::INVALID_ARGUMENT, error.to_string()))?;
        TableStorage::new(&table_url, cloud_options, "delta")
            .map(TableStorage::confine_to_root)
            .map(Self)
            .map_err(polars_to_ffi_err)
    }
}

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
            ctx.storage
                .0
                .check_url(
                    &decode_url_path(&str_arg(url)?)
                        .map_err(|error| ctx.io_error_kinds.to_ffi_err(error))?,
                )
                .map_err(|error| ctx.io_error_kinds.to_ffi_err(error))?;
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

/// Decode the URL, choose the IO runtime, and convert any storage error.
fn on_store<T: Send + 'static, Fut: Future<Output = PolarsResult<T>> + Send + 'static>(
    storage: StorageHandle,
    url: FfiStr,
    f: impl FnOnce(Arc<DeltaStorage>, String) -> Fut + Send + 'static,
) -> FfiFuture<FfiResult<T>> {
    let storage = unsafe { storage_arc(storage) };
    let url = str_arg(url).and_then(|u| {
        decode_url_path(&u).map_err(|error| storage.io_error_kinds.to_ffi_err(error))
    });
    let local = url.as_ref().is_ok_and(|u| is_local(&PlRefPath::new(u)));
    let task = async move {
        let url = url?;
        f(storage.table.clone(), url)
            .await
            .map_err(|e| storage.io_error_kinds.to_ffi_err(e))
    };
    if local {
        spawn_on(LOCAL_IO.spawn(task))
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

unsafe extern "C" fn storage_get(
    storage: StorageHandle,
    url: FfiStr,
) -> FfiFuture<FfiResult<FfiBuf>> {
    guard_future("storage_get", || {
        on_store(storage, url, |table, url| async move {
            table.0.get(&url).await.map(FfiBuf::from_owner)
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
        on_store(storage, url, move |table, url| async move {
            let (bytes, size) = table
                .0
                .get_range(&url, offset..offset.saturating_add(length))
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
        on_store(storage, url, |table, url| async move {
            table.0.head(&url).await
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
            .map(|a| {
                object_path_from_str(&str_arg(a)?).map_err(|_| {
                    let storage = unsafe { storage_arc(storage) };
                    storage.io_error_kinds.to_ffi_err(storage_refusal(
                        "Delta storage list offset is not a valid object key".to_owned(),
                    ))
                })
            })
            .transpose();
        let after = match after {
            Ok(after) => after,
            Err(error) => return ready(Err(error)),
        };
        on_store(storage, prefix, move |table, prefix| async move {
            let metas = table.0.list(&prefix, after.as_ref()).await?;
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
    })
}

/// A URL names an object by its percent-encoded path; the store resolves
/// object keys, which are the decoded segments (`has space`, not `has%20space`), as
/// `object_store::path::Path::from_url_path` does.
fn decode_url_path(url: &str) -> PolarsResult<String> {
    let path_start = url.find("://").map_or(0, |i| {
        url[i + 3..].find('/').map_or(url.len(), |j| i + 3 + j)
    });
    let (head, path) = url.split_at(path_start);
    let path = crate::path::decode_path(path).map_err(|_| {
        storage_refusal("Delta storage URL path is not UTF-8 once decoded".to_owned())
    })?;
    Ok(format!("{head}{path}"))
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::path::Path as FsPath;
    use std::time::Duration;

    use polars_io_ext_ffi::common::FfiErrorKind;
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

    #[test]
    fn dropping_unpolled_get_storage_releases_the_table_reference() {
        let root = "file:///unused";
        let table = Arc::new(DeltaStorage::new(root, None).unwrap());
        let ctx = HostCtx::new(table.clone());
        let host = ctx.host();

        let future = unsafe { (host.get_storage)(host.ctx, FfiStr::new(root)) };
        assert_eq!(Arc::strong_count(&table), 3);
        drop(future);
        assert_eq!(Arc::strong_count(&table), 2);
    }

    #[test]
    fn dropping_pending_storage_future_releases_callback_state() {
        let root = "file:///unused";
        let ctx = HostCtx::new(Arc::new(DeltaStorage::new(root, None).unwrap()));
        let table = Arc::downgrade(&ctx.storage);
        let host = ctx.host();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
            .unwrap();

        rt.block_on(async {
            let handle = unsafe { (host.get_storage)(host.ctx, FfiStr::new(root)) }
                .await
                .into_result()
                .unwrap();
            let (started, wait_for_start) = tokio::sync::oneshot::channel();
            let (cancelled, wait_for_cancellation) = tokio::sync::oneshot::channel::<()>();
            let future = on_store(
                handle,
                FfiStr::new("file:///unused/object"),
                |table, _| async move {
                    let (_cancelled, _table) = (cancelled, table);
                    started.send(()).unwrap();
                    std::future::pending::<PolarsResult<()>>().await
                },
            );

            let timeout = Duration::from_secs(5);
            tokio::time::timeout(timeout, wait_for_start)
                .await
                .expect("storage work did not start")
                .unwrap();
            drop(future);
            unsafe { (host.storage_release)(handle) };
            drop(ctx);
            tokio::time::timeout(timeout, wait_for_cancellation)
                .await
                .expect("storage work was not cancelled")
                .unwrap_err();
            // The only local IO worker finishes dropping the task before running this one.
            LOCAL_IO.spawn(async {}).await.unwrap();
            assert!(table.upgrade().is_none());
        });
    }

    #[test]
    fn reads_space_and_literal_percent_sequence_as_distinct_keys() {
        let dir =
            std::env::temp_dir().join(format!("polars-delta-encoding-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a b"), b"space").unwrap();
        std::fs::write(dir.join("a%20b"), b"percent").unwrap();
        let root = format_file_uri(dir.to_str().unwrap());
        let root = root.as_str().replace('%', "%25").replace(' ', "%20");
        let ctx = HostCtx::new(Arc::new(DeltaStorage::new(&root, None).unwrap()));
        let host = ctx.host();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let handle = rt
            .block_on(unsafe { (host.get_storage)(host.ctx, FfiStr::new(&root)) })
            .into_result()
            .unwrap();

        for (encoded, expected) in [("a%20b", b"space".as_slice()), ("a%2520b", b"percent")] {
            let url = format!("{root}/{encoded}");
            let bytes = rt
                .block_on(unsafe { (host.storage_get)(handle, FfiStr::new(&url)) })
                .into_result()
                .unwrap();
            assert_eq!(bytes.as_slice(), expected);
        }

        unsafe { (host.storage_release)(handle) };
        std::fs::remove_dir_all(&dir).unwrap();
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
        let root = format_file_uri(dir.to_str().unwrap());
        let ctx = HostCtx::new(Arc::new(DeltaStorage::new(root.as_str(), None).unwrap()));
        let ctx_ptr = &ctx as *const HostCtx as *const c_void;
        let handle = rt
            .block_on(unsafe { get_storage(ctx_ptr, FfiStr::new(root.as_str())) })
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
        let whole = rt
            .block_on(unsafe { storage_get(handle, FfiStr::new(url.as_str())) })
            .into_result()
            .unwrap();
        assert_eq!(whole.as_slice(), b"abcdefgh");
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

        // Another call that starts with it hands out the same storage again.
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
        assert_eq!(err.kind(), FfiErrorKind::INVALID_ARGUMENT);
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
        let root_error = rt
            .block_on(unsafe { (host.storage_get)(handle, FfiStr::new("s3://bucket")) })
            .into_result()
            .err()
            .unwrap();
        assert_eq!(root_error.kind(), FfiErrorKind::INVALID_ARGUMENT);
        assert!(
            root_error
                .message()
                .contains("outside the Delta table root")
        );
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
        unsafe { (host.storage_release)(handle) };
    }

    #[test]
    fn confines_cloud_callbacks_to_the_table_prefix() {
        let root = "s3://bucket/t%20able/";
        let ctx = HostCtx::new(Arc::new(DeltaStorage::new(root, None).unwrap()));
        let host = ctx.host();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let get = |url| {
            rt.block_on(unsafe { (host.get_storage)(host.ctx, FfiStr::new(url)) })
                .into_result()
        };
        let handle = get(root).unwrap();
        let assert_refusal = |error: FfiError, message| {
            assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
            assert!(error.message().contains(message), "{}", error.message());
        };
        for (url, message) in [
            (
                "s3://bucket/t%20able-sibling/file",
                "outside the Delta table root",
            ),
            ("s3://bucket/outside", "outside the Delta table root"),
            (
                "s3://bucket/t%20able/%2e%2e/outside",
                "changing its object key",
            ),
        ] {
            assert_refusal(get(url).err().unwrap(), message);
            assert_refusal(
                rt.block_on(unsafe { (host.storage_get)(handle, FfiStr::new(url)) })
                    .into_result()
                    .err()
                    .unwrap(),
                message,
            );
        }
        // A storage handle can be acquired for the root, but reads must name descendants.
        let root_key = FfiStr::new(root.trim_end_matches('/'));
        for error in [
            rt.block_on(unsafe { (host.storage_get)(handle, root_key) })
                .into_result()
                .err()
                .unwrap(),
            rt.block_on(unsafe { (host.storage_get_range)(handle, root_key, 0, 1) })
                .into_result()
                .err()
                .unwrap(),
            rt.block_on(unsafe { (host.storage_head)(handle, root_key) })
                .into_result()
                .err()
                .unwrap(),
        ] {
            assert_refusal(error, "outside the Delta table root");
        }
        let child_prefix = "s3://bucket/t%20able/_delta_log/";
        let nested = get(child_prefix).unwrap();
        assert_refusal(
            rt.block_on(unsafe { (host.storage_get)(handle, FfiStr::new(child_prefix)) })
                .into_result()
                .err()
                .unwrap(),
            "changing its object key",
        );
        assert_refusal(
            get("s3://bucket/t%20able/%FF").err().unwrap(),
            "not UTF-8 once decoded",
        );
        assert_refusal(
            rt.block_on(unsafe {
                (host.storage_list)(
                    handle,
                    FfiStr::new(root),
                    Some(FfiStr::new("other/a")).into(),
                )
            })
            .into_result()
            .err()
            .unwrap(),
            "storage list offset is outside the Delta table root",
        );
        assert_refusal(
            rt.block_on(unsafe {
                (host.storage_list)(handle, FfiStr::new(root), Some(FfiStr::new("../a")).into())
            })
            .into_result()
            .err()
            .unwrap(),
            "list offset is not a valid object key",
        );
        unsafe {
            (host.storage_release)(handle);
            (host.storage_release)(nested);
        }
    }

    #[cfg(unix)]
    #[test]
    fn confines_local_callbacks_and_preserves_the_table_root_alias() {
        use std::os::unix::fs::symlink;

        let dir =
            std::env::temp_dir().join(format!("polars-delta-confined-{}", std::process::id()));
        let table = dir.join("table");
        std::fs::create_dir_all(table.join("_delta_log")).unwrap();
        std::fs::write(table.join("_delta_log/0000.json"), b"commit").unwrap();
        std::fs::write(table.join("_delta_log/0001.json#123"), b"staging").unwrap();
        std::fs::write(dir.join("outside"), b"private").unwrap();
        let alias = dir.join("alias");
        symlink("table", &alias).unwrap();
        let root = format_file_uri(alias.to_str().unwrap());
        let ctx = HostCtx::new(Arc::new(DeltaStorage::new(root.as_str(), None).unwrap()));
        let host = ctx.host();
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let handle = rt
            .block_on(unsafe { (host.get_storage)(host.ctx, FfiStr::new(root.as_str())) })
            .into_result()
            .unwrap();
        let get = |path: &str| {
            let url = format!("{root}/{path}");
            rt.block_on(unsafe { (host.storage_get)(handle, FfiStr::new(&url)) })
                .into_result()
        };
        let list = |path: &str| {
            let url = format!("{root}/{path}");
            rt.block_on(unsafe { (host.storage_list)(handle, FfiStr::new(&url), FfiOption::None) })
                .into_result()
        };

        assert_eq!(get("_delta_log/0000.json").unwrap().as_slice(), b"commit");
        let listed = list("_delta_log").unwrap();
        let [entry] = listed.as_slice() else {
            panic!("expected one log entry")
        };
        assert!(
            entry
                .path
                .as_slice()
                .ends_with(b"/alias/_delta_log/0000.json")
        );
        let canonical_log = std::fs::canonicalize(table.join("_delta_log")).unwrap();
        let canonical_uri = format_file_uri(canonical_log.to_str().unwrap());
        let canonical_key = object_store::path::Path::from_absolute_path(&canonical_log).unwrap();
        let list_after = |after: &str| {
            rt.block_on(unsafe {
                (host.storage_list)(
                    handle,
                    FfiStr::new(canonical_uri.as_str()),
                    Some(FfiStr::new(after)).into(),
                )
            })
            .into_result()
        };
        let listed = list_after(canonical_key.as_ref()).unwrap();
        assert_eq!(listed.as_slice().len(), 1);
        assert!(
            listed.as_slice()[0]
                .path
                .as_slice()
                .ends_with(b"/table/_delta_log/0000.json")
        );
        let commit = format!("{canonical_key}/0000.json");
        assert!(list_after(&commit).unwrap().as_slice().is_empty());
        assert!(
            list_after("outside")
                .err()
                .unwrap()
                .message()
                .contains("outside the Delta table root")
        );
        let missing = get("_delta_log/_last_checkpoint").err().unwrap();
        assert_eq!(missing.kind(), FfiErrorKind::NOT_FOUND);
        assert!(list("missing").unwrap().as_slice().is_empty());
        let outside = get("%2e%2e/outside").err().unwrap();
        assert!(outside.message().contains("outside the Delta table root"));
        let special = table.join("_delta_log/special");
        assert!(
            std::process::Command::new("mkfifo")
                .arg(&special)
                .status()
                .unwrap()
                .success()
        );
        // Use a directory to check direct reads: a regression opening the FIFO could hang.
        assert!(
            get("_delta_log")
                .err()
                .unwrap()
                .message()
                .contains("regular files")
        );
        assert!(
            list("_delta_log")
                .err()
                .unwrap()
                .message()
                .contains("special file")
        );
        std::fs::remove_file(special).unwrap();

        let link = table.join("_delta_log/link");
        symlink("0000.json", &link).unwrap();
        let listed = list("_delta_log").unwrap();
        let entry = listed
            .as_slice()
            .iter()
            .find(|entry| entry.path.as_slice().ends_with(b"/alias/_delta_log/link"))
            .unwrap();
        assert_eq!(entry.size, 6);
        assert_eq!(get("_delta_log/link").unwrap().as_slice(), b"commit");
        std::fs::remove_file(&link).unwrap();

        symlink(".", &link).unwrap();
        let error = list("_delta_log").err().unwrap();
        assert_eq!(error.kind(), FfiErrorKind::INVALID_ARGUMENT);
        assert!(
            error
                .message()
                .contains("only regular files through symlinks")
        );
        std::fs::remove_file(&link).unwrap();

        symlink("../../outside", &link).unwrap();
        assert!(
            get("_delta_log/link")
                .err()
                .unwrap()
                .message()
                .contains("outside the Delta table root")
        );
        assert!(
            list("_delta_log")
                .err()
                .unwrap()
                .message()
                .contains("outside the Delta table root")
        );

        unsafe { (host.storage_release)(handle) };
        std::fs::remove_dir_all(&dir).unwrap();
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
}
