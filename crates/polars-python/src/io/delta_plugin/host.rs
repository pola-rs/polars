//! Host functions of `delta.v1`: storage over `PolarsObjectStore` on the Polars IO runtime.
//!
//! Reuses the Iceberg host's helpers (`iceberg_plugin::v1::host`): URL resolution, the IO task
//! and error plumbing. Each function maps to the `ObjectStore` method named in the contract.
use std::ffi::c_void;
use std::future::Future;
use std::ops::Range;
use std::sync::{Arc, LazyLock};

use futures::TryStreamExt;
use object_store::{GetOptions, ObjectStore, ObjectStoreExt};
use polars_error::PolarsResult;
use polars_io::cloud::concurrency_config::ConcurrencyStrategy;
use polars_io::cloud::{CloudOptions, CloudType, object_path_from_str};
use polars_io_ext_ffi::common::{
    FfiBuf, FfiError, FfiErrorKind, FfiFuture, FfiOption, FfiResult, FfiSlice, FfiStr, FfiVec,
    FutureExt,
};
use polars_io_ext_ffi::delta_v1::{FfiOptionPair, Host, ListEntry, RangeRead, StorageHandle};
use polars_utils::async_utils::tokio_handle_ext::AbortOnDropHandle;
use polars_utils::pl_path::{CloudScheme, PlRefPath};

use crate::io::iceberg_plugin::v1::host::{
    HostStorage, IoErrorKinds, guard_future, host_log, polars_to_ffi_err, spawn_io, str_arg,
};

/// The host functions, for one `plan` call. They keep no state besides the storage objects.
pub(super) fn host(io_error_kinds: &IoErrorKinds) -> Host {
    Host {
        // Storage objects take the error log from here.
        ctx: io_error_kinds as *const IoErrorKinds as *const c_void,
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
    options: FfiSlice<FfiOptionPair>,
) -> FfiFuture<FfiResult<StorageHandle>> {
    guard_future("get_storage", || {
        // SAFETY: `ctx` is the `IoErrorKinds` of the current `plan` call.
        let io_error_kinds = unsafe { &*(ctx as *const IoErrorKinds) }.clone();
        let storage = (|| {
            let url = str_arg(url)?;
            let pairs = (options.as_slice().iter())
                .map(|p| Ok((str_arg(p.key)?, str_arg(p.value)?)))
                .collect::<Result<Vec<_>, FfiError>>()?;
            let url = PlRefPath::new(&url);
            url.to_absolute_path().map_err(polars_to_ffi_err)?;
            let pairs = with_environment_config(url.scheme(), pairs);
            let cloud_options = (!pairs.is_empty())
                .then(|| CloudOptions::from_untyped_config(url.scheme(), pairs))
                .transpose()
                .map_err(polars_to_ffi_err)?;

            let storage = Arc::new(HostStorage {
                cloud_options,
                metadata_cache: None,
                io_error_kinds,
            });
            Ok(storage)
        })();
        // The future owns the storage until it is polled: a future dropped before that frees it
        // (`storage_release` frees the handle it hands out).
        async move {
            FfiResult::from(storage.map(|s| StorageHandle(Arc::into_raw(s) as *const c_void)))
        }
        .into_ffi()
    })
}

/// `pairs` plus the environment's settings for the scheme's cloud (`AWS_*`, `AZURE_*`,
/// `GOOGLE_*`), for those the options do not set. Polars reads them when it builds a store, but
/// its store cache is keyed on the URL's authority and the options alone: a scan after the
/// environment changed (`AWS_ENDPOINT_URL`) would get the store built for the old one. With the
/// settings among the options they are part of the key.
fn with_environment_config(
    scheme: Option<CloudScheme>,
    pairs: Vec<(String, String)>,
) -> Vec<(String, String)> {
    let prefix = match scheme.map(CloudType::from_cloud_scheme) {
        Some(CloudType::Aws) => "AWS_",
        Some(CloudType::Azure) => "AZURE_",
        Some(CloudType::Gcp) => "GOOGLE_",
        _ => return pairs,
    };
    let env = std::env::vars_os()
        .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)));
    merge_environment(prefix, env, pairs)
}

/// The `env` variables named `prefix*` with a value, lowercased as option keys and sorted (the
/// same environment makes the same key), then `pairs`: the options win when the store is built.
/// Empty values count as unset, as when the store is built; names that are no setting are
/// dropped when the options are parsed.
fn merge_environment(
    prefix: &str,
    env: impl Iterator<Item = (String, String)>,
    pairs: Vec<(String, String)>,
) -> Vec<(String, String)> {
    let mut merged = env
        .filter(|(k, v)| k.starts_with(prefix) && !v.is_empty())
        .map(|(k, v)| (k.to_ascii_lowercase(), v))
        .filter(|(k, _)| !pairs.iter().any(|(p, _)| p.eq_ignore_ascii_case(k)))
        .collect::<Vec<_>>();
    merged.sort();
    merged.extend(pairs);
    merged
}

unsafe fn storage_arc(storage: StorageHandle) -> Arc<HostStorage> {
    // SAFETY: The handle comes from `Arc::into_raw` in `get_storage` and has not been released.
    unsafe {
        Arc::increment_strong_count(storage.0 as *const HostStorage);
        Arc::from_raw(storage.0 as *const HostStorage)
    }
}

unsafe extern "C" fn storage_release(storage: StorageHandle) {
    unsafe { Arc::decrement_strong_count(storage.0 as *const HostStorage) };
}

type Resolved = crate::io::iceberg_plugin::v1::host::ResolvedLocation;

/// Resolve `url` on the IO runtime, run `f` on it and convert the error. `f` also gets the URL.
fn on_store<T: Send + 'static, Fut: Future<Output = PolarsResult<T>> + Send + 'static>(
    storage: StorageHandle,
    name: &'static str,
    url: FfiStr,
    f: impl FnOnce(Arc<HostStorage>, Resolved, String) -> Fut + Send + 'static,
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
            let loc = storage.resolve(&url).await.map_err(to_ffi_err)?;
            f(storage.clone(), loc, url).await.map_err(to_ffi_err)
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
/// runtime has a blocking pool of its own, which only these reads use.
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

/// `exec_with_rebuild_retry_on_err` without the rebuild for `NotFound`: Kernel reads optional
/// files (`_last_checkpoint`) that are normally absent, and the retry would double the request.
async fn exec_not_found_final<'s, O, Fut>(
    store: &'s polars_io::cloud::PolarsObjectStore,
    path: &object_store::path::Path,
    mut func: impl FnMut(std::borrow::Cow<'s, Arc<dyn ObjectStore>>) -> Fut,
) -> PolarsResult<O>
where
    Fut: Future<Output = object_store::Result<O>>,
{
    let out = store
        .exec_with_rebuild_retry_on_err(path, |s| {
            let fut = func(s);
            async move {
                match fut.await {
                    Err(e @ object_store::Error::NotFound { .. }) => Ok(Err(e)),
                    other => other.map(Ok),
                }
            }
        })
        .await?;
    out.map_err(|e| store.error_context(path).attach_err_info(e).into())
}

unsafe extern "C" fn storage_get(
    storage: StorageHandle,
    url: FfiStr,
) -> FfiFuture<FfiResult<FfiBuf>> {
    on_store(storage, "storage_get", url, move |_, loc, _| async move {
        let path = &loc.path;
        let bytes = exec_not_found_final(&loc.store, path, |s| async move {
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
        move |_, loc, _| async move {
            let path = &loc.path;
            let range: Range<u64> = offset..offset.saturating_add(length);
            // What `ObjectStoreExt::get_range` does, keeping the response's meta: its `size` is
            // the whole object's.
            let (bytes, size) = exec_not_found_final(&loc.store, path, |s| {
                let options = GetOptions::new().with_range(Some(range.clone()));
                async move {
                    let got = s.get_opts(path, options).await?;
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
        let meta = loc.store.head(&loc.path, ConcurrencyStrategy::BytesBased);
        Ok(meta.await?.size)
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
        let metas = loc
            .store
            .exec_with_rebuild_retry_on_err(prefix, |s| async move {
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
            polars_io_ext_ffi::common::FfiErrorKind::INVALID_ARGUMENT,
            format!("the path of {url} is not UTF-8 once decoded"),
        )
    })?;
    Ok(format!("{head}{path}"))
}

#[cfg(test)]
mod tests {
    use super::{decode_url_path, merge_environment};

    #[test]
    fn environment_settings_join_the_options() {
        let s = |k: &str, v: &str| (k.to_string(), v.to_string());
        let env = [
            s("AWS_ENDPOINT_URL", "http://env"),
            s("AWS_REGION", "us-east-1"),
            s("AWS_SESSION_TOKEN", ""),
            s("HOME", "/root"),
        ];
        let merged = merge_environment(
            "AWS_",
            env.into_iter(),
            vec![s("AWS_Region", "eu-west-1"), s("aws_allow_http", "true")],
        );
        assert_eq!(
            merged,
            [
                s("aws_endpoint_url", "http://env"),
                s("AWS_Region", "eu-west-1"),
                s("aws_allow_http", "true"),
            ]
        );
    }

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
}
