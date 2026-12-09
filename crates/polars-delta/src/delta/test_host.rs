//! A `delta.v1` host for tests: storage over a local `object_store`, with futures run on the
//! test's own runtime, like the real host's IO runtime. Only `file://` URLs.
use std::ffi::c_void;
use std::sync::{Arc, Mutex, OnceLock};

use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{GetOptions, ObjectStore, ObjectStoreExt};
use polars_io_ext_ffi::common::{
    FfiBuf, FfiError, FfiErrorKind, FfiFuture, FfiOption, FfiResult, FfiSlice, FfiStr, FfiVec,
    FutureExt,
};
use polars_io_ext_ffi::delta_v1::{self, FfiOptionPair, ListEntry, RangeRead, StorageHandle};
use url::Url;

use crate::delta::host::Host;

fn runtime() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()
            .unwrap()
    })
}

/// Run `f` on the host runtime, as an FFI future.
fn spawn<T: Send + 'static>(
    f: impl Future<Output = FfiResult<T>> + Send + 'static,
) -> FfiFuture<FfiResult<T>> {
    let handle = runtime().spawn(f);
    async move { handle.await.expect("host task panicked") }.into_ffi()
}

pub struct TestHost {
    vtable: delta_v1::Host,
    /// Messages of `log` (`ctx` points into it).
    #[allow(dead_code)]
    messages: Arc<Mutex<Vec<String>>>,
}

pub type Store = Arc<dyn ObjectStore>;

fn store_of(h: StorageHandle) -> Store {
    unsafe { (*(h.0 as *const Store)).clone() }
}

fn path_of(url: &str) -> Result<Path, FfiError> {
    let url = Url::parse(url)
        .map_err(|e| FfiError::new(FfiErrorKind::INVALID_ARGUMENT, e.to_string()))?;
    Path::from_url_path(url.path())
        .map_err(|e| FfiError::new(FfiErrorKind::INVALID_ARGUMENT, e.to_string()))
}

fn convert(e: object_store::Error) -> FfiError {
    let kind = match e {
        object_store::Error::NotFound { .. } => FfiErrorKind::NOT_FOUND,
        _ => FfiErrorKind::IO,
    };
    FfiError::new(kind, e.to_string())
}

unsafe extern "C" fn get_storage(
    _ctx: *const c_void,
    url: FfiStr,
    _options: FfiSlice<FfiOptionPair>,
) -> FfiFuture<FfiResult<StorageHandle>> {
    let url = url.as_str().unwrap().to_owned();
    spawn(async move {
        if !url.starts_with("file://") {
            return FfiResult::Err(FfiError::new(FfiErrorKind::NOT_IMPLEMENTED, url));
        }
        let store: Store = Arc::new(LocalFileSystem::new());
        FfiResult::Ok(StorageHandle(
            Box::into_raw(Box::new(store)) as *const c_void
        ))
    })
}

unsafe extern "C" fn storage_get(s: StorageHandle, url: FfiStr) -> FfiFuture<FfiResult<FfiBuf>> {
    let (store, url) = (store_of(s), url.as_str().unwrap().to_owned());
    spawn(async move {
        let r = async {
            store
                .get(&path_of(&url)?)
                .await
                .map_err(convert)?
                .bytes()
                .await
                .map_err(convert)
        };
        r.await.map(FfiBuf::from_owner).into()
    })
}

unsafe extern "C" fn storage_get_range(
    s: StorageHandle,
    url: FfiStr,
    offset: u64,
    length: u64,
) -> FfiFuture<FfiResult<RangeRead>> {
    let (store, url) = (store_of(s), url.as_str().unwrap().to_owned());
    spawn(async move {
        let r = async {
            let opts = GetOptions::new().with_range(Some(offset..offset + length));
            let got = store
                .get_opts(&path_of(&url)?, opts)
                .await
                .map_err(convert)?;
            let size = got.meta.size;
            let bytes = got.bytes().await.map_err(convert)?;
            Ok(RangeRead {
                bytes: FfiBuf::from_owner(bytes),
                size,
            })
        };
        r.await.into()
    })
}

unsafe extern "C" fn storage_head(s: StorageHandle, url: FfiStr) -> FfiFuture<FfiResult<u64>> {
    let (store, url) = (store_of(s), url.as_str().unwrap().to_owned());
    spawn(async move {
        let r = async { Ok(store.head(&path_of(&url)?).await.map_err(convert)?.size) };
        r.await.into()
    })
}

unsafe extern "C" fn storage_list(
    s: StorageHandle,
    prefix: FfiStr,
    after: FfiOption<FfiStr>,
) -> FfiFuture<FfiResult<FfiVec<ListEntry>>> {
    use futures::TryStreamExt;
    let store = store_of(s);
    let prefix = prefix.as_str().unwrap().to_owned();
    let after = after.into_option().map(|a| a.as_str().unwrap().to_owned());
    spawn(async move {
        let r = async {
            let prefix = path_of(&prefix)?;
            let stream = match &after {
                Some(a) => store.list_with_offset(
                    Some(&prefix),
                    &Path::parse(a).map_err(|e| {
                        FfiError::new(FfiErrorKind::INVALID_ARGUMENT, e.to_string())
                    })?,
                ),
                None => store.list(Some(&prefix)),
            };
            let metas: Vec<_> = stream.try_collect().await.map_err(convert)?;
            Ok(FfiVec::from_vec(
                (metas.into_iter())
                    .map(|m| ListEntry {
                        path: FfiBuf::from_string(m.location.to_string()),
                        size: m.size,
                        last_modified_ms: m.last_modified.timestamp_millis(),
                    })
                    .collect(),
            ))
        };
        r.await.into()
    })
}

unsafe extern "C" fn storage_release(s: StorageHandle) {
    drop(unsafe { Box::from_raw(s.0 as *mut Store) });
}

unsafe extern "C" fn log(ctx: *const c_void, msg: FfiStr) {
    let messages = unsafe { &*(ctx as *const Mutex<Vec<String>>) };
    messages
        .lock()
        .unwrap()
        .push(msg.as_str().unwrap().to_owned());
}

impl TestHost {
    /// Boxed: the plugin keeps pointers into the vtable.
    pub fn new() -> Box<Self> {
        let messages = Arc::new(Mutex::new(vec![]));
        let vtable = delta_v1::Host {
            ctx: Arc::as_ptr(&messages) as *const c_void,
            get_storage,
            storage_get,
            storage_get_range,
            storage_head,
            storage_list,
            storage_release,
            log,
        };
        Box::new(Self { vtable, messages })
    }

    /// The host as the plugin sees it; valid while `self` lives.
    pub fn host(&self) -> Host<'_> {
        unsafe { Host::from_raw(&self.vtable).unwrap() }
    }

    pub fn raw(&self) -> *const delta_v1::Host {
        &self.vtable
    }
}
