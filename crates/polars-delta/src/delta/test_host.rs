//! A `delta.v1` host for tests: storage over a local `object_store`, with futures run on the
//! test's own runtime, like the real host's IO runtime. Only `file://` URLs.
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use object_store::local::LocalFileSystem;
use object_store::path::Path;
use object_store::{GetOptions, ObjectStore, ObjectStoreExt};
use polars_io_ext_ffi::common::{
    FfiBuf, FfiError, FfiErrorKind, FfiFuture, FfiOption, FfiResult, FfiStr, FfiVec, FutureExt,
};
use polars_io_ext_ffi::delta_v1::{self, ListEntry, RangeRead, StorageHandle};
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
    /// What `ctx` points to.
    state: Arc<State>,
}

/// The host's state: the messages of `log`, whether its listings come back in reverse order, and
/// how many storage handles `get_storage` gave out and `storage_release` took back.
struct State {
    messages: Mutex<Vec<String>>,
    reverse_listings: bool,
    /// `(given, released)`.
    handles: Mutex<(usize, usize)>,
    /// How many `storage_get_range` calls were made.
    range_reads: AtomicUsize,
    listings: AtomicUsize,
    listing_limit: usize,
}

pub type Store = Arc<dyn ObjectStore>;

/// A storage handle: the store, and whether `storage_list` reverses its entries.
struct Storage {
    store: Store,
    reverse_listings: bool,
    state: Arc<State>,
}

fn storage_of(h: StorageHandle) -> &'static Storage {
    unsafe { &*(h.0 as *const Storage) }
}

fn store_of(h: StorageHandle) -> Store {
    storage_of(h).store.clone()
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
    ctx: *const c_void,
    url: FfiStr,
) -> FfiFuture<FfiResult<StorageHandle>> {
    let url = url.as_str().unwrap().to_owned();
    // SAFETY: `ctx` is the `State` of a live `TestHost`, held by an `Arc`.
    let state = unsafe {
        Arc::increment_strong_count(ctx as *const State);
        Arc::from_raw(ctx as *const State)
    };
    let reverse_listings = state.reverse_listings;
    spawn(async move {
        if !url.starts_with("file://") {
            return FfiResult::Err(FfiError::new(FfiErrorKind::NOT_IMPLEMENTED, url));
        }
        let storage = Storage {
            store: Arc::new(LocalFileSystem::new()),
            reverse_listings,
            state: state.clone(),
        };
        state.handles.lock().unwrap().0 += 1;
        FfiResult::Ok(StorageHandle(
            Box::into_raw(Box::new(storage)) as *const c_void
        ))
    })
}

pub(super) unsafe extern "C" fn storage_get(
    s: StorageHandle,
    url: FfiStr,
) -> FfiFuture<FfiResult<FfiBuf>> {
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
    storage_of(s)
        .state
        .range_reads
        .fetch_add(1, Ordering::Relaxed);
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
    let storage = storage_of(s);
    let n = storage.state.listings.fetch_add(1, Ordering::Relaxed);
    if n >= storage.state.listing_limit {
        return std::future::ready(FfiResult::Err(FfiError::new(
            FfiErrorKind::IO,
            "test listing budget exceeded",
        )))
        .into_ffi();
    }
    let (store, reverse) = (storage.store.clone(), storage.reverse_listings);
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
            let mut metas: Vec<_> = stream.try_collect().await.map_err(convert)?;
            if reverse {
                metas.sort_by(|a, b| b.location.cmp(&a.location));
            }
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
    let storage = unsafe { Box::from_raw(s.0 as *mut Storage) };
    let state = storage.state.clone();
    drop(storage);
    state.handles.lock().unwrap().1 += 1;
}

unsafe extern "C" fn log(ctx: *const c_void, msg: FfiStr) {
    let state = unsafe { &*(ctx as *const State) };
    state
        .messages
        .lock()
        .unwrap()
        .push(msg.as_str().unwrap().to_owned());
}

impl TestHost {
    /// Boxed: the plugin keeps pointers into the vtable.
    pub fn new() -> Box<Self> {
        Self::with_listing_options(false, usize::MAX)
    }

    /// A host whose listings come back in descending key order, which the contract allows.
    pub fn reversed_listings() -> Box<Self> {
        Self::with_listing_options(true, usize::MAX)
    }

    pub fn with_listing_limit(listing_limit: usize) -> Box<Self> {
        Self::with_listing_options(false, listing_limit)
    }

    fn with_listing_options(reverse_listings: bool, listing_limit: usize) -> Box<Self> {
        let state = Arc::new(State {
            messages: Mutex::new(vec![]),
            reverse_listings,
            handles: Mutex::new((0, 0)),
            range_reads: AtomicUsize::new(0),
            listings: AtomicUsize::new(0),
            listing_limit,
        });
        let vtable = delta_v1::Host {
            ctx: Arc::as_ptr(&state) as *const c_void,
            get_storage,
            storage_get,
            storage_get_range,
            storage_head,
            storage_list,
            storage_release,
            log,
        };
        Box::new(Self { vtable, state })
    }

    pub fn vtable(&self) -> delta_v1::Host {
        self.vtable
    }

    /// The host as the plugin sees it; valid while `self` lives.
    pub fn host(&self) -> Host<'_> {
        unsafe { Host::from_raw(&self.vtable).unwrap() }
    }

    pub fn listings(&self) -> usize {
        self.state.listings.load(Ordering::Relaxed)
    }

    /// The range reads made so far.
    pub fn range_reads(&self) -> usize {
        self.state.range_reads.load(Ordering::Relaxed)
    }

    /// The storage handles `(given, released)` so far.
    pub fn handles(&self) -> (usize, usize) {
        *self.state.handles.lock().unwrap()
    }
}
