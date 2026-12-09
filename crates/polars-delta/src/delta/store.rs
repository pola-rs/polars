//! An `object_store::ObjectStore` over the host storage of `delta.v1`, for Kernel's default
//! engine. The only plugin code that does IO: each call maps 1:1 to a host storage function, and
//! the host applies `object_store`'s own semantics. Everything that writes is not supported.
//!
//! A [`Path`] here is the *decoded* URL path (what `Path::from_url_path` gives, as Kernel builds
//! it), so the adapter percent-encodes its segments once to make the URL and decodes a listed URL
//! once. (`Path::from(str)` would encode a name again: build paths with `from_url_path`.)
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use bytes::Bytes;
use chrono::{DateTime, Utc};
use futures::stream::{self, BoxStream};
use futures::{StreamExt, TryStreamExt};
use object_store::path::Path;
use object_store::{
    CopyOptions, GetOptions, GetRange, GetResult, GetResultPayload, ListResult, MultipartUpload,
    ObjectMeta, ObjectStore, PutMultipartOptions, PutOptions, PutPayload, PutResult,
};
use polars_io_ext_ffi::common::{FfiError, FfiErrorKind};
use url::Url;

use crate::delta::host::Storage;

/// What reading a whole object gave, kept for the life of the cache: a failed read is not
/// retried by every descriptor that names the object.
type CachedRead = Result<Bytes, (FfiErrorKind, String)>;

/// Whole objects read through a caching [`HostStore`], with what was read (for the verbose log).
#[derive(Default)]
pub struct ObjectCache {
    // One slot per object, so concurrent readers of one object wait for the first read.
    objects: Mutex<BTreeMap<String, Arc<futures::lock::Mutex<Option<CachedRead>>>>>,
    reads: AtomicU64,
    bytes: AtomicU64,
    read_ns: AtomicU64,
}

impl ObjectCache {
    /// `(objects read, bytes read, summed wall time of the reads in ms)`.
    #[allow(dead_code, reason = "the contract export calls it")]
    pub fn stats(&self) -> (u64, u64, f64) {
        (
            self.reads.load(Ordering::Relaxed),
            self.bytes.load(Ordering::Relaxed),
            self.read_ns.load(Ordering::Relaxed) as f64 / 1e6,
        )
    }
}

/// Host storage as an object store rooted at `root` (`scheme://authority/`): a [`Path`] is the
/// URL path of an object, and every call passes the absolute URL to the host.
#[derive(Clone)]
pub struct HostStore {
    storage: Storage,
    root: Url,
    /// Whole objects already read, if this store caches them (see [`HostStore::caching`]).
    cache: Option<Arc<ObjectCache>>,
}

impl HostStore {
    /// `root` is any URL on the storage: only its scheme and authority are kept.
    pub fn new(storage: Storage, root: &Url) -> Self {
        let mut root = root.clone();
        root.set_path("/");
        root.set_query(None);
        root.set_fragment(None);
        Self {
            storage,
            root,
            cache: None,
        }
    }

    /// This store, reading each whole object once: later reads of it share the bytes. For
    /// deletion vectors, which Kernel reads whole once per file that has one, however many
    /// files share the DV file.
    #[allow(dead_code, reason = "the contract export calls it")]
    pub fn caching(&self) -> Self {
        Self {
            cache: Some(Arc::default()),
            ..self.clone()
        }
    }

    #[allow(dead_code, reason = "the contract export calls it")]
    pub fn cache(&self) -> Option<Arc<ObjectCache>> {
        self.cache.clone()
    }

    /// Absolute URL of `path`; segments are percent-encoded (the host decodes once).
    fn url(&self, path: &Path) -> String {
        let mut url = self.root.clone();
        if let Ok(mut segments) = url.path_segments_mut() {
            segments.clear().extend(path.parts());
        }
        url.into()
    }

    /// The path of a listed key (an `ObjectMeta.location` of the host's store, passed through).
    fn path_of(&self, key: &str) -> object_store::Result<Path> {
        Ok(Path::parse(key)?)
    }

    fn meta(&self, e: crate::delta::host::ListEntryRef) -> object_store::Result<ObjectMeta> {
        Ok(ObjectMeta {
            location: self.path_of(&e.path)?,
            last_modified: DateTime::<Utc>::from_timestamp_millis(e.last_modified_ms)
                .unwrap_or_default(),
            size: e.size,
            e_tag: None,
            version: None,
        })
    }
}

impl fmt::Debug for HostStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HostStore({})", self.root)
    }
}

impl fmt::Display for HostStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HostStore({})", self.root)
    }
}

fn generic(msg: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> object_store::Error {
    object_store::Error::Generic {
        store: "host",
        source: msg.into(),
    }
}

fn not_supported(op: &str) -> object_store::Error {
    object_store::Error::NotSupported {
        source: format!("the host storage is read-only: {op}").into(),
    }
}

fn map_err(path: &Path, e: FfiError) -> object_store::Error {
    let msg = e.message();
    if e.kind() == FfiErrorKind::NOT_FOUND {
        object_store::Error::NotFound {
            path: path.to_string(),
            source: msg.into(),
        }
    } else {
        generic(format!("{}: {msg}", e.kind().name()))
    }
}

fn bytes_of(buf: polars_io_ext_ffi::common::FfiBuf) -> Bytes {
    Bytes::from_owner(buf)
}

#[async_trait]
impl ObjectStore for HostStore {
    async fn put_opts(
        &self,
        _: &Path,
        _: PutPayload,
        _: PutOptions,
    ) -> object_store::Result<PutResult> {
        Err(not_supported("put"))
    }

    async fn put_multipart_opts(
        &self,
        _: &Path,
        _: PutMultipartOptions,
    ) -> object_store::Result<Box<dyn MultipartUpload>> {
        Err(not_supported("multipart upload"))
    }

    async fn get_opts(
        &self,
        location: &Path,
        options: GetOptions,
    ) -> object_store::Result<GetResult> {
        if options.if_match.is_some()
            || options.if_none_match.is_some()
            || options.if_modified_since.is_some()
            || options.if_unmodified_since.is_some()
            || options.version.is_some()
        {
            return Err(object_store::Error::NotSupported {
                source: "conditional and versioned reads".into(),
            });
        }
        let url = self.url(location);
        let err = |e| map_err(location, e);
        let meta = |size| ObjectMeta {
            location: location.clone(),
            last_modified: DateTime::<Utc>::default(),
            size,
            e_tag: None,
            version: None,
        };
        let (size, range, bytes) = if options.head {
            let size = self.storage.head(&url).await.map_err(err)?;
            (size, 0..0, Bytes::new())
        } else if let Some(GetRange::Bounded(r)) = options.range {
            // One request: the host's range read clamps an end past the object's, and returns
            // the whole object's size with the bytes.
            let len = r.end.saturating_sub(r.start);
            let (buf, size) = self
                .storage
                .get_range(&url, r.start, len)
                .await
                .map_err(err)?;
            let end = r.start + buf.len() as u64;
            (size, r.start..end, bytes_of(buf))
        } else if let Some(range) = options.range {
            // The size is needed to resolve an open-ended or suffix range (and for the meta).
            let size = self.storage.head(&url).await.map_err(err)?;
            let r = range
                .as_range(size)
                .map_err(|e| object_store::Error::Generic {
                    store: "host",
                    source: Box::new(e),
                })?;
            let buf = self
                .storage
                .get_range(&url, r.start, r.end - r.start)
                .await
                .map_err(err)?
                .0;
            (size, r, bytes_of(buf))
        } else {
            let bytes = match &self.cache {
                Some(c) => {
                    let slot = c
                        .objects
                        .lock()
                        .unwrap()
                        .entry(url.clone())
                        .or_default()
                        .clone();
                    let mut slot = slot.lock().await;
                    let read = match &*slot {
                        Some(read) => read.clone(),
                        None => {
                            let t = std::time::Instant::now();
                            let read = match self.storage.get(&url).await {
                                Ok(buf) => {
                                    let bytes = bytes_of(buf);
                                    c.reads.fetch_add(1, Ordering::Relaxed);
                                    c.bytes.fetch_add(bytes.len() as u64, Ordering::Relaxed);
                                    c.read_ns.fetch_add(
                                        t.elapsed().as_nanos() as u64,
                                        Ordering::Relaxed,
                                    );
                                    Ok(bytes)
                                },
                                Err(e) => Err((e.kind(), e.message())),
                            };
                            *slot = Some(read.clone());
                            read
                        },
                    };
                    read.map_err(|(kind, msg)| err(FfiError::new(kind, msg)))?
                },
                None => bytes_of(self.storage.get(&url).await.map_err(err)?),
            };
            let n = bytes.len() as u64;
            (n, 0..n, bytes)
        };
        Ok(GetResult {
            payload: GetResultPayload::Stream(stream::once(async move { Ok(bytes) }).boxed()),
            meta: meta(size),
            range,
            attributes: Default::default(),
            extensions: Default::default(),
        })
    }

    async fn get_ranges(
        &self,
        location: &Path,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<Bytes>> {
        let url = self.url(location);
        futures::future::try_join_all(ranges.iter().map(|r| async {
            let (buf, _) = (self
                .storage
                .get_range(&url, r.start, r.end.saturating_sub(r.start))
                .await)
                .map_err(|e| map_err(location, e))?;
            Ok(bytes_of(buf))
        }))
        .await
    }

    fn delete_stream(
        &self,
        _: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        stream::once(async { Err(not_supported("delete")) }).boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.list_inner(prefix.cloned().unwrap_or_default(), None)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.list_inner(prefix.cloned().unwrap_or_default(), Some(offset.clone()))
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        let prefix = prefix.cloned().unwrap_or_default();
        let mut objects = vec![];
        let mut common_prefixes = BTreeSet::new();
        let mut all = self.list_inner(prefix.clone(), None);
        while let Some(meta) = all.try_next().await? {
            let Some(mut rest) = meta.location.prefix_match(&prefix) else {
                continue;
            };
            let dir = match (rest.next(), rest.next()) {
                (Some(dir), Some(_)) => Some(prefix.clone().join(dir)),
                _ => None,
            };
            drop(rest);
            match dir {
                Some(dir) => {
                    common_prefixes.insert(dir);
                },
                None => objects.push(meta),
            }
        }
        Ok(ListResult {
            common_prefixes: common_prefixes.into_iter().collect(),
            objects,
            extensions: Default::default(),
        })
    }

    async fn copy_opts(&self, _: &Path, _: &Path, _: CopyOptions) -> object_store::Result<()> {
        Err(not_supported("copy"))
    }
}

impl HostStore {
    fn list_inner(
        &self,
        prefix: Path,
        offset: Option<Path>,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let this = self.clone();
        stream::once(async move {
            let after = offset.as_ref().map(|o| o.to_string());
            let entries = (this
                .storage
                .list(&this.url(&prefix), after.as_deref())
                .await)
                .map_err(|e| map_err(&prefix, e))?;
            Ok::<_, object_store::Error>(stream::iter(
                entries.into_iter().map(move |e| this.meta(e)),
            ))
        })
        .try_flatten()
        .boxed()
    }
}

#[cfg(test)]
mod tests {
    use futures::executor::block_on;
    use object_store::ObjectStoreExt;

    use super::*;
    use crate::delta::test_host::TestHost;

    /// A folder with `a/x.txt`, `a/sub/y.txt`, `b.txt` and an escaped name.
    fn fixture() -> (tempfile::TempDir, HostStore, Box<TestHost>) {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        for (name, content) in [
            ("a/x.txt", "0123456789"),
            ("a/sub/y.txt", "yy"),
            ("b.txt", "b"),
            ("sp ace%25/c d.txt", "c"),
        ] {
            let p = root.join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(p, content).unwrap();
        }
        let host = TestHost::new();
        let url = Url::from_directory_path(&root).unwrap();
        let storage = block_on(host.host().get_storage(url.as_str(), &[])).unwrap();
        let store = HostStore::new(storage, &url);
        (dir, store, host)
    }

    fn base(dir: &tempfile::TempDir) -> Path {
        Path::from_filesystem_path(dir.path().canonicalize().unwrap()).unwrap()
    }

    #[test]
    fn reads_and_lists_like_object_store() {
        let (dir, store, _host) = fixture();
        let b = base(&dir);
        let x = b.clone().join("a").join("x.txt");

        assert_eq!(block_on(store.get(&x)).unwrap().meta.size, 10);
        assert_eq!(block_on(store.head(&x)).unwrap().size, 10);
        assert_eq!(
            block_on(store.get_range(&x, 2..5)).unwrap().as_ref(),
            b"234"
        );
        // A bounded get has its range and, separately, the whole object's size.
        let opts = GetOptions::new().with_range(Some(GetRange::Bounded(2..5)));
        let got = block_on(store.get_opts(&x, opts)).unwrap();
        assert_eq!((got.range.clone(), got.meta.size), (2..5, 10));
        assert_eq!(block_on(got.bytes()).unwrap().as_ref(), b"234");
        let opts = GetOptions::new().with_range(Some(GetRange::Bounded(8..20)));
        let got = block_on(store.get_opts(&x, opts)).unwrap();
        assert_eq!((got.range.clone(), got.meta.size), (8..10, 10));
        // Out of range, as object_store's local store: a start past the end errors, an end
        // past it clamps.
        assert_eq!(
            block_on(store.get_range(&x, 8..20)).unwrap().as_ref(),
            b"89"
        );
        let opts = GetOptions::new().with_range(Some(GetRange::Suffix(3)));
        assert_eq!(
            block_on(block_on(store.get_opts(&x, opts)).unwrap().bytes())
                .unwrap()
                .as_ref(),
            b"789"
        );
        assert!(block_on(store.get_range(&x, 10..12)).is_err());
        let missing = b.clone().join("nope.txt");
        assert!(matches!(
            block_on(store.get(&missing)),
            Err(object_store::Error::NotFound { .. })
        ));

        // Recursive, any order; a missing prefix is empty.
        let mut names: Vec<_> = block_on(
            store
                .list(Some(&b.clone().join("a")))
                .try_collect::<Vec<_>>(),
        )
        .unwrap()
        .into_iter()
        .map(|m| m.location.to_string())
        .collect();
        names.sort();
        assert_eq!(names.len(), 2);
        assert!(names[0].ends_with("a/sub/y.txt") && names[1].ends_with("a/x.txt"));
        let none: Vec<_> = block_on(
            store
                .list(Some(&b.clone().join("zzz")))
                .try_collect::<Vec<_>>(),
        )
        .unwrap();
        assert!(none.is_empty());

        // The offset is exclusive.
        let after: Vec<_> = block_on(
            store
                .list_with_offset(
                    Some(&b.clone().join("a")),
                    &b.clone().join("a").join("sub").join("y.txt"),
                )
                .try_collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(after.len(), 1);
        assert!(after[0].location.to_string().ends_with("a/x.txt"));

        // Escaped names round-trip.
        let escaped = block_on(
            store
                .list(Some(
                    &Path::from_url_path(format!("{b}/sp%20ace%2525")).unwrap(),
                ))
                .try_collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(escaped.len(), 1);
        assert_eq!(
            block_on(store.get(&escaped[0].location)).unwrap().meta.size,
            1
        );

        let top = block_on(store.list_with_delimiter(Some(&b))).unwrap();
        assert_eq!(top.objects.len(), 1);
        assert_eq!(top.common_prefixes.len(), 2);
    }

    #[test]
    fn a_failed_read_is_cached() {
        let (dir, store, _host) = fixture();
        let store = store.caching();
        let missing = base(&dir).join("nope.txt");
        for _ in 0..2 {
            assert!(matches!(
                block_on(store.get(&missing)),
                Err(object_store::Error::NotFound { .. })
            ));
        }
        let cache = store.cache().unwrap();
        let slots: Vec<_> = cache.objects.lock().unwrap().values().cloned().collect();
        assert_eq!(slots.len(), 1);
        let slot = block_on(slots[0].lock());
        assert!(matches!(&*slot, Some(Err((k, _))) if *k == FfiErrorKind::NOT_FOUND));
        // A read that works is cached too, and does not touch the failed one.
        let x = base(&dir).join("a").join("x.txt");
        assert_eq!(block_on(store.get(&x)).unwrap().meta.size, 10);
        assert_eq!(cache.objects.lock().unwrap().len(), 2);
    }

    #[test]
    fn writes_are_not_supported() {
        let (dir, store, _host) = fixture();
        let p = base(&dir).join("new.txt");
        assert!(matches!(
            block_on(store.put(&p, "x".into())),
            Err(object_store::Error::NotSupported { .. })
        ));
        assert!(matches!(
            block_on(store.delete(&p)),
            Err(object_store::Error::NotSupported { .. })
        ));
        assert!(matches!(
            block_on(store.copy(&p, &p)),
            Err(object_store::Error::NotSupported { .. })
        ));
        assert!(matches!(
            block_on(store.put_multipart(&p)),
            Err(object_store::Error::NotSupported { .. })
        ));
    }
}
