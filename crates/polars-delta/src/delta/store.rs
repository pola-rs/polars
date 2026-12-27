//! An `object_store::ObjectStore` over the host storage of `delta.v1`, for Kernel's default
//! engine. The only plugin code that does IO: each call goes to the host's storage functions (a
//! read from an offset or the end takes a `head` first), and the host applies `object_store`'s own
//! semantics. Everything that writes is not supported.
//!
//! A [`Path`] here is the *decoded* URL path (what `Path::from_url_path` gives, as Kernel builds
//! it), so the adapter percent-encodes its segments once to make the URL. A listed key is not
//! encoded, and the host never decodes it. (`Path::from(str)` would encode a name again: build
//! paths with `from_url_path`.)
use std::collections::BTreeSet;
use std::fmt;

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

use super::error::RefusedRead;
use crate::delta::host::Storage;

/// Host storage as an object store rooted at `root` (`scheme://authority/`): a [`Path`] is the
/// URL path of an object, and every call passes the absolute URL to the host.
#[derive(Clone)]
pub struct HostStore {
    storage: Storage,
    root: Url,
}

impl HostStore {
    /// `root` is any URL on the storage: only its scheme and authority are kept.
    pub fn new(storage: Storage, root: &Url) -> Self {
        let mut root = root.clone();
        root.set_path("/");
        root.set_query(None);
        root.set_fragment(None);
        Self { storage, root }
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

fn map_err(storage: &Storage, path: &Path, e: FfiError) -> object_store::Error {
    let msg = e.message();
    match e.kind() {
        FfiErrorKind::NOT_FOUND => object_store::Error::NotFound {
            path: path.to_string(),
            source: msg.into(),
        },
        FfiErrorKind::INVALID_ARGUMENT => generic(storage.record_refusal(RefusedRead::Host(msg))),
        kind => generic(format!("{}: {msg}", kind.name())),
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
        let err = |e| map_err(&self.storage, location, e);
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
            // An empty range is no host read.
            let bytes = if r.is_empty() {
                Bytes::new()
            } else {
                let buf = (self.storage)
                    .get_range(&url, r.start, r.end - r.start)
                    .await
                    .map_err(err)?
                    .0;
                bytes_of(buf)
            };
            (size, r, bytes)
        } else {
            let bytes = bytes_of(self.storage.get(&url).await.map_err(err)?);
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

    fn delete_stream(
        &self,
        _: BoxStream<'static, object_store::Result<Path>>,
    ) -> BoxStream<'static, object_store::Result<Path>> {
        stream::once(async { Err(not_supported("delete")) }).boxed()
    }

    fn list(&self, prefix: Option<&Path>) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.list_inner(prefix.cloned().unwrap_or_default(), None, false)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&Path>,
        offset: &Path,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        self.list_inner(
            prefix.cloned().unwrap_or_default(),
            Some(offset.clone()),
            true,
        )
    }

    async fn list_with_delimiter(&self, prefix: Option<&Path>) -> object_store::Result<ListResult> {
        let prefix = prefix.cloned().unwrap_or_default();
        let mut objects = vec![];
        let mut common_prefixes = BTreeSet::new();
        let mut all = self.list_inner(prefix.clone(), None, false);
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
    /// `kernel_urls`: the paths come back as Kernel's default engine needs them from
    /// `list_with_offset`, the only listing it makes. It puts a listed path into a URL as it is
    /// (`Url::set_path`, which leaves a `%` alone) and decodes that URL's path when it reads
    /// the object, so a `%` of a key must be listed as `%25`: else `t%20x` comes back as the
    /// sibling `t x`. For `file:` URLs `set_path` also turns `\` into `/`, so a `\` is listed as
    /// `%5C`: else `a\b` reads `a/b`. Nothing else uses these paths.
    fn list_inner(
        &self,
        prefix: Path,
        offset: Option<Path>,
        kernel_urls: bool,
    ) -> BoxStream<'static, object_store::Result<ObjectMeta>> {
        let this = self.clone();
        stream::once(async move {
            let after = offset.as_ref().map(|o| o.to_string());
            let entries = (this
                .storage
                .list(&this.url(&prefix), after.as_deref())
                .await)
                .map_err(|e| map_err(&this.storage, &prefix, e))?;
            let mut metas = (entries.into_iter())
                .map(|e| this.meta(e))
                .collect::<object_store::Result<Vec<_>>>()?;
            // The host lists in any order. Kernel parses versions from the file names but relies
            // on the order: it stops at the end version, groups checkpoint parts and rejects
            // unsorted commits. So the order is the key order.
            metas.sort_by(|a, b| a.location.cmp(&b.location));
            if kernel_urls {
                for m in &mut metas {
                    let key = m.location.as_ref();
                    if key.contains(['%', '\\']) {
                        let key = key.replace('%', "%25").replace('\\', "%5C");
                        m.location = Path::parse(key)?;
                    }
                }
            }
            Ok::<_, object_store::Error>(stream::iter(metas.into_iter().map(Ok)))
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
        let storage = block_on(host.host().get_storage(url.as_str())).unwrap();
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
    fn listings_are_in_key_order() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        for name in ["c", "a", "b", "a2", "B2"] {
            std::fs::write(root.join(name), name).unwrap();
        }
        let host = TestHost::reversed_listings();
        let url = Url::from_directory_path(&root).unwrap();
        let storage = block_on(host.host().get_storage(url.as_str())).unwrap();
        // The host answers in descending order; the store's order is ascending.
        let direct = block_on(storage.list(url.as_str(), None)).unwrap();
        assert!(direct.first().unwrap().path.ends_with('c'));
        let store = HostStore::new(storage, &url);
        let names: Vec<_> = block_on(
            store
                .list(Some(&base(&dir)))
                .map_ok(|m| m.location.filename().unwrap().to_string())
                .try_collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(names, ["B2", "a", "a2", "b", "c"]);
        let prefix = base(&dir);
        let after: Vec<_> = block_on(
            store
                .list_with_offset(Some(&prefix), &prefix.clone().join("a2"))
                .map_ok(|m| m.location.filename().unwrap().to_string())
                .try_collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(after, ["b", "c"]);
    }

    /// Lists `root` as Kernel's engine does, reads the listed object that `pick` selects through
    /// a URL built with `Url::set_path`, and returns its size.
    fn kernel_read(root: &std::path::Path, pick: &str) -> u64 {
        let host = TestHost::new();
        let url = Url::from_directory_path(root).unwrap();
        let storage = block_on(host.host().get_storage(url.as_str())).unwrap();
        let store = HostStore::new(storage, &url);
        let b = Path::from_filesystem_path(root).unwrap();
        let listed: Vec<_> = block_on(
            store
                .list_with_offset(Some(&b), &b.clone().join("a"))
                .try_collect::<Vec<_>>(),
        )
        .unwrap();
        let picked = listed
            .iter()
            .find(|m| m.location.as_ref().contains(pick))
            .unwrap();
        let mut kernel_url = url.clone();
        kernel_url.set_path(&format!("/{}", picked.location));
        let path = Path::from_url_path(kernel_url.path()).unwrap();
        block_on(store.get(&path)).unwrap().meta.size
    }

    #[test]
    fn kernel_urls_of_a_percent_key_read_that_object() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("t%20x"), "percent").unwrap();
        std::fs::write(root.join("t x"), "space").unwrap();
        assert_eq!(kernel_read(&root, "%"), 7);
    }

    #[cfg(unix)]
    #[test]
    fn kernel_urls_of_a_backslash_key_read_that_object() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("a\\b")).unwrap();
        std::fs::write(root.join("a\\b").join("f"), "backslash").unwrap();
        std::fs::create_dir_all(root.join("a/b")).unwrap();
        std::fs::write(root.join("a/b/f"), "slash").unwrap();
        // Listed after the offset `a`: `a/b/f` and `a\b/f`.
        assert_eq!(kernel_read(&root, "%5C"), 9);
    }

    #[test]
    fn nearby_ranges_are_one_host_read() {
        let (dir, store, host) = fixture();
        let x = base(&dir).join("a").join("x.txt");
        let got = block_on(store.get_ranges(&x, &[0..2, 4..6, 8..10])).unwrap();
        let got: Vec<_> = got.iter().map(|b| b.as_ref()).collect();
        assert_eq!(got, [&b"01"[..], b"45", b"89"]);
        assert_eq!(host.range_reads(), 1);
    }

    #[test]
    fn empty_resolved_ranges_are_no_host_read() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().canonicalize().unwrap();
        std::fs::write(root.join("empty"), "").unwrap();
        std::fs::write(root.join("x"), "0123").unwrap();
        let host = TestHost::new();
        let url = Url::from_directory_path(&root).unwrap();
        let storage = block_on(host.host().get_storage(url.as_str())).unwrap();
        let store = HostStore::new(storage, &url);
        let b = Path::from_filesystem_path(&root).unwrap();
        let empty = b.clone().join("empty");
        let opts = GetOptions::new().with_range(Some(GetRange::Suffix(3)));
        let got = block_on(store.get_opts(&empty, opts)).unwrap();
        assert!(block_on(got.bytes()).unwrap().is_empty());
        let x = b.join("x");
        let opts = GetOptions::new().with_range(Some(GetRange::Suffix(0)));
        let got = block_on(store.get_opts(&x, opts)).unwrap();
        assert!(block_on(got.bytes()).unwrap().is_empty());
        assert_eq!(host.range_reads(), 0);
        // A start at or past the end is an error.
        let opts = GetOptions::new().with_range(Some(GetRange::Offset(4)));
        assert!(block_on(store.get_opts(&x, opts)).is_err());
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
