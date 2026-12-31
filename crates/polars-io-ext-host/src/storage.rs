//! Table-bound object storage with a pinned store and range-read consistency checks.
use std::future::Future;
use std::ops::Range;
use std::sync::{Arc, Mutex};

use bytes::Bytes;
use futures::TryStreamExt;
#[cfg(feature = "delta")]
use object_store::GetRange;
use object_store::path::Path;
use object_store::{GetOptions, GetResult, ObjectMeta, ObjectStore, ObjectStoreExt};
#[cfg(feature = "delta")]
use polars_error::to_compute_err;
use polars_error::{PolarsError, PolarsResult, polars_bail};
use polars_io::cloud::{CloudLocation, CloudOptions, PolarsObjectStore, build_object_store};
use polars_utils::aliases::PlHashMap;
use polars_utils::pl_path::{CloudScheme, PlRefPath};
#[cfg(feature = "delta")]
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::object_path;
use crate::path::is_local;

#[cfg(feature = "delta")]
mod confinement;

/// The storage of one table, shared across plugin calls.
///
/// All URL arguments use decoded local paths and object keys. HTTP paths keep their URL
/// encoding because Polars sends them to the origin as URL paths.
pub struct TableStorage {
    table_url: PlRefPath,
    cloud_options: Option<CloudOptions>,
    store: tokio::sync::OnceCell<Arc<StableStore>>,
    e_tags: Mutex<EntityTags>,
    error_store_name: &'static str,
    #[cfg(feature = "delta")]
    confined: bool,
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

pub(crate) struct Resolved {
    store: Arc<StableStore>,
    pub(crate) path: Path,
    canonicalized_url: Option<PlRefPath>,
}

#[cfg(feature = "delta")]
#[derive(Debug)]
pub(crate) struct BufferedObject {
    pub(crate) bytes: Bytes,
    _permit: Option<OwnedSemaphorePermit>,
}

impl TableStorage {
    /// Bind storage options to the host's table URI. The store is opened on the first read.
    pub fn new(
        table_url: &str,
        cloud_options: Option<CloudOptions>,
        error_store_name: &'static str,
    ) -> PolarsResult<Self> {
        let table_url = PlRefPath::new(table_url);
        let table_url = table_url.to_absolute_path()?;
        Ok(Self {
            table_url: with_bucket_separator(table_url.into_owned()),
            cloud_options,
            store: tokio::sync::OnceCell::new(),
            e_tags: Default::default(),
            error_store_name,
            #[cfg(feature = "delta")]
            confined: false,
        })
    }

    #[cfg(feature = "delta")]
    pub(crate) fn confine_to_root(mut self) -> Self {
        self.confined = true;
        self
    }

    #[cfg(feature = "delta")]
    pub(crate) fn table_url(&self) -> &str {
        self.table_url.as_str()
    }

    /// Compare responses for the same key to detect object replacement.
    fn check_unchanged<'a>(
        &self,
        path: &Path,
        canonicalized_urls: impl IntoIterator<Item = &'a PlRefPath> + Clone,
        e_tag: Option<&str>,
    ) -> object_store::Result<()> {
        let Some(e_tag) = e_tag else { return Ok(()) };
        let mut tags = self.e_tags.lock().unwrap();
        let changed_url = canonicalized_urls.clone().into_iter().find(|&url| {
            tags.canonicalized_urls
                .get(url)
                .is_some_and(|known| known != e_tag)
        });
        let for_key = tags.per_key.get(path);
        if for_key.is_some_and(|known| known != e_tag) || changed_url.is_some() {
            let name = changed_url.map_or(path.as_ref(), PlRefPath::as_str);
            return Err(object_store::Error::Generic {
                store: self.error_store_name,
                source: format!("{name} changed while it was being read").into(),
            });
        }
        if for_key.is_none() {
            tags.per_key.insert(path.clone(), e_tag.to_owned());
        }
        for url in canonicalized_urls {
            if !tags.canonicalized_urls.contains_key(url) {
                tags.canonicalized_urls
                    .insert(url.clone(), e_tag.to_owned());
            }
        }
        Ok(())
    }

    fn check_location(&self, url: &PlRefPath) -> PolarsResult<()> {
        let authority = &url.as_str()[..url.authority_end_position()];
        let table_authority = &self.table_url.as_str()[..self.table_url.authority_end_position()];
        if authority != table_authority {
            #[cfg(feature = "delta")]
            if self.confined {
                return Err(crate::error::storage_refusal(
                    "storage URL's scheme or authority differs from the Delta table's".to_owned(),
                ));
            }
            polars_bail!(ComputeError: "storage requested for {url}, whose scheme or authority differs from the table's");
        }
        Ok(())
    }

    /// Check a storage request before opening a store.
    pub fn check_url(&self, url: &str) -> PolarsResult<()> {
        let url = PlRefPath::new(url);
        let url = url.to_absolute_path()?;
        self.check_location(&url)?;
        #[cfg(feature = "delta")]
        if self.confined {
            if is_local(&url) {
                // The table may not exist. Its first read will report that as NOT_FOUND.
                if self.table_url.as_str().trim_end_matches('/')
                    != url.as_str().trim_end_matches('/')
                {
                    confinement::check_local_url(&self.table_url, &url)?;
                }
            } else {
                confinement::check_cloud_path(&self.table_url, &url, true)?;
            }
        }
        Ok(())
    }

    /// Validate a Delta vector's location without reading the object or opening a store.
    #[cfg(feature = "delta")]
    pub(crate) fn check_object_url(&self, url: &str) -> PolarsResult<()> {
        let url = PlRefPath::new(url);
        let url = url.to_absolute_path()?;
        self.check_location(&url)?;
        if !is_local(&url) {
            return confinement::check_cloud_path(&self.table_url, &url, false);
        }
        match confinement::local_file_key(&self.table_url, &url) {
            // A missing vector only matters if collection later selects the file.
            Err(PolarsError::IO { error, .. }) if error.kind() == std::io::ErrorKind::NotFound => {
                Ok(())
            },
            result => result.map(drop),
        }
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
        let is_local = is_local(&url);
        #[cfg(feature = "delta")]
        if self.confined && !is_local {
            confinement::check_cloud_path(&self.table_url, &url, is_list)?;
        }
        let CloudLocation { prefix, .. } = CloudLocation::new(url.clone(), false)?;
        let is_http = matches!(url.scheme(), Some(CloudScheme::Http | CloudScheme::Https));
        // On an HTTP origin the empty key addresses the root. CloudLocation also returns an
        // empty prefix for URLs that need their own store. Reject those instead of reading root.
        if is_http
            && prefix.is_empty()
            && !matches!(&url.as_str()[url.authority_end_position()..], "" | "/")
        {
            polars_bail!(ComputeError: "storage URL cannot be addressed on the table's HTTP origin: {url}");
        }
        let canonicalizes_local =
            cfg!(unix) && is_local && prefix.split('/').any(|part| part == "..");
        #[cfg(feature = "delta")]
        let canonicalizes_local = canonicalizes_local || (is_local && self.confined);
        #[cfg(feature = "delta")]
        let confined_path =
            (self.confined && is_local).then(|| confinement::local_file_key(&self.table_url, &url));
        #[cfg(not(feature = "delta"))]
        let confined_path: Option<PolarsResult<Path>> = None;
        let path = match confined_path.unwrap_or_else(|| object_path(&url, &prefix)) {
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
            #[cfg(feature = "delta")]
            if self.confined {
                return Err(crate::error::storage_refusal(
                    "storage URL cannot be addressed without changing its object key".to_owned(),
                ));
            }
            polars_bail!(ComputeError: "storage URL cannot be addressed without changing its object key: {url}");
        }
        let canonicalized_url = canonicalizes_local.then_some(url);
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

    /// Read the whole object.
    pub async fn get(&self, url: &str) -> PolarsResult<Bytes> {
        let loc = self.resolve_object(url).await?;
        let path = &loc.path;
        exec_once(&loc.store, path, |s| async move {
            self.get_whole(s, path).await?.bytes().await
        })
        .await
    }

    /// Read a whole object and check that its entity tag agrees with earlier checked reads.
    /// The returned permit accounts for the buffer until the caller finishes decoding it.
    #[cfg(feature = "delta")]
    pub(crate) async fn get_checked(
        &self,
        aliases: &[Resolved],
        budget: Option<(Arc<Semaphore>, u32)>,
    ) -> PolarsResult<BufferedObject> {
        let loc = &aliases[0];
        let path = &loc.path;
        exec_once(&loc.store, path, |s| async move {
            let check_tag = |got: &GetResult| {
                self.check_unchanged(
                    path,
                    aliases
                        .iter()
                        .filter_map(|alias| alias.canonicalized_url.as_ref()),
                    got.meta.e_tag.as_deref(),
                )
            };
            let mut got = self.get_whole(s, path).await?;
            check_tag(&got)?;
            let permit = if let Some((budget, capacity)) = budget {
                let size = got.meta.size;
                let weight = size.clamp(1, u64::from(capacity)) as u32;
                Some(match budget.clone().try_acquire_many_owned(weight) {
                    Ok(permit) => permit,
                    Err(_) => {
                        // Waiting with an open body could trigger the HTTP stall timeout.
                        drop(got);
                        let permit = budget.acquire_many_owned(weight).await.unwrap();
                        got = self.get_whole(s, path).await?;
                        check_tag(&got)?;
                        if got.meta.size != size {
                            return Err(object_store::Error::Generic {
                                store: self.error_store_name,
                                source: format!("{path} changed size while it was being read")
                                    .into(),
                            });
                        }
                        permit
                    },
                })
            } else {
                None
            };
            Ok(BufferedObject {
                bytes: got.bytes().await?,
                _permit: permit,
            })
        })
        .await
    }

    async fn get_whole(
        &self,
        store: &dyn ObjectStore,
        path: &Path,
    ) -> object_store::Result<GetResult> {
        // Confined Delta cloud storage uses an open-ended range to enable the HTTP stall timer.
        #[cfg(feature = "delta")]
        if self.confined && !is_local(&self.table_url) {
            let options = GetOptions::new().with_range(Some(GetRange::Offset(0)));
            match store.get_opts(path, options).await {
                Err(ref err) if rejects_whole_range(err) => {},
                result => return result,
            }
        }
        store.get(path).await
    }

    /// Read a range and return the bytes and the size of the whole object.
    pub async fn get_range(&self, url: &str, range: Range<u64>) -> PolarsResult<(Bytes, u64)> {
        let loc = self.resolve_object(url).await?;
        let path = &loc.path;
        let canonicalized_url = loc.canonicalized_url.as_ref();
        // Keep the response's metadata: its size is that of the whole object.
        exec_once(&loc.store, path, |s| async move {
            let options = GetOptions::new().with_range(Some(range));
            let got = s.get_opts(path, options).await?;
            self.check_unchanged(path, canonicalized_url, got.meta.e_tag.as_deref())?;
            let size = got.meta.size;
            Ok((got.bytes().await?, size))
        })
        .await
    }

    /// Read the object's size.
    pub async fn head(&self, url: &str) -> PolarsResult<u64> {
        let loc = self.resolve_object(url).await?;
        let path = &loc.path;
        exec_once(&loc.store, path, |s| async move {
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
        .await
    }

    /// List objects after an optional offset key.
    pub async fn list(&self, prefix: &str, after: Option<&Path>) -> PolarsResult<Vec<ObjectMeta>> {
        #[cfg(feature = "delta")]
        if self.confined {
            let url = PlRefPath::new(prefix);
            if is_local(&url) {
                let url = url.to_absolute_path()?.into_owned();
                self.check_location(&url)?;
                let table_url = self.table_url.clone();
                let after = after.cloned();
                return tokio::task::spawn_blocking(move || {
                    confinement::local_list(&table_url, &url, after.as_ref())
                })
                .await
                .map_err(to_compute_err)?;
            }
            if let Some(after) = after {
                confinement::check_cloud_key(&self.table_url, after)?;
            }
        }
        let Some(loc) = self.resolve(prefix, true).await? else {
            return Ok(Vec::new());
        };
        let prefix = &loc.path;
        exec_once(&loc.store, prefix, |s| async move {
            match after {
                Some(after) => s.list_with_offset(Some(prefix), after),
                None => s.list(Some(prefix)),
            }
            .try_collect()
            .await
        })
        .await
    }

    pub(crate) async fn resolve_object(&self, url: &str) -> PolarsResult<Resolved> {
        // Only listing a missing local prefix can return None.
        Ok(self.resolve(url, false).await?.unwrap())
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

#[cfg(feature = "delta")]
fn rejects_whole_range(err: &object_store::Error) -> bool {
    // Match object_store's private errors for empty objects and origins that ignore Range.
    std::iter::successors(Some(err as &dyn std::error::Error), |e| e.source()).any(|e| {
        let msg = e.to_string();
        msg.starts_with("Server returned non-2xx status code: 416 Range Not Satisfiable:")
            || msg.starts_with("Wanted range starting at")
            || msg == "Received non-partial response when range requested"
    })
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_the_first_store_after_a_rebuild() {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let table = TableStorage::new("file:///", None, "test").unwrap();
        rt.block_on(async {
            let first = table.resolve_object("file:///some-key").await.unwrap();
            let pinned = &first.store;
            let rebuilt = pinned.wrapper.rebuild_inner(&pinned.inner).await.unwrap();
            assert!(!Arc::ptr_eq(&rebuilt, &pinned.inner));
            let next = table.resolve_object("file:///some-key").await.unwrap();
            assert!(Arc::ptr_eq(&next.store.inner, &pinned.inner));
        });
    }

    #[test]
    fn rejects_invalid_keys_before_opening_the_store_and_lists_a_bare_bucket() {
        let table = TableStorage::new("s3://bucket", None, "test").unwrap();
        let location = CloudLocation::new(table.table_url.clone(), false).unwrap();
        assert_eq!(location.bucket.as_str(), "bucket");
        assert!(location.prefix.is_empty());
        let rt = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        rt.block_on(async {
            assert!(table.get("s3://bucket//x").await.is_err());
            assert!(table.store.get().is_none());
            let (_, wrapper) = build_object_store(PlRefPath::new("file:///"), None, false)
                .await
                .unwrap();
            assert!(
                table
                    .store
                    .set(Arc::new(StableStore {
                        wrapper,
                        inner: Arc::new(object_store::memory::InMemory::new()),
                    }))
                    .is_ok()
            );
            assert!(table.list("s3://bucket", None).await.unwrap().is_empty());
        });
    }

    #[test]
    fn e_tags_are_compared_per_object_and_a_missing_one_is_skipped() {
        let s = TableStorage::new("s3://b/t/", None, "test").unwrap();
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
