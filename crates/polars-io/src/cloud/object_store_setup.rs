use std::sync::{Arc, LazyLock};

use futures::future::BoxFuture;
use object_store::ObjectStore;
use object_store::local::LocalFileSystem;
use polars_core::config::{verbose, verbose_print_sensitive};
use polars_error::{PolarsError, PolarsResult, polars_bail, polars_err, to_compute_err};
use polars_utils::aliases::PlHashMap;
use polars_utils::cache::LruCache;
use polars_utils::pl_path::{ALLOWED_EXT_SCHEMES, CloudScheme, PlPath, PlRefPath};
use polars_utils::pl_str::PlSmallStr;
use polars_utils::{format_pl_smallstr, pl_serialize};
use tokio::sync::OnceCell;

use super::credential_provider::PlCredentialProvider;
use super::{CloudLocation, CloudOptions, CloudType, PolarsObjectStore, split_http_url};
use crate::cloud::http_rate_limit::{
    DirectionalRateLimitConfig, InitPolicy, PacingBudget, RateLimiter,
};
use crate::cloud::{CloudConfig, CloudRateLimitConfig, CloudRetryConfig};

/// Object stores must be cached, as each has its own connections and rate limit.
static OBJECT_STORE_CACHE: StoreCache = StoreCache::new();

/// Per-origin HTTP stores; separate so that many origins don't evict the cloud stores.
static HTTP_STORE_CACHE: StoreCache = StoreCache::new();

/// The most recently used stores.
#[allow(clippy::type_complexity)]
struct StoreCache(std::sync::Mutex<Option<LruCache<Vec<u8>, Arc<OnceCell<PolarsObjectStore>>>>>);

impl StoreCache {
    const fn new() -> Self {
        Self(std::sync::Mutex::new(None))
    }

    /// The cell for the store of `key`, which is built outside the lock.
    fn cell(&self, key: &[u8], capacity: u64) -> Arc<OnceCell<PolarsObjectStore>> {
        // Clamped: the LRU allocates its capacity up front.
        let capacity = capacity.min(1 << 16) as usize;
        let mut cache = self.0.lock().unwrap();
        if capacity == 0 {
            // Builds a store that is dropped with its last user.
            *cache = None;
            return Default::default();
        }
        let cache = match &mut *cache {
            Some(cache) if cache.max_capacity() == capacity => cache,
            // First use, or capacity changed at runtime.
            cache => cache.insert(LruCache::with_capacity(capacity)),
        };
        Arc::clone(cache.get_or_insert_with(key, |_| Default::default()))
    }
}

/// Trait for external ObjectStore builder (e.g., for HDFS). Unstable.
pub trait ExtObjectStoreBuilder {
    /// Build new object_store.
    fn build(
        &self,
        url: &PlRefPath,
        options: Option<&CloudOptions>,
    ) -> PolarsResult<Arc<dyn ObjectStore + Send + Sync>>;

    /// Return a stable cache key for this store.
    /// Defaults to `None`, which uses the default key (URL authority + serialised CloudOptions).
    fn stable_cache_key(
        &self,
        _url: &PlRefPath,
        _options: Option<&CloudOptions>,
    ) -> Option<Vec<u8>> {
        None
    }
}

static EXT_OBJECT_STORE_BUILDER_REGISTRY: LazyLock<
    std::sync::RwLock<PlHashMap<PlSmallStr, Arc<dyn ExtObjectStoreBuilder + Send + Sync>>>,
> = LazyLock::new(Default::default);

/// Register custom object_store builder for a given cloud scheme.
/// Example: for 'hdfs://', the scheme is "hdfs".
/// Rejects native cloud schemes (e.g. "s3").
pub fn register_object_store_builder(
    scheme: &str,
    builder: Arc<dyn ExtObjectStoreBuilder + Send + Sync>,
) -> PolarsResult<()> {
    // Reject schemes already handled natively.
    // TODO: allow shadowing of existing schemes.
    if CloudScheme::is_native_str(scheme) {
        polars_bail!(
            InvalidOperation:
            "cannot register object_store_builder for scheme '{}': \
             this scheme is handled natively",
            scheme
        );
    }

    if !polars_utils::pl_path::ext_scheme_allowed(scheme) {
        polars_bail!(
            InvalidOperation:
            "cannot register object_store_builder for scheme '{}': \
             allowed external schemes are: {:?}",
            scheme,
            ALLOWED_EXT_SCHEMES
        );
    }

    if polars_config::config().verbose() {
        eprintln!(
            "[ObjectStoreBuilderRegistry]: register object_store_builder for scheme '{scheme}'"
        )
    }

    EXT_OBJECT_STORE_BUILDER_REGISTRY
        .write()
        .unwrap()
        .insert(scheme.into(), builder);
    Ok(())
}

pub fn deregister_object_store_builder(scheme: &str) {
    if polars_config::config().verbose() {
        eprintln!(
            "[ObjectStoreBuilderRegistry]: deregister object_store_builder for scheme '{scheme}'"
        )
    }

    EXT_OBJECT_STORE_BUILDER_REGISTRY
        .write()
        .unwrap()
        .remove(scheme);
}

/// Whether an object_store builder is registered for a given cloud scheme, e.g. "hdfs".
pub fn has_object_store_builder(scheme: &str) -> bool {
    EXT_OBJECT_STORE_BUILDER_REGISTRY
        .read()
        .unwrap()
        .contains_key(scheme)
}

#[allow(dead_code)]
fn err_missing_feature(
    feature: &str,
    cloud_type: &CloudType,
) -> PolarsResult<Arc<dyn ObjectStore>> {
    polars_bail!(
        ComputeError:
        "feature '{}' must be enabled in order to use '{:?}' cloud urls",
        feature,
        cloud_type,
    );
}

/// Get the key of a url for object store registration.
fn path_and_creds_to_key(path: &PlPath, options: Option<&CloudOptions>) -> PolarsResult<Vec<u8>> {
    // We include credentials as they can expire, so users will send new credentials for the same url.

    #[cfg(feature = "cloud")]
    let credential_cache_key = CacheKeyBytes(
        options
            .and_then(|o| o.credential_provider.as_ref())
            .map(|x| x.stable_cache_key())
            .transpose()?
            .unwrap_or_default(),
    );

    let cloud_options = options
        .map(
            |CloudOptions {
                 // Destructure to ensure this breaks if anything changes.
                 #[cfg(feature = "file_cache")]
                 file_cache_ttl,
                 config,
                 retry_config,
                 rate_limit_config,
                 #[cfg(feature = "cloud")]
                     credential_provider: _,
             }|
             -> PolarsResult<CloudOptionsKey> {
                Ok(CloudOptionsKey {
                    #[cfg(feature = "file_cache")]
                    file_cache_ttl: *file_cache_ttl,
                    config: config.clone(),
                    retry_config: *retry_config,
                    rate_limit_config: *rate_limit_config,
                    #[cfg(feature = "cloud")]
                    credential_provider: credential_cache_key,
                })
            },
        )
        .transpose()?;

    let cache_key = CacheKey {
        url_base: format_pl_smallstr!("{}", &path.as_str()[..path.authority_end_position()]),
        cloud_options,
    };

    verbose_print_sensitive(|| {
        format!(
            "object store cache key for path at '{}': {:?}",
            path, cache_key
        )
    });

    return pl_serialize::serialize_to_bytes::<_, false>(&cache_key);

    #[derive(Clone, Debug, PartialEq, Hash, Eq)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize))]
    struct CacheKey {
        url_base: PlSmallStr,
        cloud_options: Option<CloudOptionsKey>,
    }

    #[derive(Clone, PartialEq, Hash, Eq)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize))]
    struct CacheKeyBytes(Vec<u8>);

    impl std::fmt::Debug for CacheKeyBytes {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            if self.0.is_empty() {
                write!(f, "None")
            } else {
                for b in &self.0 {
                    write!(f, "{:02x}", b)?;
                }
                Ok(())
            }
        }
    }

    /// Variant of CloudOptions for serializing to a cache key. The credential
    /// provider is replaced by the function address.
    #[derive(Clone, Debug, PartialEq, Hash, Eq)]
    #[cfg_attr(feature = "serde", derive(serde::Serialize))]
    struct CloudOptionsKey {
        #[cfg(feature = "file_cache")]
        file_cache_ttl: u64,
        config: Option<CloudConfig>,
        retry_config: CloudRetryConfig,
        rate_limit_config: CloudRateLimitConfig,
        #[cfg(feature = "cloud")]
        credential_provider: CacheKeyBytes,
    }
}

/// Construct an object_store `Path` from a string without any encoding/decoding.
pub fn object_path_from_str(path: &str) -> PolarsResult<object_store::path::Path> {
    object_store::path::Path::parse(path).map_err(to_compute_err)
}

#[derive(Debug, Clone)]
pub(crate) struct PolarsObjectStoreBuilder {
    path: PlRefPath,
    cloud_type: CloudType,
    options: Option<CloudOptions>,
    // RateLimiter. Authoritative for config and read/write request rate cells (atomics).
    // The rate-limiter, below the object store, updates them dynamically. The concurrency controller,
    // above the object store, uses the request rate to limit the number of concurrent requests.
    rate_limiter: Option<Arc<RateLimiter>>,
}

impl PolarsObjectStoreBuilder {
    /// The URL of the request that built the store.
    pub(super) fn path(&self) -> &PlRefPath {
        &self.path
    }

    /// The URL the store is rooted at.
    pub(super) fn base_url(&self) -> PlRefPath {
        match self.cloud_type {
            // The origin, or the full URL for a store tied to one URL.
            CloudType::Http => self.path.clone(),
            _ => self.path.sliced(0..self.path.authority_end_position()),
        }
    }

    pub(crate) fn rate_limit_signal(&self) -> Option<PacingBudget> {
        self.rate_limiter.as_ref().map(|r| r.read_budget())
    }

    #[inline(never)]
    pub(super) fn build_impl(
        &self,
        // On a rebuild, clear cached Python credentials and leave the URL out of build errors.
        rebuild: bool,
    ) -> BoxFuture<'_, PolarsResult<Arc<dyn ObjectStore>>> {
        Box::pin(self.build_impl_async(rebuild))
    }

    async fn build_impl_async(&self, rebuild: bool) -> PolarsResult<Arc<dyn ObjectStore>> {
        let options = self
            .options
            .as_ref()
            .unwrap_or_else(|| CloudOptions::default_static_ref());

        if let Some(options) = &self.options
            && verbose()
        {
            eprintln!(
                "build object-store: file_cache_ttl: {}",
                options.file_cache_ttl
            );

            fn eprint_rate_config(direction: &str, config: &DirectionalRateLimitConfig) {
                eprintln!(
                    "object-store rate_limiter config({})]: init_rate: {:.0}rps, floor_rate: {:.0}rps, ceiling_rate: {:.0}rps, horizon: {}ms, max_wait: {}ms, init_policy: {}",
                    direction,
                    config.init_rate,
                    config.floor_rate,
                    config.ceiling_rate,
                    config.horizon.as_millis(),
                    config.max_wait.as_millis(),
                    {
                        match config.init_policy {
                            InitPolicy::SetToInit => "to_init",
                            InitPolicy::SetToFloor => "to_floor",
                            InitPolicy::Inherit => "inherit",
                        }
                    }
                )
            }

            if let Some(rate_limiter) = &self.rate_limiter {
                eprint_rate_config("read", &rate_limiter.config.read);
                eprint_rate_config("write", &rate_limiter.config.write);
            }
        }

        if let Some(PlCredentialProvider::Vended(storage)) = &options.credential_provider {
            let error_cx = super::ObjectStoreErrorContext::for_build(self.path.clone(), rebuild);
            return storage
                .clone()
                .build(
                    &self.path,
                    options.retry_config,
                    error_cx,
                    self.rate_limiter.as_deref(),
                )
                .await;
        }

        let store = match self.cloud_type {
            CloudType::Aws => {
                #[cfg(feature = "aws")]
                {
                    let store = options
                        .build_aws(
                            self.path.clone(),
                            super::ObjectStoreErrorContext::for_build(self.path.clone(), rebuild),
                            rebuild,
                            self.rate_limiter.as_deref(),
                        )
                        .await?;
                    Ok::<_, PolarsError>(Arc::new(store) as Arc<dyn ObjectStore>)
                }
                #[cfg(not(feature = "aws"))]
                return err_missing_feature("aws", &self.cloud_type);
            },
            CloudType::Gcp => {
                #[cfg(feature = "gcp")]
                {
                    let store = options.build_gcp(
                        self.path.clone(),
                        super::ObjectStoreErrorContext::for_build(self.path.clone(), rebuild),
                        rebuild,
                        self.rate_limiter.as_deref(),
                    )?;

                    Ok::<_, PolarsError>(Arc::new(store) as Arc<dyn ObjectStore>)
                }
                #[cfg(not(feature = "gcp"))]
                return err_missing_feature("gcp", &self.cloud_type);
            },
            CloudType::Azure => {
                {
                    #[cfg(feature = "azure")]
                    {
                        let store = options.build_azure(
                            self.path.clone(),
                            super::ObjectStoreErrorContext::for_build(self.path.clone(), rebuild),
                            rebuild,
                            self.rate_limiter.as_deref(),
                        )?;
                        Ok::<_, PolarsError>(Arc::new(store) as Arc<dyn ObjectStore>)
                    }
                }
                #[cfg(not(feature = "azure"))]
                return err_missing_feature("azure", &self.cloud_type);
            },
            CloudType::File => {
                let local = LocalFileSystem::new();
                Ok::<_, PolarsError>(Arc::new(local) as Arc<dyn ObjectStore>)
            },
            CloudType::Http => {
                {
                    #[cfg(feature = "http")]
                    {
                        let store: Arc<dyn ObjectStore> = match split_http_url(&self.path) {
                            Some((base_url, _)) => Arc::new(
                                options.build_http_origin(self.path.sliced(0..base_url.len()))?,
                            ),
                            None => Arc::new(options.build_http(self.path.clone())?),
                        };
                        PolarsResult::Ok(store)
                    }
                }
                #[cfg(not(feature = "http"))]
                return err_missing_feature("http", &cloud_location.scheme);
            },
            CloudType::Hf => polars_bail!(
                InvalidOperation: "unresolved Hugging Face path: {}", self.path
            ),
            CloudType::Ext(scheme) => {
                let prefix = &self.path.as_str()[..self.path.authority_end_position()];

                verbose_print_sensitive(|| {
                    format!(
                        "build external object_store: scheme='{}', prefix='{}', options={:?}",
                        scheme, prefix, self.options
                    )
                });

                let store = EXT_OBJECT_STORE_BUILDER_REGISTRY
                    .read()
                    .unwrap()
                    .get(scheme)
                    .ok_or_else(|| {
                        polars_err!(
                            ComputeError:
                            "no object_store_builder registered for prefix: {}; \
                             call register_object_store_builder() before executing queries \
                             against the scheme: {}",
                            prefix, scheme
                        )
                    })?
                    .build(&self.path, self.options.as_ref())?;

                return Ok(store);
            },
        }?;

        Ok(store)
    }

    /// Note: Use `build_impl` for a non-caching version.
    #[inline(never)]
    pub(super) fn build(self) -> BoxFuture<'static, PolarsResult<PolarsObjectStore>> {
        Box::pin(self.build_async())
    }

    async fn build_async(self) -> PolarsResult<PolarsObjectStore> {
        // Before the cache, as the store of another file may fit.
        if let Some(storage) = self.vended() {
            storage.check(&self.path)?;
        }
        if self.cloud_type == CloudType::Http
            && let Some((base_url, _)) = split_http_url(&self.path)
        {
            // The store serves the whole origin, so it must not keep this URL.
            let path = self.path.sliced(0..base_url.len());
            return Self { path, ..self }.build_http_cached().await;
        }

        let cache_key = match self.cloud_type {
            CloudType::Aws | CloudType::Gcp | CloudType::Azure => {
                path_and_creds_to_key(&self.path, self.options.as_ref())?
            },
            CloudType::File | CloudType::Http | CloudType::Hf => {
                let store = self.build_impl(false).await?;
                return Ok(PolarsObjectStore::new_from_inner(store, self));
            },
            CloudType::Ext(scheme) => {
                let registry = EXT_OBJECT_STORE_BUILDER_REGISTRY.read().unwrap();
                let builder = registry.get(scheme).ok_or_else(|| {
                    polars_err!(
                        ComputeError:
                        "no object_store_builder registered for scheme '{}'; \
                         call register_object_store_builder() before executing queries \
                         against this scheme",
                        scheme
                    )
                })?;

                match builder.stable_cache_key(&self.path, self.options.as_ref()) {
                    Some(key) => key,
                    None => path_and_creds_to_key(&self.path, self.options.as_ref())?,
                }
            },
        };
        let capacity = polars_config::config().object_store_cache_size();
        let cell = OBJECT_STORE_CACHE.cell(&cache_key, capacity);
        self.build_in(&cell).await
    }

    async fn build_http_cached(self) -> PolarsResult<PolarsObjectStore> {
        let capacity = polars_config::config().http_store_cache_size();
        let cache_key = match capacity {
            0 => vec![],
            _ => path_and_creds_to_key(&self.path, self.options.as_ref())?,
        };
        let cell = HTTP_STORE_CACHE.cell(&cache_key, capacity);
        self.build_in(&cell).await
    }

    async fn build_in(self, cell: &OnceCell<PolarsObjectStore>) -> PolarsResult<PolarsObjectStore> {
        let base_url = self.base_url();

        cell.get_or_try_init(|| async {
            let store = self.build_impl(false).await?;
            PolarsResult::Ok(PolarsObjectStore::new_from_inner(store, self))
        })
        .await
        .map(|store| store.clone().with_base_url(base_url))
    }

    pub(crate) fn is_azure(&self) -> bool {
        matches!(&self.cloud_type, CloudType::Azure)
    }

    pub(crate) fn vended(&self) -> Option<&Arc<super::vended::VendedStorage>> {
        match &self.options.as_ref()?.credential_provider {
            Some(PlCredentialProvider::Vended(storage)) => Some(storage),
            _ => None,
        }
    }

    /// Http has no credentials to refresh, and vended ones are renewed apart from the store. A
    /// rebuild would drop the connection pool.
    pub(crate) fn rebuild_on_error(&self) -> bool {
        !matches!(&self.cloud_type, CloudType::Http) && self.vended().is_none()
    }
}

/// Build an [`ObjectStore`] based on the URL and passed in url. Return the cloud location and an implementation of the object store.
pub async fn build_object_store(
    path: PlRefPath,
    #[cfg_attr(
        not(any(feature = "aws", feature = "gcp", feature = "azure")),
        allow(unused_variables)
    )]
    options: Option<&CloudOptions>,
    glob: bool,
) -> PolarsResult<(CloudLocation, PolarsObjectStore)> {
    let path = path.to_absolute_path()?.into_owned();

    let cloud_type = path
        .scheme()
        .map_or(CloudType::File, CloudType::from_cloud_scheme);
    let cloud_location = CloudLocation::new(path.clone(), glob)?;

    let disable_http_rate_limit = polars_config::config().disable_http_rate_limit();
    let rate_limiter = match cloud_type {
        CloudType::Aws | CloudType::Azure | CloudType::Gcp if !disable_http_rate_limit => {
            Some(Arc::new(RateLimiter::new(
                options
                    .map(|options| options.rate_limit_config)
                    .unwrap_or_default()
                    .into(),
            )))
        },
        _ => None,
    };

    let store = PolarsObjectStoreBuilder {
        path,
        cloud_type,
        options: options.cloned(),
        rate_limiter,
    }
    .build()
    .await?;

    Ok((cloud_location, store))
}

mod test {
    #[test]
    fn test_object_path_from_str() {
        use super::object_path_from_str;

        let path = "%25";
        let out = object_path_from_str(path).unwrap();

        assert_eq!(out.as_ref(), path);
    }
}

#[cfg(all(test, feature = "cloud"))]
mod ext_store_tests {
    use std::sync::Arc;

    use object_store::ObjectStore;
    use object_store::memory::InMemory;
    use polars_utils::pl_path::PlRefPath;
    use polars_utils::relaxed_cell::RelaxedCell;

    use super::*;

    struct TestBuilder {
        store: Arc<dyn ObjectStore + Send + Sync>,
        build_count: RelaxedCell<usize>,
    }

    impl TestBuilder {
        fn new() -> Arc<Self> {
            Arc::new(Self {
                store: Arc::new(InMemory::new()),
                build_count: RelaxedCell::new_usize(0),
            })
        }

        fn build_count(&self) -> usize {
            self.build_count.load()
        }

        fn inc_build_count(&self) {
            self.build_count.fetch_add(1);
        }
    }

    impl ExtObjectStoreBuilder for TestBuilder {
        fn build(
            &self,
            _url: &PlRefPath,
            _options: Option<&CloudOptions>,
        ) -> PolarsResult<Arc<dyn ObjectStore + Send + Sync>> {
            self.inc_build_count();
            Ok(self.store.clone())
        }
    }

    #[tokio::test]
    async fn test_register_and_resolve() -> PolarsResult<()> {
        let builder = TestBuilder::new();
        polars_utils::pl_path::_allow_ext_scheme("pl-test1")?;
        register_object_store_builder("pl-test1", builder.clone()).unwrap();

        let path = PlRefPath::new("pl-test1://host:1234/data/file.parquet");
        let result = build_object_store(path, None, false).await;
        assert!(result.is_ok());
        assert_eq!(builder.build_count(), 1);

        deregister_object_store_builder("pl-test1");
        polars_utils::pl_path::_disallow_ext_scheme("pl-test1");
        Ok(())
    }

    #[tokio::test]
    async fn test_cache_hit_after_first_build() -> PolarsResult<()> {
        let builder = TestBuilder::new();
        polars_utils::pl_path::_allow_ext_scheme("pl-test2")?;
        register_object_store_builder("pl-test2", builder.clone()).unwrap();

        let path = PlRefPath::new("pl-test2://host:1234/data/file.parquet");

        // First call — cache miss, build_impl called
        build_object_store(path.clone(), None, false).await.unwrap();
        assert_eq!(builder.build_count(), 1);

        // Second call — cache hit, build_impl not called
        build_object_store(path.clone(), None, false).await.unwrap();
        assert_eq!(builder.build_count(), 1);

        deregister_object_store_builder("pl-test2");
        polars_utils::pl_path::_disallow_ext_scheme("pl-test2");
        Ok(())
    }

    #[test]
    fn test_native_scheme_rejected() {
        let builder = TestBuilder::new();
        let result = register_object_store_builder("s3", builder);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("handled natively"));
    }

    #[tokio::test]
    async fn test_stable_cache_key_override() -> PolarsResult<()> {
        #[derive(Clone)]
        struct AuthorityOnlyBuilder {
            store: Arc<dyn ObjectStore + Send + Sync>,
            build_count: Arc<RelaxedCell<usize>>,
        }

        impl AuthorityOnlyBuilder {
            fn new() -> Self {
                Self {
                    store: Arc::new(InMemory::new()),
                    build_count: Arc::new(RelaxedCell::new_usize(0)),
                }
            }

            fn build_count(&self) -> usize {
                self.build_count.load()
            }

            fn inc_build_count(&self) -> usize {
                self.build_count.fetch_add(1)
            }
        }

        impl ExtObjectStoreBuilder for AuthorityOnlyBuilder {
            fn build(
                &self,
                _url: &PlRefPath,
                _options: Option<&CloudOptions>,
            ) -> PolarsResult<Arc<dyn ObjectStore + Send + Sync>> {
                self.inc_build_count();
                Ok(self.store.clone())
            }

            fn stable_cache_key(
                &self,
                url: &PlRefPath,
                _options: Option<&CloudOptions>,
            ) -> Option<Vec<u8>> {
                let authority = &url.as_str()[..url.authority_end_position()];
                Some(authority.as_bytes().to_vec())
            }
        }

        let builder = AuthorityOnlyBuilder::new();
        polars_utils::pl_path::_allow_ext_scheme("pl-test3")?;
        register_object_store_builder("pl-test3", Arc::new(builder.clone())).unwrap();

        use crate::cloud::{CloudConfig, CloudOptions};

        let options_a = CloudOptions {
            config: Some(CloudConfig::Ext {
                options: vec![("user".to_string(), "alice".to_string())],
            }),
            ..CloudOptions::default()
        };

        let options_b = CloudOptions {
            config: Some(CloudConfig::Ext {
                options: vec![("user".to_string(), "bob".to_string())],
            }),
            ..CloudOptions::default()
        };

        let path = PlRefPath::new("pl-test3://host:1234/data/file.parquet");

        build_object_store(path.clone(), Some(&options_a), false)
            .await
            .unwrap();
        build_object_store(path.clone(), Some(&options_b), false)
            .await
            .unwrap();

        assert_eq!(builder.build_count(), 1);

        deregister_object_store_builder("pl-test3");
        polars_utils::pl_path::_disallow_ext_scheme("pl-test3");
        Ok(())
    }

    #[tokio::test]
    async fn test_storage_options_passed_to_builder() -> PolarsResult<()> {
        use crate::cloud::{CloudConfig, CloudOptions};

        #[allow(clippy::type_complexity)]
        struct CapturingBuilder {
            received_options: Arc<std::sync::Mutex<Option<Vec<(String, String)>>>>,
            store: Arc<dyn ObjectStore + Send + Sync>,
        }

        impl ExtObjectStoreBuilder for CapturingBuilder {
            fn build(
                &self,
                _url: &PlRefPath,
                options: Option<&CloudOptions>,
            ) -> PolarsResult<Arc<dyn ObjectStore + Send + Sync>> {
                let captured = match options {
                    Some(CloudOptions {
                        config: Some(CloudConfig::Ext { options }),
                        ..
                    }) => Some(options.clone()),
                    _ => None,
                };
                *self.received_options.lock().unwrap() = captured;
                Ok(self.store.clone())
            }
        }

        let received = Arc::new(std::sync::Mutex::new(None));

        let builder = Arc::new(CapturingBuilder {
            received_options: received.clone(),
            store: Arc::new(InMemory::new()),
        });

        polars_utils::pl_path::_allow_ext_scheme("pl-test4")?;
        register_object_store_builder("pl-test4", builder).unwrap();

        let options = CloudOptions {
            config: Some(CloudConfig::Ext {
                options: vec![
                    ("user".to_string(), "hadoop".to_string()),
                    ("token".to_string(), "abc123".to_string()),
                ],
            }),
            ..CloudOptions::default()
        };

        let path = PlRefPath::new("pl-test4://host:1234/data/file.parquet");
        build_object_store(path, Some(&options), false)
            .await
            .unwrap();

        let captured = received.lock().unwrap().clone().unwrap();
        assert_eq!(captured.len(), 2);
        assert!(captured.iter().any(|(k, v)| k == "user" && v == "hadoop"));
        assert!(captured.iter().any(|(k, v)| k == "token" && v == "abc123"));

        deregister_object_store_builder("pl-test4");
        polars_utils::pl_path::_disallow_ext_scheme("pl-test4");
        Ok(())
    }
}
