use std::str::FromStr;
#[cfg(any(feature = "aws", feature = "gcp", feature = "azure", feature = "http"))]
use std::sync::Arc;
use std::sync::LazyLock;

#[cfg(any(feature = "aws", feature = "gcp", feature = "azure", feature = "http"))]
use object_store::ClientOptions;
#[cfg(feature = "aws")]
pub use object_store::aws::AmazonS3ConfigKey;
#[cfg(feature = "aws")]
use object_store::aws::{AmazonS3Builder, AwsCredential};
#[cfg(feature = "azure")]
pub use object_store::azure::AzureConfigKey;
#[cfg(feature = "azure")]
use object_store::azure::MicrosoftAzureBuilder;
#[cfg(feature = "gcp")]
use object_store::gcp::GoogleCloudStorageBuilder;
#[cfg(feature = "gcp")]
pub use object_store::gcp::GoogleConfigKey;
use polars_error::*;
#[cfg(feature = "aws")]
use polars_utils::cache::LruCache;
use polars_utils::pl_path::{CloudScheme, PlRefPath};
use polars_utils::total_ord::TotalOrdWrap;
#[cfg(feature = "http")]
use reqwest::header::HeaderMap;
#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

#[cfg(feature = "cloud")]
use super::credential_provider::{AutoInitConfig, PlCredentialProvider};
#[cfg(feature = "cloud")]
use crate::cloud::ObjectStoreErrorContext;
#[cfg(any(feature = "aws", feature = "gcp", feature = "azure", feature = "http"))]
use crate::cloud::dns::{CachingResolver, DnsResolverConfig};
#[cfg(feature = "http")]
use crate::cloud::http_origin_store::HttpOriginStore;
#[cfg(any(feature = "aws", feature = "gcp", feature = "azure"))]
use crate::cloud::http_rate_limit::PacedHttpConnector;
#[cfg(any(feature = "aws", feature = "gcp", feature = "azure"))]
use crate::cloud::http_rate_limit::RateLimiter;
#[cfg(feature = "file_cache")]
use crate::file_cache::get_env_file_cache_ttl;
#[cfg(feature = "aws")]
use crate::pl_async::with_concurrency_budget;

#[cfg(feature = "aws")]
fn to_io_err(err: reqwest::Error) -> PolarsError {
    let kind = super::polars_object_store::io_error_kind_from_source(&err);
    PolarsError::IO {
        error: Arc::new(std::io::Error::new(kind, err)),
        msg: None,
    }
}

#[cfg(feature = "aws")]
static BUCKET_REGION: LazyLock<
    std::sync::Mutex<LruCache<polars_utils::pl_str::PlSmallStr, polars_utils::pl_str::PlSmallStr>>,
> = LazyLock::new(|| std::sync::Mutex::new(LruCache::with_capacity(32)));

/// The type of the config keys must satisfy the following requirements:
/// 1. must be easily collected into a HashMap, the type required by the object_crate API.
/// 2. be Serializable, required when the serde-lazy feature is defined.
/// 3. not actually use HashMap since that type is disallowed in Polars for performance reasons.
///
/// Currently this type is a vector of pairs config key - config value.
#[allow(dead_code)]
type Configs<T> = Vec<(T, String)>;

#[derive(Clone, Debug, PartialEq, Hash, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum CloudConfig {
    #[cfg(feature = "aws")]
    Aws(
        #[cfg_attr(feature = "dsl-schema", schemars(with = "Vec<(String, String)>"))]
        Configs<AmazonS3ConfigKey>,
    ),
    #[cfg(feature = "azure")]
    Azure(
        #[cfg_attr(feature = "dsl-schema", schemars(with = "Vec<(String, String)>"))]
        Configs<AzureConfigKey>,
    ),
    #[cfg(feature = "gcp")]
    Gcp(
        #[cfg_attr(feature = "dsl-schema", schemars(with = "Vec<(String, String)>"))]
        Configs<GoogleConfigKey>,
    ),
    #[cfg(feature = "http")]
    Http {
        headers: Vec<(String, String)>,
    },
    Ext {
        options: Vec<(String, String)>,
    },
}

#[derive(Clone, Debug, PartialEq, Hash, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
/// Options to connect to various cloud providers.
pub struct CloudOptions {
    #[cfg(feature = "file_cache")]
    pub file_cache_ttl: u64,
    pub config: Option<CloudConfig>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub retry_config: CloudRetryConfig,
    #[cfg_attr(feature = "serde", serde(default))]
    pub rate_limit_config: CloudRateLimitConfig,
    #[cfg(feature = "cloud")]
    /// Note: In most cases you will want to access this via [`CloudOptions::initialized_credential_provider`]
    /// rather than directly.
    pub(crate) credential_provider: Option<PlCredentialProvider>,
}

impl Default for CloudOptions {
    fn default() -> Self {
        Self::default_static_ref().clone()
    }
}

/// The credential provider of scans and sinks that name none, before their paths are known.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum DefaultCredentialProvider {
    /// No provider: the store builder finds the credentials.
    Disabled,
    /// As `credential_provider="auto"` in Python: a provider for each path, from the path.
    Auto,
    // TODO: A custom provider, whose function must not run under the lock of the SQL context.
}

impl DefaultCredentialProvider {
    /// The options of `path`, as a Python scan with default arguments gets them.
    pub fn cloud_options(&self, path: &PlRefPath) -> PolarsResult<Option<CloudOptions>> {
        #[cfg(feature = "cloud")]
        {
            let Some(scheme) = path.scheme() else {
                return Ok(None);
            };
            // A provider only for AWS, Azure and GCS paths, as in Python.
            let provider = match self {
                Self::Disabled => None,
                Self::Auto => AutoInitConfig::for_path(path.as_str())
                    .filter(|config| !env_has_storage_login(config))
                    .map(PlCredentialProvider::AutoInit),
            };
            let options = CloudOptions::from_untyped_config(
                Some(scheme),
                std::iter::empty::<(&str, &str)>(),
            )?;
            Ok(Some(options.with_credential_provider(provider)))
        }
        #[cfg(not(feature = "cloud"))]
        {
            let _ = path;
            Ok(None)
        }
    }

    /// The options of one scan of `paths`.
    pub fn cloud_options_of_all<'a>(
        &self,
        paths: impl Iterator<Item = &'a PlRefPath> + Clone,
    ) -> PolarsResult<Option<CloudOptions>> {
        // Paths of different clouds get no options, as one set cannot fit them all. A local path or
        // a plain web address fits any set, as it takes no credentials.
        let cloud_of = |path: &PlRefPath| {
            CloudType::from_path(path).filter(|t| !matches!(t, CloudType::File | CloudType::Http))
        };
        let mut clouds = paths.clone().filter_map(cloud_of);
        let first = clouds.next();
        if clouds.any(|cloud| Some(cloud) != first) {
            return Ok(None);
        }
        // The `https://` form of an S3 path gives the region of all.
        let has_region = |path: &&PlRefPath| {
            matches!(path.scheme(), Some(CloudScheme::Http | CloudScheme::Https))
                && cloud_of(path).is_some()
        };
        let path = (paths.clone().find(has_region))
            .or_else(|| paths.clone().find(|path| cloud_of(path).is_some()))
            .or(paths.clone().next());
        match path {
            Some(path) => self.cloud_options(path),
            None => Ok(None),
        }
    }

    /// The options that find the AWS login for requests other than to S3.
    #[cfg(feature = "cloud")]
    pub fn aws_login_options(&self) -> CloudOptions {
        // Also with `AWS_SKIP_SIGNATURE`, which is about S3.
        let provider = match self {
            Self::Disabled => None,
            Self::Auto => {
                AutoInitConfig::for_path("s3://signer/").map(PlCredentialProvider::AutoInit)
            },
        };
        CloudOptions::default().with_credential_provider(provider)
    }
}

/// Whether the environment has a login or endpoint for `config` that is lost with Python's provider.
#[cfg(feature = "cloud")]
fn env_has_storage_login(config: &AutoInitConfig) -> bool {
    #[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
    fn vars<K: std::str::FromStr>(prefix: &str) -> impl Iterator<Item = (K, String)> {
        std::env::vars_os().filter_map(move |(key, value)| {
            let key = key.to_str().filter(|key| key.starts_with(prefix))?;
            let key = key.to_ascii_lowercase().parse().ok()?;
            Some((key, value.into_string().ok().filter(|v| !v.is_empty())?))
        })
    }

    match config {
        #[cfg(feature = "aws")]
        AutoInitConfig::Aws { .. } => vars("AWS_").any(|(key, value)| match key {
            AmazonS3ConfigKey::SkipSignature | AmazonS3ConfigKey::S3Express => is_true(&value),
            _ => false,
        }),
        #[cfg(feature = "azure")]
        AutoInitConfig::Azure {
            storage_account, ..
        } => {
            let has =
                |key: AzureConfigKey| vars("AZURE_").any(|(k, _): (AzureConfigKey, _)| k == key);
            // A key of another account does not fit. The path may give the whole host.
            let fits = vars("AZURE_").all(|(key, value)| match (key, storage_account) {
                (AzureConfigKey::AccountName, Some(account)) => {
                    account.split('.').next() == Some(value.as_str())
                },
                _ => true,
            });
            let has_service_principal = has(AzureConfigKey::ClientId)
                && has(AzureConfigKey::AuthorityId)
                && (has(AzureConfigKey::ClientSecret) || has(AzureConfigKey::FederatedTokenFile));
            has_service_principal
                || vars("AZURE_").any(|(key, value)| match key {
                    AzureConfigKey::AccessKey | AzureConfigKey::SasKey => fits,
                    AzureConfigKey::Token
                    | AzureConfigKey::MsiResourceId
                    | AzureConfigKey::CredentialType => true,
                    AzureConfigKey::UseEmulator | AzureConfigKey::UseAzureCli => is_true(&value),
                    _ => false,
                })
        },
        #[cfg(feature = "gcp")]
        AutoInitConfig::Gcp {} => {
            std::env::var_os("SERVICE_ACCOUNT").is_some_and(|path| !path.is_empty())
                || vars("GOOGLE_").any(|(key, value)| match key {
                    GoogleConfigKey::ServiceAccount
                    | GoogleConfigKey::ServiceAccountKey
                    | GoogleConfigKey::BearerToken
                    | GoogleConfigKey::BaseUrl => true,
                    GoogleConfigKey::SkipSignature => is_true(&value),
                    _ => false,
                })
        },
        _ => false,
    }
}

/// As object_store parses it.
#[cfg(any(feature = "aws", feature = "azure", feature = "gcp"))]
fn is_true(value: &str) -> bool {
    matches!(
        value.to_ascii_lowercase().as_str(),
        "1" | "true" | "on" | "yes" | "y"
    )
}

/// Whether the HTTP client and the signer of object store can parse `url`.
#[cfg(feature = "aws")]
pub(super) fn is_url(url: &str) -> bool {
    http::Uri::try_from(url).is_ok_and(|uri| uri.scheme().is_some())
        && reqwest::Url::parse(url).is_ok()
}

/// Whether a region can be a part of a host name on AWS.
#[cfg(feature = "aws")]
pub(super) fn is_aws_region(text: &str) -> bool {
    !text.is_empty()
        && (text.bytes()).all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
        && is_url(&format!("https://s3.{text}.amazonaws.com"))
}

/// The region of the bucket of `url` on AWS, if S3 tells it. With `needs_answer`, fails if not.
#[cfg(feature = "aws")]
pub(super) async fn bucket_region(
    url: &PlRefPath,
    needs_answer: bool,
) -> PolarsResult<Option<String>> {
    let key = crate::cloud::CloudLocation::new(url.clone(), false)?.bucket;
    if let Some(region) = BUCKET_REGION.lock().unwrap().get(key.as_str()) {
        return Ok(Some(region.to_string()));
    }
    // As object store reads it, without a user or port.
    let parsed_url = reqwest::Url::parse(url.as_str()).map_err(to_compute_err)?;
    let bucket = parsed_url.host_str().unwrap_or("");
    // The certificate of AWS does not fit a name with a dot in the host.
    let url = match bucket.contains('.') {
        true => format!("https://s3.amazonaws.com/{bucket}"),
        false => format!("https://{bucket}.s3.amazonaws.com"),
    };
    let result = with_concurrency_budget(1, || async {
        // A single HEAD that is not retried.
        let mut client = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .timeout(std::time::Duration::from_secs(30));
        if let Some(v) = HttpTimeouts::from_env().connect {
            client = client.connect_timeout(v);
        }
        client
            .build()
            .unwrap()
            .head(url)
            .send()
            .await
            .map_err(to_io_err)
    })
    .await?;
    let status = result.status().as_u16();
    let region = match result.headers().get("x-amz-bucket-region") {
        Some(region) if !region.is_empty() => region,
        _ if !needs_answer => return Ok(None),
        _ => polars_bail!(
            ComputeError: "S3 cannot tell the region of bucket '{bucket}' (status {status})"
        ),
    };
    let region = std::str::from_utf8(region.as_bytes()).map_err(to_compute_err)?;
    (BUCKET_REGION.lock().unwrap()).insert(key, region.into());
    Ok(Some(region.to_string()))
}

impl CloudOptions {
    pub fn default_static_ref() -> &'static Self {
        static DEFAULT: LazyLock<CloudOptions> = LazyLock::new(|| CloudOptions {
            #[cfg(feature = "file_cache")]
            file_cache_ttl: get_env_file_cache_ttl(),
            config: None,
            retry_config: CloudRetryConfig::default(),
            rate_limit_config: CloudRateLimitConfig::default(),
            #[cfg(feature = "cloud")]
            credential_provider: None,
        });

        &DEFAULT
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Hash, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct CloudRetryConfig {
    pub max_retries: Option<usize>,
    pub retry_timeout: Option<std::time::Duration>,
    pub retry_init_backoff: Option<std::time::Duration>,
    pub retry_max_backoff: Option<std::time::Duration>,
    pub retry_base_multiplier: Option<TotalOrdWrap<f64>>,
}

#[cfg(any(feature = "aws", feature = "gcp", feature = "azure", feature = "http"))]
impl From<CloudRetryConfig> for object_store::RetryConfig {
    fn from(value: CloudRetryConfig) -> Self {
        use std::time::Duration;

        use polars_core::config::verbose;

        let out = object_store::RetryConfig {
            backoff: object_store::BackoffConfig {
                init_backoff: value
                    .retry_init_backoff
                    .unwrap_or_else(|| DEFAULTS.backoff.init_backoff),
                max_backoff: value
                    .retry_max_backoff
                    .unwrap_or_else(|| DEFAULTS.backoff.max_backoff),
                base: value
                    .retry_base_multiplier
                    .map_or_else(|| DEFAULTS.backoff.base, |x| x.0),
            },
            max_retries: value.max_retries.unwrap_or_else(|| DEFAULTS.max_retries),
            retry_timeout: value
                .retry_timeout
                .unwrap_or_else(|| DEFAULTS.retry_timeout),
        };

        if verbose() {
            eprintln!("object-store retry config: {:?}", out)
        }

        return out;

        // Retry acts as a 'shock absorber' for the adaptive HTTP rate-limiter.
        // Two bounds matter for stability and convergence.
        // - Floor (earliest possible backoff exhaustion) = `max_retries` *
        //   `init_backoff`. Must be large enough to give the rate-limiter time
        //   to adapt.
        // - Ceiling = `retry_timeout`. Must cover convergence after an overshoot
        //   plus queue drain at the reduced rate.
        static DEFAULTS: LazyLock<object_store::RetryConfig> =
            LazyLock::new(|| object_store::RetryConfig {
                backoff: object_store::BackoffConfig {
                    init_backoff: Duration::from_millis(parse_env_var(
                        250,
                        "POLARS_CLOUD_RETRY_INIT_BACKOFF_MS",
                    )),
                    max_backoff: Duration::from_millis(parse_env_var(
                        5 * 1000,
                        "POLARS_CLOUD_RETRY_MAX_BACKOFF_MS",
                    )),
                    base: parse_env_var(2., "POLARS_CLOUD_RETRY_BASE_MULTIPLIER"),
                },
                max_retries: parse_env_var(8, "POLARS_CLOUD_MAX_RETRIES"),
                retry_timeout: Duration::from_millis(parse_env_var(
                    30 * 1000,
                    "POLARS_CLOUD_RETRY_TIMEOUT_MS",
                )),
            });

        fn parse_env_var<T: FromStr>(default: T, name: &'static str) -> T {
            std::env::var(name).map_or(default, |x| {
                x.parse::<T>()
                    .ok()
                    .unwrap_or_else(|| panic!("invalid value for {name}: {x}"))
            })
        }
    }
}

/// Rate-limit config publicly exposed through storage_options.
#[derive(Clone, Copy, Default, Debug, PartialEq, Hash, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct CloudDirectionalRateLimitConfig {
    pub init_rate: Option<u64>,
    pub floor_rate: Option<u64>,
    pub ceiling_rate: Option<u64>,
}

#[derive(Clone, Copy, Default, Debug, PartialEq, Hash, Eq)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct CloudRateLimitConfig {
    pub read: CloudDirectionalRateLimitConfig,
    pub write: CloudDirectionalRateLimitConfig,
}

#[cfg(feature = "http")]
pub(crate) fn try_build_http_header_map_from_items_slice<S: AsRef<str>>(
    headers: &[(S, S)],
) -> PolarsResult<HeaderMap> {
    use reqwest::header::{HeaderName, HeaderValue};

    let mut map = HeaderMap::with_capacity(headers.len());
    for (k, v) in headers {
        let (k, v) = (k.as_ref(), v.as_ref());
        map.insert(
            HeaderName::from_str(k).map_err(to_compute_err)?,
            HeaderValue::from_str(v).map_err(to_compute_err)?,
        );
    }

    Ok(map)
}

#[allow(dead_code)]
/// Parse an untyped configuration hashmap to a typed configuration for the given configuration key type.
fn parse_untyped_config<T, I: IntoIterator<Item = (impl AsRef<str>, impl Into<String>)>>(
    config: I,
) -> PolarsResult<Configs<T>>
where
    T: FromStr + Eq + std::hash::Hash,
{
    Ok(config
        .into_iter()
        // Silently ignores custom upstream storage_options
        .filter_map(|(key, val)| {
            T::from_str(key.as_ref().to_ascii_lowercase().as_str())
                .ok()
                .map(|typed_key| (typed_key, val.into()))
        })
        .collect::<Configs<T>>())
}

#[derive(Debug, Copy, Clone, PartialEq)]
pub enum CloudType {
    Aws,
    Azure,
    /// URI with 'file:' scheme
    File,
    /// Google cloud platform
    Gcp,
    Http,
    /// HuggingFace
    Hf,
    /// Externally registered scheme (e.g. hdfs:// as "hdfs")
    Ext(&'static str),
}

impl CloudType {
    pub fn from_cloud_scheme(scheme: CloudScheme) -> Self {
        match scheme {
            CloudScheme::Abfs
            | CloudScheme::Abfss
            | CloudScheme::Adl
            | CloudScheme::Az
            | CloudScheme::Azure => Self::Azure,

            CloudScheme::File | CloudScheme::FileNoHostname => Self::File,

            CloudScheme::Gcs | CloudScheme::Gs => Self::Gcp,

            CloudScheme::Hf => Self::Hf,

            CloudScheme::Http | CloudScheme::Https => Self::Http,

            CloudScheme::S3 | CloudScheme::S3a => Self::Aws,

            CloudScheme::Ext(scheme) => Self::Ext(scheme),
        }
    }

    /// The type of `path`, which for the `https://` form of an S3 path is that of S3.
    pub fn from_path(path: &PlRefPath) -> Option<Self> {
        #[cfg(feature = "aws")]
        if matches!(path.scheme(), Some(CloudScheme::Http | CloudScheme::Https))
            && crate::path_utils::s3_virtual_hosted_parts(path.strip_scheme()).is_some()
        {
            return Some(Self::Aws);
        }
        path.scheme().map(Self::from_cloud_scheme)
    }

    /// Whether Polars writes to paths of this type.
    ///
    /// Hugging Face paths are read-only. An external scheme needs a registered object
    /// store builder.
    pub fn is_writable(&self) -> bool {
        match self {
            Self::Aws => cfg!(feature = "aws"),
            Self::Azure => cfg!(feature = "azure"),
            Self::Gcp => cfg!(feature = "gcp"),
            Self::Http => cfg!(feature = "http"),
            Self::File => true,
            Self::Hf => false,
            #[cfg(feature = "cloud")]
            Self::Ext(scheme) => super::has_object_store_builder(scheme),
            #[cfg(not(feature = "cloud"))]
            Self::Ext(_) => false,
        }
    }
}

pub static USER_AGENT: &str = concat!("polars", "/", env!("CARGO_PKG_VERSION"),);

/// As `AmazonS3Builder::from_env`, but empty values count as unset, as in botocore.
#[cfg(feature = "aws")]
fn aws_env_config() -> impl Iterator<Item = (AmazonS3ConfigKey, String)> {
    std::env::vars_os().filter_map(|(key, value)| {
        let (key, value) = (key.to_str()?, value.to_str()?);
        if !key.starts_with("AWS_") || value.is_empty() {
            return None;
        }
        let key = key.to_ascii_lowercase().parse().ok()?;
        Some((key, value.to_string()))
    })
}

/// Whether the environment or the selected AWS profile sets the endpoint of S3 requests.
#[cfg(feature = "cloud")]
pub fn env_sets_s3_endpoint() -> bool {
    #[cfg(feature = "aws")]
    {
        use AmazonS3ConfigKey::{Endpoint, S3Endpoint};
        aws_env_config().any(|(key, _)| matches!(key, Endpoint | S3Endpoint))
            || (super::aws_profile::load_aws_profile(None)
                .values
                .endpoint_url)
                .is_some()
    }
    #[cfg(not(feature = "aws"))]
    false
}

/// HTTP client timeouts from the environment, in whole seconds. 0 disables a timeout.
#[cfg(any(feature = "aws", feature = "gcp", feature = "azure", feature = "http"))]
pub struct HttpTimeouts {
    /// DNS lookup, TCP connect and TLS handshake.
    pub connect: Option<std::time::Duration>,
    /// Wait for the response headers, then each gap between reads of the body. The header
    /// timer starts when the request is created, so it also limits sending a request body.
    pub read: Option<std::time::Duration>,
    /// One request attempt up to the end of the response body, whatever its progress.
    pub request: Option<std::time::Duration>,
}

#[cfg(any(feature = "aws", feature = "gcp", feature = "azure", feature = "http"))]
impl HttpTimeouts {
    fn from_env() -> Self {
        Self::from_env_or_read(0)
    }

    /// From the environment, with a default for the read timeout in seconds.
    pub fn from_env_or_read(default_read: u64) -> Self {
        fn secs(name: &str, default: u64) -> Option<std::time::Duration> {
            let secs = std::env::var(name).map_or(default, |x| {
                x.parse::<u64>()
                    .unwrap_or_else(|_| panic!("invalid value for {name}: {x}"))
            });
            (secs > 0).then(|| std::time::Duration::from_secs(secs))
        }

        Self {
            connect: secs("POLARS_HTTP_CONNECT_TIMEOUT_SECONDS", 10),
            read: secs("POLARS_HTTP_READ_TIMEOUT_SECONDS", default_read),
            request: secs("POLARS_HTTP_REQUEST_TIMEOUT_SECONDS", 0),
        }
    }
}

#[cfg(any(feature = "aws", feature = "gcp", feature = "azure", feature = "http"))]
pub(super) fn get_client_options() -> ClientOptions {
    use reqwest::header::HeaderValue;

    let HttpTimeouts {
        connect,
        read,
        request,
    } = HttpTimeouts::from_env();

    let opts = ClientOptions::new()
        .with_user_agent(HeaderValue::from_static(USER_AGENT))
        .with_allow_http(true)
        .with_dns_resolver(Arc::new(
            CachingResolver::new(DnsResolverConfig::from_env()),
        ));

    // `ClientOptions::new()` sets a connect and a request timeout of its own.
    let opts = match connect {
        Some(v) => opts.with_connect_timeout(v),
        None => opts.with_connect_timeout_disabled(),
    };
    let opts = match read {
        Some(v) => opts.with_read_timeout(v),
        None => opts.with_read_timeout_disabled(),
    };
    match request {
        Some(v) => opts.with_timeout(v),
        None => opts.with_timeout_disabled(),
    }
}

/// Logs the timeouts of a client, as set by the environment and `storage_options`.
#[cfg(any(feature = "aws", feature = "gcp", feature = "azure", feature = "http"))]
fn log_http_timeouts(get_config_value: impl Fn(object_store::ClientConfigKey) -> Option<String>) {
    use object_store::ClientConfigKey as K;

    let get = |key| get_config_value(key).unwrap_or_else(|| "disabled".to_string());
    eprintln!(
        "object-store http timeouts: connect: {}, read: {}, request: {}",
        get(K::ConnectTimeout),
        get(K::ReadTimeout),
        get(K::Timeout),
    );
}

impl CloudOptions {
    pub fn with_retry_config(mut self, retry_config: CloudRetryConfig) -> Self {
        self.retry_config = retry_config;
        self
    }

    pub fn with_rate_limit_config(mut self, rate_limit_config: CloudRateLimitConfig) -> Self {
        self.rate_limit_config = rate_limit_config;
        self
    }

    /// Options for storage that only `storage` gives access to.
    #[cfg(feature = "cloud")]
    pub fn vended(storage: Arc<super::vended::VendedStorage>) -> Self {
        Self {
            credential_provider: Some(PlCredentialProvider::Vended(storage)),
            ..Default::default()
        }
    }

    /// Fails if these options are not for the storage of the files at `urls`.
    pub fn check_locations<'a>(
        &self,
        urls: impl IntoIterator<Item = &'a PlRefPath>,
    ) -> PolarsResult<()> {
        #[cfg(feature = "cloud")]
        if let Some(PlCredentialProvider::Vended(storage)) = &self.credential_provider {
            return urls.into_iter().try_for_each(|url| storage.check(url));
        }
        let _ = urls;
        Ok(())
    }

    #[cfg(feature = "cloud")]
    pub fn with_credential_provider(
        mut self,
        credential_provider: Option<PlCredentialProvider>,
    ) -> Self {
        self.credential_provider = credential_provider;
        self
    }

    /// Set the configuration for AWS connections. This is the preferred API from rust.
    #[cfg(feature = "aws")]
    pub fn with_aws<I: IntoIterator<Item = (AmazonS3ConfigKey, impl Into<String>)>>(
        mut self,
        configs: I,
    ) -> Self {
        self.config = Some(CloudConfig::Aws(
            configs.into_iter().map(|(k, v)| (k, v.into())).collect(),
        ));
        self
    }

    /// Build the [`object_store::ObjectStore`] implementation for AWS.
    #[cfg(feature = "aws")]
    pub(crate) async fn build_aws(
        &self,
        url: PlRefPath,
        error_cx: ObjectStoreErrorContext,
        clear_cached_credentials: bool,
        rate_limiter: Option<&RateLimiter>,
    ) -> PolarsResult<object_store::aws::AmazonS3> {
        use object_store::client::ReqwestConnector;

        use super::credential_provider::IntoCredentialProvider;

        let opt_credential_provider =
            self.initialized_credential_provider(clear_cached_credentials)?;

        let mut builder = AmazonS3Builder::new();
        for (key, value) in aws_env_config() {
            builder = builder.with_config(key, value);
        }
        let mut builder = builder
            .with_client_options(get_client_options())
            .with_url(url.clone().to_string());

        if let Some(credential_provider) = &opt_credential_provider {
            let storage_update_options = parse_untyped_config::<AmazonS3ConfigKey, _>(
                credential_provider
                    .storage_update_options()?
                    .into_iter()
                    .map(|(k, v)| (k, v.to_string())),
            )?;

            for (key, value) in storage_update_options {
                builder = builder.with_config(key, value);
            }
        }

        // A Python provider may step aside.
        let provider_signs = match &opt_credential_provider {
            #[cfg(feature = "python")]
            Some(PlCredentialProvider::Python(object)) => {
                polars_utils::python_stack::attach(|py| {
                    let Ok(func_object) = object
                        .unwrap_as_provider_ref()
                        .getattr(py, "_can_use_as_provider")
                    else {
                        return PolarsResult::Ok(true);
                    };

                    Ok(func_object.call0(py)?.extract::<bool>(py).unwrap())
                })?
            },
            provider => provider.is_some(),
        };

        // The selected profile's keys, region and endpoint, for what is still unset.
        let requested_profile = match &self.credential_provider {
            Some(PlCredentialProvider::AutoInit(
                super::credential_provider::AutoInitConfig::Aws {
                    profile_name: Some(name),
                    ..
                },
            )) => Some(name.to_string()),
            _ => None,
        };
        let profile = super::aws_profile::load_aws_profile(requested_profile.as_deref());
        // The last value wins, as when the options are applied below.
        let from_options = |key: AmazonS3ConfigKey| match &self.config {
            Some(CloudConfig::Aws(options)) => options
                .iter()
                .rev()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| v.clone()),
            _ => None,
        };
        // Options win over the environment.
        let option =
            |key: AmazonS3ConfigKey| from_options(key).or_else(|| builder.get_config_value(&key));
        let unsigned = option(AmazonS3ConfigKey::SkipSignature).is_some_and(|v| is_true(&v));
        let endpoint_set = option(AmazonS3ConfigKey::Endpoint).is_some()
            || option(AmazonS3ConfigKey::S3Endpoint).is_some();
        let mut has_credentials = provider_signs;
        if !provider_signs && !unsigned {
            let (key_id, secret_key) = (
                from_options(AmazonS3ConfigKey::AccessKeyId),
                from_options(AmazonS3ConfigKey::SecretAccessKey),
            );
            let static_provider = |credential| -> object_store::aws::AwsCredentialProvider {
                Arc::new(object_store::StaticCredentialProvider::new(credential))
            };
            let credential = if key_id.is_some() || secret_key.is_some() {
                // No session token from the environment, which may be for another endpoint.
                key_id
                    .zip(secret_key)
                    .map(|(key_id, secret_key)| AwsCredential {
                        key_id,
                        secret_key,
                        token: from_options(AmazonS3ConfigKey::Token),
                    })
                    .map(static_provider)
            } else if option(AmazonS3ConfigKey::AccessKeyId).is_some()
                && (requested_profile.is_none() || profile.values.credential().is_none())
            {
                // Keys in the environment, unless the options name a profile with keys.
                None
            } else {
                // Web identity comes before the profile, unless the options name a profile.
                let web_identity = requested_profile.is_none()
                    && option(AmazonS3ConfigKey::WebIdentityTokenFile).is_some()
                    && option(AmazonS3ConfigKey::RoleArn).is_some();
                // Read by the AWS SDK, such as SSO.
                #[cfg(feature = "aws-config")]
                let native = match profile.source(web_identity) {
                    Some(source) if super::aws_native::resolves(source) => {
                        let region = option(AmazonS3ConfigKey::Region)
                            .or_else(|| option(AmazonS3ConfigKey::DefaultRegion))
                            .or_else(|| profile.values.region.clone());
                        let provider =
                            super::aws_native::profile_provider(&profile, source, region).await?;
                        Some(provider.into_aws_provider())
                    },
                    _ => None,
                };
                #[cfg(not(feature = "aws-config"))]
                let native: Option<object_store::aws::AwsCredentialProvider> = None;
                if native.is_some() {
                    native
                } else if let Some(err) = profile.error(web_identity) {
                    return Err(err);
                } else {
                    (profile.values.credential())
                        .filter(|_| !web_identity)
                        .map(static_provider)
                }
            };
            if let Some(provider) = credential {
                // Replaces partial credentials in the environment, such as a session token.
                builder = builder.with_credentials(provider);
                has_credentials = true;
            }
        }
        // A Python provider object may use another profile; its own region and endpoint apply.
        let same_profile = !provider_signs
            || matches!(
                self.credential_provider,
                Some(PlCredentialProvider::AutoInit(_))
            );
        if let Some(endpoint) =
            (profile.values.endpoint_url.as_ref()).filter(|_| !provider_signs && !endpoint_set)
        {
            builder = builder.with_config(AmazonS3ConfigKey::Endpoint, endpoint);
        }
        if let Some(region) = profile.values.region.as_ref().filter(|_| same_profile) {
            if builder
                .get_config_value(&AmazonS3ConfigKey::Region)
                .is_none()
            {
                builder = builder.with_config(AmazonS3ConfigKey::Region, region);
            }
        }

        if let Some(options) = &self.config {
            let CloudConfig::Aws(options) = options else {
                panic!("impl error: cloud type mismatch")
            };
            for (key, value) in options {
                builder = builder.with_config(*key, value);
            }
        }

        // Object store panics on an endpoint that its HTTP client or its signer cannot parse: the S3
        // one, else the generic one, else the one it makes from the region.
        let endpoint = (builder.get_config_value(&AmazonS3ConfigKey::S3Endpoint))
            .or_else(|| builder.get_config_value(&AmazonS3ConfigKey::Endpoint));
        if let Some(endpoint) = &endpoint {
            polars_ensure!(is_url(endpoint), ComputeError: "AWS endpoint '{}' is not a URL", endpoint);
        }

        if polars_core::config::verbose() {
            log_http_timeouts(|key| builder.get_config_value(&AmazonS3ConfigKey::Client(key)));
        }

        if builder
            .get_config_value(&AmazonS3ConfigKey::DefaultRegion)
            .is_none()
            && builder
                .get_config_value(&AmazonS3ConfigKey::Region)
                .is_none()
        {
            let bucket = crate::cloud::CloudLocation::new(url.clone(), false)?.bucket;
            let region = {
                let mut bucket_region = BUCKET_REGION.lock().unwrap();
                bucket_region.get(bucket.as_str()).cloned()
            };

            match region {
                Some(region) => {
                    builder = builder.with_config(AmazonS3ConfigKey::Region, region.as_str())
                },
                None => {
                    if builder
                        .get_config_value(&AmazonS3ConfigKey::Endpoint)
                        .is_some()
                    {
                        // Set a default value if the endpoint is not aws.
                        // See: #13042
                        builder = builder.with_config(AmazonS3ConfigKey::Region, "us-east-1");
                    } else {
                        polars_warn!(
                            "'(default_)region' not set; polars will try to get it from bucket\n\nSet the region manually to silence this warning."
                        );
                        // After an error, the store is rebuilt with another lookup.
                        if let Some(region) = bucket_region(&url, false).await? {
                            builder = builder.with_config(AmazonS3ConfigKey::Region, region)
                        }
                    }
                },
            };
        };

        // S3 Express and web identity have hosts of their own, also with an endpoint. Other
        // credentials win over web identity.
        let get = |key| builder.get_config_value(&key);
        let is_express = get(AmazonS3ConfigKey::S3Express).is_some_and(|v| is_true(&v));
        let is_web_identity = !has_credentials
            && get(AmazonS3ConfigKey::AccessKeyId).is_none()
            && get(AmazonS3ConfigKey::SecretAccessKey).is_none()
            && get(AmazonS3ConfigKey::WebIdentityTokenFile).is_some()
            && get(AmazonS3ConfigKey::RoleArn).is_some()
            && get(AmazonS3ConfigKey::StsEndpoint).is_none();
        if let Some(region) = get(AmazonS3ConfigKey::Region)
            && (endpoint.is_none() || !unsigned && (is_express || is_web_identity))
        {
            polars_ensure!(
                is_aws_region(&region),
                ComputeError: "AWS region '{}' is not valid", region
            );
        }

        let builder = builder.with_retry(self.retry_config.into());

        let opt_credential_provider = opt_credential_provider.filter(|_| provider_signs);

        let builder = if let Some(credential_provider) = opt_credential_provider {
            builder.with_credentials(credential_provider.into_aws_provider())
        } else {
            builder
        };

        let builder = if builder
            .get_config_value(&AmazonS3ConfigKey::Checksum)
            .is_none()
        {
            // AWS default checksum, which is also more efficient than SHA256.
            builder.with_checksum_algorithm(object_store::aws::Checksum::CRC64NVME)
        } else {
            builder
        };

        // Insert HTTP middleware with rate-limiter.
        let builder = match &rate_limiter {
            Some(rate_limiter) => {
                let paced_http_connector =
                    PacedHttpConnector::new(Box::new(ReqwestConnector::default()), rate_limiter);
                builder.with_http_connector(paced_http_connector)
            },
            None => builder,
        };

        let out = builder
            .with_unsigned_payload(true)
            .build()
            .map_err(|e| error_cx.attach_err_info(e))?;

        Ok(out)
    }

    /// Set the configuration for Azure connections. This is the preferred API from rust.
    #[cfg(feature = "azure")]
    pub fn with_azure<I: IntoIterator<Item = (AzureConfigKey, impl Into<String>)>>(
        mut self,
        configs: I,
    ) -> Self {
        self.config = Some(CloudConfig::Azure(
            configs.into_iter().map(|(k, v)| (k, v.into())).collect(),
        ));
        self
    }

    /// Build the [`object_store::ObjectStore`] implementation for Azure.
    #[cfg(feature = "azure")]
    pub(crate) fn build_azure(
        &self,
        url: PlRefPath,
        error_cx: ObjectStoreErrorContext,
        clear_cached_credentials: bool,
        rate_limiter: Option<&RateLimiter>,
    ) -> PolarsResult<impl object_store::ObjectStore> {
        use object_store::client::ReqwestConnector;

        use super::credential_provider::IntoCredentialProvider;

        let verbose = polars_core::config::verbose();

        // The credential provider `self.credentials` is prioritized if it is set. We also need
        // `from_env()` as it may source environment configured storage account name.
        let mut builder =
            MicrosoftAzureBuilder::from_env().with_client_options(get_client_options());

        if let Some(options) = &self.config {
            let CloudConfig::Azure(options) = options else {
                panic!("impl error: cloud type mismatch")
            };
            for (key, value) in options.iter() {
                builder = builder.with_config(*key, value);
            }
        }

        if verbose {
            log_http_timeouts(|key| builder.get_config_value(&AzureConfigKey::Client(key)));
        }

        let builder = builder
            .with_url(url.to_string())
            .with_retry(self.retry_config.into());

        let builder =
            if let Some(v) = self.initialized_credential_provider(clear_cached_credentials)? {
                if verbose {
                    eprintln!(
                        "[CloudOptions::build_azure]: Using credential provider {:?}",
                        v
                    );
                }
                builder.with_credentials(v.into_azure_provider())
            } else {
                builder
            };

        // Insert HTTP middleware with rate-limiter.
        let builder = match &rate_limiter {
            Some(rate_limiter) => {
                let paced_http_connector =
                    PacedHttpConnector::new(Box::new(ReqwestConnector::default()), rate_limiter);
                builder.with_http_connector(paced_http_connector)
            },
            None => builder,
        };

        let out = builder.build().map_err(|e| error_cx.attach_err_info(e))?;

        Ok(out)
    }

    /// Set the configuration for GCP connections. This is the preferred API from rust.
    #[cfg(feature = "gcp")]
    pub fn with_gcp<I: IntoIterator<Item = (GoogleConfigKey, impl Into<String>)>>(
        mut self,
        configs: I,
    ) -> Self {
        self.config = Some(CloudConfig::Gcp(
            configs.into_iter().map(|(k, v)| (k, v.into())).collect(),
        ));
        self
    }

    /// Build the [`object_store::ObjectStore`] implementation for GCP.
    #[cfg(feature = "gcp")]
    pub(crate) fn build_gcp(
        &self,
        url: PlRefPath,
        error_cx: ObjectStoreErrorContext,
        clear_cached_credentials: bool,
        rate_limiter: Option<&RateLimiter>,
    ) -> PolarsResult<impl object_store::ObjectStore> {
        use object_store::client::ReqwestConnector;

        use super::credential_provider::IntoCredentialProvider;

        let credential_provider = self.initialized_credential_provider(clear_cached_credentials)?;

        let builder = if credential_provider.is_none() {
            GoogleCloudStorageBuilder::from_env()
        } else {
            GoogleCloudStorageBuilder::new()
        };

        let mut builder = builder.with_client_options(get_client_options());

        if let Some(options) = &self.config {
            let CloudConfig::Gcp(options) = options else {
                panic!("impl error: cloud type mismatch")
            };
            for (key, value) in options.iter() {
                builder = builder.with_config(*key, value);
            }
        }

        if polars_core::config::verbose() {
            log_http_timeouts(|key| builder.get_config_value(&GoogleConfigKey::Client(key)));
        }

        let builder = builder
            .with_url(url.to_string())
            .with_retry(self.retry_config.into());

        let builder = if let Some(v) = credential_provider {
            builder.with_credentials(v.into_gcp_provider())
        } else {
            builder
        };

        // Insert HTTP middleware with rate-limiter.
        let builder = match &rate_limiter {
            Some(rate_limiter) => {
                let paced_http_connector =
                    PacedHttpConnector::new(Box::new(ReqwestConnector::default()), rate_limiter);
                builder.with_http_connector(paced_http_connector)
            },
            None => builder,
        };

        let out = builder.build().map_err(|e| error_cx.attach_err_info(e))?;

        Ok(out)
    }

    #[cfg(feature = "http")]
    fn http_client_options(&self, url: &PlRefPath) -> PolarsResult<object_store::ClientOptions> {
        let mut opts = super::get_client_options();
        if url.scheme() == Some(CloudScheme::Http)
            && polars_config::config().http_skip_system_certificates()
        {
            opts = opts.with_no_system_certificates(true);
        }
        if let Some(CloudConfig::Http { headers }) = &self.config {
            opts = opts.with_default_headers(try_build_http_header_map_from_items_slice(
                headers.as_slice(),
            )?);
        }
        if polars_core::config::verbose() {
            log_http_timeouts(|key| opts.get_config_value(&key));
        }
        Ok(opts)
    }

    /// Builds a store for `url` only.
    #[cfg(feature = "http")]
    pub fn build_http(&self, url: PlRefPath) -> PolarsResult<impl object_store::ObjectStore> {
        let out = object_store::http::HttpBuilder::new()
            .with_url(url.to_string())
            .with_client_options(self.http_client_options(&url)?)
            .build()
            .map_err(|e| ObjectStoreErrorContext::new(url).attach_err_info(e))?;

        Ok(out)
    }

    /// Builds a store for all URLs on `base_url` (`scheme://authority`).
    #[cfg(feature = "http")]
    pub(crate) fn build_http_origin(&self, base_url: PlRefPath) -> PolarsResult<HttpOriginStore> {
        let out = HttpOriginStore::new(base_url.as_str(), self.http_client_options(&base_url)?)
            .map_err(|e| ObjectStoreErrorContext::new(base_url).attach_err_info(e))?;

        Ok(out)
    }

    /// Parse a configuration from a Hashmap. This is the interface from Python.
    #[allow(unused_variables)]
    pub fn from_untyped_config<I: IntoIterator<Item = (impl AsRef<str>, impl Into<String>)>>(
        scheme: Option<CloudScheme>,
        config: I,
    ) -> PolarsResult<Self> {
        match scheme.map_or(CloudType::File, CloudType::from_cloud_scheme) {
            CloudType::Aws => {
                #[cfg(feature = "aws")]
                {
                    parse_untyped_config::<AmazonS3ConfigKey, _>(config)
                        .map(|aws| Self::default().with_aws(aws))
                }
                #[cfg(not(feature = "aws"))]
                {
                    polars_bail!(ComputeError: "'aws' feature is not enabled");
                }
            },
            CloudType::Azure => {
                #[cfg(feature = "azure")]
                {
                    parse_untyped_config::<AzureConfigKey, _>(config)
                        .map(|azure| Self::default().with_azure(azure))
                }
                #[cfg(not(feature = "azure"))]
                {
                    polars_bail!(ComputeError: "'azure' feature is not enabled");
                }
            },
            CloudType::File => Ok(Self::default()),
            CloudType::Http => Ok(Self::default()),
            CloudType::Gcp => {
                #[cfg(feature = "gcp")]
                {
                    parse_untyped_config::<GoogleConfigKey, _>(config)
                        .map(|gcp| Self::default().with_gcp(gcp))
                }
                #[cfg(not(feature = "gcp"))]
                {
                    polars_bail!(ComputeError: "'gcp' feature is not enabled");
                }
            },
            CloudType::Hf => {
                #[cfg(feature = "http")]
                {
                    use polars_core::config;

                    use crate::path_utils::resolve_homedir;

                    let mut this = Self::default();
                    let mut token = None;
                    let verbose = config::verbose();

                    for (i, (k, v)) in config.into_iter().enumerate() {
                        let (k, v) = (k.as_ref(), v.into());

                        if i == 0 && k == "token" {
                            if verbose {
                                eprintln!("HF token sourced from storage_options");
                            }
                            token = Some(v);
                        } else {
                            polars_bail!(ComputeError: "unknown configuration key for HF: {}", k)
                        }
                    }

                    token = token
                        .or_else(|| {
                            let v = std::env::var("HF_TOKEN").ok();
                            if v.is_some() && verbose {
                                eprintln!("HF token sourced from HF_TOKEN env var");
                            }
                            v
                        })
                        .or_else(|| {
                            let hf_home = std::env::var("HF_HOME");
                            let hf_home = hf_home.as_deref();
                            let hf_home = hf_home.unwrap_or("~/.cache/huggingface");
                            let hf_home = resolve_homedir(hf_home);
                            let cached_token_path = hf_home.join("token");

                            let v = std::string::String::from_utf8(
                                std::fs::read(&cached_token_path).ok()?,
                            )
                            .ok()
                            .filter(|x| !x.is_empty());

                            if v.is_some() && verbose {
                                eprintln!("HF token sourced from {:?}", cached_token_path);
                            }

                            v
                        });

                    if let Some(v) = token {
                        this.config = Some(CloudConfig::Http {
                            headers: vec![("Authorization".into(), format!("Bearer {v}"))],
                        })
                    }

                    Ok(this)
                }
                #[cfg(not(feature = "http"))]
                {
                    polars_bail!(ComputeError: "'http' feature is not enabled");
                }
            },
            CloudType::Ext(_) => {
                let pairs: Vec<(String, String)> = config
                    .into_iter()
                    .map(|(k, v)| (k.as_ref().to_string(), v.into()))
                    .collect();

                Ok(Self {
                    config: if pairs.is_empty() {
                        None
                    } else {
                        Some(CloudConfig::Ext { options: pairs })
                    },
                    ..Self::default()
                })
            },
        }
    }

    /// Python passes a credential provider builder that needs to be called to get the actual credential
    /// provider.
    #[cfg(feature = "cloud")]
    fn initialized_credential_provider(
        &self,
        clear_cached_credentials: bool,
    ) -> PolarsResult<Option<PlCredentialProvider>> {
        if let Some(v) = self.credential_provider.clone() {
            v.try_into_initialized(clear_cached_credentials)
        } else {
            Ok(None)
        }
    }
}

#[cfg(feature = "cloud")]
#[cfg(test)]
mod tests {
    use hashbrown::HashMap;

    use super::parse_untyped_config;

    #[cfg(feature = "aws")]
    #[test]
    fn test_parse_untyped_config() {
        use object_store::aws::AmazonS3ConfigKey;

        let aws_config = [
            ("aws_secret_access_key", "a_key"),
            ("aws_s3_allow_unsafe_rename", "true"),
        ]
        .into_iter()
        .collect::<HashMap<_, _>>();
        let aws_keys = parse_untyped_config::<AmazonS3ConfigKey, _>(aws_config)
            .expect("Parsing keys shouldn't have thrown an error");

        assert_eq!(
            aws_keys.first().unwrap().0,
            AmazonS3ConfigKey::SecretAccessKey
        );
        assert_eq!(aws_keys.len(), 1);

        let aws_config = [
            ("AWS_SECRET_ACCESS_KEY", "a_key"),
            ("aws_s3_allow_unsafe_rename", "true"),
        ]
        .into_iter()
        .collect::<HashMap<_, _>>();
        let aws_keys = parse_untyped_config::<AmazonS3ConfigKey, _>(aws_config)
            .expect("Parsing keys shouldn't have thrown an error");

        assert_eq!(
            aws_keys.first().unwrap().0,
            AmazonS3ConfigKey::SecretAccessKey
        );
        assert_eq!(aws_keys.len(), 1);
    }
}
