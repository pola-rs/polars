//! Access to storage that another party, such as a catalog, gives for one location.
use std::fmt;
use std::hash::{Hash, Hasher};
use std::marker::PhantomData;
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use object_store::client::{ClientConfigKey, ReqwestConnector};
use object_store::{CredentialProvider, ObjectStore};
use polars_error::{PolarsError, PolarsResult, polars_bail, polars_ensure, polars_err};
use polars_utils::pl_path::PlRefPath;

use super::credential_provider::ObjectStoreCredential;
use super::http_rate_limit::{PacedHttpConnector, RateLimiter};
use super::{CloudRetryConfig, CloudType, ObjectStoreErrorContext, get_client_options};

/// Renewal starts this long before the credentials expire.
const RENEW_BEFORE_EXPIRY_SECONDS: u64 = 60;
/// The wait after a failed renewal.
const RETRY_SECONDS: u64 = 10;
/// The number of earlier credentials that are kept out of errors.
const MAX_PREVIOUS: usize = 8;

/// For storage with a [`VendedOrigin`].
pub const ORIGIN_HINT: &str = "The storage credentials came from the catalog.";

/// Credentials, and when they expire in seconds since the epoch.
#[derive(Clone)]
pub struct VendedCredential {
    credential: ObjectStoreCredential,
    keys: VendedKeys,
    expires_at: Option<u64>,
}

#[derive(Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum VendedKeys {
    S3 {
        key_id: String,
        secret_key: String,
        token: Option<String>,
    },
    Azure {
        sas: String,
    },
    Google {
        token: String,
    },
}

impl VendedCredential {
    /// Errors do not quote the keys.
    pub fn new(keys: VendedKeys) -> PolarsResult<Self> {
        let parts = match &keys {
            VendedKeys::S3 {
                key_id,
                secret_key,
                token,
            } => [Some(key_id), Some(secret_key), token.as_ref()],
            VendedKeys::Azure { sas: text } | VendedKeys::Google { token: text } => {
                [Some(text), None, None]
            },
        };
        // Object store panics on a character that a header cannot have.
        let is_valid =
            |text: &String| !text.is_empty() && text.bytes().all(|b| b.is_ascii_graphic());
        polars_ensure!(
            parts.into_iter().flatten().all(is_valid),
            ComputeError: "the storage credentials are not valid text"
        );
        #[allow(unreachable_patterns)]
        let credential = match &keys {
            #[cfg(feature = "aws")]
            VendedKeys::S3 {
                key_id,
                secret_key,
                token,
            } => ObjectStoreCredential::Aws(Arc::new(object_store::aws::AwsCredential {
                key_id: key_id.clone(),
                secret_key: secret_key.clone(),
                token: token.clone(),
            })),
            #[cfg(feature = "azure")]
            VendedKeys::Azure { sas } => {
                let pairs = object_store::azure::split_sas(sas).map_err(
                    |_| polars_err!(ComputeError: "the storage credentials are not a valid SAS token"),
                )?;
                ObjectStoreCredential::Azure(Arc::new(
                    object_store::azure::AzureCredential::SASToken(pairs),
                ))
            },
            #[cfg(feature = "gcp")]
            VendedKeys::Google { token } => {
                ObjectStoreCredential::Gcp(Arc::new(object_store::gcp::GcpCredential {
                    bearer: token.clone(),
                }))
            },
            _ => polars_bail!(ComputeError: "this build of Polars cannot read this storage"),
        };
        Ok(Self {
            credential,
            keys,
            expires_at: None,
        })
    }

    pub fn expires_at(&self) -> Option<u64> {
        self.expires_at
    }

    /// In seconds since the epoch. `None` if the server does not tell.
    pub fn with_expiry(mut self, expires_at: Option<u64>) -> Self {
        self.expires_at = expires_at;
        self
    }
}

pub type Renewed = Pin<Box<dyn Future<Output = PolarsResult<VendedCredential>> + Send>>;

/// What does not change when the credentials are renewed.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct VendedScope {
    /// The files that the credentials are for: a prefix of their URLs.
    pub prefix: Option<String>,
    pub cloud: VendedCloud,
}

/// The storage that the credentials are for.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub enum VendedCloud {
    S3 {
        /// For storage outside AWS.
        endpoint: Option<String>,
        region: Option<String>,
    },
    Azure {
        /// The host of the storage account.
        host: String,
    },
    Google,
}

impl VendedCloud {
    fn cloud_type(&self) -> CloudType {
        match self {
            Self::S3 { .. } => CloudType::Aws,
            Self::Azure { .. } => CloudType::Azure,
            Self::Google => CloudType::Gcp,
        }
    }
}

/// The table that the credentials are for. Other processes find its catalog by name.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub struct VendedOrigin {
    pub catalog: String,
    /// The parts of its namespace, and its name.
    pub table: Vec<String>,
    pub uuid: Option<String>,
    /// The directory of the table.
    pub location: String,
}

/// Gets new credentials for the same table and scope.
pub type RenewFn = fn(VendedOrigin, VendedScope) -> Renewed;

static RENEW: OnceLock<RenewFn> = OnceLock::new();

/// Sets how storage that came from another process renews its credentials. The first call counts.
pub fn set_renew_fn(renew: RenewFn) {
    let _ = RENEW.set(renew);
}

/// Storage credentials of another party. The environment only gives timeouts, proxies and retries.
pub struct VendedStorage {
    scope: VendedScope,
    /// Without one, other processes cannot use this.
    origin: Option<VendedOrigin>,
    id: u64,
    hint: &'static str,
    renew: Box<dyn Fn() -> Renewed + Send + Sync>,
    renewing: tokio::sync::Mutex<()>,
    /// Never locked during a renewal.
    latest: Mutex<Latest>,
}

struct Latest {
    credential: VendedCredential,
    /// Requests in flight may still use these. Newest first.
    previous: Vec<ObjectStoreCredential>,
    /// Of the last renewal, also one that failed.
    since: u64,
    renew_at: Option<u64>,
    /// Whether the storage refused the credentials.
    refused: bool,
    /// Goes up with each change of the credentials.
    version: usize,
    /// Why there are no valid credentials.
    failed: Option<PolarsError>,
}

impl VendedStorage {
    /// `renew` gets new credentials for the same scope.
    pub fn new(
        scope: VendedScope,
        credential: VendedCredential,
        hint: &'static str,
        renew: impl Fn() -> Renewed + Send + Sync + 'static,
    ) -> PolarsResult<Self> {
        let is_match = match (&scope.cloud, &credential.credential) {
            #[cfg(feature = "aws")]
            (VendedCloud::S3 { .. }, ObjectStoreCredential::Aws(_)) => true,
            #[cfg(feature = "azure")]
            (VendedCloud::Azure { .. }, ObjectStoreCredential::Azure(_)) => true,
            #[cfg(feature = "gcp")]
            (VendedCloud::Google, ObjectStoreCredential::Gcp(_)) => true,
            _ => false,
        };
        polars_ensure!(is_match, ComputeError: "the storage credentials are not for the storage of the table");
        // The store panics on an address that its HTTP client cannot parse.
        #[cfg(feature = "aws")]
        if let VendedCloud::S3 {
            endpoint: Some(endpoint),
            ..
        } = &scope.cloud
        {
            polars_ensure!(
                super::options::is_url(endpoint),
                ComputeError: "the catalog gives an address for its storage that is not valid"
            );
        }
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        Ok(Self {
            scope,
            origin: None,
            id: NEXT_ID.fetch_add(1, Ordering::Relaxed),
            hint,
            renew: Box::new(renew),
            renewing: Default::default(),
            latest: Mutex::new(Latest::new(credential, now())),
        })
    }

    /// Lets other processes use this.
    pub fn with_origin(mut self, origin: Option<VendedOrigin>) -> Self {
        self.origin = origin;
        self
    }

    /// Of this storage only, as two logins can have different access.
    pub(super) fn id(&self) -> u64 {
        self.id
    }

    fn latest(&self) -> MutexGuard<'_, Latest> {
        // It is whole, also after a panic.
        self.latest.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub fn scope(&self) -> &VendedScope {
        &self.scope
    }

    pub(super) fn hint(&self) -> &'static str {
        self.hint
    }

    /// After a refusal, the next request renews credentials that are not new.
    pub(super) fn renew_next(&self) {
        self.latest().renew_next(now());
    }

    /// `text` without the credentials.
    pub(super) fn redact(&self, text: &str) -> String {
        fn secrets(credential: &ObjectStoreCredential) -> Vec<String> {
            match credential {
                #[cfg(feature = "aws")]
                ObjectStoreCredential::Aws(c) => {
                    (c.token.iter().chain([&c.secret_key]).cloned()).collect()
                },
                #[cfg(feature = "azure")]
                ObjectStoreCredential::Azure(c) => match c.as_ref() {
                    object_store::azure::AzureCredential::SASToken(pairs) => (pairs.iter())
                        .filter(|(key, _)| key == "sig")
                        .map(|(_, value)| value.clone())
                        .collect(),
                    _ => vec![],
                },
                #[cfg(feature = "gcp")]
                ObjectStoreCredential::Gcp(c) => vec![c.bearer.clone()],
                ObjectStoreCredential::None => vec![],
            }
        }
        let latest = self.latest();
        ([&latest.credential.credential]
            .into_iter()
            .chain(&latest.previous))
        .flat_map(secrets)
        // A short one would match other text.
        .filter(|secret| secret.len() >= 8)
        .flat_map(|secret| {
            // As in a URL.
            let encoded = secret.replace('+', "%2B").replace('/', "%2F");
            [encoded.replace('=', "%3D"), secret]
        })
        .fold(text.to_string(), |text, secret| {
            text.replace(&secret, "<credential>")
        })
    }

    pub fn replace(&self, credential: VendedCredential) {
        self.latest().set(credential, now());
    }

    /// Fails if the credentials are not for the file at `url`.
    pub fn check(&self, url: &PlRefPath) -> PolarsResult<()> {
        let VendedScope { prefix, cloud } = &self.scope;
        let has_host = match cloud {
            VendedCloud::Azure { host } => azure_host_of(url.as_str()) == Some(host),
            VendedCloud::S3 { .. } | VendedCloud::Google => true,
        };
        let is_match = cloud_type(url) == cloud.cloud_type()
            && has_host
            && (prefix.as_ref()).is_none_or(|prefix| has_prefix(url.as_str(), prefix));
        if !is_match {
            let url = without_secrets(url.as_str());
            return Err(polars_err!(
                ComputeError: "the table has a file outside the storage that the credentials of the catalog are for: {url}"
            )
            .with_hint(self.hint));
        }
        Ok(())
    }

    /// The credentials, renewed if they expire soon or were refused.
    async fn get(&self, now: impl Fn() -> u64) -> PolarsResult<ObjectStoreCredential> {
        let is_usable = {
            let latest = self.latest();
            if !latest.is_due(now()) {
                return latest.get();
            }
            !latest.refused && !latest.is_expired(now())
        };
        // One request renews. The others wait only if they have to.
        let _renewing = if is_usable {
            match self.renewing.try_lock() {
                Ok(guard) => guard,
                Err(_) => return self.latest().get(),
            }
        } else {
            self.renewing.lock().await
        };
        let version = {
            let latest = self.latest();
            if !latest.is_due(now()) {
                return latest.get();
            }
            latest.version
        };
        let renewed = (self.renew)().await;
        let mut latest = self.latest();
        // Not over newer ones of another statement.
        if latest.version == version {
            // After the renewal, which may have taken a while.
            let now = now();
            latest.renewed(renewed, now);
            if polars_config::config().verbose()
                && latest.version != version
                && !latest.is_expired(now)
            {
                let table = self.origin.as_ref().map(|origin| origin.table.join("."));
                let table = table.map(|table| format!(" of table '{table}'"));
                eprintln!("renewed storage credentials{}", table.unwrap_or_default());
            }
        }
        latest.get()
    }
}

impl Latest {
    fn new(credential: VendedCredential, now: u64) -> Self {
        // Credentials with little time left are used until they expire.
        let renew_at = credential.expires_at.map(|expires_at| {
            match expires_at.saturating_sub(RENEW_BEFORE_EXPIRY_SECONDS) {
                renew_at if renew_at > now => renew_at,
                _ => expires_at,
            }
        });
        Self {
            credential,
            previous: vec![],
            since: now,
            renew_at,
            refused: false,
            version: 0,
            failed: None,
        }
    }

    fn set(&mut self, credential: VendedCredential, now: u64) {
        let old = std::mem::replace(self, Self::new(credential, now));
        self.version = old.version + 1;
        self.previous = old.previous;
        self.previous.insert(0, old.credential.credential);
        self.previous.truncate(MAX_PREVIOUS);
    }

    fn renew_next(&mut self, now: u64) {
        if now >= self.since + RETRY_SECONDS {
            self.renew_at = Some(now);
            self.refused = true;
        }
    }

    fn is_due(&self, now: u64) -> bool {
        self.renew_at.is_some_and(|renew_at| renew_at <= now)
    }

    fn is_expired(&self, now: u64) -> bool {
        (self.credential.expires_at).is_some_and(|expires_at| expires_at <= now)
    }

    fn get(&self) -> PolarsResult<ObjectStoreCredential> {
        match &self.failed {
            Some(e) => Err(e.wrap_msg(str::to_owned)),
            None => Ok(self.credential.credential.clone()),
        }
    }

    fn renewed(&mut self, renewed: PolarsResult<VendedCredential>, now: u64) {
        let retry_at = Some(now + RETRY_SECONDS);
        // Also after a refusal, which may be about one file.
        let has_better = !self.is_expired(now);
        let renewed = renewed.and_then(|new| {
            let is_expired = new.expires_at.is_some_and(|expires_at| expires_at <= now);
            polars_ensure!(!(has_better && is_expired), ComputeError: "the new ones have expired");
            Ok(new)
        });
        match renewed {
            Ok(credential) => {
                self.set(credential, now);
                if self.is_due(now) {
                    self.renew_at = retry_at;
                }
            },
            Err(e) => {
                self.since = now;
                self.refused = false;
                if self.is_expired(now) {
                    // Requests that wait for this renewal fail too.
                    self.renew_at = retry_at;
                    self.failed = Some(e);
                    return;
                }
                if polars_config::config().verbose() {
                    eprintln!("cannot renew storage credentials, retried soon: {e}");
                }
                let expires_at = self.credential.expires_at;
                self.renew_at = expires_at.and(retry_at.min(expires_at));
            },
        }
    }
}

impl VendedStorage {
    /// A store for the files on the server or bucket of `url`.
    pub(super) async fn build(
        self: Arc<Self>,
        url: &PlRefPath,
        retry_config: CloudRetryConfig,
        error_cx: ObjectStoreErrorContext,
        rate_limiter: Option<&RateLimiter>,
    ) -> PolarsResult<Arc<dyn ObjectStore>> {
        self.check(url)?;
        // As `get_client_options`, but Azure and Google send their credentials as they are.
        let is_http = matches!(&self.scope.cloud, VendedCloud::S3 { endpoint: Some(endpoint), .. }
            if endpoint.starts_with("http:"));
        let mut client_options = get_client_options().with_allow_http(is_http);
        if is_http {
            // A proxy could read the credentials.
            client_options = client_options
                .with_proxy_url("http://localhost")
                .with_proxy_excludes("*,0.0.0.0/0,::/0");
        }
        macro_rules! finish {
            ($builder:expr, $key:ty, $credential:ty) => {{
                let mut builder = $builder.with_client_options(client_options);
                for (key, value) in client_env::<$key>(is_http) {
                    builder = builder.with_config(key, value);
                }
                let builder = builder
                    .with_url(url.to_string())
                    .with_retry(retry_config.into())
                    .with_credentials(Arc::new(Provider::<$credential>(self.clone(), PhantomData)));
                let builder = match rate_limiter {
                    Some(rate_limiter) => builder.with_http_connector(PacedHttpConnector::new(
                        Box::new(ReqwestConnector::default()),
                        rate_limiter,
                    )),
                    None => builder,
                };
                Arc::new(builder.build().map_err(|e| error_cx.attach_err_info(e))?)
            }};
        }
        #[allow(unreachable_patterns)]
        Ok(match &self.scope.cloud {
            #[cfg(feature = "aws")]
            VendedCloud::S3 { endpoint, region } => {
                use object_store::aws::{AmazonS3Builder, AmazonS3ConfigKey, Checksum};

                let region = match (region, endpoint) {
                    (Some(region), _) => Some(region.clone()),
                    (None, Some(_)) => None,
                    // An error is not kept: the next query asks again.
                    (None, None) => (super::options::bucket_region(url, true).await)
                        .map_err(|e| e.with_hint(self.hint))?,
                };
                if let Some(region) = &region {
                    polars_ensure!(
                        super::options::is_aws_region(region),
                        ComputeError: "AWS region '{}' is not valid", region
                    );
                }
                let mut builder = AmazonS3Builder::new()
                    .with_region(region.unwrap_or_else(|| "us-east-1".to_string()))
                    .with_checksum_algorithm(Checksum::CRC64NVME)
                    .with_unsigned_payload(true);
                if let Some(endpoint) = endpoint {
                    builder = builder.with_endpoint(endpoint);
                }
                finish!(builder, AmazonS3ConfigKey, object_store::aws::AwsCredential)
            },
            #[cfg(feature = "azure")]
            VendedCloud::Azure { .. } => finish!(
                object_store::azure::MicrosoftAzureBuilder::new(),
                object_store::azure::AzureConfigKey,
                object_store::azure::AzureCredential
            ),
            #[cfg(feature = "gcp")]
            VendedCloud::Google => finish!(
                object_store::gcp::GoogleCloudStorageBuilder::new(),
                object_store::gcp::GoogleConfigKey,
                object_store::gcp::GcpCredential
            ),
            _ => polars_bail!(ComputeError: "no storage credentials for {url}"),
        })
    }
}

/// The variables for the HTTP client, without those that allow `http`.
fn client_env<K: ClientKey>(is_http: bool) -> impl Iterator<Item = (K, String)> {
    std::env::vars_os().filter_map(move |(key, value)| {
        let key = key.to_str().filter(|key| key.starts_with(K::PREFIX))?;
        let key = key.to_ascii_lowercase();
        if is_http && key.contains("proxy") {
            return None;
        }
        let key = key.parse::<K>().ok()?;
        let value = value.into_string().ok().filter(|value| !value.is_empty())?;
        key.is_client().then_some((key, value))
    })
}

trait ClientKey: std::str::FromStr {
    const PREFIX: &'static str;
    fn is_client(&self) -> bool;
}

macro_rules! impl_client_key {
    ($feature:literal, $key:ty, $prefix:literal) => {
        #[cfg(feature = $feature)]
        impl ClientKey for $key {
            const PREFIX: &'static str = $prefix;
            fn is_client(&self) -> bool {
                matches!(self, Self::Client(key) if !matches!(key, ClientConfigKey::AllowHttp))
            }
        }
    };
}
impl_client_key!("aws", object_store::aws::AmazonS3ConfigKey, "AWS_");
impl_client_key!("azure", object_store::azure::AzureConfigKey, "AZURE_");
impl_client_key!("gcp", object_store::gcp::GoogleConfigKey, "GOOGLE_");

/// Shares the credentials between the stores of a [`VendedStorage`].
#[derive(Debug)]
struct Provider<C>(Arc<VendedStorage>, PhantomData<C>);

macro_rules! impl_credential_provider {
    ($feature:literal, $credential:ty, $unwrap:ident) => {
        #[cfg(feature = $feature)]
        #[async_trait]
        impl CredentialProvider for Provider<$credential> {
            type Credential = $credential;

            async fn get_credential(&self) -> object_store::Result<Arc<$credential>> {
                match self.0.get(now).await {
                    Ok(credential) => Ok(credential.$unwrap()),
                    Err(e) => Err(object_store::Error::Generic {
                        store: "vended-credentials",
                        source: Box::new(e),
                    }),
                }
            }
        }
    };
}
impl_credential_provider!("aws", object_store::aws::AwsCredential, unwrap_aws);
impl_credential_provider!("azure", object_store::azure::AzureCredential, unwrap_azure);
impl_credential_provider!("gcp", object_store::gcp::GcpCredential, unwrap_gcp);

/// A [`VendedStorage`] for another process, with its latest credentials.
#[cfg(feature = "serde")]
#[derive(serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "dsl-schema", derive(schemars::JsonSchema))]
pub(super) struct SerializedVendedStorage {
    scope: VendedScope,
    origin: VendedOrigin,
    keys: VendedKeys,
    expires_at: Option<u64>,
}

#[cfg(feature = "serde")]
impl SerializedVendedStorage {
    /// `None` for storage without an origin.
    pub(super) fn new(storage: &VendedStorage) -> Option<Self> {
        let origin = storage.origin.clone()?;
        let latest = storage.latest();
        Some(Self {
            scope: storage.scope.clone(),
            origin,
            keys: latest.credential.keys.clone(),
            expires_at: latest.credential.expires_at,
        })
    }

    pub(super) fn into_storage(self) -> PolarsResult<VendedStorage> {
        let credential = VendedCredential::new(self.keys)?.with_expiry(self.expires_at);
        let renew = {
            let (origin, scope) = (self.origin.clone(), self.scope.clone());
            move || match RENEW.get() {
                Some(renew) => renew(origin.clone(), scope.clone()),
                None => {
                    let catalog = origin.catalog.clone();
                    Box::pin(async move {
                        polars_bail!(
                            ComputeError: "this process cannot renew the storage credentials of catalog '{catalog}'"
                        )
                    })
                },
            }
        };
        let storage = VendedStorage::new(self.scope, credential, ORIGIN_HINT, renew)?;
        // They may be old: the first refusal renews them.
        storage.latest().since = 0;
        Ok(storage.with_origin(Some(self.origin)))
    }
}

/// Equal only to itself.
impl PartialEq for VendedStorage {
    fn eq(&self, other: &Self) -> bool {
        self.id() == other.id()
    }
}

impl Eq for VendedStorage {}

impl Hash for VendedStorage {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.id().hash(state)
    }
}

impl fmt::Debug for VendedStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VendedStorage")
            .field("scope", &self.scope)
            .finish_non_exhaustive()
    }
}

fn now() -> u64 {
    (SystemTime::now().duration_since(UNIX_EPOCH)).map_or(0, |elapsed| elapsed.as_secs())
}

fn cloud_type(url: &PlRefPath) -> CloudType {
    (url.scheme()).map_or(CloudType::File, CloudType::from_cloud_scheme)
}

/// `location` without the user info, query and fragment of a URL, which may hold a secret. Errors
/// show the rest.
pub fn without_secrets(location: &str) -> String {
    // A local path may have a `?` or `#`.
    let Some((scheme, rest)) = location.split_once("://") else {
        return location.to_string();
    };
    let rest = rest.split(['?', '#']).next().unwrap_or_default();
    let (host, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
    // On Azure, the part before the `@` is the container.
    let is_azure = ["az", "abfs", "abfss", "wasb", "wasbs"].contains(&scheme);
    let host = match host.rsplit_once('@') {
        Some((user, host)) if !is_azure || user.contains(':') => host,
        _ => host,
    };
    format!("{scheme}://{host}{path}")
}

/// Whether the file at `url` is under `prefix`, which may be only a scheme.
pub fn has_prefix(url: &str, prefix: &str) -> bool {
    fn split(url: &str) -> (&str, &str) {
        let (scheme, rest) = url.split_at(url.find(':').unwrap_or(url.len()));
        let scheme = match scheme {
            "s3a" => "s3",
            "gcs" => "gs",
            "abfs" => "abfss",
            _ => scheme,
        };
        (scheme, rest)
    }
    let (url, prefix) = (split(url), split(prefix));
    url.0 == prefix.0 && is_below(url.1, prefix.1)
}

/// Whether `path` is `directory` or below it. All paths are below an empty one.
pub fn is_below(path: &str, directory: &str) -> bool {
    path.strip_prefix(directory).is_some_and(|rest| {
        rest.is_empty() || rest.starts_with('/') || directory.is_empty() || directory.ends_with('/')
    })
}

pub fn azure_host_of(url: &str) -> Option<&str> {
    let authority = url.split_once("://")?.1.split('/').next()?;
    Some(authority.split_once('@')?.1)
}

#[cfg(all(test, feature = "aws"))]
mod tests {
    use super::*;

    fn credential(key_id: &str, expires_at: u64) -> VendedCredential {
        let keys = VendedKeys::S3 {
            key_id: key_id.to_string(),
            secret_key: "a-secret".to_string(),
            token: None,
        };
        (VendedCredential::new(keys).unwrap()).with_expiry(Some(expires_at))
    }

    #[tokio::test]
    async fn renewal() {
        // Renewal 0 works, 1 and 2 fail.
        let calls = Arc::new(AtomicU64::new(0));
        let renew = {
            let calls = calls.clone();
            move || {
                let call = calls.fetch_add(1, Ordering::Relaxed);
                Box::pin(async move {
                    polars_ensure!(call == 0, ComputeError: "no access");
                    Ok(credential("second", 2000))
                }) as _
            }
        };
        let storage = VendedStorage::new(
            VendedScope {
                prefix: None,
                cloud: VendedCloud::S3 {
                    endpoint: None,
                    region: None,
                },
            },
            credential("first", 1000),
            "",
            renew,
        )
        .unwrap();
        *storage.latest() = Latest::new(credential("first", 1000), 0);
        for (now, key_id, n_calls) in [
            (939, Some("first"), 0),
            (940, Some("second"), 1),
            // A failure is retried after a while, and the credentials are used until they expire.
            (1940, Some("second"), 2),
            (1949, Some("second"), 2),
            (2000, None, 3),
            (2009, None, 3),
            (2010, None, 4),
        ] {
            let found = storage.get(|| now).await.ok().map(|c| c.unwrap_aws());
            assert_eq!(found.as_ref().map(|c| c.key_id.as_str()), key_id, "{now}");
            assert_eq!(calls.load(Ordering::Relaxed), n_calls, "{now}");
        }
        assert_eq!(storage.redact("is a-secret"), "is <credential>");

        // A refusal renews them too, unless they are new.
        let mut latest = Latest::new(credential("first", 1000), 100);
        latest.renew_next(109);
        assert_eq!(latest.renew_at, Some(940));
        latest.renew_next(110);
        assert_eq!(latest.renew_at, Some(110));

        // Expired ones do not replace those that still work.
        let mut latest = Latest::new(credential("first", 1000), 0);
        latest.renewed(Ok(credential("second", 939)), 940);
        assert_eq!(latest.credential.expires_at, Some(1000));
        latest.renewed(Ok(credential("second", 939)), 1000);
        assert_eq!(latest.credential.expires_at, Some(939));
    }

    #[test]
    fn prefixes() {
        assert!(has_prefix("s3a://b/t/f", "s3://b/t"));
        assert!(has_prefix("s3://b/t/f", "s3"));
        assert!(has_prefix("s3://b/t/f", "s3://b"));
        assert!(!has_prefix("s3://b/t2/f", "s3://b/t"));
        assert!(!has_prefix("s3://b2/f", "s3://b"));
        assert!(!has_prefix("s3://b/t/f", "s3://c"));
        assert!(!has_prefix("gs://b/t", "s3"));
        assert!(has_prefix("abfs://c@h/t", "abfss://c@h/"));
    }

    #[test]
    fn locations_without_secrets() {
        for (location, expected) in [
            ("/a?b#c/m.json", "/a?b#c/m.json"),
            ("s3://key:secret@b/t?x=secret#y", "s3://b/t"),
            ("abfss://c@h/t?sig=secret", "abfss://c@h/t"),
        ] {
            assert_eq!(without_secrets(location), expected);
        }
    }
}
