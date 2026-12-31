//! Read-only client of an Iceberg REST catalog. Answers can hold secrets: no error quotes one.
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::error::Error;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use object_store::RetryConfig;
use percent_encoding::{percent_decode_str, utf8_percent_encode};
use polars_async::ASYNC;
use polars_error::{
    PolarsError, PolarsResult, polars_bail, polars_ensure, polars_err, to_compute_err,
};
use polars_io::cloud::vended::{
    ORIGIN_HINT, Renewed, VendedCloud, VendedCredential, VendedOrigin, VendedScope, VendedStorage,
    set_renew_fn, without_secrets,
};
use polars_io::cloud::{
    CloudOptions, CloudRetryConfig, DefaultCredentialProvider, HttpTimeouts, USER_AGENT,
    env_sets_s3_endpoint,
};
use polars_io::utils::URL_ENCODE_CHARSET;
use polars_utils::cache::LruCache;
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;
use reqwest::StatusCode;
use reqwest::header::{ACCEPT, HeaderMap, HeaderValue, LOCATION};
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::Value;
use serde_json::value::RawValue;
use url::{Host, Url};

use crate::oauth2::TokenSource;
use crate::variables::env_allows_http;
use crate::vending::{self, TableKeys};
use crate::{
    AttemptCell, Catalog, CatalogSource, Login, PinnedTable, TableIdent, TokenFunction, is_name,
    rest_uri,
};

const MAX_REDIRECTS: usize = 5;
const MAX_RETRIES: usize = 5;
pub(crate) const READ_TIMEOUT_SECONDS: u64 = 60;

const LOGIN_HINT: &str = "Use the option TOKEN, POLARS_ICEBERG_REST_TOKEN, or the key token in \
    catalogs.toml. AWS needs AUTHORIZATION_TYPE 'sigv4', a client secret 'oauth2'.";

const HTTP_HINT: &str = "To allow http, set POLARS_ICEBERG_REST_ALLOW_HTTP=true, or \
    allow_http = true in the entry of catalogs.toml.";

/// [`HTTP_HINT`] of a named catalog, which is not in catalogs.toml.
const NAMED_HTTP_HINT: &str = "To allow http, set POLARS_ICEBERG_REST_ALLOW_HTTP=true.";

pub(crate) const MESSAGE_HINT: &str =
    "Start with POLARS_VERBOSE_SENSITIVE=1 to see the message of the server.";

pub(crate) const SCOPE_HINT: &str = "Some servers need a scope, in \
     POLARS_ICEBERG_REST_OAUTH2_SCOPE or the key oauth2_scope of catalogs.toml.";

const CREDENTIALS_HINT: &str = "The storage credentials came from the environment, not from the \
    catalog, by ACCESS_DELEGATION_MODE 'none'.";

const VENDED_HINT: &str = "The storage credentials came from the catalog. ACCESS_DELEGATION_MODE \
    'none' uses those of the environment.";

const DELEGATION_HINT: &str = "Polars asked for storage credentials, which some catalogs cannot \
    give. ACCESS_DELEGATION_MODE 'none' uses those of the environment.";
const OWN_KEYS_HINT: &str = " Use your own with the ATTACH option ACCESS_DELEGATION_MODE 'none'.";

/// The longest message of a server in an error, in characters.
const MAX_MESSAGE: usize = 300;

/// The number of tables whose storage is kept.
const MAX_STORAGES: usize = 64;

/// The tables of an Iceberg REST catalog.
pub struct RestCatalog {
    session: Arc<Session>,
    config: AttemptCell<Arc<Config>>,
    /// The storage of tables with keys of the catalog, shared by statements.
    storages: Mutex<LruCache<TableIdent, TableStorage>>,
}

struct TableStorage {
    table: TableId,
    storage: Arc<VendedStorage>,
}

/// A table of a named catalog.
pub struct NamedTable {
    pub table: PinnedTable,
    /// Where another reader finds the metadata, if the catalog tells.
    pub metadata_location: Option<String>,
    /// The directory of the table.
    pub location: String,
    pub uuid: Option<String>,
    /// The settings of the catalog for its files, which can hold secrets.
    pub storage: BTreeMap<String, String>,
    /// Why this client cannot read the table. Another one may.
    pub refusal: Option<PolarsError>,
}

/// Where this process finds a named catalog.
pub struct NamedAddress {
    pub uri: String,
    /// Gives the token of each request, if the catalog has a login.
    pub token: Option<TokenFunction>,
    /// Whether errors show the messages of the server.
    pub show_messages: bool,
}

/// Finds a catalog by name. Called on a thread of its own.
pub type FindAddressFn = fn(&str) -> PolarsResult<NamedAddress>;

static FIND_ADDRESS: OnceLock<FindAddressFn> = OnceLock::new();

/// Lets this process renew the storage keys of tables that another process loaded.
pub fn set_find_address_fn(find_address: FindAddressFn) {
    if FIND_ADDRESS.set(find_address).is_ok() {
        set_renew_fn(renew_from_origin);
    }
}

fn renew_from_origin(origin: VendedOrigin, scope: VendedScope) -> Renewed {
    Box::pin(async move {
        let VendedOrigin {
            catalog,
            table,
            uuid,
            location,
        } = origin;
        let name = catalog.clone();
        let find_address = FIND_ADDRESS.get().unwrap();
        let address = on_own_thread(move || find_address(&name)).await?;
        let session = Session::named(&catalog, address)?;
        let config = session.load_config().await?;
        let id = TableId { uuid, location };
        let ident = TableIdent::new(table)?;
        session.renew(&config, &ident, &id, &scope).await
    })
}

/// For functions of the user. The threads of the runtime may all wait for the answer.
async fn on_own_thread<T: Send + 'static>(
    function: impl FnOnce() -> PolarsResult<T> + Send + 'static,
) -> PolarsResult<T> {
    let (sender, answer) = tokio::sync::oneshot::channel();
    std::thread::Builder::new()
        .name("polars-catalog-login".to_string())
        .spawn(move || sender.send(function()))
        .map_err(to_compute_err)?;
    // The sender is gone after a panic.
    answer.await.map_err(to_compute_err)?
}

/// Tells a table from another one that has its name later.
#[derive(Clone, PartialEq, Eq)]
struct TableId {
    uuid: Option<String>,
    location: String,
}

/// What a request needs. Renewals of storage keys hold this, not the catalog.
struct Session {
    /// The name that other processes know the catalog by. `None` for one that SQL attaches.
    name: Option<PlSmallStr>,
    show_messages: bool,
    /// As [`rest_uri`] gives it.
    uri: PlSmallStr,
    /// The address in errors.
    shown_uri: PlSmallStr,
    warehouse: Option<PlSmallStr>,
    login: Option<Login>,
    /// For [`Login::SigV4`].
    #[cfg(feature = "aws")]
    signer: Option<polars_io::cloud::AwsSigner>,
    /// For [`Login::OAuth2`].
    tokens: Option<TokenSource>,
    use_vended_credentials: bool,
    allow_http: bool,
    client: reqwest::Client,
    retry: RetryConfig,
}

#[derive(Default)]
struct Sent {
    version: usize,
    /// Its secrets, which the login may have forgotten when the answer comes.
    secrets: Vec<String>,
}

/// What the config call sets for the requests and the tables.
struct Config {
    /// The address before `/namespaces`.
    base: String,
    separator: Separator,
    defaults: Settings,
    overrides: Settings,
}

struct Loaded {
    table: PinnedTable,
    metadata_location: Option<String>,
    /// `None` if nothing needs it.
    id: Option<TableId>,
    /// `None` if they are not used.
    keys: Option<TableKeys>,
    /// Of a named catalog.
    storage: BTreeMap<String, String>,
    /// Why the table cannot be read, although the catalog gave it.
    refusal: Option<PolarsError>,
}

pub(crate) type Properties = BTreeMap<String, Value>;

#[derive(Deserialize)]
struct ConfigAnswer {
    defaults: Option<Properties>,
    overrides: Option<Properties>,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
struct TableAnswer<'a> {
    metadata_location: Option<String>,
    #[serde(borrow)]
    metadata: &'a RawValue,
    config: Option<Properties>,
    storage_credentials: Option<Vec<StorageCredential>>,
    remote_signing_config: Option<IgnoredAny>,
    read_restrictions: Option<Value>,
}

#[derive(Deserialize)]
pub(crate) struct StorageCredential {
    pub(crate) prefix: Option<String>,
    pub(crate) config: Option<Properties>,
}

/// The part of the table metadata that the storage keys need.
#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
struct TableFacts {
    table_uuid: Option<String>,
    location: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
struct NamespacesAnswer {
    namespaces: Vec<Vec<String>>,
    next_page_token: Option<String>,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
struct TablesAnswer {
    identifiers: Vec<IdentifierAnswer>,
    next_page_token: Option<String>,
}

#[derive(Deserialize)]
struct IdentifierAnswer {
    namespace: Vec<String>,
    name: String,
}

/// The properties of an answer that decide how a table is read.
#[derive(Default)]
struct Settings {
    properties: Properties,
    scan_planning: Option<String>,
    s3_endpoint: Option<String>,
    remote_signing: Option<bool>,
    has_credentials: bool,
}

impl Settings {
    fn new(properties: &Properties) -> Self {
        Self {
            properties: properties.clone(),
            scan_planning: get(properties, "scan-planning-mode"),
            s3_endpoint: get(properties, "s3.endpoint"),
            remote_signing: get(properties, "s3.remote-signing-enabled")
                .map(|value| is_true(&value)),
            has_credentials: properties.keys().any(|key| {
                (vending::KEY_PREFIXES.iter()).any(|prefix| key.starts_with(prefix))
                    && !key.contains("expires-at")
                    && get(properties, key).is_some_and(|value| !value.is_empty())
            }),
        }
    }
}

/// The value of a property, which may be empty.
pub(crate) fn get(properties: &Properties, key: &str) -> Option<String> {
    match properties.get(key)? {
        Value::Null => None,
        Value::String(value) => Some(value.clone()),
        value => Some(value.to_string()),
    }
}

/// As the Iceberg plugin reads a flag: a value that is not valid is false.
fn is_true(value: &str) -> bool {
    matches!(
        value.trim().to_lowercase().as_str(),
        "y" | "yes" | "t" | "true" | "on" | "1"
    )
}

impl RestCatalog {
    /// Refuses a login that others could read on its way.
    ///
    /// `provider` finds the AWS login of [`Login::SigV4`].
    pub fn new(source: &CatalogSource, provider: DefaultCredentialProvider) -> PolarsResult<Self> {
        Ok(Self {
            session: Arc::new(Session::new(source, provider)?),
            config: AttemptCell::default(),
            storages: Mutex::new(LruCache::with_capacity(MAX_STORAGES)),
        })
    }

    /// The catalog that this process and others know as `name`. No request.
    pub fn named(name: &str, address: NamedAddress) -> PolarsResult<Self> {
        Ok(Self {
            session: Arc::new(Session::named(name, address)?),
            config: AttemptCell::default(),
            storages: Mutex::new(LruCache::with_capacity(MAX_STORAGES)),
        })
    }

    /// The current state of a table of a named catalog. Blocking.
    pub fn load(&self, ident: &TableIdent) -> PolarsResult<NamedTable> {
        let loaded = self.load_table(ident)?;
        let Some(TableId { uuid, location }) = loaded.id else {
            polars_bail!(ComputeError: "the catalog has no name");
        };
        Ok(NamedTable {
            table: loaded.table,
            metadata_location: loaded.metadata_location,
            location,
            uuid,
            storage: loaded.storage,
            refusal: loaded.refusal,
        })
    }

    /// The keys are in the options of the table.
    fn load_table(&self, ident: &TableIdent) -> PolarsResult<Loaded> {
        let config = self.config()?;
        ASYNC.block_in_place_on(async {
            let mut loaded = self.session.load_table(&config, ident).await?;
            if let Some((id, keys)) = loaded.id.clone().zip(loaded.keys.take()) {
                let storage = self.storage(&config, ident, id, keys)?;
                let PinnedTable::Iceberg { cloud_options, .. } = &mut loaded.table;
                *cloud_options = Some(CloudOptions::vended(storage));
            }
            Ok(loaded)
        })
    }

    fn storage(
        &self,
        config: &Arc<Config>,
        ident: &TableIdent,
        id: TableId,
        keys: TableKeys,
    ) -> PolarsResult<Arc<VendedStorage>> {
        let known = (self.storages.lock().unwrap().get(ident))
            .filter(|known| known.table == id && known.storage.scope() == &keys.scope)
            .map(|known| known.storage.clone());
        if let Some(storage) = known {
            storage.replace(keys.credential);
            return Ok(storage);
        }
        let scope = keys.scope.clone();
        let renew = {
            let (session, config) = (self.session.clone(), config.clone());
            let (ident, id, scope) = (ident.clone(), id.clone(), scope.clone());
            move || {
                let (session, config) = (session.clone(), config.clone());
                let (ident, id, scope) = (ident.clone(), id.clone(), scope.clone());
                Box::pin(async move { session.renew(&config, &ident, &id, &scope).await }) as _
            }
        };
        let origin = self.session.name.as_ref().map(|name| VendedOrigin {
            catalog: name.to_string(),
            table: ident.parts().map(|part| part.to_string()).collect(),
            uuid: id.uuid.clone(),
            location: id.location.clone(),
        });
        let hint = self.session.vended_hint();
        let storage = VendedStorage::new(scope, keys.credential, hint, renew)?;
        let storage = Arc::new(storage.with_origin(origin));
        let mut storages = self.storages.lock().unwrap();
        // Another statement may have been first.
        if let Some(known) = storages.get(ident)
            && known.table == id
            && known.storage.scope() == storage.scope()
        {
            return Ok(known.storage.clone());
        }
        let table = TableStorage {
            table: id,
            storage: storage.clone(),
        };
        storages.insert(ident.clone(), table);
        Ok(storage)
    }
}

impl Session {
    fn new(source: &CatalogSource, provider: DefaultCredentialProvider) -> PolarsResult<Self> {
        #[cfg(not(feature = "aws"))]
        let _ = provider;
        let CatalogSource::Rest {
            uri,
            warehouse,
            login,
            use_vended_credentials,
            allow_http,
        } = source;
        polars_ensure!(
            cfg!(feature = "aws") || !matches!(login, Some(Login::SigV4 { .. })),
            SQLInterface: "AUTHORIZATION_TYPE 'sigv4' needs the feature `aws`"
        );
        let env_sets_retries = std::env::var_os("POLARS_CLOUD_MAX_RETRIES").is_some();
        let retry = RetryConfig::from(CloudRetryConfig {
            max_retries: (!env_sets_retries).then_some(MAX_RETRIES),
            ..Default::default()
        });
        Ok(Self {
            name: None,
            show_messages: false,
            uri: uri.clone(),
            shown_uri: uri.clone(),
            warehouse: warehouse.clone(),
            login: login.clone(),
            #[cfg(feature = "aws")]
            signer: match login {
                Some(Login::SigV4 {
                    service,
                    region,
                    identity,
                }) => {
                    let identity = *identity;
                    let check = move || identity.check();
                    Some(polars_io::cloud::AwsSigner::new(
                        service,
                        region,
                        provider.aws_login_options(),
                        check,
                    ))
                },
                _ => None,
            },
            tokens: match login {
                Some(Login::OAuth2(login)) => {
                    let client = new_client(login.shown_uri(), true, *allow_http)?;
                    Some(TokenSource::new(login.clone(), client, retry.clone()))
                },
                _ => None,
            },
            use_vended_credentials: *use_vended_credentials,
            allow_http: *allow_http,
            client: new_client(uri, login.is_some(), *allow_http)?,
            retry,
        })
    }

    fn named(name: &str, address: NamedAddress) -> PolarsResult<Self> {
        let refuse = |msg: String| polars_err!(ComputeError: "catalog '{name}': {msg}");
        let uri = rest_uri(&address.uri).map_err(|e| refuse(e.to_string()))?;
        // The path may be private.
        let shown_uri = Url::parse(&uri).ok().and_then(|url| origin(&url)).unwrap();
        let source = CatalogSource::Rest {
            uri: uri.clone(),
            warehouse: None,
            login: address.token.map(Login::Function),
            use_vended_credentials: true,
            allow_http: env_allows_http(),
        };
        let session = Self::new(&source, DefaultCredentialProvider::Disabled).map_err(|e| {
            let msg = e.to_string().replace(HTTP_HINT, NAMED_HTTP_HINT);
            refuse(msg.replace(uri.as_str(), &shown_uri))
        })?;
        Ok(Self {
            name: Some(name.into()),
            show_messages: address.show_messages,
            shown_uri: shown_uri.into(),
            ..session
        })
    }

    fn vended_hint(&self) -> &'static str {
        match self.name {
            Some(_) => ORIGIN_HINT,
            None => VENDED_HINT,
        }
    }

    /// `hint` on an option of `ATTACH`, which a named catalog does not have.
    fn attach_hint(&self, hint: &'static str) -> &'static str {
        match self.name {
            Some(_) => "",
            None => hint,
        }
    }

    async fn load_config(&self) -> PolarsResult<Arc<Config>> {
        let mut url = self.parse(&format!("{}/v1/config", self.uri))?;
        if let Some(warehouse) = &self.warehouse {
            add_query(&mut url, "warehouse", warehouse);
        }
        let answer = self.get(url, Call::Config).await?;
        let answer: ConfigAnswer = self.parse_json(&answer)?;
        let defaults = answer.defaults.unwrap_or_default();
        let overrides = answer.overrides.unwrap_or_default();
        let property = |key| get(&overrides, key).or_else(|| get(&defaults, key));

        // A default does not replace the address of the user.
        let uri = match get(&overrides, "uri").filter(|uri| !uri.is_empty()) {
            None => self.uri.clone(),
            Some(uri) => {
                let uri = rest_uri(&uri).map_err(
                    |_| polars_err!(ComputeError: "the catalog at {} names an address for its tables that is not valid", self.shown_uri),
                )?;
                self.check_origin(&self.parse(&uri)?)?;
                uri
            },
        };
        let mut base = format!("{uri}/v1");
        if let Some(prefix) = property("prefix").filter(|prefix| !prefix.is_empty()) {
            self.check_prefix(&prefix)?;
            base.push('/');
            base.push_str(&prefix);
        }
        Ok(Arc::new(Config {
            base,
            separator: Separator::new(property("namespace-separator").as_deref())?,
            defaults: Settings::new(&defaults),
            overrides: Settings::new(&overrides),
        }))
    }

    async fn load_table(&self, config: &Config, ident: &TableIdent) -> PolarsResult<Loaded> {
        let url = self.parse(&format!(
            "{}/{}",
            config.base,
            config.separator.path(ident)?
        ))?;
        let answer = self.get(url, Call::Table(ident)).await?;
        let answer: TableAnswer = self.parse_json(&answer)?;
        let has_restrictions = match &answer.read_restrictions {
            None | Some(Value::Null) => false,
            Some(Value::Object(restrictions)) => !restrictions.is_empty(),
            Some(Value::Array(restrictions)) => !restrictions.is_empty(),
            Some(_) => true,
        };
        if has_restrictions {
            polars_bail!(
                ComputeError: "the catalog restricts what may be read of this table, which Polars does not support"
            );
        }
        let table = Settings::new(&answer.config.unwrap_or_default());
        let Config {
            defaults,
            overrides,
            ..
        } = config;

        let planning = (table.scan_planning.as_ref())
            .or(overrides.scan_planning.as_ref())
            .or(defaults.scan_planning.as_ref());
        let mut refusal = match planning {
            None => None,
            Some(mode) if mode.is_empty() || mode.eq_ignore_ascii_case("client") => None,
            Some(_) => Some(polars_err!(
                ComputeError: "the catalog requires that it plans the scans of this table, which Polars does not support"
            )),
        };
        // Which files a credential is for is not known here, so each one counts.
        let vended = answer.storage_credentials.as_deref().unwrap_or_default();
        let credentials: Vec<Settings> = (vended.iter())
            .map(|credential| {
                Settings::new(credential.config.as_ref().unwrap_or(&Default::default()))
            })
            .collect();
        // For these settings an override wins over the table.
        let remote_signing = (overrides.remote_signing)
            .or(table.remote_signing)
            .or(defaults.remote_signing)
            .into_iter()
            .chain(credentials.iter().filter_map(|c| c.remote_signing))
            .any(|is_on| is_on);
        if refusal.is_none() && (remote_signing || answer.remote_signing_config.is_some()) {
            refusal = Some(polars_err!(
                ComputeError: "the catalog requires remote signing for this table, which Polars does not support"
            ));
        }
        let offers_credentials = table.has_credentials
            || overrides.has_credentials
            || defaults.has_credentials
            || credentials.iter().any(|c| c.has_credentials);
        let uses_credentials =
            refusal.is_none() && offers_credentials && self.use_vended_credentials;
        let id = match uses_credentials || self.name.is_some() {
            true => {
                let facts: TableFacts = self.parse_json(answer.metadata.get().as_bytes())?;
                Some(TableId {
                    uuid: facts.table_uuid,
                    location: facts.location,
                })
            },
            false => None,
        };
        // The first one with a value wins.
        let settings = [&table, overrides, defaults].map(|settings| &settings.properties);
        let storage = match id.as_ref().filter(|_| self.name.is_some()) {
            Some(id) => vending::merge(&id.location, vended, settings),
            None => BTreeMap::new(),
        };
        let keys = match id.as_ref().filter(|_| uses_credentials) {
            Some(id) => match TableKeys::select(&id.location, vended, settings) {
                Ok(Some(mut keys)) => {
                    self.check_storage(&mut keys.scope.cloud)?;
                    Some(keys)
                },
                Ok(None) => None,
                Err(e) => {
                    refusal =
                        Some(e.wrap_msg(|msg| msg.to_string() + self.attach_hint(OWN_KEYS_HINT)));
                    None
                },
            },
            None => None,
        };
        let endpoint = (overrides.s3_endpoint.as_ref())
            .or(table.s3_endpoint.as_ref())
            .or(defaults.s3_endpoint.as_ref());
        let endpoint = endpoint
            .into_iter()
            .chain(credentials.iter().filter_map(|c| c.s3_endpoint.as_ref()))
            .find(|endpoint| !endpoint.is_empty() && !is_aws(endpoint));
        // Python checks all settings of a named catalog.
        if let Some(endpoint) = endpoint
            && self.name.is_none()
            && refusal.is_none()
            && keys.is_none()
            && !env_sets_s3_endpoint()
        {
            let endpoint = Url::parse(endpoint).ok().and_then(|url| origin(&url));
            refusal = Some(polars_err!(
                ComputeError: "the catalog keeps its tables at {}. Set AWS_ENDPOINT_URL to the address of that store.",
                endpoint.as_deref().unwrap_or("another S3 endpoint")
            ));
        }
        let metadata = Bytes::copy_from_slice(answer.metadata.get().as_bytes());
        let location = answer.metadata_location.as_deref().map(without_secrets);
        // One without its secrets cannot be opened.
        let metadata_location = (answer.metadata_location)
            .filter(|full| !full.is_empty() && location.as_ref() == Some(full));
        let location = location.as_deref().filter(|location| !location.is_empty());
        let table = PinnedTable::Iceberg {
            metadata_location: match location {
                None => PlRefPath::new(format!("{ident}.metadata.json")),
                Some(location) => PlRefPath::new(location),
            },
            has_location: location.is_some(),
            from_catalog: true,
            metadata: Arc::new(OnceLock::from(metadata)),
            cloud_options: None,
            storage_hint: match (&keys, offers_credentials) {
                (Some(_), _) => Some(self.vended_hint()),
                (None, true) if !self.use_vended_credentials => Some(CREDENTIALS_HINT),
                (None, _) => None,
            },
        };
        Ok(Loaded {
            table,
            metadata_location,
            id,
            keys,
            storage,
            refusal,
        })
    }

    /// New storage keys for the table `id`, for all files that those of `scope` are for.
    async fn renew(
        &self,
        config: &Config,
        ident: &TableIdent,
        id: &TableId,
        scope: &VendedScope,
    ) -> PolarsResult<VendedCredential> {
        let loaded = self.load_table(config, ident).await?;
        if let Some(refusal) = loaded.refusal {
            return Err(refusal);
        }
        match loaded.id.zip(loaded.keys) {
            Some((new_id, keys)) if new_id == *id && keys.scope == *scope => Ok(keys.credential),
            _ => polars_bail!(
                ComputeError: "the catalog has no more storage credentials for table '{ident}' as the query reads it"
            ),
        }
    }

    /// Refuses an invalid address or region, and a way on which others could read the keys.
    fn check_storage(&self, cloud: &mut VendedCloud) -> PolarsResult<()> {
        let VendedCloud::S3 { endpoint, region } = cloud else {
            return Ok(());
        };
        polars_ensure!(
            region.iter().all(|region| is_name(region)),
            ComputeError: "the catalog gives a region for its storage that is not valid"
        );
        let Some(address) = endpoint.as_ref() else {
            return Ok(());
        };
        let url = (rest_uri(address).ok()).ok_or_else(
            || polars_err!(ComputeError: "the catalog gives an address for its storage that is not valid"),
        )?;
        let is_allowed = !url.starts_with("http:")
            || self.uri.starts_with("http:")
            || is_this_machine(&url)
            || self.allow_http;
        if !is_allowed {
            let error = polars_err!(
                ComputeError: "the storage keys of the catalog would go over plain http to {url}, where others can read them"
            );
            return Err(error.with_hint(match self.name {
                Some(_) => NAMED_HTTP_HINT.to_string(),
                None => format!(
                    "{HTTP_HINT} Then use ATTACH OR REPLACE. Or use your own keys, with ACCESS_DELEGATION_MODE 'none'."
                ),
            }));
        }
        // In the spelling that was checked.
        *endpoint = Some(url.to_string());
        Ok(())
    }

    /// All pages of a listing; `None` if its namespace does not exist.
    async fn list<T, A: serde::de::DeserializeOwned>(
        &self,
        url: Url,
        call: Call<'_>,
        page: impl Fn(A) -> (Vec<T>, Option<String>),
    ) -> PolarsResult<Option<Vec<T>>> {
        let mut items = Vec::new();
        let mut tokens: Vec<String> = Vec::new();
        loop {
            let mut url = url.clone();
            if let Some(token) = tokens.last() {
                add_query(&mut url, "pageToken", token);
            }
            // On a later page, a 404 is an error.
            let may_miss = tokens.is_empty() && !matches!(call, Call::Root);
            let is_missing = |status, body: &[u8]| {
                may_miss && status == StatusCode::NOT_FOUND && is_missing_namespace(body)
            };
            let Some(answer) = self.get_unless(url, call, is_missing).await? else {
                return Ok(None);
            };
            let (page_items, next) = page(self.parse_json(&answer)?);
            items.extend(page_items);
            match next.filter(|token| !token.is_empty()) {
                None => return Ok(Some(items)),
                Some(token) => {
                    polars_ensure!(
                        !tokens.contains(&token),
                        ComputeError: "the catalog at {} repeats a page of its listing", self.uri
                    );
                    tokens.push(token);
                },
            }
        }
    }

    async fn get(&self, url: Url, call: Call<'_>) -> PolarsResult<Bytes> {
        let body = self.get_unless(url, call, |_, _| false).await?;
        Ok(body.unwrap())
    }

    /// The body of a successful answer; `None` for a refusal that `is_expected`. Retries as the
    /// object stores do.
    async fn get_unless(
        &self,
        url: Url,
        call: Call<'_>,
        is_expected: impl Fn(StatusCode, &[u8]) -> bool,
    ) -> PolarsResult<Option<Bytes>> {
        let mut retries = Retries::new(&self.retry);
        let mut may_refresh = true;
        loop {
            let (answer, sent) = self.get_once(url.clone(), call).await?;
            let may_retry = retries.may_retry();
            match answer {
                Ok((status, body)) if status.is_success() => return Ok(Some(body)),
                Ok((status, _)) if may_retry && is_transient(status) => {},
                Ok((status, body)) if is_expected(status, &body) => return Ok(None),
                Ok((status, body)) => {
                    let refreshed = match may_refresh {
                        true => self.refresh_login(status, sent.version).await,
                        false => Ok(false),
                    };
                    if let Ok(true) = refreshed {
                        may_refresh = false;
                        retries.count += 1;
                        continue;
                    }
                    let error = self.status_error(status, &body, call, refreshed.err(), &sent);
                    return Err(error);
                },
                // No connection, such as a wrong address, or no answer in time.
                Err(e) if may_retry && !e.is_connect() && !e.is_timeout() => {},
                Err(e) => polars_bail!(
                    ComputeError: "cannot reach the catalog at {}: {}", self.shown_uri, transport_error(e)
                ),
            }
            retries.wait().await;
        }
    }

    /// Whether there is another login than the one at `version`, which was refused.
    async fn refresh_login(&self, status: StatusCode, version: usize) -> PolarsResult<bool> {
        #[cfg(feature = "aws")]
        if let Some(signer) = &self.signer
            // AWS answers 400 to an expired one.
            && matches!(status.as_u16(), 400 | 401 | 403 | 419)
        {
            return signer.refresh(version).await;
        }
        match &self.tokens {
            Some(tokens) if matches!(status.as_u16(), 401 | 419) => tokens.refresh(version).await,
            _ => Ok(false),
        }
    }

    /// One answer, after the redirects within the server, and the login it is for.
    async fn get_once(
        &self,
        mut url: Url,
        call: Call<'_>,
    ) -> PolarsResult<(reqwest::Result<(StatusCode, Bytes)>, Sent)> {
        let mut sent = Sent::default();
        for _ in 0..=MAX_REDIRECTS {
            self.check_origin(&url)?;
            let mut request = self.client.get(url.clone());
            let mut headers =
                HeaderMap::from_iter([(ACCEPT, HeaderValue::from_static("application/json"))]);
            if matches!(call, Call::Table(_)) && self.use_vended_credentials {
                headers.insert(
                    "X-Iceberg-Access-Delegation",
                    HeaderValue::from_static("vended-credentials"),
                );
            }
            match &self.login {
                None => {},
                Some(Login::Bearer { token }) => request = request.bearer_auth(token),
                #[cfg(feature = "aws")]
                Some(Login::SigV4 { .. }) => {
                    let signer = self.signer.as_ref().unwrap();
                    (headers, sent.version, sent.secrets) =
                        signer.sign_get(url.as_str(), headers).await?;
                },
                #[cfg(not(feature = "aws"))]
                Some(Login::SigV4 { .. }) => unreachable!(),
                Some(Login::OAuth2(_)) => {
                    let token;
                    (token, sent.version) = self.tokens.as_ref().unwrap().token().await?;
                    request = request.bearer_auth(&token);
                    sent.secrets = vec![token];
                },
                Some(Login::Function(function)) => {
                    let function = function.clone();
                    let token = on_own_thread(move || function.call()).await?;
                    request = request.bearer_auth(&token);
                    sent.secrets.push(token);
                },
            }
            let response = match request.headers(headers).send().await {
                Ok(response) => response,
                Err(e) => return Ok((Err(e), sent)),
            };
            let status = response.status();
            let target = (response.headers().get(LOCATION))
                .filter(|_| status.is_redirection())
                .and_then(|location| url.join(location.to_str().ok()?).ok());
            match target {
                Some(target) => url = target,
                None => {
                    let body = match response.bytes().await {
                        // The status tells enough.
                        Err(_) if !status.is_success() => Ok(Bytes::new()),
                        body => body,
                    };
                    return Ok((body.map(|body| (status, body)), sent));
                },
            }
        }
        polars_bail!(ComputeError: "the catalog at {} redirects too many times", self.shown_uri)
    }

    fn parse(&self, url: &str) -> PolarsResult<Url> {
        Url::parse(url).map_err(
            |_| polars_err!(ComputeError: "the catalog at {} gives no valid address for its tables", self.shown_uri),
        )
    }

    /// An error unless `url` is on the server that the user named.
    fn check_origin(&self, url: &Url) -> PolarsResult<()> {
        let own = self.parse(&self.uri)?;
        polars_ensure!(
            url.origin() == own.origin(),
            ComputeError: "the catalog at {} refers to another address, {}.{}",
            self.shown_uri,
            origin(url).as_deref().unwrap_or("which is not a web address"),
            self.attach_hint(" Attach that address directly if you trust it.")
        );
        Ok(())
    }

    /// The prefix is used as sent and may have several segments.
    fn check_prefix(&self, prefix: &str) -> PolarsResult<()> {
        let is_valid = !has_special_char(prefix)
            && prefix.split('/').all(|segment| {
                let segment = percent_decode_str(segment).collect::<Vec<u8>>();
                !matches!(segment.as_slice(), b"" | b"." | b"..")
            });
        polars_ensure!(
            is_valid,
            ComputeError: "the catalog at {} gives a prefix that is not valid", self.shown_uri
        );
        Ok(())
    }

    fn parse_json<'a, T: Deserialize<'a>>(&self, answer: &'a [u8]) -> PolarsResult<T> {
        // The error of the parser may quote the answer.
        serde_json::from_slice(answer).map_err(|e| {
            polars_err!(
                ComputeError: "{} does not answer as an Iceberg REST catalog (line {}, column {} of the answer)",
                self.shown_uri, e.line(), e.column()
            )
        })
    }

    fn status_error(
        &self,
        status: StatusCode,
        body: &[u8],
        call: Call<'_>,
        refresh_error: Option<PolarsError>,
        sent: &Sent,
    ) -> PolarsError {
        let warehouse = match &self.warehouse {
            Some(warehouse) => format!("warehouse '{warehouse}'"),
            None => "no warehouse given".to_string(),
        };
        let error = serde_json::from_slice::<Value>(body).unwrap_or_default();
        let error = &error["error"];
        let message = error["message"].as_str();
        let shown_message = (message.filter(|_| self.show_messages && status.is_client_error()))
            .map(|message| {
                let message = message.replace(self.uri.as_str(), &self.shown_uri);
                format!(": {}", shorten(&self.without_login(&message, sent)))
            })
            .unwrap_or_default();
        // A wrong service or region looks like a wrong login.
        let mut hint = match (&self.login, status.as_u16()) {
            (None, 401 | 403 | 419) if self.name.is_none() => Some(Cow::Borrowed(LOGIN_HINT)),
            (
                Some(Login::SigV4 {
                    service,
                    region,
                    identity,
                }),
                400 | 401 | 403 | 419,
            ) => {
                let login = match identity.is_current() {
                    true => "the AWS login of the environment",
                    false => "the AWS login at ATTACH, which the environment no longer selects",
                };
                let failed = match refresh_error.filter(|_| identity.is_current()) {
                    Some(e) => {
                        format!(
                            " Loading them again failed: {}",
                            self.without_login(&e.to_string(), sent)
                        )
                    },
                    None if identity.is_current() => String::new(),
                    None => " Attach the catalog again with ATTACH OR REPLACE.".to_string(),
                };
                Some(Cow::Owned(format!(
                    "Signed for the service '{service}' in '{region}', with {login}.{failed}"
                )))
            },
            (Some(Login::OAuth2(_)), 401 | 403 | 419) => {
                let tokens = self.tokens.as_ref().unwrap();
                let mut hint = format!("The token came from {}.", tokens.login().shown_uri());
                if let Some(e) = refresh_error {
                    let e = tokens.redact(&e.to_string());
                    hint.push_str(&format!(" Getting a new one failed: {e}"));
                } else if tokens.login().scope.is_none() {
                    hint.push_str(&format!(" {SCOPE_HINT}"));
                }
                Some(Cow::Owned(hint))
            },
            _ => None,
        };
        let text = match (status.as_u16(), call) {
            (400, Call::Config) => &format!("the catalog refuses the request, {warehouse}"),
            (401 | 419, _) if self.login.is_none() => "the catalog requires a login",
            (401 | 419, _) if matches!(self.login, Some(Login::SigV4 { .. })) => {
                "the catalog refuses the AWS credentials"
            },
            (401 | 419, _) if self.tokens.is_some() => {
                "the catalog refuses the token of the login server"
            },
            (401 | 419, _) if self.name.is_some() => "the catalog refuses the token",
            (401 | 419, _) => {
                "the catalog refuses the token, which may have expired; use a new one with `ATTACH OR REPLACE`"
            },
            (403, Call::Config) => "the catalog denies access",
            (403, Call::Table(_)) => "the catalog denies access to this table",
            (403, Call::Namespaces | Call::Tables) => "the catalog denies access to this schema",
            (404, Call::Root | Call::Namespaces | Call::Tables) => "not found",
            (404, Call::Config) => &format!(
                "not found, {warehouse}, or this is not the address of an Iceberg REST catalog"
            ),
            (404, Call::Table(TableIdent { name, .. })) => {
                let version = (name.strip_prefix("branch_")).or_else(|| name.strip_prefix("tag_"));
                if let Some(version) = version
                    && self.name.is_none()
                {
                    hint = Some(Cow::Owned(format!(
                        "to read a branch or tag, write `<table> FOR VERSION AS OF '{}'`",
                        version.replace('\'', "''")
                    )));
                }
                "not found, or it is a view"
            },
            _ => {
                let is_hidden = message.is_some() && shown_message.is_empty();
                hint = hint.or(is_hidden.then(|| MESSAGE_HINT.into()));
                match status.is_client_error() {
                    true => "the catalog refuses the request",
                    false => "the catalog cannot answer",
                }
            },
        };
        if polars_config::config().verbose_sensitive()
            && let Some(message) = message
        {
            eprintln!(
                "iceberg REST catalog at {}: {}",
                self.shown_uri,
                self.without_login(message, sent)
            );
        }
        let kind = code(
            error["type"]
                .as_str()
                .map(|kind| self.without_login(kind, sent))
                .as_deref(),
        );
        let error = polars_err!(
            ComputeError: "{text} (status {}{kind} of {}){shown_message}",
            status.as_u16(), self.shown_uri
        );
        let error = match hint {
            Some(hint) => error.with_hint(hint),
            None => error,
        };
        match (status.as_u16(), call) {
            (400 | 403 | 422 | 500, Call::Table(_))
                if self.use_vended_credentials && self.name.is_none() =>
            {
                error.with_hint(DELEGATION_HINT)
            },
            _ => error,
        }
    }

    /// `text` without the secrets of the login.
    fn without_login(&self, text: &str, sent: &Sent) -> String {
        let mut secrets: Vec<&String> = sent.secrets.iter().filter(|s| !s.is_empty()).collect();
        // Longest first, as one may contain another.
        secrets.sort_by_key(|secret| std::cmp::Reverse(secret.len()));
        let text = (secrets.into_iter()).fold(text.to_string(), |text, secret| {
            without_secret(&text, secret, "<token>")
        });
        let text = text.as_str();
        match &self.login {
            Some(Login::Bearer { token }) => without_secret(text, token, "<token>"),
            #[cfg(feature = "aws")]
            Some(Login::SigV4 { .. }) => self.signer.as_ref().unwrap().redact(text),
            Some(Login::OAuth2(_)) => self.tokens.as_ref().unwrap().redact(text),
            _ => text.to_string(),
        }
    }
}

impl RestCatalog {
    /// Blocking.
    fn config(&self) -> PolarsResult<Arc<Config>> {
        self.config
            .get_or_try_init(|| ASYNC.block_in_place_on(self.session.load_config()))
    }
}

impl Catalog for RestCatalog {
    fn pin_table(&self, ident: &TableIdent) -> PolarsResult<PinnedTable> {
        let loaded = self.load_table(ident)?;
        match loaded.refusal {
            Some(refusal) => Err(refusal),
            None => Ok(loaded.table),
        }
    }

    fn list_namespaces(&self, parent: &[PlSmallStr]) -> PolarsResult<Option<Vec<Vec<PlSmallStr>>>> {
        let config = self.config()?;
        let mut url = self.session.parse(&format!("{}/namespaces", config.base))?;
        let call = match parent {
            [] => Call::Root,
            _ => {
                let parent = config.separator.joined(parent)?;
                add_query(&mut url, "parent", &parent);
                Call::Namespaces
            },
        };
        let listing = self.session.list(url, call, |answer: NamespacesAnswer| {
            let namespaces = (answer.namespaces.into_iter())
                .map(|parts| parts.into_iter().map(PlSmallStr::from).collect())
                .collect();
            (namespaces, answer.next_page_token)
        });
        ASYNC.block_in_place_on(listing)
    }

    fn list_tables(&self, namespace: &[PlSmallStr]) -> PolarsResult<Option<Vec<TableIdent>>> {
        let config = self.config()?;
        let path = config.separator.namespace_path(namespace)?;
        let url = self
            .session
            .parse(&format!("{}/{path}/tables", config.base))?;
        let listing = self
            .session
            .list(url, Call::Tables, |answer: TablesAnswer| {
                let tables = (answer.identifiers.into_iter())
                    .map(|IdentifierAnswer { namespace, name }| TableIdent {
                        namespace: namespace.into_iter().map(PlSmallStr::from).collect(),
                        name: name.into(),
                    })
                    .collect();
                (tables, answer.next_page_token)
            });
        ASYNC.block_in_place_on(listing)
    }
}

#[derive(Clone, Copy)]
enum Call<'a> {
    Config,
    Table(&'a TableIdent),
    /// Lists the top namespaces.
    Root,
    Namespaces,
    Tables,
}

/// Not `+` for a space, which an AWS signature does not allow.
fn add_query(url: &mut Url, name: &str, value: &str) {
    let value = utf8_percent_encode(value, URL_ENCODE_CHARSET);
    let query = match url.query() {
        None => format!("{name}={value}"),
        Some(query) => format!("{query}&{name}={value}"),
    };
    url.set_query(Some(&query));
}

/// Whether a 404 is for the namespace. Some servers give no error type.
fn is_missing_namespace(body: &[u8]) -> bool {
    let error = serde_json::from_slice::<Value>(body).unwrap_or_default();
    matches!(
        error["error"]["type"].as_str(),
        None | Some("" | "NoSuchNamespaceException")
    )
}

/// The start of a message of a server on one line, without the secrets in addresses.
fn shorten(message: &str) -> String {
    let words = message.split_whitespace().map(without_secrets);
    let message = words.collect::<Vec<_>>().join(" ");
    match message.char_indices().nth(MAX_MESSAGE) {
        Some((end, _)) => format!("{}...", &message[..end]),
        None => message,
    }
}

/// When to send a request again, as the object stores do.
pub(crate) struct Retries<'a> {
    config: &'a RetryConfig,
    start: Instant,
    backoff: Duration,
    count: usize,
}

impl<'a> Retries<'a> {
    pub(crate) fn new(config: &'a RetryConfig) -> Self {
        Self {
            config,
            start: Instant::now(),
            backoff: config.backoff.init_backoff,
            count: 0,
        }
    }

    pub(crate) fn may_retry(&self) -> bool {
        self.count < self.config.max_retries
            && self.start.elapsed() + self.backoff < self.config.retry_timeout
    }

    pub(crate) async fn wait(&mut self) {
        tokio::time::sleep(self.backoff).await;
        let config = &self.config.backoff;
        // The environment gives the base, which may be negative or huge.
        let max = config.max_backoff;
        self.backoff = Duration::try_from_secs_f64(self.backoff.as_secs_f64() * config.base)
            .map_or(max, |backoff| backoff.min(max));
        self.count += 1;
    }
}

/// A client for `uri`. The caller follows redirects, to check their address.
pub(crate) fn new_client(
    uri: &str,
    has_login: bool,
    allow_http: bool,
) -> PolarsResult<reqwest::Client> {
    let timeouts = HttpTimeouts::from_env_or_read(READ_TIMEOUT_SECONDS);
    let mut client = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .redirect(reqwest::redirect::Policy::none());
    if has_login && !uri.starts_with("https:") {
        if !(is_this_machine(uri) || allow_http) {
            let error = polars_err!(
                SQLInterface: "the login would go over plain http to {uri}, where others can read it; use https"
            );
            return Err(error.with_hint(HTTP_HINT));
        }
        // A proxy could read the login.
        client = client.no_proxy();
    }
    if let Some(connect) = timeouts.connect {
        client = client.connect_timeout(connect);
    }
    if let Some(read) = timeouts.read {
        client = client.read_timeout(read);
    }
    if let Some(request) = timeouts.request {
        client = client.timeout(request);
    }
    client.build().map_err(to_compute_err)
}

/// `text` with `mask` for `secret`, also as it is in a URL.
pub(crate) fn without_secret(text: &str, secret: &str, mask: &str) -> String {
    let encoded: String = url::form_urlencoded::byte_serialize(secret.as_bytes()).collect();
    text.replace(secret, mask).replace(&encoded, mask)
}

/// Why there is no answer, without the address.
pub(crate) fn transport_error(e: reqwest::Error) -> String {
    let e = e.without_url();
    let mut msg = e.to_string();
    let mut source = e.source();
    while let Some(e) = source {
        msg.push_str(&format!(": {e}"));
        source = e.source();
    }
    msg
}

/// The error code of a server, if it looks like one.
pub(crate) fn code(text: Option<&str>) -> String {
    let is_code = |text: &&str| {
        !text.is_empty()
            && text.len() <= 64
            && (text.bytes()).all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    };
    text.filter(is_code)
        .map_or(String::new(), |text| format!(" {text}"))
}

pub(crate) fn is_transient(status: StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 429 | 500 | 502 | 503 | 504)
}

fn is_this_machine(uri: &str) -> bool {
    Url::parse(uri).is_ok_and(|url| match url.host() {
        Some(Host::Domain(host)) => host == "localhost",
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        None => false,
    })
}

/// The scheme, host and port of an address, which are safe to show.
fn origin(url: &Url) -> Option<String> {
    Some(url.origin())
        .filter(|origin| origin.is_tuple())
        .map(|origin| origin.ascii_serialization())
}

pub(crate) fn is_aws(endpoint: &str) -> bool {
    Url::parse(endpoint).is_ok_and(|url| {
        url.host_str().is_some_and(|host| {
            ["amazonaws.com", "amazonaws.com.cn", "api.aws"]
                .iter()
                .any(|domain| host.strip_suffix(domain).is_some_and(|h| h.ends_with('.')))
        })
    })
}

/// Whether `text` has a character that a URL parser drops, or that ends the path.
fn has_special_char(text: &str) -> bool {
    text.contains(['?', '#', '\\']) || text.chars().any(char::is_control)
}

/// Whether a URL parser leaves `text` in a path as it is.
fn is_kept_in_path(text: &str) -> bool {
    let path = format!("/a{text}a");
    Url::parse(&format!("http://h{path}")).is_ok_and(|url| url.as_str()[8..] == path)
}

/// Joins the parts of a namespace in a request.
struct Separator {
    /// As the server sends it: percent-encoded.
    encoded: String,
    decoded: String,
}

impl Separator {
    fn new(encoded: Option<&str>) -> PolarsResult<Self> {
        let encoded = encoded.unwrap_or("%1F");
        let is_encoded = encoded.split('%').skip(1).all(|rest| {
            rest.len() >= 2 && rest.bytes().take(2).all(|byte| byte.is_ascii_hexdigit())
        });
        match percent_decode_str(encoded).decode_utf8() {
            Ok(decoded)
                if is_encoded
                    && is_kept_in_path(encoded)
                    && !decoded.is_empty()
                    && !decoded.contains(['/', '?', '#', '\\']) =>
            {
                Ok(Self {
                    encoded: encoded.to_string(),
                    decoded: decoded.into_owned(),
                })
            },
            _ => {
                polars_bail!(ComputeError: "the catalog gives a namespace separator that is not valid")
            },
        }
    }

    /// The part of the address that names `ident`.
    fn path(&self, ident: &TableIdent) -> PolarsResult<String> {
        let namespace = self.namespace_path(&ident.namespace)?;
        check_part(&ident.name, "table")?;
        Ok(format!("{namespace}/tables/{}", encode(&ident.name)))
    }

    fn namespace_path(&self, namespace: &[PlSmallStr]) -> PolarsResult<String> {
        self.joined(namespace)?;
        let namespace: Vec<String> = namespace.iter().map(encode).collect();
        Ok(format!("namespaces/{}", namespace.join(&self.encoded)))
    }

    fn joined(&self, namespace: &[PlSmallStr]) -> PolarsResult<String> {
        for part in namespace {
            check_part(part, "schema")?;
        }
        // The server splits the joined parts, before or after it decodes them, which must not give
        // another namespace.
        let joined = namespace.join(self.decoded.as_str());
        let encoded: Vec<String> = namespace.iter().map(encode).collect();
        polars_ensure!(
            joined.split(self.decoded.as_str()).eq(namespace.iter().map(|part| part.as_str()))
                && encoded.join(&self.encoded).split(&self.encoded).eq(encoded.iter().map(|part| part.as_str()))
                && !namespace.iter().any(|part| part.contains('\x1F')),
            ComputeError: "the namespace '{}' cannot be named in this catalog, which separates its parts with '{}'",
            namespace.join(".").escape_debug(), self.decoded.escape_debug()
        );
        Ok(joined)
    }
}

fn encode(part: &PlSmallStr) -> String {
    utf8_percent_encode(part, URL_ENCODE_CHARSET).to_string()
}

fn check_part(part: &str, what: &str) -> PolarsResult<()> {
    polars_ensure!(
        !matches!(part, "" | "." | ".."),
        ComputeError: "'{part}' cannot be part of the name of a {what} in this catalog"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_hides_the_token_of_its_request() {
        let login = Login::oauth2("http://127.0.0.1:1", None, "secret".to_string(), None);
        let session = Session::new(
            &CatalogSource::Rest {
                uri: "https://h".into(),
                warehouse: None,
                login: Some(login.unwrap()),
                use_vended_credentials: true,
                allow_http: false,
            },
            DefaultCredentialProvider::Disabled,
        )
        .unwrap();
        // A token that is no longer in the history of the login.
        let sent = Sent {
            version: 1,
            secrets: vec!["tgone".to_string()],
        };
        let body = br#"{"error": {"type": "tgone", "code": 403}}"#;
        let error = session.status_error(StatusCode::FORBIDDEN, body, Call::Tables, None, &sent);
        assert!(!error.to_string().contains("tgone"));
    }

    #[test]
    fn storage_over_http() {
        let check_with = |uri: &str, endpoint: &str, allow_http| {
            let session = Session::new(
                &CatalogSource::Rest {
                    uri: uri.into(),
                    warehouse: None,
                    login: None,
                    use_vended_credentials: true,
                    allow_http,
                },
                DefaultCredentialProvider::Disabled,
            );
            let mut cloud = VendedCloud::S3 {
                endpoint: Some(endpoint.to_string()),
                region: None,
            };
            session.unwrap().check_storage(&mut cloud)
        };
        let check = |uri, endpoint| check_with(uri, endpoint, false);
        assert!(check("http://h", "http://s:9000").is_ok());
        assert!(check("https://h", "http://localhost:9000").is_ok());
        assert!(check("https://h", "https://s").is_ok());
        assert!(check("https://h", "http://s:9000").is_err());
        assert!(check("http://h", "s:9000").is_err());
        // Allowed when attached, whatever the environment says later.
        assert!(check_with("https://h", "http://s:9000", true).is_ok());
    }

    #[test]
    fn table_path() {
        let path = |separator, parts: &[&str]| {
            let (name, namespace) = parts.split_last().unwrap();
            Separator::new(separator)?.path(&TableIdent {
                namespace: namespace.iter().map(|part| (*part).into()).collect(),
                name: (*name).into(),
            })
        };
        let encoded = path(None, &["a", "b c", "x/%é"]).unwrap();
        assert_eq!(encoded, "namespaces/a%1Fb%20c/tables/x%2F%25%C3%A9");
        let encoded = path(Some("%2E"), &["a", "b", "t"]).unwrap();
        assert_eq!(encoded, "namespaces/a%2Eb/tables/t");
        // The namespace is split at the separator, the name of the table is not.
        assert!(path(Some("."), &["a.b", "t"]).is_err());
        assert!(path(Some("."), &["a\x1Fb", "t"]).is_err());
        assert!(path(Some("20"), &["a b", "t"]).is_err());
        assert!(path(Some(" "), &["a", "b", "t"]).is_err());
        assert!(path(Some("__"), &["a_", "b", "t"]).is_err());
        let encoded = path(Some("__"), &["a", "_b", "t__u"]).unwrap();
        assert_eq!(encoded, "namespaces/a___b/tables/t__u");
        for part in ["", ".", ".."] {
            assert!(path(None, &[part, "t"]).is_err());
        }
        for separator in ["%2", "%zz", "%2F", "/", "?", "\\", "\t", "%ff"] {
            assert!(Separator::new(Some(separator)).is_err(), "{separator}");
        }
    }
}
