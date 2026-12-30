//! Read-only client of an Iceberg REST catalog. Answers can hold secrets: no error quotes one.
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::error::Error;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use object_store::RetryConfig;
use percent_encoding::{percent_decode_str, utf8_percent_encode};
use polars_async::ASYNC;
use polars_error::{
    PolarsError, PolarsResult, polars_bail, polars_ensure, polars_err, to_compute_err,
};
use polars_io::cloud::{
    CloudRetryConfig, DefaultCredentialProvider, HttpTimeouts, USER_AGENT, env_sets_s3_endpoint,
};
use polars_io::utils::URL_ENCODE_CHARSET;
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;
use reqwest::StatusCode;
use reqwest::header::{ACCEPT, HeaderMap, HeaderValue, LOCATION};
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::Value;
use serde_json::value::RawValue;
use url::{Host, Url};

use crate::{AttemptCell, Catalog, CatalogSource, Login, PinnedTable, TableIdent, rest_uri};

const MAX_REDIRECTS: usize = 5;
const MAX_RETRIES: usize = 5;
const READ_TIMEOUT_SECONDS: u64 = 60;

const ALLOW_HTTP: &str = "POLARS_ICEBERG_REST_ALLOW_HTTP";

const LOGIN_HINT: &str = "Use the option TOKEN, or set POLARS_ICEBERG_REST_TOKEN. AWS needs \
    AUTHORIZATION_TYPE 'sigv4'.";

const MESSAGE_HINT: &str =
    "Start with POLARS_VERBOSE_SENSITIVE=1 to see the message of the server.";

const CREDENTIALS_HINT: &str = "The catalog offers its own storage credentials, which Polars \
    does not use yet. Set storage credentials in the environment.";

/// The tables of an Iceberg REST catalog.
pub struct RestCatalog {
    /// As [`rest_uri`] gives it.
    uri: PlSmallStr,
    warehouse: Option<PlSmallStr>,
    login: Option<Login>,
    /// For [`Login::SigV4`].
    #[cfg(feature = "aws")]
    signer: Option<polars_io::cloud::AwsSigner>,
    client: reqwest::Client,
    retry: RetryConfig,
    config: AttemptCell<Arc<Config>>,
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

type Properties = BTreeMap<String, Value>;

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
struct StorageCredential {
    config: Option<Properties>,
}

/// The properties of an answer that decide how a table is read.
#[derive(Default)]
struct Settings {
    scan_planning: Option<String>,
    s3_endpoint: Option<String>,
    remote_signing: Option<bool>,
    has_credentials: bool,
}

impl Settings {
    fn new(properties: &Properties) -> Self {
        Self {
            scan_planning: get(properties, "scan-planning-mode"),
            s3_endpoint: get(properties, "s3.endpoint"),
            remote_signing: get(properties, "s3.remote-signing-enabled")
                .map(|value| is_true(&value)),
            has_credentials: properties.keys().any(|key| {
                [
                    "s3.access-key-id",
                    "s3.session-token",
                    "adls.account-key",
                    "adls.sas-token",
                    "gcs.oauth2.token",
                ]
                .iter()
                .any(|prefix| key.starts_with(prefix))
            }),
        }
    }
}

/// The value of a property, which may be empty.
fn get(properties: &Properties, key: &str) -> Option<String> {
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
        #[cfg(not(feature = "aws"))]
        let _ = provider;
        let CatalogSource::Rest {
            uri,
            warehouse,
            login,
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
            uri: uri.clone(),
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
            client: new_client(uri, login.is_some())?,
            retry,
            config: AttemptCell::default(),
        })
    }

    async fn load_config(&self) -> PolarsResult<Arc<Config>> {
        let mut url = self.parse(&format!("{}/v1/config", self.uri))?;
        if let Some(warehouse) = &self.warehouse {
            // Not `+` for a space, which an AWS signature does not allow.
            let warehouse = utf8_percent_encode(warehouse, URL_ENCODE_CHARSET);
            url.set_query(Some(&format!("warehouse={warehouse}")));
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
                    |_| polars_err!(ComputeError: "the catalog at {} names an address for its tables that is not valid", self.uri),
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

    async fn load_table(&self, config: &Config, ident: &TableIdent) -> PolarsResult<PinnedTable> {
        let url = self.parse(&format!(
            "{}/{}",
            config.base,
            config.separator.path(ident)?
        ))?;
        let answer = self.get(url, Call::Table).await?;
        let answer: TableAnswer = self.parse_json(&answer)?;
        let has_restrictions = match &answer.read_restrictions {
            None | Some(Value::Null) => false,
            Some(Value::Object(restrictions)) => !restrictions.is_empty(),
            Some(Value::Array(restrictions)) => !restrictions.is_empty(),
            Some(_) => true,
        };
        polars_ensure!(
            !has_restrictions,
            ComputeError: "the catalog restricts what may be read of this table, which Polars does not support"
        );
        let table = Settings::new(&answer.config.unwrap_or_default());
        let Config {
            defaults,
            overrides,
            ..
        } = config;

        let planning = (table.scan_planning.as_ref())
            .or(overrides.scan_planning.as_ref())
            .or(defaults.scan_planning.as_ref());
        match planning {
            None => {},
            Some(mode) if mode.is_empty() || mode.eq_ignore_ascii_case("client") => {},
            Some(_) => polars_bail!(
                ComputeError: "the catalog requires that it plans the scans of this table, which Polars does not support"
            ),
        }
        // Which files a credential is for is not known here, so each one counts.
        let credentials: Vec<Settings> = (answer.storage_credentials.iter().flatten())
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
        polars_ensure!(
            !remote_signing && answer.remote_signing_config.is_none(),
            ComputeError: "the catalog requires remote signing for this table, which Polars does not support"
        );
        let endpoint = (overrides.s3_endpoint.as_ref())
            .or(table.s3_endpoint.as_ref())
            .or(defaults.s3_endpoint.as_ref());
        let endpoint = endpoint
            .into_iter()
            .chain(credentials.iter().filter_map(|c| c.s3_endpoint.as_ref()))
            .find(|endpoint| !endpoint.is_empty() && !is_aws(endpoint));
        if let Some(endpoint) = endpoint
            && !env_sets_s3_endpoint()
        {
            let endpoint = Url::parse(endpoint).ok().and_then(|url| origin(&url));
            polars_bail!(
                ComputeError: "the catalog keeps its tables at {}. Set AWS_ENDPOINT_URL to the address of that store.",
                endpoint.as_deref().unwrap_or("another S3 endpoint")
            );
        }
        let offers_credentials = table.has_credentials
            || overrides.has_credentials
            || defaults.has_credentials
            || !credentials.is_empty();
        let metadata = Bytes::copy_from_slice(answer.metadata.get().as_bytes());
        let location = answer.metadata_location.as_deref().map(without_secrets);
        Ok(PinnedTable::Iceberg {
            metadata_location: match location.as_deref() {
                None | Some("") => PlRefPath::new(format!("{ident}.metadata.json")),
                Some(location) => PlRefPath::new(location),
            },
            metadata: Arc::new(OnceLock::from(metadata)),
            storage_hint: offers_credentials.then_some(CREDENTIALS_HINT),
        })
    }

    /// The body of a successful answer. Retries as the object stores do.
    async fn get(&self, url: Url, call: Call) -> PolarsResult<Bytes> {
        let mut retries = Retries::new(&self.retry);
        let mut may_refresh = true;
        loop {
            let (answer, sent) = self.get_once(url.clone()).await?;
            let may_retry = retries.may_retry();
            match answer {
                Ok((status, body)) if status.is_success() => return Ok(body),
                Ok((status, _)) if may_retry && is_transient(status) => {},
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
                    ComputeError: "cannot reach the catalog at {}: {}", self.uri, transport_error(e)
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
        #[cfg(not(feature = "aws"))]
        let _ = (status, version);
        Ok(false)
    }

    /// One answer, after the redirects within the server, and the login it is for.
    async fn get_once(
        &self,
        mut url: Url,
    ) -> PolarsResult<(reqwest::Result<(StatusCode, Bytes)>, Sent)> {
        let mut sent = Sent::default();
        for _ in 0..=MAX_REDIRECTS {
            self.check_origin(&url)?;
            let mut request = self.client.get(url.clone());
            #[cfg_attr(not(feature = "aws"), allow(unused_mut))]
            let mut headers =
                HeaderMap::from_iter([(ACCEPT, HeaderValue::from_static("application/json"))]);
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
        polars_bail!(ComputeError: "the catalog at {} redirects too many times", self.uri)
    }

    fn parse(&self, url: &str) -> PolarsResult<Url> {
        Url::parse(url).map_err(
            |_| polars_err!(ComputeError: "the catalog at {} gives no valid address for its tables", self.uri),
        )
    }

    /// An error unless `url` is on the server that the user named.
    fn check_origin(&self, url: &Url) -> PolarsResult<()> {
        let own = self.parse(&self.uri)?;
        polars_ensure!(
            url.origin() == own.origin(),
            ComputeError: "the catalog at {} refers to another address, {}. Attach that address directly if you trust it.",
            self.uri, origin(url).as_deref().unwrap_or("which is not a web address")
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
            ComputeError: "the catalog at {} gives a prefix that is not valid", self.uri
        );
        Ok(())
    }

    fn parse_json<'a, T: Deserialize<'a>>(&self, answer: &'a [u8]) -> PolarsResult<T> {
        // The error of the parser may quote the answer.
        serde_json::from_slice(answer).map_err(|e| {
            polars_err!(
                ComputeError: "{} does not answer as an Iceberg REST catalog (line {}, column {} of the answer)",
                self.uri, e.line(), e.column()
            )
        })
    }

    fn status_error(
        &self,
        status: StatusCode,
        body: &[u8],
        call: Call,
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
        // A wrong service or region looks like a wrong login.
        let mut hint = match (&self.login, status.as_u16()) {
            (None, 401 | 403 | 419) => Some(Cow::Borrowed(LOGIN_HINT)),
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
                            self.without_login(&format!("{e:#}"), sent)
                        )
                    },
                    None if identity.is_current() => String::new(),
                    None => " Attach the catalog again with ATTACH OR REPLACE.".to_string(),
                };
                Some(Cow::Owned(format!(
                    "Signed for the service '{service}' in '{region}', with {login}.{failed}"
                )))
            },
            _ => None,
        };
        let text = match (status.as_u16(), call) {
            (400, Call::Config) => &format!("the catalog refuses the request, {warehouse}"),
            (401 | 419, _) if self.login.is_none() => "the catalog requires a login",
            (401 | 419, _) if matches!(self.login, Some(Login::SigV4 { .. })) => {
                "the catalog refuses the AWS credentials"
            },
            (401 | 419, _) => {
                "the catalog refuses the token, which may have expired; use a new one with `ATTACH OR REPLACE`"
            },
            (403, Call::Config) => "the catalog denies access",
            (403, Call::Table) => "the catalog denies access to this table",
            (404, Call::Config) => &format!(
                "not found, {warehouse}, or this is not the address of an Iceberg REST catalog"
            ),
            (404, Call::Table) => "not found, or it is a view",
            _ => {
                hint = hint.or(message.map(|_| MESSAGE_HINT.into()));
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
                self.uri,
                self.without_login(message, sent)
            );
        }
        let kind = code(
            error["type"]
                .as_str()
                .map(|kind| self.without_login(kind, sent))
                .as_deref(),
        );
        let error =
            polars_err!(ComputeError: "{text} (status {}{kind} of {})", status.as_u16(), self.uri);
        match hint {
            Some(hint) => error.with_hint(hint),
            None => error,
        }
    }

    /// `text` without the secrets of the login.
    fn without_login(&self, text: &str, sent: &Sent) -> String {
        let mut secrets: Vec<&String> = sent.secrets.iter().filter(|s| !s.is_empty()).collect();
        // Longest first, as one may contain another.
        secrets.sort_by_key(|secret| std::cmp::Reverse(secret.len()));
        let text = (secrets.into_iter()).fold(text.to_string(), |text, secret| {
            text.replace(secret.as_str(), "<token>")
        });
        let text = text.as_str();
        match &self.login {
            Some(Login::Bearer { token }) => text.replace(token, "<token>"),
            #[cfg(feature = "aws")]
            Some(Login::SigV4 { .. }) => self.signer.as_ref().unwrap().redact(text),
            _ => text.to_string(),
        }
    }
}

impl Catalog for RestCatalog {
    fn pin_table(&self, ident: &TableIdent) -> PolarsResult<PinnedTable> {
        let config = self
            .config
            .get_or_try_init(|| ASYNC.block_in_place_on(self.load_config()))?;
        ASYNC.block_in_place_on(self.load_table(&config, ident))
    }
}

#[derive(Clone, Copy)]
enum Call {
    Config,
    Table,
}

/// When to send a request again, as the object stores do.
struct Retries<'a> {
    config: &'a RetryConfig,
    start: Instant,
    backoff: Duration,
    count: usize,
}

impl<'a> Retries<'a> {
    fn new(config: &'a RetryConfig) -> Self {
        Self {
            config,
            start: Instant::now(),
            backoff: config.backoff.init_backoff,
            count: 0,
        }
    }

    fn may_retry(&self) -> bool {
        self.count < self.config.max_retries
            && self.start.elapsed() + self.backoff < self.config.retry_timeout
    }

    async fn wait(&mut self) {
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
fn new_client(uri: &str, has_login: bool) -> PolarsResult<reqwest::Client> {
    let timeouts = HttpTimeouts::from_env_or_read(READ_TIMEOUT_SECONDS);
    let mut client = reqwest::Client::builder()
        .user_agent(USER_AGENT)
        .redirect(reqwest::redirect::Policy::none());
    if has_login && !uri.starts_with("https:") {
        polars_ensure!(
            is_this_machine(uri) || env_allows_http(),
            SQLInterface: "the login would go over plain http to {uri}, where others can read it; use https, or set {ALLOW_HTTP}=true"
        );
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

/// Why there is no answer, without the address.
fn transport_error(e: reqwest::Error) -> String {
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
fn code(text: Option<&str>) -> String {
    let is_code = |text: &&str| {
        !text.is_empty()
            && text.len() <= 64
            && (text.bytes()).all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
    };
    text.filter(is_code)
        .map_or(String::new(), |text| format!(" {text}"))
}

fn is_transient(status: StatusCode) -> bool {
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

fn env_allows_http() -> bool {
    std::env::var(ALLOW_HTTP).is_ok_and(|value| value.eq_ignore_ascii_case("true"))
}

/// The scheme, host and port of an address, which are safe to show.
fn origin(url: &Url) -> Option<String> {
    Some(url.origin())
        .filter(|origin| origin.is_tuple())
        .map(|origin| origin.ascii_serialization())
}

/// `location` without its user info, query and fragment, which may hold a secret. Errors show the
/// rest.
fn without_secrets(location: &str) -> String {
    let location = location.split(['?', '#']).next().unwrap_or_default();
    if let Some((scheme, rest)) = location.split_once("://") {
        let (host, path) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
        // On Azure, the part before the `@` is the container.
        let is_azure = ["az", "abfs", "abfss", "wasb", "wasbs"].contains(&scheme);
        if let Some((user, host)) = host.rsplit_once('@')
            && (!is_azure || user.contains(':'))
        {
            return format!("{scheme}://{host}{path}");
        }
    }
    location.to_string()
}

fn is_aws(endpoint: &str) -> bool {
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
        for part in ident.namespace.iter().chain([&ident.name]) {
            polars_ensure!(
                !matches!(part.as_str(), "" | "." | ".."),
                ComputeError: "'{part}' cannot be part of the name of a table in this catalog"
            );
        }
        let encode = |part: &PlSmallStr| utf8_percent_encode(part, URL_ENCODE_CHARSET).to_string();
        let encoded: Vec<String> = ident.namespace.iter().map(encode).collect();
        let namespace = encoded.join(&self.encoded);
        // The server splits the joined parts, before or after it decodes them, which must not give
        // another namespace.
        let joined = ident.namespace.join(self.decoded.as_str());
        polars_ensure!(
            joined.split(self.decoded.as_str()).eq(ident.namespace.iter().map(|part| part.as_str()))
                && namespace.split(&self.encoded).eq(encoded.iter().map(|part| part.as_str()))
                && !ident.namespace.iter().any(|part| part.contains('\x1F')),
            ComputeError: "the namespace '{}' cannot be named in this catalog, which separates its parts with '{}'",
            ident.namespace.join(".").escape_debug(), self.decoded.escape_debug()
        );
        Ok(format!(
            "namespaces/{namespace}/tables/{}",
            encode(&ident.name)
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
