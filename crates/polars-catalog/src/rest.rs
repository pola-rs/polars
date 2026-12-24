//! Read-only client of an Iceberg REST catalog. Answers can hold secrets: no error quotes one.
use std::collections::BTreeMap;
use std::error::Error;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use bytes::Bytes;
use object_store::RetryConfig;
use percent_encoding::{percent_decode_str, utf8_percent_encode};
use polars_async::ASYNC;
use polars_error::{PolarsResult, polars_bail, polars_ensure, polars_err, to_compute_err};
use polars_io::cloud::{CloudRetryConfig, HttpTimeouts, USER_AGENT, env_sets_s3_endpoint};
use polars_io::utils::URL_ENCODE_CHARSET;
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;
use reqwest::StatusCode;
use reqwest::header::{ACCEPT, LOCATION};
use serde::Deserialize;
use serde::de::IgnoredAny;
use serde_json::Value;
use serde_json::value::RawValue;
use url::Url;

use crate::{AttemptCell, Catalog, CatalogSource, PinnedTable, TableIdent, rest_uri};

const MAX_REDIRECTS: usize = 5;
const MAX_RETRIES: usize = 5;
const READ_TIMEOUT_SECONDS: u64 = 60;

const CREDENTIALS_HINT: &str = "The catalog offers its own storage credentials, which Polars \
    does not use yet. Set storage credentials in the environment.";

/// The tables of an Iceberg REST catalog.
pub struct RestCatalog {
    /// As [`rest_uri`] gives it.
    uri: PlSmallStr,
    warehouse: Option<PlSmallStr>,
    client: reqwest::Client,
    retry: RetryConfig,
    config: AttemptCell<Arc<Config>>,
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
    /// Sends nothing: the config call comes with the first lookup.
    pub fn new(source: &CatalogSource) -> PolarsResult<Self> {
        let CatalogSource::Rest { uri, warehouse } = source;
        let timeouts = HttpTimeouts::from_env_or_read(READ_TIMEOUT_SECONDS);
        // Redirects are followed by hand, to check their address.
        let mut client = reqwest::Client::builder()
            .user_agent(USER_AGENT)
            .redirect(reqwest::redirect::Policy::none());
        if let Some(connect) = timeouts.connect {
            client = client.connect_timeout(connect);
        }
        if let Some(read) = timeouts.read {
            client = client.read_timeout(read);
        }
        if let Some(request) = timeouts.request {
            client = client.timeout(request);
        }
        let env_sets_retries = std::env::var_os("POLARS_CLOUD_MAX_RETRIES").is_some();
        Ok(Self {
            uri: uri.clone(),
            warehouse: warehouse.clone(),
            client: client.build().map_err(to_compute_err)?,
            retry: RetryConfig::from(CloudRetryConfig {
                max_retries: (!env_sets_retries).then_some(MAX_RETRIES),
                ..Default::default()
            }),
            config: AttemptCell::default(),
        })
    }

    async fn load_config(&self) -> PolarsResult<Arc<Config>> {
        let mut url = self.parse(&format!("{}/v1/config", self.uri))?;
        if let Some(warehouse) = &self.warehouse {
            url.query_pairs_mut().append_pair("warehouse", warehouse);
        }
        let answer = self.get(url, Call::Config).await?;
        let answer: ConfigAnswer = self.parse_json(&answer)?;
        let defaults = answer.defaults.unwrap_or_default();
        let overrides = answer.overrides.unwrap_or_default();
        let property = |key| get(&overrides, key).or_else(|| get(&defaults, key));

        let uri = match property("uri").filter(|uri| !uri.is_empty()) {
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
        let (status, body) = self.answer(url).await?;
        let answer = self.body(status, body, Call::Table).map_err(|e| {
            let name = &ident.name;
            match name
                .strip_prefix("branch_")
                .or_else(|| name.strip_prefix("tag_"))
            {
                Some(name) if status == StatusCode::NOT_FOUND => e.with_hint(format!(
                    "to read a branch or tag, write `<table> FOR VERSION AS OF '{}'`",
                    name.replace('\'', "''")
                )),
                _ => e,
            }
        })?;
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
        let location = answer.metadata_location.as_deref().map(without_query);
        let location = location.filter(|location| !location.is_empty());
        Ok(PinnedTable::Iceberg {
            metadata_location: match location {
                None => PlRefPath::new(format!("{ident}.metadata.json")),
                Some(location) => PlRefPath::new(location),
            },
            has_location: location.is_some(),
            from_catalog: true,
            metadata: Arc::new(OnceLock::from(metadata)),
            storage_hint: offers_credentials.then_some(CREDENTIALS_HINT),
        })
    }

    /// All pages of a listing; `None` if its namespace does not exist.
    async fn list<T, A: serde::de::DeserializeOwned>(
        &self,
        url: Url,
        call: Call,
        page: impl Fn(A) -> (Vec<T>, Option<String>),
    ) -> PolarsResult<Option<Vec<T>>> {
        let mut items = Vec::new();
        let mut tokens: Vec<String> = Vec::new();
        loop {
            let mut url = url.clone();
            if let Some(token) = tokens.last() {
                url.query_pairs_mut().append_pair("pageToken", token);
            }
            let (status, body) = self.answer(url).await?;
            // On a later page, a 404 is an error.
            if status == StatusCode::NOT_FOUND
                && tokens.is_empty()
                && !matches!(call, Call::Root)
                && is_missing_namespace(&body)
            {
                return Ok(None);
            }
            let answer = self.body(status, body, call)?;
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

    async fn get(&self, url: Url, call: Call) -> PolarsResult<Bytes> {
        let (status, body) = self.answer(url).await?;
        self.body(status, body, call)
    }

    fn body(&self, status: StatusCode, body: Bytes, call: Call) -> PolarsResult<Bytes> {
        match status.is_success() {
            true => Ok(body),
            false => Err(self.status_error(status, &body, call)),
        }
    }

    /// The last answer. Retries as the object stores do.
    async fn answer(&self, url: Url) -> PolarsResult<(StatusCode, Bytes)> {
        let start = Instant::now();
        let mut backoff = self.retry.backoff.init_backoff;
        for retries in 0.. {
            let answer = self.get_once(url.clone()).await?;
            let may_retry = retries < self.retry.max_retries
                && start.elapsed() + backoff < self.retry.retry_timeout;
            match answer {
                Ok((status, _)) if may_retry && is_transient(status) => {},
                Ok(answer) => return Ok(answer),
                // No connection, such as a wrong address, or no answer in time.
                Err(e) if may_retry && !e.is_connect() && !e.is_timeout() => {},
                Err(e) => {
                    let e = e.without_url();
                    let mut msg = e.to_string();
                    let mut source = e.source();
                    while let Some(e) = source {
                        msg.push_str(&format!(": {e}"));
                        source = e.source();
                    }
                    polars_bail!(ComputeError: "cannot reach the catalog at {}: {msg}", self.uri)
                },
            }
            tokio::time::sleep(backoff).await;
            backoff = Duration::from_secs_f64(backoff.as_secs_f64() * self.retry.backoff.base)
                .min(self.retry.backoff.max_backoff);
        }
        unreachable!()
    }

    /// One answer, after the redirects within the server.
    async fn get_once(&self, mut url: Url) -> PolarsResult<reqwest::Result<(StatusCode, Bytes)>> {
        for _ in 0..=MAX_REDIRECTS {
            self.check_origin(&url)?;
            let request = self
                .client
                .get(url.clone())
                .header(ACCEPT, "application/json");
            let response = match request.send().await {
                Ok(response) => response,
                Err(e) => return Ok(Err(e)),
            };
            let status = response.status();
            let target = (response.headers().get(LOCATION))
                .filter(|_| status.is_redirection())
                .and_then(|location| url.join(location.to_str().ok()?).ok());
            match target {
                Some(target) => url = target,
                None => return Ok(response.bytes().await.map(|body| (status, body))),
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

    fn parse_json<'a, T: Deserialize<'a>>(&self, answer: &'a Bytes) -> PolarsResult<T> {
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
    ) -> polars_error::PolarsError {
        let warehouse = match &self.warehouse {
            Some(warehouse) => format!("warehouse '{warehouse}'"),
            None => "no warehouse given".to_string(),
        };
        let text = match (status.as_u16(), call) {
            (400, Call::Config) => &format!("the catalog refuses the request, {warehouse}"),
            (401 | 419, _) => "the catalog requires a login, which ATTACH does not support yet",
            (403, Call::Config) => "the catalog denies access",
            (403, Call::Table) => "the catalog denies access to this table",
            (403, Call::Namespaces | Call::Tables) => "the catalog denies access to this schema",
            (404, Call::Root | Call::Namespaces | Call::Tables) => "not found",
            (404, Call::Config) => &format!(
                "not found, {warehouse}, or this is not the address of an Iceberg REST catalog"
            ),
            (404, Call::Table) => "not found, or it is a view",
            _ if status.is_client_error() => "the catalog refuses the request",
            _ => "the catalog cannot answer",
        };
        let error = serde_json::from_slice::<Value>(body).unwrap_or_default();
        let error = &error["error"];
        if polars_config::config().verbose_sensitive()
            && let Some(message) = error["message"].as_str()
        {
            eprintln!("iceberg REST catalog at {}: {message}", self.uri);
        }
        let kind = (error["type"].as_str())
            .filter(|kind| kind.len() <= 64 && kind.chars().all(|c| c.is_ascii_alphanumeric()))
            .map_or(String::new(), |kind| format!(" {kind}"));
        polars_err!(ComputeError: "{text} (status {}{kind} of {})", status.as_u16(), self.uri)
    }
}

impl RestCatalog {
    /// Blocking.
    fn config(&self) -> PolarsResult<Arc<Config>> {
        self.config
            .get_or_try_init(|| ASYNC.block_in_place_on(self.load_config()))
    }
}

impl Catalog for RestCatalog {
    fn pin_table(&self, ident: &TableIdent) -> PolarsResult<PinnedTable> {
        let config = self.config()?;
        ASYNC.block_in_place_on(self.load_table(&config, ident))
    }

    fn list_namespaces(&self, parent: &[PlSmallStr]) -> PolarsResult<Option<Vec<Vec<PlSmallStr>>>> {
        let config = self.config()?;
        let mut url = self.parse(&format!("{}/namespaces", config.base))?;
        let call = match parent {
            [] => Call::Root,
            _ => {
                let parent = config.separator.joined(parent)?;
                url.query_pairs_mut().append_pair("parent", &parent);
                Call::Namespaces
            },
        };
        let listing = self.list(url, call, |answer: NamespacesAnswer| {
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
        let url = self.parse(&format!("{}/{path}/tables", config.base))?;
        let listing = self.list(url, Call::Tables, |answer: TablesAnswer| {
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
enum Call {
    Config,
    Table,
    /// Lists the top namespaces.
    Root,
    Namespaces,
    Tables,
}

/// Whether a 404 is for the namespace. Some servers give no error type.
fn is_missing_namespace(body: &[u8]) -> bool {
    let error = serde_json::from_slice::<Value>(body).unwrap_or_default();
    matches!(
        error["error"]["type"].as_str(),
        None | Some("" | "NoSuchNamespaceException")
    )
}

fn is_transient(status: StatusCode) -> bool {
    matches!(status.as_u16(), 408 | 429 | 500 | 502 | 503 | 504)
}

/// The scheme, host and port of an address, which are safe to show.
fn origin(url: &Url) -> Option<String> {
    Some(url.origin())
        .filter(|origin| origin.is_tuple())
        .map(|origin| origin.ascii_serialization())
}

/// `location` without its query and fragment, which may hold a signature. Errors show the rest.
fn without_query(location: &str) -> &str {
    location.split(['?', '#']).next().unwrap_or_default()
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
                    && !has_special_char(encoded)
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
        // The server splits the joined parts, which must not give another namespace.
        let joined = namespace.join(self.decoded.as_str());
        polars_ensure!(
            joined.split(self.decoded.as_str()).eq(namespace.iter().map(|part| part.as_str()))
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
