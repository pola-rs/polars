//! Tables of catalogs: how a query names them, and the state of a table that it reads.
//!
//! A server has warehouses, which have namespaces, which have tables. In SQL, a catalog is one
//! warehouse of a server, under the name that `ATTACH` gives it:
//!
//! ```text
//! ATTACH 'sales' AS lake (TYPE iceberg, URI 'https://host/catalog')
//!
//! lake.public.orders
//! │    │      └ table
//! │    └ namespace, also called schema; some servers nest them, as in `lake.finance.eu.orders`
//! └ catalog: the warehouse `sales` of that server
//! ```
//!
//! [`CatalogSource`] is the catalog, [`TableIdent`] the namespace and table, [`TableRef`] both.
mod attempt_cell;
#[cfg(feature = "rest")]
mod oauth2;
#[cfg(feature = "rest")]
pub mod rest;
pub mod variables;
#[cfg(feature = "rest")]
mod vending;

use std::fmt;
use std::hash::{BuildHasher, Hash, Hasher, RandomState};
use std::sync::{Arc, LazyLock, OnceLock};

pub use attempt_cell::AttemptCell;
use bytes::Bytes;
use polars_error::{PolarsResult, polars_bail, polars_ensure};
use polars_io::cloud::CloudOptions;
use polars_utils::pl_path::PlRefPath;
use polars_utils::pl_str::PlSmallStr;
use url::Url;

/// The name of a table in its catalog.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TableIdent {
    pub namespace: Vec<PlSmallStr>,
    pub name: PlSmallStr,
}

impl TableIdent {
    /// From the parts of the namespace, and the name.
    pub fn new<S: Into<PlSmallStr>>(parts: Vec<S>) -> PolarsResult<Self> {
        let mut namespace: Vec<PlSmallStr> = parts.into_iter().map(Into::into).collect();
        match namespace.pop() {
            Some(name) if !namespace.is_empty() => Ok(Self { namespace, name }),
            _ => polars_bail!(
                ComputeError: "a table of a catalog needs a namespace, as in 'namespace.table'"
            ),
        }
    }

    pub fn parts(&self) -> impl Iterator<Item = &PlSmallStr> {
        self.namespace.iter().chain([&self.name])
    }
}

impl fmt::Display for TableIdent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for part in &self.namespace {
            write!(f, "{part}.")?;
        }
        write!(f, "{}", self.name)
    }
}

/// Hashes differ per process.
static HASHER: LazyLock<RandomState> = LazyLock::new(RandomState::new);

/// The AWS login that the environment selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AwsIdentity(u64);

impl AwsIdentity {
    fn from_env() -> Self {
        const VARIABLES: [&str; 14] = [
            "AWS_ACCESS_KEY_ID",
            "AWS_PROFILE",
            "AWS_DEFAULT_PROFILE",
            "AWS_CONFIG_FILE",
            "AWS_SHARED_CREDENTIALS_FILE",
            "AWS_ROLE_ARN",
            "AWS_WEB_IDENTITY_TOKEN_FILE",
            "AWS_CONTAINER_CREDENTIALS_RELATIVE_URI",
            "AWS_CONTAINER_CREDENTIALS_FULL_URI",
            "AWS_CONTAINER_AUTHORIZATION_TOKEN",
            "AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE",
            "AWS_ENDPOINT_URL_STS",
            "AWS_METADATA_ENDPOINT",
            "AWS_EC2_METADATA_SERVICE_ENDPOINT",
        ];
        // Empty counts as not set.
        let get = |name| std::env::var_os(name).filter(|value| !value.is_empty());
        Self(HASHER.hash_one(VARIABLES.map(get)))
    }

    /// Whether the environment still selects this login.
    #[cfg(feature = "rest")]
    fn is_current(self) -> bool {
        self == Self::from_env()
    }

    /// Fails if the environment now selects another login.
    #[cfg(all(feature = "rest", feature = "aws"))]
    fn check(self) -> PolarsResult<()> {
        polars_ensure!(
            self.is_current(),
            ComputeError: "the environment selects another AWS login than at ATTACH, such as with AWS_PROFILE or AWS_ACCESS_KEY_ID. Attach the catalog again with ATTACH OR REPLACE."
        );
        Ok(())
    }
}

/// The identity of a catalog. Never an alias.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum CatalogSource {
    /// An Iceberg REST catalog.
    Rest {
        /// The address before `/v1/config`, as [`rest_uri`] gives it.
        uri: PlSmallStr,
        warehouse: Option<PlSmallStr>,
        login: Option<Login>,
        /// Whether to use the storage keys that the catalog offers.
        use_vended_credentials: bool,
        /// Whether a login or storage keys may go over plain `http` to another machine.
        allow_http: bool,
    },
}

impl CatalogSource {
    /// The same for equal sources and logins, within this process.
    pub fn id(&self) -> u64 {
        let Self::Rest { login, .. } = self;
        let secret = login.as_ref().and_then(Login::secret);
        HASHER.hash_one((self, secret))
    }
}

/// A login. `Debug` and `Hash` leave out secrets.
#[derive(Clone, PartialEq, Eq)]
pub enum Login {
    Bearer {
        token: String,
    },
    /// Requests signed with the AWS credentials of this process.
    SigV4 {
        service: PlSmallStr,
        region: PlSmallStr,
        identity: AwsIdentity,
    },
    /// A token of a login server, for a client ID and secret.
    OAuth2(OAuth2Login),
    /// Gives the token of each request.
    Function(TokenFunction),
}

/// Called before each request to a catalog, on a thread of its own.
#[derive(Clone)]
pub struct TokenFunction(Arc<dyn Fn() -> PolarsResult<String> + Send + Sync>);

impl TokenFunction {
    pub fn new(function: impl Fn() -> PolarsResult<String> + Send + Sync + 'static) -> Self {
        Self(Arc::new(function))
    }

    /// Errors do not quote the token.
    #[cfg(feature = "rest")]
    fn call(&self) -> PolarsResult<String> {
        let token = (self.0)()?;
        polars_ensure!(
            is_token(&token),
            ComputeError: "the token of a catalog must be one word of ASCII characters, without `Bearer`"
        );
        Ok(token)
    }

    fn address(&self) -> usize {
        Arc::as_ptr(&self.0) as *const () as usize
    }
}

impl PartialEq for TokenFunction {
    fn eq(&self, other: &Self) -> bool {
        self.address() == other.address()
    }
}

impl Eq for TokenFunction {}

#[derive(Clone, PartialEq, Eq)]
pub struct OAuth2Login {
    /// Some servers need only the secret.
    client_id: Option<String>,
    client_secret: String,
    /// The address that gives the tokens. Its query may hold a secret.
    server_uri: PlSmallStr,
    scope: Option<String>,
}

impl OAuth2Login {
    #[cfg(feature = "rest")]
    fn shown_uri(&self) -> &str {
        self.server_uri.split('?').next().unwrap()
    }
}

impl Login {
    /// Errors do not quote the token.
    pub fn bearer(token: &str) -> PolarsResult<Self> {
        polars_ensure!(
            is_token(token),
            SQLInterface: "the token of a catalog must be one word of ASCII characters, without `Bearer`"
        );
        Ok(Self::Bearer {
            token: token.to_string(),
        })
    }

    pub fn sigv4(service: &str, region: &str) -> PolarsResult<Self> {
        polars_ensure!(
            is_name(service) && is_name(region),
            SQLInterface: "the service and the region of an AWS signature are names such as 'glue' and 'eu-west-1'"
        );
        Ok(Self::SigV4 {
            service: service.into(),
            region: region.into(),
            identity: AwsIdentity::from_env(),
        })
    }

    pub fn oauth2(
        server_uri: &str,
        client_id: Option<String>,
        client_secret: String,
        scope: Option<String>,
    ) -> PolarsResult<Self> {
        Ok(Self::OAuth2(OAuth2Login {
            client_id,
            client_secret,
            server_uri: web_address(server_uri, "the login server")?.as_str().into(),
            scope,
        }))
    }

    fn secret(&self) -> Option<&str> {
        match self {
            Self::Bearer { token } => Some(token),
            Self::SigV4 { .. } | Self::Function(_) => None,
            Self::OAuth2(login) => Some(&login.client_secret),
        }
    }
}

fn is_token(text: &str) -> bool {
    !text.is_empty() && text.bytes().all(|byte| byte.is_ascii_graphic())
}

fn is_name(text: &str) -> bool {
    !text.is_empty() && (text.bytes()).all(|b| b.is_ascii_alphanumeric() || b == b'-')
}

impl fmt::Debug for Login {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bearer { .. } => f.debug_struct("Bearer").finish_non_exhaustive(),
            Self::SigV4 {
                service, region, ..
            } => f
                .debug_struct("SigV4")
                .field("service", service)
                .field("region", region)
                .finish(),
            Self::OAuth2(_) => f.debug_struct("OAuth2").finish_non_exhaustive(),
            Self::Function(_) => f.debug_struct("Function").finish_non_exhaustive(),
        }
    }
}

impl Hash for Login {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Bearer { .. } => {},
            Self::SigV4 {
                service,
                region,
                identity,
            } => (service, region, identity).hash(state),
            Self::OAuth2(login) => {
                (&login.server_uri, &login.client_id, &login.scope).hash(state);
            },
            Self::Function(function) => function.address().hash(state),
        }
    }
}

/// A table of a catalog.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TableRef {
    pub catalog: CatalogSource,
    pub ident: TableIdent,
}

/// The address of a REST catalog in one spelling. Errors do not quote it.
pub fn rest_uri(uri: &str) -> PolarsResult<PlSmallStr> {
    let url = web_address(uri, "a catalog")?;
    polars_ensure!(
        url.query().is_none(),
        SQLInterface: "the address of a catalog must have no query."
    );
    Ok(PlSmallStr::from_str(url.as_str().trim_end_matches('/')))
}

/// The address of `what`. Errors do not quote it.
fn web_address(uri: &str, what: &str) -> PolarsResult<Url> {
    let url = Url::parse(uri).ok().filter(|url| url.has_host());
    let Some(url) = url.filter(|url| matches!(url.scheme(), "http" | "https")) else {
        polars_bail!(
            SQLInterface: "the address of {what} must be a URL such as https://<host>/<path>."
        );
    };
    polars_ensure!(
        url.username().is_empty()
            && url.password().is_none()
            && url.fragment().is_none(),
        SQLInterface: "the address of {what} must have no user info or fragment."
    );
    Ok(url)
}

/// One immutable state of a table, of which the metadata may be loaded. Not serializable.
// TODO: decide who looks up the version of a Delta table if a catalog (Unity) gives its location.
#[derive(Clone)]
pub enum PinnedTable {
    Iceberg {
        /// Absolute path or URL of the table metadata file, or a name if it has no location.
        metadata_location: PlRefPath,
        /// Whether `metadata_location` is not just a name.
        has_location: bool,
        from_catalog: bool,
        /// The bytes of the metadata file, once read. Every read of the table uses them.
        metadata: Arc<OnceLock<Bytes>>,
        /// For all files of the table, instead of the environment.
        cloud_options: Option<CloudOptions>,
        /// Added to the error if the storage of the table cannot be read.
        storage_hint: Option<&'static str>,
    },
}

impl PinnedTable {
    /// An Iceberg table at the metadata file `metadata_location`, which is not read yet.
    pub fn iceberg(metadata_location: PlRefPath) -> Self {
        Self::Iceberg {
            metadata_location,
            has_location: true,
            from_catalog: false,
            metadata: Default::default(),
            cloud_options: None,
            storage_hint: None,
        }
    }
}

/// A catalog of tables.
pub trait Catalog: Send + Sync {
    /// The current state of a table. Errors do not name the catalog. Blocking.
    fn pin_table(&self, ident: &TableIdent) -> PolarsResult<PinnedTable>;

    /// The namespaces in `parent`, or at the top if it is empty; `None` if `parent` does not exist.
    /// Errors do not name the catalog. Blocking.
    fn list_namespaces(&self, parent: &[PlSmallStr]) -> PolarsResult<Option<Vec<Vec<PlSmallStr>>>>;

    /// As [`Self::list_namespaces`], for the tables in `namespace`.
    fn list_tables(&self, namespace: &[PlSmallStr]) -> PolarsResult<Option<Vec<TableIdent>>>;
}

/// A table of one statement. All its reads share this, so they see one state of the table.
pub struct TableBinding {
    table: TableRef,
    catalog: Arc<dyn Catalog>,
    pin: AttemptCell<PinnedTable>,
}

impl TableBinding {
    pub fn new(table: TableRef, catalog: Arc<dyn Catalog>) -> Self {
        Self {
            table,
            catalog,
            pin: AttemptCell::default(),
        }
    }

    /// The state of the table, looked up on the first call. Blocking.
    pub fn pin(&self) -> PolarsResult<PinnedTable> {
        self.pin
            .get_or_try_init(|| self.catalog.pin_table(&self.table.ident))
    }
}

impl fmt::Debug for TableBinding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TableBinding")
            .field("table", &self.table)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_is_compared_and_not_shown() {
        let source = |token| CatalogSource::Rest {
            uri: "https://h".into(),
            warehouse: None,
            login: Some(Login::bearer(token).unwrap()),
            use_vended_credentials: true,
            allow_http: false,
        };
        assert_eq!(source("s3cr3t"), source("s3cr3t"));
        assert_ne!(source("s3cr3t"), source("other"));
        assert_ne!(source("s3cr3t").id(), source("other").id());
        assert!(!format!("{:?}", source("s3cr3t")).contains("s3cr3t"));
    }

    #[test]
    fn rest_uris() {
        assert_eq!(rest_uri("http://H:80/").unwrap(), "http://h");
        assert_eq!(rest_uri("https://h/a/../c/").unwrap(), "https://h/c");
        for uri in [
            "h/c",
            "s3://bucket/w",
            "https://token@h",
            "https:///token@h/w",
            "https://h?token=1",
            "https://h#x",
        ] {
            assert!(rest_uri(uri).is_err(), "{uri}");
        }
    }
}
