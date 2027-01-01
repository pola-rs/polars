//! `ATTACH '<warehouse>' AS <name> (<KEY> <value>, ...)` and `DETACH`.
#[cfg(feature = "iceberg-rest")]
use polars_catalog::variables::{
    REST_ACCESS_DELEGATION_MODE, REST_AUTHORIZATION_TYPE, REST_CLIENT_ID, REST_CLIENT_SECRET,
    REST_OAUTH2_SCOPE, REST_OAUTH2_SERVER_URI, REST_SIGV4_REGION, REST_SIGV4_SERVICE, REST_TOKEN,
    REST_URI, REST_WAREHOUSE, env_allows_http,
};
#[cfg(feature = "iceberg-rest")]
use polars_catalog::{CatalogSource, Login, rest_uri};
use polars_core::prelude::*;
use sqlparser::keywords::Keyword;
use sqlparser::parser::{Parser, ParserError};
use sqlparser::tokenizer::{Token, Word};

const ATTACH_USAGE: &str = "ATTACH '<warehouse>' AS <name> (TYPE iceberg, URI '<address>')";

pub(crate) enum AttachStatement {
    Attach(Attach),
    Detach { name: String, if_exists: bool },
}

impl AttachStatement {
    /// The first keyword, for messages.
    pub(crate) fn keyword(&self) -> &'static str {
        match self {
            Self::Attach(_) => "ATTACH",
            Self::Detach { .. } => "DETACH",
        }
    }
}

/// An `ATTACH`, as written. Its options may hold a secret.
pub(crate) struct Attach {
    #[cfg_attr(not(feature = "iceberg-rest"), allow(dead_code))]
    warehouse: String,
    pub(crate) name: String,
    pub(crate) or_replace: bool,
    pub(crate) if_not_exists: bool,
    /// With upper-case keys, in the order written.
    options: Vec<(String, OptionValue)>,
}

enum OptionValue {
    String(String),
    Word(String),
    Number,
}

/// The `ATTACH` or `DETACH` at the start of `parser`, if any. Errors quote nothing of it.
pub(crate) fn parse_attach_statement(parser: &mut Parser) -> PolarsResult<Option<AttachStatement>> {
    let not_ours = || ParserError::ParserError(String::new());
    let keyword = parser
        .maybe_parse(|p| {
            // As sqlparser, which skips empty statements.
            while p.consume_token(&Token::SemiColon) {}
            p.parse_one_of_keywords(&[Keyword::ATTACH, Keyword::DETACH])
                .ok_or_else(not_ours)
        })
        .unwrap_or_default();
    Ok(match keyword {
        Some(Keyword::ATTACH) => Some(AttachStatement::Attach(parse_attach(parser).ok_or_else(
            || polars_err!(SQLSyntax: "invalid ATTACH statement; write `{ATTACH_USAGE}`"),
        )?)),
        Some(_) => Some(parse_detach(parser).ok_or_else(
            || polars_err!(SQLSyntax: "invalid DETACH statement; write `DETACH [IF EXISTS] <name>`"),
        )?),
        None => None,
    })
}

fn parse_attach(parser: &mut Parser) -> Option<Attach> {
    let or_replace = parser.parse_keywords(&[Keyword::OR, Keyword::REPLACE]);
    let if_not_exists = parser.parse_keywords(&[Keyword::IF, Keyword::NOT, Keyword::EXISTS]);
    let Token::SingleQuotedString(warehouse) = parser.next_token().token else {
        return None;
    };
    parser.expect_keyword(Keyword::AS).ok()?;
    let name = parse_name(parser)?;
    let mut options = Vec::new();
    if parser.consume_token(&Token::LParen) {
        loop {
            // A quoted key may be a misplaced value, which no error may show.
            let Token::Word(Word {
                value: key,
                quote_style: None,
                ..
            }) = parser.next_token().token
            else {
                return None;
            };
            let value = match parser.next_token().token {
                Token::SingleQuotedString(value) => OptionValue::String(value),
                Token::Word(word) => OptionValue::Word(word.value),
                Token::Number(..) => OptionValue::Number,
                _ => return None,
            };
            options.push((key.to_ascii_uppercase(), value));
            if parser.consume_token(&Token::RParen) {
                break;
            }
            parser.expect_token(&Token::Comma).ok()?;
        }
    }
    parse_end(parser)?;
    Some(Attach {
        warehouse,
        name,
        or_replace,
        if_not_exists,
        options,
    })
}

fn parse_detach(parser: &mut Parser) -> Option<AttachStatement> {
    let if_exists = parser.parse_keywords(&[Keyword::IF, Keyword::EXISTS]);
    let name = parse_name(parser)?;
    parse_end(parser)?;
    Some(AttachStatement::Detach { name, if_exists })
}

fn parse_name(parser: &mut Parser) -> Option<String> {
    let name = parser.parse_identifier().ok()?.value;
    (!name.is_empty()).then_some(name)
}

/// Only `;` may follow.
fn parse_end(parser: &mut Parser) -> Option<()> {
    while parser.consume_token(&Token::SemiColon) {}
    parser.expect_token(&Token::EOF).ok().map(|_| ())
}

/// The options of an `ATTACH`, checked.
#[cfg_attr(not(feature = "iceberg-rest"), allow(dead_code))]
struct Options<'a> {
    uri: Option<&'a str>,
    catalog: Option<&'a str>,
    token: Option<&'a str>,
    authorization_type: Option<&'a str>,
    service: Option<&'a str>,
    region: Option<&'a str>,
    delegation: Option<&'a str>,
}

impl Attach {
    /// An error if the options are not valid. Reads neither the variables of the catalog nor a
    /// file.
    pub(crate) fn check(&self) -> PolarsResult<()> {
        let options = self.options()?;
        #[cfg(feature = "iceberg-rest")]
        {
            let sql = AccessOptions::of_sql(&options);
            // The rest of a CATALOG is in the variables or the entry, which are not read here.
            if let Some(uri) = options.uri {
                sql.login(&rest_uri(uri)?)?;
            } else if options.authorization_type.is_some() {
                sql.check_logins()?;
            }
            sql.use_vended_credentials()?;
        }
        #[cfg(not(feature = "iceberg-rest"))]
        let _ = options;
        Ok(())
    }

    fn options(&self) -> PolarsResult<Options<'_>> {
        polars_ensure!(
            !(self.or_replace && self.if_not_exists),
            SQLInterface: "`OR REPLACE` and `IF NOT EXISTS` cannot be combined"
        );
        let mut kind = None;
        let mut uri = None;
        let mut token = None;
        let mut catalog = None;
        let mut authorization_type = None;
        let mut service = None;
        let mut region = None;
        let mut delegation = None;
        for (key, value) in &self.options {
            let slot = match key.as_str() {
                "TYPE" => &mut kind,
                "URI" => &mut uri,
                "TOKEN" => &mut token,
                "CATALOG" => &mut catalog,
                "AUTHORIZATION_TYPE" => &mut authorization_type,
                "SIGV4_SERVICE" => &mut service,
                "SIGV4_REGION" => &mut region,
                "ACCESS_DELEGATION_MODE" => &mut delegation,
                "ENDPOINT" => polars_bail!(
                    SQLInterface: "ATTACH has no option ENDPOINT; give the address of the catalog with URI"
                ),
                "CATALOG_TYPE" => polars_bail!(
                    SQLInterface: "the ATTACH option CATALOG_TYPE is not needed; URI or CATALOG selects a REST catalog"
                ),
                "CLIENT_ID" | "CLIENT_SECRET" | "OAUTH2_SERVER_URI" | "OAUTH2_SCOPE" => {
                    polars_bail!(
                        SQLInterface: "ATTACH does not take {key}, which AUTHORIZATION_TYPE 'oauth2' reads from POLARS_ICEBERG_REST_{key}, or from catalogs.toml"
                    )
                },
                "SECRET" | "CREDENTIAL" | "PASSWORD" => polars_bail!(
                    SQLInterface: "ATTACH does not support {key}; a login is a TOKEN or AUTHORIZATION_TYPE 'sigv4' or 'oauth2'"
                ),
                _ => polars_bail!(
                    SQLInterface: "unknown ATTACH option '{key}'; valid options are TYPE, URI, TOKEN, CATALOG, AUTHORIZATION_TYPE, SIGV4_SERVICE, SIGV4_REGION and ACCESS_DELEGATION_MODE"
                ),
            };
            polars_ensure!(
                slot.is_none(),
                SQLInterface: "the ATTACH option {key} is given twice"
            );
            *slot = Some(value);
        }
        match kind {
            Some(OptionValue::String(kind) | OptionValue::Word(kind))
                if kind.eq_ignore_ascii_case("iceberg") => {},
            Some(_) => polars_bail!(SQLInterface: "unsupported ATTACH TYPE; supported is iceberg"),
            None => polars_bail!(SQLInterface: "ATTACH needs a TYPE; write `{ATTACH_USAGE}`"),
        }
        let options = Options {
            uri: literal("URI", uri)?,
            catalog: literal("CATALOG", catalog)?,
            token: literal("TOKEN", token)?,
            authorization_type: literal("AUTHORIZATION_TYPE", authorization_type)?,
            service: literal("SIGV4_SERVICE", service)?,
            region: literal("SIGV4_REGION", region)?,
            delegation: literal("ACCESS_DELEGATION_MODE", delegation)?,
        };
        match (options.uri, options.token, options.catalog) {
            (Some(_), _, None) | (None, None, Some(_)) => {},
            (Some(_), _, Some(_)) => polars_bail!(
                SQLInterface: "the ATTACH options URI and CATALOG cannot be combined"
            ),
            (None, Some(_), Some(_)) => polars_bail!(
                SQLInterface: "the ATTACH options TOKEN and CATALOG cannot be combined; the token of a CATALOG is in catalogs.toml, or in POLARS_ICEBERG_REST_TOKEN for 'default'"
            ),
            (None, _, None) => polars_bail!(
                SQLInterface: "ATTACH needs the address of the catalog; write `{ATTACH_USAGE}`, or CATALOG '<name>' for a catalog of catalogs.toml"
            ),
        }
        Ok(options)
    }
}

#[cfg(feature = "iceberg-rest")]
impl Attach {
    /// The catalog that the options select, from SQL, the environment or catalogs.toml.
    pub(crate) fn source(&self) -> PolarsResult<CatalogSource> {
        let options = self.options()?;
        let sql = AccessOptions::of_sql(&options);
        let (uri, warehouse, options, allow_http) = match (options.uri, options.catalog) {
            (Some(uri), _) => (rest_uri(uri)?, None, sql, env_allows_http()),
            // Set but empty is an error of the variables.
            (None, Some("default")) if let Some(env_uri) = std::env::var_os(REST_URI) => {
                if polars_core::config::verbose() {
                    eprintln!(
                        "CATALOG 'default' is the catalog of {REST_URI}; catalogs.toml is not read"
                    );
                }
                let (uri, warehouse, options) =
                    default_catalog(self.warehouse.is_empty(), env_uri, sql)?;
                (uri, warehouse, options, env_allows_http())
            },
            (None, Some(name)) => {
                let entry = crate::catalogs_file::entry(name)?;
                entry.options.check_one_login()?;
                let what = entry.options.entry.as_deref().unwrap_or_default();
                let uri = rest_uri(&entry.uri)
                    .map_err(|e| e.wrap_msg(|msg| format!("uri in {what}: {msg}")))?;
                let allow_http = entry.allow_http.unwrap_or_else(env_allows_http);
                (uri, entry.warehouse, entry.options.under(sql), allow_http)
            },
            (None, None) => unreachable!("refused by `options`"),
        };
        let login = options.login(&uri)?;
        let warehouse = match self.warehouse.as_str() {
            "" => warehouse,
            warehouse => Some(warehouse.to_string()),
        };
        Ok(CatalogSource::Rest {
            uri,
            warehouse: warehouse.map(PlSmallStr::from_string),
            login,
            use_vended_credentials: options.use_vended_credentials()?,
            allow_http,
        })
    }
}

/// A secret, or the variable that holds it.
#[cfg(feature = "iceberg-rest")]
pub(crate) enum Secret {
    Text(String),
    Env(String),
}

#[cfg(feature = "iceberg-rest")]
impl Secret {
    /// The secret. `key` names it in errors.
    fn read(&self, key: &str) -> PolarsResult<String> {
        let name = match self {
            Self::Text(text) => return Ok(text.clone()),
            Self::Env(name) => name,
        };
        // Another spelling may be a secret in the wrong place.
        let is_shown =
            (name.bytes()).all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
        let shown = if is_shown { name } else { "a variable" };
        match std::env::var_os(name).map(|value| value.into_string()) {
            Some(Ok(value)) if !value.is_empty() => Ok(value),
            None => polars_bail!(SQLInterface: "{key} reads {shown}, which is not set"),
            Some(_) => {
                polars_bail!(SQLInterface: "{key} reads {shown}, which is empty or not valid text")
            },
        }
    }
}

/// The options that select a login and the storage keys, of the statement, the environment or
/// an entry of catalogs.toml.
#[cfg(feature = "iceberg-rest")]
#[derive(Default)]
pub(crate) struct AccessOptions {
    pub(crate) token: Option<Secret>,
    pub(crate) authorization_type: Option<String>,
    pub(crate) service: Option<String>,
    pub(crate) region: Option<String>,
    /// For `oauth2`, not of SQL. SQL could send the secret to another address.
    pub(crate) client_id: Option<Secret>,
    pub(crate) client_secret: Option<Secret>,
    pub(crate) server_uri: Option<String>,
    pub(crate) scope: Option<String>,
    pub(crate) delegation: Option<String>,
    /// The entry of catalogs.toml, for errors.
    pub(crate) entry: Option<String>,
}

#[cfg(feature = "iceberg-rest")]
impl AccessOptions {
    fn of_sql(options: &Options) -> Self {
        Self {
            token: options.token.map(|token| Secret::Text(token.to_string())),
            authorization_type: options.authorization_type.map(str::to_string),
            service: options.service.map(str::to_string),
            region: options.region.map(str::to_string),
            delegation: options.delegation.map(str::to_string),
            ..Default::default()
        }
    }

    /// An error if an entry has the keys of two logins. Reads no secret.
    fn check_one_login(&self) -> PolarsResult<()> {
        let mut kinds = Vec::new();
        if let Some(kind) = &self.authorization_type {
            kinds.push(kind.to_ascii_lowercase());
        }
        if self.token.is_some() {
            kinds.push("token".to_string());
        }
        if self.service.is_some() || self.region.is_some() {
            kinds.push("sigv4".to_string());
        }
        let oauth2 = [self.client_id.is_some(), self.client_secret.is_some()];
        if oauth2.contains(&true) || self.server_uri.is_some() || self.scope.is_some() {
            kinds.push("oauth2".to_string());
        }
        kinds.sort();
        kinds.dedup();
        let entry = self.entry.as_deref().unwrap_or_default();
        polars_ensure!(
            kinds.len() <= 1,
            SQLInterface: "{entry} has the keys of two logins; keep those of one"
        );
        Ok(())
    }

    /// The options of an entry, where those of SQL win. A type in SQL leaves out what the entry
    /// has for another one.
    fn under(self, sql: Self) -> Self {
        let sql_type = (sql.authorization_type.as_deref()).map(str::to_ascii_lowercase);
        let keeps = |kind| sql_type.is_none() || sql_type.as_deref() == Some(kind);
        let (sigv4, oauth2) = (keeps("sigv4"), keeps("oauth2"));
        Self {
            token: self.token.filter(|_| sql_type.is_none()),
            service: sql.service.or(self.service.filter(|_| sigv4)),
            region: sql.region.or(self.region.filter(|_| sigv4)),
            client_id: self.client_id.filter(|_| oauth2),
            client_secret: self.client_secret.filter(|_| oauth2),
            server_uri: self.server_uri.filter(|_| oauth2),
            scope: self.scope.filter(|_| oauth2),
            authorization_type: sql.authorization_type.or(self.authorization_type),
            delegation: sql.delegation.or(self.delegation),
            entry: self.entry,
        }
    }

    /// The name in errors of the value of `option`: its key in the entry, else `variable`.
    fn name(&self, option: &str, variable: &str) -> String {
        match &self.entry {
            Some(entry) => format!("{} in {entry}", option.to_ascii_lowercase()),
            None => variable.to_string(),
        }
    }

    /// An error if the options select two logins. Reads no secret.
    fn check_logins(&self) -> PolarsResult<()> {
        let kind = (self.authorization_type.as_ref()).map(|kind| kind.to_ascii_lowercase());
        polars_ensure!(
            matches!(kind.as_deref(), None | Some("none" | "sigv4" | "oauth2")),
            SQLInterface: "{} takes 'sigv4', 'oauth2' or 'none'; a token needs no type",
            self.name("AUTHORIZATION_TYPE", "AUTHORIZATION_TYPE")
        );
        if let Some(kind) = &kind {
            let token = match &self.entry {
                Some(entry) => format!("token in {entry}"),
                None => format!("TOKEN or {REST_TOKEN}"),
            };
            polars_ensure!(
                self.token.is_none(),
                SQLInterface: "AUTHORIZATION_TYPE '{kind}' cannot be combined with {token}"
            );
        }
        let kind = kind.as_deref();
        polars_ensure!(
            kind == Some("sigv4") || (self.service.is_none() && self.region.is_none()),
            SQLInterface: "SIGV4_SERVICE and SIGV4_REGION need AUTHORIZATION_TYPE 'sigv4'"
        );
        let oauth2 = [
            ("CLIENT_ID", REST_CLIENT_ID, self.client_id.is_some()),
            (
                "CLIENT_SECRET",
                REST_CLIENT_SECRET,
                self.client_secret.is_some(),
            ),
            (
                "OAUTH2_SERVER_URI",
                REST_OAUTH2_SERVER_URI,
                self.server_uri.is_some(),
            ),
            ("OAUTH2_SCOPE", REST_OAUTH2_SCOPE, self.scope.is_some()),
        ];
        if kind != Some("oauth2")
            && let Some((sql, variable, _)) = oauth2.iter().find(|(_, _, is_set)| *is_set)
        {
            polars_bail!(SQLInterface: "{} needs AUTHORIZATION_TYPE 'oauth2'", self.name(sql, variable));
        }
        Ok(())
    }

    /// The login for the catalog at `uri`. Reads only the secrets of that login.
    fn login(&self, uri: &str) -> PolarsResult<Option<Login>> {
        self.check_logins()?;
        let kind = (self.authorization_type.as_ref()).map(|kind| kind.to_ascii_lowercase());
        match kind.as_deref() {
            Some("sigv4") => self.sigv4().map(Some),
            Some("oauth2") => self.oauth2(uri).map(Some),
            Some(_) => Ok(None),
            None => match &self.token {
                Some(token) => {
                    let name = self.name("TOKEN", REST_TOKEN);
                    let login = Login::bearer(&token.read(&name)?).map(Some);
                    match &self.entry {
                        None => login,
                        Some(_) => login.map_err(|e| e.wrap_msg(|msg| format!("{name}: {msg}"))),
                    }
                },
                None => Ok(None),
            },
        }
    }

    fn sigv4(&self) -> PolarsResult<Login> {
        let (option, variable, example) = match (&self.service, &self.region) {
            (Some(service), Some(region)) => return Login::sigv4(service, region),
            (None, _) => ("SIGV4_SERVICE", REST_SIGV4_SERVICE, "glue' or 's3tables"),
            (_, None) => ("SIGV4_REGION", REST_SIGV4_REGION, "eu-west-1"),
        };
        let alternative = match &self.entry {
            Some(_) => self.name(option, variable),
            None => format!("{variable} for CATALOG 'default'"),
        };
        polars_bail!(
            SQLInterface: "AUTHORIZATION_TYPE 'sigv4' needs {option}, such as '{example}', or {alternative}"
        )
    }

    fn oauth2(&self, uri: &str) -> PolarsResult<Login> {
        let Some(client_secret) = &self.client_secret else {
            match &self.entry {
                Some(entry) => polars_bail!(
                    SQLInterface: "AUTHORIZATION_TYPE 'oauth2' needs client_secret in {entry}"
                ),
                None => polars_bail!(
                    SQLInterface: "AUTHORIZATION_TYPE 'oauth2' needs CATALOG 'default' and the client secret in {REST_CLIENT_SECRET}, or a CATALOG of catalogs.toml"
                ),
            }
        };
        let server_name = self.name("OAUTH2_SERVER_URI", REST_OAUTH2_SERVER_URI);
        let Some(server_uri) = &self.server_uri else {
            polars_bail!(
                SQLInterface: "AUTHORIZATION_TYPE 'oauth2' needs the address of the login server in {server_name}, often {uri}/v1/oauth/tokens"
            );
        };
        let read = |secret: &Secret, option, variable| {
            let name = self.name(option, variable);
            let value = secret.read(&name)?;
            polars_ensure!(!value.is_empty(), SQLInterface: "{name} is empty");
            Ok(value)
        };
        let client_secret = read(client_secret, "CLIENT_SECRET", REST_CLIENT_SECRET)?;
        let client_id = (self.client_id.as_ref())
            .map(|id| read(id, "CLIENT_ID", REST_CLIENT_ID))
            .transpose()?;
        Login::oauth2(server_uri, client_id, client_secret, self.scope.clone())
            .map_err(|e| e.wrap_msg(|msg| format!("{server_name}: {msg}")))
    }

    fn use_vended_credentials(&self) -> PolarsResult<bool> {
        match self
            .delegation
            .as_deref()
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            None | Some("vended_credentials") => Ok(true),
            Some("none") => Ok(false),
            Some(_) => polars_bail!(
                SQLInterface: "{} takes 'vended_credentials' or 'none'",
                self.name("ACCESS_DELEGATION_MODE", "ACCESS_DELEGATION_MODE")
            ),
        }
    }
}

fn literal<'a>(key: &str, value: Option<&'a OptionValue>) -> PolarsResult<Option<&'a str>> {
    match value {
        None => Ok(None),
        Some(OptionValue::String(value)) => Ok(Some(value)),
        Some(_) => {
            polars_bail!(SQLInterface: "the ATTACH option {key} takes a string in single quotes")
        },
    }
}

/// The catalog of the environment, where `options` win. Errors do not quote values.
#[cfg(feature = "iceberg-rest")]
fn default_catalog(
    needs_warehouse: bool,
    uri: std::ffi::OsString,
    options: AccessOptions,
) -> PolarsResult<(PlSmallStr, Option<String>, AccessOptions)> {
    let text = |name, value: std::ffi::OsString| match value.into_string() {
        Ok(value) if !value.is_empty() => Ok(value),
        _ => polars_bail!(SQLInterface: "{name} is set, but empty or not valid text"),
    };
    let var = |name| (std::env::var_os(name).map(|value| text(name, value))).transpose();
    let uri = text(REST_URI, uri)?;
    let uri = rest_uri(&uri).map_err(|e| e.wrap_msg(|msg| format!("{REST_URI}: {msg}")))?;
    let or_var = |option: Option<String>, name| match option {
        None => var(name),
        option => Ok(option),
    };
    // A type in SQL leaves out what the environment has for another one.
    let sql_type = (options.authorization_type.as_deref()).map(str::to_ascii_lowercase);
    let sigv4_var = |option, name| match sql_type.as_deref() {
        None | Some("sigv4") => or_var(option, name),
        Some(_) => Ok(option),
    };
    let oauth2_var = |name| match sql_type.as_deref() {
        None | Some("oauth2") => var(name),
        Some(_) => Ok(None),
    };
    let options = AccessOptions {
        token: match sql_type {
            None => var(REST_TOKEN)?.map(Secret::Text),
            Some(_) => None,
        },
        service: sigv4_var(options.service, REST_SIGV4_SERVICE)?,
        region: sigv4_var(options.region, REST_SIGV4_REGION)?,
        client_id: oauth2_var(REST_CLIENT_ID)?.map(Secret::Text),
        client_secret: oauth2_var(REST_CLIENT_SECRET)?.map(Secret::Text),
        server_uri: oauth2_var(REST_OAUTH2_SERVER_URI)?,
        scope: oauth2_var(REST_OAUTH2_SCOPE)?,
        authorization_type: or_var(options.authorization_type, REST_AUTHORIZATION_TYPE)?,
        delegation: or_var(options.delegation, REST_ACCESS_DELEGATION_MODE)?,
        entry: None,
    };
    let warehouse = match needs_warehouse {
        true => var(REST_WAREHOUSE)?,
        false => None,
    };
    Ok((uri, warehouse, options))
}
