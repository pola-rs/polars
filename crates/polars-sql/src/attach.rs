//! `ATTACH '<warehouse>' AS <name> (<KEY> <value>, ...)` and `DETACH`.
use polars_catalog::{CatalogSource, Login, rest_uri};
use polars_core::prelude::*;
use sqlparser::keywords::Keyword;
use sqlparser::parser::{Parser, ParserError};
use sqlparser::tokenizer::{Token, Word};

const ATTACH_USAGE: &str = "ATTACH '<warehouse>' AS <name> (TYPE iceberg, URI '<address>')";

const REST_URI: &str = "POLARS_ICEBERG_REST_URI";
const REST_TOKEN: &str = "POLARS_ICEBERG_REST_TOKEN";
const REST_WAREHOUSE: &str = "POLARS_ICEBERG_REST_WAREHOUSE";
const REST_AUTHORIZATION_TYPE: &str = "POLARS_ICEBERG_REST_AUTHORIZATION_TYPE";
const REST_SIGV4_SERVICE: &str = "POLARS_ICEBERG_REST_SIGV4_SERVICE";
const REST_SIGV4_REGION: &str = "POLARS_ICEBERG_REST_SIGV4_REGION";
const REST_CLIENT_ID: &str = "POLARS_ICEBERG_REST_CLIENT_ID";
const REST_CLIENT_SECRET: &str = "POLARS_ICEBERG_REST_CLIENT_SECRET";
const REST_OAUTH2_SERVER_URI: &str = "POLARS_ICEBERG_REST_OAUTH2_SERVER_URI";
const REST_OAUTH2_SCOPE: &str = "POLARS_ICEBERG_REST_OAUTH2_SCOPE";
const REST_ACCESS_DELEGATION_MODE: &str = "POLARS_ICEBERG_REST_ACCESS_DELEGATION_MODE";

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

impl Attach {
    /// The catalog that the options select.
    pub(crate) fn source(&self) -> PolarsResult<CatalogSource> {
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
                        SQLInterface: "ATTACH does not take {key}, which AUTHORIZATION_TYPE 'oauth2' reads from POLARS_ICEBERG_REST_{key}"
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
        let options = AccessOptions {
            token: literal("TOKEN", token)?.map(str::to_string),
            authorization_type: literal("AUTHORIZATION_TYPE", authorization_type)?
                .map(str::to_string),
            service: literal("SIGV4_SERVICE", service)?.map(str::to_string),
            region: literal("SIGV4_REGION", region)?.map(str::to_string),
            delegation: literal("ACCESS_DELEGATION_MODE", delegation)?.map(str::to_string),
            ..Default::default()
        };
        let (uri, warehouse, options) = match (
            literal("URI", uri)?,
            options.token.is_some(),
            literal("CATALOG", catalog)?,
        ) {
            (Some(uri), _, None) => (rest_uri(uri)?, None, options),
            (None, false, Some("default")) => default_catalog(self.warehouse.is_empty(), options)?,
            (None, false, Some(_)) => polars_bail!(
                SQLInterface: "the ATTACH option CATALOG takes only 'default', the catalog of {REST_URI}"
            ),
            (Some(_), _, Some(_)) => polars_bail!(
                SQLInterface: "the ATTACH options URI and CATALOG cannot be combined"
            ),
            (None, true, Some(_)) => polars_bail!(
                SQLInterface: "the ATTACH options TOKEN and CATALOG cannot be combined; the token of CATALOG 'default' is in {REST_TOKEN}"
            ),
            (None, _, None) => polars_bail!(
                SQLInterface: "ATTACH needs the address of the catalog; write `{ATTACH_USAGE}`, or CATALOG 'default' for the catalog of {REST_URI}"
            ),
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
        })
    }
}

/// The login and storage options, of the statement or the environment.
#[derive(Default)]
struct AccessOptions {
    token: Option<String>,
    authorization_type: Option<String>,
    service: Option<String>,
    region: Option<String>,
    /// Only from the environment, as SQL could send the secret to another address.
    client_id: Option<String>,
    client_secret: Option<String>,
    server_uri: Option<String>,
    scope: Option<String>,
    delegation: Option<String>,
}

impl AccessOptions {
    fn login(&self, uri: &str) -> PolarsResult<Option<Login>> {
        let kind = (self.authorization_type.as_ref()).map(|kind| kind.to_ascii_lowercase());
        polars_ensure!(
            matches!(kind.as_deref(), None | Some("none" | "sigv4" | "oauth2")),
            SQLInterface: "AUTHORIZATION_TYPE takes 'sigv4', 'oauth2' or 'none'; a token needs no type"
        );
        if let Some(kind) = &kind {
            polars_ensure!(
                self.token.is_none(),
                SQLInterface: "AUTHORIZATION_TYPE '{kind}' cannot be combined with TOKEN or {REST_TOKEN}"
            );
        }
        let kind = kind.as_deref();
        polars_ensure!(
            kind == Some("sigv4") || (self.service.is_none() && self.region.is_none()),
            SQLInterface: "SIGV4_SERVICE and SIGV4_REGION need AUTHORIZATION_TYPE 'sigv4'"
        );
        let oauth2 = [
            (REST_CLIENT_ID, &self.client_id),
            (REST_CLIENT_SECRET, &self.client_secret),
            (REST_OAUTH2_SERVER_URI, &self.server_uri),
            (REST_OAUTH2_SCOPE, &self.scope),
        ];
        if kind != Some("oauth2")
            && let Some((name, _)) = oauth2.iter().find(|(_, value)| value.is_some())
        {
            polars_bail!(SQLInterface: "{name} needs AUTHORIZATION_TYPE 'oauth2'");
        }
        match kind {
            Some("sigv4") => self.sigv4().map(Some),
            Some("oauth2") => self.oauth2(uri).map(Some),
            Some(_) => Ok(None),
            None => self.token.as_deref().map(Login::bearer).transpose(),
        }
    }

    fn sigv4(&self) -> PolarsResult<Login> {
        let (option, variable, example) = match (&self.service, &self.region) {
            (Some(service), Some(region)) => return Login::sigv4(service, region),
            (None, _) => ("SIGV4_SERVICE", REST_SIGV4_SERVICE, "glue' or 's3tables"),
            (_, None) => ("SIGV4_REGION", REST_SIGV4_REGION, "eu-west-1"),
        };
        polars_bail!(
            SQLInterface: "AUTHORIZATION_TYPE 'sigv4' needs {option}, such as '{example}', or {variable} for CATALOG 'default'"
        )
    }

    fn oauth2(&self, uri: &str) -> PolarsResult<Login> {
        let Some(client_secret) = &self.client_secret else {
            polars_bail!(
                SQLInterface: "AUTHORIZATION_TYPE 'oauth2' needs CATALOG 'default' and the client secret in {REST_CLIENT_SECRET}"
            );
        };
        let Some(server_uri) = &self.server_uri else {
            polars_bail!(
                SQLInterface: "AUTHORIZATION_TYPE 'oauth2' needs the address of the login server in {REST_OAUTH2_SERVER_URI}, often {uri}/v1/oauth/tokens"
            );
        };
        Login::oauth2(
            server_uri,
            self.client_id.clone(),
            client_secret.clone(),
            self.scope.clone(),
        )
        .map_err(|e| e.wrap_msg(|msg| format!("{REST_OAUTH2_SERVER_URI}: {msg}")))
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
                SQLInterface: "ACCESS_DELEGATION_MODE takes 'vended_credentials' or 'none'"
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
fn default_catalog(
    needs_warehouse: bool,
    options: AccessOptions,
) -> PolarsResult<(PlSmallStr, Option<String>, AccessOptions)> {
    let var = |name| match std::env::var_os(name).map(|value| value.into_string()) {
        None => Ok(None),
        Some(Ok(value)) if !value.is_empty() => Ok(Some(value)),
        Some(_) => polars_bail!(SQLInterface: "{name} is set, but empty or not valid text"),
    };
    let Some(uri) = var(REST_URI)? else {
        polars_bail!(
            SQLInterface: "CATALOG 'default' needs the address of the catalog in {REST_URI}"
        );
    };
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
            None => var(REST_TOKEN)?,
            Some(_) => None,
        },
        service: sigv4_var(options.service, REST_SIGV4_SERVICE)?,
        region: sigv4_var(options.region, REST_SIGV4_REGION)?,
        client_id: oauth2_var(REST_CLIENT_ID)?,
        client_secret: oauth2_var(REST_CLIENT_SECRET)?,
        server_uri: oauth2_var(REST_OAUTH2_SERVER_URI)?,
        scope: oauth2_var(REST_OAUTH2_SCOPE)?,
        authorization_type: or_var(options.authorization_type, REST_AUTHORIZATION_TYPE)?,
        delegation: or_var(options.delegation, REST_ACCESS_DELEGATION_MODE)?,
    };
    let warehouse = match needs_warehouse {
        true => var(REST_WAREHOUSE)?,
        false => None,
    };
    Ok((uri, warehouse, options))
}
