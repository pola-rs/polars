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
        for (key, value) in &self.options {
            let slot = match key.as_str() {
                "TYPE" => &mut kind,
                "URI" => &mut uri,
                "TOKEN" => &mut token,
                "CATALOG" => &mut catalog,
                "ENDPOINT" => polars_bail!(
                    SQLInterface: "ATTACH has no option ENDPOINT; give the address of the catalog with URI"
                ),
                "CATALOG_TYPE" => polars_bail!(
                    SQLInterface: "the ATTACH option CATALOG_TYPE is not needed; URI or CATALOG selects a REST catalog"
                ),
                "SECRET" | "CREDENTIAL" | "CLIENT_ID" | "CLIENT_SECRET" | "PASSWORD" => {
                    polars_bail!(
                        SQLInterface: "ATTACH does not support {key}; a catalog without a login, or with a token, can be attached"
                    )
                },
                _ => polars_bail!(
                    SQLInterface: "unknown ATTACH option '{key}'; valid options are TYPE, URI, TOKEN and CATALOG"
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
        let (uri, token, warehouse) = match (
            literal("URI", uri)?,
            literal("TOKEN", token)?,
            literal("CATALOG", catalog)?,
        ) {
            (Some(uri), token, None) => (rest_uri(uri)?, token.map(str::to_string), None),
            (None, None, Some("default")) => default_catalog(self.warehouse.is_empty())?,
            (None, None, Some(_)) => polars_bail!(
                SQLInterface: "the ATTACH option CATALOG takes only 'default', the catalog of {REST_URI}"
            ),
            (Some(_), _, Some(_)) => polars_bail!(
                SQLInterface: "the ATTACH options URI and CATALOG cannot be combined"
            ),
            (None, Some(_), Some(_)) => polars_bail!(
                SQLInterface: "the ATTACH options TOKEN and CATALOG cannot be combined; the token of CATALOG 'default' is in {REST_TOKEN}"
            ),
            (None, _, None) => polars_bail!(
                SQLInterface: "ATTACH needs the address of the catalog; write `{ATTACH_USAGE}`, or CATALOG 'default' for the catalog of {REST_URI}"
            ),
        };
        let login = match token {
            Some(token) => Some(Login::bearer(&token)?),
            None => None,
        };
        let warehouse = match self.warehouse.as_str() {
            "" => warehouse,
            warehouse => Some(warehouse.to_string()),
        };
        Ok(CatalogSource::Rest {
            uri,
            warehouse: warehouse.map(PlSmallStr::from_string),
            login,
        })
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

/// The address, token and, if needed, warehouse of the environment. Errors name variables, not
/// values.
fn default_catalog(
    needs_warehouse: bool,
) -> PolarsResult<(PlSmallStr, Option<String>, Option<String>)> {
    let var = |name| match std::env::var_os(name).map(|value| value.into_string()) {
        None => Ok(None),
        Some(Ok(value)) if !value.is_empty() => Ok(Some(value)),
        Some(_) => polars_bail!(SQLInterface: "{name} is set, but empty or not valid text"),
    };
    let (uri, token) = (var(REST_URI)?, var(REST_TOKEN)?);
    let warehouse = match needs_warehouse {
        true => var(REST_WAREHOUSE)?,
        false => None,
    };
    let Some(uri) = uri else {
        polars_bail!(
            SQLInterface: "CATALOG 'default' needs the address of the catalog in {REST_URI}"
        );
    };
    let uri = rest_uri(&uri).map_err(|e| e.wrap_msg(|msg| format!("{REST_URI}: {msg}")))?;
    Ok((uri, token, warehouse))
}
