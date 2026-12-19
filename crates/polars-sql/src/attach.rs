//! `ATTACH '<warehouse>' AS <name> (<KEY> <value>, ...)` and `DETACH`.
use polars_catalog::{CatalogSource, rest_uri};
use polars_core::prelude::*;
use sqlparser::keywords::Keyword;
use sqlparser::parser::{Parser, ParserError};
use sqlparser::tokenizer::Token;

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
            let key = parser.parse_identifier().ok()?.value;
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
        for (key, value) in &self.options {
            let slot = match key.as_str() {
                "TYPE" => &mut kind,
                "URI" => &mut uri,
                "ENDPOINT" => polars_bail!(
                    SQLInterface: "ATTACH has no option ENDPOINT; give the address of the catalog with URI"
                ),
                "CATALOG" => polars_bail!(
                    SQLInterface: "the ATTACH option CATALOG is not supported yet; give the address of the catalog with URI"
                ),
                "CATALOG_TYPE" => polars_bail!(
                    SQLInterface: "the ATTACH option CATALOG_TYPE is not needed; URI selects a REST catalog"
                ),
                "TOKEN" => polars_bail!(
                    SQLInterface: "the ATTACH option TOKEN is not supported yet; only catalogs without a login can be attached"
                ),
                "SECRET" | "CREDENTIAL" | "CLIENT_ID" | "CLIENT_SECRET" | "PASSWORD" => {
                    polars_bail!(
                        SQLInterface: "ATTACH takes no secrets, such as {key}; only catalogs without a login can be attached"
                    )
                },
                _ => polars_bail!(
                    SQLInterface: "unknown ATTACH option '{key}'; valid options are TYPE and URI"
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
        let uri = match uri {
            Some(OptionValue::String(uri)) => rest_uri(uri)?,
            Some(_) => {
                polars_bail!(SQLInterface: "the ATTACH option URI takes a string in single quotes")
            },
            None => polars_bail!(
                SQLInterface: "ATTACH needs the address of the catalog; write `{ATTACH_USAGE}`"
            ),
        };
        Ok(CatalogSource::Rest {
            uri,
            warehouse: (!self.warehouse.is_empty()).then(|| PlSmallStr::from_str(&self.warehouse)),
        })
    }
}
