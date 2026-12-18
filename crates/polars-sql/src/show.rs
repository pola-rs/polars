//! `SHOW TABLES` and `SHOW SCHEMAS`: their clauses, checked before anything is listed.

use polars_core::prelude::*;
use sqlparser::ast::{
    ObjectName, ShowStatementFilter, ShowStatementFilterPosition, ShowStatementIn,
    ShowStatementInParentType, ShowStatementOptions, Statement,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::keywords::Keyword;
use sqlparser::tokenizer::{Token, Tokenizer};

/// The `LIKE` or `ILIKE` pattern of a `SHOW` statement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShowPattern {
    /// The pattern as written.
    pub pattern: String,
    /// `ILIKE`: match ignoring case.
    pub case_insensitive: bool,
}

impl ShowPattern {
    /// The pattern as an anchored regex, matching as the `LIKE` operator does.
    pub fn regex(&self) -> String {
        let flags = if self.case_insensitive {
            "(?is)^"
        } else {
            "(?s)^"
        };
        let mut regex = String::from(flags);
        for c in self.pattern.chars() {
            match c {
                '%' => regex.push_str(".*"),
                '_' => regex.push('.'),
                c => regex.push_str(&regex::escape(c.encode_utf8(&mut [0; 4]))),
            }
        }
        regex.push('$');
        regex
    }
}

/// The statement a `SHOW` clause belongs to.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Show {
    Tables,
    Schemas,
}

impl Show {
    /// The statement's keywords.
    fn name(self) -> &'static str {
        match self {
            Show::Tables => "SHOW TABLES",
            Show::Schemas => "SHOW SCHEMAS",
        }
    }

    /// How the statement names what it lists.
    fn in_hint(self) -> &'static str {
        match self {
            Show::Tables => "IN <catalog>.<schema>",
            Show::Schemas => "IN <catalog>",
        }
    }
}

/// The name after `IN`/`FROM`, if any, and the pattern the listed names match.
pub(crate) struct ShowParts<'a> {
    pub parent: Option<&'a ObjectName>,
    pub pattern: Option<ShowPattern>,
}

/// The parts of a `SHOW TABLES`; an error for a clause it does not support.
pub(crate) fn show_tables_parts(stmt: &Statement) -> PolarsResult<ShowParts<'_>> {
    let Statement::ShowTables {
        terse,
        history,
        extended,
        full,
        external,
        show_options,
    } = stmt
    else {
        polars_bail!(SQLInterface: "expected SHOW TABLES");
    };
    for (set, word) in [
        (terse, "TERSE"),
        (history, "HISTORY"),
        (extended, "EXTENDED"),
        (full, "FULL"),
        (external, "EXTERNAL"),
    ] {
        polars_ensure!(!*set, SQLInterface: "`SHOW TABLES` does not support {}", word);
    }
    show_options_parts(Show::Tables, show_options)
}

/// The parts of a `SHOW SCHEMAS`; an error for a clause it does not support.
pub(crate) fn show_schemas_parts(stmt: &Statement) -> PolarsResult<ShowParts<'_>> {
    let Statement::ShowSchemas {
        terse,
        history,
        show_options,
    } = stmt
    else {
        polars_bail!(SQLInterface: "expected SHOW SCHEMAS");
    };
    for (set, word) in [(terse, "TERSE"), (history, "HISTORY")] {
        polars_ensure!(!*set, SQLInterface: "`SHOW SCHEMAS` does not support {}", word);
    }
    show_options_parts(Show::Schemas, show_options)
}

/// The parts of the options of a `SHOW TABLES` or `SHOW SCHEMAS`.
fn show_options_parts(show: Show, options: &ShowStatementOptions) -> PolarsResult<ShowParts<'_>> {
    let ShowStatementOptions {
        show_in,
        starts_with,
        limit,
        limit_from,
        filter_position,
    } = options;
    let statement = show.name();
    polars_ensure!(
        starts_with.is_none(),
        SQLInterface: "`{}` does not support STARTS WITH; use LIKE '<prefix>%'", statement
    );
    polars_ensure!(
        limit.is_none(),
        SQLInterface: "`{}` does not support LIMIT; limit the result instead", statement
    );
    polars_ensure!(
        limit_from.is_none(),
        SQLInterface: "`{}` does not support FROM after the pattern; write {} before LIKE", statement, show.in_hint()
    );
    let pattern = match filter_position {
        None => None,
        Some(
            ShowStatementFilterPosition::Infix(filter)
            | ShowStatementFilterPosition::Suffix(filter),
        ) => Some(match filter {
            ShowStatementFilter::Like(pattern) => ShowPattern {
                pattern: pattern.clone(),
                case_insensitive: false,
            },
            ShowStatementFilter::ILike(pattern) => ShowPattern {
                pattern: pattern.clone(),
                case_insensitive: true,
            },
            ShowStatementFilter::Where(_) => polars_bail!(
                SQLInterface: "`{}` does not support WHERE; use LIKE '<pattern>', or filter the result", statement
            ),
            ShowStatementFilter::NoKeyword(_) => polars_bail!(
                SQLInterface: "`{}` takes LIKE '<pattern>'; write LIKE before the pattern", statement
            ),
        }),
    };
    let parent = match show_in {
        None => None,
        Some(ShowStatementIn {
            clause: _,
            parent_type,
            parent_name,
        }) => match (parent_type, parent_name) {
            (None, Some(name)) => Some(name),
            (Some(ShowStatementInParentType::Schema), Some(name)) if show == Show::Tables => {
                Some(name)
            },
            (Some(parent_type), None) => polars_bail!(
                SQLInterface: "`{}` IN {} expects a name; to name a schema '{}', quote it",
                statement, parent_type, parent_type.to_string().to_lowercase()
            ),
            (Some(parent_type), Some(_)) => polars_bail!(
                SQLInterface: "`{}` IN {} is not supported; write {}", statement, parent_type, show.in_hint()
            ),
            (None, None) => polars_bail!(SQLInterface: "`{}` IN expects a name", statement),
        },
    };
    if let Some(name) = parent {
        for part in &name.0 {
            let Some(ident) = part.as_ident() else {
                polars_bail!(SQLInterface: "`{}` IN expects a name, not '{}'", statement, name)
            };
            polars_ensure!(
                ident.quote_style != Some('\''),
                SQLInterface: "`{}` IN expects a name, not a string: write {} without single quotes", statement, name
            );
        }
    }
    Ok(ShowParts { parent, pattern })
}

/// A name as SQL writes it, each part quoted unless a plain lowercase identifier.
// Keep in step with `_sql_name` in py-polars/src/polars/sql/context.py.
pub(crate) fn sql_name<'a>(parts: impl IntoIterator<Item = &'a str>) -> String {
    // Words the parser takes as a parent type right after `SHOW ... IN`.
    const PARENT_TYPES: [&str; 5] = ["account", "database", "schema", "table", "view"];
    let plain = |part: &str| {
        part.starts_with(|c: char| c.is_ascii_lowercase() || c == '_')
            && part
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
            && !PARENT_TYPES.contains(&part)
    };
    parts
        .into_iter()
        .map(|part| {
            if plain(part) {
                part.to_string()
            } else {
                format!("\"{}\"", part.replace('"', "\"\""))
            }
        })
        .collect::<Vec<_>>()
        .join(".")
}

/// An error for what the parser drops or folds: words before `TABLES`, a second `IN`, `LIMIT`.
pub(crate) fn check_show_keywords(query: &str, stmt: &Statement) -> PolarsResult<()> {
    let show = match stmt {
        Statement::ShowTables { .. } => Show::Tables,
        Statement::ShowSchemas { .. } => Show::Schemas,
        _ => return Ok(()),
    };
    let what = &show.name()["SHOW ".len()..];
    let tokens = Tokenizer::new(&GenericDialect, query)
        .tokenize()
        .map_err(|e| polars_err!(SQLInterface: "{}", e))?;
    let mut words = tokens
        .iter()
        .filter(|token| !matches!(token, Token::Whitespace(_)))
        .skip_while(|token| matches!(token, Token::SemiColon));
    let (_show, next) = (words.next(), words.next());
    match next {
        Some(Token::Word(word))
            if word.quote_style.is_none() && word.value.eq_ignore_ascii_case(what) => {},
        Some(token) => polars_bail!(
            SQLInterface: "`SHOW {} {}` is not supported; write `SHOW {}`", token, what, what
        ),
        None => polars_bail!(SQLInterface: "expected SHOW {}", what),
    }
    // What the parser takes the next word as, mirroring its `IN [<parent type>] <name>`.
    #[derive(Clone, Copy)]
    enum Next {
        Clause,
        ScopeName,
        Name,
        SchemaName,
    }
    let mut scopes = 0;
    let mut next = Next::Clause;
    for token in words {
        let expected = std::mem::replace(&mut next, Next::Clause);
        let word = match token {
            Token::Period => {
                next = Next::Name;
                continue;
            },
            Token::Word(word) if word.quote_style.is_none() => word,
            _ => continue,
        };
        let clause = match (expected, word.keyword) {
            (Next::ScopeName, Keyword::DATABASE | Keyword::SCHEMA) => {
                next = Next::SchemaName;
                false
            },
            (Next::ScopeName, Keyword::ACCOUNT | Keyword::TABLE | Keyword::VIEW) => {
                next = Next::Name;
                false
            },
            // The parser reads `IN SCHEMA LIMIT` as no name and a LIMIT.
            (Next::SchemaName, Keyword::LIMIT) => true,
            (Next::Clause, _) => true,
            _ => false,
        };
        if !clause {
            continue;
        }
        match word.keyword {
            Keyword::IN | Keyword::FROM => {
                scopes += 1;
                polars_ensure!(
                    scopes == 1,
                    SQLInterface: "`{}` takes one IN or FROM; write {}", show.name(), show.in_hint()
                );
                next = Next::ScopeName;
            },
            Keyword::LIMIT => polars_bail!(
                SQLInterface: "`{}` does not support LIMIT; limit the result instead", show.name()
            ),
            // The clause checks refuse a WHERE, whatever it holds.
            Keyword::WHERE => break,
            _ => {},
        }
    }
    Ok(())
}
