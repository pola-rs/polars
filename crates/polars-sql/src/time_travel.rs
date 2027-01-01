//! Time travel on catalog tables: `[FOR] VERSION AS OF x`, `[FOR] TIMESTAMP AS OF ts`,
//! `FOR SYSTEM_TIME AS OF ts` and `AT (VERSION|TIMESTAMP => x)`.
//!
//! sqlparser's generic dialect parses none of them, so [`extract_table_versions`] takes the
//! clause out of the tokens and [`TableVersions::attach`] puts it on the table factor it
//! follows. A clause that no table factor claims is an error, so it is never lost.
//! On a write's table, the clause names the branch written ([`take_write_version`]).
//! Temporary: replace this pass once a sqlparser release parses these forms.
use std::ops::ControlFlow;

use polars_core::prelude::*;
use polars_plan::plans::{is_iso_date, is_iso_datetime, strip_utc_offset};
use polars_utils::aliases::PlHashMap;
use sqlparser::ast::{
    DataType as SQLDataType, Expr as SQLExpr, FromTable, Ident, ObjectName, ObjectNamePart,
    SetExpr, Statement, TableFactor, TableObject, TableVersion, TimezoneInfo, UnaryOperator,
    Value as SQLValue, VisitMut, VisitorMut,
};
use sqlparser::dialect::GenericDialect;
use sqlparser::keywords::{Keyword, RESERVED_FOR_TABLE_ALIAS};
use sqlparser::parser::Parser;
use sqlparser::tokenizer::{Token, TokenWithSpan};

use crate::subquery::strip_nested;
use crate::{SQLContext, dyn_visit};

/// The time travel clauses taken out of a query, by the position (line, column) of the table
/// name each follows, and whether each is `AT (...)`. Each must be attached, or refused.
#[must_use]
pub(crate) struct TableVersions(PlHashMap<(u64, u64), (TableVersion, bool)>);

impl TableVersions {
    /// Put each clause on the table factor whose name starts at its position.
    pub(crate) fn attach<T: VisitMut>(mut self, nodes: &mut [T]) -> PolarsResult<()> {
        // No written table name holds a version part.
        for node in nodes.iter_mut() {
            if let ControlFlow::Break(err) = dyn_visit::visit_mut(node, &mut NoVersionParts) {
                return Err(err);
            }
        }
        if self.0.is_empty() {
            return Ok(());
        }
        let mut attach = Attach(&mut self.0);
        for node in nodes {
            if let ControlFlow::Break(err) = dyn_visit::visit_mut(node, &mut attach) {
                return Err(err);
            }
        }
        self.refuse()
    }

    /// An error if a clause was taken out where no table factor can take it.
    pub(crate) fn refuse(self) -> PolarsResult<()> {
        match self.0.iter().min_by_key(|(at, _)| **at) {
            None => Ok(()),
            Some((_, (version, _))) => polars_bail!(
                SQLInterface: "`{}` must follow the name of a table", version
            ),
        }
    }
}

/// An error for a written table name with a version part (see `MARKER`).
struct NoVersionParts;

impl VisitorMut for NoVersionParts {
    type Break = PolarsError;

    fn pre_visit_relation(&mut self, name: &mut ObjectName) -> ControlFlow<PolarsError> {
        refuse_version_part(name)
    }

    // The names of a `DROP` are no relations.
    fn pre_visit_statement(&mut self, stmt: &mut Statement) -> ControlFlow<PolarsError> {
        if let Statement::Drop { names, .. } = stmt {
            for name in names {
                refuse_version_part(name)?;
            }
        }
        ControlFlow::Continue(())
    }
}

fn refuse_version_part(name: &ObjectName) -> ControlFlow<PolarsError> {
    let versioned = name.0.iter().any(|part| {
        part.as_ident()
            .is_some_and(|ident| ident.value.contains(MARKER))
    });
    if versioned {
        return ControlFlow::Break(polars_err!(SQLInterface: "invalid table name {}", name));
    }
    ControlFlow::Continue(())
}

struct Attach<'a>(&'a mut PlHashMap<(u64, u64), (TableVersion, bool)>);

impl VisitorMut for Attach<'_> {
    type Break = PolarsError;

    // An `INSERT` or `TRUNCATE` table is no factor: its clause becomes a version name part.
    fn pre_visit_statement(&mut self, stmt: &mut Statement) -> ControlFlow<PolarsError> {
        // A write names its branch with `FOR VERSION AS OF` only.
        let target = match &*stmt {
            Statement::Delete(delete) => {
                let (FromTable::WithFromKeyword(from) | FromTable::WithoutKeyword(from)) =
                    &delete.from;
                from.first().map(|from| &from.relation)
            },
            Statement::Update(update) => Some(&update.table.relation),
            Statement::Merge(merge) => Some(&merge.table),
            _ => None,
        };
        let target = match target {
            Some(TableFactor::Table { name, .. }) => name_start(name),
            _ => None,
        };
        if let Some((version, true)) = target.and_then(|at| self.0.get(&at)) {
            return ControlFlow::Break(at_form_error(version));
        }
        let names: Vec<&mut ObjectName> = match stmt {
            Statement::Insert(insert) => match &mut insert.table {
                TableObject::TableName(name) => vec![name],
                _ => Vec::new(),
            },
            Statement::Truncate(truncate) => truncate
                .table_names
                .iter_mut()
                .map(|target| &mut target.name)
                .collect(),
            _ => Vec::new(),
        };
        for name in names {
            if let Some((found, at_form)) = name_start(name).and_then(|at| self.0.remove(&at)) {
                if at_form {
                    return ControlFlow::Break(at_form_error(&found));
                }
                match VersionSpec::from_table_version(&found) {
                    Ok(spec) => name
                        .0
                        .push(ObjectNamePart::Identifier(Ident::new(spec.marker()))),
                    Err(err) => return ControlFlow::Break(err),
                }
            }
        }
        ControlFlow::Continue(())
    }

    fn pre_visit_table_factor(&mut self, factor: &mut TableFactor) -> ControlFlow<PolarsError> {
        let TableFactor::Table { name, version, .. } = factor else {
            return ControlFlow::Continue(());
        };
        if let Some((found, _)) = name_start(name).and_then(|at| self.0.remove(&at)) {
            if version.is_some() {
                return ControlFlow::Break(polars_err!(
                    SQLInterface: "table '{}' takes one time travel clause", name
                ));
            }
            *version = Some(found);
        }
        ControlFlow::Continue(())
    }
}

fn at_form_error(version: &TableVersion) -> PolarsError {
    let written = match version {
        TableVersion::TimestampAsOf(value) => format!("AT (TIMESTAMP => {value})"),
        TableVersion::VersionAsOf(value) => format!("AT (VERSION => {value})"),
        other => other.to_string(),
    };
    polars_err!(
        SQLInterface: "a write names its branch with FOR VERSION AS OF '<branch>', not `{}`", written
    )
}

fn name_start(name: &ObjectName) -> Option<(u64, u64)> {
    let start = name.0.first()?.as_ident()?.span.start;
    Some((start.line, start.column))
}

/// Take the time travel clauses out of `tokens` (see the module docs), in one pass.
pub(crate) fn extract_table_versions(
    tokens: &mut Vec<TokenWithSpan>,
) -> PolarsResult<TableVersions> {
    let input = std::mem::take(tokens);
    let mut found = PlHashMap::new();
    // Per output token: whether a comma or `(` starts a FROM item, and for a `)` the index of
    // its `(`.
    let mut starts_item = Vec::with_capacity(input.len());
    let mut opened_at = Vec::with_capacity(input.len());
    let mut open = Vec::new();
    // Whether the tokens are in a FROM list, per parenthesis depth.
    let mut in_from = vec![false];
    let mut i = 0;
    while i < input.len() {
        let head = clause_head(&input, i);
        if head.is_some()
            && let Some(function) = table_function_before(tokens, &opened_at)
            && ["read_iceberg", "iceberg_scan"].contains(&function.to_lowercase().as_str())
        {
            polars_bail!(
                SQLInterface: "`{}` takes the version as an option, not a time travel clause: \
                snapshot_id => <id>, ref => '<branch or tag>' or as_of => TIMESTAMP '<time>'",
                function
            );
        }
        if let Some((kind, at_form, value_start)) = head
            && let Some(name) = table_name_before(tokens, &starts_item, &opened_at)
        {
            let (value, end) = clause_value(&input, value_start, at_form, kind)?;
            let version = match kind {
                Kind::Version => TableVersion::VersionAsOf(value),
                Kind::Timestamp => TableVersion::TimestampAsOf(value),
            };
            let at = tokens[name].span.start;
            if let Some((first, _)) = found.insert((at.line, at.column), (version, at_form)) {
                polars_bail!(SQLInterface: "a table takes one time travel clause, not `{}` and another", first);
            }
            i = end;
            continue;
        }
        let token = &input[i].token;
        let from = in_from.last().copied().unwrap_or(false);
        starts_item.push(from && matches!(token, Token::Comma | Token::LParen));
        opened_at.push(usize::MAX);
        match token {
            Token::LParen => {
                open.push(tokens.len());
                in_from.push(from);
            },
            Token::RParen => {
                if let Some(at) = open.pop() {
                    *opened_at.last_mut().unwrap() = at;
                }
                if in_from.len() > 1 {
                    in_from.pop();
                }
            },
            // a keyword after `AS` is an alias
            Token::Word(w)
                if w.quote_style.is_none()
                    && !prev(tokens, tokens.len())
                        .is_some_and(|j| is_keyword(&tokens[j].token, Keyword::AS)) =>
            {
                use Keyword::*;
                // clauses that end a FROM list, and can't appear inside an expression
                let ends = [
                    SELECT, WHERE, GROUP, HAVING, ORDER, LIMIT, OFFSET, UNION, EXCEPT, INTERSECT,
                    QUALIFY, WINDOW, RETURNING,
                ];
                if let Some(state) = in_from.last_mut() {
                    if matches!(w.keyword, FROM | JOIN | USING) {
                        *state = true;
                    } else if ends.contains(&w.keyword) {
                        *state = false;
                    }
                }
            },
            _ => {},
        }
        tokens.push(input[i].clone());
        i += 1;
    }
    Ok(TableVersions(found))
}

/// The kind of value a time travel clause selects by.
#[derive(Clone, Copy)]
enum Kind {
    Version,
    Timestamp,
}

fn is_keyword(token: &Token, keyword: Keyword) -> bool {
    matches!(token, Token::Word(w) if w.keyword == keyword && w.quote_style.is_none())
}

fn is_significant(token: &Token) -> bool {
    !matches!(token, Token::Whitespace(_))
}

/// The index of the significant token after `i`.
fn next(tokens: &[TokenWithSpan], i: usize) -> Option<usize> {
    (i + 1..tokens.len()).find(|&j| is_significant(&tokens[j].token))
}

/// The index of the significant token before `i`.
fn prev(tokens: &[TokenWithSpan], i: usize) -> Option<usize> {
    (0..i).rev().find(|&j| is_significant(&tokens[j].token))
}

/// Whether the significant tokens from `i` are `keywords`; the index after the last.
fn keywords_at(tokens: &[TokenWithSpan], i: usize, keywords: &[Keyword]) -> Option<usize> {
    let mut at = Some(i);
    let mut last = i;
    for keyword in keywords {
        let j = at?;
        if !is_keyword(&tokens[j].token, *keyword) {
            return None;
        }
        last = j;
        at = next(tokens, j);
    }
    Some(last + 1)
}

/// A clause head at `i`: its kind, whether it is the `AT (... => ...)` form, and where its
/// value starts.
fn clause_head(tokens: &[TokenWithSpan], i: usize) -> Option<(Kind, bool, usize)> {
    use Keyword::{AS, AT, FOR, OF, SYSTEM_TIME, TIMESTAMP, VERSION};
    for (kind, keyword) in [(Kind::Version, VERSION), (Kind::Timestamp, TIMESTAMP)] {
        if let Some(end) = keywords_at(tokens, i, &[FOR, keyword, AS, OF])
            .or_else(|| keywords_at(tokens, i, &[keyword, AS, OF]))
        {
            return Some((kind, false, end));
        }
    }
    if let Some(end) = keywords_at(tokens, i, &[FOR, SYSTEM_TIME, AS, OF]) {
        return Some((Kind::Timestamp, false, end));
    }
    if is_keyword(&tokens[i].token, AT) {
        let open = next(tokens, i)?;
        let word = next(tokens, open)?;
        let arrow = next(tokens, word)?;
        if tokens[open].token == Token::LParen && tokens[arrow].token == Token::RArrow {
            let kind = match &tokens[word].token {
                t if is_keyword(t, VERSION) => Kind::Version,
                t if is_keyword(t, TIMESTAMP) => Kind::Timestamp,
                _ => return None,
            };
            return Some((kind, true, arrow + 1));
        }
    }
    None
}

/// A word that can be part of a table name or be its alias without `AS`.
fn is_name_word(token: &Token) -> bool {
    match token {
        Token::Word(w) if w.quote_style.is_some() => true,
        Token::Word(w) => {
            !RESERVED_FOR_TABLE_ALIAS.contains(&w.keyword)
                && !matches!(w.keyword, Keyword::FROM | Keyword::AS)
        },
        _ => false,
    }
}

/// The first token of the dotted name ending at `end`, if a FROM item starts there: after
/// `FROM`, `JOIN` or `USING`, or a comma or the parenthesis of a grouped relation in a FROM
/// list (`starts_item`). A part next to a `.` may be any word.
fn table_name_ending_at(
    tokens: &[TokenWithSpan],
    starts_item: &[bool],
    end: usize,
) -> Option<usize> {
    let is_dot = |j: Option<usize>| j.is_some_and(|j| tokens[j].token == Token::Period);
    let mut start = end;
    let qualified = is_dot(prev(tokens, end));
    let is_part = |j: usize, qualified: bool| match &tokens[j].token {
        Token::Word(_) if qualified => true,
        token => is_name_word(token),
    };
    if !is_part(end, qualified) {
        return None;
    }
    while let Some(dot) = prev(tokens, start)
        && tokens[dot].token == Token::Period
    {
        let part = prev(tokens, dot)?;
        if !is_part(part, true) {
            return None;
        }
        start = part;
    }
    let before = prev(tokens, start)?;
    let starts = starts_item[before]
        || [Keyword::FROM, Keyword::JOIN, Keyword::USING]
            .iter()
            .any(|k| is_keyword(&tokens[before].token, *k))
        || starts_write_target(tokens, before);
    starts.then_some(start)
}

/// Whether the token at `i` ends the prefix of a write's table (`INSERT INTO`, `UPDATE`, ...).
fn starts_write_target(tokens: &[TokenWithSpan], i: usize) -> bool {
    use Keyword::*;
    let is =
        |j: usize, keywords: &[Keyword]| keywords.iter().any(|k| is_keyword(&tokens[j].token, *k));
    // A statement starts after nothing, `;`, a `WITH` list's `)` or `EXPLAIN`.
    let starts_statement = |j: usize| {
        prev(tokens, j).is_none_or(|p| {
            matches!(tokens[p].token, Token::SemiColon | Token::RParen)
                || is(p, &[EXPLAIN, ANALYZE, VERBOSE])
        })
    };
    // A keyword after a `.` is part of a name.
    if prev(tokens, i).is_some_and(|j| tokens[j].token == Token::Period) {
        return false;
    }
    if is(i, &[INTO]) && prev(tokens, i).is_some_and(|j| is(j, &[MERGE])) {
        return true;
    }
    if is(i, &[UPDATE, DELETE]) {
        return starts_statement(i);
    }
    let mut j = i;
    while is(j, &[INTO, OVERWRITE, TABLE, IF, EXISTS, ONLY]) {
        let Some(before) = prev(tokens, j) else {
            return false;
        };
        j = before;
    }
    // A bare `INSERT t` or `TRUNCATE t` needs a statement start (`FROM truncate t` reads).
    is(j, &[INSERT, TRUNCATE]) && (j != i || starts_statement(j))
}

/// The first token of the table name that a clause after the last of `tokens` follows: right
/// after the name, or after its `[AS] alias [(columns)]`.
fn table_name_before(
    tokens: &[TokenWithSpan],
    starts_item: &[bool],
    opened_at: &[usize],
) -> Option<usize> {
    let last = prev(tokens, tokens.len())?;
    if let Some(name) = table_name_ending_at(tokens, starts_item, last) {
        return Some(name);
    }
    let mut alias = last;
    if tokens[alias].token == Token::RParen {
        let open = *opened_at.get(alias).filter(|&&at| at != usize::MAX)?;
        alias = prev(tokens, open)?;
    }
    let mut end = prev(tokens, alias)?;
    // after an explicit `AS`, any word is an alias
    if is_keyword(&tokens[end].token, Keyword::AS) {
        if !matches!(tokens[alias].token, Token::Word(_)) {
            return None;
        }
        end = prev(tokens, end)?;
    } else if !is_name_word(&tokens[alias].token) {
        return None;
    }
    let name = table_name_ending_at(tokens, starts_item, end)?;
    // An `INSERT` or `TRUNCATE` table takes no alias (`t VALUES (1)`).
    let takes_alias = prev(tokens, name).is_none_or(|before| {
        !starts_write_target(tokens, before)
            || [Keyword::UPDATE, Keyword::DELETE]
                .iter()
                .any(|k| is_keyword(&tokens[before].token, *k))
            || (is_keyword(&tokens[before].token, Keyword::INTO)
                && prev(tokens, before)
                    .is_some_and(|j| is_keyword(&tokens[j].token, Keyword::MERGE)))
    });
    takes_alias.then_some(name)
}

/// The name of the function whose call, with its `[AS] alias`, ends the last of `tokens`.
fn table_function_before<'a>(tokens: &'a [TokenWithSpan], opened_at: &[usize]) -> Option<&'a str> {
    let mut last = prev(tokens, tokens.len())?;
    if matches!(tokens[last].token, Token::Word(_)) {
        last = prev(tokens, last)?;
        if is_keyword(&tokens[last].token, Keyword::AS) {
            last = prev(tokens, last)?;
        }
    }
    if tokens[last].token != Token::RParen {
        return None;
    }
    let open = *opened_at.get(last).filter(|&&at| at != usize::MAX)?;
    match &tokens[prev(tokens, open)?].token {
        Token::Word(w) => Some(&w.value),
        _ => None,
    }
}

/// The literal value of a clause starting at `start`, and the index after the clause.
fn clause_value(
    tokens: &[TokenWithSpan],
    start: usize,
    at_form: bool,
    kind: Kind,
) -> PolarsResult<(SQLExpr, usize)> {
    // a literal is a few tokens: parse from a slice of 16 significant ones, so the work stays
    // linear, and only a prefix expression, so a following alias is not taken as an operator
    let stop = (start..tokens.len())
        .filter(|&j| is_significant(&tokens[j].token))
        .nth(16)
        .unwrap_or(tokens.len());
    let mut parser =
        Parser::new(&GenericDialect).with_tokens_with_locations(tokens[start..stop].to_vec());
    let value = parser
        .parse_prefix()
        .map_err(|e| polars_err!(SQLInterface: "invalid time travel value: {}", e))?;
    let mut end = start + parser.index();
    if at_form {
        let close = next(tokens, end - 1)
            .filter(|&j| tokens[j].token == Token::RParen)
            .ok_or_else(|| polars_err!(SQLInterface: "expected `)` after the time travel value `{}`", value))?;
        end = close + 1;
    }
    if let (Kind::Version, SQLExpr::Identifier(ident)) = (kind, &value) {
        polars_bail!(
            SQLInterface: "time travel takes a literal value, not `{}`: quote a branch or tag name, '{}'", value, ident.value
        );
    }
    polars_ensure!(
        is_literal(&value),
        SQLInterface: "time travel takes a literal value, not `{}`", value
    );
    Ok((value, end))
}

fn is_literal(expr: &SQLExpr) -> bool {
    match expr {
        SQLExpr::Value(v) => matches!(
            v.value,
            SQLValue::Number(..) | SQLValue::SingleQuotedString(_)
        ),
        SQLExpr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => matches!(&**expr, SQLExpr::Value(v) if matches!(v.value, SQLValue::Number(..))),
        SQLExpr::TypedString(_) => true,
        _ => false,
    }
}

/// What a time travel clause selects.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VersionSpec {
    /// A snapshot by its id.
    Snapshot(i64),
    /// A branch or tag by its name.
    Ref(String),
    /// The snapshot current on the main branch at this time, in microseconds since the epoch.
    Timestamp(i64),
}

/// Marks the name part that holds the version of a versioned catalog table. No table name
/// starts with it.
const MARKER: char = '\0';

/// The digits of a number literal, with a leading `-` if it is negated.
pub(crate) fn signed_number(expr: &SQLExpr) -> Option<String> {
    let (expr, sign) = match strip_nested(expr) {
        SQLExpr::UnaryOp {
            op: UnaryOperator::Minus,
            expr,
        } => (strip_nested(expr), "-"),
        expr => (expr, ""),
    };
    match expr {
        SQLExpr::Value(v) => match &v.value {
            SQLValue::Number(n, _) => Some(format!("{sign}{n}")),
            _ => None,
        },
        _ => None,
    }
}

impl VersionSpec {
    /// The version a clause selects. A timestamp without time zone is UTC.
    pub(crate) fn from_table_version(version: &TableVersion) -> PolarsResult<Self> {
        match version {
            TableVersion::VersionAsOf(expr) => {
                if let Some(n) = signed_number(expr) {
                    let id = n.parse::<i64>().map_err(
                        |_| polars_err!(SQLInterface: "invalid snapshot id {}: expected a 64-bit integer", n),
                    )?;
                    return Ok(Self::Snapshot(id));
                }
                match expr {
                    SQLExpr::Value(v) => match &v.value {
                        SQLValue::SingleQuotedString(name) => Ok(Self::Ref(name.clone())),
                        _ => {
                            polars_bail!(SQLInterface: "VERSION AS OF takes a snapshot id or a branch or tag name, not `{}`", expr)
                        },
                    },
                    _ => {
                        polars_bail!(SQLInterface: "VERSION AS OF takes a snapshot id or a branch or tag name, not `{}`", expr)
                    },
                }
            },
            TableVersion::TimestampAsOf(expr) => {
                polars_ensure!(
                    signed_number(expr).is_none(),
                    SQLInterface: "TIMESTAMP AS OF takes a timestamp, not the number {} (for a snapshot id, use VERSION AS OF)", expr
                );
                Ok(Self::Timestamp(timestamp_micros(expr)?))
            },
            other => polars_bail!(SQLInterface: "unsupported time travel clause `{}`", other),
        }
    }

    /// The name part that holds this version in a versioned table name.
    pub(crate) fn marker(&self) -> String {
        match self {
            Self::Snapshot(id) => format!("{MARKER}snapshot:{id}"),
            Self::Ref(name) => format!("{MARKER}ref:{name}"),
            Self::Timestamp(us) => format!("{MARKER}timestamp:{us}"),
        }
    }

    fn from_marker(part: &str) -> Option<Self> {
        let (kind, value) = part.strip_prefix(MARKER)?.split_once(':')?;
        match kind {
            "snapshot" => value.parse().ok().map(Self::Snapshot),
            "ref" => Some(Self::Ref(value.to_owned())),
            "timestamp" => value.parse().ok().map(Self::Timestamp),
            _ => None,
        }
    }
}

impl std::fmt::Display for VersionSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Snapshot(id) => write!(f, "VERSION AS OF {id}"),
            Self::Ref(name) => write!(f, "VERSION AS OF '{}'", name.replace('\'', "''")),
            Self::Timestamp(us) => match chrono::DateTime::from_timestamp_micros(*us) {
                Some(ts) => write!(
                    f,
                    "TIMESTAMP AS OF '{}'",
                    ts.format("%Y-%m-%d %H:%M:%S%.f%:z")
                ),
                None => write!(f, "TIMESTAMP AS OF {us}"),
            },
        }
    }
}

/// The instant of a timestamp literal: ISO text, read as `CAST('<text>' AS TIMESTAMPTZ)`
/// reads it. A UTC offset in the text is kept (a `TIMESTAMP` literal would drop it), no
/// offset is UTC. A `DATE` is its midnight.
pub(crate) fn timestamp_micros(expr: &SQLExpr) -> PolarsResult<i64> {
    let invalid = || polars_err!(SQLInterface: "TIMESTAMP AS OF takes an ISO timestamp or date, not `{}`", expr);
    let (text, date_only) = match expr {
        SQLExpr::Value(v) => match &v.value {
            SQLValue::SingleQuotedString(text) => (text, false),
            _ => return Err(invalid()),
        },
        SQLExpr::TypedString(typed) => match (&typed.data_type, &typed.value.value) {
            (SQLDataType::Date, SQLValue::SingleQuotedString(text)) => (text, true),
            (
                SQLDataType::Timestamp(_, TimezoneInfo::WithTimeZone | TimezoneInfo::Tz),
                SQLValue::SingleQuotedString(text),
            ) => (text, false),
            (
                SQLDataType::Timestamp(..) | SQLDataType::Datetime(_),
                SQLValue::SingleQuotedString(text),
            ) => {
                // Polars SQL drops such an offset elsewhere, other engines keep it
                polars_ensure!(
                    strip_utc_offset(text) == text,
                    SQLInterface: "TIMESTAMP AS OF: `{}` has a UTC offset but no time zone type; write TIMESTAMPTZ '{}' or '{}'", expr, text, text
                );
                (text, false)
            },
            _ => return Err(invalid()),
        },
        _ => return Err(invalid()),
    };
    let iso = is_iso_date(text) || (!date_only && is_iso_datetime(text));
    polars_ensure!(iso, SQLInterface: "{}", invalid());
    let value = SQLValue::SingleQuotedString(text.clone());
    let df = SQLContext::new()
        .execute(&format!("SELECT CAST({value} AS TIMESTAMPTZ) AS ts"))
        .and_then(|lf| lf.collect())
        .map_err(|_| invalid())?;
    let ts = df
        .column("ts")?
        .cast(&DataType::Datetime(TimeUnit::Microseconds, None))?;
    ts.cast(&DataType::Int64)?.i64()?.get(0).ok_or_else(invalid)
}

/// Take the clause off the table `stmt` writes: the version a catalog write is made at.
pub(crate) fn take_write_version(stmt: &mut Statement) -> PolarsResult<Option<VersionSpec>> {
    let version = take_own_write_version(stmt)?;
    refuse_write_versions(stmt)?;
    Ok(version)
}

/// An error for a time travel clause on a nested write or one in a macro.
pub(crate) fn refuse_write_versions<T: VisitMut>(node: &mut T) -> PolarsResult<()> {
    if let ControlFlow::Break(name) = dyn_visit::visit_mut(node, &mut NestedWriteVersion) {
        polars_bail!(
            SQLInterface: "a time travel clause on table '{}' is not supported here", name
        );
    }
    Ok(())
}

/// A nested write whose table holds a version part, by its name.
struct NestedWriteVersion;

impl VisitorMut for NestedWriteVersion {
    type Break = String;

    fn pre_visit_statement(&mut self, stmt: &mut Statement) -> ControlFlow<String> {
        let target = match stmt {
            Statement::Delete(delete) => {
                let (FromTable::WithFromKeyword(from) | FromTable::WithoutKeyword(from)) =
                    &delete.from;
                from.first().map(|from| &from.relation)
            },
            Statement::Update(update) => Some(&update.table.relation),
            Statement::Merge(merge) => Some(&merge.table),
            _ => None,
        };
        if let Some(TableFactor::Table {
            name,
            version: Some(_),
            ..
        }) = target
        {
            return ControlFlow::Break(name.to_string());
        }
        let names: Vec<&ObjectName> = match stmt {
            Statement::Insert(insert) => match &insert.table {
                TableObject::TableName(name) => vec![name],
                _ => Vec::new(),
            },
            Statement::Truncate(truncate) => truncate.table_names.iter().map(|t| &t.name).collect(),
            _ => Vec::new(),
        };
        for name in names {
            let (versioned, written): (Vec<_>, Vec<_>) = name.0.iter().partition(|part| {
                part.as_ident()
                    .is_some_and(|ident| is_version_part(&ident.value))
            });
            if !versioned.is_empty() {
                let written: Vec<String> = written.iter().map(|part| part.to_string()).collect();
                return ControlFlow::Break(written.join("."));
            }
        }
        ControlFlow::Continue(())
    }
}

fn take_own_write_version(stmt: &mut Statement) -> PolarsResult<Option<VersionSpec>> {
    let from_slot = |factor: &mut TableFactor| match factor {
        TableFactor::Table { version, .. } => version
            .take()
            .map(|version| VersionSpec::from_table_version(&version))
            .transpose(),
        _ => Ok(None),
    };
    let from_name = |name: &mut ObjectName| {
        let spec = name
            .0
            .last()
            .and_then(|part| part.as_ident())
            .and_then(|ident| VersionSpec::from_marker(&ident.value));
        if spec.is_some() {
            name.0.pop();
        }
        spec
    };
    match stmt {
        Statement::Insert(insert) => Ok(match &mut insert.table {
            TableObject::TableName(name) => from_name(name),
            _ => None,
        }),
        Statement::Truncate(truncate) => Ok(truncate
            .table_names
            .iter_mut()
            .fold(None, |found, target| from_name(&mut target.name).or(found))),
        Statement::Delete(delete) => {
            let (FromTable::WithFromKeyword(from) | FromTable::WithoutKeyword(from)) =
                &mut delete.from;
            match from.first_mut() {
                Some(from) => from_slot(&mut from.relation),
                None => Ok(None),
            }
        },
        Statement::Update(update) => from_slot(&mut update.table.relation),
        Statement::Merge(merge) => from_slot(&mut merge.table),
        Statement::Query(query) => match query.body.as_mut() {
            SetExpr::Insert(stmt)
            | SetExpr::Update(stmt)
            | SetExpr::Delete(stmt)
            | SetExpr::Merge(stmt) => take_own_write_version(stmt),
            _ => Ok(None),
        },
        Statement::Explain { statement, .. } => take_own_write_version(statement),
        _ => Ok(None),
    }
}

/// Split a table key into the table name and its version, if versioned.
pub(crate) fn split_version(key: &[String]) -> (&[String], Option<VersionSpec>) {
    match key.split_last() {
        Some((last, name)) => match VersionSpec::from_marker(last) {
            Some(spec) => (name, Some(spec)),
            None => (key, None),
        },
        None => (key, None),
    }
}

/// Whether a name part is reserved for versions; no written name may have one.
pub(crate) fn is_version_part(part: &str) -> bool {
    part.starts_with(MARKER)
}

/// A dotted table key without its version, if versioned.
pub(crate) fn unversioned_key(key: &str) -> &str {
    key.find(&format!(".{MARKER}")).map_or(key, |at| &key[..at])
}

/// The key of a table name at a version: the name, then the version's marker.
pub(crate) fn with_version(mut name: Vec<String>, version: Option<&VersionSpec>) -> Vec<String> {
    name.extend(version.map(VersionSpec::marker));
    name
}
