use polars::error::{ErrorAttachment, PolarsErrorKind, SqlLocationKind};
use polars::prelude::PolarsError;

use crate::script::{Script, Statement};

/// A position in the script, both counted from 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Location {
    pub line: usize,
    pub column: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LocationKind {
    Exact,
    /// The clause the cause is in, such as `JOIN`.
    Clause(String),
    /// Only the statement is known; the span is its start.
    Statement,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceLocation {
    pub kind: LocationKind,
    pub start: Location,
    /// After the last character of the span.
    pub end: Location,
    /// The script's line `start.line`.
    pub line: String,
}

/// A failed statement, as data for the printer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ErrorRecord {
    /// The kind of error, for example `SQLSyntaxError`.
    pub class: &'static str,
    pub message: String,
    pub location: Option<SourceLocation>,
    pub expression: Option<String>,
    pub hints: Vec<String>,
    /// For `--verbose`: the plan, the expressions and the context stack.
    pub details: String,
    /// The position of the statement in the script, counted from 1.
    pub statement: usize,
}

impl ErrorRecord {
    pub(crate) fn from_polars(
        error: &PolarsError,
        number: usize,
        statement: &Statement,
        script: &Script,
    ) -> Self {
        let mut message = format!("{error:#}");
        let statement_start = script.location_of(statement.offset);
        let mut location = error.sql_location().and_then(|location| {
            let kind = match &location.kind {
                SqlLocationKind::Exact => LocationKind::Exact,
                SqlLocationKind::Clause(clause) => LocationKind::Clause(clause.clone()),
                _ => LocationKind::Statement,
            };
            let start = in_script(statement_start, location.start.line, location.start.column)?;
            let end = in_script(statement_start, location.end.line, location.end.column)?;
            source_location(kind, start, end, script)
        });
        // sqlparser writes the position into its message, counted from the statement.
        if location.is_none()
            && let Some((rest, line, column)) = parser_position(&message)
            && let Some(start) = in_script(statement_start, line, column)
        {
            message = rest.to_string();
            let token = token_width(script.line(start.line).unwrap_or_default(), start.column);
            let end = Location {
                column: start.column + token,
                ..start
            };
            location = source_location(LocationKind::Exact, start, end, script);
        }

        let details = error
            .notes_where(|a| {
                !matches!(
                    a,
                    ErrorAttachment::SqlLocation(_) | ErrorAttachment::Hint(_)
                )
            })
            .join("\n\n");

        Self {
            class: class_of(error),
            message,
            location,
            expression: error.expressions().first().map(|expr| expr.to_string()),
            hints: error.hints().into_iter().map(String::from).collect(),
            details,
            statement: number,
        }
    }

    /// A statement that cannot be split from the script, at `at`.
    pub(crate) fn split(message: String, at: Location, number: usize, script: &Script) -> Self {
        let end = Location {
            column: at.column + 1,
            ..at
        };
        Self {
            location: source_location(LocationKind::Exact, at, end, script),
            ..Self::bare("SQLInterfaceError", message, number)
        }
    }

    pub(crate) fn internal(panic_message: &str, statement: usize) -> Self {
        let message = format!("{panic_message} (this is a bug in Polars, please report it)");
        Self::bare("InternalError", message, statement)
    }

    /// A statement that was stopped because its spilled data did not fit on disk.
    pub(crate) fn out_of_disk(statement: usize) -> Self {
        let message = "query aborted: out of disk space for spilling, \
                       see POLARS_OOC_DISK_BUDGET_MB and POLARS_OOC_MIN_FREE_DISK_MB";
        Self::bare("ComputeError", message.to_string(), statement)
    }

    fn bare(class: &'static str, message: String, statement: usize) -> Self {
        Self {
            class,
            message,
            location: None,
            expression: None,
            hints: Vec::new(),
            details: String::new(),
            statement,
        }
    }
}

/// `None` if the line may not be shown.
fn source_location(
    kind: LocationKind,
    start: Location,
    end: Location,
    script: &Script,
) -> Option<SourceLocation> {
    if script.may_hold_secret() {
        return None;
    }
    Some(SourceLocation {
        kind,
        start,
        end,
        line: script.line(start.line).unwrap_or_default().to_string(),
    })
}

/// The position in the script of `line` and `column` of a statement that starts at `start`.
fn in_script(start: Location, line: u64, column: u64) -> Option<Location> {
    let (line, column) = (usize::try_from(line).ok()?, usize::try_from(column).ok()?);
    Some(match line {
        0 => return None,
        1 => Location {
            line: start.line,
            column: start.column + column.checked_sub(1)?,
        },
        _ => Location {
            line: start.line + line - 1,
            column,
        },
    })
}

/// A sqlparser message without the position it ends with (`... at Line: 2, Column: 10`), and
/// that position.
fn parser_position(message: &str) -> Option<(&str, u64, u64)> {
    // Also inside the message of an error that wraps it.
    if !message.contains("sql parser error: ") {
        return None;
    }
    let (rest, position) = message.rsplit_once(" at Line: ")?;
    let (line, column) = position.split_once(", Column: ")?;
    Some((rest, line.parse().ok()?, column.parse().ok()?))
}

/// The number of characters of the token at `column` of `line`: a word, or one character.
fn token_width(line: &str, column: usize) -> usize {
    let is_word = |c: &char| c.is_alphanumeric() || *c == '_';
    let mut chars = line.chars().skip(column.saturating_sub(1)).peekable();
    match chars.peek() {
        Some(c) if is_word(c) => chars.take_while(is_word).count(),
        _ => 1,
    }
}

/// The class name of an error, named as the exceptions of Python Polars are.
fn class_of(error: &PolarsError) -> &'static str {
    use PolarsErrorKind::*;
    match error.reported_kind() {
        AssertionError => "AssertionError",
        ColumnNotFound => "ColumnNotFoundError",
        Duplicate => "DuplicateError",
        InvalidOperation => "InvalidOperationError",
        IO(_) => "IOError",
        NoData => "NoDataError",
        OutOfBounds => "OutOfBoundsError",
        SchemaFieldNotFound => "SchemaFieldNotFoundError",
        SchemaMismatch => "SchemaError",
        ShapeMismatch => "ShapeError",
        SQLInterface => "SQLInterfaceError",
        SQLSyntax => "SQLSyntaxError",
        StringCacheMismatch => "StringCacheMismatchError",
        StructFieldNotFound => "StructFieldNotFoundError",
        ComputeError => "ComputeError",
    }
}

#[cfg(test)]
mod tests {
    use polars::prelude::polars_err;

    use super::*;

    #[test]
    fn class_of_wrapped_error() {
        let error = polars_err!(ColumnNotFound: "x").context("while planning");
        assert_eq!(class_of(&error), "ColumnNotFoundError");
    }

    #[test]
    fn record_of_layered_error() {
        let error = polars_err!(ComputeError: "inner")
            .with_expression("a")
            .with_hint("h")
            .context("outer")
            .with_expression("a + b");
        let script = Script::new("SELECT 1".to_string());
        let statement = script.statements().next().unwrap();
        let record = ErrorRecord::from_polars(&error, 1, &statement, &script);
        assert_eq!(record.message, "outer: inner");
        assert_eq!(record.expression.as_deref(), Some("a"));
        assert_eq!(record.hints, ["h"]);
        assert_eq!(
            record.details,
            "This error occurred in the following expression:\n\ta\n\
             while evaluating this larger expression:\n\ta + b"
        );
    }
}
