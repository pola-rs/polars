//! Keeps the secrets in a SQL text out of messages.
use polars_core::prelude::*;
use sqlparser::ast::Statement;

const SECRET_KEYS: [&str; 5] = ["TOKEN", "CREDENTIAL", "SECRET", "CLIENT_SECRET", "PASSWORD"];

/// Whether `sql` may hold a secret: a key such as `TOKEN` before a string, or, with `ATTACH`, such
/// a key or an address with a secret anywhere.
pub fn may_hold_secret(sql: &str) -> bool {
    // Also in literals, which a missing quote can end elsewhere.
    let all_words = || sql.split(|c: char| !is_word(c));
    let has_attach = || all_words().any(|word| word.eq_ignore_ascii_case("ATTACH"));
    if !all_words().any(is_secret_key) {
        // An address with user info, a query or a fragment, or with an escape that can hide them.
        return sql.contains(['@', '?', '#', '\\']) && has_attach();
    }
    if has_attach() {
        return true;
    }
    // A backslash escapes a quote in some literals only, so both readings count.
    let string_starts = string_starts(sql);
    [false, true].into_iter().any(|has_escapes| {
        words(sql, has_escapes, &string_starts)
            .any(|(word, rest)| is_secret_key(word) && starts_with_string(rest, &string_starts))
    })
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_secret_key(word: &str) -> bool {
    SECRET_KEYS.iter().any(|key| word.eq_ignore_ascii_case(key))
}

/// The words of `sql` outside its closed string literals, each with the text after it.
fn words<'a>(
    sql: &'a str,
    has_escapes: bool,
    string_starts: &[bool],
) -> impl Iterator<Item = (&'a str, &'a str)> {
    let ends = literal_ends(sql.as_bytes(), has_escapes);
    let mut rest = sql;
    std::iter::from_fn(move || {
        loop {
            rest = &rest[rest.find(|c| is_word(c) || c == '\'')?..];
            let Some(text) = rest.strip_prefix('\'') else {
                let end = rest.find(|c| !is_word(c)).unwrap_or(rest.len());
                let word;
                (word, rest) = rest.split_at(end);
                return Some((word, rest));
            };
            rest = text;
            let start = sql.len() - text.len();
            let Some(end) = ends[start] else {
                continue;
            };
            let (literal, after) = (&sql[start..end], &sql[end + 1..]);
            // A quote that opens the next literal has text right after it, as in `'a, TOKEN 'x'`.
            if after.starts_with(|c: char| !c.is_whitespace() && !",;:)]}=<>!|".contains(c)) {
                continue;
            }
            rest = after;
            // A key in the wrong quotes, as in `'TOKEN' 'x'`.
            if is_secret_key(literal)
                && starts_with_string(after.trim_start().trim_start_matches('='), string_starts)
            {
                return Some((literal, after));
            }
        }
    })
}

/// The closing quote of a string literal whose text starts at each position. Computed from the end,
/// so that a text with many quotes is read once.
fn literal_ends(sql: &[u8], has_escapes: bool) -> Vec<Option<usize>> {
    let mut ends = vec![None; sql.len() + 2];
    for i in (0..sql.len()).rev() {
        ends[i] = match sql[i] {
            b'\\' if has_escapes => ends[i + 2],
            b'\'' if sql.get(i + 1) == Some(&b'\'') => ends[i + 2],
            b'\'' => Some(i),
            _ => ends[i + 1],
        };
    }
    ends
}

/// Whether a string literal follows, after the quote that ends a quoted key, space and comments.
/// `text` is the end of the text of `string_starts`.
fn starts_with_string(text: &str, string_starts: &[bool]) -> bool {
    let text = text.strip_prefix(['"', '`']).unwrap_or(text);
    string_starts[string_starts.len() - 1 - text.len()]
}

/// Whether a string literal comes next at each position, after space and comments. Computed from the
/// end, as [`literal_ends`].
fn string_starts(sql: &str) -> Vec<bool> {
    let mut starts = vec![false; sql.len() + 1];
    let mut line_end = sql.len();
    // After the end of any later comment, as comments can be nested.
    let mut after_block = false;
    for (i, c) in sql.char_indices().rev() {
        let text = &sql[i..];
        if c == '\n' {
            line_end = i + 1;
        } else if text.starts_with("*/") {
            after_block |= starts[i + 2];
        }
        starts[i] = if c.is_whitespace() {
            starts[i + c.len_utf8()]
        } else if text.starts_with("--") {
            starts[line_end]
        } else if text.starts_with("/*") {
            after_block
        } else {
            is_string_start(text)
        };
    }
    starts
}

fn is_string_start(text: &str) -> bool {
    // Such as `E'...'` and `U&'...'`.
    let prefix = text.bytes().take(2);
    let prefix = prefix.take_while(|c| c.is_ascii_alphabetic() || *c == b'&');
    text.as_bytes().get(prefix.count()) == Some(&b'\'')
        || text.starts_with('$') && !text[1..].starts_with(|c: char| c.is_ascii_digit())
}

/// `error` of parsing `sql`, which may quote a part of it.
pub(crate) fn without_secrets(error: PolarsError, sql: &str) -> PolarsError {
    match may_hold_secret(sql) {
        true => polars_err!(
            SQLInterface: "the statement cannot be parsed; no part of it is shown, as it may hold a secret"
        ),
        false => error,
    }
}

/// `statement` as the end of an error that refuses it, empty if it may hold a secret.
pub(crate) fn found(statement: &Statement) -> String {
    let sql = statement.to_string();
    match may_hold_secret(&sql) {
        true => String::new(),
        false => format!("; found:\n{sql}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secrets_in_text() {
        for sql in [
            "ATTACHX 'w' AS c (TOKEN 'x')",
            "ATTACH 'w' AS c (TOKEN = x)",
            "ATTACH 'w' AS c (URI 'https://h, TOKEN ':x')",
            "ATTACH 'w' AS \"it's\" (TOKEN ':x', URI 'https://h')",
            // A quote is missing.
            "ATTACHX 'w AS c (TOKEN 'x')",
            "ATTACHX 'w' AS c (URI 'http://h, TOKEN 'x')",
            "ATTACHX 'w AS c (TOKEN 'x, URI 'http://h')",
            "-- don't\nATTACHX 'w' AS c (TOKEN 'x')",
            "SELECT 'a\\' TOKEN 'x'",
            "SELECT 'a\\'b', TOKEN 'x'",
            "ATTACHX 'w' AS c ('TOKEN' 'x')",
            "SET `TOKEN` 'x'",
            "SET TOKEN /* a /* b */ c */ 'x'",
            "ATTACH 'w' AS c (URI 'https://u:x@h')",
            "ATTACH 'w' AS c (URI E'https:/u:x\\x40h')",
        ] {
            assert!(may_hold_secret(sql), "{sql}");
        }
        for sql in [
            "SELECT a WHERE a = 'token'",
            "SELECT a WHERE a IN ('token', 'x') ANDX b",
            "SELECT 'it''s a token', 'x'",
            "SELECT {'kind': 'token'} ANDX b",
            "SELECT token FROM t WHERE token = 'x'",
            "ATTACH 'w' AS c (URI 'https://h')",
        ] {
            assert!(!may_hold_secret(sql), "{sql}");
        }
        // Reads each literal and comment once.
        for part in ["x''", "/* token ", "-- token\n"] {
            let parts = part.repeat(1 << 17);
            assert!(!may_hold_secret(&format!(
                "SELECT token, '{parts}0'/**/ FROM"
            )));
        }
    }
}
