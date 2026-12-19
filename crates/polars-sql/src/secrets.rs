//! Keeps the secrets in a SQL text out of messages.
use polars_core::prelude::*;
use sqlparser::ast::Statement;

const SECRET_KEYS: [&str; 5] = ["TOKEN", "CREDENTIAL", "SECRET", "CLIENT_SECRET", "PASSWORD"];

/// Whether `sql` may hold a secret: a key such as `TOKEN` before a string, or anywhere with `ATTACH`.
pub fn may_hold_secret(sql: &str) -> bool {
    // Also in literals, which a missing quote can end elsewhere.
    let all_words = || sql.split(|c: char| !is_word(c));
    if all_words().any(|word| word.eq_ignore_ascii_case("ATTACH")) && all_words().any(is_secret_key)
    {
        return true;
    }
    // A backslash escapes a quote in some literals only, so both readings count.
    [false, true].into_iter().any(|has_escapes| {
        words(sql, has_escapes).any(|(word, rest)| is_secret_key(word) && starts_with_string(rest))
    })
}

fn is_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn is_secret_key(word: &str) -> bool {
    SECRET_KEYS.iter().any(|key| word.eq_ignore_ascii_case(key))
}

/// The words of `sql` outside its closed string literals, each with the text after it.
fn words(sql: &str, has_escapes: bool) -> impl Iterator<Item = (&str, &str)> {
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
            let Some((literal, after)) = split_literal(text, has_escapes) else {
                continue;
            };
            // A quote that opens the next literal has text right after it, as in `'a, TOKEN 'x'`.
            if after.starts_with(|c: char| !c.is_whitespace() && !",;:)]}=<>!|".contains(c)) {
                continue;
            }
            rest = after;
            // A key in the wrong quotes, as in `'TOKEN' 'x'`.
            if is_secret_key(literal)
                && starts_with_string(after.trim_start().trim_start_matches('='))
            {
                return Some((literal, after));
            }
        }
    })
}

/// Splits the text after an opening quote into the literal and what follows its closing quote.
fn split_literal(text: &str, has_escapes: bool) -> Option<(&str, &str)> {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if has_escapes => i += 2,
            b'\'' if bytes.get(i + 1) == Some(&b'\'') => i += 2,
            b'\'' => return Some((&text[..i], &text[i + 1..])),
            _ => i += 1,
        }
    }
    None
}

/// Whether a string literal follows, after the quote that ends a quoted key, space and comments.
fn starts_with_string(text: &str) -> bool {
    let mut text = text.strip_prefix('"').unwrap_or(text);
    loop {
        text = text.trim_start();
        let comment_end = if text.starts_with("--") {
            "\n"
        } else if text.starts_with("/*") {
            "*/"
        } else {
            break;
        };
        text = text.split_once(comment_end).map_or("", |(_, rest)| rest);
    }
    // Such as `E'...'` and `U&'...'`.
    let quoted = text.trim_start_matches(|c: char| c.is_ascii_alphabetic() || c == '&');
    let prefix = text.len() - quoted.len();
    let is_dollar_quoted =
        text.starts_with('$') && !text[1..].starts_with(|c: char| c.is_ascii_digit());
    (prefix <= 2 && quoted.starts_with('\'')) || is_dollar_quoted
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
        ] {
            assert!(may_hold_secret(sql), "{sql}");
        }
        for sql in [
            "SELECT a WHERE a = 'token'",
            "SELECT a WHERE a IN ('token', 'x') ANDX b",
            "SELECT 'it''s a token', 'x'",
            "SELECT {'kind': 'token'} ANDX b",
            "SELECT token FROM t WHERE token = 'x'",
        ] {
            assert!(!may_hold_secret(sql), "{sql}");
        }
    }
}
