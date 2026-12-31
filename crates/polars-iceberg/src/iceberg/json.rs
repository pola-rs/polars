//! JSON parsing without `serde_json`'s default recursion limit of 128, which valid inputs exceed:
//! each nested struct takes three levels in schema JSON, and each `and`/`or` one level in a row
//! filter.
use serde::de::{DeserializeOwned, Visitor};
use serde::{Deserialize, Deserializer};

use crate::iceberg::error::{IcebergResult, err_invalid_data, err_not_implemented};

/// Deeper inputs are reported as unsupported, so that Polars falls back to PyIceberg.
const MAX_DEPTH: usize = 512;
/// Inputs up to this depth are parsed on the calling thread, deeper ones on a thread with a stack
/// of [`DEEP_STACK_SIZE`].
const SHALLOW_DEPTH: usize = 128;
const DEEP_STACK_SIZE: usize = 64 << 20;

pub fn from_slice<T: DeserializeOwned + Send>(bytes: &[u8], what: &str) -> IcebergResult<T> {
    let depth = max_depth(bytes);
    if depth > MAX_DEPTH {
        return Err(err_not_implemented(format!(
            "{what} nested deeper than {MAX_DEPTH} levels"
        )));
    }

    let parse = || {
        let mut de = serde_json::Deserializer::from_slice(bytes);
        de.disable_recursion_limit();
        T::deserialize(&mut de)
            .and_then(|v| de.end().map(|()| v))
            .map_err(|e| err_invalid_data(format!("invalid {what}: {}", with_path::<T>(bytes, e))))
    };
    if depth <= SHALLOW_DEPTH {
        return parse();
    }
    std::thread::scope(|s| {
        std::thread::Builder::new()
            .name("polars-iceberg-json".into())
            .stack_size(DEEP_STACK_SIZE)
            .spawn_scoped(s, parse)
            .map_err(|e| err_invalid_data(format!("failed to spawn thread: {e}")))?
            .join()
            .unwrap_or_else(|p| std::panic::resume_unwind(p))
    })
}

/// Add the field to `error`, e.g. `snapshots[0].timestamp-ms`, and leave out the value, which can
/// be a secret. Parses again, so that valid files do not pay for tracking the field.
fn with_path<T: DeserializeOwned>(bytes: &[u8], error: serde_json::Error) -> String {
    let mut de = serde_json::Deserializer::from_slice(bytes);
    de.disable_recursion_limit();
    let without_value = |e: &serde_json::Error| {
        let msg = e.to_string();
        match msg.rsplit_once(", expected ") {
            Some((_, expected)) => format!("expected {expected}"),
            None => msg,
        }
    };
    match serde_path_to_error::deserialize::<_, T>(&mut de) {
        Err(e) if e.path().iter().next().is_some() => {
            format!("{}: {}", e.path(), without_value(e.inner()))
        },
        _ => without_value(&error),
    }
}

/// An optional field: absent is `None` (with `#[serde(default)]`), `null` is an error.
pub fn non_null<'de, D: Deserializer<'de>, T: Deserialize<'de>>(
    d: D,
) -> Result<Option<T>, D::Error> {
    T::deserialize(d).map(Some)
}

/// Make structs with `#[serde(remote = "Self")]` accept only JSON objects. By default, serde also
/// accepts an array with the field values in order.
macro_rules! deserialize_object {
    ($($t:ident),+ $(,)?) => {$(
        impl<'de> serde::Deserialize<'de> for $t {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                Self::deserialize($crate::iceberg::json::ObjectDeserializer(d))
            }
        }
    )+};
}
pub(crate) use deserialize_object;

/// Only accepts JSON objects.
pub struct ObjectDeserializer<D>(pub D);

impl<'de, D: Deserializer<'de>> Deserializer<'de> for ObjectDeserializer<D> {
    type Error = D::Error;

    fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, D::Error> {
        self.0.deserialize_map(visitor)
    }

    serde::forward_to_deserialize_any! {
        bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string bytes byte_buf option
        unit unit_struct newtype_struct seq tuple tuple_struct map struct enum identifier
        ignored_any
    }
}

/// Maximum array/object nesting depth. Malformed input is left to the parser to report.
fn max_depth(bytes: &[u8]) -> usize {
    let (mut depth, mut max) = (0usize, 0usize);
    let (mut in_str, mut escaped) = (false, false);
    for &b in bytes {
        if in_str {
            match (escaped, b) {
                (true, _) => escaped = false,
                (false, b'\\') => escaped = true,
                (false, b'"') => in_str = false,
                _ => {},
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'[' | b'{' => {
                depth += 1;
                max = max.max(depth);
            },
            b']' | b'}' => depth = depth.saturating_sub(1),
            _ => {},
        }
    }
    max
}

#[cfg(test)]
mod tests {
    use serde_json::Value;

    use super::*;

    fn nested(depth: usize) -> String {
        format!("{}{}", "[".repeat(depth), "]".repeat(depth))
    }

    #[test]
    fn depth_ignores_brackets_in_strings() {
        assert_eq!(max_depth(br#"{"a": "[{\"[", "b": [[]]}"#), 3);
    }

    #[test]
    fn parses_beyond_default_recursion_limit() {
        assert!(from_slice::<Value>(nested(MAX_DEPTH).as_bytes(), "test JSON").is_ok());
    }

    #[test]
    fn too_deep_is_unsupported() {
        let err = from_slice::<Value>(nested(MAX_DEPTH + 1).as_bytes(), "test JSON").unwrap_err();
        assert!(err.message().contains("unsupported"), "{}", err.message());
    }

    #[test]
    fn trailing_characters_are_rejected() {
        assert!(from_slice::<Value>(b"{} x", "test JSON").is_err());
    }
}
