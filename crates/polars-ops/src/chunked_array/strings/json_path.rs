use std::borrow::Cow;

use jsonpath_lib::PathCompiled;
use polars_arrow::array::ValueSize;
use polars_core::prelude::arity::{broadcast_try_binary_elementwise, unary_elementwise};
use serde_json::Value;

use super::*;

/// `jsonpath_lib` clamps an out-of-range negative index to 0, so `[-9]` returns the
/// first element. A one-wide slice is empty when both ends clamp, matching a positive
/// index that is out of range. `[-1]` is `[-1:]` because `[-1:0]` is an empty range.
/// Filter brackets are not rewritten: the backend rejects slice syntax inside them.
fn normalize_negative_json_index(path: &str) -> Cow<'_, str> {
    let mut i = 0;
    let mut quote: Option<char> = None;
    let mut rewritten: Option<String> = None;
    let mut last_copy = 0;

    while i < path.len() {
        let ch = path[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if let Some(q) = quote {
            if ch == '\\' {
                let next = i + ch_len;
                if next < path.len() {
                    let escaped = path[next..].chars().next().unwrap();
                    i = next + escaped.len_utf8();
                } else {
                    i = next;
                }
                continue;
            }
            if ch == q {
                quote = None;
            }
            i += ch_len;
            continue;
        }
        match ch {
            '\'' | '"' => {
                quote = Some(ch);
                i += ch_len;
            },
            '[' => {
                let Some(end) = matching_bracket_end(path, i) else {
                    break;
                };
                let inner = &path[i + 1..end - 1];
                if inner.trim_start().starts_with('?') {
                    i = end;
                    continue;
                }
                if let Some(replacement) = negative_index_as_slice(inner) {
                    let buf =
                        rewritten.get_or_insert_with(|| String::with_capacity(path.len() + 8));
                    buf.push_str(&path[last_copy..i]);
                    buf.push_str(&replacement);
                    last_copy = end;
                }
                i = end;
            },
            _ => i += ch_len,
        }
    }

    match rewritten {
        Some(mut buf) => {
            buf.push_str(&path[last_copy..]);
            Cow::Owned(buf)
        },
        None => Cow::Borrowed(path),
    }
}

fn matching_bracket_end(path: &str, open: usize) -> Option<usize> {
    let mut i = open + 1;
    let mut depth = 1;
    let mut quote: Option<char> = None;
    while i < path.len() {
        let ch = path[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if let Some(q) = quote {
            if ch == '\\' {
                let next = i + ch_len;
                if next < path.len() {
                    let escaped = path[next..].chars().next().unwrap();
                    i = next + escaped.len_utf8();
                } else {
                    i = next;
                }
                continue;
            }
            if ch == q {
                quote = None;
            }
            i += ch_len;
            continue;
        }
        match ch {
            '\'' | '"' => quote = Some(ch),
            '[' => depth += 1,
            ']' => {
                depth -= 1;
                if depth == 0 {
                    return Some(i + ch_len);
                }
            },
            _ => {},
        }
        i += ch_len;
    }
    None
}

fn negative_index_as_slice(inner: &str) -> Option<String> {
    let n: i128 = inner.trim().parse().ok()?;
    if n >= 0 {
        return None;
    }
    if n == -1 {
        Some("[-1:]".to_owned())
    } else {
        Some(format!("[{n}:{}]", n + 1))
    }
}

pub fn extract_json(expr: &PathCompiled, json_str: &str) -> Option<String> {
    serde_json::from_str(json_str).ok().and_then(|value| {
        // TODO: a lot of heap allocations here. Improve json path by adding a take?
        let result = expr.select(&value).ok()?;
        let first = *result.first()?;

        match first {
            Value::String(s) => Some(s.clone()),
            Value::Null => None,
            v => Some(v.to_string()),
        }
    })
}

/// Returns a string of the most specific value given the compiled JSON path expression.
/// This avoids creating a list to represent individual elements so that they can be
/// selected directly.
pub fn select_json<'a>(expr: &PathCompiled, json_str: &'a str) -> Option<Cow<'a, str>> {
    serde_json::from_str(json_str).ok().and_then(|value| {
        // TODO: a lot of heap allocations here. Improve json path by adding a take?
        let result = expr.select(&value).ok()?;

        let result_str = match result.len() {
            0 => None,
            1 => serde_json::to_string(&result[0]).ok(),
            _ => serde_json::to_string(&result).ok(),
        };

        result_str.map(Cow::Owned)
    })
}

pub trait Utf8JsonPathImpl: AsString {
    /// Extract json path, first match
    /// Refer to <https://goessner.net/articles/JsonPath/>
    fn json_path_match(&self, json_path: &StringChunked) -> PolarsResult<StringChunked> {
        let ca = self.as_string();
        match (ca.len(), json_path.len()) {
            (_, 1) => {
                // SAFETY: `json_path` was verified to have exactly 1 element.
                let opt_path = unsafe { json_path.get_unchecked(0) };
                let out = if let Some(path) = opt_path {
                    let path = normalize_negative_json_index(path);
                    let pat = PathCompiled::compile(path.as_ref()).map_err(
                        |e| polars_err!(ComputeError: "error compiling JSON path expression {}", e),
                    )?;
                    unary_elementwise(ca, |opt_s| opt_s.and_then(|s| extract_json(&pat, s)))
                } else {
                    StringChunked::full_null(ca.name().clone(), ca.len())
                };
                Ok(out)
            },
            (len_ca, len_path) if len_ca == 1 || len_ca == len_path => {
                broadcast_try_binary_elementwise(ca, json_path, |opt_str, opt_path| {
                    match (opt_str, opt_path) {
                        (Some(str_val), Some(path)) => {
                            let path = normalize_negative_json_index(path);
                            PathCompiled::compile(path.as_ref())
                            .map_err(|e| polars_err!(ComputeError: "error compiling JSON path expression {}", e))
                            .map(|path| extract_json(&path, str_val))
                        },
                        _ => Ok(None),
                    }
                })
            },
            (len_ca, len_path) => {
                polars_bail!(ComputeError: "The length of `ca` and `json_path` should either be 1 or the same, but `{}`, `{}` found", len_ca, len_path)
            },
        }
    }

    /// Returns the inferred DataType for JSON values for each row
    /// in the StringChunked, with an optional number of rows to inspect.
    /// When None is passed for the number of rows, all rows are inspected.
    fn json_infer(&self, number_of_rows: Option<usize>) -> PolarsResult<DataType> {
        let ca = self.as_string();
        let values_iter = ca
            .iter()
            .map(|x| x.unwrap_or("null"))
            .take(number_of_rows.unwrap_or(ca.len()));

        polars_json::ndjson::infer_iter(values_iter)
            .map_err(|e| polars_err!(ComputeError: "error inferring JSON: {}", e))
            .and_then(|d| DataType::from_arrow_dtype(&d))
    }

    /// Extracts a typed-JSON value for each row in the StringChunked
    fn json_decode(
        &self,
        dtype: Option<DataType>,
        infer_schema_len: Option<usize>,
    ) -> PolarsResult<Series> {
        let ca = self.as_string();
        // Ignore extra fields instead of erroring if the dtype was explicitly given.
        let allow_extra_fields_in_struct = dtype.is_some();
        let decode_dtype = match &dtype {
            // Decode enums, categoricals, maps and unions as their decode dtype, and rebuild later.
            Some(dt) => dt.json_decode_dtype(),
            None => ca.json_infer(infer_schema_len)?,
        };
        // Maps need the order-preserving parse.
        let guide = dtype
            .as_ref()
            .filter(|dt| dt.contains_map())
            .map(|dt| dt.to_arrow(CompatLevel::newest()));
        let buf_size = ca.get_values_size() + ca.null_count() * "null".len();
        let iter = ca.iter().map(|x| x.unwrap_or("null"));

        let array = polars_json::ndjson::deserialize::deserialize_iter(
            iter,
            decode_dtype.to_arrow(CompatLevel::newest()),
            guide.as_ref(),
            buf_size,
            ca.len(),
            allow_extra_fields_in_struct,
        )
        .map_err(|e| polars_err!(ComputeError: "error deserializing JSON: {}", e));
        let union_context = |e| match &dtype {
            Some(dt) => dt.json_union_context(e, ""),
            None => e,
        };
        let s = Series::try_from((PlSmallStr::EMPTY, array.map_err(union_context)?))?;
        match &dtype {
            Some(dt) => s.from_json_decoded(dt, false).map_err(union_context),
            None => Ok(s),
        }
    }

    fn json_path_select(&self, json_path: &str) -> PolarsResult<StringChunked> {
        let json_path = normalize_negative_json_index(json_path);
        let pat = PathCompiled::compile(json_path.as_ref())
            .map_err(|e| polars_err!(ComputeError: "error compiling JSONpath expression: {}", e))?;
        Ok(self
            .as_string()
            .apply(|opt_s| opt_s.and_then(|s| select_json(&pat, s))))
    }

    fn json_path_extract(
        &self,
        json_path: &str,
        dtype: Option<DataType>,
        infer_schema_len: Option<usize>,
    ) -> PolarsResult<Series> {
        let selected_json = self.as_string().json_path_select(json_path)?;
        selected_json.json_decode(dtype, infer_schema_len)
    }
}

impl Utf8JsonPathImpl for StringChunked {}

#[cfg(test)]
mod tests {
    use polars_arrow::bitmap::Bitmap;

    use super::*;

    #[test]
    fn test_json_select() {
        let json_str = r#"{"a":1,"b":{"c":"hello"},"d":[{"e":0},{"e":2},{"e":null}]}"#;

        let compile = |s| PathCompiled::compile(s).unwrap();
        let some_cow = |s: &str| Some(Cow::Owned(s.to_string()));

        assert_eq!(select_json(&compile("$"), json_str), some_cow(json_str));
        assert_eq!(select_json(&compile("$.a"), json_str), some_cow("1"));
        assert_eq!(
            select_json(&compile("$.b.c"), json_str),
            some_cow(r#""hello""#)
        );
        assert_eq!(select_json(&compile("$.d[0].e"), json_str), some_cow("0"));
        assert_eq!(
            select_json(&compile("$.d[2].e"), json_str),
            some_cow("null")
        );
        assert_eq!(
            select_json(&compile("$.d[:].e"), json_str),
            some_cow("[0,2,null]")
        );
    }

    #[test]
    fn test_json_infer() {
        let s = Series::new(
            "json".into(),
            [
                None,
                Some(r#"{"a": 1, "b": [{"c": 0}, {"c": 1}]}"#),
                Some(r#"{"a": 2, "b": [{"c": 2}, {"c": 5}]}"#),
                None,
            ],
        );
        let ca = s.str().unwrap();

        let inner_dtype = DataType::new_struct([Field::new("c".into(), DataType::Int64)]);
        let expected_dtype = DataType::new_struct(vec![
            Field::new("a".into(), DataType::Int64),
            Field::new("b".into(), DataType::List(Box::new(inner_dtype))),
        ]);

        assert_eq!(ca.json_infer(None).unwrap(), expected_dtype);
        // Inferring with the first row will only see None
        assert_eq!(ca.json_infer(Some(1)).unwrap(), DataType::Null);
        assert_eq!(ca.json_infer(Some(2)).unwrap(), expected_dtype);
    }

    #[test]
    fn test_json_decode() {
        let s = Series::new(
            "json".into(),
            [
                None,
                Some(r#"{"a": 1, "b": "hello"}"#),
                Some(r#"{"a": 2, "b": "goodbye"}"#),
                None,
            ],
        );
        let ca = s.str().unwrap();

        let expected_series = StructChunked::from_series(
            "".into(),
            4,
            [
                Series::new("a".into(), &[None, Some(1), Some(2), None]),
                Series::new("b".into(), &[None, Some("hello"), Some("goodbye"), None]),
            ]
            .iter(),
        )
        .unwrap()
        .with_outer_validity(Some(Bitmap::from_iter([false, true, true, false])))
        .into_series();
        let expected_dtype = expected_series.dtype().clone();

        assert!(
            ca.json_decode(None, None)
                .unwrap()
                .equals_missing(&expected_series)
        );
        assert!(
            ca.json_decode(Some(expected_dtype), None)
                .unwrap()
                .equals_missing(&expected_series)
        );
    }

    #[test]
    fn test_json_path_select() {
        let s = Series::new(
            "json".into(),
            [
                None,
                Some(r#"{"a":1,"b":[{"c":0},{"c":1}]}"#),
                Some(r#"{"a":2,"b":[{"c":2},{"c":5}]}"#),
                None,
            ],
        );
        let ca = s.str().unwrap();

        assert!(
            ca.json_path_select("$")
                .unwrap()
                .into_series()
                .equals_missing(&s)
        );

        let b_series = Series::new(
            "json".into(),
            [
                None,
                Some(r#"[{"c":0},{"c":1}]"#),
                Some(r#"[{"c":2},{"c":5}]"#),
                None,
            ],
        );
        assert!(
            ca.json_path_select("$.b")
                .unwrap()
                .into_series()
                .equals_missing(&b_series)
        );

        let c_series = Series::new(
            "json".into(),
            [None, Some(r#"[0,1]"#), Some(r#"[2,5]"#), None],
        );
        assert!(
            ca.json_path_select("$.b[:].c")
                .unwrap()
                .into_series()
                .equals_missing(&c_series)
        );
    }

    #[test]
    fn test_json_path_extract() {
        let s = Series::new(
            "json".into(),
            [
                None,
                Some(r#"{"a":1,"b":[{"c":0},{"c":1}]}"#),
                Some(r#"{"a":2,"b":[{"c":2},{"c":5}]}"#),
                None,
            ],
        );
        let ca = s.str().unwrap();

        let c_series = Series::new(
            "".into(),
            [
                None,
                Some(Series::new("".into(), &[0, 1])),
                Some(Series::new("".into(), &[2, 5])),
                None,
            ],
        );

        assert!(
            ca.json_path_extract("$.b[:].c", None, None)
                .unwrap()
                .into_series()
                .equals_missing(&c_series)
        );
    }

    #[test]
    fn test_normalize_negative_json_index() {
        assert_eq!(
            normalize_negative_json_index("$.h[-9]").as_ref(),
            "$.h[-9:-8]"
        );
        assert_eq!(
            normalize_negative_json_index("$.h[-1]").as_ref(),
            "$.h[-1:]"
        );
        assert_eq!(
            normalize_negative_json_index("$.h[-3]").as_ref(),
            "$.h[-3:-2]"
        );
        assert_eq!(normalize_negative_json_index("$.h[9]").as_ref(), "$.h[9]");
        assert_eq!(
            normalize_negative_json_index("$.h[ -9 ]").as_ref(),
            "$.h[-9:-8]"
        );
        assert_eq!(
            normalize_negative_json_index("$['h'][-1]").as_ref(),
            "$['h'][-1:]"
        );
        assert_eq!(
            normalize_negative_json_index("$[\"[-1]\"]").as_ref(),
            "$[\"[-1]\"]"
        );
        assert_eq!(
            normalize_negative_json_index("$.a[-1].b[-9]").as_ref(),
            "$.a[-1:].b[-9:-8]"
        );
        assert_eq!(
            normalize_negative_json_index("$.h[-2:]").as_ref(),
            "$.h[-2:]"
        );
        assert_eq!(
            normalize_negative_json_index("$.h[-2:-1]").as_ref(),
            "$.h[-2:-1]"
        );
        // Slice syntax inside a filter panics in the backend, so it stays an index.
        assert_eq!(
            normalize_negative_json_index("$.h[?(@[-1] == 'a')]").as_ref(),
            "$.h[?(@[-1] == 'a')]"
        );
    }

    #[test]
    fn test_json_path_match_negative_index_out_of_range() {
        let s = Series::new("json".into(), [r#"{"h":["a"]}"#, r#"{"h":["a","b","c"]}"#]);
        let ca = s.str().unwrap();

        let assert_match = |path: &str, expected: &[Option<&str>]| {
            let pat = StringChunked::from_slice("path".into(), &[path]);
            let out = ca.json_path_match(&pat).unwrap();
            assert_eq!(out.get(0), expected[0]);
            assert_eq!(out.get(1), expected[1]);
        };

        assert_match("$.h[0]", &[Some("a"), Some("a")]);
        assert_match("$.h[-1]", &[Some("a"), Some("c")]);
        assert_match("$.h[-3]", &[None, Some("a")]);
        assert_match("$.h[-4]", &[None, None]);
        assert_match("$.h[-9]", &[None, None]);
        assert_match("$.h[9]", &[None, None]);
        assert_match("$['h'][-1]", &[Some("a"), Some("c")]);
        assert_match("$.h[-1].missing", &[None, None]);
    }
}
