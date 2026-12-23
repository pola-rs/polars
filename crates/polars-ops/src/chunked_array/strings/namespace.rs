use std::cell::RefCell;
use std::sync::Arc;

#[cfg(feature = "string_to_integer")]
use num_traits::Num;
use polars_arrow::array::ValueSize;
use polars_compute::size::binary_size_bytes;
use polars_compute::utf8::{byte_to_char_idx, utf8view_len_chars};
use polars_core::prelude::arity::*;
#[cfg(feature = "string_normalize")]
use polars_defs::expr::UnicodeForm;
use polars_utils::cache::LruCache;
use polars_utils::regex_cache::{compile_regex, with_regex_cache};
use regex::{Regex, Replacer};
use regex_syntax::hir::{Class, Hir, HirKind, Look};

use super::literal_chain::LiteralChain;
use super::*;
#[cfg(feature = "binary_encoding")]
use crate::chunked_array::binary::BinaryNameSpaceImpl;
use crate::chunked_array::binary::find::find_literal_offsets;

// We need this to infer the right lifetimes for the match closure.
#[inline(always)]
fn infer_re_match<F>(f: F) -> F
where
    F: for<'a, 'b> FnMut(Option<&'a str>, Option<&'b str>) -> Option<bool>,
{
    f
}

/// Write `s` into `buf` with the first `limit` matches of `reg` replaced by `rep` (all matches if
/// `limit` is 0). Returns `false` if nothing matched; `buf` is then not filled.
///
/// This is [`Regex::replacen`] writing into a reused buffer.
pub fn regex_replacen_into<R: Replacer>(
    reg: &Regex,
    s: &str,
    limit: usize,
    mut rep: R,
    buf: &mut String,
) -> bool {
    buf.clear();
    let mut last_match = 0;
    if let Some(rep) = rep.no_expansion() {
        let mut it = reg.find_iter(s).enumerate().peekable();
        if it.peek().is_none() {
            return false;
        }
        for (i, m) in it {
            buf.push_str(&s[last_match..m.start()]);
            buf.push_str(&rep);
            last_match = m.end();
            if limit > 0 && i >= limit - 1 {
                break;
            }
        }
        buf.push_str(&s[last_match..]);
        return true;
    }

    let mut it = reg.captures_iter(s).enumerate().peekable();
    if it.peek().is_none() {
        return false;
    }
    for (i, cap) in it {
        let m = cap.get(0).unwrap();
        buf.push_str(&s[last_match..m.start()]);
        rep.replace_append(&cap, buf);
        last_match = m.end();
        if limit > 0 && i >= limit - 1 {
            break;
        }
    }
    buf.push_str(&s[last_match..]);
    true
}

/// A regex that ends in `.*$`, e.g. `^https?://([^/]+)/.*$`. In a string without a newline that
/// `.` would not match, its match runs from the match of the regex before the `.*$` (the head) to
/// the end of the string. Finding the capture groups of the head is much cheaper than finding them
/// over the whole match.
pub(super) struct MatchesToEnd {
    pub(super) head: Regex,
    dot_matches_newline: bool,
}

thread_local! {
    static LOCAL_MATCHES_TO_END_CACHE: RefCell<LruCache<String, Option<Arc<MatchesToEnd>>>> =
        RefCell::new(LruCache::with_capacity(32));
}

impl MatchesToEnd {
    /// Like `parse`, but cached per thread, including patterns that cannot use the fast path.
    pub(super) fn cached(pat: &str, reg: &Regex) -> Option<Arc<Self>> {
        LOCAL_MATCHES_TO_END_CACHE.with_borrow_mut(|cache| {
            cache
                .get_or_insert_with(pat, |pat| Self::parse(pat, reg).map(Arc::new))
                .clone()
        })
    }

    fn parse(pat: &str, reg: &Regex) -> Option<Self> {
        let hir = regex_syntax::parse(pat).ok()?;
        let HirKind::Concat(items) = hir.kind() else {
            return None;
        };
        let [head @ .., rest, end] = items.as_slice() else {
            return None;
        };
        if head.is_empty() || !matches!(end.kind(), HirKind::Look(Look::End)) {
            return None;
        }
        let HirKind::Repetition(rep) = rest.kind() else {
            return None;
        };
        if rep.min != 0 || rep.max.is_some() {
            return None;
        }
        let HirKind::Class(Class::Unicode(cls)) = rep.sub.kind() else {
            return None;
        };
        let dot_matches_newline = match cls.ranges() {
            [all] if all.start() == '\0' && all.end() == char::MAX => true,
            [before, after]
                if before.start() == '\0'
                    && before.end() == '\t'
                    && after.start() == '\x0B'
                    && after.end() == char::MAX =>
            {
                false
            },
            _ => return None,
        };
        let head = Hir::concat(head.to_vec());
        let head_pat = head.to_string();
        // The printer does not group nested repetitions, e.g. `(?:a+)?` prints as `a+?`.
        if regex_syntax::parse(&head_pat).ok()? != head {
            return None;
        }
        let head = compile_regex(&head_pat).ok()?;
        // Groups that cannot match, as `(a){0}`, are not printed.
        if head.captures_len() != reg.captures_len()
            || !head.capture_names().eq(reg.capture_names())
        {
            return None;
        }
        Some(Self {
            head,
            dot_matches_newline,
        })
    }

    /// Whether the `.*$` matches `rest`, the string after the match of the head.
    pub(super) fn matches_rest(&self, rest: &str) -> bool {
        self.dot_matches_newline || memchr::memchr(b'\n', rest.as_bytes()).is_none()
    }

    /// Whether the replacement `val` reads the whole match, as `$0`, which ends at the end of the
    /// string rather than at the end of the head. See [`regex::Captures::expand`] for the syntax.
    fn reads_whole_match(val: &str) -> bool {
        let mut rest = val;
        while let Some(i) = rest.find('$') {
            rest = &rest[i + 1..];
            let name = if let Some(after) = rest.strip_prefix('$') {
                rest = after;
                continue;
            } else if let Some((name, after)) =
                rest.strip_prefix('{').and_then(|r| r.split_once('}'))
            {
                rest = after;
                name
            } else {
                let len = rest
                    .bytes()
                    .take_while(|b| *b == b'_' || b.is_ascii_alphanumeric())
                    .count();
                let name;
                (name, rest) = rest.split_at(len);
                name
            };
            if name.parse::<usize>() == Ok(0) {
                return true;
            }
        }
        false
    }

    /// The capture group that `val` consists of, if it is a single reference as `${1}`.
    fn group_ref(&self, val: &str) -> Option<usize> {
        let name = match val.strip_prefix("${").and_then(|v| v.strip_suffix('}')) {
            Some(name) => name,
            None => val.strip_prefix('$').filter(|name| {
                !name.is_empty() && name.bytes().all(|b| b == b'_' || b.is_ascii_alphanumeric())
            })?,
        };
        let idx = match name.parse::<usize>() {
            Ok(idx) => idx,
            Err(_) => self
                .head
                .capture_names()
                .position(|group| group == Some(name))?,
        };
        (idx < self.head.captures_len()).then_some(idx)
    }

    /// [`regex_replacen`] with a limit of 1, where `reg` is the whole regex.
    fn replace<'a>(&self, ca: &'a StringChunked, reg: &Regex, val: &str) -> StringChunked {
        let group = self.group_ref(val);
        let mut buf = String::new();
        ca.apply_mut(|s: &'a str| {
            if !self.dot_matches_newline && memchr::memchr(b'\n', s.as_bytes()).is_some() {
                if !regex_replacen_into(reg, s, 1, val, &mut buf) {
                    return s;
                }
            } else {
                let Some(caps) = self.head.captures(s) else {
                    return s;
                };
                let m = caps.get(0).unwrap();
                if let (0, Some(group)) = (m.start(), group) {
                    return caps.get(group).map_or("", |g| g.as_str());
                }
                buf.clear();
                buf.push_str(&s[..m.start()]);
                let mut rep = val;
                rep.replace_append(&caps, &mut buf);
            }
            // SAFETY: `apply_mut` copies the returned value before the next call.
            unsafe { std::mem::transmute::<&str, &'a str>(buf.as_str()) }
        })
    }
}

fn regex_replacen<'a>(
    ca: &'a StringChunked,
    pat: &str,
    val: &str,
    limit: usize,
) -> PolarsResult<StringChunked> {
    let reg = compile_regex(pat)?;
    // Without `$` the replacement reads no capture groups, and the whole regex finds the match
    // fastest.
    if limit == 1
        && val.contains('$')
        && !MatchesToEnd::reads_whole_match(val)
        && let Some(matches_to_end) = MatchesToEnd::cached(pat, &reg)
    {
        return Ok(matches_to_end.replace(ca, &reg, val));
    }
    let mut buf = String::new();
    Ok(ca.apply_mut(|s: &'a str| {
        if regex_replacen_into(&reg, s, limit, val, &mut buf) {
            // SAFETY: `apply_mut` copies the returned value before the next call.
            unsafe { std::mem::transmute::<&str, &'a str>(buf.as_str()) }
        } else {
            s
        }
    }))
}

#[cfg(feature = "string_to_integer")]
// This is a helper function used in the `to_integer` method of the StringNameSpaceImpl trait.
fn parse_integer<T>(
    ca: &ChunkedArray<StringType>,
    base: &UInt32Chunked,
    strict: bool,
) -> PolarsResult<Series>
where
    T: PolarsIntegerType,
    T::Native: Num,
    ChunkedArray<T>: IntoSeries,
    <<T as polars_core::datatypes::PolarsNumericType>::Native as num_traits::Num>::FromStrRadixErr:
        std::fmt::Display,
{
    let f = |opt_s: Option<&str>, opt_base: Option<u32>| -> PolarsResult<Option<T::Native>> {
        let (Some(s), Some(base)) = (opt_s, opt_base) else {
            return Ok(None);
        };

        if !(2..=36).contains(&base) {
            polars_bail!(ComputeError: "`to_integer` called with invalid base '{base}'");
        }

        Ok(T::Native::from_str_radix(s, base).ok())
    };
    let out: ChunkedArray<T> = broadcast_try_binary_elementwise(ca, base, f)?;
    if strict && ca.null_count() != out.null_count() {
        let failure_mask = ca.is_not_null() & out.is_null() & base.is_not_null();
        let n_failures = failure_mask.num_trues();
        if n_failures == 0 {
            return Ok(out.into_series());
        }

        let some_failures = if ca.len() == 1 {
            ca.clone()
        } else {
            let all_failures = ca.filter(&failure_mask)?;
            // `.unique()` does not necessarily preserve the original order.
            let unique_failures_args = all_failures.arg_unique()?;
            all_failures.take(&unique_failures_args.slice(Slice::head(10)))?
        };
        let some_error_msg = match base.len() {
            1 => {
                // we can ensure that base is not null.
                let base = base.get(0).unwrap();
                some_failures
                    .get(0)
                    .and_then(|s| T::Native::from_str_radix(s, base).err())
                    .map_or_else(
                        || unreachable!("failed to extract ParseIntError"),
                        |e| format!("{e}"),
                    )
            },
            _ => {
                let base_failures = base.filter(&failure_mask)?;
                some_failures
                    .get(0)
                    .zip(base_failures.get(0))
                    .and_then(|(s, base)| T::Native::from_str_radix(s, base).err())
                    .map_or_else(
                        || unreachable!("failed to extract ParseIntError"),
                        |e| format!("{e}"),
                    )
            },
        };
        polars_bail!(
            ComputeError:
            "strict integer parsing failed for {} value(s): {}; error message for the \
            first shown value: '{}' (consider non-strict parsing)",
            n_failures,
            some_failures.into_series().fmt_list(),
            some_error_msg
        );
    }

    Ok(out.into_series())
}

pub trait StringNameSpaceImpl: AsString {
    #[cfg(not(feature = "binary_encoding"))]
    fn hex_decode(&self) -> PolarsResult<StringChunked> {
        panic!("activate 'binary_encoding' feature")
    }

    #[cfg(feature = "binary_encoding")]
    fn hex_decode(&self, strict: bool) -> PolarsResult<BinaryChunked> {
        let ca = self.as_string();
        ca.as_binary().hex_decode(strict)
    }

    #[must_use]
    #[cfg(feature = "string_encoding")]
    fn hex_encode(&self) -> StringChunked {
        crate::chunked_array::binary::binary_to_hex(&self.as_string().as_binary())
    }

    #[cfg(not(feature = "binary_encoding"))]
    fn base64_decode(&self) -> PolarsResult<StringChunked> {
        panic!("activate 'binary_encoding' feature")
    }

    #[cfg(feature = "binary_encoding")]
    fn base64_decode(&self, strict: bool) -> PolarsResult<BinaryChunked> {
        let ca = self.as_string();
        ca.as_binary().base64_decode(strict)
    }

    #[must_use]
    #[cfg(feature = "string_encoding")]
    fn base64_encode(&self) -> StringChunked {
        crate::chunked_array::binary::binary_to_base64(&self.as_string().as_binary())
    }

    #[cfg(feature = "binary_encoding")]
    fn percent_decode(&self, strict: bool) -> PolarsResult<BinaryChunked> {
        let ca = self.as_string();
        ca.as_binary().percent_decode(strict)
    }

    #[must_use]
    #[cfg(feature = "string_encoding")]
    fn percent_encode(&self, characters: Option<&str>) -> StringChunked {
        crate::chunked_array::binary::binary_to_percent(&self.as_string().as_binary(), characters)
    }

    #[cfg(feature = "string_to_integer")]
    // Parse a string number with base _radix_ into a decimal dtype
    fn to_integer(
        &self,
        base: &UInt32Chunked,
        dtype: Option<DataType>,
        strict: bool,
    ) -> PolarsResult<Series> {
        let ca = self.as_string();

        polars_ensure!(
            ca.len() == base.len() || ca.len() == 1 || base.len() == 1,
            length_mismatch = "str.to_integer",
            ca.len(),
            base.len()
        );

        match dtype.unwrap_or(DataType::Int64) {
            DataType::Int8 => parse_integer::<Int8Type>(ca, base, strict),
            DataType::Int16 => parse_integer::<Int16Type>(ca, base, strict),
            DataType::Int32 => parse_integer::<Int32Type>(ca, base, strict),
            DataType::Int64 => parse_integer::<Int64Type>(ca, base, strict),
            DataType::Int128 => parse_integer::<Int128Type>(ca, base, strict),
            DataType::UInt8 => parse_integer::<UInt8Type>(ca, base, strict),
            DataType::UInt16 => parse_integer::<UInt16Type>(ca, base, strict),
            DataType::UInt32 => parse_integer::<UInt32Type>(ca, base, strict),
            DataType::UInt64 => parse_integer::<UInt64Type>(ca, base, strict),
            DataType::UInt128 => parse_integer::<UInt128Type>(ca, base, strict),
            dtype => polars_bail!(InvalidOperation: "Invalid dtype {:?}", dtype),
        }
    }

    fn contains_chunked(
        &self,
        pat: &StringChunked,
        literal: bool,
        strict: bool,
    ) -> PolarsResult<BooleanChunked> {
        let ca = self.as_string();
        match (ca.len(), pat.len()) {
            (_, 1) => match pat.get(0) {
                Some(pat) => {
                    if literal {
                        ca.contains_literal(pat)
                    } else {
                        ca.contains(pat, strict)
                    }
                },
                None => Ok(BooleanChunked::full_null(ca.name().clone(), ca.len())),
            },
            (1, _) if ca.null_count() == 1 => Ok(BooleanChunked::full_null(
                ca.name().clone(),
                ca.len().max(pat.len()),
            )),
            _ => {
                if literal {
                    Ok(broadcast_binary_elementwise_values(ca, pat, |src, pat| {
                        src.contains(pat)
                    }))
                } else if strict {
                    with_regex_cache(|reg_cache| {
                        broadcast_try_binary_elementwise(ca, pat, |opt_src, opt_pat| {
                            match (opt_src, opt_pat) {
                                (Some(src), Some(pat)) => {
                                    let reg = reg_cache.compile_is_match(pat)?;
                                    Ok(Some(reg.is_match(src)))
                                },
                                _ => Ok(None),
                            }
                        })
                    })
                } else {
                    with_regex_cache(|reg_cache| {
                        Ok(broadcast_binary_elementwise(
                            ca,
                            pat,
                            infer_re_match(|src, pat| {
                                let reg = reg_cache.compile_is_match(pat?).ok()?;
                                Some(reg.is_match(src?))
                            }),
                        ))
                    })
                }
            },
        }
    }

    /// Return the character offset of the first match of each pattern in each string.
    fn find_chunked(
        &self,
        pat: &StringChunked,
        literal: bool,
        strict: bool,
    ) -> PolarsResult<UInt32Chunked> {
        let ca = self.as_string();
        if literal {
            return Ok(find_literal_offsets(
                &ca.as_binary(),
                &pat.as_binary(),
                byte_to_char_idx,
            ));
        }
        if pat.len() == 1 {
            return if let Some(pat) = pat.get(0) {
                ca.find(pat, strict)
            } else {
                Ok(UInt32Chunked::full_null(ca.name().clone(), ca.len()))
            };
        } else if ca.len() == 1 && ca.null_count() == 1 {
            return Ok(UInt32Chunked::full_null(
                ca.name().clone(),
                ca.len().max(pat.len()),
            ));
        }
        with_regex_cache(|reg_cache| {
            let matcher = |src: Option<&str>, pat: Option<&str>| -> PolarsResult<Option<u32>> {
                if let (Some(src), Some(pat)) = (src, pat) {
                    let re = reg_cache.compile(pat)?;
                    return Ok(re
                        .find(src)
                        .map(|m| byte_to_char_idx(src.as_bytes(), m.start()) as u32));
                }
                Ok(None)
            };
            broadcast_try_binary_elementwise(ca, pat, matcher)
        })
    }

    /// Get the length of the string values as number of chars.
    fn str_len_chars(&self) -> UInt32Chunked {
        let ca = self.as_string();
        ca.apply_kernel_cast(&|arr| Box::new(utf8view_len_chars(arr)))
    }

    /// Get the length of the string values as number of bytes.
    fn str_len_bytes(&self) -> UInt32Chunked {
        self.as_string()
            .as_binary()
            .apply_kernel_cast(&binary_size_bytes)
    }

    /// Pad the start of the string until it reaches the given length.
    ///
    /// Padding is done using the specified `fill_char`.
    /// Strings with length equal to or greater than the given length are
    /// returned as-is.
    #[cfg(feature = "string_pad")]
    fn pad_start(&self, length: &UInt64Chunked, fill_char: char) -> StringChunked {
        let ca = self.as_string();
        pad::pad_start(ca, length, fill_char)
    }

    /// Pad the end of the string until it reaches the given length.
    ///
    /// Padding is done using the specified `fill_char`.
    /// Strings with length equal to or greater than the given length are
    /// returned as-is.
    #[cfg(feature = "string_pad")]
    fn pad_end(&self, length: &UInt64Chunked, fill_char: char) -> StringChunked {
        let ca = self.as_string();
        pad::pad_end(ca, length, fill_char)
    }

    /// Pad the start of the string with zeros until it reaches the given length.
    ///
    /// A sign prefix (`-`) is handled by inserting the padding after the sign
    /// character rather than before.
    /// Strings with length equal to or greater than the given length are
    /// returned as-is.
    #[cfg(feature = "string_pad")]
    fn zfill(&self, length: &UInt64Chunked) -> StringChunked {
        let ca = self.as_string();
        pad::zfill(ca, length)
    }

    /// Check if strings contain a regex pattern.
    ///
    /// # Examples
    ///
    /// ```
    /// use polars_core::prelude::*;
    /// use polars_ops::prelude::StringNameSpaceImpl;
    ///
    /// let s = Column::new("s".into(), ["foo", "bar", "foobar"]);
    /// let mask = s.str()?.contains("^foo", true)?;
    ///
    /// assert_eq!(
    ///     mask.iter().collect::<Vec<_>>(),
    ///     vec![Some(true), Some(false), Some(true)]
    /// );
    /// # PolarsResult::Ok(())
    /// ```
    fn contains(&self, pat: &str, strict: bool) -> PolarsResult<BooleanChunked> {
        let ca = self.as_string();
        if let Some(chain) = LiteralChain::cached(pat) {
            return Ok(unary_elementwise_values(ca, |s| {
                chain.is_match(s.as_bytes())
            }));
        }
        let res_reg = polars_utils::regex_cache::compile_is_match_regex(pat);
        let opt_reg = if strict { Some(res_reg?) } else { res_reg.ok() };
        let out: BooleanChunked = if let Some(reg) = opt_reg {
            unary_elementwise_values(ca, |s| reg.is_match(s))
        } else {
            BooleanChunked::full_null(ca.name().clone(), ca.len())
        };
        Ok(out)
    }

    /// Check if strings contain a given literal
    fn contains_literal(&self, lit: &str) -> PolarsResult<BooleanChunked> {
        // note: benchmarking shows that the regex engine is actually
        // faster at finding literal matches than str::contains.
        // ref: https://github.com/pola-rs/polars/pull/6811
        self.contains(regex::escape(lit).as_str(), true)
    }

    /// Return the character offset of a literal substring in the target string.
    fn find_literal(&self, lit: &str) -> PolarsResult<UInt32Chunked> {
        let pat = BinaryChunked::from_slice(PlSmallStr::EMPTY, &[lit.as_bytes()]);
        Ok(find_literal_offsets(
            &self.as_string().as_binary(),
            &pat,
            byte_to_char_idx,
        ))
    }

    /// Return the character offset of a regular expression substring in the target string.
    fn find(&self, pat: &str, strict: bool) -> PolarsResult<UInt32Chunked> {
        let ca = self.as_string();
        match polars_utils::regex_cache::compile_regex(pat) {
            Ok(rx) => Ok(unary_elementwise(ca, |opt_s: Option<&str>| {
                let s = opt_s?;
                rx.find(s)
                    .map(|m| byte_to_char_idx(s.as_bytes(), m.start()) as u32)
            })),
            Err(_) if !strict => Ok(UInt32Chunked::full_null(ca.name().clone(), ca.len())),
            Err(e) => Err(PolarsError::ComputeError(
                format!("Invalid regular expression: {e}").into(),
            )),
        }
    }

    /// Replace the leftmost regex-matched (sub)string with another string
    fn replace(&self, pat: &str, val: &str) -> PolarsResult<StringChunked> {
        regex_replacen(self.as_string(), pat, val, 1)
    }

    /// Replace the leftmost literal (sub)string with another string
    fn replace_literal<'a>(
        &'a self,
        pat: &str,
        val: &str,
        n: usize,
    ) -> PolarsResult<StringChunked> {
        let ca = self.as_string();
        if ca.is_empty() {
            return Ok(ca.clone());
        }

        // amortize allocation
        let mut buf = String::new();

        let f = move |s: &'a str| {
            buf.clear();
            let mut changed = false;

            // See: str.replacen
            let mut last_end = 0;
            for (start, part) in s.match_indices(pat).take(n) {
                changed = true;
                buf.push_str(unsafe { s.get_unchecked(last_end..start) });
                buf.push_str(val);
                last_end = start + part.len();
            }
            buf.push_str(unsafe { s.get_unchecked(last_end..s.len()) });

            if changed {
                // extend lifetime
                // lifetime is bound to 'a
                let slice = buf.as_str();
                unsafe { std::mem::transmute::<&str, &'a str>(slice) }
            } else {
                s
            }
        };
        Ok(ca.apply_mut(f))
    }

    /// Replace all regex-matched (sub)strings with another string
    fn replace_all(&self, pat: &str, val: &str) -> PolarsResult<StringChunked> {
        regex_replacen(self.as_string(), pat, val, 0)
    }

    /// Replace all matching literal (sub)strings with another string
    fn replace_literal_all<'a>(&'a self, pat: &str, val: &str) -> PolarsResult<StringChunked> {
        let ca = self.as_string();
        if ca.is_empty() {
            return Ok(ca.clone());
        }

        // Amortize allocation.
        let mut buf = String::new();

        let f = move |s: &'a str| {
            buf.clear();
            let mut changed = false;

            // See: str.replace.
            let mut last_end = 0;
            for (start, part) in s.match_indices(pat) {
                changed = true;
                buf.push_str(unsafe { s.get_unchecked(last_end..start) });
                buf.push_str(val);
                last_end = start + part.len();
            }
            buf.push_str(unsafe { s.get_unchecked(last_end..s.len()) });

            if changed {
                // Extend lifetime, lifetime is bound to 'a.
                let slice = buf.as_str();
                unsafe { std::mem::transmute::<&str, &'a str>(slice) }
            } else {
                s
            }
        };

        Ok(ca.apply_mut(f))
    }

    /// Extract the nth capture group from pattern.
    fn extract(&self, pat: &StringChunked, group_index: usize) -> PolarsResult<StringChunked> {
        let ca = self.as_string();
        super::extract::extract_group(ca, pat, group_index)
    }

    /// Extract each successive non-overlapping regex match in an individual string as an array.
    fn extract_all(&self, pat: &str) -> PolarsResult<ListChunked> {
        let ca = self.as_string();
        let reg = polars_utils::regex_cache::compile_regex(pat)?;

        let mut builder =
            ListStringChunkedBuilder::new(ca.name().clone(), ca.len(), ca.get_values_size());
        for arr in ca.downcast_iter() {
            for opt_s in arr {
                match opt_s {
                    None => builder.append_null(),
                    Some(s) => builder.append_values_iter(reg.find_iter(s).map(|m| m.as_str())),
                }
            }
        }
        Ok(builder.finish())
    }

    fn strip_chars(&self, pat: &Column) -> PolarsResult<StringChunked> {
        let ca = self.as_string();
        if pat.dtype() == &DataType::Null {
            Ok(unary_elementwise(ca, |opt_s| opt_s.map(|s| s.trim())))
        } else {
            Ok(strip_chars(ca, pat.str()?))
        }
    }

    fn strip_chars_start(&self, pat: &Column) -> PolarsResult<StringChunked> {
        let ca = self.as_string();
        if pat.dtype() == &DataType::Null {
            Ok(unary_elementwise(ca, |opt_s| opt_s.map(|s| s.trim_start())))
        } else {
            Ok(strip_chars_start(ca, pat.str()?))
        }
    }

    fn strip_chars_end(&self, pat: &Column) -> PolarsResult<StringChunked> {
        let ca = self.as_string();
        if pat.dtype() == &DataType::Null {
            Ok(unary_elementwise(ca, |opt_s| opt_s.map(|s| s.trim_end())))
        } else {
            Ok(strip_chars_end(ca, pat.str()?))
        }
    }

    fn strip_prefix(&self, prefix: &StringChunked) -> StringChunked {
        let ca = self.as_string();
        strip_prefix(ca, prefix)
    }

    fn strip_suffix(&self, suffix: &StringChunked) -> StringChunked {
        let ca = self.as_string();
        strip_suffix(ca, suffix)
    }

    #[cfg(feature = "dtype-struct")]
    fn split_exact(&self, by: &StringChunked, n: usize) -> PolarsResult<StructChunked> {
        let ca = self.as_string();

        split_to_struct(ca, by, n + 1, str::split, str::split, false)
    }

    #[cfg(feature = "dtype-struct")]
    fn split_exact_inclusive(&self, by: &StringChunked, n: usize) -> PolarsResult<StructChunked> {
        let ca = self.as_string();

        split_to_struct(
            ca,
            by,
            n + 1,
            str::split_inclusive,
            str::split_inclusive,
            false,
        )
    }

    #[cfg(feature = "dtype-struct")]
    fn splitn(&self, by: &StringChunked, n: usize) -> PolarsResult<StructChunked> {
        let ca = self.as_string();

        split_to_struct(
            ca,
            by,
            n,
            |s, by| s.splitn(n, by),
            |s, by| s.splitn(n, by),
            true,
        )
    }

    fn split(&self, by: &StringChunked) -> PolarsResult<ListChunked> {
        let ca = self.as_string();
        split_helper(ca, by, str::split, str::split)
    }

    fn split_inclusive(&self, by: &StringChunked) -> PolarsResult<ListChunked> {
        let ca = self.as_string();
        split_helper(ca, by, str::split_inclusive, str::split_inclusive)
    }

    /// Extract each successive non-overlapping regex match in an individual string as an array.
    fn extract_all_many(&self, pat: &StringChunked) -> PolarsResult<ListChunked> {
        let ca = self.as_string();
        polars_ensure!(
            ca.len() == pat.len(),
            ComputeError: "pattern's length: {} does not match that of the argument series: {}",
            pat.len(), ca.len(),
        );

        let mut builder =
            ListStringChunkedBuilder::new(ca.name().clone(), ca.len(), ca.get_values_size());
        with_regex_cache(|re_cache| {
            binary_elementwise_for_each(ca, pat, |opt_s, opt_pat| match (opt_s, opt_pat) {
                (_, None) | (None, _) => builder.append_null(),
                (Some(s), Some(pat)) => {
                    let re = re_cache.compile(pat).unwrap();
                    builder.append_values_iter(re.find_iter(s).map(|m| m.as_str()));
                },
            });
        });
        Ok(builder.finish())
    }

    #[cfg(feature = "extract_groups")]
    /// Extract all capture groups from pattern and return as a struct.
    fn extract_groups(&self, pat: &str, dtype: &DataType) -> PolarsResult<Series> {
        let ca = self.as_string();
        super::extract::extract_groups(ca, pat, dtype)
    }

    /// Count all successive non-overlapping regex matches.
    fn count_matches(&self, pat: &str, literal: bool) -> PolarsResult<UInt32Chunked> {
        let ca = self.as_string();
        if literal {
            Ok(unary_elementwise(ca, |opt_s| {
                opt_s.map(|s| s.matches(pat).count() as u32)
            }))
        } else {
            let re = compile_regex(pat)?;
            Ok(unary_elementwise(ca, |opt_s| {
                opt_s.map(|s| re.find_iter(s).count() as u32)
            }))
        }
    }

    /// Count all successive non-overlapping regex matches.
    fn count_matches_many(
        &self,
        pat: &StringChunked,
        literal: bool,
    ) -> PolarsResult<UInt32Chunked> {
        let ca = self.as_string();
        polars_ensure!(
            ca.len() == pat.len(),
            ComputeError: "pattern's length: {} does not match that of the argument series: {}",
            pat.len(), ca.len(),
        );

        let out: UInt32Chunked = if literal {
            broadcast_binary_elementwise(ca, pat, |s: Option<&str>, p: Option<&str>| {
                Some(s?.matches(p?).count() as u32)
            })
        } else {
            with_regex_cache(|re_cache| {
                let op = move |opt_s: Option<&str>,
                               opt_pat: Option<&str>|
                      -> PolarsResult<Option<u32>> {
                    match (opt_s, opt_pat) {
                        (Some(s), Some(pat)) => {
                            let reg = re_cache.compile(pat)?;
                            Ok(Some(reg.find_iter(s).count() as u32))
                        },
                        _ => Ok(None),
                    }
                };
                broadcast_try_binary_elementwise(ca, pat, op)
            })?
        };

        Ok(out.with_name(ca.name().clone()))
    }

    /// Modify the strings to their lowercase equivalent.
    #[must_use]
    fn to_lowercase(&self) -> StringChunked {
        let ca = self.as_string();
        case::to_lowercase(ca)
    }

    /// Modify the strings to their uppercase equivalent.
    #[must_use]
    fn to_uppercase(&self) -> StringChunked {
        let ca = self.as_string();
        case::to_uppercase(ca)
    }

    /// Modify the strings to their titlecase equivalent.
    #[must_use]
    #[cfg(feature = "nightly")]
    fn to_titlecase(&self) -> StringChunked {
        let ca = self.as_string();
        case::to_titlecase(ca)
    }

    /// Concat with the values from a second StringChunked.
    #[must_use]
    fn concat(&self, other: &StringChunked) -> StringChunked {
        let ca = self.as_string();
        ca + other
    }

    /// Normalizes the string values
    #[must_use]
    #[cfg(feature = "string_normalize")]
    fn str_normalize(&self, form: UnicodeForm) -> StringChunked {
        let ca = self.as_string();
        normalize::normalize(ca, form)
    }

    /// Reverses the string values
    #[must_use]
    #[cfg(feature = "string_reverse")]
    fn str_reverse(&self) -> StringChunked {
        let ca = self.as_string();
        reverse::reverse(ca)
    }

    /// Slice the string values.
    ///
    /// Determines a substring starting from `offset` and with length `length` of each of the elements in `array`.
    /// `offset` can be negative, in which case the start counts from the end of the string.
    fn str_slice(&self, offset: &Column, length: &Column) -> PolarsResult<StringChunked> {
        let ca = self.as_string();
        let offset = offset.cast(&DataType::Int64)?;
        // We strict cast, otherwise negative value will be treated as a valid length.
        let length = length.strict_cast(&DataType::UInt64)?;

        Ok(substring::substring(ca, offset.i64()?, length.u64()?))
    }

    /// Slice the first `n` values of the string.
    ///
    /// Determines a substring starting at the beginning of the string up to offset `n` of each
    /// element in `array`. `n` can be negative, in which case the slice ends `n` characters from
    /// the end of the string.
    fn str_head(&self, n: &Column) -> PolarsResult<StringChunked> {
        let ca = self.as_string();
        let n = crate::chunked_array::count_as_i64(n, ca.len())?;

        substring::head(ca, n.i64()?)
    }

    /// Slice the last `n` values of the string.
    ///
    /// Determines a substring starting at offset `n` of each element in `array`. `n` can be
    /// negative, in which case the slice begins `n` characters from the start of the string.
    fn str_tail(&self, n: &Column) -> PolarsResult<StringChunked> {
        let ca = self.as_string();
        let n = crate::chunked_array::count_as_i64(n, ca.len())?;

        substring::tail(ca, n.i64()?)
    }
    #[cfg(feature = "strings")]
    /// Escapes all regular expression meta characters in the string.
    fn str_escape_regex(&self) -> StringChunked {
        let ca = self.as_string();
        escape_regex::escape_regex(ca)
    }
}

impl StringNameSpaceImpl for StringChunked {}
