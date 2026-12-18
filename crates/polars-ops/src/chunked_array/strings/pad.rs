use std::iter::{repeat, repeat_n, zip};

use polars_arrow::array::{MutablePlString, Utf8ViewArray};
use polars_compute::utf8::utf8_len;
use polars_core::prelude::arity::{try_binary_mut_with_options, try_unary_mut_with_options};
use polars_core::prelude::{StringChunked, UInt64Chunked};
use polars_error::{PolarsResult, polars_ensure};

fn pad_array<'a>(
    values: impl Iterator<Item = (Option<&'a str>, Option<u64>)>,
    len: usize,
    fill_width: usize,
    buf: &mut String,
    write_padding: impl Fn(&mut String, &str, usize),
) -> PolarsResult<Utf8ViewArray> {
    let max_bytes = (u32::MAX as usize).min(isize::MAX as usize);
    let mut builder = MutablePlString::with_capacity(len);
    for (s, length) in values {
        let (Some(s), Some(length)) = (s, length) else {
            builder.push_null();
            continue;
        };
        let padding = length.saturating_sub(utf8_len(s.as_bytes()) as u64);
        if padding == 0 {
            builder.push_value(s);
            continue;
        }
        polars_ensure!(
            padding <= (max_bytes.saturating_sub(s.len()) / fill_width) as u64,
            InvalidOperation: "padded string exceeds the maximum size of {} bytes", max_bytes
        );
        buf.clear();
        write_padding(buf, s, padding as usize);
        builder.push_value(buf.as_str());
    }
    Ok(builder.into())
}

fn apply_padding(
    ca: &StringChunked,
    lengths: &UInt64Chunked,
    fill_width: usize,
    write_padding: impl Fn(&mut String, &str, usize),
) -> PolarsResult<StringChunked> {
    let mut buf = String::new();
    match (ca.len(), lengths.len()) {
        (1, _) => {
            let s = ca.get(0);
            Ok(try_unary_mut_with_options(lengths, |arr| {
                pad_array(
                    zip(repeat(s), arr.iter().map(|length| length.copied())),
                    arr.len(),
                    fill_width,
                    &mut buf,
                    &write_padding,
                )
            })?
            .with_name(ca.name().clone()))
        },
        (_, 1) => {
            let length = lengths.get(0);
            try_unary_mut_with_options(ca, |arr| {
                pad_array(
                    zip(arr, repeat(length)),
                    arr.len(),
                    fill_width,
                    &mut buf,
                    &write_padding,
                )
            })
        },
        _ => try_binary_mut_with_options(
            ca,
            lengths,
            |strings, lengths| {
                pad_array(
                    zip(strings, lengths.iter().map(|length| length.copied())),
                    strings.len(),
                    fill_width,
                    &mut buf,
                    &write_padding,
                )
            },
            ca.name().clone(),
        ),
    }
}

pub(super) fn zfill(ca: &StringChunked, lengths: &UInt64Chunked) -> PolarsResult<StringChunked> {
    apply_padding(ca, lengths, 1, |buf, mut s, padding| {
        if s.starts_with(['-', '+']) {
            buf.push_str(&s[..1]);
            s = &s[1..];
        }
        buf.extend(repeat_n('0', padding));
        buf.push_str(s);
    })
}

pub(super) fn pad(
    ca: &StringChunked,
    lengths: &UInt64Chunked,
    fill_char: char,
    pad_start: bool,
) -> PolarsResult<StringChunked> {
    apply_padding(ca, lengths, fill_char.len_utf8(), |buf, s, padding| {
        if !pad_start {
            buf.push_str(s);
        }
        buf.extend(repeat_n(fill_char, padding));
        if pad_start {
            buf.push_str(s);
        }
    })
}
