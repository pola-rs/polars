use polars_compute::utf8::utf8_len;
use polars_core::prelude::{StringChunked, StringChunkedBuilder, UInt64Chunked};
use polars_error::{PolarsResult, polars_ensure};
use polars_utils::broadcast::broadcast_len;

fn padding_length(s: &str, length: u64, fill_char: char) -> PolarsResult<usize> {
    let padding = length.saturating_sub(utf8_len(s.as_bytes()) as u64);
    // String views store their byte length in a u32.
    let max_padding = (u32::MAX as usize - s.len()) / fill_char.len_utf8();
    polars_ensure!(
        padding <= max_padding as u64,
        InvalidOperation: "padded string would exceed the maximum string length of {} bytes",
        u32::MAX
    );
    Ok(padding as usize)
}

fn pad_fn<'a>(
    s: &'a str,
    length: u64,
    buf: &'a mut String,
    fill_char: char,
    pad_start: bool,
) -> PolarsResult<&'a str> {
    let padding = padding_length(s, length, fill_char)?;
    if padding == 0 {
        return Ok(s);
    }
    buf.clear();
    if !pad_start {
        buf.push_str(s);
    }
    buf.extend(std::iter::repeat_n(fill_char, padding));
    if pad_start {
        buf.push_str(s);
    }
    Ok(buf.as_str())
}

fn zfill_fn<'a>(s: &'a str, length: u64, buf: &'a mut String) -> PolarsResult<&'a str> {
    let padding = padding_length(s, length, '0')?;
    if padding == 0 {
        return Ok(s);
    }
    buf.clear();
    let (sign, s) = if s.starts_with(['-', '+']) {
        s.split_at(1)
    } else {
        ("", s)
    };
    buf.push_str(sign);
    buf.extend(std::iter::repeat_n('0', padding));
    buf.push_str(s);
    Ok(buf.as_str())
}

fn apply_padding<F>(
    ca: &StringChunked,
    length: &UInt64Chunked,
    mut op: F,
) -> PolarsResult<StringChunked>
where
    F: for<'a> FnMut(&'a str, u64, &'a mut String) -> PolarsResult<&'a str>,
{
    let len = broadcast_len([ca.len(), length.len()])?;
    let mut builder = StringChunkedBuilder::new(ca.name().clone(), len);
    let mut buf = String::new();
    let mut append = |s, length| -> PolarsResult<()> {
        match (s, length) {
            (Some(s), Some(length)) => builder.append_value(op(s, length, &mut buf)?),
            _ => builder.append_null(),
        }
        Ok(())
    };

    match (ca.len(), length.len()) {
        (1, _) => {
            let s = ca.get(0);
            length.iter().try_for_each(|length| append(s, length))?;
        },
        (_, 1) => {
            let length = length.get(0);
            ca.iter().try_for_each(|s| append(s, length))?;
        },
        _ => ca
            .iter()
            .zip(length.iter())
            .try_for_each(|(s, length)| append(s, length))?,
    }
    Ok(builder.finish())
}

pub(super) fn zfill(ca: &StringChunked, length: &UInt64Chunked) -> PolarsResult<StringChunked> {
    apply_padding(ca, length, zfill_fn)
}

pub(super) fn pad_start(
    ca: &StringChunked,
    length: &UInt64Chunked,
    fill_char: char,
) -> PolarsResult<StringChunked> {
    apply_padding(ca, length, |s, length, buf| {
        pad_fn(s, length, buf, fill_char, true)
    })
}

pub(super) fn pad_end(
    ca: &StringChunked,
    length: &UInt64Chunked,
    fill_char: char,
) -> PolarsResult<StringChunked> {
    apply_padding(ca, length, |s, length, buf| {
        pad_fn(s, length, buf, fill_char, false)
    })
}

#[cfg(test)]
mod tests {
    use polars_core::prelude::NamedFrom;
    use polars_error::PolarsError;

    use super::{StringChunked, UInt64Chunked, pad_end, pad_start, padding_length, zfill};

    #[test]
    fn test_padding_length_byte_limit() {
        for (s, length, fill_char, expected) in [
            ("a", 4_294_967_295, '0', 4_294_967_294),
            ("\u{e9}", 4_294_967_294, '0', 4_294_967_293),
            ("a", 1_431_655_765, '\u{65e5}', 1_431_655_764),
            ("a", 1_073_741_824, '\u{1f980}', 1_073_741_823),
        ] {
            assert_eq!(padding_length(s, length, fill_char).unwrap(), expected);
            assert!(padding_length(s, length + 1, fill_char).is_err());
        }
    }

    #[test]
    fn test_padding_shape_mismatch() {
        let strings = StringChunked::new("s".into(), ["a", "b"]);
        let lengths = UInt64Chunked::new("length".into(), [1, 2, 3]);
        for result in [
            zfill(&strings, &lengths),
            pad_start(&strings, &lengths, '0'),
            pad_end(&strings, &lengths, '0'),
        ] {
            assert!(matches!(result, Err(PolarsError::ShapeMismatch(_))));
        }
    }
}
