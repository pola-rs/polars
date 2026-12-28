//! String literals that SQL reads as a date, time or timestamp, next to values of that type.
use std::borrow::Cow;

use polars_core::chunked_array::temporal::string::StringMethods;
use polars_core::prelude::*;

polars_utils::regex_cache::cached_regex! {
    static DATETIME_LITERAL_RE = r"^[0-9]{4}-[01][0-9]-[0-3][0-9][ T](?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9](\.[0-9]{1,9})?)?(?:Z|[+-](?:[01][0-9]|2[0-3])(?::?[0-5][0-9])?)?$";
    static DATE_LITERAL_RE = r"^[0-9]{4}-[01][0-9]-[0-3][0-9]$";
    static UTC_OFFSET_RE = r"[ T]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(Z|[+-]\d{2}(?::?\d{2})?)$";
    static TIME_LITERAL_RE = r"^(?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9](\.[0-9]{1,9})?)?$";
}

pub fn is_iso_datetime(value: &str) -> bool {
    DATETIME_LITERAL_RE.is_match(value)
}

pub fn is_iso_date(value: &str) -> bool {
    DATE_LITERAL_RE.is_match(value)
}

pub fn is_iso_time(value: &str) -> bool {
    TIME_LITERAL_RE.is_match(value)
}

/// `value` without a UTC offset after its time, if it has one.
pub fn strip_utc_offset(value: &str) -> &str {
    match UTC_OFFSET_RE.captures(value).and_then(|c| c.get(1)) {
        Some(offset) => &value[..offset.start()],
        None => value,
    }
}

/// `value`, if it is an ISO string of the temporal `dtype`, in the layout its parse reads.
pub fn iso_temporal_string(value: &str, dtype: &DataType) -> Option<String> {
    match dtype {
        DataType::Time if is_iso_time(value) => Some(value.to_string()),
        DataType::Date if is_iso_date(value) => Some(value.to_string()),
        DataType::Datetime(_, _) if is_iso_date(value) => Some(format!("{value}T00:00:00")),
        DataType::Datetime(_, zone) if is_iso_datetime(value) => {
            let value = value.replacen(' ', "T", 1);
            Some(match zone {
                // A timestamp without a time zone ignores the UTC offset.
                None => strip_utc_offset(&value).to_string(),
                Some(_) => value,
            })
        },
        _ => None,
    }
}

/// Casts only infer year-first dates, as in `2024-03-05`, `2024/3/5` or `2024.03.05`.
/// `3/5/2024` could be 3 May or 5 March, so it is not guessed.
macro_rules! year_first_date {
    () => {
        concat!(
            r"^\s*[+-]?[0-9]{4,}(?:",
            r"\s*-\s*[0-9]{1,2}\s*-\s*[0-9]{1,2}|",
            r"\s*/\s*[0-9]{1,2}\s*/\s*[0-9]{1,2}|",
            r"\s*\.\s*[0-9]{1,2}\s*\.\s*[0-9]{1,2})",
        )
    };
}
pub const YEAR_FIRST_DATE: &str = concat!(year_first_date!(), r"\s*$");
pub const YEAR_FIRST_DATETIME: &str = concat!(year_first_date!(), r"(?:[T ](?s:.*))?$");

polars_utils::regex_cache::cached_regex! {
    static YEAR_FIRST_DATE_RE = YEAR_FIRST_DATE;
    static YEAR_FIRST_DATETIME_RE = YEAR_FIRST_DATETIME;
}

/// Whether a cast to `dtype` may infer a date from `value`.
pub fn cast_reads(value: &str, dtype: &DataType) -> bool {
    match dtype {
        DataType::Date => YEAR_FIRST_DATE_RE.is_match(value),
        DataType::Datetime(_, _) => YEAR_FIRST_DATETIME_RE.is_match(value),
        _ => true,
    }
}

/// Parses `ca` as values of the temporal `dtype`. Strings that do not parse become null, unless
/// none does, which may raise.
pub fn parse_temporal_strings(ca: &StringChunked, dtype: &DataType) -> PolarsResult<Series> {
    let ca = match dtype {
        // refused values become '', so they fail like any unparsable string
        DataType::Date | DataType::Datetime(_, _) => {
            &ca.apply_values(|v| Cow::Borrowed(if cast_reads(v, dtype) { v } else { "" }))
        },
        _ => ca,
    };
    // A naive timestamp ignores the UTC offset of the value.
    let ca = match dtype {
        DataType::Datetime(_, None) => &ca.apply_values(|s| Cow::Borrowed(strip_utc_offset(s))),
        _ => ca,
    };
    let ambiguous = StringChunked::from_slice(PlSmallStr::EMPTY, &["latest"]);
    let parse = |ca: &StringChunked| {
        Ok(match dtype {
            DataType::Date => ca.as_date(None, false)?.into_series(),
            DataType::Time => ca.as_time(None, false)?.into_series(),
            DataType::Datetime(tu, tz) => ca
                .as_datetime(None, *tu, false, false, tz.as_ref(), &ambiguous)?
                .into_series(),
            _ => polars_bail!(InvalidOperation: "cannot parse strings as {}", dtype),
        })
    };
    let bulk = parse(ca);
    if ca.len() == 1
        || bulk
            .as_ref()
            .is_ok_and(|out| out.null_count() == ca.null_count())
    {
        return bulk;
    }
    // The format is inferred once per series, so values in different
    // formats (e.g. with and without an offset) are parsed one by one.
    let values = (0..ca.len())
        .map(|i| match parse(&ca.slice(i..i + 1)) {
            Ok(value) => Ok(value.get(0)?.into_static()),
            Err(_) => Ok(AnyValue::Null),
        })
        .collect::<PolarsResult<Vec<_>>>()?;
    if values.iter().all(|value| value.is_null()) {
        return bulk;
    }
    Series::from_any_values_and_dtype(PlSmallStr::EMPTY, &values, dtype, true)
}

/// [`parse_temporal_strings`], or `None` if a string does not parse or fit in `dtype`.
pub(crate) fn try_parse_temporal_strings(ca: &StringChunked, dtype: &DataType) -> Option<Series> {
    if let DataType::Datetime(TimeUnit::Nanoseconds, zone) = dtype {
        let as_us = |zone| DataType::Datetime(TimeUnit::Microseconds, zone);
        // Whole seconds are converted first, so those must fit as well.
        let range = i64::MIN / 1_000_000_000 * 1_000_000..i64::MAX / 1_000;
        let fits = |us: &Series| {
            let us = &us.datetime().unwrap().phys;
            us.iter().flatten().all(|v| range.contains(&v))
        };
        if !fits(&try_parse_temporal_strings(ca, &as_us(zone.clone()))?) {
            return None;
        }
        // The timestamp must also fit before the change of time zone.
        if zone.as_ref().is_some_and(|zone| *zone != TimeZone::UTC)
            && !parse_temporal_strings(ca, &as_us(None)).map_or(true, |us| fits(&us))
        {
            return None;
        }
    }
    let out = parse_temporal_strings(ca, dtype).ok()?;
    (out.null_count() == ca.null_count()).then_some(out)
}
