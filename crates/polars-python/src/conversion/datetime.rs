//! Utilities for converting dates, times, datetimes, and so on.

use std::str::FromStr;

use chrono::{Datelike, FixedOffset, NaiveDate, NaiveTime, TimeDelta, TimeZone as _};
use chrono_tz::Tz;
use polars::datatypes::TimeUnit;
use polars_core::datatypes::TimeZone;
use polars_core::utils::polars_arrow::temporal_conversions::date32_to_date_opt;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::types::PyAnyMethods;
use pyo3::{Bound, IntoPyObject, IntoPyObjectExt, PyAny, PyErr, PyResult, Python, intern};

use crate::error::PyPolarsErr;
use crate::py_modules::pl_utils;

/// Convert a duration to a [`TimeDelta`], raising `OverflowError` for `i64::MIN` milliseconds
/// (`TimeDelta`'s range is ±`i64::MAX` ms).
pub fn elapsed_offset_to_timedelta(elapsed: i64, time_unit: TimeUnit) -> PyResult<TimeDelta> {
    match time_unit {
        TimeUnit::Nanoseconds => Some(TimeDelta::nanoseconds(elapsed)),
        TimeUnit::Microseconds => Some(TimeDelta::microseconds(elapsed)),
        TimeUnit::Milliseconds => TimeDelta::try_milliseconds(elapsed),
    }
    .ok_or_else(|| {
        PyOverflowError::new_err(format!(
            "duration out of range: {elapsed}{}",
            time_unit.to_ascii()
        ))
    })
}

/// Whether a date or (local) datetime is within Python's range (years 1-9999).
fn in_python_range(value: &impl Datelike) -> bool {
    (1..=9999).contains(&value.year())
}

fn datetime_out_of_range(since_epoch: i64, time_unit: TimeUnit) -> PyErr {
    PyValueError::new_err(format!(
        "datetime out of range: {since_epoch}{}",
        time_unit.to_ascii()
    ))
}

/// Convert days-since-epoch to a date, raising `ValueError` beyond Python's range.
pub fn days_to_naive_date(days: i32) -> PyResult<NaiveDate> {
    date32_to_date_opt(days)
        .filter(in_python_range)
        .ok_or_else(|| PyValueError::new_err(format!("date out of range: {days}d")))
}

/// Convert nanoseconds-since-midnight to a more structured object.
pub fn nanos_since_midnight_to_naivetime(nanos_since_midnight: i64) -> NaiveTime {
    NaiveTime::MIN + TimeDelta::nanoseconds(nanos_since_midnight)
}

fn local_datetime_to_py<'py>(
    py: Python<'py>,
    dt: impl Datelike + IntoPyObject<'py>,
    v: i64,
    tu: TimeUnit,
) -> PyResult<Bound<'py, PyAny>> {
    if !in_python_range(&dt) {
        return Err(datetime_out_of_range(v, tu));
    }
    dt.into_bound_py_any(py)
}

/// Convert a timestamp to a Python `datetime`, checking the year in local time.
pub fn datetime_to_py_object<'py>(
    py: Python<'py>,
    v: i64,
    tu: TimeUnit,
    tz: Option<&TimeZone>,
) -> PyResult<Bound<'py, PyAny>> {
    let utc = tu
        .timestamp_to_datetime_opt(v)
        .ok_or_else(|| datetime_out_of_range(v, tu))?;
    let Some(time_zone) = tz else {
        return local_datetime_to_py(py, utc, v, tu);
    };
    // Allow one day for the offset, staying clear of chrono's own range limits.
    if !in_python_range(&utc)
        && !matches!(
            (utc.year(), utc.month(), utc.day()),
            (0, 12, 31) | (10000, 1, 1)
        )
    {
        return Err(datetime_out_of_range(v, tu));
    }
    if let Ok(tz) = Tz::from_str(time_zone) {
        if utc.year() >= 2100 {
            // chrono-tz does not support dates after 2100
            // https://github.com/chronotope/chrono-tz/issues/135
            return pl_utils(py)
                .bind(py)
                .getattr(intern!(py, "to_py_datetime"))?
                .call1((v, tu.to_ascii(), time_zone.as_str()))
                .map_err(|err| {
                    if err.is_instance_of::<PyOverflowError>(py) {
                        datetime_out_of_range(v, tu)
                    } else {
                        err
                    }
                });
        }
        local_datetime_to_py(py, tz.from_utc_datetime(&utc), v, tu)
    } else if let Ok(tz) = FixedOffset::from_str(time_zone) {
        local_datetime_to_py(py, tz.from_utc_datetime(&utc), v, tu)
    } else {
        Err(PyPolarsErr::Other(format!("Could not parse timezone: {time_zone}")).into())
    }
}
