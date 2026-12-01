use chrono::{NaiveDateTime, NaiveTime};
use polars_arrow::legacy::time_zone::Tz;
use polars_core::chunked_array::temporal::time_to_time64ns;
use polars_core::prelude::*;
use polars_core::series::IsSorted;
use polars_defs::time::duration::Duration;
use polars_defs::time::group_by::ClosedWindow;

/// Create a [`DatetimeChunked`] from a given `start` and `end` date and a given `interval`.
pub fn date_range(
    name: PlSmallStr,
    start: NaiveDateTime,
    end: NaiveDateTime,
    interval: Duration,
    closed: ClosedWindow,
    tu: TimeUnit,
    tz: Option<&Tz>,
) -> PolarsResult<DatetimeChunked> {
    let (start, end) = match tu {
        TimeUnit::Nanoseconds => (
            start.and_utc().timestamp_nanos_opt().unwrap(),
            end.and_utc().timestamp_nanos_opt().unwrap(),
        ),
        TimeUnit::Microseconds => (
            start.and_utc().timestamp_micros(),
            end.and_utc().timestamp_micros(),
        ),
        TimeUnit::Milliseconds => (
            start.and_utc().timestamp_millis(),
            end.and_utc().timestamp_millis(),
        ),
    };
    datetime_range_impl(name, start, end, interval, closed, tu, tz)
}

#[doc(hidden)]
pub fn datetime_range_impl(
    name: PlSmallStr,
    start: i64,
    end: i64,
    interval: Duration,
    closed: ClosedWindow,
    tu: TimeUnit,
    tz: Option<&Tz>,
) -> PolarsResult<DatetimeChunked> {
    let out = Int64Chunked::new_vec(
        name,
        datetime_range_i64(start, end, interval, closed, tu, tz)?,
    );
    let mut out = match tz {
        #[cfg(feature = "timezones")]
        Some(tz) => out.into_datetime(tu, Some(TimeZone::from_chrono(tz))),
        _ => out.into_datetime(tu, None),
    };

    out.physical_mut().set_sorted_flag(IsSorted::Ascending);
    Ok(out)
}

/// Create a [`TimeChunked`] from a given `start` and `end` date and a given `interval`.
pub fn time_range(
    name: PlSmallStr,
    start: NaiveTime,
    end: NaiveTime,
    interval: Duration,
    closed: ClosedWindow,
) -> PolarsResult<TimeChunked> {
    let start = time_to_time64ns(&start);
    let end = time_to_time64ns(&end);
    time_range_impl(name, start, end, interval, closed)
}

#[doc(hidden)]
pub fn time_range_impl(
    name: PlSmallStr,
    start: i64,
    end: i64,
    interval: Duration,
    closed: ClosedWindow,
) -> PolarsResult<TimeChunked> {
    let mut out = Int64Chunked::new_vec(
        name,
        datetime_range_i64(start, end, interval, closed, TimeUnit::Nanoseconds, None)?,
    )
    .into_time();

    out.physical_mut().set_sorted_flag(IsSorted::Ascending);
    Ok(out)
}

/// vector of i64 representing temporal values
pub(crate) fn datetime_range_i64(
    start: i64,
    end: i64,
    interval: Duration,
    closed: ClosedWindow,
    time_unit: TimeUnit,
    time_zone: Option<&Tz>,
) -> PolarsResult<Vec<i64>> {
    if start > end {
        return Ok(Vec::new());
    }
    polars_ensure!(
        !interval.negative && !interval.is_zero(),
        ComputeError: "`interval` must be positive"
    );

    let duration = interval.duration(time_unit);
    let time_zone_opt: Option<TimeZone> = match time_zone {
        #[cfg(feature = "timezones")]
        Some(tz) => Some(TimeZone::from_chrono(tz)),
        _ => None,
    };

    if interval.is_constant_duration(time_zone_opt.as_ref()) {
        // Fast path!
        let step: usize = duration.try_into().map_err(
            |_err| polars_err!(ComputeError: "Could not convert {:?} to usize", duration),
        )?;
        polars_ensure!(
            step != 0,
            InvalidOperation: "interval {} is too small for time unit {} and was rounded down to zero",
            interval,
            time_unit,
        );
        return match closed {
            ClosedWindow::Both => Ok((start..=end).step_by(step).collect::<Vec<i64>>()),
            ClosedWindow::None => Ok((start + duration..end).step_by(step).collect::<Vec<i64>>()),
            ClosedWindow::Left => Ok((start..end).step_by(step).collect::<Vec<i64>>()),
            ClosedWindow::Right => Ok((start + duration..=end).step_by(step).collect::<Vec<i64>>()),
        };
    }

    // `duration` is only an estimate of the step for calendar intervals (e.g. a calendar day
    // is 23h or 25h across a DST transition, and months vary in length), so `size` is merely a
    // capacity hint and may be lower than the final length. The loop below is bounded by `end`.
    let size = ((end - start) / duration + 1) as usize;
    let mut ts = Vec::with_capacity(size);
    let mut i = match closed {
        ClosedWindow::Both | ClosedWindow::Left => 0,
        ClosedWindow::Right | ClosedWindow::None => 1,
    };
    let mut t = (interval * i).add(time_unit, start, time_zone)?;
    i += 1;
    match closed {
        ClosedWindow::Both | ClosedWindow::Right => {
            while t <= end {
                ts.push(t);
                t = (interval * i).add(time_unit, start, time_zone)?;
                i += 1;
            }
        },
        ClosedWindow::Left | ClosedWindow::None => {
            while t < end {
                ts.push(t);
                t = (interval * i).add(time_unit, start, time_zone)?;
                i += 1;
            }
        },
    }
    Ok(ts)
}

#[cfg(test)]
mod test {
    use chrono::NaiveDate;
    #[cfg(feature = "timezones")]
    use chrono::TimeZone as _;

    use super::*;

    #[cfg(feature = "timezones")]
    /// Midnight of the given day in `tz`, as microseconds since the UTC epoch.
    fn local_midnight_us(tz: &Tz, y: i32, m: u32, d: u32) -> i64 {
        let naive = NaiveDate::from_ymd_opt(y, m, d)
            .unwrap()
            .and_hms_opt(0, 0, 0)
            .unwrap();
        tz.from_local_datetime(&naive).unwrap().timestamp_micros()
    }

    /// Calendar-day ranges across a DST transition are not a constant number of
    /// microseconds long, so the `(end - start) / duration + 1` capacity estimate may
    /// be too small. It must never be treated as an upper bound.
    #[test]
    #[cfg(feature = "timezones")]
    fn test_datetime_range_calendar_day_across_spring_forward() {
        let tz: Tz = "Europe/Berlin".parse().unwrap();
        // Berlin switches to summer time on 2024-03-31, so that calendar day has 23 hours
        // and the span below is 95h; the estimate is 95h / 24h + 1 = 4 (actual: 5).
        let start = local_midnight_us(&tz, 2024, 3, 29);
        let end = local_midnight_us(&tz, 2024, 4, 2);

        let out = datetime_range_i64(
            start,
            end,
            Duration::parse("1d"),
            ClosedWindow::Both,
            TimeUnit::Microseconds,
            Some(&tz),
        )
        .unwrap();

        let expected: Vec<i64> = [(3, 29), (3, 30), (3, 31), (4, 1), (4, 2)]
            .into_iter()
            .map(|(m, d)| local_midnight_us(&tz, 2024, m, d))
            .collect();
        assert_eq!(out, expected);
    }

    /// Same as above for the fall-back transition, where a calendar day has 25 hours
    /// and the capacity estimate is too large instead.
    #[test]
    #[cfg(feature = "timezones")]
    fn test_datetime_range_calendar_day_across_fall_back() {
        let tz: Tz = "Europe/Berlin".parse().unwrap();
        let start = local_midnight_us(&tz, 2024, 10, 26);
        let end = local_midnight_us(&tz, 2024, 10, 29);

        let out = datetime_range_i64(
            start,
            end,
            Duration::parse("1d"),
            ClosedWindow::Both,
            TimeUnit::Microseconds,
            Some(&tz),
        )
        .unwrap();

        let expected: Vec<i64> = [26, 27, 28, 29]
            .into_iter()
            .map(|d| local_midnight_us(&tz, 2024, 10, d))
            .collect();
        assert_eq!(out, expected);
    }

    /// Calendar months have no fixed length either, even without a time zone.
    #[test]
    fn test_datetime_range_calendar_month_short_month() {
        // 2023-02-01 .. 2023-03-01 spans 28 days; the estimate (28d / 30d + 1) is 1,
        // but the range holds both endpoints.
        let day = |m: u32| {
            NaiveDate::from_ymd_opt(2023, m, 1)
                .unwrap()
                .and_hms_opt(0, 0, 0)
                .unwrap()
                .and_utc()
                .timestamp_micros()
        };
        let out = datetime_range_i64(
            day(2),
            day(3),
            Duration::parse("1mo"),
            ClosedWindow::Both,
            TimeUnit::Microseconds,
            None,
        )
        .unwrap();
        assert_eq!(out, vec![day(2), day(3)]);
    }
}
