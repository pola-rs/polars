use polars_core::prelude::{DataType, TimeUnit, TimeZone};
use polars_error::PolarsResult;
use polars_lazy::prelude::{DatetimeArgs, Expr, NULL, datetime, lit};
use spark_connect_proto::Expression;

use crate::expr::ExprContext;

pub(super) fn lower(
    ctx: &ExprContext,
    name: &str,
    args: &[Expression],
) -> PolarsResult<Option<Expr>> {
    // A cast takes the UTC date of a timestamp; dt.date() takes its local date.
    let date = |x| -> PolarsResult<_> { Ok(ctx.scalar(x)?.strict_cast(DataType::Date)) };
    let days = |x| -> PolarsResult<_> { Ok(date(x)?.to_physical()) };
    let timestamp = DataType::Datetime(TimeUnit::Microseconds, Some(TimeZone::UTC));
    let millis = DataType::Datetime(TimeUnit::Milliseconds, Some(TimeZone::UTC));

    let (part, x) = match (name, args) {
        ("extract" | "date_part" | "datepart", [field, x]) => {
            let Expr::Literal(field) = ctx.scalar(field)? else {
                return Ok(None);
            };
            let Some(field) = field.extract_str() else {
                return Ok(None);
            };
            // EXTRACT(SECOND) includes fractional seconds and returns a decimal.
            let part = match field.to_ascii_uppercase().as_str() {
                "YEAR" | "Y" | "YEARS" | "YR" | "YRS" => "year",
                "YEAROFWEEK" => return Ok(Some(date(x)?.dt().iso_year())),
                "QUARTER" | "QTR" => "quarter",
                "MONTH" | "MON" | "MONS" | "MONTHS" => "month",
                "WEEK" | "W" | "WEEKS" => "weekofyear",
                "DAY" | "D" | "DAYS" => "day",
                "DAYOFWEEK" | "DOW" => "dayofweek",
                "DAYOFWEEK_ISO" | "DOW_ISO" => {
                    return Ok(Some(date(x)?.dt().weekday().strict_cast(DataType::Int32)));
                },
                "DOY" => "dayofyear",
                "HOUR" | "H" | "HOURS" | "HR" | "HRS" => "hour",
                "MINUTE" | "M" | "MIN" | "MINS" | "MINUTES" => "minute",
                _ => return Ok(None),
            };
            (part, x)
        },
        ("make_date", [year, month, day]) => {
            let args = DatetimeArgs::new(
                ctx.scalar(year)?.strict_cast(DataType::Int32),
                ctx.scalar(month)?.strict_cast(DataType::Int8),
                ctx.scalar(day)?.strict_cast(DataType::Int8),
            );
            return Ok(Some(datetime(args).dt().date()));
        },
        ("datediff" | "date_diff", [end, start]) => return Ok(Some(days(end)? - days(start)?)),
        ("date_add" | "dateadd", [x, n]) => {
            let n = ctx.scalar(n)?.strict_cast(DataType::Int32);
            return Ok(Some((days(x)? + n).strict_cast(DataType::Date)));
        },
        ("date_sub", [x, n]) => {
            let n = ctx.scalar(n)?.strict_cast(DataType::Int32);
            return Ok(Some((days(x)? - n).strict_cast(DataType::Date)));
        },
        ("date_from_unix_date", [x]) => {
            return Ok(Some(
                ctx.scalar(x)?
                    .strict_cast(DataType::Int32)
                    .strict_cast(DataType::Date),
            ));
        },
        ("unix_date", [x]) => return Ok(Some(days(x)?)),
        ("timestamp_micros", [x]) => return Ok(Some(ctx.scalar(x)?.strict_cast(timestamp))),
        ("timestamp_millis", [x]) => {
            return Ok(Some(
                ctx.scalar(x)?.strict_cast(millis).strict_cast(timestamp),
            ));
        },
        ("unix_micros", [x]) => {
            return Ok(Some(ctx.scalar(x)?.strict_cast(timestamp).to_physical()));
        },
        ("unix_millis", [x]) => {
            return Ok(Some(ctx.scalar(x)?.strict_cast(millis).to_physical()));
        },
        ("unix_seconds", [x]) => {
            let micros = ctx.scalar(x)?.strict_cast(timestamp).to_physical();
            return Ok(Some(micros.floor_div(lit(1_000_000))));
        },
        ("dayname", [x]) => return Ok(Some(date(x)?.dt().to_string("%a"))),
        ("monthname", [x]) => return Ok(Some(date(x)?.dt().to_string("%b"))),
        ("last_day", [x]) => return Ok(Some(date(x)?.dt().month_end())),
        ("trunc", [x, unit]) => return truncate(ctx, x, unit, DataType::Date),
        ("date_trunc", [unit, x]) => return truncate(ctx, x, unit, timestamp),
        ("next_day", [x, day]) => {
            let Expr::Literal(day) = ctx.scalar(day)? else {
                return Ok(None);
            };
            let date = date(x)?;
            if day.is_null() {
                return Ok(Some(lit(NULL).strict_cast(DataType::Date)));
            }
            let Some(day) = day.extract_str() else {
                return Ok(None);
            };
            let target = match day.to_ascii_uppercase().as_str() {
                "MO" | "MON" | "MONDAY" => 1,
                "TU" | "TUE" | "TUESDAY" => 2,
                "WE" | "WED" | "WEDNESDAY" => 3,
                "TH" | "THU" | "THURSDAY" => 4,
                "FR" | "FRI" | "FRIDAY" => 5,
                "SA" | "SAT" | "SATURDAY" => 6,
                "SU" | "SUN" | "SUNDAY" => 7,
                _ => return Ok(None),
            };
            let weekday = date.clone().dt().weekday().strict_cast(DataType::Int32);
            // A matching weekday means the following week, not the input date.
            let offset = (lit(target + 6) - weekday) % lit(7) + lit(1);
            return Ok(Some(
                (date.to_physical() + offset).strict_cast(DataType::Date),
            ));
        },
        (name, [x]) => (name, x),
        _ => return Ok(None),
    };

    let time = || -> PolarsResult<_> { Ok(ctx.scalar(x)?.strict_cast(timestamp).dt()) };
    let part = match part {
        "year" => date(x)?.dt().year(),
        "quarter" => date(x)?.dt().quarter(),
        "month" => date(x)?.dt().month(),
        "weekofyear" => date(x)?.dt().week(),
        "day" | "dayofmonth" => date(x)?.dt().day(),
        "dayofyear" => date(x)?.dt().ordinal_day(),
        "dayofweek" => date(x)?.dt().weekday() % lit(7) + lit(1),
        "weekday" => date(x)?.dt().weekday() - lit(1),
        "hour" => time()?.hour(),
        "minute" => time()?.minute(),
        "second" => time()?.second(),
        _ => return Ok(None),
    };
    Ok(Some(part.strict_cast(DataType::Int32)))
}

fn truncate(
    ctx: &ExprContext,
    x: &Expression,
    unit: &Expression,
    dtype: DataType,
) -> PolarsResult<Option<Expr>> {
    let Expr::Literal(unit) = ctx.scalar(unit)? else {
        return Ok(None);
    };
    let x = ctx.scalar(x)?;
    let timestamp = dtype != DataType::Date;
    let every = match unit.extract_str().map(str::to_ascii_uppercase).as_deref() {
        Some("YEAR" | "YYYY" | "YY") => "1y",
        Some("QUARTER") => "1q",
        Some("MONTH" | "MON" | "MM") => "1mo",
        Some("WEEK") => "1w",
        Some("DAY" | "DD") if timestamp => "1d",
        Some("HOUR") if timestamp => "1h",
        Some("MINUTE") if timestamp => "1m",
        Some("SECOND") if timestamp => "1s",
        Some("MILLISECOND") if timestamp => "1ms",
        Some("MICROSECOND") if timestamp => return Ok(Some(x.strict_cast(dtype))),
        _ => return Ok(Some(lit(NULL).strict_cast(dtype))),
    };
    Ok(Some(x.strict_cast(dtype).dt().truncate(lit(every))))
}
