use polars_core::prelude::{DataType, TimeUnit, TimeZone};
use polars_defs::time::date_diff::DateDiffUnit;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported, validate_concrete};
use serde_json::{Value, json};

use crate::dsl::TemporalFunction;

pub(super) fn parameters(f: &TemporalFunction) -> Value {
    use TemporalFunction::*;
    match f {
        TimeStamp(unit) | CastTimeUnit(unit) | Combine(unit) => {
            json!({"time_unit": unit.to_ascii()})
        },
        #[cfg(feature = "dtype-duration")]
        Duration(unit) => json!({"time_unit": unit.to_ascii()}),
        #[cfg(feature = "dtype-duration")]
        TotalDays { fractional }
        | TotalHours { fractional }
        | TotalMinutes { fractional }
        | TotalSeconds { fractional }
        | TotalMilliseconds { fractional }
        | TotalMicroseconds { fractional }
        | TotalNanoseconds { fractional } => json!({"fractional": fractional}),
        ToString(format) => json!({"format": format}),
        #[cfg(feature = "timezones")]
        ConvertTimeZone(zone) => json!({"time_zone": zone.as_str()}),
        #[cfg(feature = "timezones")]
        ReplaceTimeZone(zone, non_existent) => json!({
            "time_zone": zone.as_ref().map(|z| z.as_str()),
            "non_existent": <&'static str>::from(*non_existent),
        }),
        DatetimeFunction {
            time_unit,
            time_zone,
        } => json!({
            "time_unit": time_unit.to_ascii(),
            "time_zone": time_zone.as_ref().map(|z| z.as_str()),
        }),
        DateDiff(unit) => json!({"unit": <&'static str>::from(*unit)}),
        #[cfg(feature = "offset_by")]
        OffsetBy => json!({}),
        #[cfg(feature = "month_start")]
        MonthStart => json!({}),
        #[cfg(feature = "month_end")]
        MonthEnd => json!({}),
        #[cfg(feature = "timezones")]
        BaseUtcOffset | DSTOffset => json!({}),
        Millennium | Century | Year | IsLeapYear | IsoYear | Quarter | Month | DaysInMonth
        | Week | WeekDay | Day | OrdinalDay | Time | Date | Hour | Minute | Second
        | Millisecond | Microsecond | Nanosecond | Truncate | Round | Replace => json!({}),
    }
}

pub(super) fn infer(f: &TemporalFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use TemporalFunction as T;
    let arity = match f {
        #[cfg(feature = "dtype-duration")]
        T::Duration(_) => 8,
        T::DatetimeFunction { .. } => 8,
        T::Replace => 9,
        #[cfg(feature = "offset_by")]
        T::OffsetBy => 2,
        #[cfg(feature = "timezones")]
        T::ReplaceTimeZone(..) => 2,
        T::Truncate | T::Round | T::Combine(_) | T::DateDiff(_) => 2,
        #[cfg(feature = "month_start")]
        T::MonthStart => 1,
        #[cfg(feature = "month_end")]
        T::MonthEnd => 1,
        #[cfg(feature = "timezones")]
        T::BaseUtcOffset | T::DSTOffset | T::ConvertTimeZone(_) => 1,
        #[cfg(feature = "dtype-duration")]
        T::TotalDays { .. }
        | T::TotalHours { .. }
        | T::TotalMinutes { .. }
        | T::TotalSeconds { .. }
        | T::TotalMilliseconds { .. }
        | T::TotalMicroseconds { .. }
        | T::TotalNanoseconds { .. } => 1,
        T::Millennium
        | T::Century
        | T::Year
        | T::IsLeapYear
        | T::IsoYear
        | T::Quarter
        | T::Month
        | T::DaysInMonth
        | T::Week
        | T::WeekDay
        | T::Day
        | T::OrdinalDay
        | T::Time
        | T::Date
        | T::Hour
        | T::Minute
        | T::Second
        | T::Millisecond
        | T::Microsecond
        | T::Nanosecond
        | T::ToString(_)
        | T::CastTimeUnit(_)
        | T::TimeStamp(_) => 1,
    };
    if inputs.len() != arity {
        return Err(malformed("wrong number of temporal operands"));
    }

    use DataType::*;
    use Operand::IntLiteral;
    // Dynamic integers stay exact for cast slots but are never temporal or strings.
    let dtype = |i: usize| match &inputs[i] {
        Operand::Typed(dt) => dt,
        IntLiteral(_) => &Int128,
    };
    let receiver = dtype(0);
    let calendar = matches!(receiver, Date | Datetime(..));
    let clock = matches!(receiver, Time | Datetime(..));
    let require = |ok, reason| ok_or_invalid(ok, 0, reason);
    let require_calendar = || require(calendar, "expected Date or Datetime");
    let require_clock = || require(clock, "expected Time or Datetime");
    match f {
        T::Millennium | T::Century | T::Year | T::IsoYear => {
            require_calendar()?;
            Ok(Int32)
        },
        T::IsLeapYear => {
            require_calendar()?;
            Ok(Boolean)
        },
        T::OrdinalDay => {
            require_calendar()?;
            Ok(Int16)
        },
        T::Quarter | T::Month | T::DaysInMonth | T::Week | T::WeekDay | T::Day => {
            require_calendar()?;
            Ok(Int8)
        },
        T::Hour | T::Minute | T::Second => {
            require_clock()?;
            Ok(Int8)
        },
        T::Millisecond | T::Microsecond | T::Nanosecond => {
            require_clock()?;
            Ok(Int32)
        },
        T::Time => {
            require_clock()?;
            Ok(Time)
        },
        T::Date => {
            require_calendar()?;
            Ok(Date)
        },
        #[cfg(feature = "dtype-duration")]
        T::Duration(unit) => {
            for (i, operand) in inputs.iter().enumerate() {
                if let IntLiteral(v) = operand
                    && i64::try_from(*v).is_err()
                {
                    return Err(invalid("duration component does not fit Int64").operand(i));
                }
                let dt = dtype(i);
                ok_or_invalid(
                    dt.is_integer() || dt.is_float() || dt == &Null,
                    i,
                    "expected integer, float or Null duration component",
                )?;
            }
            Ok(Duration(*unit))
        },
        #[cfg(feature = "dtype-duration")]
        T::TotalDays { fractional }
        | T::TotalHours { fractional }
        | T::TotalMinutes { fractional }
        | T::TotalSeconds { fractional }
        | T::TotalMilliseconds { fractional }
        | T::TotalMicroseconds { fractional }
        | T::TotalNanoseconds { fractional } => {
            require(matches!(receiver, Duration(_)), "expected Duration")?;
            Ok(if *fractional { Float64 } else { Int64 })
        },
        T::ToString(format) => {
            match receiver {
                Duration(_) if !matches!(format.as_str(), "iso" | "iso:strict" | "polars") => {
                    return Err(
                        invalid("expected iso, iso:strict or polars for Duration").at("format")
                    );
                },
                Date | Time | Datetime(..) if format == "polars" => {
                    return Err(invalid("polars format is only for Duration").at("format"));
                },
                Date | Time | Datetime(..) if format.contains('%') => {
                    return Err(unsupported("custom strftime directives").at("format"));
                },
                Date | Time | Datetime(..) | Duration(_) => {},
                _ => return Err(invalid("expected temporal dtype").operand(0)),
            }
            Ok(String)
        },
        T::CastTimeUnit(unit) => match receiver {
            Datetime(_, zone) => Ok(Datetime(*unit, zone.clone())),
            #[cfg(feature = "dtype-duration")]
            Duration(_) => Ok(Duration(*unit)),
            _ => Err(invalid("expected Datetime or Duration").operand(0)),
        },
        #[cfg(feature = "timezones")]
        T::ConvertTimeZone(zone) => {
            let Datetime(unit, _) = receiver else {
                return Err(invalid("expected Datetime").operand(0));
            };
            datetime(*unit, Some(zone))
        },
        T::TimeStamp(_) => match receiver {
            Date | Datetime(..) | Null => Ok(Int64),
            Time | Duration(_) => Err(invalid("expected Date or Datetime").operand(0)),
            _ => Err(unsupported("timestamp through an implicit non-temporal cast").operand(0)),
        },
        T::Truncate | T::Round => {
            require_calendar()?;
            ok_or_invalid(dtype(1) == &String, 1, "expected String interval")?;
            Ok(receiver.clone())
        },
        #[cfg(feature = "offset_by")]
        T::OffsetBy => {
            require_calendar()?;
            ok_or_invalid(dtype(1) == &String, 1, "expected String interval")?;
            Ok(receiver.clone())
        },
        #[cfg(feature = "month_start")]
        T::MonthStart => {
            require_calendar()?;
            Ok(receiver.clone())
        },
        #[cfg(feature = "month_end")]
        T::MonthEnd => {
            require_calendar()?;
            Ok(receiver.clone())
        },
        #[cfg(feature = "timezones")]
        T::BaseUtcOffset | T::DSTOffset => {
            require(
                matches!(receiver, Datetime(_, Some(_))),
                "expected zoned Datetime",
            )?;
            Ok(Duration(TimeUnit::Milliseconds))
        },
        T::Replace => {
            require_calendar()?;
            // Date never casts or reads the clock components or ambiguity.
            let end = if clock { 8 } else { 4 };
            for (i, operand) in inputs.iter().enumerate().take(end).skip(1) {
                component(operand, i, i == 1 || i == 7, true)?;
            }
            if clock {
                ambiguity(dtype(8), 8)?;
            }
            Ok(receiver.clone())
        },
        #[cfg(feature = "timezones")]
        T::ReplaceTimeZone(zone, _) => {
            let Datetime(unit, _) = receiver else {
                return Err(invalid("expected Datetime").operand(0));
            };
            ok_or_invalid(dtype(1) == &String, 1, "expected String ambiguity policy")?;
            datetime(*unit, zone.as_ref())
        },
        T::Combine(unit) => {
            let zone = match receiver {
                Date => None,
                Datetime(_, zone) => zone.as_ref(),
                _ => return Err(invalid("expected Date or Datetime").operand(0)),
            };
            if !matches!(dtype(1), Time | Duration(_) | Null) {
                return Err(unsupported("combine through an implicit cast to Duration").operand(1));
            }
            datetime(*unit, zone)
        },
        T::DatetimeFunction {
            time_unit,
            time_zone,
        } => {
            for (i, operand) in inputs.iter().enumerate().take(7) {
                component(operand, i, i == 0 || i == 6, false)?;
            }
            ambiguity(dtype(7), 7)?;
            datetime(*time_unit, time_zone.as_ref())
        },
        T::DateDiff(unit) => date_diff(receiver, dtype(1), *unit),
    }
}

fn ok_or_invalid(ok: bool, index: usize, reason: &'static str) -> Result<(), Diagnostic> {
    if ok {
        Ok(())
    } else {
        Err(invalid(reason).operand(index))
    }
}

fn datetime(unit: TimeUnit, zone: Option<&TimeZone>) -> Result<DataType, Diagnostic> {
    if zone.is_some() && !cfg!(feature = "timezones") {
        return Err(unsupported("named zones require timezones").at("time_zone"));
    }
    let dtype = DataType::Datetime(unit, zone.cloned());
    validate_concrete(&dtype).map_err(|e| e.at("time_zone"))?;
    Ok(dtype)
}

fn component(operand: &Operand, index: usize, wide: bool, strict: bool) -> Result<(), Diagnostic> {
    match operand {
        Operand::Typed(dt) if dt.is_integer() || dt == &DataType::Null => Ok(()),
        Operand::Typed(_) => {
            Err(unsupported("implicit cast of non-integer component").operand(index))
        },
        Operand::IntLiteral(value) => {
            let fits = if wide {
                i32::try_from(*value).is_ok()
            } else {
                i8::try_from(*value).is_ok()
            };
            if fits {
                Ok(())
            } else if strict {
                Err(invalid("replacement component exceeds its integer width").operand(index))
            } else {
                Err(
                    unsupported("out-of-range component under non-strict constructor cast")
                        .operand(index),
                )
            }
        },
    }
}

fn ambiguity(dtype: &DataType, index: usize) -> Result<(), Diagnostic> {
    if matches!(dtype, DataType::String | DataType::Null) {
        Ok(())
    } else {
        Err(unsupported("implicit cast of ambiguity policy to String").operand(index))
    }
}

fn date_diff(start: &DataType, end: &DataType, unit: DateDiffUnit) -> Result<DataType, Diagnostic> {
    use DataType::*;
    for (i, dt) in [start, end].into_iter().enumerate() {
        ok_or_invalid(
            matches!(dt, Null | Date | Datetime(..) | Time),
            i,
            "expected Date, Datetime, Time or Null",
        )?;
    }
    match (start, end) {
        (Time, Time | Null) | (Null, Time) if unit.nanoseconds().is_none() => {
            Err(invalid("date_diff with a calendar unit cannot use Time"))
        },
        (Time, Date | Datetime(..)) | (Date | Datetime(..), Time) => Err(invalid(
            "Time has no common temporal dtype with Date or Datetime",
        )),
        (Datetime(_, left), Datetime(_, right)) if left != right => {
            Err(invalid("date_diff requires matching Datetime time zones"))
        },
        _ => Ok(Int64),
    }
}
