#[cfg(feature = "dtype-datetime")]
use polars_core::prelude::TimeZone;
use polars_core::prelude::{DataType, TimeUnit};
#[cfg(any(
    feature = "dtype-date",
    feature = "dtype-datetime",
    feature = "dtype-time"
))]
use polars_defs::time::duration::Duration;
use polars_dtype_spec::{Diagnostic, Operand, invalid, malformed, unsupported, validate_concrete};
use serde_json::{Value, json};

#[cfg(any(feature = "dtype-date", feature = "dtype-datetime"))]
use crate::dsl::DateRangeArgs;
use crate::dsl::{DataTypeExpr, RangeFunction};

pub(super) fn parameters(f: &RangeFunction) -> Value {
    use RangeFunction::*;
    match f {
        IntRange { step, dtype } => json!({"step": step, "dtype": target_parameter(dtype)}),
        IntRanges { dtype } => json!({"dtype": target_parameter(dtype)}),
        LinearSpace { closed } => json!({"closed": format!("{closed:?}")}),
        LinearSpaces {
            closed,
            array_width,
        } => {
            json!({"closed": format!("{closed:?}"), "array_width": array_width})
        },
        #[cfg(feature = "dtype-date")]
        DateRange {
            interval,
            closed,
            arg_type,
        }
        | DateRanges {
            interval,
            closed,
            arg_type,
        } => {
            json!({
                "interval": interval.as_ref().map(interval_parameter),
                "closed": format!("{closed:?}"),
                "arg_type": format!("{arg_type:?}"),
            })
        },
        #[cfg(feature = "dtype-datetime")]
        DatetimeRange {
            interval,
            closed,
            time_unit,
            time_zone,
            arg_type,
        }
        | DatetimeRanges {
            interval,
            closed,
            time_unit,
            time_zone,
            arg_type,
        } => json!({
            "interval": interval.as_ref().map(interval_parameter),
            "closed": format!("{closed:?}"),
            "time_unit": time_unit.map(|u| u.to_ascii()),
            "time_zone": time_zone.as_ref().map(|z| z.as_str()),
            "arg_type": format!("{arg_type:?}"),
        }),
        #[cfg(feature = "dtype-time")]
        TimeRange { interval, closed } | TimeRanges { interval, closed } => {
            json!({"interval": interval_parameter(interval), "closed": format!("{closed:?}")})
        },
    }
}

fn target_parameter(dtype: &DataTypeExpr) -> Value {
    match dtype {
        DataTypeExpr::Literal(dt) => json!(<&'static str>::from(dt)),
        _ => json!({"unavailable": "computed dtype expression"}),
    }
}

#[cfg(any(
    feature = "dtype-date",
    feature = "dtype-datetime",
    feature = "dtype-time"
))]
fn interval_parameter(interval: &Duration) -> Value {
    json!({
        "months": interval.months(), "weeks": interval.weeks(), "days": interval.days(),
        "nanoseconds": interval.nanoseconds(), "negative": interval.negative(),
        "parsed_int": interval.parsed_int,
    })
}

pub(super) fn infer(f: &RangeFunction, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use RangeFunction::*;
    match f {
        IntRange { step, dtype } => {
            check_inputs(inputs, 2)?;
            if *step == 0 {
                return Err(invalid("integer range step must not be zero").at("step"));
            }
            int_element(dtype, inputs)
        },
        IntRanges { dtype } => {
            check_inputs(inputs, 3)?;
            int_element(dtype, inputs).map(list)
        },
        LinearSpace { .. } => {
            check_inputs(inputs, 3)?;
            linear_element(inputs)
        },
        LinearSpaces { array_width, .. } => {
            check_inputs(inputs, if array_width.is_some() { 2 } else { 3 })?;
            let element = linear_element(inputs)?;
            Ok(match array_width {
                Some(width) => DataType::Array(Box::new(element), *width),
                None => list(element),
            })
        },
        #[cfg(feature = "dtype-date")]
        DateRange {
            interval, arg_type, ..
        }
        | DateRanges {
            interval, arg_type, ..
        } => {
            let interval = date_bounds(inputs, interval.as_ref(), *arg_type)?;
            if !interval.is_full_days() {
                return Err(invalid("date range interval must consist of full days").at("interval"));
            }
            Ok(if matches!(f, DateRanges { .. }) {
                list(DataType::Date)
            } else {
                DataType::Date
            })
        },
        #[cfg(feature = "dtype-datetime")]
        DatetimeRange {
            interval,
            arg_type,
            time_unit,
            time_zone,
            ..
        }
        | DatetimeRanges {
            interval,
            arg_type,
            time_unit,
            time_zone,
            ..
        } => {
            let interval = date_bounds(inputs, interval.as_ref(), *arg_type)?;
            let element = datetime_element(inputs, interval, *time_unit, time_zone.as_ref())?;
            Ok(if matches!(f, DatetimeRanges { .. }) {
                list(element)
            } else {
                element
            })
        },
        #[cfg(feature = "dtype-time")]
        TimeRange { interval, .. } | TimeRanges { interval, .. } => {
            check_inputs(inputs, 2)?;
            check_interval(interval)?;
            if interval.months() != 0 || interval.weeks() != 0 || interval.days() != 0 {
                return Err(unsupported("time range calendar intervals").at("interval"));
            }
            for (i, operand) in inputs.iter().enumerate() {
                if !matches!(operand, Operand::Typed(DataType::Time)) {
                    return Err(
                        unsupported("time range requires concrete Time operands").operand(i)
                    );
                }
            }
            Ok(if matches!(f, TimeRanges { .. }) {
                list(DataType::Time)
            } else {
                DataType::Time
            })
        },
    }
}

fn list(element: DataType) -> DataType {
    DataType::List(Box::new(element))
}

fn check_inputs(inputs: &[Operand], arity: usize) -> Result<(), Diagnostic> {
    if inputs.len() != arity {
        return Err(malformed("wrong number of range operands"));
    }
    for (i, input) in inputs.iter().enumerate() {
        if let Operand::Typed(dt) = input {
            validate_concrete(dt).map_err(|e| e.operand(i))?;
        }
    }
    Ok(())
}

fn int_element(dtype: &DataTypeExpr, inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use DataType::*;
    let DataTypeExpr::Literal(dtype) = dtype else {
        return Err(unsupported("integer range needs a concrete output dtype").at("dtype"));
    };
    validate_concrete(dtype).map_err(|e| e.at("dtype"))?;
    let enabled = match dtype {
        Int32 | Int64 | UInt32 | UInt64 => true,
        Int8 => cfg!(feature = "dtype-i8"),
        Int16 => cfg!(feature = "dtype-i16"),
        Int128 => cfg!(feature = "dtype-i128"),
        UInt8 => cfg!(feature = "dtype-u8"),
        UInt16 => cfg!(feature = "dtype-u16"),
        UInt128 => cfg!(feature = "dtype-u128"),
        _ => return Err(invalid("integer range output dtype must be integral").at("dtype")),
    };
    if !enabled {
        return Err(unsupported("integer range output dtype feature is disabled").at("dtype"));
    }
    for (i, operand) in inputs.iter().enumerate() {
        if matches!(operand, Operand::Typed(dt) if !dt.is_numeric() && !dt.is_null()) {
            return Err(invalid("integer range operand must be numeric").operand(i));
        }
    }
    Ok(dtype.clone())
}

fn linear_element(inputs: &[Operand]) -> Result<DataType, Diagnostic> {
    use DataType::*;

    if let Some(Operand::Typed(dt)) = inputs.get(2) {
        if !dt.is_integer() {
            return Err(unsupported("linear spacing does not model sample-count casts").operand(2));
        }
    }
    if let [Operand::Typed(start), Operand::Typed(end), ..] = inputs {
        if start.is_temporal() && end.is_temporal() && start == end {
            return match start {
                Date if cfg!(feature = "dtype-datetime") => {
                    Ok(Datetime(TimeUnit::Microseconds, None))
                },
                Date => Err(unsupported("Date linear spacing needs dtype-datetime")),
                _ => Ok(start.clone()),
            };
        }
        if matches!((start, end), (Float32, Float32)) {
            return Ok(Float32);
        }
    }
    for (i, operand) in inputs[..2].iter().enumerate() {
        if let Operand::Typed(dt) = operand {
            if dt == &Float16 {
                return Err(unsupported("Float16 linear spacing execution dtype").operand(i));
            }
            if !dt.is_primitive_numeric() {
                if dt.is_temporal() {
                    return Err(invalid("linear spacing requires identical temporal bounds"));
                }
                return Err(invalid(
                    "linear spacing bounds must be primitive numeric or matching temporal",
                )
                .operand(i));
            }
        }
    }
    Ok(Float64)
}

#[cfg(any(
    feature = "dtype-date",
    feature = "dtype-datetime",
    feature = "dtype-time"
))]
fn check_interval(interval: &Duration) -> Result<(), Diagnostic> {
    if interval.is_zero() || interval.negative() || interval.parsed_int {
        return Err(unsupported("range requires a positive temporal interval").at("interval"));
    }
    Ok(())
}

#[cfg(any(feature = "dtype-date", feature = "dtype-datetime"))]
fn date_bounds<'a>(
    inputs: &[Operand],
    interval: Option<&'a Duration>,
    mode: DateRangeArgs,
) -> Result<&'a Duration, Diagnostic> {
    use DateRangeArgs::*;
    let (arity, has_interval) = match mode {
        StartEndInterval | StartIntervalSamples | EndIntervalSamples => (2, true),
        StartEndSamples => (3, false),
    };
    check_inputs(inputs, arity)?;
    if has_interval != interval.is_some() {
        return Err(
            malformed("interval presence disagrees with range argument mode").at("interval"),
        );
    }
    if mode != StartEndInterval {
        return Err(unsupported(
            "sample-based date and datetime ranges are not implemented",
        ));
    }
    let interval = interval.ok_or_else(|| malformed("missing range interval"))?;
    check_interval(interval)?;
    for (i, operand) in inputs.iter().enumerate() {
        if !matches!(
            operand,
            Operand::Typed(DataType::Date | DataType::Datetime(..))
        ) {
            return Err(invalid("range bound must be Date or Datetime").operand(i));
        }
    }
    Ok(interval)
}

#[cfg(feature = "dtype-datetime")]
fn datetime_element(
    inputs: &[Operand],
    interval: &Duration,
    time_unit: Option<TimeUnit>,
    time_zone: Option<&TimeZone>,
) -> Result<DataType, Diagnostic> {
    let metadata = |operand: &Operand| match operand {
        Operand::Typed(DataType::Datetime(unit, zone)) => Some((*unit, zone.clone())),
        _ => None,
    };
    let inferred = match (metadata(&inputs[0]), metadata(&inputs[1])) {
        (Some((left, left_zone)), Some((right, right_zone))) => {
            if left_zone != right_zone {
                return Err(unsupported(
                    "datetime range bounds have distinct time zones",
                ));
            }
            Some((polars_core::utils::get_time_units(&left, &right), left_zone))
        },
        (left, right) => left.or(right),
    };
    let (unit, zone) = inferred.unwrap_or_else(|| {
        let unit = if interval.nanoseconds() % 1_000 != 0 {
            TimeUnit::Nanoseconds
        } else {
            TimeUnit::Microseconds
        };
        (unit, None)
    });
    let unit = time_unit.unwrap_or(unit);
    let zone = time_zone.cloned().or(zone);
    if zone.is_some() && !cfg!(feature = "timezones") {
        return Err(unsupported("datetime range time zone needs timezones"));
    }
    let ticks = match unit {
        TimeUnit::Milliseconds => 1_000_000,
        TimeUnit::Microseconds => 1_000,
        TimeUnit::Nanoseconds => 1,
    };
    if interval.months() == 0
        && interval.weeks() == 0
        && interval.days() == 0
        && interval.nanoseconds() < ticks
    {
        return Err(
            unsupported("interval can round to zero for the result time unit").at("interval"),
        );
    }
    Ok(DataType::Datetime(unit, zone))
}
