use super::*;

#[test]
#[cfg(feature = "dtype-datetime")]
#[cfg_attr(miri, ignore)]
fn test_datelike_join() -> PolarsResult<()> {
    let s = Column::new("foo".into(), &[1, 2, 3]);
    let mut s1 = s.cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))?;
    s1.rename("bar".into());

    let df = DataFrame::new_infer_height(vec![s, s1])?;

    let out = df.left_join(&df.clone(), ["bar"], ["bar"])?;
    assert!(matches!(
        out.column("bar")?.dtype(),
        DataType::Datetime(TimeUnit::Nanoseconds, None)
    ));

    let out = df.inner_join(&df.clone(), ["bar"], ["bar"])?;
    assert!(matches!(
        out.column("bar")?.dtype(),
        DataType::Datetime(TimeUnit::Nanoseconds, None)
    ));

    let out = df.full_join(&df.clone(), ["bar"], ["bar"])?;
    assert!(matches!(
        out.column("bar")?.dtype(),
        DataType::Datetime(TimeUnit::Nanoseconds, None)
    ));
    Ok(())
}

#[test]
#[cfg(all(feature = "dtype-datetime", feature = "dtype-duration"))]
fn test_datelike_methods() -> PolarsResult<()> {
    let s = Series::new("foo".into(), &[1, 2, 3]);
    let s = s.cast(&DataType::Datetime(TimeUnit::Nanoseconds, None))?;

    let out = s.subtract(&s)?;
    assert!(matches!(
        out.dtype(),
        DataType::Duration(TimeUnit::Nanoseconds)
    ));

    let mut a = s.clone();
    a.append(&s).unwrap();
    assert_eq!(a.len(), 6);

    Ok(())
}

#[test]
#[cfg(all(feature = "dtype-datetime", feature = "dtype-duration"))]
fn test_arithmetic_dispatch() {
    let s = Int64Chunked::new("".into(), &[1, 2, 3])
        .into_datetime(TimeUnit::Nanoseconds, None)
        .into_series();

    // check if we don't panic.
    let out = &s * 100;
    assert_eq!(
        out.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, None)
    );
    let out = &s / 100;
    assert_eq!(
        out.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, None)
    );
    let out = &s + 100;
    assert_eq!(
        out.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, None)
    );
    let out = &s - 100;
    assert_eq!(
        out.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, None)
    );
    let out = &s % 100;
    assert_eq!(
        out.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, None)
    );

    let out = 100.mul(&s);
    assert_eq!(
        out.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, None)
    );
    let out = 100.div(&s);
    assert_eq!(
        out.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, None)
    );
    let out = 100.sub(&s);
    assert_eq!(
        out.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, None)
    );
    let out = 100.add(&s);
    assert_eq!(
        out.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, None)
    );
    let out = 100.rem(&s);
    assert_eq!(
        out.dtype(),
        &DataType::Datetime(TimeUnit::Nanoseconds, None)
    );
}

#[test]
#[cfg(feature = "dtype-duration")]
fn test_duration() -> PolarsResult<()> {
    let a = Int64Chunked::new("".into(), &[1, 2, 3])
        .into_datetime(TimeUnit::Nanoseconds, None)
        .into_series();
    let b = Int64Chunked::new("".into(), &[2, 3, 4])
        .into_datetime(TimeUnit::Nanoseconds, None)
        .into_series();
    let c = Int64Chunked::new("".into(), &[1, 1, 1])
        .into_duration(TimeUnit::Nanoseconds)
        .into_series();
    assert_eq!(
        *b.subtract(&a)?.dtype(),
        DataType::Duration(TimeUnit::Nanoseconds)
    );
    assert_eq!(
        *a.add_to(&c)?.dtype(),
        DataType::Datetime(TimeUnit::Nanoseconds, None)
    );
    assert_eq!(
        b.subtract(&a)?,
        Int64Chunked::full("".into(), 1, a.len())
            .into_duration(TimeUnit::Nanoseconds)
            .into_series()
    );
    Ok(())
}

#[test]
#[cfg(feature = "dtype-duration")]
fn test_duration_date_arithmetic() -> PolarsResult<()> {
    let date1 = Int32Chunked::new("".into(), &[1, 1, 1])
        .into_date()
        .into_series();
    let date2 = Int32Chunked::new("".into(), &[2, 3, 4])
        .into_date()
        .into_series();

    let diff_ms = &date2 - &date1;
    let diff_ms = diff_ms?;
    let diff_us = diff_ms
        .cast(&DataType::Duration(TimeUnit::Microseconds))
        .unwrap();
    let diff_ns = diff_ms
        .cast(&DataType::Duration(TimeUnit::Nanoseconds))
        .unwrap();

    // `+` is commutative for date and duration
    assert_series_eq(&(&diff_ms + &date1)?, &(&date1 + &diff_ms)?);
    assert_series_eq(&(&diff_us + &date1)?, &(&date1 + &diff_us)?);
    assert_series_eq(&(&diff_ns + &date1)?, &(&date1 + &diff_ns)?);

    // `+` is correct date and duration
    assert_series_eq(&(&diff_ms + &date1)?, &date2);
    assert_series_eq(&(&diff_us + &date1)?, &date2);
    assert_series_eq(&(&diff_ns + &date1)?, &date2);

    Ok(())
}

fn assert_series_eq(s1: &Series, s2: &Series) {
    assert!(s1.equals(s2))
}

#[test]
#[cfg(all(
    feature = "dtype-date",
    feature = "dtype-datetime",
    feature = "dtype-duration",
    feature = "dtype-time"
))]
fn test_any_value_temporal_casts() {
    use TimeUnit::*;

    // datetimes round down (1969-12-31 12:00:00), durations round towards zero
    let dt = AnyValue::Datetime(-43_200_000_000, Microseconds, None);
    assert_eq!(dt.strict_cast(&DataType::Date), Some(AnyValue::Date(-1)));
    assert_eq!(
        dt.strict_cast(&DataType::Time),
        Some(AnyValue::Time(43_200_000_000_000))
    );
    assert_eq!(
        AnyValue::Datetime(-1, Nanoseconds, None)
            .strict_cast(&DataType::Datetime(Microseconds, None)),
        Some(AnyValue::Datetime(-1, Microseconds, None))
    );
    assert_eq!(
        AnyValue::Duration(-1, Nanoseconds).strict_cast(&DataType::Duration(Microseconds)),
        Some(AnyValue::Duration(0, Microseconds))
    );

    // values that overflow the target time unit cannot be cast
    let too_big = i64::MAX / 1_000 + 1;
    let ns = DataType::Datetime(Nanoseconds, None);
    assert_eq!(
        AnyValue::Datetime(too_big, Microseconds, None).strict_cast(&ns),
        None
    );
    assert_eq!(AnyValue::Date(i32::MAX).strict_cast(&ns), None);
    assert_eq!(
        AnyValue::Duration(too_big, Microseconds).strict_cast(&DataType::Duration(Nanoseconds)),
        None
    );
}

#[test]
#[cfg(all(feature = "dtype-datetime", feature = "dtype-map"))]
fn test_series_from_any_values_finest_map_time_units() -> PolarsResult<()> {
    use TimeUnit::*;

    let map = |tu: TimeUnit, value: i64| -> PolarsResult<AnyValue<'static>> {
        let keys = Series::new("key".into(), ["a"]);
        let values = Series::new("value".into(), [value]).cast(&DataType::Datetime(tu, None))?;
        Ok(AnyValue::Map(pack_map_entries(&keys, &values)))
    };
    let dtype = DataType::Map(
        Box::new(DataType::String),
        Box::new(DataType::Datetime(Nanoseconds, None)),
    );
    let expected = Series::from_any_values_and_dtype(
        "x".into(),
        &[map(Nanoseconds, 1_000_000)?, map(Nanoseconds, 1)?],
        &dtype,
        true,
    )?;

    // as for lists, mixed-unit map values adopt the finest time unit
    for strict in [true, false] {
        let values = [map(Milliseconds, 1)?, map(Nanoseconds, 1)?];
        let s = Series::from_any_values("x".into(), &values, strict)?;
        assert_eq!(s.dtype(), &dtype);
        assert_series_eq(&s, &expected);
    }
    Ok(())
}

#[test]
#[cfg(all(
    feature = "dtype-datetime",
    feature = "dtype-struct",
    feature = "dtype-array"
))]
fn test_any_value_cast_time_units_like_array_field_with_list_target() -> PolarsResult<()> {
    // an array value adopts the time unit of a list target, as its field dtype does
    let us = DataType::Datetime(TimeUnit::Microseconds, None);
    let ns = DataType::Datetime(TimeUnit::Nanoseconds, None);
    let values = Series::new(PlSmallStr::EMPTY, [1i64]).cast(&us)?;
    let field = Field::new("x".into(), DataType::Array(Box::new(us), 1));
    let fields = Arc::new(Schema::from_iter([field]));
    let av = AnyValue::StructOwned(Box::new((vec![AnyValue::Array(values, 1)], fields)));

    let target =
        DataType::new_struct([Field::new("x".into(), DataType::List(Box::new(ns.clone())))]);
    let AnyValue::StructOwned(payload) = av.cast_time_units_like(&target, true)? else {
        panic!("expected a struct value");
    };
    let (values, fields) = *payload;
    assert_eq!(
        fields.get("x"),
        Some(&DataType::Array(Box::new(ns.clone()), 1))
    );
    let AnyValue::Array(s, 1) = &values[0] else {
        panic!("expected an array value");
    };
    assert_eq!(s.dtype(), &ns);
    assert_eq!(s.cast(&DataType::Int64)?.i64()?.get(0), Some(1_000));
    Ok(())
}
