use polars_core::prelude::*;
use polars_lazy::prelude::*;
use polars_sql::*;
use polars_utils::pl_path::PlRefPath;

#[test]
#[cfg(feature = "csv")]
fn iss_7437() -> PolarsResult<()> {
    let mut context = SQLContext::new();
    let sql = r#"
        CREATE TABLE foods AS
        SELECT *
        FROM read_csv('../../examples/datasets/foods1.csv')"#;
    context.execute(sql)?.collect()?;

    let df_sql = context
        .execute(
            r#"
            SELECT "category" as category
            FROM foods
            GROUP BY "category"
        "#,
        )?
        .collect()?
        .sort(["category"], SortMultipleOptions::default())?;

    let expected = LazyCsvReader::new(PlRefPath::new("../../examples/datasets/foods1.csv"))
        .finish()?
        .group_by(vec![col("category").alias("category")])
        .agg(vec![])
        .collect()?
        .sort(["category"], Default::default())?;

    assert!(df_sql.equals(&expected));
    Ok(())
}

#[test]
#[cfg(feature = "csv")]
fn iss_7436() {
    let mut context = SQLContext::new();
    let sql = r#"
        CREATE TABLE foods AS
        SELECT *
        FROM read_csv('../../examples/datasets/foods1.csv')"#;
    context.execute(sql).unwrap().collect().unwrap();
    let df_sql = context
        .execute(
            r#"
        SELECT
            "fats_g" AS fats,
            AVG(calories) OVER (PARTITION BY "category") AS avg_calories_by_category
        FROM foods
        LIMIT 5
        "#,
        )
        .unwrap()
        .collect()
        .unwrap();
    let expected = LazyCsvReader::new(PlRefPath::new("../../examples/datasets/foods1.csv"))
        .finish()
        .unwrap()
        .select(&[
            col("fats_g").alias("fats"),
            col("calories")
                .mean()
                .over(vec![col("category")])
                .unwrap()
                .alias("avg_calories_by_category"),
        ])
        .limit(5)
        .collect()
        .unwrap();
    assert!(df_sql.equals(&expected));
}

#[test]
fn iss_7440() {
    let df = df! {
        "a" => [2.0, -2.5]
    }
    .unwrap()
    .lazy();
    let sql = r#"SELECT a, FLOOR(a) AS floor, CEIL(a) AS ceil FROM df"#;
    let mut context = SQLContext::new();
    context.register("df", df.clone());

    let df_sql = context.execute(sql).unwrap().collect().unwrap();

    let df_pl = df
        .select(&[
            col("a"),
            col("a").floor().alias("floor"),
            col("a").ceil().alias("ceil"),
        ])
        .collect()
        .unwrap();
    assert!(df_sql.equals_missing(&df_pl));
}

#[test]
#[cfg(feature = "csv")]
fn iss_8395() -> PolarsResult<()> {
    let mut context = SQLContext::new();
    let sql = r#"
    with foods as (
        SELECT *
        FROM read_csv('../../examples/datasets/foods1.csv')
    )
    select * from foods where category IN ('vegetables', 'seafood')"#;
    let res = context.execute(sql)?;
    let df = res.collect()?;

    // assert that the df only contains [vegetables, seafood]
    let s = df.column("category")?.unique()?.sort(Default::default())?;
    let expected = Column::new("category".into(), &["seafood", "vegetables"]);
    assert!(s.equals(&expected));
    Ok(())
}

#[test]
fn iss_8419() {
    let df = df! {
      "Year"=> [2018, 2018, 2019, 2019, 2020, 2020],
      "Country"=> ["US", "UK", "US", "UK", "US", "UK"],
      "Sales"=> [1000, 2000, 3000, 4000, 5000, 6000]
    }
    .unwrap()
    .lazy();

    let mut ctx = SQLContext::new();
    ctx.register("df", df);

    let query = r#"
    SELECT
        Year,
        Country,
        Sales,
        SUM(Sales) OVER (ORDER BY Sales DESC) as SalesCumulative
    FROM
        df
    ORDER BY
        SalesCumulative
    "#;

    let df = ctx.execute(query).unwrap().collect().unwrap();
    let expected = df! {
      "Year"   => [2020, 2020, 2019, 2019, 2018, 2018],
      "Country"=> ["UK", "US", "UK", "US", "UK", "US"],
      "Sales"  => [6000, 5000, 4000, 3000, 2000, 1000],
      "SalesCumulative" => [6000, 11000, 15000, 18000, 20000, 21000]
    }
    .unwrap();

    assert!(df.equals(&expected))
}

#[test]
fn iss_23134() -> PolarsResult<()> {
    // Reproduce issue: https://github.com/pola-rs/polars/issues/23134
    // Applying function to a column of group_by results in a list

    // Create test data
    let df = df! {
        "a" => ["a", "a", "b"],
        "b" => [1, 1, 2]
    }?;

    let mut ctx = SQLContext::new();
    ctx.register("test", df.lazy());

    let result1 = ctx
        .execute("SELECT a, b FROM test GROUP BY a, b")?
        .collect()?;

    // This should return 2 rows with distinct (a, b) pairs
    assert_eq!(result1.height(), 2);

    let result2 = ctx
        .execute("SELECT CONCAT(a, ' kek') as c, b FROM test GROUP BY a, b")?
        .collect()?;

    // Check the result structure
    let c_column = result2.column("c")?;

    // BUG: Currently returns List[String] instead of String
    // The issue is that it returns ["a kek", "a kek"] and ["b kek"] instead of "a kek" and "b kek"
    assert_eq!(c_column.dtype(), &DataType::String);

    let result3 = ctx
        .execute("SELECT CONCAT(a, ' kek'), b FROM test GROUP BY a, b")?
        .collect()?;

    // Check the result structure
    let columns: Vec<String> = result3
        .get_column_names()
        .into_iter()
        .map(|s| s.to_string())
        .collect();
    // a and b
    assert_eq!(columns, vec!["a", "b"]);

    Ok(())
}

#[test]
#[cfg(feature = "timezones")]
fn iss_31598_current_timestamp_is_utc() -> PolarsResult<()> {
    use chrono::Utc;

    let before = chrono::Utc::now().timestamp_micros();
    let df = SQLContext::new()
        .execute(
            "SELECT CURRENT_TIMESTAMP AS ct, NOW() AS nw, \
             CAST(CURRENT_TIMESTAMP AS TIMESTAMPTZ) AS ct_tz, LOCALTIMESTAMP AS lt",
        )?
        .collect()?;
    let after = chrono::Utc::now().timestamp_micros();

    let utc_tz = Some(TimeZone::UTC);
    assert_eq!(
        df.schema().get("ct"),
        Some(&DataType::Datetime(TimeUnit::Microseconds, utc_tz.clone()))
    );
    assert_eq!(
        df.schema().get("nw"),
        Some(&DataType::Datetime(TimeUnit::Microseconds, utc_tz.clone()))
    );
    assert_eq!(
        df.schema().get("ct_tz"),
        Some(&DataType::Datetime(TimeUnit::Microseconds, utc_tz))
    );
    assert_eq!(
        df.schema().get("lt"),
        Some(&DataType::Datetime(TimeUnit::Microseconds, None))
    );

    let datetime_us = |name: &str| -> i64 {
        match df.column(name).unwrap().get(0).unwrap() {
            AnyValue::Datetime(v, TimeUnit::Microseconds, _)
            | AnyValue::DatetimeOwned(v, TimeUnit::Microseconds, _) => v,
            other => panic!("expected microseconds datetime for {name}, found {other:?}"),
        }
    };
    let ct = datetime_us("ct");
    let nw = datetime_us("nw");
    let ct_tz = datetime_us("ct_tz");
    assert_eq!(ct, nw);
    assert_eq!(ct, ct_tz);
    assert!((before..=after).contains(&ct));

    Ok(())
}

#[test]
#[cfg(feature = "timezones")]
fn iss_31598_current_timestamp_not_local_wall_clock() -> PolarsResult<()> {
    if std::env::var("ISS_31598_TZ_TEST").as_deref() == Ok("1") {
        return iss_31598_current_timestamp_not_local_wall_clock_inner();
    }

    let exe = std::env::current_exe().map_err(|e| polars_err!(ComputeError: "{e}"))?;
    let output = std::process::Command::new(exe)
        .env("TZ", "Australia/Brisbane")
        .env("ISS_31598_TZ_TEST", "1")
        .arg("iss_31598_current_timestamp_not_local_wall_clock")
        .arg("--exact")
        .output()
        .map_err(|e| polars_err!(ComputeError: "{e}"))?;
    assert!(
        output.status.success(),
        "subprocess failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(())
}

#[cfg(feature = "timezones")]
fn iss_31598_current_timestamp_not_local_wall_clock_inner() -> PolarsResult<()> {
    use chrono::Utc;

    let df = SQLContext::new()
        .execute("SELECT CURRENT_TIMESTAMP AS ct, LOCALTIMESTAMP AS lt")?
        .collect()?;

    let datetime_us = |name: &str| -> i64 {
        match df.column(name).unwrap().get(0).unwrap() {
            AnyValue::Datetime(v, TimeUnit::Microseconds, _)
            | AnyValue::DatetimeOwned(v, TimeUnit::Microseconds, _) => v,
            other => panic!("expected microseconds datetime for {name}, found {other:?}"),
        }
    };
    let ct = datetime_us("ct");
    let lt = datetime_us("lt");
    let utc_now = Utc::now().timestamp_micros();

    let ct_utc_diff = ct.abs_diff(utc_now);
    let lt_utc_diff = lt.abs_diff(utc_now);
    assert!(
        ct_utc_diff < 5_000_000,
        "CURRENT_TIMESTAMP should match UTC now (off by {ct_utc_diff}µs)"
    );
    assert!(
        lt_utc_diff > 3_600_000_000,
        "LOCALTIMESTAMP should be local wall clock, not UTC (off by only {lt_utc_diff}µs from UTC)"
    );
    assert_ne!(
        ct, lt,
        "CURRENT_TIMESTAMP and LOCALTIMESTAMP should differ off UTC"
    );

    Ok(())
}
