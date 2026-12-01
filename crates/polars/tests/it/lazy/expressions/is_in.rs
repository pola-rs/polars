use polars_plan::prelude::DynLiteralValue;

use super::*;

#[test]
fn test_is_in() -> PolarsResult<()> {
    let df = df![
        "x" => [1, 2, 3],
        "y" => ["a", "b", "c"]
    ]?;
    let s = Series::new("a".into(), ["a", "b"]);

    let out = df
        .lazy()
        .select([col("y").is_in(lit(s), false).alias("isin")])
        .collect()?;
    assert_eq!(
        Vec::from(out.column("isin")?.bool()?),
        &[Some(true), Some(true), Some(false)]
    );
    Ok(())
}

fn dyn_int(v: i128) -> Expr {
    Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(v)))
}

fn dyn_float(v: f64) -> Expr {
    Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Float(v)))
}

#[test]
fn test_is_in_unknown_container_element_31241() -> PolarsResult<()> {
    let empty = DataFrame::empty();

    // Untyped numeric literal needle in a list/array of untyped numeric literals.
    let out = empty
        .clone()
        .lazy()
        .select([
            dyn_int(5)
                .is_in(concat_list([dyn_int(1)])?, false)
                .alias("int_miss"),
            dyn_int(1)
                .is_in(concat_list([dyn_int(1)])?, false)
                .alias("int_hit"),
            dyn_float(5.0)
                .is_in(concat_list([dyn_float(1.0)])?, false)
                .alias("float_miss"),
            dyn_float(1.0)
                .is_in(concat_list([dyn_float(1.0)])?, false)
                .alias("float_hit"),
            concat_list([dyn_int(1)])?
                .list()
                .contains(dyn_int(5), false)
                .alias("list_contains_miss"),
            concat_list([dyn_int(1)])?
                .list()
                .contains(dyn_int(1), false)
                .alias("list_contains_hit"),
            dyn_int(5)
                .is_in(concat_list([dyn_int(10_000_000_000)])?, false)
                .alias("int_i64_list_miss"),
            dyn_int(10_000_000_000)
                .is_in(concat_list([dyn_int(10_000_000_000)])?, false)
                .alias("int_i64_list_hit"),
            dyn_int(10_000_000_000)
                .is_in(concat_list([dyn_int(1)])?, false)
                .alias("int_i64_needle_miss"),
        ])
        .collect()?;
    assert_eq!(Vec::from(out.column("int_miss")?.bool()?), &[Some(false)]);
    assert_eq!(Vec::from(out.column("int_hit")?.bool()?), &[Some(true)]);
    assert_eq!(Vec::from(out.column("float_miss")?.bool()?), &[Some(false)]);
    assert_eq!(Vec::from(out.column("float_hit")?.bool()?), &[Some(true)]);
    assert_eq!(
        Vec::from(out.column("list_contains_miss")?.bool()?),
        &[Some(false)]
    );
    assert_eq!(
        Vec::from(out.column("list_contains_hit")?.bool()?),
        &[Some(true)]
    );
    assert_eq!(
        Vec::from(out.column("int_i64_list_miss")?.bool()?),
        &[Some(false)]
    );
    assert_eq!(
        Vec::from(out.column("int_i64_list_hit")?.bool()?),
        &[Some(true)]
    );
    assert_eq!(
        Vec::from(out.column("int_i64_needle_miss")?.bool()?),
        &[Some(false)]
    );

    // Int64 column needle against a list of untyped int literal (materialized to Int32).
    let df = df!["a" => [Some(1i64), Some(5i64), Some(10_000_000_000i64), None]]?;
    let out = df
        .lazy()
        .select([
            col("a")
                .is_in(concat_list([dyn_int(1)])?, false)
                .alias("is_in"),
            concat_list([dyn_int(1)])?
                .list()
                .contains(col("a"), true)
                .alias("contains"),
        ])
        .collect()?;
    assert_eq!(
        Vec::from(out.column("is_in")?.bool()?),
        &[Some(true), Some(false), Some(false), None]
    );
    assert_eq!(
        Vec::from(out.column("contains")?.bool()?),
        &[Some(true), Some(false), Some(false), Some(false)]
    );

    #[cfg(feature = "dtype-array")]
    {
        let out = empty
            .clone()
            .lazy()
            .select([
                dyn_int(5)
                    .is_in(concat_arr(vec![dyn_int(1)])?, false)
                    .alias("arr_miss"),
                dyn_int(1)
                    .is_in(concat_arr(vec![dyn_int(1)])?, false)
                    .alias("arr_hit"),
                concat_arr(vec![dyn_int(1)])?
                    .arr()
                    .contains(dyn_int(5), false)
                    .alias("arr_contains_miss"),
            ])
            .collect()?;
        assert_eq!(Vec::from(out.column("arr_miss")?.bool()?), &[Some(false)]);
        assert_eq!(Vec::from(out.column("arr_hit")?.bool()?), &[Some(true)]);
        assert_eq!(
            Vec::from(out.column("arr_contains_miss")?.bool()?),
            &[Some(false)]
        );
    }

    Ok(())
}

#[test]
fn test_is_in_null_needle_unknown_container_element_31241() -> PolarsResult<()> {
    // Previously hung indefinitely during type coercion while consuming memory.
    let mut lf = DataFrame::empty().lazy().select([
        lit(NULL)
            .is_in(concat_list([dyn_int(1)])?, false)
            .alias("null_int_list"),
        lit(NULL)
            .is_in(concat_list([dyn_float(1.0)])?, false)
            .alias("null_float_list"),
        concat_list([dyn_int(1)])?
            .list()
            .contains(lit(NULL), true)
            .alias("null_list_contains"),
        lit(NULL)
            .is_in(dyn_int(1), false)
            .alias("null_deprecated_flat"),
    ]);
    let schema = lf.collect_schema()?;
    assert_eq!(schema.get("null_int_list"), Some(&DataType::Boolean));
    assert_eq!(schema.get("null_float_list"), Some(&DataType::Boolean));
    assert_eq!(schema.get("null_list_contains"), Some(&DataType::Boolean));
    assert_eq!(schema.get("null_deprecated_flat"), Some(&DataType::Boolean));

    let out = lf.collect()?;
    assert_eq!(Vec::from(out.column("null_int_list")?.bool()?), &[None]);
    assert_eq!(Vec::from(out.column("null_float_list")?.bool()?), &[None]);
    assert_eq!(
        Vec::from(out.column("null_list_contains")?.bool()?),
        &[Some(false)]
    );
    assert_eq!(
        Vec::from(out.column("null_deprecated_flat")?.bool()?),
        &[None]
    );

    #[cfg(feature = "dtype-array")]
    {
        let mut lf = DataFrame::empty().lazy().select([
            lit(NULL)
                .is_in(concat_arr(vec![dyn_int(1)])?, false)
                .alias("null_arr"),
            concat_arr(vec![dyn_int(1)])?
                .arr()
                .contains(lit(NULL), true)
                .alias("null_arr_contains"),
        ]);
        let schema = lf.collect_schema()?;
        assert_eq!(schema.get("null_arr"), Some(&DataType::Boolean));
        assert_eq!(schema.get("null_arr_contains"), Some(&DataType::Boolean));
        let out = lf.collect()?;
        assert_eq!(Vec::from(out.column("null_arr")?.bool()?), &[None]);
        assert_eq!(
            Vec::from(out.column("null_arr_contains")?.bool()?),
            &[Some(false)]
        );
    }

    Ok(())
}
