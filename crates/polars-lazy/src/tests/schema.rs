use super::*;

#[test]
fn test_schema_update_after_projection_pd() -> PolarsResult<()> {
    let df = df![
        "a" => [1],
        "b" => [1],
        "c" => [1],
    ]?;

    let q = df
        .lazy()
        .with_column(col("a").implode(true))
        .explode(
            by_name(["a"], true, false),
            ExplodeOptions {
                empty_as_null: true,
                keep_nulls: true,
            },
        )
        .select([cols(["a", "b"]).as_expr()]);

    // run optimizations
    // Get the explode node
    let IRPlan {
        lp_top,
        lp_arena,
        expr_arena: _,
    } = q.to_alp_optimized()?;

    // assert the schema has been corrected with the projection pushdown run
    let lp = lp_arena.get(lp_top);
    assert!(matches!(
        lp,
        IR::MapFunction {
            function: FunctionIR::Explode { .. },
            ..
        }
    ));

    let schema = lp.schema(&lp_arena).into_owned();
    let mut expected = Schema::default();
    expected.with_column("a".into(), DataType::Int32);
    expected.with_column("b".into(), DataType::Int32);
    assert_eq!(schema.as_ref(), &expected);

    Ok(())
}

#[cfg(all(feature = "dtype-struct", feature = "semi_anti_join"))]
#[test]
fn test_struct_cmp_scalar_consistent_on_empty_anti_join_31789() -> PolarsResult<()> {
    let t0 = df!["c0" => [1i64]]?;
    let s = cum_sum_horizontal([lit(1i64), col("c0")])?;
    let predicates = [
        (
            "dyn_int",
            s.clone()
                .neq(Expr::Literal(LiteralValue::Dyn(DynLiteralValue::Int(0)))),
        ),
        ("i64_lit", s.clone().neq(lit(0i64))),
        ("i64_col", s.clone().neq(col("c0"))),
    ];

    let eager_opts = OptFlags::EAGER | OptFlags::SIMPLIFY_EXPR;
    let empty_anti = t0
        .clone()
        .lazy()
        .with_optimizations(eager_opts)
        .join(
            t0.clone().lazy(),
            [col("c0")],
            [col("c0")],
            JoinArgs::new(JoinType::Anti),
        )?
        .collect()?;
    assert_eq!(empty_anti.height(), 0);

    fn root_err(mut err: &PolarsError) -> &PolarsError {
        loop {
            match err {
                PolarsError::Context { error, .. } | PolarsError::ExprContext { error, .. } => {
                    err = error;
                },
                _ => return err,
            }
        }
    }

    for (name, predicate) in predicates {
        let eager_err = empty_anti
            .clone()
            .lazy()
            .with_optimizations(eager_opts)
            .filter(predicate.clone())
            .collect()
            .expect_err(&format!(
                "expected SchemaMismatch for {name} on eager empty anti-join"
            ));
        assert!(
            matches!(root_err(&eager_err), PolarsError::SchemaMismatch(_)),
            "expected SchemaMismatch for {name} in eager mode, got: {eager_err:?}"
        );

        let lazy_err = t0
            .clone()
            .lazy()
            .join(
                t0.clone().lazy(),
                [col("c0")],
                [col("c0")],
                JoinArgs::new(JoinType::Anti),
            )?
            .filter(predicate)
            .collect()
            .expect_err(&format!("expected SchemaMismatch for {name} in lazy mode"));
        assert!(
            matches!(root_err(&lazy_err), PolarsError::SchemaMismatch(_)),
            "expected SchemaMismatch for {name} in lazy mode, got: {lazy_err:?}"
        );
    }

    // Valid struct-to-struct comparisons, struct-to-null, and struct arithmetic must keep working.
    let eq_out = t0
        .clone()
        .lazy()
        .filter(s.clone().eq(s.clone()))
        .collect()?;
    assert_eq!(eq_out.height(), 1);

    let null_out = t0
        .clone()
        .lazy()
        .filter(s.clone().eq(lit(NULL)))
        .collect()?;
    assert_eq!(null_out.height(), 0);

    let arith_out = t0.lazy().select([(s + lit(1i64)).alias("s")]).collect()?;
    assert_eq!(arith_out.height(), 1);

    Ok(())
}
