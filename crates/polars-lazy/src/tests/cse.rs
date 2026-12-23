use std::collections::BTreeSet;

use polars_defs::join::JoinType;

use super::*;

fn cached_before_root(q: LazyFrame) {
    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = q.optimize(&mut lp_arena, &mut expr_arena).unwrap();
    for input in lp_arena.get(lp).inputs() {
        assert!(matches!(lp_arena.get(input), IR::Cache { .. }));
    }
}

fn count_caches(q: LazyFrame) -> usize {
    let IRPlan {
        lp_top, lp_arena, ..
    } = q.to_alp_optimized().unwrap();
    lp_arena
        .iter(lp_top)
        .filter(|(_node, lp)| matches!(lp, IR::Cache { .. }))
        .count()
}

#[test]
fn test_cse_self_joins() -> PolarsResult<()> {
    let lf = scan_foods_ipc();

    let lf = lf.with_column(col("category").str().to_uppercase());

    let lf = lf
        .clone()
        .left_join(lf, col("fats_g"), col("fats_g"))
        .with_comm_subplan_elim(true);

    cached_before_root(lf);

    Ok(())
}

#[test]
fn test_cse_unions() -> PolarsResult<()> {
    unsafe { std::env::set_var("POLARS_ALLOW_NESTED_CSPE", "1") };
    polars_config::config().reload_env_var("POLARS_ALLOW_NESTED_CSPE");

    let lf = scan_foods_ipc();

    let lf1 = lf.clone().with_column(col("category").str().to_uppercase());

    let lf = concat(
        &[lf1.clone(), lf, lf1],
        UnionArgs {
            rechunk: false,
            parallel: false,
            ..Default::default()
        },
    )?
    .select([col("category"), col("fats_g")])
    .with_comm_subplan_elim(true);

    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = lf.clone().optimize(&mut lp_arena, &mut expr_arena).unwrap();
    let mut cache_count = 0;
    assert!(lp_arena.iter(lp).all(|(_, lp)| {
        use IR::*;
        match lp {
            Cache { .. } => {
                cache_count += 1;
                true
            },
            Scan {
                unified_scan_args, ..
            } => {
                if let Some(columns) = &unified_scan_args.projection {
                    columns.len() == 2
                } else {
                    false
                }
            },
            _ => true,
        }
    }));
    assert_eq!(cache_count, 5);
    let out = lf.collect()?;
    assert_eq!(out.get_column_names(), &["category", "fats_g"]);

    Ok(())
}

#[test]
fn test_cse_cache_union_projection_pd() -> PolarsResult<()> {
    let q = df![
        "a" => [1],
        "b" => [2],
        "c" => [3],
    ]?
    .lazy();

    let q1 = q.clone().filter(col("a").eq(lit(1))).select([col("a")]);
    let q2 = q.filter(col("a").eq(lit(1))).select([col("a"), col("b")]);
    let q = q1
        .left_join(q2, col("a"), col("a"))
        .with_comm_subplan_elim(true);

    // check that the projection of a is not done before the cache
    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = q.optimize(&mut lp_arena, &mut expr_arena).unwrap();
    let mut cache_count = 0;
    assert!(lp_arena.iter(lp).all(|(_, lp)| {
        use IR::*;
        match lp {
            Cache { .. } => {
                cache_count += 1;
                true
            },
            DataFrameScan {
                output_schema: Some(projection),
                ..
            } => projection.as_ref().len() <= 2,
            DataFrameScan { .. } => false,
            _ => true,
        }
    }));
    assert_eq!(cache_count, 2);

    Ok(())
}

#[test]
fn test_cse_union2_4925() -> PolarsResult<()> {
    let lf1 = df![
        "ts" => [1],
        "sym" => ["a"],
        "c" => [true],
    ]?
    .lazy();

    let lf2 = df![
        "ts" => [1],
        "d" => [3],
    ]?
    .lazy();

    let args = UnionArgs {
        parallel: false,
        rechunk: false,
        ..Default::default()
    };
    let lf1 = concat(&[lf1.clone(), lf1], args)?;
    let lf2 = concat(&[lf2.clone(), lf2], args)?;

    let q = lf1.inner_join(lf2, col("ts"), col("ts")).select([
        col("ts"),
        col("sym"),
        col("d") / col("c"),
    ]);

    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = q.optimize(&mut lp_arena, &mut expr_arena).unwrap();

    // ensure we get two different caches
    // and ensure that every cache only has 1 hit.
    let cache_ids = lp_arena
        .iter(lp)
        .flat_map(|(_, lp)| {
            use IR::*;
            match lp {
                Cache { id, .. } => Some(*id),
                _ => None,
            }
        })
        .collect::<BTreeSet<_>>();

    assert_eq!(cache_ids.len(), 2);

    Ok(())
}

#[test]
fn test_cse_joins_4954() -> PolarsResult<()> {
    let x = df![
        "a"=> [1],
        "b"=> [1],
        "c"=> [1],
    ]?
    .lazy();

    let y = df![
        "a"=> [1],
        "b"=> [1],
    ]?
    .lazy();

    let z = df![
        "a"=> [1],
    ]?
    .lazy();

    let a = x.left_join(z.clone(), col("a"), col("a"));
    let b = y.left_join(z, col("a"), col("a"));
    let c = a.join(
        b,
        &[col("a"), col("b")],
        &[col("a"), col("b")],
        JoinType::Left.into(),
    )?;

    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = c.optimize(&mut lp_arena, &mut expr_arena).unwrap();

    // Ensure we get only one cache and it is not above the join
    // and ensure that every cache only has 1 hit.
    let cache_ids = lp_arena
        .iter(lp)
        .flat_map(|(_, lp)| {
            use IR::*;
            match lp {
                Cache { id, input, .. } => {
                    assert!(matches!(lp_arena.get(*input), IR::DataFrameScan { .. }));

                    Some(*id)
                },
                _ => None,
            }
        })
        .collect::<BTreeSet<_>>();

    assert_eq!(cache_ids.len(), 1);

    Ok(())
}
#[test]
#[cfg(feature = "semi_anti_join")]
fn test_cache_with_partial_projection() -> PolarsResult<()> {
    unsafe { std::env::set_var("POLARS_ALLOW_NESTED_CSPE", "1") };
    polars_config::config().reload_env_var("POLARS_ALLOW_NESTED_CSPE");

    let lf1 = df![
        "id" => ["a"],
        "x" => [1],
        "freq" => [2]
    ]?
    .lazy();

    let lf2 = df![
        "id" => ["a"]
    ]?
    .lazy();

    let q = lf2
        .join(
            lf1.clone().select([col("id"), col("freq")]),
            [col("id")],
            [col("id")],
            JoinType::Semi.into(),
        )?
        .join(
            lf1.clone().filter(col("x").neq(lit(8))),
            [col("id")],
            [col("id")],
            JoinType::Semi.into(),
        )?
        .join(
            lf1.filter(col("x").neq(lit(8))),
            [col("id")],
            [col("id")],
            JoinType::Semi.into(),
        )?;

    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = q.optimize(&mut lp_arena, &mut expr_arena).unwrap();

    // EDIT: #15264 this originally
    // tested 2 caches, but we cannot do that after #15264 due to projection pushdown
    // running first and the cache semantics changing, so now we test 1. Maybe we can improve later.
    let mut df_hits = 0;
    let cache_ids = lp_arena
        .iter(lp)
        .flat_map(|(_, lp)| {
            use IR::*;
            match lp {
                Cache { id, .. } => Some(*id),
                DataFrameScan {
                    df, output_schema, ..
                } => {
                    if df
                        .schema()
                        .iter_names()
                        .map(|x| x.as_str())
                        .collect::<Vec<_>>()
                        .as_slice()
                        == ["id", "x", "freq"]
                    {
                        assert!(output_schema.as_ref().is_some_and(|x| x.len() == 2));
                        df_hits += 1;
                    }

                    None
                },
                _ => None,
            }
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(cache_ids.len(), 2);
    assert!(df_hits == 3);

    Ok(())
}

#[test]
#[cfg(feature = "cross_join")]
fn test_cse_columns_projections() -> PolarsResult<()> {
    let right = df![
        "A" => [1, 2],
        "B" => [3, 4],
        "D" => [5, 6]
    ]?
    .lazy();

    let left = df![
        "C" => [3, 4],
    ]?
    .lazy();

    let left = left.cross_join(right.clone().select([col("A")]), None);
    let q = left.join(
        right.rename(["B"], ["C"], true),
        [col("A"), col("C")],
        [col("A"), col("C")],
        JoinType::Left.into(),
    )?;

    let out = q.collect()?;

    assert_eq!(out.get_column_names(), &["C", "A", "D"]);

    Ok(())
}

#[test]
fn test_cse_prune_scan_filter_difference() -> PolarsResult<()> {
    let lf = scan_foods_ipc();
    let lf = lf.with_column(col("category").str().to_uppercase());

    let pred = col("fats_g").gt(2.0);

    // If filter are the same, we can cache
    let q = lf
        .clone()
        .filter(pred.clone())
        .left_join(lf.clone().filter(pred), col("fats_g"), col("fats_g"))
        .with_comm_subplan_elim(true);
    cached_before_root(q);

    // If the filters are different the caches are removed.
    let q = lf
        .clone()
        .filter(col("fats_g").gt(2.0))
        .left_join(
            lf.filter(col("fats_g").gt(1.0)),
            col("fats_g"),
            col("fats_g"),
        )
        .with_comm_subplan_elim(true);

    // Check that the caches are removed and that both predicates have been pushed down instead.
    assert_eq!(count_caches(q.clone()), 0);
    assert!(predicate_at_scan(q));

    Ok(())
}

#[test]
fn test_nested_cspe_predicate_pushdown_28860() -> PolarsResult<()> {
    unsafe { std::env::set_var("POLARS_ALLOW_NESTED_CSPE", "1") };
    polars_config::config().reload_env_var("POLARS_ALLOW_NESTED_CSPE");

    let lf = scan_foods_ipc();
    let inner = lf.select([col("category"), col("calories")]);
    let outer = concat(
        &[inner.clone(), inner],
        UnionArgs {
            rechunk: false,
            parallel: false,
            ..Default::default()
        },
    )?;
    let q = concat(
        &[
            outer.clone().filter(col("calories").gt(lit(150))),
            outer.filter(col("calories").lt(lit(50))),
        ],
        UnionArgs {
            rechunk: false,
            parallel: false,
            ..Default::default()
        },
    )?
    .with_comm_subplan_elim(true);

    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = q.clone().optimize(&mut lp_arena, &mut expr_arena)?;

    let plan_str = format!(
        "{}",
        IRPlanRef {
            lp_top: lp,
            lp_arena: &lp_arena,
            expr_arena: &expr_arena,
        }
        .display()
    );
    let has_filter = lp_arena
        .iter(lp)
        .any(|(_, ir)| matches!(ir, IR::Filter { .. }));
    assert!(
        !has_filter,
        "expected all filters pushed to scans under nested CSPE, got:\n{plan_str}"
    );
    assert_eq!(
        plan_str
            .matches("SELECTION: col(\"calories\") > 150")
            .count(),
        1,
        "{plan_str}"
    );
    assert_eq!(
        plan_str
            .matches("SELECTION: col(\"calories\") < 50")
            .count(),
        1,
        "{plan_str}"
    );
    assert!(predicate_at_scan(q.clone()));

    let with_cspe = q.clone().collect()?;
    let without_cspe = q.with_comm_subplan_elim(false).collect()?;
    assert!(with_cspe.equals_missing(&without_cspe));

    Ok(())
}

#[test]
fn test_nested_cspe_three_levels_predicate_pushdown_28860() -> PolarsResult<()> {
    unsafe { std::env::set_var("POLARS_ALLOW_NESTED_CSPE", "1") };
    polars_config::config().reload_env_var("POLARS_ALLOW_NESTED_CSPE");

    let lf = scan_foods_ipc();
    let l1 = lf.select([col("category"), col("calories")]);
    let l2 = concat(&[l1.clone(), l1], UnionArgs::default())?;
    let l3 = concat(&[l2.clone(), l2], UnionArgs::default())?;
    let q = concat(
        &[
            l3.clone().filter(col("calories").gt(lit(150))),
            l3.filter(col("calories").lt(lit(50))),
        ],
        UnionArgs::default(),
    )?
    .with_comm_subplan_elim(true);

    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = q.clone().optimize(&mut lp_arena, &mut expr_arena)?;

    assert!(
        !lp_arena
            .iter(lp)
            .any(|(_, ir)| matches!(ir, IR::Filter { .. })),
        "expected filters pushed past 3 levels of nested CSPE, got:\n{}",
        IRPlanRef {
            lp_top: lp,
            lp_arena: &lp_arena,
            expr_arena: &expr_arena,
        }
        .display()
    );
    assert!(predicate_at_scan(q.clone()));

    let with_cspe = q.clone().collect()?;
    let without_cspe = q.with_comm_subplan_elim(false).collect()?;
    assert!(with_cspe.equals_missing(&without_cspe));

    Ok(())
}

#[test]
fn test_nested_cspe_identical_predicate_pushdown_28860() -> PolarsResult<()> {
    unsafe { std::env::set_var("POLARS_ALLOW_NESTED_CSPE", "1") };
    polars_config::config().reload_env_var("POLARS_ALLOW_NESTED_CSPE");

    let lf = scan_foods_ipc();
    let inner = lf.select([col("category"), col("calories")]);
    let outer = concat(&[inner.clone(), inner], UnionArgs::default())?;
    let q = concat(
        &[
            outer.clone().filter(col("calories").gt(lit(150))),
            outer.filter(col("calories").gt(lit(150))),
        ],
        UnionArgs::default(),
    )?
    .with_comm_subplan_elim(true);

    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = q.clone().optimize(&mut lp_arena, &mut expr_arena)?;

    assert!(
        !lp_arena
            .iter(lp)
            .any(|(_, ir)| matches!(ir, IR::Filter { .. })),
        "expected shared filter pushed past nested caches to scan, got:\n{}",
        IRPlanRef {
            lp_top: lp,
            lp_arena: &lp_arena,
            expr_arena: &expr_arena,
        }
        .display()
    );
    assert!(predicate_at_scan(q.clone()));

    let with_cspe = q.clone().collect()?;
    let without_cspe = q.with_comm_subplan_elim(false).collect()?;
    assert!(with_cspe.equals_missing(&without_cspe));

    Ok(())
}

#[test]
fn test_nested_cspe_shared_parent_predicate_pushdown_28860() -> PolarsResult<()> {
    unsafe { std::env::set_var("POLARS_ALLOW_NESTED_CSPE", "1") };
    polars_config::config().reload_env_var("POLARS_ALLOW_NESTED_CSPE");

    let lf = scan_foods_ipc();
    let inner = lf.select([col("category"), col("calories")]);
    let outer = concat(&[inner.clone(), inner], UnionArgs::default())?;
    let q = concat(&[outer.clone(), outer], UnionArgs::default())?
        .filter(col("calories").gt(lit(150)))
        .with_comm_subplan_elim(true);

    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = q.clone().optimize(&mut lp_arena, &mut expr_arena)?;

    assert!(
        !lp_arena
            .iter(lp)
            .any(|(_, ir)| matches!(ir, IR::Filter { .. })),
        "expected identical parent filter pushed past nested caches to scan, got:\n{}",
        IRPlanRef {
            lp_top: lp,
            lp_arena: &lp_arena,
            expr_arena: &expr_arena,
        }
        .display()
    );
    assert!(predicate_at_scan(q.clone()));

    let with_cspe = q.clone().collect()?;
    let without_cspe = q.with_comm_subplan_elim(false).collect()?;
    assert!(with_cspe.equals_missing(&without_cspe));

    Ok(())
}

#[test]
fn test_nested_cspe_narrowing_pushdown_terminates_28860() -> PolarsResult<()> {
    unsafe { std::env::set_var("POLARS_ALLOW_NESTED_CSPE", "1") };
    polars_config::config().reload_env_var("POLARS_ALLOW_NESTED_CSPE");

    let lf = scan_foods_ipc();
    let inner = lf.select([col("category"), col("calories")]);
    let outer = concat(&[inner.clone(), inner], UnionArgs::default())?
        .group_by([col("category")])
        .agg([col("calories").sum().alias("total_cal")]);
    let q = concat(
        &[
            outer.clone().filter(
                col("category")
                    .eq(lit("fruit"))
                    .and(col("total_cal").gt(lit(0))),
            ),
            outer.filter(
                col("category")
                    .eq(lit("vegetables"))
                    .and(col("total_cal").gt(lit(0))),
            ),
        ],
        UnionArgs::default(),
    )?
    .with_comm_subplan_elim(true);

    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = q.clone().optimize(&mut lp_arena, &mut expr_arena)?;
    assert!(
        predicate_at_scan(q.clone()),
        "expected narrowed category predicate pushed into scan past inner cache, got:\n{}",
        IRPlanRef {
            lp_top: lp,
            lp_arena: &lp_arena,
            expr_arena: &expr_arena,
        }
        .display()
    );

    let with_cspe = q.clone().collect()?;
    let without_cspe = q.with_comm_subplan_elim(false).collect()?;
    assert!(with_cspe.equals_missing(&without_cspe));

    Ok(())
}

#[test]
fn test_nested_cspe_cache_removal_keeps_partially_filtered_inner_cache_28860() -> PolarsResult<()> {
    unsafe { std::env::set_var("POLARS_ALLOW_NESTED_CSPE", "1") };
    polars_config::config().reload_env_var("POLARS_ALLOW_NESTED_CSPE");

    let src = df![
        "k" => ["a", "b"],
        "cat" => ["5", "7"],
        "from" => [1, 2],
        "to" => [3, 4],
    ]?
    .lazy();
    let base = src
        .clone()
        .join(
            src.clone().select([col("k"), col("to").alias("t2")]),
            [col("k")],
            [col("k")],
            JoinArgs::new(JoinType::Inner),
        )?
        .join(
            src.select([col("k"), col("from").alias("f2")]),
            [col("k")],
            [col("k")],
            JoinArgs::new(JoinType::Inner),
        )?;
    let branches: Vec<LazyFrame> = ["5", "7"]
        .into_iter()
        .map(|c| {
            base.clone()
                .filter(col("cat").eq(lit(c)))
                .select([col("k"), col("from"), col("to")])
        })
        .collect();
    let q = concat(
        &[
            branches[0]
                .clone()
                .select([col("k"), col("from").alias("v")]),
            branches[0].clone().select([col("k"), col("to").alias("v")]),
            branches[1]
                .clone()
                .select([col("k"), col("from").alias("v")]),
            branches[1].clone().select([col("k"), col("to").alias("v")]),
        ],
        UnionArgs::default(),
    )?
    .with_comm_subplan_elim(true)
    .with_row_estimate(false);

    let (mut expr_arena, mut lp_arena) = get_arenas();
    let lp = q.clone().optimize(&mut lp_arena, &mut expr_arena)?;
    let distinct_caches: BTreeSet<_> = lp_arena
        .iter(lp)
        .filter_map(|(_, ir)| match ir {
            IR::Cache { id, .. } => Some(*id),
            _ => None,
        })
        .collect();
    assert_eq!(distinct_caches.len(), 3);

    let with_cspe = q.clone().collect()?;
    let without_cspe = q.with_comm_subplan_elim(false).collect()?;
    assert!(with_cspe.equals_missing(&without_cspe));

    Ok(())
}
