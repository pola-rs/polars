//! A drop of columns directly after a join is fused into the join.

use polars_core::utils::concat_df;
use polars_defs::join::{JoinCoalesce, MaintainOrderJoin};
use polars_plan::plans::IR;

use super::*;

const COALESCE: [JoinCoalesce; 3] = [
    JoinCoalesce::JoinSpecific,
    JoinCoalesce::CoalesceColumns,
    JoinCoalesce::KeepColumns,
];

fn hows() -> Vec<JoinType> {
    vec![
        JoinType::Inner,
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
        JoinType::Semi,
        JoinType::Anti,
    ]
}

fn left() -> LazyFrame {
    df!(
        "k" => [Some(1), Some(2), Some(2), None, Some(4), Some(7)],
        "j" => [1, 1, 2, 3, 4, 7],
        "a" => ["a", "b", "c", "d", "e", "f"],
        "x" => [1, 2, 3, 4, 5, 6],
    )
    .unwrap()
    .lazy()
}

/// `k` and `x` collide with the left columns.
fn right() -> LazyFrame {
    df!(
        "k" => [Some(2), Some(2), None, Some(1), Some(9)],
        "r" => [1, 2, 3, 1, 9],
        "b" => [1.0, 2.0, 3.0, 4.0, 5.0],
        "x" => [7, 8, 9, 10, 11],
    )
    .unwrap()
    .lazy()
}

fn collect(lf: LazyFrame, engine: Engine) -> PolarsResult<DataFrame> {
    Ok(lf.collect_with_engine(engine)?.unwrap_single())
}

/// Sorts on all columns, for joins without a defined row order.
fn sorted(df: &DataFrame) -> DataFrame {
    let options = SortMultipleOptions::default().with_nulls_last(true);
    df.sort(df.get_column_names_owned(), options).unwrap()
}

#[track_caller]
fn assert_equal(out: &DataFrame, expected: &DataFrame, ordered: bool, msg: &str) {
    assert_eq!(out.schema(), expected.schema(), "{msg}");
    let equal = if ordered {
        out.equals_missing(expected)
    } else {
        sorted(out).equals_missing(&sorted(expected))
    };
    assert!(equal, "{msg}\n{out}\n{expected}");
}

#[cfg(feature = "dot_diagram")]
/// Whether the in-memory engine gets a drop of columns directly on a join.
fn is_drop_on_join(lf: &LazyFrame) -> bool {
    let plan = lf.clone().to_alp_optimized().unwrap();
    plan.lp_arena.iter(plan.lp_top).any(|(_, ir)| {
        matches!(ir, IR::SimpleProjection { input, .. }
            if matches!(plan.lp_arena.get(*input), IR::Join { .. }))
    })
}

/// Checks a selection of `names` from the join `lf` on all engines, against selecting from `full`,
/// the collected join.
fn check(lf: &LazyFrame, full: &DataFrame, names: &[PlSmallStr], ordered: bool, msg: &str) {
    let msg = format!("{msg} {names:?}");
    let expected = full.select(names).unwrap();

    let q = lf
        .clone()
        .select(names.iter().cloned().map(col).collect::<Vec<_>>());
    let unoptimized = collect(q.clone().without_optimizations(), Engine::InMemory).unwrap();
    assert_equal(&unoptimized, &expected, ordered, &msg);
    let in_memory = collect(q.clone(), Engine::InMemory).unwrap();
    assert_equal(&in_memory, &expected, ordered, &msg);
    let streaming = collect(q, Engine::Streaming).unwrap();
    assert_equal(&streaming, &expected, ordered, &msg);
}

/// Checks some selections that drop columns, and one that reorders them.
fn check_all(lf: &LazyFrame, ordered: bool, msg: &str) {
    let names = lf.clone().collect_schema().unwrap();
    let names = names.iter_names_cloned().collect::<Vec<_>>();
    let full = collect(lf.clone().without_optimizations(), Engine::InMemory).unwrap();
    for i in 0..names.len() {
        check(lf, &full, &names[i..=i], ordered, msg);
    }
    check(lf, &full, &names[1..], ordered, msg);
    check(lf, &full, &names[..names.len() - 1], ordered, msg);
    let reversed = names.iter().rev().cloned().collect::<Vec<_>>();
    check(lf, &full, &reversed[1..], ordered, msg);
}

/// The key pairs, with names that are equal, different, or an expression.
fn key_exprs() -> Vec<(Vec<Expr>, Vec<Expr>)> {
    vec![
        (vec![col("k")], vec![col("k")]),
        (vec![col("j")], vec![col("r")]),
        (vec![col("k"), col("j")], vec![col("k"), col("r")]),
        (vec![col("k") + lit(1)], vec![col("k") + lit(1)]),
        (vec![col("j") + lit(1)], vec![col("r")]),
    ]
}

#[test]
fn test_join_projection_parity() {
    for how in hows() {
        for coalesce in COALESCE {
            for (left_on, right_on) in key_exprs() {
                for (nulls_equal, suffix) in [(false, "_right"), (true, "_s")] {
                    let lf = left()
                        .join_builder()
                        .with(right())
                        .left_on(&left_on)
                        .right_on(&right_on)
                        .how(how.clone())
                        .coalesce(coalesce)
                        .join_nulls(nulls_equal)
                        .suffix(suffix)
                        .finish()
                        .unwrap();
                    let msg = format!("{how} {coalesce:?} {left_on:?} {nulls_equal} {suffix}");
                    check_all(&lf, false, &msg);
                }
            }
        }
    }
}

#[test]
fn test_join_projection_maintain_order_and_slice() {
    use MaintainOrderJoin::*;

    for how in [
        JoinType::Inner,
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
    ] {
        for coalesce in COALESCE {
            for order in [LeftRight, RightLeft] {
                for (left_on, right_on) in key_exprs() {
                    let lf = left()
                        .join_builder()
                        .with(right())
                        .left_on(&left_on)
                        .right_on(&right_on)
                        .how(how.clone())
                        .coalesce(coalesce)
                        .maintain_order(order)
                        .finish()
                        .unwrap();
                    let msg = format!("{how} {coalesce:?} {order:?} {left_on:?}");
                    check_all(&lf, true, &msg);
                    check_all(&lf.clone().slice((1i64, 2usize)), true, &msg);
                    check_all(&lf.slice((-2i64, 2usize)), true, &msg);
                }
            }
        }
    }
}

#[test]
fn test_join_projection_validation() {
    use JoinValidation::*;

    let unique = df!("k" => [3, 1, 2], "u" => [4, 5, 6]).unwrap().lazy();
    let repeated = df!("k" => [1, 1, 3], "v" => [4, 5, 6]).unwrap().lazy();
    for how in [JoinType::Inner, JoinType::Left, JoinType::Full] {
        for coalesce in COALESCE {
            for (left, right, validation, ok) in [
                (&unique, &unique, OneToOne, true),
                (&unique, &repeated, OneToOne, false),
                (&unique, &repeated, OneToMany, true),
                (&repeated, &unique, OneToMany, false),
                (&repeated, &unique, ManyToOne, true),
                (&unique, &repeated, ManyToOne, false),
                (&repeated, &repeated, ManyToMany, true),
            ] {
                if validation.is_valid_join(&how).is_err() {
                    continue;
                }
                let lf = left
                    .clone()
                    .join_builder()
                    .with(right.clone())
                    .on([col("k")])
                    .how(how.clone())
                    .coalesce(coalesce)
                    .validate(validation)
                    .finish()
                    .unwrap();
                let msg = format!("{how} {coalesce:?} {validation:?}");
                if ok {
                    check_all(&lf, false, &msg);
                    continue;
                }
                // The keys are validated, even if they are not output.
                let last = lf.clone().collect_schema().unwrap();
                let last = last.iter_names().last().unwrap().clone();
                for engine in [Engine::InMemory, Engine::Streaming] {
                    let q = lf.clone().select([col(last.clone())]);
                    let err = collect(q, engine).unwrap_err().to_string();
                    assert!(err.contains("join keys did not fulfill"), "{msg}: {err}");
                }
            }
        }
    }
}

#[test]
fn test_join_projection_struct_field_key() {
    let nest = |lf: LazyFrame, key: &str| {
        lf.with_columns([as_struct(vec![col(key).alias("f"), col("x")]).alias("s")])
    };
    let field = || col("s").struct_().field_by_name("f");
    for how in hows() {
        let lf = nest(left(), "k")
            .join(
                nest(right(), "k"),
                [field()],
                [field()],
                JoinArgs::new(how.clone()),
            )
            .unwrap();
        check_all(&lf, false, &format!("{how}"));
    }
}

/// The predicate reads columns that are not output.
#[test]
fn test_join_projection_predicate() {
    let predicate = || col("x").lt(col("x_right") - lit(5));
    for coalesce in COALESCE {
        let args = JoinArgs::new(JoinType::Inner).with_coalesce(coalesce);
        let lf = left()
            .join(right(), [col("k")], [col("k")], args)
            .unwrap()
            .filter(predicate());
        check_all(&lf, false, &format!("equi {coalesce:?}"));
    }
    let lf = left()
        .cross_join(right(), None)
        .filter(predicate().or(col("k").eq(col("r"))));
    check_all(&lf, false, "cross");

    #[cfg(feature = "iejoin")]
    for how in [
        JoinType::Inner,
        JoinType::Left,
        JoinType::Right,
        JoinType::Full,
    ] {
        for predicates in [
            vec![col("j").lt(col("r"))],
            vec![col("j").lt(col("r")), col("x").lt(col("x_right"))],
        ] {
            let lf = left()
                .join_builder()
                .with(right())
                .how(how.clone())
                .join_where(predicates);
            check_all(&lf, false, &format!("join_where {how}"));
        }
    }
}

#[cfg(feature = "asof_join")]
#[test]
fn test_join_projection_asof() {
    use polars_defs::join::AsOfOptions;

    let left = df!("t" => [1, 3, 5, 9], "g" => ["a", "b", "a", "b"], "v" => [1, 2, 3, 4])
        .unwrap()
        .lazy();
    let right = df!("t" => [1, 2, 4, 8], "u" => [1, 3, 4, 9], "h" => ["a", "b", "a", "b"], "v" => [5, 6, 7, 8])
        .unwrap()
        .lazy();
    for by in [false, true] {
        for right_on in ["t", "u"] {
            for coalesce in COALESCE {
                let options = AsOfOptions {
                    left_by: by.then(|| vec!["g".into()]),
                    right_by: by.then(|| vec!["h".into()]),
                    allow_eq: true,
                    ..Default::default()
                };
                let args = JoinArgs::new(JoinType::AsOf(Box::new(options))).with_coalesce(coalesce);
                let lf = left
                    .clone()
                    .join(right.clone(), [col("t")], [col(right_on)], args)
                    .unwrap();
                check_all(&lf, true, &format!("{by} {right_on} {coalesce:?}"));
            }
        }
    }
}

/// A join with two consumers keeps the columns of both.
#[test]
fn test_join_projection_cse() {
    for how in hows() {
        for validation in [JoinValidation::ManyToMany, JoinValidation::OneToOne] {
            if validation.is_valid_join(&how).is_err() {
                continue;
            }
            let unique = |lf: LazyFrame| lf.filter(col("x").neq(lit(3)).and(col("x").neq(lit(8))));
            let args = JoinArgs {
                validation,
                coalesce: JoinCoalesce::CoalesceColumns,
                ..JoinArgs::new(how.clone())
            };
            let join = unique(left())
                .join(unique(right()), [col("k")], [col("k")], args)
                .unwrap();
            let q = concat(
                [
                    join.clone().select([col("a"), col("x")]),
                    join.clone().select([col("a"), col("j").alias("x")]),
                    join.clone().select([col("a"), col("k").alias("x")]),
                ],
                UnionArgs::default(),
            )
            .unwrap()
            .with_comm_subplan_elim(true);
            assert!(q.explain(true).unwrap().contains("CACHE"), "{how}");

            let full = collect(join.without_optimizations(), Engine::InMemory).unwrap();
            let select = |name: &str| {
                let mut df = full.select(["a", name]).unwrap();
                df.rename(name, "x".into()).unwrap();
                df
            };
            let expected = concat_df(&[select("x"), select("j"), select("k")]).unwrap();
            for engine in [Engine::InMemory, Engine::Streaming] {
                let out = collect(q.clone(), engine).unwrap();
                assert_equal(&out, &expected, false, &format!("{how} {validation:?}"));
            }
        }
    }
}

#[cfg(feature = "dot_diagram")]
#[test]
fn test_join_projection_is_fused() {
    for validation in [JoinValidation::ManyToMany, JoinValidation::OneToOne] {
        let join = left()
            .select([col("k"), col("x")])
            .join_builder()
            .with(right().select([col("k"), col("b")]))
            .on([col("k")])
            .validate(validation)
            .finish()
            .unwrap();

        // The logical plan still has the projection.
        let q = join.clone().select([col("x"), col("b")]);
        assert!(is_drop_on_join(&q));
        assert!(q.explain(true).unwrap().contains("simple π 2/2"));
        let plan = q.to_dot_streaming_phys(true).unwrap();
        assert_eq!(
            plan.contains("in-memory-join"),
            validation.needs_checks(),
            "{plan}"
        );
        assert!(plan.contains("project 2 / 3: x, b"), "{plan}");
        assert!(!plan.contains("select"), "{plan}");

        // A reorder and a rename are not fused.
        for exprs in [[col("b"), col("x")], [col("x"), col("b").alias("renamed")]] {
            let plan = join.clone().select(exprs).to_dot_streaming_phys(true);
            let plan = plan.unwrap();
            assert!(!plan.contains("project 2 / 3: b"), "{plan}");
            assert!(!plan.contains("renamed\\n"), "{plan}");
            assert!(plan.contains("select"), "{plan}");
        }
    }
}
