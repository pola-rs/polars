//! The plan-level sortedness facts (`IRSorted`) and what consumes them.

use polars_plan::callback::PlanCallback;
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::plans::{
    ColOrder, Constant, IRPlanSorted, IRSorted, OrderKind, are_keys_sorted_any_modulo_constants,
    is_sorted,
};

use super::*;

fn df_abcf() -> DataFrame {
    df!(
        "a" => &[1, 1, 2, 2],
        "b" => &[1, 2, 1, 2],
        "c" => &[1, 2, 3, 4],
        "f" => &[1.0, 1.0, 2.0, 2.0],
    )
    .unwrap()
}

fn facts(q: LazyFrame) -> (Option<IRSorted>, IRPlan) {
    let plan = q.to_alp().unwrap();
    let sorted = is_sorted(plan.lp_top, &plan.lp_arena, &plan.expr_arena);
    (sorted, plan)
}

fn parted(plan: &mut IRPlan, sorted: Option<&IRSorted>, keys: &[&str]) -> bool {
    let keys: Vec<ExprIR> = keys
        .iter()
        .map(|k| ExprIR::from_column_name((*k).into(), &mut plan.expr_arena))
        .collect();
    let schema = plan.lp_arena.get(plan.lp_top).schema(&plan.lp_arena);
    polars_plan::plans::are_keys_parted(sorted, &keys, &plan.expr_arena, schema.as_ref())
}

fn sort_ab(lf: LazyFrame) -> LazyFrame {
    lf.sort(["a", "b"], SortMultipleOptions::default())
}

#[test]
fn test_parted_keys_match_as_a_set_against_each_prefix() {
    let (sorted, mut plan) = facts(sort_ab(df_abcf().lazy()));
    let sorted = sorted.unwrap();
    assert_eq!(sorted.list[0].kind, OrderKind::Asc);
    assert!(parted(&mut plan, Some(&sorted), &["a"]));
    assert!(parted(&mut plan, Some(&sorted), &["a", "b"]));
    assert!(parted(&mut plan, Some(&sorted), &["b", "a"]));
    assert!(!parted(&mut plan, Some(&sorted), &["b"]));
    assert!(!parted(&mut plan, Some(&sorted), &["a", "c"]));
    assert!(!parted(&mut plan, None, &["a"]));
}

#[test]
fn test_group_by_and_unique_output_is_parted_on_its_keys_only() {
    let q = df_abcf()
        .lazy()
        .group_by([col("a"), col("b")])
        .agg([col("c").sum()]);
    let (sorted, mut plan) = facts(q);
    let sorted = sorted.unwrap();
    assert!(sorted.list.is_empty());
    assert!(parted(&mut plan, Some(&sorted), &["b", "a"]));
    assert!(parted(&mut plan, Some(&sorted), &["a", "b"]));
    assert!(!parted(&mut plan, Some(&sorted), &["a"]));
    assert!(!parted(&mut plan, Some(&sorted), &["a", "b", "c"]));

    // It survives a filter and is kept by a distinct (any order) on the same keys.
    let q = df_abcf()
        .lazy()
        .unique_stable(
            Some(Selector::ByName {
                names: ["a".into(), "b".into()].into(),
                strict: true,
            }),
            UniqueKeepStrategy::First,
        )
        .filter(col("c").gt(lit(1)));
    let (sorted, mut plan) = facts(q);
    assert!(parted(&mut plan, sorted.as_ref(), &["b", "a"]));
    assert!(!parted(&mut plan, sorted.as_ref(), &["a"]));
}

#[test]
fn test_equality_filter_makes_a_column_constant() {
    let (sorted, mut plan) = facts(
        df_abcf().lazy().filter(
            col("a")
                .eq(lit(1))
                .and(col("c").gt(lit(0)))
                .and(col("f").eq(lit(1.0))),
        ),
    );
    let sorted = sorted.unwrap();
    assert!(sorted.is_constant("a"));
    assert!(!sorted.is_constant("c"));
    // Floats too: the passing rows are equal under Polars' total equality.
    assert!(sorted.is_constant("f"));
    assert!(parted(&mut plan, Some(&sorted), &["a"]));
    assert!(!parted(&mut plan, Some(&sorted), &["a", "b"]));
}

#[test]
fn test_literal_columns_are_constant_and_overwriting_drops_it() {
    let q = df_abcf().lazy().with_columns([lit(5).alias("k")]);
    let (sorted, _) = facts(q.clone());
    assert!(sorted.unwrap().is_constant("k"));

    let (sorted, _) = facts(q.clone().with_columns([col("c").alias("k")]));
    assert!(sorted.is_none_or(|s| !s.is_constant("k")));

    // Renaming a constant column keeps it constant.
    let (sorted, _) = facts(q.select([col("k").alias("m"), col("a")]));
    assert!(sorted.unwrap().is_constant("m"));
}

#[test]
fn test_constant_keys_are_skipped_when_matching_sorted_keys() {
    let q = sort_ab(df_abcf().lazy().filter(col("c").eq(lit(3))));
    let (sorted, mut plan) = facts(q);
    let sorted = sorted.unwrap();
    assert!(sorted.is_constant("c"));
    let keys: Vec<ExprIR> = ["c", "a", "b"]
        .iter()
        .map(|k| ExprIR::from_column_name((*k).into(), &mut plan.expr_arena))
        .collect();
    let schema = plan.lp_arena.get(plan.lp_top).schema(&plan.lp_arena);
    assert!(
        are_keys_sorted_any_modulo_constants(
            Some(&sorted),
            &keys,
            &plan.expr_arena,
            schema.as_ref(),
            true
        )
        .is_some()
    );
    // Without the constants the keys are not a prefix of the order.
    assert!(
        polars_plan::plans::are_keys_sorted_any(
            Some(&sorted),
            &keys,
            &plan.expr_arena,
            schema.as_ref()
        )
        .is_none()
    );
}

#[test]
fn test_sort_led_by_a_constant_column_is_pruned() {
    let count_sorts = |q: LazyFrame| {
        let (mut expr_arena, mut lp_arena) = get_arenas();
        let lp = q.optimize(&mut lp_arena, &mut expr_arena).unwrap();
        lp_arena
            .iter(lp)
            .filter(|(_, ir)| matches!(ir, IR::Sort { .. }))
            .count()
    };
    let q = df_abcf()
        .lazy()
        .sort(["b"], SortMultipleOptions::default())
        // A slice stops the filter from moving below the sort, where the sorts would merge.
        .limit(3)
        .filter(col("a").eq(lit(1)));
    assert_eq!(
        count_sorts(q.clone().sort(["a", "b"], SortMultipleOptions::default())),
        1
    );
    assert_eq!(
        count_sorts(q.sort(["c", "b"], SortMultipleOptions::default())),
        2
    );
}

#[test]
fn test_resolver_runs_over_the_whole_plan() {
    let q = df_abcf().lazy().filter(col("a").eq(lit(1)));
    let plan = q.to_alp().unwrap();
    let resolved = IRPlanSorted::resolve(plan.lp_top, &plan.lp_arena, &plan.expr_arena);
    assert!(
        resolved
            .get(plan.lp_top)
            .is_some_and(|s| s.is_constant("a"))
    );
}

fn modulo_constants(facts: &IRSorted, keys: &[&str], stated_only: bool, plan: &mut IRPlan) -> bool {
    let keys: Vec<ExprIR> = keys
        .iter()
        .map(|k| ExprIR::from_column_name((*k).into(), &mut plan.expr_arena))
        .collect();
    let schema = plan.lp_arena.get(plan.lp_top).schema(&plan.lp_arena);
    are_keys_sorted_any_modulo_constants(
        Some(facts),
        &keys,
        &plan.expr_arena,
        schema.as_ref(),
        stated_only,
    )
    .is_some()
}

#[test]
fn test_stated_only_modulo_constants_ignores_inferred_facts() {
    let (_, mut plan) = facts(df_abcf().lazy());
    let asc = |c: &str| ColOrder::new(c.into(), OrderKind::Asc, Some(false));

    // Stated order: usable by both.
    let stated = IRSorted::from_list([asc("a"), asc("b")]);
    assert!(modulo_constants(&stated, &["a", "b"], true, &mut plan));
    assert!(modulo_constants(&stated, &["a", "b"], false, &mut plan));

    // An inferred entry within the keys is not enough for the sorted group_by.
    let inferred = IRSorted::from_list([asc("a"), asc("b").inferred()]);
    assert!(modulo_constants(&inferred, &["a", "b"], false, &mut plan));
    assert!(!modulo_constants(&inferred, &["a", "b"], true, &mut plan));
    // One that comes after the keys is not used.
    assert!(modulo_constants(&inferred, &["a"], true, &mut plan));

    // Neither is an inferred constant that is skipped.
    let inferred_const = IRSorted {
        list: [asc("b")].into(),
        constants: [Constant::new("c".into(), false)].into(),
        ..Default::default()
    };
    assert!(modulo_constants(
        &inferred_const,
        &["c", "b"],
        false,
        &mut plan
    ));
    assert!(!modulo_constants(
        &inferred_const,
        &["c", "b"],
        true,
        &mut plan
    ));
    let stated_const = IRSorted {
        constants: [Constant::new("c".into(), true)].into(),
        ..inferred_const
    };
    assert!(modulo_constants(
        &stated_const,
        &["c", "b"],
        true,
        &mut plan
    ));

    // The parted consumers don't need the order to be stated.
    let keys: Vec<ExprIR> = ["b", "a"]
        .iter()
        .map(|k| ExprIR::from_column_name((*k).into(), &mut plan.expr_arena))
        .collect();
    let schema = plan.lp_arena.get(plan.lp_top).schema(&plan.lp_arena);
    assert!(polars_plan::plans::are_keys_parted(
        Some(&inferred),
        &keys,
        &plan.expr_arena,
        schema.as_ref()
    ));
}

#[test]
fn test_derived_facts_are_stated_when_their_sources_are() {
    let (sorted, _) = facts(sort_ab(df_abcf().lazy()).filter(col("c").eq(lit(3))));
    let sorted = sorted.unwrap();
    assert!(sorted.list.iter().all(|c| c.stated));
    assert!(sorted.is_stated_constant("c"));
}

#[test]
fn test_map_groups_has_no_facts() {
    let q = df_abcf()
        .lazy()
        .filter(col("a").eq(lit(1)))
        .group_by([col("a")])
        .apply(
            PlanCallback::new(|df: DataFrame| Ok(df)),
            Arc::new(Schema::from_iter([Field::new("a".into(), DataType::Int32)])),
        );
    let (sorted, _) = facts(q);
    assert!(sorted.is_none());
}

#[test]
fn test_parted_set_matches_after_dropping_constants() {
    let q = df_abcf()
        .lazy()
        .filter(col("b").eq(lit(1)))
        .group_by([col("a"), col("b")])
        .agg([col("c").sum()]);
    let (sorted, mut plan) = facts(q);
    let sorted = sorted.unwrap();
    assert!(parted(&mut plan, Some(&sorted), &["a"]));
    assert!(parted(&mut plan, Some(&sorted), &["a", "b"]));
}

#[test]
fn test_empty_keys_are_never_parted_or_sorted() {
    // With a constant, and without any constants (where the plain helper gave `Some([])`).
    for q in [
        sort_ab(df_abcf().lazy().filter(col("c").eq(lit(1)))),
        sort_ab(df_abcf().lazy()),
    ] {
        let (sorted, mut plan) = facts(q);
        let sorted = sorted.unwrap();
        assert!(!parted(&mut plan, Some(&sorted), &[]));
        let schema = plan.lp_arena.get(plan.lp_top).schema(&plan.lp_arena);
        assert!(
            polars_plan::plans::are_keys_sorted_any_modulo_constants(
                Some(&sorted),
                &[],
                &plan.expr_arena,
                schema.as_ref(),
                false,
            )
            .is_none()
        );
    }
}

#[test]
fn test_filters_without_an_and_of_equalities_have_no_constant() {
    for predicate in [
        col("a").eq(lit(1)).or(col("c").eq(lit(1))),
        col("a").eq(lit(1)).not(),
        col("a").eq(lit(1)).or(col("a").eq(lit(2))),
    ] {
        let (sorted, _) = facts(df_abcf().lazy().filter(predicate));
        assert!(sorted.is_none_or(|s| !s.is_constant("a")));
    }
}

#[test]
fn test_categorical_and_decimal_equality_make_constants() {
    let df = df!("k" => &["x", "y"], "d" => &[1i64, 2]).unwrap();
    let q = df
        .lazy()
        .with_columns([
            col("k").cast(DataType::from_categories(Categories::global())),
            col("d").cast(DataType::Decimal(10, 2)),
        ])
        .filter(col("k").eq(lit("x")))
        .filter(col("d").eq(lit(1i64).cast(DataType::Decimal(10, 2))));
    let (sorted, _) = facts(q);
    let sorted = sorted.unwrap();
    assert!(sorted.is_constant("k"));
    assert!(sorted.is_constant("d"));
}

/// The sortedness of the keys, as expressions over the frame `lf`.
fn expr_keys_sorted(
    lf: LazyFrame,
    keys: Vec<Expr>,
) -> Option<Vec<polars_plan::plans::AExprSorted>> {
    let plan = lf.select(keys).to_alp().unwrap();
    let IR::Select { input, expr, .. } = plan.lp_arena.get(plan.lp_top) else {
        panic!("expected a select");
    };
    let sorted = is_sorted(*input, &plan.lp_arena, &plan.expr_arena);
    let schema = plan.lp_arena.get(*input).schema(&plan.lp_arena);
    polars_plan::plans::are_keys_sorted_any(
        sorted.as_ref(),
        expr,
        &plan.expr_arena,
        schema.as_ref(),
    )
}

#[test]
fn test_row_moving_expressions_are_not_sorted_keys_among_several() {
    let lf = sort_ab(df_abcf().lazy());
    // Alone, the reversal is a descending key.
    let alone = expr_keys_sorted(lf.clone(), vec![col("a").reverse()]).unwrap();
    assert_eq!(alone[0].descending, Some(true));
    // Among several keys the reversal pairs a with the b of other rows.
    for keys in [
        vec![col("a").reverse(), col("b")],
        vec![col("a"), col("b").reverse()],
        vec![
            col("a"),
            col("b").fill_null_with_strategy(FillNullStrategy::Forward(None)),
        ],
        vec![
            col("a"),
            col("b").fill_null_with_strategy(FillNullStrategy::Backward(None)),
        ],
        vec![
            col("a"),
            col("b").set_sorted_flag(polars_plan::plans::AExprSorted {
                descending: Some(false),
                nulls_last: Some(false),
            }),
        ],
    ] {
        assert!(
            expr_keys_sorted(lf.clone(), keys.clone()).is_none(),
            "{keys:?}"
        );
    }
    // Row aligned expressions keep working.
    let ok = expr_keys_sorted(
        lf,
        vec![
            col("a").cast(DataType::Int64),
            col("b").cast(DataType::Int64),
        ],
    );
    assert!(ok.is_some());
}
