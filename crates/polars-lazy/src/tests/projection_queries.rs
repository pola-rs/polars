use polars_defs::join::{JoinArgs, JoinCoalesce, JoinType};

use super::*;

#[test]
fn test_join_suffix_and_drop() -> PolarsResult<()> {
    let weight = df![
        "id" => [1, 2, 3, 4, 5, 0],
        "wgt" => [4.32, 5.23, 2.33, 23.399, 392.2, 0.0]
    ]?
    .lazy();

    let ped = df![
        "id"=> [1, 2, 3, 4, 5],
        "sireid"=> [0, 0, 1, 3, 3]
    ]?
    .lazy();

    let sumry = weight
        .clone()
        .filter(col("id").eq(lit(2i32)))
        .inner_join(ped, "id", "id");

    let out = sumry
        .join_builder()
        .with(weight)
        .left_on([col("sireid")])
        .right_on([col("id")])
        .suffix("_sire")
        .finish()?
        .drop(cols(["sireid"]))
        .collect()?;

    assert_eq!(out.shape(), (1, 3));

    Ok(())
}

#[test]
#[cfg(feature = "cross_join")]
fn test_cross_join_pd() -> PolarsResult<()> {
    use polars_defs::join::MaintainOrderJoin;
    let food = df![
        "name"=> ["Omelette", "Fried Egg"],
        "price" => [8, 5]
    ]?;

    let drink = df![
        "name" => ["Orange Juice", "Tea"],
        "price" => [5, 4]
    ]?;

    let q = food
        .lazy()
        .join(
            drink.lazy(),
            vec![],
            vec![],
            JoinArgs::new(JoinType::Cross)
                .with_suffix(None)
                .with_maintain_order(MaintainOrderJoin::LeftRight),
        )?
        .select([
            col("name").alias("food"),
            col("name_right").alias("beverage"),
            (col("price") + col("price_right")).alias("total"),
        ]);

    let out = q.collect()?;
    let expected = df![
        "food" => ["Omelette", "Omelette", "Fried Egg", "Fried Egg"],
        "beverage" => ["Orange Juice", "Tea", "Orange Juice", "Tea"],
        "total" => [13, 12, 10, 9]
    ]?;

    assert!(out.equals(&expected));
    Ok(())
}

#[test]
fn test_row_number_pd() -> PolarsResult<()> {
    let df = df![
        "x" => [1, 2, 3],
        "y" => [3, 2, 1],
    ]?;

    let df = df
        .lazy()
        .with_row_index("index", None)
        .select([col("index"), col("x") * lit(3i32)])
        .collect()?;

    let expected = df![
        "index" => [0 as IdxSize, 1, 2],
        "x" => [3i32, 6, 9]
    ]?;

    assert!(df.equals(&expected));

    Ok(())
}

#[test]
#[cfg(feature = "cse")]
fn scan_join_same_file() -> PolarsResult<()> {
    let lf = LazyCsvReader::new(PlRefPath::new(FOODS_CSV)).finish()?;

    for cse in [true, false] {
        let partial = lf.clone().select([col("category")]).limit(5);
        let q = lf
            .clone()
            .join(
                partial,
                [col("category")],
                [col("category")],
                JoinType::Inner.into(),
            )?
            .with_comm_subplan_elim(cse);
        let out = q.collect()?;
        assert_eq!(
            out.get_column_names(),
            &["category", "calories", "fats_g", "sugars_g"]
        );
    }
    Ok(())
}

#[test]
#[cfg(all(feature = "regex", feature = "concat_str"))]
fn concat_str_regex_expansion() -> PolarsResult<()> {
    let df = df![
        "a"=> [1, 1, 1],
        "b_a_1"=> ["a--", "", ""],
        "b_a_2"=> ["", "b--", ""],
        "b_a_3"=> ["", "", "c--"]
    ]?
    .lazy();
    let out = df
        .select([concat_str([col(r"^b_a_\d$")], ";", false).alias("concatenated")])
        .collect()?;
    let s = out.column("concatenated")?;
    assert_eq!(
        s,
        &Column::new("concatenated".into(), ["a--;;", ";b--;", ";;c--"])
    );

    Ok(())
}

#[test]
fn test_coalesce_toggle_projection_pushdown() -> PolarsResult<()> {
    // Test that the optimizer toggle coalesce to true if the non-coalesced column isn't used.
    let q1 = df!["a" => [1],
        "b" => [2]
    ]?
    .lazy();

    let q2 = df!["a" => [1],
        "c" => [2]
    ]?
    .lazy();

    let plan = q1
        .join(
            q2,
            [col("a")],
            [col("a")],
            JoinArgs {
                how: JoinType::Left,
                coalesce: JoinCoalesce::KeepColumns,
                ..Default::default()
            },
        )?
        .select([col("a"), col("b")])
        .to_alp_optimized()?;

    let node = plan.lp_top;
    let lp_arena = plan.lp_arena;

    assert!(lp_arena.iter(node).all(|(_, plan)| match plan {
        IR::Join { options, .. } => options.args.should_coalesce(),
        _ => true,
    }));

    Ok(())
}

#[test]
fn test_select_hconcat_pushdown_non_strict_25263() -> PolarsResult<()> {
    let df_a = df![
        "a" => [1, 2, 2],
        "b" => [4, 5, 6],
    ]?
    .lazy();

    let df_b = df![
        "d" => [1, 2],
    ]?
    .lazy();

    // not strict: we read a single column from `df_a` to ensure that the concat output
    // has the correct height
    let lf = concat_lf_horizontal([df_a, df_b], Default::default())?.select([col("d")]);
    let plan = lf.clone().to_alp_optimized()?;

    let node = plan.lp_top;
    let lp_arena = plan.lp_arena;

    assert!(lp_arena.iter(node).all(|(_, plan)| match plan {
        IR::DataFrameScan {
            schema,
            output_schema,
            ..
        } => {
            // make sure that for `df_a` we apply a projection pushdown to only read a single column
            if schema.contains("a") {
                assert_eq!(output_schema.as_ref().unwrap().len(), 1);
            }
            true
        },
        _ => true,
    }));

    let out = lf.collect()?;
    assert_eq!(
        out,
        df![
            "d" => [Some(1), Some(2), None]
        ]?
    );

    Ok(())
}

#[test]
fn test_join_lsuffix_and_rsuffix() -> PolarsResult<()> {
    let df_bob = df![
        "Date" => [1, 2, 3],
        "Score" => [8, 2, 4],
    ]?;
    let df_mike = df![
        "Date" => [1, 2, 3],
        "Score" => [2, 8, 6],
    ]?;

    // Both lsuffix and suffix (rsuffix) specified.
    let out = df_bob
        .clone()
        .lazy()
        .join_builder()
        .with(df_mike.clone().lazy())
        .left_on([col("Date")])
        .right_on([col("Date")])
        .lsuffix("_Bob")
        .suffix("_Mike")
        .finish()?
        .collect()?;
    assert_eq!(
        out,
        df![
            "Date" => [1, 2, 3],
            "Score_Bob" => [8, 2, 4],
            "Score_Mike" => [2, 8, 6],
        ]?
    );

    // Only lsuffix specified: right column keeps its original name.
    let out = df_bob
        .clone()
        .lazy()
        .join_builder()
        .with(df_mike.clone().lazy())
        .left_on([col("Date")])
        .right_on([col("Date")])
        .lsuffix("_Bob")
        .finish()?
        .collect()?;
    assert_eq!(
        out,
        df![
            "Date" => [1, 2, 3],
            "Score_Bob" => [8, 2, 4],
            "Score" => [2, 8, 6],
        ]?
    );

    // Non-coalesced join suffixes colliding key columns on both sides.
    let out = df_bob
        .clone()
        .lazy()
        .join_builder()
        .with(df_mike.clone().lazy())
        .left_on([col("Date")])
        .right_on([col("Date")])
        .coalesce(JoinCoalesce::KeepColumns)
        .lsuffix("_Bob")
        .suffix("_Mike")
        .finish()?
        .collect()?;
    assert_eq!(
        out,
        df![
            "Date_Bob" => [1, 2, 3],
            "Score_Bob" => [8, 2, 4],
            "Date_Mike" => [1, 2, 3],
            "Score_Mike" => [2, 8, 6],
        ]?
    );

    // Right join coalesced + lsuffix.
    let out = df_bob
        .clone()
        .lazy()
        .join_builder()
        .with(df_mike.clone().lazy())
        .left_on([col("Date")])
        .right_on([col("Date")])
        .how(JoinType::Right)
        .lsuffix("_Bob")
        .suffix("_Mike")
        .finish()?
        .collect()?;
    assert_eq!(
        out,
        df![
            "Score_Bob" => [8, 2, 4],
            "Date" => [1, 2, 3],
            "Score_Mike" => [2, 8, 6],
        ]?
    );

    // Full join coalesced + lsuffix.
    let df_left_full = df![
        "Date" => [1, 2],
        "Score" => [8, 2],
    ]?;
    let df_right_full = df![
        "Date" => [2, 3],
        "Score" => [8, 6],
    ]?;
    let out = df_left_full
        .lazy()
        .join_builder()
        .with(df_right_full.lazy())
        .left_on([col("Date")])
        .right_on([col("Date")])
        .how(JoinType::Full)
        .coalesce(JoinCoalesce::CoalesceColumns)
        .lsuffix("_Bob")
        .suffix("_Mike")
        .finish()?
        .sort(["Date"], Default::default())
        .collect()?;
    assert_eq!(
        out,
        df![
            "Date" => [1, 2, 3],
            "Score_Bob" => [Some(8), Some(2), None],
            "Score_Mike" => [None, Some(8), Some(6)],
        ]?
    );

    // Same non-empty suffix on both sides errors.
    let err = df_bob
        .clone()
        .lazy()
        .join_builder()
        .with(df_mike.clone().lazy())
        .left_on([col("Date")])
        .right_on([col("Date")])
        .lsuffix("_same")
        .suffix("_same")
        .finish()?
        .collect()
        .unwrap_err();
    assert!(
        err.to_string().contains("Score_same"),
        "unexpected error: {err:?}"
    );

    Ok(())
}

#[test]
fn test_join_lsuffix_optimizer_pushdown() -> PolarsResult<()> {
    let left = df![
        "k" => [1, 2, 3, 4],
        "v" => [10, 20, 30, 40],
        "extra_l" => [100, 200, 300, 400],
    ]?;
    let right = df![
        "k" => [1, 2, 3, 4],
        "v" => [1, 20, 3, 40],
        "extra_r" => [5, 6, 7, 8],
    ]?;

    // Predicate pushdown on both left-suffixed and right-suffixed columns, plus projection pushdown.
    let out = left
        .clone()
        .lazy()
        .join_builder()
        .with(right.clone().lazy())
        .left_on([col("k")])
        .right_on([col("k")])
        .lsuffix("_l")
        .suffix("_r")
        .finish()?
        .filter(col("v_l").gt(lit(15)).and(col("v_r").lt(lit(30))))
        .select([col("k"), col("v_l"), col("extra_l")])
        .collect()?;
    assert_eq!(
        out,
        df![
            "k" => [2, 3],
            "v_l" => [20, 30],
            "extra_l" => [200, 300],
        ]?
    );

    // Projection pushdown drops right `v`, removing collision on left `v` so `v_l` is un-suffixed cleanly.
    let out = left
        .lazy()
        .join_builder()
        .with(right.lazy())
        .left_on([col("k")])
        .right_on([col("k")])
        .lsuffix("_l")
        .suffix("_r")
        .finish()?
        .select([col("k"), col("v_l"), col("extra_r")])
        .collect()?;
    assert_eq!(
        out,
        df![
            "k" => [1, 2, 3, 4],
            "v_l" => [10, 20, 30, 40],
            "extra_r" => [5, 6, 7, 8],
        ]?
    );

    Ok(())
}
