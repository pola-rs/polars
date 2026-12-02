//! The facts of a Parquet scan and the order rule for the nodes that use them.

use std::path::PathBuf;

use polars_defs::join::MaintainOrderJoin;
use polars_plan::plans::expr_ir::ExprIR;
use polars_plan::plans::{
    FactPath, IRPlanSorted, IRSorted, OrderKind, are_keys_sorted_any_modulo_constants, is_sorted,
};

use super::*;

/// A Parquet file that is deleted when dropped.
struct TempFile(PathBuf);

impl TempFile {
    fn new(name: &str, df: &mut DataFrame, row_group_size: usize) -> Self {
        let path = std::env::temp_dir().join(format!(
            "polars-scan-sortedness-{}-{name}.parquet",
            std::process::id()
        ));
        let f = std::fs::File::create(&path).unwrap();
        ParquetWriter::new(f)
            .with_row_group_size(Some(row_group_size))
            .finish(df)
            .unwrap();
        Self(path)
    }

    fn scan(&self) -> LazyFrame {
        LazyFrame::scan_parquet(
            PlRefPath::new(self.0.to_str().unwrap()),
            ScanArgsParquet::default(),
        )
        .unwrap()
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// `a` ascending, `b` unordered, `c` constant, over two row groups.
fn sorted_file(name: &str) -> TempFile {
    let mut df = df!(
        "a" => [1, 1, 2, 3, 3, 4],
        "b" => [3, 1, 2, 9, 5, 4],
        "c" => [7, 7, 7, 7, 7, 7],
    )
    .unwrap()
    .sort(["a"], Default::default())
    .unwrap();
    TempFile::new(name, &mut df, 3)
}

fn unsorted_file(name: &str) -> TempFile {
    let mut df = df!("a" => [3, 1, 2, 1, 5, 4], "b" => [6, 2, 5, 1, 4, 3]).unwrap();
    TempFile::new(name, &mut df, 3)
}

fn scan_facts(q: LazyFrame) -> (Option<IRSorted>, IRPlan) {
    let plan = q.to_alp().unwrap();
    let sorted = is_sorted(plan.lp_top, &plan.lp_arena, &plan.expr_arena);
    (sorted, plan)
}

fn scan_nodes(plan: &IRPlan) -> Vec<(Node, bool)> {
    plan.lp_arena
        .iter(plan.lp_top)
        .filter_map(|(node, ir)| match ir {
            IR::Scan { maintain_order, .. } => Some((node, *maintain_order)),
            _ => None,
        })
        .collect()
}

#[test]
fn test_scan_of_a_polars_file_has_inferred_facts() {
    let file = sorted_file("facts");
    let (sorted, _) = scan_facts(file.scan());
    let sorted = sorted.expect("the footer states the order");
    assert_eq!(sorted.list.len(), 1);
    assert_eq!(sorted.list[0].column.as_str(), "a");
    assert_eq!(sorted.list[0].kind, OrderKind::Asc);
    // Inferred, not stated: a group_by doesn't take it before the sorted group_by is fast.
    assert!(!sorted.list[0].stated);
    assert!(sorted.is_constant("c") && !sorted.is_stated_constant("c"));
    assert!(!sorted.is_constant("b"));
}

#[test]
fn test_scan_without_footer_facts_has_none() {
    let file = unsorted_file("nofacts");
    let (sorted, _) = scan_facts(file.scan());
    assert!(sorted.is_none());
}

#[test]
fn test_scan_that_may_reorder_keeps_only_constants() {
    let file = sorted_file("reorder");
    let (_, mut plan) = scan_facts(file.scan());
    for (node, _) in scan_nodes(&plan) {
        if let IR::Scan { maintain_order, .. } = plan.lp_arena.get_mut(node) {
            *maintain_order = false;
        }
    }
    let sorted = is_sorted(plan.lp_top, &plan.lp_arena, &plan.expr_arena).unwrap();
    assert!(sorted.list.is_empty());
    assert!(sorted.is_constant("c"));
}

#[test]
fn test_scan_facts_follow_the_projection() {
    let file = sorted_file("projection");
    let (sorted, _) = scan_facts(file.scan().select([col("b"), col("c")]));
    let sorted = sorted.unwrap();
    assert!(sorted.list.is_empty());
    assert!(sorted.is_constant("c"));
}

#[test]
fn test_scan_of_several_files_has_no_facts() {
    let (f1, f2) = (sorted_file("multi-1"), sorted_file("multi-2"));
    let q = LazyFrame::scan_parquet_files(
        vec![
            PlRefPath::new(f1.0.to_str().unwrap()),
            PlRefPath::new(f2.0.to_str().unwrap()),
        ]
        .into(),
        ScanArgsParquet::default(),
    )
    .unwrap();
    let (sorted, _) = scan_facts(q);
    assert!(sorted.is_none());
}

fn unique_a(lf: LazyFrame) -> LazyFrame {
    lf.unique(
        Some(Selector::ByName {
            names: ["a".into()].into(),
            strict: true,
        }),
        UniqueKeepStrategy::Any,
    )
}

fn node_path(plan: &IRPlan, is_node: fn(&IR) -> bool) -> Option<FactPath> {
    let sortedness = IRPlanSorted::resolve(plan.lp_top, &plan.lp_arena, &plan.expr_arena);
    let (_, ir) = plan
        .lp_arena
        .iter(plan.lp_top)
        .find(|(_, ir)| is_node(ir))
        .unwrap();
    FactPath::select(ir, &plan.lp_arena, &plan.expr_arena, &sortedness)
}

fn distinct_path(plan: &IRPlan) -> Option<FactPath> {
    node_path(plan, |ir| matches!(ir, IR::Distinct { .. }))
}

fn group_by_path(plan: &IRPlan) -> Option<FactPath> {
    node_path(plan, |ir| matches!(ir, IR::GroupBy { .. }))
}

#[test]
fn test_unique_on_a_sorted_scan_pins_the_scan_order() {
    let file = sorted_file("pin");
    let plan = unique_a(file.scan()).to_alp_optimized().unwrap();
    // The facts hold after the order pass, so lowering selects the parted unique.
    assert_eq!(distinct_path(&plan), Some(FactPath::PartedUnique));
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| *ordered));
}

#[test]
fn test_unique_on_a_scan_without_facts_leaves_the_scan_unordered() {
    let file = unsorted_file("nopin");
    let plan = unique_a(file.scan()).to_alp_optimized().unwrap();
    assert_eq!(distinct_path(&plan), None);
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| !*ordered));
}

#[test]
fn test_unique_on_other_keys_does_not_pin_the_order() {
    // Sorted on `a` says nothing of `b`: the scan may reorder.
    let file = sorted_file("otherkey");
    let q = file.scan().unique(
        Some(Selector::ByName {
            names: ["b".into()].into(),
            strict: true,
        }),
        UniqueKeepStrategy::Any,
    );
    let plan = q.to_alp_optimized().unwrap();
    assert_eq!(distinct_path(&plan), None);
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| !*ordered));
}

#[test]
fn test_group_by_on_a_sorted_scan_selects_the_sorted_path_and_pins_the_scan() {
    let file = sorted_file("groupby");
    let q = file.scan().group_by([col("a")]).agg([col("b").sum()]);
    let plan = q.to_alp_optimized().unwrap();
    assert_eq!(group_by_path(&plan), Some(FactPath::SortedGroupBy));
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| *ordered));

    // Constants may be anywhere in the keys.
    let q = file
        .scan()
        .group_by([col("c"), col("a")])
        .agg([col("b").sum()]);
    let plan = q.to_alp_optimized().unwrap();
    assert_eq!(group_by_path(&plan), Some(FactPath::SortedGroupBy));
}

#[test]
fn test_group_by_on_other_keys_or_without_facts_leaves_the_scan_unordered() {
    // Sorted on `a` says nothing of `b`.
    let file = sorted_file("groupby-other");
    let q = file.scan().group_by([col("b")]).agg([col("a").sum()]);
    let plan = q.to_alp_optimized().unwrap();
    assert_eq!(group_by_path(&plan), None);
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| !*ordered));

    let file = unsorted_file("groupby-nofacts");
    let q = file.scan().group_by([col("a")]).agg([col("b").sum()]);
    let plan = q.to_alp_optimized().unwrap();
    assert_eq!(group_by_path(&plan), None);
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| !*ordered));
}

#[test]
fn test_group_by_does_not_pin_what_gives_its_facts_without_the_scan_order() {
    // The sort gives the order whatever the scan does: the scan stays unordered. (A stable
    // group_by keeps the sort: an unordered one drops it, and the fact with it.)
    let file = sorted_file("groupby-sort");
    let q = file
        .scan()
        .sort(["b"], Default::default())
        .group_by_stable([col("b")])
        .agg([col("a").sum()]);
    let plan = q.to_alp_optimized().unwrap();
    assert_eq!(group_by_path(&plan), Some(FactPath::SortedGroupBy));
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| !*ordered));
}

#[test]
fn test_distinct_fallback_takes_inferred_facts() {
    // `keep: none` is not a parted unique: the lowering falls back to a group_by, whose sorted
    // path takes the inferred facts of the scan. The stable unique observes the order, so the
    // scan stays ordered and the fact is there.
    let file = sorted_file("distinct-fallback");
    let q = file.scan().unique_stable(
        Some(Selector::ByName {
            names: ["a".into()].into(),
            strict: true,
        }),
        UniqueKeepStrategy::None,
    );
    let mut plan = q.to_alp_optimized().unwrap();
    assert_eq!(distinct_path(&plan), None);
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| *ordered));

    let sortedness =
        IRPlanSorted::resolve_all(&[plan.lp_top], &plan.lp_arena, &plan.expr_arena, false);
    let (_, ir) = plan
        .lp_arena
        .iter(plan.lp_top)
        .find(|(_, ir)| matches!(ir, IR::Distinct { .. }))
        .unwrap();
    let IR::Distinct { input, .. } = ir else {
        unreachable!()
    };
    let input = *input;
    let keys = [ExprIR::from_column_name("a".into(), &mut plan.expr_arena)];
    let schema = plan.lp_arena.get(input).schema(&plan.lp_arena);
    let is_sorted = |stated_only| {
        are_keys_sorted_any_modulo_constants(
            sortedness.get(input),
            &keys,
            &plan.expr_arena,
            schema.as_ref(),
            stated_only,
        )
        .is_some()
    };
    assert!(is_sorted(false));
    assert!(!is_sorted(true));
}

#[test]
fn test_unique_does_not_pin_what_gives_its_facts_without_the_scan_order() {
    // A sort, a group_by output: their facts don't depend on a scan's order, so the unordered
    // consumer still lets the order pass drop the sort and the group_by's order.
    let q = df!("a" => [3, 1, 2, 1], "b" => [1, 2, 3, 4])
        .unwrap()
        .lazy()
        .sort(["a"], Default::default());
    let plan = unique_a(q).to_alp_optimized().unwrap();
    assert!(
        !plan
            .lp_arena
            .iter(plan.lp_top)
            .any(|(_, ir)| matches!(ir, IR::Sort { .. }))
    );

    let q = df!("a" => [3, 1, 2, 1], "b" => [1, 2, 3, 4])
        .unwrap()
        .lazy()
        .group_by_stable([col("a")])
        .agg([col("b").sum()]);
    let plan = unique_a(q).to_alp_optimized().unwrap();
    assert!(
        plan.lp_arena
            .iter(plan.lp_top)
            .any(|(_, ir)| matches!(ir, IR::GroupBy { maintain_order, .. } if !*maintain_order))
    );
}

fn abc() -> LazyFrame {
    df!(
        "a" => [1, 1, 1, 2, 2, 3],
        "b" => [1, 1, 2, 1, 2, 1],
        "c" => [1, 2, 3, 4, 5, 6],
    )
    .unwrap()
    .lazy()
}

/// The path of the group_by of `keys` over `lf`, from the plan as converted (the order pass would
/// drop the sort below an unordered group_by).
fn parted_group_by_path(lf: LazyFrame, keys: Vec<Expr>) -> Option<FactPath> {
    let plan = lf
        .group_by(keys)
        .agg([col("c").sum().alias("s")])
        .to_alp()
        .unwrap();
    group_by_path(&plan)
}

#[test]
fn test_group_by_on_parted_keys_selects_the_sorted_path() {
    let sorted_ab = || abc().sort(["a", "b"], Default::default());
    // Sorted, in the order of the list.
    assert_eq!(
        parted_group_by_path(sorted_ab(), vec![col("a"), col("b")]),
        Some(FactPath::SortedGroupBy)
    );
    // The same set in another order: parted, not sorted.
    assert_eq!(
        parted_group_by_path(sorted_ab(), vec![col("b"), col("a")]),
        Some(FactPath::SortedGroupBy)
    );
    // Constants are skipped in the keys and the order.
    let sorted_acb = abc()
        .sort(["a", "c", "b"], Default::default())
        .with_columns([lit(7).alias("k")]);
    assert_eq!(
        parted_group_by_path(sorted_acb.clone(), vec![col("c"), col("k"), col("a")]),
        Some(FactPath::SortedGroupBy)
    );
    // A parted set of a group_by output, in any order.
    let grouped = abc().group_by([col("a"), col("b")]).agg([col("c").sum()]);
    assert_eq!(
        parted_group_by_path(grouped, vec![col("b"), col("a")]),
        Some(FactPath::SortedGroupBy)
    );
}

#[test]
fn test_group_by_on_keys_that_are_not_parted_or_all_constant_is_refused() {
    let sorted_ab = || abc().sort(["a", "b"], Default::default());
    // Not a prefix of the order as a set.
    assert_eq!(parted_group_by_path(sorted_ab(), vec![col("b")]), None);
    assert_eq!(
        parted_group_by_path(sorted_ab(), vec![col("a"), col("c")]),
        None
    );
    // Every row has the same key.
    let constant = abc()
        .sort(["a", "b"], Default::default())
        .with_columns([lit(7).alias("k")]);
    assert_eq!(parted_group_by_path(constant.clone(), vec![col("k")]), None);
    assert_eq!(
        parted_group_by_path(constant, vec![col("k"), col("k").alias("k2")]),
        None
    );
    // Expression keys are only taken when sorted (and row aligned), not as a parted set.
    assert_eq!(
        parted_group_by_path(
            sorted_ab(),
            vec![
                col("b").cast(DataType::Int64),
                col("a").cast(DataType::Int64)
            ]
        ),
        None
    );
    assert_eq!(
        parted_group_by_path(
            sorted_ab(),
            vec![
                col("a").cast(DataType::Int64),
                col("b").cast(DataType::Int64)
            ]
        ),
        Some(FactPath::SortedGroupBy)
    );
}

fn distinct_paths(plan: &IRPlan) -> Vec<Option<FactPath>> {
    let sortedness =
        IRPlanSorted::resolve_all(&[plan.lp_top], &plan.lp_arena, &plan.expr_arena, false);
    plan.lp_arena
        .iter(plan.lp_top)
        .filter(|(_, ir)| matches!(ir, IR::Distinct { .. }))
        .map(|(_, ir)| FactPath::select(ir, &plan.lp_arena, &plan.expr_arena, &sortedness))
        .collect()
}

fn left_join_keeping_order(lf: LazyFrame) -> LazyFrame {
    let right = df!("a" => [1, 2, 3], "r" => [10, 20, 30]).unwrap().lazy();
    lf.join_builder()
        .with(right)
        .left_on([col("a")])
        .right_on([col("a")])
        .how(JoinType::Left)
        .maintain_order(MaintainOrderJoin::Left)
        .finish()
        .unwrap()
}

fn join_flags(plan: &IRPlan) -> Vec<MaintainOrderJoin> {
    plan.lp_arena
        .iter(plan.lp_top)
        .filter_map(|(_, ir)| match ir {
            IR::Join { options, .. } => Some(options.args.maintain_order),
            _ => None,
        })
        .collect()
}

#[test]
fn test_fact_path_does_not_keep_the_order_of_a_join() {
    // The unique would use the order of the scan, but only through a join that keeps its left
    // order for nothing else: keeping that order costs more than the parted unique saves.
    let file = sorted_file("joinpin");
    let plan = unique_a(left_join_keeping_order(file.scan()))
        .to_alp_optimized()
        .unwrap();
    assert_eq!(distinct_paths(&plan), vec![None]);
    assert_eq!(join_flags(&plan), vec![MaintainOrderJoin::None]);
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| !*ordered));
}

#[test]
fn test_fact_path_does_not_keep_the_order_of_a_distinct() {
    let file = sorted_file("distinctpin");
    let inner = file.scan().unique_stable(
        Some(Selector::ByName {
            names: ["a".into(), "b".into()].into(),
            strict: true,
        }),
        UniqueKeepStrategy::Any,
    );
    let plan = unique_a(inner).to_alp_optimized().unwrap();
    assert_eq!(distinct_paths(&plan), vec![None, None]);
    assert!(plan.lp_arena.iter(plan.lp_top).all(|(_, ir)| !matches!(
        ir,
        IR::Distinct { options, .. } if options.maintain_order
    )));
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| !*ordered));
}

#[test]
fn test_fact_path_through_a_filter_pins_the_scan() {
    let file = sorted_file("filterpin");
    let plan = unique_a(file.scan().filter(col("b").gt(lit(1))))
        .to_alp_optimized()
        .unwrap();
    assert_eq!(distinct_paths(&plan), vec![Some(FactPath::PartedUnique)]);
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| *ordered));
}

#[test]
fn test_fact_path_uses_a_join_order_kept_for_another_consumer() {
    // The order of the join is observed by a `cum_sum` in the other branch of the shared join:
    // it is kept whatever the unique does, so the fact holds and the unique takes its path.
    let file = sorted_file("joinobserved");
    let j = left_join_keeping_order(file.scan());
    let observed = j.clone().select([col("b").cum_sum(false).alias("a")]);
    let q = concat(
        [unique_a(j).select([col("a")]), observed],
        UnionArgs::default(),
    )
    .unwrap();
    let plan = q.to_alp_optimized().unwrap();
    assert_eq!(distinct_paths(&plan), vec![Some(FactPath::PartedUnique)]);
    // The shared join is reached from both branches.
    assert!(
        join_flags(&plan)
            .iter()
            .all(|f| *f == MaintainOrderJoin::Left)
    );
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| *ordered));
}

fn group_by_paths(plan: &IRPlan) -> Vec<Option<FactPath>> {
    let sortedness =
        IRPlanSorted::resolve_all(&[plan.lp_top], &plan.lp_arena, &plan.expr_arena, false);
    plan.lp_arena
        .iter(plan.lp_top)
        .filter(|(_, ir)| matches!(ir, IR::GroupBy { .. }))
        .map(|(_, ir)| FactPath::select(ir, &plan.lp_arena, &plan.expr_arena, &sortedness))
        .collect()
}

#[test]
fn test_sorted_group_by_does_not_keep_the_order_of_a_join() {
    let file = sorted_file("groupby-joinpin");
    let q = left_join_keeping_order(file.scan())
        .group_by([col("a")])
        .agg([col("b").sum()]);
    let plan = q.to_alp_optimized().unwrap();
    assert_eq!(group_by_paths(&plan), vec![None]);
    assert_eq!(join_flags(&plan), vec![MaintainOrderJoin::None]);
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| !*ordered));
}

#[test]
fn test_sorted_group_by_does_not_keep_the_order_of_a_group_by() {
    let file = sorted_file("groupby-gbpin");
    let q = file
        .scan()
        .group_by_stable([col("a"), col("b")])
        .agg([col("c").sum()])
        .group_by([col("a")])
        .agg([col("c").sum()]);
    let plan = q.to_alp_optimized().unwrap();
    assert!(
        plan.lp_arena
            .iter(plan.lp_top)
            .all(|(_, ir)| !matches!(ir, IR::GroupBy { maintain_order, .. } if *maintain_order))
    );
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| !*ordered));
}

#[test]
fn test_sorted_group_by_through_a_filter_pins_the_scan() {
    let file = sorted_file("groupby-filterpin");
    let q = file
        .scan()
        .filter(col("b").gt(lit(1)))
        .group_by([col("a")])
        .agg([col("c").sum()]);
    let plan = q.to_alp_optimized().unwrap();
    assert_eq!(group_by_paths(&plan), vec![Some(FactPath::SortedGroupBy)]);
    assert!(scan_nodes(&plan).iter().all(|(_, ordered)| *ordered));
}
