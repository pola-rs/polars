//! Joins that only output some of their columns.
//!
//! The kernels get their keys as separate [`Series`], and only use the input frames to gather the
//! output from. Removing the unused columns from the inputs is thus enough to never gather them,
//! even if they are also (part of) a key.
use polars_defs::join::{JoinArgs, JoinCoalesce, JoinType};

use super::*;
use crate::unique_column_name;

/// The inputs of a join without the columns that are not needed for its output.
struct NarrowedInputs {
    left: DataFrame,
    /// The columns have their output names already, as whether a column is suffixed depends on
    /// left columns that may have been removed.
    right: DataFrame,
    /// Pairs of left and right columns that have to be coalesced after a full join.
    to_coalesce: Vec<(PlSmallStr, PlSmallStr)>,
}

/// Joins and outputs only the columns `names`, which are names in the output of the full join.
#[allow(clippy::too_many_arguments)]
pub(super) fn join_with_projection(
    left: &DataFrame,
    right: &DataFrame,
    selected_left: Vec<Series>,
    selected_right: Vec<Series>,
    mut args: JoinArgs,
    options: Option<JoinTypeOptions>,
    check_rechunk: bool,
    verbose: bool,
    names: &[PlSmallStr],
) -> PolarsResult<DataFrame> {
    // The predicate of a filtered cross join may read any column and is evaluated inside of the
    // kernel, so there the columns are only dropped from the result.
    let inputs = if matches!(options, Some(JoinTypeOptions::Cross(_))) {
        None
    } else {
        narrow_inputs(left, right, &selected_left, &selected_right, &args, names)?
    };

    let Some(NarrowedInputs {
        left,
        right,
        to_coalesce,
    }) = inputs
    else {
        return left
            ._join_impl(
                right,
                selected_left,
                selected_right,
                args,
                options,
                check_rechunk,
                verbose,
                None,
            )?
            .select(names);
    };

    // The columns that are coalesced away are already removed, or in `to_coalesce`.
    args.coalesce = JoinCoalesce::KeepColumns;
    let mut df = left._join_impl(
        &right,
        selected_left,
        selected_right,
        args,
        options,
        check_rechunk,
        verbose,
        None,
    )?;

    if !to_coalesce.is_empty() {
        let (keys_left, keys_right): (Vec<_>, Vec<_>) = to_coalesce.into_iter().unzip();
        df = _coalesce_full_join(df, &keys_left, &keys_right, None, &left);
    }

    // The asof `by` columns may still have to be dropped.
    df.select(names)
}

/// Returns `None` if the inputs cannot be narrowed.
fn narrow_inputs(
    left: &DataFrame,
    right: &DataFrame,
    selected_left: &[Series],
    selected_right: &[Series],
    args: &JoinArgs,
    names: &[PlSmallStr],
) -> PolarsResult<Option<NarrowedInputs>> {
    let coalesce = args.should_coalesce();

    // The input columns that are not in the output of the full join.
    let mut left_removed = PlHashSet::new();
    let mut right_removed = PlHashSet::new();
    // The input columns that the kernel looks up by name.
    #[cfg_attr(not(feature = "asof_join"), allow(unused_mut))]
    let mut left_by: &[PlSmallStr] = &[];
    #[cfg_attr(not(feature = "asof_join"), allow(unused_mut))]
    let mut right_by: &[PlSmallStr] = &[];

    match &args.how {
        JoinType::Inner | JoinType::Left | JoinType::Full if coalesce => {
            right_removed.extend(selected_right.iter().map(|s| s.name()));
        },
        JoinType::Right if coalesce => {
            left_removed.extend(selected_left.iter().map(|s| s.name()));
        },
        #[cfg(feature = "semi_anti_join")]
        JoinType::Semi | JoinType::Anti => {
            right_removed.extend(right.columns().iter().map(|c| c.name()));
        },
        #[cfg(feature = "asof_join")]
        JoinType::AsOf(options) => {
            left_by = options.left_by.as_deref().unwrap_or_default();
            right_by = options.right_by.as_deref().unwrap_or_default();
            right_removed.extend(right_by);
            // Keys with a different name are not coalesced, as their values can differ.
            if coalesce && selected_left[0].name() == selected_right[0].name() {
                right_removed.insert(selected_right[0].name());
            }
        },
        _ => {},
    }

    let left_output = left
        .columns()
        .iter()
        .map(|c| c.name())
        .filter(|name| !left_removed.contains(name))
        .collect::<PlHashSet<_>>();

    // Output name to input name.
    let mut right_output = PlHashMap::with_capacity(right.width());
    for name in right.columns().iter().map(|c| c.name()) {
        if right_removed.contains(name) {
            continue;
        }
        let output_name = if left_output.contains(name) {
            _join_suffix_name(name, args.suffix())
        } else {
            name.clone()
        };
        if left_output.contains(&output_name)
            || right_output.insert(output_name, name.clone()).is_some()
        {
            // Let the full join raise the duplicate error.
            return Ok(None);
        }
    }

    let mut left_names = PlIndexSet::with_capacity(names.len());
    let mut right_names = PlIndexMap::with_capacity(names.len());
    for name in names {
        if left_output.contains(name) {
            left_names.insert(name.clone());
        } else if let Some(input_name) = right_output.get(name) {
            right_names.insert(name.clone(), input_name.clone());
        } else {
            return Ok(None);
        }
    }

    let mut to_coalesce = Vec::new();
    if coalesce && args.how == JoinType::Full {
        for (l, r) in selected_left.iter().zip(selected_right) {
            // A key that is not output does not have to be coalesced.
            if left_names.contains(l.name()) {
                let tmp_name = unique_column_name();
                right_names.insert(tmp_name.clone(), r.name().clone());
                to_coalesce.push((l.name().clone(), tmp_name));
            }
        }
    }

    left_names.extend(left_by.iter().cloned());
    for name in right_by {
        if right_names.insert(name.clone(), name.clone()).is_some() {
            // A `by` column has the output name of another column.
            return Ok(None);
        }
    }

    let mut right_columns = right.select_to_vec(right_names.values())?;
    for (c, name) in right_columns.iter_mut().zip(right_names.into_keys()) {
        c.rename(name);
    }

    Ok(Some(NarrowedInputs {
        left: left.select(left_names)?,
        // The height has to be kept, even if there are no columns left.
        right: DataFrame::new(right.height(), right_columns)?,
        to_coalesce,
    }))
}

#[cfg(test)]
mod tests {
    use polars_core::df;
    use polars_defs::join::{CrossJoinOptions, JoinValidation, MaintainOrderJoin};
    use polars_utils::slice_enum::Slice;

    use super::*;

    const COALESCE: [JoinCoalesce; 3] = [
        JoinCoalesce::JoinSpecific,
        JoinCoalesce::CoalesceColumns,
        JoinCoalesce::KeepColumns,
    ];
    const ORDERS: [MaintainOrderJoin; 5] = [
        MaintainOrderJoin::None,
        MaintainOrderJoin::Left,
        MaintainOrderJoin::Right,
        MaintainOrderJoin::LeftRight,
        MaintainOrderJoin::RightLeft,
    ];

    fn hows() -> Vec<JoinType> {
        vec![
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
            #[cfg(feature = "semi_anti_join")]
            JoinType::Semi,
            #[cfg(feature = "semi_anti_join")]
            JoinType::Anti,
        ]
    }

    fn left() -> DataFrame {
        df!(
            "k" => [Some(1), Some(2), Some(2), None, Some(4), Some(7)],
            "x" => [Some(1), Some(1), Some(2), Some(3), None, Some(7)],
            "a" => ["a", "b", "c", "d", "e", "f"],
        )
        .unwrap()
    }

    /// `k` and `x` collide with the left columns, `r` does not.
    fn right() -> DataFrame {
        df!(
            "b" => [1.0, 2.0, 3.0, 4.0, 5.0],
            "x" => [Some(1), Some(1), None, Some(3), Some(4)],
            "k" => [Some(2), Some(2), None, Some(1), Some(9)],
            "r" => [Some(1), Some(2), Some(2), None, Some(8)],
        )
        .unwrap()
    }

    fn keys(df: &DataFrame, names: &[&str]) -> Vec<Series> {
        df.select_to_vec(names)
            .unwrap()
            .into_iter()
            .map(|c| c.take_materialized_series())
            .collect()
    }

    /// The rows as sorted strings.
    fn sorted_rows(df: &DataFrame) -> Vec<String> {
        let mut rows = (0..df.height())
            .map(|i| {
                let row = df.columns().iter().map(|c| c.get(i).unwrap());
                format!("{:?}", row.collect::<Vec<_>>())
            })
            .collect::<Vec<_>>();
        rows.sort_unstable();
        rows
    }

    fn assert_equal(
        out: &DataFrame,
        expected: &DataFrame,
        args: &JoinArgs,
        options: &Option<JoinTypeOptions>,
    ) {
        let msg = || format!("{args:?} {:?}", expected.get_column_names());
        assert_eq!(out.schema(), expected.schema(), "{}", msg());
        assert_eq!(out.height(), expected.height(), "{}", msg());
        // The unmatched rows of a full join come out of a randomly seeded hash table, so its order
        // is only defined if the order of both sides is maintained.
        let has_defined_order = args.how != JoinType::Full
            || matches!(
                args.maintain_order,
                MaintainOrderJoin::LeftRight | MaintainOrderJoin::RightLeft
            )
            || matches!(options, Some(JoinTypeOptions::Cross(_)));
        if !has_defined_order {
            if args.slice.is_none() {
                assert_eq!(sorted_rows(out), sorted_rows(expected), "{}", msg());
            }
        } else {
            assert!(out.equals_missing(expected), "{}", msg());
        }
    }

    /// Checks that joining with a projection equals selecting from the full join. Returns whether
    /// the join succeeded.
    fn check(
        left: &DataFrame,
        right: &DataFrame,
        left_on: &[Series],
        right_on: &[Series],
        args: &JoinArgs,
        options: Option<JoinTypeOptions>,
    ) -> bool {
        let join = |projection: Option<&[PlSmallStr]>| {
            left._join_impl(
                right,
                left_on.to_vec(),
                right_on.to_vec(),
                args.clone(),
                options.clone(),
                true,
                false,
                projection,
            )
        };

        let full = match join(None) {
            Ok(full) => full,
            Err(err) => {
                let names = [left.columns()[0].name().clone()];
                let projected_err = join(Some(&names)).unwrap_err();
                assert_eq!(err.to_string(), projected_err.to_string(), "{args:?}");
                return false;
            },
        };

        let names = full.get_column_names_owned();
        let n = names.len();
        let mut projections = vec![names.clone(), names.iter().rev().cloned().collect()];
        for i in 0..n {
            projections.push(vec![names[i].clone()]);
            let mut without_i = names.clone();
            without_i.remove(i);
            projections.push(without_i);
        }
        for names in projections.iter().filter(|names| !names.is_empty()) {
            let out = join(Some(names)).unwrap();
            assert_equal(&out, &full.select(names).unwrap(), args, &options);
        }
        true
    }

    fn key_names() -> Vec<(Vec<&'static str>, Vec<&'static str>)> {
        vec![
            (vec!["k"], vec!["k"]),
            (vec!["k"], vec!["r"]),
            // The right key collides with a left column that is not a key.
            (vec!["k"], vec!["x"]),
            (vec!["k", "x"], vec!["k", "x"]),
            (vec!["k", "x"], vec!["x", "k"]),
            (vec!["k", "x"], vec!["k", "r"]),
            (vec!["k", "k"], vec!["k", "r"]),
        ]
    }

    #[test]
    fn test_projection_equi() {
        let (left, right) = (left(), right());
        for how in hows() {
            for coalesce in COALESCE {
                for order in ORDERS {
                    for (left_on, right_on) in key_names() {
                        for (nulls_equal, suffix) in [(false, None), (true, Some("_s".into()))] {
                            let mut args = JoinArgs::new(how.clone())
                                .with_coalesce(coalesce)
                                .with_maintain_order(order)
                                .with_suffix(suffix);
                            args.nulls_equal = nulls_equal;
                            let left_on = keys(&left, &left_on);
                            let right_on = keys(&right, &right_on);
                            assert!(check(&left, &right, &left_on, &right_on, &args, None));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_projection_equi_slice() {
        let (left, right) = (left(), right());
        for how in hows() {
            for coalesce in COALESCE {
                for order in ORDERS {
                    for (offset, len) in [(0i64, 3usize), (1, 2), (-2, 2), (0, 0), (100, 1)] {
                        for name in ["k", "r"] {
                            let mut args = JoinArgs::new(how.clone())
                                .with_coalesce(coalesce)
                                .with_maintain_order(order);
                            args.slice = Some(Slice::from((offset, len)));
                            let left_on = keys(&left, &["k"]);
                            let right_on = keys(&right, &[name]);
                            assert!(check(&left, &right, &left_on, &right_on, &args, None));
                        }
                    }
                }
            }
        }
    }

    /// The key is an expression, so its name can be that of a column with other values.
    #[test]
    fn test_projection_expression_keys() {
        let (left, right) = (left(), right());
        let left_on = [&keys(&left, &["k"])[0] + 1];
        let right_on = [&keys(&right, &["k"])[0] + 1];
        for how in hows() {
            for name in ["k", "x", "literal"] {
                let left_on = [left_on[0].clone().with_name(name.into())];
                let args = JoinArgs::new(how.clone()).with_coalesce(JoinCoalesce::KeepColumns);
                assert!(check(&left, &right, &left_on, &right_on, &args, None));
            }
        }
    }

    #[test]
    fn test_projection_validation() {
        use JoinValidation::*;

        let unique = df!("k" => [1, 2, 3], "u" => [4, 5, 6]).unwrap();
        let repeated = df!("k" => [1, 1, 3], "v" => [4, 5, 6]).unwrap();
        for how in [
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
        ] {
            for coalesce in COALESCE {
                for (left, right, validation, ok) in [
                    (&unique, &unique, OneToOne, true),
                    (&unique, &repeated, OneToOne, false),
                    (&repeated, &unique, OneToOne, false),
                    (&unique, &repeated, OneToMany, true),
                    (&repeated, &unique, OneToMany, false),
                    (&repeated, &unique, ManyToOne, true),
                    (&unique, &repeated, ManyToOne, false),
                    (&repeated, &repeated, ManyToMany, true),
                ] {
                    let mut args = JoinArgs::new(how.clone()).with_coalesce(coalesce);
                    args.validation = validation;
                    if validation.is_valid_join(&how).is_err() {
                        continue;
                    }
                    let (left_on, right_on) = (keys(left, &["k"]), keys(right, &["k"]));
                    // A right join is a flipped left join, that only validates one side.
                    let out = check(left, right, &left_on, &right_on, &args, None);
                    if how == JoinType::Inner {
                        assert_eq!(out, ok, "{args:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_projection_empty_and_chunked() {
        let (left, right) = (left(), right());
        let mut chunked_left = left.slice((0i64, 2usize));
        chunked_left
            .vstack_mut(&left.slice((2i64, 4usize)))
            .unwrap();
        let mut chunked_right = right.slice((0i64, 3usize));
        chunked_right
            .vstack_mut(&right.slice((3i64, 2usize)))
            .unwrap();
        // The chunks of the columns are not aligned.
        let mut misaligned_left = left.clone();
        misaligned_left
            .with_column(chunked_left.column("k").unwrap().clone())
            .unwrap();
        let mut misaligned_right = right.clone();
        misaligned_right
            .with_column(chunked_right.column("b").unwrap().clone())
            .unwrap();

        let lefts = [&left, &left.clear(), &chunked_left, &misaligned_left];
        let rights = [&right, &right.clear(), &chunked_right, &misaligned_right];
        for left in lefts {
            for right in rights {
                for how in hows() {
                    for coalesce in COALESCE {
                        let args = JoinArgs::new(how.clone()).with_coalesce(coalesce);
                        for (left_on, right_on) in key_names() {
                            let left_on = keys(left, &left_on);
                            let right_on = keys(right, &right_on);
                            assert!(check(left, right, &left_on, &right_on, &args, None));
                        }
                    }
                }
            }
        }
    }

    /// Large enough to gather in parallel.
    #[test]
    fn test_projection_large() {
        let n = 20_000i64;
        let left = df!(
            "k" => (0..n).map(|i| (i * 7919) % n).collect::<Vec<_>>(),
            "x" => (0..n).collect::<Vec<_>>(),
        )
        .unwrap();
        let right = df!(
            "k" => (0..n).map(|i| (i * 31) % (n / 4)).collect::<Vec<_>>(),
            "x" => (0..n).map(|i| i.to_string()).collect::<Vec<_>>(),
        )
        .unwrap();
        for how in hows() {
            for order in [MaintainOrderJoin::None, MaintainOrderJoin::LeftRight] {
                let args = JoinArgs::new(how.clone())
                    .with_coalesce(JoinCoalesce::CoalesceColumns)
                    .with_maintain_order(order);
                let (left_on, right_on) = (keys(&left, &["k"]), keys(&right, &["k"]));
                assert!(check(&left, &right, &left_on, &right_on, &args, None));
            }
        }
    }

    #[cfg(feature = "cross_join")]
    #[test]
    fn test_projection_cross() {
        let (left, right) = (left(), right());
        for order in ORDERS {
            for slice in [None, Some(Slice::Positive { offset: 3, len: 9 })] {
                let mut args = JoinArgs::new(JoinType::Cross).with_maintain_order(order);
                args.slice = slice;
                assert!(check(&left, &right, &[], &[], &args, None));
            }
        }
        // A side with many rows takes another path.
        let long = df!("l" => (0..500).collect::<Vec<_>>(), "m" => vec![1; 500]).unwrap();
        let args = JoinArgs::new(JoinType::Cross);
        assert!(check(&long, &right, &[], &[], &args, None));
        assert!(check(&left, &long, &[], &[], &args, None));
    }

    /// The predicate reads columns that are not output.
    #[test]
    fn test_projection_fused_predicate() {
        let predicate = Arc::new(|df: &DataFrame| {
            let l = df.column("x")?.as_materialized_series().clone();
            let r = df.column("x_right")?.as_materialized_series().clone();
            l.lt_eq(&r)
        });
        let (left, right) = (left(), right());
        let options = CrossJoinOptions { predicate };

        for coalesce in COALESCE {
            let args = JoinArgs::new(JoinType::Inner).with_coalesce(coalesce);
            let options = Some(JoinTypeOptions::FusedPredicate(options.clone()));
            let (left_on, right_on) = (keys(&left, &["k"]), keys(&right, &["k"]));
            assert!(check(&left, &right, &left_on, &right_on, &args, options));
        }

        #[cfg(feature = "cross_join")]
        for how in [
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
        ] {
            let args = JoinArgs::new(how);
            let options = Some(JoinTypeOptions::Cross(options.clone()));
            assert!(check(&left, &right, &[], &[], &args, options));
        }
    }

    #[cfg(feature = "asof_join")]
    #[test]
    fn test_projection_asof() {
        use polars_defs::join::{AsOfOptions, AsofStrategy};

        let left = df!(
            "t" => [1, 3, 5, 9],
            "g" => ["a", "b", "a", "b"],
            "v" => [1, 2, 3, 4],
        )
        .unwrap();
        let right = df!(
            "t" => [1, 2, 4, 8],
            "u" => [1, 3, 4, 9],
            "g" => ["a", "b", "a", "b"],
            "h" => ["b", "b", "a", "a"],
            "v" => [5, 6, 7, 8],
        )
        .unwrap();

        for strategy in [
            AsofStrategy::Backward,
            AsofStrategy::Forward,
            AsofStrategy::Nearest,
        ] {
            for by in [None, Some("g"), Some("h")] {
                for right_key in ["t", "u"] {
                    for coalesce in COALESCE {
                        for slice in [None, Some(Slice::Positive { offset: 1, len: 2 })] {
                            let options = AsOfOptions {
                                strategy,
                                left_by: by.map(|_| vec!["g".into()]),
                                right_by: by.map(|by| vec![by.into()]),
                                allow_eq: true,
                                ..Default::default()
                            };
                            let mut args = JoinArgs::new(JoinType::AsOf(Box::new(options)))
                                .with_coalesce(coalesce);
                            args.slice = slice;
                            let left_on = keys(&left, &["t"]);
                            let right_on = keys(&right, &[right_key]);
                            assert!(check(&left, &right, &left_on, &right_on, &args, None));
                        }
                    }
                }
            }
        }
    }

    /// The output name of a right column is the name of a right `by` column.
    #[cfg(feature = "asof_join")]
    #[test]
    fn test_projection_asof_by_name_collision() {
        use polars_defs::join::AsOfOptions;

        let left = df!("t" => [1, 2], "g" => [1, 2], "v" => [1, 2]).unwrap();
        let right = df!("t" => [1, 2], "v_right" => [1, 2], "v" => [3, 4]).unwrap();
        let options = AsOfOptions {
            left_by: Some(vec!["g".into()]),
            right_by: Some(vec!["v_right".into()]),
            allow_eq: true,
            ..Default::default()
        };
        let args = JoinArgs::new(JoinType::AsOf(Box::new(options)));
        let (left_on, right_on) = (keys(&left, &["t"]), keys(&right, &["t"]));
        assert!(check(&left, &right, &left_on, &right_on, &args, None));
    }

    #[cfg(feature = "iejoin")]
    #[test]
    fn test_projection_iejoin() {
        use polars_defs::join::{IEJoinOptions, InequalityOperator};

        let (left, right) = (left(), right());
        for how in [
            JoinType::IEJoin,
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
        ] {
            for n_keys in [1, 2] {
                for slice in [None, Some(Slice::Positive { offset: 1, len: 3 })] {
                    let mut args =
                        JoinArgs::new(how.clone()).with_coalesce(JoinCoalesce::KeepColumns);
                    args.slice = slice;
                    let options = JoinTypeOptions::IEJoin(IEJoinOptions {
                        operator1: InequalityOperator::Lt,
                        operator2: (n_keys == 2).then_some(InequalityOperator::GtEq),
                    });
                    let left_on = keys(&left, &["k", "x"][..n_keys]);
                    let right_on = keys(&right, &["r", "x"][..n_keys]);
                    assert!(check(
                        &left,
                        &right,
                        &left_on,
                        &right_on,
                        &args,
                        Some(options)
                    ));
                }
            }
        }
    }

    /// Unused keys are not gathered.
    #[test]
    fn test_projection_narrows_inputs() {
        let (left, right) = (left(), right());
        let (left_on, right_on) = (keys(&left, &["k"]), keys(&right, &["k"]));
        let narrow = |how: JoinType, names: &[&str]| {
            let args = JoinArgs::new(how).with_coalesce(JoinCoalesce::CoalesceColumns);
            let names = names.iter().map(|n| (*n).into()).collect::<Vec<_>>();
            let inputs = narrow_inputs(&left, &right, &left_on, &right_on, &args, &names)
                .unwrap()
                .unwrap();
            assert_eq!(inputs.left.height(), left.height());
            assert_eq!(inputs.right.height(), right.height());
            (
                inputs.left.get_column_names_owned(),
                inputs.right.get_column_names_owned(),
                inputs.to_coalesce.len(),
            )
        };

        for how in [
            JoinType::Inner,
            JoinType::Left,
            JoinType::Right,
            JoinType::Full,
        ] {
            assert_eq!(
                narrow(how.clone(), &["a", "x_right"]),
                (vec!["a".into()], vec!["x_right".into()], 0)
            );
            assert_eq!(narrow(how, &["b"]), (vec![], vec!["b".into()], 0));
        }

        // A coalesced key needs the keys of both sides only for a full join.
        for how in [JoinType::Inner, JoinType::Left] {
            assert_eq!(narrow(how, &["k"]), (vec!["k".into()], vec![], 0));
        }
        assert_eq!(
            narrow(JoinType::Right, &["k"]),
            (vec![], vec!["k".into()], 0)
        );
        let (l, r, to_coalesce) = narrow(JoinType::Full, &["k"]);
        assert_eq!((l, r.len(), to_coalesce), (vec!["k".into()], 1, 1));
    }
}
