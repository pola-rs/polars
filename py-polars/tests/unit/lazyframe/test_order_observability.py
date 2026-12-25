from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from polars._typing import EngineType, RankMethod


def test_order_observability() -> None:
    q = pl.LazyFrame({"a": [1, 2, 3], "b": [1, 2, 3]}).sort("a")

    opts = pl.QueryOptFlags(check_order_observe=True)

    assert "SORT" not in q.group_by("a").sum().explain(optimizations=opts)
    assert "SORT" not in q.group_by("a").min().explain(optimizations=opts)
    assert "SORT" not in q.group_by("a").max().explain(optimizations=opts)
    assert "SORT" in q.group_by("a").last().explain(optimizations=opts)
    assert "SORT" in q.group_by("a").first().explain(optimizations=opts)

    # (sort on column: keys) -- missed optimization opportunity for now
    # assert "SORT" not in q.group_by("a").agg(pl.col("b")).explain(optimizations=opts)

    # (sort on columns: agg) -- sort cannot be dropped
    assert "SORT" in q.group_by("b").agg(pl.col("a")).explain(optimizations=opts)


def test_order_observability_group_by_dynamic() -> None:
    assert (
        pl.LazyFrame(
            {"REGIONID": [1, 23, 4], "INTERVAL_END": [32, 43, 12], "POWER": [12, 3, 1]}
        )
        .sort("REGIONID", "INTERVAL_END")
        .group_by_dynamic(index_column="INTERVAL_END", every="1i", group_by="REGIONID")
        .agg(pl.col("POWER").sum())
        .sort("POWER")
        .head()
        .explain()
    ).count("SORT") == 2


def test_remove_double_sort() -> None:
    assert (
        pl.LazyFrame({"a": [1, 2, 3, 3]}).sort("a").sort("a").explain().count("SORT")
        == 1
    )


def test_double_sort_maintain_order_18558() -> None:
    df = pl.DataFrame(
        {
            "col1": [1, 2, 2, 4, 5, 6],
            "col2": [2, 2, 0, 0, 2, None],
        }
    )

    lf = df.lazy().sort("col2").sort("col1", maintain_order=True)

    expect = pl.DataFrame(
        [
            pl.Series("col1", [1, 2, 2, 4, 5, 6], dtype=pl.Int64),
            pl.Series("col2", [2, 0, 2, 0, 2, None], dtype=pl.Int64),
        ]
    )

    assert_frame_equal(lf.collect(), expect)


def test_sort_on_agg_maintain_order() -> None:
    lf = pl.DataFrame(
        {
            "grp": [10, 10, 10, 30, 30, 30, 20, 20, 20],
            "val": [1, 33, 2, 7, 99, 8, 4, 66, 5],
        }
    ).lazy()
    opts = pl.QueryOptFlags(check_order_observe=True)

    out = lf.sort(pl.col("val")).group_by("grp").agg(pl.col("val"))
    assert "SORT" in out.explain(optimizations=opts)

    expected = pl.DataFrame(
        {
            "grp": [10, 20, 30],
            "val": [[1, 2, 33], [4, 5, 66], [7, 8, 99]],
        }
    )
    assert_frame_equal(out.collect(optimizations=opts), expected, check_row_order=False)


@pytest.mark.parametrize(
    ("func", "result"),
    [
        (pl.col("val").cum_sum(), 16),  # (3  + (3+10)) after sort
        (pl.col("val").cum_prod(), 33),  # (3  + (3*10)) after sort
        (pl.col("val").cum_min(), 6),  # (3  + 3) after sort
        (pl.col("val").cum_max(), 13),  # (3  + 10) after sort
    ],
)
def test_sort_agg_with_nested_windowing_22918(func: pl.Expr, result: int) -> None:
    # target pattern: df.sort().group_by().agg(_fooexpr()._barexpr())
    # where _fooexpr is order dependent (e.g., cum_sum)
    # and _barexpr is not order dependent (e.g., sum)

    lf = pl.DataFrame(
        data=[
            {"val": 10, "id": 1, "grp": 0},
            {"val": 3, "id": 0, "grp": 0},
        ]
    ).lazy()

    out = lf.sort("id").group_by("grp").agg(func.sum())
    expected = pl.DataFrame({"grp": 0, "val": result})  # (3  + (3+10)) after sort

    assert_frame_equal(out.collect(), expected)
    assert "SORT" in out.explain()


def test_remove_sorts_on_unordered() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]}).sort("a").sort("a").sort("a")
    plan = lf.explain()
    assert plan.count("SORT") == 1

    lf = (
        pl.LazyFrame({"a": [1, 2, 3]})
        .sort("a")
        .group_by("a")
        .agg([])
        .sort("a")
        .group_by("a")
        .agg([])
        .sort("a")
        .group_by("a")
        .agg([])
    )
    plan = lf.explain()
    assert plan.count("SORT") == 0

    lf = (
        pl.LazyFrame({"a": [1, 2, 3]})
        .sort("a")
        .join(pl.LazyFrame({"b": [1, 2, 3]}), on=pl.lit(1))
    )
    plan = lf.explain(engine="streaming")
    assert plan.count("SORT") == 0

    lf = pl.LazyFrame({"a": [1, 2, 3]}).sort("a").unique()
    plan = lf.explain()
    assert plan.count("SORT") == 0


def test_merge_sorted_to_union() -> None:
    lf1 = pl.LazyFrame({"a": [1, 2, 3]})
    lf2 = pl.LazyFrame({"a": [2, 3, 4]})

    lf = lf1.merge_sorted(lf2, "a").unique()

    explain = lf.explain(optimizations=pl.QueryOptFlags(check_order_observe=False))
    assert "MERGE_SORTED" in explain
    assert "UNION" not in explain

    explain = lf.explain()
    assert "MERGE_SORTED" not in explain
    assert "UNION" in explain


def test_union_drops_maintain_order() -> None:
    lf1 = pl.LazyFrame({"a": [1, 2, 3], "b": [3, 4, 5]})
    lf2 = pl.LazyFrame({"a": [2, 3, 4], "b": [4, 5, 6]})

    lf = pl.concat([lf1, lf2]).group_by("a").agg(pl.col("b").sum())
    explain = lf.explain(optimizations=pl.QueryOptFlags(check_order_observe=False))
    assert "UNION[maintain_order: true]" in explain

    explain = lf.explain()
    assert "UNION[maintain_order: false]" in explain


def test_sliced_union_keeps_maintain_order_28566() -> None:
    lf1 = pl.LazyFrame({"a": [0, 1, 2, 3, 4]})
    lf2 = pl.LazyFrame({"a": [5, 6, 7, 8, 9]})

    lf = pl.concat([lf1, lf2]).slice(3, 4).select(pl.col("a").sum())

    assert "SLICED UNION[maintain_order: true]" in lf.explain()

    expected = pl.DataFrame({"a": [18]})
    assert_frame_equal(lf.collect(), expected)


@pytest.mark.parametrize("n_frames", [4, 5])
def test_merge_sorted_deep_chain_to_union(n_frames: int) -> None:
    lfs = [pl.LazyFrame({"a": [i], "b": [i]}) for i in range(n_frames)]
    lf = functools.reduce(
        lambda left, right: left.merge_sorted(right, "a"), lfs
    ).unique()

    explain = lf.explain(optimizations=pl.QueryOptFlags(check_order_observe=False))
    assert "MERGE_SORTED" in explain
    assert "UNION" not in explain

    explain = lf.explain()
    assert "MERGE_SORTED" not in explain
    assert "UNION" in explain


@pytest.mark.parametrize("n_frames", [4, 5, 6])
def test_merge_sorted_deep_chain_explain_matches_balanced(n_frames: int) -> None:
    lfs = [pl.LazyFrame({"a": [i], "b": [i]}) for i in range(n_frames)]

    chained = functools.reduce(lambda left, right: left.merge_sorted(right, "a"), lfs)
    balanced = pl.merge_sorted(lfs, key="a")

    assert chained.sort("a").explain() == balanced.sort("a").explain()

    opts = pl.QueryOptFlags(check_order_observe=False)
    chained_explain = chained.explain(optimizations=opts)
    balanced_explain = balanced.explain(optimizations=opts)

    assert chained_explain == balanced_explain
    assert "MERGE_SORTED" in chained_explain
    assert "UNION" not in chained_explain


@pytest.mark.parametrize(
    "order_sensitive_expr",
    [
        pl.arange(0, pl.len()),
        pl.int_range(pl.len()),
        pl.row_index().cast(pl.Int64),
        pl.lit([0, 1, 2, 3, 4], dtype=pl.List(pl.Int64)).explode(empty_as_null=False),
        pl.lit(pl.Series([0, 1, 2, 3, 4])),
        pl.lit(pl.Series([[0], [1], [2], [3], [4]])).explode(empty_as_null=False),
        pl.col("y").sort(),
        pl.col("y").sort_by(pl.col("y"), maintain_order=True),
        pl.col("y").sort_by(pl.col("y"), maintain_order=False),
        pl.col("x").gather(pl.col("x")),
    ],
)
def test_order_sensitive_exprs_24335(order_sensitive_expr: pl.Expr) -> None:
    expect = pl.DataFrame(
        {
            "x": [0, 1, 2, 3, 4],
            "y": [3, 4, 0, 1, 2],
            "out": [0, 1, 2, 3, 4],
        }
    )

    q = (
        pl.LazyFrame({"x": [0, 1, 2, 3, 4], "y": [3, 4, 0, 1, 2]})
        .unique(maintain_order=True)
        .with_columns(order_sensitive_expr.alias("out"))
        .unique()
    )

    plan = q.explain()

    assert plan.index("UNIQUE[maintain_order: true") > plan.index("WITH_COLUMNS")

    assert_frame_equal(q.collect().sort(pl.all()), expect)


def assert_correct_ordering(
    lf: pl.LazyFrame,
    expr: pl.Expr,
    *,
    expected: pl.Series | None,
    is_order_observing: bool,
    pad_exprs: list[pl.Expr] | None = None,
) -> None:
    if pad_exprs is None:
        pad_exprs = []
    q = lf.unique(maintain_order=True).select(pad_exprs + [expr]).unique()
    assert ("UNIQUE[maintain_order: true" in q.explain()) == is_order_observing

    result = q.collect()
    if expected is not None:
        unoptimized_result = q.collect(optimizations=pl.QueryOptFlags.none())

        assert_series_equal(
            result.to_series(len(pad_exprs)), expected, check_order=False
        )
        assert_frame_equal(
            result,
            unoptimized_result,
            check_row_order=False,
        )


c = pl.col.a


@pytest.mark.parametrize(
    ("is_order_observing", "agg", "output", "output_dtype"),
    [
        (False, c.min(), 1, pl.Int64()),
        (False, c.count(), 3, pl.get_index_type()),
        (False, c.len(), 3, pl.get_index_type()),
        (True, c.product(), 6, pl.Int64()),
        (False, c.bitwise_or(), 3, pl.Int64()),
        (False, (c == 1).any(), True, pl.Boolean()),
        (False, pl.when(c != 1).then(c).null_count(), 1, pl.get_index_type()),
        (True, c.first(), 2, pl.Int64()),
        (True, c.implode(), [2, 1, 3], pl.List(pl.Int64())),
        (True, c.arg_min(), 1, pl.get_index_type()),
    ],
)
def test_order_sensitive_aggregations_parametric(
    is_order_observing: bool, agg: pl.Expr, output: Any, output_dtype: pl.DataType
) -> None:
    assert_correct_ordering(
        pl.LazyFrame({"a": [2, 1, 3]}),
        agg.alias("agg"),
        expected=pl.Series("agg", [output] * 3, output_dtype),
        is_order_observing=is_order_observing,
        pad_exprs=[pl.col.a],
    )


lf1 = pl.LazyFrame({"a": [3, 1, 2]})
lf2 = pl.LazyFrame({"a": [2, 1, 3]})
lf3 = pl.LazyFrame({"a": [[1, 2], [3]], "b": [[3], [4, 5]]})
lf4 = pl.LazyFrame({"a": [2, 1, 3], "b": [4, 6, 5]})
lf5 = pl.LazyFrame({"a": [2, None, 3]})
lf6 = pl.LazyFrame({"a": [[1], [2]], "b": [[3], [4]]})


@pytest.mark.parametrize(
    ("lf", "expr", "expected", "is_order_observing"),
    [
        (lf1, pl.col.a.sort() * pl.col.a, [3, 2, 6], True),
        (lf1, pl.col.a * pl.col.a, [1, 4, 9], False),
        (
            lf2,
            pl.lit(pl.Series("a", [2, 1, 3, 4])).gather(
                pl.col.a.filter(pl.col.a > 1) - 1
            ),
            [1, 3],
            False,
        ),
        (lf1, pl.col.a.mode(), [1, 2, 3], False),
        (lf2, pl.col.a.gather([0, 2]), [2, 3], True),
        (lf2, pl.col.a, [2, 1, 3], False),
        (lf2, pl.col.a + 1, [3, 2, 4], False),
        (lf2, pl.lit(pl.Series("a", [2, 1, 3, 4])).gather([0, 2]), [2, 3], False),
        (lf2, pl.col.a.filter(pl.col.a != 1), [2, 3], False),
        (
            lf3,
            pl.col.a.explode(empty_as_null=False)
            * pl.col.b.explode(empty_as_null=False),
            [3, 8, 15],
            True,
        ),
        (lf4, pl.col.a.sort() + pl.col.b, [5, 8], True),
        (lf4, pl.col.a.sort() + pl.col.b.sort(), [5, 7, 9], False),
        (lf4, pl.col.a + pl.col.b, pl.Series("a", [6, 7, 8]), False),
        (lf4, pl.col.a.unique() * pl.col.b.unique(), None, False),
        (lf5, pl.col.a.drop_nulls(), [2, 3], False),
    ],
)
def test_order_sensitive_parametric(
    lf: pl.LazyFrame,
    expr: pl.Expr,
    expected: pl.Series | list[Any] | None,
    is_order_observing: bool,
) -> None:
    if isinstance(expected, pl.Series):
        expected = expected.rename("a")
    elif isinstance(expected, list):
        expected = pl.Series("a", expected)

    assert_correct_ordering(
        lf,
        expr.alias("a"),
        expected=expected,
        is_order_observing=is_order_observing,
    )


def test_with_columns_implicit_columns() -> None:
    # Test that overwriting all columns in `with_columns` does not require ordering to
    # be preserved.
    q = (
        lf6.select("a")
        .unique(maintain_order=True)
        .with_columns(pl.col.a.explode(empty_as_null=False))
        .unique()
    )
    assert "UNIQUE[maintain_order: true" not in q.explain()
    assert_series_equal(
        q.collect().to_series(), pl.Series("a", [1, 2]), check_order=False
    )
    q = (
        lf6.unique(maintain_order=True)
        .with_columns(pl.col.a.explode(empty_as_null=False))
        .unique()
    )
    assert "UNIQUE[maintain_order: true" in q.explain()
    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": [1, 2],
                "b": [[3], [4]],
            }
        ),
        check_row_order=False,
    )
    q = lf6.unique(maintain_order=True).with_columns(pl.col.a.alias("c")).unique()
    assert "UNIQUE[maintain_order: true" not in q.explain()
    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": [[1], [2]],
                "b": [[3], [4]],
                "c": [[1], [2]],
            }
        ),
        check_row_order=False,
    )


@pytest.mark.parametrize(
    ("expr", "values", "is_ordered", "is_output_ordered"),
    [
        (pl.col.a, [1, 2, 3], False, False),
        (pl.col.a.map_batches(lambda x: x), [1, 2, 3], True, False),
        (
            pl.col.a.map_batches(lambda x: x, is_elementwise=True),
            [1, 2, 3],
            False,
            False,
        ),
        (
            pl.list(pl.col.a)
            .map_batches(lambda x: x, is_elementwise=True)
            .explode(empty_as_null=False),
            [1, 2, 3],
            True,
            False,
        ),
        (pl.col.a.sort(), [1, 2, 3], True, True),
        (pl.col.a.sort() + pl.col.a, None, True, True),
        (pl.col.a.min() + pl.col.a, [2, 3, 4], False, False),
        (pl.col.a.first() + pl.col.a, None, False, False),
    ],
)
def test_group_by_key_sensitivity(
    expr: pl.Expr, values: list[int] | None, is_ordered: bool, is_output_ordered: bool
) -> None:
    lf = pl.LazyFrame({"a": [2, 2, 1, 3], "b": ["A", "B", "C", "D"]}).unique()

    q = lf.group_by(expr.alias("a"), maintain_order=True).agg("b")
    df = q.collect()
    assert ("AGGREGATE[maintain_order: true]" in q.explain()) is is_ordered

    expected_values = pl.Series("a", values)

    if values is not None:
        assert_series_equal(df["a"], expected_values, check_order=is_output_ordered)


@pytest.mark.parametrize(
    ("expr", "expr_observes_or_produces_order"),
    [
        (pl.col.a, False),
        (pl.col.a.map_batches(lambda x: x), True),
        (
            pl.col.a.map_batches(lambda x: x, is_elementwise=True),
            False,
        ),
        (
            pl.list(pl.col.a)
            .map_batches(lambda x: x, is_elementwise=True)
            .explode(empty_as_null=False),
            True,
        ),
        (pl.col.a.sort(), True),
        (pl.col.a.sort() + pl.col.a, True),
        (pl.col.a.min() + pl.col.a, False),
        (pl.col.a.first() + pl.col.a, True),
    ],
)
def test_group_by_key_sensitivity_ordered_input(
    expr: pl.Expr,
    expr_observes_or_produces_order: bool,
) -> None:
    lf = pl.LazyFrame({"a": [2, 2, 1, 3], "b": ["A", "B", "C", "D"]}).unique(
        maintain_order=True
    )

    q = lf.group_by(expr.alias("a"), maintain_order=False).agg(pl.max("b"))

    plan = q.explain()
    order_maintained = "UNIQUE[maintain_order: true" in plan
    assert order_maintained == expr_observes_or_produces_order


def test_group_by_input_ordering() -> None:
    q = (
        pl.LazyFrame({"a": [0, 1, 1]})
        .unique(maintain_order=False)
        .group_by(pl.col("a").sort(), maintain_order=True)
        .agg(pl.len())
    )

    plan = q.explain()

    # No deordering: Independent ordering produced by key expr observable in output
    assert "AGGREGATE[maintain_order: true" in plan

    q = (
        pl.LazyFrame({"a": [0, 1, 1]})
        .unique(maintain_order=True)
        .group_by(pl.col("a").sort(), maintain_order=False)
        .agg(pl.len())
    )

    plan = q.explain()

    # No deordering: Mixed independent<>Column ordering (sort()<>col())
    assert "UNIQUE[maintain_order: true" in plan

    q = (
        pl.LazyFrame({"a": [0, 1, 1]})
        .unique(maintain_order=True)
        .group_by("a", maintain_order=False)
        .agg(first=pl.first("a"))
    )

    plan = q.explain()

    # No deordering: Aggregation observes order
    assert "UNIQUE[maintain_order: true" in plan

    q = (
        pl.LazyFrame({"a": [0, 1, 1]})
        .unique(maintain_order=True)
        .group_by("a", maintain_order=False)
        .agg(first=pl.max("a"))
    )

    plan = q.explain()

    assert "UNIQUE[maintain_order: false" in plan

    q = (
        pl.LazyFrame({"a": [0, 1, 1]})
        .unique(maintain_order=False)
        .group_by(pl.col("a").sort(), maintain_order=False)
        .agg(pl.len())
    )

    plan = q.explain()

    # Sort expr removed
    assert 'BY [col("a")]' in plan

    q = (
        pl.LazyFrame({"a": [0, 1, 1]})
        .unique(maintain_order=True)
        .group_by(pl.col("a").sort(), maintain_order=False)
        .agg(pl.len())
    )

    plan = q.explain()

    # Keep sort expr: Independently ordered key expr with ordered input IR.
    assert 'BY [col("a").sort(asc)]' in plan


@pytest.mark.parametrize(
    ("expr", "is_ordered"),
    [
        (pl.col.a, False),
        (pl.col.a.map_batches(lambda x: x), True),
        (pl.col.a.map_batches(lambda x: x, is_elementwise=True), False),
        (
            pl.list(pl.col.a)
            .map_batches(lambda x: x, is_elementwise=True)
            .explode(empty_as_null=False),
            True,
        ),
        (pl.col.a.cum_prod(), True),
        (pl.col.a.cum_prod() + pl.col.a, True),
        (pl.col.a.min() + pl.col.a, False),
        (pl.col.a.first() + pl.col.a, True),
    ],
)
def test_sort_key_sensitivity(expr: pl.Expr, is_ordered: bool) -> None:
    opt = pl.QueryOptFlags(sort_collapse=False)
    lf = pl.LazyFrame({"a": [2, 2, 1, 3], "b": ["A", "B", "C", "D"]}).sort(pl.all())
    q = lf.sort(expr)
    assert (q.explain(optimizations=opt).count("SORT BY") == 2) is is_ordered
    assert_frame_equal(
        q.collect(optimizations=opt), lf.sort("a").collect(optimizations=opt)
    )


@pytest.mark.parametrize(
    ("expr", "is_ordered"),
    [
        (pl.col.a, False),
        (pl.col.a.map_batches(lambda x: x), True),
        (pl.col.a.map_batches(lambda x: x, is_elementwise=True), False),
        (
            pl.list(pl.col.a)
            .map_batches(lambda x: x, is_elementwise=True)
            .explode(empty_as_null=False),
            True,
        ),
        (pl.col.a.cum_prod(), True),
        (pl.col.a.cum_prod() + pl.col.a, True),
        (pl.col.a.min() + pl.col.a, False),
        (pl.col.a.first() + pl.col.a, True),
    ],
)
def test_filter_sensitivity(expr: pl.Expr, is_ordered: bool) -> None:
    lf = pl.LazyFrame({"a": [2, 2, 1, 3], "b": ["A", "B", "C", "D"]}).sort(pl.all())
    q = lf.filter(expr > 0).unique()
    assert ("SORT BY" in q.explain()) is is_ordered
    assert_frame_equal(q.collect(), lf.collect(), check_row_order=False)


@pytest.mark.parametrize(
    ("exprs", "is_ordered", "unordered_columns"),
    [
        ([pl.col.a], True, None),
        ([pl.col.a, pl.col.b], True, None),
        ([pl.col.a.unique()], True, ["a"]),
        ([pl.col.a.min()], True, None),
        ([pl.col.a.product()], True, None),
        ([pl.col.a.unique(), pl.col.b], True, ["a"]),
        ([pl.col.a.unique(), pl.col.b.unique()], False, ["a", "b"]),
        ([pl.col.a.min(), pl.col.b.min()], False, None),
        ([pl.col.a.product(), pl.col.b.null_count()], False, None),
        ([pl.col.b.unique()], True, ["b"]),
        ([pl.col.a.unique(), pl.col.b.unique(), pl.col.a.alias("c")], True, ["a", "b"]),
        (
            [pl.col.a.unique(), pl.col.b.unique(), (pl.col.a + 1).unique().alias("c")],
            False,
            ["a", "b", "c"],
        ),
        (
            [pl.col.a.min(), pl.col.b.min(), (pl.col.a + 1).min().alias("c")],
            False,
            None,
        ),
        (
            [
                pl.col.a.product(),
                pl.col.b.null_count(),
                (pl.col.a + 1).product().alias("c"),
            ],
            False,
            None,
        ),
    ],
)
@pytest.mark.may_fail_strict
def test_with_columns_sensitivity(
    exprs: list[pl.Expr], is_ordered: bool, unordered_columns: list[str] | None
) -> None:
    lf = (
        pl.LazyFrame({"a": [2, 4, 1, 3], "b": ["A", "C", "B", "D"]})
        .sort("a")
        .with_columns(*exprs)
        .unique(maintain_order=True)
    )
    assert ("UNIQUE[maintain_order: true" in lf.explain()) is is_ordered

    df_opt = lf.collect()
    df_unopt = lf.collect(optimizations=pl.QueryOptFlags(check_order_observe=False))

    if unordered_columns is None:
        assert_frame_equal(df_opt, df_unopt)
    else:
        assert_frame_equal(
            df_opt.drop(unordered_columns), df_unopt.drop(unordered_columns)
        )
        for c in unordered_columns:
            assert_series_equal(df_opt[c], df_unopt[c], check_order=False)


def test_reverse_non_order_observe() -> None:
    q = (
        pl.LazyFrame({"x": [0, 1, 2, 3, 4]})
        .unique(maintain_order=True)
        .select(pl.col("x").reverse().sum())
    )

    plan = q.explain()

    assert "UNIQUE[maintain_order: false" in plan
    assert q.collect().item() == 10

    # Observing the order of the output of `reverse()` implicitly observes the
    # input to `reverse()`.
    q = (
        pl.LazyFrame({"x": [0, 1, 2, 3, 4]})
        .unique(maintain_order=True)
        .select(pl.col("x").reverse().last())
    )

    plan = q.explain()

    assert "UNIQUE[maintain_order: true" in plan
    assert q.collect().item() == 0

    # Zipping `reverse()` must also consider the ordering of the input to
    # `reverse()`.
    q = (
        pl.LazyFrame({"x": [0, 1, 2, 3, 4]})
        .unique(maintain_order=True)
        .select(x=pl.Series([0, 1, 2, 3, 4]), x_reverse=pl.col("x").reverse())
    )

    plan = q.explain()
    assert "UNIQUE[maintain_order: true" in plan
    assert_frame_equal(
        q,
        pl.LazyFrame(
            {
                "x": [0, 1, 2, 3, 4],
                "x_reverse": [4, 3, 2, 1, 0],
            }
        ),
    )


def test_order_optimize_cspe_26277() -> None:
    lf = pl.LazyFrame({"x": [1, 2]}).sort("x")

    q1 = pl.concat([lf, lf])
    q2 = pl.concat([q1, q1])
    q3 = q2.sort("x").with_columns("x")

    assert_frame_equal(
        q3.collect(),
        pl.DataFrame({"x": [1, 1, 1, 1, 2, 2, 2, 2]}),
    )


def test_order_optimize_simple_projection_bidirectional_propagation() -> None:
    q = (
        pl.LazyFrame({"a": 1, "b": 1})
        .group_by("a", maintain_order=True)
        .agg(pl.first("b"))
        .select("b", "a")
        .unique(maintain_order=False)
    )

    plan = q.explain()

    assert "AGGREGATE[maintain_order: false]" in plan

    q = (
        pl.LazyFrame({"a": 1, "b": 1})
        .group_by("a", maintain_order=False)
        .agg(pl.first("b"))
        .select("b", "a")
        .unique(maintain_order=True)
    )

    plan = q.explain()

    assert "UNIQUE[maintain_order: false" in plan


def test_order_simplify_exprs() -> None:
    lf = pl.LazyFrame({"a": [0, 1, 2, 3, 4]})

    q = lf.with_columns(
        rev=(pl.col("a").sort() + 1).sort().sort(descending=True),
    )
    plan = q.explain()
    assert '(col("a") + 1).sort(desc).alias' in plan

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": [0, 1, 2, 3, 4],
                "rev": [5, 4, 3, 2, 1],
            }
        ),
    )

    plan = pl.LazyFrame({"a": 1}).select(pl.col("a").sort().sort()).explain()

    assert '("a").sort(asc)]' in plan

    plan = (
        pl.LazyFrame({"a": 1})
        .select(pl.col("a").sort().unique(maintain_order=False))
        .explain()
    )

    assert 'col("a").unique()' in plan

    plan = (
        pl.LazyFrame({"a": 1, "b": 1})
        .select(pl.col("a").sort_by("b").unique(maintain_order=False))
        .explain()
    )

    assert 'col("a").unique()' in plan

    plan = (
        pl.LazyFrame({"a": 1})
        .select(pl.col("a").sort().unique(maintain_order=True))
        .explain()
    )

    assert 'col("a").sort(asc).unique_stable()' in plan


def test_order_simplify_expr_slice_28028() -> None:
    q = pl.LazyFrame(data={"a": [0, 1, 3, 4, 2, 2], "b": [0, 1, 4, 5, 2, 3]}).select(
        pl.col("a").sort_by("b").head(5).mode().first()
    )

    plan = q.explain()

    assert ".sort_by(" in plan
    assert ".slice(" in plan

    assert q.collect().item() == 2


def test_order_project_invalidates_suborder_28831() -> None:
    lf = pl.LazyFrame({"a": [1, 1, 2, 2], "b": [5, 10, 2, 4]})
    out = lf.set_sorted("a", "b").select(pl.col("b").max()).collect().item()
    assert out == 10


def test_set_sorted_expr_observes_input_order_29560() -> None:
    lf = pl.LazyFrame({"a": [2, 0, 1, 2, 1, 0, 0, 2, 1, 0]})
    q = lf.sort("a").with_columns(pl.col("a").set_sorted()).group_by("a").agg(pl.len())

    assert "SORT" in q.explain()
    assert_frame_equal(
        q.collect(engine="streaming").sort("a"),
        lf.group_by("a").agg(pl.len()).sort("a").collect(),
    )


@pytest.mark.parametrize(
    ("expr", "is_order_observing"),
    [
        (pl.col("x").mean().over("g"), False),
        (pl.col("x").sum().over("g", order_by="x"), False),
        ((pl.col("x") - pl.col("x").mean()).over("g"), False),
        (pl.len().over("g"), False),
        (pl.col("x").n_unique().over("g", "h"), False),
        (pl.col("x").rank().over("g"), False),
        (pl.col("x").rank("min").over("g"), False),
        (pl.col("x").rank("max").over("g"), False),
        (pl.col("x").rank("dense").over("g"), False),
        (pl.col("x").rank("ordinal").over("g"), True),
        (pl.col("x").rank("random", seed=1).over("g"), True),
        (pl.col("x").cum_sum().over("g"), True),
        (pl.col("x").shift().over("g"), True),
        (pl.col("x").first().over("g"), True),
        (pl.col("x").sort().over("g"), True),
        (pl.col("x").sum().over((pl.col("g") == 0).cum_sum()), True),
        (pl.col("x").sum().over("g", order_by=pl.col("x").cum_sum()), True),
        (pl.col("x").over("g", mapping_strategy="explode"), True),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_order_insensitive_window(
    expr: pl.Expr, is_order_observing: bool, engine: EngineType
) -> None:
    lf = pl.LazyFrame(
        {
            "g": [1, 2, 1, 2, 1, 3],
            "h": [1, 1, 2, 2, 1, 1],
            "x": [3, 1, 2, 2, 5, 4],
        }
    )
    q = (
        lf.unique(maintain_order=True)
        .with_columns(out=expr)
        .group_by("g")
        .agg(pl.col("out").sort())
        .sort("g")
    )

    kept = "UNIQUE[maintain_order: true"
    assert (kept in q.explain(engine=engine)) == is_order_observing

    expected = q.collect(optimizations=pl.QueryOptFlags(check_order_observe=False))
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize(
    ("method", "is_order_observing"),
    [
        ("average", False),
        ("min", False),
        ("max", False),
        ("dense", False),
        ("ordinal", True),
        ("random", True),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_rank_order_observing(
    method: RankMethod, is_order_observing: bool, engine: EngineType
) -> None:
    lf = pl.LazyFrame({"g": [1, 2, 1, 2, 1, 3], "x": [3, 1, 2, 2, 5, 4]})
    q = (
        lf.unique(maintain_order=True)
        .with_columns(r=pl.col("x").rank(method, seed=1))
        .group_by("g")
        .agg(pl.col("r").sort())
        .sort("g")
    )

    kept = "UNIQUE[maintain_order: true"
    assert (kept in q.explain(engine=engine)) == is_order_observing
    assert_frame_equal(q.collect(engine=engine), q.collect(engine="in-memory"))


def test_sort_by_drops_scalar_keys() -> None:
    lf = pl.LazyFrame({"k": [0, 0, 1], "a": [3, 1, 2]})
    a = pl.col("a")

    for q in [
        lf.select(a.sort_by(pl.lit(1))),
        lf.select(a.sort_by(a.max())),
        lf.select(a.sort_by(a.max()).over("k")),
        lf.group_by("k").agg(a.sort_by(a.max())),
    ]:
        assert ".sort_by(" not in q.explain()

    q = lf.select(a.sort_by(a.max(), "a", descending=[False, True]))
    plan = q.explain()
    assert (
        '.sort_by(by=[col("a")], sort_option=SortMultipleOptions { descending: [true]'
        in plan
    )
    assert q.collect()["a"].to_list() == [3, 2, 1]

    # A dropped key is still type-checked, but no longer evaluated.
    lf = pl.LazyFrame({"a": [3, 1], "s": ["x", "y"]})
    with pytest.raises(pl.exceptions.InvalidOperationError, match="arithmetic"):
        lf.select(a.sort_by(pl.col("s").first() + 1)).collect()
    q = lf.select(a.sort_by(pl.col("s").first().cast(pl.Int64)))
    assert sorted(q.collect()["a"]) == [1, 3]


def test_top_k_by_drops_scalar_keys() -> None:
    lf = pl.LazyFrame(
        {"g": [0, 0, 1, 1, 1], "a": [3, 1, 2, 5, 4], "x": [1, 2, 3, 4, 5]}
    )
    a, x = pl.col("a"), pl.col("x")

    # With only scalar keys every row ties, so any `k` rows may be kept.
    for q in [
        lf.select(a.top_k_by(pl.lit(1), 2)),
        lf.select(a.bottom_k_by(a.max(), 2)),
    ]:
        assert "top_k_by" not in q.explain()
        out = q.collect()["a"].to_list()
        assert len(set(out)) == 2
        assert set(out) <= {3, 1, 2, 5, 4}
    q = lf.group_by("g").agg(a.top_k_by([pl.lit(1), a.max()], 2))
    assert "top_k_by" not in q.explain()
    out = q.sort("g").collect()["a"].to_list()
    assert sorted(out[0]) == [1, 3]
    assert len(set(out[1])) == 2
    assert set(out[1]) <= {2, 5, 4}

    q = lf.select(a.top_k_by([a.max(), x], 2, reverse=[True, False]))
    assert 'top_k_by([dyn int: 2, col("x")])' in q.explain()
    assert sorted(q.collect()["a"]) == [4, 5]
    q = lf.select(a.bottom_k_by([pl.lit(1), x], 2, reverse=[False, True]))
    assert sorted(q.collect()["a"]) == [4, 5]

    # `k` is still validated unless it is a valid literal.
    for k in [pl.lit(None, pl.Int64), pl.lit(-1)]:
        q = lf.select(a.top_k_by(pl.lit(1), k))
        assert "top_k_by" in q.explain()
        with pytest.raises(pl.exceptions.PolarsError):
            q.collect()
    for k in [pl.lit(2.0), x.max()]:
        assert "top_k_by" in lf.select(a.top_k_by(pl.lit(1), k)).explain()


def test_window_drops_scalar_order_by() -> None:
    lf = pl.LazyFrame({"g": [0, 0, 1, 1, 1], "a": [3, 1, 2, 5, 4]})
    a = pl.col("a")

    q = lf.select(a.cum_sum().over("g", order_by=a.max()))
    assert "order_by" not in q.explain()
    assert q.collect()["a"].to_list() == [3, 4, 2, 7, 11]
    q = lf.select(a.cum_sum().over(order_by=pl.lit(1)))
    assert "order_by" not in q.explain()
    assert q.collect()["a"].to_list() == [3, 4, 6, 11, 15]


def test_sort_drops_scalar_keys() -> None:
    lf = pl.LazyFrame({"a": [3, 1, 2], "x": [1, 2, 3]})
    rows = {(3, 1), (1, 2), (2, 3)}

    for q in [lf.sort(pl.lit(1)), lf.sort(pl.col("a").max(), maintain_order=True)]:
        assert "SORT" not in q.explain()
        assert set(q.collect().rows()) == rows
    assert "SORT" not in pl.explain_all([lf.sort(pl.lit(1)), lf.select("a")])

    q = lf.sort(pl.lit(1), "x", descending=[False, True], nulls_last=[False, True])
    plan = q.explain()
    assert 'SORT BY [descending: [true], nulls_last: [true]] [col("x")]' in plan
    assert q.collect()["x"].to_list() == [3, 2, 1]

    q = lf.top_k(2, by=pl.lit(1))
    assert "SLICE[offset: 0, len: 2]" in q.explain()
    out = q.collect().rows()
    assert len(set(out)) == 2
    assert set(out) <= rows


@pytest.mark.parametrize(
    "expr",
    [
        pl.when(pl.col("x") > 1).then(1).otherwise(0),
        pl.when(pl.col("x") > 1).then(pl.col("y").sort()).otherwise(0),
        pl.when(pl.col("x") > 2).then(2).when(pl.col("x") > 1).then(1).otherwise(0),
        pl.when(pl.col("x") > 1).then(1).otherwise(0).cum_sum(),
        pl.when(pl.col("x").rank().over("g") > 1).then(1).otherwise(0),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_when_then_predicate_order_30299(expr: pl.Expr, engine: EngineType) -> None:
    lf = pl.LazyFrame(
        {"g": [1, 2, 1, 2, 1], "x": [5, 1, 4, 2, 3], "y": [50, 10, 40, 20, 30]}
    ).sort("x")
    q = lf.select(expr.alias("v"))

    assert "SORT" in q.explain(engine=engine)
    expected = q.collect(optimizations=pl.QueryOptFlags.none())
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_when_then_predicate_order_contexts_30299(engine: EngineType) -> None:
    lf = pl.LazyFrame({"g": [1, 1, 1], "x": [3, 1, 2], "y": [10, 30, 20]}).sort("x")
    x, y = pl.col("x"), pl.col("y")
    no_opt = pl.QueryOptFlags.none()

    for q in [
        lf.with_columns(v=pl.when(y.sort() > 15).then(1).otherwise(0)).unique(),
        lf.filter(pl.when(y.sort() > 15).then(True).otherwise(None)).unique(),
        lf.group_by("g").agg(pl.when(x > 1).then(1).otherwise(0)),
    ]:
        assert "SORT" in q.explain(engine=engine)
        assert_frame_equal(
            q.collect(engine=engine),
            q.collect(optimizations=no_opt),
            check_row_order=False,
        )

    # The order of a sum is not observed, so the sort can still go.
    q = lf.select(pl.when(x > 1).then(1).otherwise(0).sum())
    assert "SORT" not in q.explain(engine=engine)
    assert q.collect(engine=engine).item() == 2


def test_collect_maintain_order_false_drops_sort() -> None:
    nodes = []

    def callback(nt: Any, *_: Any) -> None:
        nt.set_node(nt.get_inputs()[0])  # Skip the sink.
        nodes.append(type(nt.view_current_node()).__name__)

    lf = pl.LazyFrame({"a": [2, 3, 1]}).sort("a")
    out = lf.collect(maintain_order=False, post_opt_callback=callback)  # type: ignore[call-overload]

    assert nodes == ["DataFrameScan"]
    assert_frame_equal(out, pl.DataFrame({"a": [1, 2, 3]}), check_row_order=False)
