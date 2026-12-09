from __future__ import annotations

import re
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import polars as pl
from polars.exceptions import InvalidOperationError, OutOfBoundsError
from polars.io.plugins import register_io_source
from polars.testing import assert_frame_equal
from polars.testing.asserts.series import assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from polars._typing import EngineType, JoinStrategy
    from tests.conftest import PlMonkeyPatch


def test_predicate_pushdown_follows_alias_of_sorted_expr() -> None:
    q = (
        pl.LazyFrame({"a": [1, 2], "b": [0, 0]})
        .with_columns(pl.col("a").set_sorted().alias("b"))
        .filter(pl.col("b") == 2)
    )
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [2], "b": [2]}))


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    "sort_key",
    [
        pl.col("a").alias("b"),
        pl.col("a").set_sorted().alias("b"),
        pl.col("a").alias("b").set_sorted(),
    ],
)
def test_sort_key_alias_leaves_filter_columns_unchanged(
    sort_key: pl.Expr, engine: EngineType
) -> None:
    sorted_lf = pl.LazyFrame({"a": [1, 2], "b": [2, 0]}).sort(sort_key, descending=True)
    q = sorted_lf.filter(pl.col("b") == 2)
    assert_frame_equal(q.collect(engine=engine), pl.DataFrame({"a": [1], "b": [2]}))
    assert 'FILTER col("b") == 2' in q.explain().split("SORT BY", 1)[1]

    # A slice makes the order matter: filtering before the sort would keep a row.
    q = sorted_lf.head(1).filter(pl.col("b") == 2)
    assert q.collect(engine=engine).is_empty()


def test_sort_key_alias_does_not_rename_window_partition() -> None:
    lf = pl.LazyFrame({"a": [1, 1, 2], "b": [1, 2, 1], "v": [1, 12, 10]})
    q = lf.sort(pl.col("b").alias("a"), pl.col("v").sum().over("a")).filter(
        pl.col("b") == 1
    )
    # Within b == 1 the sums over a are 13 and 10. Filtering first would remove
    # the second row from the first sum and reverse the order.
    plan = q.explain()
    assert plan.index("FILTER") < plan.index("SORT BY")
    assert_frame_equal(
        q.collect(), q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False))
    )


def test_filter_stays_above_fallible_sort_key(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    q = (
        pl.LazyFrame({"a": ["bad", "2"], "b": [0, 2]})
        .sort(pl.col("a").cast(pl.Int64).alias("b"))
        .filter(pl.col("b") == 2)
    )
    plan = q.explain()
    assert plan.index("FILTER") < plan.index("SORT BY")
    with pytest.raises(InvalidOperationError, match="conversion"):
        q.collect()


@pytest.mark.parametrize("select", [False, True])
@pytest.mark.parametrize("wrapped", [False, True])
def test_projection_swaps_filter_columns_once(*, select: bool, wrapped: bool) -> None:
    lf = pl.LazyFrame({"a": [1, 2], "b": [4, 3]})
    a, b = pl.col("a"), pl.col("b")
    if wrapped:
        a, b = a.set_sorted(), b.set_sorted(descending=True)
    project = lf.select if select else lf.with_columns
    q = project(a.alias("b"), b.alias("a")).filter(pl.col("a") - pl.col("b") > 1)
    out = q.collect()
    assert_frame_equal(
        out, q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False))
    )
    assert out["a"].to_list() == [4]


@pytest.mark.parametrize("aliases", [("x", "y"), ("y", "x")])
def test_window_partition_aliases_share_pushdown(
    aliases: tuple[str, str],
) -> None:
    lf = pl.LazyFrame({"a": [1, 1, 2], "v": [1, 3, 5]})
    q = lf.with_columns(
        *(pl.col("a").set_sorted().alias(name) for name in aliases),
        pl.col("v").sum().over("a").alias("s"),
    ).filter(pl.col("x") == 1, pl.col("v") > 1)
    plan = q.explain()
    above, below = plan.split("WITH_COLUMNS", 1)
    assert 'FILTER col("a") == 1' in below
    assert 'FILTER col("v") > 1' in above
    out = q.collect()
    assert_frame_equal(
        out, q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False))
    )
    assert out["s"].to_list() == [4]


def test_filter_on_partition_moves_below_grouped_cumulative_sum() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 1], "v": [3, 8, 1]})
    q = lf.with_columns(pl.col("v").cum_sum().over("a").alias("z")).filter(
        pl.col("a") == 1
    )
    plan = q.explain()
    assert plan.index("FILTER") > plan.index("WITH_COLUMNS")
    assert q.collect()["z"].to_list() == [3, 4]


@pytest.mark.parametrize(
    ("window", "expected"),
    [
        (pl.col("v").over("a", mapping_strategy="explode"), [3, 8]),
        (pl.col("v").first().over("a", order_by=pl.col("d").cum_sum()), [1, 1]),
    ],
)
def test_filter_stays_above_window_requiring_all_input_rows(
    window: pl.Expr, expected: list[int]
) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 1], "v": [3, 8, 1], "d": [1, -100, 1]})
    q = lf.with_columns(
        pl.col("a").alias("x"), pl.col("a").alias("y"), window.alias("z")
    ).filter(pl.col("x") == 1)
    plan = q.explain()
    assert plan.index("FILTER") < plan.index("WITH_COLUMNS")
    out = q.collect(engine="in-memory")
    assert_frame_equal(
        out,
        q.collect(
            engine="in-memory", optimizations=pl.QueryOptFlags(predicate_pushdown=False)
        ),
    )
    assert out["z"].to_list() == expected


@pytest.mark.parametrize("value", [-0.0, float("nan")])
def test_direct_float_equality_moves_below_window(value: float) -> None:
    lf = pl.LazyFrame({"f": [-0.0, 0.0, float("nan"), float("nan")], "v": [1, 2, 4, 8]})
    q = lf.with_columns(
        pl.col("f").alias("x"), pl.col("v").sum().over("f").alias("s")
    ).filter(pl.col("x") == value)
    plan = q.explain()
    assert plan.index("FILTER") > plan.index("WITH_COLUMNS")
    assert_frame_equal(
        q.collect(), q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False))
    )


def test_signed_zero_filter_keeps_entire_window_partition() -> None:
    lf = pl.LazyFrame({"f": [-0.0, 0.0, -0.0], "v": [1, 10, 2]})
    q = lf.with_columns(
        pl.col("f").alias("x"),
        pl.col("f").alias("y"),
        pl.col("v").sum().over("f").alias("s"),
    ).filter(1.0 / pl.col("x") > 0)
    assert q.collect()["s"].to_list() == [13]


def test_filter_keeps_window_errors(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    lf = pl.LazyFrame({"a": [1, 2, 1], "v": ["3", "bad", "1"]})
    q = lf.with_columns(
        pl.col("a").alias("x"),
        pl.col("a").alias("y"),
        pl.col("v").cast(pl.Int64).first().over("a").alias("z"),
    ).filter(pl.col("x") == 1)
    with pytest.raises(InvalidOperationError, match="conversion"):
        q.collect()


def test_cast_substitution_uses_input_before_sibling_rename(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    pl.DataFrame({"a": [b"a", b"b"], "b": [b"b", b"a"]}).write_parquet(path)
    q = (
        pl.scan_parquet(path)
        .with_columns(
            pl.col("a").set_sorted().alias("b"), pl.col("b").cast(pl.String).alias("c")
        )
        .filter(pl.col("c").str.starts_with("b"))
    )
    assert 'SELECTION: col("b").cast(String)' in q.explain()
    assert_frame_equal(
        q.collect(), q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False))
    )


def test_predicate_4906() -> None:
    one_day = timedelta(days=1)

    ldf = pl.DataFrame(
        {
            "dt": [
                date(2022, 9, 1),
                date(2022, 9, 10),
                date(2022, 9, 20),
            ]
        }
    ).lazy()

    assert ldf.filter(
        pl.min_horizontal((pl.col("dt") + one_day), date(2022, 9, 30))
        > date(2022, 9, 10)
    ).collect().to_dict(as_series=False) == {
        "dt": [date(2022, 9, 10), date(2022, 9, 20)]
    }


def test_predicate_null_block_asof_join() -> None:
    left = (
        pl.DataFrame(
            {
                "id": [1, 2, 3, 4],
                "timestamp": [
                    datetime(2022, 1, 1, 10, 0),
                    datetime(2022, 1, 1, 10, 1),
                    datetime(2022, 1, 1, 10, 2),
                    datetime(2022, 1, 1, 10, 3),
                ],
            }
        )
        .lazy()
        .set_sorted("timestamp")
    )

    right = (
        pl.DataFrame(
            {
                "id": [1, 2, 3] * 2,
                "timestamp": [
                    datetime(2022, 1, 1, 9, 59, 50),
                    datetime(2022, 1, 1, 10, 0, 50),
                    datetime(2022, 1, 1, 10, 1, 50),
                    datetime(2022, 1, 1, 8, 0, 0),
                    datetime(2022, 1, 1, 8, 0, 0),
                    datetime(2022, 1, 1, 8, 0, 0),
                ],
                "value": ["a", "b", "c"] * 2,
            }
        )
        .lazy()
        .set_sorted("timestamp")
    )

    assert_frame_equal(
        left.join_asof(right, by="id", on="timestamp")
        .filter(pl.col("value").is_not_null())
        .collect(),
        pl.DataFrame(
            {
                "id": [1, 2, 3],
                "timestamp": [
                    datetime(2022, 1, 1, 10, 0),
                    datetime(2022, 1, 1, 10, 1),
                    datetime(2022, 1, 1, 10, 2),
                ],
                "value": ["a", "b", "c"],
            }
        ),
        check_row_order=False,
    )


def test_predicate_strptime_6558() -> None:
    assert (
        pl.DataFrame({"date": ["2022-01-03", "2020-01-04", "2021-02-03", "2019-01-04"]})
        .lazy()
        .select(pl.col("date").str.strptime(pl.Date, format="%F"))
        .filter((pl.col("date").dt.year() == 2022) & (pl.col("date").dt.month() == 1))
        .collect()
    ).to_dict(as_series=False) == {"date": [date(2022, 1, 3)]}


def test_predicate_arr_first_6573() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6],
            "b": [6, 5, 4, 3, 2, 1],
        }
    )

    assert (
        df.lazy()
        .with_columns(pl.col("a").implode())
        .with_columns(pl.col("a").list.first())
        .filter(pl.col("a") == pl.col("b"))
        .collect()
    ).to_dict(as_series=False) == {"a": [1], "b": [1]}


def test_fast_path_comparisons() -> None:
    s = pl.Series(np.sort(np.random.randint(0, 50, 100)))

    assert_series_equal(s > 25, s.set_sorted() > 25)
    assert_series_equal(s >= 25, s.set_sorted() >= 25)
    assert_series_equal(s < 25, s.set_sorted() < 25)
    assert_series_equal(s <= 25, s.set_sorted() <= 25)


def test_predicate_pushdown_block_8661() -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 1, 1, 2, 2, 2, 2],
            "t": [1, 2, 3, 4, 4, 3, 2, 1],
            "x": [10, 20, 30, 40, 10, 20, 30, 40],
        }
    )
    assert df.lazy().sort(["g", "t"]).filter(
        (pl.col("x").shift() > 20).over("g")
    ).collect().to_dict(as_series=False) == {
        "g": [1, 2, 2],
        "t": [4, 2, 3],
        "x": [40, 30, 20],
    }


def test_predicate_pushdown_cumsum_9566() -> None:
    df = pl.DataFrame({"A": range(10), "B": ["b"] * 5 + ["a"] * 5})

    q = df.lazy().sort(["B", "A"]).filter(pl.col("A").is_in([8, 2]).cum_sum() == 1)

    assert q.collect()["A"].to_list() == [8, 9, 0, 1]


def test_predicate_pushdown_join_fill_null_10058() -> None:
    ids = pl.LazyFrame({"id": [0, 1, 2]})
    filters = pl.LazyFrame({"id": [0, 1], "filter": [True, False]})

    assert sorted(
        ids.join(filters, how="left", on="id")
        .filter(pl.col("filter").fill_null(True))
        .collect()
        .to_dict(as_series=False)["id"]
    ) == [0, 2]


def test_is_in_join_blocked() -> None:
    lf1 = pl.LazyFrame(
        {"Groups": ["A", "B", "C", "D", "E", "F"], "values0": [1, 2, 3, 4, 5, 6]}
    )
    lf2 = pl.LazyFrame(
        {"values_22": [1, 2, None, 4, 5, 6], "values_20": [1, 2, 3, 4, 5, 6]}
    )
    lf_all = lf2.join(
        lf1,
        left_on="values_20",
        right_on="values0",
        how="left",
        maintain_order="right_left",
    )

    for result in (
        lf_all.filter(~pl.col("Groups").is_in(["A", "B", "F"])),
        lf_all.remove(pl.col("Groups").is_in(["A", "B", "F"])),
    ):
        expected = pl.LazyFrame(
            {
                "values_22": [None, 4, 5],
                "values_20": [3, 4, 5],
                "Groups": ["C", "D", "E"],
            }
        )
        assert_frame_equal(result, expected)


def test_predicate_pushdown_group_by_keys() -> None:
    df = pl.LazyFrame(
        {"str": ["A", "B", "A", "B", "C"], "group": [1, 1, 2, 1, 2]}
    ).lazy()
    q = (
        df.group_by("group")
        .agg([pl.len().alias("str_list")])
        .filter(pl.col("group") == 1)
    )
    assert not q.explain().startswith("FILTER")
    assert q.explain(
        optimizations=pl.QueryOptFlags(predicate_pushdown=False)
    ).startswith("FILTER")


def test_predicate_pushdown_group_by_aliased_keys() -> None:
    df = pl.LazyFrame(
        {"str": ["A", "B", "A", "B", "C"], "group": [1, 1, 2, 1, 2]}
    ).lazy()
    # When a group_by key is a simple column reference with an alias,
    # the predicate on the aliased name should still be pushed down
    # (rewritten to reference the original column).
    q = (
        df.group_by(pl.col("group").alias("grp"))
        .agg([pl.len().alias("str_list")])
        .filter(pl.col("grp") == 1)
    )
    assert not q.explain().startswith("FILTER")
    assert q.explain(
        optimizations=pl.QueryOptFlags(predicate_pushdown=False)
    ).startswith("FILTER")


def test_no_predicate_push_down_with_cast_and_alias_11883() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    out = (
        df.lazy()
        .select(pl.col("a").cast(pl.Int64).alias("b"))
        .filter(pl.col("b") == 1)
        .filter((pl.col("b") >= 1) & (pl.col("b") < 1))
    )
    assert (
        re.search(
            r"FILTER.*FROM\n\s*DF",
            out.explain(optimizations=pl.QueryOptFlags(predicate_pushdown=True)),
        )
        is None
    )


def test_no_predicate_pushdown_with_non_elementwise_keys_29456() -> None:
    df = pl.DataFrame({"flag": [1, 1, 0, 0, 1, 0]}).lazy()
    out = (
        df.group_by(
            after="flag",
            before=pl.col("flag").shift(1),
            maintain_order=True,
        )
        .len()
        .filter(pl.col("after") == 0)
    )

    assert out.explain(
        optimizations=pl.QueryOptFlags(predicate_pushdown=True)
    ).startswith("FILTER")

    assert_frame_equal(
        out.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=True)),
        out.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)),
    )


def test_no_predicate_pushdown_with_non_elementwise_predicate_29456() -> None:
    df = pl.DataFrame({"x": [0, 1, 1, 0]}).lazy()
    out = df.group_by("x", maintain_order=True).len().filter(pl.col("x").shift(1) == 0)

    assert out.explain(
        optimizations=pl.QueryOptFlags(predicate_pushdown=True)
    ).startswith("FILTER")

    assert_frame_equal(
        out.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=True)),
        out.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)),
    )

    df2 = pl.DataFrame({"x": [1, 1, 1]}).lazy()
    out2 = df.group_by("x", maintain_order=True).len().filter(pl.len() == 3)

    assert out2.explain(
        optimizations=pl.QueryOptFlags(predicate_pushdown=True)
    ).startswith("FILTER")

    assert_frame_equal(
        out2.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=True)),
        out2.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)),
    )


@pytest.mark.parametrize(
    "predicate",
    [
        0,
        "x",
        [2, 3],
        {"x": 1},
        pl.Series([1, 2, 3]),
        None,
    ],
)
def test_invalid_filter_predicates(predicate: Any) -> None:
    df = pl.DataFrame({"colx": ["aa", "bb", "cc", "dd"]})
    with pytest.raises(TypeError, match="invalid predicate"):
        df.filter(predicate)


def test_fast_path_boolean_filter_predicates() -> None:
    df = pl.DataFrame({"colx": ["aa", "bb", "cc", "dd"]})
    df_empty = df.clear()

    assert_frame_equal(df.filter(False), df_empty)
    assert_frame_equal(df.filter(True), df)

    assert_frame_equal(df.remove(True), df_empty)
    assert_frame_equal(df.remove(False), df)


def test_predicate_pushdown_boundary_12102() -> None:
    df = pl.DataFrame({"x": [1, 2, 4], "y": [1, 2, 4]})

    lf = (
        df.lazy()
        .filter(pl.col("y") > 1)
        .filter(pl.col("x") == pl.min("x"))
        .filter(pl.col("y") > 2)
    )

    result = lf.collect()
    result_no_ppd = lf.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False))
    assert_frame_equal(result, result_no_ppd)


def test_take_can_block_predicate_pushdown() -> None:
    df = pl.DataFrame({"x": [1, 2, 4], "y": [False, True, True]})
    lf = (
        df.lazy()
        .filter(pl.col("y"))
        .filter(pl.col("x") == pl.col("x").gather(0))
        .filter(pl.col("y"))
    )
    result = lf.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=True))
    assert result.to_dict(as_series=False) == {"x": [2], "y": [True]}


def test_literal_series_expr_predicate_pushdown() -> None:
    # No pushdown should occur in this case, because otherwise the filter will
    # attempt to filter 3 rows with a boolean mask of 2 rows.
    lf = pl.LazyFrame({"x": [0, 1, 2]})

    for res in (
        lf.filter(pl.col("x") > 0).filter(pl.Series([True, True])),
        lf.remove(pl.col("x") <= 0).remove(pl.Series([False, False])),
    ):
        assert res.collect().to_series().to_list() == [1, 2]

    # Pushdown should occur here; series is being used as part of an `is_in`.
    for res in (
        lf.filter(pl.col("x") > 0).filter(pl.col("x").is_in([0, 1])),
        lf.remove(pl.col("x") <= 0).remove(~pl.col("x").is_in([0, 1])),
    ):
        assert re.search(r"FILTER .*\nFROM\n\s*DF", res.explain(), re.DOTALL)
        assert res.collect().to_series().to_list() == [1]


def test_multi_alias_pushdown() -> None:
    lf = pl.LazyFrame({"a": [1], "b": [1]})

    actual = lf.with_columns(m="a", n="b").filter((pl.col("m") + pl.col("n")) < 2)
    plan = actual.explain()

    assert plan.count("FILTER") == 1
    assert re.search(r"FILTER.*FROM\n\s*DF", plan, re.DOTALL) is not None

    with pytest.warns(UserWarning, match="Comparisons with None always result in null"):
        # confirm we aren't using `eq_missing` in the query plan (denoted as " ==v ")
        assert " ==v " not in lf.select(pl.col("a").filter(a=None)).explain()


def test_predicate_pushdown_with_window_projections_12637() -> None:
    lf = pl.LazyFrame(
        {
            "key": [1],
            "key_2": [1],
            "key_3": [1],
            "value": [1],
            "value_2": [1],
            "value_3": [1],
        }
    )

    actual = lf.with_columns(
        (pl.col("value") * 2).over("key").alias("value_2"),
        (pl.col("value") * 2).over("key").alias("value_3"),
    ).filter(pl.col("key") == 5)

    plan = actual.explain()

    print(plan)
    assert (
        re.search(r'FILTER col\("key"\) == 5\s*FROM\n\s*DF', plan, re.DOTALL)
        is not None
    )
    assert plan.count("FILTER") == 1

    actual = (
        lf.with_columns(
            (pl.col("value") * 2).over("key", "key_2").alias("value_2"),
            (pl.col("value") * 2).over("key", "key_2").alias("value_3"),
        )
        .filter(pl.col("key") == 5)
        .filter(pl.col("key_2") == 5)
    )

    plan = actual.explain()
    assert plan.count("FILTER") == 1
    assert re.search(r"FILTER.*FROM\n\s*DF", plan, re.DOTALL) is not None
    actual = (
        lf.with_columns(
            (pl.col("value") * 2).over("key", "key_2").alias("value_2"),
            (pl.col("value") * 2).over("key", "key_3").alias("value_3"),
        )
        .filter(pl.col("key") == 5)
        .filter(pl.col("key_2") == 5)
    )

    plan = actual.explain()
    assert plan.count("FILTER") == 2
    assert (
        re.search(r'FILTER col\("key"\) == 5\s*FROM\n\s*DF', plan, re.DOTALL)
        is not None
    )

    actual = (
        lf.with_columns(
            (pl.col("value") * 2).over("key", pl.col("key_2") + 1).alias("value_2"),
            (pl.col("value") * 2).over("key", "key_2").alias("value_3"),
        )
        .filter(pl.col("key") == 5)
        .filter(pl.col("key_2") == 5)
    )
    plan = actual.explain()
    assert plan.count("FILTER") == 2
    assert (
        re.search(r'FILTER col\("key"\) == 5\s*FROM\n\s*DF', plan, re.DOTALL)
        is not None
    )

    # Should block when .over() contains groups-sensitive expr
    actual = (
        lf.with_columns(
            (pl.col("value") * 2).over("key", pl.sum("key_2")).alias("value_2"),
            (pl.col("value") * 2).over("key", "key_2").alias("value_3"),
        )
        .filter(pl.col("key") == 5)
        .filter(pl.col("key_2") == 5)
    )

    plan = actual.explain()
    assert plan.count("FILTER") == 1
    assert "FILTER" in plan
    assert re.search(r"FILTER.*FROM\n\s*DF", plan, re.DOTALL) is None
    # Ensure the implementation doesn't accidentally push a window expression
    # that only refers to the common window keys.
    actual = lf.with_columns(
        (pl.col("value") * 2).over("key").alias("value_2"),
    ).filter(pl.len().over("key") == 1)

    plan = actual.explain()
    assert re.search(r"FILTER.*FROM\n\s*DF", plan, re.DOTALL) is None
    assert plan.count("FILTER") == 1

    # Test window in filter
    actual = lf.filter(pl.len().over("key") == 1).filter(pl.col("key") == 1)
    plan = actual.explain()
    assert plan.count("FILTER") == 2
    assert (
        re.search(
            r'FILTER len\(\).over\(\[col\("key"\)\]\) == 1\s*FROM\n\s*FILTER',
            plan,
        )
        is not None
    )
    assert (
        re.search(r'FILTER col\("key"\) == 1\s*FROM\n\s*DF', plan, re.DOTALL)
        is not None
    )


def test_predicate_pushdown_with_overwritten_window_key_28428() -> None:
    lf = pl.LazyFrame(
        {
            "group": ["a", "a", "b", "b"],
            "value": [10, 1, 100, -20],
            "row_id": [0, 1, 2, 3],
        }
    )

    q = (
        lf.with_columns(
            pl.col("value").sum().over("group").alias("group_sum"),
            pl.lit("x").alias("group"),
        )
        .filter(pl.col("group") == "x")
        .select("row_id", "group", "value", "group_sum")
    )

    expected = pl.DataFrame(
        {
            "row_id": [0, 1, 2, 3],
            "group": ["x", "x", "x", "x"],
            "value": [10, 1, 100, -20],
            "group_sum": [11, 11, 80, 80],
        }
    )

    assert_frame_equal(q.collect(), expected)
    assert_frame_equal(q.collect(optimizations=pl.QueryOptFlags.none()), expected)


def test_predicate_reduction() -> None:
    # ensure we get clean reduction without casts
    lf = pl.LazyFrame({"a": [1], "b": [2]})
    for filter_frame in (lf.filter, lf.remove):
        assert (
            "cast"
            not in filter_frame(
                pl.col("a") > 1,
                pl.col("b") > 1,
            ).explain()
        )


def test_or_factoring_hoists_shared_conjunct() -> None:
    # `(a > 1 AND b > 4) OR (a > 1 AND c > 7)` shares `a > 1` across both OR
    # branches. `simplify_predicate` factors it out so the predicate becomes
    # `a > 1 AND (b > 4 OR c > 7)`.
    lf = pl.LazyFrame({"a": [1, 2, 3], "b": [4, 5, 6], "c": [7, 8, 9]})
    query = lf.filter(
        ((pl.col("a") > 1) & (pl.col("b") > 4))
        | ((pl.col("a") > 1) & (pl.col("c") > 7))
    )
    plan = query.explain()
    # Shared conjunct hoisted out (appears once, not twice).
    assert plan.count('col("a") > 1') == 1, plan
    # Both residual branches survive the rewrite.
    assert 'col("b") > 4' in plan, plan
    assert 'col("c") > 7' in plan, plan

    expected = pl.DataFrame({"a": [2, 3], "b": [5, 6], "c": [8, 9]})
    assert_frame_equal(query.collect(), expected)


def test_or_implied_predicates_pushed_past_join() -> None:
    # `(s == x AND p < 20) OR (s == y AND p > 50)` cannot cross the join, but it
    # implies `s == x OR s == y` on one side and `p < 20 OR p > 50` on the other.
    # Those go into the scans; the disjunction itself is still applied at the join.
    fact = pl.LazyFrame({"k": [1, 1, 2, 2, 3, 3], "p": [10, 60, 10, 60, 10, 60]})
    dim = pl.LazyFrame({"k": [1, 2, 3], "s": ["x", "y", "z"]})
    query = fact.join(dim, on="k").filter(
        ((pl.col("s") == "x") & (pl.col("p") < 20))
        | ((pl.col("s") == "y") & (pl.col("p") > 50))
    )
    plan = query.explain()
    join_at = plan.index("JOIN")
    assert plan.index('(col("p") < 20) | (col("p") > 50)') > join_at, plan
    assert plan.index('(col("s") == "x") | (col("s") == "y")') > join_at, plan
    assert plan.count('(col("s") == "x") & (col("p") < 20)') == 1, plan

    expected = pl.DataFrame({"k": [1, 2], "p": [10, 60], "s": ["x", "y"]})
    assert_frame_equal(query.collect().sort("k"), expected)
    assert_frame_equal(
        query.collect().sort("k"),
        query.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)).sort(
            "k"
        ),
    )


def test_or_implied_predicates_not_derived_without_a_join() -> None:
    # On a single relation the implied predicate would only repeat work.
    lf = pl.LazyFrame({"a": [1, 2, 3, 4], "b": [1, 1, 2, 2]})
    query = lf.filter(((pl.col("a") > 1) & (pl.col("b") == 1)) | (pl.col("a") == 4))
    plan = query.explain()
    assert plan.count('col("a") == 4') == 1, plan
    assert_frame_equal(query.collect(), pl.DataFrame({"a": [2, 4], "b": [1, 2]}))


def test_or_implied_predicates_skip_nondeterministic() -> None:
    # Pushing an implied predicate evaluates its terms a second time, which is
    # unsound when they could disagree with the evaluation at the join.
    fact = pl.LazyFrame({"k": [1, 2, 3], "a": [1, 2, 3]})
    dim = pl.LazyFrame({"k": [1, 2, 3], "s": ["x", "y", "z"]})
    udf = pl.col("a").map_elements(lambda x: bool(hash(x) % 2), return_dtype=pl.Boolean)
    query = fact.join(dim, on="k").filter(
        (udf & (pl.col("s") == "x")) | (udf.not_() & (pl.col("s") == "y"))
    )
    plan = query.explain()
    assert plan.count("python_udf") == 2, plan
    # The deterministic side is still derived.
    assert plan.index('(col("s") == "x") | (col("s") == "y")') > plan.index("JOIN")


def test_cse_skips_inherently_nondeterministic_subexpressions() -> None:
    # Two `list.sample` calls are independent random draws and must not be
    # folded by CSE into a single shared alias.
    lf = pl.LazyFrame({"x": [[1, 2, 3]]})
    query = lf.select(
        a=pl.col("x").list.sample(1, seed=None),
        b=pl.col("x").list.sample(1, seed=None),
    )
    plan = query.explain()
    assert plan.count("list.sample") == 2, plan
    assert "__POLARS_CSER_" not in plan, plan


def test_all_any_cleanup_at_single_predicate_case() -> None:
    plan = pl.LazyFrame({"a": [1], "b": [2]}).select(["a"]).drop_nulls().explain()
    assert "horizontal" not in plan
    assert "all" not in plan


def test_hconcat_predicate() -> None:
    # Predicates shouldn't be pushed down past an hconcat as we can't filter
    # across the different inputs
    lf1 = pl.LazyFrame(
        {
            "a1": [0, 1, 2, 3, 4],
            "a2": [5, 6, 7, 8, 9],
        }
    )
    lf2 = pl.LazyFrame(
        {
            "b1": [0, 1, 2, 3, 4],
            "b2": [5, 6, 7, 8, 9],
        }
    )

    query = pl.concat(
        [
            lf1.filter(pl.col("a1") < 4),
            lf2.filter(pl.col("b1") > 0),
        ],
        how="horizontal",
    ).filter(pl.col("b2") < 9)

    expected = pl.DataFrame(
        {
            "a1": [0, 1, 2],
            "a2": [5, 6, 7],
            "b1": [1, 2, 3],
            "b2": [6, 7, 8],
        }
    )
    result = query.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=True))
    assert_frame_equal(result, expected)


def test_predicate_pd_join_13300() -> None:
    # https://github.com/pola-rs/polars/issues/13300

    lf = pl.LazyFrame({"col3": range(10, 14), "new_col": range(11, 15)})
    lf_other = pl.LazyFrame({"col4": [0, 11, 2, 13]})

    lf = lf.join(lf_other, left_on="new_col", right_on="col4", how="left")
    for res in (
        lf.filter(pl.col("new_col") < 12),
        lf.remove(pl.col("new_col") >= 12),
    ):
        assert res.collect().to_dict(as_series=False) == {"col3": [10], "new_col": [11]}


def test_filter_eq_missing_13861() -> None:
    lf = pl.LazyFrame({"a": [1, None, 3], "b": ["xx", "yy", None]})
    lf_empty = lf.clear()

    with pytest.warns(UserWarning, match="Comparisons with None always result in null"):
        assert_frame_equal(lf.collect().filter(a=None), lf_empty.collect())

    with pytest.warns(UserWarning, match="Comparisons with None always result in null"):
        assert_frame_equal(lf.collect().remove(a=None), lf.collect())

    with pytest.warns(UserWarning, match="Comparisons with None always result in null"):
        lff = lf.filter(a=None)
    assert lff.collect().rows() == []
    assert " ==v " not in lff.explain()  # check no `eq_missing` op

    with pytest.warns(UserWarning, match="Comparisons with None always result in null"):
        assert_frame_equal(lf.collect().filter(a=None), lf_empty.collect())

    with pytest.warns(UserWarning, match="Comparisons with None always result in null"):
        assert_frame_equal(lf.collect().remove(a=None), lf.collect())

    for filter_expr in (
        pl.col("a").eq_missing(None),
        pl.col("a").is_null(),
    ):
        assert lf.collect().filter(filter_expr).rows() == [(None, "yy")]


@pytest.mark.parametrize("how", ["left", "inner"])
def test_predicate_pushdown_block_join(how: Any) -> None:
    q = (
        pl.LazyFrame({"a": [1]})
        .join(
            pl.LazyFrame({"a": [2], "b": [1]}),
            left_on=["a"],
            right_on=["b"],
            how=how,
        )
        .filter(pl.col("a") == 1)
    )
    assert_frame_equal(q.collect(optimizations=pl.QueryOptFlags.none()), q.collect())


def test_predicate_push_down_with_alias_15442() -> None:
    df = pl.DataFrame({"a": [1]})
    output = (
        df.lazy()
        .filter(pl.col("a").alias("x").drop_nulls() > 0)
        .collect(optimizations=pl.QueryOptFlags(predicate_pushdown=True))
    )
    assert output.to_dict(as_series=False) == {"a": [1]}


def test_predicate_slice_pushdown_list_gather_17492(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    lf = pl.LazyFrame({"val": [[1], [1, 1]], "len": [1, 2]})

    assert_frame_equal(
        lf.filter(pl.col("len") == 2).filter(pl.col("val").list.get(1) == 1),
        lf.slice(1, 1),
    )

    # null_on_oob=True can pass

    plan = (
        lf.filter(pl.col("len") == 2)
        .filter(pl.col("val").list.get(1, null_on_oob=True) == 1)
        .explain()
    )

    assert re.search(r"FILTER.*FROM\n\s*DF", plan, re.DOTALL) is not None

    # Also check slice pushdown
    q = lf.with_columns(pl.col("val").list.get(1).alias("b")).slice(1, 1)

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "val": [[1, 1]],
                "len": pl.Series([2], dtype=pl.Int64),
                "b": pl.Series([1], dtype=pl.Int64),
            }
        ),
    )


def test_predicate_pushdown_struct_unnest_19632() -> None:
    lf = pl.LazyFrame({"a": [{"a": 1, "b": 2}]}).unnest("a")

    q = lf.filter(pl.col("a") == 1)
    plan = q.explain()

    assert "FILTER" in plan
    assert plan.index("FILTER") < plan.index("UNNEST")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"a": 1, "b": 2}),
    )

    # With `pl.struct()`
    lf = pl.LazyFrame({"a": 1, "b": 2}).select(pl.struct(pl.all())).unnest("a")

    q = lf.filter(pl.col("a") == 1)
    plan = q.explain()

    assert "FILTER" in plan
    assert plan.index("FILTER") < plan.index("UNNEST")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"a": 1, "b": 2}),
    )

    # With `value_counts()`
    lf = pl.LazyFrame({"a": [1]}).select(pl.col("a").value_counts()).unnest("a")

    q = lf.filter(pl.col("a") == 1)
    plan = q.explain()

    assert plan.index("FILTER") < plan.index("UNNEST")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {"a": 1, "count": 1}, schema={"a": pl.Int64, "count": pl.get_index_type()}
        ),
    )


@pytest.mark.parametrize(
    "predicate",
    [
        pl.col("v") == 7,
        pl.col("v") != 99,
        pl.col("v") > 0,
        pl.col("v") < 999,
        pl.col("v").is_in([7]),
        pl.col("v").cast(pl.Boolean),
        pl.col("b"),
    ],
)
@pytest.mark.parametrize("alias", [True, False])
@pytest.mark.parametrize("join_type", ["left", "right"])
def test_predicate_pushdown_join_19772(
    predicate: pl.Expr, join_type: str, alias: bool
) -> None:
    left = pl.LazyFrame({"k": [1, 2]})
    right = pl.LazyFrame({"k": [1], "v": [7], "b": True})

    if join_type == "right":
        [left, right] = [right, left]

    if alias:
        predicate = predicate.alias(":V")

    q = left.join(right, on="k", how=join_type).filter(predicate)  # type: ignore[arg-type]

    expect = pl.DataFrame({"k": 1, "v": 7, "b": True})

    if join_type == "right":
        expect = expect.select("v", "b", "k")

    assert_frame_equal(q.collect(optimizations=pl.QueryOptFlags.none()), expect)
    assert_frame_equal(q.collect(), expect)


def test_predicate_pushdown_scalar_20489() -> None:
    df = pl.DataFrame({"a": [1]})
    mask = pl.Series([False])

    assert_frame_equal(
        df.lazy().with_columns(b=pl.Series([2])).filter(mask).collect(),
        pl.DataFrame(schema={"a": pl.Int64, "b": pl.Int64}),
    )


def test_predicates_not_split_when_pushdown_disabled_20475() -> None:
    # This is important for the eager `DataFrame.filter()`, as that runs without
    # predicate pushdown enabled. Splitting the predicates in that case can
    # severely degrade performance.
    q = pl.LazyFrame({"a": 1, "b": 1, "c": 1}).filter(
        pl.col("a") > 0, pl.col("b") > 0, pl.col("c") > 0
    )
    assert (
        q.explain(optimizations=pl.QueryOptFlags(predicate_pushdown=False)).count(
            "FILTER"
        )
        == 1
    )


def test_predicate_filtering_against_nulls() -> None:
    df = pl.DataFrame({"num": [1, 2, None, 4]})

    for res in (
        df.filter(pl.col("num") > 2),
        df.filter(pl.col("num").is_in([3, 4, 5])),
    ):
        assert res["num"].to_list() == [4]

    for res in (
        df.remove(pl.col("num") <= 2),
        df.remove(pl.col("num").is_in([1, 2, 3])),
    ):
        assert res["num"].to_list() == [None, 4]

    for res in (
        df.filter(pl.col("num").ne_missing(None)),
        df.remove(pl.col("num").eq_missing(None)),
    ):
        assert res["num"].to_list() == [1, 2, 4]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            (
                pl.LazyFrame({"a": [1], "b": [2], "c": [3]})
                .rename({"a": "A", "b": "a"})
                .select("A", "c")
                .filter(pl.col("A") == 1)
            ),
            pl.DataFrame({"A": 1, "c": 3}),
        ),
        (
            (
                pl.LazyFrame({"a": [1], "b": [2], "c": [3]})
                .rename({"b": "a", "a": "A"})
                .select("A", "c")
                .filter(pl.col("A") == 1)
            ),
            pl.DataFrame({"A": 1, "c": 3}),
        ),
        (
            (
                pl.LazyFrame({"a": [1], "b": [2], "c": [3]})
                .rename({"a": "b", "b": "a"})
                .select("a", "b", "c")
                .filter(pl.col("b") == 1)
            ),
            pl.DataFrame({"a": 2, "b": 1, "c": 3}),
        ),
        (
            (
                pl.LazyFrame({"a": [1], "b": [2], "c": [3]})
                .rename({"a": "b", "b": "a"})
                .select("b", "c")
                .filter(pl.col("b") == 1)
            ),
            pl.DataFrame({"b": 1, "c": 3}),
        ),
        (
            (
                pl.LazyFrame({"a": [1], "b": [2], "c": [3]})
                .rename({"b": "a", "a": "b"})
                .select("a", "b", "c")
                .filter(pl.col("b") == 1)
            ),
            pl.DataFrame({"a": 2, "b": 1, "c": 3}),
        ),
    ],
)
def test_predicate_pushdown_lazy_rename_22373(
    query: pl.LazyFrame,
    expected: pl.DataFrame,
) -> None:
    assert_frame_equal(
        query.collect(),
        expected,
    )

    # Ensure filter is pushed past rename
    plan = query.explain()
    assert plan.index("FILTER") > plan.index("SELECT")


@pytest.mark.parametrize(
    "base_query",
    [
        (  # Fallible expr in earlier `with_columns()`
            pl.LazyFrame({"a": [[1]]})
            .with_columns(MARKER=1)
            .with_columns(b=pl.col("a").list.get(1, null_on_oob=False))
        ),
        (  # Fallible expr in earlier `filter()`
            pl.LazyFrame({"a": [[1]]})
            .with_columns(MARKER=1)
            .filter(
                pl.col("a")
                .list.get(1, null_on_oob=False)
                .cast(pl.Boolean, strict=False)
            )
        ),
        (  # Fallible expr in earlier `select()`
            pl.LazyFrame({"a": [[1]]})
            .with_columns(MARKER=1)
            .select("a", "MARKER", b=pl.col("a").list.get(1, null_on_oob=False))
        ),
    ],
)
def test_predicate_pushdown_pushes_past_fallible(
    base_query: pl.LazyFrame, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Ensure baseline fails
    with pytest.raises(OutOfBoundsError, match="index is out of bounds"):
        base_query.collect()

    q = base_query.filter(pl.col("a").list.len() > 1)

    plan = q.explain()

    assert plan.index("list.len") > plan.index("MARKER")

    assert_frame_equal(q.collect(), pl.DataFrame(schema=q.collect_schema()))

    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")

    with pytest.raises(OutOfBoundsError, match="index is out of bounds"):
        q.collect()


def test_predicate_pushdown_fallible_exprs_22284(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    q = (
        pl.LazyFrame({"a": ["xyz", "123", "456", "789"]})
        .with_columns(MARKER=1)
        .filter(pl.col.a.str.contains(r"^\d{3}$"))
        .filter(pl.col.a.cast(pl.Int64) >= 123)
    )

    plan = q.explain()

    assert (
        plan.index('FILTER col("a").strict_cast(Int64) >= 123')
        < plan.index("MARKER")
        < plan.index(r'FILTER col("a").str.contains(["^\d{3}$"])')
    )

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": ["123", "456", "789"],
                "MARKER": 1,
            }
        ),
    )

    lf = pl.LazyFrame(
        {
            "str_date": ["2025-01-01", "20250101"],
            "data_source": ["system_1", "system_2"],
        }
    )

    q = lf.filter(pl.col("data_source") == "system_1").filter(
        pl.col("str_date").str.to_datetime("%Y-%m-%d", strict=True)
        == datetime(2025, 1, 1)
    )

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "str_date": ["2025-01-01"],
                "data_source": ["system_1"],
            }
        ),
    )

    q = lf.with_columns(
        pl.col("str_date").str.to_datetime("%Y-%m-%d", strict=True)
    ).filter(pl.col("data_source") == "system_1")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "str_date": [datetime(2025, 1, 1)],
                "data_source": ["system_1"],
            }
        ),
    )

    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")

    with pytest.raises(
        InvalidOperationError, match=r"`str` to `datetime\[μs\]` failed"
    ):
        q.collect()


def test_predicate_pushdown_single_fallible() -> None:
    lf = pl.LazyFrame({"a": [0, 1]}).with_columns(MARKER=pl.lit(1, dtype=pl.Int64))

    q = lf.filter(pl.col("a").cast(pl.Boolean))

    plan = q.explain()

    assert plan.index('FILTER col("a").strict_cast(Boolean)') > plan.index("MARKER")

    assert_frame_equal(q.collect(), pl.DataFrame({"a": 1, "MARKER": 1}))


def test_predicate_pushdown_split_pushable(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    lf = pl.LazyFrame({"a": [1, 999]}).with_columns(MARKER=pl.lit(1, dtype=pl.Int64))

    q = lf.filter(
        pl.col("a") == 1,  # pushable
        pl.col("a").cast(pl.Int8) == 1,  # fallible
    )

    plan = q.explain()

    assert (
        plan.index('FILTER col("a").strict_cast(Int8) == 1')
        < plan.index("MARKER")
        < plan.index('FILTER col("a") == 1')
    )

    assert_frame_equal(q.collect(), pl.DataFrame({"a": 1, "MARKER": 1}))

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")

        with pytest.raises(
            InvalidOperationError, match="conversion from `i64` to `i8` failed"
        ):
            q.collect()

    q = lf.filter(
        pl.col("a").cast(pl.UInt16) == 1,
        pl.col("a").sort() == 1,
    )

    plan = q.explain()

    print(plan)
    assert plan.index(
        'FILTER (col("a").strict_cast(UInt16) == 1) & (col("a").sort(asc) == 1)'
    ) < plan.index("MARKER")

    assert_frame_equal(q.collect(), pl.DataFrame({"a": 1, "MARKER": 1}))

    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
        assert_frame_equal(q.collect(), pl.DataFrame({"a": 1, "MARKER": 1}))

    # Ensure it is not pushed past a join

    # Baseline
    q = lf.join(
        lf.drop("MARKER").collect().lazy(),
        on="a",
        how="inner",
        coalesce=False,
        maintain_order="left_right",
    ).filter(pl.col("a_right") == 1)

    plan = q.explain()

    assert not plan.startswith("FILTER")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": 1,
                "MARKER": 1,
                "a_right": 1,
            }
        ),
    )

    q = lf.join(
        lf.drop("MARKER").collect().lazy(),
        on="a",
        how="inner",
        coalesce=False,
        maintain_order="left_right",
    ).filter(pl.col("a_right").cast(pl.Int16) == 1)

    plan = q.explain()

    assert plan.startswith("FILTER")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": 1,
                "MARKER": 1,
                "a_right": 1,
            }
        ),
    )

    # With a select node in between

    q = (
        lf.join(
            lf.drop("MARKER").collect().lazy(),
            on="a",
            how="inner",
            coalesce=False,
            maintain_order="left_right",
        )
        .select(
            "a",
            "a_right",
            "MARKER",
        )
        .filter(pl.col("a_right").cast(pl.Int16) == 1)
    )

    plan = q.explain()

    assert plan.startswith("FILTER")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": 1,
                "a_right": 1,
                "MARKER": 1,
            }
        ),
    )


def test_predicate_pushdown_fallible_literal_in_filter_expr() -> None:
    # Fallible operations on literals inside of the predicate expr should not
    # block pushdown.

    # Pushdown will also push any fallible expression if it's the only accumulated
    # predicate, we insert this dummy predicate to ensure the predicate is being
    # pushed solely because it is considered infallible.
    dummy_predicate = pl.lit(1) == pl.lit(1)

    lf = pl.LazyFrame(
        {"column": "2025-01-01", "column_date": datetime(2025, 1, 1), "integer": 1}
    )

    q = lf.with_columns(
        MARKER=1,
    ).filter(
        pl.col("column_date")
        == pl.lit("2025-01-01").str.to_datetime("%Y-%m-%d", strict=True),
        dummy_predicate,
    )

    plan = q.explain()

    assert plan.index("FILTER") > plan.index("MARKER")

    assert q.collect().height == 1

    q = lf.with_columns(
        MARKER=1,
    ).filter(
        pl.col("column_date") == pl.lit("2025-01-01").str.strptime(pl.Datetime),
        dummy_predicate,
    )

    plan = q.explain()

    assert plan.index("FILTER") > plan.index("MARKER")

    assert q.collect().height == 1

    q = lf.with_columns(
        MARKER=1,
    ).filter(
        pl.col("integer") == pl.lit("1").cast(pl.Int64, strict=True), dummy_predicate
    )

    plan = q.explain()

    assert plan.index("FILTER") > plan.index("MARKER")

    assert q.collect().height == 1


def test_predicate_does_not_split_barrier_expr() -> None:
    q = (
        pl.LazyFrame({"a": [1, 2, 3]})
        .with_row_index()
        .filter(pl.col("a") > 1, pl.col("a").sort() == 3)
    )

    plan = q.explain()

    assert plan.startswith('FILTER (col("a") > 1) & (col("a").sort(asc) == 3)')

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"a": 3}).with_row_index(offset=2),
    )


def test_predicate_passes_set_sorted_22397() -> None:
    plan = (
        pl.LazyFrame({"a": [1, 2, 3]})
        .with_columns(MARKER=1, b=pl.lit(1))
        .set_sorted("a")
        .filter(pl.col("a") <= 1)
        .explain()
    )
    assert plan.index("FILTER") > plan.index("MARKER")


@pytest.mark.filterwarnings("ignore")
def test_predicate_pass() -> None:
    plan = (
        pl.LazyFrame({"a": [1, 2, 3]})
        .with_columns(MARKER=pl.col("a"))
        .filter(pl.col("a").map_elements(lambda x: x > 2, return_dtype=pl.Boolean))
        .explain()
    )
    assert plan.index("FILTER") > plan.index("MARKER")


def test_predicate_pushdown_auto_disable_strict() -> None:
    # Test that type-coercion automatically switches strict cast to
    # non-strict/overflowing for compatible types, allowing the predicate to be
    # pushed.
    lf = pl.LazyFrame(
        {"column": "2025-01-01", "column_date": datetime(2025, 1, 1), "integer": 1},
        schema={
            "column": pl.String,
            "column_date": pl.Datetime("ns"),
            "integer": pl.Int64,
        },
    )

    q = lf.with_columns(
        MARKER=1,
    ).filter(
        pl.col("column_date").cast(pl.Datetime("us")) == pl.lit(datetime(2025, 1, 1)),
        pl.col("integer") == 1,
    )

    plan = q.explain()
    assert plan.index("FILTER") > plan.index("MARKER")

    q = lf.with_columns(
        MARKER=1,
    ).filter(
        pl.col("column_date").cast(pl.Datetime("us"), strict=False)
        == pl.lit(datetime(2025, 1, 1)),
        pl.col("integer").cast(pl.Int128, strict=True) == 1,
    )

    plan = q.explain()
    assert plan.index("FILTER") > plan.index("MARKER")


@pytest.mark.may_fail_lazy_schema  # reason: declared-schema
def test_predicate_pushdown_map_elements_io_plugin_22860() -> None:
    def generator(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        n_rows: int | None,
        batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        df = pl.DataFrame({"row_nr": [1, 2, 3, 4, 5], "y": [0, 1, 0, 1, 1]})
        assert predicate is not None
        yield df.filter(predicate)

    q = register_io_source(
        io_source=generator, schema={"x": pl.Int64, "y": pl.Int64}
    ).filter(pl.col("y").map_elements(bool, return_dtype=pl.Boolean))

    plan = q.explain()
    assert plan.index("SELECTION") > plan.index("PYTHON SCAN")

    assert_frame_equal(
        q.collect(engine="in-memory"),
        pl.DataFrame({"row_nr": [2, 4, 5], "y": [1, 1, 1]}),
    )


def test_duplicate_filter_removal_23243() -> None:
    lf = pl.LazyFrame({"x": [1, 2, 3]})

    q = lf.filter(pl.col("x") == 2, pl.col("x") == 2)

    expect = pl.DataFrame({"x": [2]})

    plan = q.explain()

    assert plan.split("\n", 1)[0] == 'FILTER col("x") == 2'

    assert_frame_equal(q.collect(), expect)


@pytest.mark.parametrize("maintain_order", [True, False])
def test_no_predicate_pushdown_on_modified_groupby_keys_21439(
    maintain_order: bool,
) -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    q = (
        df.lazy()
        .group_by(pl.col.a + 1, maintain_order=maintain_order)
        .agg()
        .filter(pl.col.a <= 3)
    )
    expected = pl.DataFrame({"a": [2, 3]})
    assert_frame_equal(q.collect(), expected, check_row_order=maintain_order)

    df = pl.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]})
    q = (
        df.lazy()
        .group_by([(pl.col.a + 1).alias("b"), pl.col.b.alias("a")], maintain_order=True)
        .agg()
        .filter(pl.col.b <= 2)
        .select(pl.col.b)
    )
    expected = pl.DataFrame({"b": [2]})
    assert_frame_equal(q.collect(), expected, check_row_order=maintain_order)


def test_no_predicate_pushdown_on_modified_groupby_keys_21439b() -> None:
    df = pl.DataFrame(
        {
            "time": pl.datetime_range(
                datetime(2021, 1, 1),
                datetime(2021, 1, 2),
                timedelta(minutes=15),
                eager=True,
            )
        }
    )
    eager = (
        df.group_by(pl.col("time").dt.hour())
        .agg()
        .filter(pl.col("time").is_between(0, 10))
    )
    lazy = (
        df.lazy()
        .group_by(pl.col("time").dt.hour())
        .agg()
        .filter(pl.col("time").is_between(0, 10))
        .collect()
    )
    assert_frame_equal(eager, lazy, check_row_order=False)


def test_no_predicate_pushdown_unpivot() -> None:
    data = {"a": [5, 2, 8, 2], "b": [99, 33, 77, 44]}

    for index, pred in [("a", pl.col.a == 2), (["b", "a"], pl.col.b != 33)]:
        lf = pl.LazyFrame(data).unpivot(on="b", index=index).filter(pred)
        plan = lf.explain()
        assert plan.index("FILTER") > plan.index("UNPIVOT")


def test_replace_strict_predicate_merging() -> None:
    df = pl.LazyFrame({"x": [True, True, True, False]})
    out = (
        df.filter(pl.col("x")).filter(pl.col("x").replace_strict(True, True)).collect()
    )
    assert out.height == 3


def test_pred_pd_before_proj_pd_26611() -> None:
    a = pl.LazyFrame({"x": [1, 2, 3], "y": [4, 5, 6]})
    b = pl.LazyFrame({"x": [1, 2, 3]})

    q = a.join(b, on="x").filter(pl.col("y") > 0).select("x")
    assert q.explain().startswith("INNER JOIN")

    q = a.filter(pl.col.y > 0).group_by("x").agg([])
    assert q.explain().startswith("AGGREGATE")


def test_projection_pushed_past_join_26693() -> None:
    a = pl.LazyFrame({"x": [1, 2, 3], "y": [1, 2, 3]})
    b = pl.LazyFrame({"x": [1, 2, 3], "y": [1, 2, 3]})

    plan = a.filter(pl.col.y > 0).join(b, on="x").group_by("x").agg([]).explain()

    assert plan.index("simple π") > plan.index("INNER JOIN")


def test_predicate_pushdown_sort_slice_26803() -> None:
    df = pl.DataFrame({"rank": [1, 2, 3, 4, 5], "score": [10, 4, 6, 2, 8]})

    for lazy, eager in [
        (
            df.lazy().sort("rank").head(3).filter(pl.col("rank") > 2),
            df.sort("rank").head(3).filter(pl.col("rank") > 2),
        ),
        (
            df.lazy().sort("rank").tail(3).filter(pl.col("rank") < 4),
            df.sort("rank").tail(3).filter(pl.col("rank") < 4),
        ),
        (
            df.lazy().sort("rank", descending=True).head(3).filter(pl.col("rank") < 4),
            df.sort("rank", descending=True).head(3).filter(pl.col("rank") < 4),
        ),
        (
            df.lazy().top_k(3, by="rank").filter(pl.col("rank") < 5),
            df.top_k(3, by="rank").filter(pl.col("rank") < 5),
        ),
        (
            df.lazy().bottom_k(3, by="rank").filter(pl.col("rank") > 1),
            df.bottom_k(3, by="rank").filter(pl.col("rank") > 1),
        ),
    ]:
        assert_frame_equal(lazy.collect(), eager, check_row_order=False)


def test_predicate_slice_pushdown_26816() -> None:
    q = (
        pl.LazyFrame({"a": [0, 1, 2, 3, 4, 5]})
        .with_columns(s=pl.sum_horizontal("*", "*"))
        .filter(pl.col("a") > 1)
        .head(3)
    )

    plan = q.explain()

    assert plan.index("WITH_COLUMNS") < plan.index("SLICE") < plan.index("FILTER")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"a": [2, 3, 4], "s": [4, 6, 8]}),
    )


def test_repeated_slice_pushdown_26815() -> None:
    q = (
        pl.concat(
            [
                pl.LazyFrame({"a": [0, 1, 2, 3, 4]}),
                pl.LazyFrame({"a": [5, 6, 7, 8, 9]}),
            ]
        )
        .slice(3, 5)
        .tail(3)
    )

    plan = q.explain()
    assert plan.index("SLICED UNION[maintain_order: true]: (3, 5)") > plan.index(
        "SLICE[offset: -3, len: 3]"
    )
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [5, 6, 7]}))


def test_predicate_pushdown_block_at_embedded_slice_union_26824() -> None:
    q = (
        pl.concat(
            [
                pl.LazyFrame({"a": [0, 1, 2, 3, 4]}),
                pl.LazyFrame({"a": [5, 6, 7, 8, 9]}),
            ]
        )
        .head(3)
        .filter(pl.col("a") > 1)
    )

    plan = q.explain()
    assert plan.index("FILTER") < plan.index("SLICED UNION")
    assert_frame_equal(q.collect(), pl.DataFrame({"a": 2}))


def test_predicate_pushdown_block_at_embedded_slice_distinct_26824() -> None:
    q = (
        pl.LazyFrame({"a": [0, 1, 1]})
        .unique(maintain_order=True)
        .head(1)
        .filter(pl.col("a") >= 1)
    )

    plan = q.explain()
    assert plan.index("FILTER") < plan.index("UNIQUE")
    assert q.collect().height == 0


def test_predicate_pushdown_block_at_embedded_slice_join_26824() -> None:
    q = (
        pl.LazyFrame({"a": [0, 1, 2], "b": [0, 1, 2]})
        .join(
            pl.LazyFrame({"a": [0, 1, 2, 3, 4], "b": [9, 8, 7, 6, 5]}),
            on="a",
            how="full",
            maintain_order="left_right",
        )
        .slice(1, 2)
        .filter(pl.col("b") >= 1)
    )

    plan = q.explain()
    assert plan.index("FILTER") < plan.index("JOIN")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "a": [1, 2],
                "b": [1, 2],
                "a_right": [1, 2],
                "b_right": [8, 7],
            }
        ),
    )


def test_predicate_pushdown_block_at_embedded_slice_groupby_26824() -> None:
    q = (
        pl.LazyFrame({"a": [0, 1, 2], "b": [0, 1, 2]})
        .group_by("a", maintain_order=True)
        .agg(pl.len())
        .head(2)
        .filter(pl.col("a") >= 1)
    )

    plan = q.explain()
    assert plan.index("FILTER") < plan.index("AGGREGATE")

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {"a": 1, "len": 1},
            schema_overrides={"len": pl.get_index_type()},
        ),
    )


def test_filter_contradiction_collapses() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3], "b": [3, 2, 1], "flag": [True, False, True]})
    collapsing = [
        lf.filter(pl.col("a") > 1).filter(~(pl.col("a") > 1)),  # A AND NOT A
        lf.filter(pl.col("a") == 2).filter(pl.col("a") != 2),  # == AND !=
        lf.filter(pl.col("a").is_in([])),  # empty is_in
        lf.filter(pl.lit(False)),  # literal false
        lf.filter(pl.col("a") < 2).filter(pl.col("a") >= 3),  # disjoint inequalities
        lf.filter(pl.col("a").is_between(2, 3)).filter(
            pl.col("a").is_between(0, 1)
        ),  # disjoint is_between
        lf.filter(pl.col("a") == 5).filter(pl.col("a") > 10),  # == outside range
        lf.filter(pl.col("a") >= 3)
        .filter(pl.col("a") <= 3)
        .filter(pl.col("a") != 3),  # point range ruled out by !=
        lf.filter(pl.col("a").is_in([1, 2])).filter(
            pl.col("a").is_in([3, 4])
        ),  # disjoint is_in
        lf.filter(pl.col("a").is_in([1, 2]))
        .filter(pl.col("a") != 1)
        .filter(pl.col("a") != 2),  # is_in fully excluded by !=
        lf.filter(pl.col("flag") & ~pl.col("flag")),  # structural flag AND NOT flag
        lf.filter(
            (pl.col("a") > pl.col("b")) & (pl.col("a") < pl.col("b"))
        ),  # disjoint comparisons on two columns (a > b AND a < b)
        lf.filter(pl.col("a") == 2).filter(
            ~pl.col("a").is_in([1, 2])
        ),  # point range ruled out by negated is_in
        lf.filter(pl.col("a").is_in([2])).filter(
            ~pl.col("a").is_in([2])
        ),  # is_in haystack fully disallowed by negated is_in
        lf.filter(pl.col("a").is_null()).filter(
            pl.col("a") > 1
        ),  # is_null but a comparison requires non-null
        lf.filter(pl.col("a").is_null()).filter(
            ~pl.col("a").is_in([5])
        ),  # is_null but a negated is_in also drops nulls
        lf.filter(pl.col("a").is_null()).filter(
            pl.col("a").is_not_null()
        ),  # is_null AND is_not_null
        lf.filter(
            (pl.col("a") == pl.col("b")) & pl.col("a").is_null()
        ),  # a == b makes both non-null, contradicting a.is_null()
        lf.filter(
            (pl.col("a") != pl.col("b")) & pl.col("b").is_null()
        ),  # any comparison makes both non-null: a != b contradicts b.is_null()
    ]
    for q in collapsing:
        # The FILTER node is gone from the optimized plan and the result is empty;
        # disabling `simplify_expression` keeps it, proving the rewrite owns it.
        assert "FILTER" not in q.explain()
        assert q.collect().is_empty()
        assert "FILTER" in q.explain(
            optimizations=pl.QueryOptFlags(simplify_expression=False)
        )

    # `>= AND <=` on the same operands is satisfiable (the equal rows), so it
    # must not be folded away.
    q = lf.filter((pl.col("a") >= pl.col("b")) & (pl.col("a") <= pl.col("b")))
    assert_frame_equal(q.select("a", "b").collect(), pl.DataFrame({"a": [2], "b": [2]}))

    # An `is_in` that still overlaps the range keeps its rows.
    q = lf.filter(pl.col("a").is_in([1, 2, 3])).filter(pl.col("a") >= 2)
    assert "FILTER" in q.explain()
    assert_frame_equal(q.select("a").collect(), pl.DataFrame({"a": [2, 3]}))

    # `is_not_null` alongside a comparison is consistent (both drop nulls): not a
    # contradiction, the filter is kept and the comparison's rows survive.
    q = lf.filter(pl.col("a").is_not_null()).filter(pl.col("a") > 1)
    assert "FILTER" in q.explain()
    assert_frame_equal(q.select("a").collect(), pl.DataFrame({"a": [2, 3]}))

    # `is_null` alone is satisfiable in general (no value constraint to conflict),
    # so it is not collapsed even when this data happens to have no null rows.
    q = lf.filter(pl.col("a").is_null())
    assert "FILTER" in q.explain()

    # `ne_missing` is null-safe (`null != 4` is True), so unlike a plain `!=` it is
    # NOT a null-dropping value constraint: `a.is_null() AND a.ne_missing(4)` is
    # satisfiable on the null rows and must not be collapsed.
    nulls = pl.LazyFrame({"a": [None, 1, 4]}, schema={"a": pl.Int64})
    q = nulls.filter(pl.col("a").is_null()).filter(pl.col("a").ne_missing(4))
    assert "FILTER" in q.explain()
    assert_frame_equal(
        q.select("a").collect(),
        pl.DataFrame({"a": [None]}, schema={"a": pl.Int64}),
    )

    # The null-safe `eq_missing` keeps nulls (`null == null` is True), so unlike a
    # plain `==` it does NOT imply non-null: `a.eq_missing(b) AND a.is_null()` is
    # satisfiable on the rows where both are null and must not be collapsed.
    pairs = pl.LazyFrame(
        {"a": [None, 1], "b": [None, 2]}, schema={"a": pl.Int64, "b": pl.Int64}
    )
    q = pairs.filter(pl.col("a").eq_missing(pl.col("b"))).filter(pl.col("a").is_null())
    assert "FILTER" in q.explain()
    assert_frame_equal(
        q.select("a", "b").collect(),
        pl.DataFrame({"a": [None], "b": [None]}, schema={"a": pl.Int64, "b": pl.Int64}),
    )


def test_filter_contradiction_fallible_error_handling(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    # `(cast > 0) AND (cast <= 0)` is always false, and the strict cast would
    # overflow Int8 (so it can error).
    cast_a = pl.col("a").cast(pl.Int8, strict=True)
    lf = pl.LazyFrame({"a": [1000]}).filter((cast_a > 0) & (cast_a <= 0))

    # By default the contradiction is dropped, so the cast never runs: empty.
    assert lf.collect().is_empty()

    # With error preservation on, the filter must NOT be dropped, so the overflow
    # still surfaces.
    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    with pytest.raises(InvalidOperationError):
        lf.collect()


def test_filter_contradiction_keeps_nondeterministic_eval_body() -> None:
    lf = pl.LazyFrame({"x": [[1, -1]] * 10})
    first = pl.col("x").list.eval(pl.element().shuffle()).list.first()
    q = lf.filter((first > 0) & (first <= 0))

    plan = q.explain()
    assert "FILTER" in plan, plan
    assert plan.count("shuffle") == 2, plan


@pytest.mark.parametrize(
    "predicate",
    [
        (pl.col("b") & ~pl.col("b")) ^ True,
        ((pl.col("x") > 1) & (pl.col("x") <= 1)) ^ True,
        (pl.col("b") & ~pl.col("b")) == False,  # noqa: E712
        (pl.col("b") & ~pl.col("b")).is_null(),
        ~((~pl.col("b") | pl.col("b")).not_() ^ False),
        ~pl.col("s").is_in(pl.Series([], dtype=pl.String)),
        pl.col("s").is_in(pl.Series([], dtype=pl.String)).is_null(),
        pl.col("c") | ((pl.col("b") & ~pl.col("b")) ^ True),
        # Rewrites that replace a column with a scalar change the length.
        (pl.col("b") | True).sum() == 3,
        (pl.col("b") & False).len() == 3,
        pl.col("s").is_in(pl.Series([], dtype=pl.String)).len() == 3,
    ],
)
def test_filter_simplify_only_at_predicate_root(predicate: pl.Expr) -> None:
    # Rewrites like `A & ~A -> false` treat null as false, which is only valid where
    # the value is used as the filter predicate, not when nested under e.g. NOT/XOR.
    df = pl.DataFrame(
        {
            "b": [True, False, None],
            "c": [False, False, False],
            "x": [0, 2, None],
            "s": ["a", "b", None],
        }
    )
    expected = df.filter(df.select(predicate.fill_null(False)).to_series())
    assert_frame_equal(df.filter(predicate), expected)
    assert_frame_equal(df.lazy().filter(predicate).collect(), expected)


def test_filter_simplify_through_and_or_at_predicate_root() -> None:
    # Below AND/OR at the root only whether a value is true matters, so the
    # null-as-false rewrites still apply there.
    lf = pl.LazyFrame({"a": [1, None, 3], "b": [True, None, False]})
    contradiction = pl.col("b") & ~pl.col("b")
    for predicate, removed in [
        ((pl.col("a") > 1) | contradiction, 'col("b")'),
        ((pl.col("a") > 1) | pl.col("a").is_in([]), "is_in"),
        ((pl.col("a") > 1) & ((pl.col("a") < 3) | contradiction), 'col("b")'),
    ]:
        q = lf.filter(predicate)
        assert removed not in q.explain()
        assert removed in q.explain(
            optimizations=pl.QueryOptFlags(simplify_expression=False)
        )
        assert_frame_equal(
            q.collect(),
            lf.collect().filter(
                lf.select(predicate.fill_null(False)).collect().to_series()
            ),
        )


def test_filter_range_tightening() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3, 4, 5]})

    # Each redundant chain tightens to the same optimized plan as its minimal
    # hand-written form, and returns the same rows.
    cases = [
        # Redundant lower bounds collapse to the tightest one.
        (
            lf.filter(pl.col("a") >= 1).filter(pl.col("a") >= 3),
            lf.filter(pl.col("a") >= 3),
        ),
        # Mixed strictness on the same value: the strict bound wins.
        (
            lf.filter(pl.col("a") >= 3).filter(pl.col("a") > 3),
            lf.filter(pl.col("a") > 3),
        ),
        # A redundant lower drops while the upper is kept (lower then upper).
        (
            lf.filter(pl.col("a") >= 1)
            .filter(pl.col("a") <= 4)
            .filter(pl.col("a") >= 2),
            lf.filter((pl.col("a") >= 2) & (pl.col("a") <= 4)),
        ),
        # Equality subsumes a looser bound and rebuilds back to `col == v`.
        (
            lf.filter(pl.col("a") == 3).filter(pl.col("a") >= 1),
            lf.filter(pl.col("a") == 3),
        ),
        # `!=` on an inclusive endpoint tightens the bound to exclusive.
        (
            lf.filter(pl.col("a") >= 3).filter(pl.col("a") != 3),
            lf.filter(pl.col("a") > 3),
        ),
        # `!=` outside the range is redundant and dropped.
        (
            lf.filter(pl.col("a") <= 3).filter(pl.col("a") != 9),
            lf.filter(pl.col("a") <= 3),
        ),
        # A negated comparison folds to its complement (`!(a > 3)` is `a <= 3`).
        (
            lf.filter(~(pl.col("a") > 3)),
            lf.filter(pl.col("a") <= 3),
        ),
        (
            lf.filter(~(pl.col("a") >= 3)),
            lf.filter(pl.col("a") < 3),
        ),
    ]
    for redundant, minimal in cases:
        assert redundant.explain() == minimal.explain()
        assert_frame_equal(redundant.collect(), minimal.collect())
        # Turning the rewrite off keeps the redundant comparison in the plan.
        assert (
            redundant.explain(optimizations=pl.QueryOptFlags(simplify_expression=False))
            != redundant.explain()
        )

    # A `!is_in` kept verbatim preserves the engine's null semantics: `null.is_in(..)`
    # is null, so `~` stays null and the row is dropped. Folding `!is_in(<empty>)` to
    # always-true would instead keep the null row, which is why no such fold exists.
    nulls = pl.LazyFrame({"a": [None, 1]}, schema={"a": pl.Int64})
    q = nulls.filter(~pl.col("a").is_in(pl.Series("", [[]], dtype=pl.List(pl.Int64))))
    assert "FILTER" in q.explain()
    assert_frame_equal(
        q.select("a").collect(), pl.DataFrame({"a": [1]}, schema={"a": pl.Int64})
    )


def test_filter_cross_column_equality_propagation() -> None:
    lf = pl.LazyFrame({"a": [5, 5, 1], "b": [5, 6, 1]})
    no_simplify = pl.QueryOptFlags(simplify_expression=False)

    # `a == b AND a == 5` derives `b == 5` (and drops the now-redundant `a == b`):
    # the optimized plan pins b to 5, which it does not without the rewrite.
    q = lf.filter((pl.col("a") == pl.col("b")) & (pl.col("a") == 5))
    assert 'col("b") == 5' in q.explain()
    assert 'col("b") == 5' not in q.explain(optimizations=no_simplify)
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [5], "b": [5]}))

    # Transitive: `a == b AND b == c AND a == 7` derives `b == 7` and `c == 7`,
    # neither present without the rewrite.
    lf3 = pl.LazyFrame({"a": [7, 7], "b": [7, 8], "c": [7, 7]})
    q3 = lf3.filter(
        (pl.col("a") == pl.col("b")) & (pl.col("b") == pl.col("c")) & (pl.col("a") == 7)
    )
    assert 'col("b") == 7' in q3.explain()
    assert 'col("c") == 7' in q3.explain()
    assert 'col("b") == 7' not in q3.explain(optimizations=no_simplify)
    assert_frame_equal(q3.collect(), pl.DataFrame({"a": [7], "b": [7], "c": [7]}))

    # Open bound: `a == b AND a > 1` derives `b > 1` while keeping the equality,
    # so (3, 5) is dropped (both > 1 but unequal) while (2, 2) survives.
    lf_bound = pl.LazyFrame({"a": [2, 3, 0], "b": [2, 5, 0]})
    q_bound = lf_bound.filter((pl.col("a") == pl.col("b")) & (pl.col("a") > 1))
    assert 'col("b") > 1' in q_bound.explain()
    assert 'col("b") > 1' not in q_bound.explain(optimizations=no_simplify)
    assert_frame_equal(q_bound.collect(), pl.DataFrame({"a": [2], "b": [2]}))

    # `a == b` with no fixed value or bound: nothing to propagate, plan unchanged.
    q_noop = lf.filter(pl.col("a") == pl.col("b"))
    assert q_noop.explain() == q_noop.explain(optimizations=no_simplify)
    assert_frame_equal(q_noop.collect(), pl.DataFrame({"a": [5, 1], "b": [5, 1]}))

    # `is_in` / `!is_in` propagate across `a == b` for contradiction detection only;
    # nothing emittable changes, so the rule must not rewrite. (Counting them as a
    # rewrite would re-fire the rule on its own output every pass and the optimizer
    # would never converge, so these tests completing at all is the regression pin.)
    q_set = lf.filter((pl.col("a") == pl.col("b")) & pl.col("a").is_in([1, 5]))
    assert "FILTER" in q_set.explain()
    assert_frame_equal(q_set.collect(), pl.DataFrame({"a": [5, 1], "b": [5, 1]}))

    q_negset = lf.filter((pl.col("a") == pl.col("b")) & ~pl.col("a").is_in([9]))
    assert "FILTER" in q_negset.explain()
    assert_frame_equal(q_negset.collect(), pl.DataFrame({"a": [5, 1], "b": [5, 1]}))

    # Conflicting cross-column constraints collapse the filter to an empty scan.
    conflicting = [
        lf.filter(
            (pl.col("a") == pl.col("b")) & (pl.col("a") == 5) & (pl.col("b") == 6)
        ),  # a == b forces a, b equal, but a == 5 and b == 6
        lf.filter(
            (pl.col("a") == pl.col("b")) & (pl.col("a") == 5) & (pl.col("b") != 5)
        ),  # a == b AND a == 5 forces b == 5, contradicting b != 5
        lf.filter(
            (pl.col("a") == pl.col("b")) & (pl.col("a") > 5) & (pl.col("b") < 3)
        ),  # open bound: a == b carries a > 5 onto b, contradicting b < 3
    ]
    for q in conflicting:
        assert "FILTER" not in q.explain()
        assert q.collect().is_empty()
        assert "FILTER" in q.explain(optimizations=no_simplify)


def test_filter_constraint_nested_scalar_no_panic() -> None:
    # Nested dtypes have no order, so comparisons on them are kept as they are
    # (`AnyValue`'s ordering panics on them).
    lf = pl.LazyFrame({"a": [[1, 2], [3]], "b": [1, 2]})

    q = lf.filter((pl.col("a") == [1, 2]) & (pl.col("a") == [1, 2]))
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [[1, 2]], "b": [1]}))

    q = lf.filter((pl.col("a") == [1, 2]) & (pl.col("a") != [3]))
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [[1, 2]], "b": [1]}))

    q = lf.filter((pl.col("a") == [1, 2]) & (pl.col("a") == [3]))
    assert q.collect().is_empty()

    q = lf.filter((pl.col("a") == [1, 2]) & (pl.col("a") != [1, 2]))
    assert q.collect().is_empty()

    lf = pl.LazyFrame({"a": [[1], [3]], "b": [[2], [3]]})
    q = lf.filter(
        (pl.col("a") == pl.col("b")) & (pl.col("a") == [1]) & (pl.col("b") == [2])
    )
    assert q.collect().is_empty()


def test_filter_constraint_decimal_mixed_scale_29901() -> None:
    lf = pl.LazyFrame({"d": [Decimal("1")]})

    # 0.5 is not a value of the scale-0 column, so its bound is kept as is.
    q = lf.filter((pl.col("d") >= Decimal("0.5")) & (pl.col("d") >= Decimal("6")))
    assert q.explain().count('col("d")') == 2
    assert q.collect().is_empty()

    q = lf.filter((pl.col("d") <= Decimal("6")) & (pl.col("d") <= Decimal("0.5")))
    assert q.collect().is_empty()

    # 6.00 is exactly 6 at scale 0, so the bounds merge.
    q = lf.filter((pl.col("d") >= Decimal("0")) & (pl.col("d") >= Decimal("6.00")))
    assert q.explain() == lf.filter(pl.col("d") >= Decimal("6")).explain()
    assert q.collect().is_empty()

    # Same value at different scales: the exclusive bound wins.
    q = lf.filter((pl.col("d") >= Decimal("1.0")) & (pl.col("d") > Decimal("1")))
    assert q.collect().is_empty()

    q = lf.filter((pl.col("d") == Decimal("1.00")) & (pl.col("d") >= Decimal("0.5")))
    assert_frame_equal(q.collect(), lf.collect())

    # 100 doesn't fit the column's precision, so it isn't a value of the column.
    lf = pl.LazyFrame({"d": [Decimal("1")]}, schema={"d": pl.Decimal(1, 0)})
    q = lf.filter((pl.col("d") < Decimal("100")) & (pl.col("d") < Decimal("200")))
    assert_frame_equal(q.collect(), lf.collect())

    # `b != 0` carries over to `a` but resolves away against `a >= 0.5`, which
    # can't carry over to the scale-0 `b`. This must not rewrite on every pass.
    lf = pl.LazyFrame(
        {"a": [Decimal("1.0")], "b": [Decimal("1")]},
        schema={"a": pl.Decimal(10, 1), "b": pl.Decimal(10, 0)},
    )
    q = lf.filter(
        (pl.col("a") == pl.col("b"))
        & (pl.col("a") >= Decimal("0.5"))
        & (pl.col("b") != Decimal("0"))
    )
    assert_frame_equal(q.collect(), lf.collect())

    # An `is_between` with endpoints that aren't values of the column is kept.
    lf_d = pl.LazyFrame({"d": [0, 1, 2]}, schema={"d": pl.Decimal(38, 0)})
    q = lf_d.filter(
        pl.col("d").is_between(Decimal("0"), Decimal("1.5")) & (pl.col("d") <= 2)
    )
    assert q.collect()["d"].to_list() == [Decimal("0"), Decimal("1")]
    lf_i = pl.LazyFrame({"i": [0, 1, 2, 3]})
    q = lf_i.filter(
        pl.col("i").is_between(pl.lit(1, pl.Int32), pl.lit(5, pl.Int16))
        & (pl.col("i") <= 2)
    )
    assert q.collect()["i"].to_list() == [1, 2]

    # Across `a == b`, set members that aren't values of the other column drop out.
    lf_ab = pl.LazyFrame(
        {"a": [Decimal("1.0"), Decimal("2.5")], "b": [Decimal("1"), Decimal("2")]},
        schema={"a": pl.Decimal(10, 1), "b": pl.Decimal(10, 0)},
    )
    q = lf_ab.filter(
        (pl.col("a") == pl.col("b"))
        & pl.col("a").is_in([Decimal("1.0"), Decimal("2.5")])
    )
    assert_frame_equal(q.collect(), lf_ab.head(1).collect())
    q = lf_ab.filter((pl.col("a") == pl.col("b")) & pl.col("a").is_in([Decimal("2.5")]))
    assert "FILTER" not in q.explain()
    assert q.collect().is_empty()

    # `is_in` sets of different scales hold equal values that don't hash the same.
    lf = pl.LazyFrame(
        {"a": [Decimal("1.0")], "b": [Decimal("1.00")]},
        schema={"a": pl.Decimal(10, 1), "b": pl.Decimal(10, 2)},
    )
    q = lf.filter(
        (pl.col("a") == pl.col("b"))
        & pl.col("a").is_in([Decimal("1.0")])
        & pl.col("b").is_in([Decimal("1.00")])
    )
    assert_frame_equal(q.collect(), lf.collect())


@pytest.mark.parametrize(
    "predicate",
    [
        (pl.col("x") < Decimal("-0.0001"))
        & (pl.col("x") <= pl.lit(Decimal("-1"), pl.Decimal(18, 4))),
        (pl.col("x") < pl.lit(Decimal("0"), pl.Decimal(10, 4)))
        & (pl.col("x") <= pl.lit(Decimal("-1"), pl.Decimal(18, 4))),
        (pl.col("x") < pl.lit(Decimal("0"), pl.Decimal(10, 4)))
        & pl.col("x").is_between(
            pl.lit(Decimal("-3"), pl.Decimal(18, 4)),
            pl.lit(Decimal("-1"), pl.Decimal(18, 4)),
        ),
    ],
)
def test_filter_constraint_literals_of_other_decimal_precision(
    predicate: pl.Expr,
) -> None:
    # Bounds that don't order against each other are kept, not dropped.
    lf = pl.LazyFrame(
        {"x": [Decimal("-0.5"), Decimal("-2")]}, schema={"x": pl.Decimal(18, 4)}
    )
    assert_frame_equal(
        lf.filter(predicate).collect(),
        lf.filter(predicate).collect(optimizations=pl.QueryOptFlags.none()),
    )
    assert lf.filter(predicate).collect().height == 1


def test_filter_constraint_column_with_its_own_order() -> None:
    # An enum compares by its declared categories, so a bound on it does not order
    # the way the string literals do: under z < a < m, `== "z"` and `>= "m"` cannot
    # both hold and neither comparison may be dropped.
    dtype = pl.Enum(["z", "a", "m"])
    lf = pl.LazyFrame({"key": pl.Series(["z", "a", "m"], dtype=dtype), "v": [1, 2, 3]})

    q = lf.filter((pl.col("key") == "z") & (pl.col("key") >= "m"))
    assert q.explain().count('col("key")') == 2
    assert q.collect().is_empty()


def test_predicate_pushdown_after_collect_schema_26882() -> None:
    # Resolving schema mid-build caches DSL->IR conversion with schema-only `opt_flags`
    # (eg: no predicate pushdown); subsequent `collect` should NOT skip optimisations
    left = pl.LazyFrame({"id": [1, 2, 3, 4], "status": ["A", "B", "A", "A"]})
    right = pl.LazyFrame({"id": [1, 2, 3, 4], "category": [1, 2, 1, 2]})

    def _build() -> pl.LazyFrame:
        return left.join(right, on="id", how="inner").filter(
            (pl.col("status") == "A") & (pl.col("category") == 1)
        )

    expected_plan = _build().explain()

    cached = _build()
    cached.collect_schema()
    assert cached.explain() == expected_plan

    # both filters pushed *below* the join
    join_idx = expected_plan.index("INNER JOIN")
    assert "FILTER" not in expected_plan[:join_idx]
    assert_frame_equal(cached.collect(), _build().collect(), check_row_order=False)


def test_predicate_normalization() -> None:
    DATA = pl.DataFrame({"a": [1, 2, 3, 4], "b": [10, 20, 30, 40], "c": [5, 6, 7, 8]})
    A, B, C = pl.col("a") > 0, pl.col("b") > 0, pl.col("c") > 0

    def make_source(counter: Any) -> Any:
        def source(
            with_columns: Any, predicate: Any, n_rows: Any, batch_size: Any
        ) -> Any:
            counter[0] += 1  # one physical scan
            out = DATA
            if predicate is not None:
                out = out.filter(predicate)
            if with_columns is not None:
                out = out.select(with_columns)
            yield out

        return register_io_source(source, schema=DATA.schema, is_pure=True)

    def scans(branch1: Any, branch2: Any) -> Any:
        counter = [0]
        lf = make_source(counter)
        # The streaming engine reads a pure source per branch instead of caching it.
        pl.collect_all([branch1(lf), branch2(lf)], engine="in-memory")
        return counter[0]

    out = scans(lambda lf: lf.filter((A & B) & C), lambda lf: lf.filter(A & (B & C)))
    assert out == 1
    out = scans(lambda lf: lf.filter(A & B & C), lambda lf: lf.filter(C & B & A))
    assert out == 1


def test_predicate_simplification_stable_28267() -> None:
    df = pl.LazyFrame({"value": [2, 3, 3, None]})
    q = df.filter(
        pl.col("value").is_between(1, 2) & pl.col("value").is_between(2, 3).not_()
    )

    plan = q.explain()

    assert plan.find("is_between") < plan.find("&")


def test_or_factoring_skips_udf_conjunct() -> None:
    # A UDF is opaque, so factoring it out of the OR would collapse two evaluations
    # into one. Unlike CSE, OR factoring makes no exception for same-identity UDFs.
    lf = pl.LazyFrame(
        {"a": [1, 2, 3], "b": [True, False, True], "c": [False, True, True]}
    )
    udf = pl.col("a").map_elements(lambda x: bool(hash(x) % 2), return_dtype=pl.Boolean)
    query = lf.filter((udf & pl.col("b")) | (udf & pl.col("c")))

    plan = query.explain()
    assert plan.count("python_udf") == 2, plan

    assert_frame_equal(
        query.collect(),
        query.collect(
            optimizations=pl.QueryOptFlags(
                simplify_expression=False, predicate_pushdown=False
            )
        ),
    )


def test_or_factoring_skips_nondeterminism_in_eval_body() -> None:
    # `list.eval` bodies are part of an expression's identity, so non-determinism
    # inside one must block factoring just like non-determinism outside it.
    lf = pl.LazyFrame(
        {
            "x": [[1, 2], [3, 4]],
            "b": [True, False],
            "c": [False, True],
        }
    )
    nondet = pl.col("x").list.eval(pl.element().shuffle()).list.first() % 2 == 0
    query = lf.filter((nondet & pl.col("b")) | (nondet & pl.col("c")))

    plan = query.explain()
    assert plan.count("shuffle") == 2, plan


def test_predicate_pushdown_fallible_inside_list_eval() -> None:
    lf = pl.LazyFrame({"k": [1, 2], "a": [["1"], ["bad"]]})

    q = lf.filter(pl.col("k") == 1).filter(
        pl.col("a").list.eval(pl.element().cast(pl.Int64)).list.first() == 1
    )

    plan = q.explain()
    assert plan.index("list.eval") < plan.index('FILTER col("k")')

    assert_frame_equal(q.collect(), pl.DataFrame({"k": [1], "a": [["1"]]}))


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_predicate_not_pushed_below_scalar_select(engine: EngineType) -> None:
    lf = pl.LazyFrame({"g": [1, 2], "x": [1, 2]})

    q = lf.select(pl.lit(None).alias("g")).filter(pl.lit(False))
    assert q.collect(engine=engine).height == 0

    q = lf.select(pl.len()).select(pl.lit(1).alias("g")).filter(pl.lit(False))
    assert q.collect(engine=engine).height == 0

    q = pl.sql(
        "SELECT g, SUM(x) AS s FROM lf GROUP BY GROUPING SETS ((g), ()) HAVING FALSE",
        eager=False,
    )
    assert q.collect(engine=engine).height == 0


@pytest.mark.parametrize("dtype", [pl.Float16, pl.Float32, pl.Float64])
def test_filter_constraint_signed_zero_and_nan(dtype: pl.DataType) -> None:
    # -0.0 == 0.0 and NaN == NaN when filtering: no combination of them is impossible
    other_nan = np.frombuffer(np.uint64(0x7FF8_0000_0000_0001).tobytes(), "f8")[0]
    lf = pl.LazyFrame({"f": [0.0, -0.0, 1.5, float("nan"), None]}, schema={"f": dtype})
    f = pl.col("f")
    predicates = [
        f.is_in([-0.0]) & f.is_in([0.0, 1.5]),
        f.is_in([0.0]) & (f == -0.0),
        (f >= 0.0) & (f <= -0.0),
        (f == 0.0) & (f != -0.0),
        f.is_in([0.0]) & ~f.is_in([-0.0]),
        f.is_in([float("nan")]) & f.is_in([other_nan]),
        (f == float("nan")) & ~f.is_in([other_nan]),
    ]
    for p in predicates:
        expected = lf.filter(p).collect(optimizations=pl.QueryOptFlags.none())
        assert_frame_equal(lf.filter(p).collect(), expected)


_NOT_NULL_LF = pl.LazyFrame({"a": [1, None, 4, 7], "b": [None, 2, 3, 4]})


@pytest.mark.parametrize(
    ("q", "kept"),
    [
        (_NOT_NULL_LF.drop_nulls("a").filter(pl.col("a") > 3), 0),
        (_NOT_NULL_LF.filter(pl.col("a").is_not_null() & pl.col("a").is_in([1, 4])), 0),
        (_NOT_NULL_LF.filter(~pl.col("a").is_null() & (pl.col("a") != 4)), 0),
        (
            _NOT_NULL_LF.filter(
                pl.col("a").is_not_null()
                & pl.col("b").is_not_null()
                & (pl.col("a") < 5)
            ),
            1,
        ),
        (_NOT_NULL_LF.filter(pl.col("a").is_not_null() & ~pl.col("a").is_in([1])), 0),
        # These keep the null rows, so the null check stays.
        (_NOT_NULL_LF.filter(pl.col("a").is_not_null() & pl.col("a").eq_missing(4)), 1),
        (
            _NOT_NULL_LF.filter(
                pl.col("a").is_not_null() & ~pl.col("a").is_in([1], nulls_equal=True)
            ),
            1,
        ),
    ],
)
def test_filter_drops_redundant_is_not_null(q: pl.LazyFrame, kept: int) -> None:
    assert q.explain().count("is_not_null") == kept
    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(simplify_expression=False)),
    )


@pytest.mark.parametrize("nulls_equal", [False, True])
def test_filter_is_null_and_not_is_in(nulls_equal: bool) -> None:
    lf = pl.LazyFrame({"a": [1, None, 4]})
    q = lf.filter(
        pl.col("a").is_null() & ~pl.col("a").is_in([1], nulls_equal=nulls_equal)
    )
    expected = lf.collect().filter(pl.col("a").is_null() if nulls_equal else False)
    assert_frame_equal(q.collect(), expected)


@pytest.mark.parametrize("how", ["left", "inner"])
@pytest.mark.parametrize(
    "predicate",
    [
        pl.col("s").str.contains(pl.col("p")),
        pl.col("s").str.find(pl.col("p")).is_not_null(),
        pl.col("s").str.find(pl.col("p"), strict=False).is_not_null(),
        pl.col("s").str.count_matches(pl.col("p")) > 0,
        pl.col("t").str.to_integer() > 0,
    ],
)
def test_fallible_string_predicate_stays_above_join(
    how: JoinStrategy, predicate: pl.Expr, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    left = pl.LazyFrame({"k": [1]})
    # The row for `k == 2` has an invalid regex and a non-integer.
    right = pl.LazyFrame(
        {"k": [1, 2], "s": ["A", "B"], "p": ["A", "["], "t": ["1", "x"]}
    )
    q = left.join(right, on="k", how=how).filter(predicate)
    assert q.collect().height == 1


def test_predicate_pushdown_through_cast_projection(tmp_path: Path) -> None:
    pl.DataFrame(
        {
            "url": [b"a google b", b"x", b"google", b"\xff"],
            "t": [3, 1, 2, 0],
            "other": [b"q", b"w", b"e", b"r"],
        }
    ).write_parquet(tmp_path / "a.parquet")

    lf = pl.scan_parquet(tmp_path / "a.parquet").with_columns(
        pl.col(pl.Binary).cast(pl.String)
    )
    q = lf.filter(pl.col("url").str.contains("google")).sort("t").head(10)
    plan = q.explain()
    selection = plan[plan.index("SELECTION") :]
    assert 'col("url").cast(String).str.contains' in selection
    assert "dynamic_predicate" in selection

    expected = pl.DataFrame(
        {"url": ["google", "a google b"], "t": [2, 3], "other": ["e", "q"]}
    )
    assert_frame_equal(q.collect(), expected)

    # The bad value is in a row the cast predicate keeps.
    with pytest.raises(InvalidOperationError, match="conversion from `binary`"):
        lf.filter(pl.col("url").is_null()).collect()


def test_predicate_pushdown_through_failing_cast(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    pl.DataFrame({"a": [b"a", b"bb", b"\xff"]}).write_parquet(tmp_path / "a.parquet")
    scan = pl.scan_parquet(tmp_path / "a.parquet")
    predicate = pl.col("a").str.contains("b")
    lf = scan.with_columns(pl.col("a").cast(pl.String))

    q = lf.filter(predicate)
    assert q.collect()["a"].to_list() == ["bb"]
    assert 'SELECTION: col("a").cast(String).str.contains' in q.explain()

    # A filter below the cast that removes the bad value.
    q2 = (
        scan.filter(pl.int_range(pl.len()) < 2)
        .with_columns(pl.col("a").cast(pl.String))
        .filter(predicate)
    )
    assert_frame_equal(q2.collect(), q2.collect(optimizations=pl.QueryOptFlags.none()))

    with pytest.raises(InvalidOperationError, match="conversion from"):
        lf.filter(predicate.is_null()).collect()

    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    with pytest.raises(InvalidOperationError, match="conversion from"):
        lf.filter(predicate).collect()


@pytest.mark.parametrize("source", ["wrap_numerical", "ipc", "in-memory"])
def test_predicate_pushdown_cast_projection_not_substituted(
    tmp_path: Path, source: str
) -> None:
    df = pl.DataFrame({"a": [b"a", b"bb"]})
    cast = pl.col("a").cast(pl.String)
    if source == "wrap_numerical":
        df.write_parquet(tmp_path / "a.parquet")
        lf = pl.scan_parquet(tmp_path / "a.parquet")
        cast = pl.col("a").cast(pl.String, wrap_numerical=True)
    elif source == "ipc":
        df.write_ipc(tmp_path / "a.ipc")
        lf = pl.scan_ipc(tmp_path / "a.ipc")
    else:
        lf = df.lazy()

    plan = lf.with_columns(cast).filter(pl.col("a").str.contains("b")).explain()
    assert plan.index("FILTER") < plan.index("WITH_COLUMNS")


@pytest.mark.parametrize("case", ["or", "two_filters", "aliased"])
def test_predicate_pushdown_cast_projection_referenced_twice(
    tmp_path: Path, case: str
) -> None:
    pl.DataFrame({"a": [b"a", b"bb"]}).write_parquet(tmp_path / "a.parquet")
    scan = pl.scan_parquet(tmp_path / "a.parquet")
    cast = pl.col("a").cast(pl.String)
    contains = pl.col("a").str.contains("b")
    ends_with = pl.col("a").str.ends_with("a")
    if case == "or":
        q = scan.with_columns(cast).filter(contains | ends_with)
    elif case == "two_filters":
        q = scan.with_columns(cast).filter(contains).filter(ends_with)
    else:
        q = scan.with_columns(cast, b=cast).filter(
            contains | pl.col("b").str.ends_with("a")
        )

    # The cast would be evaluated once per reference.
    plan = q.explain()
    assert plan.index("FILTER") < plan.index("WITH_COLUMNS")
    assert "SELECTION" not in plan


@pytest.mark.parametrize(
    ("values", "cast", "predicate"),
    [
        (
            [256, 0, 1],
            pl.col("a").cast(pl.UInt8, wrap_numerical=True),
            pl.col("a") == 0,
        ),
        (
            [[1]],
            pl.col("a").cast(pl.Array(pl.Int64, 1)),
            pl.col("a").arr.first() == 1,
        ),
        (
            [1, None],
            pl.col("a").cast(pl.Struct({"x": pl.Int64}), strict=False),
            pl.col("a").struct.field("x").is_null(),
        ),
    ],
)
def test_predicate_pushdown_through_cast_matches_unoptimized(
    tmp_path: Path, values: list[Any], cast: pl.Expr, predicate: pl.Expr
) -> None:
    pl.DataFrame({"a": values}).write_parquet(tmp_path / "a.parquet")
    q = pl.scan_parquet(tmp_path / "a.parquet").with_columns(cast).filter(predicate)
    plan = q.explain()
    assert plan.index("FILTER") < plan.index("WITH_COLUMNS")
    assert_frame_equal(q.collect(), q.collect(optimizations=pl.QueryOptFlags.none()))
