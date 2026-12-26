from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np
import pytest

import polars as pl
import polars.selectors as cs
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from polars._typing import PolarsDataType


def test_simplify_expression_lit_true_4376() -> None:
    df = pl.DataFrame([[1, 4, 7], [2, 5, 8], [3, 6, 9]])
    assert df.lazy().filter(pl.lit(True) | (pl.col("column_0") == 1)).collect(
        optimizations=pl.QueryOptFlags(simplify_expression=True),
    ).rows() == [(1, 2, 3), (4, 5, 6), (7, 8, 9)]
    assert df.lazy().filter((pl.col("column_0") == 1) | pl.lit(True)).collect(
        optimizations=pl.QueryOptFlags(simplify_expression=True),
    ).rows() == [(1, 2, 3), (4, 5, 6), (7, 8, 9)]


def test_filter_contains_nth_11205() -> None:
    df = pl.DataFrame({"x": [False]})
    assert df.filter(pl.first()).is_empty()


def test_unpivot_values_predicate_pushdown() -> None:
    lf = pl.DataFrame(
        {
            "id": [1],
            "asset_key_1": ["123"],
            "asset_key_2": ["456"],
            "asset_key_3": ["abc"],
        }
    ).lazy()

    assert (
        lf.unpivot(index="id", on=["asset_key_1", "asset_key_2", "asset_key_3"])
        .filter(pl.col("value") == pl.lit("123"))
        .collect()
    ).to_dict(as_series=False) == {
        "id": [1],
        "variable": ["asset_key_1"],
        "value": ["123"],
    }


def test_group_by_filter_all_true() -> None:
    df = pl.DataFrame(
        {
            "name": ["a", "a", "b", "b"],
            "type": [None, 1, 1, None],
            "order": [1, 2, 3, 4],
        }
    )
    out = (
        df.group_by("name")
        .agg(
            [
                pl.col("order")
                .filter(pl.col("order") > 0, type=1)
                .n_unique()
                .alias("n_unique")
            ]
        )
        .select("n_unique")
    )
    assert out.to_dict(as_series=False) == {"n_unique": [1, 1]}


@pytest.mark.parametrize("maintain_order", [False, True])
def test_filter_is_in_4572(maintain_order: bool) -> None:
    df = pl.DataFrame({"id": [1, 2, 1, 2], "k": ["a"] * 2 + ["b"] * 2})
    expected = df.group_by("id").agg(pl.col("k").filter(k="a").implode()).sort("id")
    result = (
        df.group_by("id")
        .agg(pl.col("k").filter(pl.col("k").is_in(["a"])).implode())
        .sort("id")
    )
    assert_frame_equal(result, expected)
    result = (
        df.sort("id")
        .group_by("id", maintain_order=maintain_order)
        .agg(pl.col("k").filter(pl.col("k").is_in(["a"])).implode())
    )
    assert_frame_equal(result, expected, check_row_order=maintain_order)


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Int32,
        pl.Boolean,
        pl.String,
        pl.Binary,
        pl.List(pl.Int64),
        pytest.param(
            pl.Object, marks=pytest.mark.may_fail_cloud
        ),  # reason: object dtype
    ],
)
def test_filter_on_empty(dtype: PolarsDataType) -> None:
    df = pl.DataFrame({"a": []}, schema={"a": dtype})
    out = df.filter(pl.col("a").is_null())
    assert out.is_empty()


def test_filter_aggregation_any() -> None:
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "group": [1, 2, 1, 1],
            "pred_a": [False, True, False, False],
            "pred_b": [False, False, True, True],
        }
    )

    result = (
        df.group_by("group")
        .agg(
            pl.any_horizontal("pred_a", "pred_b").alias("any"),
            pl.col("id")
            .filter(pl.any_horizontal("pred_a", "pred_b"))
            .alias("filtered"),
        )
        .sort("group")
    )

    assert result.to_dict(as_series=False) == {
        "group": [1, 2],
        "any": [[False, True, True], [True]],
        "filtered": [[3, 4], [2]],
    }


def test_predicate_order_explode_5950() -> None:
    df = pl.from_dict(
        {
            "i": [[0, 1], [1, 2]],
            "n": [0, None],
        }
    )

    assert (
        df.lazy()
        .explode("i", empty_as_null=True)
        .filter(pl.len().over(["i"]) == 2)
        .filter(pl.col("n").is_not_null())
    ).collect().to_dict(as_series=False) == {"i": [1], "n": [0]}


def test_binary_simplification_5971() -> None:
    df = pl.DataFrame(pl.Series("a", [1, 2, 3, 4]))
    assert df.select((pl.col("a") > 2) | pl.lit(False))["a"].to_list() == [
        False,
        False,
        True,
        True,
    ]


def test_categorical_string_comparison_6283() -> None:
    scores = pl.DataFrame(
        {
            "zone": pl.Series(
                [
                    "North",
                    "North",
                    "North",
                    "South",
                    "South",
                    "East",
                    "East",
                    "East",
                    "East",
                ]
            ).cast(pl.Categorical),
            "funding": pl.Series(
                ["yes", "yes", "no", "yes", "no", "no", "no", "yes", "yes"]
            ).cast(pl.Categorical),
            "score": [78, 39, 76, 56, 67, 89, 100, 55, 80],
        }
    )

    assert scores.filter(scores["zone"] == "North").to_dict(as_series=False) == {
        "zone": ["North", "North", "North"],
        "funding": ["yes", "yes", "no"],
        "score": [78, 39, 76],
    }


def test_clear_window_cache_after_filter_10499() -> None:
    df = pl.from_dict(
        {
            "a": [None, None, 3, None, 5, 0, 0, 0, 9, 10],
            "b": [1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        }
    )

    assert df.lazy().filter((pl.col("a").null_count() < pl.len()).over("b")).filter(
        ((pl.col("a") == 0).sum() < pl.len()).over("b")
    ).collect().to_dict(as_series=False) == {
        "a": [3, None, 5, 0, 9, 10],
        "b": [2, 2, 3, 3, 5, 5],
    }


def test_agg_function_of_filter_10565() -> None:
    df_int = pl.DataFrame(data={"a": []}, schema={"a": pl.Int16})
    assert df_int.filter(pl.col("a").n_unique().over("a") == 1).to_dict(
        as_series=False
    ) == {"a": []}

    df_str = pl.DataFrame(data={"a": []}, schema={"a": pl.String})
    assert df_str.filter(pl.col("a").n_unique().over("a") == 1).to_dict(
        as_series=False
    ) == {"a": []}

    assert df_str.lazy().filter(pl.col("a").n_unique().over("a") == 1).collect(
        optimizations=pl.QueryOptFlags(predicate_pushdown=False)
    ).to_dict(as_series=False) == {"a": []}


def test_filter_logical_type_13194() -> None:
    data = {
        "id": [1, 1, 2],
        "date": [
            [datetime(year=2021, month=1, day=1)],
            [datetime(year=2021, month=1, day=1)],
            [datetime(year=2025, month=1, day=30)],
        ],
        "cat": [
            ["a", "b", "c"],
            ["a", "b", "c"],
            ["d", "e", "f"],
        ],
    }

    df = pl.DataFrame(data).with_columns(pl.col("cat").cast(pl.List(pl.Categorical())))

    df = df.filter(pl.col("id") == pl.col("id").shift(1))
    expected_df = pl.DataFrame(
        {
            "id": [1],
            "date": [[datetime(year=2021, month=1, day=1)]],
            "cat": [["a", "b", "c"]],
        },
        schema={
            "id": pl.Int64,
            "date": pl.List(pl.Datetime),
            "cat": pl.List(pl.Categorical),
        },
    )
    assert_frame_equal(df, expected_df)


def test_filter_horizontal_selector_15428() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})

    df = df.filter(pl.all_horizontal((cs.matches("^.*$") & cs.integer()) <= 2))
    expected_df = pl.DataFrame({"a": [1, 2]})

    assert_frame_equal(df, expected_df)


@pytest.mark.slow
@pytest.mark.parametrize(
    "dtype", [pl.Boolean, pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.String]
)
@pytest.mark.parametrize("size", list(range(64)) + [100, 1000, 10000])
@pytest.mark.parametrize("selectivity", [0.0, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0 + 1e-6])
def test_filter(dtype: PolarsDataType, size: int, selectivity: float) -> None:
    rng = np.random.Generator(np.random.PCG64(size * 100 + int(100 * selectivity)))
    np_payload = rng.uniform(size=size) * 100.0
    np_mask = rng.uniform(size=size) < selectivity
    payload = pl.Series(np_payload).cast(dtype)
    mask = pl.Series(np_mask, dtype=pl.Boolean)

    reference = pl.Series(np_payload[np_mask]).cast(dtype)
    result = payload.filter(mask)
    assert_series_equal(reference, result)


def test_filter_group_aware_17030() -> None:
    df = pl.DataFrame({"foo": ["1", "2", "1", "2", "1", "2"]})

    trim_col = "foo"
    group_count = pl.col(trim_col).count().over(trim_col)
    group_cum_count = pl.col(trim_col).cum_count().over(trim_col)
    filter_expr = (
        (group_count > 2) & (group_cum_count > 1) & (group_cum_count < group_count)
    )
    assert df.filter(filter_expr)["foo"].to_list() == ["1", "2"]


def test_invalid_filter_18295() -> None:
    codes = ["a"] * 5 + ["b"] * 5
    values = list(range(-2, 3)) + list(range(2, -3, -1))
    df = pl.DataFrame({"code": codes, "value": values})
    with pytest.raises(pl.exceptions.ShapeError):
        df.group_by("code").agg(
            pl.col("value")
            .ewm_mean(span=2, ignore_nulls=True)
            .tail(3)
            .filter(pl.col("value") > 0),
        ).sort("code")


def test_filter_19771() -> None:
    q = pl.LazyFrame({"a": [None, None]})
    assert q.filter(pl.lit(True)).collect()["a"].to_list() == [None, None]


def test_filter_expand_20014() -> None:
    n_rows = 1
    date_list = [datetime(2000, 1, 1) + timedelta(days=x) for x in range(n_rows)]
    df = pl.DataFrame(
        {
            "date": date_list,
            "col1": [1],
        }
    )

    df = df.with_columns(pl.col("date").dt.month().alias("month"))
    assert (
        df.lazy()
        .filter(
            pl.col("month") <= 6,
            pl.col("date") >= pl.datetime(2000, 1, 1),
            pl.col("date") <= pl.datetime(2020, 1, 1),
        )
        .explain(optimized=False)
        .count("FILTER")
        == 3
    )


@pytest.mark.parametrize("maintain_order", [False, True])
def test_filter_group_by_23681(maintain_order: bool) -> None:
    df = (
        pl.DataFrame(
            {
                "a": [1, 2, 3, 300],
                "b": [1, 1, 2, 2],
            }
        )
        .group_by("b", maintain_order=maintain_order)
        .agg(pl.col.a.filter(pl.Series([True, False])))
    )
    expected = pl.DataFrame(
        {
            "b": [1, 2],
            "a": [[1], [3]],
        }
    )

    assert_frame_equal(df, expected, check_row_order=maintain_order)


def test_filter_zero_width_input_29320() -> None:
    def zero_width(height: int) -> pl.DataFrame:
        return pl.DataFrame({"x": [None] * height}).drop("x")

    # This covers the elementwise lowering path, which needs a predicate that
    # references no columns, otherwise the input schema would not be empty. The
    # Python function is opaque to the optimizer, so the predicate cannot be
    # folded into a constant and optimized away before lowering.
    pred = pl.lit(True).map_batches(
        lambda s: s, return_dtype=pl.Boolean, is_elementwise=True
    )

    u = pl.LazyFrame({"c": [1, 2, 3]})
    v = pl.LazyFrame({"b": [1, 2, 3, 4, 5]})
    joined = u.filter(pred).join(v, how="cross")

    assert_frame_equal(
        joined.select("b").collect(),
        pl.DataFrame({"b": [1, 2, 3, 4, 5] * 3}),
        check_row_order=False,
    )
    assert_frame_equal(
        joined.select(pl.len()).collect(),
        pl.DataFrame({"len": [15]}, schema={"len": pl.UInt32}),
    )
    assert_frame_equal(
        joined.group_by("b").len().collect(),
        pl.DataFrame(
            {"b": [1, 2, 3, 4, 5], "len": [3, 3, 3, 3, 3]},
            schema={"b": pl.Int64, "len": pl.UInt32},
        ),
        check_row_order=False,
    )

    empty = u.drop("c")
    assert_frame_equal(empty.filter(pred).collect(), zero_width(3))
    assert_frame_equal(empty.filter(pl.len() > 2).collect(), zero_width(3))
    assert_frame_equal(empty.filter(pl.len() > 5).collect(), zero_width(0))
    assert_frame_equal(
        empty.filter(pl.lit(pl.Series([True, False, True]))).collect(),
        zero_width(2),
    )


def test_filter_wide_frame_single_chunk() -> None:
    width = pl.thread_pool_size() + 1
    df = pl.DataFrame({f"c{i}": range(1_000) for i in range(width)}).with_columns(
        m=pl.col("c0") % 2 == 0
    )
    out = df.filter(pl.col("m"))
    assert out.n_chunks("all") == [1] * (width + 1)
    assert_frame_equal(out, df.filter(df.get_column("m")))


def test_filter_scalar_predicate_single_chunk() -> None:
    # Large enough for the predicate to be evaluated in row chunks.
    df = pl.DataFrame({"a": range(100_000)})
    assert_frame_equal(df.filter(pl.lit("x").str.contains("x")), df)
    assert_frame_equal(df.filter(pl.lit(1).is_in(pl.Series([2]).implode())), df.clear())


def _run_with_exact_memory_usage(code: str) -> None:
    # A thread only adds its allocations to `_estimate_memory_usage`
    # once they pass `POLARS_OOC_DRIFT_THRESHOLD`.
    # Setting it to 0 only takes effect at a thread's next allocation.
    # Threads left idle by earlier tests can make the estimate underflow to 0,
    # so this runs in a fresh process, with the threshold set from the start.
    env = {**os.environ, "POLARS_OOC_DRIFT_THRESHOLD": "0"}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_filter_short_run_does_not_keep_input() -> None:
    _run_with_exact_memory_usage(
        """\
import polars as pl
from polars._plr import _estimate_memory_usage

n = 1_000_000
for values in [
    pl.col("i"),
    pl.when(pl.col("i") % 3 > 0).then(pl.col("i")),
    pl.col("i") % 2 == 0,
]:
    for run in [(10, 13), (0, 3), (999_997, 1_000_000)]:
        s = pl.int_range(n, eager=True).to_frame("i").select(values).to_series()
        expected = s.slice(run[0], run[1] - run[0]).to_list()
        mask = pl.int_range(n, eager=True).is_between(run[0], run[1], closed="left")
        out = s.filter(mask)
        size = s.estimated_size()
        before = _estimate_memory_usage()
        del s
        assert _estimate_memory_usage() < before - size // 2, (values, run)
        assert out.to_list() == expected, (values, run)
"""
    )


def test_filter_short_run_shares_string_data() -> None:
    _run_with_exact_memory_usage(
        """\
import polars as pl
from polars._plr import _estimate_memory_usage

n = 100_000
s = pl.Series(["x" * 1024]).gather(pl.zeros(n, pl.UInt32, eager=True))
mask = pl.int_range(n, eager=True).is_between(10, 10_010, closed="left")
before = _estimate_memory_usage()
out = s.filter(mask)
assert _estimate_memory_usage() - before < 1 << 20
assert out.len() == 10_000
assert out[0] == "x" * 1024
"""
    )


def _struct_filter_data(n: int) -> list[dict[str, object] | None]:
    rows: list[dict[str, object] | None] = []
    for i in range(n):
        if i % 5 == 3:
            rows.append(None)
        else:
            rows.append(
                {
                    "a": None if i % 4 == 0 else i,
                    "s": f"a longer string value {i}",
                    "b": i % 3 == 0,
                    "l": [i, None] if i % 6 else None,
                    "n": None if i % 7 == 0 else {"x": i, "y": None if i % 2 else "y"},
                }
            )
    return rows


@pytest.mark.parametrize("chunked", [False, True])
@pytest.mark.parametrize("sliced", [False, True])
def test_filter_struct_nested_nulls(chunked: bool, sliced: bool) -> None:
    n = 300
    rows = _struct_filter_data(n)
    s = pl.Series("st", rows)
    if chunked:
        s = pl.concat([s[:100], s[100:101], s[101:]], rechunk=False)
        assert s.n_chunks() == 3
    if sliced:
        s = s.slice(7, 250)
        rows = rows[7:257]
    rng = np.random.default_rng(0)
    for p in (0.05, 0.5, 0.95):
        keep = rng.random(len(rows)) < p
        mask = pl.Series(keep)
        expected = [r for r, k in zip(rows, keep, strict=True) if k]

        out = s.filter(mask)
        assert out.dtype == s.dtype
        assert out.to_list() == expected

        df = pl.DataFrame({"st": s, "i": range(len(rows))}).filter(mask)
        assert df["st"].to_list() == expected
        assert df["i"].to_list() == [i for i, k in enumerate(keep) if k]
        assert out.null_count() == sum(r is None for r in expected)


def test_filter_struct_all_none_and_empty() -> None:
    s = pl.Series("st", [{"a": 1}, None, {"a": None}, {"a": 4}])
    assert s.filter(pl.Series([False] * 4)).to_list() == []
    assert s.filter(pl.Series([True] * 4)).to_list() == s.to_list()
    assert s.filter(pl.Series([True, False, True, False])).to_list() == [
        {"a": 1},
        {"a": None},
    ]
    assert s.filter(pl.Series([None, True, None, True])).to_list() == [None, {"a": 4}]
    empty = pl.Series("st", [], dtype=pl.Struct({"a": pl.Int64}))
    assert empty.filter(pl.Series([], dtype=pl.Boolean)).dtype == empty.dtype
