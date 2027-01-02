from __future__ import annotations

import io
import re
from datetime import date, datetime, timedelta
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import TYPE_CHECKING, Any, TypeVar
from unittest.mock import Mock

import numpy as np
import pytest

import polars as pl
from polars.io.plugins import register_io_source
from polars.testing import assert_frame_equal, assert_frame_not_equal

if TYPE_CHECKING:
    from collections.abc import Iterator

    from polars._typing import EngineType
    from tests.conftest import PlMonkeyPatch


def num_cse_occurrences(explanation: str) -> int:
    """The number of unique CSE columns in an explain string."""
    return len(set(re.findall(r'__POLARS_CSER_0x[^"]+"', explanation)))


def create_dataframe_source(
    source_df: pl.DataFrame,
    is_pure: bool,
    validate_schema: bool = False,
) -> pl.LazyFrame:
    """Generates a custom io source based on the provided pl.DataFrame."""

    def dataframe_source(
        with_columns: list[str] | None,
        predicate: pl.Expr | None,
        _n_rows: int | None,
        _batch_size: int | None,
    ) -> Iterator[pl.DataFrame]:
        df = source_df.clone()
        if predicate is not None:
            df = df.filter(predicate)
        if with_columns is not None:
            df = df.select(with_columns)
        yield df

    return register_io_source(
        dataframe_source,
        schema=source_df.schema,
        validate_schema=validate_schema,
        is_pure=is_pure,
    )


@pytest.mark.parametrize("use_custom_io_source", [True, False])
def test_cse_rename_cross_join_5405(use_custom_io_source: bool) -> None:
    # https://github.com/pola-rs/polars/issues/5405

    right = pl.DataFrame({"A": [1, 2], "B": [3, 4], "D": [5, 6]}).lazy()
    if use_custom_io_source:
        right = create_dataframe_source(right.collect(), is_pure=True)
    left = pl.DataFrame({"C": [3, 4]}).lazy().join(right.select("A"), how="cross")

    result = left.join(right.rename({"B": "C"}), on=["A", "C"], how="left").collect(
        optimizations=pl.QueryOptFlags(comm_subplan_elim=True)
    )

    expected = pl.DataFrame(
        {
            "C": [3, 3, 4, 4],
            "A": [1, 2, 1, 2],
            "D": [5, None, None, 6],
        }
    )
    assert_frame_equal(result, expected, check_row_order=False)


def test_union_duplicates() -> None:
    n_dfs = 10
    df_lazy = pl.DataFrame({}).lazy()
    lazy_dfs = [df_lazy for _ in range(n_dfs)]

    matches = re.findall(r"CACHE\[id: (.*)]", pl.concat(lazy_dfs).explain())

    assert len(matches) == 10
    assert len(set(matches)) == 1


def test_cse_with_struct_expr_11116() -> None:
    # https://github.com/pola-rs/polars/issues/11116

    df = pl.DataFrame([{"s": {"a": 1, "b": 4}, "c": 3}]).lazy()

    result = df.with_columns(
        pl.col("s").struct.field("a").alias("s_a"),
        pl.col("s").struct.field("b").alias("s_b"),
        (
            (pl.col("s").struct.field("a") <= pl.col("c"))
            & (pl.col("s").struct.field("b") > pl.col("c"))
        ).alias("c_between_a_and_b"),
    ).collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True))

    expected = pl.DataFrame(
        {
            "s": [{"a": 1, "b": 4}],
            "c": [3],
            "s_a": [1],
            "s_b": [4],
            "c_between_a_and_b": [True],
        }
    )
    assert_frame_equal(result, expected)


def test_cse_schema_6081() -> None:
    # https://github.com/pola-rs/polars/issues/6081

    df = pl.DataFrame(
        data=[
            [date(2022, 12, 12), 1, 1],
            [date(2022, 12, 12), 1, 2],
            [date(2022, 12, 13), 5, 2],
        ],
        schema=["date", "id", "value"],
        orient="row",
    ).lazy()

    min_value_by_group = df.group_by(["date", "id"]).agg(
        pl.col("value").min().alias("min_value")
    )

    result = df.join(min_value_by_group, on=["date", "id"], how="left").collect(
        optimizations=pl.QueryOptFlags(comm_subplan_elim=True, projection_pushdown=True)
    )
    expected = pl.DataFrame(
        {
            "date": [date(2022, 12, 12), date(2022, 12, 12), date(2022, 12, 13)],
            "id": [1, 1, 5],
            "value": [1, 2, 2],
            "min_value": [1, 1, 2],
        }
    )
    assert_frame_equal(result, expected, check_row_order=False)


def test_cse_9630() -> None:
    lf1 = pl.LazyFrame({"key": [1], "x": [1]})
    lf2 = pl.LazyFrame({"key": [1], "y": [2]})

    joined_lf2 = lf1.join(lf2, on="key")

    all_subsections = (
        pl.concat(
            [
                lf1.select("key", pl.col("x").alias("value")),
                joined_lf2.select("key", pl.col("y").alias("value")),
            ]
        )
        .group_by("key")
        .agg(pl.col("value"))
    )

    intersected_df1 = all_subsections.join(lf1, on="key")
    intersected_df2 = all_subsections.join(lf2, on="key")

    result = intersected_df1.join(intersected_df2, on=["key"], how="left").collect(
        optimizations=pl.QueryOptFlags(comm_subplan_elim=True)
    )

    expected = pl.DataFrame(
        {
            "key": [1],
            "value": [[1, 2]],
            "x": [1],
            "value_right": [[1, 2]],
            "y": [2],
        }
    )
    assert_frame_equal(result, expected)


@pytest.mark.write_disk
@pytest.mark.parametrize("maintain_order", [False, True])
def test_schema_row_index_cse(maintain_order: bool) -> None:
    with NamedTemporaryFile() as csv_a:
        csv_a.write(b"A,B\nGr1,A\nGr1,B")
        csv_a.seek(0)

        df_a = pl.scan_csv(csv_a.name).with_row_index("Idx")

        result = (
            df_a.join(df_a, on="B", maintain_order="left" if maintain_order else "none")
            .group_by("A", maintain_order=maintain_order)
            .all()
            .collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True))
        )

    expected = pl.DataFrame(
        {
            "A": ["Gr1"],
            "Idx": [[0, 1]],
            "B": [["A", "B"]],
            "Idx_right": [[0, 1]],
            "A_right": [["Gr1", "Gr1"]],
        },
        schema_overrides={"Idx": pl.List(pl.UInt32), "Idx_right": pl.List(pl.UInt32)},
    )
    if not maintain_order:
        # Sort the lists to make sure that the result is correctly ordered
        list_cols = [c for c in result.columns if c != "A"]
        result = (
            result.explode(list_cols)
            .sort("Idx")
            .group_by("A", maintain_order=True)
            .all()
            .select(result.columns)
        )
    assert_frame_equal(result, expected)


@pytest.mark.debug
def test_cse_expr_selection_context() -> None:
    q = pl.LazyFrame(
        {
            "a": [1, 2, 3, 4],
            "b": [1, 2, 3, 4],
            "c": [1, 2, 3, 4],
        }
    )

    derived = (pl.col("a") * pl.col("b")).sum()
    derived2 = derived * derived

    exprs = [
        derived.alias("d1"),
        (derived * pl.col("c").sum() - 1).alias("foo"),
        derived2.alias("d2"),
        (derived2 * 10).alias("d3"),
    ]

    result = q.select(exprs).collect(
        optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
    )
    assert (
        num_cse_occurrences(
            q.select(exprs).explain(
                optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
            )
        )
        == 2
    )
    expected = pl.DataFrame(
        {
            "d1": [30],
            "foo": [299],
            "d2": [900],
            "d3": [9000],
        }
    )
    assert_frame_equal(result, expected)

    result = q.with_columns(exprs).collect(
        optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
    )
    assert (
        num_cse_occurrences(
            q.with_columns(exprs).explain(
                optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
            )
        )
        == 2
    )
    expected = pl.DataFrame(
        {
            "a": [1, 2, 3, 4],
            "b": [1, 2, 3, 4],
            "c": [1, 2, 3, 4],
            "d1": [30, 30, 30, 30],
            "foo": [299, 299, 299, 299],
            "d2": [900, 900, 900, 900],
            "d3": [9000, 9000, 9000, 9000],
        }
    )
    assert_frame_equal(result, expected)


def test_windows_cse_excluded() -> None:
    lf = pl.LazyFrame(
        data=[
            ("a", "aaa", 1),
            ("a", "bbb", 3),
            ("a", "ccc", 1),
            ("c", "xxx", 2),
            ("c", "yyy", 3),
            ("c", "zzz", 4),
            ("b", "qqq", 0),
        ],
        schema=["a", "b", "c"],
        orient="row",
    )

    result = lf.select(
        c_diff=pl.col("c").diff(1),
        c_diff_by_a=pl.col("c").diff(1).over("a"),
    ).collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True))

    expected = pl.DataFrame(
        {
            "c_diff": [None, 2, -2, 1, 1, 1, -4],
            "c_diff_by_a": [None, 2, -2, None, 1, 1, None],
        }
    )
    assert_frame_equal(result, expected)


def test_cse_group_by_10215() -> None:
    lf = pl.LazyFrame({"a": [1], "b": [1]})

    result = lf.group_by("b").agg(
        (pl.col("a").sum() * pl.col("a").sum()).alias("x"),
        (pl.col("b").sum() * pl.col("b").sum()).alias("y"),
        (pl.col("a").sum() * pl.col("a").sum()).alias("x2"),
        ((pl.col("a") * 2).sum() * pl.col("a").sum()).alias("x3"),
        ((pl.col("a") * 2).sum() * pl.col("b").sum()).alias("x4"),
        ((pl.col("a") * 2).sum() * pl.col("b").sum()),
    )

    assert "__POLARS_CSER" in result.explain(
        optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
    )
    expected = pl.DataFrame(
        {
            "b": [1],
            "x": [1],
            "y": [1],
            "x2": [1],
            "x3": [2],
            "x4": [2],
            "a": [2],
        }
    )
    assert_frame_equal(
        result.collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)), expected
    )


def test_cse_mixed_window_functions() -> None:
    # checks if the window caches are cleared
    # there are windows in the cse's and the default expressions
    lf = pl.LazyFrame({"a": [1], "b": [1], "c": [1]})

    result = lf.select(
        pl.col("a"),
        pl.col("b"),
        pl.col("c"),
        pl.col("b").rank().alias("rank"),
        pl.col("b").rank().alias("d_rank"),
        pl.col("b").first().over([pl.col("a")]).alias("b_first"),
        pl.col("b").last().over([pl.col("a")]).alias("b_last"),
        pl.col("b").item().over([pl.col("a")]).alias("b_item"),
        pl.col("b").shift().alias("b_lag_1"),
        pl.col("b").shift().alias("b_lead_1"),
        pl.col("c").cum_sum().alias("c_cumsum"),
        pl.col("c").cum_sum().over([pl.col("a")]).alias("c_cumsum_by_a"),
        pl.col("c").diff().alias("c_diff"),
        pl.col("c").diff().over([pl.col("a")]).alias("c_diff_by_a"),
    ).collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True))

    expected = pl.DataFrame(
        {
            "a": [1],
            "b": [1],
            "c": [1],
            "rank": [1.0],
            "d_rank": [1.0],
            "b_first": [1],
            "b_last": [1],
            "b_item": [1],
            "b_lag_1": [None],
            "b_lead_1": [None],
            "c_cumsum": [1],
            "c_cumsum_by_a": [1],
            "c_diff": [None],
            "c_diff_by_a": [None],
        },
    ).with_columns(pl.col(pl.Null).cast(pl.Int64))
    assert_frame_equal(result, expected)


def test_cse_10401() -> None:
    df = pl.LazyFrame({"clicks": [1.0, float("nan"), None]})

    q = df.with_columns(pl.all().fill_null(0).fill_nan(0))

    assert r"""col("clicks").fill_null([0.0]).alias("__POLARS_CSER""" in q.explain()

    expected = pl.DataFrame({"clicks": [1.0, 0.0, 0.0]})
    assert_frame_equal(
        q.collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)), expected
    )


def test_cse_10441() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3], "b": [3, 2, 1]})

    result = lf.select(
        pl.col("a").sum() + pl.col("a").sum() + pl.col("b").sum()
    ).collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True))

    expected = pl.DataFrame({"a": [18]})
    assert_frame_equal(result, expected)


def test_cse_10452() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3], "b": [3, 2, 1]})
    q = lf.select(
        pl.col("b").sum() + pl.col("a").sum().over(pl.col("b")) + pl.col("b").sum()
    )

    assert "__POLARS_CSE" in q.explain(
        optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
    )

    expected = pl.DataFrame({"b": [13, 14, 15]})
    assert_frame_equal(
        q.collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)), expected
    )


def test_cse_group_by_ternary_10490() -> None:
    lf = pl.LazyFrame(
        {
            "a": [1, 1, 2, 2],
            "b": [1, 2, 3, 4],
            "c": [2, 3, 4, 5],
        }
    )

    result = (
        lf.group_by("a")
        .agg(
            [
                pl.when(pl.col(col).is_null().all()).then(None).otherwise(1).alias(col)
                for col in ["b", "c"]
            ]
            + [
                (pl.col("a").sum() * pl.col("a").sum()).alias("x"),
                (pl.col("b").sum() * pl.col("b").sum()).alias("y"),
                (pl.col("a").sum() * pl.col("a").sum()).alias("x2"),
                ((pl.col("a") + 2).sum() * pl.col("a").sum()).alias("x3"),
                ((pl.col("a") + 2).sum() * pl.col("b").sum()).alias("x4"),
            ]
        )
        .collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True))
        .sort("a")
    )

    expected = pl.DataFrame(
        {
            "a": [1, 2],
            "b": [1, 1],
            "c": [1, 1],
            "x": [4, 16],
            "y": [9, 49],
            "x2": [4, 16],
            "x3": [12, 32],
            "x4": [18, 56],
        },
        schema_overrides={"b": pl.Int32, "c": pl.Int32},
    )
    assert_frame_equal(result, expected)


def test_cse_quantile_10815() -> None:
    np.random.seed(1)
    a = np.random.random(10)
    b = np.random.random(10)
    df = pl.DataFrame({"a": a, "b": b})
    cols = ["a", "b"]
    q = df.lazy().select(
        *(
            pl.col(c).quantile(0.75, interpolation="midpoint").name.suffix("_3")
            for c in cols
        ),
        *(
            pl.col(c).quantile(0.25, interpolation="midpoint").name.suffix("_1")
            for c in cols
        ),
    )
    assert "__POLARS_CSE" not in q.explain()
    assert q.collect().to_dict(as_series=False) == {
        "a_3": [0.40689473946662197],
        "b_3": [0.6145786693120769],
        "a_1": [0.16650805109739197],
        "b_1": [0.2012768694081981],
    }


def test_cse_nan_10824() -> None:
    v = pl.col("a") / pl.col("b")
    magic = pl.when(v > 0).then(pl.lit(float("nan"))).otherwise(v)
    assert (
        str(
            (
                pl.DataFrame(
                    {
                        "a": [1.0],
                        "b": [1.0],
                    }
                )
                .lazy()
                .select(magic)
                .collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True))
            ).to_dict(as_series=False)
        )
        == "{'literal': [nan]}"
    )


def test_cse_10901() -> None:
    df = pl.DataFrame(data=range(6), schema={"a": pl.Int64})
    a = pl.col("a").rolling_sum(window_size=2)
    b = pl.col("a").rolling_sum(window_size=3)
    exprs = {
        "ax1": a,
        "ax2": a * 2,
        "bx1": b,
        "bx2": b * 2,
    }

    expected = pl.DataFrame(
        {
            "a": [0, 1, 2, 3, 4, 5],
            "ax1": [None, 1, 3, 5, 7, 9],
            "ax2": [None, 2, 6, 10, 14, 18],
            "bx1": [None, None, 3, 6, 9, 12],
            "bx2": [None, None, 6, 12, 18, 24],
        }
    )

    assert_frame_equal(df.lazy().with_columns(**exprs).collect(), expected)


def test_cse_count_in_group_by() -> None:
    q = (
        pl.LazyFrame({"a": [1, 1, 2], "b": [1, 2, 3], "c": [40, 51, 12]})
        .group_by("a")
        .agg(pl.all().slice(0, pl.len() - 1))
    )

    assert "POLARS_CSER" not in q.explain()
    assert q.collect().sort("a").to_dict(as_series=False) == {
        "a": [1, 2],
        "b": [[1], []],
        "c": [[40], []],
    }


def test_cse_slice_11594() -> None:
    df = pl.LazyFrame({"a": [1, 2, 1, 2, 1, 2]})

    q = df.select(
        pl.col("a").slice(offset=1, length=pl.len() - 1).alias("1"),
        pl.col("a").slice(offset=1, length=pl.len() - 1).alias("2"),
    )

    assert "__POLARS_CSE" in q.explain(
        optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
    )

    assert q.collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)).to_dict(
        as_series=False
    ) == {
        "1": [2, 1, 2, 1, 2],
        "2": [2, 1, 2, 1, 2],
    }

    q = df.select(
        pl.col("a").slice(offset=1, length=pl.len() - 1).alias("1"),
        pl.col("a").slice(offset=0, length=pl.len() - 1).alias("2"),
    )

    assert "__POLARS_CSE" in q.explain(
        optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
    )

    assert q.collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)).to_dict(
        as_series=False
    ) == {
        "1": [2, 1, 2, 1, 2],
        "2": [1, 2, 1, 2, 1],
    }


def test_cse_is_in_11489() -> None:
    df = pl.DataFrame(
        {"cond": [1, 2, 3, 2, 1], "x": [1.0, 0.20, 3.0, 4.0, 0.50]}
    ).lazy()
    any_cond = (
        pl.when(pl.col("cond").is_in([2, 3]))
        .then(True)
        .when(pl.col("cond").is_in([1]))
        .then(False)
        .otherwise(None)
        .alias("any_cond")
    )
    val = (
        pl.when(any_cond)
        .then(1.0)
        .when(~any_cond)
        .then(0.0)
        .otherwise(None)
        .alias("val")
    )
    assert df.select("cond", any_cond, val).collect().to_dict(as_series=False) == {
        "cond": [1, 2, 3, 2, 1],
        "any_cond": [False, True, True, True, False],
        "val": [0.0, 1.0, 1.0, 1.0, 0.0],
    }


def test_cse_11958() -> None:
    df = pl.LazyFrame({"a": [1, 2, 3, 4, 5]})
    vector_losses = []
    for lag in range(1, 5):
        difference = pl.col("a") - pl.col("a").shift(lag)
        component_loss = pl.when(difference >= 0).then(difference * 10)
        vector_losses.append(component_loss.alias(f"diff{lag}"))

    q = df.select(vector_losses)
    assert "__POLARS_CSE" in q.explain(
        optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
    )
    assert q.collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)).to_dict(
        as_series=False
    ) == {
        "diff1": [None, 10, 10, 10, 10],
        "diff2": [None, None, 20, 20, 20],
        "diff3": [None, None, None, 30, 30],
        "diff4": [None, None, None, None, 40],
    }


def test_cse_14047() -> None:
    ldf = pl.LazyFrame(
        {
            "timestamp": pl.datetime_range(
                datetime(2024, 1, 12),
                datetime(2024, 1, 12, 0, 0, 0, 150_000),
                "10ms",
                eager=True,
                closed="left",
            ),
            "price": list(range(15)),
        }
    )

    def count_diff(
        price: pl.Expr, upper_bound: float = 0.1, lower_bound: float = 0.001
    ) -> pl.Expr:
        span_end_to_curr = (
            price.count()
            .cast(int)
            .rolling("timestamp", period=timedelta(seconds=lower_bound))
        )
        span_start_to_curr = (
            price.count()
            .cast(int)
            .rolling("timestamp", period=timedelta(seconds=upper_bound))
        )
        return (span_start_to_curr - span_end_to_curr).alias(
            f"count_diff_{upper_bound}_{lower_bound}"
        )

    def s_per_count(count_diff: pl.Expr, span: tuple[float, float]) -> pl.Expr:
        return (span[1] * 1000 - span[0] * 1000) / count_diff

    spans = [(0.001, 0.1), (1, 10)]
    count_diff_exprs = [count_diff(pl.col("price"), span[0], span[1]) for span in spans]
    s_per_count_exprs = [
        s_per_count(count_diff, span).alias(f"zz_{span}")
        for count_diff, span in zip(count_diff_exprs, spans, strict=True)
    ]

    exprs = count_diff_exprs + s_per_count_exprs
    ldf = ldf.with_columns(*exprs)
    assert_frame_equal(
        ldf.collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)),
        ldf.collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=False)),
    )


def test_cse_15536() -> None:
    source = pl.DataFrame({"a": range(10)})

    data = source.lazy().filter(pl.col("a") >= 5)

    assert pl.concat(
        [
            data.filter(pl.lit(True) & (pl.col("a") == 6) | (pl.col("a") == 9)),
            data.filter(pl.lit(True) & (pl.col("a") == 7) | (pl.col("a") == 8)),
        ]
    ).collect()["a"].to_list() == [6, 9, 7, 8]


def test_cse_15548() -> None:
    ldf = pl.LazyFrame({"a": [1, 2, 3]})
    ldf2 = ldf.filter(pl.col("a") == 1).cache()
    ldf3 = pl.concat([ldf, ldf2])

    assert (
        len(ldf3.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False))) == 4
    )
    assert (
        len(ldf3.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=True))) == 4
    )


@pytest.mark.debug
def test_cse_and_schema_update_projection_pd() -> None:
    df = pl.LazyFrame({"a": [1, 2], "b": [99, 99]})

    q = (
        df.lazy()
        .with_row_index()
        .select(
            pl.when(pl.col("b") < 10)
            .then(0.1 * pl.col("b"))
            .when(pl.col("b") < 100)
            .then(0.2 * pl.col("b"))
        )
    )
    assert q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)).to_dict(
        as_series=False
    ) == {"literal": [19.8, 19.8]}
    assert (
        num_cse_occurrences(
            q.explain(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True))
        )
        == 1
    )


@pytest.mark.debug
@pytest.mark.parametrize("use_custom_io_source", [True, False])
@pytest.mark.skip('Fix this test after setting default engine to "streaming"')
def test_cse_predicate_self_join(
    capfd: Any, plmonkeypatch: PlMonkeyPatch, use_custom_io_source: bool
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    y = pl.LazyFrame({"a": [1], "b": [2], "y": [3]})
    if use_custom_io_source:
        y = create_dataframe_source(y.collect(), is_pure=True)

    xf = y.filter(pl.col("y") == 2).select(["a", "b"])
    y_xf = y.join(xf, on=["a", "b"], how="left")

    y_xf_c = y_xf.select("a", "b")
    assert y_xf_c.collect().to_dict(as_series=False) == {"a": [1], "b": [2]}

    capture = capfd.readouterr().err

    assert {
        "CACHE HIT" in capture,
        re.search(r"multiplexer.*[\w+] [\w+, \w+]", capture) is not None,
    } == {True, False}


def test_cse_manual_cache_15688() -> None:
    df = pl.LazyFrame(
        {"a": [1, 2, 3, 1, 2, 3], "b": [1, 1, 1, 1, 1, 1], "id": [1, 1, 1, 2, 2, 2]}
    )

    df1 = df.filter(id=1).join(df.filter(id=2), on=["a", "b"], how="semi")
    df2 = df.filter(id=1).join(df1, on=["a", "b"], how="semi")
    df2 = df2.cache()
    res = df2.group_by("b").agg(pl.all().sum())

    assert res.cache().with_columns(foo=1).collect().to_dict(as_series=False) == {
        "b": [1],
        "a": [6],
        "id": [3],
        "foo": [1],
    }


def test_cse_drop_nulls_15795() -> None:
    A = pl.LazyFrame({"X": 1})
    B = pl.LazyFrame({"X": 1, "Y": 0}).filter(pl.col("Y").is_not_null())
    C = A.join(B, on="X").select("X")
    D = B.select("X")
    assert C.join(D, on="X").collect().shape == (1, 1)


def test_cse_no_projection_15980() -> None:
    df = pl.LazyFrame({"x": "a", "y": 1})
    df = pl.concat(df.with_columns(pl.col("y").add(n)) for n in range(2))

    assert df.filter(pl.col("x").eq("a")).select("x").collect().to_dict(
        as_series=False
    ) == {"x": ["a", "a"]}


@pytest.mark.debug
def test_cse_series_collision_16138() -> None:
    holdings = pl.DataFrame(
        {
            "fund_currency": ["CLP", "CLP"],
            "asset_currency": ["EUR", "USA"],
        }
    )

    usd = ["USD"]
    eur = ["EUR"]
    clp = ["CLP"]

    currency_factor_query_dict = [
        pl.col("asset_currency").is_in(eur) & pl.col("fund_currency").is_in(clp),
        pl.col("asset_currency").is_in(eur) & pl.col("fund_currency").is_in(usd),
        pl.col("asset_currency").is_in(clp) & pl.col("fund_currency").is_in(clp),
        pl.col("asset_currency").is_in(usd) & pl.col("fund_currency").is_in(usd),
    ]

    factor_holdings = holdings.lazy().with_columns(
        pl.coalesce(currency_factor_query_dict).alias("currency_factor"),
    )

    assert factor_holdings.collect(
        optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
    ).to_dict(as_series=False) == {
        "fund_currency": ["CLP", "CLP"],
        "asset_currency": ["EUR", "USA"],
        "currency_factor": [True, False],
    }
    assert (
        num_cse_occurrences(
            factor_holdings.explain(
                optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
            )
        )
        == 3
    )


def test_nested_cache_no_panic_16553(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_ALLOW_NESTED_CSPE", "1")
    assert pl.LazyFrame().select(a=[[[1]]]).collect(
        optimizations=pl.QueryOptFlags(comm_subexpr_elim=True)
    ).to_dict(as_series=False) == {"a": [[[[1]]]]}


def test_hash_empty_series_16577() -> None:
    s = pl.Series(values=None)
    out = pl.LazyFrame().select(s).collect()
    assert out.equals(s.to_frame())


def test_cse_non_scalar_length_mismatch_17732() -> None:
    df = pl.LazyFrame({"a": pl.Series(range(30), dtype=pl.Int32)})
    got = (
        df.lazy()
        .with_columns(
            pl.col("a").head(5).min().alias("b"),
            pl.col("a").head(5).max().alias("c"),
        )
        .collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=True))
    )
    expect = pl.DataFrame(
        {
            "a": pl.Series(range(30), dtype=pl.Int32),
            "b": pl.Series([0] * 30, dtype=pl.Int32),
            "c": pl.Series([4] * 30, dtype=pl.Int32),
        }
    )

    assert_frame_equal(expect, got)


def test_cse_chunks_18124() -> None:
    df = pl.DataFrame(
        {
            "ts_diff": [timedelta(seconds=60)] * 2,
            "ts_diff_after": [timedelta(seconds=120)] * 2,
        }
    )
    df = pl.concat([df, df], rechunk=False)
    assert (
        df.lazy()
        .with_columns(
            ts_diff_sign=pl.col("ts_diff") > pl.duration(seconds=0),
            ts_diff_after_sign=pl.col("ts_diff_after") > pl.duration(seconds=0),
        )
        .filter(pl.col("ts_diff") > 1)
    ).collect().shape == (4, 4)


def test_eager_cse_during_struct_expansion_18411() -> None:
    df = pl.DataFrame({"foo": [0, 0, 0, 1, 1]})
    vc = pl.col("foo").value_counts()
    classes = vc.struct[0]
    counts = vc.struct[1]
    # Check if output is stable
    with pytest.warns(DeprecationWarning, match="flat expression"):
        assert (
            df.select(pl.col("foo").replace(classes, counts))
            == df.select(pl.col("foo").replace(classes, counts))
        )["foo"].all()


def test_cse_as_struct_19253() -> None:
    df = pl.LazyFrame({"x": [1, 2], "y": [4, 5]})

    assert (
        df.with_columns(
            q1=pl.struct(pl.col.x - pl.col.y.mean()),
            q2=pl.struct(pl.col.x - pl.col.y.mean().over("y")),
        ).collect()
    ).to_dict(as_series=False) == {
        "x": [1, 2],
        "y": [4, 5],
        "q1": [{"x": -3.5}, {"x": -2.5}],
        "q2": [{"x": -3.0}, {"x": -3.0}],
    }


@pytest.mark.skip('Fix this test after setting default engine to "streaming"')
def test_cse_as_struct_value_counts_20927() -> None:
    q = pl.LazyFrame({"x": [i for i in range(1, 6) for _ in range(i)]}).select(
        pl.struct("x").value_counts().struct.unnest()
    )
    assert q.collect().sort("count").to_dict(as_series=False) == {
        "x": [{"x": 1}, {"x": 2}, {"x": 3}, {"x": 4}, {"x": 5}],
        "count": [1, 2, 3, 4, 5],
    }


def test_cse_union_19227() -> None:
    lf = pl.LazyFrame({"A": [1], "B": [2]})
    lf_1 = lf.select(C="A", B="B")
    lf_2 = lf.select(C="A", A="B")

    direct = lf_2.join(lf, on=["A"]).select("C", "A", "B")

    indirect = lf_1.join(direct, on=["C", "B"]).select("C", "A", "B")

    out = pl.concat([direct, indirect])
    assert out.collect().schema == pl.Schema(
        [("C", pl.Int64), ("A", pl.Int64), ("B", pl.Int64)]
    )


def test_cse_21115() -> None:
    lf = pl.LazyFrame({"x": 1, "y": 5})

    assert lf.with_columns(
        pl.all().exp() + pl.min_horizontal(pl.all().exp())
    ).collect().to_dict(as_series=False) == {
        "x": [5.43656365691809],
        "y": [151.13144093103566],
    }


@pytest.mark.parametrize("use_custom_io_source", [True, False])
def test_cse_cache_leakage_22339(use_custom_io_source: bool) -> None:
    lf1 = pl.LazyFrame({"x": [True] * 2})
    lf2 = pl.LazyFrame({"x": [True] * 3})
    if use_custom_io_source:
        lf1 = create_dataframe_source(lf1.collect(), is_pure=True)
        lf2 = create_dataframe_source(lf2.collect(), is_pure=True)

    a = lf1
    b = lf1.filter(pl.col("x").not_().over(1))
    c = lf2.filter(pl.col("x").not_().over(1))

    ab = a.join(b, on="x")
    bc = b.join(c, on="x")
    ac = a.join(c, on="x")

    assert pl.concat([ab, bc, ac]).collect().to_dict(as_series=False) == {"x": []}


@pytest.mark.write_disk
def test_multiplex_predicate_pushdown() -> None:
    ldf = pl.LazyFrame({"a": [1, 1, 2, 2], "b": [1, 2, 3, 4]})
    with TemporaryDirectory() as f:
        tmppath = Path(f)
        ldf.sink_parquet(
            pl.PartitionBy(tmppath, key="a", include_key=True),
            sync_on_close="all",
            mkdir=True,
        )
        ldf = pl.scan_parquet(tmppath, hive_partitioning=True)
        ldf = ldf.filter(pl.col("a").eq(1)).select("b")
        assert 'SELECTION: col("a") == 1' in pl.explain_all([ldf, ldf])


def test_cse_custom_io_source_same_object() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4, 5]})

    io_source = Mock(wraps=lambda *_: iter([df]))

    lf = register_io_source(
        io_source,
        schema=df.schema,
        validate_schema=True,
        is_pure=True,
    )

    lfs = [lf, lf]

    plan = pl.explain_all(lfs)
    caches: list[str] = [
        x for x in map(str.strip, plan.splitlines()) if x.startswith("CACHE[")
    ]
    assert len(caches) == 2
    assert len(set(caches)) == 1

    assert io_source.call_count == 0

    assert_frame_equal(
        pl.concat(pl.collect_all(lfs, engine="in-memory")),
        pl.DataFrame({"a": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]}),
    )

    assert io_source.call_count == 1

    # The streaming engine reads a pure source again instead of caching it.
    assert_frame_equal(
        pl.concat(pl.collect_all(lfs, engine="streaming")),
        pl.DataFrame({"a": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]}),
    )

    assert io_source.call_count == 3

    io_source = Mock(wraps=lambda *_: iter([df]))

    # Without explicit is_pure parameter should default to False
    lf = register_io_source(
        io_source,
        schema=df.schema,
        validate_schema=True,
    )

    lfs = [lf, lf]

    plan = pl.explain_all(lfs)

    caches = [x for x in map(str.strip, plan.splitlines()) if x.startswith("CACHE[")]
    assert len(caches) == 0

    assert io_source.call_count == 0

    assert_frame_equal(
        pl.concat(pl.collect_all(lfs)),
        pl.DataFrame({"a": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]}),
    )

    assert io_source.call_count == 2

    io_source = Mock(wraps=lambda *_: iter([df]))

    # LazyFrames constructed from separate calls do not CSE even if the
    # io_source function is the same.
    #
    # Note: This behavior is achieved by having `register_io_source` wrap
    # the user-provided io plugin with a locally constructed wrapper before
    # passing to the Rust-side.
    lfs = [
        register_io_source(
            io_source,
            schema=df.schema,
            validate_schema=True,
            is_pure=True,
        ),
        register_io_source(
            io_source,
            schema=df.schema,
            validate_schema=True,
            is_pure=True,
        ),
    ]

    caches = [x for x in map(str.strip, plan.splitlines()) if x.startswith("CACHE[")]
    assert len(caches) == 0

    assert io_source.call_count == 0

    assert_frame_equal(
        pl.concat(pl.collect_all(lfs)),
        pl.DataFrame({"a": [1, 2, 3, 4, 5, 1, 2, 3, 4, 5]}),
    )

    assert io_source.call_count == 2


@pytest.mark.write_disk
def test_cse_preferred_over_slice() -> None:
    # This test asserts that even if we slice disjoint sections of a lazyframe, caching
    # is preferred, and slicing is not pushed down
    df = pl.DataFrame({"a": list(range(1, 21))})
    with NamedTemporaryFile() as f:
        val = df.write_csv()
        f.write(val.encode())
        f.seek(0)
        ldf = pl.scan_csv(f.name)
        left = ldf.slice(0, 5)
        right = ldf.slice(6, 5)
        q = left.join(right, on="a", how="inner")
        assert "CACHE[id:" in q.explain(
            optimizations=pl.QueryOptFlags(comm_subplan_elim=True)
        )


def test_cse_preferred_over_slice_custom_io_source() -> None:
    # This test asserts that even if we slice disjoint sections of a custom io source,
    # caching is preferred, and slicing is not pushed down
    df = pl.DataFrame({"a": list(range(1, 21))})
    lf = create_dataframe_source(df, is_pure=True)
    left = lf.slice(0, 5)
    right = lf.slice(6, 5)
    q = left.join(right, on="a", how="inner")
    assert "CACHE[id:" in q.explain(
        optimizations=pl.QueryOptFlags(comm_subplan_elim=True)
    )

    lf = create_dataframe_source(df, is_pure=False)
    left = lf.slice(0, 5)
    right = lf.slice(6, 5)
    q = left.join(right, on="a", how="inner")
    assert "CACHE[id:" not in q.explain(
        optimizations=pl.QueryOptFlags(comm_subplan_elim=True)
    )


def test_cse_custom_io_source_diff_columns() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 11, 12, 13, 14]})
    lf = create_dataframe_source(df, is_pure=True)
    collection = [lf.select("a"), lf.select("b")]
    assert "CACHE[id:" in pl.explain_all(collection)
    collected = pl.collect_all(
        collection, optimizations=pl.QueryOptFlags(comm_subplan_elim=True)
    )
    assert_frame_equal(df.select("a"), collected[0])
    assert_frame_equal(df.select("b"), collected[1])


def test_cse_custom_io_source_diff_filters() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4, 5], "b": [10, 11, 12, 13, 14]})
    lf = create_dataframe_source(df, is_pure=True)

    # We use this so that the true type of the input is passed through
    # to the output
    PolarsFrame = TypeVar("PolarsFrame", pl.DataFrame, pl.LazyFrame)

    def left_pipe(df_or_lf: PolarsFrame) -> PolarsFrame:
        return df_or_lf.select("a").filter(pl.col("a").is_between(2, 6))

    def right_pipe(df_or_lf: PolarsFrame) -> PolarsFrame:
        return df_or_lf.select("b").filter(pl.col("b").is_between(10, 13))

    collection = [lf.pipe(left_pipe), lf.pipe(right_pipe)]
    explanation = pl.explain_all(collection)
    # we prefer predicate pushdown over CSE
    assert "CACHE[id:" not in explanation
    assert 'SELECTION: col("a").is_between([2, 6])' in explanation
    assert 'SELECTION: col("b").is_between([10, 13])' in explanation

    res = pl.collect_all(collection)
    expected = [df.pipe(left_pipe), df.pipe(right_pipe)]
    assert_frame_equal(expected[0], res[0])
    assert_frame_equal(expected[1], res[1])


@pytest.mark.skip
def test_cspe_recursive_24744() -> None:
    df_a = pl.DataFrame([pl.Series("x", [0, 1, 2, 3], dtype=pl.UInt32)])

    def convoluted_inner_join(
        lf_left: pl.LazyFrame,
        lf_right: pl.LazyFrame,
    ) -> pl.LazyFrame:
        lf_left = lf_left.with_columns(pl.col("x").alias("index"))

        lf_joined = lf_left.join(
            lf_right,
            how="inner",
            on=["x"],
        )

        lf_joined_final = lf_left.join(
            lf_joined,
            how="inner",
            on=["index", "x"],
        ).drop("index")
        return lf_joined_final

    lf_a = df_a.lazy()
    lf_j1 = convoluted_inner_join(lf_left=lf_a, lf_right=lf_a)
    lf_j2 = convoluted_inner_join(lf_left=lf_j1, lf_right=lf_a)
    lf_j3 = convoluted_inner_join(lf_left=lf_j2, lf_right=lf_a).sort("x")

    assert lf_j3.explain().count("CACHE") == 14
    assert_frame_equal(
        lf_j3.collect(),
        lf_j3.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
    )
    assert (
        lf_j3.show_graph(
            engine="streaming", plan_stage="physical", raw_output=True
        ).count("multiplexer")
        == 3
    )
    assert (
        lf_j3.show_graph(
            engine="in-memory", plan_stage="physical", raw_output=True
        ).count("CACHE")
        == 3
    )


def test_cpse_predicates_25030() -> None:
    df = pl.LazyFrame({"key": [1, 2, 2], "x": [6, 2, 3], "y": [0, 1, 4]})

    q1 = df.group_by("key").len().filter(pl.col("len") > 1)
    q2 = df.filter(pl.col.x > pl.col.y)

    q3 = q1.join(q2, on="key")

    q4 = q3.group_by("key").len().join(q3, on="key")

    got = q4.collect()
    expected = pl.DataFrame(
        [
            pl.Series("key", [2], dtype=pl.Int64),
            pl.Series("len", [1], dtype=pl.UInt32),
            pl.Series("len_right", [2], dtype=pl.UInt32),
            pl.Series("x", [2], dtype=pl.Int64),
            pl.Series("y", [1], dtype=pl.Int64),
        ]
    )

    assert_frame_equal(got, expected)


def test_asof_join_25699() -> None:
    df = pl.LazyFrame({"a": [10], "b": [10]})

    df = df.with_columns(pl.col("a"))
    df = df.with_columns(pl.col("b"))

    assert_frame_equal(
        df.join_asof(df, on="b").collect(),
        pl.DataFrame({"a": [10], "b": [10], "a_right": [10]}),
    )


def test_csee_python_function() -> None:
    # Make sure to use the same expression
    # This only works for functions on the same address
    expr = pl.col("a").map_elements(lambda x: hash(x))
    q = pl.LazyFrame({"a": [10], "b": [10]}).with_columns(
        a=expr * 10,
        b=expr * 100,
    )

    assert "__POLARS_CSER" in q.explain()
    assert_frame_equal(
        q.collect(), q.collect(optimizations=pl.QueryOptFlags(comm_subexpr_elim=False))
    )


def test_cse_map_batches_distinct_functions() -> None:
    # Regression test for https://github.com/pola-rs/polars/issues/26808.
    # Two map_batches with *different* functions on the same source should not be
    # incorrectly merged by common subplan elimination.
    src = pl.LazyFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    lf1 = src.map_batches(
        lambda df: df.select(pl.col("a").alias("x")),
        schema=pl.Schema({"x": pl.Int64}),
    )
    lf2 = src.map_batches(
        lambda df: df.select(pl.col("b").alias("y")),
        schema=pl.Schema({"y": pl.Int64}),
    )
    result = pl.concat([lf1, lf2], how="horizontal").collect(
        optimizations=pl.QueryOptFlags(comm_subplan_elim=True)
    )
    assert result.columns == ["x", "y"]
    assert result["x"].to_list() == [1, 2, 3]
    assert result["y"].to_list() == [4, 5, 6]


def test_cse_map_batches_same_function() -> None:
    # The *same* function object used twice on the same source should still be
    # eligible for common subplan elimination (i.e. executed only once).
    src = pl.LazyFrame({"a": [1, 2, 3]})
    call_count = 0

    def fn(df: pl.DataFrame) -> pl.DataFrame:
        nonlocal call_count
        call_count += 1
        return df.with_columns(pl.col("a") * 2)

    lf1 = src.map_batches(fn, schema=pl.Schema({"a": pl.Int64}))
    lf2 = src.map_batches(fn, schema=pl.Schema({"a": pl.Int64}))
    # Vertical concat (union) works with identical schemas and lets CSE share
    # the single cached execution across both branches.
    result = pl.concat([lf1, lf2]).collect(
        optimizations=pl.QueryOptFlags(comm_subplan_elim=True)
    )
    assert result["a"].to_list() == [2, 4, 6, 2, 4, 6]
    # CSE should have executed fn only once.
    assert call_count == 1


def test_csee_streaming() -> None:
    lf = pl.LazyFrame({"a": [10], "b": [10]})

    # elementwise is allowed
    expr = pl.col("a") * pl.col("b")
    q = lf.with_columns(
        a=expr * 10,
        b=expr * 100,
    )
    assert "__POLARS_CSER" in q.explain(engine="streaming")

    # non-elementwise not
    expr = pl.col("a").sum()
    q = lf.with_columns(
        a=expr * 10,
        b=expr * 100,
    )
    assert "__POLARS_CSER" not in q.explain(engine="streaming")


def test_cspe_map_groups_26547() -> None:
    X = pl.LazyFrame(
        {"X": [0, 0], "PART": [0, 1]},
        schema={"X": pl.Int32, "PART": pl.Int32},
    )

    def f_a(df: pl.DataFrame) -> pl.DataFrame:
        return pl.DataFrame({"A": [1]}, schema={"A": pl.Int32})

    def f_b(df: pl.DataFrame) -> pl.DataFrame:
        return pl.DataFrame({"B": [2]}, schema={"B": pl.Int32})

    df_a = X.group_by("PART").map_groups(
        lambda df: f_a(df).with_columns(pl.lit(df["PART"][0]).alias("PART")),
        schema={"A": pl.Int32, "PART": pl.Int32},
    )

    df_b = X.group_by("PART").map_groups(
        lambda df: f_b(df).with_columns(pl.lit(df["PART"][0]).alias("PART")),
        schema={"B": pl.Int32, "PART": pl.Int32},
    )

    out = df_a.join(df_b, on="PART").collect().sort("PART")
    expected = pl.DataFrame(
        {"A": [1, 1], "PART": [0, 1], "B": [2, 2]},
        schema={"A": pl.Int32, "PART": pl.Int32, "B": pl.Int32},
    )
    assert_frame_equal(out, expected)


def test_cspe_projection_between_filter_and_cache_26916() -> None:
    lf = pl.LazyFrame(
        {
            "VendorID": [1, 1, 2, 2, 2],
            "total_amount": [10.0, 20.0, 30.0, 40.0, 50.0],
            "passenger_count": [1, 2, 1, 3, 2],
        }
    )

    g1 = lf.group_by("VendorID").agg(pl.mean("total_amount"))
    g2 = lf.group_by("VendorID").agg(pl.mean("passenger_count"))

    q = g1.join(g2, "VendorID").filter(VendorID=1)

    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "VendorID": 1,
                "total_amount": 15.0,
                "passenger_count": 1.5,
            }
        ),
    )


def test_cspe_projection_between_filter_and_cache_drop_filter_column() -> None:
    lf = pl.LazyFrame(
        {
            "VendorID": [1, 1, 2, 2, 2],
            "total_amount": [10.0, 20.0, 30.0, 40.0, 50.0],
            "passenger_count": [1, 2, 1, 3, 2],
            "true": True,
        }
    )

    g1 = lf.filter(pl.col("true")).group_by("VendorID").agg(pl.mean("total_amount"))
    g2 = lf.group_by("VendorID").agg(pl.mean("passenger_count"))

    q = g1.join(g2, "VendorID")

    plan = q.explain()

    assert (
        plan.index("LEFT PLAN ON")
        < plan.index('simple π 2/2 ["VendorID", "total_amount"]')
        < plan.index("RIGHT PLAN ON")
    )

    assert_frame_equal(
        q.collect().sort("VendorID"),
        pl.DataFrame(
            {
                "VendorID": [1, 2],
                "total_amount": [15.0, 40.0],
                "passenger_count": [1.5, 2.0],
            }
        ),
    )


@pytest.mark.parametrize(
    ("enable_nested_cspe", "expected_cache_seq_ids"),
    [
        (False, [1, 1]),
        (
            True,
            [
                2,  # concat(lf2, lf2)
                1,  # select(a + 1)
                1,  # select(a + 1)
                2,  # concat(lf2, lf2)
            ],
        ),
    ],
)
def test_cspe_create_nested_caches(
    enable_nested_cspe: bool,
    expected_cache_seq_ids: list[int],
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_ALLOW_NESTED_CSPE", "1" if enable_nested_cspe else "0")

    lf = pl.LazyFrame({"a": [0, 1, 2]})
    lf1 = lf.select(pl.col("a") + 1)
    lf2 = pl.concat([lf1, lf1])
    lf3 = pl.concat([lf2, lf2, pl.LazyFrame({"a": [0, 1, 2]})])

    q = lf3
    plan = q.explain()

    df = pl.DataFrame({"line": [x.strip() for x in plan.splitlines() if "CACHE" in x]})

    cache_seq_ids = df.join(
        df.unique(maintain_order=True).with_columns(
            cache_seq_id=pl.int_range(1, 1 + pl.len()).reverse()
        ),
        on="line",
        maintain_order="left",
    )["cache_seq_id"].to_list()

    assert cache_seq_ids == expected_cache_seq_ids


@pytest.mark.parametrize(
    "haystack_constructor",
    [
        list,
        pl.lit,
        lambda x: pl.Series(x).implode(),
    ],
)
def test_cse_is_in_large_haystack_27556(haystack_constructor: Any) -> None:
    lf = pl.LazyFrame({"i": [0, 1, 2]})
    padding = 1003 * [99]

    q = pl.concat(
        [
            lf.filter(pl.col("i").is_in(haystack_constructor(padding + [0]))),
            lf.filter(pl.col("i").is_in(haystack_constructor(padding + [1]))),
        ]
    )

    assert_frame_equal(q.collect(), pl.DataFrame({"i": [0, 1]}))


def test_cse_projection_pushdown_27569() -> None:
    lf = pl.LazyFrame({"a": [1], "b": [1]})

    q = pl.concat(
        [
            lf.select("a").filter(pl.lit(True)),
            lf.select("b").filter(pl.lit(True)),
            lf.select("a", "b").filter(pl.lit(True)),
        ],
        how="diagonal",
    )

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"a": [1, None, 1], "b": [None, 1, 1]}),
    )


def test_cse_existing_predicate_at_scan_27748() -> None:
    base_q = pl.scan_csv(
        pl.DataFrame(
            [
                pl.Series("x", [True, False]),
                pl.Series("y0", [False, False]),
                pl.Series("y1", [True, True]),
            ]
        )
        .write_csv()
        .encode()
    ).with_columns(x_not=pl.col("x").not_())

    q = pl.concat(
        [
            base_q.filter(pl.col("x_not") & pl.col("y0")),
            base_q.filter(pl.col("x_not") & pl.col("y0")),
            base_q.filter(pl.col("x_not") & pl.col("y1")),
        ]
    )

    plan = q.explain()

    assert plan.count('SELECTION: col("y0")') == 1
    assert plan.count('SELECTION: col("y1")') == 1
    assert plan.count("CACHE[") == 2

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"x": False, "y0": False, "y1": True, "x_not": True}),
    )


def test_projection_pushdown_cache_node_inputs_point_to_same_node_28279() -> None:
    base = pl.DataFrame(
        {
            "symbol": ["s1", "s2"] * 3,
            "price": [float(i) for i in range(6)],
            "function_code": [66 if i % 2 else 83 for i in range(6)],
        }
    ).lazy()

    df_order = base.filter(pl.col("function_code") == 66)  # frame filter

    cse_expr = pl.col("price") * 2

    A = df_order.group_by("symbol").agg(
        cse_expr.sum().alias("a_total"),
        cse_expr.filter(pl.col("price") > 3).sum().alias("a_0"),
    )

    B = df_order.group_by("symbol").agg(
        pl.col("price").count().alias("b_count"),
    )

    j = A.join(B, on="symbol", how="full")  # how="left" also panics

    q = j.select(
        pl.col("symbol"),
        (pl.col("a_0") / pl.col("a_total")).alias("r1"),
    )

    assert_frame_equal(q.collect(), pl.DataFrame({"symbol": ["s2"], "r1": 0.555556}))


def test_projection_pushdown_cache_node_inputs_point_to_same_node_28367() -> None:
    df = pl.LazyFrame({"x": [1, 2]})
    q1 = df.with_columns(y="x")
    q2 = q1.with_columns(z=pl.coalesce(pl.col.x.min(), pl.col.x.min()))
    q3 = q1.join(q2.select("x", "z"), on="x")
    q4 = q3.join(q1, on="x").filter(pl.col("z").is_not_null())
    assert_frame_equal(q4.select(pl.col.x.min()).collect(), pl.DataFrame({"x": [1]}))


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("cache_mode", ["manual", "source", "automatic"])
@pytest.mark.parametrize("projection", [["k"], ["v", "k"]])
def test_nested_cache_preserves_projection_29707(
    engine: EngineType,
    cache_mode: str,
    projection: list[str],
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_ALLOW_NESTED_CSPE", "1")

    source = pl.LazyFrame({"k": [1, 2, 3], "v": [1, 2, 2]})
    if cache_mode != "automatic":
        source = source.cache()
    projected = source.select(projection)
    if cache_mode == "manual":
        projected = projected.cache()
    query = pl.concat([projected, projected]).join(source, on="k")

    expected = pl.DataFrame({"k": [1, 2, 3, 1, 2, 3], "v": [1, 2, 2, 1, 2, 2]})
    if projection == ["v", "k"]:
        expected = expected.select("v", "k", pl.col("v").alias("v_right"))

    assert query.collect_schema() == expected.schema
    assert_frame_equal(query.collect(engine=engine), expected, check_row_order=False)


def test_csee_height_mismatch_28364() -> None:
    buf = io.BytesIO()
    pl.LazyFrame({"x": [1, 2]}).sink_ipc(buf, record_batch_size=1)
    buf.seek(0)
    df = pl.scan_ipc(buf)
    q1 = df.with_columns(z=pl.coalesce(pl.col.x.min(), pl.col.x.min()))
    out = df.join(q1, on="x").collect()
    expected = pl.DataFrame({"x": [1, 2], "z": [1, 1]})
    assert_frame_equal(out, expected, check_row_order=False)


def test_cspe_with_non_pushable_filters_19479() -> None:
    # The predicates reference a column computed within the common subplan, so they
    # cannot be pushed past it. We keep the cache so the subplan is shared.
    lazy_df = pl.LazyFrame({"foo": [1, 2, 3, 4, 5], "bar": [6, 7, 8, 9, 10]})
    common_subplan = lazy_df.with_columns(pl.col("foo") * pl.col("bar"))

    expr1 = common_subplan.filter(pl.col("foo") * 2 > 4)
    expr2 = common_subplan.filter(pl.col("foo") * 2 < 8)

    result = pl.concat([expr1, expr2])
    assert str(result.explain()).count("CACHE[id:") == 2

    assert_frame_equal(
        result.collect(),
        pl.concat([expr1, expr2]).collect(
            optimizations=pl.QueryOptFlags(comm_subplan_elim=False)
        ),
    )


def test_cspe_with_pushable_filters_19479() -> None:
    # The predicates can be pushed past the common subplan, so we prefer predicate
    # pushdown over caching the subplan.
    lazy_df = pl.LazyFrame({"foo": [1, 2, 3, 4, 5], "bar": [6, 7, 8, 9, 10]})
    common_subplan = lazy_df.with_columns(pl.col("foo") * 2)

    expr1 = common_subplan.filter(pl.col("bar") * 2 > 4)
    expr2 = common_subplan.filter(pl.col("bar") * 2 < 8)

    result = pl.concat([expr1, expr2])
    assert "CACHE[id:" not in result.explain()

    assert_frame_equal(
        result.collect(),
        pl.concat([expr1, expr2]).collect(
            optimizations=pl.QueryOptFlags(comm_subplan_elim=False)
        ),
    )


def test_cspe_with_mixed_filters_19479() -> None:
    # Some predicates can be pushed past the common subplan while others cannot.
    # As not _all_ predicates can be pushed, we keep the caches so the subplan stays
    # shared across all branches rather than removing them for a partial pushdown.
    q_base = pl.LazyFrame(
        {"foo": [1, 2, 3, 4, 5], "bar": [6, 7, 8, 9, 10]}
    ).with_columns(pl.col("foo") * pl.col("bar"))

    # `foo * bar` is computed within the subplan -> not pushable.
    q1 = q_base.filter(pl.col("foo") * 2 > 4)
    q2 = q_base.filter(pl.col("foo") * 2 < 8)
    # `bar` is available before the subplan -> pushable.
    q3 = q_base.filter(pl.col("bar") * 2 > 4)
    q4 = q_base.filter(pl.col("bar") * 2 < 8)

    q = pl.concat([q1, q2, q3, q4])
    plan = q.explain()

    # All branches keep sharing the cached subplan.
    assert plan.count("CACHE[id:") == 4

    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
    )


def test_cspe_with_filters_sink_multiple_19479() -> None:
    lazy_df = pl.LazyFrame({"foo": [1, 2, 3, 4, 5], "bar": [6, 7, 8, 9, 10]})
    common_subplan = lazy_df.with_columns(pl.col("foo") * pl.col("bar"))

    expr1 = common_subplan.filter(pl.col("foo") * 2 > 4)
    expr2 = common_subplan.filter(pl.col("foo") * 2 < 8)

    assert str(pl.explain_all([expr1, expr2])).count("CACHE[id:") == 2


def test_cspe_with_pushable_filters_scan_19479(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)
    df = pl.DataFrame({"foo": [1, 2, 3, 4, 5], "bar": [6, 7, 8, 9, 10]})
    df.write_parquet(tmp_path / "df.parquet")

    common_subplan = pl.scan_parquet(tmp_path / "df.parquet")
    expr1 = common_subplan.filter(pl.col("foo") > 4)
    expr2 = common_subplan.filter(pl.col("foo") < 8)

    result = pl.concat([expr1, expr2])
    assert "CACHE[id:" not in result.explain()


def wide_subplan_referenced(
    tmp_path: Path, n: int, *, cross: bool = False, overlapping: bool = False
) -> pl.LazyFrame:
    """`n` branches over one join-and-aggregate subplan, each with its own predicate.

    The predicates are all pushable, so the caches are removable; whether removing
    them is worth `n` copies of the join is the question. Written to parquet because
    the cost model reads its row counts from scan metadata.

    Each branch keeps one group, or with `overlapping` all groups but one.

    With `cross`, the join is written as a cross join plus an equality, the form
    predicate pushdown rewrites into an equi join.
    """
    rows = 20_000
    pl.DataFrame(
        {
            "key": [i % 100 for i in range(rows)],
            "grp": [i % 7 for i in range(rows)],
            "val": list(range(rows)),
        }
    ).write_parquet(tmp_path / "fact.parquet")
    pl.DataFrame(
        {"key": list(range(100)), "name": [f"n{i}" for i in range(100)]}
    ).write_parquet(tmp_path / "dim.parquet")

    fact = pl.scan_parquet(tmp_path / "fact.parquet")
    dim = pl.scan_parquet(tmp_path / "dim.parquet")
    joined = (
        fact.join(dim, how="cross").filter(pl.col("key") == pl.col("key_right"))
        if cross
        else fact.join(dim, on="key")
    )
    base = joined.group_by("grp", "name").agg(pl.col("val").sum())
    return pl.concat(
        [
            base.filter(
                pl.col("grp") != i if overlapping else pl.col("grp") == i
            ).select("name", "val")
            for i in range(n)
        ]
    )


@pytest.mark.parametrize(
    ("overlapping", "caches"),
    [
        # Together the narrowed copies read the subplan about once, which costs less
        # than evaluating it once and reading it back per branch.
        (False, 0),
        # Each copy redoes nearly the whole join, so the subplan stays shared.
        (True, 8),
    ],
)
def test_cspe_predicate_overlap_drives_cache_removal(
    tmp_path: Path, overlapping: bool, caches: int
) -> None:
    q = wide_subplan_referenced(tmp_path, 8, overlapping=overlapping)
    assert q.explain().count("CACHE[id:") == caches

    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
        check_row_order=False,
    )


def test_cspe_cross_join_subplan_is_costed_after_pushdown(tmp_path: Path) -> None:
    # The subplan sits under the cache as a cross join, since pushdown does not
    # descend into caches. Costed in that form its join prices as a cross product,
    # which no shared subplan can beat.
    q = wide_subplan_referenced(tmp_path, 8, cross=True, overlapping=True)

    plan = q.explain()
    assert plan.count("CACHE[id:") == 8
    # The shared subplan is joined once, not once per branch.
    assert plan.count("INNER JOIN:") == 1

    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
        check_row_order=False,
    )


def test_cspe_row_estimate_flag_controls_cache_removal(tmp_path: Path) -> None:
    # Without the estimates the decision falls back to the structural rule, which
    # removes the caches whenever the predicates can be pushed.
    q = wide_subplan_referenced(tmp_path, 8, overlapping=True)
    assert q.explain().count("CACHE[id:") == 8
    plan = q.explain(optimizations=pl.QueryOptFlags(row_estimate=False))
    assert "CACHE[id:" not in plan


def test_cspe_shared_subplan_is_costed_with_the_common_bounds(tmp_path: Path) -> None:
    # Together the branches keep `0 <= grp < 57`, under a tenth of the rows. Costed
    # without that bound the shared subplan looks more expensive than eight
    # narrowed copies.
    rows = 20_000
    pl.DataFrame(
        {
            "key": [i % 100 for i in range(rows)],
            "grp": [i % 1_000 for i in range(rows)],
            "val": list(range(rows)),
        }
    ).write_parquet(tmp_path / "fact.parquet")
    pl.DataFrame(
        {"key": list(range(100)), "name": [f"n{i}" for i in range(100)]}
    ).write_parquet(tmp_path / "dim.parquet")
    fact = pl.scan_parquet(tmp_path / "fact.parquet")
    dim = pl.scan_parquet(tmp_path / "dim.parquet")
    base = fact.join(dim, on="key").group_by("grp", "name").agg(pl.col("val").sum())
    q = pl.concat(
        [
            base.filter(pl.col("grp") >= i, pl.col("grp") < i + 50).select(
                "name", "val"
            )
            for i in range(8)
        ]
    )

    assert q.explain().count("CACHE[id:") == 8
    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
        check_row_order=False,
    )


def test_cspe_cache_removal_keeps_nested_caches(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    # Removing a cache because the predicates above it are pushable must not also
    # delete caches nested *below* it. Those have their own predicates and get their
    # own decision; deleting them here duplicates their subplan without ever
    # evaluating them.
    plmonkeypatch.setenv("POLARS_ALLOW_NESTED_CSPE", "1")

    src = pl.LazyFrame(
        {"k": ["a", "b"], "cat": ["5", "7"], "from": [1, 2], "to": [3, 4]}
    )
    # `src` is used 3x, so it is cached even when a single branch is optimized alone.
    base = src.join(src.select("k", pl.col("to").alias("t2")), on="k").join(
        src.select("k", pl.col("from").alias("f2")), on="k"
    )

    # The two branches differ only by a pushable predicate directly above `base`, which
    # makes the *outer* cache eligible for removal.
    branches = [
        base.filter(pl.col("cat") == c).select("k", "from", "to") for c in ("5", "7")
    ]
    q = pl.concat(
        [
            lf.select("k", pl.col(c).alias("v"))
            for lf in branches
            for c in ["from", "to"]
        ]
    )

    # The frames are tiny, so the cost model would rather keep the outer cache than
    # copy the subplan per branch. Turn it off; the mechanism under test is what
    # removal does to the caches below it.
    no_cost_model = pl.QueryOptFlags(row_estimate=False)

    # The nested cache over `src` survives and stays shared across both branches.
    cache_ids = set(
        re.findall(r"CACHE\[id: ([0-9a-f-]+)\]", q.explain(optimizations=no_cost_model))
    )
    assert len(cache_ids) == 3

    assert_frame_equal(
        q.collect(optimizations=no_cost_model),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
    )


def test_cspe_nested_cache_does_not_block_pushable_filters() -> None:
    buffer = io.BytesIO()
    pl.DataFrame({"a": range(100), "b": range(100)}).write_parquet(buffer)

    lf = pl.scan_parquet(buffer.getvalue())
    inner = lf.select("a", "b")
    outer = pl.concat([inner, inner])
    q = pl.concat([outer.filter(pl.col("a") > 90), outer.filter(pl.col("a") < 5)])

    # Both predicates must be pushed down all the way to the parquet scan.
    # Currently, with POLARS_ALLOW_NESTED_CSPE=1, we only cache the unfiltered scan,
    # which is why this is disabled by default (DEFAULT_ALLOW_NESTED_CSPE == false).
    plan = q.explain()
    assert "FILTER" not in plan, plan
    assert plan.count('SELECTION: col("a") > 90') == 1, plan
    assert plan.count('SELECTION: col("a") < 5') == 1, plan

    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
    )


def test_cspe_nested_cache_under_shared_subplan_28945() -> None:
    cached = pl.LazyFrame({"x": [1]}).cache()
    base = pl.concat([pl.LazyFrame({"x": [2]}), cached.filter(pl.col("x") > 0)])
    frames = [base.filter(pl.col("x") == 1), base.filter(pl.col("x") == 2)]

    for actual, expected in zip(
        pl.collect_all(frames),
        pl.collect_all(frames, optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
        strict=True,
    ):
        assert_frame_equal(actual, expected)


def test_cspe_nested_cache_under_shared_subplan_no_union_28945() -> None:
    cached = pl.LazyFrame({"x": [1, 2, 3]}).cache()
    q = pl.concat([cached.filter(pl.col("x") > 1), cached.filter(pl.col("x") > 1)])

    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
    )

    # The shared pushable filter is moved past the cache into the subplan.
    plan = q.explain()
    assert plan.count("CACHE[id:") == 2, plan
    assert plan.count("FILTER") == 1, plan


def test_cspe_nested_user_caches_28945() -> None:
    inner = pl.LazyFrame({"x": [1, 2, 3]}).cache()
    outer = inner.filter(pl.col("x") > 1).cache()
    q = pl.concat([outer, outer])

    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
    )


@pytest.mark.parametrize("with_columns", [False, True])
def test_cspe_cache_at_root_31221(with_columns: bool) -> None:
    lf = pl.LazyFrame({"key": [1, 2], "value": [3, 4]})
    if with_columns:
        lf = lf.with_columns(value=pl.col("value") + 1)
    q = lf.join(lf, on="key").cache()

    assert "CACHE[id:" in q.explain()
    offset = int(with_columns)
    expected = pl.DataFrame(
        {
            "key": [1, 2],
            "value": [3 + offset, 4 + offset],
            "value_right": [3 + offset, 4 + offset],
        }
    )
    assert_frame_equal(q.collect(), expected, check_row_order=False)


def test_cse_single_scalar_does_not_broadcast_28407() -> None:
    e = pl.lit(5).abs()
    q = pl.LazyFrame({"a": [1, 2, 3]}).select((e + e).alias("o"))

    assert_frame_equal(q.collect(), pl.DataFrame({"o": 10}, schema={"o": pl.Int32}))


def test_cspe_distinct_parameterized_dtypes_28450() -> None:
    enum_a = pl.Enum(["a"])
    enum_b = pl.Enum(["b"])
    base = pl.LazyFrame({"value": ["a", "b"]})

    def branch(dtype: pl.DataType, name: str) -> pl.LazyFrame:
        return base.filter(
            pl.col("value").cast(dtype, strict=False).is_not_null()
        ).select(pl.lit(name).alias("branch"), "value")

    q = pl.concat([branch(enum_a, "group_a"), branch(enum_b, "group_b")]).sort("branch")
    result = q.collect()

    assert_frame_equal(
        result,
        pl.DataFrame({"branch": ["group_a", "group_b"], "value": ["a", "b"]}),
    )
    assert_frame_equal(
        result,
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
    )


def test_cse_opaque_python_distinct_config_not_merged() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]})

    calls = 0

    def f(df: pl.DataFrame) -> pl.DataFrame:
        nonlocal calls
        calls += 1
        return df

    def count_udf_calls(validate_a: bool, validate_b: bool) -> int:
        nonlocal calls
        calls = 0
        a = lf.map_batches(f, validate_output_schema=validate_a)
        b = lf.map_batches(f, validate_output_schema=validate_b)
        pl.concat([a, b]).collect()
        return calls

    assert count_udf_calls(True, True) == 1
    # This proves that we must consider the various attributes when deduplicating Python
    # UDFs, because they can have an observable effect
    assert count_udf_calls(False, True) == 2


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("a").shuffle(),
        pl.col("a").sample(fraction=1.0, with_replacement=True),
        pl.col("a").rank(method="random"),
        pl.col("a").rolling_rank(20, method="random"),
        pl.col("a").rolling_rank_by(pl.int_range(pl.len()), "20i", method="random"),
    ],
)
def test_cspe_nondeterministic_not_cached_28733(expr: pl.Expr) -> None:
    n = 100
    # Values repeat so that the `random` rank tie-breaker has ties to break.
    lf = pl.LazyFrame({"a": [i % 10 for i in range(n)]}).select(expr)
    copied = pl.concat([lf, lf])

    # Two occurrences of a non-deterministic subplan are two independent evaluations, so
    # replacing them with one cached evaluation is not allowed.
    df = copied.collect()
    assert_frame_not_equal(df.slice(0, n), df.slice(n, n))

    # SELECT is what appears next to shuffle/sample/rank
    plan = copied.explain()
    assert plan.count("SELECT") == 2, plan


def test_cspe_nondeterministic_still_caches_inputs_28733() -> None:
    n = 100
    shared = (
        pl.LazyFrame({"a": range(n)})
        .filter(pl.col("a") >= 0)
        .with_columns(b=pl.col("a") * 3)
    )
    lf = shared.select(pl.col("b").shuffle())
    copied = pl.concat([lf, lf])

    # The shuffle itself is not cached
    df = copied.collect()
    assert_frame_not_equal(df.slice(0, n), df.slice(n, n))

    # We can't just check if CACHE exists in the plan, because even the initial
    # LazyFrame scan
    #  DF ["a"]; PROJECT */1 COLUMNS
    # can be cached
    plan = copied.explain()
    assert plan.count("WITH_COLUMNS") == 1, plan


@pytest.mark.parametrize(
    ("expr", "n_filters"),
    [
        # CSPE caches each deterministic filter once.
        (pl.col("id").is_unique(), 1),
        (pl.col("id") > pl.col("id").mean(), 1),
        # Each reference keeps its own non-deterministic filter.
        (pl.col("id").shuffle(seed=1) == pl.col("id"), 2),
    ],
)
def test_cspe_explicit_cache_shared_barrier_filter_29414(
    expr: pl.Expr, n_filters: int
) -> None:
    # These predicates must stay above the explicit cache without causing a panic.
    cached = pl.LazyFrame({"id": range(10)}).cache()
    filtered = cached.filter(expr)
    q = pl.concat([filtered, filtered])

    assert_frame_equal(q.collect(), q.collect(optimizations=pl.QueryOptFlags.none()))

    plan = q.explain()
    assert plan.count("CACHE[id:") == 2, plan
    assert plan.count("FILTER") == n_filters, plan


def test_cspe_shared_nondeterministic_filter_29414() -> None:
    # CSPE inserts a cache below the shuffle filter.
    lf = pl.LazyFrame({"id": range(10)})
    f = lf.filter(pl.col("id").shuffle(seed=1) == pl.col("id"))
    q = pl.concat([f, f])

    # The seed makes the optimized and unoptimized results comparable.
    assert_frame_equal(q.collect(), q.collect(optimizations=pl.QueryOptFlags.none()))

    plan = q.explain()
    assert "CACHE[id:" in plan, plan
    assert plan.count("FILTER") == 2, plan


def test_cspe_explicit_cache_shared_fallible_filter_29414(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    # A strict cast crosses the cache only when `maintain_errors` is disabled.
    cached = pl.LazyFrame({"id": [1, 2, 3]}).cache()
    filtered = cached.filter(pl.col("id").cast(pl.Int32) > 1)
    q = pl.concat([filtered, filtered])
    expected = pl.DataFrame({"id": [2, 3, 2, 3]})

    assert_frame_equal(q.collect(), expected)
    plan = q.explain()
    assert plan.count("CACHE[id:") == 2, plan
    assert plan.count("FILTER") == 1, plan

    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    assert_frame_equal(q.collect(), expected)
    plan = q.explain()
    assert plan.count("CACHE[id:") == 2, plan
    assert plan.count("FILTER") == 1, plan


def year_totals() -> pl.LazyFrame:
    """An aggregation worth sharing, keyed by a column its readers filter on."""
    lf = pl.LazyFrame(
        {
            "year": [2000, 2001, None, 2002, 2003] * 3,
            "v": list(range(15)),
            "w": list(range(15)),
        }
    )
    return lf.group_by("year").agg(
        pl.col("v").sum().alias("total"), pl.col("w").max().alias("mw")
    )


def test_cspe_narrows_shared_subplan_to_what_its_readers_ask_for() -> None:
    # `total` is computed in the subplan so the filters cannot be pushed and the
    # cache stays. The years they select still bound the subplan from both sides.
    base = year_totals()
    q = pl.concat(
        [
            base.filter((pl.col("year") == 2001) & (pl.col("total") > 0)),
            base.filter((pl.col("year") == 2002) & (pl.col("total") > 0)),
        ]
    )
    plan = q.explain()

    assert plan.count("CACHE[id:") == 2
    assert 'FILTER (col("year") >= 2001) & (col("year") <= 2002)' in plan
    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
        check_row_order=False,
    )


def test_cspe_no_narrowing_when_a_reader_takes_every_row() -> None:
    # One reader has no filter, so nothing may be dropped below the cache.
    base = year_totals()
    q = pl.concat([base, base.filter((pl.col("year") == 2001) & (pl.col("total") > 0))])
    plan = q.explain()

    assert plan.count("CACHE[id:") == 2
    assert 'col("year") >=' not in plan
    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
        check_row_order=False,
    )


def test_cspe_narrowing_keeps_only_what_every_reader_bounds() -> None:
    # The readers bound different columns, so only the constraint they share is
    # pushed; `year` and `mw` stay above the cache.
    base = year_totals()
    q = pl.concat(
        [
            base.filter((pl.col("total") > 0) & (pl.col("year") == 2001)),
            base.filter((pl.col("total") > 0) & (pl.col("mw") > 1)),
        ]
    )
    plan = q.explain()

    assert plan.count("CACHE[id:") == 2
    assert 'col("year") >=' not in plan
    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
        check_row_order=False,
    )


def test_cspe_narrowing_keeps_the_rows_a_reader_still_needs() -> None:
    # A reader taking an open range must not be narrowed to another's point.
    base = year_totals()
    q = pl.concat(
        [
            base.filter((pl.col("year") == 2001) & (pl.col("total") > 0)),
            base.filter((pl.col("year") >= 2000) & (pl.col("total") > 0)),
        ]
    )
    plan = q.explain()

    assert plan.count("CACHE[id:") == 2
    assert 'col("year") <=' not in plan
    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
        check_row_order=False,
    )


def test_cspe_no_narrowing_past_a_reader_that_reads_a_whole_column() -> None:
    # `s.sort()` sees a different column once rows are dropped beneath it, so which
    # rows this reader keeps is not implied by any bound on `year`.
    base = (
        pl.LazyFrame({"year": [2000, 2001, 2002], "s": ["z", "a", "b"], "v": [1, 1, 1]})
        .group_by("year", maintain_order=True)
        .agg(pl.col("v").sum().alias("total"), pl.col("s").first())
    )
    q = pl.concat(
        [
            base.filter((pl.col("year") == 2001) & (pl.col("s").sort() == "b")),
            base.filter((pl.col("year") == 2002) & (pl.col("s").sort() == "b")),
        ]
    )
    plan = q.explain()

    assert plan.count("CACHE[id:") == 2
    assert 'col("year") >=' not in plan
    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
        check_row_order=False,
    )


def test_cspe_no_narrowing_past_a_fallible_reader(plmonkeypatch: PlMonkeyPatch) -> None:
    # Dropping rows beneath a filter that can error means it may no longer error.
    base = (
        pl.LazyFrame(
            {"year": [2000, 2001, 2002], "lst": [[1], [1], [1]], "v": [1, 1, 1]}
        )
        .group_by("year", maintain_order=True)
        .agg(pl.col("v").sum().alias("total"), pl.col("lst").first())
    )
    q = pl.concat(
        [
            base.filter((pl.col("year") == 2001) & (pl.col("lst").list.get(1) > 0)),
            base.filter((pl.col("year") == 2002) & (pl.col("lst").list.get(1) > 0)),
        ]
    )
    assert 'col("year") >=' in q.explain()

    plmonkeypatch.setenv("POLARS_PUSHDOWN_OPT_MAINTAIN_ERRORS", "1")
    assert 'col("year") >=' not in q.explain()


def test_cspe_no_narrowing_of_a_column_with_its_own_order() -> None:
    # An enum compares by its categories, so the string bounds "m" and "z" do not
    # describe the rows the readers keep.
    dtype = pl.Enum(["z", "a", "m"])
    base = (
        pl.LazyFrame({"key": pl.Series(["z", "a", "m"], dtype=dtype), "v": [1, 2, 3]})
        .group_by("key", maintain_order=True)
        .agg(pl.col("v").sum().alias("total"))
    )
    q = pl.concat(
        [
            base.filter((pl.col("key") == "z") & (pl.col("total") > 0)),
            base.filter((pl.col("key") == "m") & (pl.col("total") > 0)),
        ]
    )
    plan = q.explain()

    assert plan.count("CACHE[id:") == 2
    assert 'col("key") >=' not in plan
    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
        check_row_order=False,
    )


@pytest.mark.parametrize(
    "dead",
    [
        (pl.col("mw") > 10) & (pl.col("mw") < 0),
        (pl.col("mw") == 1) & (pl.col("mw") != 1),
        pl.col("mw").is_null() & (pl.col("mw") > 0),
        pl.col("mw").is_in([1]) & pl.col("mw").is_in([2]),
    ],
)
def test_cspe_narrowing_ignores_a_reader_that_keeps_no_rows(dead: pl.Expr) -> None:
    # The first reader selects nothing, so it asks nothing of the shared subplan
    # and the second one is still narrowed to the rows it wants.
    base = year_totals()
    q = pl.concat([base.filter(dead), base.filter(pl.col("year") == 2001)])
    plan = q.explain()

    # Twice: the second reader's own filter, and the copy of it below the cache.
    assert plan.count('col("year") == 2001') == 2, plan
    assert_frame_equal(
        q.collect(),
        q.collect(optimizations=pl.QueryOptFlags(comm_subplan_elim=False)),
        check_row_order=False,
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("method", ["select", "with_columns"])
def test_cspe_filter_on_redefined_column_not_pushed_into_cache_29788(
    engine: EngineType, method: str
) -> None:
    base = pl.LazyFrame(
        {"c": ["a", "b"], "d": ["x", "y"], "e": [1, 2], "v": [1, 2], "w": [3, 4]}
    ).filter(pl.col("e") > 0)

    def proj(v: str) -> pl.LazyFrame:
        # Redefines "c" in terms of the original "c".
        exprs = [(pl.col("c") + pl.col("d")).alias("c"), pl.col(v).alias("x")]
        if method == "select":
            lf = base.select(exprs)
        else:
            lf = base.with_columns(exprs)
        return lf.select("c", "x")

    q = pl.concat([proj("v"), proj("w")]).filter(pl.col("c") == "ax")

    expected = pl.DataFrame({"c": ["ax", "ax"], "x": [1, 3]})
    assert_frame_equal(q.collect(engine=engine), expected)


@pytest.mark.parametrize("method", ["select", "with_columns"])
def test_cse_scalar_multichunk_projection_29902(method: str) -> None:
    # The first chunk must be large enough to trigger chunk-wise evaluation.
    n = 2 * pl.thread_pool_size() + 10
    df = pl.concat(
        [pl.DataFrame({"x": range(n)}), pl.DataFrame({"x": [n]})], rechunk=False
    )
    assert df.n_chunks() == 2

    exprs = {"a": pl.col("x") + pl.col("x").sum(), "b": pl.col("x").sum()}
    lf = df.lazy()
    q = lf.select(**exprs) if method == "select" else lf.with_columns(**exprs)

    total = sum(range(n + 1))
    expected = pl.DataFrame(
        {"a": [x + total for x in range(n + 1)], "b": [total] * (n + 1)}
    )
    if method == "with_columns":
        expected = pl.concat([df.rechunk(), expected], how="horizontal")
    assert_frame_equal(q.collect(engine="in-memory"), expected)


def test_cse_group_by_scalar_28653() -> None:
    lf = pl.LazyFrame({"g": [1, 1, 2], "j": [1, 2, 3]})
    lit = pl.lit(-1.5).abs()

    q = lf.group_by("g", maintain_order=True).agg(a=lit, b=lit)
    expected = pl.DataFrame({"g": [1, 2], "a": [1.5, 1.5], "b": [1.5, 1.5]})
    out = q.collect()
    assert_frame_equal(out, expected)
    assert out.schema == q.collect_schema()

    q = lf.group_by("g", maintain_order=True).agg(c=pl.col("j") + lit, d=lit)
    expected = pl.DataFrame({"g": [1, 2], "c": [[2.5, 3.5], [4.5]], "d": [1.5, 1.5]})
    assert_frame_equal(q.collect(), expected)


@pytest.mark.parametrize("method", ["select", "with_columns"])
@pytest.mark.parametrize(
    "expr",
    [
        pl.col("x").sum().max_by("y"),
        pl.col("y").min_by(pl.col("x").sum()),
        pl.col("y").sort_by(pl.col("x").sum()),
        pl.arg_sort_by(pl.col("x").sum(), pl.col("y")),
    ],
)
def test_cse_shared_scalar_broadcasts(expr: pl.Expr, method: str) -> None:
    lf = pl.LazyFrame({"x": [10, 20, 30], "y": [1, 3, 2]})
    exprs = {"a": expr, "b": pl.col("x").sum() * 2}
    q = lf.select(**exprs) if method == "select" else lf.with_columns(**exprs)
    assert "__POLARS_CSER" in q.explain(engine="in-memory")
    assert_frame_equal(
        q.collect(engine="in-memory"),
        q.collect(
            engine="in-memory",
            optimizations=pl.QueryOptFlags(comm_subexpr_elim=False),
        ),
    )


@pytest.mark.parametrize("x", [[1, 2, 3], []])
def test_cse_shared_scalar_sink_in_memory(x: list[int], tmp_path: Path) -> None:
    s = pl.col("x").sum()
    lf = pl.LazyFrame({"x": x}, schema={"x": pl.Int64})
    q = lf.select(a=s.null_count(), b=s.sum(), c=s * 2)
    path = tmp_path / "out.parquet"
    q.sink_parquet(path, engine="in-memory")
    assert_frame_equal(pl.read_parquet(path), q.collect(engine="in-memory"))


def test_cse_shared_scalar_allows_sort_removal() -> None:
    s = pl.col("x").sum()
    lf = pl.LazyFrame({"x": [1, 2, 3], "y": [3, 1, 2]})
    q = lf.sort("y").select(a=s + 1, b=s * 2)
    plan = q.explain(engine="in-memory")
    assert "__POLARS_CSER" in plan
    assert "SORT" not in plan
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [7], "b": [12]}))


def test_cse_shared_scalar_collect_all_with_file_sink(tmp_path: Path) -> None:
    s = pl.col("x").sum()
    q = pl.LazyFrame({"x": [1, 2, 3]}).select(a=s.min(), b=s.max())
    path = tmp_path / "out.parquet"
    (out, _) = pl.collect_all([q, q.sink_parquet(path, lazy=True)], engine="in-memory")
    expected = pl.DataFrame({"a": [6], "b": [6]})
    assert_frame_equal(out, expected)
    assert_frame_equal(pl.read_parquet(path), expected)


def test_cse_shared_scalar_not_replaced_again() -> None:
    m = pl.col("a").max()
    base = pl.LazyFrame({"a": [1, 2, 3]}).with_columns(
        x=pl.when(m > 2).then(m).otherwise(m * 2) + m
    )
    q = pl.concat([base, base])
    assert 'item().alias("__POLARS_CSER' not in q.explain(engine="in-memory")
    expected = pl.DataFrame({"a": [1, 2, 3] * 2, "x": [6] * 6})
    assert_frame_equal(q.collect(engine="in-memory"), expected)
