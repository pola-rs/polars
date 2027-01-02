from __future__ import annotations

import re
from datetime import date
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import polars as pl
from polars.exceptions import DuplicateError
from polars.testing import assert_frame_equal
from tests.unit.conftest import INTEGER_DTYPES

if TYPE_CHECKING:
    from pathlib import Path

    from polars._typing import PolarsDataType
    from tests.conftest import PlMonkeyPatch


def _physical_plan(q: pl.LazyFrame) -> str:
    plan = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert plan is not None
    return plan


@pytest.mark.slow
def test_streaming_group_by_sorted_fast_path_nulls_10273() -> None:
    df = pl.Series(
        name="x",
        values=(
            *(i for i in range(4) for _ in range(100)),
            *(None for _ in range(100)),
        ),
    ).to_frame()

    assert (
        df.set_sorted("x")
        .lazy()
        .group_by("x")
        .agg(pl.len())
        .collect(engine="streaming")
        .sort("x")
    ).to_dict(as_series=False) == {
        "x": [None, 0, 1, 2, 3],
        "len": [100, 100, 100, 100, 100],
    }


def test_streaming_group_by_types() -> None:
    df = pl.DataFrame(
        {
            "person_id": [1, 1],
            "year": [1995, 1995],
            "person_name": ["bob", "foo"],
            "bool": [True, False],
            "date": [date(2022, 1, 1), date(2022, 1, 1)],
        }
    )

    for by in ["person_id", "year", "date", ["person_id", "year"]]:
        out = (
            (
                df.lazy()
                .group_by(by)
                .agg(
                    [
                        pl.col("person_name").first().alias("str_first"),
                        pl.col("person_name").last().alias("str_last"),
                        pl.col("bool").first().alias("bool_first"),
                        pl.col("bool").last().alias("bool_last"),
                        pl.col("bool").mean().alias("bool_mean"),
                        pl.col("bool").sum().alias("bool_sum"),
                        # pl.col("date").sum().alias("date_sum"),
                        # Date streaming mean/median has been temporarily disabled
                        # pl.col("date").mean().alias("date_mean"),
                        pl.col("date").first().alias("date_first"),
                        pl.col("date").last().alias("date_last"),
                        pl.col("date").min().alias("date_min"),
                        pl.col("date").max().alias("date_max"),
                    ]
                )
            )
            .select(pl.all().exclude(by))
            .collect(engine="streaming")
        )
        assert out.schema == {
            "str_first": pl.String,
            "str_last": pl.String,
            "bool_first": pl.Boolean,
            "bool_last": pl.Boolean,
            "bool_mean": pl.Float64,
            "bool_sum": pl.get_index_type(),
            # "date_sum": pl.Date,
            # "date_mean": pl.Date,
            "date_first": pl.Date,
            "date_last": pl.Date,
            "date_min": pl.Date,
            "date_max": pl.Date,
        }

        assert out.to_dict(as_series=False) == {
            "str_first": ["bob"],
            "str_last": ["foo"],
            "bool_first": [True],
            "bool_last": [False],
            "bool_mean": [0.5],
            "bool_sum": [1],
            # "date_sum": [None],
            # Date streaming mean/median has been temporarily disabled
            # "date_mean": [date(2022, 1, 1)],
            "date_first": [date(2022, 1, 1)],
            "date_last": [date(2022, 1, 1)],
            "date_min": [date(2022, 1, 1)],
            "date_max": [date(2022, 1, 1)],
        }

    with pytest.raises(DuplicateError):
        (
            df.lazy()
            .group_by("person_id")
            .agg(
                [
                    pl.col("person_name").first().alias("str_first"),
                    pl.col("person_name").last().alias("str_last"),
                    pl.col("bool").first().alias("bool_first"),
                    pl.col("bool").last().alias("bool_first"),
                ]
            )
            .select(pl.all().exclude("person_id"))
            .collect(engine="streaming")
        )


def test_streaming_group_by_min_max() -> None:
    df = pl.DataFrame(
        {
            "person_id": [1, 2, 3, 4, 5, 6],
            "year": [1995, 1995, 1995, 2, 2, 2],
        }
    )
    out = (
        df.lazy()
        .group_by("year")
        .agg([pl.min("person_id").alias("min"), pl.max("person_id").alias("max")])
        .collect()
        .sort("year")
    )
    assert out["min"].to_list() == [4, 1]
    assert out["max"].to_list() == [6, 3]


def test_streaming_non_streaming_gb() -> None:
    n = 100
    df = pl.DataFrame({"a": np.random.randint(0, 20, n)})
    q = df.lazy().group_by("a").agg(pl.len()).sort("a")
    assert_frame_equal(q.collect(engine="streaming"), q.collect())

    q = df.lazy().with_columns(pl.col("a").cast(pl.String))
    q = q.group_by("a").agg(pl.len()).sort("a")
    assert_frame_equal(q.collect(engine="streaming"), q.collect())
    q = df.lazy().with_columns(pl.col("a").alias("b"))
    q = q.group_by(["a", "b"]).agg(pl.len(), pl.col("a").sum().alias("sum_a")).sort("a")
    assert_frame_equal(q.collect(engine="streaming"), q.collect())


def test_streaming_group_by_sorted_fast_path() -> None:
    a = np.random.randint(0, 20, 80)
    df = pl.DataFrame(
        {
            # test on int8 as that also tests proper conversions
            "a": pl.Series(np.sort(a), dtype=pl.Int8)
        }
    ).with_row_index()

    df_sorted = df.with_columns(pl.col("a").set_sorted())

    for streaming in [True, False]:
        results = []
        for df_ in [df, df_sorted]:
            out = (
                df_.lazy()
                .group_by("a")
                .agg(
                    [
                        pl.first("a").alias("first"),
                        pl.last("a").alias("last"),
                        pl.sum("a").alias("sum"),
                        pl.mean("a").alias("mean"),
                        pl.count("a").alias("count"),
                        pl.min("a").alias("min"),
                        pl.max("a").alias("max"),
                    ]
                )
                .sort("a")
                .collect(engine="streaming" if streaming else "in-memory")
            )
            results.append(out)

        assert_frame_equal(results[0], results[1])


def test_streaming_group_by_slice_out_of_bounds_28554() -> None:
    q = (
        pl.LazyFrame({"k": [1], "a": [1]})
        .group_by("k")
        .agg(s=pl.col("a").sum())
        .slice(2, 1)
    )

    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


@pytest.fixture(scope="module")
def random_integers() -> pl.Series:
    np.random.seed(1)
    return pl.Series("a", np.random.randint(0, 10, 100), dtype=pl.Int64)


@pytest.mark.write_disk
def test_streaming_group_by_ooc_q1(
    random_integers: pl.Series,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    tmp_path.mkdir(exist_ok=True)
    plmonkeypatch.setenv("POLARS_TEMP_DIR", str(tmp_path))
    plmonkeypatch.setenv("POLARS_FORCE_OOC", "1")

    lf = random_integers.to_frame().lazy()
    result = (
        lf.group_by("a")
        .agg(pl.first("a").alias("a_first"), pl.last("a").alias("a_last"))
        .sort("a")
        .collect(engine="streaming")
    )

    expected = pl.DataFrame(
        {
            "a": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "a_first": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "a_last": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        }
    )
    assert_frame_equal(result, expected)


@pytest.mark.write_disk
def test_streaming_group_by_ooc_q2(
    random_integers: pl.Series,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    tmp_path.mkdir(exist_ok=True)
    plmonkeypatch.setenv("POLARS_TEMP_DIR", str(tmp_path))
    plmonkeypatch.setenv("POLARS_FORCE_OOC", "1")

    lf = random_integers.cast(str).to_frame().lazy()
    result = (
        lf.group_by("a")
        .agg(pl.first("a").alias("a_first"), pl.last("a").alias("a_last"))
        .sort("a")
        .collect(engine="streaming")
    )

    expected = pl.DataFrame(
        {
            "a": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
            "a_first": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
            "a_last": ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
        }
    )
    assert_frame_equal(result, expected)


@pytest.mark.write_disk
def test_streaming_group_by_ooc_q3(
    random_integers: pl.Series,
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    tmp_path.mkdir(exist_ok=True)
    plmonkeypatch.setenv("POLARS_TEMP_DIR", str(tmp_path))
    plmonkeypatch.setenv("POLARS_FORCE_OOC", "1")

    lf = pl.LazyFrame({"a": random_integers, "b": random_integers})
    result = (
        lf.group_by("a", "b")
        .agg(pl.first("a").alias("a_first"), pl.last("a").alias("a_last"))
        .sort("a")
        .collect(engine="streaming")
    )

    expected = pl.DataFrame(
        {
            "a": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "b": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "a_first": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "a_last": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        }
    )
    assert_frame_equal(result, expected)


def test_streaming_group_by_struct_key() -> None:
    df = pl.DataFrame(
        {"A": [1, 2, 3, 2], "B": ["google", "ms", "apple", "ms"], "C": [2, 3, 4, 3]}
    )
    df1 = df.lazy().with_columns(pl.struct(["A", "C"]).alias("tuples"))
    assert df1.group_by("tuples").agg(pl.len(), pl.col("B").first()).sort("B").collect(
        engine="streaming"
    ).to_dict(as_series=False) == {
        "tuples": [{"A": 3, "C": 4}, {"A": 1, "C": 2}, {"A": 2, "C": 3}],
        "len": [1, 1, 2],
        "B": ["apple", "google", "ms"],
    }


@pytest.mark.slow
def test_streaming_group_by_all_numeric_types_stability_8570() -> None:
    m = 1000
    n = 1000

    rng = np.random.default_rng(seed=0)
    dfa = pl.DataFrame({"x": pl.arange(start=0, end=n, eager=True)})
    dfb = pl.DataFrame(
        {
            "y": rng.integers(low=0, high=10, size=m),
            "z": rng.integers(low=0, high=2, size=m),
        }
    )
    dfc = dfa.join(dfb, how="cross")

    for keys in [["x", "y"], "z"]:
        for dtype in [*INTEGER_DTYPES, pl.Boolean]:
            # the alias checks if the schema is correctly handled
            dfd = (
                dfc.lazy()
                .with_columns(pl.col("z").cast(dtype))
                .group_by(keys)
                .agg(pl.col("z").sum().alias("z_sum"))
                .collect(engine="streaming")
            )
            assert dfd["z_sum"].sum() == dfc["z"].sum()


def test_streaming_group_by_categorical_aggregate() -> None:
    out = (
        pl.LazyFrame(
            {
                "a": pl.Series(
                    ["a", "a", "b", "b", "c", "c", None, None], dtype=pl.Categorical
                ),
                "b": pl.Series(
                    pl.date_range(
                        date(2023, 4, 28),
                        date(2023, 5, 5),
                        eager=True,
                    ).to_list(),
                    dtype=pl.Date,
                ),
            }
        )
        .group_by(["a", "b"])
        .agg([pl.col("a").first().alias("sum")])
        .collect(engine="streaming")
    )

    assert out.sort("b").to_dict(as_series=False) == {
        "a": ["a", "a", "b", "b", "c", "c", None, None],
        "b": [
            date(2023, 4, 28),
            date(2023, 4, 29),
            date(2023, 4, 30),
            date(2023, 5, 1),
            date(2023, 5, 2),
            date(2023, 5, 3),
            date(2023, 5, 4),
            date(2023, 5, 5),
        ],
        "sum": ["a", "a", "b", "b", "c", "c", None, None],
    }


def test_streaming_group_by_list_9758() -> None:
    payload = {"a": [[1, 2]]}
    assert (
        pl.LazyFrame(payload)
        .group_by("a")
        .first()
        .collect(engine="streaming")
        .to_dict(as_series=False)
        == payload
    )


def test_group_by_min_max_string_type() -> None:
    table = pl.from_dict({"a": [1, 1, 2, 2, 2], "b": ["a", "b", "c", "d", None]})

    expected = {"a": [1, 2], "min": ["a", "c"], "max": ["b", "d"]}

    for streaming in [True, False]:
        assert (
            table.lazy()
            .group_by("a")
            .agg([pl.min("b").alias("min"), pl.max("b").alias("max")])
            .collect(engine="streaming" if streaming else "in-memory")
            .sort("a")
            .to_dict(as_series=False)
            == expected
        )


@pytest.mark.parametrize("literal", [True, "foo", 1])
def test_streaming_group_by_literal(literal: Any) -> None:
    df = pl.LazyFrame({"a": range(20)})

    assert df.group_by(pl.lit(literal)).agg(
        [
            pl.col("a").count().alias("a_count"),
            pl.col("a").sum().alias("a_sum"),
        ]
    ).collect(engine="streaming").to_dict(as_series=False) == {
        "literal": [literal],
        "a_count": [20],
        "a_sum": [190],
    }


@pytest.mark.parametrize("streaming", [True, False])
def test_group_by_multiple_keys_one_literal(streaming: bool) -> None:
    df = pl.DataFrame({"a": [1, 1, 2], "b": [4, 5, 6]})

    expected = {"a": [1, 2], "literal": [1, 1], "b": [5, 6]}
    assert (
        df.lazy()
        .group_by("a", pl.lit(1))
        .agg(pl.col("b").max())
        .sort(["a", "b"])
        .collect(engine="streaming" if streaming else "in-memory")
        .to_dict(as_series=False)
        == expected
    )


def test_streaming_group_null_count() -> None:
    df = pl.DataFrame({"g": [1] * 6, "a": ["yes", None] * 3}).lazy()
    assert df.group_by("g").agg(pl.col("a").count()).collect(
        engine="streaming"
    ).to_dict(as_series=False) == {"g": [1], "a": [3]}


def test_streaming_group_by_binary_15116() -> None:
    assert (
        pl.LazyFrame(
            {
                "str": [
                    "A",
                    "A",
                    "BB",
                    "BB",
                    "CCCC",
                    "CCCC",
                    "DDDDDDDD",
                    "DDDDDDDD",
                    "EEEEEEEEEEEEEEEE",
                    "A",
                ]
            }
        )
        .select([pl.col("str").cast(pl.Binary)])
        .group_by(["str"])
        .agg([pl.len().alias("count")])
    ).sort("str").collect(engine="streaming").to_dict(as_series=False) == {
        "str": [b"A", b"BB", b"CCCC", b"DDDDDDDD", b"EEEEEEEEEEEEEEEE"],
        "count": [3, 2, 2, 2, 1],
    }


def test_streaming_group_by_convert_15380(partition_limit: int) -> None:
    assert (
        pl.DataFrame({"a": [1] * partition_limit}).group_by(b="a").len()["len"].item()
        == partition_limit
    )


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("n_rows_limit_offset", [-1, +3])
def test_streaming_group_by_boolean_mean_15610(
    n_rows_limit_offset: int, streaming: bool, partition_limit: int
) -> None:
    n_rows = partition_limit + n_rows_limit_offset

    # Also test non-streaming because it sometimes dispatched to streaming agg.
    expect = pl.DataFrame({"a": [False, True], "c": [0.0, 0.5]})

    n_repeats = n_rows // 3
    assert n_repeats > 0

    out = (
        pl.select(
            a=pl.repeat([True, False, True], n_repeats).explode(empty_as_null=True),
            b=pl.repeat([True, False, False], n_repeats).explode(empty_as_null=True),
        )
        .lazy()
        .group_by("a")
        .agg(c=pl.mean("b"))
        .sort("a")
        .collect(engine="streaming" if streaming else "in-memory")
    )

    assert_frame_equal(out, expect)


def test_streaming_group_by_all_null_21593() -> None:
    df = pl.DataFrame(
        {
            "col_1": ["A", "B", "C", "D"],
            "col_2": ["test", None, None, None],
        }
    )

    out = df.lazy().group_by(pl.all()).min().collect(engine="streaming")
    assert_frame_equal(df, out, check_row_order=False)


def test_streaming_group_by_nested_agg_fallback() -> None:
    n = 1001
    df = pl.DataFrame(
        {
            "id": range(n),
            "key": ["aaa" if i < n // 3 else "bbb" for i in range(n)],
        }
    )

    # nested agg `col.len().sum()` maps to `Sum(Count(col))` in IR, which the streaming
    # engine cannot (currently) lower; fallback should have used in-memory engine but
    # was re-entering the streaming engine, causing infinite recursion and SIGSEGV.
    res = (
        df.lazy()
        .group_by("key")
        .agg(pl.col("id").len().sum())
        .sort("key")
        .collect(engine="streaming")
    )
    expected = {("aaa", n // 3), ("bbb", n - n // 3)}
    assert expected == set(res.rows())


@pytest.mark.parametrize("n_groups", [3, 5000])
def test_streaming_group_by_shared_agg_subexpression(n_groups: int) -> None:
    n = 20_000
    df = pl.DataFrame(
        {
            "g": [i % n_groups for i in range(n)],
            "a": [float(i) for i in range(n)],
            "b": [None if i % 11 == 0 else (i % 7) / 10 for i in range(n)],
            "c": [(i % 5) / 10 for i in range(n)],
        }
    )
    shared = pl.col("a") * (1 - pl.col("b"))
    q = (
        df.lazy()
        .group_by("g")
        .agg(
            shared.sum().alias("s1"),
            (shared * (1 + pl.col("c"))).sum().alias("s2"),
            (shared * (1 + pl.col("c"))).max().alias("m2"),
            pl.col("b").mean(),
        )
    )
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


@pytest.mark.parametrize("key_dtype", [pl.Int64, pl.String])
def test_streaming_group_by_hot_table_growth(
    key_dtype: pl.DataType,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1000")
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "2")
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "256")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    # Frequent keys, more than the initial hot table holds, mixed with keys that
    # occur only once.
    n = 200_000
    rng = np.random.default_rng(0)
    heavy = rng.integers(0, 30, n)
    unique = np.arange(1_000_000, 1_000_000 + n)
    key = np.where(rng.random(n) < 0.7, heavy, unique)
    df = pl.DataFrame({"g": key, "v": np.arange(n)}).with_columns(
        pl.col("g").cast(key_dtype)
    )
    q = (
        df.lazy()
        .group_by("g")
        .agg(pl.col("v").sum().alias("sum"), pl.col("v").first().alias("first"))
    )

    capfd.readouterr()
    out = q.collect(engine="streaming")
    assert "[group-by]: hot table" in capfd.readouterr().err
    assert_frame_equal(out, q.collect(engine="in-memory"), check_row_order=False)


@pytest.mark.slow
def test_streaming_group_by_pre_aggs_over_budget(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1000")
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "4")
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "4")
    plmonkeypatch.setenv("POLARS_GROUP_BY_BATCH_BYTES", str(1 << 30))
    plmonkeypatch.setenv("POLARS_OOC_MEMORY_BUDGET_MB", "1")
    plmonkeypatch.setenv("POLARS_OOC_SPILL_MIN_BYTES", str(1 << 40))
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    # Each key occurs in one run, so (almost) all groups become pre-aggregates,
    # which take more memory than the budget.
    n = 200_000
    q = (
        pl.LazyFrame({"k": np.arange(n) // 2, "v": np.arange(n)})
        .group_by("k")
        .agg(pl.col("v").sum())
    )

    capfd.readouterr()
    out = q.collect(engine="streaming")
    err = capfd.readouterr().err
    num_partitions = int(err.split("[group-by]: ")[1].split(" partitions")[0])
    t = pl.thread_pool_size()
    max_partitions = max(1024 // t * t, 2 * t)
    assert num_partitions >= min(16 * t, max_partitions)
    assert_frame_equal(out, q.collect(engine="in-memory"), check_row_order=False)


@pytest.mark.parametrize(
    "keys",
    [
        [pl.col("a")],
        [pl.col("s")],
        [pl.col("a"), pl.col("b")],
        [pl.struct("a", "s")],
    ],
)
def test_streaming_group_by_sorted_runs(
    keys: list[pl.Expr], plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "16")
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "16")

    # Runs of equal keys, with far more keys than the hot table holds.
    n = 2_000
    a = np.repeat(np.arange(n // 4), 4)
    df = pl.DataFrame({"a": a, "v": np.arange(n)}).with_columns(
        pl.when(pl.col("a") % 10 != 0).then(pl.col("a")).alias("a"),
        b=pl.col("a") % 7,
        s=pl.col("a").cast(pl.String),
    )
    q = (
        df.lazy()
        .group_by(keys)
        .agg(pl.col("v").sum(), pl.col("v").min().alias("min"), pl.len())
    )
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


@pytest.mark.parametrize("n_groups", [3, 100])
def test_streaming_group_by_null_on_empty_after_valid_morsels(
    n_groups: int, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "50")

    # Morsels without nulls, then a group that only has nulls.
    n = 1_000
    df = pl.DataFrame(
        {
            "g": [i % n_groups for i in range(n)] + [n_groups] * 10,
            "v": [*range(n), *([None] * 10)],
        }
    )
    v = pl.col("v")
    q = (
        df.lazy()
        .group_by("g")
        .agg(
            s=pl.when(v.count() > 0).then(v.sum()),
            mn=v.min(),
            mx=v.max(),
        )
    )
    out = q.collect(engine="streaming")
    assert out.filter(pl.col("g") == n_groups).select("s", "mn", "mx").row(0) == (
        None,
        None,
        None,
    )
    assert_frame_equal(out, q.collect(engine="in-memory"), check_row_order=False)


SPILL_ENV = {
    "POLARS_OOC_MEMORY_BUDGET_MB": "0",
    "POLARS_OOC_SPILL_MIN_BYTES": "1",
    "POLARS_OOC_DRIFT_THRESHOLD": "0",
}


@pytest.fixture(
    params=[
        "at_once",
        "stored",
        pytest.param("spilled", marks=[pytest.mark.write_disk, pytest.mark.slow]),
    ]
)
def group_by_mode(
    request: pytest.FixtureRequest, plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> str:
    """Makes small inputs take the paths of large ones."""
    mode = str(request.param)
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "4")
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "4")
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "32")
    plmonkeypatch.setenv("POLARS_GROUP_BY_BATCH_BYTES", "4096")
    plmonkeypatch.setenv("POLARS_GROUP_BY_MIN_ROWS_PER_PARTITION", "1")
    if mode != "at_once":
        num_partitions = 4 * pl.thread_pool_size() + 3
        plmonkeypatch.setenv("POLARS_GROUP_BY_NUM_PARTITIONS", str(num_partitions))
    if mode == "spilled":
        for name, value in SPILL_ENV.items():
            plmonkeypatch.setenv(name, value)
        plmonkeypatch.setenv("POLARS_OOC_SPILL_DIR", str(tmp_path))
    return mode


def _modes(*modes: str) -> pytest.MarkDecorator:
    return pytest.mark.parametrize("group_by_mode", modes, indirect=True)


def _mostly_cold_frame(n: int) -> pl.DataFrame:
    # One frequent key, all other keys unique.
    i = pl.int_range(n)
    return pl.select(k=pl.when(i % 8 == 0).then(0).otherwise(n + i), v=i)


def _mostly_cold_len(n: int) -> pl.DataFrame:
    """Return the expected `group_by("k").agg(pl.len())` of `_mostly_cold_frame(n)`."""
    cold = [j for j in range(n) if j % 8]
    return pl.DataFrame(
        [
            pl.Series("k", [0, *(n + j for j in cold)], dtype=pl.Int64),
            pl.Series("len", [n // 8] + [1] * len(cold), dtype=pl.get_index_type()),
        ]
    )


def test_streaming_group_by_mostly_cold(group_by_mode: str) -> None:
    n = 2048
    m = n // 8
    gb = _mostly_cold_frame(n).lazy().group_by("k")
    cold = [j for j in range(n) if j % 8]
    keys = pl.Series("k", [0, *(n + j for j in cold)], dtype=pl.Int64)

    out = gb.agg(pl.len()).collect(engine="streaming")
    assert_frame_equal(out, _mostly_cold_len(n), check_row_order=False)

    expected = pl.DataFrame(
        [keys, pl.Series("v", [8 * m * (m - 1) // 2, *cold], dtype=pl.Int64)]
    ).select("k", d=2 * pl.col("v"), v=pl.col("v"))
    out = gb.agg((pl.col("v") * 2).sum().alias("d"), pl.col("v").sum()).collect(
        engine="streaming"
    )
    assert_frame_equal(out, expected, check_row_order=False)


@_modes("at_once", "stored")
def test_streaming_group_by_mostly_cold_fused_inputs(group_by_mode: str) -> None:
    n = 2048
    i = pl.int_range(n)
    df = _mostly_cold_frame(n).with_columns(
        o=(i * 37) % 11, s=pl.format("s{}", i).cast(pl.String)
    )
    by = ["o", "v"]
    q = (
        df.lazy()
        .group_by("k")
        .agg(
            pl.col("s", "v").sort_by(by, descending=True).first().name.suffix("_first"),
            pl.col("s").min_by(pl.col("o") * 2 - pl.col("v")).alias("s_min_by"),
            (pl.col("v") * 2).sum().alias("d"),
        )
    )
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


def _keys(dtype: str) -> dict[str, pl.Expr]:
    g = pl.col("g")
    long_string = pl.format("a-string-longer-than-twelve-{}", g)
    keys = {
        "categorical": {"k": g.cast(pl.String).cast(pl.Categorical)},
        "decimal": {"k": g.cast(pl.Decimal(18, 2))},
        "datetime": {"k": g.cast(pl.Datetime("us"))},
        "string": {"k": long_string},
        "struct": {"k": pl.struct(a=g, b=g.cast(pl.String))},
        "multiple": {
            "i8": (g % 7).cast(pl.Int8),
            "i16": g.cast(pl.Int16),
            "i32": g.cast(pl.Int32),
            "f64": g / 4,
            "i128": g.cast(pl.Int128) * pl.lit(10**20, dtype=pl.Int128),
            "b": g % 2 == 0,
            "s": long_string,
            "bin": g.cast(pl.String).cast(pl.Binary),
        },
    }[dtype]
    return {name: pl.when(g != 0).then(key) for name, key in keys.items()}


@pytest.mark.slow
@_modes("spilled")
@pytest.mark.parametrize(
    "dtype", ["categorical", "decimal", "datetime", "string", "struct", "multiple"]
)
def test_streaming_group_by_spilled_keys(group_by_mode: str, dtype: str) -> None:
    num_groups = 200
    c = 10
    keys = _keys(dtype)
    i = pl.int_range(num_groups * c)
    lf = (
        pl.select(g=i % num_groups, v=i)
        .lazy()
        .with_columns(**keys)
        .group_by(list(keys))
        .agg(pl.len(), pl.col("v").sum())
    )
    expected = pl.DataFrame({"g": range(num_groups)}).select(
        **keys,
        len=pl.lit(c, dtype=pl.get_index_type()),
        v=num_groups * c * (c - 1) // 2 + pl.col("g") * c,
    )
    assert_frame_equal(lf.collect(engine="streaming"), expected, check_row_order=False)


@_modes("stored")
def test_streaming_group_by_first_last_stored(group_by_mode: str) -> None:
    i = pl.int_range(1000)
    v = pl.col("v")
    lf = (
        pl.select(k=i % 50, v=pl.when(i >= 50).then(i))
        .lazy()
        .group_by("k")
        .agg(
            v.first().alias("first"),
            v.last().alias("last"),
            v.first(ignore_nulls=True).alias("first_nn"),
            v.last(ignore_nulls=True).alias("last_nn"),
        )
    )
    k = pl.col("k")
    expected = pl.select(k=pl.int_range(50)).with_columns(
        first=pl.lit(None, dtype=pl.Int64),
        last=950 + k,
        first_nn=50 + k,
        last_nn=950 + k,
    )
    assert_frame_equal(lf.collect(engine="streaming"), expected, check_row_order=False)


@_modes("stored")
def test_streaming_group_by_multiple_inputs_stored(group_by_mode: str) -> None:
    num_groups = 200
    c = 10
    i = pl.int_range(num_groups * c)
    v = pl.col("v")
    lf = (
        pl.select(g=i % num_groups, v=i)
        .lazy()
        .group_by("g")
        .agg(
            v.filter(v % 2 == 0).sum().alias("even"),
            v.filter(v < 0).sum().alias("neg"),
            pl.len(),
        )
    )
    g = pl.col("g")
    full = num_groups * c * (c - 1) // 2 + g * c
    expected = pl.select(g=pl.int_range(num_groups)).select(
        "g",
        even=pl.when(g % 2 == 0).then(full).otherwise(0),
        neg=pl.lit(0, dtype=pl.Int64),
        len=pl.lit(c, dtype=pl.get_index_type()),
    )
    assert_frame_equal(lf.collect(engine="streaming"), expected, check_row_order=False)


@_modes("at_once", "stored")
def test_streaming_group_by_error_while_building_partitions(group_by_mode: str) -> None:
    n = 2048
    # Only the last rows fail to parse.
    t = pl.Series("t", [str(j) if j < n - 3 else "x" for j in range(n)])
    lf = (
        _mostly_cold_frame(n)
        .with_columns(t)
        .lazy()
        .group_by("k")
        .agg(pl.col("t").max(), pl.col("t").str.to_integer().sum().alias("t_sum"))
    )
    with pytest.raises(pl.exceptions.ComputeError, match="strict integer parsing"):
        lf.collect(engine="streaming")


@_modes("stored")
def test_streaming_group_by_head_stored(group_by_mode: str) -> None:
    n = 2000
    k = (pl.int_range(n) * 7919) % n
    lf = pl.select(k=k, v=k).lazy().group_by("k").agg(pl.col("v").sum())
    out = lf.head(1).collect(engine="streaming")
    assert out.height == 1
    assert out["k"][0] == out["v"][0]


@_modes("stored")
def test_streaming_group_by_into_sampling_join(
    group_by_mode: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    # The join pauses its inputs after sampling 100 rows.
    plmonkeypatch.setenv("POLARS_JOIN_SAMPLE_LIMIT", "100")
    left = pl.select(k=pl.int_range(9000) % 3000, v=pl.lit(1, dtype=pl.Int64))
    right = pl.select(k=pl.int_range(6000) % 3000, w=pl.int_range(6000))
    lf = (
        left.lazy()
        .group_by("k")
        .agg(pl.col("v").sum(), pl.len())
        .join(right.lazy().group_by("k").agg(pl.col("w").max()), on="k")
    )

    out = lf.collect(engine="streaming")
    k = pl.int_range(3000)
    expected = pl.select(
        k=k,
        v=pl.lit(3, dtype=pl.Int64),
        len=pl.lit(3, dtype=pl.get_index_type()),
        w=3000 + k,
    )
    assert_frame_equal(out, expected, check_row_order=False)


_GRANT_LINE = re.compile(
    r"\[group-by\]: .*memory grant of (\d+) bytes \((\d+) wanted\)"
)


def _grants(err: str) -> list[tuple[int, int]]:
    """The granted and wanted bytes of each group-by in the verbose output, sorted."""
    return sorted((int(g), int(w)) for g, w in _GRANT_LINE.findall(err))


def _num_builders(err: str) -> list[int]:
    """The number of partitions each group-by builds at a time, sorted."""
    return sorted(
        int(n) for n in re.findall(r"\[group-by\]: building (\d+) partitions", err)
    )


def test_streaming_group_by_memory_grant_fraction_zero(
    group_by_mode: str, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_OOC_MEMORY_GRANT_FRACTION", "0")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    plmonkeypatch.setenv("POLARS_MAX_THREADS", "4")
    n = 2048
    lf = _mostly_cold_frame(n).lazy().group_by("k").agg(pl.len())
    out = lf.collect(engine="streaming")
    err = capfd.readouterr().err
    [(granted, _)] = _grants(err)
    assert granted == 0
    if group_by_mode == "at_once":
        # The batch size allows no more than two partitions per pipeline.
        assert "[group-by]: 8 partitions stored" in err
    assert_frame_equal(out, _mostly_cold_len(n), check_row_order=False)


def _small_budget(plmonkeypatch: PlMonkeyPatch, tmp_path: Path) -> None:
    """Set a memory budget of 1 MB, of which a group-by wants at most 500 kB."""
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    plmonkeypatch.setenv("POLARS_OOC_MEMORY_BUDGET_MB", "1")
    plmonkeypatch.setenv("POLARS_OOC_SPILL_DIR", str(tmp_path))


def _wide_key(i: pl.Expr) -> pl.Expr:
    """Make a 400 byte string key, so that few rows give a large result."""
    return i.cast(pl.String).str.pad_start(400, "0")


def _sum_per_group(name: str) -> tuple[pl.LazyFrame, pl.DataFrame]:
    """Return a group-by that wants its largest grant, and its expected result."""
    num_groups = 2_000
    k, v = f"k_{name}", f"v_{name}"
    i = pl.int_range(2 * num_groups)
    lf = (
        pl.select(_wide_key(i % num_groups).alias(k), i.alias(v))
        .lazy()
        .group_by(k)
        .agg(pl.col(v).sum())
    )
    g = pl.int_range(num_groups)
    expected = pl.select(_wide_key(g).alias(k), (2 * g + num_groups).alias(v))
    return lf, expected


@pytest.mark.write_disk
def test_streaming_group_by_memory_grant_concurrent(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _small_budget(plmonkeypatch, tmp_path)
    plmonkeypatch.setenv("POLARS_MAX_THREADS", "4")
    lf_a, expected_a = _sum_per_group("a")
    lf_b, expected_b = _sum_per_group("b")

    # Both group-bys take their grant before either sends.
    out = pl.concat([lf_a, lf_b], how="horizontal").collect(engine="streaming")
    err = capfd.readouterr().err
    # The second gets two thirds of the 250 kB the first left in the pool.
    assert _grants(err) == [(166_667, 500_000), (500_000, 500_000)]
    # Each of the 8 partitions needs about 200 kB, so fewer than 4 fit in either grant.
    builders = _num_builders(err)
    assert len(builders) == 2
    assert max(builders) < 4
    for expected in (expected_a, expected_b):
        assert_frame_equal(
            out.select(expected.columns), expected, check_row_order=False
        )


@pytest.mark.write_disk
def test_streaming_group_by_memory_grant_returned(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _small_budget(plmonkeypatch, tmp_path)
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "4")
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "4")
    lf, expected = _sum_per_group("a")
    out = lf.collect(engine="streaming")
    assert _grants(capfd.readouterr().err) == [(500_000, 500_000)]
    assert_frame_equal(out, expected, check_row_order=False)

    # Only the last row fails to parse, while its stored partition is built.
    n = 4_000
    i = pl.int_range(n)
    t = pl.when(i < n - 1).then(i.cast(pl.String)).otherwise(pl.lit("x"))
    failing = (
        pl.select(k=_wide_key(i % (n // 2)), t=t)
        .lazy()
        .group_by("k")
        .agg(pl.col("t").max(), pl.col("t").str.to_integer().sum().alias("t_sum"))
    )
    with pytest.raises(pl.exceptions.ComputeError, match="strict integer parsing"):
        failing.collect(engine="streaming")
    err = capfd.readouterr().err
    assert _grants(err) == [(500_000, 500_000)]

    out = lf.collect(engine="streaming")
    assert _grants(capfd.readouterr().err) == [(500_000, 500_000)]
    assert_frame_equal(out, expected, check_row_order=False)


def test_streaming_group_by_unique_n_unique_29904(group_by_mode: str) -> None:
    n = 300
    i = pl.int_range(n)
    df = pl.select(
        k=i % 7,
        int=pl.when(i % 11 == 0).then(None).otherwise(i % 40),
        float=pl.when(i % 13 == 0).then(float("nan")).otherwise((i % 5) - 2.0),
        str=pl.when(i % 17 == 0).then(None).otherwise((i % 30).cast(pl.String)),
        mixed_str=pl.Series(
            [
                "" if j % 23 == 0 else str(j % 30).rjust(11 + j % 3, "x")
                for j in range(n)
            ]
        ),
        bin=pl.Series([bytes([j % 7, 0, 255, j % 5] * (1 + j % 4)) for j in range(n)]),
        bool=pl.when(i % 19 == 0).then(None).otherwise(i % 3 == 0),
        cat=(i % 4).cast(pl.String).cast(pl.Categorical),
        dt=pl.date(2020, 1, 1) + pl.duration(days=i % 3),
        one=(i % 7).cast(pl.String).str.pad_start(20, "x"),
    )
    cols = pl.all().exclude("k", "one")
    lf = (
        df.lazy()
        .group_by("k")
        .agg(
            cols.n_unique().name.suffix("_n_unique"),
            cols.unique().name.suffix("_values"),
            cols.drop_nulls().n_unique().name.suffix("_n_unique_non_null"),
            pl.col("one").unique(),
        )
    )

    dot = lf.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert isinstance(dot, str)
    assert dot.count('label="group-by') == 1
    # The n_unique of each column is the length of its unique list.
    assert "n_unique()" not in dot
    assert dot.count(".unique().implode(") == df.width - 1

    def sort_lists(lf: pl.LazyFrame, engine: Any) -> pl.DataFrame:
        out = lf.collect(engine=engine).sort("k")
        return out.with_columns(pl.col("^.*_values$").list.sort())

    assert_frame_equal(sort_lists(lf, "streaming"), sort_lists(lf, "in-memory"))


@pytest.mark.slow
@pytest.mark.parametrize("repeats", [False, True])
def test_streaming_group_by_unique_hot_table_switch(
    repeats: bool, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "32")
    plmonkeypatch.setenv("POLARS_MAX_THREADS", "4")
    i = pl.int_range(8192)
    v = i % 3 if repeats else i
    df = pl.select(k=i % 64, v=v, s=v.cast(pl.String))
    lf = (
        df.lazy()
        .group_by("k")
        .agg(
            pl.col("v").unique(),
            pl.col("s").n_unique(),
            pl.col("s").drop_nulls().n_unique().alias("s_non_null"),
        )
    )

    out = lf.collect(engine="streaming")
    switched = "stops using its hot table" in capfd.readouterr().err
    assert switched != repeats

    expected = lf.collect(engine="in-memory")
    out, expected = (
        x.sort("k").with_columns(pl.col("v").list.sort()) for x in (out, expected)
    )
    assert_frame_equal(out, expected)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["int", "float", "str", "long_str"])
@pytest.mark.parametrize("with_nulls", [False, True])
@pytest.mark.parametrize("hot_table_size", ["2", "4096"])
@pytest.mark.parametrize("count_only", [False, True])
def test_streaming_group_by_unique_value_runs(
    kind: str,
    with_nulls: bool,
    hot_table_size: str,
    count_only: bool,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "4")
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", hot_table_size)
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", hot_table_size)
    n = 240
    k = [(j // 5) % 4 for j in range(n)]
    # Runs of equal values that continue past the runs of equal groups.
    idx: list[int | None] = [(j // 3) % 24 for j in range(n)]
    if with_nulls:
        idx = [i if j % 7 != 3 else None for j, i in enumerate(idx)]
    if kind == "int":
        uniq = pl.Series("v", range(24))
    elif kind == "float":
        uniq = pl.Series("v", [float("nan"), -0.0, 0.0] + [float(i) for i in range(21)])
    else:
        prefix = "a-long-string-value-" if kind == "long_str" else ""
        uniq = pl.Series("v", [""] + [f"{prefix}{i}" for i in range(23)])
    # Gathering keeps equal strings as equal views, also for long strings.
    v = uniq.gather(pl.Series(idx, dtype=pl.UInt32))
    lf = pl.LazyFrame({"k": k, "v": v})
    aggs = [pl.col("v").n_unique(), pl.col("v").drop_nulls().n_unique().alias("nn")]
    if not count_only:
        aggs.append(pl.col("v").unique().alias("u"))
    q = lf.group_by("k").agg(aggs)

    def collect(engine: Any) -> pl.DataFrame:
        out = q.collect(engine=engine).sort("k")
        return out if count_only else out.with_columns(pl.col("u").list.sort())

    assert_frame_equal(collect("streaming"), collect("in-memory"))


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Float64])
@pytest.mark.parametrize("with_nulls", [False, True])
@pytest.mark.parametrize("hot_table_size", ["2", "4096"])
def test_streaming_group_by_numeric_value_runs(
    dtype: pl.DataType,
    with_nulls: bool,
    hot_table_size: str,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "64")
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", hot_table_size)
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", hot_table_size)
    i = pl.int_range(2000)
    # Runs of 20 rows over more groups than there are lanes.
    g = (i // 20 * 7) % 71
    x = (i % 17 - 8).cast(dtype)
    if dtype == pl.Float64:
        x = pl.when(i % 13 == 5).then(float("nan")).otherwise(x)
    if with_nulls:
        # Also runs without a valid value.
        x = pl.when((i % 11 != 3) & (i // 20 % 9 != 4)).then(x)
    q = (
        pl.select(g=g, x=x)
        .lazy()
        .group_by("g")
        .agg(
            s=pl.col("x").sum(),
            mean=pl.col("x").mean(),
            min=pl.col("x").min(),
            max=pl.col("x").max(),
            count=pl.col("x").count(),
            len=pl.len(),
        )
    )
    assert_frame_equal(
        q.collect(engine="streaming").sort("g"),
        q.collect(engine="in-memory").sort("g"),
    )


@pytest.mark.parametrize("prefix", ["", "a-long-string-key-"])
@pytest.mark.parametrize("with_nulls", [False, True])
def test_streaming_group_by_string_key_runs(
    prefix: str, with_nulls: bool, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "4")
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "2")
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "2")
    # Gathering keeps equal keys as equal views, also for long strings.
    uniq = pl.Series("k", [f"{prefix}{c}" for c in "abcde"] + [""])
    idx: list[int | None] = [0, 0, 0, 1, 1, 1, 2, 2, 2, 0, 0, 3, 3, 3, 1, 1, 4, 4, 4]
    idx = idx * 3 + [5, 5, 5, 0, 5, 0]
    if with_nulls:
        idx = [i if j % 7 != 3 else None for j, i in enumerate(idx)]
    lf = pl.LazyFrame({"k": uniq.gather(pl.Series(idx, dtype=pl.UInt32))})
    lf = lf.with_row_index("v")
    q = lf.group_by("k").agg(pl.len(), s=pl.col("v").sum(), m=pl.col("v").min())
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


def _implodes(q: pl.LazyFrame) -> bool:
    plan = _physical_plan(q)
    return "implode" in plan and "list.agg" in plan


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Int8,
        pl.UInt64,
        pl.Float32,
        pl.Float64,
        pl.Decimal(10, 2),
        pl.Boolean,
        pl.Date,
        pl.Datetime("ms"),
        pl.Duration("us"),
        pl.Time,
    ],
)
def test_streaming_group_by_median_quantile(
    group_by_mode: str, dtype: PolarsDataType
) -> None:
    n = 1000
    i = pl.int_range(n)
    values = i * 7919 % 101
    # Group 0 has only nulls.
    df = pl.select(
        k=i % 7,
        v=pl.when((i % 7 != 0) & (i % 5 != 0)).then(
            (values % 2).cast(dtype) if dtype == pl.Boolean else values.cast(dtype)
        ),
    )
    v = pl.col("v")
    aggs = [v.median().alias("median"), v.sort().median().alias("sorted")]
    if dtype != pl.Boolean:
        aggs += [
            v.quantile(q, method).alias(f"{method}_{q}")
            for method in (
                "nearest",
                "higher",
                "lower",
                "midpoint",
                "linear",
                "equiprobable",
            )
            for q in (0.0, 0.3, 1.0)
        ]
    lf = df.lazy()
    q = lf.group_by("k").agg(aggs)
    assert _implodes(q) == (dtype != pl.Boolean)
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )

    q = lf.group_by("k", maintain_order=True).agg(aggs)
    assert_frame_equal(q.collect(engine="streaming"), q.collect(engine="in-memory"))


def test_streaming_group_by_median_expressions() -> None:
    i = pl.int_range(500)
    lf = pl.select(k=i % 9, a=i * 31 % 83, b=(i * 17 % 29).cast(pl.Float64)).lazy()
    a, b = pl.col("a"), pl.col("b")
    q = lf.group_by("k").agg(
        (a + b).median().alias("sum_median"),
        (a.median() - b.median()).alias("difference"),
        a.filter(b > 10).median().alias("filtered"),
        a.filter(b > 100).median().alias("empty"),
        pl.when(b > 10).then(a).quantile(0.9, "linear").alias("when"),
        a.median().cast(pl.Int64).alias("cast"),
    )
    assert _implodes(q)
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )

    q = lf.group_by("k").agg((a - a.mean()).abs().median())
    assert_frame_equal(
        q.collect(engine="streaming"),
        q.collect(engine="in-memory"),
        check_row_order=False,
    )


def test_streaming_group_by_median_stops_using_hot_table(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1000")
    n_groups = 4 * pl.thread_pool_size()
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", str(64 * n_groups))
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", str(64 * n_groups))
    n = 2000 * n_groups
    i = pl.int_range(n)
    df = pl.select(
        k=i % n_groups,
        v=(i * 7919 % 10_007).cast(pl.Float64),
        null=pl.lit(None, pl.Float64),
    )
    for column in ("v", "null"):
        for maintain_order in (False, True):
            q = (
                df.lazy()
                .group_by("k", maintain_order=maintain_order)
                .agg(pl.col(column).median())
            )
            capfd.readouterr()
            out = q.collect(engine="streaming")
            assert "stops using its hot table" in capfd.readouterr().err
            assert_frame_equal(
                out, q.collect(engine="in-memory"), check_row_order=maintain_order
            )


def test_streaming_group_by_median_with_first() -> None:
    lf = pl.LazyFrame({"k": [1, 2, 1, 1], "v": [3.0, 4.0, 1.0, 9.0]})
    q = lf.group_by("k").agg(pl.col("v").median(), pl.col("v").first().alias("f"))
    assert not _implodes(q)
    out = q.collect(engine="streaming").sort("k")
    assert out.rows() == [(1, 3.0, 3.0), (2, 4.0, 4.0)]

    median = pl.lit(pl.Series([1.0, 2.0, 6.0])).median().alias("m")
    q = lf.group_by("k").agg(pl.col("v").first(), median)
    assert "sorted-group-by" not in _physical_plan(q)
    out = q.collect(engine="streaming").sort("k")
    assert out.rows() == [(1, 3.0, 2.0), (2, 4.0, 2.0)]


def test_streaming_group_by_median_with_literal_struct_field() -> None:
    lf = pl.LazyFrame({"k": [1, 2, 1, 2], "v": [10, 20, 30, 40]})
    s = pl.lit(pl.Series("x", [{"x": 1}, {"x": 2}]))
    offsets = s.struct.with_fields(pl.field("x") * 2).struct.field("x")
    q = lf.group_by("k").agg((pl.col("v") + offsets).median())
    out = q.collect(engine="streaming").sort("k")
    assert out.rows() == [(1, 23.0), (2, 33.0)]


@pytest.mark.parametrize("quantile", [-0.1, 1.1])
def test_streaming_group_by_quantile_out_of_range(quantile: float) -> None:
    q = (
        pl.LazyFrame({"k": [1], "v": [1]})
        .group_by("k")
        .agg(pl.col("v").quantile(quantile))
    )
    with pytest.raises(pl.exceptions.ComputeError):
        q.collect(engine="in-memory")
    with pytest.raises(pl.exceptions.ComputeError):
        q.collect(engine="streaming")


def test_streaming_group_by_agg_of_explode() -> None:
    lf = pl.LazyFrame(
        {
            "g": [1, 3, 1, 2, 3, 1, 2, 3, 1, 3],
            "x": [[1, 2], [3, None], None, [], [4], [5, 6, 7], [], [10, 11], [9], None],
        },
        schema={"g": pl.Int64, "x": pl.List(pl.Int64)},
    )
    x = pl.col("x").explode()
    aggs = [
        x.first().alias("first"),
        x.last().alias("last"),
        x.mean().alias("mean"),
        x.count().alias("count"),
        x.len().alias("len"),
    ]

    q = lf.group_by("g").agg(aggs)
    plan = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert "in-memory-map" not in plan
    expected = pl.DataFrame(
        {
            "g": [1, 2, 3],
            "first": [1, None, 3],
            "last": [9, None, None],
            "mean": [5.0, None, 7.0],
            "count": [6, 0, 4],
            "len": [7, 0, 6],
        },
        schema_overrides={"count": pl.get_index_type(), "len": pl.get_index_type()},
    )
    assert_frame_equal(q.collect().sort("g"), expected)

    q = lf.select("g", *(a.over("g") for a in aggs))
    plan = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert "in-memory-map" not in plan
    expected = expected.join(lf.select("g").collect(), on="g", how="right")
    assert_frame_equal(q.collect(), expected.select(q.collect_schema().names()))


def test_streaming_group_by_n_unique_of_explode() -> None:
    lf = pl.LazyFrame(
        {
            "g": [1, 3, 1, 2, 3, 1, 2, 3, 1, 3],
            "x": [[1, 2], [3, None], None, [], [4], [5, 6, 1], [], [10, 4], [9], None],
        },
        schema={"g": pl.Int64, "x": pl.List(pl.Int64)},
    )
    x = pl.col("x").explode()
    q = lf.group_by("g").agg(
        x.n_unique().alias("n_unique"),
        x.drop_nulls().n_unique().alias("non_null"),
    )

    # Reduced directly, not by deduplicating (key, value) pairs in another group-by.
    plan = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert "n_unique()" in plan
    expected = pl.DataFrame(
        {"g": [1, 2, 3], "n_unique": [6, 0, 4], "non_null": [5, 0, 3]},
        schema_overrides={
            "n_unique": pl.get_index_type(),
            "non_null": pl.get_index_type(),
        },
    )
    assert_frame_equal(q.collect().sort("g"), expected)


def test_streaming_group_by_agg_of_explode_non_list() -> None:
    lf = pl.LazyFrame({"g": [1, 1, 2], "a": [1, 2, 3], "x": [[1, 2], [3], [4]]})
    q = lf.group_by("g").agg(
        pl.col("a").explode().sum().alias("sum"),
        pl.col("a").explode().n_unique().alias("n_unique"),
        pl.col("x").explode().explode().min().alias("min"),
    )
    plan = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert "in-memory-map" not in plan
    expected = pl.DataFrame(
        {"g": [1, 2], "sum": [3, 3], "n_unique": [2, 1], "min": [1, 4]},
        schema_overrides={"n_unique": pl.get_index_type()},
    )
    assert_frame_equal(q.collect().sort("g"), expected)
