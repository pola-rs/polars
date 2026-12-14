from __future__ import annotations

import os
import subprocess
import sys
import time
from datetime import date
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import polars as pl
from polars.exceptions import PolarsInefficientMapWarning
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from polars._typing import EngineType, JoinStrategy, PolarsIntegerType
    from tests.conftest import PlMonkeyPatch


def test_streaming_categoricals_5921() -> None:
    out_lazy = (
        pl.DataFrame({"X": ["a", "a", "a", "b", "b"], "Y": [2, 2, 2, 1, 1]})
        .lazy()
        .with_columns(pl.col("X").cast(pl.Categorical))
        .group_by("X")
        .agg(pl.col("Y").min())
        .sort("Y", descending=True)
        .collect(engine="streaming")
    )

    out_eager = (
        pl.DataFrame({"X": ["a", "a", "a", "b", "b"], "Y": [2, 2, 2, 1, 1]})
        .with_columns(pl.col("X").cast(pl.Categorical))
        .group_by("X")
        .agg(pl.col("Y").min())
        .sort("Y", descending=True)
    )

    for out in [out_eager, out_lazy]:
        assert out.dtypes == [pl.Categorical, pl.Int64]
        assert out.to_dict(as_series=False) == {"X": ["a", "b"], "Y": [2, 1]}


def test_streaming_block_on_literals_6054() -> None:
    df = pl.DataFrame({"col_1": [0] * 5 + [1] * 5})
    s = pl.Series("col_2", list(range(10)))

    assert df.lazy().with_columns(s).group_by("col_1").agg(pl.all().first()).collect(
        engine="streaming"
    ).sort("col_1").to_dict(as_series=False) == {"col_1": [0, 1], "col_2": [0, 5]}


@pytest.mark.may_fail_cloud  # reason: non-pure map_batches
def test_streaming_streamable_functions(
    plmonkeypatch: PlMonkeyPatch, capfd: Any
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1")
    calls = 0

    def func(df: pl.DataFrame) -> pl.DataFrame:
        nonlocal calls
        calls += 1
        return df.with_columns(pl.col("a").alias("b"))

    assert (
        pl.DataFrame({"a": list(range(100))})
        .lazy()
        .map_batches(
            function=func,
            schema={"a": pl.Int64, "b": pl.Int64},
            streamable=True,
        )
    ).collect(engine="streaming").to_dict(as_series=False) == {
        "a": list(range(100)),
        "b": list(range(100)),
    }

    assert calls > 1


@pytest.mark.slow
@pytest.mark.may_fail_cloud  # reason: timing
def test_cross_join_stack() -> None:
    a = pl.Series(np.arange(100_000)).to_frame().lazy()
    t0 = time.time()
    assert a.join(a, how="cross").head().collect(engine="streaming").shape == (5, 2)
    t1 = time.time()
    assert (t1 - t0) < 0.5


def test_streaming_literal_expansion() -> None:
    df = pl.DataFrame(
        {
            "y": ["a", "b"],
            "z": [1, 2],
        }
    )

    q = df.lazy().select(
        x=pl.lit("constant"),
        y=pl.col("y"),
        z=pl.col("z"),
    )

    assert q.collect(engine="streaming").to_dict(as_series=False) == {
        "x": ["constant", "constant"],
        "y": ["a", "b"],
        "z": [1, 2],
    }
    assert q.group_by(["x", "y"]).agg(pl.mean("z")).sort("y").collect(
        engine="streaming"
    ).to_dict(as_series=False) == {
        "x": ["constant", "constant"],
        "y": ["a", "b"],
        "z": [1.0, 2.0],
    }
    assert q.group_by(["x"]).agg(pl.mean("z")).collect().to_dict(as_series=False) == {
        "x": ["constant"],
        "z": [1.5],
    }


def test_streaming_apply(plmonkeypatch: PlMonkeyPatch, capfd: Any) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    q = pl.DataFrame({"a": [1, 2]}).lazy()
    with pytest.warns(
        PolarsInefficientMapWarning,
        match="with this one instead",
    ):
        (
            q.select(
                pl.col("a").map_elements(lambda x: x * 2, return_dtype=pl.Int64)
            ).collect(engine="streaming")
        )


def test_streaming_sortedness_propagation_9494() -> None:
    assert (
        pl.DataFrame(
            {
                "when": [date(2023, 5, 10), date(2023, 5, 20), date(2023, 6, 10)],
                "what": [1, 2, 3],
            }
        )
        .lazy()
        .sort("when")
        .group_by_dynamic("when", every="1mo")
        .agg(pl.col("what").sum())
        .collect(engine="streaming")
    ).to_dict(as_series=False) == {
        "when": [date(2023, 5, 1), date(2023, 6, 1)],
        "what": [3, 3],
    }


@pytest.mark.write_disk
@pytest.mark.slow
def test_streaming_generic_left_and_inner_join_from_disk(tmp_path: Path) -> None:
    morsel_size = os.environ.get("POLARS_IDEAL_MORSEL_SIZE")
    if morsel_size is not None and int(morsel_size) < 1000:
        pytest.skip("test is too slow for small morsel sizes")

    tmp_path.mkdir(exist_ok=True)
    p0 = tmp_path / "df0.parquet"
    p1 = tmp_path / "df1.parquet"
    # by loading from disk, we get different chunks
    n = 200_000
    k = 100

    d0: dict[str, np.ndarray[Any, Any]] = {
        f"x{i}": np.random.random(n) for i in range(k)
    }
    d0.update({"id": np.arange(n)})

    df0 = pl.DataFrame(d0)
    df1 = df0.clone().select(pl.all().shuffle(111))

    df0.write_parquet(p0)
    df1.write_parquet(p1)

    lf0 = pl.scan_parquet(p0)
    lf1 = pl.scan_parquet(p1).select(pl.all().name.suffix("_r"))

    join_strategies: list[JoinStrategy] = ["left", "inner"]
    for how in join_strategies:
        assert_frame_equal(
            lf0.join(lf1, left_on="id", right_on="id_r", how=how).collect(
                engine="streaming"
            ),
            lf0.join(lf1, left_on="id", right_on="id_r", how=how).collect(
                engine="in-memory"
            ),
            check_row_order=False,
        )


def test_streaming_9776() -> None:
    df = pl.DataFrame({"col_1": ["a"] * 1000, "ID": [None] + ["a"] * 999})
    ordered = (
        df.group_by("col_1", "ID", maintain_order=True)
        .len()
        .filter(pl.col("col_1") == "a")
    )
    unordered = (
        df.group_by("col_1", "ID", maintain_order=False)
        .len()
        .filter(pl.col("col_1") == "a")
    )
    expected = [("a", None, 1), ("a", "a", 999)]
    assert ordered.rows() == expected
    assert unordered.sort(["col_1", "ID"]).rows() == expected


@pytest.mark.write_disk
def test_stream_empty_file(tmp_path: Path) -> None:
    p = tmp_path / "in.parquet"
    schema = {
        "KLN_NR": pl.String,
    }

    df = pl.DataFrame(
        {
            "KLN_NR": [],
        },
        schema=schema,
    )
    df.write_parquet(p)
    assert pl.scan_parquet(p).collect(engine="streaming").schema == schema


def test_streaming_empty_df() -> None:
    df = pl.DataFrame(
        [
            pl.Series("a", ["a", "b", "c", "b", "a", "a"], dtype=pl.Categorical()),
            pl.Series("b", ["b", "c", "c", "b", "a", "c"], dtype=pl.Categorical()),
        ]
    )

    result = (
        df.lazy()
        .join(df.lazy(), on="a", how="inner")
        .filter(False)
        .collect(engine="streaming")
    )

    assert result.to_dict(as_series=False) == {"a": [], "b": [], "b_right": []}


def test_streaming_duplicate_cols_5537() -> None:
    assert pl.DataFrame({"a": [1, 2, 3], "b": [1, 2, 3]}).lazy().with_columns(
        (pl.col("a") * 2).alias("foo"), (pl.col("a") * 3)
    ).collect(engine="streaming").to_dict(as_series=False) == {
        "a": [3, 6, 9],
        "b": [1, 2, 3],
        "foo": [2, 4, 6],
    }


def test_null_sum_streaming_10455() -> None:
    df = pl.DataFrame(
        {
            "x": [1] * 10,
            "y": [None] * 10,
        },
        schema={"x": pl.Int64, "y": pl.Float32},
    )
    result = df.lazy().group_by("x").sum().collect(engine="streaming")
    expected = {"x": [1], "y": [0.0]}
    assert result.to_dict(as_series=False) == expected


def test_boolean_agg_schema() -> None:
    df = pl.DataFrame(
        {
            "x": [1, 1, 1],
            "y": [False, True, False],
        }
    ).lazy()

    agg_df = df.group_by("x").agg(pl.col("y").max().alias("max_y"))

    for streaming in [True, False]:
        assert (
            agg_df.collect(engine="streaming" if streaming else "in-memory").schema
            == agg_df.collect_schema()
            == {"x": pl.Int64, "max_y": pl.Boolean}
        )


@pytest.mark.write_disk
def test_streaming_with_hconcat(tmp_path: Path) -> None:
    df1 = pl.DataFrame(
        {
            "id": [0, 0, 1, 1, 2, 2],
            "x": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )
    df1.write_parquet(tmp_path / "df1.parquet")

    df2 = pl.DataFrame(
        {
            "y": [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
        }
    )
    df2.write_parquet(tmp_path / "df2.parquet")

    lf1 = pl.scan_parquet(tmp_path / "df1.parquet")
    lf2 = pl.scan_parquet(tmp_path / "df2.parquet")
    query = (
        pl.concat([lf1, lf2], how="horizontal")
        .group_by("id")
        .agg(pl.all().mean())
        .sort(pl.col("id"))
    )

    result = query.collect(engine="streaming")

    expected = pl.DataFrame(
        {
            "id": [0, 1, 2],
            "x": [0.5, 2.5, 4.5],
            "y": [6.5, 8.5, 10.5],
        }
    )

    assert_frame_equal(result, expected)


@pytest.mark.write_disk
def test_elementwise_identification_in_ternary_15767(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    (
        pl.LazyFrame({"a": pl.Series([1])})
        .with_columns(b=pl.col("a").is_in(pl.Series([1, 2, 3])))
        .sink_parquet(tmp_path / "1")
    )

    (
        pl.LazyFrame({"a": pl.Series([1])})
        .with_columns(
            b=pl.when(pl.col("a").is_in(pl.Series([1, 2, 3]))).then(pl.col("a"))
        )
        .sink_parquet(tmp_path / "1")
    )


def test_replace_literal_mapping_is_elementwise_30404() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3], "d": [10, 20, 30]}).select(
        b=pl.col("a").replace({1: 100}),
        c=pl.col("a").replace_strict({1: 100}, default=pl.col("d")),
    )
    plan = lf.show_graph(
        engine="streaming", plan_stage="physical", raw_output=True, show=False
    )
    assert isinstance(plan, str)
    assert "columnar-function" not in plan

    expected = pl.DataFrame({"b": [100, 2, 3], "c": [100, 20, 30]})
    assert_frame_equal(lf.collect(engine="streaming"), expected)


def test_streaming_temporal_17669() -> None:
    df = (
        pl.LazyFrame({"a": [1, 2, 3]}, schema={"a": pl.Datetime("us")})
        .with_columns(
            b=pl.col("a").dt.date(),
            c=pl.col("a").dt.time(),
        )
        .collect(engine="streaming")
    )
    assert df.schema == {
        "a": pl.Datetime("us"),
        "b": pl.Date,
        "c": pl.Time,
    }


def test_i128_sum_reduction() -> None:
    assert (
        pl.Series("a", [1, 2, 3], pl.Int128)
        .to_frame()
        .lazy()
        .sum()
        .collect(engine="streaming")
        .item()
        == 6
    )


def test_streaming_boolean_multiply_unique_24609() -> None:
    lf = pl.LazyFrame({"a": [True]}).with_columns(x=pl.col("a") * 2).unique("a")
    expected = lf.collect(engine="in-memory")
    result = lf.collect(engine="streaming")

    assert_frame_equal(result, expected, check_row_order=False)


def test_streaming_boolean_multiply_dtype_24609() -> None:
    lf = pl.LazyFrame({"a": [True]}).with_columns(x=pl.col("a") * 2)
    assert (
        lf.collect(engine="streaming").schema == lf.collect(engine="in-memory").schema
    )


def test_streaming_str_replace_scalar_pattern_26789(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_MAX_THREADS", "1")

    lf = pl.LazyFrame({"foo": ["123 bla 45 asd", "xyz 678 910t"], "value": ["A", "B"]})
    q = lf.select([pl.col("foo").str.replace(pl.col("foo").first(), pl.col("value"))])
    out = q.collect(engine="streaming")
    assert out.to_dict(as_series=False) == {"foo": ["A", "xyz 678 910t"]}


def test_streaming_strptime_infer_datetime(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1")
    df = pl.DataFrame({"s": ["2020-01-01 00:00:00", "2021-06-15 12:30:00"]})
    result = df.lazy().select(pl.col("s").str.to_datetime()).collect(engine="streaming")
    expected = df.lazy().select(pl.col("s").str.to_datetime()).collect()
    assert_frame_equal(result, expected)


def test_streaming_strptime_infer_date(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1")
    df = pl.DataFrame({"s": ["2020-01-01", "2021-06-15", "2022-12-31"]})
    result = df.lazy().select(pl.col("s").str.to_date()).collect(engine="streaming")
    expected = df.lazy().select(pl.col("s").str.to_date()).collect()
    assert_frame_equal(result, expected)


def test_streaming_strptime_infer_all_null() -> None:
    df = pl.DataFrame({"s": pl.Series([None, None, None], dtype=pl.String)})
    result = df.lazy().select(pl.col("s").str.to_date()).collect(engine="streaming")
    assert result["s"].is_null().all()
    assert result["s"].dtype == pl.Date


def test_streaming_strptime_infer_leading_nulls(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "1")
    df = pl.DataFrame({"s": [None, None, "2020-01-01", "2021-06-15"]})
    result = df.lazy().select(pl.col("s").str.to_date()).collect(engine="streaming")
    expected = df.lazy().select(pl.col("s").str.to_date()).collect()
    assert_frame_equal(result, expected)


def test_streaming_hconcat_strict_27372() -> None:
    data = pl.LazyFrame({"ct": [1, 2, 3]}, schema={"ct": pl.UInt8})
    lf = pl.concat(
        [
            data.select(
                x=pl.col.ct
                ^ pl.lit(pl.Series("LUT", [[0]], pl.List(pl.UInt8))).list.get(0)
            ),
            data,
        ],
        how="horizontal",
    )

    result = lf.collect(engine="streaming")
    expected = lf.collect(engine="in-memory")
    assert_frame_equal(result, expected)


def test_log_metrics_reports_query_io_time(
    plmonkeypatch: PlMonkeyPatch, capfd: Any
) -> None:
    plmonkeypatch.setenv("POLARS_LOG_METRICS", "1")
    capfd.readouterr()
    pl.LazyFrame({"a": [1, 2, 3]}).select(pl.col("a").sum()).collect(engine="streaming")
    err = capfd.readouterr().err

    [header] = (
        line for line in err.splitlines() if line.startswith("Streaming query took")
    )
    assert f" CPU on {pl.thread_pool_size()} threads, " in header
    assert " IO active: " in header
    assert " rx, " in header
    assert " tx), detailed breakdown:" in header


@pytest.mark.parametrize("dtype", [pl.Int64, pl.UInt64, pl.Int128, pl.Int32])
@pytest.mark.parametrize(
    ("length", "height"),
    [(pl.len(), 4), (pl.col("a").count(), 3)],
    ids=["len", "count"],
)
def test_streaming_int_range_over_length(
    dtype: PolarsIntegerType, length: pl.Expr, height: int
) -> None:
    q = pl.LazyFrame({"a": [1, None, 3, 4]}).select(
        pl.int_range(0, length, dtype=dtype)
    )
    plan = q.show_graph(
        engine="streaming", plan_stage="physical", raw_output=True, show=False
    )
    assert isinstance(plan, str)
    # A strict cast of the length to a narrower dtype fails on one more row than a
    # cast of the row index would, so that one keeps evaluating `int_range`.
    is_row_index = dtype != pl.Int32
    assert ("with-row-index" in plan) == is_row_index
    assert ("int-range" in plan) != is_row_index

    expected = pl.DataFrame({"literal": range(height)}, schema={"literal": dtype})
    assert_frame_equal(q.collect(), expected)


@pytest.mark.slow
def test_streaming_error_does_not_panic_on_teardown(tmp_path: Path, capfd: Any) -> None:
    # Leaving the task scope at the first error used to cancel a task while a
    # sibling was joining it: "joined on cancelled task", printed by the panic
    # hook (caught, the right error was still raised).
    path = tmp_path / "bad.csv"
    path.write_text("a\n" + "1\n" * 200_000 + "x\n" + "1\n" * 200_000)
    lf = pl.scan_csv(path, schema={"a": pl.Int64}).select(pl.col("a").sum())
    for _ in range(50):
        with pytest.raises(pl.exceptions.PolarsError):
            lf.collect(engine="streaming")
    assert "panicked" not in capfd.readouterr().err


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_streaming_row_index_overflow_is_an_error(engine: EngineType) -> None:
    # panicked in the streaming engine; the in-memory engine raised
    offset = 2**32 - 2 if pl.get_index_type() == pl.UInt32 else 2**64 - 2
    lf = pl.LazyFrame({"a": [1, 2, 3]}).with_row_index(offset=offset)
    with pytest.raises(pl.exceptions.ComputeError, match="overflows"):
        lf.collect(engine=engine)


@pytest.mark.parametrize(
    "build",
    [
        lambda lf: lf.with_row_index().drop("a"),
        lambda lf: lf.with_row_index().drop("c"),
        lambda lf: lf.with_row_index().drop("index"),
        lambda lf: lf.with_row_index().select("index", "c"),
        lambda lf: lf.with_row_index().select("c", "index"),
        lambda lf: lf.with_row_index("i", 5).select("b", "i").slice(2, 3),
        lambda lf: lf.with_row_index().drop("b").filter(pl.col("a") > 2).tail(3),
    ],
)
def test_streaming_with_row_index_then_projection(
    build: Callable[[pl.LazyFrame], pl.LazyFrame],
) -> None:
    # a projection above `with_row_index` that drops or reorders columns used to panic
    # in streaming over some sources (scan_database's resolver)
    lf = pl.LazyFrame({"a": range(10), "b": range(10, 20), "c": range(20, 30)})
    assert_frame_equal(
        build(lf).collect(engine="streaming"), build(lf).collect(engine="in-memory")
    )


def test_streaming_input_independent_fallback_skips_input() -> None:
    lf = pl.LazyFrame({"a": range(10)})
    s = pl.Series("s", range(5))
    for q in [lf.select(pl.lit(s).median()), lf.with_columns(m=pl.lit(s).median())]:
        plan = q.show_graph(raw_output=True, plan_stage="physical", engine="streaming")
        assert "in-memory-map" not in plan
    assert_frame_equal(
        lf.select(pl.lit(s).median()).collect(), pl.DataFrame({"s": [2.0]})
    )


def test_streaming_literal_repeat_lowers_to_repeat_node() -> None:
    q = pl.LazyFrame().select(pl.repeat(1, 10))
    plan = q.show_graph(raw_output=True, plan_stage="physical", engine="streaming")
    assert '[label="repeat"' in plan
    assert_frame_equal(q.collect(), pl.select(pl.repeat(1, 10, eager=True)))


@pytest.mark.slow
def test_streaming_collect_in_map_batches_threads_31405() -> None:
    script = """
import threading
from concurrent.futures import ThreadPoolExecutor

import polars as pl
from polars.testing import assert_frame_equal

a_between = threading.Event()
b_entered = threading.Event()
results = []


def nested(df):
    results.append(df.lazy().filter(pl.col("v") < 0).collect(engine="streaming"))


def udf_a(df):
    nested(df)
    a_between.set()
    b_entered.wait()
    nested(df)
    return df


def udf_b(df):
    b_entered.set()
    nested(df)
    return df


def run(udf):
    return (
        pl.LazyFrame({"v": [1.0]})
        .map_batches(udf, streamable=True)
        .collect(engine="streaming")
    )


with ThreadPoolExecutor(2) as pool:
    fut_a = pool.submit(run, udf_a)
    if not a_between.wait(timeout=10):
        fut_a.result(timeout=0)
    fut_b = pool.submit(run, udf_b)
    for fut in (fut_a, fut_b):
        assert_frame_equal(fut.result(), pl.DataFrame({"v": [1.0]}))
assert len(results) == 3
for r in results:
    assert_frame_equal(r, pl.DataFrame(schema={"v": pl.Float64}))
print("OK", end="")
"""
    out = subprocess.check_output(
        [sys.executable, "-c", script],
        env={**os.environ, "POLARS_MAX_THREADS": "1"},
        timeout=30,
    )
    assert out == b"OK"


@pytest.mark.may_fail_cloud  # reason: non-pure map_batches
def test_streaming_explode_splits_morsels(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "10")
    batch_heights: list[int] = []

    def record_height(batch: pl.DataFrame) -> pl.DataFrame:
        batch_heights.append(batch.height)
        return batch

    lists = [list(range(i % 7)) for i in range(100)] + [[], list(range(25)), []]
    lf = pl.LazyFrame({"i": range(len(lists)), "x": lists})
    q = lf.explode("x").map_batches(record_height, streamable=True)
    out = q.collect(engine="streaming")

    expected = pl.DataFrame(
        [(i, v) for i, xs in enumerate(lists) for v in xs],
        schema=["i", "x"],
        orient="row",
    )
    assert_frame_equal(out, expected)
    # Only the last row explodes to more than the ideal morsel size on its own.
    assert sorted(batch_heights)[-2] <= 10
    assert max(batch_heights) == 25
