from __future__ import annotations

import io
import math

import hypothesis.strategies as st
import pytest
from hypothesis import given

import polars as pl
from polars.testing.asserts.frame import assert_frame_equal


def test_rle() -> None:
    values = [1, 1, 2, 1, None, 1, 3, 3]
    lf = pl.LazyFrame({"a": values})

    expected = pl.LazyFrame(
        {"len": [2, 1, 1, 1, 1, 2], "value": [1, 2, 1, None, 1, 3]},
        schema_overrides={"len": pl.get_index_type()},
    )

    result_expr = lf.select(pl.col("a").rle()).unnest("a")
    assert_frame_equal(result_expr, expected)

    result_series = lf.collect().to_series().rle().struct.unnest()
    assert_frame_equal(result_series, expected.collect())


def test_rle_id() -> None:
    values = [1, 1, 2, 1, None, 1, 3, 3]
    lf = pl.LazyFrame({"a": values})

    expected = pl.LazyFrame(
        {"a": [0, 0, 1, 2, 3, 4, 5, 5]}, schema={"a": pl.get_index_type()}
    )

    result_expr = lf.select(pl.col("a").rle_id())
    assert_frame_equal(result_expr, expected)

    result_series = lf.collect().to_series().rle_id()
    assert_frame_equal(result_series.to_frame(), expected.collect())


@pytest.mark.parametrize("fmt", ["parquet", "ipc"])
def test_rle_sink(fmt: str) -> None:
    lf = pl.LazyFrame({"a": [1, 1, 2, 2, 2, 3]}).select(pl.col("a").rle())
    buf = io.BytesIO()
    getattr(lf, f"sink_{fmt}")(buf)
    buf.seek(0)
    assert_frame_equal(getattr(pl, f"read_{fmt}")(buf), lf.collect())


def test_empty_rle_21787() -> None:
    assert pl.Series("a", [], pl.Int64).rle().is_empty()
    assert pl.Series("a", [], pl.Int64).rle_id().is_empty()


@given(
    runs=st.lists(
        st.tuples(st.sampled_from([0.0, 1.0, math.nan, None]), st.integers(1, 20)),
        max_size=30,
    ),
    chunk_size=st.integers(1, 64),
)
def test_rle_across_morsels_parametric(
    runs: list[tuple[float | None, int]], chunk_size: int
) -> None:
    def is_same(a: float | None, b: float | None) -> bool:
        return a == b or (
            a is not None and b is not None and math.isnan(a) and math.isnan(b)
        )

    values = [v for v, n in runs for _ in range(n)]
    lengths: list[int] = []
    run_values: list[float | None] = []
    ids: list[int] = []
    for i, v in enumerate(values):
        if i > 0 and is_same(values[i - 1], v):
            lengths[-1] += 1
        else:
            lengths.append(1)
            run_values.append(v)
        ids.append(len(lengths) - 1)

    expected_rle = pl.DataFrame(
        {"len": lengths, "value": run_values},
        schema={"len": pl.get_index_type(), "value": pl.Float64},
    )
    expected_rle_id = pl.DataFrame({"a": ids}, schema={"a": pl.get_index_type()})

    lf = pl.LazyFrame({"a": values}, schema={"a": pl.Float64})
    with pl.Config(streaming_chunk_size=chunk_size):
        assert_frame_equal(
            lf.select(pl.col("a").rle()).unnest("a").collect(), expected_rle
        )
        assert_frame_equal(lf.select(pl.col("a").rle_id()).collect(), expected_rle_id)


def test_rle_multichunk_morsels() -> None:
    n = 100
    df = pl.concat([pl.DataFrame({"a": [i, i]}) for i in range(n)], rechunk=False)

    expected = pl.DataFrame(
        {"len": [2] * n, "value": list(range(n))},
        schema_overrides={"len": pl.get_index_type()},
    )
    assert_frame_equal(
        df.lazy().select(pl.col("a").rle()).unnest("a").collect(), expected
    )
