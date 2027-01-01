from __future__ import annotations

import os
import random
import re
import subprocess
import sys
import textwrap
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import assume, given
from numpy import nan

import polars as pl
from polars._utils.convert import parse_as_duration_string
from polars.exceptions import (
    ArgumentRemovedError,
    ComputeError,
    InvalidOperationError,
    SchemaError,
)
from polars.meta.index_type import get_index_type
from polars.testing import assert_frame_equal, assert_series_equal
from polars.testing.parametric import column, dataframes, series
from polars.testing.parametric.strategies.dtype import _time_units
from tests.unit.conftest import INTEGER_DTYPES, NUMERIC_DTYPES, TEMPORAL_DTYPES

if TYPE_CHECKING:
    from collections.abc import Callable

    from hypothesis.strategies import SearchStrategy

    from polars._typing import (
        ClosedInterval,
        EngineType,
        PolarsDataType,
        QuantileMethod,
        RankMethod,
        TimeUnit,
    )
    from tests.conftest import PlMonkeyPatch


@pytest.fixture
def example_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "dt": [
                datetime(2021, 1, 1),
                datetime(2021, 1, 2),
                datetime(2021, 1, 4),
                datetime(2021, 1, 5),
                datetime(2021, 1, 7),
            ],
            "values": pl.arange(0, 5, eager=True),
        }
    )


@pytest.mark.parametrize(
    "period",
    ["1d", "2d", "3d", timedelta(days=1), timedelta(days=2), timedelta(days=3)],
)
@pytest.mark.parametrize("closed", ["left", "right", "none", "both"])
def test_rolling_kernels_and_rolling(
    example_df: pl.DataFrame, period: str | timedelta, closed: ClosedInterval
) -> None:
    out1 = example_df.set_sorted("dt").select(
        pl.col("dt"),
        # this differs from group_by aggregation because the empty window is
        # null here
        # where the sum aggregation of an empty set is 0
        pl.col("values")
        .rolling_sum_by("dt", period, closed=closed)
        .fill_null(0)
        .alias("sum"),
        pl.col("values").rolling_var_by("dt", period, closed=closed).alias("var"),
        pl.col("values").rolling_mean_by("dt", period, closed=closed).alias("mean"),
        pl.col("values").rolling_std_by("dt", period, closed=closed).alias("std"),
        pl.col("values")
        .rolling_quantile_by("dt", period, quantile=0.2, closed=closed)
        .alias("quantile"),
    )
    out2 = (
        example_df.set_sorted("dt")
        .rolling("dt", period=period, closed=closed)
        .agg(
            [
                pl.col("values").sum().alias("sum"),
                pl.col("values").var().alias("var"),
                pl.col("values").mean().alias("mean"),
                pl.col("values").std().alias("std"),
                pl.col("values").quantile(quantile=0.2).alias("quantile"),
            ]
        )
    )
    assert_frame_equal(out1, out2)


@pytest.mark.parametrize(
    "period",
    ["1d", "2d", "3d", timedelta(days=1), timedelta(days=2), timedelta(days=3)],
)
@pytest.mark.parametrize("closed", ["right", "both"])
def test_rolling_rank_kernels_and_rolling(
    example_df: pl.DataFrame, period: str | timedelta, closed: ClosedInterval
) -> None:
    out1 = example_df.set_sorted("dt").select(
        pl.col("dt"),
        pl.col("values").rolling_rank_by("dt", period, closed=closed).alias("rank"),
    )
    out2 = (
        example_df.set_sorted("dt")
        .rolling("dt", period=period, closed=closed)
        .agg([pl.col("values").rank().last().alias("rank")])
    )
    assert_frame_equal(out1, out2)


@pytest.mark.parametrize("closed", ["left", "none"])
def test_rolling_rank_needs_closed_right(
    example_df: pl.DataFrame, closed: ClosedInterval
) -> None:
    pat = r"`rolling_rank_by` window needs to be closed on the right side \(i.e., `closed` must be `right` or `both`\)"
    with pytest.raises(InvalidOperationError, match=pat):
        example_df.set_sorted("dt").select(
            pl.col("values").rolling_rank_by("dt", "2d", closed=closed).alias("rank"),
        )


@pytest.mark.parametrize(
    ("offset", "closed", "expected_values"),
    [
        pytest.param(
            "-1d",
            "left",
            [[1], [1, 2], [2, 3], [3, 4]],
            id="partial lookbehind, left",
        ),
        pytest.param(
            "-1d",
            "right",
            [[1, 2], [2, 3], [3, 4], [4]],
            id="partial lookbehind, right",
        ),
        pytest.param(
            "-1d",
            "both",
            [[1, 2], [1, 2, 3], [2, 3, 4], [3, 4]],
            id="partial lookbehind, both",
        ),
        pytest.param(
            "-1d",
            "none",
            [[1], [2], [3], [4]],
            id="partial lookbehind, none",
        ),
        pytest.param(
            "-2d",
            "left",
            [[], [1], [1, 2], [2, 3]],
            id="full lookbehind, left",
        ),
        pytest.param(
            "-3d",
            "left",
            [[], [], [1], [1, 2]],
            id="full lookbehind, offset > period, left",
        ),
        pytest.param(
            "-3d",
            "right",
            [[], [1], [1, 2], [2, 3]],
            id="full lookbehind, right",
        ),
        pytest.param(
            "-3d",
            "both",
            [[], [1], [1, 2], [1, 2, 3]],
            id="full lookbehind, both",
        ),
        pytest.param(
            "-2d",
            "none",
            [[], [1], [2], [3]],
            id="full lookbehind, none",
        ),
        pytest.param(
            "-3d",
            "none",
            [[], [], [1], [2]],
            id="full lookbehind, offset > period, none",
        ),
    ],
)
def test_rolling_negative_offset(
    offset: str, closed: ClosedInterval, expected_values: list[list[int]]
) -> None:
    df = pl.DataFrame(
        {
            "ts": pl.datetime_range(
                datetime(2021, 1, 1), datetime(2021, 1, 4), "1d", eager=True
            ),
            "value": [1, 2, 3, 4],
        }
    )
    result = df.rolling("ts", period="2d", offset=offset, closed=closed).agg(
        pl.col("value")
    )
    expected = pl.DataFrame(
        {
            "ts": pl.datetime_range(
                datetime(2021, 1, 1), datetime(2021, 1, 4), "1d", eager=True
            ),
            "value": expected_values,
        }
    )
    assert_frame_equal(result, expected)


def test_rolling_skew() -> None:
    s = pl.Series([1, 2, 3, 3, 2, 10, 8])
    assert s.rolling_skew(window_size=4, bias=True).to_list() == pytest.approx(
        [
            None,
            None,
            None,
            -0.49338220021815865,
            0.0,
            1.097025449363867,
            0.09770939201338157,
        ]
    )

    assert s.rolling_skew(window_size=4, bias=False).to_list() == pytest.approx(
        [
            None,
            None,
            None,
            -0.8545630383279711,
            0.0,
            1.9001038154942962,
            0.16923763134384154,
        ]
    )


def test_rolling_kurtosis() -> None:
    s = pl.Series([1, 2, 3, 3, 2, 10, 8])
    assert s.rolling_kurtosis(window_size=4, bias=True).to_list() == pytest.approx(
        [
            None,
            None,
            None,
            -1.371900826446281,
            -1.9999999999999991,
            -0.7055324211778693,
            -1.7878967572797346,
        ]
    )
    assert s.rolling_kurtosis(
        window_size=4, bias=True, fisher=False
    ).to_list() == pytest.approx(
        [
            None,
            None,
            None,
            1.628099173553719,
            1.0000000000000009,
            2.2944675788221307,
            1.2121032427202654,
        ]
    )


@pytest.mark.parametrize("rolling_fn", ["rolling_skew", "rolling_kurtosis"])
def test_rolling_skew_kurtosis_empty_28515(rolling_fn: str) -> None:
    result = getattr(pl.Series("x", [], dtype=pl.Int32), rolling_fn)(window_size=3)
    assert_series_equal(result, pl.Series("x", [], dtype=pl.Float64))


@pytest.mark.parametrize("time_zone", [None, "America/Chicago"])
@pytest.mark.parametrize(
    ("rolling_fn", "expected_values", "expected_dtype"),
    [
        ("rolling_mean_by", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], pl.Float64),
        ("rolling_sum_by", [1, 2, 3, 4, 5, 6], pl.Int64),
        ("rolling_min_by", [1, 2, 3, 4, 5, 6], pl.Int64),
        ("rolling_max_by", [1, 2, 3, 4, 5, 6], pl.Int64),
        ("rolling_std_by", [None, None, None, None, None, None], pl.Float64),
        ("rolling_var_by", [None, None, None, None, None, None], pl.Float64),
        ("rolling_rank_by", [1.0, 1.0, 1.0, 1.0, 1.0, 1.0], pl.Float64),
    ],
)
def test_rolling_crossing_dst(
    time_zone: str | None,
    rolling_fn: str,
    expected_values: list[int | float | None],
    expected_dtype: PolarsDataType,
) -> None:
    ts = pl.datetime_range(
        datetime(2021, 11, 5), datetime(2021, 11, 10), "1d", time_zone="UTC", eager=True
    ).dt.replace_time_zone(time_zone)
    df = pl.DataFrame({"ts": ts, "value": [1, 2, 3, 4, 5, 6]})

    result = df.with_columns(
        getattr(pl.col("value"), rolling_fn)(by="ts", window_size="1d", closed="right")
    )

    expected = pl.DataFrame(
        {"ts": ts, "value": expected_values}, schema_overrides={"value": expected_dtype}
    )
    assert_frame_equal(result, expected)


def test_rolling_by_invalid() -> None:
    df = pl.DataFrame(
        {"a": [1, 2, 3], "b": [4, 5, 6]}, schema_overrides={"a": pl.Int16}
    ).sort("a")
    msg = "unsupported data type: i16 for temporal/index column, expected UInt64, UInt32, Int64, Int32, Datetime, Date, Duration, or Time"
    with pytest.raises(InvalidOperationError, match=msg):
        df.select(pl.col("b").rolling_min_by("a", "2i"))
    df = pl.DataFrame({"a": [1, 2, 3], "b": [date(2020, 1, 1)] * 3}).sort("b")
    msg = "`window_size` duration may not be a parsed integer"
    with pytest.raises(InvalidOperationError, match=msg):
        df.select(pl.col("a").rolling_min_by("b", "2i"))


def test_rolling_infinity() -> None:
    s = pl.Series("col", ["-inf", "5", "5"]).cast(pl.Float64)
    s = s.rolling_mean(2)
    expected = pl.Series("col", [None, "-inf", "5"]).cast(pl.Float64)
    assert_series_equal(s, expected)


def test_rolling_by_non_temporal_window_size() -> None:
    df = pl.DataFrame(
        {"a": [4, 5, 6], "b": [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)]}
    ).sort("a", "b")
    msg = "`window_size` duration may not be a parsed integer"
    with pytest.raises(InvalidOperationError, match=msg):
        df.with_columns(pl.col("a").rolling_sum_by("b", "2i", closed="left"))


@pytest.mark.parametrize(
    "dtype",
    [
        pl.UInt8,
        pl.Int64,
        pl.Float32,
        pl.Float64,
        pl.Time,
        pl.Date,
        pl.Datetime("ms"),
        pl.Datetime("us"),
        pl.Datetime("ns"),
        pl.Datetime("ns", "Asia/Kathmandu"),
        pl.Duration("ms"),
        pl.Duration("us"),
        pl.Duration("ns"),
    ],
)
def test_rolling_extrema(dtype: PolarsDataType) -> None:
    # sorted data and nulls flags trigger different kernels
    df = (
        pl.DataFrame(
            {
                "col1": pl.int_range(0, 7, eager=True),
                "col2": pl.int_range(0, 7, eager=True).reverse(),
            }
        )
        .with_columns(
            pl.when(pl.int_range(0, pl.len(), eager=False) < 2)
            .then(None)
            .otherwise(pl.all())
            .name.keep()
            .name.suffix("_nulls")
        )
        .cast(dtype)
    )

    expected = {
        "col1": [None, None, 0, 1, 2, 3, 4],
        "col2": [None, None, 4, 3, 2, 1, 0],
        "col1_nulls": [None, None, None, None, 2, 3, 4],
        "col2_nulls": [None, None, None, None, 2, 1, 0],
    }
    result = df.select([pl.all().rolling_min(3)])
    assert result.to_dict(as_series=False) == {
        k: pl.Series(v, dtype=dtype).to_list() for k, v in expected.items()
    }

    expected = {
        "col1": [None, None, 2, 3, 4, 5, 6],
        "col2": [None, None, 6, 5, 4, 3, 2],
        "col1_nulls": [None, None, None, None, 4, 5, 6],
        "col2_nulls": [None, None, None, None, 4, 3, 2],
    }
    result = df.select([pl.all().rolling_max(3)])
    assert result.to_dict(as_series=False) == {
        k: pl.Series(v, dtype=dtype).to_list() for k, v in expected.items()
    }

    # shuffled data triggers other kernels
    df = df.select([pl.all().shuffle(seed=0)])
    expected = {
        "col1": [None, None, 0, 0, 4, 1, 1],
        "col2": [None, None, 1, 1, 0, 0, 0],
        "col1_nulls": [None, None, None, None, 4, None, None],
        "col2_nulls": [None, None, None, None, 0, None, None],
    }
    result = df.select([pl.all().rolling_min(3)])
    assert result.to_dict(as_series=False) == {
        k: pl.Series(v, dtype=dtype).to_list() for k, v in expected.items()
    }
    result = df.select([pl.all().rolling_max(3)])

    expected = {
        "col1": [None, None, 5, 5, 6, 6, 6],
        "col2": [None, None, 6, 6, 2, 5, 5],
        "col1_nulls": [None, None, None, None, 6, None, None],
        "col2_nulls": [None, None, None, None, 2, None, None],
    }
    assert result.to_dict(as_series=False) == {
        k: pl.Series(v, dtype=dtype).to_list() for k, v in expected.items()
    }


def _rolling_extrema_naive(
    values: list[float | None], window_size: int, center: bool
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Per-index windowed min, max and non-null count.

    A row is null when its count is below ``max(min_samples, 1)``, which makes
    these three cover any ``min_samples`` and operation of one window/center.
    """
    n = len(values)
    # A wider window only sees out-of-range pads, which the sentinel fill and
    # the count both already ignore.
    limit = 2 * n if center else n
    w = min(window_size, limit)
    if not w:
        return {"min": np.zeros(n), "max": np.zeros(n)}, np.zeros(n)
    left, right = (w // 2, w - 1 - w // 2) if center else (w - 1, 0)
    is_null = np.fromiter((v is None for v in values), dtype=bool, count=n)
    nums = np.array(values, dtype=np.float64)
    cum = np.concatenate([[0], np.cumsum(~is_null)])
    edge = np.arange(n) - left
    counts = cum[np.minimum(edge + w, n)] - cum[np.maximum(edge, 0)]
    # Nulls and pads become +-inf sentinels that never win the reduction.
    lo, hi = (np.where(is_null, x, nums) for x in (np.inf, -np.inf))
    if w == limit:
        # The window covers each row's whole prefix, or the whole series, so the
        # extremes are a prefix scan that is then flattened for the centered case.
        scan = {"min": np.minimum.accumulate(lo), "max": np.maximum.accumulate(hi)}
        return (
            {k: np.full(n, v[-1]) for k, v in scan.items()} if center else scan
        ), counts

    def windows(a: np.ndarray, fill: float) -> np.ndarray:
        padded = np.concatenate([np.full(left, fill), a, np.full(right, fill)])
        return np.lib.stride_tricks.sliding_window_view(padded, w)

    return {
        "min": windows(lo, np.inf).min(axis=1),
        "max": windows(hi, -np.inf).max(axis=1),
    }, counts


@pytest.mark.slow
@pytest.mark.parametrize(
    ("length", "stride", "invert", "with_nan"),
    [
        (length, stride, invert, with_nan)
        # Sample representative lengths near window and bitmap word boundaries.
        for length in (0, 1, 2, 3, 9, 63, 64, 65, 130, 513)
        # Minimum length at which each stride adds a distinct null mask.
        for stride, min_length in ((0, 0), (1024, 2), (67, 68))
        # NaN variant runs with the mask that leaves the NaN un-nulled.
        for invert, with_nan in ((False, False), (True, False), (stride == 0, True))
        # NaN only where it survives masking and truncation; the all-null mask
        # only needs the empty and single-element series, as its output is null
        # at every index whatever the length.
        if length >= min_length
        and (length > 0 or not invert)
        and (not with_nan or length in (130, 513))
        and (stride or invert or length in (0, 1))
    ],
)
def test_rolling_extrema_matches_naive(
    invert: bool, with_nan: bool, stride: int, length: int
) -> None:
    values: list[float | None] = [float((i * 17) % 23 - 11) for i in range(513)]
    values[79], values[101] = float("inf"), -float("inf")
    if with_nan:
        values[17] = float("nan")
    values = values[:length]
    for i in range(length):
        if (stride == 0 or i % stride == 0) != invert:
            values[i] = None

    # Same series at different memory offsets; the offset is rotated over
    # the window sizes instead of crossed with every combination.
    slices = [
        pl.Series([0.0] * offset + values + [0.0] * 64).slice(offset, length)
        for offset in (*range(9), 63, 65)
    ]
    window_sizes = sorted(
        {0, 1, 2, 3, 9, 100, 130, 131, 385, 1024, 2**64 - 1}
        | {n + d for n in (64, 128, 192, 256) for d in (-1, 0, 1)}
    )
    null_literal = pl.Series([None], dtype=pl.Float64)
    for window_idx, window_size in enumerate(window_sizes):
        # One select and one comparison per window: the alias carries the
        # parameters, so every (center, min_samples, operation) is a column.
        exprs: list[pl.Expr] = []
        expected: dict[str, pl.Series] = {}
        for center in (False, True):
            windowed, counts = _rolling_extrema_naive(values, window_size, center)
            for min_samples in sorted(
                {min(p, window_size) for p in (0, 1, 2, window_size // 2, window_size)}
            ):
                # An empty window is null for any min_samples.
                valid = pl.Series(counts >= max(min_samples, 1))
                for op, result in windowed.items():
                    alias = f"w{window_size}-{op}-c{center}-p{min_samples}"
                    exprs.append(
                        getattr(pl.col(""), f"rolling_{op}")(
                            window_size, min_samples=min_samples, center=center
                        ).alias(alias)
                    )
                    expected[alias] = pl.Series(result).zip_with(valid, null_literal)
        frame = slices[(window_idx + length) % len(slices)]
        assert_frame_equal(frame.to_frame().select(exprs), pl.DataFrame(expected))


def test_rolling_extrema_edge_cases() -> None:
    s = pl.Series("a", [None, 1.0, 5.0])
    assert_series_equal(s.rolling_min(1), s)
    assert_series_equal(s.rolling_max(1), s)
    # A window of one is the element itself, centered or not.
    assert_series_equal(s.rolling_min(1, center=True), s)
    # A window of zero covers nothing: the output is all null.
    assert_series_equal(
        s.rolling_min(0, min_samples=0), pl.Series("a", [None] * 3, dtype=s.dtype)
    )

    for center, min_values, max_values in (
        (False, [None, 1.0, 1.0], [None, 1.0, 5.0]),
        (True, [1.0, 1.0, 1.0], [5.0, 5.0, 5.0]),
    ):
        result = s.to_frame().select(
            pl.col("a")
            .rolling_min(2**64 - 1, min_samples=1, center=center)
            .alias("min"),
            pl.col("a")
            .rolling_max(2**64 - 1, min_samples=1, center=center)
            .alias("max"),
        )
        assert_frame_equal(result, pl.DataFrame({"min": min_values, "max": max_values}))

    sliced = pl.Series("a", [9.9, None, 1.0, 5.0, None, 3.0, 4.0]).slice(1)
    assert_series_equal(
        sliced.rolling_min(2, min_samples=1),
        pl.Series("a", [None, 1.0, 1.0, 5.0, 3.0, 3.0]),
    )

    u8 = pl.Series("a", [255, 0, 1, 200, 50], dtype=pl.UInt8)
    result = u8.to_frame().select(
        pl.col("a").rolling_min(9, min_samples=1).alias("min"),
        pl.col("a").rolling_max(9, min_samples=1).alias("max"),
    )
    expected = pl.DataFrame(
        {
            "min": pl.Series([255, 0, 0, 0, 0], dtype=pl.UInt8),
            "max": pl.Series([255] * 5, dtype=pl.UInt8),
        }
    )
    assert_frame_equal(result, expected)

    assert_series_equal(
        pl.Series([None, None, 3.0]).rolling_min(2, min_samples=0),
        pl.Series([None, None, 3.0]),
    )


@pytest.mark.parametrize(
    "dtype",
    [
        pl.UInt8,
        pl.Int64,
        pl.Float32,
        pl.Float64,
        pl.Time,
        pl.Date,
        pl.Datetime("ms"),
        pl.Datetime("us"),
        pl.Datetime("ns"),
        pl.Datetime("ns", "Asia/Kathmandu"),
        pl.Duration("ms"),
        pl.Duration("us"),
        pl.Duration("ns"),
    ],
)
def test_rolling_group_by_extrema(dtype: PolarsDataType) -> None:
    # ensure we hit different branches so create

    df = pl.DataFrame(
        {
            "col1": pl.arange(0, 7, eager=True).reverse(),
        }
    ).with_columns(
        pl.col("col1").reverse().alias("index"),
        pl.col("col1").cast(dtype),
    )

    expected = {
        "col1_list": pl.Series(
            [
                [6],
                [6, 5],
                [6, 5, 4],
                [5, 4, 3],
                [4, 3, 2],
                [3, 2, 1],
                [2, 1, 0],
            ],
            dtype=pl.List(dtype),
        ).to_list(),
        "col1_min": pl.Series([6, 5, 4, 3, 2, 1, 0], dtype=dtype).to_list(),
        "col1_max": pl.Series([6, 6, 6, 5, 4, 3, 2], dtype=dtype).to_list(),
        "col1_first": pl.Series([6, 6, 6, 5, 4, 3, 2], dtype=dtype).to_list(),
        "col1_last": pl.Series([6, 5, 4, 3, 2, 1, 0], dtype=dtype).to_list(),
    }
    result = (
        df.rolling(
            index_column="index",
            period="3i",
        )
        .agg(
            [
                pl.col("col1").name.suffix("_list"),
                pl.col("col1").min().name.suffix("_min"),
                pl.col("col1").max().name.suffix("_max"),
                pl.col("col1").first().alias("col1_first"),
                pl.col("col1").last().alias("col1_last"),
            ]
        )
        .select(["col1_list", "col1_min", "col1_max", "col1_first", "col1_last"])
    )
    assert result.to_dict(as_series=False) == expected

    # ascending order

    df = pl.DataFrame(
        {
            "col1": pl.arange(0, 7, eager=True),
        }
    ).with_columns(
        pl.col("col1").alias("index"),
        pl.col("col1").cast(dtype),
    )

    result = (
        df.rolling(
            index_column="index",
            period="3i",
        )
        .agg(
            [
                pl.col("col1").name.suffix("_list"),
                pl.col("col1").min().name.suffix("_min"),
                pl.col("col1").max().name.suffix("_max"),
                pl.col("col1").first().alias("col1_first"),
                pl.col("col1").last().alias("col1_last"),
            ]
        )
        .select(["col1_list", "col1_min", "col1_max", "col1_first", "col1_last"])
    )
    expected = {
        "col1_list": pl.Series(
            [
                [0],
                [0, 1],
                [0, 1, 2],
                [1, 2, 3],
                [2, 3, 4],
                [3, 4, 5],
                [4, 5, 6],
            ],
            dtype=pl.List(dtype),
        ).to_list(),
        "col1_min": pl.Series([0, 0, 0, 1, 2, 3, 4], dtype=dtype).to_list(),
        "col1_max": pl.Series([0, 1, 2, 3, 4, 5, 6], dtype=dtype).to_list(),
        "col1_first": pl.Series([0, 0, 0, 1, 2, 3, 4], dtype=dtype).to_list(),
        "col1_last": pl.Series([0, 1, 2, 3, 4, 5, 6], dtype=dtype).to_list(),
    }
    assert result.to_dict(as_series=False) == expected

    # shuffled data.
    df = pl.DataFrame(
        {
            "col1": pl.arange(0, 7, eager=True).shuffle(1),
        }
    ).with_columns(
        pl.col("col1").cast(dtype),
        pl.col("col1").sort().alias("index"),
    )

    result = (
        df.rolling(
            index_column="index",
            period="3i",
        )
        .agg(
            [
                pl.col("col1").min().name.suffix("_min"),
                pl.col("col1").max().name.suffix("_max"),
                pl.col("col1").name.suffix("_list"),
            ]
        )
        .select(["col1_list", "col1_min", "col1_max"])
    )
    expected = {
        "col1_list": pl.Series(
            [
                [4],
                [4, 2],
                [4, 2, 5],
                [2, 5, 1],
                [5, 1, 6],
                [1, 6, 0],
                [6, 0, 3],
            ],
            dtype=pl.List(dtype),
        ).to_list(),
        "col1_min": pl.Series([4, 2, 2, 1, 1, 0, 0], dtype=dtype).to_list(),
        "col1_max": pl.Series([4, 4, 5, 5, 6, 6, 6], dtype=dtype).to_list(),
    }
    assert result.to_dict(as_series=False) == expected


def test_rolling_slice_pushdown() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["a", "a", "b"], "c": [1, 3, 5]}).lazy()
    df = (
        df.sort("a")
        .rolling(
            "a",
            group_by="b",
            period="2i",
        )
        .agg([(pl.col("c") - pl.col("c").shift(fill_value=0)).sum().alias("c")])
    )
    assert df.head(2).collect().to_dict(as_series=False) == {
        "b": ["a", "a"],
        "a": [1, 2],
        "c": [1, 3],
    }


def test_overlapping_groups_4628() -> None:
    df = pl.DataFrame(
        {
            "index": [1, 2, 3, 4, 5, 6],
            "val": [10, 20, 40, 70, 110, 160],
        }
    )
    assert (
        df.rolling(index_column=pl.col("index").set_sorted(), period="3i").agg(
            [
                pl.col("val").diff(n=1).alias("val.diff"),
                (pl.col("val") - pl.col("val").shift(1)).alias("val - val.shift"),
            ]
        )
    ).to_dict(as_series=False) == {
        "index": [1, 2, 3, 4, 5, 6],
        "val.diff": [
            [None],
            [None, 10],
            [None, 10, 20],
            [None, 20, 30],
            [None, 30, 40],
            [None, 40, 50],
        ],
        "val - val.shift": [
            [None],
            [None, 10],
            [None, 10, 20],
            [None, 20, 30],
            [None, 30, 40],
            [None, 40, 50],
        ],
    }


def test_rolling_skew_lagging_null_5179() -> None:
    s = pl.Series([None, 3, 4, 1, None, None, None, None, 3, None, 5, 4, 7, 2, 1, None])
    result = s.rolling_skew(3, min_samples=1).fill_nan(-1.0)
    expected = pl.Series(
        [
            None,
            -1.0,
            0.0,
            -0.3818017741606059,
            0.0,
            -1.0,
            None,
            None,
            -1.0,
            -1.0,
            0.0,
            0.0,
            0.38180177416060695,
            0.23906314692954517,
            0.6309038567106234,
            0.0,
        ]
    )
    assert_series_equal(result, expected, check_names=False)


def test_rolling_var_numerical_stability_5197() -> None:
    s = pl.Series([*[1.2] * 4, *[3.3] * 7])
    res = s.to_frame("a").with_columns(pl.col("a").rolling_var(5))[:, 0].to_list()
    assert res[4:] == pytest.approx(
        [
            0.882,
            1.3229999999999997,
            1.3229999999999997,
            0.8819999999999983,
            0.0,
            0.0,
            0.0,
        ]
    )
    assert res[:4] == [None] * 4


def test_rolling_iter() -> None:
    df = pl.DataFrame(
        {
            "date": [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 5)],
            "a": [1, 2, 2],
            "b": [4, 5, 6],
        }
    ).set_sorted("date")

    # Without 'by' argument
    result1 = [
        (name[0], data.shape)
        for name, data in df.rolling(index_column="date", period="2d")
    ]
    expected1 = [
        (date(2020, 1, 1), (1, 3)),
        (date(2020, 1, 2), (2, 3)),
        (date(2020, 1, 5), (1, 3)),
    ]
    assert result1 == expected1

    # With 'by' argument
    result2 = [
        (name, data.shape)
        for name, data in df.rolling(index_column="date", period="2d", group_by="a")
    ]
    expected2 = [
        ((1, date(2020, 1, 1)), (1, 3)),
        ((2, date(2020, 1, 2)), (1, 3)),
        ((2, date(2020, 1, 5)), (1, 3)),
    ]
    assert result2 == expected2


def test_rolling_negative_period() -> None:
    df = pl.DataFrame({"ts": [datetime(2020, 1, 1)], "value": [1]}).with_columns(
        pl.col("ts").set_sorted()
    )
    with pytest.raises(
        ComputeError, match="rolling window period should be strictly positive"
    ):
        df.rolling("ts", period="-1d", offset="-1d").agg(pl.col("value"))
    with pytest.raises(
        ComputeError, match="rolling window period should be strictly positive"
    ):
        df.lazy().rolling("ts", period="-1d", offset="-1d").agg(
            pl.col("value")
        ).collect()
    with pytest.raises(
        InvalidOperationError, match="`window_size` must be strictly positive"
    ):
        df.select(
            pl.col("value").rolling_min_by("ts", window_size="-1d", closed="left")
        )
    with pytest.raises(
        InvalidOperationError, match="`window_size` must be strictly positive"
    ):
        df.lazy().select(
            pl.col("value").rolling_min_by("ts", window_size="-1d", closed="left")
        ).collect()


def test_rolling_skew_window_offset() -> None:
    assert (pl.arange(0, 20, eager=True) ** 2).rolling_skew(20)[
        -1
    ] == 0.6612545648596286


def test_rolling_cov_corr() -> None:
    df = pl.DataFrame({"x": [3, 3, 3, 5, 8], "y": [3, 4, 4, 4, 8]})

    res = df.select(
        pl.rolling_cov("x", "y", window_size=3).alias("cov"),
        pl.rolling_corr("x", "y", window_size=3).alias("corr"),
    ).to_dict(as_series=False)
    assert res["cov"][2:] == pytest.approx([0.0, 0.0, 5.333333333333336])
    assert res["corr"][2:] == pytest.approx([nan, nan, 0.9176629354822473], nan_ok=True)
    assert res["cov"][:2] == [None] * 2
    assert res["corr"][:2] == [None] * 2


def test_rolling_cov_corr_nulls() -> None:
    df1 = pl.DataFrame(
        {"a": [1.06, 1.07, 0.93, 0.78, 0.85], "lag_a": [1.0, 1.06, 1.07, 0.93, 0.78]}
    )
    df2 = pl.DataFrame(
        {
            "a": [1.0, 1.06, 1.07, 0.93, 0.78, 0.85],
            "lag_a": [None, 1.0, 1.06, 1.07, 0.93, 0.78],
        }
    )

    val_1 = df1.select(pl.rolling_corr("a", "lag_a", window_size=10, min_samples=5))
    val_2 = df2.select(pl.rolling_corr("a", "lag_a", window_size=10, min_samples=5))

    df1_expected = pl.DataFrame({"a": [None, None, None, None, 0.62204709]})
    df2_expected = pl.DataFrame({"a": [None, None, None, None, None, 0.62204709]})

    assert_frame_equal(val_1, df1_expected, abs_tol=0.0000001)
    assert_frame_equal(val_2, df2_expected, abs_tol=0.0000001)

    val_1 = df1.select(pl.rolling_cov("a", "lag_a", window_size=10, min_samples=5))
    val_2 = df2.select(pl.rolling_cov("a", "lag_a", window_size=10, min_samples=5))

    df1_expected = pl.DataFrame({"a": [None, None, None, None, 0.009445]})
    df2_expected = pl.DataFrame({"a": [None, None, None, None, None, 0.009445]})

    assert_frame_equal(val_1, df1_expected, abs_tol=0.0000001)
    assert_frame_equal(val_2, df2_expected, abs_tol=0.0000001)


_I = np.arange(400)


@pytest.mark.parametrize(
    ("x", "y"),
    [
        # Far from zero.
        (1e8 + 1e-3 * np.sin(_I), 5e7 - 3e-3 * np.cos(_I)),
        # The level jumps from 1 to 1e7 in steps, with small variation within a step.
        (
            10.0 ** (_I // 50) + 1e-3 * np.sin(_I),
            10.0 ** (_I // 50) - 2e-3 * np.cos(_I),
        ),
    ],
)
def test_rolling_cov_corr_precision_29922(
    x: np.ndarray[Any, Any], y: np.ndarray[Any, Any]
) -> None:
    w = 20
    res = pl.DataFrame({"x": x, "y": y}).select(
        cov_xx=pl.rolling_cov("x", "x", window_size=w),
        corr_xx=pl.rolling_corr("x", "x", window_size=w),
        cov_xy=pl.rolling_cov("x", "y", window_size=w),
        corr_xy=pl.rolling_corr("x", "y", window_size=w),
    )[w - 1 :]

    # Subtracting a value of the window avoids cancellation in the reference.
    c = np.array(
        [
            np.cov(x[k - w + 1 : k + 1] - x[k], y[k - w + 1 : k + 1] - y[k])
            for k in range(w - 1, len(x))
        ]
    )
    var_x, var_y, cov_xy = c[:, 0, 0], c[:, 1, 1], c[:, 0, 1]
    scale = np.sqrt(var_x * var_y)

    assert res["cov_xx"].to_list() == pytest.approx(var_x, rel=1e-4)
    assert res["corr_xx"].to_list() == pytest.approx(np.ones(len(c)), abs=1e-6)
    assert np.all(np.abs(res["cov_xy"].to_numpy() - cov_xy) <= 1e-4 * scale)
    assert res["corr_xy"].to_list() == pytest.approx(cov_xy / scale, abs=1e-4)


def test_rolling_cov_corr_edge_cases_29922() -> None:
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "y": [1.0, 3.0, 2.0, 5.0]})

    out = df.select(
        cov_lit=pl.rolling_cov("x", pl.lit(2.0), window_size=3),
        corr_lit=pl.rolling_corr("x", pl.lit(2.0), window_size=3),
        cov_ddof2=pl.rolling_cov("x", "y", window_size=3, min_samples=1, ddof=2),
    )
    assert_frame_equal(
        out,
        pl.DataFrame(
            {
                "cov_lit": [None, None, 0.0, 0.0],
                "corr_lit": [None, None, float("nan"), float("nan")],
                "cov_ddof2": [float("nan"), float("nan"), 1.0, 2.0],
            }
        ),
    )

    out = df.cast(pl.Float16).select(cov=pl.rolling_cov("x", "y", window_size=2))
    assert_frame_equal(
        out, pl.DataFrame({"cov": [None, 1.0, -0.5, 1.5]}, schema={"cov": pl.Float16})
    )


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_rolling_empty_window_9406(time_unit: TimeUnit) -> None:
    datecol = pl.Series(
        "d",
        [datetime(2019, 1, x) for x in [16, 17, 18, 22, 23]],
        dtype=pl.Datetime(time_unit=time_unit, time_zone=None),
    ).set_sorted()
    rawdata = pl.Series("x", [1.1, 1.2, 1.3, 1.15, 1.25], dtype=pl.Float64)
    rmin = pl.Series("x", [None, 1.1, 1.1, None, 1.15], dtype=pl.Float64)
    rmax = pl.Series("x", [None, 1.1, 1.2, None, 1.15], dtype=pl.Float64)
    df = pl.DataFrame([datecol, rawdata])

    assert_frame_equal(
        pl.DataFrame([datecol, rmax]),
        df.select(
            pl.col("d"),
            pl.col("x").rolling_max_by("d", window_size="3d", closed="left"),
        ),
    )
    assert_frame_equal(
        pl.DataFrame([datecol, rmin]),
        df.select(
            pl.col("d"),
            pl.col("x").rolling_min_by("d", window_size="3d", closed="left"),
        ),
    )


def test_rolling_weighted_quantile_10031() -> None:
    assert_series_equal(
        pl.Series([1, 2]).rolling_median(window_size=2, weights=[0, 1]),
        pl.Series([None, 2.0]),
    )

    assert_series_equal(
        pl.Series([1, 2, 3, 5]).rolling_quantile(0.7, "linear", 3, [0.1, 0.3, 0.6]),
        pl.Series([None, None, 2.55, 4.1]),
    )

    assert_series_equal(
        pl.Series([1, 2, 3, 5, 8]).rolling_quantile(
            0.7, "linear", 4, [0.1, 0.2, 0, 0.3]
        ),
        pl.Series([None, None, None, 3.5, 5.5]),
    )


def test_rolling_meta_eq_10101() -> None:
    assert pl.col("A").rolling_sum(10).meta.eq(pl.col("A").rolling_sum(10)) is True


def test_rolling_aggregations_unsorted_raise_10991() -> None:
    df = pl.DataFrame(
        {
            "dt": [datetime(2020, 1, 3), datetime(2020, 1, 1), datetime(2020, 1, 2)],
            "val": [1, 2, 3],
        }
    )
    result = df.with_columns(roll=pl.col("val").rolling_sum_by("dt", "2d"))
    expected = pl.DataFrame(
        {
            "dt": [datetime(2020, 1, 3), datetime(2020, 1, 1), datetime(2020, 1, 2)],
            "val": [1, 2, 3],
            "roll": [4, 2, 5],
        }
    )
    assert_frame_equal(result, expected)
    result = (
        df.with_row_index()
        .sort("dt")
        .with_columns(roll=pl.col("val").rolling_sum_by("dt", "2d"))
        .sort("index")
        .drop("index")
    )
    assert_frame_equal(result, expected)


def test_rolling_aggregations_with_over_11225() -> None:
    start = datetime(2001, 1, 1)

    df_temporal = pl.DataFrame(
        {
            "date": [start + timedelta(days=k) for k in range(5)],
            "group": ["A"] * 2 + ["B"] * 3,
        }
    ).with_row_index()

    df_temporal = df_temporal.sort("group", "date")

    result = df_temporal.with_columns(
        rolling_row_mean=pl.col("index")
        .rolling_mean_by(
            by="date",
            window_size="2d",
            closed="left",
        )
        .over("group")
    )
    expected = pl.DataFrame(
        {
            "index": [0, 1, 2, 3, 4],
            "date": pl.datetime_range(date(2001, 1, 1), date(2001, 1, 5), eager=True),
            "group": ["A", "A", "B", "B", "B"],
            "rolling_row_mean": [None, 0.0, None, 2.0, 2.5],
        },
        schema_overrides={"index": pl.get_index_type()},
    )
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_rolling_ints(dtype: PolarsDataType) -> None:
    s = pl.Series("a", [1, 2, 3, 2, 1], dtype=dtype)
    assert_series_equal(
        s.rolling_min(2), pl.Series("a", [None, 1, 2, 2, 1], dtype=dtype)
    )
    assert_series_equal(
        s.rolling_max(2), pl.Series("a", [None, 2, 3, 3, 2], dtype=dtype)
    )
    assert_series_equal(
        s.rolling_sum(2),
        pl.Series(
            "a",
            [None, 3, 5, 5, 3],
            dtype=(
                pl.Int64 if dtype in [pl.Int8, pl.UInt8, pl.Int16, pl.UInt16] else dtype
            ),
        ),
    )
    assert_series_equal(s.rolling_mean(2), pl.Series("a", [None, 1.5, 2.5, 2.5, 1.5]))

    assert s.rolling_std(2).to_list()[1] == pytest.approx(0.7071067811865476)
    assert s.rolling_var(2).to_list()[1] == pytest.approx(0.5)
    assert s.rolling_std(2, ddof=0).to_list()[1] == pytest.approx(0.5)
    assert s.rolling_var(2, ddof=0).to_list()[1] == pytest.approx(0.25)

    assert_series_equal(
        s.rolling_median(4), pl.Series("a", [None, None, None, 2, 2], dtype=pl.Float64)
    )
    assert_series_equal(
        s.rolling_quantile(0, "nearest", 3),
        pl.Series("a", [None, None, 1, 2, 1], dtype=pl.Float64),
    )
    assert_series_equal(
        s.rolling_quantile(0, "lower", 3),
        pl.Series("a", [None, None, 1, 2, 1], dtype=pl.Float64),
    )
    assert_series_equal(
        s.rolling_quantile(0, "higher", 3),
        pl.Series("a", [None, None, 1, 2, 1], dtype=pl.Float64),
    )
    assert s.rolling_skew(4).null_count() == 3


def test_rolling_floats() -> None:
    # 3099
    # test if we maintain proper dtype
    for dt in [pl.Float32, pl.Float64]:
        result = pl.Series([1, 2, 3], dtype=dt).rolling_min(2, weights=[0.1, 0.2])
        expected = pl.Series([None, 0.1, 0.2], dtype=dt)
        assert_series_equal(result, expected)

    df = pl.DataFrame({"val": [1.0, 2.0, 3.0, np.nan, 5.0, 6.0, 7.0]})

    for e in [
        pl.col("val").rolling_min(window_size=3),
        pl.col("val").rolling_max(window_size=3),
    ]:
        out = df.with_columns(e).to_series()
        assert out.null_count() == 2
        assert np.isnan(out.to_numpy()).sum() == 5

    expected_values = [None, None, 2.0, 3.0, 5.0, 6.0, 6.0]
    assert (
        df.with_columns(pl.col("val").rolling_median(window_size=3))
        .to_series()
        .to_list()
        == expected_values
    )
    assert (
        df.with_columns(pl.col("val").rolling_quantile(0.5, window_size=3))
        .to_series()
        .to_list()
        == expected_values
    )

    nan = float("nan")
    s = pl.Series("a", [11.0, 2.0, 9.0, nan, 8.0])
    assert_series_equal(
        s.rolling_sum(3),
        pl.Series("a", [None, None, 22.0, nan, nan]),
    )


def test_rolling_std_nulls_min_samples_1_20076() -> None:
    result = pl.Series([1, 2, None, 4]).rolling_std(3, min_samples=1)
    expected = pl.Series(
        [None, 0.7071067811865476, 0.7071067811865476, 1.4142135623730951]
    )
    assert_series_equal(result, expected)


@pytest.mark.parametrize(
    ("bools", "window", "expected"),
    [
        (
            [[True, False, True]],
            2,
            [[None, 1, 1]],
        ),
        (
            [[True, False, True, True, False, False, False, True, True]],
            4,
            [[None, None, None, 3, 2, 2, 1, 1, 2]],
        ),
    ],
)
def test_rolling_eval_boolean_list(
    bools: list[list[bool]], window: int, expected: list[list[int]]
) -> None:
    for accessor, dtype in (
        ("list", pl.List(pl.Boolean)),
        ("arr", pl.Array(pl.Boolean, shape=len(bools[0]))),
    ):
        s = pl.Series(name="bools", values=bools, dtype=dtype)
        res = getattr(s, accessor).eval(pl.element().rolling_sum(window)).to_list()
        assert res == expected


def test_rolling_by_date() -> None:
    df = pl.DataFrame(
        {
            "dt": [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)],
            "val": [1, 2, 3],
        }
    ).sort("dt")

    result = df.with_columns(roll=pl.col("val").rolling_sum_by("dt", "2d"))
    expected = df.with_columns(roll=pl.Series([1, 3, 5]))
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("dtype", [pl.Int64, pl.Int32, pl.UInt64, pl.UInt32])
def test_rolling_by_integer(dtype: PolarsDataType) -> None:
    df = (
        pl.DataFrame({"val": [1, 2, 3]})
        .with_row_index()
        .with_columns(pl.col("index").cast(dtype))
    )
    result = df.with_columns(roll=pl.col("val").rolling_sum_by("index", "2i"))
    expected = df.with_columns(roll=pl.Series([1, 3, 5]))
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_rolling_sum_by_integer(dtype: PolarsDataType) -> None:
    lf = (
        pl.LazyFrame({"a": [1, 2, 3]}, schema={"a": dtype})
        .with_row_index()
        .select(pl.col("a").rolling_sum_by("index", "2i"))
    )
    result = lf.collect()
    expected_dtype = (
        pl.Int64 if dtype in [pl.Int8, pl.UInt8, pl.Int16, pl.UInt16] else dtype
    )
    expected = pl.DataFrame({"a": [1, 3, 5]}, schema={"a": expected_dtype})
    assert_frame_equal(result, expected)
    assert lf.collect_schema() == expected.schema


def test_rolling_nanoseconds_11003() -> None:
    df = pl.DataFrame(
        {
            "dt": [
                "2020-01-01T00:00:00.000000000",
                "2020-01-01T00:00:00.000000100",
                "2020-01-01T00:00:00.000000200",
            ],
            "val": [1, 2, 3],
        }
    )
    df = df.with_columns(pl.col("dt").str.to_datetime(time_unit="ns")).set_sorted("dt")
    result = df.with_columns(pl.col("val").rolling_sum_by("dt", "500ns"))
    expected = df.with_columns(val=pl.Series([1, 3, 6]))
    assert_frame_equal(result, expected)


def test_rolling_by_1mo_saturating_12216() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2020, 6, 29),
                date(2020, 6, 30),
                date(2020, 7, 30),
                date(2020, 7, 31),
                date(2020, 8, 1),
            ],
            "val": [1, 2, 3, 4, 5],
        }
    ).set_sorted("date")
    result = df.rolling(index_column="date", period="1mo").agg(vals=pl.col("val"))
    expected = pl.DataFrame(
        {
            "date": [
                date(2020, 6, 29),
                date(2020, 6, 30),
                date(2020, 7, 30),
                date(2020, 7, 31),
                date(2020, 8, 1),
            ],
            "vals": [[1], [1, 2], [3], [3, 4], [3, 4, 5]],
        }
    )
    assert_frame_equal(result, expected)

    # check with `closed='both'` against DuckDB output
    result = df.rolling(index_column="date", period="1mo", closed="both").agg(
        vals=pl.col("val")
    )
    expected = pl.DataFrame(
        {
            "date": [
                date(2020, 6, 29),
                date(2020, 6, 30),
                date(2020, 7, 30),
                date(2020, 7, 31),
                date(2020, 8, 1),
            ],
            "vals": [[1], [1, 2], [2, 3], [2, 3, 4], [3, 4, 5]],
        }
    )
    assert_frame_equal(result, expected)


def test_index_expr_with_literal() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["a", "b", "c"]}).sort("a")
    out = df.rolling(index_column=(5 * pl.col("a")).set_sorted(), period="2i").agg(
        pl.col("b")
    )
    expected = pl.DataFrame({"literal": [5, 10, 15], "b": [["a"], ["b"], ["c"]]})
    assert_frame_equal(out, expected)


def test_index_expr_output_name_12244() -> None:
    df = pl.DataFrame({"A": [1, 2, 3]})

    out = df.rolling(pl.int_range(0, pl.len()), period="2i").agg("A")
    assert out.to_dict(as_series=False) == {
        "literal": [0, 1, 2],
        "A": [[1], [1, 2], [2, 3]],
    }


def test_rolling_median() -> None:
    for n in range(10, 25):
        array = np.random.randint(0, 20, n)
        for k in [3, 5, 7]:
            a = pl.Series(array)
            assert_series_equal(
                a.rolling_median(k), pl.from_pandas(a.to_pandas().rolling(k).median())
            )


@pytest.mark.slow
def test_rolling_median_2() -> None:
    np.random.seed(12)
    n = 1000
    df = pl.DataFrame({"x": np.random.normal(0, 1, n)})
    # this can differ because simd sizes and non-associativity of floats.
    assert df.select(
        pl.col("x").rolling_median(window_size=10).sum()
    ).item() == pytest.approx(5.139429061527812)
    assert df.select(
        pl.col("x").rolling_median(window_size=100).sum()
    ).item() == pytest.approx(26.60506093611384)


@pytest.mark.parametrize(
    ("dates", "closed", "expected"),
    [
        (
            [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)],
            "right",
            [None, 3, 5],
        ),
        (
            [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)],
            "left",
            [None, None, 3],
        ),
        (
            [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)],
            "both",
            [None, 3, 6],
        ),
        (
            [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)],
            "none",
            [None, None, None],
        ),
        (
            [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 4)],
            "right",
            [None, 3, None],
        ),
        (
            [date(2020, 1, 1), date(2020, 1, 3), date(2020, 1, 4)],
            "right",
            [None, None, 5],
        ),
        (
            [date(2020, 1, 1), date(2020, 1, 3), date(2020, 1, 5)],
            "right",
            [None, None, None],
        ),
    ],
)
def test_rolling_min_samples(
    dates: list[date], closed: ClosedInterval, expected: list[int]
) -> None:
    df = pl.DataFrame({"date": dates, "value": [1, 2, 3]}).sort("date")
    result = df.select(
        pl.col("value").rolling_sum_by(
            "date", window_size="2d", min_samples=2, closed=closed
        )
    )["value"]
    assert_series_equal(result, pl.Series("value", expected, pl.Int64))

    # Starting with unsorted data
    result = (
        df.sort("date", descending=True)
        .with_columns(
            pl.col("value").rolling_sum_by(
                "date", window_size="2d", min_samples=2, closed=closed
            )
        )
        .sort("date")["value"]
    )
    assert_series_equal(result, pl.Series("value", expected, pl.Int64))


def test_rolling_returns_scalar_15656() -> None:
    df = pl.DataFrame(
        {
            "a": [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3)],
            "b": [4, 5, 6],
            "c": [1, 2, 3],
        }
    )
    result = df.group_by("c").agg(pl.col("b").rolling_mean_by("a", "2d")).sort("c")
    expected = pl.DataFrame({"c": [1, 2, 3], "b": [[4.0], [5.0], [6.0]]})
    assert_frame_equal(result, expected)


def test_rolling_invalid() -> None:
    df = pl.DataFrame(
        {
            "values": [1, 4],
            "times": [datetime(2020, 1, 3), datetime(2020, 1, 1)],
        },
    )
    with pytest.raises(
        InvalidOperationError, match="duration may not be a parsed integer"
    ):
        (
            df.sort("times")
            .rolling("times", period="3000i")
            .agg(pl.col("values").sum().alias("sum"))
        )
    with pytest.raises(
        InvalidOperationError, match="duration must be a parsed integer"
    ):
        (
            df.with_row_index()
            .rolling("index", period="3000d")
            .agg(pl.col("values").sum().alias("sum"))
        )


def test_by_different_length() -> None:
    df = pl.DataFrame({"b": [1]})
    with pytest.raises(InvalidOperationError, match="must be the same length"):
        df.select(
            pl.col("b").rolling_max_by(pl.Series([datetime(2020, 1, 1)] * 2), "1d")
        )


def test_incorrect_nulls_16246() -> None:
    df = pl.concat(
        [
            pl.DataFrame({"a": [datetime(2020, 1, 1)], "b": [1]}),
            pl.DataFrame({"a": [datetime(2021, 1, 1)], "b": [1]}),
        ],
        rechunk=False,
    )
    result = df.select(pl.col("b").rolling_max_by("a", "1d"))
    expected = pl.DataFrame({"b": [1, 1]})
    assert_frame_equal(result, expected)


def test_rolling_with_dst() -> None:
    df = pl.DataFrame(
        {"a": [datetime(2020, 10, 26, 1), datetime(2020, 10, 26)], "b": [1, 2]}
    ).with_columns(pl.col("a").dt.replace_time_zone("Europe/London"))
    result = df.select(pl.col("b").rolling_sum_by("a", "1d"))
    expected = pl.DataFrame({"b": [3, 2]})
    assert_frame_equal(result, expected)

    result = df.sort("a").select(pl.col("b").rolling_sum_by("a", "1d"))
    expected = pl.DataFrame({"b": [2, 3]})
    assert_frame_equal(result, expected)


def interval_defs() -> SearchStrategy[ClosedInterval]:
    closed: list[ClosedInterval] = ["left", "right", "both", "none"]
    return st.sampled_from(closed)


@pytest.mark.slow
@given(
    period=st.timedeltas(
        min_value=timedelta(microseconds=0), max_value=timedelta(days=1000)
    ).map(parse_as_duration_string),
    offset=st.timedeltas(
        min_value=timedelta(days=-1000), max_value=timedelta(days=1000)
    ).map(parse_as_duration_string),
    closed=interval_defs(),
    data=st.data(),
    time_unit=_time_units(),
)
def test_rolling_parametric(
    period: str,
    offset: str,
    closed: ClosedInterval,
    data: st.DataObject,
    time_unit: TimeUnit,
) -> None:
    assume(period != "")
    dataframe = data.draw(
        dataframes(
            [
                column(
                    "ts",
                    strategy=st.datetimes(
                        min_value=datetime(2000, 1, 1),
                        max_value=datetime(2001, 1, 1),
                    ),
                    dtype=pl.Datetime(time_unit),
                ),
                column(
                    "value",
                    strategy=st.integers(min_value=-100, max_value=100),
                    dtype=pl.Int64,
                ),
            ],
            min_size=1,
        )
    )
    df = dataframe.sort("ts")
    result = df.rolling("ts", period=period, offset=offset, closed=closed).agg(
        pl.col("value")
    )

    expected_dict: dict[str, list[object]] = {"ts": [], "value": []}
    for ts, _ in df.iter_rows():
        window = df.filter(
            pl.col("ts").is_between(
                pl.lit(ts, dtype=pl.Datetime(time_unit)).dt.offset_by(offset),
                pl.lit(ts, dtype=pl.Datetime(time_unit))
                .dt.offset_by(offset)
                .dt.offset_by(period),
                closed=closed,
            )
        )
        value = window["value"].to_list()
        expected_dict["ts"].append(ts)
        expected_dict["value"].append(value)
    expected = pl.DataFrame(expected_dict).select(
        pl.col("ts").cast(pl.Datetime(time_unit)),
        pl.col("value").cast(pl.List(pl.Int64)),
    )
    assert_frame_equal(result, expected)


@pytest.mark.slow
@given(
    window_size=st.timedeltas(
        min_value=timedelta(microseconds=0), max_value=timedelta(days=2)
    ).map(parse_as_duration_string),
    closed=interval_defs(),
    data=st.data(),
    time_unit=_time_units(),
    aggregation=st.sampled_from(
        [
            "min",
            "max",
            "mean",
            "sum",
            "std",
            "var",
            "median",
        ]
    ),
)
def test_rolling_aggs(
    window_size: str,
    closed: ClosedInterval,
    data: st.DataObject,
    time_unit: TimeUnit,
    aggregation: str,
) -> None:
    assume(window_size != "")

    # Testing logic can be faulty when window is more precise than time unit
    # https://github.com/pola-rs/polars/issues/11754
    assume(not (time_unit == "ms" and "us" in window_size))

    dataframe = data.draw(
        dataframes(
            [
                column(
                    "ts",
                    strategy=st.datetimes(
                        min_value=datetime(2000, 1, 1),
                        max_value=datetime(2001, 1, 1),
                    ),
                    dtype=pl.Datetime(time_unit),
                ),
                column(
                    "value",
                    strategy=st.integers(min_value=-100, max_value=100),
                    dtype=pl.Int64,
                ),
            ],
        )
    )
    df = dataframe.sort("ts")
    func = f"rolling_{aggregation}_by"
    result = df.with_columns(
        getattr(pl.col("value"), func)("ts", window_size=window_size, closed=closed)
    )
    result_from_unsorted = dataframe.with_columns(
        getattr(pl.col("value"), func)("ts", window_size=window_size, closed=closed)
    ).sort("ts")

    expected_dict: dict[str, list[object]] = {"ts": [], "value": []}
    for ts, _ in df.iter_rows():
        window = df.filter(
            pl.col("ts").is_between(
                pl.lit(ts, dtype=pl.Datetime(time_unit)).dt.offset_by(
                    f"-{window_size}"
                ),
                pl.lit(ts, dtype=pl.Datetime(time_unit)),
                closed=closed,
            )
        )
        expected_dict["ts"].append(ts)
        value = getattr(window["value"], aggregation)()
        expected_dict["value"].append(value)
    expected = pl.DataFrame(expected_dict).select(
        pl.col("ts").cast(pl.Datetime(time_unit)),
        pl.col("value").cast(result["value"].dtype),
    )
    assert_frame_equal(result, expected)
    assert_frame_equal(result_from_unsorted, expected)


def test_window_size_validation() -> None:
    df = pl.DataFrame({"x": [1.0]})

    with pytest.raises(OverflowError, match=r"can't convert negative int to unsigned"):
        df.with_columns(trailing_min=pl.col("x").rolling_min(window_size=-3))


def test_rolling_empty_21032() -> None:
    df = pl.DataFrame(schema={"a": pl.Datetime("ms"), "b": pl.Int64()})

    result = df.rolling(index_column="a", period=timedelta(days=2)).agg(
        pl.col("b").sum()
    )
    assert_frame_equal(result, df)

    result = df.rolling(
        index_column="a", period=timedelta(days=2), offset=timedelta(days=3)
    ).agg(pl.col("b").sum())
    assert_frame_equal(result, df)


def test_rolling_offset_agg_15122() -> None:
    df = pl.DataFrame({"a": [1, 1, 1, 2, 2, 2], "b": [1, 2, 3, 1, 2, 3]})

    result = df.rolling(index_column="b", period="1i", offset="0i", group_by="a").agg(
        window=pl.col("b")
    )
    expected = df.with_columns(window=pl.Series([[2], [3], [], [2], [3], []]))
    assert_frame_equal(result, expected)

    result = df.rolling(index_column="b", period="1i", offset="1i", group_by="a").agg(
        window=pl.col("b")
    )
    expected = df.with_columns(window=pl.Series([[3], [], [], [3], [], []]))
    assert_frame_equal(result, expected)


def test_rolling_sum_stability_11146() -> None:
    data_frame = pl.DataFrame(
        {
            "value": [
                0.0,
                290.57,
                107.0,
                172.0,
                124.25,
                304.0,
                379.5,
                347.35,
                1516.41,
                386.12,
                226.5,
                294.62,
                125.5,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
            ]
        }
    )
    assert (
        data_frame.with_columns(
            pl.col("value").rolling_mean(window_size=8, min_samples=1).alias("test_col")
        )["test_col"][-1]
        == 0.0
    )


def test_rolling() -> None:
    df = pl.DataFrame(
        {
            "n": [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10],
            "col1": ["A", "B"] * 11,
        }
    )

    assert df.rolling("n", period="1i", group_by="col1").agg().to_dict(
        as_series=False
    ) == {
        "col1": [
            "A",
            "A",
            "A",
            "A",
            "A",
            "A",
            "A",
            "A",
            "A",
            "A",
            "A",
            "B",
            "B",
            "B",
            "B",
            "B",
            "B",
            "B",
            "B",
            "B",
            "B",
            "B",
        ],
        "n": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    }


@pytest.mark.parametrize(
    "method",
    ["nearest", "higher", "lower", "midpoint", "linear", "equiprobable"],
)
def test_rolling_quantile_with_nulls_22781(method: QuantileMethod) -> None:
    lf = pl.LazyFrame(
        {
            "index": [0, 1, 2, 3, 4, 5, 6, 7, 8],
            "a": [None, None, 1.0, None, None, 1.0, 1.0, None, None],
        }
    )
    out = (
        lf.rolling("index", period="2i")
        .agg(pl.col("a").quantile(0.5, interpolation=method))
        .collect()
    )
    expected = pl.Series("a", [None, None, 1.0, 1.0, None, 1.0, 1.0, 1.0, None])
    assert_series_equal(out["a"], expected)


def test_rolling_quantile_nearest_23392() -> None:
    base = range(11)
    s = pl.Series(base)

    shuffle_base = list(base)
    random.shuffle(shuffle_base)
    s_shuffled = pl.Series(shuffle_base)

    for q in np.arange(0, 1.0, 0.02, dtype=float):
        out = s.rolling_quantile(q, interpolation="nearest", window_size=11)

        # explicit:
        expected = pl.Series([None] * 10 + [float(round(q * 10.0))])
        assert_series_equal(out, expected)

        # equivalence:
        equiv = s.quantile(q, interpolation="nearest")
        assert out.last() == equiv

        # shuffled:
        out = s_shuffled.rolling_quantile(q, interpolation="nearest", window_size=11)
        assert_series_equal(out, expected)


@pytest.mark.parametrize(
    ("quantile", "error", "match"),
    [
        *[(q, ComputeError, r"between 0\.0 and 1\.0") for q in [1.5, -0.5, nan, None]],
        *[(q, SchemaError, "dtype 'numeric'") for q in [True, [0.5], "0.5"]],
    ],
)
def test_rolling_quantile_invalid_fraction(
    quantile: Any, error: type[Exception], match: str
) -> None:
    s = pl.Series("a", [1.0, 2.0, 3.0])
    with pytest.raises(error, match=match):
        s.rolling_quantile(quantile, window_size=2)
    with pytest.raises(error, match=match):
        pl.col("a").rolling_quantile_by("a", "2i", quantile=quantile)


def test_rolling_quantile_temporals() -> None:
    tz = ZoneInfo("Asia/Tokyo")
    dt = pl.Datetime("ms", "Asia/Tokyo")
    # We use ms to verify that the correct time unit is propagating.
    lf = pl.LazyFrame(
        {
            "date": [date(2025, 1, x) for x in range(1, 6)],
            "datetime": [datetime(2025, 1, x) for x in range(1, 6)],
            "datetime_tu_tz": pl.Series(
                [datetime(2025, 1, x, tzinfo=tz) for x in range(1, 6)], dtype=dt
            ),
            "duration": pl.Series(
                [timedelta(hours=x) for x in range(1, 6)], dtype=pl.Duration("ms")
            ),
            "time": [time(hour=x) for x in range(1, 6)],
        }
    )
    result = lf.select(
        rolling_date=pl.col("date").rolling_quantile(
            quantile=0.5, window_size=4, interpolation="linear"
        ),
        rolling_datetime=pl.col("datetime").rolling_quantile(
            quantile=0.5, window_size=4, interpolation="linear"
        ),
        rolling_datetime_tu_tz=pl.col("datetime_tu_tz").rolling_quantile(
            quantile=0.5, window_size=4, interpolation="linear"
        ),
        rolling_duration=pl.col("duration").rolling_quantile(
            quantile=0.5, window_size=4, interpolation="linear"
        ),
        rolling_time=pl.col("time").rolling_quantile(
            quantile=0.5, window_size=4, interpolation="linear"
        ),
    )
    expected = pl.DataFrame(
        {
            "rolling_date": pl.Series(
                [None, None, None, datetime(2025, 1, 2, 12), datetime(2025, 1, 3, 12)],
                dtype=pl.Datetime,
            ),
            "rolling_datetime": pl.Series(
                [None, None, None, datetime(2025, 1, 2, 12), datetime(2025, 1, 3, 12)]
            ),
            "rolling_datetime_tu_tz": pl.Series(
                [
                    None,
                    None,
                    None,
                    datetime(2025, 1, 2, 12, tzinfo=tz),
                    datetime(2025, 1, 3, 12, tzinfo=tz),
                ],
                dtype=dt,
            ),
            "rolling_duration": pl.Series(
                [None, None, None, timedelta(hours=2.5), timedelta(hours=3.5)],
                dtype=pl.Duration("ms"),
            ),
            "rolling_time": [
                None,
                None,
                None,
                time(hour=2, minute=30),
                time(hour=3, minute=30),
            ],
        }
    )
    assert result.collect_schema() == pl.Schema(
        {  # type: ignore[arg-type]
            "rolling_date": pl.Datetime("us"),
            "rolling_datetime": pl.Datetime("us"),
            "rolling_datetime_tu_tz": dt,
            "rolling_duration": pl.Duration("ms"),
            "rolling_time": pl.Time,
        }
    )
    assert_frame_equal(result.collect(), expected)


def test_rolling_agg_quantile_temporal() -> None:
    tz = ZoneInfo("Asia/Tokyo")
    dt = pl.Datetime("ms", "Asia/Tokyo")
    # We use ms to verify that the correct time unit is propagating.
    lf = pl.LazyFrame(
        {
            "index": [1, 2, 3, 4, 5],
            "int": [1, 2, 3, 4, 5],
            "date": [date(2025, 1, x) for x in range(1, 6)],
            "datetime": [datetime(2025, 1, x) for x in range(1, 6)],
            "datetime_tu_tz": pl.Series(
                [datetime(2025, 1, x, tzinfo=tz) for x in range(1, 6)], dtype=dt
            ),
            "duration": pl.Series(
                [timedelta(hours=x) for x in range(1, 6)], dtype=pl.Duration("ms")
            ),
            "time": [time(hour=x) for x in range(1, 6)],
        }
    )

    # Using rolling.agg()
    result1 = lf.rolling("index", period="4i").agg(
        rolling_int=pl.col("int").quantile(0.5, "linear"),
        rolling_date=pl.col("date").quantile(0.5, "linear"),
        rolling_datetime=pl.col("datetime").quantile(0.5, "linear"),
        rolling_datetime_tu_tz=pl.col("datetime_tu_tz").quantile(0.5, "linear"),
        rolling_duration=pl.col("duration").quantile(0.5, "linear"),
        rolling_time=pl.col("time").quantile(0.5, "linear"),
    )
    # Using rolling_quantile_by()
    result2 = lf.select(
        "index",
        rolling_int=pl.col("int").rolling_quantile_by(
            "index", window_size="4i", quantile=0.5, interpolation="linear"
        ),
        rolling_date=pl.col("date").rolling_quantile_by(
            "index", window_size="4i", quantile=0.5, interpolation="linear"
        ),
        rolling_datetime=pl.col("datetime").rolling_quantile_by(
            "index", window_size="4i", quantile=0.5, interpolation="linear"
        ),
        rolling_datetime_tu_tz=pl.col("datetime_tu_tz").rolling_quantile_by(
            "index", window_size="4i", quantile=0.5, interpolation="linear"
        ),
        rolling_duration=pl.col("duration").rolling_quantile_by(
            "index", window_size="4i", quantile=0.5, interpolation="linear"
        ),
        rolling_time=pl.col("time").rolling_quantile_by(
            "index", window_size="4i", quantile=0.5, interpolation="linear"
        ),
    )
    expected = pl.DataFrame(
        {
            "index": [1, 2, 3, 4, 5],
            "rolling_int": [1.0, 1.5, 2.0, 2.5, 3.5],
            "rolling_date": pl.Series(
                [
                    datetime(2025, 1, 1),
                    datetime(2025, 1, 1, 12),
                    datetime(2025, 1, 2),
                    datetime(2025, 1, 2, 12),
                    datetime(2025, 1, 3, 12),
                ]
            ),
            "rolling_datetime": pl.Series(
                [
                    datetime(2025, 1, 1),
                    datetime(2025, 1, 1, 12),
                    datetime(2025, 1, 2),
                    datetime(2025, 1, 2, 12),
                    datetime(2025, 1, 3, 12),
                ]
            ),
            "rolling_datetime_tu_tz": pl.Series(
                [
                    datetime(2025, 1, 1, tzinfo=tz),
                    datetime(2025, 1, 1, 12, tzinfo=tz),
                    datetime(2025, 1, 2, tzinfo=tz),
                    datetime(2025, 1, 2, 12, tzinfo=tz),
                    datetime(2025, 1, 3, 12, tzinfo=tz),
                ],
                dtype=dt,
            ),
            "rolling_duration": pl.Series(
                [
                    timedelta(hours=1),
                    timedelta(hours=1.5),
                    timedelta(hours=2),
                    timedelta(hours=2.5),
                    timedelta(hours=3.5),
                ],
                dtype=pl.Duration("ms"),
            ),
            "rolling_time": [
                time(hour=1),
                time(hour=1, minute=30),
                time(hour=2),
                time(hour=2, minute=30),
                time(hour=3, minute=30),
            ],
        }
    )
    expected_schema = pl.Schema(
        {  # type: ignore[arg-type]
            "index": pl.Int64,
            "rolling_int": pl.Float64,
            "rolling_date": pl.Datetime("us"),
            "rolling_datetime": pl.Datetime("us"),
            "rolling_datetime_tu_tz": dt,
            "rolling_duration": pl.Duration("ms"),
            "rolling_time": pl.Time,
        }
    )
    assert result1.collect_schema() == expected_schema
    assert result2.collect_schema() == expected_schema
    assert_frame_equal(result1.collect(), expected)
    assert_frame_equal(result2.collect(), expected)


def test_rolling_quantile_nearest_kernel_23392() -> None:
    df = pl.DataFrame(
        {
            "dt": [
                datetime(2021, 1, 1),
                datetime(2021, 1, 2),
                datetime(2021, 1, 4),
                datetime(2021, 1, 5),
                datetime(2021, 1, 7),
            ],
            "values": pl.arange(0, 5, eager=True),
        }
    )
    # values (period="3d", quantile=0.7) are chosen to trigger index rounding
    out = (
        df.set_sorted("dt")
        .rolling("dt", period="3d", closed="both")
        .agg([pl.col("values").quantile(quantile=0.7).alias("quantile")])
        .select("quantile")
    )
    expected = pl.DataFrame({"quantile": [0.0, 1.0, 1.0, 2.0, 3.0]})
    assert_frame_equal(out, expected)


def test_rolling_quantile_nearest_with_nulls_23932() -> None:
    lf = pl.LazyFrame(
        {
            "index": [0, 1, 2, 3, 4, 5, 6],
            "a": [None, None, 1.0, 2.0, 3.0, None, None],
        }
    )
    # values (period="3i", quantile=0.7) are chosen to trigger index rounding
    out = (
        lf.rolling("index", period="3i")
        .agg(pl.col("a").quantile(0.7, interpolation="nearest"))
        .collect()
    )
    expected = pl.Series("a", [None, None, 1.0, 2.0, 2.0, 3.0, 3.0])
    assert_series_equal(out["a"], expected)


def test_wtd_min_periods_less_window() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4, 5]}).with_columns(
        pl.col("a")
        .rolling_mean(
            window_size=3, weights=[0.25, 0.5, 0.25], min_samples=2, center=True
        )
        .alias("kernel_mean")
    )

    expected = pl.DataFrame(
        {"a": [1, 2, 3, 4, 5], "kernel_mean": [1.333333, 2, 3, 4, 4.666667]}
    )

    assert_frame_equal(df, expected)

    df = pl.DataFrame({"a": [1, 2, 3, 4, 5]}).with_columns(
        pl.col("a")
        .rolling_sum(
            window_size=3, weights=[0.25, 0.5, 0.25], min_samples=2, center=True
        )
        .alias("kernel_sum")
    )
    expected = pl.DataFrame(
        {"a": [1, 2, 3, 4, 5], "kernel_sum": [1.0, 2.0, 3.0, 4.0, 3.5]}
    )

    df = pl.DataFrame({"a": [1, 2, 3, 4, 5]}).with_columns(
        pl.col("a")
        .rolling_mean(
            window_size=3, weights=[0.2, 0.3, 0.5], min_samples=2, center=False
        )
        .alias("kernel_mean")
    )

    expected = pl.DataFrame(
        {"a": [1, 2, 3, 4, 5], "kernel_mean": [None, 1.625, 2.3, 3.3, 4.3]}
    )

    assert_frame_equal(df, expected)

    df = pl.DataFrame({"a": [1, 2]}).with_columns(
        pl.col("a")
        .rolling_mean(
            window_size=3, weights=[0.25, 0.5, 0.25], min_samples=2, center=True
        )
        .alias("kernel_mean")
    )

    # Handle edge case where the window size is larger than the number of elements
    expected = pl.DataFrame({"a": [1, 2], "kernel_mean": [1.333333, 1.666667]})
    assert_frame_equal(df, expected)

    df = pl.DataFrame({"a": [1, 2]}).with_columns(
        pl.col("a")
        .rolling_mean(
            window_size=3, weights=[0.25, 0.25, 0.5], min_samples=1, center=False
        )
        .alias("kernel_mean")
    )

    expected = pl.DataFrame({"a": [1, 2], "kernel_mean": [1.0, 2 * 2 / 3 + 1 * 1 / 3]})

    df = pl.DataFrame({"a": [1]}).with_columns(
        pl.col("a")
        .rolling_sum(
            6, center=True, min_samples=0, weights=[1, 10, 100, 1000, 10_000, 100_000]
        )
        .alias("kernel_sum")
    )
    expected = pl.DataFrame({"a": [1], "kernel_sum": [1000.0]})
    assert_frame_equal(df, expected)


def test_rolling_median_23480() -> None:
    vals = [None] * 17 + [3262645.8, 856191.4, 1635379.0, 34707156.0]
    evals = [None] * 19 + [1635379.0, (3262645.8 + 1635379.0) / 2]
    out = pl.DataFrame({"a": vals}).select(
        r15=pl.col("a").rolling_median(15, min_samples=3),
        r17=pl.col("a").rolling_median(17, min_samples=3),
    )
    expected = pl.DataFrame({"r15": evals, "r17": evals})
    assert_frame_equal(out, expected)


def test_rolling_weighted_median_center_29170() -> None:
    # A centered window is truncated at the tail, but the weighted kernel used to read
    # `window_size` values past the window start regardless, running off the end of the
    # array.
    s = pl.Series([1.0, 2.0, 3.0])

    result = s.rolling_median(
        window_size=3, min_samples=1, weights=[1.0, 1.0, 1.0], center=True
    )

    # Windows are [1, 2], [1, 2, 3] and [2, 3].
    expected = pl.Series([1.5, 2.0, 2.5])
    assert_series_equal(result, expected)
    # Uniform weights must agree with the unweighted kernel.
    assert_series_equal(
        result, s.rolling_median(window_size=3, min_samples=1, center=True)
    )


def test_rolling_weighted_median_partial_window_29170() -> None:
    # With `min_samples` below `window_size` the leading windows are shorter than
    # `window_size`. The weighted kernel used to fill them with values from *after* the
    # window instead, so a backwards-looking rolling median looked forwards.
    s = pl.Series([1.0, 2.0, 3.0])

    result = s.rolling_median(window_size=3, min_samples=1, weights=[1.0, 1.0, 1.0])

    # Windows are [1], [1, 2] and [1, 2, 3].
    expected = pl.Series([1.0, 1.5, 2.0])
    assert_series_equal(result, expected)
    # Uniform weights must agree with the unweighted kernel.
    assert_series_equal(result, s.rolling_median(window_size=3, min_samples=1))


def test_rolling_weighted_median_all_zero_weights_in_window() -> None:
    # A truncated window can cover only zero weights,
    # leaving nothing to take a quantile over.
    # The result is undefined, represented as a null.
    s = pl.Series([1.0, 2.0, 3.0])
    result = s.rolling_median(window_size=3, min_samples=1, weights=[1.0, 0.0, 0.0])

    # The first window covers only the last weight, which is zero.
    # The second covers the last two, also both zero.
    # The third now has a valid weight.
    expected = pl.Series([None, None, 1.0], dtype=pl.Float64)
    assert_series_equal(result, expected)


def test_rolling_weighted_median_all_zero_weights_in_centered_window_29170() -> None:
    s = pl.Series([1.0, 2.0, 3.0])
    result = s.rolling_median(
        window_size=5, min_samples=1, weights=[1.0, 0.0, 0.0, 0.0, 1.0], center=True
    )

    # The windows cover weights[2:5], weights[1:4] and weights[0:3]; only the middle one
    # is left without a value to take a quantile over.
    expected = pl.Series([3.0, None, 1.0], dtype=pl.Float64)
    assert_series_equal(result, expected)


@pytest.mark.slow
@pytest.mark.parametrize("with_nulls", [True, False])
def test_rolling_sum_non_finite_23115(with_nulls: bool) -> None:
    values: list[float | None] = [
        0.0,
        float("nan"),
        float("inf"),
        -float("inf"),
        42.0,
        -3.0,
    ]
    if with_nulls:
        values.append(None)
    data = random.choices(values, k=1000)
    naive = [
        (
            sum(0 if x is None else x for x in data[max(0, i + 1 - 4) : i + 1])
            if sum(x is not None for x in data[max(0, i + 1 - 4) : i + 1]) >= 2
            else None
        )
        for i in range(1000)
    ]
    assert_series_equal(pl.Series(data).rolling_sum(4, min_samples=2), pl.Series(naive))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("method", "out_dtype"),
    [
        ("average", pl.Float64),
        ("min", get_index_type()),
        ("max", get_index_type()),
        ("dense", get_index_type()),
    ],
)
@given(
    s=series(
        name="a",
        allowed_dtypes=NUMERIC_DTYPES + TEMPORAL_DTYPES + [pl.Boolean],
        min_size=1,
        max_size=50,
    ),
    window_size=st.integers(1, 50),
)
def test_rolling_rank(
    s: pl.Series,
    window_size: int,
    method: RankMethod,
    out_dtype: pl.DataType,
) -> None:
    df = pl.DataFrame({"a": s})
    expected = (
        df.with_row_index()
        .with_columns(
            a=pl.col("a")
            .rank(method=method)
            .rolling(index_column="index", period=f"{window_size}i")
            .list.last()
            .cast(out_dtype)
        )
        .drop("index")
    )
    actual = df.lazy().select(
        pl.col("a").rolling_rank(
            window_size=window_size, method=method, seed=0, min_samples=1
        )
    )
    assert actual.collect_schema() == actual.collect().schema
    assert_frame_equal(actual.collect(), expected)


@pytest.mark.slow
@pytest.mark.parametrize("center", [False, True])
@given(
    s=series(
        name="a",
        allowed_dtypes=NUMERIC_DTYPES + TEMPORAL_DTYPES + [pl.Boolean],
        min_size=1,
        max_size=50,
    ),
    window_size=st.integers(1, 50),
)
def test_rolling_rank_method_random(
    s: pl.Series, window_size: int, center: bool
) -> None:
    df = pl.DataFrame({"a": s})
    actual = df.lazy().with_columns(
        lo=pl.col("a").rolling_rank(
            window_size=window_size, method="min", center=center
        ),
        hi=pl.col("a").rolling_rank(
            window_size=window_size, method="max", center=center
        ),
        random=pl.col("a").rolling_rank(
            window_size=window_size,
            method="random",
            center=center,
        ),
    )

    assert actual.collect_schema() == actual.collect().schema, (
        f"expected {actual.collect_schema()}, got {actual.collect().schema}"
    )
    assert (
        actual.select(
            (
                (pl.col("lo") <= pl.col("random")) & (pl.col("random") <= pl.col("hi"))
            ).all()
        )
        .collect()
        .item()
    )


@pytest.mark.parametrize("op", [pl.Expr.rolling_mean, pl.Expr.rolling_median])
def test_rolling_mean_median_temporals(op: Callable[..., pl.Expr]) -> None:
    tz = ZoneInfo("Asia/Tokyo")
    # We use ms to verify that the correct time unit is propagating.
    dt = pl.Datetime("ms", "Asia/Tokyo")
    lf = pl.LazyFrame(
        {
            "int": [1, 2, 3, 4, 5],
            "date": [date(2025, 1, x) for x in range(1, 6)],
            "datetime": [datetime(2025, 1, x) for x in range(1, 6)],
            "datetime_tu_tz": pl.Series(
                [datetime(2025, 1, x, tzinfo=tz) for x in range(1, 6)], dtype=dt
            ),
            "duration": pl.Series(
                [timedelta(hours=x) for x in range(1, 6)], dtype=pl.Duration("ms")
            ),
            "time": [time(hour=x) for x in range(1, 6)],
        }
    )
    result = lf.select(
        rolling_date=op(pl.col("date"), window_size=4),
        rolling_datetime=op(pl.col("datetime"), window_size=4),
        rolling_datetime_tu_tz=op(pl.col("datetime_tu_tz"), window_size=4),
        rolling_duration=op(pl.col("duration"), window_size=4),
        rolling_time=op(pl.col("time"), window_size=4),
    )
    expected = pl.DataFrame(
        {
            "rolling_date": pl.Series(
                [None, None, None, datetime(2025, 1, 2, 12), datetime(2025, 1, 3, 12)],
                dtype=pl.Datetime,
            ),
            "rolling_datetime": pl.Series(
                [None, None, None, datetime(2025, 1, 2, 12), datetime(2025, 1, 3, 12)]
            ),
            "rolling_datetime_tu_tz": pl.Series(
                [
                    None,
                    None,
                    None,
                    datetime(2025, 1, 2, 12, tzinfo=tz),
                    datetime(2025, 1, 3, 12, tzinfo=tz),
                ],
                dtype=dt,
            ),
            "rolling_duration": pl.Series(
                [None, None, None, timedelta(hours=2.5), timedelta(hours=3.5)],
                dtype=pl.Duration("ms"),
            ),
            "rolling_time": [
                None,
                None,
                None,
                time(hour=2, minute=30),
                time(hour=3, minute=30),
            ],
        }
    )
    assert result.collect_schema() == pl.Schema(
        {  # type: ignore[arg-type]
            "rolling_date": pl.Datetime("us"),
            "rolling_datetime": pl.Datetime("us"),
            "rolling_datetime_tu_tz": dt,
            "rolling_duration": pl.Duration("ms"),
            "rolling_time": pl.Time,
        }
    )
    assert_frame_equal(result.collect(), expected)


@pytest.mark.parametrize(
    "op",
    [
        (pl.Expr.mean, pl.Expr.rolling_mean_by),
        (pl.Expr.median, pl.Expr.rolling_median_by),
    ],
)
def test_rolling_agg_mean_median_temporal(
    op: tuple[Callable[..., pl.Expr], Callable[..., pl.Expr]],
) -> None:
    tz = ZoneInfo("Asia/Tokyo")
    # We use ms to verify that the correct time unit is propagating.
    dt = pl.Datetime("ms", "Asia/Tokyo")
    lf = pl.LazyFrame(
        {
            "index": [1, 2, 3, 4, 5],
            "int": [1, 2, 3, 4, 5],
            "date": [date(2025, 1, x) for x in range(1, 6)],
            "datetime": [datetime(2025, 1, x) for x in range(1, 6)],
            "datetime_tu_tz": pl.Series(
                [datetime(2025, 1, x, tzinfo=tz) for x in range(1, 6)], dtype=dt
            ),
            "duration": pl.Series(
                [timedelta(hours=x) for x in range(1, 6)], dtype=pl.Duration("ms")
            ),
            "time": [time(hour=x) for x in range(1, 6)],
        }
    )

    # Using rolling.agg()
    result1 = lf.rolling("index", period="4i").agg(
        rolling_int=op[0](pl.col("int")),
        rolling_date=op[0](pl.col("date")),
        rolling_datetime=op[0](pl.col("datetime")),
        rolling_datetime_tu_tz=op[0](pl.col("datetime_tu_tz")),
        rolling_duration=op[0](pl.col("duration")),
        rolling_time=op[0](pl.col("time")),
    )
    # Using rolling_quantile_by()
    result2 = lf.select(
        "index",
        rolling_int=op[1](pl.col("int"), "index", window_size="4i"),
        rolling_date=op[1](pl.col("date"), "index", window_size="4i"),
        rolling_datetime=op[1](pl.col("datetime"), "index", window_size="4i"),
        rolling_datetime_tu_tz=op[1](
            pl.col("datetime_tu_tz"), "index", window_size="4i"
        ),
        rolling_duration=op[1](pl.col("duration"), "index", window_size="4i"),
        rolling_time=op[1](pl.col("time"), "index", window_size="4i"),
    )
    expected = pl.DataFrame(
        {
            "index": [1, 2, 3, 4, 5],
            "rolling_int": [1.0, 1.5, 2.0, 2.5, 3.5],
            "rolling_date": pl.Series(
                [
                    datetime(2025, 1, 1),
                    datetime(2025, 1, 1, 12),
                    datetime(2025, 1, 2),
                    datetime(2025, 1, 2, 12),
                    datetime(2025, 1, 3, 12),
                ]
            ),
            "rolling_datetime": pl.Series(
                [
                    datetime(2025, 1, 1),
                    datetime(2025, 1, 1, 12),
                    datetime(2025, 1, 2),
                    datetime(2025, 1, 2, 12),
                    datetime(2025, 1, 3, 12),
                ]
            ),
            "rolling_datetime_tu_tz": pl.Series(
                [
                    datetime(2025, 1, 1, tzinfo=tz),
                    datetime(2025, 1, 1, 12, tzinfo=tz),
                    datetime(2025, 1, 2, tzinfo=tz),
                    datetime(2025, 1, 2, 12, tzinfo=tz),
                    datetime(2025, 1, 3, 12, tzinfo=tz),
                ],
                dtype=dt,
            ),
            "rolling_duration": pl.Series(
                [
                    timedelta(hours=1),
                    timedelta(hours=1.5),
                    timedelta(hours=2),
                    timedelta(hours=2.5),
                    timedelta(hours=3.5),
                ],
                dtype=pl.Duration("ms"),
            ),
            "rolling_time": [
                time(hour=1),
                time(hour=1, minute=30),
                time(hour=2),
                time(hour=2, minute=30),
                time(hour=3, minute=30),
            ],
        }
    )
    expected_schema = pl.Schema(
        {  # type: ignore[arg-type]
            "index": pl.Int64,
            "rolling_int": pl.Float64,
            "rolling_date": pl.Datetime("us"),
            "rolling_datetime": pl.Datetime("us"),
            "rolling_datetime_tu_tz": dt,
            "rolling_duration": pl.Duration("ms"),
            "rolling_time": pl.Time,
        }
    )
    assert result1.collect_schema() == expected_schema
    assert result2.collect_schema() == expected_schema
    assert_frame_equal(result1.collect(), expected)
    assert_frame_equal(result2.collect(), expected)


@pytest.mark.parametrize(
    ("df", "expected"),
    [
        (
            pl.DataFrame(
                {"a": [1, 2, 3, 4], "offset": [0, 0, 0, 0], "len": [3, 1, 2, 1]}
            ),
            pl.DataFrame({"a": [6, 2, 7, 4]}),
        ),
        (
            pl.DataFrame(
                {
                    "a": [1, 2, 3, 4, 5, 6],
                    "offset": [0, 0, 2, 0, 0, 0],
                    "len": [3, 1, 3, 3, 1, 1],
                }
            ),
            pl.DataFrame({"a": [6, 2, 11, 15, 5, 6]}),
        ),
        (
            pl.DataFrame(
                {"a": [1, 2, 3, None], "offset": [0, 0, 0, 0], "len": [3, 1, 2, 1]}
            ),
            pl.DataFrame({"a": [6, 2, 3, 0]}),
        ),
        (
            pl.DataFrame(
                {
                    "a": [1, 2, 3, 4, 5, None],
                    "offset": [0, 0, 2, 0, 0, 0],
                    "len": [3, 1, 3, 3, 1, 1],
                }
            ),
            pl.DataFrame({"a": [6, 2, 5, 9, 5, 0]}),
        ),
    ],
)
def test_rolling_agg_sum_varying_slice_25434(
    df: pl.DataFrame, expected: pl.DataFrame
) -> None:
    out = df.with_row_index().select(
        pl.col("a")
        .slice(pl.col("offset").first(), pl.col("len").first())
        .sum()
        .rolling("index", period=f"{df.height}i", offset="0i", closed="left")
    )
    assert_frame_equal(out, expected)


@pytest.mark.parametrize("with_nulls", [True, False])
def test_rolling_agg_sum_varying_slice_fuzz(with_nulls: bool) -> None:
    n = 1000
    max_rand = 10

    def opt_null(n: int) -> int | None:
        return None if random.randint(0, max_rand) == max_rand and with_nulls else n

    df = pl.DataFrame(
        {
            "a": [opt_null(i) for i in range(n)],
            "offset": [random.randint(0, max_rand) for _ in range(n)],
            "length": [random.randint(0, max_rand) for _ in range(n)],
        }
    )

    out = df.with_row_index().select(
        pl.col("a")
        .slice(pl.col("offset").first(), pl.col("length").first())
        .sum()
        .rolling("index", period=f"{df.height}i", offset="0i", closed="left")
    )

    out = out.select(pl.col("a").fill_null(0))
    df = df.with_columns(pl.col("a").fill_null(0))

    (a, offset, length) = (
        df["a"].to_list(),
        df["offset"].to_list(),
        df["length"].to_list(),
    )
    expected = [sum(a[i + offset[i] : i + offset[i] + length[i]]) for i in range(n)]
    assert_frame_equal(out, pl.DataFrame({"a": expected}))


def test_rolling_midpoint_25793() -> None:
    df = pl.DataFrame({"i": [1, 2, 3, 4], "x": [1, 2, 3, 4]})

    out = df.select(
        pl.col.x.quantile(0.5, interpolation="midpoint").rolling("i", period="4i")
    )
    expected = pl.DataFrame({"x": [1.0, 1.5, 2.0, 2.5]})
    assert_frame_equal(out, expected)

    out = df.select(
        pl.col.x.cumulative_eval(pl.element().quantile(0.5, interpolation="midpoint"))
    )
    assert_frame_equal(out, expected)


def test_rolling_rank_closed_left_26147() -> None:
    df = pl.DataFrame(
        {
            "date": [datetime(2025, 1, 1), datetime(2025, 1, 1)],
            "x": [0, 1],
            "x_flipped": [1, 0],
        }
    )
    actual = df.with_columns(
        x_ranked=pl.col("x").rolling_rank_by("date", "2d"),
        x_flipped_ranked=pl.col("x_flipped").rolling_rank_by("date", "2d"),
    )
    expected = df.with_columns(
        x_ranked=pl.Series([1.0, 2.0]),
        x_flipped_ranked=pl.Series([2.0, 1.0]),
    )
    assert_frame_equal(actual, expected)


def test_rolling_rank_by_null_in_shared_window() -> None:
    # All `by` values are equal, so every row is ranked against the same
    # window. A null in that window must only null out its own row.
    df = pl.DataFrame(
        {"index": [0, 0, 0, 0], "x": [1, 2, None, 4], "y": [1, 2, 4, None]}
    )
    actual = df.with_columns(
        x_ranked=pl.col("x").rolling_rank_by("index", window_size="4i"),
        y_ranked=pl.col("y").rolling_rank_by("index", window_size="4i"),
    )
    expected = df.with_columns(
        x_ranked=pl.Series([1.0, 2.0, None, 3.0]),
        y_ranked=pl.Series([1.0, 2.0, 3.0, None]),
    )
    assert_frame_equal(actual, expected)


def test_rolling_rank_by_unsorted_by() -> None:
    df = pl.DataFrame({"index": [3, 1, 2], "x": [30, None, 20]})
    actual = df.with_columns(
        x_ranked=pl.col("x").rolling_rank_by("index", window_size="3i"),
    )
    expected = df.with_columns(x_ranked=pl.Series([2.0, None, 1.0]))
    assert_frame_equal(actual, expected)


def test_rolling_cov_no_panic_26741() -> None:
    result = (
        pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1, 2, 3]})
        .cast({"x": pl.Float64, "y": pl.Int8})
        .with_columns(z=pl.rolling_cov("x", "y", window_size=2).fill_null(0))
    )
    expected = pl.DataFrame(
        {"x": [1.0, 2.0, 3.0], "y": [1, 2, 3], "z": [0.0, 0.5, 0.5]},
        schema={"x": pl.Float64, "y": pl.Int8, "z": pl.Float64},
    )
    assert_frame_equal(result, expected)


def test_rolling_corr_no_panic_26741() -> None:
    result = (
        pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1, 2, 3]})
        .cast({"x": pl.Float32, "y": pl.Int8})
        .with_columns(z=pl.rolling_corr("x", "y", window_size=2).fill_null(0))
    )
    expected = pl.DataFrame(
        {"x": [1.0, 2.0, 3.0], "y": [1, 2, 3], "z": [0.0, 1.0, 1.0]},
        schema={"x": pl.Float32, "y": pl.Int8, "z": pl.Float32},
    )
    assert_frame_equal(result, expected)


def test_rolling_cov_corr_float32_26741() -> None:
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]}).cast(
        {"x": pl.Float32, "y": pl.Float32}
    )
    assert (
        df.with_columns(z=pl.rolling_cov("x", "y", window_size=2).fill_null(0))[
            "z"
        ].dtype
        == pl.Float32
    )
    assert (
        df.with_columns(z=pl.rolling_corr("x", "y", window_size=2).fill_null(0))[
            "z"
        ].dtype
        == pl.Float32
    )


def test_rolling_empty_windows_streaming_26732() -> None:
    df = pl.DataFrame({"idx": [1, 2, 3], "a": [1, 1, 1]})
    expected = pl.DataFrame({"idx": [1, 2, 3], "a": [1, 1, 1], "sum": [0, 0, 0]})

    result = (
        df.lazy()
        .with_columns(
            sum=pl.sum("a").rolling(index_column="idx", period="1i", offset="5i")
        )
        .collect(engine="streaming")
    )

    assert_frame_equal(result, expected)


def test_rolling_corr_ddof_invariant_27013() -> None:
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    y = [10.0, 20.0, 30.0, 40.0, 50.0]
    df = pl.DataFrame({"x": x, "y": y})

    r1 = df.select(pl.rolling_corr("x", "y", window_size=5, min_samples=5))["x"][-1]
    assert r1 == pytest.approx(1.0)


def test_rolling_streaming_ensures_sorted_27231(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "2")
    df = pl.LazyFrame({"index": [1, 4, 2, 3], "values": [1, 2, 3, 4]})
    q = df.rolling("index", period="2i").agg(pl.col("values"))
    with pytest.raises(
        InvalidOperationError,
        match="argument in operation 'rolling' is not sorted",
    ):
        q.collect(engine="streaming")


def test_rolling_rank_min_samples_28102() -> None:
    s = pl.Series("a", [None, 1.0, 2.0, 3.0, 4.0])
    out = s.rolling_rank(
        window_size=3,
        method="max",
        min_samples=3,
    )
    assert_series_equal(
        out, pl.Series("a", [None, None, None, 3, 3], dtype=pl.get_index_type())
    )


def test_min_periods_removed() -> None:
    msg = "It was renamed to 'min_samples'."
    s = pl.Series("a", [1.0, 2.0, 3.0])

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.cumulative_eval(pl.element().sum(), min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.rolling_min(2, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.rolling_max(2, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.rolling_mean(2, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.rolling_sum(2, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.rolling_std(2, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.rolling_var(2, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.rolling_map(lambda x: x.sum(), 2, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.rolling_median(2, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.rolling_quantile(0.5, window_size=2, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.ewm_mean(com=1, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.ewm_std(com=1, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        s.ewm_var(com=1, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        pl.rolling_cov("a", "b", window_size=2, min_periods=1)  # type: ignore[call-arg]

    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        pl.rolling_corr("a", "b", window_size=2, min_periods=1)  # type: ignore[call-arg]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    ("k", "expected"),
    [
        (
            [1.0, nan, 2.0, nan, nan],
            {
                "min": [1.0, 1.0, 1.0, 2.0, 2.0],
                "max": [1.0, 1.0, 2.0, 2.0, 2.0],
                "arg_min": [0, 0, 0, 1, 0],
                "arg_max": [0, 0, 2, 1, 0],
                "min_by": [0, 0, 0, 2, 2],
                "max_by": [0, 0, 2, 2, 2],
            },
        ),
        (
            [1.0, nan, None, 2.0, 3.0, nan],
            {
                "min": [1.0, 1.0, 1.0, 2.0, 2.0, 2.0],
                "max": [1.0, 1.0, 1.0, 2.0, 3.0, 3.0],
                "arg_min": [0, 0, 0, 2, 1, 0],
                "arg_max": [0, 0, 0, 2, 2, 1],
                "min_by": [0, 0, 0, 3, 3, 3],
                "max_by": [0, 0, 0, 3, 4, 4],
            },
        ),
    ],
)
def test_rolling_agg_min_max_ignore_nan(
    engine: EngineType, k: list[float | None], expected: dict[str, list[Any]]
) -> None:
    q = (
        pl.LazyFrame({"k": k})
        .with_row_index("t")
        .rolling("t", period="3i")
        .agg(
            pl.col("k").min().alias("min"),
            pl.col("k").max().alias("max"),
            pl.col("k").arg_min().alias("arg_min"),
            pl.col("k").arg_max().alias("arg_max"),
            pl.col("t").min_by("k").alias("min_by"),
            pl.col("t").max_by("k").alias("max_by"),
        )
    )
    idx = get_index_type()
    assert_frame_equal(
        q.collect(engine=engine).drop("t"),
        pl.DataFrame(
            expected,
            schema_overrides={
                "arg_min": idx,
                "arg_max": idx,
                "min_by": idx,
                "max_by": idx,
            },
        ),
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    ("b", "period"),
    [
        ([None, False, True, None, None, False], 2),
        ([None, None, None], 2),
        ([None if i % 7 == 0 else i % 23 == 5 for i in range(100)], 10),
    ],
)
def test_rolling_agg_arg_min_max_bool(
    engine: EngineType, b: list[bool | None], period: int
) -> None:
    def first(window: list[bool | None], target: bool) -> int | None:
        for value in (target, not target):
            if value in window:
                return window.index(value)
        return None

    windows = [b[max(0, t - period + 1) : t + 1] for t in range(len(b))]
    idx = get_index_type()
    expected = pl.DataFrame(
        {
            "arg_min": [first(w, False) for w in windows],
            "arg_max": [first(w, True) for w in windows],
        },
        schema={"arg_min": idx, "arg_max": idx},
    )
    q = (
        pl.LazyFrame({"b": b}, schema={"b": pl.Boolean})
        .with_row_index("t")
        .rolling("t", period=f"{period}i")
        .agg(
            pl.col("b").arg_min().alias("arg_min"),
            pl.col("b").arg_max().alias("arg_max"),
        )
    )
    assert_frame_equal(q.collect(engine=engine).drop("t"), expected)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    ("ts", "period", "offset", "tz", "closed", "expected"),
    [
        ([(3, 1, 0), (3, 31, 0), (4, 1, 0)], "28d", "-1mo", None, "right", [0, 1, 0]),
        ([(2, 1, 0), (2, 28, 0), (3, 1, 0)], "1mo", "-28d", None, "left", [1, 2, 2]),
        (
            [(3, 31, 0), (4, 1, 0), (4, 1, 1)],
            "24h",
            "-1d",
            "Europe/Amsterdam",
            "right",
            [1, 2, 2],
        ),
    ],
)
def test_rolling_offset_not_negated_period_29199(
    ts: list[tuple[int, int, int]],
    period: str,
    offset: str,
    tz: str | None,
    closed: ClosedInterval,
    expected: list[int],
    engine: EngineType,
) -> None:
    t = pl.Series([datetime(2024, *d) for d in ts]).dt.replace_time_zone(tz)
    q = pl.LazyFrame({"t": t}).rolling(
        index_column="t", period=period, offset=offset, closed=closed
    )
    assert q.agg(pl.len()).collect(engine=engine)["len"].to_list() == expected


@pytest.mark.parametrize(
    ("v", "descending"),
    [
        ([1, 2, 3, 4, 5], False),
        ([None, 1, 2, 3, 4], False),
        ([1, 2, 3, 4, None], False),
        ([5, 4, 3, 2, 1], True),
        ([None, 4, 3, 2, 1], True),
        ([4, 3, 2, 1, None], True),
    ],
)
@pytest.mark.parametrize(
    "agg",
    [
        lambda e: e.first(),
        lambda e: e.first(ignore_nulls=True),
        lambda e: e.last(ignore_nulls=True),
        lambda e: e.min(),
        lambda e: e.max(),
    ],
)
@pytest.mark.parametrize("how", ["rolling", "group_by_slice"])
def test_empty_groups_drop_sorted_flag_30426(
    v: list[int | None], descending: bool, agg: Any, how: str
) -> None:
    def run(df: pl.DataFrame) -> pl.Series:
        if how == "rolling":
            # The windows (t, t+1] at t=2 and t=5 are empty.
            q = df.rolling("t", period="1i", offset="0i").agg(agg(pl.col("v")))
        else:
            # The group k=1 has one row, so `slice(1, 1)` leaves it empty.
            q = df.group_by("k", maintain_order=True).agg(agg(pl.col("v").slice(1, 1)))
        return q["v"]

    df = pl.DataFrame({"t": [0, 1, 2, 4, 5], "k": [0, 0, 1, 2, 2], "v": v})
    flagged = df.set_sorted("k").with_columns(
        pl.col("v").set_sorted(descending=descending)
    )
    out, expected = run(flagged), run(df)

    assert_series_equal(out, expected)
    assert out.max() == expected.max()
    assert out.n_unique() == expected.n_unique()


def test_rolling_trailing_empty_window_keeps_sorted_flag_30426() -> None:
    df = pl.DataFrame({"t": [0, 1, 2, 3], "v": [1, 2, 3, 4]}).sort("v")
    out = df.rolling("t", period="1i", offset="0i").agg(pl.col("v").first())["v"]
    assert out.to_list() == [2, 3, 4, None]
    assert out.flags["SORTED_ASC"]


@pytest.mark.parametrize(
    ("sliced", "period"),
    [
        # A per-window offset.
        (lambda e: e.slice(pl.col("t").last() % 2, 1), "3i"),
        # A per-window offset and length.
        (lambda e: e.slice(pl.col("t").last() % 2, pl.col("t").last() % 3 + 1), "3i"),
        # A constant negative offset on slices whose ends go down.
        (
            lambda e: e.slice(
                0, pl.when(pl.col("t").last() < 5).then(10).otherwise(2)
            ).slice(-1, 1),
            "5i",
        ),
        # A nested `rolling`, whose windows step back inside overlapping outer windows.
        (
            lambda e: (
                e.first().rolling("t", period="1i").slice(pl.col("t").last() % 2, 1)
            ),
            "3i",
        ),
    ],
)
@pytest.mark.parametrize("agg", [lambda e: e.first(), lambda e: e.min()])
def test_rolling_slice_unordered_groups_30432(
    sliced: Any, period: str, agg: Any
) -> None:
    df = pl.DataFrame({"t": range(6), "v": range(1, 7)}).sort("v")
    out = df.rolling("t", period=period).agg(agg(sliced(pl.col("v"))))["v"]

    values = out.to_list()
    non_null = [x for x in values if x is not None]
    nulls = [None] * (len(values) - len(non_null))
    assert out.sort(nulls_last=True).to_list() == sorted(non_null) + nulls
    assert out.n_unique() == len(set(values))


def test_rolling_slice_per_window_offset_values_30432() -> None:
    df = pl.DataFrame({"t": range(5), "v": range(1, 6)}).sort("v")
    out = df.rolling("t", period="3i").agg(
        first=pl.col("v").slice(pl.col("t").last() % 2, 1).first(),
        window=pl.col("v").slice(pl.col("t").last() % 2, 2),
    )
    assert out["first"].to_list() == [1, 2, 1, 3, 3]
    assert out["window"].to_list() == [[1], [2], [1, 2], [3, 4], [3, 4]]
    assert not out["first"].flags["SORTED_ASC"]


def _windows_frame(n: int) -> pl.DataFrame:
    i = pl.int_range(0, n, eager=True)
    # Magnitudes far apart expose the summation order.
    v = (i.cast(pl.Float64) * 0.618).sin() * (10.0 ** ((i % 7) * 3).cast(pl.Float64))
    return pl.DataFrame({"k": i % 2, "t": i // 2, "i": i, "v": v, "w": (i * 7) % 11})


def _window_aggs() -> list[pl.Expr]:
    v = pl.col.v
    return [
        v.sum().alias("sum"),
        v.min().alias("min"),
        v.max().alias("max"),
        v.mean().alias("mean"),
        v.var().alias("var"),
        v.std().alias("std"),
        v.median().alias("median"),
        v.quantile(0.3).alias("quantile"),
        v.arg_min().alias("arg_min"),
        v.arg_max().alias("arg_max"),
        v.nan_min().alias("nan_min"),
        v.nan_max().alias("nan_max"),
        v.min_by("w").alias("min_by"),
        pl.col.i.sum().alias("int_sum"),
        pl.col.i.mean().alias("int_mean"),
        pl.col.i.std().alias("int_std"),
    ]


def test_rolling_expr_chunked_input_28597() -> None:
    # A chunked frame gives exactly the results of one chunk.
    df = _windows_frame(1200)
    chunked = pl.concat([df[:400], df[400:800], df[800:]], rechunk=False)
    assert chunked["v"].n_chunks() == 3
    exprs = [e.rolling(index_column="i", period="50i") for e in _window_aggs()]
    assert_frame_equal(
        chunked.lazy().select(exprs).collect(engine="in-memory"),
        df.lazy().select(exprs).collect(engine="in-memory"),
        check_exact=True,
    )


def test_rolling_by_keys_matches_each_key_28597() -> None:
    # More threads than columns leave keyed windows chunked. Every key must still
    # get the results of its own frame. A fresh process fixes the pool size.
    script = textwrap.dedent(
        """
        import polars as pl
        from polars.testing import assert_frame_equal

        assert pl.thread_pool_size() == 8
        i = pl.int_range(0, 4000, eager=True)
        df = pl.DataFrame({"k": i % 2, "t": i // 2})
        t = pl.col.t + pl.col.k
        v = (t.cast(pl.Float64) * 0.618).sin() * (
            10.0 ** ((t % 7) * 3).cast(pl.Float64)
        )
        aggs = [
            v.sum().alias("sum"),
            v.min().alias("min"),
            v.max().alias("max"),
            v.mean().alias("mean"),
            v.var().alias("var"),
            v.std().alias("std"),
            v.median().alias("median"),
            v.quantile(0.3).alias("quantile"),
            v.arg_min().alias("arg_min"),
            v.arg_max().alias("arg_max"),
            v.nan_min().alias("nan_min"),
            v.nan_max().alias("nan_max"),
            v.min_by((t * 7) % 11).alias("min_by"),
            t.sum().alias("int_sum"),
            t.mean().alias("int_mean"),
            t.std().alias("int_std"),
        ]
        for dynamic in (False, True):

            def windows(lf, **kw):
                if dynamic:
                    return lf.group_by_dynamic("t", every="1i", period="50i", **kw)
                return lf.rolling("t", period="50i", **kw)

            out = windows(df.lazy(), group_by="k").agg(aggs).sort("k", "t")
            expected = pl.concat(
                windows(part.lazy())
                .agg(aggs)
                .select(pl.lit(key, dtype=pl.Int64).alias("k"), pl.all())
                for (key,), part in df.partition_by("k", as_dict=True).items()
            ).sort("k", "t")
            assert_frame_equal(
                out.collect(engine="in-memory"),
                expected.collect(engine="in-memory"),
                check_exact=True,
            )
        """
    )
    env = {**os.environ, "POLARS_MAX_THREADS": "8"}
    subprocess.run([sys.executable, "-c", script], env=env, check=True)


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (pl.lit(5), pl.Series("literal", [5, 5, 5], dtype=pl.Int32)),
        (pl.len(), pl.Series("len", [3, 3, 3], dtype=get_index_type())),
    ],
)
def test_rolling_literal_index_31006(expr: pl.Expr, expected: pl.Series) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]})
    out = lf.select(expr.rolling(pl.lit(1).cast(pl.Int64), period="1i")).collect()
    assert_frame_equal(out, expected.to_frame())


@pytest.mark.parametrize(
    ("dtype", "values", "expected"),
    [
        # A float only has 53 bits of precision, which a nanosecond timestamp exceeds.
        (
            pl.Datetime("ns"),
            [1_700_000_000_535_417_698] * 13,
            1_700_000_000_535_417_698,
        ),
        (pl.Datetime("ns"), [-3, -2], -3),
        (pl.Duration("ns"), [-3, -2], -2),
        (pl.Time, [1, 2], 1),
        (pl.Date, [0, 1], 43_200_000_000),
        # A mean of 20000.6 days, which is a microsecond off when computed in floats.
        (pl.Date, [20_000, 20_000, 20_000, 20_000, 20_003], 1_728_051_840_000_000),
        # The values are outside the range of `Datetime("us")`, but their mean is not.
        (pl.Date, [-(2**31), 2**31 - 1], -43_200_000_000),
        # The sum does not fit in 64 bits.
        (pl.Datetime("ns"), [2**63 - 1, -(2**63)], -1),
        (pl.Duration("ns"), [2**63 - 1, -(2**63)], 0),
    ],
)
def test_exact_temporal_rolling_mean(
    dtype: pl.DataType, values: list[int], expected: int
) -> None:
    n = len(values)
    frame = pl.DataFrame({"value": pl.Series(values).cast(dtype), "index": range(n)})
    for result in (
        frame.select(pl.col("value").rolling_mean(n)).to_series(),
        frame.select(
            pl.col("value").rolling_mean_by("index", f"{n}i", min_samples=n)
        ).to_series(),
    ):
        assert result.cast(pl.Int64).to_list() == [None] * (n - 1) + [expected]


def test_exact_temporal_rolling_mean_nulls() -> None:
    base = 1_704_067_200_000_000_000
    frame = pl.DataFrame(
        {
            "value": pl.Series([base, None, base + 1_000]).cast(pl.Datetime("ns")),
            "index": [0, 1, 2],
        }
    )
    for result in (
        frame.select(pl.col("value").rolling_mean(3, min_samples=2)).to_series(),
        frame.select(
            pl.col("value").rolling_mean_by("index", "3i", min_samples=2)
        ).to_series(),
    ):
        assert result.cast(pl.Int64).to_list() == [None, None, base + 500]

    centered = frame.select(
        pl.col("value").rolling_mean(3, min_samples=2, center=True)
    ).to_series()
    assert centered.cast(pl.Int64).to_list() == [None, base + 500, None]


@pytest.mark.parametrize(
    ("dtype", "values", "expected"),
    [
        (pl.Datetime("ns"), [0, -1], -1),
        (pl.Duration("ns"), [0, -1], 0),
        (pl.Time, [0, 1], 0),
    ],
)
def test_temporal_rolling_rounding(
    dtype: pl.DataType, values: list[int], expected: int
) -> None:
    frame = pl.DataFrame({"value": pl.Series(values).cast(dtype), "index": [0, 1]})
    for result in (
        frame.select(pl.col("value").rolling_mean(2, weights=[1.0, 1.0])).to_series(),
        frame.select(pl.col("value").rolling_median(2)).to_series(),
        frame.select(
            pl.col("value").rolling_quantile(0.5, "midpoint", window_size=2)
        ).to_series(),
        frame.select(
            pl.col("value").rolling_median_by("index", "2i", min_samples=2)
        ).to_series(),
        frame.select(
            pl.col("value").rolling_quantile_by(
                "index", "2i", quantile=0.5, interpolation="midpoint", min_samples=2
            )
        ).to_series(),
    ):
        assert result.cast(pl.Int64).to_list() == [None, expected]
