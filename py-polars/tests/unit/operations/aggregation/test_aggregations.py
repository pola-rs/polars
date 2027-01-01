from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from datetime import date, datetime, time, timedelta
from fractions import Fraction
from typing import TYPE_CHECKING, cast
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import polars as pl
from polars.exceptions import (
    ColumnNotFoundError,
    ComputeError,
    InvalidOperationError,
    SchemaError,
    ShapeError,
)
from polars.testing import assert_frame_equal, assert_series_equal
from polars.testing.parametric import dataframes

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    import numpy.typing as npt

    from polars._typing import (
        ApproxQuantileMethod,
        EngineType,
        PolarsDataType,
        QuantileMethod,
        TimeUnit,
    )
    from tests.conftest import PlMonkeyPatch


def test_quantile_expr_input() -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 4, 5], "b": [0.0, 0.0, 0.3, 0.2, 0.0]})

    assert_frame_equal(
        df.select([pl.col("a").quantile(pl.col("b").sum() + 0.1)]),
        df.select(pl.col("a").quantile(0.6)),
    )

    df = pl.DataFrame({"x": [1, 2, 3, 4], "y": [0.25, 0.3, 0.4, 0.75]})

    assert_frame_equal(
        df.select(
            pl.col.x.quantile(pl.concat_list(pl.col.y.min(), pl.col.y.max().first()))
        ),
        df.select(pl.col.x.quantile([0.25, 0.75])),
    )


def test_boolean_aggs() -> None:
    df = pl.DataFrame({"bool": [True, False, None, True]})

    aggs = [
        pl.mean("bool").alias("mean"),
        pl.std("bool").alias("std"),
        pl.var("bool").alias("var"),
    ]
    assert df.select(aggs).to_dict(as_series=False) == {
        "mean": [0.6666666666666666],
        "std": [0.5773502691896258],
        "var": [0.33333333333333337],
    }

    assert df.group_by(pl.lit(1)).agg(aggs).to_dict(as_series=False) == {
        "literal": [1],
        "mean": [0.6666666666666666],
        "std": [0.5773502691896258],
        "var": [0.33333333333333337],
    }


@pytest.mark.parametrize(
    ("days", "expected"),
    [
        # The exact mean is 14:24:00, but the days mean is not representable in f64
        # and the microsecond conversion truncates. Both engines must agree on it.
        (
            [20000, 20000, 20000, 20000, 20003],
            datetime(2024, 10, 4, 14, 23, 59, 999999),
        ),
        ([32768, 32768, 32768, 32768, 32772], datetime(2059, 9, 19, 19, 12)),
    ],
)
def test_date_mean_engine_consistency_29357(
    days: list[int], expected: datetime
) -> None:
    df = pl.DataFrame({"a": pl.Series(days, dtype=pl.Int32)}).select(
        pl.col("a").cast(pl.Date)
    )

    assert df.select(pl.col("a").mean()).item() == expected
    assert df.group_by(pl.lit(1)).agg(pl.col("a").mean())["a"].item() == expected


def test_duration_aggs() -> None:
    df = pl.DataFrame(
        {
            "time1": pl.datetime_range(
                start=datetime(2022, 12, 12),
                end=datetime(2022, 12, 18),
                interval="1d",
                eager=True,
            ),
            "time2": pl.datetime_range(
                start=datetime(2023, 1, 12),
                end=datetime(2023, 1, 18),
                interval="1d",
                eager=True,
            ),
        }
    )

    df = df.with_columns((pl.col("time2") - pl.col("time1")).alias("time_difference"))

    assert df.select("time_difference").mean().to_dict(as_series=False) == {
        "time_difference": [timedelta(days=31)]
    }
    assert df.group_by(pl.lit(1)).agg(pl.mean("time_difference")).to_dict(
        as_series=False
    ) == {
        "literal": [1],
        "time_difference": [timedelta(days=31)],
    }


def test_list_aggregation_that_filters_all_data_6017() -> None:
    out = (
        pl.DataFrame({"col_to_group_by": [2], "flt": [1672740910.967138], "col3": [1]})
        .group_by("col_to_group_by")
        .agg((pl.col("flt").filter(col3=0).diff() * 1000).diff().alias("calc"))
    )

    assert out.schema == {"col_to_group_by": pl.Int64, "calc": pl.List(pl.Float64)}
    assert out.to_dict(as_series=False) == {"col_to_group_by": [2], "calc": [[]]}


def test_median() -> None:
    s = pl.Series([1, 2, 3])
    assert s.median() == 2


@pytest.mark.parametrize(
    "s",
    [
        pl.Series(["a", "b"]),
        pl.Series(["a", "b"], dtype=pl.Categorical),
        pl.Series(["a", "b"], dtype=pl.Enum(["a", "b"])),
        pl.Series([b"a", b"b"]),
        pl.Series([[1], [2]]),
        pl.Series([[1], [2]], dtype=pl.Array(pl.Int64, 1)),
        pl.Series([{"a": 1}, {"a": 2}]),
    ],
)
def test_series_mean_median_unsupported_dtype_raises(s: pl.Series) -> None:
    with pytest.raises(InvalidOperationError, match="`mean` operation not supported"):
        s.mean()
    with pytest.raises(InvalidOperationError, match="`median` operation not supported"):
        s.median()


def test_series_mean_median_match_expr() -> None:
    for s in [
        pl.Series([0, 0, 1], dtype=pl.Float32),
        pl.Series([True, False, True]),
        pl.Series([None, None], dtype=pl.Null),
    ]:
        for agg in ["mean", "median"]:
            expected = pl.select(getattr(pl.lit(s), agg)()).item()
            assert getattr(s, agg)() == expected
    # Float32 is averaged in f64 and rounded to f32, as in the expression.
    assert pl.Series([0, 0, 1], dtype=pl.Float32).mean() == 0.3333333432674408


def test_single_element_std() -> None:
    s = pl.Series([1])
    assert s.std(ddof=1) is None
    assert s.std(ddof=0) == 0.0


@pytest.mark.parametrize(
    ("dtype", "out_dtype", "values", "expected"),
    [
        (
            pl.Float64,
            pl.Float64,
            [None, 5.0, float("nan"), float("inf")],
            [None, 0.0, float("nan"), float("nan")],
        ),
        (
            pl.Float32,
            pl.Float32,
            [None, 5.0, float("nan"), float("-inf")],
            [None, 0.0, float("nan"), float("nan")],
        ),
        (pl.Int64, pl.Float64, [None, 5, None, 7], [None, 0.0, None, 0.0]),
    ],
)
def test_group_by_single_value_var_std_30712(
    dtype: PolarsDataType,
    out_dtype: PolarsDataType,
    values: list[Any],
    expected: list[float | None],
) -> None:
    df = pl.DataFrame(
        {"g": [1, 2, 3, 4], "x": values}, schema={"g": pl.Int64, "x": dtype}
    ).sort("g")
    out = df.group_by("g", maintain_order=True).agg(
        v=pl.col("x").var(ddof=0), s=pl.col("x").std(ddof=0)
    )
    expected_df = pl.DataFrame(
        {"g": [1, 2, 3, 4], "v": expected, "s": expected},
        schema={"g": pl.Int64, "v": out_dtype, "s": out_dtype},
    )
    assert_frame_equal(out, expected_df)


def test_quantile() -> None:
    s = pl.Series([1, 2, 3])
    assert s.quantile(0.5, "nearest") == 2
    assert s.quantile(0.5, "lower") == 2
    assert s.quantile(0.5, "higher") == 2
    assert s.quantile([0.25, 0.75], "linear") == [1.5, 2.5]

    df = pl.DataFrame({"a": [1.0, 2.0, 3.0]})
    expected = pl.DataFrame({"a": [[2.0]]})
    assert_frame_equal(
        df.select(pl.col("a").quantile([0.5], interpolation="linear")), expected
    )


@pytest.mark.parametrize(
    "method", ["nearest", "higher", "lower", "midpoint", "linear", "equiprobable"]
)
@pytest.mark.parametrize("quantile", [5e-324, 0.24999999999999997, 0.9999999999999998])
def test_quantile_ignores_nulls(method: QuantileMethod, quantile: float) -> None:
    s = pl.Series([0.0, 1.0, 2.0])
    with_nulls = pl.Series([None, 0.0, 1.0, None, 2.0, None])
    assert with_nulls.quantile(quantile, method) == s.quantile(quantile, method)


def test_quantile_error_checking() -> None:
    s = pl.Series([1, 2, 3])
    with pytest.raises(pl.exceptions.ComputeError):
        s.quantile(-0.1)
    with pytest.raises(pl.exceptions.ComputeError):
        s.quantile(1.1)
    with pytest.raises(pl.exceptions.ComputeError):
        s.quantile([0.0, 1.2])


def test_multi_quantile_group_by_unsupported_26956() -> None:
    df = pl.DataFrame({"g": ["a", "a", "b", "b"], "v": [1, 2, 3, 4]})
    with pytest.raises(
        pl.exceptions.SchemaError, match="expected expression of dtype 'numeric'"
    ):
        df.group_by("g").agg(pl.col("v").quantile([0.25, 0.75]))


@pytest.mark.parametrize(
    "method", ["nearest", "higher", "lower", "midpoint", "linear", "equiprobable"]
)
@pytest.mark.parametrize("layout", ["idx", "slice", "sorted_slice"])
def test_quantile_varying_per_group_20951(method: QuantileMethod, layout: str) -> None:
    df = pl.DataFrame(
        {
            "g": [0, 0, 0, 1, 1, 1, 1, 2, 2, 3],
            "v": [None, 2, 3, 4, 5, 6, 7, 8, 9, 10],
            "q": [0.1, 0.1, 0.1, 0.8, 0.8, 0.8, 0.8, 0.5, 0.5, 0.3],
        }
    )
    if layout == "idx":
        df = df.sample(fraction=1.0, shuffle=True, seed=0)
    elif layout == "slice":
        df = df.with_columns(pl.col("g").set_sorted())
    elif layout == "sorted_slice":
        df = df.with_columns(pl.col("g", "v").set_sorted())

    expected = {
        g: part["v"].quantile(part["q"][0], method) for (g,), part in df.group_by("g")
    }
    quantile = pl.col("v").quantile(pl.col("q").first(), method)

    out = df.lazy().group_by("g").agg(quantile).collect()
    assert dict(out.iter_rows()) == expected
    out = df.lazy().select("g", quantile.over("g")).collect()
    assert out["v"].to_list() == [expected[g] for g in out["g"]]


def _assert_rolling_quantile_matches_series(
    v: pl.Series, q: list[float], period: int, method: QuantileMethod
) -> None:
    df = pl.DataFrame({"t": range(len(v)), "v": v, "q": q})
    windows = [v[max(0, i - period + 1) : i + 1] for i in range(len(v))]

    def oracle(w: pl.Series, p: float) -> float | None:
        return w.quantile(p, method)

    rolling = df.rolling("t", period=f"{period}i")
    per_window = rolling.agg(pl.col("v").quantile(pl.col("q").last(), method))
    assert per_window["v"].to_list() == [
        oracle(w, p) for w, p in zip(windows, q, strict=True)
    ]
    literal = rolling.agg(pl.col("v").quantile(0.3, method))
    assert literal["v"].to_list() == [oracle(w, 0.3) for w in windows]


@pytest.mark.parametrize(
    "method", ["nearest", "higher", "lower", "midpoint", "linear", "equiprobable"]
)
@pytest.mark.parametrize("with_nulls", [False, True])
def test_quantile_varying_per_rolling_window_20951(
    method: QuantileMethod, with_nulls: bool
) -> None:
    rng = np.random.default_rng(0)
    n = 60
    v = pl.Series("v", rng.integers(0, 10, n), dtype=pl.Float64)
    if with_nulls:
        v = v.scatter(rng.choice(n, n // 3, replace=False), None)
    q: list[float] = list(rng.random(n))
    _assert_rolling_quantile_matches_series(v, q, 5, method)


@pytest.mark.parametrize(
    ("values", "dtype", "method"),
    [
        ([1e308, 1e308, 1e308], pl.Float64, "midpoint"),
        ([-3e38, 3e38, -3e38], pl.Float32, "linear"),
    ],
)
def test_quantile_rolling_interpolation_does_not_overflow(
    values: list[float], dtype: PolarsDataType, method: QuantileMethod
) -> None:
    v = pl.Series("v", values, dtype=dtype)
    _assert_rolling_quantile_matches_series(v, [0.0, 0.5, 0.0], 2, method)


@pytest.mark.parametrize(
    "quantile_arg",
    [pl.col("q"), pl.col("q").head(1)],
    ids=["column", "head"],
)
def test_quantile_non_scalar_in_group_by_raises(quantile_arg: pl.Expr) -> None:
    df = pl.DataFrame({"g": [0, 0, 1], "v": [1, 2, 3], "q": [0.5, 0.5, 0.5]})
    with pytest.raises(ShapeError, match="'quantile' must be a scalar value"):
        df.group_by("g").agg(pl.col("v").quantile(quantile_arg))


def test_quantile_series_literal_of_two_values_in_group_by_raises() -> None:
    df = pl.DataFrame({"g": [0, 0, 1], "v": [1, 2, 3]})
    with pytest.raises(ShapeError, match="'quantile' must be a scalar value"):
        df.group_by("g").agg(pl.col("v").quantile(pl.lit(pl.Series([0.5, 0.5]))))


def test_quantile_literal_values_per_group_quantile() -> None:
    df = pl.DataFrame({"g": [0, 0, 1, 1, 2], "q": [0.5, 0.5, 0.0, 0.0, 1.0]})
    lf = df.lazy().group_by("g", maintain_order=True)
    out = lf.agg(pl.lit(3).quantile(pl.col("q").first()))
    assert out.collect_schema()["literal"] == pl.Float64
    assert out.collect()["literal"].to_list() == [3.0, 3.0, 3.0]
    out = lf.agg(pl.lit(True).quantile(pl.col("q").first()))
    assert out.collect()["literal"].to_list() == [1.0, 1.0, 1.0]


def test_quantile_series_literal_in_group_by_empty_frame() -> None:
    df = pl.DataFrame(schema={"g": pl.Int64, "v": pl.Float64})
    q = pl.lit(pl.Series([0.5])).item()
    out = df.lazy().group_by("g").agg(pl.col("v").quantile(q)).collect()
    assert out.schema == {"g": pl.Int64, "v": pl.Float64}
    assert out.is_empty()


@pytest.mark.parametrize("n_groups", [1, 2])
@pytest.mark.parametrize(
    "quantile_arg", [pl.col("q").mode(), pl.col("q").head(1)], ids=["mode", "head"]
)
def test_quantile_non_scalar_raises_for_any_group_count(
    n_groups: int, quantile_arg: pl.Expr
) -> None:
    df = pl.DataFrame({"g": [0, 0, n_groups - 1], "v": [1, 2, 3], "q": [0.5] * 3})
    with pytest.raises(ShapeError, match="'quantile' must be a scalar value"):
        df.group_by("g").agg(pl.col("v").quantile(quantile_arg))


def test_quantile_series_literal_in_group_by() -> None:
    df = pl.DataFrame({"g": [0, 0, 1], "v": [1, 2, 3]})
    out = df.group_by("g", maintain_order=True).agg(
        pl.col("v").quantile(pl.lit(pl.Series([0.5])).item())
    )
    assert out["v"].to_list() == [2.0, 3.0]


@pytest.mark.parametrize(
    "s", [pl.Series([], dtype=pl.Date), pl.Series([None, None], dtype=pl.Date)]
)
def test_quantile_date_without_values(s: pl.Series) -> None:
    assert s.quantile(0.5) is None
    result = pl.LazyFrame({"a": s}).select(pl.col("a").quantile(0.5)).collect()
    assert_frame_equal(
        result, pl.DataFrame({"a": [None]}, schema={"a": pl.Datetime("us")})
    )


def test_quantile_date() -> None:
    s = pl.Series(
        "a", [date(2025, 1, 1), date(2025, 1, 2), date(2025, 1, 3), date(2025, 1, 4)]
    )
    assert s.quantile(0.5, "nearest") == datetime(2025, 1, 3)
    assert s.quantile(0.5, "lower") == datetime(2025, 1, 2)
    assert s.quantile(0.5, "higher") == datetime(2025, 1, 3)
    assert s.quantile(0.5, "linear") == datetime(2025, 1, 2, 12)

    df = s.to_frame().lazy()
    result = df.select(
        nearest=pl.col("a").quantile(0.5, "nearest"),
        lower=pl.col("a").quantile(0.5, "lower"),
        higher=pl.col("a").quantile(0.5, "higher"),
        linear=pl.col("a").quantile(0.5, "linear"),
    )
    dt = pl.Datetime("us")
    assert result.collect_schema() == pl.Schema(
        {
            "nearest": dt,
            "lower": dt,
            "higher": dt,
            "linear": dt,
        }
    )
    expected = pl.DataFrame(
        {
            "nearest": pl.Series([datetime(2025, 1, 3)], dtype=dt),
            "lower": pl.Series([datetime(2025, 1, 2)], dtype=dt),
            "higher": pl.Series([datetime(2025, 1, 3)], dtype=dt),
            "linear": pl.Series([datetime(2025, 1, 2, 12)], dtype=dt),
        }
    )
    assert_frame_equal(result.collect(), expected)


@pytest.mark.parametrize("tu", ["ms", "us", "ns"])
@pytest.mark.parametrize("tz", [None, "Asia/Tokyo", "UTC"])
def test_quantile_datetime(tu: TimeUnit, tz: str) -> None:
    time_zone = ZoneInfo(tz) if tz else None
    dt = pl.Datetime(tu, time_zone)

    s = pl.Series(
        "a",
        [
            datetime(2025, 1, 1, tzinfo=time_zone),
            datetime(2025, 1, 2, tzinfo=time_zone),
            datetime(2025, 1, 3, tzinfo=time_zone),
            datetime(2025, 1, 4, tzinfo=time_zone),
        ],
        dtype=dt,
    )
    assert s.quantile(0.5, "nearest") == datetime(2025, 1, 3, tzinfo=time_zone)
    assert s.quantile(0.5, "lower") == datetime(2025, 1, 2, tzinfo=time_zone)
    assert s.quantile(0.5, "higher") == datetime(2025, 1, 3, tzinfo=time_zone)
    assert s.quantile(0.5, "linear") == datetime(2025, 1, 2, 12, tzinfo=time_zone)

    df = s.to_frame().lazy()
    result = df.select(
        nearest=pl.col("a").quantile(0.5, "nearest"),
        lower=pl.col("a").quantile(0.5, "lower"),
        higher=pl.col("a").quantile(0.5, "higher"),
        linear=pl.col("a").quantile(0.5, "linear"),
    )
    assert result.collect_schema() == pl.Schema(
        {
            "nearest": dt,
            "lower": dt,
            "higher": dt,
            "linear": dt,
        }
    )
    expected = pl.DataFrame(
        {
            "nearest": pl.Series([datetime(2025, 1, 3, tzinfo=time_zone)], dtype=dt),
            "lower": pl.Series([datetime(2025, 1, 2, tzinfo=time_zone)], dtype=dt),
            "higher": pl.Series([datetime(2025, 1, 3, tzinfo=time_zone)], dtype=dt),
            "linear": pl.Series([datetime(2025, 1, 2, 12, tzinfo=time_zone)], dtype=dt),
        }
    )
    assert_frame_equal(result.collect(), expected)


@pytest.mark.parametrize("tu", ["ms", "us", "ns"])
def test_quantile_duration(tu: TimeUnit) -> None:
    dt = pl.Duration(tu)

    s = pl.Series(
        "a",
        [timedelta(days=1), timedelta(days=2), timedelta(days=3), timedelta(days=4)],
        dtype=dt,
    )
    assert s.quantile(0.5, "nearest") == timedelta(days=3)
    assert s.quantile(0.5, "lower") == timedelta(days=2)
    assert s.quantile(0.5, "higher") == timedelta(days=3)
    assert s.quantile(0.5, "linear") == timedelta(days=2, hours=12)

    df = s.to_frame().lazy()
    result = df.select(
        nearest=pl.col("a").quantile(0.5, "nearest"),
        lower=pl.col("a").quantile(0.5, "lower"),
        higher=pl.col("a").quantile(0.5, "higher"),
        linear=pl.col("a").quantile(0.5, "linear"),
    )
    assert result.collect_schema() == pl.Schema(
        {
            "nearest": dt,
            "lower": dt,
            "higher": dt,
            "linear": dt,
        }
    )
    expected = pl.DataFrame(
        {
            "nearest": pl.Series([timedelta(days=3)], dtype=dt),
            "lower": pl.Series([timedelta(days=2)], dtype=dt),
            "higher": pl.Series([timedelta(days=3)], dtype=dt),
            "linear": pl.Series([timedelta(days=2, hours=12)], dtype=dt),
        }
    )
    assert_frame_equal(result.collect(), expected)


def test_quantile_time() -> None:
    s = pl.Series("a", [time(hour=1), time(hour=2), time(hour=3), time(hour=4)])
    assert s.quantile(0.5, "nearest") == time(hour=3)
    assert s.quantile(0.5, "lower") == time(hour=2)
    assert s.quantile(0.5, "higher") == time(hour=3)
    assert s.quantile(0.5, "linear") == time(hour=2, minute=30)

    df = s.to_frame().lazy()
    result = df.select(
        nearest=pl.col("a").quantile(0.5, "nearest"),
        lower=pl.col("a").quantile(0.5, "lower"),
        higher=pl.col("a").quantile(0.5, "higher"),
        linear=pl.col("a").quantile(0.5, "linear"),
    )
    assert result.collect_schema() == pl.Schema(
        {
            "nearest": pl.Time,
            "lower": pl.Time,
            "higher": pl.Time,
            "linear": pl.Time,
        }
    )
    expected = pl.DataFrame(
        {
            "nearest": pl.Series([time(hour=3)]),
            "lower": pl.Series([time(hour=2)]),
            "higher": pl.Series([time(hour=3)]),
            "linear": pl.Series([time(hour=2, minute=30)]),
        }
    )
    assert_frame_equal(result.collect(), expected)


@pytest.mark.slow
@pytest.mark.parametrize("tp", [int, float])
@pytest.mark.parametrize("n", [1, 2, 10, 100])
def test_quantile_vs_numpy(tp: type, n: int) -> None:
    a: np.ndarray[Any, Any] = np.random.randint(0, 50, n).astype(tp)
    np_result: npt.ArrayLike | None = np.median(a)
    # nan check
    if np_result != np_result:
        np_result = None
    median = pl.Series(a).median()
    if median is not None:
        assert np.isclose(median, np_result)  # type: ignore[arg-type]
    else:
        assert np_result is None

    q = np.random.sample()
    try:
        np_result = np.quantile(a, q)
    except IndexError:
        np_result = None
    if np_result:
        pl_result = pl.Series(a).quantile(q, interpolation="linear")
        assert pl_result is not None
        assert np.isclose(pl_result, np_result)

    df = pl.DataFrame({"a": a})

    expected = df.select(
        pl.col.a.quantile(0.25).alias("low"), pl.col.a.quantile(0.75).alias("high")
    ).select(pl.concat_list(["low", "high"]).alias("quantiles"))

    result = df.select(pl.col.a.quantile([0.25, 0.75]).alias("quantiles"))

    assert_frame_equal(expected, result)


APPROX_QUANTILE_METHODS: list[ApproxQuantileMethod] = [
    "auto",
    "kll",
    "req_lo",
    "req_hi",
    "req_both",
]


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        (list(range(20)), pl.Int64),
        (list(range(20)), pl.Int32),
        (list(range(20)), pl.UInt64),
        ([float(i) for i in range(20)], pl.Float64),
        ([float(i) for i in range(20)], pl.Float32),
        ([date(2020, 1, 1) + timedelta(days=i) for i in range(20)], pl.Date),
        ([datetime(2020, 1, 1) + timedelta(hours=i) for i in range(20)], pl.Datetime),
        ([timedelta(seconds=i) for i in range(20)], pl.Duration),
        ([f"{i:04d}" for i in range(20)], pl.String),
        ([f"{i:04d}".encode() for i in range(20)], pl.Binary),
        ([i % 3 == 0 for i in range(20)], pl.Boolean),
        (list(range(20)), pl.Decimal(10, 2)),
    ],
)
def test_approx_quantile_dtypes(values: list[Any], dtype: PolarsDataType) -> None:
    s = pl.Series("a", values, dtype=dtype)
    lf = s.to_frame().lazy().select(pl.col("a").approx_quantile(0.5))

    # The sketch returns a retained item, so the dtype is preserved rather than
    # widened to Float64 the way exact quantile does.
    assert lf.collect_schema()["a"] == dtype
    result = lf.collect()
    assert result.schema["a"] == dtype

    value = result.item()
    assert value is not None
    assert value in s.to_list()


@pytest.mark.parametrize(
    "dtype",
    [
        *(pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Int128),
        *(pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.UInt128),
        *(pl.Float16, pl.Float32, pl.Float64),
        *(pl.Boolean, pl.Decimal(38, 2), pl.Duration("us")),
    ],
)
@pytest.mark.parametrize("method", APPROX_QUANTILE_METHODS)
def test_approx_quantile_numeric_order(
    dtype: PolarsDataType, method: ApproxQuantileMethod
) -> None:
    values: list[Any]
    if dtype.is_float():
        inf = float("inf")
        values = [1.5, -inf, 0.25, -1.5, None, inf, -0.25, 2.0, -2.0, float("nan")]
    elif dtype == pl.Boolean:
        values = [True, None, False, True]
    elif dtype.is_integer():
        bounds = pl.select(
            lo=pl.lit(None, dtype).lower_bound(), hi=pl.lit(None, dtype).upper_bound()
        )
        lo, hi = bounds.row(0)
        values = [hi, 1, lo, None, hi - 1, 0, lo + 1, 2]
        values += [-1, -2] if dtype.is_signed_integer() else []
    else:
        values = [3, -1, None, 0, 2, -5]
    df = (
        pl.DataFrame({"a": pl.Series(values, dtype=pl.Int64).cast(dtype)})
        if (dtype.is_decimal() or dtype == pl.Duration)
        else pl.DataFrame({"a": pl.Series(values, dtype=dtype)})
    )
    df = df.with_columns(g=pl.int_range(pl.len()) % 2)

    # Every item is retained, so each estimate is an item at an exact rank.
    sorted_ = df["a"].drop_nulls().sort()
    quantiles = [i / (len(sorted_) - 1) for i in range(len(sorted_))]
    expr = pl.col("a").approx_quantile(quantiles, method=method)
    for engine in ("in-memory", "streaming"):
        out = df.lazy().select(expr).collect(engine=engine)
        assert_series_equal(out["a"].explode(), sorted_)

    expr = pl.col("a").approx_quantile([0.0, 1.0], method=method)
    expected = (
        df.drop_nulls()
        .sort("a")
        .group_by("g")
        .agg(pl.concat_list(pl.first("a"), pl.last("a")))
    )
    out = df.group_by("g").agg(expr)
    assert_frame_equal(out, expected, check_row_order=False)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_approx_quantile_signed_zero_and_nan(dtype: PolarsDataType) -> None:
    nan = float("nan")
    s = pl.Series([nan, 0.0, -nan, -0.0, 1.0, -1.0], dtype=dtype)
    out = s.approx_quantile([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    assert isinstance(out, list)
    assert_series_equal(pl.Series(out, dtype=dtype), s.sort())


@pytest.mark.parametrize(
    "s",
    [
        pl.Series(["b", "a", None, "c"], dtype=pl.Categorical),
        pl.Series(["b", "a", None, "c"], dtype=pl.Enum(["c", "b", "a"])),
        pl.Series([None, None], dtype=pl.Null),
        pl.Series([[2], [1, 3], None, [], [None]], dtype=pl.List(pl.Int64)),
        pl.Series([["b"], ["a"], None], dtype=pl.List(pl.Categorical)),
        pl.Series([[2, 1], [1, 3], None, [1, None]], dtype=pl.Array(pl.Int64, 2)),
        pl.Series(
            [{"x": 2, "y": "a"}, {"x": 1, "y": "b"}, None, {"x": None, "y": "z"}]
        ),
        pl.Series([{"x": 2}, {"a": 1}, None], dtype=pl.Map(pl.String, pl.Int64)),
    ],
)
def test_approx_quantile_orders_like_sort(s: pl.Series) -> None:
    df = pl.DataFrame({"a": s, "g": [i % 2 for i in range(len(s))]})
    sorted_ = s.drop_nulls().sort().to_list()
    expected = [sorted_[0], sorted_[-1]] if sorted_ else [None, None]

    result = df.select(pl.col("a").approx_quantile([0.0, 1.0]))
    assert result.schema["a"] == pl.List(s.dtype)
    assert result.item().to_list() == expected

    result = df.group_by("g").agg(pl.col("a").approx_quantile([0.0, 1.0])).sort("g")
    for g, estimates in result.iter_rows():
        sorted_ = s.filter(df["g"] == g).drop_nulls().sort().to_list()
        expected = [sorted_[0], sorted_[-1]] if sorted_ else [None, None]
        assert estimates == expected


def test_approx_quantile_dyn_literal_input() -> None:
    for expr, dtype in (
        (pl.lit(1).approx_quantile(0.5), pl.Int32),
        (pl.lit(1.5).approx_quantile(0.5), pl.Float64),
        (pl.lit(1).approx_quantile([0.5]), pl.List(pl.Int32)),
    ):
        lf = pl.LazyFrame().select(expr)
        assert lf.collect_schema()["literal"] == dtype
        assert lf.collect().schema["literal"] == dtype


@pytest.mark.parametrize(("quantile", "expected"), [(0.5, 2), (1, 3)])
def test_approx_quantile_dyn_literal_quantile(quantile: float, expected: int) -> None:
    # The quantile is given its dtype, rather than staying a dynamic literal.
    q = pl.LazyFrame({"a": [1, 2, 3]}).select(pl.col("a").approx_quantile(quantile))
    assert "dyn" not in q.explain()
    assert q.collect().item() == expected


def test_approx_quantile_empty() -> None:
    # Matches exact quantile: no values to draw from means null, not an error.
    for s in (
        pl.Series("a", [], dtype=pl.Float64),
        pl.Series("a", [None, None, None], dtype=pl.Float64),
    ):
        assert s.to_frame().select(pl.col("a").quantile(0.5)).item() is None
        assert s.to_frame().select(pl.col("a").approx_quantile(0.5)).item() is None


def test_approx_quantile_empty_group() -> None:
    df = pl.DataFrame(
        {"a": [1.0, 2.0, 3.0, None, None], "g": ["x", "x", "x", "n", "n"]}
    )
    result = (
        df.group_by("g").agg(pl.col("a").approx_quantile(0.5)).sort("g")["a"].to_list()
    )
    assert result == [None, 2.0]


def test_approx_quantile_unsupported_dtype() -> None:
    s = pl.Series("a", [object(), object()], dtype=pl.Object)
    with pytest.raises(InvalidOperationError):
        s.to_frame().select(pl.col("a").approx_quantile(0.5))


def test_approx_quantile_bad_method() -> None:
    with pytest.raises(ValueError, match="`method` must be one of"):
        pl.col("a").approx_quantile(0.5, method="nope")  # type: ignore[arg-type]


@pytest.mark.parametrize("error", [0.0, 1.0, -0.1, 2.0, float("nan"), 1e-18])
def test_approx_quantile_bad_error(error: float) -> None:
    s = pl.Series("a", [1.0, 2.0, 3.0])
    with pytest.raises(InvalidOperationError, match=r"`error` must be in the range"):
        s.to_frame().select(pl.col("a").approx_quantile(0.5, error=error))


@pytest.mark.parametrize("dtype", [pl.Float64, pl.List(pl.Float64)])
def test_approx_quantile_empty_quantile(dtype: PolarsDataType) -> None:
    df = pl.DataFrame(schema={"a": pl.Float64, "q": dtype})
    with pytest.raises(ShapeError, match="'quantile' must be a scalar value"):
        df.select(pl.col("a").approx_quantile(pl.col("q")))


@pytest.mark.parametrize(
    ("quantile", "expected"),
    [
        (pl.Series([0.5]).item(), 3.0),
        ([0.1, 0.9], [1.0, 5.0]),
    ],
)
def test_approx_quantile_python_quantile(
    quantile: float | list[float], expected: float | list[float]
) -> None:
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0, 4.0, 5.0]})
    out = df.select(pl.col("a").approx_quantile(quantile))
    assert out.to_series().to_list() == [expected]


@pytest.mark.parametrize("op", ["quantile", "approx_quantile"])
@pytest.mark.parametrize(
    ("fraction", "expected"),
    [
        (None, None),
        (pl.lit(None, dtype=pl.Float64), None),
        (pl.lit(None, dtype=pl.List(pl.Float64)), None),
        ([0.0, None, 1.0], [1.0, None, 3.0]),
        ([None, None], [None, None]),
    ],
)
def test_quantile_null_fraction(op: str, fraction: Any, expected: Any) -> None:
    lf = pl.LazyFrame({"a": [1.0, 2.0, 3.0]})
    q = lf.select(getattr(pl.col("a"), op)(fraction))
    out = q.collect()
    assert out.to_series().to_list() == [expected]
    assert q.collect_schema() == out.schema
    if not isinstance(fraction, pl.Expr):
        result = getattr(pl.Series([1.0, 2.0, 3.0]), op)(fraction)
        if isinstance(result, pl.Series):
            result = result.to_list()
        assert result == expected


@pytest.mark.parametrize("dtype", [pl.Float64, pl.List(pl.Float64)])
def test_quantile_empty_quantile(dtype: PolarsDataType) -> None:
    df = pl.DataFrame(schema={"a": pl.Float64, "q": dtype})
    with pytest.raises(ShapeError, match="'quantile' must be a scalar value"):
        df.select(pl.col("a").quantile(pl.col("q")))


def test_quantile_empty_quantile_group_by() -> None:
    df = pl.DataFrame(schema={"g": pl.Int64, "a": pl.Float64, "q": pl.Float64})
    with pytest.raises(ShapeError, match="'quantile' must be a scalar value"):
        df.group_by("g").agg(pl.col("a").quantile(pl.col("q")))


@pytest.mark.parametrize("per_group", [False, True])
@pytest.mark.parametrize("quantile", [float("nan"), -0.1, 1.1])
def test_quantile_out_of_range_grouped(quantile: float, per_group: bool) -> None:
    # Read per group, only the last group or window gets the bad fraction.
    lf = pl.LazyFrame({"g": [1, 1, 2], "a": [1, 2, 3], "q": [0.5, 0.5, quantile]})
    fraction = pl.col("q").last() if per_group else pl.lit(quantile)
    expr = pl.col("a").quantile(fraction, "nearest")
    for q in [
        lf.select(expr.over("g")),
        lf.group_by("g").agg(expr),
        lf.group_by("g").agg(pl.lit(3).quantile(fraction)),
        lf.with_row_index("t").rolling("t", period="2i").agg(expr),
    ]:
        with pytest.raises(ComputeError, match=r"between 0\.0 and 1\.0"):
            q.collect()


@pytest.mark.parametrize("op", ["quantile", "approx_quantile"])
@pytest.mark.parametrize("quantile", [float("nan"), -0.1, 1.1, [0.5, 1.1], [None, 1.1]])
def test_quantile_out_of_range_literal_empty(
    op: str, quantile: float | list[float] | pl.Expr
) -> None:
    # Planning checks a literal fraction, so every engine raises without any rows.
    lf = pl.LazyFrame(schema={"g": pl.Int64, "a": pl.Int64})
    expr = getattr(pl.col("a"), op)(quantile)
    for q in [lf.select(expr), lf.select(expr.over("g")), lf.group_by("g").agg(expr)]:
        with pytest.raises(ComputeError, match=r"between 0\.0 and 1\.0"):
            q.collect_schema()


@pytest.mark.parametrize("op", ["quantile", "approx_quantile"])
def test_quantile_str_fraction(op: str) -> None:
    lf = pl.LazyFrame({"g": [1, 1, 2], "a": [1, 2, 3], "s": ["0.5", "0.5", "0.5"]})
    for fraction in [pl.lit("0.5"), pl.lit(["0.5"]), pl.col("s").first()]:
        expr = getattr(pl.col("a"), op)(fraction)
        for q in [
            lf.select(expr),
            lf.select(expr.over("g")),
            lf.group_by("g").agg(expr),
        ]:
            with pytest.raises(
                SchemaError, match="expected expression of dtype 'numeric'"
            ):
                q.collect_schema()
    # A Python string names a column, as in every expression.
    with pytest.raises(ColumnNotFoundError):
        lf.select(getattr(pl.col("a"), op)("0.5")).collect_schema()


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize("op", ["quantile", "approx_quantile"])
def test_quantile_null_fraction_grouped(op: str, engine: EngineType) -> None:
    lf = pl.LazyFrame(
        {
            "t": [0, 1, 2, 3],
            "g": [1, 1, 2, 2],
            "a": [1, 2, 3, 4],
            "q": [None, None, 1.0, 1.0],
        }
    )
    expr = getattr(pl.col("a"), op)(pl.col("q").first())
    literal = getattr(pl.lit(3), op)(pl.col("q").first())
    null_literal = getattr(pl.col("a"), op)(pl.lit(None, dtype=pl.Float64))
    gb = lf.group_by("g", maintain_order=True)
    rolling = lf.with_row_index().rolling("index", period="2i")
    # The last window is empty, so its fraction is null although `q` has no nulls.
    empty_window = (
        lf.drop_nulls().with_row_index().rolling("index", period="1i", offset="0i")
    )
    lists = pl.LazyFrame({"l": [[None, 1.0], [1.0, 0.0]]})
    first_element = getattr(pl.element(), op)(pl.element().first())
    for q, expected in [
        (gb.agg(expr), [None, 4]),
        (gb.agg(literal), [None, 3]),
        (gb.agg(null_literal), [None, None]),
        (lf.select(expr.over("g")), [None, None, 4, 4]),
        (rolling.agg(getattr(pl.col("a"), op)(pl.col("q").last())), [None, None, 3, 4]),
        (empty_window.agg(expr), [4, None]),
        (lf.group_by_dynamic("t", every="2i").agg(expr), [None, 4]),
        (lists.select(pl.col("l").list.eval(first_element)), [[None], [1.0]]),
    ]:
        out = q.collect(engine=engine)
        assert out.get_columns()[-1].to_list() == expected
        assert q.collect_schema() == out.schema


def test_approx_quantile_null_in_fraction_list_grouped() -> None:
    lf = pl.LazyFrame({"g": [1, 2], "a": [1, 2], "q": [None, 0.5]})
    null_list = pl.when(pl.col("q").is_not_null()).then(pl.concat_list("q", "q"))
    for fraction, expected in [
        (null_list, [None, [2, 2]]),
        (pl.concat_list("q", pl.lit(0.5)), [[None, 1], [2, 2]]),
    ]:
        expr = pl.col("a").approx_quantile(fraction.first())
        out = lf.group_by("g", maintain_order=True).agg(expr).collect()
        assert out["a"].to_list() == expected


@pytest.mark.parametrize("op", ["quantile", "approx_quantile"])
def test_quantile_null_literal_empty(op: str) -> None:
    lf = pl.LazyFrame(schema={"g": pl.Int64, "a": pl.Int64})
    expr = getattr(pl.col("a"), op)(pl.lit(None))
    list_expr = getattr(pl.col("a"), op)(pl.lit([None, 0.5]))
    for q in [
        lf.select(expr),
        lf.select(expr.over("g")),
        lf.group_by("g").agg(expr),
        lf.select(list_expr),
    ]:
        assert q.collect_schema() == q.collect().schema


@pytest.mark.parametrize("op", ["quantile", "approx_quantile"])
@pytest.mark.parametrize(
    "quantile", [True, [True, False], pl.col("b"), date(1970, 1, 1)]
)
def test_quantile_non_numeric_fraction(op: str, quantile: Any) -> None:
    lf = pl.LazyFrame(schema={"g": pl.Int64, "a": pl.Int64, "b": pl.Boolean})
    expr = getattr(pl.col("a"), op)(quantile)
    for q in [lf.select(expr), lf.select(expr.over("g")), lf.group_by("g").agg(expr)]:
        with pytest.raises(SchemaError, match="expected expression of dtype 'numeric'"):
            q.collect_schema()


@pytest.mark.parametrize("quantile", [True, [True, False], date(1970, 1, 1), "0.5"])
def test_series_quantile_non_numeric_fraction(quantile: Any) -> None:
    with pytest.raises(SchemaError, match="expected expression of dtype 'numeric'"):
        pl.Series([1, 2, 3]).quantile(quantile)


@pytest.mark.parametrize("quantile", [float("nan"), 1.5, [0.5, 1.5]])
def test_series_quantile_invalid_fraction(quantile: Any) -> None:
    s = pl.Series([1, 2, 3])
    with pytest.raises(ComputeError, match=r"between 0\.0 and 1\.0"):
        s.quantile(quantile)
    with pytest.raises(ComputeError, match=r"between 0\.0 and 1\.0"):
        s.approx_quantile(quantile)


@pytest.mark.parametrize(
    "quantile",
    [[0, 0.5], (0, 0.5), np.array([0, 0.5]), pl.Series([0.0, 0.5]), range(2)],
)
def test_quantile_python_fraction_list(quantile: Any) -> None:
    s = pl.Series("a", [1, 2, 3, 4])
    expected = [1, 4] if isinstance(quantile, range) else [1, 3]
    assert s.quantile(quantile) == expected
    assert s.approx_quantile(quantile) == expected
    assert s.to_frame().quantile(quantile).item().to_list() == expected
    for op in ["quantile", "approx_quantile"]:
        out = s.to_frame().select(getattr(pl.col("a"), op)(quantile))
        assert out.item().to_list() == expected


@pytest.mark.parametrize("quantile", [np.array(0.5), np.float32(0.5), Fraction(1, 2)])
def test_quantile_python_fraction_scalar(quantile: Any) -> None:
    s = pl.Series("a", [1, 2, 3, 4])
    assert s.quantile(quantile) == 3.0
    assert s.approx_quantile(quantile) == 3
    assert s.to_frame().quantile(quantile).item() == 3
    for op in ["quantile", "approx_quantile"]:
        assert s.to_frame().select(getattr(pl.col("a"), op)(quantile)).item() == 3


@pytest.mark.parametrize(
    "values", [pl.Series([True, False, True, None]), pl.Series([None] * 4)]
)
def test_quantile_bool_null_like_median(values: pl.Series) -> None:
    lf = pl.LazyFrame({"g": [1, 1, 1, 2], "b": values})
    contexts: list[Callable[[pl.Expr], pl.LazyFrame]] = [
        lambda e: lf.select(e),
        lambda e: lf.select(e.over("g")),
        lambda e: lf.group_by("g", maintain_order=True).agg(e),
    ]
    for f in contexts:
        q = f(pl.col("b").quantile(0.5, "linear"))
        assert_frame_equal(q.collect(), f(pl.col("b").median()).collect())
        assert q.collect_schema() == q.collect().schema


@pytest.mark.parametrize("quantile", [-0.1, 1.1])
def test_approx_quantile_out_of_range(quantile: float) -> None:
    s = pl.Series("a", [1.0, 2.0, 3.0])
    with pytest.raises(ComputeError, match=r"between 0\.0 and 1\.0"):
        s.to_frame().select(pl.col("a").approx_quantile(quantile))


def _shuffled(n: int) -> list[float]:
    return np.random.default_rng(0).permutation(n).astype(float).tolist()  # type: ignore[no-any-return]


# The rank `quantile` asks for out of `n` items. Ties round toward infinity,
# so this is not Python's banker's rounding.
def _rank(quantile: float, n: int) -> int:
    return math.floor(quantile * (n - 1) + 0.5)


@pytest.mark.slow
@pytest.mark.parametrize("method", APPROX_QUANTILE_METHODS)
def test_approx_quantile_is_monotone(method: ApproxQuantileMethod) -> None:
    # An error this loose keeps the sketches small, so 2_000 items already
    # compact many times over for every method.
    df = pl.DataFrame({"a": _shuffled(2_000)})
    results = df.select(
        pl.col("a").approx_quantile(q, error=0.1, method=method).alias(f"q{i}")
        for i, q in enumerate([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0])
    ).row(0)
    assert list(results) == sorted(results)


@pytest.mark.slow
def test_approx_quantile_is_monotone_around_median() -> None:
    # `req_both` answers below and above 0.5 from two separate sketches; the
    # other methods never split there.
    df = pl.DataFrame({"a": _shuffled(2_000)})
    quantiles = [0.49, 0.499999, 0.5, 0.500001, 0.51]
    results = df.select(
        pl.col("a").approx_quantile(quantiles, error=0.1, method="req_both")
    )["a"].explode()
    assert results.to_list() == sorted(results.to_list())


@pytest.mark.parametrize("method", APPROX_QUANTILE_METHODS)
def test_approx_quantile_smallest_error(method: ApproxQuantileMethod) -> None:
    s = pl.Series("a", [float(i) for i in range(20)])
    got = (
        s.to_frame()
        .select(
            pl.col("a").approx_quantile(
                [0.0, 0.5, 1.0], error=2**-32, method=method, error_tightness="formal"
            )
        )["a"]
        .explode()
    )
    assert got.to_list() == [0.0, 10.0, 19.0]


@pytest.mark.parametrize("method", APPROX_QUANTILE_METHODS)
def test_approx_quantile_lossless_rank(method: ApproxQuantileMethod) -> None:
    for n in range(4, 16):
        quantiles = [0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0]
        s = pl.Series("a", _shuffled(n), dtype=pl.Float64)
        got = (
            s.to_frame()
            .select(
                pl.col("a").approx_quantile(
                    quantiles, error=2**-32, method=method, error_tightness="formal"
                )
            )["a"]
            .explode()
        )
        assert got.to_list() == [float(_rank(q, n)) for q in quantiles]


@pytest.mark.slow
def test_approx_quantile_protected_tail_is_exact() -> None:
    # This is what picking a method buys: `req_lo` keeps the low ranks exact and
    # `req_hi` the high ranks, where `kll` spreads its error evenly instead.
    n = 5_000
    df = pl.DataFrame({"a": _shuffled(n)})
    got = df.select(
        pl.col("a")
        .approx_quantile(quantile, error=0.1, method=method)  # type: ignore[arg-type]
        .alias(f"{method}{quantile}")
        for method, quantile in (
            ("req_lo", 0.0),
            ("req_both", 0.0),
            ("req_hi", 1.0),
            ("req_both", 1.0),
        )
    ).row(0)
    assert got == (0.0, 0.0, float(n - 1), float(n - 1))


@pytest.mark.parametrize("method", APPROX_QUANTILE_METHODS)
def test_approx_quantile_group_by_is_exact(
    method: ApproxQuantileMethod, plmonkeypatch: PlMonkeyPatch
) -> None:
    # More groups than the hot table holds, so this covers the eviction and
    # pre-aggregate paths of the streaming group-by. Every group still fits in a
    # sketch, so the estimate is the exact rank.
    plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "2")
    plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "2")
    groups, per_group = 10, 5
    df = pl.DataFrame(
        {
            "a": _shuffled(per_group) * groups,
            "g": [g for g in range(groups) for _ in range(per_group)],
        }
    )
    quantiles = [0.0, 0.25, 0.5, 1.0]
    # Lazy, so that the streaming engine picks this up when it is the one under test.
    result = (
        df.lazy()
        .group_by("g")
        .agg(pl.col("a").approx_quantile(quantiles, method=method))
        .sort("g")
        .collect()
    )

    expected = [float(_rank(q, per_group)) for q in quantiles]
    assert result["g"].to_list() == list(range(groups))
    assert result["a"].to_list() == [expected] * groups


@pytest.mark.parametrize("method", APPROX_QUANTILE_METHODS)
def test_approx_quantile_expression_quantile(method: ApproxQuantileMethod) -> None:
    # The quantile comes from an aggregation of its own, so it is only known
    # once the input is exhausted.
    n = 20
    df = pl.DataFrame(
        {
            "a": _shuffled(n) * 2,
            "g": [0] * n + [1] * n,
            "q": [0.25] * n + [0.75] * n,
        }
    )
    whole = df.select(pl.col("a").approx_quantile(pl.col("q").mean(), method=method))
    assert whole.item() == float(_rank(0.5, n))

    per_group = (
        df.group_by("g")
        .agg(pl.col("a").approx_quantile(pl.col("q").first(), method=method))
        .sort("g")["a"]
        .to_list()
    )
    assert per_group == [float(_rank(0.25, n)), float(_rank(0.75, n))]


@pytest.mark.slow
@pytest.mark.parametrize("method", APPROX_QUANTILE_METHODS)
def test_approx_quantile_merged_rank_error(method: ApproxQuantileMethod) -> None:
    # `n` must stay at `build_sketch`'s `THREAD_BOUNDARY`, or a release build
    # never takes the parallel merge path this test is here for.
    n, error, quantile = 100_000, 0.01, 0.5
    values = _shuffled(n)
    got = (
        pl.DataFrame({"a": values})
        .select(pl.col("a").approx_quantile(quantile, error=error, method=method))
        .item()
    )

    # `values` is a permutation of `0..n`, so an item's rank is its own value.
    assert got in values
    assert abs(got - _rank(quantile, n)) / n <= error


def test_approx_quantile_small_morsels(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "100")
    # Large enough for KLL to switch to its sampler.
    n, error, quantile = 400_000, 0.01, 0.5
    values = _shuffled(n)
    with_nulls = [v for pair in zip(values, [None] * n, strict=True) for v in pair]
    got = (
        pl.LazyFrame({"a": with_nulls})
        .select(pl.col("a").approx_quantile(quantile, error=error, method="kll"))
        .collect()
        .item()
    )

    assert got in values
    # `error` holds in 99.7% of runs; twice it keeps the test from flaking.
    assert abs(got - _rank(quantile, n)) / n <= 2 * error


@pytest.mark.slow
@given(
    values=st.lists(
        st.floats(allow_nan=False, allow_infinity=False, width=64),
        min_size=1,
        max_size=1_000,
    ),
    quantile=st.floats(min_value=0.0, max_value=1.0),
    method=st.sampled_from(APPROX_QUANTILE_METHODS),
    error=st.sampled_from([0.01, 0.1, 0.5]),
)
def test_approx_quantile_rank_error(
    values: list[float],
    quantile: float,
    method: ApproxQuantileMethod,
    error: float,
) -> None:
    s = pl.Series("a", values, dtype=pl.Float64)
    got = (
        s.to_frame()
        .select(pl.col("a").approx_quantile(quantile, error=error, method=method))
        .item()
    )

    # The sketch only ever returns an item it actually saw.
    assert got in values

    # And that item sits within `error` of the requested rank. Duplicates make
    # the rank an interval rather than a point, so measure the distance to it.
    # The 2/n slack absorbs the rounding of `quantile * (n - 1)` on short inputs.
    n = len(values)
    ordered = sorted(values)
    lo = bisect_left(ordered, got)
    hi = bisect_right(ordered, got) - 1
    want_rank = round(quantile * (n - 1))
    distance = max(0, lo - want_rank, want_rank - hi)
    assert distance / n <= error + 2 / n


@pytest.mark.parametrize("fn", [pl.Expr.quantile, pl.Expr.approx_quantile])
def test_quantile_varying_quantiles_unsupported(
    fn: Callable[[pl.Expr, pl.Expr], pl.Expr],
) -> None:
    df = pl.DataFrame({"a": [1.0, 2.0, 3.0], "q": [0.1, 0.5, 0.9]})

    with pytest.raises(ShapeError, match="'quantile' must be a scalar value"):
        df.select(fn(pl.col("a"), pl.col("q")))


def test_mean_overflow() -> None:
    mean = pl.Series([9_223_372_036_854_775_800, 100]).mean()
    assert isinstance(mean, float)
    assert np.isclose(mean, 4.611686018427388e18)


def test_mean_null_simd() -> None:
    for dtype in [int, float]:
        df = (
            pl.Series(np.random.randint(0, 100, 1000))
            .cast(dtype)
            .to_frame("a")
            .select(pl.when(pl.col("a") > 40).then(pl.col("a")))
        )

        s = df["a"]
        assert s.mean() == s.to_pandas().mean()


def test_literal_group_agg_chunked_7968() -> None:
    df = pl.DataFrame({"A": [1, 1], "B": [1, 3]})
    ser = pl.concat([pl.Series([3]), pl.Series([4, 5])], rechunk=False)

    assert_frame_equal(
        df.group_by("A").agg(pl.col("B").search_sorted(ser)),
        pl.DataFrame(
            [
                pl.Series("A", [1], dtype=pl.Int64),
                pl.Series("B", [[1, 2, 2]], dtype=pl.List(pl.get_index_type())),
            ]
        ),
    )


def test_duration_function_literal() -> None:
    df = pl.DataFrame(
        {
            "A": ["x", "x", "y", "y", "y"],
            "T": pl.datetime_range(
                date(2022, 1, 1), date(2022, 5, 1), interval="1mo", eager=True
            ),
            "S": [1, 2, 4, 8, 16],
        }
    )

    result = df.group_by("A", maintain_order=True).agg(
        (pl.col("T").max() + pl.duration(seconds=1)) - pl.col("T")
    )

    # this checks if the `pl.duration` is flagged as AggState::Literal
    expected = pl.DataFrame(
        {
            "A": ["x", "y"],
            "T": [
                [timedelta(days=31, seconds=1), timedelta(seconds=1)],
                [
                    timedelta(days=61, seconds=1),
                    timedelta(days=30, seconds=1),
                    timedelta(seconds=1),
                ],
            ],
        }
    )
    assert_frame_equal(result, expected)


def test_string_par_materialize_8207() -> None:
    df = pl.LazyFrame(
        {
            "a": ["a", "b", "d", "c", "e"],
            "b": ["P", "L", "R", "T", "a long string"],
        }
    )

    assert df.group_by(["a"]).agg(pl.min("b")).sort("a").collect().to_dict(
        as_series=False
    ) == {
        "a": ["a", "b", "c", "d", "e"],
        "b": ["P", "L", "T", "R", "a long string"],
    }


def test_online_variance() -> None:
    df = pl.DataFrame(
        {
            "id": [1] * 5,
            "no_nulls": [1, 2, 3, 4, 5],
            "nulls": [1, None, 3, None, 5],
        }
    )

    assert_frame_equal(
        df.group_by("id")
        .agg(pl.all().exclude("id").std())
        .select(["no_nulls", "nulls"]),
        df.select(pl.all().exclude("id").std()),
    )


def test_implode_and_agg() -> None:
    df = pl.DataFrame({"type": ["water", "fire", "water", "earth"]})

    assert_frame_equal(
        df.group_by("type").agg(pl.col("type").implode().first().alias("foo")),
        pl.DataFrame(
            {
                "type": ["water", "fire", "earth"],
                "foo": [["water", "water"], ["fire"], ["earth"]],
            }
        ),
        check_row_order=False,
    )

    # implode + function should be allowed in group_by
    assert df.group_by("type", maintain_order=True).agg(
        pl.col("type").implode().list.head().alias("foo")
    ).to_dict(as_series=False) == {
        "type": ["water", "fire", "earth"],
        "foo": [["water", "water"], ["fire"], ["earth"]],
    }
    assert df.select(pl.col("type").implode().list.head(1).over("type")).to_dict(
        as_series=False
    ) == {"type": [["water"], ["fire"], ["water"], ["earth"]]}


def test_mapped_literal_to_literal_9217() -> None:
    df = pl.DataFrame({"unique_id": ["a", "b"]})
    assert df.group_by(True).agg(
        pl.struct(pl.lit("unique_id").alias("unique_id"))
    ).to_dict(as_series=False) == {
        "literal": [True],
        "unique_id": [{"unique_id": "unique_id"}],
    }


def test_sum_empty_and_null_set() -> None:
    series = pl.Series("a", [], dtype=pl.Float32)
    assert series.sum() == 0

    series = pl.Series("a", [None], dtype=pl.Float32)
    assert series.sum() == 0

    df = pl.DataFrame(
        {"a": [None, None, None], "b": [1, 1, 1]},
        schema={"a": pl.Float32, "b": pl.Int64},
    )
    assert df.select(pl.sum("a")).item() == 0.0
    assert df.group_by("b").agg(pl.sum("a"))["a"].item() == 0.0


def test_horizontal_sum_null_to_identity() -> None:
    assert pl.DataFrame({"a": [1, 5], "b": [10, None]}).select(
        pl.sum_horizontal(["a", "b"])
    ).to_series().to_list() == [11, 5]


def test_horizontal_sum_bool_dtype() -> None:
    out = pl.DataFrame({"a": [True, False]}).select(pl.sum_horizontal("a"))
    assert_frame_equal(
        out, pl.DataFrame({"a": pl.Series([1, 0], dtype=pl.get_index_type())})
    )


def test_horizontal_sum_in_group_by_15102() -> None:
    nbr_records = 1000
    out = (
        pl.LazyFrame(
            {
                "x": [None, "two", None] * nbr_records,
                "y": ["one", "two", None] * nbr_records,
                "z": [None, "two", None] * nbr_records,
            }
        )
        .select(pl.sum_horizontal(pl.all().is_null()).alias("num_null"))
        .group_by("num_null")
        .len()
        .sort(by="num_null")
        .collect()
    )
    assert_frame_equal(
        out,
        pl.DataFrame(
            {
                "num_null": pl.Series([0, 2, 3], dtype=pl.get_index_type()),
                "len": pl.Series([nbr_records] * 3, dtype=pl.get_index_type()),
            }
        ),
    )


def test_first_last_unit_length_12363() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2],
            "b": [None, None],
        }
    )

    assert df.select(
        pl.all().drop_nulls().first().name.suffix("_first"),
        pl.all().drop_nulls().last().name.suffix("_last"),
    ).to_dict(as_series=False) == {
        "a_first": [1],
        "b_first": [None],
        "a_last": [2],
        "b_last": [None],
    }


def test_binary_op_agg_context_no_simplify_expr_12423() -> None:
    expect = pl.DataFrame({"x": [1], "y": [1]}, schema={"x": pl.Int64, "y": pl.Int32})

    for simplify_expression in (True, False):
        assert_frame_equal(
            expect,
            pl.LazyFrame({"x": [1]})
            .group_by("x")
            .agg(y=pl.lit(1) * pl.lit(1))
            .collect(
                optimizations=pl.QueryOptFlags(simplify_expression=simplify_expression)
            ),
        )


def test_nan_inf_aggregation() -> None:
    df = pl.DataFrame(
        [
            ("both nan", np.nan),
            ("both nan", np.nan),
            ("nan and 5", np.nan),
            ("nan and 5", 5),
            ("nan and null", np.nan),
            ("nan and null", None),
            ("both none", None),
            ("both none", None),
            ("both inf", np.inf),
            ("both inf", np.inf),
            ("inf and null", np.inf),
            ("inf and null", None),
        ],
        schema=["group", "value"],
        orient="row",
    )

    assert_frame_equal(
        df.group_by("group", maintain_order=True).agg(
            min=pl.col("value").min(),
            max=pl.col("value").max(),
            mean=pl.col("value").mean(),
        ),
        pl.DataFrame(
            [
                ("both nan", np.nan, np.nan, np.nan),
                ("nan and 5", 5, 5, np.nan),
                ("nan and null", np.nan, np.nan, np.nan),
                ("both none", None, None, None),
                ("both inf", np.inf, np.inf, np.inf),
                ("inf and null", np.inf, np.inf, np.inf),
            ],
            schema=["group", "min", "max", "mean"],
            orient="row",
        ),
    )


@pytest.mark.parametrize("dtype", [pl.Int16, pl.UInt16])
def test_int16_max_12904(dtype: PolarsDataType) -> None:
    s = pl.Series([None, 1], dtype=dtype)

    assert s.min() == 1
    assert s.max() == 1


def test_agg_filter_over_empty_df_13610() -> None:
    ldf = pl.LazyFrame(
        {
            "a": [1, 1, 1, 2, 3],
            "b": [True, True, True, True, True],
            "c": [None, None, None, None, None],
        }
    )

    out = (
        ldf.drop_nulls()
        .group_by(["a"], maintain_order=True)
        .agg(pl.col("b").filter(pl.col("b").shift(1)))
        .collect()
    )
    expected = pl.DataFrame(schema={"a": pl.Int64, "b": pl.List(pl.Boolean)})
    assert_frame_equal(out, expected)

    df = pl.DataFrame(schema={"a": pl.Int64, "b": pl.Boolean})
    out = df.group_by("a").agg(pl.col("b").filter(pl.col("b").shift()))
    expected = pl.DataFrame(schema={"a": pl.Int64, "b": pl.List(pl.Boolean)})
    assert_frame_equal(out, expected)


@pytest.mark.may_fail_cloud  # reason: output order is defined for this in cloud
@pytest.mark.slow
def test_agg_empty_sum_after_filter_14734() -> None:
    f = (
        pl.DataFrame({"a": [1, 2], "b": [1, 2]})
        .lazy()
        .group_by("a")
        .agg(pl.col("b").filter(pl.lit(False)).sum())
        .collect
    )

    last = f(engine="in-memory")

    # We need both possible output orders, which the in-memory engine gives
    # within 1000 iterations (during testing it usually happens within 10).
    limit = 1000
    i = 0
    while (curr := f(engine="in-memory")).equals(last):
        i += 1
        assert i != limit

    expect = pl.Series("b", [0, 0]).to_frame()
    assert_frame_equal(expect, last.select("b"))
    assert_frame_equal(expect, curr.select("b"))


@pytest.mark.slow
def test_grouping_hash_14749() -> None:
    n_groups = 251
    rows_per_group = 4
    assert (
        pl.DataFrame(
            {
                "grp": np.repeat(np.arange(n_groups), rows_per_group),
                "x": np.tile(np.arange(rows_per_group), n_groups),
            }
        )
        .select(pl.col("x").max().over("grp"))["x"]
        .value_counts()
    ).to_dict(as_series=False) == {"x": [3], "count": [1004]}


@pytest.mark.parametrize(
    ("in_dtype", "out_dtype"),
    [
        (pl.Boolean, pl.Float64),
        (pl.UInt8, pl.Float64),
        (pl.UInt16, pl.Float64),
        (pl.UInt32, pl.Float64),
        (pl.UInt64, pl.Float64),
        (pl.Int8, pl.Float64),
        (pl.Int16, pl.Float64),
        (pl.Int32, pl.Float64),
        (pl.Int64, pl.Float64),
        (pl.Float32, pl.Float32),
        (pl.Float64, pl.Float64),
    ],
)
def test_horizontal_mean_single_column(
    in_dtype: PolarsDataType,
    out_dtype: PolarsDataType,
) -> None:
    out = (
        pl.LazyFrame({"a": pl.Series([1, 0]).cast(in_dtype)})
        .select(pl.mean_horizontal(pl.all()))
        .collect()
    )

    assert_frame_equal(out, pl.DataFrame({"a": pl.Series([1.0, 0.0]).cast(out_dtype)}))


def test_horizontal_mean_in_group_by_15115() -> None:
    nbr_records = 1000
    out = (
        pl.LazyFrame(
            {
                "w": [None, "one", "two", "three"] * nbr_records,
                "x": [None, None, "two", "three"] * nbr_records,
                "y": [None, None, None, "three"] * nbr_records,
                "z": [None, None, None, None] * nbr_records,
            }
        )
        .select(pl.mean_horizontal(pl.all().is_null()).alias("mean_null"))
        .group_by("mean_null")
        .len()
        .sort(by="mean_null")
        .collect()
    )
    assert_frame_equal(
        out,
        pl.DataFrame(
            {
                "mean_null": pl.Series([0.25, 0.5, 0.75, 1.0], dtype=pl.Float64),
                "len": pl.Series([nbr_records] * 4, dtype=pl.get_index_type()),
            }
        ),
    )


def test_group_count_over_null_column_15705() -> None:
    df = pl.DataFrame(
        {"a": [1, 1, 2, 2, 3, 3], "c": [None, None, None, None, None, None]}
    )
    out = df.group_by("a", maintain_order=True).agg(pl.col("c").count())
    assert out["c"].to_list() == [0, 0, 0]


@pytest.mark.release
def test_min_max_2850() -> None:
    # https://github.com/pola-rs/polars/issues/2850
    df = pl.DataFrame(
        {
            "id": [
                130352432,
                130352277,
                130352611,
                130352833,
                130352305,
                130352258,
                130352764,
                130352475,
                130352368,
                130352346,
            ]
        }
    )

    minimum = 130352258
    maximum = 130352833.0

    for _ in range(10):
        permuted = df.sample(fraction=1.0, seed=0)
        computed = permuted.select(
            pl.col("id").min().alias("min"), pl.col("id").max().alias("max")
        )
        assert cast("int", computed[0, "min"]) == minimum
        assert cast("float", computed[0, "max"]) == maximum


def test_multi_arg_structify_15834() -> None:
    df = pl.DataFrame(
        {
            "group": [1, 2, 1, 2],
            "value": [
                0.1973209146402105,
                0.13380719982405365,
                0.6152394463707009,
                0.4558767896005155,
            ],
        }
    )

    assert df.lazy().group_by("group").agg(
        pl.struct(a=1, value=pl.col("value").sum())
    ).collect().sort("group").to_dict(as_series=False) == {
        "group": [1, 2],
        "a": [
            {"a": 1, "value": 0.8125603610109114},
            {"a": 1, "value": 0.5896839894245691},
        ],
    }


def test_filter_aggregation_16642() -> None:
    df = pl.DataFrame(
        {
            "datetime": [
                datetime(2022, 1, 1, 11, 0),
                datetime(2022, 1, 1, 11, 1),
                datetime(2022, 1, 1, 11, 2),
                datetime(2022, 1, 1, 11, 3),
                datetime(2022, 1, 1, 11, 4),
                datetime(2022, 1, 1, 11, 5),
                datetime(2022, 1, 1, 11, 6),
                datetime(2022, 1, 1, 11, 7),
                datetime(2022, 1, 1, 11, 8),
                datetime(2022, 1, 1, 11, 9, 1),
                datetime(2022, 1, 2, 11, 0),
                datetime(2022, 1, 2, 11, 1),
                datetime(2022, 1, 2, 11, 2),
                datetime(2022, 1, 2, 11, 3),
                datetime(2022, 1, 2, 11, 4),
                datetime(2022, 1, 2, 11, 5),
                datetime(2022, 1, 2, 11, 6),
                datetime(2022, 1, 2, 11, 7),
                datetime(2022, 1, 2, 11, 8),
                datetime(2022, 1, 2, 11, 9, 1),
            ],
            "alpha": [
                "A",
                "B",
                "C",
                "D",
                "E",
                "F",
                "G",
                "H",
                "I",
                "J",
                "A",
                "B",
                "C",
                "D",
                "E",
                "F",
                "G",
                "H",
                "I",
                "J",
            ],
            "num": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        }
    )
    grouped = df.group_by(pl.col("datetime").dt.date())

    ts_filter = pl.col("datetime").dt.time() <= pl.time(11, 3)

    report = grouped.agg(pl.col("num").filter(ts_filter).max()).sort("datetime")
    assert report.to_dict(as_series=False) == {
        "datetime": [date(2022, 1, 1), date(2022, 1, 2)],
        "num": [3, 3],
    }


def test_sort_by_over_single_nulls_first() -> None:
    key = [0, 0, 0, 0, 1, 1, 1, 1]
    df = pl.DataFrame(
        {
            "key": key,
            "value": [2, None, 1, 0, 2, None, 1, 0],
        }
    )
    out = df.select(
        pl.all().sort_by("value", nulls_last=False, maintain_order=True).over("key")
    )
    expected = pl.DataFrame(
        {
            "key": key,
            "value": [None, 0, 1, 2, None, 0, 1, 2],
        }
    )
    assert_frame_equal(out, expected)


def test_sort_by_over_single_nulls_last() -> None:
    key = [0, 0, 0, 0, 1, 1, 1, 1]
    df = pl.DataFrame(
        {
            "key": key,
            "value": [2, None, 1, 0, 2, None, 1, 0],
        }
    )
    out = df.select(
        pl.all().sort_by("value", nulls_last=True, maintain_order=True).over("key")
    )
    expected = pl.DataFrame(
        {
            "key": key,
            "value": [0, 1, 2, None, 0, 1, 2, None],
        }
    )
    assert_frame_equal(out, expected)


def test_sort_by_over_multiple_nulls_first() -> None:
    key1 = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    key2 = [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]
    df = pl.DataFrame(
        {
            "key1": key1,
            "key2": key2,
            "value": [1, None, 0, 1, None, 0, 1, None, 0, None, 1, 0],
        }
    )
    out = df.select(
        pl.all()
        .sort_by("value", nulls_last=False, maintain_order=True)
        .over("key1", "key2")
    )
    expected = pl.DataFrame(
        {
            "key1": key1,
            "key2": key2,
            "value": [None, 0, 1, None, 0, 1, None, 0, 1, None, 0, 1],
        }
    )
    assert_frame_equal(out, expected)


def test_sort_by_over_multiple_nulls_last() -> None:
    key1 = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    key2 = [0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1]
    df = pl.DataFrame(
        {
            "key1": key1,
            "key2": key2,
            "value": [1, None, 0, 1, None, 0, 1, None, 0, None, 1, 0],
        }
    )
    out = df.select(
        pl.all()
        .sort_by("value", nulls_last=True, maintain_order=True)
        .over("key1", "key2")
    )
    expected = pl.DataFrame(
        {
            "key1": key1,
            "key2": key2,
            "value": [0, 1, None, 0, 1, None, 0, 1, None, 0, 1, None],
        }
    )
    assert_frame_equal(out, expected)


def test_slice_after_agg() -> None:
    assert_frame_equal(
        pl.select(a=pl.lit(1, dtype=pl.Int64), b=pl.lit(1, dtype=pl.Int64))
        .group_by("a")
        .agg(pl.col("b").first().slice(99, 0)),
        pl.DataFrame({"a": [1], "b": [[]]}, schema_overrides={"b": pl.List(pl.Int64)}),
    )


def test_agg_scalar_empty_groups_20115() -> None:
    assert_frame_equal(
        (
            pl.DataFrame({"key": [123], "value": [456]})
            .group_by("key")
            .agg(pl.col("value").slice(1, 1).first())
        ),
        pl.select(key=pl.lit(123, pl.Int64), value=pl.lit(None, pl.Int64)),
    )


def test_agg_expr_returns_list_type_15574() -> None:
    assert (
        pl.LazyFrame({"a": [1, None], "b": [1, 2]})
        .group_by("b")
        .agg(pl.col("a").drop_nulls())
        .collect_schema()
    ) == {"b": pl.Int64, "a": pl.List(pl.Int64)}


def test_empty_agg_22005() -> None:
    out = (
        pl.concat([pl.LazyFrame({"a": [1, 2]}), pl.LazyFrame({"a": [1, 2]})])
        .limit(0)
        .select(pl.col("a").sum())
    )
    assert_frame_equal(out.collect(), pl.DataFrame({"a": 0}))


@pytest.mark.parametrize("wrap_numerical", [True, False])
@pytest.mark.parametrize("strict_cast", [True, False])
def test_agg_with_filter_then_cast_23682(
    strict_cast: bool, wrap_numerical: bool
) -> None:
    assert_frame_equal(
        pl.DataFrame([{"a": 123, "b": 12}, {"a": 123, "b": 257}])
        .group_by("a")
        .agg(
            pl.col("b")
            .filter(pl.col("b") < 256)
            .cast(pl.UInt8, strict=strict_cast, wrap_numerical=wrap_numerical)
        ),
        pl.DataFrame(
            [{"a": 123, "b": [12]}], schema={"a": pl.Int64, "b": pl.List(pl.UInt8)}
        ),
    )


@pytest.mark.parametrize("wrap_numerical", [True, False])
@pytest.mark.parametrize("strict_cast", [True, False])
def test_agg_with_slice_then_cast_23682(
    strict_cast: bool, wrap_numerical: bool
) -> None:
    assert_frame_equal(
        pl.DataFrame([{"a": 123, "b": 12}, {"a": 123, "b": 257}])
        .group_by("a")
        .agg(
            pl.col("b")
            .slice(0, 1)
            .cast(pl.UInt8, strict=strict_cast, wrap_numerical=wrap_numerical)
        ),
        pl.DataFrame(
            [{"a": 123, "b": [12]}], schema={"a": pl.Int64, "b": pl.List(pl.UInt8)}
        ),
    )


@pytest.mark.parametrize(
    ("op", "expr"),
    [
        ("any", pl.all().cast(pl.Boolean).any()),
        ("all", pl.all().cast(pl.Boolean).all()),
        ("is_empty", pl.all().is_empty()),
        ("is_empty_ignore_nulls", pl.all().is_empty(ignore_nulls=True)),
        ("arg_max", pl.all().arg_max()),
        ("arg_min", pl.all().arg_min()),
        ("min", pl.all().min()),
        ("max", pl.all().max()),
        ("mean", pl.all().mean()),
        ("median", pl.all().median()),
        ("product", pl.all().product()),
        ("quantile", pl.all().quantile(0.5)),
        ("std", pl.all().std()),
        ("var", pl.all().var()),
        ("sum", pl.all().sum()),
        ("first", pl.all().first()),
        ("last", pl.all().last()),
        ("approx_n_unique", pl.all().approx_n_unique()),
        ("bitwise_and", pl.all().bitwise_and()),
        ("bitwise_or", pl.all().bitwise_or()),
        ("bitwise_xor", pl.all().bitwise_xor()),
    ],
)
@pytest.mark.parametrize(
    "df",
    [
        pl.DataFrame({"a": [[10]]}, schema={"a": pl.Array(shape=(1,), inner=pl.Int32)}),
        pl.DataFrame({"a": [[1]]}, schema={"a": pl.Struct(fields={"a": pl.Int32})}),
        pl.DataFrame({"a": [True]}, schema={"a": pl.Boolean}),
        pl.DataFrame({"a": ["a"]}, schema={"a": pl.Categorical}),
        pl.DataFrame({"a": [b"a"]}, schema={"a": pl.Binary}),
        pl.DataFrame({"a": ["a"]}, schema={"a": pl.Utf8}),
        pl.DataFrame({"a": [10]}, schema={"a": pl.Int32}),
        pl.DataFrame({"a": [10]}, schema={"a": pl.Float16}),
        pl.DataFrame({"a": [10]}, schema={"a": pl.Float32}),
        pl.DataFrame({"a": [10]}, schema={"a": pl.Float64}),
        pl.DataFrame({"a": [10]}, schema={"a": pl.Int128}),
        pl.DataFrame({"a": [10]}, schema={"a": pl.UInt128}),
        pl.DataFrame({"a": ["a"]}, schema={"a": pl.String}),
        pl.DataFrame({"a": [None]}, schema={"a": pl.Null}),
        pl.DataFrame({"a": [10]}, schema={"a": pl.Decimal()}),
        pl.DataFrame({"a": [datetime.now()]}, schema={"a": pl.Datetime}),
        pl.DataFrame({"a": [date.today()]}, schema={"a": pl.Date}),
        pl.DataFrame({"a": [timedelta(seconds=10)]}, schema={"a": pl.Duration}),
    ],
)
@pytest.mark.parametrize("grouped", [False, True])
def test_agg_invalid_same_engines_behavior(
    op: str, expr: pl.Expr, df: pl.DataFrame, grouped: bool
) -> None:
    # If the in-memory engine produces a good result, then the streaming engine
    # should also produce a good result, and then it should match the in-memory result.

    if isinstance(df.schema["a"], pl.Struct) and op in {"any", "all"}:
        # TODO: Remove this exception when #24509 is resolved
        pytest.skip("polars/#24509")

    inmemory_result, inmemory_error = None, None
    streaming_result, streaming_error = None, None

    try:
        if grouped:
            inmemory_result = df.group_by("a").agg(expr)
        else:
            inmemory_result = df.select(expr)
    except pl.exceptions.PolarsError as e:
        inmemory_error = e

    try:
        if grouped:
            streaming_result = (
                df.lazy().group_by("a").agg(expr).collect(engine="streaming")
            )
        else:
            streaming_result = df.lazy().select(expr).collect(engine="streaming")
    except pl.exceptions.PolarsError as e:
        streaming_error = e

    assert (streaming_error is None) == (inmemory_error is None), (
        f"mismatch in errors for: {streaming_error} != {inmemory_error}"
    )
    if inmemory_error:
        assert streaming_error, (
            f"streaming engine did not error (expected in-memory error: {inmemory_error})"
        )
        assert streaming_error.__class__ == inmemory_error.__class__

    if not inmemory_error:
        assert streaming_result is not None
        assert inmemory_result is not None
        assert_frame_equal(streaming_result, inmemory_result)


@pytest.mark.parametrize(
    ("op", "expr"),
    [
        ("sum", pl.all().sum()),
        ("mean", pl.all().mean()),
        ("median", pl.all().median()),
        ("std", pl.all().std()),
        ("var", pl.all().var()),
        ("quantile", pl.all().quantile(0.5)),
        ("cum_sum", pl.all().cum_sum()),
    ],
)
@pytest.mark.parametrize(
    "df",
    [
        pl.DataFrame({"a": [[10]]}, schema={"a": pl.Array(shape=(1), inner=pl.Int32)}),
        pl.DataFrame({"a": [[1]]}, schema={"a": pl.Struct(fields={"a": pl.Int32})}),
        pl.DataFrame({"a": ["a"]}, schema={"a": pl.Categorical}),
        pl.DataFrame({"a": [b"a"]}, schema={"a": pl.Binary}),
        pl.DataFrame({"a": ["a"]}, schema={"a": pl.Utf8}),
        pl.DataFrame({"a": ["a"]}, schema={"a": pl.String}),
    ],
)
def test_invalid_agg_dtypes_should_raise(
    op: str, expr: pl.Expr, df: pl.DataFrame
) -> None:
    with pytest.raises(
        pl.exceptions.PolarsError, match=rf"`{op}` operation not supported for dtype"
    ):
        df.select(expr)
    with pytest.raises(
        pl.exceptions.PolarsError, match=rf"`{op}` operation not supported for dtype"
    ):
        df.lazy().select(expr).collect(engine="streaming")


@pytest.mark.parametrize(
    "dtype",
    [pl.Date, pl.Datetime, pl.Time, pl.Categorical, pl.Enum(["a", "b"])],
)
def test_sum_unsupported_dtype_raises_in_all_contexts(dtype: pl.DataType) -> None:
    values = ["a", "b"] if dtype in (pl.Categorical, pl.Enum) else [0, 1]
    lf = pl.LazyFrame({"g": [1, 1], "v": pl.Series(values).cast(dtype)})
    expr = pl.col("v").sum()
    for q in [lf.select(expr), lf.group_by("g").agg(expr), lf.select(expr.over("g"))]:
        with pytest.raises(
            InvalidOperationError, match="`sum` operation not supported for dtype"
        ):
            q.collect_schema()


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=1,
        max_size=1,
        excluded_dtypes=[
            # TODO: polars/#24936
            pl.Struct,
        ],
    )
)
def test_single(df: pl.DataFrame) -> None:
    q = df.lazy().select(pl.all(ignore_nulls=False).item())
    assert_frame_equal(q.collect(), df)
    assert_frame_equal(q.collect(engine="streaming"), df)


@pytest.mark.slow
@given(df=dataframes(max_size=0))
def test_single_empty(df: pl.DataFrame) -> None:
    q = df.lazy().select(pl.all().item())
    match = "aggregation 'item' expected a single value, got none"
    with pytest.raises(pl.exceptions.ComputeError, match=match):
        q.collect()
    with pytest.raises(pl.exceptions.ComputeError, match=match):
        q.collect(engine="streaming")


@pytest.mark.slow
@given(df=dataframes(min_size=2))
def test_item_too_many(df: pl.DataFrame) -> None:
    q = df.lazy().select(pl.all(ignore_nulls=False).item())
    match = f"aggregation 'item' expected a single value, got {df.height} values"
    with pytest.raises(pl.exceptions.ComputeError, match=match):
        q.collect()
    with pytest.raises(pl.exceptions.ComputeError, match=match):
        q.collect(engine="streaming")


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=1,
        max_size=1,
        excluded_dtypes=[
            # TODO: polars/#24936
            pl.Struct,
        ],
    )
)
def test_item_on_groups(df: pl.DataFrame) -> None:
    df = df.with_columns(pl.col("col0").alias("key"))
    q = df.lazy().group_by("col0").agg(pl.all(ignore_nulls=False).item())
    assert_frame_equal(q.collect(), df)
    assert_frame_equal(q.collect(engine="streaming"), df)


@pytest.mark.parametrize("value", [2.0, "x", True])
def test_item_on_groups_null_29780(value: Any) -> None:
    dtype = pl.Series([value]).dtype
    df = pl.DataFrame({"g": [1, 2], "a": [None, value]})

    q = df.lazy().group_by("g").agg(pl.col("a").item()).sort("g")
    assert_frame_equal(q.collect(), df)

    q = df.lazy().select(pl.col("a").item().over("g"))
    assert_frame_equal(q.collect(), df.select("a"))

    for values, allow_empty, expected in [
        ([None, value], False, "a single value"),
        ([None, None], True, "no or a single value"),
    ]:
        lf = pl.LazyFrame({"g": [1, 1], "a": values}, schema_overrides={"a": dtype})
        q = lf.group_by("g").agg(pl.col("a").item(allow_empty=allow_empty))
        match = f"aggregation 'item' expected {expected}, got 2 values"
        with pytest.raises(ComputeError, match=match):
            q.collect()


def test_item_on_groups_empty() -> None:
    df = pl.DataFrame({"col0": [[]]})
    q = df.lazy().select(pl.all().list.item())
    match = "aggregation 'item' expected a single value, got none"
    with pytest.raises(pl.exceptions.ComputeError, match=match):
        q.collect()
    with pytest.raises(pl.exceptions.ComputeError, match=match):
        q.collect(engine="streaming")


def test_item_on_groups_too_many() -> None:
    df = pl.DataFrame({"col0": [[1, 2, 3]]})
    q = df.lazy().select(pl.all().list.item())
    match = "aggregation 'item' expected a single value, got 3 values"
    with pytest.raises(pl.exceptions.ComputeError, match=match):
        q.collect()
    with pytest.raises(pl.exceptions.ComputeError, match=match):
        q.collect(engine="streaming")


def test_all_any_on_list_raises_error() -> None:
    # Ensure boolean reductions on non-boolean columns raise an error.
    # (regression for #24942).
    lf = pl.LazyFrame({"x": [[True]]}, schema={"x": pl.List(pl.Boolean)})

    # for in-memory engine
    for expr in (pl.col("x").all(), pl.col("x").any()):
        with pytest.raises(
            pl.exceptions.InvalidOperationError, match=r"expected boolean"
        ):
            lf.select(expr).collect()

    # for streaming engine
    for expr in (pl.col("x").all(), pl.col("x").any()):
        with pytest.raises(
            pl.exceptions.InvalidOperationError, match=r"expected boolean"
        ):
            lf.select(expr).collect(engine="streaming")


@pytest.mark.parametrize("null_endpoints", [True, False])
@pytest.mark.parametrize("ignore_nulls", [True, False])
@pytest.mark.parametrize(
    ("dtype", "first_value", "last_value"),
    [
        # Struct
        (
            pl.Struct({"x": pl.Enum(["c0", "c1"]), "y": pl.Float32}),
            {"x": "c0", "y": 1.2},
            {"x": "c1", "y": 3.4},
        ),
        # List
        (pl.List(pl.UInt8), [1], [2]),
        # Array
        (pl.Array(pl.Int16, 2), [1, 2], [3, 4]),
        # Date (logical test)
        (pl.Date, date(2025, 1, 1), date(2025, 1, 2)),
        # Float (primitive test)
        (pl.Float32, 1.0, 2.0),
    ],
)
def test_first_last_nested(
    null_endpoints: bool,
    ignore_nulls: bool,
    dtype: PolarsDataType,
    first_value: Any,
    last_value: Any,
) -> None:
    s = pl.Series([first_value, last_value], dtype=dtype)
    if null_endpoints:
        # Test the case where the first/last value is null
        null = pl.Series([None], dtype=dtype)
        s = pl.concat((null, s, null))

    lf = pl.LazyFrame({"a": s})

    # first
    result = lf.select(pl.col("a").first(ignore_nulls=ignore_nulls)).collect()
    expected = pl.DataFrame(
        {
            "a": pl.Series(
                [None if null_endpoints and not ignore_nulls else first_value],
                dtype=dtype,
            )
        }
    )
    assert_frame_equal(result, expected)

    # last
    result = lf.select(pl.col("a").last(ignore_nulls=ignore_nulls)).collect()
    expected = pl.DataFrame(
        {
            "a": pl.Series(
                [None if null_endpoints and not ignore_nulls else last_value],
                dtype=dtype,
            ),
        }
    )
    assert_frame_equal(result, expected)


def test_struct_enum_agg_streaming_24936() -> None:
    s = (
        pl.Series(
            "a",
            [{"f0": "c0"}],
            dtype=pl.Struct({"f0": pl.Enum(categories=["c0"])}),
        ),
    )
    df = pl.DataFrame(s)

    q = df.lazy().select(pl.all(ignore_nulls=False).first())
    assert_frame_equal(q.collect(), df)


def test_sum_inf_not_nan_25849() -> None:
    data = [10.0, None, 10.0, 10.0, 10.0, 10.0, float("inf"), 10.0, 10.0]
    df = pl.DataFrame({"x": data, "g": ["X"] * len(data)})
    assert df.group_by("g").agg(pl.col("x").sum())["x"].item() == float("inf")


COLS = ["flt", "dec", "int", "str", "cat", "enum", "date", "dt"]


@pytest.mark.parametrize(
    "agg_funcs", [(pl.Expr.min_by, pl.Expr.min), (pl.Expr.max_by, pl.Expr.max)]
)
@pytest.mark.parametrize("by_col", COLS)
def test_min_max_by(agg_funcs: Any, by_col: str) -> None:
    agg_by, agg = agg_funcs
    df = pl.DataFrame(
        {
            "flt": [3.0, 2.0, float("nan"), 5.0, None, 4.0],
            "dec": [3, 2, None, 5, None, 4],
            "int": [3, 2, None, 5, None, 4],
            "str": ["c", "b", None, "e", None, "d"],
            "cat": ["c", "b", None, "e", None, "d"],
            "enum": ["c", "b", None, "e", None, "d"],
            "date": [
                date(2023, 3, 3),
                date(2023, 2, 2),
                None,
                date(2023, 5, 5),
                None,
                date(2023, 4, 4),
            ],
            "dt": [
                datetime(2023, 3, 3),
                datetime(2023, 2, 2),
                None,
                datetime(2023, 5, 5),
                None,
                datetime(2023, 4, 4),
            ],
            "array": [
                [1, 2],
                [None, 1],
                [7, 1],
                [1, 4],
                None,
                [7, None],
            ],
            "list": [
                [1],
                [None, 1],
                [1, 2],
                [7],
                None,
                [7, None],
            ],
            "struct": [
                {"x": 1, "y": "abc"},
                {"x": 7, "y": "xyz"},
                {"x": 7, "y": ""},
                {"x": 1, "y": None},
                {"x": None, "y": ""},
                {"x": 8, "y": "z"},
            ],
            "g": [1, 1, 1, 2, 2, 2],
        },
        schema_overrides={
            "dec": pl.Decimal(scale=5),
            "cat": pl.Categorical,
            "enum": pl.Enum(["a", "b", "c", "d", "e", "f"]),
            "array": pl.Array(pl.Int8, 2),
        },
    )

    result = df.select([agg_by(pl.col(c), pl.col(by_col)) for c in COLS])
    expected = df.select([agg(pl.col(c)) for c in COLS])
    assert_frame_equal(result, expected)

    result = df.group_by("g").agg([agg_by(pl.col(c), pl.col(by_col)) for c in COLS])
    expected = df.group_by("g").agg([agg(pl.col(c)) for c in COLS])
    assert_frame_equal(result, expected, check_row_order=False)


def test_group_by_categorical_min_max_25906() -> None:
    df = pl.Series(["a", "b"], dtype=pl.Categorical).to_frame("cat")
    df = df.with_columns(g=1)
    result = df.group_by("g").agg(pl.col.cat.min())
    assert result["cat"].item() == "a"
    result = df.group_by("g").agg(pl.col.cat.max())
    assert result["cat"].item() == "b"


@pytest.mark.parametrize(("agg", "expected"), [("max", 2), ("min", 0)])
def test_grouped_minmax_after_reverse_on_sorted_column_26141(
    agg: str, expected: int
) -> None:
    df = pl.DataFrame({"a": [0, 1, 2]}).sort("a")

    expr = getattr(pl.col("a").reverse(), agg)()
    out = df.group_by(1).agg(expr)

    expected_df = pl.DataFrame(
        {
            "literal": pl.Series([1], dtype=pl.Int32),
            "a": [expected],
        }
    )
    assert_frame_equal(out, expected_df)


@pytest.mark.parametrize(
    ("values", "aggs"),
    [
        (list(range(6)), ["min", "max", "arg_min", "arg_max"]),
        ([float(i) for i in range(6)], ["min", "max", "arg_min", "arg_max"]),
        ([None, 1, 2, 3, 4, 5], ["min", "max", "arg_min", "arg_max"]),
        (list("abcdef"), ["min", "max", "arg_min", "arg_max"]),
        # Every group has ties,
        # and `arg_min`/`arg_max` leave unspecified which tie they return.
        ([False] * 3 + [True] * 3, ["min", "max"]),
    ],
)
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("sorted_key", [False, True])
def test_grouped_minmax_after_in_group_reorder_on_sorted_column_30550(
    values: list[Any], aggs: list[str], descending: bool, sorted_key: bool
) -> None:
    if descending:
        values = values[::-1]
    # A sorted key gives slice groups instead of hashed index groups.
    keys = [1, 1, 1, 2, 2, 2] if sorted_key else [1, 2] * 3
    unflagged = pl.DataFrame({"g": keys, "x": values})
    df = unflagged.with_columns(pl.col("x").set_sorted(descending=descending))
    if sorted_key:
        df = df.with_columns(pl.col("g").set_sorted())

    reversed_x = pl.col("x").reverse()
    reorders = [
        pl.col("x"),
        reversed_x,
        pl.col("x").sort(descending=not descending),
        pl.col("x").sort_by("x", descending=not descending).head(2),
        # These rebuild the reversed groups,
        # and must not mark them as having sorted indices.
        reversed_x.filter(reversed_x.is_not_null()),
        reversed_x.unique(maintain_order=True),
        reversed_x.slice(0, 2),
        reversed_x.forward_fill(),
    ]
    exprs = [
        getattr(reorder, agg)().alias(f"{i}_{agg}")
        for i, reorder in enumerate(reorders)
        for agg in aggs
    ]
    assert_frame_equal(
        df.group_by("g").agg(exprs),
        unflagged.group_by("g").agg(exprs),
        check_row_order=False,
    )


def test_window_min_with_order_by_on_sorted_column_30550() -> None:
    df = pl.DataFrame({"g": [1, 1, 1], "x": [1, 2, 3]}).sort("x")
    out = df.select(pl.col("x").min().over("g", order_by=-pl.col("x")))
    assert out["x"].to_list() == [1, 1, 1]


def test_grouped_window_min_with_order_by_on_sorted_column_30550() -> None:
    unflagged = pl.DataFrame({"g": [1, 2] * 3, "x": list(range(6))})
    df = unflagged.with_columns(pl.col("x").set_sorted())

    expr = pl.col("x").min().over(pl.lit(1), order_by=-pl.col("x"))
    assert_frame_equal(
        df.group_by("g").agg(expr),
        unflagged.group_by("g").agg(expr),
        check_row_order=False,
    )


@pytest.mark.parametrize("agg_by", [pl.Expr.min_by, pl.Expr.max_by])
def test_grouped_min_max_by_after_reverse_on_sorted_column_30550(
    agg_by: Callable[[pl.Expr, pl.Expr], pl.Expr],
) -> None:
    unflagged = pl.DataFrame({"g": [1, 2] * 3, "x": list(range(6))})
    df = unflagged.with_columns(pl.col("x").set_sorted())

    expr = agg_by(pl.col("x").reverse(), pl.col("x").reverse())
    assert_frame_equal(
        df.group_by("g").agg(expr),
        unflagged.group_by("g").agg(expr),
        check_row_order=False,
    )


@pytest.mark.parametrize("agg_by", [pl.Expr.min_by, pl.Expr.max_by])
def test_min_max_by_series_length_mismatch_26049(
    agg_by: Callable[[pl.Expr, pl.Expr], pl.Expr],
) -> None:
    lf = pl.LazyFrame(
        {
            "a": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90],
            "b": [18, 5, 8, 8, 4, 5, 6, 8, 1, -10],
            "group": ["A", "A", "A", "A", "A", "B", "B", "C", "C", "C"],
        }
    )

    q = lf.with_columns(
        agg_by(pl.col("group").filter(pl.col("b") % 2 == 0), pl.col("a"))
    )

    with pytest.raises(
        pl.exceptions.ShapeError,
        match=r"'by' column in (min|max)_by expression has incorrect length: expected \d+, got \d+",
    ):
        q.collect(engine="in-memory")
    with pytest.raises(
        pl.exceptions.ShapeError,
        match=r"^zip node received non-equal length inputs$",
    ):
        q.collect(engine="streaming")

    actual = (
        lf.group_by("group")
        .agg(
            pl.col("a")
            .max_by(pl.col("b").filter(pl.col("b") < 20).abs())
            .alias("max_by")
        )
        .sort("group")
    ).collect()
    expected = pl.DataFrame(
        {
            "group": ["A", "B", "C"],
            "max_by": [0, 60, 90],
        }
    )
    assert_frame_equal(actual, expected)

    q = (
        lf.group_by("group")
        .agg(
            pl.col("a")
            .max_by(pl.col("b").filter(pl.col("b") < 7).abs())
            .alias("group_length_mismatch")
        )
        .sort("group")
    )
    with pytest.raises(
        pl.exceptions.ShapeError,
        match=r"expressions must have matching group lengths",
    ):
        q.collect(engine="in-memory")


def test_max_by_scalar_26548() -> None:
    df = pl.DataFrame({"x": 1, "y": 2, "g": 3})
    out = df.select(pl.col.x.max_by("y").over("g"))
    expected = pl.DataFrame({"x": 1})
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    ("agg", "expected"),
    [
        (pl.Expr.min_by, 1),
        (pl.Expr.max_by, 1),
    ],
)
def test_min_max_by_on_boolean_26847(
    agg: Callable[..., pl.Expr],
    expected: int,
) -> None:
    df = pl.DataFrame({"a": [1], "b": [True]})
    result = df.select(agg(pl.col("a"), pl.col("b")))
    assert result.item() == expected

    df = pl.DataFrame({"a": [1] * 10, "b": [True] * 10})
    result = df.select(agg(pl.col("a"), pl.col("b")))
    assert result.item() == expected


@pytest.mark.parametrize("agg", [pl.Expr.min_by, pl.Expr.max_by])
def test_min_max_by_all_null_by_group(agg: Callable[..., pl.Expr]) -> None:
    df = pl.DataFrame(
        {
            "g": ["a", "a", "b"],
            "val": [1, 2, 3],
            "by": pl.Series([None, None, 5], dtype=pl.Int64),
        }
    )
    expected = pl.DataFrame(
        {"g": ["a", "b"], "val": pl.Series([None, 3], dtype=pl.Int64)}
    )

    eager = df.group_by("g", maintain_order=True).agg(agg(pl.col("val"), pl.col("by")))
    assert_frame_equal(eager, expected)

    streaming = (
        df.lazy()
        .group_by("g", maintain_order=True)
        .agg(agg(pl.col("val"), pl.col("by")))
        .collect(engine="streaming")
    )
    assert_frame_equal(streaming, expected)


@pytest.mark.parametrize("agg", [pl.Expr.min_by, pl.Expr.max_by])
@pytest.mark.parametrize(
    "by",
    [
        pl.Series([float("nan")] * 2),
        pl.Series([0] * 2, dtype=pl.UInt8),
        pl.Series([-128] * 2, dtype=pl.Int8),
        pl.Series([127] * 2, dtype=pl.Int8),
        pl.Series([""] * 2),
    ],
)
def test_min_max_by_extreme_keys_29760(
    agg: Callable[..., pl.Expr], by: pl.Series
) -> None:
    lf = pl.LazyFrame({"v": [1, 1], "by": by})
    out = lf.select(agg(pl.col("v"), pl.col("by"))).collect()
    assert_frame_equal(out, pl.DataFrame({"v": [1]}))


@pytest.mark.parametrize("agg", [pl.Expr.min_by, pl.Expr.max_by])
def test_min_max_by_scalar_inputs_29760(agg: Callable[..., pl.Expr]) -> None:
    lf = pl.LazyFrame({"g": [1, 1, 1, 2, 2], "a": list(range(5))})
    a = pl.col("a")

    def select(e: pl.Expr, lf: pl.LazyFrame = lf) -> Any:
        return lf.select(e).collect().item()

    def agg_by_group(e: pl.Expr) -> list[Any]:
        q = lf.group_by("g", maintain_order=True).agg(e)
        return q.collect()["a"].to_list()

    # A scalar `by` ties every row, so any row of the input may be returned.
    assert select(agg(a, pl.lit(1))) in range(5)
    assert select(agg(a, a.max())) in range(5)
    assert select(agg(a, pl.lit(None, pl.Int64))) is None
    first, second = agg_by_group(agg(a, a.max()))
    assert first in range(3)
    assert second in range(3, 5)
    assert agg_by_group(agg(a, pl.lit(None, pl.Int64))) == [None, None]

    # A scalar value is the result whenever `by` has a non-null key.
    assert select(agg(pl.lit(7), a).alias("a")) == 7
    assert select(agg(a.max(), a)) == 4
    assert select(agg(pl.lit(7), a), lf.clear()) is None
    assert agg_by_group(agg(pl.lit(7), a).alias("a")) == [7, 7]
    assert agg_by_group(agg(a.max(), a)) == [2, 4]

    # A unit-length group of a non-scalar expression is not broadcast.
    for e in [agg(a, a.head(1)), agg(a.head(1), a)]:
        with pytest.raises(pl.exceptions.ShapeError):
            agg_by_group(e)

    # The rolling kernel can't gather a scalar value with the key's positions.
    q = lf.rolling("a", period="3i").agg(agg(pl.col("g").sum(), a).alias("s"))
    assert q.collect()["s"].to_list() == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("agg", [pl.Expr.min_by, pl.Expr.max_by])
def test_min_max_by_all_null_by_group_slice(agg: Callable[..., pl.Expr]) -> None:
    df = pl.DataFrame(
        {
            "dt": [date(2020, 1, 1), date(2020, 1, 1), date(2020, 2, 1)],
            "val": [1, 2, 3],
            "by": pl.Series([None, None, 5], dtype=pl.Int64),
        }
    )
    expected = pl.DataFrame(
        {
            "dt": [date(2020, 1, 1), date(2020, 2, 1)],
            "val": pl.Series([None, 3], dtype=pl.Int64),
        }
    )

    result = (
        df.lazy()
        .group_by_dynamic("dt", every="1mo")
        .agg(agg(pl.col("val"), pl.col("by")))
        .collect()
    )
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("agg", "expected"),
    [(pl.Expr.min_by, ["b", "d"]), (pl.Expr.max_by, ["a", "d"])],
)
@pytest.mark.parametrize(
    "by",
    [
        pl.Series([[1, 5], [0, 9], None, [3]]),
        pl.Series([{"x": 1, "y": 5}, {"x": 0, "y": 9}, None, {"x": 3, "y": 0}]),
        pl.Series([[1, 5], [0, 9], None, [3, 0]], dtype=pl.Array(pl.Int64, 2)),
    ],
    ids=["list", "struct", "array"],
)
def test_min_max_by_nested_by_group_by(
    agg: Callable[..., pl.Expr], expected: list[str], by: pl.Series
) -> None:
    lf = pl.LazyFrame({"g": [1, 1, 2, 2], "by": by, "v": ["a", "b", "c", "d"]})
    q = lf.group_by("g", maintain_order=True).agg(agg(pl.col("v"), pl.col("by")))
    assert_frame_equal(q.collect(), pl.DataFrame({"g": [1, 2], "v": expected}))


@pytest.mark.parametrize(
    ("agg", "expected"),
    [(pl.Expr.min_by, [1, 5, None]), (pl.Expr.max_by, [3, 5, None])],
)
def test_min_max_by_row_encoded_value(
    agg: Callable[..., pl.Expr], expected: list[int | None]
) -> None:
    lf = pl.LazyFrame(
        {"g": [1, 1, 2, 2, 3], "x": [3, 1, None, 5, 7], "by": [2, 1, None, 4, None]}
    )
    q = lf.group_by("g", maintain_order=True).agg(
        agg(pl.col("x")._row_encode(), pl.col("by")).cast(pl.Binary)
    )
    expected_x = [
        None
        if v is None
        else pl.select(pl.lit(v, pl.Int64)._row_encode().cast(pl.Binary)).item()
        for v in expected
    ]
    expected_df = pl.DataFrame(
        {"g": [1, 2, 3], "x": pl.Series(expected_x, dtype=pl.Binary)}
    )
    assert_frame_equal(q.collect(), expected_df)


def _nested_series(keys: list[int | None], kind: str) -> pl.Series:
    """Nested values that sort like `keys`."""
    if kind == "list":
        return pl.Series([None if k is None else [k] for k in keys])
    if kind == "array":
        values = [None if k is None else [k] for k in keys]
        return pl.Series(values, dtype=pl.Array(pl.Int64, 1))
    if kind == "struct":
        return pl.Series([None if k is None else {"a": k} for k in keys])
    entries = [None if k is None else [{"key": k, "value": 0}] for k in keys]
    return pl.Series(entries).cast(pl.Map(pl.Int64, pl.Int64))


NESTED_KINDS = ["list", "array", "struct", "map"]


@pytest.mark.parametrize("kind", NESTED_KINDS)
def test_arg_min_max_nested_skips_nulls_30734(kind: str) -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 1, 2, 2, 3, 3],
            "s": _nested_series([2, None, 1, 3, 4, None, None], kind),
        }
    )
    aggs = [pl.col("s").arg_min().alias("min"), pl.col("s").arg_max().alias("max")]
    idx = {"min": pl.get_index_type(), "max": pl.get_index_type()}

    expected = pl.DataFrame(
        {"min": [2], "max": [4]},
        schema_overrides=idx,
    )
    assert_frame_equal(df.select(aggs), expected)
    assert_frame_equal(df.lazy().select(aggs).collect(), expected)

    expected = pl.DataFrame(
        {"g": [1, 2, 3], "min": [2, 0, None], "max": [0, 1, None]},
        schema_overrides=idx,
    )
    assert_frame_equal(df.group_by("g", maintain_order=True).agg(aggs), expected)
    q = df.lazy().group_by("g").agg(aggs)
    assert_frame_equal(q.collect(), expected, check_row_order=False)

    expected = pl.DataFrame(
        {"min": [2, 2, 2, 0, 0, None, None], "max": [0, 0, 0, 1, 1, None, None]},
        schema_overrides=idx,
    )
    over = [a.over("g") for a in aggs]
    assert_frame_equal(df.select(over), expected)
    assert_frame_equal(df.lazy().select(over).collect(), expected)


@pytest.mark.parametrize("kind", NESTED_KINDS)
def test_min_max_by_nested_key_skips_nulls_30734(kind: str) -> None:
    df = pl.DataFrame({"i": [0, 1, 2], "s": _nested_series([2, None, 1], kind)})
    aggs = [pl.col("i").min_by("s").alias("min"), pl.col("i").max_by("s").alias("max")]
    expected = pl.DataFrame({"min": [2], "max": [0]})
    assert_frame_equal(df.select(aggs), expected)
    assert_frame_equal(df.lazy().select(aggs).collect(), expected)

    df = pl.DataFrame({"i": [0, 1], "s": _nested_series([None, None], kind)})
    expected = pl.DataFrame(
        {"min": [None], "max": [None]}, schema={"min": pl.Int64, "max": pl.Int64}
    )
    assert_frame_equal(df.select(aggs), expected)
    assert_frame_equal(df.lazy().select(aggs).collect(), expected)


@pytest.mark.parametrize("kind", NESTED_KINDS)
def test_min_max_nested(kind: str) -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 1, 2, 2, 3, 3],
            "s": _nested_series([2, None, 1, 3, 4, None, None], kind),
        }
    )
    aggs = [pl.col("s").min().alias("min"), pl.col("s").max().alias("max")]

    lo = _nested_series([1], kind).alias("min")
    hi = _nested_series([4], kind).alias("max")
    expected = pl.DataFrame([lo, hi])
    assert_frame_equal(df.select(aggs), expected)
    assert_frame_equal(df.lazy().select(aggs).collect(), expected)
    assert_series_equal(pl.Series("min", [df["s"].min()], dtype=lo.dtype), lo)
    assert_series_equal(pl.Series("max", [df["s"].max()], dtype=hi.dtype), hi)

    expected = pl.DataFrame(
        [
            pl.Series("g", [1, 2, 3]),
            _nested_series([1, 3, None], kind).alias("min"),
            _nested_series([2, 4, None], kind).alias("max"),
        ]
    )
    assert_frame_equal(df.group_by("g", maintain_order=True).agg(aggs), expected)
    q = df.lazy().group_by("g").agg(aggs)
    assert_frame_equal(q.collect(), expected, check_row_order=False)

    expected = df.select("g").join(expected, on="g", maintain_order="left").drop("g")
    over = [a.over("g") for a in aggs]
    assert_frame_equal(df.select(over), expected)
    assert_frame_equal(df.lazy().select(over).collect(), expected)


def test_frame_min_max_nested() -> None:
    df = pl.DataFrame({"x": [2, 1], "l": [[2], [1]], "s": [{"a": 1}, {"a": 2}]})
    expected = pl.DataFrame({"x": [1], "l": [[1]], "s": [{"a": 1}]})
    assert_frame_equal(df.min(), expected)
    assert_frame_equal(df.lazy().min().collect(), expected)
    expected = pl.DataFrame({"x": [2], "l": [[2]], "s": [{"a": 2}]})
    assert_frame_equal(df.max(), expected)
    assert_frame_equal(df.lazy().max().collect(), expected)


@pytest.mark.parametrize(
    ("values", "lo", "hi"),
    [
        # A null element or field is a value; a list sorts after its prefixes.
        ([[None], None, [1], [], [1, 0]], 3, 4),
        ([{"a": None, "b": 5}, None, {"a": 1, "b": 0}, {"a": 1, "b": -1}], 0, 2),
        # NaN is larger than any other number.
        ([[float("nan")], None, [1.0], [1.0, float("nan")]], 2, 0),
        ([{"a": float("nan")}, None, {"a": 1.0}], 2, 0),
        # Categoricals compare lexically, unlike the order they were first seen in.
        (
            pl.Series(
                [{"c": "agg_nested_b"}, {"c": "agg_nested_a"}, None, {"c": "c"}],
                dtype=pl.Struct({"c": pl.Categorical()}),
            ),
            1,
            3,
        ),
    ],
)
def test_ordering_aggs_nested_values(values: Any, lo: int, hi: int) -> None:
    s = pl.Series("s", values)
    df = pl.DataFrame({"g": [1] * len(s), "i": range(len(s)), "s": s})
    aggs = [
        pl.col("s").min().alias("min"),
        pl.col("s").max().alias("max"),
        pl.col("s").arg_min().alias("arg_min"),
        pl.col("s").arg_max().alias("arg_max"),
        pl.col("i").min_by("s").alias("min_by"),
        pl.col("i").max_by("s").alias("max_by"),
    ]
    expected = pl.DataFrame(
        [
            s.gather([lo]).alias("min"),
            s.gather([hi]).alias("max"),
            pl.Series("arg_min", [lo], dtype=pl.get_index_type()),
            pl.Series("arg_max", [hi], dtype=pl.get_index_type()),
            pl.Series("min_by", [lo]),
            pl.Series("max_by", [hi]),
        ]
    )
    assert_frame_equal(df.select(aggs), expected)
    assert_frame_equal(df.lazy().select(aggs).collect(), expected)
    assert_frame_equal(df.group_by("g").agg(aggs).drop("g"), expected)
    assert_frame_equal(df.lazy().group_by("g").agg(aggs).collect().drop("g"), expected)
    # Without `arg_min`/`arg_max`, which have no streaming grouped reduction.
    streamable = aggs[:2] + aggs[4:]
    q = df.lazy().group_by("g").agg(streamable)
    expected = expected.select("min", "max", "min_by", "max_by")
    assert_frame_equal(q.collect().drop("g"), expected)


def test_ordering_aggs_nested_rolling() -> None:
    s = pl.Series([{"a": 3}, None, {"a": 1}, {"a": 2}, None, {"a": 5}, {"a": 4}])
    df = pl.DataFrame({"i": range(len(s)), "s": s})
    aggs = [
        pl.col("s").min().alias("min"),
        pl.col("s").max().alias("max"),
        pl.col("s").arg_min().alias("arg_min"),
        pl.col("s").arg_max().alias("arg_max"),
        pl.col("i").min_by("s").alias("min_by"),
        pl.col("i").max_by("s").alias("max_by"),
    ]
    out = df.rolling("i", period="3i").agg(aggs)
    expected = pl.concat(
        [df.slice(max(i - 2, 0), min(i, 2) + 1).select(aggs) for i in range(len(s))]
    )
    assert_frame_equal(out.drop("i"), expected)
    assert out["min"].to_list()[2:] == [
        {"a": 1},
        {"a": 1},
        {"a": 1},
        {"a": 2},
        {"a": 4},
    ]


def test_sum_map_raise_30734() -> None:
    df = pl.DataFrame({"g": [1, 1, 1], "s": _nested_series([2, None, 1], "map")})
    expr = pl.col("s").sum()
    msg = "operation not supported for dtype"
    with pytest.raises(InvalidOperationError, match=msg):
        df.select(expr)
    with pytest.raises(InvalidOperationError, match=msg):
        df.group_by("g").agg(expr)
    with pytest.raises(InvalidOperationError, match=msg):
        df.select(expr.over("g"))
    with pytest.raises(InvalidOperationError, match=msg):
        df.lazy().group_by("g").agg(expr).collect_schema()
    with pytest.raises(InvalidOperationError, match=msg):
        df.lazy().select(expr.over("g")).collect_schema()


class _AggExtension(pl.datatypes.BaseExtension):
    def __init__(self, storage: pl.DataType) -> None:
        super().__init__(name="testing.aggregations_extension", storage=storage)


pl.register_extension_type("testing.aggregations_extension", _AggExtension)


def _check_extension_aggs(
    df: pl.DataFrame,
    q: Callable[[Any], Any],
    ordered: bool,
) -> None:
    """Check that `q` on `df` gives what it gives on the storage of column `s`."""
    dtype = df.schema["s"]
    storage_df = df.with_columns(pl.col("s").ext.storage())
    expected = q(storage_df)
    to_ext = [c for c in ["min", "max"] if c in expected.columns]
    expected = expected.with_columns(pl.col(to_ext).ext.to(dtype))
    assert expected["min"].null_count() < expected.height
    assert_frame_equal(q(df), expected, check_row_order=ordered)
    assert_frame_equal(q(df.lazy()).collect(), expected, check_row_order=ordered)


@pytest.mark.parametrize(
    "storage",
    [pl.Int64(), pl.String(), pl.Categorical(), pl.Struct({"a": pl.Int64})],
)
def test_ordering_aggs_extension(storage: pl.DataType) -> None:
    keys = [2, None, 1, 3, 4, None, None]
    if storage == pl.String:
        values: list[Any] = [None if k is None else str(k) for k in keys]
    elif storage == pl.Categorical:
        # First seen out of lexical order, so that physical and lexical order differ.
        values = [None if k is None else f"agg_ext_{k}" for k in keys]
    elif storage == pl.Struct:
        values = [None if k is None else {"a": k} for k in keys]
    else:
        values = keys
    dtype = _AggExtension(storage)
    s = pl.Series("s", values, dtype=storage).ext.to(dtype)
    df = pl.DataFrame({"g": [1, 1, 1, 2, 2, 3, 3], "i": range(7), "s": s})
    aggs = [
        pl.col("s").min().alias("min"),
        pl.col("s").max().alias("max"),
        pl.col("s").arg_min().alias("arg_min"),
        pl.col("s").arg_max().alias("arg_max"),
        pl.col("i").min_by("s").alias("min_by"),
        pl.col("i").max_by("s").alias("max_by"),
    ]
    # Without `arg_min`/`arg_max`, which have no streaming grouped reduction.
    streamable = aggs[:2] + aggs[4:]

    _check_extension_aggs(df, lambda df: df.select(aggs), True)
    _check_extension_aggs(df, lambda df: df.group_by("g").agg(aggs), False)
    _check_extension_aggs(df, lambda df: df.group_by("g").agg(streamable), False)
    _check_extension_aggs(df, lambda df: df.select(a.over("g") for a in aggs), True)
    _check_extension_aggs(df, lambda df: df.rolling("i", period="3i").agg(aggs), True)

    assert s.arg_min() == 2
    assert s.arg_max() == 4
    expected = df.select(pl.col("s").min()).to_series()
    assert_series_equal(pl.Series("s", [s.min()], dtype=dtype), expected)
    expected = df.select(pl.col("s").max()).to_series()
    assert_series_equal(pl.Series("s", [s.max()], dtype=dtype), expected)


def test_nan_min_max_extension() -> None:
    f = pl.Series("s", [1.0, float("nan"), None, 2.0, 3.0, None])
    df = pl.DataFrame(
        {"g": [1, 1, 1, 2, 2, 3], "s": f.ext.to(_AggExtension(pl.Float64()))}
    )
    aggs = [pl.col("s").nan_min().alias("min"), pl.col("s").nan_max().alias("max")]

    _check_extension_aggs(df, lambda df: df.select(aggs), True)
    _check_extension_aggs(df, lambda df: df.group_by("g").agg(aggs), False)
    _check_extension_aggs(df, lambda df: df.select(a.over("g") for a in aggs), True)
    out = df.select(aggs).select(pl.all().ext.storage())
    assert math.isnan(out["min"].item())
    assert math.isnan(out["max"].item())


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("o").min(),
        pl.col("o").max(),
        pl.col("o").sum(),
        pl.col("o").arg_min(),
        pl.col("o").arg_max(),
        pl.col("i").min_by("o"),
        pl.col("i").max_by("o"),
    ],
)
def test_ordering_aggs_object_raise(expr: pl.Expr) -> None:
    o = pl.Series([object(), None, object()], dtype=pl.Object)
    df = pl.DataFrame({"g": [1, 1, 1], "i": [0, 1, 2], "o": o})
    msg = "operation not supported for (by )?dtype `object`"
    for q in [
        df.lazy().select(expr),
        df.lazy().group_by("g").agg(expr),
        df.lazy().select(expr.over("g")),
    ]:
        with pytest.raises(InvalidOperationError, match=msg):
            q.collect_schema()
        with pytest.raises(InvalidOperationError, match=msg):
            q.collect()
    with pytest.raises(InvalidOperationError, match=msg):
        df.select(expr)
    with pytest.raises(InvalidOperationError, match=msg):
        df.group_by("g").agg(expr)
    with pytest.raises(InvalidOperationError, match=msg):
        df.select(expr.over("g"))


@pytest.mark.parametrize("method", [pl.Series.arg_min, pl.Series.arg_max])
def test_arg_min_max_object_series_raise(method: Callable[[pl.Series], Any]) -> None:
    o = pl.Series([object(), None, object()], dtype=pl.Object)
    with pytest.raises(InvalidOperationError, match="not supported for dtype `object`"):
        method(o)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_get_arg_min_max_to_min_max_by(engine: EngineType) -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 1, 2, 2, 3, 3],
            "x": [1, 2, 3, 4, 5, 6, 7],
            "s": ["a", "b", "c", "d", "e", "f", "g"],
            "y": [2.0, None, 5.0, None, None, float("nan"), 3.0],
        }
    )
    exprs = {
        "x_max": pl.col("x").get(pl.col("y").arg_max()),
        "s_max": pl.col("s").get(pl.col("y").arg_max()),
        "x_min": pl.col("x").get(pl.col("y").arg_min()),
    }
    expected = pl.DataFrame(
        {
            "g": [1, 2, 3],
            "x_max": [3, None, 7],
            "s_max": ["c", None, "g"],
            "x_min": [1, None, 7],
        }
    )

    q = df.lazy().group_by("g").agg(**exprs)
    plan = q.explain()
    assert "max_by" in plan
    assert "min_by" in plan
    assert ".get(" not in plan
    dot = q.show_graph(engine="streaming", plan_stage="physical", raw_output=True)
    assert "in-memory-map" not in dot
    assert_frame_equal(q.collect(engine=engine), expected, check_row_order=False)

    q = df.lazy().select(**exprs)
    assert_frame_equal(q.collect(engine=engine), expected.drop("g").head(1))

    q = df.lazy().select(**{k: v.over("g") for k, v in exprs.items()})
    assert_frame_equal(
        q.collect(engine=engine),
        df.select("g").join(expected, on="g", maintain_order="left").drop("g"),
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_get_arg_max_not_length_preserving(engine: EngineType) -> None:
    df = pl.DataFrame({"x": [1, 2, 3], "y": [9, 1, 2]})
    q = df.lazy().select(pl.col("x").get(pl.col("y").filter(pl.col("y") < 5).arg_max()))
    assert "max_by" not in q.explain()
    assert q.collect(engine=engine).item() == 2

    # A Series broadcasts a one-row column to its own length.
    df = pl.DataFrame({"x": [10], "y": [2]})
    two = pl.Series([0, 1])
    for e, expected in [
        (pl.col("x").get((pl.col("y") + two).arg_max(), null_on_oob=True), None),
        ((pl.col("x") + two).get(pl.col("y").arg_max()), 10),
    ]:
        q = df.lazy().select(e)
        assert "max_by" not in q.explain()
        assert q.collect(engine=engine).item() == expected


@pytest.mark.parametrize("evict", [False, True])
def test_get_shared_arg_max_same_row_streaming(
    evict: bool, plmonkeypatch: PlMonkeyPatch
) -> None:
    if evict:
        plmonkeypatch.setenv("POLARS_IDEAL_MORSEL_SIZE", "2")
        plmonkeypatch.setenv("POLARS_HOT_TABLE_SIZE", "2")
        plmonkeypatch.setenv("POLARS_MAX_HOT_TABLE_SIZE", "2")
    n = 100
    # Every row of a group has the same `y`, so any row may be picked, but `x` and `s`
    # must come from the same one.
    df = pl.DataFrame(
        {
            "g": [i % 5 for i in range(n)],
            "x": list(range(n)),
            "s": [str(i) for i in range(n)],
            "y": [i % 5 for i in range(n)],
        }
    )
    best = pl.col("y").arg_max()
    out = (
        df.lazy()
        .group_by("g")
        .agg(x=pl.col("x").get(best), s=pl.col("s").get(best))
        .collect(engine="streaming")
    )
    assert out.height == 5
    assert out["s"].to_list() == [str(x) for x in out["x"]]


@pytest.mark.parametrize(
    ("dtype", "input", "expect"),
    [
        (pl.Int32, [1, 2, 2], [[1, 2], [2]]),
        (pl.Boolean, [True, False, False], [[False, True], [False]]),
        (
            pl.Date,
            [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 2)],
            [[date(2020, 1, 1), date(2020, 1, 2)], [date(2020, 1, 2)]],
        ),
        (pl.Decimal(), [1, 2, 2], [[1, 2], [2]]),
        (pl.Categorical, ["A", "B", "B"], [["A", "B"], ["B"]]),
        (pl.Enum(["A", "B"]), ["A", "B", "B"], [["A", "B"], ["B"]]),
        (pl.String, ["A", "B", "B"], [["A", "B"], ["B"]]),
        (pl.Binary, [b"A", b"B", b"B"], [[b"A", b"B"], [b"B"]]),
    ],
)
def test_unordered_implode_reduction_27373(
    dtype: pl.DataType, input: list[Any], expect: list[Any]
) -> None:
    df = pl.DataFrame(
        {"group": ["a", "a", "b"], "val": input},
        schema={"group": pl.String, "val": dtype},
    )
    expected = pl.DataFrame(
        {"group": ["a", "b"], "val": expect},
        schema={"group": pl.String, "val": pl.List(dtype)},
    )
    q = df.lazy().group_by("group").agg(pl.col("val").unique())
    actual = q.collect(engine="streaming").with_columns(
        pl.col("val").map_elements(sorted, return_dtype=pl.List(dtype))
    )
    assert_frame_equal(actual, expected, check_row_order=False)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_max_sorted_all_nan_with_nulls(dtype: pl.DataType) -> None:
    nan = float("nan")

    for values in ([None, nan, nan], [None, None, nan]):
        unsorted = pl.Series("a", values, dtype=dtype)
        ascending = unsorted.sort()
        assert ascending.flags["SORTED_ASC"]
        assert math.isnan(cast("float", unsorted.max()))
        assert math.isnan(cast("float", ascending.max()))

    for values in ([nan, nan, None], [nan, None, None]):
        unsorted = pl.Series("a", values, dtype=dtype)
        descending = unsorted.sort(descending=True, nulls_last=True)
        assert descending.flags["SORTED_DESC"]
        assert math.isnan(cast("float", unsorted.max()))
        assert math.isnan(cast("float", descending.max()))

    mixed = pl.Series("a", [None, 1.0, nan], dtype=dtype).sort()
    assert mixed.flags["SORTED_ASC"]
    assert mixed.max() == 1.0


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    ("values", "nan_min", "nan_max"),
    [
        ([1.0, float("nan"), 3.0], float("nan"), float("nan")),
        ([float("nan"), 1.0, 3.0], float("nan"), float("nan")),
        ([1.0, 3.0, float("nan")], float("nan"), float("nan")),
        ([None, 2.0, 1.0, None, 5.0], 1.0, 5.0),
        ([None, None], None, None),
        ([None, float("nan"), 1.0], float("nan"), float("nan")),
        ([], None, None),
    ],
)
def test_nan_min_max_propagate(
    dtype: pl.DataType,
    engine: EngineType,
    values: list[float | None],
    nan_min: float | None,
    nan_max: float | None,
) -> None:
    lf = pl.LazyFrame({"a": pl.Series(values, dtype=dtype)})
    out = lf.select(lo=pl.col("a").nan_min(), hi=pl.col("a").nan_max()).collect(
        engine=engine
    )
    assert_frame_equal(
        out,
        pl.DataFrame(
            {"lo": [nan_min], "hi": [nan_max]}, schema={"lo": dtype, "hi": dtype}
        ),
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_nan_min_max_multi_chunk(engine: EngineType) -> None:
    df = pl.concat(
        [
            pl.DataFrame({"a": [3.0, None]}),
            pl.DataFrame({"a": [1.0, 2.0]}),
            pl.DataFrame({"a": [None, float("nan")]}),
        ],
        rechunk=False,
    )
    out = df.lazy().select(lo=pl.col("a").nan_min(), hi=pl.col("a").nan_max())
    result = out.collect(engine=engine)
    assert result["lo"].is_nan().to_list() == [True]
    assert result["hi"].is_nan().to_list() == [True]

    no_nan = df.lazy().filter(pl.col("a").is_not_nan() | pl.col("a").is_null())
    result = no_nan.select(lo=pl.col("a").nan_min(), hi=pl.col("a").nan_max()).collect(
        engine=engine
    )
    assert result.to_dict(as_series=False) == {"lo": [1.0], "hi": [3.0]}


@pytest.mark.parametrize(
    "dtype", [pl.Int8, pl.UInt16, pl.Int32, pl.UInt64, pl.Float32, pl.Float64]
)
def test_skew_kurtosis_native_dtypes(dtype: pl.DataType) -> None:
    values = [1, 2, 3, None, 4, 9]
    s = pl.Series(values, dtype=dtype)
    expected = pl.Series(values, dtype=pl.Float64)
    assert s.skew() == pytest.approx(expected.skew())
    assert s.skew(bias=False) == pytest.approx(expected.skew(bias=False))
    assert s.kurtosis() == pytest.approx(expected.kurtosis())
    assert s.kurtosis(fisher=False, bias=False) == pytest.approx(
        expected.kurtosis(fisher=False, bias=False)
    )
    chunked = pl.concat([s[:3], s[3:]], rechunk=False)
    assert chunked.skew() == pytest.approx(expected.skew())
    assert chunked.kurtosis() == pytest.approx(expected.kurtosis())


def test_skew_kurtosis_non_native_dtypes() -> None:
    s = pl.Series([True, False, True, True])
    f = pl.Series([1.0, 0.0, 1.0, 1.0])
    assert s.skew() == pytest.approx(f.skew())
    assert s.kurtosis() == pytest.approx(f.kurtosis())
