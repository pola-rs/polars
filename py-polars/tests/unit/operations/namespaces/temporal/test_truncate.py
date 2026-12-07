from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import TYPE_CHECKING

import hypothesis.strategies as st
import pytest
from hypothesis import given

import polars as pl
from polars._utils.convert import parse_as_duration_string
from polars.exceptions import ComputeError, InvalidOperationError
from polars.testing import assert_series_equal

if TYPE_CHECKING:
    from polars._typing import PolarsTemporalType, TimeUnit


@given(
    value=st.datetimes(
        min_value=datetime(1000, 1, 1),
        max_value=datetime(3000, 1, 1),
    ),
    n=st.integers(min_value=1, max_value=100),
)
def test_truncate_monthly(value: date, n: int) -> None:
    result = pl.Series([value]).dt.truncate(f"{n}mo").item()
    # manual calculation
    total = (value.year - 1970) * 12 + value.month - 1
    remainder = total % n
    total -= remainder
    year, month = (total // 12) + 1970, ((total % 12) + 1)
    expected = datetime(year, month, 1)
    assert result == expected


def test_truncate_date() -> None:
    # n vs n
    df = pl.DataFrame(
        {"a": [date(2020, 1, 1), None, date(2020, 1, 3)], "b": [None, "1mo", "1mo"]}
    )
    result = df.select(pl.col("a").dt.truncate(pl.col("b")))["a"]
    expected = pl.Series("a", [None, None, date(2020, 1, 1)])
    assert_series_equal(result, expected)

    # n vs 1
    df = pl.DataFrame(
        {"a": [date(2020, 1, 1), None, date(2020, 1, 3)], "b": [None, "1mo", "1mo"]}
    )
    result = df.select(pl.col("a").dt.truncate("1mo"))["a"]
    expected = pl.Series("a", [date(2020, 1, 1), None, date(2020, 1, 1)])
    assert_series_equal(result, expected)

    # n vs missing
    df = pl.DataFrame(
        {"a": [date(2020, 1, 1), None, date(2020, 1, 3)], "b": [None, "1mo", "1mo"]}
    )
    result = df.select(pl.col("a").dt.truncate(pl.lit(None, dtype=pl.String)))["a"]
    expected = pl.Series("a", [None, None, None], dtype=pl.Date)
    assert_series_equal(result, expected)

    # 1 vs n
    df = pl.DataFrame(
        {"a": [date(2020, 1, 1), None, date(2020, 1, 3)], "b": [None, "1mo", "1mo"]}
    )
    result = df.select(a=pl.date(2020, 1, 1).dt.truncate(pl.col("b")))["a"]
    expected = pl.Series("a", [None, date(2020, 1, 1), date(2020, 1, 1)])
    assert_series_equal(result, expected)

    # missing vs n
    df = pl.DataFrame(
        {"a": [date(2020, 1, 1), None, date(2020, 1, 3)], "b": [None, "1mo", "1mo"]}
    )
    result = df.select(a=pl.lit(None, dtype=pl.Date).dt.truncate(pl.col("b")))["a"]
    expected = pl.Series("a", [None, None, None], dtype=pl.Date)
    assert_series_equal(result, expected)


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_truncate_datetime_simple(time_unit: TimeUnit) -> None:
    s = pl.Series([datetime(2020, 1, 2, 6)], dtype=pl.Datetime(time_unit))
    result = s.dt.truncate("1mo").item()
    assert result == datetime(2020, 1, 1)
    result = s.dt.truncate("1d").item()
    assert result == datetime(2020, 1, 2)


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_truncate_datetime_w_expression(time_unit: TimeUnit) -> None:
    df = pl.DataFrame(
        {"a": [datetime(2020, 1, 2, 6), datetime(2020, 1, 3, 7)], "b": ["1mo", "1d"]},
        schema_overrides={"a": pl.Datetime(time_unit)},
    )
    result = df.select(pl.col("a").dt.truncate(pl.col("b")))["a"]
    assert result[0] == datetime(2020, 1, 1)
    assert result[1] == datetime(2020, 1, 3)


def test_pre_epoch_truncate_17581() -> None:
    s = pl.Series([datetime(1980, 1, 1), datetime(1969, 1, 1, 1)])
    result = s.dt.truncate("1d")
    expected = pl.Series([datetime(1980, 1, 1), datetime(1969, 1, 1)])
    assert_series_equal(result, expected)


def test_truncate_date_pre_epoch_31333() -> None:
    # `dt.truncate` on a pre-1970 `Date` used to return the day after the
    # bucket start for hour-based widths: the bucket start in milliseconds
    # was converted back to days with truncating `/` instead of floor
    # division. Whole-day widths were unaffected.
    df = pl.DataFrame(
        {"d": [date(1969, 12, 28), date(1969, 12, 31), date(1970, 1, 3)]}
    )
    result = df.select(pl.col("d").dt.truncate("36h"))["d"]
    expected = pl.Series(
        "d", [date(1969, 12, 27), date(1969, 12, 30), date(1970, 1, 2)]
    )
    assert_series_equal(result, expected)

    result = df.select(pl.col("d").dt.truncate("60h"))["d"]
    expected = pl.Series(
        "d", [date(1969, 12, 27), date(1969, 12, 29), date(1970, 1, 1)]
    )
    assert_series_equal(result, expected)

    result = df.select(pl.col("d").dt.truncate("5h"))["d"]
    expected = pl.Series(
        "d", [date(1969, 12, 27), date(1969, 12, 30), date(1970, 1, 2)]
    )
    assert_series_equal(result, expected)

    # Per-row `every` (broadcast path).
    result = df.select(pl.col("d").dt.truncate(pl.Series(["36h"] * 3)))["d"]
    expected = pl.Series(
        "d", [date(1969, 12, 27), date(1969, 12, 30), date(1970, 1, 2)]
    )
    assert_series_equal(result, expected)


@given(
    datetimes=st.lists(
        st.datetimes(min_value=datetime(1960, 1, 1), max_value=datetime(1980, 1, 1)),
        min_size=1,
        max_size=3,
    ),
    every=st.timedeltas(
        min_value=timedelta(microseconds=1), max_value=timedelta(days=1)
    ).map(parse_as_duration_string),
)
def test_fast_path_vs_slow_path(datetimes: list[datetime], every: str) -> None:
    s = pl.Series(datetimes)
    # Might use fastpath:
    result = s.dt.truncate(every)
    # Definitely uses slowpath:
    expected = s.dt.truncate(pl.Series([every] * len(datetimes)))
    assert_series_equal(result, expected)


@pytest.mark.parametrize("as_date", [False, True])
def test_truncate_unequal_length_22018(as_date: bool) -> None:
    s = pl.Series([datetime(2088, 8, 8, 8, 8, 8, 8)] * 2)
    if as_date:
        s = s.dt.date()
    with pytest.raises(pl.exceptions.ShapeError):
        s.dt.truncate(pl.Series(["1y"] * 3))


def test_truncate_per_row_every_sortedness_28560() -> None:
    s = pl.Series([datetime(2020, 1, 1, 10, 30), datetime(2020, 1, 1, 10, 45)])
    result = s.set_sorted().dt.truncate(pl.Series(["1m", "1d"]))
    assert not result.flags["SORTED_ASC"]
    assert result.to_list() == [
        datetime(2020, 1, 1, 10, 30),
        datetime(2020, 1, 1),
    ]

    # A length-1 input broadcast against a per-row `every`.
    s = pl.Series([datetime(2020, 1, 15, 10, 30)])
    result = s.dt.truncate(pl.Series(["1d", "1h", "1mo"]))
    assert not result.flags["SORTED_ASC"]
    assert result.to_list() == [
        datetime(2020, 1, 15),
        datetime(2020, 1, 15, 10),
        datetime(2020, 1, 1),
    ]

    s = pl.Series([date(2020, 1, 15), date(2020, 2, 16)]).set_sorted()
    result = s.dt.truncate("1mo")
    assert result.flags["SORTED_ASC"]
    assert result.to_list() == [date(2020, 1, 1), date(2020, 2, 1)]

    s = pl.Series([date(2020, 1, 15), date(2020, 1, 16)])
    result = s.set_sorted().dt.truncate(pl.Series(["1d", "1mo"]))
    assert not result.flags["SORTED_ASC"]
    assert result.to_list() == [date(2020, 1, 15), date(2020, 1, 1)]


@pytest.mark.parametrize(
    ("multiplier", "unit", "value", "expected"),
    [
        (2, "h", datetime(1970, 1, 2, 3), datetime(1970, 1, 2, 2)),
        (5, "h", datetime(1983, 3, 1, 4), datetime(1983, 3, 1, 2)),
        (3, "d", datetime(1970, 1, 1), datetime(1970, 1, 1)),
        (7, "d", datetime(2001, 1, 4, 5), datetime(2001, 1, 4)),
        (11, "q", datetime(1, 9, 9, 9), datetime(1, 1, 1)),
        (3, "y", datetime(1970, 1, 1), datetime(1970, 1, 1)),
        (19, "y", datetime(9543, 1, 5, 6), datetime(9532, 1, 1)),
        (5, "mo", datetime(1342, 11, 11, 11), datetime(1342, 7, 1)),
    ],
)
@pytest.mark.parametrize("time_zone", ["Asia/Kathmandu", None])
def test_truncate_origin_22590(
    multiplier: int,
    unit: str,
    value: datetime,
    expected: datetime,
    time_zone: str | None,
) -> None:
    result = (
        pl.Series([value])
        .dt.replace_time_zone(time_zone)
        .dt.truncate(f"{multiplier}{unit}")
        .dt.replace_time_zone(None)
        .item()
    )
    assert result == expected, result


def test_truncate_invalid() -> None:
    s = pl.Series([date(2020, 1, 1)])
    with pytest.raises(ComputeError, match="cannot mix"):
        s.dt.truncate("1d1h")


@pytest.mark.parametrize(
    "dtype", [pl.Date, pl.Datetime, pl.Datetime("ms", time_zone="America/New_York")]
)
def test_truncate_invalid_duration(dtype: PolarsTemporalType) -> None:
    df = pl.DataFrame(
        {
            "t": pl.Series([date(2020, 1, 15), date(2020, 4, 15)], dtype=dtype),
            "every": ["1mo", "2"],  # 2 is invalid
        }
    )

    with pytest.raises(
        InvalidOperationError,
        match="expected a valid unit to follow integer in the duration string '1'",
    ):
        df.select(pl.col("t").dt.truncate(every="1"))

    with pytest.raises(
        InvalidOperationError,
        match="expected a valid unit to follow integer in the duration string '2'",
    ):
        df.select(pl.col("t").dt.truncate(every=pl.col("every")))


def test_truncate_empty_22835() -> None:
    # Test with Datetime
    df = pl.DataFrame(
        schema=[("timestamp", pl.Datetime), ("truncate_interval", pl.Utf8)]
    )
    result = df.with_columns(
        pl.col("timestamp").dt.truncate(pl.col("truncate_interval"))
    )
    assert result.shape == (0, 2)
    assert result.schema == {
        "timestamp": pl.Datetime("us"),
        "truncate_interval": pl.Utf8,
    }

    # Test with Date
    df = pl.DataFrame(schema=[("date", pl.Date), ("truncate_interval", pl.Utf8)])
    result = df.with_columns(pl.col("date").dt.truncate(pl.col("truncate_interval")))
    assert result.shape == (0, 2)
    assert result.schema == {"date": pl.Date, "truncate_interval": pl.Utf8}


def test_round_empty_22835() -> None:
    # Test with Datetime
    df = pl.DataFrame(schema=[("timestamp", pl.Datetime), ("round_interval", pl.Utf8)])
    result = df.with_columns(pl.col("timestamp").dt.round(pl.col("round_interval")))
    assert result.shape == (0, 2)
    assert result.schema == {"timestamp": pl.Datetime("us"), "round_interval": pl.Utf8}

    # Test with Date
    df = pl.DataFrame(schema=[("date", pl.Date), ("round_interval", pl.Utf8)])
    result = df.with_columns(pl.col("date").dt.round(pl.col("round_interval")))
    assert result.shape == (0, 2)
    assert result.schema == {"date": pl.Date, "round_interval": pl.Utf8}
