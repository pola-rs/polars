# mypy: disable-error-code="redundant-expr"
from __future__ import annotations

import enum
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from hypothesis import given

import polars as pl
from polars.testing import assert_frame_equal
from polars.testing.parametric.strategies import series
from polars.testing.parametric.strategies.data import datetimes

if TYPE_CHECKING:
    from polars._typing import PolarsDataType, TimeUnit


from enum import StrEnum

PyStrEnum: type[enum.Enum] | None = StrEnum


@pytest.mark.parametrize(
    "input",
    [
        [[1, 2], [3, 4, 5]],
        [1, 2, 3],
    ],
)
def test_lit_list_input(input: list[Any]) -> None:
    df = pl.DataFrame({"a": [1, 2]})
    result = df.with_columns(pl.lit(input).first())
    expected = pl.DataFrame({"a": [1, 2], "literal": [input, input]})
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    "input",
    [
        ([1, 2], [3, 4, 5]),
        (1, 2, 3),
    ],
)
def test_lit_tuple_input(input: tuple[Any, ...]) -> None:
    df = pl.DataFrame({"a": [1, 2]})
    result = df.with_columns(pl.lit(input).first())

    expected = pl.DataFrame({"a": [1, 2], "literal": [list(input), list(input)]})
    assert_frame_equal(result, expected)


def test_lit_numpy_array_input() -> None:
    df = pl.DataFrame({"a": [1, 2]})
    input = np.array([3, 4])

    result = df.with_columns(pl.lit(input, dtype=pl.Int64))

    expected = pl.DataFrame({"a": [1, 2], "literal": [3, 4]})
    assert_frame_equal(result, expected)


def test_lit_ambiguous_datetimes_11379() -> None:
    df = pl.DataFrame(
        {
            "ts": pl.datetime_range(
                datetime(2020, 10, 25),
                datetime(2020, 10, 25, 2),
                "1h",
                time_zone="Europe/London",
                eager=True,
            )
        }
    )
    for i in range(df.height):
        result = df.filter(pl.col("ts") >= df["ts"][i])
        expected = df[i:]
        assert_frame_equal(result, expected)


def test_list_datetime_11571() -> None:
    sec_np_ns = np.timedelta64(1_000_000_000, "ns")
    sec_np_us = np.timedelta64(1_000_000, "us")
    assert pl.select(pl.lit(sec_np_ns))[0, 0] == timedelta(seconds=1)
    assert pl.select(pl.lit(sec_np_us))[0, 0] == timedelta(seconds=1)


@pytest.mark.parametrize(
    ("input", "dtype"),
    [
        pytest.param(-(2**31), pl.Int32, id="i32 min"),
        pytest.param(-(2**31) - 1, pl.Int64, id="below i32 min"),
        pytest.param(2**31 - 1, pl.Int32, id="i32 max"),
        pytest.param(2**31, pl.Int64, id="above i32 max"),
        pytest.param(2**63 - 1, pl.Int64, id="i64 max"),
        pytest.param(2**63, pl.UInt64, id="above i64 max"),
    ],
)
def test_lit_int_return_type(input: int, dtype: PolarsDataType) -> None:
    assert pl.select(pl.lit(input)).to_series().dtype == dtype


def test_lit_unsupported_type() -> None:
    with pytest.raises(
        TypeError,
        match="cannot create expression literal for value of type LazyFrame",
    ):
        pl.lit(pl.LazyFrame({"a": [1, 2, 3]}))


@pytest.mark.parametrize(
    "EnumBase",
    [
        (enum.Enum,),
        (str, enum.Enum),
        *([(PyStrEnum,)] if PyStrEnum is not None else []),
    ],
)
def test_lit_enum_input_16668(EnumBase: tuple[type, ...]) -> None:
    # https://github.com/pola-rs/polars/issues/16668

    class State(*EnumBase):  # type: ignore[misc]
        NSW = "New South Wales"
        QLD = "Queensland"
        VIC = "Victoria"

    # validate that frame schema has inferred the enum
    df = pl.DataFrame({"state": [State.NSW, State.VIC]})
    assert df.schema == {
        "state": pl.Enum(["New South Wales", "Queensland", "Victoria"])
    }

    # check use of enum as lit/constraint
    value = State.VIC
    expected = "Victoria"

    for lit_value in (
        pl.lit(value),
        pl.lit(value.value),  # type: ignore[attr-defined]
    ):
        assert pl.select(lit_value).item() == expected
        assert df.filter(state=value).item() == expected
        assert df.filter(state=lit_value).item() == expected

    assert df.filter(pl.col("state") == State.QLD).is_empty()
    assert df.filter(pl.col("state") != State.QLD).height == 2


@pytest.mark.parametrize(
    "EnumBase",
    [
        (enum.Enum,),
        (enum.Flag,),
        (enum.IntEnum,),
        (enum.IntFlag,),
        (int, enum.Enum),
    ],
)
def test_lit_enum_input_non_string(EnumBase: tuple[type, ...]) -> None:
    # https://github.com/pola-rs/polars/issues/16668

    class Number(*EnumBase):  # type: ignore[misc]
        ONE = 1
        TWO = 2

    value = Number.ONE

    result = pl.lit(value)
    assert pl.select(result).dtypes[0] == pl.Int32
    assert pl.select(result).item() == 1

    result = pl.lit(value, dtype=pl.Int8)
    assert pl.select(result).dtypes[0] == pl.Int8
    assert pl.select(result).item() == 1


@given(value=datetimes("ns"))
def test_datetime_ns(value: datetime) -> None:
    result = pl.select(pl.lit(value, dtype=pl.Datetime("ns")))["literal"][0]
    assert result == value


@given(value=datetimes("us"))
def test_datetime_us(value: datetime) -> None:
    result = pl.select(pl.lit(value, dtype=pl.Datetime("us")))["literal"][0]
    assert result == value
    result = pl.select(pl.lit(value, dtype=pl.Datetime))["literal"][0]
    assert result == value


@given(value=datetimes("ms"))
def test_datetime_ms(value: datetime) -> None:
    result = pl.select(pl.lit(value, dtype=pl.Datetime("ms")))["literal"][0]
    expected_microsecond = value.microsecond // 1000 * 1000
    assert result == value.replace(microsecond=expected_microsecond)


def test_np_datetime64_as_date_24521() -> None:
    result = pl.select(pl.lit(np.datetime64("2020-12-27")))
    series = result.get_column("literal")
    assert series.dtype == pl.Date
    assert series[0] == date(2020, 12, 27)


@pytest.mark.may_fail_cloud  # @cloud-decimal
def test_lit_decimal() -> None:
    value = Decimal("0.1")

    expr = pl.lit(value)
    df = pl.select(expr)
    result = df.item()

    assert df.dtypes[0] == pl.Decimal(None, 1)
    assert result == value


def test_lit_string_float() -> None:
    value = 3.2

    expr = pl.lit(value, dtype=pl.Utf8)
    df = pl.select(expr)
    result = df.item()

    assert df.dtypes[0] == pl.String
    assert result == str(value)


@pytest.mark.may_fail_cloud  # @cloud-decimal
@given(s=series(min_size=1, max_size=1, allow_null=False, allowed_dtypes=pl.Decimal))
def test_lit_decimal_parametric(s: pl.Series) -> None:
    scale = s.dtype.scale  # type: ignore[attr-defined]
    value = s.item()

    expr = pl.lit(value)
    df = pl.select(expr)
    result = df.item()

    assert df.dtypes[0] == pl.Decimal(None, scale)
    assert result == value


@pytest.mark.parametrize(
    "item",
    [pytest.param({}, marks=pytest.mark.may_fail_cloud), {"foo": 1}],
)
def test_lit_structs(item: Any) -> None:
    assert pl.select(pl.lit(item)).to_dict(as_series=False) == {"literal": [item]}


@pytest.mark.parametrize(
    ("value", "expected_dtype"),
    [
        (np.float32(1.2), pl.Float32),
        (np.float64(1.2), pl.Float64),
        (np.int8(1), pl.Int8),
        (np.uint8(1), pl.UInt8),
        (np.int16(1), pl.Int16),
        (np.uint16(1), pl.UInt16),
        (np.int32(1), pl.Int32),
        (np.uint32(1), pl.UInt32),
        (np.int64(1), pl.Int64),
        (np.uint64(1), pl.UInt64),
    ],
)
def test_numpy_lit(value: Any, expected_dtype: PolarsDataType) -> None:
    result = pl.select(pl.lit(value)).get_column("literal")
    assert result.dtype == expected_dtype


def test_lit_object_type_25713() -> None:
    obj = time(hour=1)
    out = pl.select(pl.lit(obj, dtype=pl.Object))
    expected = pl.DataFrame({"literal": [obj]}, schema={"literal": pl.Object})
    assert out.to_dict(as_series=False) == expected.to_dict(as_series=False)


def test_allow_dtype_expr_lit_26644() -> None:
    result = pl.DataFrame().select(
        pl.lit(None, pl.dtype_of(pl.lit(["abc"])).list.inner_dtype())
    )
    expected = pl.DataFrame({"literal": pl.Series([None], dtype=pl.String)})
    assert_frame_equal(result, expected)


@pytest.mark.parametrize("time_zone", ["Europe/Amsterdam", "America/New_York", "UTC"])
@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_lit_naive_datetime_tz_aware_dtype_31109(
    time_zone: str, time_unit: TimeUnit
) -> None:
    # a naive datetime is read as UTC, the same as the Series constructor
    dtype = pl.Datetime(time_unit, time_zone)
    value = datetime(2020, 1, 1, 12)
    expected = value.replace(tzinfo=UTC).astimezone(ZoneInfo(time_zone))

    result = pl.select(pl.lit(value, dtype=dtype)).item()
    assert result == expected
    assert result == pl.Series([value], dtype=dtype).item()
    assert result == pl.select(pl.lit([value], dtype=pl.List(dtype))).item()[0]
    assert result == pl.select(pl.repeat(value, 1, dtype=dtype)).item()


@pytest.mark.parametrize("time_zone", ["Europe/Amsterdam", "America/New_York"])
def test_lit_date_tz_aware_dtype_31109(time_zone: str) -> None:
    # a date is read as midnight UTC, the same as the Series constructor
    dtype = pl.Datetime("us", time_zone)
    value = date(2020, 1, 1)
    expected = datetime(2020, 1, 1, tzinfo=UTC).astimezone(ZoneInfo(time_zone))

    result = pl.select(pl.lit(value, dtype=dtype)).item()
    assert result == expected
    assert result == pl.Series([value], dtype=dtype).item()


def test_lit_aware_datetime_tz_aware_dtype_unchanged_31109() -> None:
    # a datetime that already has the dtype's time zone keeps its wall time
    tz = ZoneInfo("Europe/Amsterdam")
    value = datetime(2020, 1, 1, 12, tzinfo=tz)
    result = pl.select(pl.lit(value, dtype=pl.Datetime("us", "Europe/Amsterdam")))
    assert result.item() == value
