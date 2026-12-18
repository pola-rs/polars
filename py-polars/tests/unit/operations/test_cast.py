from __future__ import annotations

import math
import operator
import re
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pytest

import polars as pl
from polars._utils.constants import MS_PER_SECOND, NS_PER_SECOND, US_PER_SECOND
from polars.exceptions import ComputeError, InvalidOperationError
from polars.testing import assert_frame_equal
from polars.testing.asserts.series import assert_series_equal
from tests.unit.conftest import INTEGER_DTYPES, NUMERIC_DTYPES

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import PolarsDataType, PythonDataType


def test_invalid_string_date() -> None:
    df = pl.DataFrame({"x1": ["2021-01-aa"]})

    with pytest.raises(InvalidOperationError):
        df.with_columns(**{"x1-date": pl.col("x1").cast(pl.Date)})


def test_invalid_string_datetime() -> None:
    df = pl.DataFrame({"x1": ["2021-12-19 00:39:57", "2022-12-19 16:39:57"]})
    with pytest.raises(InvalidOperationError):
        df.with_columns(
            **{"x1-datetime-ns": pl.col("x1").cast(pl.Datetime(time_unit="ns"))}
        )


@pytest.mark.parametrize(("dtype"), [pl.Int8, pl.Int16, pl.Int32, pl.Int64])
def test_leading_plus_zero_int(dtype: pl.DataType) -> None:
    s_int = pl.Series(
        [
            "-000000000000002",
            "-1",
            "-0",
            "0",
            "+0",
            "1",
            "+1",
            "0000000000000000000002",
            "+000000000000000000003",
        ]
    )
    assert_series_equal(
        s_int.cast(dtype), pl.Series([-2, -1, 0, 0, 0, 1, 1, 2, 3], dtype=dtype)
    )


@pytest.mark.parametrize(("dtype"), [pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64])
def test_leading_plus_zero_uint(dtype: pl.DataType) -> None:
    s_int = pl.Series(
        ["0", "+0", "1", "+1", "0000000000000000000002", "+000000000000000000003"]
    )
    assert_series_equal(s_int.cast(dtype), pl.Series([0, 0, 1, 1, 2, 3], dtype=dtype))


@pytest.mark.parametrize(("dtype"), [pl.Float32, pl.Float64])
def test_leading_plus_zero_float(dtype: pl.DataType) -> None:
    s_float = pl.Series(
        [
            "-000000000000002.0",
            "-1.0",
            "-.5",
            "-0.0",
            "0.",
            "+0",
            "+.5",
            "1",
            "+1",
            "0000000000000000000002",
            "+000000000000000000003",
        ]
    )
    assert_series_equal(
        s_float.cast(dtype),
        pl.Series(
            [-2.0, -1.0, -0.5, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 2.0, 3.0], dtype=dtype
        ),
    )


def _cast_series(
    val: int | datetime | date | time | timedelta,
    dtype_in: PolarsDataType,
    dtype_out: PolarsDataType,
    strict: bool,
) -> int | datetime | date | time | timedelta | None:
    return pl.Series("a", [val], dtype=dtype_in).cast(dtype_out, strict=strict).item()  # type: ignore[no-any-return]


def _cast_expr(
    val: int | datetime | date | time | timedelta,
    dtype_in: PolarsDataType,
    dtype_out: PolarsDataType,
    strict: bool,
) -> int | datetime | date | time | timedelta | None:
    return (  # type: ignore[no-any-return]
        pl.Series("a", [val], dtype=dtype_in)
        .to_frame()
        .select(pl.col("a").cast(dtype_out, strict=strict))
        .item()
    )


def _cast_lit(
    val: int | datetime | date | time | timedelta,
    dtype_in: PolarsDataType,
    dtype_out: PolarsDataType,
    strict: bool,
) -> int | datetime | date | time | timedelta | None:
    return pl.select(pl.lit(val, dtype=dtype_in).cast(dtype_out, strict=strict)).item()  # type: ignore[no-any-return]


@pytest.mark.parametrize(
    ("value", "from_dtype", "to_dtype", "should_succeed", "expected_value"),
    [
        (-1, pl.Int8, pl.UInt8, False, None),
        (-1, pl.Int16, pl.UInt16, False, None),
        (-1, pl.Int32, pl.UInt32, False, None),
        (-1, pl.Int64, pl.UInt64, False, None),
        (2**7, pl.UInt8, pl.Int8, False, None),
        (2**15, pl.UInt16, pl.Int16, False, None),
        (2**31, pl.UInt32, pl.Int32, False, None),
        (2**63, pl.UInt64, pl.Int64, False, None),
        (2**7 - 1, pl.UInt8, pl.Int8, True, 2**7 - 1),
        (2**15 - 1, pl.UInt16, pl.Int16, True, 2**15 - 1),
        (2**31 - 1, pl.UInt32, pl.Int32, True, 2**31 - 1),
        (2**63 - 1, pl.UInt64, pl.Int64, True, 2**63 - 1),
    ],
)
def test_strict_cast_int(
    value: int,
    from_dtype: PolarsDataType,
    to_dtype: PolarsDataType,
    should_succeed: bool,
    expected_value: Any,
) -> None:
    args = [value, from_dtype, to_dtype, True]
    if should_succeed:
        assert _cast_series(*args) == expected_value  # type: ignore[arg-type]
        assert _cast_expr(*args) == expected_value  # type: ignore[arg-type]
        assert _cast_lit(*args) == expected_value  # type: ignore[arg-type]
    else:
        with pytest.raises(InvalidOperationError):
            _cast_series(*args)  # type: ignore[arg-type]
        with pytest.raises(InvalidOperationError):
            _cast_expr(*args)  # type: ignore[arg-type]
        with pytest.raises(InvalidOperationError):
            _cast_lit(*args)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("value", "from_dtype", "to_dtype", "expected_value"),
    [
        (-1, pl.Int8, pl.UInt8, None),
        (-1, pl.Int16, pl.UInt16, None),
        (-1, pl.Int32, pl.UInt32, None),
        (-1, pl.Int64, pl.UInt64, None),
        (2**7, pl.UInt8, pl.Int8, None),
        (2**15, pl.UInt16, pl.Int16, None),
        (2**31, pl.UInt32, pl.Int32, None),
        (2**63, pl.UInt64, pl.Int64, None),
        (2**7 - 1, pl.UInt8, pl.Int8, 2**7 - 1),
        (2**15 - 1, pl.UInt16, pl.Int16, 2**15 - 1),
        (2**31 - 1, pl.UInt32, pl.Int32, 2**31 - 1),
        (2**63 - 1, pl.UInt64, pl.Int64, 2**63 - 1),
    ],
)
def test_cast_int(
    value: int,
    from_dtype: PolarsDataType,
    to_dtype: PolarsDataType,
    expected_value: Any,
) -> None:
    args = [value, from_dtype, to_dtype, False]
    assert _cast_series(*args) == expected_value  # type: ignore[arg-type]
    assert _cast_expr(*args) == expected_value  # type: ignore[arg-type]
    assert _cast_lit(*args) == expected_value  # type: ignore[arg-type]


def _cast_series_t(
    val: int | datetime | date | time | timedelta,
    dtype_in: PolarsDataType,
    dtype_out: PolarsDataType,
    strict: bool,
) -> pl.Series:
    return pl.Series("a", [val], dtype=dtype_in).cast(dtype_out, strict=strict)


def _cast_expr_t(
    val: int | datetime | date | time | timedelta,
    dtype_in: PolarsDataType,
    dtype_out: PolarsDataType,
    strict: bool,
) -> pl.Series:
    return (
        pl.Series("a", [val], dtype=dtype_in)
        .to_frame()
        .select(pl.col("a").cast(dtype_out, strict=strict))
        .to_series()
    )


def _cast_lit_t(
    val: int | datetime | date | time | timedelta,
    dtype_in: PolarsDataType,
    dtype_out: PolarsDataType,
    strict: bool,
) -> pl.Series:
    return pl.select(
        pl.lit(val, dtype=dtype_in).cast(dtype_out, strict=strict)
    ).to_series()


@pytest.mark.parametrize(
    (
        "value",
        "from_dtype",
        "to_dtype",
        "should_succeed",
        "expected_value",
    ),
    [
        # date to datetime
        (date(1970, 1, 1), pl.Date, pl.Datetime("ms"), True, datetime(1970, 1, 1)),
        (date(1970, 1, 1), pl.Date, pl.Datetime("us"), True, datetime(1970, 1, 1)),
        (date(1970, 1, 1), pl.Date, pl.Datetime("ns"), True, datetime(1970, 1, 1)),
        # datetime to date
        (datetime(1970, 1, 1), pl.Datetime("ms"), pl.Date, True, date(1970, 1, 1)),
        (datetime(1970, 1, 1), pl.Datetime("us"), pl.Date, True, date(1970, 1, 1)),
        (datetime(1970, 1, 1), pl.Datetime("ns"), pl.Date, True, date(1970, 1, 1)),
        # datetime to time
        (datetime(2000, 1, 1, 1, 0, 0), pl.Datetime("ms"), pl.Time, True, time(hour=1)),
        (datetime(2000, 1, 1, 1, 0, 0), pl.Datetime("us"), pl.Time, True, time(hour=1)),
        (datetime(2000, 1, 1, 1, 0, 0), pl.Datetime("ns"), pl.Time, True, time(hour=1)),
        # duration to int
        (timedelta(seconds=1), pl.Duration("ms"), pl.Int32, True, MS_PER_SECOND),
        (timedelta(seconds=1), pl.Duration("us"), pl.Int64, True, US_PER_SECOND),
        (timedelta(seconds=1), pl.Duration("ns"), pl.Int64, True, NS_PER_SECOND),
        # time to duration
        (time(hour=1), pl.Time, pl.Duration("ms"), True, timedelta(hours=1)),
        (time(hour=1), pl.Time, pl.Duration("us"), True, timedelta(hours=1)),
        (time(hour=1), pl.Time, pl.Duration("ns"), True, timedelta(hours=1)),
        # int to date
        (100, pl.UInt8, pl.Date, True, date(1970, 4, 11)),
        (100, pl.UInt16, pl.Date, True, date(1970, 4, 11)),
        (100, pl.UInt32, pl.Date, True, date(1970, 4, 11)),
        (100, pl.UInt64, pl.Date, True, date(1970, 4, 11)),
        (100, pl.Int8, pl.Date, True, date(1970, 4, 11)),
        (100, pl.Int16, pl.Date, True, date(1970, 4, 11)),
        (100, pl.Int32, pl.Date, True, date(1970, 4, 11)),
        (100, pl.Int64, pl.Date, True, date(1970, 4, 11)),
        # failures
        (2**63 - 1, pl.Int64, pl.Date, False, None),
        (-(2**62), pl.Int64, pl.Date, False, None),
        (date(1970, 5, 10), pl.Date, pl.Int8, False, None),
        (date(2149, 6, 7), pl.Date, pl.Int16, False, None),
        (datetime(9999, 12, 31), pl.Datetime, pl.Int8, False, None),
        (datetime(9999, 12, 31), pl.Datetime, pl.Int16, False, None),
    ],
)
def test_strict_cast_temporal(
    value: int,
    from_dtype: PolarsDataType,
    to_dtype: PolarsDataType,
    should_succeed: bool,
    expected_value: Any,
) -> None:
    args = [value, from_dtype, to_dtype, True]
    if should_succeed:
        out = _cast_series_t(*args)  # type: ignore[arg-type]
        assert out.item() == expected_value
        assert out.dtype == to_dtype
        out = _cast_expr_t(*args)  # type: ignore[arg-type]
        assert out.item() == expected_value
        assert out.dtype == to_dtype
        out = _cast_lit_t(*args)  # type: ignore[arg-type]
        assert out.item() == expected_value
        assert out.dtype == to_dtype
    else:
        with pytest.raises(InvalidOperationError):
            _cast_series_t(*args)  # type: ignore[arg-type]
        with pytest.raises(InvalidOperationError):
            _cast_expr_t(*args)  # type: ignore[arg-type]
        with pytest.raises(InvalidOperationError):
            _cast_lit_t(*args)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    (
        "value",
        "from_dtype",
        "to_dtype",
        "expected_value",
    ),
    [
        # date to datetime
        (date(1970, 1, 1), pl.Date, pl.Datetime("ms"), datetime(1970, 1, 1)),
        (date(1970, 1, 1), pl.Date, pl.Datetime("us"), datetime(1970, 1, 1)),
        (date(1970, 1, 1), pl.Date, pl.Datetime("ns"), datetime(1970, 1, 1)),
        # datetime to date
        (datetime(1970, 1, 1), pl.Datetime("ms"), pl.Date, date(1970, 1, 1)),
        (datetime(1970, 1, 1), pl.Datetime("us"), pl.Date, date(1970, 1, 1)),
        (datetime(1970, 1, 1), pl.Datetime("ns"), pl.Date, date(1970, 1, 1)),
        # datetime to time
        (datetime(2000, 1, 1, 1, 0, 0), pl.Datetime("ms"), pl.Time, time(hour=1)),
        (datetime(2000, 1, 1, 1, 0, 0), pl.Datetime("us"), pl.Time, time(hour=1)),
        (datetime(2000, 1, 1, 1, 0, 0), pl.Datetime("ns"), pl.Time, time(hour=1)),
        # duration to int
        (timedelta(seconds=1), pl.Duration("ms"), pl.Int32, MS_PER_SECOND),
        (timedelta(seconds=1), pl.Duration("us"), pl.Int64, US_PER_SECOND),
        (timedelta(seconds=1), pl.Duration("ns"), pl.Int64, NS_PER_SECOND),
        # time to duration
        (time(hour=1), pl.Time, pl.Duration("ms"), timedelta(hours=1)),
        (time(hour=1), pl.Time, pl.Duration("us"), timedelta(hours=1)),
        (time(hour=1), pl.Time, pl.Duration("ns"), timedelta(hours=1)),
        # int to date
        (100, pl.UInt8, pl.Date, date(1970, 4, 11)),
        (100, pl.UInt16, pl.Date, date(1970, 4, 11)),
        (100, pl.UInt32, pl.Date, date(1970, 4, 11)),
        (100, pl.UInt64, pl.Date, date(1970, 4, 11)),
        (100, pl.Int8, pl.Date, date(1970, 4, 11)),
        (100, pl.Int16, pl.Date, date(1970, 4, 11)),
        (100, pl.Int32, pl.Date, date(1970, 4, 11)),
        (100, pl.Int64, pl.Date, date(1970, 4, 11)),
        # failures
        (2**63 - 1, pl.Int64, pl.Date, None),
        (-(2**62), pl.Int64, pl.Date, None),
        (date(1970, 5, 10), pl.Date, pl.Int8, None),
        (date(2149, 6, 7), pl.Date, pl.Int16, None),
        (datetime(9999, 12, 31), pl.Datetime, pl.Int8, None),
        (datetime(9999, 12, 31), pl.Datetime, pl.Int16, None),
    ],
)
def test_cast_temporal(
    value: int,
    from_dtype: PolarsDataType,
    to_dtype: PolarsDataType,
    expected_value: Any,
) -> None:
    args = [value, from_dtype, to_dtype, False]
    out = _cast_series_t(*args)  # type: ignore[arg-type]
    if expected_value is None:
        assert out.item() is None
    else:
        assert out.item() == expected_value
        assert out.dtype == to_dtype

    out = _cast_expr_t(*args)  # type: ignore[arg-type]
    if expected_value is None:
        assert out.item() is None
    else:
        assert out.item() == expected_value
        assert out.dtype == to_dtype

    out = _cast_lit_t(*args)  # type: ignore[arg-type]
    if expected_value is None:
        assert out.item() is None
    else:
        assert out.item() == expected_value
        assert out.dtype == to_dtype


@pytest.mark.parametrize(
    (
        "value",
        "from_dtype",
        "to_dtype",
        "expected_value",
    ),
    [
        (str(2**7 - 1), pl.String, pl.Int8, 2**7 - 1),
        (str(2**15 - 1), pl.String, pl.Int16, 2**15 - 1),
        (str(2**31 - 1), pl.String, pl.Int32, 2**31 - 1),
        (str(2**63 - 1), pl.String, pl.Int64, 2**63 - 1),
        ("1.0", pl.String, pl.Float32, 1.0),
        ("1.0", pl.String, pl.Float64, 1.0),
        # overflow
        (str(2**7), pl.String, pl.Int8, None),
        (str(2**15), pl.String, pl.Int16, None),
        (str(2**31), pl.String, pl.Int32, None),
        (str(2**63), pl.String, pl.Int64, None),
    ],
)
def test_cast_string(
    value: int,
    from_dtype: PolarsDataType,
    to_dtype: PolarsDataType,
    expected_value: Any,
) -> None:
    args = [value, from_dtype, to_dtype, False]
    out = _cast_series_t(*args)  # type: ignore[arg-type]
    if expected_value is None:
        assert out.item() is None
    else:
        assert out.item() == expected_value
        assert out.dtype == to_dtype

    out = _cast_expr_t(*args)  # type: ignore[arg-type]
    if expected_value is None:
        assert out.item() is None
    else:
        assert out.item() == expected_value
        assert out.dtype == to_dtype

    out = _cast_lit_t(*args)  # type: ignore[arg-type]
    if expected_value is None:
        assert out.item() is None
    else:
        assert out.item() == expected_value
        assert out.dtype == to_dtype


@pytest.mark.parametrize(
    (
        "value",
        "from_dtype",
        "to_dtype",
        "should_succeed",
        "expected_value",
    ),
    [
        (str(2**7 - 1), pl.String, pl.Int8, True, 2**7 - 1),
        (str(2**15 - 1), pl.String, pl.Int16, True, 2**15 - 1),
        (str(2**31 - 1), pl.String, pl.Int32, True, 2**31 - 1),
        (str(2**63 - 1), pl.String, pl.Int64, True, 2**63 - 1),
        ("1.0", pl.String, pl.Float32, True, 1.0),
        ("1.0", pl.String, pl.Float64, True, 1.0),
        # overflow
        (str(2**7), pl.String, pl.Int8, False, None),
        (str(2**15), pl.String, pl.Int16, False, None),
        (str(2**31), pl.String, pl.Int32, False, None),
        (str(2**63), pl.String, pl.Int64, False, None),
    ],
)
def test_strict_cast_string(
    value: int,
    from_dtype: PolarsDataType,
    to_dtype: PolarsDataType,
    should_succeed: bool,
    expected_value: Any,
) -> None:
    args = [value, from_dtype, to_dtype, True]
    if should_succeed:
        out = _cast_series_t(*args)  # type: ignore[arg-type]
        assert out.item() == expected_value
        assert out.dtype == to_dtype
        out = _cast_expr_t(*args)  # type: ignore[arg-type]
        assert out.item() == expected_value
        assert out.dtype == to_dtype
        out = _cast_lit_t(*args)  # type: ignore[arg-type]
        assert out.item() == expected_value
        assert out.dtype == to_dtype
    else:
        with pytest.raises(InvalidOperationError):
            _cast_series_t(*args)  # type: ignore[arg-type]
        with pytest.raises(InvalidOperationError):
            _cast_expr_t(*args)  # type: ignore[arg-type]
        with pytest.raises(InvalidOperationError):
            _cast_lit_t(*args)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "dtype_in",
    [(pl.Categorical), (pl.Enum(["1"]))],
)
@pytest.mark.parametrize(
    "dtype_out",
    [
        pl.String,
        pl.Categorical,
        pl.Enum(["1", "2"]),
    ],
)
def test_cast_categorical_name_retention(
    dtype_in: PolarsDataType, dtype_out: PolarsDataType
) -> None:
    assert pl.Series("a", ["1"], dtype=dtype_in).cast(dtype_out).name == "a"


def test_cast_date_to_time() -> None:
    s = pl.Series([date(1970, 1, 1), date(2000, 12, 31)])
    msg = "casting from Date to Time not supported"
    with pytest.raises(InvalidOperationError, match=msg):
        s.cast(pl.Time)


def test_cast_time_to_date() -> None:
    s = pl.Series([time(0, 0), time(20, 00)])
    msg = "casting from Time to Date not supported"
    with pytest.raises(InvalidOperationError, match=msg):
        s.cast(pl.Date)


def test_cast_decimal_to_boolean() -> None:
    s = pl.Series("s", [Decimal("0.0"), Decimal("1.5"), Decimal("-1.5")])
    assert_series_equal(s.cast(pl.Boolean), pl.Series("s", [False, True, True]))

    df = s.to_frame()
    assert_frame_equal(
        df.select(pl.col("s").cast(pl.Boolean)),
        pl.DataFrame({"s": [False, True, True]}),
    )


def test_cast_array_to_different_width() -> None:
    s = pl.Series([[1, 2], [3, 4]], dtype=pl.Array(pl.Int8, 2))
    with pytest.raises(
        InvalidOperationError, match="cannot cast Array to a different width"
    ):
        s.cast(pl.Array(pl.Int16, 3))


def test_cast_decimal_to_decimal_high_precision() -> None:
    precision = 22
    values = [Decimal("9" * precision)]
    s = pl.Series(values, dtype=pl.Decimal(None, 0))

    target_dtype = pl.Decimal(precision, 0)
    result = s.cast(target_dtype)

    assert result.dtype == target_dtype
    assert result.to_list() == values


@pytest.mark.parametrize("value", [float("inf"), float("nan"), 1e9, -1e9])
def test_invalid_cast_float_to_decimal(value: float) -> None:
    s = pl.Series([value], dtype=pl.Float64)
    with pytest.raises(
        InvalidOperationError,
        match=r"conversion from `f64` to `decimal\[10,2\]` failed",
    ):
        s.cast(pl.Decimal(10, 2))


def test_err_on_time_datetime_cast() -> None:
    s = pl.Series([time(10, 0, 0), time(11, 30, 59)])
    with pytest.raises(
        InvalidOperationError,
        match=r"casting from Time to Datetime\('μs'\) not supported; consider using `dt\.combine`",
    ):
        s.cast(pl.Datetime)


def test_err_on_invalid_time_zone_cast() -> None:
    s = pl.Series([datetime(2021, 1, 1)])
    with pytest.raises(ComputeError, match=r"unable to parse time zone: 'qwerty'"):
        s.cast(pl.Datetime("us", "qwerty"))


def test_invalid_inner_type_cast_list() -> None:
    s = pl.Series([[-1, 1]])
    with pytest.raises(
        InvalidOperationError,
        match=r"cannot cast List inner type: 'Int64' to Categorical",
    ):
        s.cast(pl.List(pl.Categorical))


@pytest.mark.parametrize(
    ("values", "result"),
    [
        ([[]], [b""]),
        ([[1, 2], [3, 4]], [b"\x01\x02", b"\x03\x04"]),
        ([[1, 2], None, [3, 4]], [b"\x01\x02", None, b"\x03\x04"]),
        (
            [None, [111, 110, 101], [12, None], [116, 119, 111], list(range(256))],
            [
                None,
                b"one",
                # A list with a null in it gets turned into a null:
                None,
                b"two",
                bytes(i for i in range(256)),
            ],
        ),
    ],
)
def test_list_uint8_to_bytes(
    values: list[list[int | None] | None], result: list[bytes | None]
) -> None:
    s = pl.Series(
        values,
        dtype=pl.List(pl.UInt8()),
    )
    assert s.cast(pl.Binary(), strict=False).to_list() == result


def test_list_uint8_to_bytes_strict() -> None:
    series = pl.Series(
        [[1, 2], [3, 4]],
        dtype=pl.List(pl.UInt8()),
    )
    assert series.cast(pl.Binary(), strict=True).to_list() == [b"\x01\x02", b"\x03\x04"]

    series = pl.Series(
        "mycol",
        [[1, 2], [3, None]],
        dtype=pl.List(pl.UInt8()),
    )
    with pytest.raises(
        InvalidOperationError,
        match="conversion from `list\\[u8\\]` to `binary` failed in column 'mycol' for 1 out of 2 values: \\[\\[3, null\\]\\]",
    ):
        series.cast(pl.Binary(), strict=True)


def test_all_null_cast_5826() -> None:
    df = pl.DataFrame(data=[pl.Series("a", [None], dtype=pl.String)])
    out = df.with_columns(pl.col("a").cast(pl.Boolean))
    assert out.dtypes == [pl.Boolean]
    assert out.item() is None


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_bool_numeric_supertype(dtype: PolarsDataType) -> None:
    df = pl.DataFrame({"v": [1, 2, 3, 4, 5, 6]})
    result = df.select((pl.col("v") < 3).sum().cast(dtype) / pl.len())
    assert result.item() - 0.3333333 <= 0.00001


@pytest.mark.parametrize("dtype", [pl.String(), pl.String, str])
def test_cast_consistency(dtype: PolarsDataType | PythonDataType) -> None:
    assert pl.DataFrame(height=1).with_columns(a=pl.lit(0.0)).with_columns(
        b=pl.col("a").cast(dtype), c=pl.lit(0.0).cast(dtype)
    ).to_dict(as_series=False) == {"a": [0.0], "b": ["0.0"], "c": ["0.0"]}


def test_cast_int_to_string_unsets_sorted_flag_19424() -> None:
    s = pl.Series([1, 2]).set_sorted()
    assert s.flags["SORTED_ASC"]
    assert not s.cast(pl.String).flags["SORTED_ASC"]


@pytest.mark.parametrize(
    ("values", "from_dtype", "to_dtype", "expected"),
    [
        (
            [date(1, 1, 1), date(1969, 12, 31), date(2000, 5, 5), date(9999, 12, 31)],
            pl.Date,
            pl.Datetime("ns"),
            [datetime(1969, 12, 31), datetime(2000, 5, 5)],
        ),
        (
            [
                datetime(1, 1, 1),
                datetime(1969, 12, 31),
                datetime(2000, 5, 5),
                datetime(9999, 12, 31),
            ],
            pl.Datetime("us"),
            pl.Datetime("ns"),
            [datetime(1969, 12, 31), datetime(2000, 5, 5)],
        ),
        # Datetimes outside the range of `Date` can't be printed, so build them from
        # integer timestamps.
        (
            [-(2**62), -86_400_000, 0, 2**62],
            pl.Datetime("ms"),
            pl.Date,
            [date(1969, 12, 31), date(1970, 1, 1)],
        ),
    ],
)
def test_cast_temporal_overflow_unsets_sorted_flag_30077(
    values: list[Any],
    from_dtype: PolarsDataType,
    to_dtype: PolarsDataType,
    expected: list[Any],
) -> None:
    s = pl.Series(values).cast(from_dtype).sort()
    assert s.flags["SORTED_ASC"]

    # The out-of-range values at both ends become null.
    result = s.cast(to_dtype, strict=False)
    assert result.to_list() == [None, *expected, None]
    assert not result.flags["SORTED_ASC"]
    assert result.min() == expected[0]
    assert result.max() == expected[1]
    assert result.n_unique() == 3


@pytest.mark.parametrize(
    ("values", "from_dtype", "to_dtype"),
    [
        ([None, date(1969, 12, 31), date(2000, 5, 5)], pl.Date, pl.Datetime("ns")),
        (
            [None, datetime(1969, 12, 31), datetime(2000, 5, 5)],
            pl.Datetime("us"),
            pl.Datetime("ns"),
        ),
        (
            [None, datetime(1969, 12, 31), datetime(2000, 5, 5)],
            pl.Datetime("ms"),
            pl.Date,
        ),
    ],
)
def test_cast_temporal_in_range_keeps_sorted_flag_30077(
    values: list[Any], from_dtype: PolarsDataType, to_dtype: PolarsDataType
) -> None:
    s = pl.Series(values, dtype=from_dtype).sort()
    assert s.flags["SORTED_ASC"]
    assert s.cast(to_dtype, strict=False).flags["SORTED_ASC"]


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize(
    ("values", "from_dtype", "to_dtype"),
    [
        ([0, 1, 2**32], pl.Int64, pl.Int32),
        ([1, 2, 2**31], pl.UInt32, pl.Int32),
        ([1, 2, 256], pl.UInt64, pl.UInt8),
        ([1.0, 2.0, float("nan")], pl.Float64, pl.Int32),
    ],
)
def test_cast_wrapping_overflow_unsets_sorted_flag(
    values: list[Any],
    from_dtype: PolarsDataType,
    to_dtype: PolarsDataType,
    descending: bool,
) -> None:
    s = pl.Series(values, dtype=from_dtype).sort(descending=descending)
    assert s.flags["SORTED_DESC" if descending else "SORTED_ASC"]

    # the last value wraps (or NaN becomes 0), so the result is no longer sorted
    result = s.cast(to_dtype, wrap_numerical=True)
    assert not result.flags["SORTED_ASC"]
    assert not result.flags["SORTED_DESC"]
    assert result.min() == min(result.to_list())
    assert result.max() == max(result.to_list())


@pytest.mark.parametrize(
    ("from_dtype", "to_dtype"),
    [(pl.Int32, pl.Int64), (pl.UInt32, pl.Int64), (pl.UInt8, pl.UInt16)],
)
def test_cast_wrapping_lossless_keeps_sorted_flag(
    from_dtype: PolarsDataType, to_dtype: PolarsDataType
) -> None:
    # scans cast to a lossless supertype with wrapping (to skip overflow checks)
    s = pl.Series([None, 1, 2], dtype=from_dtype).sort()
    assert s.cast(to_dtype, wrap_numerical=True).flags["SORTED_ASC"]


def test_cast_integer_to_decimal() -> None:
    s = pl.Series([1, 2, 3])
    result = s.cast(pl.Decimal(10, 2))
    expected = pl.Series(
        "", [Decimal("1.00"), Decimal("2.00"), Decimal("3.00")], pl.Decimal(10, 2)
    )
    assert_series_equal(result, expected)


def test_cast_python_dtypes() -> None:
    s = pl.Series([0, 1])
    assert s.cast(int).dtype == pl.Int64
    assert s.cast(float).dtype == pl.Float64
    assert s.cast(bool).dtype == pl.Boolean
    assert s.cast(str).dtype == pl.String


def test_overflowing_cast_literals_21023() -> None:
    for optimizations in [pl.QueryOptFlags(), pl.QueryOptFlags.none()]:
        assert_frame_equal(
            (
                pl.LazyFrame()
                .select(
                    pl.lit(pl.Series([128], dtype=pl.Int64)).cast(
                        pl.Int8, wrap_numerical=True
                    )
                )
                .collect(optimizations=optimizations)
            ),
            pl.Series([-128], dtype=pl.Int8).to_frame(),
        )


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize(
    "dtype",
    [
        pl.Enum(["a", "b"]),
        pl.Series(["a", "b"], dtype=pl.Categorical).dtype,
    ],
)
def test_invalid_bool_to_cat(value: bool, dtype: PolarsDataType) -> None:
    # Enum
    with pytest.raises(
        InvalidOperationError,
        match="cannot cast Boolean to Categorical",
    ):
        pl.Series([value]).cast(dtype)


@pytest.mark.parametrize(
    ("values", "from_dtype", "to_dtype", "pre_apply"),
    [
        ([["A"]], pl.List(pl.String), pl.List(pl.Int8), None),
        ([["A"]], pl.Array(pl.String, 1), pl.List(pl.Int8), None),
        ([[["A"]]], pl.List(pl.List(pl.String)), pl.List(pl.List(pl.Int8)), None),
        (
            [
                {"x": "1", "y": "2"},
                {"x": "A", "y": "B"},
                {"x": "3", "y": "4"},
                {"x": "X", "y": "Y"},
                {"x": "5", "y": "6"},
            ],
            pl.Struct(
                {
                    "x": pl.String,
                    "y": pl.String,
                }
            ),
            pl.Struct(
                {
                    "x": pl.Int8,
                    "y": pl.Int32,
                }
            ),
            None,
        ),
    ],
)
def test_nested_strict_casts_failing(
    values: list[Any],
    from_dtype: pl.DataType,
    to_dtype: pl.DataType,
    pre_apply: Callable[[pl.Series], pl.Series] | None,
) -> None:
    s = pl.Series(values, dtype=from_dtype)

    if pre_apply is not None:
        s = pre_apply(s)

    with pytest.raises(
        pl.exceptions.InvalidOperationError,
        match=r"conversion from",
    ):
        s.cast(to_dtype)


@pytest.mark.parametrize(
    ("values", "from_dtype", "pre_apply", "to"),
    [
        (
            [["A"], ["1"], ["2"]],
            pl.List(pl.String),
            lambda s: s.slice(1, 2),
            pl.Series([[1], [2]]),
        ),
        (
            [["1"], ["A"], ["2"], ["B"], ["3"]],
            pl.List(pl.String),
            lambda s: s.filter(pl.Series([True, False, True, False, True])),
            pl.Series([[1], [2], [3]]),
        ),
        (
            [
                {"x": "1", "y": "2"},
                {"x": "A", "y": "B"},
                {"x": "3", "y": "4"},
                {"x": "X", "y": "Y"},
                {"x": "5", "y": "6"},
            ],
            pl.Struct(
                {
                    "x": pl.String,
                    "y": pl.String,
                }
            ),
            lambda s: s.filter(pl.Series([True, False, True, False, True])),
            pl.Series(
                [
                    {"x": 1, "y": 2},
                    {"x": 3, "y": 4},
                    {"x": 5, "y": 6},
                ]
            ),
        ),
        (
            [
                {"x": "1", "y": "2"},
                {"x": "A", "y": "B"},
                {"x": "3", "y": "4"},
                {"x": "X", "y": "Y"},
                {"x": "5", "y": "6"},
            ],
            pl.Struct(
                {
                    "x": pl.String,
                    "y": pl.String,
                }
            ),
            lambda s: pl.select(
                pl.when(pl.Series([True, False, True, False, True])).then(s)
            ).to_series(),
            pl.Series(
                [
                    {"x": 1, "y": 2},
                    None,
                    {"x": 3, "y": 4},
                    None,
                    {"x": 5, "y": 6},
                ]
            ),
        ),
    ],
)
def test_nested_strict_casts_succeeds(
    values: list[Any],
    from_dtype: pl.DataType,
    pre_apply: Callable[[pl.Series], pl.Series] | None,
    to: pl.Series,
) -> None:
    s = pl.Series(values, dtype=from_dtype)

    if pre_apply is not None:
        s = pre_apply(s)

    assert_series_equal(
        s.cast(to.dtype),
        to,
    )


def test_nested_struct_cast_22744() -> None:
    s = pl.Series(
        "x",
        [{"attrs": {"class": "a"}}],
    )

    expected = pl.select(
        pl.lit(s).struct.with_fields(
            pl.field("attrs").struct.with_fields(
                [pl.field("class"), pl.lit(None, dtype=pl.String()).alias("other")]
            )
        )
    )

    assert_series_equal(
        s.cast(
            pl.Struct({"attrs": pl.Struct({"class": pl.String, "other": pl.String})}),
            strict=False,
        ),
        expected.to_series(),
    )
    assert_frame_equal(
        pl.DataFrame([s]).cast(
            {
                "x": pl.Struct(
                    {"attrs": pl.Struct({"class": pl.String, "other": pl.String})}
                )
            },
            strict=False,
        ),
        expected,
    )


def test_cast_to_self_is_pruned() -> None:
    q = pl.LazyFrame({"x": 1}, schema={"x": pl.Int64}).with_columns(
        y=pl.col("x").cast(pl.Int64)
    )

    plan = q.explain()
    assert 'col("x").alias("y")' in plan

    assert_frame_equal(q.collect(), pl.DataFrame({"x": 1, "y": 1}))


@pytest.mark.parametrize(
    ("s", "to", "should_fail"),
    [
        (
            pl.Series([datetime(2025, 1, 1)]),
            pl.Datetime("ns"),
            False,
        ),
        (
            pl.Series([datetime(9999, 1, 1)]),
            pl.Datetime("ns"),
            True,
        ),
        (
            pl.Series([datetime(2025, 1, 1), datetime(9999, 1, 1)]),
            pl.Datetime("ns"),
            True,
        ),
        (
            pl.Series([[datetime(2025, 1, 1)], [datetime(9999, 1, 1)]]),
            pl.List(pl.Datetime("ns")),
            True,
        ),
        # lower date limit for nanosecond
        (pl.Series([date(1677, 9, 22)]), pl.Datetime("ns"), False),
        (pl.Series([date(1677, 9, 21)]), pl.Datetime("ns"), True),
        # upper date limit for nanosecond
        (pl.Series([date(2262, 4, 11)]), pl.Datetime("ns"), False),
        (pl.Series([date(2262, 4, 12)]), pl.Datetime("ns"), True),
    ],
)
def test_cast_temporals_overflow_16039(
    s: pl.Series, to: pl.DataType, should_fail: bool
) -> None:
    if should_fail:
        with pytest.raises(
            pl.exceptions.InvalidOperationError, match="conversion from"
        ):
            s.cast(to)
    else:
        s.cast(to)


@pytest.mark.parametrize(
    ("s", "to"),
    [
        (pl.Series("x", [datetime(9999, 12, 31)]), pl.Datetime("ns")),
        (
            pl.Series("x", [datetime(9999, 12, 31)], dtype=pl.Datetime("us", "UTC")),
            pl.Datetime("ns", "UTC"),
        ),
        (
            pl.Series("x", [datetime(9999, 12, 31)], dtype=pl.Datetime("ms")),
            pl.Datetime("ns"),
        ),
        (
            pl.Series("x", [timedelta(days=200_000)], dtype=pl.Duration("us")),
            pl.Duration("ns"),
        ),
    ],
)
def test_cast_time_unit_overflow_expr_22878(s: pl.Series, to: pl.DataType) -> None:
    df = s.to_frame()
    with pytest.raises(InvalidOperationError, match="conversion from"):
        df.select(pl.col("x").cast(to))

    expected = pl.Series("x", [None], dtype=to).to_frame()
    assert_frame_equal(df.select(pl.col("x").cast(to, strict=False)), expected)


@pytest.mark.parametrize("dtype", NUMERIC_DTYPES)
def test_prune_superfluous_cast(dtype: PolarsDataType) -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]}, schema={"a": dtype})
    result = lf.select(pl.col("a").cast(dtype))
    assert "strict_cast" not in result.explain()


def test_not_prune_necessary_cast() -> None:
    lf = pl.LazyFrame({"a": [1, 2, 3]}, schema={"a": pl.UInt16})
    result = lf.select(pl.col("a").cast(pl.UInt8))
    assert "strict_cast" in result.explain()


@pytest.mark.parametrize("target_dtype", NUMERIC_DTYPES)
@pytest.mark.parametrize("inner_dtype", NUMERIC_DTYPES)
@pytest.mark.parametrize("op", [operator.mul, operator.truediv])
def test_cast_optimizer_in_list_eval_23924(
    inner_dtype: PolarsDataType,
    target_dtype: PolarsDataType,
    op: Callable[[pl.Expr, pl.Expr], pl.Expr],
) -> None:
    print(inner_dtype, target_dtype)
    if target_dtype in INTEGER_DTYPES:
        df = pl.Series("a", [[1]], dtype=pl.List(target_dtype)).to_frame()
    else:
        df = pl.Series("a", [[1.0]], dtype=pl.List(target_dtype)).to_frame()
    q = df.lazy().select(
        pl.col("a").list.eval(
            (op(pl.element(), pl.element().cast(inner_dtype))).cast(target_dtype)
        )
    )
    assert q.collect_schema() == q.collect().schema


def test_lit_cast_arithmetic_23677() -> None:
    df = pl.DataFrame({"a": [1]}, schema={"a": pl.Float32})
    q = df.lazy().select(pl.col("a") / pl.lit(1, pl.Int32))
    expected = pl.Schema({"a": pl.Float64})
    assert q.collect().schema == expected


@pytest.mark.parametrize("col_dtype", NUMERIC_DTYPES + [pl.Unknown])
@pytest.mark.parametrize("lit_dtype", NUMERIC_DTYPES + [pl.Unknown])
@pytest.mark.parametrize("op", [operator.mul, operator.truediv])
def test_lit_cast_arithmetic_matrix_schema(
    col_dtype: PolarsDataType,
    lit_dtype: PolarsDataType,
    op: Callable[[pl.Expr, pl.Expr], pl.Expr],
) -> None:
    # A materialized column cannot have dtype `Unknown`, so for that case we
    # rely on dtype inference (i64). `pl.lit(1, pl.Unknown)` is equivalent to
    # `pl.lit(1)` and produces a dynamic int literal (see GH issue #24431).
    df = (
        pl.DataFrame({"a": [1]})
        if col_dtype == pl.Unknown
        else pl.DataFrame({"a": [1]}, schema={"a": col_dtype})
    )
    q = df.lazy().select(op(pl.col("a"), pl.lit(1, lit_dtype)))
    assert q.collect_schema() == q.collect().schema


def test_strict_cast_nested() -> None:
    df = pl.DataFrame({"a": ["42", "10a"]})
    struct = pl.Struct({"x": pl.Int32})
    with pytest.raises(InvalidOperationError):
        df.cast(struct, strict=True)

    assert_frame_equal(
        df.cast(struct, strict=False),
        pl.DataFrame({"a": [{"x": 42}, {"x": None}]}, schema={"a": struct}),
    )


def test_cast_to_list_not_supported() -> None:
    s = pl.Series("a", [1, 2, 3], dtype=pl.Int32)
    msg = (
        "casting from Int32 to list type is not supported\n"
        "Hint: Use pl.list(expr) to turn the Int32 column into a column of single-element lists."
    )
    with pytest.raises(InvalidOperationError, match=rf"^{re.escape(msg)}$"):
        s.cast(pl.List(pl.Int32))


@pytest.mark.parametrize(
    ("dtype", "to"),
    [
        (pl.Categorical(pl.Categories.random(physical=pl.UInt32)), "cat"),
        (pl.Enum(["cat0", "cat1", "cat2"]), "enum"),
    ],
)
def test_cast_int_to_categorical_deprecated(dtype: PolarsDataType, to: str) -> None:
    _dummy = pl.Series("a", ["cat0", "cat1", "cat2"], dtype=dtype)

    msg = rf"casting from u32 to {to} is not supported"
    with pytest.raises(match=msg):
        pl.Series("a", [2, 0, 1], dtype=pl.UInt32).cast(dtype)


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Categorical(pl.Categories.random(physical=pl.UInt32)),
        pl.Enum(["cat0", "cat1", "cat2"]),
    ],
)
def test_cast_categorical_to_int_unsupported(dtype: PolarsDataType) -> None:
    _dummy = pl.Series("a", ["cat0", "cat1", "cat2"], dtype=dtype)

    msg = "^cannot cast categorical types to UInt32."
    with pytest.raises(ComputeError, match=msg):
        pl.Series("a", ["cat2", "cat0", "cat1"], dtype=dtype).cast(pl.UInt32)


def test_lit_unknown_dtype_consistency_24431() -> None:
    df = pl.DataFrame({"a": [1]}, schema={"a": pl.Float32})

    q = df.lazy().select(pl.col("a") / pl.lit(1, pl.Unknown))
    assert q.collect_schema()["a"] == pl.Float32
    assert q.collect().schema["a"] == pl.Float32

    # `dtype=pl.Unknown` behaves identically to passing no dtype
    for v in [1, 1.5, "a", None]:
        assert pl.select(pl.lit(v, pl.Unknown)).schema == pl.select(pl.lit(v)).schema

    # explicit cast to `pl.Unknown` is pruned: planner and engine agree
    q = pl.LazyFrame({"a": [1]}).select(pl.lit(1).cast(pl.Unknown))
    assert q.collect_schema() == q.collect().schema


@pytest.mark.parametrize("col_dtype", NUMERIC_DTYPES)
@pytest.mark.parametrize("op", [operator.mul, operator.truediv])
def test_cast_to_unknown_arithmetic_matrix_schema_24431(
    col_dtype: PolarsDataType,
    op: Callable[[pl.Expr, pl.Expr], pl.Expr],
) -> None:
    # Casting to `pl.Unknown` is a no-op: the engine treats it as identity
    # and the planner prunes the cast, so it must not change dtypes or
    # break planner/engine consistency.
    df = pl.DataFrame({"a": [1]}, schema={"a": col_dtype})
    q_ref = df.lazy().select(op(pl.col("a"), pl.lit(1)))

    # cast on the literal
    q = df.lazy().select(op(pl.col("a"), pl.lit(1).cast(pl.Unknown)))
    assert q.collect_schema() == q.collect().schema
    assert q.collect_schema() == q_ref.collect_schema()

    # cast on the column
    q = df.lazy().select(op(pl.col("a").cast(pl.Unknown), pl.lit(1)))
    assert q.collect_schema() == q.collect().schema
    assert q.collect_schema() == q_ref.collect_schema()


def test_strict_struct_cast_field_count_mismatch() -> None:
    # strict=True should raise when the number of struct fields differs
    s = pl.Series("x", [{"a": 1, "b": 2}])
    with pytest.raises(InvalidOperationError, match="same number of fields"):
        s.cast(pl.Struct({"a": pl.Int64}), strict=True)


def test_strict_struct_cast_field_name_mismatch() -> None:
    # strict=True should raise when struct field names do not match
    s = pl.Series("x", [{"a": 1}])
    with pytest.raises(InvalidOperationError, match="field name mismatch"):
        s.cast(pl.Struct({"b": pl.Int64}), strict=True)


_INT_BOUNDS = {
    pl.Int8: (-(2**7), 2**7 - 1),
    pl.Int16: (-(2**15), 2**15 - 1),
    pl.Int32: (-(2**31), 2**31 - 1),
    pl.Int64: (-(2**63), 2**63 - 1),
    pl.UInt8: (0, 2**8 - 1),
    pl.UInt16: (0, 2**16 - 1),
    pl.UInt32: (0, 2**32 - 1),
    pl.UInt64: (0, 2**64 - 1),
}


@pytest.mark.parametrize("from_dtype", _INT_BOUNDS)
@pytest.mark.parametrize("to_dtype", _INT_BOUNDS)
def test_int_cast_boundaries(from_dtype: Any, to_dtype: Any) -> None:
    f_lo, f_hi = _INT_BOUNDS[from_dtype]
    t_lo, t_hi = _INT_BOUNDS[to_dtype]
    candidates = {f_lo, f_hi, 0, 1, t_lo, t_hi, t_lo - 1, t_hi + 1, -1}
    values = sorted(v for v in candidates if f_lo <= v <= f_hi)
    fits = [t_lo <= v <= t_hi for v in values]

    s = pl.Series(values, dtype=from_dtype)
    out = s.cast(to_dtype, strict=False)
    assert out.dtype == to_dtype
    assert out.to_list() == [
        v if ok else None for v, ok in zip(values, fits, strict=True)
    ]

    with_nulls = pl.Series([None, *values, None], dtype=from_dtype)
    out = with_nulls.cast(to_dtype, strict=False)
    assert out.to_list() == [
        None,
        *[v if ok else None for v, ok in zip(values, fits, strict=True)],
        None,
    ]

    if all(fits):
        assert s.cast(to_dtype).to_list() == values
        assert with_nulls.cast(to_dtype).to_list() == [None, *values, None]
    else:
        with pytest.raises(InvalidOperationError):
            s.cast(to_dtype)


def test_int_cast_hidden_out_of_range_under_null() -> None:
    values = pa.py_buffer(np.array([1, 300, 2], dtype=np.int32).tobytes())
    validity = pa.py_buffer(np.packbits([1, 0, 1], bitorder="little").tobytes())
    arr = pa.Array.from_buffers(pa.int32(), 3, [validity, values], null_count=1)
    s = pl.Series(arr)
    assert s.cast(pl.UInt8).to_list() == [1, None, 2]
    assert s.cast(pl.UInt8, strict=False).to_list() == [1, None, 2]


def test_int_cast_multi_chunk_and_slice() -> None:
    s = pl.concat(
        [pl.Series([1, None], dtype=pl.Int64), pl.Series([255, 2], dtype=pl.Int64)],
        rechunk=False,
    )
    assert s.cast(pl.UInt8).to_list() == [1, None, 255, 2]
    assert s.slice(1, 3).cast(pl.Int16).to_list() == [None, 255, 2]


@pytest.mark.parametrize(
    ("from_dtype", "to_dtype"),
    [
        (pl.List(pl.Int64), pl.Int64),
        (pl.List(pl.Int64), pl.String),
        (pl.List(pl.Int64), pl.Struct({"a": pl.Int64})),
        (pl.Array(pl.Int64, 2), pl.Int64),
        (pl.Int64, pl.List(pl.Int64)),
        (pl.Date, pl.Array(pl.Date, 2)),
        (pl.Int64, pl.Struct({"a": pl.Int64, "b": pl.Int64})),
        (pl.List(pl.List(pl.Int64)), pl.List(pl.Int64)),
        (pl.Struct({"a": pl.List(pl.Int64)}), pl.Struct({"a": pl.Int64})),
        (pl.Struct({"a": pl.List(pl.Int64)}), pl.Int64),
        (pl.Struct({"a": pl.Int64}), pl.Int64),
        (pl.Struct({"a": pl.Boolean}), pl.Boolean),
        (pl.List(pl.Int64), pl.Binary),
        (pl.Binary, pl.List(pl.String)),
        (pl.Array(pl.UInt8, 1), pl.Binary),
        (pl.Binary, pl.Array(pl.UInt8, 1)),
        (pl.Boolean, pl.Struct({"a": pl.Enum(["a", "b"])})),
        (pl.Boolean, pl.Date),
        (pl.Boolean, pl.Datetime("us")),
        (pl.Boolean, pl.Duration("us")),
        (pl.Boolean, pl.Time),
        (pl.Int64, pl.Null),
        (pl.Boolean, pl.Null),
        (pl.Struct({"a": pl.Int64}), pl.Struct({"a": pl.Null})),
        (pl.Extension("test.ext", pl.Int64), pl.Int64),
        (pl.Extension("test.ext", pl.Int64), pl.Boolean),
    ],
)
@pytest.mark.parametrize("strict", [True, False])
def test_cast_impossible_dtypes_without_values(
    from_dtype: PolarsDataType, to_dtype: PolarsDataType, strict: bool
) -> None:
    for s in [
        pl.Series([], dtype=from_dtype),
        pl.Series([None], dtype=from_dtype),
    ]:
        with pytest.raises(InvalidOperationError, match="not supported"):
            s.cast(to_dtype, strict=strict)

    q = pl.LazyFrame(schema={"a": from_dtype}).select(
        pl.col("a").cast(to_dtype, strict=strict)
    )
    with pytest.raises(InvalidOperationError, match="not supported"):
        q.collect_schema()


def test_cast_impossible_struct_field_without_values() -> None:
    s = pl.Series([{"a": None}], dtype=pl.Struct({"a": pl.List(pl.Int64)}))
    with pytest.raises(InvalidOperationError, match="not supported"):
        s.cast(pl.Struct({"a": pl.Int64}))


@pytest.mark.parametrize(
    ("from_dtype", "to_dtype"),
    [
        (pl.Binary, pl.List(pl.UInt8)),
        (pl.List(pl.UInt8), pl.Binary),
        (pl.Boolean, pl.Extension("test.ext", pl.Int64)),
        (pl.Int64, pl.Struct({"a": pl.Int64})),
        (pl.Int64, pl.Struct({"a": pl.Struct({"b": pl.Int64})})),
        (pl.Date, pl.Struct({"a": pl.Date})),
        (pl.Struct({"a": pl.Int64}), pl.Struct({"a": pl.Int64, "b": pl.Int64})),
        (
            pl.Struct({"a": pl.Int64, "b": pl.List(pl.Int64)}),
            pl.Struct({"a": pl.Int64}),
        ),
        (pl.List(pl.Int64), pl.Array(pl.Int64, 2)),
    ],
)
def test_cast_possible_dtypes_without_values(
    from_dtype: PolarsDataType, to_dtype: PolarsDataType
) -> None:
    for s in [
        pl.Series([], dtype=from_dtype),
        pl.Series([None], dtype=from_dtype),
    ]:
        assert s.cast(to_dtype, strict=False).dtype == to_dtype

    q = pl.LazyFrame(schema={"a": from_dtype}).select(
        pl.col("a").cast(to_dtype, strict=False)
    )
    assert q.collect_schema() == {"a": to_dtype}


def test_cast_extension_any_raises_at_planning() -> None:
    q = pl.LazyFrame(schema={"a": pl.Extension("test.ext", pl.Int64)}).select(
        pl.col("a").any()
    )
    with pytest.raises(InvalidOperationError, match="expected boolean input"):
        q.collect_schema()


@pytest.mark.parametrize("strict", [True, False])
def test_cast_to_single_field_struct_uses_logical_cast(strict: bool) -> None:
    s = pl.Series([1])
    dtype = pl.Struct({"a": pl.Struct({"b": pl.Int64})})
    assert s.cast(dtype, strict=strict).to_list() == [{"a": {"b": 1}}]

    with pytest.raises(InvalidOperationError, match="Categorical"):
        pl.Series([True]).cast(pl.Struct({"a": pl.Enum(["a", "b"])}), strict=strict)


@pytest.mark.parametrize(
    "dtype", [pl.Date, pl.Datetime("us"), pl.Duration("us"), pl.Time]
)
@pytest.mark.parametrize("strict", [True, False])
def test_cast_boolean_to_temporal_raises(dtype: PolarsDataType, strict: bool) -> None:
    with pytest.raises(InvalidOperationError, match="not supported"):
        pl.Series([True, None]).cast(dtype, strict=strict)


@pytest.mark.parametrize("strict", [True, False])
def test_cast_struct_to_non_struct_raises(strict: bool) -> None:
    with pytest.raises(InvalidOperationError, match="not supported"):
        pl.Series([{"a": 1, "b": 2}]).cast(pl.Int64, strict=strict)


def test_cast_to_null_raises() -> None:
    with pytest.raises(InvalidOperationError, match="not supported"):
        pl.Series([1, None]).cast(pl.Null, strict=False)


@pytest.mark.parametrize(
    "s",
    [
        pl.Series([date(2020, 1, 1)]),
        pl.Series([datetime(2020, 1, 1)]),
        pl.Series([timedelta(days=1)]),
        pl.Series([time(1)]),
        pl.Series([Decimal("1.5")]),
        pl.Series(["a"], dtype=pl.Categorical),
        pl.Series(["a"], dtype=pl.Enum(["a"])),
    ],
)
def test_cast_logical_to_single_field_struct(s: pl.Series) -> None:
    dtype = pl.Struct({"f": s.dtype})
    assert s.cast(dtype).to_list() == [{"f": s[0]}]

    q = pl.LazyFrame({"a": s}).select(pl.col("a").cast(dtype))
    out = q.collect()
    assert out.schema == q.collect_schema() == {"a": dtype}
    assert out["a"].to_list() == [{"f": s[0]}]


@pytest.mark.parametrize("strict", [True, False])
def test_cast_null_to_single_field_struct_is_null_struct(strict: bool) -> None:
    dtype = pl.Struct({"f": pl.Int64})
    s = pl.Series("a", [None, 1])
    out = s.cast(dtype, strict=strict)
    assert out.to_list() == [None, {"f": 1}]

    q = pl.LazyFrame({"a": s}).select(pl.col("a").cast(dtype, strict=strict))
    assert q.collect()["a"].to_list() == [None, {"f": 1}]


def test_cast_to_list_without_inner_dtype_keeps_inner_dtype() -> None:
    df = pl.DataFrame(
        {
            "list": [[1, 2]],
            "array": pl.Series([[1, 2]], dtype=pl.Array(pl.Int64, 2)),
            "nested": [[[1]]],
            "struct": [{"f": [1]}],
        }
    )
    out = df.select(
        pl.col("list", "array").cast(pl.List),
        pl.col("nested").cast(pl.List(pl.List)),
        pl.col("struct").cast(pl.Struct({"f": pl.List})),
    )
    assert out.schema == {
        "list": pl.List(pl.Int64),
        "array": pl.List(pl.Int64),
        "nested": pl.List(pl.List(pl.Int64)),
        "struct": pl.Struct({"f": pl.List(pl.Int64)}),
    }

    out = df.clear().select(pl.col("list", "array").cast(pl.List))
    assert out.schema == {"list": pl.List(pl.Int64), "array": pl.List(pl.Int64)}


@pytest.mark.parametrize(
    ("expr", "dtype", "non_strict"),
    [
        (pl.concat_list(pl.lit(1000), pl.lit(2)), pl.List(pl.Int8), [None, 2]),
        (pl.concat_list(pl.lit(-1), pl.lit(2)), pl.List(pl.UInt8), [None, 2]),
        (pl.concat_list(pl.lit(1000.5), pl.lit(2.0)), pl.List(pl.Int8), [None, 2]),
        (
            pl.concat_list(pl.lit(1000), pl.lit(2)),
            pl.List(pl.Decimal(3, 1)),
            [None, Decimal("2.0")],
        ),
        (pl.concat_arr(pl.lit(1000), pl.lit(2)), pl.Array(pl.Int8, 2), [None, 2]),
        (pl.struct(a=pl.lit(1000)), pl.Struct({"a": pl.Int8}), {"a": None}),
    ],
)
def test_strict_cast_nested_dyn_literal_out_of_range(
    expr: pl.Expr, dtype: PolarsDataType, non_strict: Any
) -> None:
    q = pl.LazyFrame().select(expr.cast(dtype, strict=True))
    with pytest.raises(InvalidOperationError, match="conversion from"):
        q.collect()

    q = pl.LazyFrame().select(x=expr.cast(dtype, strict=False))
    assert q.collect().to_dict(as_series=False) == {"x": [non_strict]}


_FLOAT_DTYPES = {pl.Float16: np.float16, pl.Float32: np.float32, pl.Float64: np.float64}


def _trunc_if_fits(x: float | None, lo: int, hi: int) -> int | None:
    if x is None or not math.isfinite(x):
        return None
    t = math.trunc(x)
    return t if lo <= t <= hi else None


@pytest.mark.parametrize("from_dtype", _FLOAT_DTYPES)
@pytest.mark.parametrize("to_dtype", _INT_BOUNDS)
def test_float_to_int_cast_boundaries(from_dtype: Any, to_dtype: Any) -> None:
    t_lo, t_hi = _INT_BOUNDS[to_dtype]
    np_dtype = _FLOAT_DTYPES[from_dtype]
    candidates = [0.0, -0.0, 0.5, -0.5, 1.9, -1.9, t_lo, t_hi, t_lo - 1, t_hi + 1]
    candidates += [t_lo - 0.5, t_hi + 0.5, float("nan"), float("inf"), float("-inf")]
    # Each candidate as the float type stores it, and its neighbours on either side.
    with np.errstate(over="ignore"):
        stored = np.array(candidates, dtype=np.float64).astype(np_dtype)
        up = np.nextafter(stored, np.full_like(stored, np.inf))
        down = np.nextafter(stored, np.full_like(stored, -np.inf))
    values = np.concatenate([stored, up, down]).astype(np.float64).tolist()
    expected = [_trunc_if_fits(v, t_lo, t_hi) for v in values]

    s = pl.Series(values, dtype=from_dtype)
    out = s.cast(to_dtype, strict=False)
    assert out.dtype == to_dtype
    assert out.to_list() == expected

    with_nulls = pl.Series([None, *values, None], dtype=from_dtype)
    assert with_nulls.cast(to_dtype, strict=False).to_list() == [None, *expected, None]

    with pytest.raises(InvalidOperationError):
        s.cast(to_dtype)  # NaN never fits

    # Only the values that fit, spread over more than one 1024-value block of the check.
    fitting = [v for v, e in zip(values, expected, strict=True) if e is not None]
    reps = 1100 // len(fitting) + 1
    s = pl.Series(fitting * reps, dtype=from_dtype)
    fitting_expected = [e for e in expected if e is not None] * reps
    assert s.cast(to_dtype).to_list() == fitting_expected
    assert s.cast(to_dtype, strict=False).to_list() == fitting_expected


@pytest.mark.parametrize("hidden", [float("nan"), float("inf"), 1e30, -1.0, 300.0])
def test_float_to_int_cast_hidden_bad_value_under_null(hidden: float) -> None:
    values = pa.py_buffer(np.array([1.5, hidden, 2.5], dtype=np.float64).tobytes())
    validity = pa.py_buffer(np.packbits([1, 0, 1], bitorder="little").tobytes())
    arr = pa.Array.from_buffers(pa.float64(), 3, [validity, values], null_count=1)
    s = pl.Series(arr)
    assert s.cast(pl.UInt8).to_list() == [1, None, 2]
    assert s.cast(pl.UInt8, strict=False).to_list() == [1, None, 2]


@pytest.mark.parametrize("pos", [0, 1023, 1024, 2999])
@pytest.mark.parametrize("bad", [float("nan"), float("-inf"), 1e10])
def test_float_to_int_cast_one_bad_value(pos: int, bad: float) -> None:
    values = [1.5] * 3000
    values[pos] = bad
    s = pl.Series(values)
    expected: list[int | None] = [1] * 3000
    expected[pos] = None
    assert s.cast(pl.Int32, strict=False).to_list() == expected
    with pytest.raises(InvalidOperationError):
        s.cast(pl.Int32)


def test_float_to_int_cast_multi_chunk_and_slice() -> None:
    s = pl.concat(
        [pl.Series([1.5, None, float("nan")]), pl.Series([255.9, 2.0])],
        rechunk=False,
    )
    assert s.n_chunks() == 2
    assert s.cast(pl.UInt8, strict=False).to_list() == [1, None, None, 255, 2]
    assert s.slice(3, 2).cast(pl.UInt8).to_list() == [255, 2]
    with pytest.raises(InvalidOperationError):
        s.cast(pl.UInt8)
