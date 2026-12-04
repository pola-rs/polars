from __future__ import annotations

import copy
import pickle
from datetime import datetime, time, timedelta
from decimal import Decimal as D
from typing import TYPE_CHECKING, Any, Optional, Union

import pytest

import polars as pl
from polars import datatypes
from polars.datatypes import (
    DTYPE_TEMPORAL_UNITS,
    Field,
    Int64,
    List,
    Struct,
    parse_into_dtype,
)
from polars.datatypes.group import DataTypeGroup
from polars.testing import assert_frame_equal, assert_schema_equal
from tests.unit.conftest import DATETIME_DTYPES, NUMERIC_DTYPES

if TYPE_CHECKING:
    from polars._typing import PolarsDataType
    from polars.datatypes.classes import DataTypeClass

SIMPLE_DTYPES: list[DataTypeClass] = [
    *[dt.base_type() for dt in NUMERIC_DTYPES],
    pl.Boolean,
    pl.String,
    pl.Binary,
    pl.Time,
    pl.Date,
    pl.Object,
    pl.Null,
    pl.Unknown,
]


def test_datatype_copy_14771() -> None:
    dtype = pl.Int64()
    result = copy.deepcopy(dtype)
    assert dtype == result
    assert isinstance(result, pl.Int64)


@pytest.mark.parametrize("dtype", SIMPLE_DTYPES)
def test_simple_dtype_init_takes_no_args(dtype: DataTypeClass) -> None:
    with pytest.raises(TypeError):
        dtype(10)


def test_simple_dtype_init_returns_instance() -> None:
    dtype = pl.Int8()
    assert isinstance(dtype, pl.Int8)


def test_complex_dtype_init_returns_instance() -> None:
    dtype = pl.Datetime()
    assert isinstance(dtype, pl.Datetime)
    assert dtype.time_unit == "us"


def test_dtype_time_units() -> None:
    # check (in)equality behaviour of temporal types that take units
    for time_unit in DTYPE_TEMPORAL_UNITS:
        assert pl.Datetime == pl.Datetime(time_unit)
        assert pl.Duration == pl.Duration(time_unit)

        assert pl.Datetime(time_unit) == pl.Datetime
        assert pl.Duration(time_unit) == pl.Duration

    assert pl.Datetime("ms") != pl.Datetime("ns")
    assert pl.Duration("ns") != pl.Duration("us")

    # check timeunit from pytype
    assert parse_into_dtype(datetime) == pl.Datetime("us")
    assert parse_into_dtype(timedelta) == pl.Duration

    with pytest.raises(ValueError, match="invalid `time_unit`"):
        pl.Datetime("?")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="invalid `time_unit`"):
        pl.Duration("?")  # type: ignore[arg-type]


def test_dtype_base_type() -> None:
    assert pl.Date.base_type() is pl.Date
    assert pl.List(pl.Int32).base_type() is pl.List
    assert (
        pl.Struct([pl.Field("a", pl.Int64), pl.Field("b", pl.Boolean)]).base_type()
        is pl.Struct
    )
    for dtype in DATETIME_DTYPES:
        assert dtype.base_type() is pl.Datetime


def test_dtype_groups() -> None:
    grp = DataTypeGroup([pl.Datetime], match_base_type=False)
    assert pl.Datetime("ms", "Asia/Tokyo") not in grp

    grp = DataTypeGroup([pl.Datetime])
    assert pl.Datetime("ms", "Asia/Tokyo") in grp


def test_base_type_typing() -> None:
    # Here we just check that these don't raise type-checking complaints.
    _result_0: type[pl.Struct] = pl.Struct(
        [pl.Field("a", pl.Int64), pl.Field("b", pl.Boolean)]
    ).base_type()
    _result_1: type[pl.Int64] = pl.Int64.base_type()
    _result_2: type[pl.List] = pl.List(pl.Int32).base_type()


def test_dtypes_picklable() -> None:
    parametric_type = pl.Datetime("ns")
    singleton_type = pl.Float64
    assert pickle.loads(pickle.dumps(parametric_type)) == parametric_type
    assert pickle.loads(pickle.dumps(singleton_type)) == singleton_type


def test_dtypes_hashable() -> None:
    # ensure that all the types can be hashed, and that their hashes
    # are sufficient to ensure distinct entries in a dictionary/set
    all_dtypes = [
        getattr(datatypes, d)
        for d in dir(datatypes)
        if isinstance(getattr(datatypes, d), datatypes.DataType)
    ]
    assert len(set(all_dtypes + all_dtypes)) == len(all_dtypes)
    assert len({pl.Datetime("ms"), pl.Datetime("us"), pl.Datetime("ns")}) == 3
    assert len({pl.List, pl.List(pl.Int16), pl.List(pl.Int32), pl.List(pl.Int64)}) == 4


@pytest.mark.parametrize(
    "python_type",
    [int, int | None, Optional[int], Union[int, None]],  # noqa: UP007,UP045
)
def test_inference_from_python_type(python_type: Any) -> None:
    polars_type = pl.DataType.from_python(python_type)
    assert polars_type == pl.Int64


@pytest.mark.parametrize(
    ("dtype", "representation"),
    [
        (pl.Boolean, "Boolean"),
        (pl.Datetime, "Datetime"),
        (
            pl.Datetime(time_zone="Europe/Amsterdam"),
            "Datetime(time_unit='us', time_zone='Europe/Amsterdam')",
        ),
        (pl.List(pl.Int8), "List(Int8)"),
        (pl.List(pl.Duration(time_unit="ns")), "List(Duration(time_unit='ns'))"),
        (pl.Struct, "Struct"),
        (
            pl.Struct({"name": pl.String, "ids": pl.List(pl.UInt32)}),
            "Struct({'name': String, 'ids': List(UInt32)})",
        ),
    ],
)
def test_repr(dtype: PolarsDataType, representation: str) -> None:
    assert repr(dtype) == representation


def test_conversion_dtype() -> None:
    df = (
        pl.DataFrame(
            {
                "id_column": [1, 2, 3, 4],
                "some_column": ["a", "b", "c", "d"],
                "some_partition_column": [
                    "partition_1",
                    "partition_2",
                    "partition_1",
                    "partition_2",
                ],
            }
        )
        .select(
            pl.struct(
                pl.col("id_column"), pl.col("some_column").cast(pl.Categorical)
            ).alias("struct"),
            pl.col("some_partition_column"),
        )
        .group_by("some_partition_column", maintain_order=True)
        .agg("struct")
    )

    result: pl.DataFrame = pl.from_arrow(df.to_arrow())  # type: ignore[assignment]
    # the assertion is not the real test
    # this tests if dtype has bubbled up correctly in conversion
    # if not we would UB
    expected = {
        "some_partition_column": ["partition_1", "partition_2"],
        "struct": [
            [
                {"id_column": 1, "some_column": "a"},
                {"id_column": 3, "some_column": "c"},
            ],
            [
                {"id_column": 2, "some_column": "b"},
                {"id_column": 4, "some_column": "d"},
            ],
        ],
    }
    assert result.to_dict(as_series=False) == expected


def test_struct_field_iter() -> None:
    s = Struct(
        [Field("a", List(List(Int64))), Field("b", List(Int64)), Field("c", Int64)]
    )
    assert list(s) == [
        ("a", List(List(Int64))),
        ("b", List(Int64)),
        ("c", Int64),
    ]
    assert list(reversed(s)) == [
        ("c", Int64),
        ("b", List(Int64)),
        ("a", List(List(Int64))),
    ]


def test_raise_invalid_namespace() -> None:
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.select(pl.lit(1.5).str.replace("1", "2"))


@pytest.mark.parametrize(
    ("dtype", "lower", "upper"),
    [
        (pl.Int8, -128, 127),
        (pl.UInt8, 0, 255),
        (pl.Int16, -32768, 32767),
        (pl.UInt16, 0, 65535),
        (pl.Int32, -2147483648, 2147483647),
        (pl.UInt32, 0, 4294967295),
        (pl.Int64, -9223372036854775808, 9223372036854775807),
        (pl.UInt64, 0, 18446744073709551615),
        (pl.Int128, -(2**127), 2**127 - 1),
        (pl.UInt128, 0, 2**128 - 1),
        (pl.Float16, float("-inf"), float("inf")),
        (pl.Float32, float("-inf"), float("inf")),
        (pl.Float64, float("-inf"), float("inf")),
        (pl.Time, time(0, 0), time(23, 59, 59, 999999)),
        (pl.Decimal(5, 2), D("-999.99"), D("999.99")),
        (
            pl.Decimal(38, 10),
            D("-9999999999999999999999999999.9999999999"),
            D("9999999999999999999999999999.9999999999"),
        ),
    ],
)
def test_max_min(
    dtype: datatypes.IntegerType
    | datatypes.Float16
    | datatypes.Float32
    | datatypes.Float64
    | datatypes.Time
    | datatypes.Decimal,
    upper: int | float | time | D,
    lower: int | float | time | D,
) -> None:
    df = pl.select(min=dtype.min(), max=dtype.max())
    assert df.to_series(0).item() == lower
    assert df.to_series(1).item() == upper


def test_max_min_decimal_without_precision_scale() -> None:
    # `Decimal` without precision/scale set is not a valid dtype, so calling
    # `max()`/`min()` on the bare class still raises (now accurately).
    with pytest.raises(TypeError, match="without precision/scale"):
        pl.Decimal.max()
    with pytest.raises(TypeError, match="without precision/scale"):
        pl.Decimal.min()


def test_unknown_resolve() -> None:
    q = pl.LazyFrame({"dec": [D("0.25")]})
    assert "Float64" in q.select(pl.col("dec") * (1.0 * 1)).explain()
    q = pl.LazyFrame({"x": 76}, schema={"x": pl.Int32}).select(
        pl.col.x * (pl.lit(100.0) * pl.lit(1))
    )
    plan = q.explain()
    assert "Float64" in plan
    assert "dyn" not in plan


@pytest.mark.parametrize(
    ("expr", "expected_dtype", "expected_value"),
    [
        (pl.lit(-2).abs() // pl.lit(0.5), pl.Float64, 4.0),
        (pl.lit(-2).abs() + pl.lit(0.5), pl.Float64, 2.5),
        (pl.lit(0.5) + pl.lit(-2).abs(), pl.Float64, 2.5),
        (pl.lit(1.0).abs() + pl.lit(2).abs(), pl.Float64, 3.0),
        (pl.lit(-1).abs() + pl.lit(-1).abs(), pl.Int32, 2),
        (pl.lit(2**40).abs() + pl.lit(-1).abs(), pl.Int64, 2**40 + 1),
    ],
)
def test_unknown_binary_dyn_int_float_non_literal_28539(
    expr: pl.Expr, expected_dtype: pl.DataType, expected_value: object
) -> None:
    assert_frame_equal(
        pl.select(expr),
        pl.DataFrame({"literal": pl.Series([expected_value], dtype=expected_dtype)}),
    )


@pytest.mark.parametrize(
    ("expr", "expected_value"),
    [
        (pl.lit(1.0).abs() + pl.lit(1.0).abs() + pl.col("f"), 3.0),
        (pl.lit(1.0).abs() * pl.lit(2.0).abs() + pl.col("f"), 3.0),
        (pl.lit(2).abs() + pl.col("f"), 3.0),
        ((pl.lit(1.0).abs() + pl.lit(2).abs()) + pl.col("f"), 4.0),
        ((pl.lit(1.0).abs() + pl.lit(2).abs()) // pl.col("f"), 3.0),
    ],
)
def test_dyn_int_float_abs_adapts_to_float32_28539(
    expr: pl.Expr, expected_value: float
) -> None:
    lf = pl.LazyFrame({"f": pl.Series([1.0], dtype=pl.Float32)})
    out = lf.select(x=expr)
    assert_frame_equal(
        out.collect(),
        pl.DataFrame({"x": pl.Series([expected_value], dtype=pl.Float32)}),
    )
    assert_schema_equal(out.collect_schema(), pl.Schema({"x": pl.Float32}))


def test_unknown_lit_right_arithmetic_28180() -> None:
    lf = pl.LazyFrame({"u": pl.Series([1, 2], dtype=pl.UInt32)})
    q = lf.select(x=pl.col.u * -2)
    assert_frame_equal(
        q.collect(), pl.DataFrame({"x": pl.Series([-2, -4], dtype=pl.Int64)})
    )
    assert_schema_equal(q.collect_schema(), pl.Schema({"x": pl.Int64}))
