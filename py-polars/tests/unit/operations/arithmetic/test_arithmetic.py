from __future__ import annotations

import math
import operator
import re
from collections import OrderedDict
from datetime import date, datetime, timedelta
from decimal import Decimal
from decimal import Decimal as PyDecimal
from fractions import Fraction
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import polars as pl
from polars import (
    Date,
    Float64,
    Int8,
    Int16,
    Int32,
    Int64,
    Int128,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    UInt128,
)
from polars.exceptions import ColumnNotFoundError, InvalidOperationError
from polars.testing import assert_frame_equal, assert_schema_equal, assert_series_equal
from tests.unit.conftest import INTEGER_DTYPES, NUMERIC_DTYPES, UNSIGNED_INTEGER_DTYPES

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import EngineType, PolarsDataType, PolarsIntegerType


@pytest.mark.parametrize(
    ("dtype1", "dtype2", "supertype"),
    [
        (Int8, Int8, Int8),
        (Int8, Int16, Int16),
        (Int8, Int32, Int32),
        (Int8, Int64, Int64),
        (Int8, Int128, Int128),
        (Int8, UInt8, Int16),
        (Int8, UInt16, Int32),
        (Int8, UInt32, Int64),
        (Int8, UInt64, Int128),
        (Int8, UInt128, Int128),
        (Int16, Int16, Int16),
        (Int16, Int32, Int32),
        (Int16, Int64, Int64),
        (Int16, Int128, Int128),
        (Int16, UInt8, Int16),
        (Int16, UInt16, Int32),
        (Int16, UInt32, Int64),
        (Int16, UInt64, Int128),
        (Int16, UInt128, Int128),
        (Int32, Int32, Int32),
        (Int32, Int64, Int64),
        (Int32, Int128, Int128),
        (Int32, UInt8, Int32),
        (Int32, UInt16, Int32),
        (Int32, UInt32, Int64),
        (Int32, UInt64, Int128),
        (Int32, UInt128, Int128),
        (Int64, Int64, Int64),
        (Int64, Int128, Int128),
        (Int64, UInt8, Int64),
        (Int64, UInt16, Int64),
        (Int64, UInt32, Int64),
        (Int64, UInt64, Int128),
        (Int64, UInt128, Int128),
        (Int128, Int128, Int128),
        (Int128, UInt128, Int128),
        (UInt8, Int128, Int128),
        (UInt8, UInt8, UInt8),
        (UInt8, UInt16, UInt16),
        (UInt8, UInt32, UInt32),
        (UInt8, UInt64, UInt64),
        (UInt8, UInt128, UInt128),
        (UInt16, Int128, Int128),
        (UInt16, UInt16, UInt16),
        (UInt16, UInt32, UInt32),
        (UInt16, UInt64, UInt64),
        (UInt16, UInt128, UInt128),
        (UInt32, Int128, Int128),
        (UInt32, UInt32, UInt32),
        (UInt32, UInt64, UInt64),
        (UInt32, UInt128, UInt128),
        (UInt64, Int128, Int128),
        (UInt64, UInt64, UInt64),
        (UInt64, UInt128, UInt128),
        (UInt128, UInt128, UInt128),
    ],
)
def test_arithmetic_supertype(
    dtype1: PolarsIntegerType, dtype2: PolarsIntegerType, supertype: PolarsIntegerType
) -> None:
    lf1 = pl.LazyFrame(
        {"a": [1, 2, 3], "b": [1, 2, 3]},
        schema={"a": dtype1, "b": dtype2},
    )
    expected = pl.LazyFrame({"result": [2, 4, 6]}, schema={"result": supertype})
    q1 = lf1.select((pl.col("a") + pl.col("b")).alias("result"))
    q2 = lf1.select((pl.col("b") + pl.col("a")).alias("result"))
    assert q1.collect_schema() == expected.collect_schema()
    assert q2.collect_schema() == expected.collect_schema()
    assert_frame_equal(q1, expected)
    assert_frame_equal(q2, expected)


def test_sqrt_neg_inf() -> None:
    out = pl.DataFrame(
        {
            "val": [float("-Inf"), -9, 0, 9, float("Inf")],
        }
    ).with_columns(pl.col("val").sqrt().alias("sqrt"))
    # comparing nans and infinities by string value as they are not cmp
    assert str(out["sqrt"].to_list()) == str(
        [float("nan"), float("nan"), 0.0, 3.0, float("Inf")]
    )


def test_arithmetic_with_logical_on_series_4920() -> None:
    assert (pl.Series([date(2022, 6, 3)]) - date(2022, 1, 1)).dtype == pl.Duration("us")


@pytest.mark.parametrize(
    ("left", "right", "expected_value", "expected_dtype"),
    [
        (date(2021, 1, 1), date(2020, 1, 1), timedelta(days=366), pl.Duration("us")),
        (
            datetime(2021, 1, 1),
            datetime(2020, 1, 1),
            timedelta(days=366),
            pl.Duration("us"),
        ),
        (timedelta(days=1), timedelta(days=2), timedelta(days=-1), pl.Duration("us")),
        (2.0, 3.0, -1.0, pl.Float64),
    ],
)
def test_arithmetic_sub(
    left: object, right: object, expected_value: object, expected_dtype: pl.DataType
) -> None:
    result = left - pl.Series([right])
    expected = pl.Series("", [expected_value], dtype=expected_dtype)
    assert_series_equal(result, expected)
    result = pl.Series([left]) - right
    assert_series_equal(result, expected)


def test_struct_arithmetic() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2],
            "b": [3, 4],
            "c": [5, 6],
        }
    ).select(pl.cum_sum_horizontal("a", "c"))

    q = df.lazy().select(pl.col("cum_sum") * 2)
    out = q.collect()
    assert out.to_dict(as_series=False) == {
        "cum_sum": [{"a": 2, "c": 12}, {"a": 4, "c": 16}]
    }
    assert q.collect_schema() == out.schema

    q = df.lazy().select(pl.col("cum_sum") - 2)
    out = q.collect()
    assert out.to_dict(as_series=False) == {
        "cum_sum": [{"a": -1, "c": 4}, {"a": 0, "c": 6}]
    }
    assert q.collect_schema() == out.schema

    q = df.lazy().select(pl.col("cum_sum") + 2)
    out = q.collect()
    assert out.to_dict(as_series=False) == {
        "cum_sum": [{"a": 3, "c": 8}, {"a": 4, "c": 10}]
    }
    assert q.collect_schema() == out.schema

    q = df.lazy().select(pl.col("cum_sum") / 2)
    out = q.collect()
    assert out.to_dict(as_series=False) == {
        "cum_sum": [{"a": 0.5, "c": 3.0}, {"a": 1.0, "c": 4.0}]
    }
    assert q.collect_schema() == out.schema

    q = df.lazy().select(pl.col("cum_sum") // 2)
    out = q.collect()
    assert out.to_dict(as_series=False) == {
        "cum_sum": [{"a": 0, "c": 3}, {"a": 1, "c": 4}]
    }
    assert q.collect_schema() == out.schema

    # inline, this checks cum_sum reports the right output type
    assert pl.DataFrame({"a": [1, 2], "b": [3, 4], "c": [5, 6]}).select(
        pl.cum_sum_horizontal("a", "c") * 3
    ).to_dict(as_series=False) == {"cum_sum": [{"a": 3, "c": 18}, {"a": 6, "c": 24}]}


def test_simd_float_sum_determinism() -> None:
    out = []
    for _ in range(10):
        a = pl.Series(
            [
                0.021415853782953836,
                0.06234123511682772,
                0.016962384922753124,
                0.002595968402539279,
                0.007632765529696731,
                0.012105848332077212,
                0.021439787151032317,
                0.3223049133700719,
                0.10526670729539435,
                0.0859029285522487,
            ]
        )
        out.append(a.sum())

    assert out == [
        0.6579683924555951,
        0.6579683924555951,
        0.6579683924555951,
        0.6579683924555951,
        0.6579683924555951,
        0.6579683924555951,
        0.6579683924555951,
        0.6579683924555951,
        0.6579683924555951,
        0.6579683924555951,
    ]


def test_floor_division_float_int_consistency() -> None:
    a = np.random.randn(10) * 10

    assert (pl.Series(a) // 5).to_list() == list(a // 5)
    assert (pl.Series(a, dtype=pl.Int32) // 5).to_list() == list(
        (a.astype(int) // 5).astype(int)
    )


@pytest.mark.parametrize(
    ("lhs", "values", "dtype"),
    [
        (-7, [2, -2, 3, -3], pl.Int64),
        (7, [2, -2, 3, -3], pl.Int8),
        (-7, [2, -2, 3, -3], pl.Int128),
        (-7, [2, 3], pl.UInt8),
        (-7.5, [2.0, -2.0, 0.5, -4.0], pl.Float64),
        (7, [2.0, -2.0], pl.Float32),
        (PyDecimal("-7.25"), [PyDecimal("2"), PyDecimal("-0.5")], pl.Decimal(10, 2)),
    ],
)
def test_series_rfloordiv(lhs: Any, values: list[Any], dtype: PolarsDataType) -> None:
    s = pl.Series("s", values, dtype=dtype)
    out = lhs // s
    assert out.name == "s"
    assert out.dtype == s.to_frame().select(lhs // pl.col("s")).to_series().dtype
    expected = [math.floor(Fraction(lhs) / Fraction(v)) for v in values]
    assert [Fraction(v) for v in out.to_list()] == expected

    # true division is unaffected
    assert (lhs / s).to_list() == pytest.approx([float(lhs) / float(v) for v in values])


def test_truncdiv_int() -> None:
    lf = pl.LazyFrame(
        {
            "a": [7, -7, 7, -7, -128, -128, 5, None],
            "b": [2, 2, -2, -2, 2, -1, 0, 1],
        },
        schema={"a": pl.Int8, "b": pl.Int8},
    )
    # `MIN // -1` wraps and division by zero is null, as for `floordiv`.
    expected = pl.Series("a", [3, -3, -3, 3, -64, -128, None, None], dtype=pl.Int8)
    assert_series_equal(
        lf.select(pl.col("a").truncdiv(pl.col("b"))).collect().to_series(), expected
    )


@pytest.mark.parametrize(("dtype", "bits"), [(pl.Int64, 64), (pl.Int128, 128)])
def test_truncdiv_signed_min(dtype: pl.DataType, bits: int) -> None:
    minimum = -(2 ** (bits - 1))
    lf = pl.LazyFrame(
        {"a": [minimum, minimum], "b": [2, 3]}, schema={"a": dtype, "b": dtype}
    )
    out = lf.select(pl.col("a").truncdiv(pl.col("b"))).collect().to_series()
    assert out.to_list() == [minimum // 2, -(-minimum // 3)]


def test_truncdiv_float() -> None:
    lf = pl.LazyFrame(
        {"a": [7.0, -7.0, -7.5, 1.0, -1.0, 0.0], "b": [2.0, 2.0, 2.0, 0.0, 0.0, 0.0]}
    )
    out = lf.select(pl.col("a").truncdiv(pl.col("b"))).collect().to_series()
    expected = pl.Series(
        "a", [3.0, -3.0, -3.0, float("inf"), float("-inf"), float("nan")]
    )
    assert_series_equal(out, expected)


def test_truncdiv_decimal() -> None:
    lf = pl.LazyFrame(
        {"a": [PyDecimal("7.50"), PyDecimal("-7.50")]},
        schema={"a": pl.Decimal(10, 2)},
    )
    out = lf.select(pl.col("a").truncdiv(2)).collect().to_series()
    assert out.dtype == lf.select(pl.col("a") // 2).collect_schema()["a"]
    assert out.to_list() == [PyDecimal("3.00"), PyDecimal("-3.00")]
    with pytest.raises(pl.exceptions.ComputeError, match="division by zero"):
        lf.select(pl.col("a").truncdiv(PyDecimal("0"))).collect()


@pytest.mark.parametrize(
    ("left", "right"),
    [
        (pl.Int8, pl.UInt8),
        (pl.Int32, pl.Int64),
        (pl.Int8, pl.UInt64),
        (pl.Int32, pl.Float32),
        (pl.Float32, pl.UInt8),
        (pl.Decimal(10, 2), pl.Int16),
        (pl.Decimal(10, 2), pl.Decimal(12, 4)),
        (pl.Decimal(10, 2), pl.Float64),
    ],
)
def test_truncdiv_dtype_matches_floordiv(left: pl.DataType, right: pl.DataType) -> None:
    lf = pl.LazyFrame({"a": [-7, 7], "b": [2, 2]}).cast({"a": left, "b": right})
    floor = lf.select(pl.col("a") // pl.col("b"), lit=pl.col("a") // 2)
    trunc = lf.select(pl.col("a").truncdiv(pl.col("b")), lit=pl.col("a").truncdiv(2))
    assert_schema_equal(trunc.collect_schema(), floor.collect_schema())
    out = trunc.collect()
    assert_schema_equal(out.schema, floor.collect().schema)
    assert out["a"].cast(pl.Float64).to_list() == [-3.0, 3.0]


def test_truncdiv_nested() -> None:
    df = pl.DataFrame(
        {"l": [[7, -7]], "s": [{"x": -7, "y": 7}]},
        schema={
            "l": pl.List(pl.Int64),
            "s": pl.Struct({"x": pl.Int64, "y": pl.Int64}),
        },
    )
    out = df.lazy().select(
        pl.col("l").truncdiv(2),
        pl.col("l").cast(pl.Array(pl.Int64, 2)).truncdiv(2).alias("arr"),
        pl.col("s").truncdiv(pl.lit({"x": 2, "y": 2})),
    )
    assert out.collect().to_dicts() == [
        {"l": [3, -3], "arr": [3, -3], "s": {"x": -3, "y": 3}}
    ]


def test_series_expr_arithm() -> None:
    s = pl.Series([1, 2, 3])
    assert (s + pl.col("a")).meta == pl.lit(s) + pl.col("a")
    assert (s - pl.col("a")).meta == pl.lit(s) - pl.col("a")
    assert (s / pl.col("a")).meta == pl.lit(s) / pl.col("a")
    assert (s // pl.col("a")).meta == pl.lit(s) // pl.col("a")
    assert (s * pl.col("a")).meta == pl.lit(s) * pl.col("a")
    assert (s % pl.col("a")).meta == pl.lit(s) % pl.col("a")


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_fused_arithm(engine: EngineType) -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3],
            "b": [10, 20, 30],
            "c": [5, 5, 5],
        }
    )

    q = df.lazy().select(
        pl.col("a") * pl.col("b") + pl.col("c"),
        (pl.col("a") + pl.col("b") * pl.col("c")).alias("2"),
    )
    # the extra aliases are because the fma does operation reordering
    assert (
        """col("a").fma([col("b"), col("c")]), col("b").fma([col("c"), col("a")]).alias("2")"""
        in q.explain()
    )
    assert q.collect(engine=engine).to_dict(as_series=False) == {
        "a": [15, 45, 95],
        "2": [51, 102, 153],
    }
    # fsm
    q = df.lazy().select(pl.col("a") - pl.col("b") * pl.col("c"))
    assert """col("a").fsm([col("b"), col("c")])""" in q.explain()
    assert q.collect(engine=engine)["a"].to_list() == [-49, -98, -147]
    # fms
    q = df.lazy().select(pl.col("a") * pl.col("b") - pl.col("c"))
    assert """col("a").fms([col("b"), col("c")])""" in q.explain()
    assert q.collect(engine=engine)["a"].to_list() == [5, 35, 85]

    # check if we constant fold instead of fma
    q = df.lazy().select(pl.lit(1) * pl.lit(2) - pl.col("c"))
    assert """2 - col("c")""" in q.explain()

    # Check if fused is turned off for literals see: #9857
    for expr in [
        pl.col("c") * 2 + 5,
        pl.col("c") * 2 + pl.col("c"),
        pl.col("c") * 2 - 5,
        pl.col("c") * 2 - pl.col("c"),
        5 - pl.col("c") * 2,
        pl.col("c") - pl.col("c") * 2,
    ]:
        q = df.lazy().select(expr)
        assert all(el not in q.explain() for el in ["fms", "fsm", "fma"]), (
            f"Fused Arithmetic applied on literal {expr}: {q.explain()}"
        )

    for expr, values in (
        (pl.col("a") * pl.col("b") + pl.struct("c"), [15, 45, 95]),
        (pl.struct("c") + pl.col("a") * pl.col("b"), [15, 45, 95]),
        (pl.col("a") * pl.col("b") - pl.struct("c"), [5, 35, 85]),
        (pl.struct("c") - pl.col("a") * pl.col("b"), [-5, -35, -85]),
    ):
        q = df.lazy().select(expr.alias("result"))
        expected = pl.Series(
            "result",
            [{"c": value} for value in values],
            dtype=pl.Struct({"c": pl.Int64}),
        )
        assert all(fused not in q.explain() for fused in ("fma", "fms", "fsm"))
        assert q.collect_schema() == {"result": expected.dtype}
        assert_series_equal(q.collect(engine=engine).to_series(), expected)


def test_literal_no_upcast() -> None:
    df = pl.DataFrame({"a": pl.Series([1, 2, 3], dtype=pl.Float32)})

    q = (
        df.lazy()
        .select(
            (pl.col("a") * -5 + 2).alias("fma"),
            (2 - pl.col("a") * 5).alias("fsm"),
            (pl.col("a") * 5 - 2).alias("fms"),
        )
        .collect()
    )
    assert set(q.schema.values()) == {pl.Float32}, (
        "Literal * Column (Float32) should not lead upcast"
    )


def test_boolean_addition() -> None:
    s = pl.DataFrame(
        {"a": [True, False, False], "b": [True, False, True]}
    ).sum_horizontal()

    assert s.dtype == pl.get_index_type()
    assert s.to_list() == [2, 0, 1]
    df = pl.DataFrame(
        {"a": [True], "b": [False]},
    ).select(pl.sum_horizontal("a", "b"))
    assert df.dtypes == [pl.get_index_type()]


def test_bitwise_6311() -> None:
    df = pl.DataFrame({"col1": [0, 1, 2, 3], "flag": [0, 0, 0, 0]})

    assert (
        df.with_columns(
            pl.when((pl.col("col1") < 1) | (pl.col("col1") >= 3))
            .then(pl.col("flag") | 2)  # set flag b0010
            .otherwise(pl.col("flag"))
        ).with_columns(
            pl.when(pl.col("col1") > -1)
            .then(pl.col("flag") | 4)
            .otherwise(pl.col("flag"))
        )
    ).to_dict(as_series=False) == {"col1": [0, 1, 2, 3], "flag": [6, 4, 4, 6]}


def test_arithmetic_null_count() -> None:
    df = pl.DataFrame({"a": [1, None, 2], "b": [None, 2, 1]})
    out = df.select(
        no_broadcast=pl.col("a") + pl.col("b"),
        broadcast_left=1 + pl.col("b"),
        broadcast_right=pl.col("a") + 1,
    )
    assert out.null_count().to_dict(as_series=False) == {
        "no_broadcast": [2],
        "broadcast_left": [1],
        "broadcast_right": [1],
    }


@pytest.mark.parametrize(
    "op",
    [
        operator.add,
        operator.floordiv,
        operator.mod,
        operator.mul,
        operator.sub,
    ],
)
@pytest.mark.parametrize("dtype", NUMERIC_DTYPES)
def test_operator_arithmetic_with_nulls(op: Any, dtype: pl.DataType) -> None:
    df = pl.DataFrame({"n": [2, 3]}, schema={"n": dtype})
    s = df.to_series()

    df_expected = pl.DataFrame({"n": [None, None]}, schema={"n": dtype})
    s_expected = df_expected.to_series()

    # validate expr, frame, and series behaviour with null value arithmetic
    op_name = op.__name__
    for null_expr in (None, pl.lit(None)):
        assert_frame_equal(df_expected, df.select(op(pl.col("n"), null_expr)))
        assert_frame_equal(
            df_expected, df.select(getattr(pl.col("n"), op_name)(null_expr))
        )

    assert_frame_equal(op(df, None), df_expected)
    assert_series_equal(op(s, None), s_expected)


@pytest.mark.parametrize(
    "op",
    [
        operator.add,
        operator.mod,
        operator.mul,
        operator.sub,
    ],
)
def test_null_column_arithmetic(op: Any) -> None:
    df = pl.DataFrame({"a": [None, None], "b": [None, None]})
    expected_df = pl.DataFrame({"a": [None, None]})

    output_df = df.select(op(pl.col("a"), pl.col("b")))
    assert_frame_equal(expected_df, output_df)
    # test broadcast right
    output_df = df.select(op(pl.col("a"), pl.Series([None])))
    assert_frame_equal(expected_df, output_df)
    # test broadcast left
    output_df = df.select(op(pl.Series("a", [None]), pl.col("a")))
    assert_frame_equal(expected_df, output_df)


def test_arithmetic_in_aggregation_3739() -> None:
    def demean_dot() -> pl.Expr:
        x = pl.col("x")
        y = pl.col("y")
        x1 = x - x.mean()
        y1 = y - y.mean()
        return (x1 * y1).sum().alias("demean_dot")

    assert (
        pl.DataFrame(
            {
                "key": ["a", "a", "a", "a"],
                "x": [4, 2, 2, 4],
                "y": [2, 0, 2, 0],
            }
        )
        .group_by("key")
        .agg(
            [
                demean_dot(),
            ]
        )
    ).to_dict(as_series=False) == {"key": ["a"], "demean_dot": [0.0]}


def test_arithmetic_on_df() -> None:
    df = pl.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})

    for df_mul in (df * 2, 2 * df):
        expected = pl.DataFrame({"a": [2.0, 4.0], "b": [6.0, 8.0]})
        assert_frame_equal(df_mul, expected)

    for df_plus in (df + 2, 2 + df):
        expected = pl.DataFrame({"a": [3.0, 4.0], "b": [5.0, 6.0]})
        assert_frame_equal(df_plus, expected)

    df_div = df / 2
    expected = pl.DataFrame({"a": [0.5, 1.0], "b": [1.5, 2.0]})
    assert_frame_equal(df_div, expected)

    df_minus = df - 2
    expected = pl.DataFrame({"a": [-1.0, 0.0], "b": [1.0, 2.0]})
    assert_frame_equal(df_minus, expected)

    df_mod = df % 2
    expected = pl.DataFrame({"a": [1.0, 0.0], "b": [1.0, 0.0]})
    assert_frame_equal(df_mod, expected)

    df2 = pl.DataFrame({"c": [10]})

    out = df + df2
    expected = pl.DataFrame({"a": [11.0, None], "b": [None, None]}).with_columns(
        pl.col("b").cast(pl.Float64)
    )
    assert_frame_equal(out, expected)

    out = df - df2
    expected = pl.DataFrame({"a": [-9.0, None], "b": [None, None]}).with_columns(
        pl.col("b").cast(pl.Float64)
    )
    assert_frame_equal(out, expected)

    out = df / df2
    expected = pl.DataFrame({"a": [0.1, None], "b": [None, None]}).with_columns(
        pl.col("b").cast(pl.Float64)
    )
    assert_frame_equal(out, expected)

    out = df * df2
    expected = pl.DataFrame({"a": [10.0, None], "b": [None, None]}).with_columns(
        pl.col("b").cast(pl.Float64)
    )
    assert_frame_equal(out, expected)

    out = df % df2
    expected = pl.DataFrame({"a": [1.0, None], "b": [None, None]}).with_columns(
        pl.col("b").cast(pl.Float64)
    )
    assert_frame_equal(out, expected)

    # cannot do arithmetic with a sequence
    with pytest.raises(TypeError, match="operation not supported"):
        _ = df + [1]  # type: ignore[operator]


def test_df_series_division() -> None:
    df = pl.DataFrame(
        {
            "a": [2, 2, 4, 4, 6, 6],
            "b": [2, 2, 10, 5, 6, 6],
        }
    )
    s = pl.Series([2, 2, 2, 2, 2, 2])
    assert (df / s).to_dict(as_series=False) == {
        "a": [1.0, 1.0, 2.0, 2.0, 3.0, 3.0],
        "b": [1.0, 1.0, 5.0, 2.5, 3.0, 3.0],
    }
    assert (df // s).to_dict(as_series=False) == {
        "a": [1, 1, 2, 2, 3, 3],
        "b": [1, 1, 5, 2, 3, 3],
    }


def test_df_floordiv() -> None:
    big = 2**62 + 1
    df = pl.DataFrame(
        {
            "i": [big, -big],
            "i8": [7, -7],
            "f": [7.5, -7.5],
            "d": [PyDecimal("7.5"), PyDecimal("-7.5")],
        },
        schema={"i": pl.Int64, "i8": pl.Int8, "f": pl.Float32, "d": pl.Decimal(10, 2)},
    )
    expected = {
        "i": [big // 3, -big // 3],
        "i8": [2, -3],
        "f": [2.0, -3.0],
        "d": [PyDecimal("2"), PyDecimal("-3")],
    }
    by_scalar = df // 3
    by_frame = df // pl.DataFrame({k: [3, 3] for k in "abcd"})
    for out in (by_scalar, by_frame):
        assert out.to_dict(as_series=False) == expected
        assert out.schema["i"] == pl.Int64
        assert out.schema["i8"] == pl.Int8
        assert out.schema["d"].is_decimal()


@pytest.mark.parametrize(
    "s", [pl.Series([1, 2], dtype=Int64), pl.Series([1, 2], dtype=Float64)]
)
def test_arithmetic_series(s: pl.Series) -> None:
    a = s
    b = s

    assert ((a * b) == [1, 4]).sum() == 2
    assert ((a / b) == [1.0, 1.0]).sum() == 2
    assert ((a + b) == [2, 4]).sum() == 2
    assert ((a - b) == [0, 0]).sum() == 2
    assert ((a + 1) == [2, 3]).sum() == 2
    assert ((a - 1) == [0, 1]).sum() == 2
    assert ((a / 1) == [1.0, 2.0]).sum() == 2
    assert ((a // 2) == [0, 1]).sum() == 2
    assert ((a * 2) == [2, 4]).sum() == 2
    assert ((2 + a) == [3, 4]).sum() == 2
    assert ((1 - a) == [0, -1]).sum() == 2
    assert ((2 * a) == [2, 4]).sum() == 2

    # integer division
    assert_series_equal(1 / a, pl.Series([1.0, 0.5]))
    expected = pl.Series([1, 0]) if s.dtype == Int64 else pl.Series([1.0, 0.0])
    assert_series_equal(1 // a, expected)

    # modulo
    assert ((1 % a) == [0, 1]).sum() == 2
    assert ((a % 1) == [0, 0]).sum() == 2

    # negate
    assert (-a == [-1, -2]).sum() == 2

    # unary plus
    assert (+a == a).all()

    # wrong dtypes in rhs operands
    assert ((1.0 - a) == [0.0, -1.0]).sum() == 2
    assert ((1.0 / a) == [1.0, 0.5]).sum() == 2
    assert ((1.0 * a) == [1, 2]).sum() == 2
    assert ((1.0 + a) == [2, 3]).sum() == 2
    assert ((1.0 % a) == [0, 1]).sum() == 2


def test_arithmetic_datetime() -> None:
    a = pl.Series("a", [datetime(2021, 1, 1)])
    with pytest.raises(TypeError):
        a // 2
    with pytest.raises(TypeError):
        a / 2
    with pytest.raises(TypeError):
        a * 2
    with pytest.raises(TypeError):
        a % 2
    with pytest.raises(
        InvalidOperationError,
    ):
        a**2
    with pytest.raises(TypeError):
        2 / a
    with pytest.raises(TypeError):
        2 // a
    with pytest.raises(TypeError):
        2 * a
    with pytest.raises(TypeError):
        2 % a
    with pytest.raises(
        InvalidOperationError,
    ):
        2**a


def test_power_series() -> None:
    a = pl.Series([1, 2], dtype=Int64)
    b = pl.Series([None, 2.0], dtype=Float64)
    c = pl.Series([date(2020, 2, 28), date(2020, 3, 1)], dtype=Date)
    d = pl.Series([1, 2], dtype=UInt8)
    e = pl.Series([1, 2], dtype=Int8)
    f = pl.Series([1, 2], dtype=UInt16)
    g = pl.Series([1, 2], dtype=Int16)
    h = pl.Series([1, 2], dtype=UInt32)
    i = pl.Series([1, 2], dtype=Int32)
    j = pl.Series([1, 2], dtype=UInt64)
    k = pl.Series([1, 2], dtype=Int64)
    m = pl.Series([2**33, 2**33], dtype=UInt64)

    # pow
    assert_series_equal(a**2, pl.Series([1, 4], dtype=Int64))
    assert_series_equal(b**3, pl.Series([None, 8.0], dtype=Float64))
    assert_series_equal(a**a, pl.Series([1, 4], dtype=Int64))
    assert_series_equal(b**b, pl.Series([None, 4.0], dtype=Float64))
    assert_series_equal(a**b, pl.Series([None, 4.0], dtype=Float64))
    assert_series_equal(d**d, pl.Series([1, 4], dtype=UInt8))
    assert_series_equal(e**d, pl.Series([1, 4], dtype=Int8))
    assert_series_equal(f**d, pl.Series([1, 4], dtype=UInt16))
    assert_series_equal(g**d, pl.Series([1, 4], dtype=Int16))
    assert_series_equal(h**d, pl.Series([1, 4], dtype=UInt32))
    assert_series_equal(i**d, pl.Series([1, 4], dtype=Int32))
    assert_series_equal(j**d, pl.Series([1, 4], dtype=UInt64))
    assert_series_equal(k**d, pl.Series([1, 4], dtype=Int64))

    with pytest.raises(
        InvalidOperationError,
        match="`pow` operation not supported for dtype `null` as exponent",
    ):
        a ** pl.lit(None)

    with pytest.raises(
        InvalidOperationError,
        match="`pow` operation not supported for dtype `date` as base",
    ):
        c**2
    with pytest.raises(
        InvalidOperationError,
        match="`pow` operation not supported for dtype `date` as exponent",
    ):
        2**c

    with pytest.raises(ColumnNotFoundError):
        a ** "hi"  # type: ignore[operator]

    # Raising to UInt64: raises if can't be downcast safely to UInt32...
    with pytest.raises(
        InvalidOperationError, match="conversion from `u64` to `u32` failed"
    ):
        a**m
    # ... but succeeds otherwise.
    assert_series_equal(a**j, pl.Series([1, 4], dtype=Int64))

    # rpow
    assert_series_equal(2.0**a, pl.Series(None, [2.0, 4.0], dtype=Float64))
    assert_series_equal(2**b, pl.Series(None, [None, 4.0], dtype=Float64))

    with pytest.raises(ColumnNotFoundError):
        "hi" ** a

    # Series.pow() method
    assert_series_equal(a.pow(2), pl.Series([1, 4], dtype=Int64))


def test_rpow_name_20071() -> None:
    result = 1 ** pl.Series("a", [1, 2])
    expected = pl.Series("a", [1, 1], pl.Int32)
    assert_series_equal(result, expected)


@pytest.mark.parametrize(
    ("expected", "expr", "column_names"),
    [
        (np.array([[2, 4], [6, 8]], dtype=np.int64), lambda a, b: a + b, ("a", "a")),
        (np.array([[0, 0], [0, 0]], dtype=np.int64), lambda a, b: a - b, ("a", "a")),
        (np.array([[1, 4], [9, 16]], dtype=np.int64), lambda a, b: a * b, ("a", "a")),
        (
            np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64),
            lambda a, b: a / b,
            ("a", "a"),
        ),
        (np.array([[0, 0], [0, 0]], dtype=np.int64), lambda a, b: a % b, ("a", "a")),
        (
            np.array([[3, 4], [7, 8]], dtype=np.int64),
            lambda a, b: a + b,
            ("a", "uint8"),
        ),
        # This fails because the code is buggy, see
        # https://github.com/pola-rs/polars/issues/17820
        #
        # (
        #     np.array([[[2, 4]], [[6, 8]]], dtype=np.int64),
        #     lambda a, b: a + b,
        #     ("nested", "nested"),
        # ),
    ],
)
def test_array_arithmetic_same_size(
    expected: Any,
    expr: Callable[[pl.Series | pl.Expr, pl.Series | pl.Expr], pl.Series],
    column_names: tuple[str, str],
) -> None:
    df = pl.DataFrame(
        [
            pl.Series("a", np.array([[1, 2], [3, 4]], dtype=np.int64)),
            pl.Series("uint8", np.array([[2, 2], [4, 4]], dtype=np.uint8)),
            pl.Series("nested", np.array([[[1, 2]], [[3, 4]]], dtype=np.int64)),
        ]
    )
    # Expr-based arithmetic:
    assert_frame_equal(
        df.select(expr(pl.col(column_names[0]), pl.col(column_names[1]))),
        pl.Series(column_names[0], expected).to_frame(),
    )
    # Direct arithmetic on the Series:
    assert_series_equal(
        expr(df[column_names[0]], df[column_names[1]]),
        pl.Series(column_names[0], expected),
    )


def test_schema_owned_arithmetic_5669() -> None:
    df = (
        pl.LazyFrame({"A": [1, 2, 3]})
        .filter(pl.col("A") >= 3)
        .with_columns(-pl.col("A").alias("B"))
        .collect()
    )
    assert df.columns == ["A", "B"]
    assert df.rows() == [(3, -3)]


def test_schema_true_divide_6643() -> None:
    df = pl.DataFrame({"a": [1]})
    a = pl.col("a")
    assert df.lazy().select(a / 2).select(pl.col(pl.Int64)).collect().shape == (0, 0)


def test_literal_subtract_schema_13284() -> None:
    assert (
        pl.LazyFrame({"a": [23, 30]}, schema={"a": pl.UInt8})
        .with_columns(pl.col("a") - pl.lit(1))
        .group_by("a")
        .len()
    ).collect_schema() == OrderedDict([("a", pl.UInt8), ("len", pl.get_index_type())])


@pytest.mark.parametrize(
    ("expr", "dtype"),
    [
        (
            pl.lit(-1) * pl.len(),
            pl.Int64 if pl.get_index_type() == pl.UInt32 else pl.Int128,
        ),
        (pl.lit(-1) * pl.col("u64"), pl.Int128),
        (pl.lit(-1) // pl.col("u64"), pl.Int128),
        (pl.lit(-1) % pl.col("u64"), pl.Int128),
        (pl.lit(-1) * pl.col("u8"), pl.Int16),
        (pl.lit(300) * pl.col("u8"), pl.UInt16),
        (pl.lit(2**40) * pl.col("i32"), pl.Int64),
        (pl.lit(-1) & pl.col("u8"), pl.Int16),
        (pl.lit(300) | pl.col("u8"), pl.UInt16),
        (pl.lit(-1) ^ pl.col("u64"), pl.Int128),
        (pl.col("u64") * pl.lit(-1), pl.Int128),
        (pl.lit(-1) + pl.col("u64"), pl.Int128),
        (pl.lit(1) * pl.col("u64"), pl.UInt64),
        (pl.col("u64") + 1, pl.UInt64),
        (pl.col("u64") - 1, pl.UInt64),
        (pl.lit(1) * pl.col("u8"), pl.UInt8),
        (pl.lit(1.5) * pl.col("f32"), pl.Float32),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_literal_lhs_arithmetic_schema(
    expr: pl.Expr, dtype: PolarsDataType, engine: EngineType
) -> None:
    # When the literal doesn't fit the column dtype, the result has the supertype of
    # both, e.g. Int16 for -1 * UInt8. The planned schema must say the same.
    lf = pl.LazyFrame(
        {"u64": [1, 2], "u8": [1, 2], "i32": [1, 2], "f32": [1.0, 2.0]},
        schema={"u64": pl.UInt64, "u8": pl.UInt8, "i32": pl.Int32, "f32": pl.Float32},
    ).select(o=expr)
    assert lf.collect_schema() == {"o": dtype}
    assert lf.collect(engine=engine).schema == {"o": dtype}


@pytest.mark.parametrize("value", [-1, -(2**63), -(2**63) - 1])
def test_uint64_negative_dyn_int_supertype_31300(value: int) -> None:
    # A negative literal with UInt64 widens to Int128, like an Int64 column does.
    xs = [2**64 - 1, 2**63, 0, None]
    q = pl.LazyFrame({"x": pl.Series(xs, dtype=pl.UInt64)}).select(
        add=pl.col("x") + value,
        radd=value + pl.col("x"),
        sub=pl.col("x") - value,
        rsub=value - pl.col("x"),
        coalesce=pl.coalesce("x", pl.lit(value)),
        then_x=pl.when(pl.col("x") > 0).then("x").otherwise(pl.lit(value)),
        then_lit=pl.when(pl.col("x") == 0).then(pl.lit(value)).otherwise("x"),
        concat_list=pl.concat_list("x", pl.lit(value)),
    )
    expected = pl.DataFrame(
        {
            "add": [None if x is None else x + value for x in xs],
            "radd": [None if x is None else value + x for x in xs],
            "sub": [None if x is None else x - value for x in xs],
            "rsub": [None if x is None else value - x for x in xs],
            "coalesce": [value if x is None else x for x in xs],
            "then_x": [2**64 - 1, 2**63, value, value],
            "then_lit": [2**64 - 1, 2**63, value, None],
            "concat_list": [[x, value] for x in xs],
        },
        schema={
            "add": pl.Int128,
            "radd": pl.Int128,
            "sub": pl.Int128,
            "rsub": pl.Int128,
            "coalesce": pl.Int128,
            "then_x": pl.Int128,
            "then_lit": pl.Int128,
            "concat_list": pl.List(pl.Int128),
        },
    )
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_int_operator_stability(dtype: pl.DataType) -> None:
    s = pl.Series(values=[10], dtype=dtype)
    assert pl.select(pl.lit(s) // 2).dtypes == [dtype]
    assert pl.select(pl.lit(s) + 2).dtypes == [dtype]
    assert pl.select(pl.lit(s) - 2).dtypes == [dtype]
    assert pl.select(pl.lit(s) * 2).dtypes == [dtype]
    assert pl.select(pl.lit(s) / 2).dtypes == [pl.Float64]


def test_duration_division_schema() -> None:
    df = pl.DataFrame({"a": [1]})
    q = (
        df.lazy()
        .with_columns(pl.col("a").cast(pl.Duration))
        .select(pl.col("a") / pl.col("a"))
    )

    assert q.collect_schema() == {"a": pl.Float64}
    assert q.collect().to_dict(as_series=False) == {"a": [1.0]}


@pytest.mark.parametrize(
    ("a", "b", "op"),
    [
        (pl.Duration, pl.Int32, "+"),
        (pl.Int32, pl.Duration, "+"),
        (pl.Time, pl.Int32, "+"),
        (pl.Int32, pl.Time, "+"),
        (pl.Date, pl.Int32, "+"),
        (pl.Int32, pl.Date, "+"),
        (pl.Datetime, pl.Duration, "*"),
        (pl.Duration, pl.Datetime, "*"),
        (pl.Date, pl.Duration, "*"),
        (pl.Duration, pl.Date, "*"),
        (pl.Time, pl.Duration, "*"),
        (pl.Duration, pl.Time, "*"),
    ],
)
def test_raise_invalid_temporal(a: pl.DataType, b: pl.DataType, op: str) -> None:
    a = pl.Series("a", [], dtype=a)  # type: ignore[assignment]
    b = pl.Series("b", [], dtype=b)  # type: ignore[assignment]
    _df = pl.DataFrame([a, b])

    with pytest.raises(InvalidOperationError):
        eval(f"_df.select(pl.col('a') {op} pl.col('b'))")


def test_arithmetic_duration_div_multiply() -> None:
    df = pl.DataFrame([pl.Series("a", [100, 200, 3000], dtype=pl.Duration)])

    q = df.lazy().with_columns(
        b=pl.col("a") / 2,
        c=pl.col("a") / 2.5,
        d=pl.col("a") * 2,
        e=pl.col("a") * 2.5,
        f=pl.col("a") / pl.col("a"),  # a constant float
    )
    assert q.collect_schema() == pl.Schema(
        [
            ("a", pl.Duration(time_unit="us")),
            ("b", pl.Duration(time_unit="us")),
            ("c", pl.Duration(time_unit="us")),
            ("d", pl.Duration(time_unit="us")),
            ("e", pl.Duration(time_unit="us")),
            ("f", pl.Float64()),
        ]
    )
    assert q.collect().to_dict(as_series=False) == {
        "a": [
            timedelta(microseconds=100),
            timedelta(microseconds=200),
            timedelta(microseconds=3000),
        ],
        "b": [
            timedelta(microseconds=50),
            timedelta(microseconds=100),
            timedelta(microseconds=1500),
        ],
        "c": [
            timedelta(microseconds=40),
            timedelta(microseconds=80),
            timedelta(microseconds=1200),
        ],
        "d": [
            timedelta(microseconds=200),
            timedelta(microseconds=400),
            timedelta(microseconds=6000),
        ],
        "e": [
            timedelta(microseconds=250),
            timedelta(microseconds=500),
            timedelta(microseconds=7500),
        ],
        "f": [1.0, 1.0, 1.0],
    }

    # rhs

    q = df.lazy().with_columns(
        b=2 * pl.col("a"),
        c=2.5 * pl.col("a"),
    )
    assert q.collect_schema() == pl.Schema(
        [
            ("a", pl.Duration(time_unit="us")),
            ("b", pl.Duration(time_unit="us")),
            ("c", pl.Duration(time_unit="us")),
        ]
    )
    assert q.collect().to_dict(as_series=False) == {
        "a": [
            timedelta(microseconds=100),
            timedelta(microseconds=200),
            timedelta(microseconds=3000),
        ],
        "b": [
            timedelta(microseconds=200),
            timedelta(microseconds=400),
            timedelta(microseconds=6000),
        ],
        "c": [
            timedelta(microseconds=250),
            timedelta(microseconds=500),
            timedelta(microseconds=7500),
        ],
    }


def test_invalid_shapes_err() -> None:
    with pytest.raises(
        InvalidOperationError,
        match=r"cannot do arithmetic operation on series of different lengths: got 2 and 3",
    ):
        pl.Series([1, 2]) + pl.Series([1, 2, 3])


def test_date_datetime_sub() -> None:
    df = pl.DataFrame({"foo": [date(2020, 1, 1)], "bar": [datetime(2020, 1, 5)]})

    assert df.select(
        pl.col("foo") - pl.col("bar"),
        pl.col("bar") - pl.col("foo"),
    ).to_dict(as_series=False) == {
        "foo": [timedelta(days=-4)],
        "bar": [timedelta(days=4)],
    }


def test_time_time_sub() -> None:
    df = pl.DataFrame(
        {
            "foo": pl.Series([-1, 0, 10]).cast(pl.Datetime("us")),
            "bar": pl.Series([1, 0, 1]).cast(pl.Datetime("us")),
        }
    )

    assert df.select(
        pl.col("foo").dt.time() - pl.col("bar").dt.time(),
        pl.col("bar").dt.time() - pl.col("foo").dt.time(),
    ).to_dict(as_series=False) == {
        "foo": [
            timedelta(days=1, microseconds=-2),
            timedelta(0),
            timedelta(microseconds=9),
        ],
        "bar": [
            timedelta(days=-1, microseconds=2),
            timedelta(0),
            timedelta(microseconds=-9),
        ],
    }


def test_raise_invalid_shape() -> None:
    with pytest.raises(InvalidOperationError):
        pl.DataFrame([[1, 2], [3, 4]]) * pl.DataFrame([1, 2, 3])


def test_integer_divide_scalar_zero_lhs_19142() -> None:
    assert_series_equal(pl.Series([0]) // pl.Series([1, 0]), pl.Series([0, None]))
    assert_series_equal(pl.Series([0]) % pl.Series([1, 0]), pl.Series([0, None]))


def test_compound_duration_21389() -> None:
    # test add
    lf = pl.LazyFrame(
        {
            "ts": datetime(2024, 1, 1, 1, 2, 3),
            "duration": timedelta(days=1),
        }
    )
    result = lf.select(pl.col("ts") + pl.col("duration") * 2)
    expected_schema = pl.Schema({"ts": pl.Datetime(time_unit="us", time_zone=None)})
    expected = pl.DataFrame({"ts": datetime(2024, 1, 3, 1, 2, 3)})
    assert result.collect_schema() == expected_schema
    assert_frame_equal(result.collect(), expected)

    # test subtract
    result = lf.select(pl.col("ts") - pl.col("duration") * 2)
    expected_schema = pl.Schema({"ts": pl.Datetime(time_unit="us", time_zone=None)})
    expected = pl.DataFrame({"ts": datetime(2023, 12, 30, 1, 2, 3)})
    assert result.collect_schema() == expected_schema
    assert_frame_equal(result.collect(), expected)


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_arithmetic_i128(dtype: PolarsIntegerType) -> None:
    s = pl.Series("a", [0, 1, 127], dtype=dtype, strict=False)
    s128 = pl.Series("a", [0, 0, 0], dtype=pl.Int128)
    expected = pl.Series("a", [0, 1, 127], dtype=pl.Int128)
    assert_series_equal(s + s128, expected)
    assert_series_equal(s128 + s, expected)


def test_arithmetic_i128_nonint() -> None:
    s128 = pl.Series("a", [0], dtype=pl.Int128)

    s = pl.Series("a", [1.0], dtype=pl.Float32)
    assert_series_equal(s + s128, pl.Series("a", [1.0], dtype=pl.Float64))
    assert_series_equal(s128 + s, pl.Series("a", [1.0], dtype=pl.Float64))

    s = pl.Series("a", [1.0], dtype=pl.Float64)
    assert_series_equal(s + s128, s)
    assert_series_equal(s128 + s, s)

    s = pl.Series("a", [True], dtype=pl.Boolean)
    assert_series_equal(s + s128, pl.Series("a", [1], dtype=pl.Int128))
    assert_series_equal(s128 + s, pl.Series("a", [1], dtype=pl.Int128))


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_arithmetic_u128(dtype: PolarsIntegerType) -> None:
    s = pl.Series("a", [0, 1, 127], dtype=dtype, strict=False)
    s128 = pl.Series("a", [0, 0, 0], dtype=pl.UInt128)
    expected_dtype = pl.UInt128 if dtype in UNSIGNED_INTEGER_DTYPES else pl.Int128
    expected = pl.Series("a", [0, 1, 127], dtype=expected_dtype)
    assert_series_equal(s + s128, expected)
    assert_series_equal(s128 + s, expected)


def test_arithmetic_u128_nonint() -> None:
    s128 = pl.Series("a", [0], dtype=pl.UInt128)

    s = pl.Series("a", [1.0], dtype=pl.Float32)
    assert_series_equal(s + s128, pl.Series("a", [1.0], dtype=pl.Float64))
    assert_series_equal(s128 + s, pl.Series("a", [1.0], dtype=pl.Float64))

    s = pl.Series("a", [1.0], dtype=pl.Float64)
    assert_series_equal(s + s128, s)
    assert_series_equal(s128 + s, s)

    s = pl.Series("a", [True], dtype=pl.Boolean)
    assert_series_equal(s + s128, pl.Series("a", [1], dtype=pl.UInt128))
    assert_series_equal(s128 + s, pl.Series("a", [1], dtype=pl.UInt128))


def test_float_truediv_output_type() -> None:
    lf = pl.LazyFrame(schema={"f32": pl.Float32, "f64": pl.Float64})
    assert lf.select(x=pl.col("f32") / pl.col("f32")).collect_schema() == pl.Schema(
        {"x": pl.Float32}
    )
    assert lf.select(x=pl.col("f32") / pl.col("f64")).collect_schema() == pl.Schema(
        {"x": pl.Float64}
    )
    assert lf.select(x=pl.col("f64") / pl.col("f32")).collect_schema() == pl.Schema(
        {"x": pl.Float64}
    )
    assert lf.select(x=pl.col("f64") / pl.col("f64")).collect_schema() == pl.Schema(
        {"x": pl.Float64}
    )


@pytest.mark.parametrize("dtype", [pl.Float16, pl.Float32, pl.Float64])
@pytest.mark.parametrize("swap", [False, True])
def test_truediv_float_string_raises(dtype: pl.DataType, swap: bool) -> None:
    lf = pl.LazyFrame(schema={"f": dtype, "s": pl.String})
    a, b = ("s", "f") if swap else ("f", "s")
    with pytest.raises(
        pl.exceptions.InvalidOperationError,
        match="division with 'String' datatypes is not allowed",
    ):
        lf.select(pl.col(a) / pl.col(b)).collect_schema()


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Float64,
        pl.Int32,
        pl.Decimal(21, 3),
    ],
)
def test_log_exp(dtype: pl.DataType) -> None:
    df = pl.DataFrame(
        {
            "a": pl.Series("a", [1, 100, 1000], dtype=dtype),
            "b": pl.Series("a", [0, 2, 3], dtype=dtype),
        }
    )

    result = df.lazy().select(
        log10=pl.col("a").log10(),
        log=pl.col("a").log(),
        exp=pl.col("b").exp(),
        log1p=pl.col("a").log1p(),
    )
    expected = df.select(
        log10=pl.col("b").cast(pl.Float64),
        log=pl.Series(np.log(df["a"].cast(pl.Float64).to_numpy())),
        exp=pl.Series(np.exp(df["b"].cast(pl.Float64).to_numpy())),
        log1p=pl.Series(np.log1p(df["a"].cast(pl.Float64).to_numpy())),
    )

    assert_frame_equal(result.collect(), expected)
    assert result.collect_schema() == expected.schema


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Float64,
        pl.Float32,
    ],
)
def test_log_broadcast(dtype: pl.DataType) -> None:
    a = pl.Series("a", [1, 3, 9, 27, 81], dtype=dtype)
    b = pl.Series("a", [3, 3, 9, 3, 9], dtype=dtype)

    assert_series_equal(a.log(b), pl.Series("a", [0, 1, 1, 3, 2], dtype=dtype))
    assert_series_equal(
        a.log(pl.Series("a", [3], dtype=dtype)),
        pl.Series("a", [0, 1, 2, 3, 4], dtype=dtype),
    )
    assert_series_equal(
        pl.Series("a", [81], dtype=dtype).log(b),
        pl.Series("a", [4, 4, 2, 4, 2], dtype=dtype),
    )


@pytest.mark.parametrize(
    ("op", "op_str"),
    [(operator.and_, "&"), (operator.or_, "|"), (operator.xor, "^")],
    ids=["and", "or", "xor"],
)
def test_bitwise_bool_ops_unsupported(
    op: Callable[[Any, Any], Any], op_str: str
) -> None:
    lf = pl.LazyFrame(
        {"int": [], "bool": []}, schema={"int": pl.Int32, "bool": pl.Boolean}
    )
    hint = "Hint: cast the Boolean to Int32 using pl.Expr.cast()."

    msg = f"{op_str} on Boolean and Int32 is not supported\n" + hint
    with pytest.raises(pl.exceptions.ComputeError, match=rf"^{re.escape(msg)}"):
        lf.select(op(pl.col("bool"), pl.col("int"))).collect_schema()

    msg = f"{op_str} on Int32 and Boolean is not supported\n" + hint
    with pytest.raises(pl.exceptions.ComputeError, match=rf"^{re.escape(msg)}"):
        lf.select(op(pl.col("int"), pl.col("bool"))).collect_schema()


def test_fma_unknown_type_coercion_28315() -> None:
    df = pl.DataFrame(
        {"x": [0.0, 1.0], "w": [1.0, 1.0]},
        schema={"x": pl.Float32, "w": pl.Float32},
    )

    expr = pl.col("x") * pl.col("w") + 1e-30 * (pl.col("x") == 0)

    assert_frame_equal(
        df.select(expr),
        pl.Series("x", [1e-30, 1.0], dtype=pl.Float32).to_frame(),
    )


def test_bool_mul_float_literal_schema_28505() -> None:
    lf = pl.LazyFrame(
        {"b": [True, False], "f": [1.0, 2.0]},
        schema={"b": pl.Boolean, "f": pl.Float32},
    )
    q = lf.select(
        a=pl.col("b") * pl.lit(0.1),
        c=pl.col("b") * 0.5 + pl.col("f"),
    )
    expected = pl.LazyFrame(
        {"a": [0.1, 0.0], "c": [1.5, 2.0]},
        schema={"a": pl.Float64, "c": pl.Float32},
    )
    assert_schema_equal(q.collect_schema(), expected.collect_schema())
    assert_frame_equal(q, expected)


def test_truediv_decimal_schema_28372() -> None:
    lf = pl.LazyFrame(
        {"x": [1.0, 2.5, 3.5656]}, schema={"x": pl.Decimal(15, 2)}
    ).select(f=pl.col.x.sum() / 7.0, i=pl.col.x.sum() / 7)
    expected = pl.LazyFrame(
        {"f": [1.01], "i": [1.01]}, schema_overrides={"i": pl.Decimal(38, 2)}
    )
    assert_schema_equal(lf.collect_schema(), expected.collect_schema())
    assert_frame_equal(lf, expected)


@pytest.mark.parametrize(
    "op",
    [
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.floordiv,
        operator.mod,
    ],
)
@pytest.mark.parametrize(
    ("lhs", "rhs"),
    [
        (pl.Series(["4"]), pl.Series([2], dtype=pl.Int64)),
        (pl.Series([2], dtype=pl.UInt8), pl.Series(["4"])),
        (pl.Series(["4"]), pl.Series([2.0], dtype=pl.Float32)),
        (pl.Series([2.0], dtype=pl.Float32), pl.Series(["4"])),
        (pl.Series(["4"]), pl.Series([PyDecimal("2.5")])),
        (pl.Series([PyDecimal("2.5")]), pl.Series(["4"])),
        (pl.Series([2], dtype=pl.Int64), "4"),
        (pl.Series([2.0], dtype=pl.Float32), "4"),
        (pl.Series([2.0], dtype=pl.Float32), "t"),
        (pl.Series([PyDecimal("2.5")]), "4"),
        ("4", pl.Series([2], dtype=pl.Int64)),
        ("4", pl.Series([2.0], dtype=pl.Float32)),
        ("t", pl.Series([2.0], dtype=pl.Float32)),
        (pl.Series(["4"]), 2.0),
        (2.0, pl.Series(["4"])),
    ],
)
def test_string_numeric_arithmetic_raises(
    op: Callable[[Any, Any], Any], lhs: Any, rhs: Any
) -> None:
    # `str % Series` is Python string formatting, which Polars cannot intercept.
    if not (isinstance(lhs, str) and op is operator.mod):
        with pytest.raises(InvalidOperationError):
            op(lhs, rhs)
    with pytest.raises(InvalidOperationError):
        pl.select(op(pl.lit(lhs), pl.lit(rhs)))


@pytest.mark.parametrize(
    ("other", "expected"),
    [
        (pl.Series(["b"]), ["ab"]),
        ("b", ["ab"]),
        (pl.Series(["b"], dtype=pl.Categorical), ["ab"]),
        (pl.Series([True]), ["atrue"]),
    ],
)
def test_string_add_concatenates(other: Any, expected: list[str]) -> None:
    s = pl.Series(["a"])
    assert (s + other).to_list() == expected


@pytest.mark.parametrize(
    "left",
    [
        "i8",
        "u8",
        "i64",
        "f16",
        "f32",
        "f64",
        "bool",
        "dec",
        "lst",
        "lit_int",
        "lit_flt",
    ],
)
@pytest.mark.parametrize("right", ["dur", "dt", "d", "t"])
def test_truediv_numeric_by_temporal_raises(left: str, right: str) -> None:
    lf = pl.LazyFrame(
        {
            "i8": pl.Series([2], dtype=pl.Int8),
            "u8": pl.Series([2], dtype=pl.UInt8),
            "i64": pl.Series([2], dtype=pl.Int64),
            "f16": pl.Series([2.0], dtype=pl.Float16),
            "f32": pl.Series([2.0], dtype=pl.Float32),
            "f64": pl.Series([2.0], dtype=pl.Float64),
            "bool": [True],
            "dec": pl.Series([2]).cast(pl.Decimal(10, 2)),
            "lst": pl.Series([[2]], dtype=pl.List(pl.Int64)),
            "dur": pl.Series([1]).cast(pl.Duration("us")),
            "dt": pl.Series([1]).cast(pl.Datetime("us")),
            "d": pl.Series([1], dtype=pl.Int32).cast(pl.Date),
            "t": pl.Series([1]).cast(pl.Time),
        }
    )
    lefts = {"lit_int": pl.lit(2), "lit_flt": pl.lit(2.0)}
    q = lf.select(r=lefts.get(left, pl.col(left)) / pl.col(right))

    with pytest.raises(pl.exceptions.InvalidOperationError, match="is not allowed"):
        q.collect_schema()
    with pytest.raises(pl.exceptions.InvalidOperationError):
        q.collect()


@pytest.mark.parametrize("float_dtype", [pl.Float16, pl.Float32])
def test_truediv_int_literal_float_schema(float_dtype: PolarsDataType) -> None:
    lf = pl.LazyFrame({"f": [4.0]}, schema={"f": float_dtype}).select(
        f_lit=pl.col.f / 2,
        lit_f=2 / pl.col.f,
    )
    expected = pl.DataFrame(
        {"f_lit": [2.0], "lit_f": [0.5]},
        schema={"f_lit": float_dtype, "lit_f": float_dtype},
    )
    assert_schema_equal(lf.collect_schema(), expected.schema)
    assert_frame_equal(lf.collect(), expected)


@pytest.mark.parametrize("float_dtype", [pl.Float16, pl.Float32, pl.Float64])
def test_truediv_float_decimal_schema(float_dtype: PolarsDataType) -> None:
    lf = pl.LazyFrame(
        {"f": [3.0], "d": [Decimal("1.50")]},
        schema={"f": float_dtype, "d": pl.Decimal(10, 2)},
    ).select(
        f_d=pl.col.f / pl.col.d,
        d_f=pl.col.d / pl.col.f,
    )
    expected = pl.DataFrame(
        {"f_d": [2.0], "d_f": [0.5]},
        schema={"f_d": pl.Float64, "d_f": pl.Float64},
    )
    assert_schema_equal(lf.collect_schema(), expected.schema)
    assert_frame_equal(lf.collect(), expected)


def test_truediv_by_null_schema() -> None:
    lf = pl.LazyFrame(
        {
            "b": [True],
            "d": pl.Series([2]).cast(pl.Decimal(10, 2)),
            "n": pl.Series([None], dtype=pl.Null),
        }
    ).select(b=pl.col.b / pl.col.n, d=pl.col.d / pl.col.n)
    assert_schema_equal(lf.collect_schema(), lf.collect().schema)


@pytest.mark.parametrize("float_dtype", [pl.Float16, pl.Float32])
def test_truediv_float_literal_by_float_schema(float_dtype: PolarsDataType) -> None:
    lf = pl.LazyFrame({"f": [4.0]}, schema={"f": float_dtype}).select(r=2.0 / pl.col.f)
    assert lf.collect_schema()["r"] == float_dtype
    assert lf.collect()["r"].dtype == float_dtype


def test_truediv_by_list_operand_order_schema() -> None:
    lf = pl.LazyFrame({"n": pl.Series([None], dtype=pl.Null), "l": [[True]]}).select(
        r=pl.col.n / pl.col.l
    )
    assert lf.collect_schema()["r"] == pl.List(pl.Float64)
    assert lf.collect()["r"].dtype == pl.List(pl.Float64)


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("i", "l_dur"),
        ("l_dur", "i"),
        ("a_dur", "i"),
        ("l", "a"),
        ("a", "l"),
        ("s", "l"),
        ("l", "s"),
        ("a", "s"),
        ("d", "l"),
        ("l", "d"),
        ("a", "d"),
        ("s", "b"),
        ("s", "d"),
        ("s", "n"),
        ("n", "s"),
        ("n", "dur"),
    ],
)
def test_truediv_unsupported_raises_in_schema(left: str, right: str) -> None:
    lf = pl.LazyFrame(
        {
            "i": [2],
            "b": [True],
            "d": pl.Series([2]).cast(pl.Decimal(10, 2)),
            "n": pl.Series([None], dtype=pl.Null),
            "dur": [timedelta(days=1)],
            "l": [[2]],
            "l_dur": [[timedelta(days=1)]],
            "a": pl.Series([[2]], dtype=pl.Array(pl.Int64, 1)),
            "a_dur": pl.Series([[timedelta(days=1)]], dtype=pl.Array(pl.Duration, 1)),
            "s": [{"x": 2.0}],
        }
    ).select(r=pl.col(left) / pl.col(right))
    with pytest.raises(InvalidOperationError):
        lf.collect_schema()


def test_reflected_arithmetic_series_27752() -> None:
    lhs = pl.Series("lhs", [2, 3, 4])
    rhs = pl.Series("rhs", [-5, 7, 9])
    assert_series_equal(lhs.__rsub__(rhs), rhs - lhs)
    assert_series_equal(lhs.__rtruediv__(rhs), rhs / lhs)
    assert_series_equal(lhs.__rfloordiv__(rhs), rhs // lhs)
    assert_series_equal(lhs.__rmod__(rhs), rhs % lhs)
    assert_series_equal(lhs.__rpow__(rhs), rhs**lhs)
    assert_series_equal(lhs.__rsub__(np.array([5, 7, 9])), pl.Series("lhs", [3, 4, 5]))


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
@pytest.mark.parametrize("value", [2**64, -(2**64), 2**99, -(2**99)])
def test_add_large_dyn_int_to_typed_int_20829(
    dtype: PolarsIntegerType, value: int
) -> None:
    result = pl.select(pl.lit(1, dtype=dtype) + pl.lit(value))
    expected_dtype = (
        pl.UInt128 if dtype in UNSIGNED_INTEGER_DTYPES and value > 0 else pl.Int128
    )
    expected = pl.DataFrame(
        {"literal": [value + 1]}, schema={"literal": expected_dtype}
    )
    assert_frame_equal(result, expected)


def test_add_large_dyn_int_to_uint128_20829() -> None:
    df = pl.DataFrame({"a": [2**127]}, schema={"a": pl.UInt128})
    result = df.select(pl.col("a") + 2**70)
    expected = pl.DataFrame({"a": [2**127 + 2**70]}, schema={"a": pl.UInt128})
    assert_frame_equal(result, expected)
