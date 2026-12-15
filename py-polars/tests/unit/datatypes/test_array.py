import datetime
import re
from datetime import timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import polars as pl
from polars.exceptions import (
    ArgumentRemovedError,
    AttributeRemovedError,
    ComputeError,
    InvalidOperationError,
)
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from collections.abc import Sequence


def test_cast_list_array() -> None:
    payload = [[1, 2, 3], [4, 2, 3]]
    s = pl.Series(payload)

    dtype = pl.Array(pl.Int64, 3)
    out = s.cast(dtype)
    assert out.dtype == dtype
    assert out.to_list() == payload
    assert_series_equal(out.cast(pl.List(pl.Int64)), s)

    # width is incorrect
    with pytest.raises(
        ComputeError, match=r"not all elements have the specified width"
    ):
        s.cast(pl.Array(pl.Int64, 2))


def test_cast_list_array_wrong_width_non_strict() -> None:
    dtype = pl.Array(pl.Int64, 2)
    width_error = r"not all elements have the specified width 2"

    s = pl.Series("a", [[1], None, [2, 3], [], [4, 5, 6]])
    expected = pl.Series("a", [None, None, [2, 3], None, None], dtype=dtype)
    assert_series_equal(s.cast(dtype, strict=False), expected)
    with pytest.raises(ComputeError, match=width_error):
        s.cast(dtype)

    lf = s.to_frame().lazy()
    q = lf.select(pl.col("a").cast(dtype, strict=False))
    assert q.collect_schema() == {"a": dtype}
    assert_frame_equal(q.collect(), expected.to_frame())
    with pytest.raises(ComputeError, match=width_error):
        lf.select(pl.col("a").cast(dtype)).collect()

    sliced = pl.Series([[0], [1, 2], [3]]).slice(1)
    assert sliced.cast(dtype, strict=False).to_list() == [[1, 2], None]

    nested = pl.Series("a", [[[1], [2, 3]], None, [[4, 5]]])
    expected_nested = pl.Series(
        "a", [[None, [2, 3]], None, [[4, 5]]], dtype=pl.List(dtype)
    )
    assert_series_equal(nested.cast(pl.List(dtype), strict=False), expected_nested)
    with pytest.raises(ComputeError, match=width_error):
        nested.cast(pl.List(dtype))

    struct = pl.Series("a", [{"x": [1]}, {"x": [2, 3]}])
    struct_dtype = pl.Struct({"x": dtype})
    expected_struct = pl.Series("a", [{"x": None}, {"x": [2, 3]}], dtype=struct_dtype)
    assert_series_equal(struct.cast(struct_dtype, strict=False), expected_struct)
    with pytest.raises(ComputeError, match=width_error):
        struct.cast(struct_dtype)

    assert_series_equal(
        pl.Series([[1], [2, 3]], dtype=dtype, strict=False),
        pl.Series([None, [2, 3]], dtype=dtype),
    )
    with pytest.raises(ComputeError, match=width_error):
        pl.Series([[1], [2, 3]], dtype=dtype)


def test_array_from_rows_wrong_width() -> None:
    dtype = pl.Array(pl.Int64, 2)
    rows = [{"a": [1]}, {"a": [1, 2, 3]}, {"a": [4, 5]}]
    expected = pl.Series("a", [None, None, [4, 5]], dtype=dtype)
    assert_series_equal(
        pl.from_dicts(rows, schema={"a": dtype}, strict=False)["a"], expected
    )


def test_array_in_group_by() -> None:
    df = pl.DataFrame(
        {"a": [[1, 2], [2, 2], [1, 4]], "g": [1, 1, 2]},
        schema={"a": pl.Array(pl.Int64, 2), "g": pl.Int64},
    )

    out0 = df.group_by("g").agg(pl.col("a")).sort("g")
    out1 = df.set_sorted("g").group_by("g").agg(pl.col("a"))

    for out in [out0, out1]:
        assert out.schema == {
            "g": pl.Int64,
            "a": pl.List(pl.Array(pl.Int64, 2)),
        }
        assert out.to_dict(as_series=False) == {
            "g": [1, 2],
            "a": [[[1, 2], [2, 2]], [[1, 4]]],
        }


@pytest.mark.may_fail_cloud
def test_array_invalid_operation() -> None:
    s = pl.Series(
        [[1, 2], [8, 9]],
        dtype=pl.Array(pl.Int32, 2),
    )
    with pytest.raises(
        InvalidOperationError,
        match=r"`sign` operation not supported for dtype `array\[",
    ):
        s.sign()


def test_array_concat() -> None:
    a_df = pl.DataFrame({"a": [[0, 1], [1, 0]]}).select(
        pl.col("a").cast(pl.Array(pl.Int32, 2))
    )
    b_df = pl.DataFrame({"a": [[1, 1], [0, 0]]}).select(
        pl.col("a").cast(pl.Array(pl.Int32, 2))
    )
    assert pl.concat([a_df, b_df]).to_dict(as_series=False) == {
        "a": [[0, 1], [1, 0], [1, 1], [0, 0]]
    }


def test_array_equal_and_not_equal() -> None:
    left = pl.Series([[1, 2], [3, 5]], dtype=pl.Array(pl.Int64, 2))
    right = pl.Series([[1, 2], [3, 1]], dtype=pl.Array(pl.Int64, 2))
    assert_series_equal(left == right, pl.Series([True, False]))
    assert_series_equal(left.eq_missing(right), pl.Series([True, False]))
    assert_series_equal(left != right, pl.Series([False, True]))
    assert_series_equal(left.ne_missing(right), pl.Series([False, True]))

    left = pl.Series([[1, None], [3, None]], dtype=pl.Array(pl.Int64, 2))
    right = pl.Series([[1, None], [3, 4]], dtype=pl.Array(pl.Int64, 2))
    assert_series_equal(left == right, pl.Series([True, False]))
    assert_series_equal(left.eq_missing(right), pl.Series([True, False]))
    assert_series_equal(left != right, pl.Series([False, True]))
    assert_series_equal(left.ne_missing(right), pl.Series([False, True]))

    # TODO: test eq_missing with nulled arrays, rather than null elements.


def test_array_list_supertype() -> None:
    s1 = pl.Series([[1, 2], [3, 4]], dtype=pl.Array(pl.Int64, 2))
    s2 = pl.Series([[1.0, 2.0], [3.0, 4.5]], dtype=pl.List(inner=pl.Float64))

    result = s1 == s2

    expected = pl.Series([True, False])
    assert_series_equal(result, expected)


def test_array_in_list() -> None:
    s = pl.Series(
        [[[1, 2], [3, 4]], [[5, 6], [7, 8]]],
        dtype=pl.List(pl.Array(pl.Int8, 2)),
    )
    assert s.dtype == pl.List(pl.Array(pl.Int8, 2))


def test_array_data_type_equality() -> None:
    assert pl.Array(pl.Int64, 2) == pl.Array
    assert pl.Array(pl.Int64, 2) == pl.Array(pl.Int64, 2)
    assert pl.Array(pl.Int64, 2) != pl.Array(pl.Int64, 3)
    assert pl.Array(pl.Int64, 2) != pl.Array(pl.String, 2)
    assert pl.Array(pl.Int64, 2) != pl.List(pl.Int64)

    assert pl.Array(pl.Int64, (4, 2)) == pl.Array
    assert pl.Array(pl.Array(pl.Int64, 2), 4) == pl.Array(pl.Int64, (4, 2))
    assert pl.Array(pl.Int64, (4, 2)) == pl.Array(pl.Int64, (4, 2))
    assert pl.Array(pl.Int64, (4, 2)) != pl.Array(pl.String, (4, 2))
    assert pl.Array(pl.Int64, (4, 2)) != pl.Array(pl.Int64, 4)
    assert pl.Array(pl.Int64, (4,)) != pl.Array(pl.Int64, (4, 2))


@pytest.mark.parametrize(
    ("data", "inner_type"),
    [
        ([[1, 2], None, [3, None], [None, None]], pl.Int64),
        ([[True, False], None, [True, None], [None, None]], pl.Boolean),
        ([[1.0, 2.0], None, [3.0, None], [None, None]], pl.Float32),
        ([["a", "b"], None, ["c", None], [None, None]], pl.String),
        (
            [
                [datetime.datetime(2021, 1, 1), datetime.datetime(2022, 1, 1, 10, 30)],
                None,
                [datetime.datetime(2023, 12, 25), None],
                [None, None],
            ],
            pl.Datetime,
        ),
        (
            [
                [datetime.date(2021, 1, 1), datetime.date(2022, 1, 15)],
                None,
                [datetime.date(2023, 12, 25), None],
                [None, None],
            ],
            pl.Date,
        ),
        (
            [
                [datetime.timedelta(10), datetime.timedelta(1, 22)],
                None,
                [datetime.timedelta(20), None],
                [None, None],
            ],
            pl.Duration,
        ),
        ([[[1, 2], None], None, [[3], None], [None, None]], pl.List(pl.Int32)),
    ],
)
def test_cast_list_to_array(data: Any, inner_type: pl.DataType) -> None:
    s = pl.Series(data, dtype=pl.List(inner_type))
    s = s.cast(pl.Array(inner_type, 2))
    assert s.dtype == pl.Array(inner_type, shape=2)
    assert s.to_list() == data


@pytest.mark.parametrize(
    ("values", "inner", "new_inner", "expected"),
    [
        (
            [datetime.date(2000, 1, 1), None],
            pl.Date,
            pl.Datetime("us"),
            [datetime.datetime(2000, 1, 1), None],
        ),
        (
            [datetime.datetime(2000, 1, 1), None],
            pl.Datetime("us"),
            pl.String,
            ["2000-01-01 00:00:00.000000", None],
        ),
        (
            [Decimal("1.5"), None],
            pl.Decimal(10, 1),
            pl.Decimal(10, 2),
            [Decimal("1.50"), None],
        ),
        (["a", None], pl.String, pl.Categorical, ["a", None]),
        (["a", None], pl.Enum(["b", "a"]), pl.Enum(["a", "b"]), ["a", None]),
    ],
)
def test_cast_list_array_inner_values(
    values: list[Any], inner: pl.DataType, new_inner: pl.DataType, expected: list[Any]
) -> None:
    for dtype, new_dtype in [
        (pl.List(inner), pl.Array(new_inner, 2)),
        (pl.Array(inner, 2), pl.List(new_inner)),
    ]:
        s = pl.Series([values, None], dtype=dtype).cast(new_dtype)
        assert s.dtype == new_dtype
        assert s.to_list() == [expected, None]


def test_cast_array_to_list_invalid_inner() -> None:
    s = pl.Series([[1]], dtype=pl.Array(pl.Int64, 1))
    with pytest.raises(InvalidOperationError, match="to Categorical"):
        s.cast(pl.List(pl.Categorical))


@pytest.fixture
def data_dispersion() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "int": [[1, 2, 3, 4, 5]],
            "float": [[1.0, 2.0, 3.0, 4.0, 5.0]],
            "duration": [[1000, 2000, 3000, 4000, 5000]],
        },
        schema={
            "int": pl.Array(pl.Int64, 5),
            "float": pl.Array(pl.Float64, 5),
            "duration": pl.Array(pl.Duration, 5),
        },
    )


def test_arr_var(data_dispersion: pl.DataFrame) -> None:
    df = data_dispersion

    result = df.select(
        pl.col("int").arr.var().name.suffix("_var"),
        pl.col("float").arr.var().name.suffix("_var"),
    )

    expected = pl.DataFrame(
        [
            pl.Series("int_var", [2.5], dtype=pl.Float64),
            pl.Series("float_var", [2.5], dtype=pl.Float64),
        ]
    )

    assert_frame_equal(result, expected)


def test_arr_std(data_dispersion: pl.DataFrame) -> None:
    df = data_dispersion

    result = df.select(
        pl.col("int").arr.std().name.suffix("_std"),
        pl.col("float").arr.std().name.suffix("_std"),
    )

    expected = pl.DataFrame(
        [
            pl.Series("int_std", [1.5811388300841898], dtype=pl.Float64),
            pl.Series("float_std", [1.5811388300841898], dtype=pl.Float64),
        ]
    )

    assert_frame_equal(result, expected)


def test_arr_sum(data_dispersion: pl.DataFrame) -> None:
    df = data_dispersion

    result = df.select(
        pl.col("int").arr.sum().name.suffix("_sum"),
        pl.col("float").arr.sum().name.suffix("_sum"),
    )

    expected = pl.DataFrame(
        [
            pl.Series("int_sum", [15], dtype=pl.Int64),
            pl.Series("float_sum", [15.0], dtype=pl.Float64),
        ]
    )

    assert_frame_equal(result, expected)


def test_arr_mean(data_dispersion: pl.DataFrame) -> None:
    df = data_dispersion

    result = df.select(
        pl.col("int").arr.mean().name.suffix("_mean"),
        pl.col("float").arr.mean().name.suffix("_mean"),
        pl.col("duration").arr.mean().name.suffix("_mean"),
    )

    expected = pl.DataFrame(
        [
            pl.Series("int_mean", [3.0], dtype=pl.Float64),
            pl.Series("float_mean", [3.0], dtype=pl.Float64),
            pl.Series(
                "duration_mean",
                [timedelta(microseconds=3000)],
                dtype=pl.Duration(time_unit="us"),
            ),
        ]
    )

    assert_frame_equal(result, expected)


def test_arr_median(data_dispersion: pl.DataFrame) -> None:
    df = data_dispersion

    result = df.select(
        pl.col("int").arr.median().name.suffix("_median"),
        pl.col("float").arr.median().name.suffix("_median"),
        pl.col("duration").arr.median().name.suffix("_median"),
    )

    expected = pl.DataFrame(
        [
            pl.Series("int_median", [3.0], dtype=pl.Float64),
            pl.Series("float_median", [3.0], dtype=pl.Float64),
            pl.Series(
                "duration_median",
                [timedelta(microseconds=3000)],
                dtype=pl.Duration(time_unit="us"),
            ),
        ]
    )

    assert_frame_equal(result, expected)


def test_array_repeat() -> None:
    dtype = pl.Array(pl.UInt8, shape=1)
    s = pl.repeat([42], n=3, dtype=dtype, eager=True)
    expected = pl.Series("literal", [[42], [42], [42]], dtype=dtype)
    assert s.dtype == dtype
    assert_series_equal(s, expected)


def test_create_nested_array() -> None:
    data = [[[1, 2], [3]], [[], [4, None]], None]
    s1 = pl.Series(data, dtype=pl.Array(pl.List(pl.Int64), 2))
    assert s1.to_list() == data
    data = [[[1, 2], [3, None]], [[None, None], [4, None]], None]
    s2 = pl.Series(
        [[[1, 2], [3, None]], [[None, None], [4, None]], None],
        dtype=pl.Array(pl.Array(pl.Int64, 2), 2),
    )
    assert s2.to_list() == data


def test_recursive_array_dtype() -> None:
    assert str(pl.Array(pl.Int64, (2, 3))) == "Array(Int64, shape=(2, 3))"
    assert str(pl.Array(pl.Int64, 3)) == "Array(Int64, shape=(3,))"
    dtype = pl.Array(pl.Int64, 3)
    s = pl.Series(np.arange(6).reshape((2, 3)), dtype=dtype)
    assert s.dtype == dtype
    assert s.len() == 2
    dtype = pl.Array(pl.List(pl.Array(pl.Int8, (2, 2))), 2)
    s = pl.Series(dtype=dtype)
    assert s.dtype == dtype
    assert str(s) == "shape: (0,)\nSeries: '' [array[list[array[i8, (2, 2)]], 2]]\n[\n]"


def test_ndarray_construction() -> None:
    a = np.arange(16, dtype=np.int64).reshape((2, 4, -1))
    s = pl.Series(a)
    assert s.dtype == pl.Array(pl.Int64, (4, 2))
    assert (s.to_numpy() == a).all()


def test_array_width_removed() -> None:
    with pytest.raises(ArgumentRemovedError, match=re.escape("use `shape` instead.")):
        dtype = pl.Array(pl.Int8, width=2)  # type: ignore[call-arg]

    dtype = pl.Array(pl.Int8, shape=2)
    with pytest.raises(AttributeRemovedError, match=re.escape("use `size` instead.")):
        assert dtype.width == 2  # type: ignore[attr-defined]


def test_array_inner_recursive() -> None:
    shape = (2, 3, 4, 5)
    dtype = pl.Array(int, shape=shape)
    for dim in shape:
        assert dtype.size == dim
        dtype = dtype.inner  # type: ignore[assignment]


def test_array_inner_recursive_python_dtype() -> None:
    dtype = pl.Array(int, shape=(2, 3))
    assert dtype.inner.inner == pl.Int64  # type: ignore[union-attr]


def test_array_missing_shape() -> None:
    with pytest.raises(TypeError):
        pl.Array(pl.Int8)


def test_array_invalid_shape_type() -> None:
    with pytest.raises(TypeError, match="invalid input for shape"):
        pl.Array(pl.Int8, shape=("x",))  # type: ignore[arg-type]


def test_array_invalid_physical_type_18920() -> None:
    s1 = pl.Series("x", [[1000, 2000]], pl.List(pl.Datetime))
    s2 = pl.Series("x", [None], pl.List(pl.Datetime))

    df1 = s1.to_frame().with_columns(pl.col.x.list.to_array(2))
    df2 = s2.to_frame().with_columns(pl.col.x.list.to_array(2))

    df = pl.concat([df1, df2])

    expected_s = pl.Series("x", [[1000, 2000], None], pl.List(pl.Datetime))

    expected = expected_s.to_frame().with_columns(pl.col.x.list.to_array(2))
    assert_frame_equal(df, expected)


@pytest.mark.may_fail_cloud  # reason: zero-width array
@pytest.mark.parametrize(
    "fn",
    [
        "__add__",
        "__sub__",
        "__mul__",
        "__truediv__",
        "__mod__",
        "__eq__",
        "__ne__",
    ],
)
def test_zero_width_array(fn: str) -> None:
    series_f = getattr(pl.Series, fn)
    expr_f = getattr(pl.Expr, fn)

    values: Sequence[Sequence[list[list[Any] | None]]] = [
        [
            [[]],
            [None],
        ],
        [
            [[], []],
            [None, []],
            [[], None],
            [None, None],
        ],
    ]

    for vs in values:
        for lhs in vs:
            for rhs in vs:
                a = pl.Series("a", lhs, pl.Array(pl.Int8, 0))
                b = pl.Series("b", rhs, pl.Array(pl.Int8, 0))

                series_f(a, b)

                df = pl.concat([a.to_frame(), b.to_frame()], how="horizontal")
                df.select(c=expr_f(pl.col.a, pl.col.b))


def test_sort() -> None:
    def tc(a: list[Any], b: list[Any], w: int) -> None:
        a_s = pl.Series("l", a, pl.Array(pl.Int64, w))
        b_s = pl.Series("l", b, pl.Array(pl.Int64, w))

        assert_series_equal(a_s.sort(), b_s)

    tc([], [], 1)
    tc([[1]], [[1]], 1)
    tc([[2], [1]], [[1], [2]], 1)
    tc([[2, 1]], [[2, 1]], 2)
    tc([[2, 1], [1, 2]], [[1, 2], [2, 1]], 2)


def test_array_sum_with_nulls() -> None:
    for dt_in, dt_out in [
        (pl.Int8, pl.Int64),
        (pl.Int16, pl.Int64),
        (pl.Int32, pl.Int32),
        (pl.Int64, pl.Int64),
        (pl.Int128, pl.Int128),
        (pl.UInt8, pl.Int64),
        (pl.UInt16, pl.Int64),
        (pl.UInt32, pl.UInt32),
        (pl.UInt64, pl.UInt64),
        (pl.Float16, pl.Float16),
        (pl.Float32, pl.Float32),
        (pl.Float64, pl.Float64),
    ]:
        s = pl.Series("a", [[1, 2, 3], None, [4, None, 6]], pl.Array(dt_in, 3))
        result = s.arr.sum()
        expected = pl.Series("a", [6, None, 10], dt_out)
        assert_series_equal(result, expected)
