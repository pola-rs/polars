from __future__ import annotations

import datetime
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pytest

import polars as pl
import polars.selectors as cs
from polars.exceptions import InvalidOperationError, OutOfBoundsError, ShapeError
from polars.testing import assert_frame_equal, assert_series_equal
from tests.unit.conftest import INTEGER_DTYPES

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import EngineType, PolarsDataType
    from tests.conftest import PlMonkeyPatch


def test_arr_min_max() -> None:
    s = pl.Series("a", [[1, 2], [4, 3]], dtype=pl.Array(pl.Int64, 2))
    assert s.arr.max().to_list() == [2, 4]
    assert s.arr.min().to_list() == [1, 3]

    s_with_null = pl.Series("a", [[None, 2], None, [3, 4]], dtype=pl.Array(pl.Int64, 2))
    assert s_with_null.arr.max().to_list() == [2, None, 4]
    assert s_with_null.arr.min().to_list() == [2, None, 3]


def test_arr_mean_median_var_std() -> None:
    s = pl.Series("a", [[1, 2], [4, 3]], dtype=pl.Array(pl.Int64, 2))
    assert s.arr.mean().to_list() == [1.5, 3.5]
    assert s.arr.median().to_list() == [1.5, 3.5]
    assert s.arr.var().to_list() == [0.5, 0.5]
    assert round(s.arr.std().to_list()[0], 5) == 0.70711

    s_with_null = pl.Series("a", [[3, 4], None, [None, 2]], dtype=pl.Array(pl.Int64, 2))
    assert s_with_null.arr.mean().to_list() == [3.5, None, 2.0]
    assert s_with_null.arr.median().to_list() == [3.5, None, 2.0]
    assert s_with_null.arr.var().to_list() == [0.5, None, None]
    assert round(s_with_null.arr.std().to_list()[0], 5) == 0.70711


def test_array_min_max_dtype_12123() -> None:
    df = pl.LazyFrame(
        [pl.Series("a", [[1.0, 3.0], [2.0, 5.0]]), pl.Series("b", [1.0, 2.0])],
        schema_overrides={
            "a": pl.Array(pl.Float64, 2),
        },
    )

    df = df.with_columns(
        max=pl.col("a").arr.max().alias("max"),
        min=pl.col("a").arr.min().alias("min"),
    )

    assert df.collect_schema() == {
        "a": pl.Array(pl.Float64, 2),
        "b": pl.Float64,
        "max": pl.Float64,
        "min": pl.Float64,
    }

    out = df.select(pl.col("max") * pl.col("b"), pl.col("min") * pl.col("b")).collect()

    assert_frame_equal(out, pl.DataFrame({"max": [3.0, 10.0], "min": [1.0, 4.0]}))


@pytest.mark.parametrize(
    ("data", "expected_sum", "dtype"),
    [
        ([[1, 2], [4, 3]], [3, 7], pl.Int64),
        ([[1, None], [None, 3], [None, None]], [1, 3, 0], pl.Int64),
        ([[1.0, 2.0], [4.0, 3.0]], [3.0, 7.0], pl.Float32),
        ([[1.0, None], [None, 3.0], [None, None]], [1.0, 3.0, 0], pl.Float32),
        ([[True, False], [True, True], [False, False]], [1, 2, 0], pl.Boolean),
        ([[True, None], [None, False], [None, None]], [1, 0, 0], pl.Boolean),
    ],
)
def test_arr_sum(
    data: list[list[Any]], expected_sum: list[Any], dtype: pl.DataType
) -> None:
    s = pl.Series("a", data, dtype=pl.Array(dtype, 2))
    assert s.arr.sum().to_list() == expected_sum


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_arr_dot(dtype: pl.DataType) -> None:
    df = pl.DataFrame(
        {
            "a": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            "b": [[7.0, 8.0, 9.0], [1.0, 2.0, 3.0]],
        },
        schema={
            "a": pl.Array(dtype, 3),
            "b": pl.Array(dtype, 3),
        },
    )

    result = df.select(pl.col("a").arr.dot("b")).to_series()
    expected = pl.Series("a", [50.0, 32.0], dtype=dtype)
    assert_series_equal(result, expected)


def test_arr_dot_broadcast_and_chunks() -> None:
    lhs = pl.concat(
        [
            pl.Series("a", [[1.0, 2.0]], dtype=pl.Array(pl.Float32, 2)),
            pl.Series("a", [[3.0, 4.0]], dtype=pl.Array(pl.Float32, 2)),
        ],
        rechunk=False,
    )
    rhs = pl.Series("b", [[10.0, 20.0]], dtype=pl.Array(pl.Float32, 2))

    assert lhs.n_chunks() == 2
    expected = pl.Series("a", [50.0, 110.0], dtype=pl.Float32)
    assert_series_equal(lhs.arr.dot(rhs), expected)
    assert_series_equal(rhs.arr.dot(lhs).rename("a"), expected)

    null_query = pl.Series("b", [None], dtype=pl.Array(pl.Float32, 2))
    assert_series_equal(
        lhs.arr.dot(null_query),
        pl.Series("a", [None, None], dtype=pl.Float32),
    )

    empty = pl.Series("a", [], dtype=pl.Array(pl.Float32, 2))
    assert_series_equal(empty.arr.dot(rhs), pl.Series("a", [], dtype=pl.Float32))


def test_arr_dot_expr_broadcast() -> None:
    df = pl.DataFrame(
        {"embedding": [[1.0, 2.0], [3.0, 4.0]]},
        schema={"embedding": pl.Array(pl.Float32, 2)},
    )
    query = pl.lit([10.0, 20.0], dtype=pl.Array(pl.Float32, 2))

    result = df.select(score=pl.col("embedding").arr.dot(query))
    expected = pl.DataFrame({"score": [50.0, 110.0]}, schema={"score": pl.Float32})
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("query", "expected_dtype"),
    [
        pytest.param([10.0, 20.0], pl.Float64, id="list"),
        pytest.param(
            pl.Series(
                "query",
                [[10.0, 20.0]],
                dtype=pl.Array(pl.Float32, 2),
            ),
            pl.Float32,
            id="one-row-series",
        ),
    ],
)
def test_arr_dot_query_vector_streaming(
    query: Any,
    expected_dtype: pl.DataType,
) -> None:
    df = pl.DataFrame(
        {"embedding": [[1.0, 2.0], [3.0, 4.0]]},
        schema={"embedding": pl.Array(pl.Float32, 2)},
    )
    q = df.lazy().select(score=pl.col("embedding").arr.dot(query))
    expected = pl.DataFrame(
        {"score": [50.0, 110.0]},
        schema={"score": expected_dtype},
    )

    assert_frame_equal(q.collect(engine="streaming"), expected)
    physical_plan = q.show_graph(
        engine="streaming",
        plan_stage="physical",
        raw_output=True,
    )
    assert "columnar-function" not in physical_plan


def test_arr_dot_query_vector() -> None:
    embedding = pl.Series(
        "embedding",
        [[1.0, 2.0], [3.0, 4.0]],
        dtype=pl.Array(pl.Float32, 2),
    )
    expected = pl.Series("embedding", [50.0, 110.0], dtype=pl.Float64)

    for query in (
        [10.0, 20.0],
        np.array([10.0, 20.0]),
    ):
        assert_series_equal(embedding.arr.dot(query), expected)


def test_arr_dot_query_vector_expansion() -> None:
    df = pl.DataFrame(
        {
            "f32": [[1.0, 2.0], [3.0, 4.0]],
            "f64": [[5.0, 6.0], [7.0, 8.0]],
            "other": [1, 2],
        },
        schema={
            "f32": pl.Array(pl.Float32, 2),
            "f64": pl.Array(pl.Float64, 2),
            "other": pl.Int64,
        },
    )
    queries: list[tuple[Any, pl.DataFrame]] = [
        (
            [10.0, 20.0],
            pl.DataFrame(
                {"f32": [50.0, 110.0], "f64": [170.0, 230.0]},
                schema={"f32": pl.Float64, "f64": pl.Float64},
            ),
        ),
        (
            np.array([10.0, 20.0], dtype=np.float32),
            pl.DataFrame(
                {"f32": [50.0, 110.0], "f64": [170.0, 230.0]},
                schema={"f32": pl.Float32, "f64": pl.Float64},
            ),
        ),
    ]

    for columns in (pl.col("f32", "f64"), cs.by_dtype(pl.Array)):
        for query, expected in queries:
            result = df.lazy().select(columns.arr.dot(query)).collect()
            assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("lhs_dtype", "rhs_dtype", "expected_dtype"),
    [
        pytest.param(pl.Float32, pl.Float64, pl.Float64, id="f32-f64"),
        pytest.param(pl.Int32, pl.Float32, pl.Float64, id="i32-f32"),
        pytest.param(pl.Int8, pl.Int16, pl.Int64, id="i8-i16"),
        pytest.param(pl.UInt64, pl.Int64, pl.Int128, id="u64-i64"),
    ],
)
def test_arr_dot_dtype_coercion(
    lhs_dtype: pl.DataType,
    rhs_dtype: pl.DataType,
    expected_dtype: pl.DataType,
) -> None:
    df = pl.DataFrame(
        {
            "lhs": [[1, 2], [3, 4]],
            "rhs": [[10, 20], [30, 40]],
        },
        schema={
            "lhs": pl.Array(lhs_dtype, 2),
            "rhs": pl.Array(rhs_dtype, 2),
        },
    )
    expected = pl.Series("lhs", [50, 250], dtype=expected_dtype)
    assert_series_equal(df.select(pl.col("lhs").arr.dot("rhs")).to_series(), expected)
    assert_series_equal(
        df.select(pl.col("rhs").arr.dot("lhs")).to_series(),
        expected.rename("rhs"),
    )


def test_arr_dot_query_vector_must_be_one_dimensional() -> None:
    embedding = pl.Series(
        "embedding",
        [[1.0, 2.0]],
        dtype=pl.Array(pl.Float32, 2),
    )

    with pytest.raises(ValueError, match="query vector must be one-dimensional"):
        embedding.arr.dot(np.array([[1.0, 2.0]]))

    with pytest.raises(pl.exceptions.ShapeError, match="equal array widths"):
        embedding.arr.dot([1.0, 2.0, 3.0])


def test_arr_dot_sliced_inputs() -> None:
    lhs = pl.Series(
        "a",
        [[0.0, 0.0], [1.0, 2.0], [3.0, 4.0]],
        dtype=pl.Array(pl.Float64, 2),
    ).slice(1, 2)
    rhs = pl.Series(
        "b",
        [[0.0, 0.0], [10.0, 20.0]],
        dtype=pl.Array(pl.Float64, 2),
    ).slice(1, 1)

    expected = pl.Series("a", [50.0, 110.0], dtype=pl.Float64)
    assert_series_equal(lhs.arr.dot(rhs), expected)


def test_arr_dot_nulls() -> None:
    lhs = pl.Series(
        "a",
        [[1.0, None, 3.0], None, [None, 2.0, None]],
        dtype=pl.Array(pl.Float64, 3),
    )
    rhs = pl.Series(
        "b",
        [[4.0, 5.0, None], [1.0, 1.0, 1.0], [3.0, None, 4.0]],
        dtype=pl.Array(pl.Float64, 3),
    )

    result = lhs.arr.dot(rhs)
    expected = pl.Series("a", [4.0, None, 0.0], dtype=pl.Float64)
    assert_series_equal(result, expected)

    zero_width = pl.Series("a", [[], None], dtype=pl.Array(pl.Float64, 0))
    assert_series_equal(
        zero_width.arr.dot(zero_width),
        pl.Series("a", [0.0, None], dtype=pl.Float64),
    )


def test_arr_dot_inner_nulls_without_outer_validity() -> None:
    lhs = pl.Series(
        "a",
        [[1.0, None, 3.0], [None, 2.0, None]],
        dtype=pl.Array(pl.Float64, 3),
    )
    rhs = pl.Series(
        "b",
        [[4.0, 5.0, None], [3.0, None, 4.0]],
        dtype=pl.Array(pl.Float64, 3),
    )

    assert_series_equal(
        lhs.arr.dot(rhs),
        pl.Series("a", [4.0, 0.0], dtype=pl.Float64),
    )

    query = pl.Series(
        "b",
        [[4.0, None, 6.0]],
        dtype=pl.Array(pl.Float64, 3),
    )
    expected = pl.Series("a", [22.0, 0.0], dtype=pl.Float64)
    assert_series_equal(lhs.arr.dot(query), expected)
    assert_series_equal(query.arr.dot(lhs), expected.rename("b"))


def test_arr_dot_zero_width_without_outer_validity() -> None:
    zero_width = pl.Series("a", [[], []], dtype=pl.Array(pl.Float64, 0))
    assert_series_equal(
        zero_width.arr.dot(zero_width),
        pl.Series("a", [0.0, 0.0], dtype=pl.Float64),
    )


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_arr_dot_special_floating_values(dtype: pl.DataType) -> None:
    lhs = pl.Series(
        "a",
        [
            [float("nan"), 1.0, 2.0],
            [float("inf"), 1.0, 2.0],
            [-float("inf"), 1.0, 2.0],
            [float("inf"), 1.0, 2.0],
            [float("inf"), -float("inf"), 1.0],
            [1e20, 1.0, -1e20],
        ],
        dtype=pl.Array(dtype, 3),
    )
    rhs = pl.Series(
        "b",
        [
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ],
        dtype=pl.Array(dtype, 3),
    )
    expected = pl.Series(
        "a",
        [
            float("nan"),
            float("inf"),
            -float("inf"),
            float("nan"),
            float("nan"),
            0.0,
        ],
        dtype=dtype,
    )

    result = lhs.arr.dot(rhs)
    assert_series_equal(result, expected)

    fragmented_lhs = pl.concat([lhs.slice(0, 2), lhs.slice(2)], rechunk=False)
    fragmented_rhs = pl.concat([rhs.slice(0, 4), rhs.slice(4)], rechunk=False)
    assert fragmented_lhs.n_chunks() == 2
    assert fragmented_rhs.n_chunks() == 2
    assert_series_equal(fragmented_lhs.arr.dot(fragmented_rhs), expected)


@pytest.mark.parametrize(
    ("dtype", "rel_tol", "abs_tol", "with_inner_nulls"),
    [
        (pl.Float32, 1e-5, 1e-5, False),
        (pl.Float32, 1e-5, 1e-5, True),
        (pl.Float64, 1e-12, 1e-12, False),
        (pl.Float64, 1e-12, 1e-12, True),
    ],
)
def test_arr_dot_wide(
    dtype: pl.DataType,
    rel_tol: float,
    abs_tol: float,
    with_inner_nulls: bool,
) -> None:
    width = 768
    lhs_values = [
        None
        if with_inner_nulls and index % 37 == 0
        else (
            (-1.0 if index % 2 else 1.0)
            * 10.0 ** ((index % 21) - 10)
            * (1.0 + (index % 23) / 29.0)
        )
        for index in range(width)
    ]
    rhs_values = [
        None
        if with_inner_nulls and index % 41 == 0
        else (index % 17 + 1) / 19.0 / 10.0 ** ((index % 21) - 10)
        for index in range(width)
    ]
    lhs = pl.Series("a", [lhs_values], dtype=pl.Array(dtype, width))
    rhs = pl.Series("b", [rhs_values], dtype=pl.Array(dtype, width))

    result = lhs.arr.dot(rhs)
    composed = (lhs * rhs).arr.sum()
    assert_series_equal(
        result,
        composed,
        check_exact=False,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
    )


@pytest.mark.parametrize("dtype", INTEGER_DTYPES)
def test_arr_dot_integer_dtype(dtype: pl.DataType) -> None:
    lhs = pl.Series(
        "a",
        [[1, None], [None, None], [3, 4]],
        dtype=pl.Array(dtype, 2),
    )
    rhs = pl.Series(
        "b",
        [[10, 20], [30, 40], [50, 60]],
        dtype=pl.Array(dtype, 2),
    )
    assert_series_equal(lhs.arr.dot(rhs), (lhs * rhs).arr.sum())

    empty = pl.Series("a", [], dtype=pl.Array(dtype, 2))
    assert_series_equal(empty.arr.dot(empty), (empty * empty).arr.sum())


def test_arr_dot_integer_overflow() -> None:
    df = pl.DataFrame(
        {
            "lhs": [[100, 100]],
            "rhs": [[2, 2]],
        },
        schema={
            "lhs": pl.Array(pl.Int8, 2),
            "rhs": pl.Array(pl.Int8, 2),
        },
    )
    q = df.lazy().select(pl.col("lhs").arr.dot("rhs"))

    assert q.collect_schema() == {"lhs": pl.Int64}
    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"lhs": [-112]}, schema={"lhs": pl.Int64}),
    )

    wide_dtype = pl.Array(pl.Int64, 2)
    assert (
        df.select(
            pl.col("lhs").cast(wide_dtype).arr.dot(pl.col("rhs").cast(wide_dtype))
        ).item()
        == 400
    )


def test_arr_dot_integer_query_vector_coercion() -> None:
    lhs = pl.Series("lhs", [[100, 100]], dtype=pl.Array(pl.Int8, 2))

    assert_series_equal(
        lhs.arr.dot([2, 2]),
        pl.Series("lhs", [400], dtype=pl.Int64),
    )


@pytest.mark.parametrize(
    ("dtype", "maximum", "expected"),
    [
        (pl.Int32, 2**31 - 1, -(2**31)),
        (pl.UInt32, 2**32 - 1, 0),
    ],
)
def test_arr_dot_integer_accumulation_overflow(
    dtype: pl.DataType,
    maximum: int,
    expected: int,
) -> None:
    lhs = pl.Series("lhs", [[maximum, 1]], dtype=pl.Array(dtype, 2))
    rhs = pl.Series("rhs", [[1, 1]], dtype=pl.Array(dtype, 2))

    assert_series_equal(
        lhs.arr.dot(rhs),
        pl.Series("lhs", [expected], dtype=dtype),
    )


@pytest.mark.parametrize("dtype", [pl.Boolean, pl.Float16, pl.Decimal(10, 2)])
def test_arr_dot_unsupported_inner_dtype(dtype: pl.DataType) -> None:
    lf = pl.LazyFrame(schema={"a": pl.Array(dtype, 2)})

    with pytest.raises(
        InvalidOperationError,
        match=r"arr\.dot does not support input dtypes",
    ):
        lf.select(pl.col("a").arr.dot("a")).collect_schema()


def test_arr_dot_non_array_operand() -> None:
    lhs = pl.Series("a", [[1.0, 2.0]], dtype=pl.Array(pl.Float64, 2))
    with pytest.raises(InvalidOperationError, match="expects Array inputs"):
        lhs.to_frame().select(pl.col("a").arr.dot(pl.lit([1.0, 2.0])))


def test_arr_dot_shape_errors() -> None:
    lhs = pl.Series("a", [[1.0, 2.0]], dtype=pl.Array(pl.Float64, 2))
    different_width = pl.Series("b", [[1.0, 2.0, 3.0]], dtype=pl.Array(pl.Float64, 3))
    with pytest.raises(pl.exceptions.ShapeError, match="equal array widths"):
        lhs.arr.dot(different_width)

    different_rows = pl.Series(
        "b",
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
        dtype=pl.Array(pl.Float64, 2),
    )
    two_rows = pl.concat([lhs, lhs])
    with pytest.raises(
        pl.exceptions.ShapeError,
        match=r"(equal row counts)|(zip node received non-equal length inputs)",
    ):
        two_rows.arr.dot(different_rows)


@pytest.mark.may_fail_cloud
def test_array_lengths_zwa() -> None:
    assert pl.Series("a", [[], []], pl.Array(pl.Null, 0)).arr.len().to_list() == [0, 0]
    assert pl.Series("a", [None, []], pl.Array(pl.Null, 0)).arr.len().to_list() == [
        None,
        0,
    ]
    assert pl.Series("a", [None], pl.Array(pl.Null, 0)).arr.len().to_list() == [None]

    assert pl.Series("a", [], pl.Array(pl.Null, 0)).arr.len().to_list() == []


def test_array_lengths() -> None:
    df = pl.DataFrame(
        [
            pl.Series("a", [[1, 2, 3]], dtype=pl.Array(pl.Int64, 3)),
            pl.Series("b", [[4, 5]], dtype=pl.Array(pl.Int64, 2)),
        ]
    )
    out = df.select(pl.col("a").arr.len(), pl.col("b").arr.len())
    expected_df = pl.DataFrame(
        {"a": [3], "b": [2]},
        schema={"a": pl.get_index_type(), "b": pl.get_index_type()},
    )
    assert_frame_equal(out, expected_df)

    assert pl.Series("a", [], pl.Array(pl.Null, 1)).arr.len().to_list() == []
    assert pl.Series(
        "a", [[1, 2, 3], None, [7, 8, 9]], pl.Array(pl.get_index_type(), 3)
    ).arr.len().to_list() == [3, None, 3]


@pytest.mark.parametrize(
    ("as_array"),
    [True, False],
)
def test_arr_slice(as_array: bool) -> None:
    df = pl.DataFrame(
        {
            "arr": [[1, 2, 3], [10, 2, 1]],
        },
        schema={"arr": pl.Array(pl.Int64, 3)},
    )

    assert df.select([pl.col("arr").arr.slice(0, 1, as_array=as_array)]).to_dict(
        as_series=False
    ) == {"arr": [[1], [10]]}
    assert df.select([pl.col("arr").arr.slice(1, 1, as_array=as_array)]).to_dict(
        as_series=False
    ) == {"arr": [[2], [2]]}
    assert df.select([pl.col("arr").arr.slice(-1, 1, as_array=as_array)]).to_dict(
        as_series=False
    ) == {"arr": [[3], [1]]}
    assert df.select([pl.col("arr").arr.slice(-2, 1, as_array=as_array)]).to_dict(
        as_series=False
    ) == {"arr": [[2], [2]]}
    assert df.select([pl.col("arr").arr.slice(-2, 2, as_array=as_array)]).to_dict(
        as_series=False
    ) == {"arr": [[2, 3], [2, 1]]}
    return


@pytest.mark.parametrize(
    ("as_array"),
    [True, False],
)
def test_arr_slice_on_series(as_array: bool) -> None:
    vals = [[1, 2, 3, 4], [10, 2, 1, 2]]
    s = pl.Series("a", vals, dtype=pl.Array(pl.Int64, 4))
    assert s.arr.head(2, as_array=as_array).to_list() == [[1, 2], [10, 2]]
    assert s.arr.tail(2, as_array=as_array).to_list() == [[3, 4], [1, 2]]
    assert s.arr.tail(10, as_array=as_array).to_list() == vals
    assert s.arr.head(10, as_array=as_array).to_list() == vals
    assert s.arr.slice(1, 2, as_array=as_array).to_list() == [[2, 3], [2, 1]]
    assert s.arr.slice(-5, 2, as_array=as_array).to_list() == [[1], [10]]
    # TODO: there is a bug in list.slice that does not allow negative values for head
    if as_array:
        assert s.arr.tail(-1, as_array=as_array).to_list() == [[2, 3, 4], [2, 1, 2]]
        assert s.arr.tail(-2, as_array=as_array).to_list() == [[3, 4], [1, 2]]
        assert s.arr.tail(-3, as_array=as_array).to_list() == [[4], [2]]
        assert s.arr.head(-1, as_array=as_array).to_list() == [[1, 2, 3], [10, 2, 1]]
        assert s.arr.head(-2, as_array=as_array).to_list() == [[1, 2], [10, 2]]
        assert s.arr.head(-3, as_array=as_array).to_list() == [[1], [10]]


def test_arr_unique() -> None:
    df = pl.DataFrame(
        {"a": pl.Series("a", [[1, 1], [4, 3]], dtype=pl.Array(pl.Int64, 2))}
    )

    out = df.select(pl.col("a").arr.unique(maintain_order=True))
    expected = pl.DataFrame({"a": [[1], [4, 3]]})
    assert_frame_equal(out, expected)


def test_array_any_all() -> None:
    s = pl.Series(
        [[True, True], [False, True], [False, False], [None, None], None],
        dtype=pl.Array(pl.Boolean, 2),
    )

    expected_any = pl.Series([True, True, False, False, None])
    assert_series_equal(s.arr.any(), expected_any)

    expected_all = pl.Series([True, False, False, True, None])
    assert_series_equal(s.arr.all(), expected_all)


def test_array_sort() -> None:
    s = pl.Series([[2, None, 1], [1, 3, 2]], dtype=pl.Array(pl.UInt32, 3))

    desc = s.arr.sort(descending=True)
    expected = pl.Series([[None, 2, 1], [3, 2, 1]], dtype=pl.Array(pl.UInt32, 3))
    assert_series_equal(desc, expected)

    asc = s.arr.sort(descending=False)
    expected = pl.Series([[None, 1, 2], [1, 2, 3]], dtype=pl.Array(pl.UInt32, 3))
    assert_series_equal(asc, expected)

    # test nulls_last
    s = pl.Series([[None, 1, 2], [-1, None, 9]], dtype=pl.Array(pl.Int8, 3))
    assert_series_equal(
        s.arr.sort(nulls_last=True),
        pl.Series([[1, 2, None], [-1, 9, None]], dtype=pl.Array(pl.Int8, 3)),
    )
    assert_series_equal(
        s.arr.sort(nulls_last=False),
        pl.Series([[None, 1, 2], [None, -1, 9]], dtype=pl.Array(pl.Int8, 3)),
    )


def test_array_reverse() -> None:
    s = pl.Series([[2, None, 1], [1, None, 2]], dtype=pl.Array(pl.UInt32, 3))

    s = s.arr.reverse()
    expected = pl.Series([[1, None, 2], [2, None, 1]], dtype=pl.Array(pl.UInt32, 3))
    assert_series_equal(s, expected)


def test_array_arg_min_max() -> None:
    s = pl.Series("a", [[1, 2, 4], [3, 2, 1]], dtype=pl.Array(pl.UInt32, 3))
    expected = pl.Series("a", [0, 2], dtype=pl.get_index_type())
    assert_series_equal(s.arr.arg_min(), expected)
    expected = pl.Series("a", [2, 0], dtype=pl.get_index_type())
    assert_series_equal(s.arr.arg_max(), expected)


def test_array_get() -> None:
    s = pl.Series(
        "a",
        [[1, 2, 3, 4], [5, 6, None, None], [7, 8, 9, 10]],
        dtype=pl.Array(pl.Int64, 4),
    )

    # Test index literal.
    out = s.arr.get(1, null_on_oob=False)
    expected = pl.Series("a", [2, 6, 8], dtype=pl.Int64)
    assert_series_equal(out, expected)

    # Null index literal.
    out_df = s.to_frame().select(pl.col.a.arr.get(pl.lit(None), null_on_oob=False))
    expected_df = pl.Series("a", [None, None, None], dtype=pl.Int64).to_frame()
    assert_frame_equal(out_df, expected_df)

    # Out-of-bounds index literal.
    with pytest.raises(
        OutOfBoundsError,
        match="get index 100 is out of bounds for array of width 4",
    ):
        s.to_frame().lazy().select(
            pl.first().arr.get(100, null_on_oob=False)
        ).collect_schema()

    # Negative index literal.
    out = s.arr.get(-2, null_on_oob=False)
    expected = pl.Series("a", [3, None, 9], dtype=pl.Int64)
    assert_series_equal(out, expected)

    # Test index expr.
    with pytest.raises(OutOfBoundsError, match="get index is out of bounds"):
        out = s.arr.get(pl.Series([1, -2, 100]), null_on_oob=False)

    out = s.arr.get(pl.Series([1, -2, 0]), null_on_oob=False)
    expected = pl.Series("a", [2, None, 7], dtype=pl.Int64)
    assert_series_equal(out, expected)

    # Test logical type.
    s = pl.Series(
        "a",
        [
            [datetime.date(1999, 1, 1), datetime.date(2000, 1, 1)],
            [datetime.date(2001, 10, 1), None],
            [None, None],
        ],
        dtype=pl.Array(pl.Date, 2),
    )
    with pytest.raises(OutOfBoundsError, match="get index is out of bounds"):
        out = s.arr.get(pl.Series([1, -2, 4]), null_on_oob=False)


def test_array_get_null_on_oob() -> None:
    s = pl.Series(
        "a",
        [[1, 2, 3, 4], [5, 6, None, None], [7, 8, 9, 10]],
        dtype=pl.Array(pl.Int64, 4),
    )

    # Test index literal.
    out = s.arr.get(1, null_on_oob=True)
    expected = pl.Series("a", [2, 6, 8], dtype=pl.Int64)
    assert_series_equal(out, expected)

    # Null index literal.
    out_df = s.to_frame().select(pl.col.a.arr.get(pl.lit(None), null_on_oob=True))
    expected_df = pl.Series("a", [None, None, None], dtype=pl.Int64).to_frame()
    assert_frame_equal(out_df, expected_df)

    # Out-of-bounds index literal.
    out = s.arr.get(100, null_on_oob=True)
    expected = pl.Series("a", [None, None, None], dtype=pl.Int64)
    assert_series_equal(out, expected)

    # Negative index literal.
    out = s.arr.get(-2, null_on_oob=True)
    expected = pl.Series("a", [3, None, 9], dtype=pl.Int64)
    assert_series_equal(out, expected)

    # Test index expr.
    out = s.arr.get(pl.Series([1, -2, 100]), null_on_oob=True)
    expected = pl.Series("a", [2, None, None], dtype=pl.Int64)
    assert_series_equal(out, expected)

    # Test logical type.
    s = pl.Series(
        "a",
        [
            [datetime.date(1999, 1, 1), datetime.date(2000, 1, 1)],
            [datetime.date(2001, 10, 1), None],
            [None, None],
        ],
        dtype=pl.Array(pl.Date, 2),
    )
    out = s.arr.get(pl.Series([1, -2, 4]), null_on_oob=True)
    expected = pl.Series(
        "a",
        [datetime.date(2000, 1, 1), datetime.date(2001, 10, 1), None],
        dtype=pl.Date,
    )
    assert_series_equal(out, expected)


def test_arr_first_last() -> None:
    s = pl.Series(
        "a",
        [[1, 2, 3], [None, 5, 6], [None, None, None]],
        dtype=pl.Array(pl.Int64, 3),
    )

    first = s.arr.first()
    expected_first = pl.Series(
        "a",
        [1, None, None],
        dtype=pl.Int64,
    )
    assert_series_equal(first, expected_first)

    last = s.arr.last()
    expected_last = pl.Series(
        "a",
        [3, 6, None],
        dtype=pl.Int64,
    )
    assert_series_equal(last, expected_last)


@pytest.mark.parametrize(
    ("rows", "stored"),
    [
        ([[1, 2], None, [3, 4]], [9, 9]),
        ([[1.5, 2.5], None, [3.5, 4.5]], [9.0, 9.0]),
        ([["a", "b"], None, ["c", "d"]], ["z", "z"]),
        ([[True, False], None, [False, False]], [True, True]),
        ([[[1], [2]], None, [[3], [4]]], [[9], [9]]),
        ([[{"f": 1}, {"f": 2}], None, [{"f": 3}, {"f": 4}]], [{"f": 9}, {"f": 9}]),
    ],
)
def test_arr_null_rows_ignore_stored_values_30273(
    rows: list[list[Any] | None], stored: list[Any]
) -> None:
    # A null row stores valid values, which must not be read.
    flat = [v for r in rows for v in (stored if r is None else r)]
    mask = pa.array([r is None for r in rows])
    s = pl.Series("a", pa.FixedSizeListArray.from_arrays(pa.array(flat), 2, mask=mask))
    expected = pl.Series("a", rows, dtype=s.dtype)

    ops: list[Callable[[pl.Series], pl.Series]] = [
        lambda s: s.arr.first(),
        lambda s: s.arr.last(),
        lambda s: s.arr.get(1),
        lambda s: s.arr.get(-1, null_on_oob=False),
        lambda s: s.arr.get(pl.Series([i % 2 for i in range(s.len())])),
    ]
    if s.dtype.inner.is_numeric():  # type: ignore[attr-defined]
        ops += [lambda s: s.arr.min(), lambda s: s.arr.max()]
    two_chunks = pl.concat([s, s], rechunk=False).slice(1, 4)
    two_expected = pl.concat([expected, expected]).slice(1, 4)
    for op in ops:
        assert_series_equal(op(s), op(expected))
        assert_series_equal(op(s[1:]), op(expected[1:]))
        assert_series_equal(op(two_chunks), op(two_expected))


def test_arr_get_null_rows_ignore_stored_values_nested_30273() -> None:
    mask = pa.array([False, True, False])
    inner = pa.FixedSizeListArray.from_arrays(pa.array([1, 2, 9, 9, 3, 4]), 2)
    s = pl.Series(pa.FixedSizeListArray.from_arrays(inner, 1, mask=mask))
    assert s.arr.first().to_list() == [[1, 2], None, [3, 4]]

    cats = pa.array(["a", "z", "c"]).dictionary_encode()
    s = pl.Series(pa.FixedSizeListArray.from_arrays(cats, 1, mask=mask))
    assert s.dtype == pl.Array(pl.Categorical, 1)
    assert s.arr.get(0).to_list() == ["a", None, "c"]


def test_arr_first_max_after_null_gather_30273() -> None:
    idx = pl.Series([0, None, 1], dtype=pl.get_index_type())
    s = pl.Series([[1, 2], [3, 4]], dtype=pl.Array(pl.Int64, 2)).gather(idx)
    assert s.arr.first().to_list() == [1, None, 3]
    assert s.arr.max().to_list() == [2, None, 4]


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([datetime.date(2024, 3, 1), datetime.date(2024, 1, 1)], pl.Date),
        (
            [datetime.datetime(2024, 3, 1), datetime.datetime(2024, 1, 1)],
            pl.Datetime("ns"),
        ),
        (
            [datetime.datetime(2024, 3, 1), datetime.datetime(2024, 1, 1)],
            pl.Datetime("us", "Europe/Amsterdam"),
        ),
        ([datetime.timedelta(3), datetime.timedelta(1)], pl.Duration("ms")),
        ([datetime.time(3), datetime.time(1)], pl.Time),
        ([Decimal("1.50"), Decimal("-2.50")], pl.Decimal(10, 2)),
        (["b", "a"], pl.String),
        ([True, False], pl.Boolean),
        (["z", "a"], pl.Enum(["a", "z"])),
    ],
)
def test_arr_min_max_non_numeric_30760(values: list[Any], dtype: pl.DataType) -> None:
    hi, lo = values
    s = pl.Series(
        "a",
        [[hi, lo, None], None, [None, None, None], [lo, hi, lo]],
        dtype=pl.Array(dtype, 3),
    )
    lf = (
        s.to_frame().lazy().select(min=pl.col("a").arr.min(), max=pl.col("a").arr.max())
    )
    expected = pl.DataFrame(
        {"min": [lo, None, None, lo], "max": [hi, None, None, hi]},
        schema={"min": dtype, "max": dtype},
    )
    assert lf.collect_schema() == expected.schema
    assert_frame_equal(lf.collect(), expected)

    as_list = s.cast(pl.List(dtype))
    assert_series_equal(s.arr.min(), as_list.list.min())
    assert_series_equal(s.arr.max(), as_list.list.max())


def test_arr_min_max_categorical_lexical_30760() -> None:
    s = pl.Series("a", [["z", "a", None], None], dtype=pl.Array(pl.Categorical, 3))
    assert s.arr.min().to_list() == ["a", None]
    assert s.arr.max().to_list() == ["z", None]
    assert s.arr.min().dtype == pl.Categorical


def test_arr_min_max_categorical_extension_30760() -> None:
    # An extension type over Categorical must also order lexically
    dtype = pl.Extension(
        name="testing.arr_min_max_categorical_extension", storage=pl.Categorical()
    )
    hi, lo = "arr_ext_30760_z", "arr_ext_30760_a"
    s = (
        pl.Series("a", [hi, lo, None, None, None, None], dtype=pl.Categorical)
        .ext.to(dtype)
        .reshape((2, 3))
    )

    lf = (
        s.to_frame().lazy().select(min=pl.col("a").arr.min(), max=pl.col("a").arr.max())
    )
    assert lf.collect_schema() == pl.Schema({"min": dtype, "max": dtype})
    out = lf.collect()
    assert out.schema == lf.collect_schema()
    assert out["min"].to_list() == [lo, None]
    assert out["max"].to_list() == [hi, None]


@pytest.mark.parametrize(
    ("values", "dtype", "expected", "out_dtype"),
    [
        (
            [datetime.date(2024, 1, 1), datetime.date(2024, 1, 2)],
            pl.Date,
            datetime.datetime(2024, 1, 1, 12),
            pl.Datetime("us"),
        ),
        (
            [datetime.datetime(2024, 1, 1), datetime.datetime(2024, 1, 3)],
            pl.Datetime("ns"),
            datetime.datetime(2024, 1, 2),
            pl.Datetime("ns"),
        ),
        (
            [datetime.time(1), datetime.time(3)],
            pl.Time,
            datetime.time(2),
            pl.Time,
        ),
        (
            [datetime.timedelta(1), datetime.timedelta(3)],
            pl.Duration("ms"),
            datetime.timedelta(2),
            pl.Duration("ms"),
        ),
    ],
)
def test_arr_median_temporal_29475(
    values: list[Any], dtype: pl.DataType, expected: Any, out_dtype: pl.DataType
) -> None:
    s = pl.Series("a", [values, None], dtype=pl.Array(dtype, 2))
    lf = s.to_frame().lazy().select(pl.col("a").arr.median())
    out = lf.collect()
    assert lf.collect_schema()["a"] == out_dtype
    assert out.schema["a"] == out_dtype
    assert out["a"].to_list() == [expected, None]
    assert_series_equal(out["a"], s.cast(pl.List(dtype)).list.median())


@pytest.mark.parametrize(
    ("data", "set", "dtype"),
    [
        ([1, 2], [[1, 2], [3, 4]], pl.Int64),
        ([True, False], [[True, False], [True, True]], pl.Boolean),
        (["a", "b"], [["a", "b"], ["c", "d"]], pl.String),
        ([b"a", b"b"], [[b"a", b"b"], [b"c", b"d"]], pl.Binary),
        (
            [{"a": 1}, {"a": 2}],
            [[{"a": 1}, {"a": 2}], [{"b": 1}, {"a": 3}]],
            pl.Struct([pl.Field("a", pl.Int64)]),
        ),
    ],
)
def test_is_in_array(data: list[Any], set: list[list[Any]], dtype: pl.DataType) -> None:
    df = pl.DataFrame(
        {"a": data, "arr": set},
        schema={"a": dtype, "arr": pl.Array(dtype, 2)},
    )
    out = df.select(is_in=pl.col("a").is_in(pl.col("arr"))).to_series()
    expected = pl.Series("is_in", [True, False])
    assert_series_equal(out, expected)


def test_array_join() -> None:
    df = pl.DataFrame(
        {
            "a": [["ab", "c", "d"], ["e", "f", "g"], [None, None, None], None],
            "separator": ["&", None, "*", "_"],
        },
        schema={
            "a": pl.Array(pl.String, 3),
            "separator": pl.String,
        },
    )
    out = df.select(pl.col("a").arr.join("-"))
    assert out.to_dict(as_series=False) == {"a": ["ab-c-d", "e-f-g", "", None]}
    out = df.select(pl.col("a").arr.join(pl.col("separator")))
    assert out.to_dict(as_series=False) == {"a": ["ab&c&d", None, "", None]}

    # test ignore_nulls argument
    df = pl.DataFrame(
        {
            "a": [
                ["a", None, "b", None],
                None,
                [None, None, None, None],
                ["c", "d", "e", "f"],
            ],
            "separator": ["-", "&", " ", "@"],
        },
        schema={
            "a": pl.Array(pl.String, 4),
            "separator": pl.String,
        },
    )
    # ignore nulls
    out = df.select(pl.col("a").arr.join("-", ignore_nulls=True))
    assert out.to_dict(as_series=False) == {"a": ["a-b", None, "", "c-d-e-f"]}
    out = df.select(pl.col("a").arr.join(pl.col("separator"), ignore_nulls=True))
    assert out.to_dict(as_series=False) == {"a": ["a-b", None, "", "c@d@e@f"]}
    # propagate nulls
    out = df.select(pl.col("a").arr.join("-", ignore_nulls=False))
    assert out.to_dict(as_series=False) == {"a": [None, None, None, "c-d-e-f"]}
    out = df.select(pl.col("a").arr.join(pl.col("separator"), ignore_nulls=False))
    assert out.to_dict(as_series=False) == {"a": [None, None, None, "c@d@e@f"]}


def test_array_explode() -> None:
    df = pl.DataFrame(
        {
            "str": [["a", "b"], ["c", None], None],
            "nested": [[[1, 2], [3]], [[], [4, None]], None],
            "logical": [
                [datetime.date(1998, 1, 1), datetime.date(2000, 10, 1)],
                [datetime.date(2024, 1, 1), None],
                None,
            ],
        },
        schema={
            "str": pl.Array(pl.String, 2),
            "nested": pl.Array(pl.List(pl.Int64), 2),
            "logical": pl.Array(pl.Date, 2),
        },
    )
    out = df.select(pl.all().arr.explode(empty_as_null=True))
    expected = pl.DataFrame(
        {
            "str": ["a", "b", "c", None, None],
            "nested": [[1, 2], [3], [], [4, None], None],
            "logical": [
                datetime.date(1998, 1, 1),
                datetime.date(2000, 10, 1),
                datetime.date(2024, 1, 1),
                None,
                None,
            ],
        }
    )
    assert_frame_equal(out, expected)

    # test no-null fast path
    s = pl.Series(
        [
            [datetime.date(1998, 1, 1), datetime.date(1999, 1, 3)],
            [datetime.date(2000, 1, 1), datetime.date(2023, 10, 1)],
        ],
        dtype=pl.Array(pl.Date, 2),
    )
    out_s = s.arr.explode(empty_as_null=False)
    expected_s = pl.Series(
        [
            datetime.date(1998, 1, 1),
            datetime.date(1999, 1, 3),
            datetime.date(2000, 1, 1),
            datetime.date(2023, 10, 1),
        ],
        dtype=pl.Date,
    )
    assert_series_equal(out_s, expected_s)


@pytest.mark.parametrize(
    ("arr", "data", "expected", "dtype"),
    [
        ([[1, 2], [3, None], None], 1, [1, 0, None], pl.Int64),
        ([[True, False], [True, None], None], True, [1, 1, None], pl.Boolean),
        ([["a", "b"], ["c", None], None], "a", [1, 0, None], pl.String),
        ([[b"a", b"b"], [b"c", None], None], b"a", [1, 0, None], pl.Binary),
    ],
)
def test_array_count_matches(
    arr: list[list[Any] | None], data: Any, expected: list[Any], dtype: pl.DataType
) -> None:
    df = pl.DataFrame({"arr": arr}, schema={"arr": pl.Array(dtype, 2)})
    out = df.select(count_matches=pl.col("arr").arr.count_matches(data))
    assert out.to_dict(as_series=False) == {"count_matches": expected}


def test_array_count_matches_wildcard_expansion() -> None:
    df = pl.DataFrame(
        {"a": [[1, 2]], "b": [[3, 4]]},
        schema={"a": pl.Array(pl.Int64, 2), "b": pl.Array(pl.Int64, 2)},
    )
    assert df.select(pl.all().arr.count_matches(3)).to_dict(as_series=False) == {
        "a": [0],
        "b": [1],
    }


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_arr_count_matches_scalar_element(engine: EngineType) -> None:
    # More rows than threads, so that a streaming morsel holds several rows.
    df = pl.DataFrame(
        {"a": [[1, 2, 1]] * 300, "x": [1] * 300},
        schema={"a": pl.Array(pl.Int64, 3), "x": pl.Int64},
    )
    out = (
        df.lazy()
        .select(pl.col("a").arr.count_matches(pl.col("x").first()))
        .collect(engine=engine)
    )
    assert out.to_series().to_list() == [2] * 300


@pytest.mark.parametrize("height", [1, 3])
def test_arr_count_matches_element_per_row_raises(height: int) -> None:
    df = pl.DataFrame(
        {"a": [[1, 2, 1]] * height, "x": [1] * height},
        schema={"a": pl.Array(pl.Int64, 3), "x": pl.Int64},
    )
    with pytest.raises(ShapeError, match="'element' must be a scalar value"):
        df.select(pl.col("a").arr.count_matches(pl.col("x")))


def test_array_to_struct() -> None:
    df = pl.DataFrame(
        {"a": [[1, 2, 3], [4, 5, None]]}, schema={"a": pl.Array(pl.Int8, 3)}
    )
    assert df.select([pl.col("a").arr.to_struct()]).to_series().to_list() == [
        {"field_0": 1, "field_1": 2, "field_2": 3},
        {"field_0": 4, "field_1": 5, "field_2": None},
    ]

    df = pl.DataFrame(
        {"a": [[1, 2, None], [1, 2, 3]]}, schema={"a": pl.Array(pl.Int8, 3)}
    )
    assert df.select(
        pl.col("a").arr.to_struct(["col_name_0", "col_name_1", "col_name_2"])
    ).to_series().to_list() == [
        {"col_name_0": 1, "col_name_1": 2, "col_name_2": None},
        {"col_name_0": 1, "col_name_1": 2, "col_name_2": 3},
    ]

    assert df.lazy().select(pl.col("a").arr.to_struct()).unnest(
        "a"
    ).sum().collect().columns == ["field_0", "field_1", "field_2"]


def test_array_shift() -> None:
    df = pl.DataFrame(
        {"a": [[1, 2, 3], None, [4, 5, 6], [7, 8, 9]], "n": [None, 1, 1, -2]},
        schema={"a": pl.Array(pl.Int64, 3), "n": pl.Int64},
    )

    out = df.select(
        lit=pl.col("a").arr.shift(1), expr=pl.col("a").arr.shift(pl.col("n"))
    )
    expected = pl.DataFrame(
        {
            "lit": [[None, 1, 2], None, [None, 4, 5], [None, 7, 8]],
            "expr": [None, None, [None, 4, 5], [9, None, None]],
        },
        schema={"lit": pl.Array(pl.Int64, 3), "expr": pl.Array(pl.Int64, 3)},
    )
    assert_frame_equal(out, expected)


def test_array_n_unique() -> None:
    df = pl.DataFrame(
        {
            "a": [[1, 1, 2], [3, 3, 3], [None, None, None], None],
        },
        schema={"a": pl.Array(pl.Int64, 3)},
    )

    out = df.select(n_unique=pl.col("a").arr.n_unique())
    expected = pl.DataFrame(
        {"n_unique": [2, 1, 1, None]}, schema={"n_unique": pl.get_index_type()}
    )
    assert_frame_equal(out, expected)


def test_explode_19049() -> None:
    df = pl.DataFrame({"a": [[1, 2, 3]]}, schema={"a": pl.Array(pl.Int64, 3)})
    result_df = df.select(pl.col.a.arr.explode(empty_as_null=True))
    expected_df = pl.DataFrame({"a": [1, 2, 3]}, schema={"a": pl.Int64})
    assert_frame_equal(result_df, expected_df)

    df = pl.DataFrame({"a": [1, 2, 3]}, schema={"a": pl.Int64})
    with pytest.raises(
        InvalidOperationError,
        match="expected Array datatype for array operation, got: Int64",
    ):
        df.select(pl.col.a.arr.explode(empty_as_null=True))


def test_array_join_unequal_lengths_22018() -> None:
    df = pl.DataFrame(
        [
            pl.Series(
                "a",
                [
                    ["a", "b", "d"],
                    ["ya", "x", "y"],
                    ["ya", "x", "y"],
                ],
                pl.Array(pl.String, 3),
            ),
        ]
    )
    with pytest.raises(pl.exceptions.ShapeError):
        df.select(pl.col.a.arr.join(pl.Series([",", "-"])))


def test_array_shift_unequal_lengths_22018() -> None:
    with pytest.raises(pl.exceptions.ShapeError):
        pl.Series(
            "a",
            [
                ["a", "b", "d"],
                ["a", "b", "d"],
                ["a", "b", "d"],
            ],
            pl.Array(pl.String, 3),
        ).arr.shift(pl.Series([1, 2]))


def test_array_shift_self_broadcast_22124() -> None:
    assert_series_equal(
        pl.Series(
            "a",
            [
                ["a", "b", "d"],
            ],
            pl.Array(pl.String, 3),
        ).arr.shift(pl.Series([1, 2])),
        pl.Series(
            "a",
            [
                [None, "a", "b"],
                [None, None, "a"],
            ],
            pl.Array(pl.String, 3),
        ),
    )


def test_arr_contains() -> None:
    s = pl.Series([[1, 2, None], [None, None, None], None], dtype=pl.Array(pl.Int64, 3))

    assert_series_equal(
        s.arr.contains(None, nulls_equal=False),
        pl.Series([None, None, None], dtype=pl.Boolean),
    )
    assert_series_equal(
        s.arr.contains(None, nulls_equal=True),
        pl.Series([True, True, None], dtype=pl.Boolean),
    )
    assert_series_equal(
        s.arr.contains(1, nulls_equal=False),
        pl.Series([True, False, None], dtype=pl.Boolean),
    )
    assert_series_equal(
        s.arr.contains(1, nulls_equal=True),
        pl.Series([True, False, None], dtype=pl.Boolean),
    )


@pytest.mark.parametrize(
    "expr",
    [
        pl.col("a").arr.contains("z"),
        pl.col("a").arr.dot(
            pl.lit([1.0], dtype=pl.Array(pl.Float64, 1)),
        ),
        pl.col("a").arr.explode(empty_as_null=True),
        pl.col("a").arr.sum(),
        pl.col("a").arr.to_list(),
        pl.col("a").arr.to_struct(),
        pl.col("a").arr.unique(),
        pl.col("a").arr.all(),
        pl.col("a").arr.any(),
        pl.col("a").arr.arg_max(),
        pl.col("a").arr.arg_min(),
        pl.col("a").arr.count_matches("z"),
        pl.col("a").arr.first(),
        pl.col("a").arr.get(0),
        pl.col("a").arr.join(""),
        pl.col("a").arr.last(),
        pl.col("a").arr.len(),
        pl.col("a").arr.max(),
        pl.col("a").arr.mean(),
        pl.col("a").arr.median(),
        pl.col("a").arr.min(),
        pl.col("a").arr.n_unique(),
        pl.col("a").arr.reverse(),
        pl.col("a").arr.shift(1),
        pl.col("a").arr.sort(),
        pl.col("a").arr.std(),
        pl.col("a").arr.var(),
    ],
)
def test_schema_non_array(expr: pl.Expr) -> None:
    lf = pl.LazyFrame({"a": ["a", "b", "c"]})

    with pytest.raises(
        InvalidOperationError,
        match="expected Array datatype for array operation, got: String",
    ):
        lf.select(expr).collect_schema()


def test_array_get_broadcast_26217() -> None:
    df = pl.DataFrame({"idx": [0, 1, 2, 1, 2, 0, 1]})
    out = df.select(pl.lit([42, 13, 37], pl.Array(pl.UInt8, 3)).arr.get(pl.col.idx))
    expected = pl.DataFrame(
        {"literal": [42, 13, 37, 13, 37, 42, 13]}, schema={"literal": pl.UInt8}
    )
    assert_frame_equal(out, expected)

    out = df.select(pl.lit(None, pl.Array(pl.UInt8, 3)).arr.get(pl.col.idx))
    expected = pl.DataFrame({"literal": [None] * 7}, schema={"literal": pl.UInt8})
    assert_frame_equal(out, expected)


@pytest.mark.debug
def test_array_idx_size_limit_eval(capfd: Any, plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    plmonkeypatch.setenv("POLARS_ARRAY_EVAL_IDX_SIZE_LIMIT", "20")
    s = pl.Series([None])
    width = 19
    s = s.new_from_index(0, width)
    assert (
        pl.Series("a", [s, s, s, s], dtype=pl.Array(pl.Null, width))
        .to_frame()
        .select(pl.col("a").arr.eval(pl.element().len() * pl.element()))
        .head(1)
        .item()
        .to_list()
        == [None] * width
    )

    captured = capfd.readouterr().err
    assert "IdxSize limit hit; chunking branch hit" in captured


@pytest.mark.parametrize("dtype", [pl.Int32, pl.Float64, pl.Float32])
@pytest.mark.parametrize("op", ["arg_min", "arg_max"])
def test_array_arg_min_max_flat(dtype: PolarsDataType, op: str) -> None:
    rows: list[list[Any]] = [[3, 1, 2], [5, 5, 0], [2, 9, 9], [7, 0, 0]]
    if dtype.is_float():
        rows += [[float("nan"), 1.0, 2.0], [1.0, float("nan"), 0.5]]
        rows += [[float("nan")] * 3]
    s = pl.Series(rows, dtype=pl.Array(dtype, 3))
    # A row with an inner null takes the per-row path, which is the reference.
    ref = pl.concat([s, pl.Series([[None, 1, 2]], dtype=pl.Array(dtype, 3))])
    expected = getattr(ref.arr, op)()[: s.len()]
    assert_series_equal(getattr(s.arr, op)(), expected)
    assert_series_equal(getattr(s.slice(1, 4).arr, op)(), expected.slice(1, 4))
    chunked = pl.concat([s.slice(0, 3), s.slice(3)], rechunk=False)
    assert_series_equal(getattr(chunked.arr, op)(), expected)


@pytest.mark.parametrize("dtype", [pl.Int8, pl.UInt64, pl.Float64, pl.Float32])
def test_array_mean_flat(dtype: PolarsDataType) -> None:
    rows: list[list[int]] = [[3, 1, 2], [5, 5, 0], [2, 9, 9], [7, 0, 0]]
    s = pl.Series(rows, dtype=pl.Array(dtype, 3))
    # A row with an inner null takes the per-row path, which is the reference.
    ref = pl.concat([s, pl.Series([[None, 1, 2]], dtype=pl.Array(dtype, 3))])
    expected = ref.arr.mean()[: s.len()]
    assert_series_equal(s.arr.mean(), expected)
    assert_series_equal(s.slice(1).arr.mean(), expected.slice(1))
    chunked = pl.concat([s.slice(0, 2), s.slice(2)], rechunk=False)
    assert_series_equal(chunked.arr.mean(), expected)


def test_array_mean_flat_float32_accumulates_in_f64() -> None:
    s = pl.Series([[3e38, 3e38]], dtype=pl.Array(pl.Float32, 2))
    assert s.arr.mean().to_list() == [pytest.approx(3e38, rel=1e-6)]
