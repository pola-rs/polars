from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.exceptions import (
    ComputeError,
    InvalidOperationError,
    SchemaError,
    ShapeError,
)
from polars.testing import assert_frame_equal, assert_series_equal

if TYPE_CHECKING:
    from polars._typing import PolarsIntegerType


def test_int_range() -> None:
    result = pl.int_range(0, 3)
    expected = pl.Series("int_range", [0, 1, 2])
    assert_series_equal(pl.select(int_range=result).to_series(), expected)


def test_int_range_alias() -> None:
    # note: `arange` is an alias for `int_range`
    ldf = pl.LazyFrame({"a": [1, 1, 1]})
    result = ldf.filter(pl.col("a") >= pl.arange(0, 3)).collect()
    expected = pl.DataFrame({"a": [1, 1]})
    assert_frame_equal(result, expected)


def test_int_range_decreasing() -> None:
    assert pl.int_range(10, 1, -2, eager=True).to_list() == list(range(10, 1, -2))
    assert pl.int_range(10, -1, -1, eager=True).to_list() == list(range(10, -1, -1))


@pytest.mark.parametrize("step", [-1, -2])
def test_int_range_decreasing_over_half_dtype(step: int) -> None:
    result = pl.int_range(127, -128, step, dtype=pl.Int8, eager=True)
    assert result.to_list() == list(range(127, -128, step))


def test_int_range_expr() -> None:
    df = pl.DataFrame({"a": ["foobar", "barfoo"]})
    out = df.select(pl.int_range(0, pl.col("a").count() * 10))
    assert out.shape == (20, 1)
    assert out.to_series(0)[-1] == 19

    # eager arange
    out2 = pl.arange(0, 10, 2, eager=True)
    assert out2.to_list() == [0, 2, 4, 6, 8]


def test_int_range_short_syntax() -> None:
    result = pl.int_range(3)
    expected = pl.Series("int", [0, 1, 2])
    assert_series_equal(pl.select(int=result).to_series(), expected)


def test_int_ranges_short_syntax() -> None:
    result = pl.int_ranges(3)
    expected = pl.Series("int", [[0, 1, 2]])
    assert_series_equal(pl.select(int=result).to_series(), expected)


def test_int_range_start_default() -> None:
    result = pl.int_range(end=3)
    expected = pl.Series("int", [0, 1, 2])
    assert_series_equal(pl.select(int=result).to_series(), expected)


def test_int_ranges_start_default() -> None:
    df = pl.DataFrame({"end": [3, 2]})
    result = df.select(int_range=pl.int_ranges(end="end"))
    expected = pl.DataFrame({"int_range": [[0, 1, 2], [0, 1]]})
    assert_frame_equal(result, expected)


def test_int_range_eager() -> None:
    result = pl.int_range(0, 3, eager=True)
    expected = pl.Series("literal", [0, 1, 2])
    assert_series_equal(result, expected)


def test_int_range_lazy() -> None:
    lf = pl.select(n=pl.int_range(8, 0, -2), eager=False)
    expected = pl.LazyFrame({"n": [8, 6, 4, 2]})
    assert_frame_equal(lf, expected)


def test_int_range_schema() -> None:
    result = pl.LazyFrame().select(int=pl.int_range(-3, 3))

    expected_schema = {"int": pl.Int64}
    assert result.collect_schema() == expected_schema
    assert result.collect().schema == expected_schema


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [
        ("a", "b", pl.Series("a", [[1, 2], [2, 3]])),
        (-1, "a", pl.Series("literal", [[-1, 0], [-1, 0, 1]])),
        ("b", 4, pl.Series("b", [[3], []])),
    ],
)
def test_int_ranges(start: Any, end: Any, expected: pl.Series) -> None:
    df = pl.DataFrame({"a": [1, 2], "b": [3, 4]})

    result = df.select(pl.int_ranges(start, end))
    assert_series_equal(result.to_series(), expected)


def test_int_ranges_decreasing() -> None:
    expected = pl.Series("literal", [[5, 4, 3, 2, 1]], dtype=pl.List(pl.Int64))
    assert_series_equal(pl.int_ranges(5, 0, -1, eager=True), expected)
    assert_series_equal(pl.select(pl.int_ranges(5, 0, -1)).to_series(), expected)


@pytest.mark.parametrize(
    ("start", "end", "step"),
    [
        (0, -5, 1),
        (5, 0, 1),
        (0, 5, -1),
    ],
)
def test_int_ranges_empty(start: int, end: int, step: int) -> None:
    assert_series_equal(
        pl.int_range(start, end, step, eager=True),
        pl.Series("literal", [], dtype=pl.Int64),
    )
    assert_series_equal(
        pl.int_ranges(start, end, step, eager=True),
        pl.Series("literal", [[]], dtype=pl.List(pl.Int64)),
    )
    assert_series_equal(
        pl.Series("int", [], dtype=pl.Int64),
        pl.select(int=pl.int_range(start, end, step)).to_series(),
    )
    assert_series_equal(
        pl.Series("int_range", [[]], dtype=pl.List(pl.Int64)),
        pl.select(int_range=pl.int_ranges(start, end, step)).to_series(),
    )


def test_int_ranges_eager() -> None:
    start = pl.Series("s", [1, 2])
    result = pl.int_ranges(start, 4, eager=True)

    expected = pl.Series("s", [[1, 2, 3], [2, 3]])
    assert_series_equal(result, expected)


def test_int_ranges_schema_dtype_default() -> None:
    lf = pl.LazyFrame({"start": [1, 2], "end": [3, 4]})

    result = lf.select(pl.int_ranges("start", "end"))

    expected_schema = {"start": pl.List(pl.Int64)}
    assert result.collect_schema() == expected_schema
    assert result.collect().schema == expected_schema


def test_int_ranges_schema_dtype_arg() -> None:
    lf = pl.LazyFrame({"start": [1, 2], "end": [3, 4]})

    result = lf.select(pl.int_ranges("start", "end", dtype=pl.UInt16))

    expected_schema = {"start": pl.List(pl.UInt16)}
    assert result.collect_schema() == expected_schema
    assert result.collect().schema == expected_schema


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (-3, 3),  # Values below UInt8's range
        (250, 260),  # Values above UInt8's range
    ],
)
def test_int_ranges_uint8_out_of_range_raises(start: int, end: int) -> None:
    df = pl.DataFrame({"start": [start], "end": [end]})

    with pytest.raises(InvalidOperationError):
        df.select(pl.int_ranges("start", "end", dtype=pl.UInt8))


def test_int_ranges_uint8_valid_values() -> None:
    df = pl.DataFrame({"start": [0, 250], "end": [3, 256]})

    result = df.select(pl.int_ranges("start", "end", dtype=pl.UInt8))

    assert result["start"].to_list() == [
        [0, 1, 2],
        [250, 251, 252, 253, 254, 255],
    ]
    assert result.schema["start"] == pl.List(pl.UInt8)


def test_int_range_input_shape_empty() -> None:
    empty = pl.Series(dtype=pl.Int64)
    single = pl.Series([5])

    with pytest.raises(ShapeError):
        pl.int_range(empty, single, eager=True)
    with pytest.raises(ShapeError):
        pl.int_range(single, empty, eager=True)
    with pytest.raises(ShapeError):
        pl.int_range(empty, empty, eager=True)


def test_int_range_input_shape_multiple_values() -> None:
    single = pl.Series([5])
    multiple = pl.Series([10, 15])

    with pytest.raises(ShapeError):
        pl.int_range(multiple, single, eager=True)
    with pytest.raises(ShapeError):
        pl.int_range(single, multiple, eager=True)
    with pytest.raises(ShapeError):
        pl.int_range(multiple, multiple, eager=True)


# https://github.com/pola-rs/polars/issues/10867
def test_int_range_index_type_negative() -> None:
    result = pl.select(pl.int_range(pl.lit(3).cast(pl.UInt32).alias("start"), -1, -1))
    expected = pl.DataFrame({"start": [3, 2, 1, 0]})
    assert_frame_equal(result, expected)


def test_int_range_null_input() -> None:
    with pytest.raises(ComputeError, match="invalid null input for `int_range`"):
        pl.select(pl.int_range(3, pl.lit(None), -1, dtype=pl.UInt32))


def test_int_range_invalid_conversion() -> None:
    with pytest.raises(
        InvalidOperationError, match="conversion from `i128` to `u32` failed"
    ):
        pl.select(pl.int_range(3, -1, -1, dtype=pl.UInt32))


def test_int_range_non_integer_dtype() -> None:
    with pytest.raises(
        SchemaError, match="non-integer `dtype` passed to `int_range`: 'f64'"
    ):
        pl.select(pl.int_range(3, -1, -1, dtype=pl.Float64))  # type: ignore[arg-type]


def test_int_ranges_broadcasting() -> None:
    df = pl.DataFrame({"int": [1, 2, 3]})
    result = df.select(
        # result column name means these columns will be broadcast
        pl.int_ranges(1, pl.Series([2, 4, 6]), "int").alias("start"),
        pl.int_ranges("int", 6, "int").alias("end"),
        pl.int_ranges("int", pl.col("int") + 2, 1).alias("step"),
        pl.int_ranges("int", 3, 1).alias("end_step"),
        pl.int_ranges(1, "int", 1).alias("start_step"),
        pl.int_ranges(1, 6, "int").alias("start_end"),
        pl.int_ranges("int", pl.Series([4, 5, 10]), "int").alias("no_broadcast"),
    )
    expected = pl.DataFrame(
        {
            "start": [[1], [1, 3], [1, 4]],
            "end": [
                [1, 2, 3, 4, 5],
                [2, 4],
                [3],
            ],
            "step": [[1, 2], [2, 3], [3, 4]],
            "end_step": [
                [1, 2],
                [2],
                [],
            ],
            "start_step": [
                [],
                [1],
                [1, 2],
            ],
            "start_end": [
                [1, 2, 3, 4, 5],
                [1, 3, 5],
                [1, 4],
            ],
            "no_broadcast": [[1, 2, 3], [2, 4], [3, 6, 9]],
        }
    )
    assert_frame_equal(result, expected)


# https://github.com/pola-rs/polars/issues/15307
def test_int_range_non_int_dtype() -> None:
    with pytest.raises(
        SchemaError, match="non-integer `dtype` passed to `int_range`: 'str'"
    ):
        pl.int_range(0, 3, dtype=pl.String, eager=True)  # type: ignore[arg-type]


# https://github.com/pola-rs/polars/issues/15307
def test_int_ranges_non_int_dtype() -> None:
    with pytest.raises(
        SchemaError, match="non-integer `dtype` passed to `int_ranges`: 'str'"
    ):
        pl.int_ranges(0, 3, dtype=pl.String, eager=True)  # type: ignore[arg-type]


def test_int_ranges_zero_step() -> None:
    df = pl.DataFrame({"step": [1, 0]})
    with pytest.raises(InvalidOperationError, match="step must not be zero"):
        df.select(pl.int_ranges(0, 3, "step"))


# https://github.com/pola-rs/polars/issues/22640
def test_int_ranges_non_numeric_input_should_error() -> None:
    # Test with non-numeric strings
    df = pl.DataFrame(
        {
            "start": ["a", "b"],
            "end": ["c", "d"],
        }
    )

    with pytest.raises(pl.exceptions.InvalidOperationError) as excinfo:
        _ = df.select(pl.int_ranges("start", "end"))

    assert "`start` must be numeric for `int_ranges`, got str" in str(excinfo.value)

    # Test with numeric-looking strings (issue #22640)
    df = pl.DataFrame(
        {
            "start": ["1", "2"],
            "end": ["3", "4"],
        }
    )

    with pytest.raises(pl.exceptions.InvalidOperationError) as excinfo:
        _ = df.select(pl.int_ranges("start", "end"))

    assert "`start` must be numeric for `int_ranges`, got str" in str(excinfo.value)


def test_int_range_len_count() -> None:
    values = [1, 2, None, 4, 5, 6]

    lf = pl.Series("a", values).to_frame().lazy()

    def irange(e: pl.Expr) -> pl.LazyFrame:
        return lf.select(r=pl.int_range(0, e, dtype=pl.get_index_type()))

    q = irange(pl.len())
    assert_series_equal(
        q.collect().to_series(),
        pl.Series("r", [0, 1, 2, 3, 4, 5], pl.get_index_type()),
    )

    q = irange(pl.col.a.len())
    assert_series_equal(
        q.collect().to_series(),
        pl.Series("r", [0, 1, 2, 3, 4, 5], pl.get_index_type()),
    )

    q = irange(pl.col.a.filter(pl.col.a.ne_missing(4)).len())
    assert_series_equal(
        q.collect().to_series(),
        pl.Series("r", [0, 1, 2, 3, 4], pl.get_index_type()),
    )

    q = irange(pl.col.a.count())
    assert_series_equal(
        q.collect().to_series(),
        pl.Series("r", [0, 1, 2, 3, 4], pl.get_index_type()),
    )

    q = irange(pl.col.a.filter(pl.col.a.ne_missing(4)).count())
    assert_series_equal(
        q.collect().to_series(),
        pl.Series("r", [0, 1, 2, 3], pl.get_index_type()),
    )


@pytest.mark.parametrize(
    "q",
    [
        pl.LazyFrame({"a": [3, 1, 5]}).select(
            pl.int_range(pl.col.a.min(), pl.col.a.max())
        ),
        pl.LazyFrame().select(pl.int_range(0, 10, 3)),
    ],
)
def test_int_range_streaming_node(q: pl.LazyFrame) -> None:
    plan = q.show_graph(raw_output=True, plan_stage="physical", engine="streaming")
    assert "int-range" in plan


@pytest.mark.parametrize(
    ("start", "end", "step", "dtype"),
    [
        (0, 1000, 1, pl.Int64),
        (5, 1000, 3, pl.Int64),
        (1000, -3, -2, pl.Int64),
        (7, 7, 1, pl.Int64),
        (7, 3, 1, pl.Int64),
        (3, 7, -1, pl.Int64),
        (-128, 127, 2, pl.Int8),
        (127, -128, -1, pl.Int8),
        (255, 0, -1, pl.UInt8),
        (0, 255, 7, pl.UInt8),
        (2**63 - 100, 2**63 - 1, 3, pl.Int64),
        (-(2**63), -(2**63) + 100, 9, pl.Int64),
        (2**64 - 1, 2**64 - 100, -4, pl.UInt64),
    ],
)
def test_int_range_streaming_values(
    start: int, end: int, step: int, dtype: PolarsIntegerType
) -> None:
    expected = pl.Series("start", list(range(start, end, step)), dtype)
    lf = pl.LazyFrame(
        {"start": [start], "end": [end]}, schema={"start": dtype, "end": dtype}
    )
    with pl.Config(streaming_chunk_size=7):
        computed = lf.select(
            pl.int_range(pl.col.start.first(), pl.col.end.last(), step, dtype=dtype)
        ).collect()
        literal = (
            pl.LazyFrame()
            .select(
                pl.int_range(
                    pl.lit(start, dtype).alias("start"), end, step, dtype=dtype
                )
            )
            .collect()
        )
    assert_series_equal(computed.to_series(), expected)
    assert_series_equal(literal.to_series(), expected)


def test_int_range_streaming_with_columns() -> None:
    lf = pl.LazyFrame({"a": range(100)})
    with pl.Config(streaming_chunk_size=7):
        out = lf.with_columns(r=pl.int_range(pl.len(), 0, -1)).collect()
    assert out["r"].to_list() == list(range(100, 0, -1))


def test_int_range_streaming_early_stop() -> None:
    out = pl.LazyFrame().select(pl.int_range(0, 10**7)).head(3).collect()
    assert out.to_series().to_list() == [0, 1, 2]


def test_int_range_streaming_errors() -> None:
    lf = pl.LazyFrame({"a": [1, 2]})
    with pytest.raises(ComputeError, match="invalid null input for `int_range`"):
        lf.select(pl.int_range(pl.col.a.first(), pl.lit(None, pl.Int64))).collect()
    with pytest.raises(InvalidOperationError, match="step must not be zero"):
        lf.select(pl.int_range(pl.col.a.first(), 10, 0)).collect()
