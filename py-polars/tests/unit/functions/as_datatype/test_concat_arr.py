from typing import Any

import pytest

import polars as pl
from polars.exceptions import SchemaError, ShapeError
from polars.testing import assert_frame_equal, assert_series_equal


def test_concat_arr() -> None:
    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series([1, 3, 5]),
                pl.Series([2, 4, 6]),
            )
        ).to_series(),
        pl.Series([[1, 2], [3, 4], [5, 6]], dtype=pl.Array(pl.Int64, 2)),
    )

    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series([1, 3, 5]),
                pl.Series([2, 4, None]),
            )
        ).to_series(),
        pl.Series([[1, 2], [3, 4], [5, None]], dtype=pl.Array(pl.Int64, 2)),
    )

    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series([1, 3, 5]),
                pl.Series([[2], [None], None], dtype=pl.Array(pl.Int64, 1)),
            )
        ).to_series(),
        pl.Series([[1, 2], [3, None], None], dtype=pl.Array(pl.Int64, 2)),
    )


def test_concat_arr_broadcast() -> None:
    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series([1, 3, 5]),
                pl.lit(None, dtype=pl.Int64),
            )
        ).to_series(),
        pl.Series([[1, None], [3, None], [5, None]], dtype=pl.Array(pl.Int64, 2)),
    )

    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series([1, 3, 5]),
                pl.lit(None, dtype=pl.Array(pl.Int64, 2)),
            )
        ).to_series(),
        pl.Series([None, None, None], dtype=pl.Array(pl.Int64, 3)),
    )

    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series([1, 3, 5]),
                pl.lit([0, None], dtype=pl.Array(pl.Int64, 2)),
            )
        ).to_series(),
        pl.Series(
            [[1, 0, None], [3, 0, None], [5, 0, None]], dtype=pl.Array(pl.Int64, 3)
        ),
    )

    assert_series_equal(
        pl.select(
            pl.concat_arr(pl.lit(1, dtype=pl.Int64).alias(""), pl.Series([1, 2, 3]))
        ).to_series(),
        pl.Series([[1, 1], [1, 2], [1, 3]], dtype=pl.Array(pl.Int64, 2)),
    )

    assert_series_equal(
        pl.select(
            pl.concat_arr(pl.Series([1, 2, 3]), pl.lit(1, dtype=pl.Int64))
        ).to_series(),
        pl.Series([[1, 1], [2, 1], [3, 1]], dtype=pl.Array(pl.Int64, 2)),
    )

    with pytest.raises(ShapeError, match=r"incompatible lengths 2 and 3"):
        assert_series_equal(
            pl.select(
                pl.concat_arr(pl.Series([1, 3, 5]), pl.Series([1, 1]))
            ).to_series(),
            pl.Series([None, None, None], dtype=pl.Array(pl.Int64, 3)),
        )

    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series(
                    [{"x": [1]}, {"x": [3]}],
                    dtype=pl.Struct({"x": pl.Array(pl.Int64, 1)}),
                ),
                pl.lit({"x": [9]}, dtype=pl.Struct({"x": pl.Array(pl.Int64, 1)})),
            )
        ).to_series(),
        pl.Series(
            [[{"x": [1]}, {"x": [9]}], [{"x": [3]}, {"x": [9]}]],
            dtype=pl.Array(pl.Struct({"x": pl.Array(pl.Int64, 1)}), 2),
        ),
    )


@pytest.mark.may_fail_cloud  # reason: zero-width arrays
@pytest.mark.parametrize("inner_dtype", [pl.Int64(), pl.Null()])
def test_concat_arr_validity_combination_zwa(inner_dtype: pl.DataType) -> None:
    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series([[], [], None, None], dtype=pl.Array(inner_dtype, 0)),
                pl.Series([[], [], None, None], dtype=pl.Array(inner_dtype, 0)),
                pl.Series([[None], None, [None], None], dtype=pl.Array(inner_dtype, 1)),
            ),
        ).to_series(),
        pl.Series([[None], None, None, None], dtype=pl.Array(inner_dtype, 1)),
    )


@pytest.mark.parametrize("inner_dtype", [pl.Int64(), pl.Null()])
def test_concat_arr_validity_combination(inner_dtype: pl.DataType) -> None:
    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series([None, None], dtype=inner_dtype),
                pl.Series([[None], None], dtype=pl.Array(inner_dtype, 1)),
            ),
        ).to_series(),
        pl.Series([[None, None], None], dtype=pl.Array(inner_dtype, 2)),
    )


@pytest.mark.may_fail_cloud  # reason: zero-width arrays
def test_concat_arr_zero_fields() -> None:
    assert_series_equal(
        (
            pl.Series([[[]], [None]], dtype=pl.Array(pl.Array(pl.Int64, 0), 1))
            .to_frame()
            .select(pl.concat_arr(pl.first(), pl.first()))
            .to_series()
        ),
        pl.Series([[[], []], [None, None]], dtype=pl.Array(pl.Array(pl.Int64, 0), 2)),
    )

    assert_series_equal(
        (
            pl.Series([[{}], [None]], dtype=pl.Array(pl.Struct({}), 1))
            .to_frame()
            .select(pl.concat_arr(pl.first(), pl.first()))
            .to_series()
        ),
        pl.Series([[{}, {}], [None, None]], dtype=pl.Array(pl.Struct({}), 2)),
    )

    assert_series_equal(
        (
            pl.Series(
                [[{"x": []}], [{"x": None}], [None]],
                dtype=pl.Array(pl.Struct({"x": pl.Array(pl.Int64, 0)}), 1),
            )
            .to_frame()
            .select(pl.concat_arr(pl.first(), pl.first()))
            .to_series()
        ),
        pl.Series(
            [[{"x": []}, {"x": []}], [{"x": None}, {"x": None}], [None, None]],
            dtype=pl.Array(pl.Struct({"x": pl.Array(pl.Int64, 0)}), 2),
        ),
    )


@pytest.mark.may_fail_cloud
def test_concat_arr_scalar() -> None:
    lit = pl.lit([b"A"], dtype=pl.Array(pl.Binary, 1))
    df = pl.select(pl.repeat(lit, 10))

    assert df._to_metadata()["repr"].to_list() == ["scalar"]

    out = df.with_columns(out=pl.concat_arr(pl.first(), pl.first()))
    assert out._to_metadata()["repr"].to_list() == ["scalar", "scalar"]


def test_concat_arr_expansion_23267() -> None:
    df = pl.select(x=1, y=2).cast(pl.Int64)
    out = df.select(z=pl.concat_arr(pl.all())).to_series()

    assert_series_equal(out, pl.Series("z", [[1, 2]], dtype=pl.Array(pl.Int64, 2)))


def test_concat_arr_logical_types_20917() -> None:
    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series(["A"], dtype=pl.Categorical("test")),
                pl.Series(["B"], dtype=pl.Categorical("test")),
            )
        ).to_series(),
        pl.Series([["A", "B"]], dtype=pl.Array(pl.Categorical("test"), 2)),
    )

    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series(["A", "B"], dtype=pl.Categorical("test")),
                pl.Series(["B", "C"], dtype=pl.Categorical("test")),
            )
        ).to_series(),
        pl.Series([["A", "B"], ["B", "C"]], dtype=pl.Array(pl.Categorical("test"), 2)),
    )

    assert_series_equal(
        pl.select(
            pl.concat_arr(
                pl.Series(["A", "B"], dtype=pl.List(pl.Categorical("test"))),
                pl.Series(["B", "C"], dtype=pl.List(pl.Categorical("test"))),
            )
        ).to_series(),
        pl.Series(
            [[["A"], ["B"]], [["B"], ["C"]]],
            dtype=pl.Array(pl.List(pl.Categorical("test")), 2),
        ),
    )


@pytest.mark.parametrize(
    ("dtype", "value", "inner_dtype"),
    [
        (pl.UInt8, 700, pl.UInt16),
        (pl.Int8, 700, pl.Int16),
        (pl.UInt16, 700, pl.UInt16),
        (pl.UInt8, 5, pl.UInt8),
        (pl.UInt8, -1, pl.Int16),
        (pl.Int64, 2**70, pl.Int128),
        (pl.UInt8, 1.5, pl.Float64),
    ],
)
def test_concat_arr_dyn_literal_supertype(
    dtype: pl.DataType, value: Any, inner_dtype: pl.DataType
) -> None:
    lf = pl.LazyFrame(
        {
            "x": pl.Series([1, 2], dtype=dtype),
            "arr": pl.Series([[3], [4]], dtype=pl.Array(dtype, 1)),
        }
    )
    q = lf.select(
        a=pl.concat_arr("x", pl.lit(value)),
        b=pl.concat_arr(pl.lit(value), "x"),
        c=pl.concat_arr("arr", "x", pl.lit(value)),
    )
    expected = pl.DataFrame(
        {
            "a": [[1, value], [2, value]],
            "b": [[value, 1], [value, 2]],
            "c": [[3, 1, value], [4, 2, value]],
        },
        schema={
            "a": pl.Array(inner_dtype, 2),
            "b": pl.Array(inner_dtype, 2),
            "c": pl.Array(inner_dtype, 3),
        },
    )
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)


def test_concat_arr_dyn_literals() -> None:
    q = pl.LazyFrame().select(a=pl.concat_arr(pl.lit(1.0), pl.lit(-2)))
    expected = pl.DataFrame({"a": [[1.0, -2.0]]}, schema={"a": pl.Array(pl.Float64, 2)})
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)


def test_concat_arr_supertype() -> None:
    lf = pl.LazyFrame(
        {
            "i8": pl.Series([1, 2], dtype=pl.Int8),
            "i16": pl.Series([3, None], dtype=pl.Int16),
            "a8": pl.Series([[4, 5], [6, 7]], dtype=pl.Array(pl.Int8, 2)),
            "n": pl.Series([None, None], dtype=pl.Null),
        }
    )
    q = lf.select(
        a=pl.concat_arr("i8", "i16"),
        b=pl.concat_arr("a8", "i16", pl.lit(None), pl.lit(700)),
        c=pl.concat_arr("n", "a8"),
    )
    expected = pl.DataFrame(
        {
            "a": [[1, 3], [2, None]],
            "b": [[4, 5, 3, None, 700], [6, 7, None, None, 700]],
            "c": [[None, 4, 5], [None, 6, 7]],
        },
        schema={
            "a": pl.Array(pl.Int16, 2),
            "b": pl.Array(pl.Int16, 5),
            "c": pl.Array(pl.Int8, 3),
        },
    )
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)

    with pytest.raises(SchemaError, match="failed to determine supertype"):
        lf.select(pl.concat_arr("a8", pl.lit([1]))).collect_schema()


@pytest.mark.parametrize(
    ("args", "inner_dtype"),
    [
        (("x", 700, -1), pl.Int32),
        (("x", -1, 700), pl.Int16),
        ((700, -1, "x"), pl.Int16),
        ((700, "x", -1), pl.Int32),
        (("x", 1.5, 700), pl.Float64),
    ],
)
def test_concat_arr_dyn_literal_order_matches_concat_list(
    args: tuple[Any, ...], inner_dtype: pl.DataType
) -> None:
    lf = pl.LazyFrame({"x": pl.Series([1], dtype=pl.UInt8)})
    exprs = [pl.col(a) if isinstance(a, str) else pl.lit(a) for a in args]
    q = lf.select(l=pl.concat_list(exprs), a=pl.concat_arr(exprs))
    values = [1 if isinstance(a, str) else a for a in args]
    expected = pl.DataFrame(
        {"l": [values], "a": [values]},
        schema={"l": pl.List(inner_dtype), "a": pl.Array(inner_dtype, len(args))},
    )
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)


def test_concat_arr_nested_dyn_literals() -> None:
    lf = pl.LazyFrame({"x": pl.Series([1], dtype=pl.UInt8)})
    q = lf.select(
        a=pl.concat_arr("x", pl.concat_arr(pl.lit(300), pl.lit(-1))),
        b=pl.concat_arr(pl.concat_arr(pl.lit(300), pl.lit(None)), "x"),
        c=pl.concat_arr(
            "x", pl.concat_arr(pl.concat_arr(pl.lit(300), pl.lit(-1)), pl.lit(5))
        ),
        d=pl.concat_arr("x", pl.concat_arr("x", pl.lit(300))),
    )
    expected = pl.DataFrame(
        {
            "a": [[1, 300, -1]],
            "b": [[300, None, 1]],
            "c": [[1, 300, -1, 5]],
            "d": [[1, 1, 300]],
        },
        schema={
            "a": pl.Array(pl.Int32, 3),
            "b": pl.Array(pl.Int32, 3),
            "c": pl.Array(pl.Int32, 4),
            "d": pl.Array(pl.UInt16, 3),
        },
    )
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)
