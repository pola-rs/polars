from datetime import datetime
from decimal import Decimal as D
from typing import Any

import pytest

import polars as pl
from polars.exceptions import ComputeError, ShapeError
from polars.testing import assert_frame_equal, assert_series_equal


def test_list_concat() -> None:
    s0 = pl.Series("a", [[1, 2]])
    s1 = pl.Series("b", [[3, 4, 5]])
    expected = pl.Series("a", [[1, 2, 3, 4, 5]])

    out = s0.list.concat([s1])
    assert_series_equal(out, expected)

    out = s0.list.concat(s1)
    assert_series_equal(out, expected)

    df = pl.DataFrame([s0, s1])
    assert_series_equal(df.select(pl.concat_list(["a", "b"]).alias("a"))["a"], expected)
    assert_series_equal(
        df.select(pl.col("a").list.concat("b").alias("a"))["a"], expected
    )
    assert_series_equal(
        df.select(pl.col("a").list.concat(["b"]).alias("a"))["a"], expected
    )


def test_concat_list_with_lit() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})

    result = df.select(pl.concat_list([pl.col("a"), pl.lit(1)]).alias("a"))
    expected = {"a": [[1, 1], [2, 1], [3, 1]]}
    assert result.to_dict(as_series=False) == expected

    result = df.select(pl.concat_list([pl.lit(1), pl.col("a")]).alias("a"))
    expected = {"a": [[1, 1], [1, 2], [1, 3]]}
    assert result.to_dict(as_series=False) == expected


def test_concat_list_empty_raises() -> None:
    with pytest.raises(ComputeError):
        pl.DataFrame({"a": [1, 2, 3]}).with_columns(pl.concat_list([]))


def test_list_concat_nulls() -> None:
    assert pl.DataFrame(
        {
            "a": [["a", "b"], None, ["c", "d", "e"], None],
            "t": [["x"], ["y"], None, None],
        }
    ).with_columns(pl.concat_list(["a", "t"]).alias("concat"))["concat"].to_list() == [
        ["a", "b", "x"],
        None,
        None,
        None,
    ]


def test_concat_list_in_agg_6397() -> None:
    df = pl.DataFrame({"group": [1, 2, 2, 3], "value": ["a", "b", "c", "d"]})

    # single list
    # TODO: this shouldn't be allowed and raise
    # Currently this do a cast to list in the expression and
    # therefore leads to different nesting
    assert df.group_by("group").agg(
        [
            # this casts every element to a list
            pl.concat_list(pl.col("value")),
        ]
    ).sort("group").to_dict(as_series=False) == {
        "group": [1, 2, 3],
        "value": [[["a"]], [["b"], ["c"]], [["d"]]],
    }

    # nested list
    assert df.group_by("group").agg(
        [
            pl.concat_list(pl.col("value").implode()).alias("result"),
        ]
    ).sort("group").to_dict(as_series=False) == {
        "group": [1, 2, 3],
        "result": [["a"], ["b", "c"], ["d"]],
    }


def test_list_concat_supertype() -> None:
    df = pl.DataFrame(
        [pl.Series("a", [1, 2], pl.UInt8), pl.Series("b", [10000, 20000], pl.UInt16)]
    )
    assert df.with_columns(pl.concat_list(pl.col(["a", "b"])).alias("concat_list"))[
        "concat_list"
    ].to_list() == [[1, 10000], [2, 20000]]


def test_categorical_list_concat_4762() -> None:
    df = pl.DataFrame({"x": "a"})
    expected = {"x": [["a", "a"]]}

    q = df.lazy().select([pl.concat_list([pl.col("x").cast(pl.Categorical)] * 2)])
    assert q.collect().to_dict(as_series=False) == expected


def test_list_concat_rolling_window() -> None:
    # inspired by:
    # https://stackoverflow.com/questions/70377100/use-the-rolling-function-of-polars-to-get-a-list-of-all-values-in-the-rolling-wi
    # this tests if it works without specifically creating list dtype upfront. note that
    # the given answer is preferred over this snippet as that reuses the list array when
    # shifting
    df = pl.DataFrame(
        {
            "A": [1.0, 2.0, 9.0, 2.0, 13.0],
        }
    )
    out = df.with_columns(
        pl.col("A").shift(i).alias(f"A_lag_{i}") for i in range(3)
    ).select(pl.concat_list([f"A_lag_{i}" for i in range(3)][::-1]).alias("A_rolling"))
    assert out.shape == (5, 1)

    s = out.to_series()
    assert s.dtype == pl.List
    assert s.to_list() == [
        [None, None, 1.0],
        [None, 1.0, 2.0],
        [1.0, 2.0, 9.0],
        [2.0, 9.0, 2.0],
        [9.0, 2.0, 13.0],
    ]

    # this tests proper null behavior of concat list
    out = (
        df.with_columns(
            pl.col("A").reshape((-1, 1)).arr.to_list()  # first turn into a list
        )
        .with_columns(
            pl.col("A").shift(i).alias(f"A_lag_{i}")
            for i in range(3)  # slice the lists to a lag
        )
        .select(
            pl.all(),
            pl.concat_list([f"A_lag_{i}" for i in range(3)][::-1]).alias("A_rolling"),
        )
    )
    assert out.shape == (5, 5)

    l64 = pl.List(pl.Float64)
    assert out.schema == {
        "A": l64,
        "A_lag_0": l64,
        "A_lag_1": l64,
        "A_lag_2": l64,
        "A_rolling": l64,
    }


def test_concat_list_reverse_struct_fields() -> None:
    df = pl.DataFrame({"nums": [1, 2, 3, 4], "letters": ["a", "b", "c", "d"]}).select(
        pl.col("nums"),
        pl.struct(["letters", "nums"]).alias("combo"),
        pl.struct(["nums", "letters"]).alias("reverse_combo"),
    )
    result1 = df.select(pl.concat_list(["combo", "reverse_combo"]))
    result2 = df.select(pl.concat_list(["combo", "combo"]))
    assert_frame_equal(result1, result2)


def test_concat_list_empty() -> None:
    df = pl.DataFrame({"a": []})
    df.select(pl.concat_list("a"))


def test_concat_list_empty_struct() -> None:
    df = pl.DataFrame({"a": []}, schema={"a": pl.Struct({"b": pl.Boolean})})
    df.select(pl.concat_list("a"))


def test_cross_join_concat_list_18587() -> None:
    lf = pl.LazyFrame({"u32": [0, 1], "str": ["a", "b"]})

    lf1 = lf.select(pl.struct(pl.all()).alias("1"))
    lf2 = lf.select(pl.struct(pl.all()).alias("2"))
    lf3 = lf.select(pl.struct(pl.all()).alias("3"))

    result = (
        lf1.join(lf2, how="cross", maintain_order="left_right")
        .join(lf3, how="cross", maintain_order="left_right")
        .select(pl.concat_list("1", "2", "3"))
        .collect()
    )

    vals = [{"u32": 0, "str": "a"}, {"u32": 1, "str": "b"}]
    expected = [[a, b, c] for a in vals for b in vals for c in vals]

    assert result["1"].to_list() == expected


def test_datetime_broadcast_concat_list_23102() -> None:
    df = pl.DataFrame(
        {"timestamps": [[datetime(2024, 1, 1)], [datetime(2024, 1, 2)]]},
        schema={"timestamps": pl.List(pl.Datetime())},
    )

    new_timestamp = pl.lit([datetime(2024, 2, 1)], dtype=pl.List(pl.Datetime()))

    out = df.with_columns(pl.col("timestamps").list.concat(new_timestamp))
    expected = pl.DataFrame(
        {
            "timestamps": [
                [datetime(2024, 1, 1), datetime(2024, 2, 1)],
                [datetime(2024, 1, 2), datetime(2024, 2, 1)],
            ]
        },
        schema={"timestamps": pl.List(pl.Datetime())},
    )
    assert_frame_equal(out, expected)


def test_concat_list_lit_first_returns_empty_df_26428() -> None:
    out = pl.DataFrame({"a": []}).select(pl.concat_list(pl.lit("b"), pl.col("a")))
    expected = pl.DataFrame({"literal": pl.Series([], dtype=pl.List(pl.String))})

    assert_frame_equal(out, expected)


def test_concat_list_broadcast_empty() -> None:
    df = pl.DataFrame({"a": []}, schema={"a": pl.Float64})
    out = df.select(pl.concat_list(pl.lit(0.0), pl.lit(0.0), pl.col("a")))
    expected = pl.DataFrame(schema={"literal": pl.List(pl.Float64)})
    assert_frame_equal(out, expected)


def test_concat_list_zero_height_list_input() -> None:
    df = pl.DataFrame(schema={"a": pl.List(pl.Int64)})
    out = df.select(pl.concat_list("a", pl.lit(1)).alias("out"))
    expected = pl.DataFrame(schema={"out": pl.List(pl.Int64)})
    assert_frame_equal(out, expected)


def test_concat_list_preserves_inner_nulls() -> None:
    # Preserve null elements inside valid lists, distinct from whole-list nulls.
    df = pl.DataFrame({"a": [[1, None], [3]], "b": [[None], [4]]})
    out = df.select(pl.concat_list("a", "b").alias("c"))
    assert out["c"].to_list() == [[1, None, None], [3, 4]]


def test_concat_list_nested_list() -> None:
    df = pl.DataFrame(
        {
            "a": [[[1, 2]], [[3]]],
            "b": [[[4]], [[5, 6]]],
        },
        schema={"a": pl.List(pl.List(pl.Int64)), "b": pl.List(pl.List(pl.Int64))},
    )
    out = df.select(pl.concat_list("a", "b").alias("c"))
    assert out["c"].to_list() == [[[1, 2], [4]], [[3], [5, 6]]]
    assert out.schema["c"] == pl.List(pl.List(pl.Int64))


def test_concat_list_string_view() -> None:
    df = pl.DataFrame({"a": [["a", "b"], ["c"]], "b": [["d"], ["e", "f"]]})
    out = df.select(pl.concat_list("a", "b").alias("c"))
    assert out["c"].to_list() == [["a", "b", "d"], ["c", "e", "f"]]


def test_concat_list_struct_with_nulls() -> None:
    dtype = pl.List(pl.Struct({"x": pl.Int64}))
    df = pl.DataFrame(
        {"a": [[{"x": 1}], [{"x": 2}]], "b": [[{"x": None}], [None]]},
        schema={"a": dtype, "b": dtype},
    )
    out = df.select(pl.concat_list("a", "b").alias("c"))
    assert out["c"].to_list() == [
        [{"x": 1}, {"x": None}],
        [{"x": 2}, None],
    ]


def test_concat_list_broadcast_rhs() -> None:
    df = pl.DataFrame({"a": [[1], [2], [3]]})
    out = df.select(pl.concat_list("a", pl.lit(pl.Series([[9, 9]])).first()).alias("c"))
    assert out["c"].to_list() == [[1, 9, 9], [2, 9, 9], [3, 9, 9]]


def test_concat_list_multiple_chunks() -> None:
    df = pl.concat(
        [
            pl.DataFrame({"a": [[1, 2]], "b": [[3]]}),
            pl.DataFrame({"a": [[4]], "b": [[5, 6]]}),
        ],
        rechunk=False,
    )
    assert df.n_chunks() > 1
    out = df.select(pl.concat_list("a", "b").alias("c"))
    assert out["c"].to_list() == [[1, 2, 3], [4, 5, 6]]


def test_concat_list_decimal() -> None:
    # Exercises restoring a logical inner dtype on the kernel output.
    df = pl.DataFrame(
        {"a": [[D("1.5")], [D("2.5")]], "b": [[D("0.1")], [None]]},
        schema={
            "a": pl.List(pl.Decimal(scale=1)),
            "b": pl.List(pl.Decimal(scale=1)),
        },
    )
    out = df.select(pl.concat_list("a", "b").alias("c"))
    assert out.schema["c"] == pl.List(pl.Decimal(scale=1))
    assert out["c"].to_list() == [
        [D("1.5"), D("0.1")],
        [D("2.5"), None],
    ]


def test_concat_list_sliced_and_null_rows() -> None:
    s = pl.Series("a", [[0], [1, 2], None, [3], [4, 5, 6]])
    t = pl.Series("b", [[9], None, [7, 8], [], [10]])
    out = pl.select(pl.concat_list(s.slice(1), t.slice(1)))
    assert out.to_series().to_list() == [None, None, [3], [4, 5, 6, 10]]
    # Null rows are output as empty lists.
    assert out.to_series().list.explode().to_list() == [None, None, 3, 4, 5, 6, 10]


def test_concat_list_broadcast_null_scalar() -> None:
    df = pl.DataFrame({"a": [[1], [2], [3]]})
    out = df.select(pl.concat_list("a", pl.lit(None, dtype=pl.List(pl.Int64))))
    assert out.to_series().to_list() == [None, None, None]


def test_concat_list_all_scalars() -> None:
    df = pl.DataFrame({"x": [1, 2, 3]})
    out = df.select(pl.concat_list(pl.lit([1, 2]), pl.lit([3])), "x")
    assert out.to_series().to_list() == [[1, 2, 3]] * 3


@pytest.mark.parametrize(
    ("dtype", "a", "b"),
    [
        (pl.Boolean, [[True], [False, None]], [[None], [True]]),
        (pl.Binary, [[b"a"], [b"bc", None]], [[None], [b"d"]]),
        (pl.Array(pl.Int64, 2), [[[1, 2]], [[3, 4], None]], [[None], [[5, 6]]]),
        (pl.Null, [[None], [None, None]], [[None], []]),
    ],
)
def test_concat_list_inner_dtypes(
    dtype: pl.DataType, a: list[Any], b: list[Any]
) -> None:
    df = pl.DataFrame(
        {"a": a, "b": b}, schema={"a": pl.List(dtype), "b": pl.List(dtype)}
    )
    out = df.select(pl.concat_list("a", "b").alias("c"))
    assert out.schema["c"] == pl.List(dtype)
    assert out["c"].to_list() == [x + y for x, y in zip(a, b, strict=True)]


def test_concat_list_height_mismatch_raises() -> None:
    a = pl.Series("a", [[1], [2]])
    b = pl.Series("b", [[1], [2], [3]])
    with pytest.raises(ShapeError):
        pl.select(pl.concat_list(a, b))


def test_list_function() -> None:
    df = pl.LazyFrame(
        {
            "a": [1, 2, None],
            "b": [4, 5, 6],
            "c": [[1], [2, 3], None],
            "d": [[3, 4], [5], [6]],
        }
    )
    result = df.with_columns(a_b=pl.list("a", "b"), c_d=pl.list("c", "d"))
    expected = {
        "a": [1, 2, None],
        "b": [4, 5, 6],
        "c": [[1], [2, 3], None],
        "d": [[3, 4], [5], [6]],
        "a_b": [[1, 4], [2, 5], [None, 6]],
        "c_d": [[[1], [3, 4]], [[2, 3], [5]], [None, [6]]],
    }
    assert_frame_equal(result.collect(), pl.DataFrame(expected))
    assert result.collect().schema == result.collect_schema()


def test_list_function_w_scalars() -> None:
    df = pl.LazyFrame(
        {
            "a": [1, 2, None],
            "b": [4, 5, 6],
            "c": [[1], [2, 3], None],
            "d": [[3, 4], [5], [6]],
        }
    )
    result = df.with_columns(a_b_lit=pl.list("a", "b", pl.lit(3)))
    expected = {
        "a": [1, 2, None],
        "b": [4, 5, 6],
        "c": [[1], [2, 3], None],
        "d": [[3, 4], [5], [6]],
        "a_b_lit": [[1, 4, 3], [2, 5, 3], [None, 6, 3]],
    }
    assert_frame_equal(result.collect(), pl.DataFrame(expected))
    assert result.collect().schema == result.collect_schema()

    result = df.select(literals=pl.list(pl.lit(1), pl.lit(2)))
    expected = {"literals": [[1, 2]]}
    assert_frame_equal(
        result.collect(), pl.DataFrame(expected, schema={"literals": pl.List(pl.Int32)})
    )
    assert result.collect().schema == result.collect_schema()


def test_list_function_single_input_keeps_chunks() -> None:
    df = pl.concat([pl.DataFrame({"a": [1, 2]})] * 3, rechunk=False)
    assert df.select(pl.list("a")).n_chunks() == 3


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
def test_concat_list_dyn_literal_supertype(
    dtype: pl.DataType, value: Any, inner_dtype: pl.DataType
) -> None:
    lf = pl.LazyFrame(
        {
            "x": pl.Series([1, 2], dtype=dtype),
            "l": pl.Series([[1], [2, 3]], dtype=pl.List(dtype)),
        }
    )
    q = lf.select(
        a=pl.concat_list("x", pl.lit(value)),
        b=pl.concat_list(pl.lit(value), "x"),
        c=pl.concat_list("l", pl.lit(value)),
    )
    expected = pl.DataFrame(
        {
            "a": [[1, value], [2, value]],
            "b": [[value, 1], [value, 2]],
            "c": [[1, value], [2, 3, value]],
        },
        schema=dict.fromkeys("abc", pl.List(inner_dtype)),
    )
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)


def test_concat_list_dyn_literal_multiple_columns() -> None:
    lf = pl.LazyFrame(
        {
            "x": pl.Series([1], dtype=pl.UInt8),
            "y": pl.Series([2], dtype=pl.Int16),
        }
    )
    q = lf.select(a=pl.concat_list("x", "y", pl.lit(700)))
    expected = pl.DataFrame({"a": [[1, 2, 700]]}, schema={"a": pl.List(pl.Int16)})
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)


def test_concat_list_nested_dyn_literals() -> None:
    lf = pl.LazyFrame({"x": pl.Series([1], dtype=pl.UInt8)})
    q = lf.select(
        a=pl.concat_list("x", pl.concat_list(pl.lit(300), pl.lit(-1))),
        b=pl.concat_list(pl.concat_list(pl.lit(300), pl.lit(None)), "x"),
        c=pl.concat_list(
            "x", pl.concat_list(pl.concat_list(pl.lit(300), pl.lit(-1)), pl.lit(5))
        ),
        d=pl.concat_list("x", pl.concat_list("x", pl.lit(300))),
    )
    expected = pl.DataFrame(
        {
            "a": [[1, 300, -1]],
            "b": [[300, None, 1]],
            "c": [[1, 300, -1, 5]],
            "d": [[1, 1, 300]],
        },
        schema={
            "a": pl.List(pl.Int32),
            "b": pl.List(pl.Int32),
            "c": pl.List(pl.Int32),
            "d": pl.List(pl.UInt16),
        },
    )
    assert q.collect_schema() == expected.schema
    assert_frame_equal(q.collect(), expected)
