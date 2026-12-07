"""Opt-in differential checks; see README.md for building the private test module."""

import sys

import pytest
from _dtype_prototype import resolve

import polars as pl


def observe(df, operands, operation, query, **params):
    # Read the columns on the source frame, never the types of rewritten expressions.
    schema = df.schema
    spec = resolve(operation, [schema[name] for name in operands], **params)
    execution = query.clone()
    try:
        planned = query.collect_schema()["out"]
    except pl.exceptions.PolarsError as exc:
        planned = exc
    try:
        result = execution.collect()["out"]
    except pl.exceptions.PolarsError as exc:
        result = exc
    return spec, planned, result


def assert_typed(observed, expected):
    spec, planned, result = observed
    status, dtype, reason = spec
    assert status == "typed" and expected.is_(dtype) and reason is None, observed
    assert expected.is_(planned), observed
    assert isinstance(result, pl.Series) and expected.is_(result.dtype), observed
    return result


@pytest.mark.parametrize(
    ("left", "right", "out"),
    [
        (pl.Float32, pl.Float32, pl.Float32),
        (pl.Float32, pl.Float64, pl.Float64),
        (pl.Float64, pl.Float32, pl.Float64),
    ],
)
@pytest.mark.parametrize("grouped", [False, True])
def test_cov_30262(left, right, out, grouped):
    # https://github.com/pola-rs/polars/pull/30262
    df = pl.DataFrame({"a": [1, 2], "b": [4, 6]}, schema={"a": left, "b": right})
    expr = pl.cov("a", "b").alias("out")
    lf = df.lazy()
    query = lf.group_by(pl.lit(1).alias("g")).agg(expr) if grouped else lf.select(expr)
    result = assert_typed(observe(df, ["a", "b"], "cov", query), out)
    assert result.to_list() == [1.0]


@pytest.mark.parametrize(
    ("left", "right", "out"),
    [
        (pl.Int8, pl.Int16, pl.Int64),
        (pl.Int16, pl.Int8, pl.Int64),
        (pl.UInt8, pl.UInt16, pl.Int64),
        (pl.Int32, pl.Int32, pl.Int32),
        (pl.Float32, pl.Float64, pl.Float64),
    ],
)
def test_array_dot(left, right, out):
    df = pl.DataFrame(
        {"a": [[1, 2]], "b": [[3, 4]]},
        schema={"a": pl.Array(left, 2), "b": pl.Array(right, 2)},
    )
    q = df.lazy().select(out=pl.col("a").arr.dot("b"))
    assert assert_typed(observe(df, ["a", "b"], "arr.dot", q), out).to_list() == [11]


def test_concat_width_and_element():
    inner = pl.List(pl.Int32)
    df = pl.DataFrame(
        {"a": [[[1], [2]]], "b": [[3]], "c": [[]]},
        schema={"a": pl.Array(inner, 2), "b": inner, "c": pl.Array(inner, 0)},
    )
    q = df.lazy().select(out=pl.concat_arr("a", "b", "c"))
    observed = observe(df, ["a", "b", "c"], "concat_arr", q)
    assert assert_typed(observed, pl.Array(inner, 3)).to_list() == [[[1], [2], [3]]]


@pytest.mark.parametrize("rows", [[[0, 0], [3, 4]], [[0, 0], None], [[0, 0]]])
def test_list_to_array_slice_16540(rows):
    # https://github.com/pola-rs/polars/pull/16733
    df = pl.DataFrame({"a": rows}, schema={"a": pl.List(pl.Float32)}).slice(1)
    q = df.lazy().select(out=pl.col("a").list.to_array(2))
    result = assert_typed(
        observe(df, ["a"], "list.to_array", q, width=2), pl.Array(pl.Float32, 2)
    )
    assert result.to_list() == rows[1:]


def test_wrong_row_width_is_not_a_type_error():
    df = pl.DataFrame({"a": [[1]]}, schema={"a": pl.List(pl.Int64)})
    q = df.lazy().select(out=pl.col("a").list.to_array(2))
    spec, planned, result = observe(df, ["a"], "list.to_array", q, width=2)
    out = pl.Array(pl.Int64, 2)
    assert spec == ("typed", out, None)
    assert out.is_(planned)
    assert isinstance(result, pl.exceptions.ComputeError), result
    assert "specified width" in str(result)


@pytest.mark.parametrize(
    ("operation", "right", "expr", "error", "reason"),
    [
        (
            "arr.dot",
            pl.Array(pl.Int8, 3),
            pl.col("a").arr.dot("b"),
            pl.exceptions.ShapeError,
            "equal widths",
        ),
        (
            "concat_arr",
            pl.Array(pl.Int16, 2),
            pl.concat_arr("a", "b"),
            pl.exceptions.SchemaError,
            "element dtypes",
        ),
    ],
)
def test_invalid_even_when_empty(operation, right, expr, error, reason):
    df = pl.DataFrame(schema={"a": pl.Array(pl.Int8, 2), "b": right})
    q = df.lazy().select(out=expr)
    spec, planned, result = observe(df, ["a", "b"], operation, q)
    assert spec[0] == "invalid" and reason in spec[2], spec
    assert isinstance(planned, error), planned
    assert isinstance(result, error), result


def test_unsupported_is_not_rejection():
    df = pl.DataFrame(
        {"a": [[1]], "b": [[2]]},
        schema={"a": pl.Array(pl.UInt64, 1), "b": pl.Array(pl.Int64, 1)},
    )
    q = df.lazy().select(out=pl.col("a").arr.dot("b"))
    spec, planned, result = observe(df, ["a", "b"], "arr.dot", q)
    assert spec[0] == "unsupported", spec
    assert pl.Int128.is_(planned)
    assert result.dtype.is_(pl.Int128)


def test_resolver_boundaries():
    assert resolve("concat_arr", [pl.List(pl.Unknown)])[0] == "unsupported"
    assert resolve("concat_arr", [pl.List(pl.Array)])[0] == "unsupported"
    assert resolve("list.to_array", [pl.List], width=2)[0] == "unsupported"
    assert resolve("list.to_array", [pl.List(pl.Null)], width=2) == (
        "typed",
        pl.Array(pl.Null, 2),
        None,
    )
    struct = pl.Struct({"x": pl.Int32})
    for dtype in pl.DataFrame(schema={"a": struct, "b": pl.List(struct)}).dtypes:
        assert resolve("concat_arr", [dtype])[0] == "unsupported"
    assert resolve("concat_arr", [pl.Binary])[0] == "unsupported"
    assert resolve("unknown_op", [pl.Int64])[0] == "unsupported"
    assert resolve("concat_arr", [])[0] == "invalid"
    assert resolve("arr.dot", [pl.Array(pl.Int64, 2)])[0] == "invalid"
    assert resolve("list.to_array", [pl.Int64], width=1)[0] == "invalid"
    assert resolve("concat_arr", [pl.Null, pl.Null]) == (
        "typed",
        pl.Array(pl.Null, 2),
        None,
    )
    wide = pl.Array(pl.Int32, sys.maxsize)
    assert resolve("concat_arr", [wide, wide, wide]) == (
        "invalid",
        None,
        "array width overflow",
    )
    with pytest.raises(ValueError, match="width is required"):
        resolve("list.to_array", [pl.List(pl.Int64)])


def test_unmaterialized_literal_31298():
    # https://github.com/pola-rs/polars/issues/31298
    df = pl.DataFrame({"x": [1]}, schema={"x": pl.UInt8})
    assert resolve("concat_arr", [df.schema["x"], pl.Unknown]) == (
        "unsupported",
        None,
        "unresolved input",
    )
    typed = df.lazy().select(out=pl.concat_arr("x", pl.lit(1, pl.UInt8)))
    assert resolve("concat_arr", [df.schema["x"], pl.UInt8]) == (
        "typed",
        pl.Array(pl.UInt8, 2),
        None,
    )
    assert typed.collect_schema()["out"].is_(pl.Array(pl.UInt8, 2))
    assert typed.collect()["out"].to_list() == [[1, 1]]
    q = df.lazy().select(out=pl.concat_list("x", pl.lit(700)))
    planned, actual = q.collect_schema()["out"], q.clone().collect().schema["out"]
    if planned.is_(pl.List(pl.UInt16)) and actual.is_(pl.List(pl.Int32)):
        pytest.xfail("#31298: literal 700 plans List(UInt16), returns List(Int32)")
    assert planned.is_(actual), (planned, actual)
