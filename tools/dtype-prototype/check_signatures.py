import pytest
from _dtype_prototype import resolve
from harness import assert_typed, observe

import polars as pl


@pytest.mark.parametrize(("dtype", "index"), [(pl.Int16, -1), (pl.UInt64, 0)])
def test_list_get_nested(dtype, index):
    element = pl.Struct({"xs": pl.Array(pl.Int32, 2)})
    df = pl.DataFrame(
        {"items": [[{"xs": [1, 2]}]], "i": [index]},
        schema={"items": pl.List(element), "i": dtype},
    )
    q = df.lazy().select(out=pl.col("items").list.get(pl.col("i")))
    result = assert_typed(observe(df, ["items", "i"], "list.get", q), element)
    assert result.to_list() == [{"xs": [1, 2]}]


def test_list_get_does_not_match_array():
    df = pl.DataFrame(
        {"a": [[1]], "i": [0]}, schema={"a": pl.Array(pl.Int32, 1), "i": pl.Int32}
    )
    q = df.lazy().select(out=pl.col("a").list.get("i"))
    spec, plan, result = observe(df, ["a", "i"], "list.get", q)
    assert spec == ("invalid", None, "operand[0]: list.get requires a list")
    assert isinstance(plan, pl.exceptions.InvalidOperationError)
    assert isinstance(result, pl.exceptions.InvalidOperationError)


def test_list_get_coerced_index_is_uncovered():
    df = pl.DataFrame(
        {"a": [[7]], "i": [0.5]}, schema={"a": pl.List(pl.Int16), "i": pl.Float64}
    )
    q = df.lazy().select(out=pl.col("a").list.get("i"))
    spec, plan, result = observe(df, ["a", "i"], "list.get", q)
    assert spec[0] == "unsupported"
    assert plan.is_(pl.Int16) and result.dtype.is_(pl.Int16)
    assert result.to_list() == [7]


@pytest.mark.parametrize(
    ("left", "right", "out", "value"),
    [
        (pl.Int32, pl.Int32, pl.Int32, 1),
        (pl.Int64, pl.Int32, pl.Int64, 1),
        (pl.Int32, pl.Int64, pl.Int64, 1),
        (pl.Int64, pl.Int64, pl.Int64, 1),
        (pl.Array(pl.Int32, 4), pl.Array(pl.Int64, 4), pl.Array(pl.Int64, 4), [1] * 4),
        (
            pl.Array(pl.Int64, (2, 1)),
            pl.Array(pl.Int32, (2, 1)),
            pl.Array(pl.Int64, (2, 1)),
            [[1], [1]],
        ),
    ],
)
def test_add(left, right, out, value):
    df = pl.DataFrame({"a": [value], "b": [value]}, schema={"a": left, "b": right})
    q = df.lazy().select(out=pl.col("a") + pl.col("b"))
    assert_typed(observe(df, ["a", "b"], "add", q), out)


@pytest.mark.parametrize(
    ("left", "right", "a", "b", "path"),
    [
        (4, 8, [1] * 4, [1] * 8, ""),
        ((2, 2), (2, 1), [[1, 1]] * 2, [[1]] * 2, "element: "),
    ],
    ids=["outer-width", "inner-width"],
)
def test_array_add_width_mismatch(left, right, a, b, path):
    df = pl.DataFrame(
        {"a": [a], "b": [b]},
        schema={"a": pl.Array(pl.Int32, left), "b": pl.Array(pl.Int64, right)},
    )
    q = df.lazy().select(out=pl.col("a") + pl.col("b"))
    spec, plan, result = observe(df, ["a", "b"], "add", q)
    assert spec == ("invalid", None, f"{path}array add requires equal widths")
    assert isinstance(result, pl.exceptions.InvalidOperationError)
    assert "differing dtypes" in str(result)
    if pl.Array(pl.Int64, left).is_(plan):
        pytest.xfail(
            "unequal-width add plans the left shape; execution rejects the pair"
        )
    assert isinstance(plan, pl.exceptions.InvalidOperationError)


@pytest.mark.resolver_only
@pytest.mark.parametrize(
    ("left", "right"),
    [
        (pl.Int32, 1),
        (pl.Array(pl.Int64, 4), pl.Int32),
        (pl.Array(pl.Float32, 2), pl.Array(pl.Float32, 2)),
        (pl.List(pl.Int32), pl.List(pl.Int32)),
    ],
)
def test_add_uncovered(left, right):
    assert resolve("add", [left, right])[0] == "unsupported"


def test_field_selects_by_static_name():
    element = pl.List(pl.Int16)
    df = pl.DataFrame(
        {"s": [{"x": True, "y": [2]}]},
        schema={"s": pl.Struct({"x": pl.Boolean, "y": element})},
    )
    q = df.lazy().select(out=pl.col("s").struct.field("y"))
    result = assert_typed(observe(df, ["s"], "struct.field", q, field="y"), element)
    assert result.to_list() == [[2]]


@pytest.mark.resolver_only
def test_field_requires_static_name():
    with pytest.raises(TypeError, match="field"):
        resolve("struct.field", [pl.Struct({"x": pl.Int64})], field=0)
