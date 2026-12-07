import pytest
from harness import assert_typed, observe

import polars as pl


@pytest.mark.parametrize(
    ("signed", "unsigned", "element"),
    [
        (pl.Int8, pl.UInt8, pl.Int16),
        (pl.Int16, pl.UInt16, pl.Int32),
        (pl.Int32, pl.UInt32, pl.Int64),
        (pl.Int64, pl.UInt64, pl.Int128),
    ],
)
def test_concat_list_signed_unsigned_width(signed, unsigned, element):
    df = pl.DataFrame({"a": [-1], "b": [2]}, schema={"a": signed, "b": unsigned})
    for cols, values in ((["a", "b"], [-1, 2]), (["b", "a"], [2, -1])):
        q = df.lazy().select(out=pl.concat_list(cols))
        observed = observe(df, cols, "concat_list", q)
        assert assert_typed(observed, pl.List(element)).to_list() == [values]


def test_cov_window():
    df = pl.DataFrame(
        {"g": [1, 1, 2], "a": [1, 2, 1], "b": [4, 6, 9]},
        schema={"g": pl.Int32, "a": pl.Float32, "b": pl.Float64},
    )
    q = df.lazy().select(out=pl.cov("a", "b").over("g"))
    result = assert_typed(observe(df, ["a", "b"], "cov", q), pl.Float64)
    assert result.to_list() == [1.0, 1.0, None]


def test_field_inside_list_eval():
    df = pl.DataFrame(
        {"s": [[{"a": [1, 2]}, None], None]},
        schema={"s": pl.List(pl.Struct({"a": pl.Array(pl.Int8, 2)}))},
    )
    q = df.lazy().select(out=pl.col("s").list.eval(pl.element().struct.field("a")))
    receiver = df.schema["s"].inner
    spec, plan, result = observe(df, [receiver], "struct.field", q, field="a")
    field = pl.Array(pl.Int8, 2)
    assert spec == ("typed", field, None)
    # list.eval packages the field result once per input list.
    assert plan.is_(pl.List(field)) and result.dtype.is_(pl.List(field))
    assert result.to_list() == [[[1, 2], None], None]


@pytest.mark.parametrize("rows", [[], [None]])
def test_strict_cast_on_empty_or_all_null(rows):
    src = pl.List(pl.Struct({"a": pl.Int16}))
    target = pl.List(pl.Struct({"b": pl.Int32}))
    df = pl.DataFrame({"s": rows}, schema={"s": src})
    q = df.lazy().select(out=pl.col("s").cast(target))
    spec, plan, result = observe(df, ["s"], "cast", q, target=target)
    assert spec[0] == "invalid" and "ordered fields" in spec[2]
    if target.is_(plan) and isinstance(result, pl.Series):
        assert target.is_(result.dtype) and result.to_list() == rows
        pytest.xfail(
            "#28587: empty/all-null input bypasses strict nested field rejection"
        )
    assert isinstance(plan, pl.exceptions.InvalidOperationError)
    assert isinstance(result, pl.exceptions.InvalidOperationError)
