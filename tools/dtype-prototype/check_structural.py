import pytest
from _dtype_prototype import resolve
from harness import assert_typed, observe

import polars as pl


def test_struct_field():
    df = pl.DataFrame(
        {"s": [{"x": [2]}]}, schema={"s": pl.Struct({"x": pl.List(pl.Int16)})}
    )
    for field in ("x", "missing"):
        q = df.lazy().select(out=pl.col("s").struct.field(field))
        observed = observe(df, ["s"], "struct.field", q, field=field)
        if field == "x":
            assert assert_typed(observed, pl.List(pl.Int16)).to_list() == [[2]]
        else:
            spec, plan, result = observed
            assert spec[0] == "invalid"
            assert isinstance(plan, pl.exceptions.StructFieldNotFoundError)
            assert isinstance(result, pl.exceptions.StructFieldNotFoundError)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"a": pl.Int64, "b": pl.Int32}, {"a": 1, "b": 2}),
        ({"b": pl.Int32, "a": pl.Int64}, {"b": 2, "a": 1}),
        ({"b": pl.Int32, "c": pl.Int64}, {"b": 2, "c": None}),
    ],
)
def test_nested_struct_cast_28587(strict, fields, expected):
    src = pl.List(pl.Struct({"a": pl.Int16, "b": pl.Int32}))
    target = pl.List(pl.Struct(fields))
    df = pl.DataFrame({"s": [[{"a": 1, "b": 2}]]}, schema={"s": src})
    q = df.lazy().select(out=pl.col("s").cast(target, strict=strict))
    observed = observe(df, ["s"], "cast", q, target=target, strict=strict)
    if strict and list(fields) != ["a", "b"]:
        spec, plan, result = observed
        assert spec[0] == "invalid" and "field" in spec[2]
        assert isinstance(result, pl.exceptions.InvalidOperationError)
        assert "field name mismatch" in str(result)
        if target.is_(plan):
            pytest.xfail(
                "#28587: strict nested struct mismatch rejected at collection, not planning"
            )
        assert isinstance(plan, pl.exceptions.InvalidOperationError)
    else:
        assert assert_typed(observed, target).to_list() == [[expected]]


@pytest.mark.resolver_only
def test_cast_coverage():
    assert resolve("cast", [pl.List(pl.Int8)], target=pl.List)[0] == "unsupported"
    assert (
        resolve("cast", [pl.Int8], target=pl.Struct({"b": pl.Int8}))[0] == "unsupported"
    )
    dup = pl.Struct({"x": pl.Int32})
    dup.fields.append(pl.Field("x", pl.Int16))
    with pytest.raises(ValueError, match="duplicate struct field"):
        resolve("struct.field", [dup], field="x")
    assert (
        resolve("struct.field", [pl.Struct({"x": pl.Int8})], field="*")[0]
        == "unsupported"
    )
