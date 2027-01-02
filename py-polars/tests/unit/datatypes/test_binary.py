import operator
from collections.abc import Callable

import pytest

import polars as pl
from polars.testing import assert_frame_equal


def test_binary_filter() -> None:
    df = pl.DataFrame(
        {
            "name": ["a", "b", "c", "d"],
            "content": [b"aa", b"aaabbb", b"aa", b"\xc6i\xea"],
        }
    )
    assert df.filter(pl.col("content") == b"\xc6i\xea").to_dict(as_series=False) == {
        "name": ["d"],
        "content": [b"\xc6i\xea"],
    }


def test_binary_to_list() -> None:
    data = {"binary": [b"\xfd\x00\xfe\x00\xff\x00", b"\x10\x00\x20\x00\x30\x00"]}
    schema = {"binary": pl.Binary}

    print(pl.DataFrame(data, schema))
    df = pl.DataFrame(data, schema).with_columns(
        pl.col("binary").cast(pl.List(pl.UInt8))
    )

    expected = pl.DataFrame(
        {"binary": [[253, 0, 254, 0, 255, 0], [16, 0, 32, 0, 48, 0]]},
        schema={"binary": pl.List(pl.UInt8)},
    )
    print(df)
    assert_frame_equal(df, expected)


def test_string_to_binary() -> None:
    s = pl.Series("data", ["", None, "\x01\x02"])

    assert s.cast(pl.Binary).to_list() == [b"", None, b"\x01\x02"]
    assert s.cast(pl.Binary).cast(pl.Utf8).to_list() == ["", None, "\x01\x02"]


@pytest.mark.parametrize(
    "op",
    [
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.floordiv,
        operator.mod,
        operator.and_,
        operator.or_,
        operator.xor,
    ],
    ids=["add", "sub", "mul", "truediv", "floordiv", "mod", "and", "or", "xor"],
)
@pytest.mark.parametrize("other", ["b", "i", "lit"])
def test_binary_arithmetic_raises_in_schema_30621(
    op: Callable[[pl.Expr, pl.Expr], pl.Expr], other: str
) -> None:
    if op is operator.add and other == "b":
        pytest.skip("Binary + Binary is concatenation")

    lf = pl.LazyFrame({"b": [b"x"], "i": [2]})
    b = pl.col("b")
    rhs = pl.lit(2) if other == "lit" else pl.col(other)

    for expr in (op(b, rhs), op(rhs, b)):
        with pytest.raises(
            (pl.exceptions.InvalidOperationError, pl.exceptions.SchemaError)
        ):
            lf.select(expr).collect_schema()


def test_binary_add_binary_schema_30621() -> None:
    lf = pl.LazyFrame({"b": [b"x"]}).select(pl.col("b") + pl.col("b"))
    assert lf.collect_schema()["b"] == pl.Binary
    assert lf.collect()["b"].to_list() == [b"xx"]


def test_binary_to_string_ignores_bytes_under_nulls() -> None:
    pa = pytest.importorskip("pyarrow")
    offsets = pa.array([0, 1, 2], pa.int32()).buffers()[1]
    validity = pa.py_buffer(bytes([0b01]))
    arr = pa.Array.from_buffers(
        pa.binary(), 2, [validity, offsets, pa.py_buffer(b"a\xff")]
    )
    df = pl.from_arrow(pa.table({"b": arr}))
    assert isinstance(df, pl.DataFrame)
    lf = df.lazy()
    q = lf.select(pl.col("b").cast(pl.String), f=pl.format("{:s}", "b"))
    for engine in ("in-memory", "streaming"):
        assert q.collect(engine=engine).rows() == [("a", "a"), (None, None)]

    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="conversion from `binary` to `str`"
    ):
        pl.Series([b"\xff", None]).cast(pl.String)


def test_binary_to_string_non_strict_invalid_utf8() -> None:
    s = pl.Series("a", [b"\xff", b"a", None, b"b\xfe"])
    expected = [None, "a", None, None]
    assert s.cast(pl.String, strict=False).to_list() == expected
    q = pl.LazyFrame({"a": s}).select(pl.col("a").cast(pl.String, strict=False))
    for engine in ("in-memory", "streaming"):
        assert q.collect(engine=engine)["a"].to_list() == expected

    nested = pl.Series([[b"a", b"\xff"]]).cast(pl.List(pl.String), strict=False)
    assert nested.to_list() == [["a", None]]

    as_struct = s.cast(pl.Struct({"x": pl.String}), strict=False)
    assert as_struct.struct.field("x").to_list() == expected


def test_pivot_binary_on_raises_on_invalid_utf8() -> None:
    df = pl.DataFrame({"a": [b"ok", b"\xff"], "x": [1, 2]})
    with pytest.raises(
        pl.exceptions.InvalidOperationError, match="conversion from `binary` to `str`"
    ):
        df.pivot(on="a", values="x", index="x")
