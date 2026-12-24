"""1D: bind weak arithmetic before coercion or optional simplification."""

import json
from decimal import Decimal as D

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from numeric_matrix import spark_expr
from typing_checks import check_sql


def bind(op, left, right, language="native"):
    return pl._plr._bind_arithmetic(language, op, left._pyexpr, right._pyexpr)


def check_bound(q, expected, *routes):
    def consume(call):
        result, events = pl._plr._with_arithmetic_consumer(call, trace=True)
        assert set(events) == set(routes), events
        return result

    assert consume(q.clone().collect_schema) == expected.schema
    for simplify in (False, True):
        flags = pl.QueryOptFlags(simplify_expression=simplify)
        result = consume(lambda: q.clone().collect(optimizations=flags))
        assert_frame_equal(result, expected, check_exact=True)


@pytest.mark.resolver_only
@pytest.mark.parametrize(
    ("value", "dtype"),
    [
        (-(2**63) - 1, pl.Int128),
        (-(2**63), pl.Int64),
        (-(2**31) - 1, pl.Int64),
        (-(2**31), pl.Int32),
        (2**31 - 1, pl.Int32),
        (2**31, pl.Int64),
        (2**63 - 1, pl.Int64),
        (2**63, pl.UInt64),
        (2**64 - 1, pl.UInt64),
        (2**64, pl.Int128),
        (1.5, pl.Float64),
    ],
)
def test_standalone_default(value, dtype):
    # LIT-001: neither argument supplies a concrete peer.
    x = pl.lit(value)
    assert bind("floor_div", x, x) == ("Typed", (dtype, dtype, dtype))


@pytest.mark.resolver_only
def test_original_operands():
    u = pl.lit(1, pl.UInt8)
    assert bind("add", u, pl.lit(256)) == ("Typed", (pl.UInt8, pl.UInt16, pl.UInt16))
    assert bind("add", u, pl.lit(1, pl.Int32)) == (
        "Typed",
        (pl.UInt8, pl.Int32, pl.Int32),
    )
    assert bind("add", pl.lit(300), pl.lit(-1)) == ("Weak", 299)
    assert bind("mul", pl.lit(1.5), pl.lit(2)) == ("Weak", 3.0)
    assert bind("add", pl.lit(2**127 - 1), pl.lit(1))[0] == "Invalid"
    f = pl.lit(3, pl.Float32)
    exact = pl.sql_expr("1.20")
    assert bind("mul", exact, f, "sql") == ("Typed", (pl.Float32,) * 3)
    assert bind("mul", exact, f) == (
        "Typed",
        (pl.Decimal(3, 2), pl.Float32, pl.Float64),
    )
    assert bind("add", u, pl.lit(1), "spark")[0] == "Unsupported"


@pytest.mark.parametrize(
    ("value", "dtype", "total"),
    [
        (1, pl.UInt8, 0),
        (255, pl.UInt8, 254),
        (256, pl.UInt16, 511),
        (-1, pl.Int16, 254),
        (2**32, pl.UInt64, 2**32 + 255),
        (2**64, pl.UInt128, 2**64 + 255),
    ],
)
def test_fit_both_orders(value, dtype, total):
    x = pl.col("x")
    lf = pl.LazyFrame({"x": [255, None]}, schema={"x": pl.UInt8})
    out = pl.Series([total, None], dtype=dtype)
    check_bound(
        lf.select(left=value + x, right=x + value),
        pl.DataFrame({"left": out, "right": out}),
        "native",
        "weak int",
    )


@pytest.mark.parametrize(
    ("child", "published", "value", "parent", "total"),
    [
        (pl.lit(300) + pl.lit(-1), pl.Int32, 299, pl.UInt16, 554),
        (pl.lit(-300) + pl.lit(301), pl.Int32, 1, pl.UInt8, 0),
        (pl.lit(2**31 - 1) + 1, pl.Int64, 2**31, pl.UInt32, 2**31 + 255),
        (pl.lit(2**63 - 1) + 1, pl.UInt64, 2**63, pl.UInt64, 2**63 + 255),
        (pl.lit(2**31 - 1) * 2, pl.Int64, 2**32 - 2, pl.UInt32, 253),
        (pl.lit(300) - 299, pl.Int32, 1, pl.UInt8, 0),
    ],
)
def test_folded_shared_child(child, published, value, parent, total):
    # LIT-002: publishing one use must not choose the type of the other two.
    lf = pl.LazyFrame({"x": [255]}, schema={"x": pl.UInt8})
    x = pl.col("x")
    q = lf.select(child=child, left=child + x, right=x + child.alias("other"))
    expected = pl.DataFrame(
        {"child": [value], "left": [total], "right": [total]},
        schema={"child": published, "left": parent, "right": parent},
    )
    check_bound(q, expected, "native", "weak int", "weak result")


def test_use_site_and_publication():
    x, f = pl.col("x"), pl.col("f")
    lf = pl.LazyFrame({"x": [255], "f": [3.0]}, schema={"x": pl.UInt8, "f": pl.Float32})
    one = pl.lit(1)
    q = lf.with_columns(published=one).select(
        weak=x + one,
        wrapped=x + one.sort(),
        magnitude=x + pl.lit(-1).abs(),
        typed=x + pl.lit(1, pl.Int32),
        cast=x + one.cast(pl.Int32),
        published=x + pl.col("published"),
        fractional=one.abs() / f,
        typed_div=pl.lit(1, pl.Int32) / f,
        widened=(one / f).cast(pl.Float64),
        default=pl.lit(5) // 2,
        overflow=pl.lit(2**31 - 1, pl.Int32) + 1,
    )
    expected = pl.DataFrame(
        {
            "weak": [0],
            "wrapped": [0],
            "magnitude": [0],
            "typed": [256],
            "cast": [256],
            "published": [256],
            "fractional": [0.3333333432674408],
            "typed_div": [1 / 3],
            "widened": [0.3333333432674408],
            "default": [2],
            "overflow": [-(2**31)],
        },
        schema_overrides={
            "weak": pl.UInt8,
            "wrapped": pl.UInt8,
            "magnitude": pl.UInt8,
            "typed": pl.Int32,
            "cast": pl.Int32,
            "published": pl.Int32,
            "fractional": pl.Float32,
            "default": pl.Int32,
            "overflow": pl.Int32,
        },
    )
    for query in (q, pl.LazyFrame.deserialize(q.serialize())):
        check_bound(query, expected, "native", "weak int")


def test_composed_wrappers():
    f = pl.col("f")
    child = pl.lit(-1.0).abs().sort() + pl.lit(2).sort().abs()
    lf = pl.LazyFrame({"f": [1.0]}, schema={"f": pl.Float32})
    q = lf.select(weak=child + f, strong=child.cast(pl.Float64) + f)
    expected = pl.DataFrame(
        {"weak": [4.0], "strong": [4.0]}, schema_overrides={"weak": pl.Float32}
    )
    check_bound(q, expected, "native", "weak float", "weak int", "weak result")


@pytest.mark.parametrize(("bits", "dtype"), [(31, pl.Int64), (63, pl.UInt64)])
def test_magnitude_before_publication(bits, dtype):
    n = 2**bits
    child = pl.lit(-n).abs()
    lf = pl.LazyFrame({"x": [1]}, schema={"x": pl.UInt8})
    q = lf.select(alone=child, cast=child.cast(pl.Int128), plus=child + pl.col("x"))
    expected = pl.DataFrame(
        {"alone": [n], "cast": [n], "plus": [n + 1]},
        schema={
            "alone": dtype,
            "cast": pl.Int128,
            "plus": pl.UInt32 if bits == 31 else pl.UInt64,
        },
    )
    check_bound(q, expected, "native", "weak int")


def test_fusion_of_bound_product():
    # operations/arithmetic/test_arithmetic.py::test_fused_arithm
    a, b, c = pl.col("a"), pl.col("b"), pl.col("c")
    lf = pl.LazyFrame({"a": [2], "b": [3], "c": [4]})
    q = lf.select(fused=a * b + c, scalar=pl.lit(1) * 2 - c)
    plan, _ = pl._plr._with_arithmetic_consumer(q.explain)
    assert ".fma(" in plan and '2 - col("c")' in plan
    check_bound(
        q,
        pl.DataFrame({"fused": [10], "scalar": [-2]}),
        "native",
        "weak int",
        "weak result",
    )


@pytest.mark.parametrize(("width", "dtype"), [(24, pl.Float32), (53, pl.Float64)])
@pytest.mark.parametrize("delta", [-1, 0, 1])
def test_float_boundary(width, dtype, delta):
    n = 2**width + delta
    f = pl.col("f")
    lf = pl.LazyFrame({"f": [0.0]}, schema={"f": dtype})
    rounded = float(2**width + min(delta, 0))
    check_bound(
        lf.select(a=n + f, b=f + n, c=pl.lit(n, pl.Int64) + f),
        pl.DataFrame(
            {"a": [rounded], "b": [rounded], "c": [float(n)]},
            schema_overrides={"a": dtype, "b": dtype},
        ),
        "native",
        "weak int",
    )


@pytest.mark.parametrize("value", [1.5, float("nan"), float("inf"), -float("inf")])
def test_float_binding(value):
    f = pl.col("f")
    q = pl.LazyFrame({"f": [3.0]}, schema={"f": pl.Float32}).select(
        left=value / f, right=f / value, typed=pl.lit(value, pl.Float64) / f
    )
    expected = pl.DataFrame(
        {"left": [value / 3], "right": [3 / value], "typed": [value / 3]},
        schema_overrides={"left": pl.Float32, "right": pl.Float32},
    )
    check_bound(q, expected, "native", "weak float")


@pytest.mark.parametrize(
    ("expr", "message"),
    [
        (pl.lit(2**127 - 1) + 1, "weak integer"),
        (pl.lit(-(2**127)) - 1, "weak integer"),
        (pl.lit(2**100) * 2**40, "weak integer"),
        (pl.col("d") + 10**38, "precision 38"),
        (10**38 * pl.col("d"), "precision 38"),
    ],
)
def test_rejection_never_retries(expr, message):
    q = pl.LazyFrame(schema={"d": pl.Decimal(38, 2)}).select(expr)
    with pytest.raises(pl.exceptions.InvalidOperationError, match=message):
        pl._plr._with_arithmetic_consumer(q.collect_schema)


@pytest.mark.parametrize(
    ("token", "descriptor", "dtype", "value", "route"),
    [
        (
            "1.20",
            {"Scalar": {"Decimal": [120, 3, 2]}},
            pl.Decimal(38, 4),
            D("1.4760"),
            "sql decimal",
        ),
        (
            "1.2",
            {"Scalar": {"Decimal": [12, 2, 1]}},
            pl.Decimal(38, 3),
            D("1.476"),
            "sql decimal",
        ),
        ("1.20e0", {"Dyn": {"Float": 1.2}}, pl.Float64, 1.23 * 1.2, "weak float"),
    ],
)
def test_sql_spelling(token, descriptor, dtype, value, route):
    df = pl.DataFrame({"d": [D("1.23"), None]}, schema={"d": pl.Decimal(10, 2)})
    for text in (f"d * {token}", f"{token} * d"):
        expr = pl.sql_expr(text)
        args = json.loads(expr.meta.serialize(format="json"))["Function"]["input"]
        assert {"Literal": descriptor} in args
        check_bound(
            df.lazy().select(out=expr),
            pl.DataFrame({"out": [value, None]}, schema={"out": dtype}),
            "sql",
            route,
        )
        pl._plr._with_arithmetic_consumer(
            lambda: check_sql(df, text, dtype, [(value,), (None,)])
        )


def test_decimal_context_and_cast():
    f = pl.col("f")
    lf = pl.LazyFrame({"f": [3.0]}, schema={"f": pl.Float32})
    q = lf.select(
        exact=pl.sql_expr("f * 1.20"),
        reverse=pl.sql_expr("1.20 * f"),
        cast=pl.sql_expr("f * CAST(1.20 AS DECIMAL(3,2))"),
        native=f * pl.lit(D("1.20")),
        typed=f * pl.lit(D("1.20"), pl.Decimal(3, 2)),
    )
    expected = pl.DataFrame(
        {
            "exact": [3.6000001430511475],
            "reverse": [3.6000001430511475],
            "cast": [3.0 * 1.2],
            "native": [3.0 * 1.2],
            "typed": [3.0 * 1.2],
        },
        schema_overrides={"exact": pl.Float32, "reverse": pl.Float32},
    )
    check_bound(q, expected, "native", "sql", "sql decimal")


def test_decimal_limit():
    lf = pl.LazyFrame({"d": [D(1)]}, schema={"d": pl.Decimal(1, 0)})
    tiny = "0." + "0" * 37 + "1"
    q = lf.select(out=pl.sql_expr(f"d * {tiny}"))
    check_bound(
        q,
        pl.DataFrame({"out": [D(tiny)]}, schema={"out": pl.Decimal(38, 38)}),
        "sql",
        "sql decimal",
    )
    invalid = pl.LazyFrame(schema={"d": pl.Decimal(2, 1)}).select(
        pl.sql_expr(f"d * {tiny}")
    )
    with pytest.raises(pl.exceptions.InvalidOperationError, match="scale 39"):
        pl._plr._with_arithmetic_consumer(invalid.collect_schema)


def test_exact_integer_binding():
    d = pl.col("d")
    lf = pl.LazyFrame({"d": [D(1), None]}, schema={"d": pl.Decimal(1, 0)})
    n = 10**38 - 1
    q = lf.select(left=n * d, right=d * n, typed=d * pl.lit(n, pl.Int128))
    values = pl.Series([D(n), None], dtype=pl.Decimal(38, 0))
    expected = pl.DataFrame({"left": values, "right": values, "typed": values})
    check_bound(q, expected, "native", "weak int")


def test_spark_typed_input():
    # The Spark capture uses lit(2) of type Integer, not a native weak 2.
    x = pl.col("x")
    two = pl.lit(2, pl.Int32)
    lf = pl.LazyFrame({"x": [127]}, schema={"x": pl.Int8})
    q = lf.select(left=spark_expr("add", two, x), right=spark_expr("add", x, two))
    expected = pl.DataFrame(
        {"left": [129], "right": [129]}, schema={"left": pl.Int32, "right": pl.Int32}
    )
    check_bound(q, expected, "spark")
    with pytest.raises(pl.exceptions.InvalidOperationError, match="concrete numeric"):
        lf.select(spark_expr("add", x, pl.lit(2))).collect_schema()
