"""Exercise the typed Rust expressions without starting a Spark session."""

from decimal import Decimal as D

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from numeric_matrix import CASES, inputs, projection, spark_expr
from spark_reference import EXAMPLES


@pytest.fixture(scope="module")
def frame():
    return inputs()


@pytest.mark.parametrize("language", ["native", "sql"])
@pytest.mark.parametrize("name", [name for name in CASES if "_column_" in name])
def test_column_consumer_matches_legacy(frame, language, name):
    op, a, b = CASES[name]
    status, dtype = pl._plr._resolve_arithmetic(
        language, op, frame.schema[a], frame.schema[b]
    )
    assert status == "Typed"
    q = frame.lazy().select(out=projection(CASES[name], language))
    expected = q.collect()
    result, events = pl._plr._with_arithmetic_consumer(q.collect, trace=True)
    # SQL emits ordinary binary nodes for + and - between columns.
    route = "native" if op in {"add", "sub"} else language
    assert set(events) == {route}
    assert result.schema == {"out": dtype}
    assert_frame_equal(result, expected, check_exact=True)


@pytest.mark.parametrize("name", CASES)
def test_spark_matrix(frame, name):
    case = CASES[name]
    op, a, b = case
    left, right = (frame.schema[x] if isinstance(x, str) else pl.Int32 for x in (a, b))
    status, dtype = pl._plr._resolve_arithmetic("spark", op, left, right)
    assert status == "Typed"
    q = frame.lazy().select(out=projection(case, "spark"))
    assert q.clone().collect_schema() == {"out": dtype}
    ref = EXAMPLES.get(name)
    if ref:
        assert str(dtype) == ref["dtype"]
        if "error" in ref:
            with pytest.raises(pl.exceptions.ComputeError, match=ref["error"]):
                q.collect()
            return
    result = q.collect()
    assert result.schema == {"out": dtype}
    assert result.height == frame.height
    if ref:
        assert result["out"].to_list() == ref["values"]
    if isinstance(a, str) and isinstance(b, str):
        assert result["out"].is_null().to_list() == [False] * 3 + [True] * 3


@pytest.mark.resolver_only
@pytest.mark.parametrize(
    ("op", "a", "b", "expected"),
    [
        ("add", pl.Int8, pl.Int8, pl.Int8),
        ("sub", pl.Int16, pl.Int64, pl.Int64),
        ("add", pl.Int8, pl.Float32, pl.Float64),
        ("rem", pl.Float32, pl.Float32, pl.Float32),
        ("div", pl.Float32, pl.Float32, pl.Float64),
        ("int_div", pl.Int16, pl.Int8, pl.Int64),
        ("mul", pl.Decimal(10, 2), pl.Decimal(20, 6), pl.Decimal(31, 8)),
        ("mul", pl.Decimal(20, 6), pl.Decimal(20, 6), pl.Decimal(38, 9)),
        ("div", pl.Decimal(20, 6), pl.Decimal(20, 6), pl.Decimal(38, 18)),
        ("div", pl.Int64, pl.Decimal(20, 6), pl.Decimal(38, 12)),
        ("rem", pl.Int8, pl.Decimal(10, 2), pl.Decimal(5, 2)),
        ("add", pl.Decimal(38, 38), pl.Decimal(38, 38), pl.Decimal(38, 37)),
    ],
)
def test_spark_rule(op, a, b, expected):
    assert pl._plr._resolve_arithmetic("spark", op, a, b) == ("Typed", expected)


def test_mixed_decimal_scales():
    a, b = pl.col("a"), pl.col("b")
    frame = pl.LazyFrame(
        {"a": [D("1.23"), None], "b": [D("1.234567"), D("1.234567")]},
        schema={"a": pl.Decimal(10, 2), "b": pl.Decimal(20, 6)},
    )
    q = frame.select(
        native=a * b, sql=pl.sql_expr("a * b"), spark=spark_expr("mul", a, b)
    )
    for query in (q, pl.LazyFrame.deserialize(q.serialize())):
        result, events = pl._plr._with_arithmetic_consumer(query.collect, trace=True)
        assert set(events) == {"native", "sql", "spark"}
        assert result.schema == {
            "native": pl.Decimal(38, 6),
            "sql": pl.Decimal(38, 8),
            "spark": pl.Decimal(31, 8),
        }
        assert result.rows() == [
            (D("1.518517"), D("1.51851741"), D("1.51851741")),
            (None, None, None),
        ]


def test_overflow_policy_survives_optimization():
    a, b = pl.col("a"), pl.col("b")
    frame = pl.LazyFrame({"a": [2**63 - 1], "b": [1]})
    native, checked = a + b, spark_expr("add", a, b)
    wrapped, _ = pl._plr._with_arithmetic_consumer(frame.select(native).collect)
    assert wrapped.item() == -(2**63)
    for exprs in [(native, checked), (checked, native)]:
        q = frame.select(first=exprs[0], second=exprs[1])
        assert q.clone().collect_schema() == {"first": pl.Int64, "second": pl.Int64}
        plan, _ = pl._plr._with_arithmetic_consumer(q.explain)
        assert "checked_add" in plan and "wrapping_add" in plan
        with pytest.raises(pl.exceptions.ComputeError, match="ARITHMETIC_OVERFLOW"):
            pl._plr._with_arithmetic_consumer(q.collect)


def test_signed_division_and_remainder():
    a, b = pl.col("a"), pl.col("b")
    q = pl.LazyFrame({"a": [-5, 5, None], "b": [2, -2, 0]}).select(
        floor=a // b,
        modulus=a % b,
        sql=pl.sql_expr("a % b"),
        quotient=spark_expr("int_div", a, b),
        remainder=spark_expr("rem", a, b),
    )
    result, _ = pl._plr._with_arithmetic_consumer(q.collect)
    assert result.rows() == [(-3, 1, -1, -2, -1), (-3, -1, 1, -2, 1), (None,) * 5]


@pytest.mark.parametrize(
    ("op", "dtype", "lhs", "rhs", "error"),
    [
        ("add", pl.Int8, 127, 1, "BINARY_ARITHMETIC_OVERFLOW"),
        ("sub", pl.Int32, -(2**31), 1, "ARITHMETIC_OVERFLOW"),
        ("mul", pl.Int16, 32767, 2, "BINARY_ARITHMETIC_OVERFLOW"),
        ("int_div", pl.Int64, -(2**63), -1, "ARITHMETIC_OVERFLOW"),
        ("div", pl.Float64, 2.0, 0.0, "DIVIDE_BY_ZERO"),
        ("rem", pl.Int32, -5, 0, "REMAINDER_BY_ZERO"),
        ("div", pl.Decimal(10, 2), D(1), D(0), "DIVIDE_BY_ZERO"),
        ("mul", pl.Decimal(38, 0), D(10**38 - 1), D(2), "NUMERIC_VALUE_OUT_OF_RANGE"),
    ],
)
def test_execution_errors(op, dtype, lhs, rhs, error):
    df = pl.DataFrame({"a": [lhs], "b": [rhs]}, schema={"a": dtype, "b": dtype})
    expr = spark_expr(op, pl.col("a"), pl.col("b"))
    planned = df.lazy().select(expr).collect_schema()
    with pytest.raises(pl.exceptions.ComputeError, match=error):
        df.lazy().select(expr).collect()
    for empty in (df.clear(), df.clear(2)):
        result = empty.lazy().select(expr).collect()
        assert result.schema == planned
        assert result.rows() == [(None,)] * empty.height


def test_precision_cap_and_rounding():
    lf = pl.LazyFrame(
        {"a": [D("1.25"), D("-1.25")], "b": [D("0.000002")] * 2},
        schema={"a": pl.Decimal(38, 7), "b": pl.Decimal(38, 6)},
    )
    result = lf.select(out=spark_expr("mul", pl.col("a"), pl.col("b"))).collect()
    assert result.schema == {"out": pl.Decimal(38, 6)}
    assert result.rows() == [(D("0.000003"),), (D("-0.000003"),)]
    result.to_arrow().validate(full=True)
    d = pl.Decimal(38, 0)
    assert pl.select(spark_expr("div", pl.lit(D(1), d), pl.lit(D(640), d))).item() == D(
        "0.001563"
    )


def test_unsigned_not_a_spark_type():
    frame = pl.LazyFrame({"a": [2], "b": [3]}, schema={"a": pl.UInt16, "b": pl.Int16})
    for language, expr in [
        ("native", pl.col("a") * pl.col("b")),
        ("sql", pl.sql_expr("a*b")),
    ]:
        q = frame.select(expr)
        result, events = pl._plr._with_arithmetic_consumer(q.collect, trace=True)
        assert set(events) == {language}
        assert_frame_equal(result, q.collect())
    with pytest.raises(pl.exceptions.InvalidOperationError, match="unsupported"):
        frame.select(spark_expr("add", pl.col("a"), pl.col("b"))).collect_schema()


def test_spark_requires_concrete_operands():
    frame = pl.LazyFrame({"d": [D("1.25")]}, schema={"d": pl.Decimal(10, 2)})
    with pytest.raises(pl.exceptions.InvalidOperationError, match="concrete numeric"):
        frame.select(spark_expr("mul", pl.col("d"), pl.lit(2))).collect_schema()
    product = spark_expr("mul", pl.col("d"), pl.lit(2, pl.Int32))
    result = frame.select(out=product).collect()
    assert result.schema == {"out": pl.Decimal(21, 2)}
    assert result.item() == D("2.50")


@pytest.mark.parametrize("expr", [pl.col("a") / pl.col("b"), pl.sql_expr("a / b")])
def test_unselected_decimal_division_matches_legacy(expr):
    df = pl.DataFrame(
        {"a": [D(4), D(3)], "b": [D(0), D(2)], "take": [False, True]},
        schema_overrides={"a": pl.Decimal(38, 0), "b": pl.Decimal(38, 1)},
    )
    arm = pl.when("take").then(expr).otherwise(None)

    def outcome():
        try:
            return df.select(arm).rows()
        except pl.exceptions.ComputeError as exc:
            assert "division by zero Decimal" in str(exc)
            return "division by zero"

    assert pl._plr._with_arithmetic_consumer(outcome)[0] == outcome()


def test_decimal_integral_division():
    q = pl.LazyFrame(
        {"a": [D("-5.25"), D(2**63), None], "b": [2, 1, 0]},
        schema={"a": pl.Decimal(38, 2), "b": pl.Int32},
    ).select(out=spark_expr("int_div", pl.col("a"), pl.col("b")))
    assert q.clone().collect_schema() == {"out": pl.Int64}
    assert q.collect().rows() == [(-2,), (-(2**63),), (None,)]


def test_three_integer_quotients():
    a, b = pl.col("a"), pl.col("b")
    q = pl.LazyFrame(
        {"a": [-5], "b": [2]}, schema={"a": pl.Int16, "b": pl.Int16}
    ).select(
        floor=a // b,
        trunc=a.truncdiv(b),
        sql=pl.sql_expr("a // b"),
        spark=spark_expr("int_div", a, b),
    )
    result, events = pl._plr._with_arithmetic_consumer(q.collect, trace=True)
    assert set(events) == {"native", "sql", "spark"}
    assert result.dtypes == [pl.Int16, pl.Int16, pl.Int64, pl.Int64]
    assert result.rows() == [(-3, -2, -2, -2)]
