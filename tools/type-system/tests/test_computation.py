"""1D.5: distinguish binding, computation, and the published result."""

from decimal import Decimal as D

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from numeric_matrix import spark_expr
from typing_checks import check_sql


def consume(call, route):
    result, events = pl._plr._with_arithmetic_consumer(call, trace=True)
    assert set(events) == {route}, events
    return result


def plan_before_coercion(query, route):
    flags = pl.QueryOptFlags(simplify_expression=False)
    flags._pyoptflags.type_coercion = False
    return consume(lambda: query.explain(optimizations=flags), route)


@pytest.mark.resolver_only
@pytest.mark.parametrize(
    ("language", "op", "left", "right", "inputs", "operation", "computed", "output"),
    [
        ("native", "add", pl.Int8, pl.Int8, (None, None), "wrap", pl.Int8, None),
        ("spark", "add", pl.Int8, pl.Int8, (None, None), "raise", pl.Int8, None),
        (
            "native",
            "mul",
            pl.Int16,
            pl.Int32,
            (("widen", pl.Int32), None),
            "wrap",
            pl.Int32,
            None,
        ),
        (
            "native",
            "add",
            pl.Float64,
            pl.Int64,
            (None, ("strict", pl.Float64)),
            "binary",
            pl.Float64,
            None,
        ),
        (
            "native",
            "div",
            pl.Int32,
            pl.Int32,
            (("widen", pl.Float64),) * 2,
            "binary",
            pl.Float64,
            None,
        ),
        (
            "sql",
            "int_div",
            pl.Int8,
            pl.Int8,
            (("widen", pl.Int64),) * 2,
            "trunc_int_div",
            pl.Int64,
            None,
        ),
        (
            "sql",
            "int_div",
            pl.UInt64,
            pl.UInt64,
            (None, None),
            "trunc_int_div",
            pl.UInt64,
            ("strict", pl.Int64),
        ),
        (
            "sql",
            "int_div",
            pl.Float32,
            pl.Float64,
            (("widen", pl.Float64), None),
            "trunc_int_div",
            pl.Float64,
            ("strict", pl.Int64),
        ),
        (
            "sql",
            "rem",
            pl.Int32,
            pl.Int16,
            (None, ("widen", pl.Int32)),
            "trunc_rem",
            pl.Int32,
            None,
        ),
        (
            "sql",
            "mul",
            pl.Decimal(10, 2),
            pl.Decimal(20, 6),
            (None, None),
            "decimal_mul",
            pl.Decimal(38, 8),
            None,
        ),
        (
            "spark",
            "mul",
            pl.Decimal(10, 2),
            pl.Int32,
            (None, ("strict", pl.Decimal(10, 0))),
            "raise",
            pl.Decimal(21, 2),
            None,
        ),
        (
            "spark",
            "int_div",
            pl.Decimal(10, 2),
            pl.Int32,
            (None, ("strict", pl.Decimal(10, 0))),
            "raise",
            pl.Int64,
            None,
        ),
    ],
)
def test_resolved_steps(language, op, left, right, inputs, operation, computed, output):
    assert pl._plr._arithmetic_plan(language, op, left, right) == (
        inputs,
        operation,
        computed,
        output,
    )
    published = computed if output is None else output[1]
    assert pl._plr._resolve_arithmetic(language, op, left, right) == (
        "Typed",
        published,
    )


@pytest.mark.parametrize(
    ("dtype", "a", "b", "value"),
    [
        (pl.Int8, -128, -1, 128),
        (pl.Int64, -5, 2, -2),
        (pl.UInt64, 2**63, 2, 2**62),
        (pl.Float64, -5.9, 2.0, -2),
    ],
)
def test_sql_conversion_order(dtype, a, b, value):
    df = pl.DataFrame({"a": [a, None], "b": [b, b]}, schema={"a": dtype, "b": dtype})
    query = df.lazy().select(out=pl.sql_expr("a // b"))
    plan = plan_before_coercion(query, "sql")
    if dtype == pl.Int8:
        assert 'col("a").cast(Int64).trunc_int_div([col("b").cast(Int64)])' in plan
        assert plan.count("Int64") == 2
    elif dtype == pl.Int64:
        assert "cast(" not in plan
    else:
        assert 'col("a").trunc_int_div([col("b")]).strict_cast(Int64)' in plan
    consume(lambda: check_sql(df, "a // b", pl.Int64, [(value,), (None,)]), "sql")


def test_post_cast_in_composition():
    lf = pl.LazyFrame(
        {"a": [2**63], "b": [2], "c": [-1]},
        schema={"a": pl.UInt64, "b": pl.UInt64, "c": pl.Int64},
    )
    q = lf.select(out=pl.sql_expr("a // b") + pl.col("c"))
    for query in (q, pl.LazyFrame.deserialize(q.serialize())):
        result, events = pl._plr._with_arithmetic_consumer(query.collect, trace=True)
        assert set(events) == {"native", "sql"}
        assert result.schema == {"out": pl.Int64}
        assert result.item() == 2**62 - 1


def test_wrapping_product_keeps_binary_lowering():
    lf = pl.LazyFrame(
        {"a": [2**15 - 1], "b": [2**31 - 1]}, schema={"a": pl.Int16, "b": pl.Int32}
    )
    q = lf.select(out=pl.col("a") * pl.col("b"))
    assert 'col("a").cast(Int32) * col("b")' in plan_before_coercion(q, "native")
    assert consume(q.collect, "native").item() == 2**31 - (2**15 - 1)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("symbol", ["+", "*", "%"])
def test_fallible_input_cast_is_strict(symbol, reverse):
    # CAST-001: an IR representation change must not turn overflow into null.
    a, b = pl.col("a"), pl.col("b")
    if reverse:
        a, b = b, a
    expr = {"+": a + b, "*": a * b, "%": a % b}[symbol]
    lf = pl.LazyFrame({"a": [2**127], "b": [1]}, schema={"a": pl.UInt128, "b": pl.Int8})
    q = lf.select(out=expr)
    assert consume(q.clone().collect_schema, "native") == {"out": pl.Int128}
    assert 'col("a").strict_cast(Int128)' in plan_before_coercion(q, "native")
    with pytest.raises(pl.exceptions.InvalidOperationError, match="u128.*i128"):
        pl._plr._with_arithmetic_consumer(q.collect)
    nullable = lf.select(out=pl.col("a").cast(pl.Int128, strict=False) * pl.col("b"))
    assert consume(nullable.collect, "native").item() is None


def test_fallible_output_cast():
    lf = pl.LazyFrame({"a": [2**63], "b": [1]}, schema={"a": pl.UInt64, "b": pl.UInt64})
    q = lf.select(out=pl.sql_expr("a // b"))
    assert consume(q.clone().collect_schema, "sql") == {"out": pl.Int64}
    with pytest.raises(pl.exceptions.InvalidOperationError, match="u64.*i64"):
        pl._plr._with_arithmetic_consumer(q.collect)


@pytest.mark.parametrize("reverse", [False, True])
def test_rounded_inputs_are_not_a_rounded_sum(reverse):
    x, y = pl.col("x"), pl.col("y")
    if reverse:
        x, y = y, x
    lf = pl.LazyFrame({"x": [2**53 + 1, None], "y": [-(2**53), 1]})
    q = lf.select(
        before=x.cast(pl.Float64) + y.cast(pl.Float64),
        after=(x + y).cast(pl.Float64),
    )
    expected = pl.DataFrame({"before": [0.0, None], "after": [1.0, None]})
    assert_frame_equal(consume(q.collect, "native"), expected, check_exact=True)


def test_explicit_numeric_pipeline():
    x, y = pl.col("x"), pl.col("y")
    lf = pl.LazyFrame({"x": [127.75, -1.9, None], "y": [1.4, -1.9, 2.0]})
    q = lf.select(
        narrow=(x.cast(pl.Int8) + y.cast(pl.Int8)).cast(pl.Int32),
        store=(x + y).cast(pl.Float16),
    )
    plan = plan_before_coercion(q, "native")
    assert "wrapping_add" in plan and plan.count("strict_cast(Int8)") == 2
    assert "strict_cast(Int32)" in plan and "strict_cast(Float16)" in plan
    expected = pl.DataFrame(
        {"narrow": [-128, -2, None], "store": [129.125, -3.80078125, None]},
        schema={"narrow": pl.Int32, "store": pl.Float16},
    )
    assert_frame_equal(consume(q.collect, "native"), expected, check_exact=True)


@pytest.mark.parametrize("route", ["native", "sql", "spark"])
@pytest.mark.parametrize("reverse", [False, True])
def test_decimal_operands(route, reverse):
    a, b = ("i", "d") if reverse else ("d", "i")
    x, y = pl.col(a), pl.col(b)
    expr = {
        "native": x * y,
        "sql": pl.sql_expr(f"{a} * {b}"),
        "spark": spark_expr("mul", x, y),
    }[route]
    df = pl.DataFrame(
        {"d": [D("1.23"), D("-1.23"), None], "i": [2, 2, 2]},
        schema={"d": pl.Decimal(10, 2), "i": pl.Int32},
    )
    precision = 10 if route == "spark" else 38
    plan = plan_before_coercion(df.lazy().select(out=expr), route)
    assert f'col("i").strict_cast(Decimal({precision}, 0))' in plan
    assert 'col("d").cast' not in plan and 'col("d").strict_cast' not in plan
    output = pl.Decimal(21 if route == "spark" else 38, 2)
    for frame in (df, df.clear(), df.clear(2)):
        q = frame.lazy().select(out=expr)
        assert consume(q.clone().collect_schema, route) == {"out": output}
        r = consume(q.collect, route)
        assert r.schema == {"out": output}
        assert r["out"].to_list() == (
            [D("2.46"), D("-2.46"), None] if frame is df else [None] * frame.height
        )
        r.to_arrow().validate(full=True)
