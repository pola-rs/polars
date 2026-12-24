"""Milestone 1B: the resolver must drive lowering, not just predict its result."""

from decimal import Decimal as D

import polars as pl
import pytest

from typing_checks import check_sql

NATIVE = pl.col("a") * pl.col("b")
SQL = pl.sql_expr("a * b")


def consume(call, *expected):
    result, events = pl._plr._with_arithmetic_consumer(call, trace=True)
    assert set(events) == set(expected), events
    return result


@pytest.mark.resolver_only
@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (pl.Int32, pl.Int32, pl.Int32),
        (pl.Int16, pl.Int32, pl.Int32),
        (pl.Int32, pl.Int16, pl.Int32),
        (pl.Decimal(10, 2), pl.Decimal(20, 6), pl.Decimal(38, 8)),
        (pl.Decimal(20, 6), pl.Decimal(10, 2), pl.Decimal(38, 8)),
        (pl.Decimal(38, 19), pl.Decimal(38, 19), pl.Decimal(38, 38)),
    ],
)
def test_sql_mul_rule(left, right, expected):
    assert pl._plr._resolve_arithmetic("sql", "mul", left, right) == ("Typed", expected)


@pytest.mark.resolver_only
def test_sql_invalid_and_unsupported():
    status, reason = pl._plr._resolve_arithmetic(
        "sql", "mul", pl.Decimal(38, 20), pl.Decimal(38, 19)
    )
    assert status == "Invalid"
    assert "scale 39 exceeds 38" in reason
    assert (
        pl._plr._resolve_arithmetic("sql", "mul", pl.Float32, pl.String)[0]
        == "Unsupported"
    )


@pytest.fixture
def decimals():
    return pl.DataFrame(
        {"a": [D("1.23"), D("-1.23"), None], "b": [D("1.234567")] * 3},
        schema={"a": pl.Decimal(10, 2), "b": pl.Decimal(20, 6)},
    )


@pytest.mark.parametrize(("language", "expr"), [("native", NATIVE), ("sql", SQL)])
@pytest.mark.parametrize(
    ("left", "right"),
    [(pl.Int16, pl.Int32), (pl.Int32, pl.Int16), (pl.Int32, pl.Int32)],
)
def test_signed_consumer(language, expr, left, right):
    df = pl.DataFrame({"a": [300, None], "b": [400, 2]}, schema={"a": left, "b": right})
    query = df.lazy().select(out=expr)
    assert consume(query.clone().collect_schema, language) == {"out": pl.Int32}
    result = consume(query.collect, language)
    assert result.schema == {"out": pl.Int32}
    assert result.rows() == [(120000,), (None,)]

    # A cast that only appears with coercion enabled came from the legacy optimizer.
    flags = pl.QueryOptFlags()
    flags._pyoptflags.type_coercion = False
    plan = consume(lambda: query.explain(optimizations=flags), language)
    assert plan.count(".cast(Int32)") == int(left != right)
    if left != right:
        narrow = "a" if left == pl.Int16 else "b"
        assert f'col("{narrow}").cast(Int32)' in plan
        assert ".cast(Int32)" not in query.explain(optimizations=flags)
    if language == "sql":
        consume(lambda: check_sql(df, "a * b", pl.Int32, result.rows()), "sql")


@pytest.mark.parametrize(
    ("language", "expr", "scale", "value"),
    [("native", NATIVE, 6, D("1.518517")), ("sql", SQL, 8, D("1.51851741"))],
)
@pytest.mark.parametrize("shape", ["nullable", "empty", "all_null"])
def test_decimal_consumer(decimals, language, expr, scale, value, shape):
    df = decimals
    rows = [(value,), (-value,), (None,)]
    if shape == "empty":
        df, rows = df.clear(), []
    elif shape == "all_null":
        df, rows = df.clear(2), [(None,), (None,)]
    query = df.lazy().select(out=expr)
    schema = {"out": pl.Decimal(38, scale)}
    assert consume(query.clone().collect_schema, language) == schema
    result = consume(query.collect, language)
    assert result.schema == schema
    assert result.rows() == rows
    plan = consume(query.explain, language)
    assert ".decimal_mul(" in plan and ".cast(" not in plan
    if language == "sql":
        consume(lambda: check_sql(df, "a * b", schema["out"], rows), "sql")


def test_mixed_products_roundtrip(decimals):
    query = decimals.lazy().select(native=NATIVE, sql=SQL, diff=SQL - NATIVE)
    cached = query.clone()
    # The outer subtraction has computed operands, outside the direct-column slice.
    routes = ("native", "sql", "unsupported")
    consume(cached.collect_schema, *routes)
    restored = pl.LazyFrame.deserialize(cached.serialize())
    for q in (query, restored):
        expected = q.collect()
        result = consume(q.collect, *routes)
        assert (
            result.schema
            == expected.schema
            == {
                "native": pl.Decimal(38, 6),
                "sql": pl.Decimal(38, 8),
                "diff": pl.Decimal(38, 8),
            }
        )
        assert (
            result.rows()
            == expected.rows()
            == [
                (D("1.518517"), D("1.51851741"), D("0.00000041")),
                (D("-1.518517"), D("-1.51851741"), D("-0.00000041")),
                (None, None, None),
            ]
        )
        assert consume(q.explain, *routes).count(".decimal_mul(") == 2


def test_unsupported_falls_back():
    frame = pl.LazyFrame(
        {"a": [2.5], "b": [2]}, schema={"a": pl.Float32, "b": pl.Int32}
    )
    result = consume(
        frame.select(out=pl.sql_expr("a * CAST(2 AS INT)")).collect,
        "unsupported",
        "sql fallback",
        "field promotion",
        "binary coercion",
    )
    assert result.item() == 5.0


def test_scale_limit_is_a_rejection():
    frame = pl.LazyFrame(schema={"a": pl.Decimal(38, 20), "b": pl.Decimal(38, 19)})
    assert consume(frame.select(NATIVE).collect_schema, "native") == {
        "a": pl.Decimal(38, 20)
    }

    def reject():
        with pytest.raises(
            pl.exceptions.InvalidOperationError, match="scale 39 exceeds 38"
        ):
            frame.select(SQL).collect_schema()

    consume(reject, "invalid")


@pytest.mark.parametrize(("language", "expr"), [("native", NATIVE), ("sql", SQL)])
def test_unselected_overflow_matches_legacy(language, expr):
    # MUL-001: identical scales do not imply the same evaluation policy.
    df = pl.DataFrame(
        {"a": [D(10**38 - 1), D(3)], "b": [D(2), D(4)], "take": [False, True]},
        schema_overrides={"a": pl.Decimal(38, 0), "b": pl.Decimal(38, 0)},
    )
    arm = pl.when("take").then(expr).otherwise(None)

    def outcome(select):
        try:
            return select().rows()
        except pl.exceptions.ComputeError as exc:
            assert "overflow in decimal multiplication" in str(exc)
            return "overflow"

    for select in (lambda: df.select(arm), df.lazy().select(arm).collect):
        assert consume(lambda: outcome(select), language) == outcome(select)


def test_equal_scales_do_not_merge_evaluation_policies():
    query = pl.LazyFrame(
        schema={"a": pl.Decimal(38, 0), "b": pl.Decimal(38, 0)}
    ).select(native=NATIVE, sql=SQL)
    assert consume(query.explain, "native", "sql").count(".decimal_mul(") == 2
