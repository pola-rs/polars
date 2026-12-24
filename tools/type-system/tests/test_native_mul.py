"""Milestone 1A: independent predictions for native column multiplication."""

import os
from decimal import Decimal as D
from itertools import product

import polars as pl
import pytest

from typing_checks import observe

SIGNED = [pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.Int128]
D10 = pl.Decimal(10, 2)
D20 = pl.Decimal(20, 6)
UNSUPPORTED_PAIR = ("Unsupported", "expected concrete numeric operands")


@pytest.mark.resolver_only
@pytest.mark.parametrize(("left", "right"), product(SIGNED, repeat=2))
def test_signed_rule(left, right):
    expected = SIGNED[max(SIGNED.index(left), SIGNED.index(right))]
    assert pl._plr._resolve_arithmetic("native", "mul", left, right) == (
        "Typed",
        expected,
    )


@pytest.mark.resolver_only
@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (D10, D20, pl.Decimal(38, 6)),
        (D20, D10, pl.Decimal(38, 6)),
        (D10, D10, pl.Decimal(38, 2)),
        (pl.Decimal(38, 38), pl.Decimal(1, 0), pl.Decimal(38, 38)),
        (pl.Decimal(4, 0), pl.Decimal(5, 0), pl.Decimal(38, 0)),
    ],
)
def test_decimal_rule(left, right, expected):
    assert pl._plr._resolve_arithmetic("native", "mul", left, right) == (
        "Typed",
        expected,
    )


@pytest.mark.resolver_only
@pytest.mark.parametrize(
    ("left", "right"),
    [
        (pl.String, pl.Int32),
        (pl.Boolean, pl.Int32),
        (pl.List(pl.Int32), pl.Float32),
        (D10, pl.Time),
        (pl.Date, pl.Int32),
        (pl.Null, pl.Null),
    ],
)
def test_unsupported_rule(left, right):
    assert pl._plr._resolve_arithmetic("native", "mul", left, right) == UNSUPPORTED_PAIR


@pytest.mark.parametrize(
    ("left", "right", "expected", "a", "b", "value"),
    [
        (pl.Int32, pl.Int32, pl.Int32, -5, 2, -10),
        (pl.Int16, pl.Int32, pl.Int32, 300, 400, 120000),
        (pl.Int32, pl.Int16, pl.Int32, 400, 300, 120000),
        (D10, D20, pl.Decimal(38, 6), D("1.23"), D("1.234567"), D("1.518517")),
        (D20, D10, pl.Decimal(38, 6), D("1.234567"), D("1.23"), D("1.518517")),
    ],
)
@pytest.mark.parametrize("shape", ["nullable", "empty", "all_null"])
def test_native_mul_shadow(left, right, expected, a, b, value, shape):
    df = pl.DataFrame(
        {"a": [a, a, None, None], "b": [b, None, b, None]},
        schema={"a": left, "b": right},
    )
    rows = [(value,), (None,), (None,), (None,)]
    if shape == "empty":
        df, rows = df.clear(), []
    elif shape == "all_null":
        df, rows = df.clear(2), [(None,), (None,)]

    query = df.lazy().select(out=pl.col("a") * pl.col("b"))
    planned, baseline = observe(query.clone())
    result, calls, optimized = pl._plr._trace_native_mul(query.collect)
    assert calls == [("out", ("a", left), ("b", right), ("Typed", expected))]
    schema = pl.Schema({"out": expected})
    assert planned == schema
    [(engine, fields)] = optimized
    if os.getenv("POLARS_ENGINE_AFFINITY") in {"streaming", "in-memory"}:
        assert engine == os.environ["POLARS_ENGINE_AFFINITY"]
    assert fields == schema
    assert result.schema == baseline.schema == schema
    assert result.rows() == baseline.rows() == rows


def test_expanded_columns_and_uncovered_calls():
    query = pl.LazyFrame(
        {"a": [2], "b": [3], "f": [0.5]},
        schema={"a": pl.Int16, "b": pl.Int32, "f": pl.Float32},
    ).select(
        pl.col("a", "b") * pl.col("b"),
        mixed=pl.col("f") * pl.col("b"),
        scalar=pl.col("b") * pl.lit(2, dtype=pl.Int32),
        sql=pl.sql_expr("a * b"),
        add=pl.col("a") + pl.col("b"),
    )
    result, calls, _ = pl._plr._trace_native_mul(query.collect)
    b = ("b", pl.Int32)
    assert calls == [
        ("a", ("a", pl.Int16), b, ("Typed", pl.Int32)),
        ("b", b, b, ("Typed", pl.Int32)),
        ("mixed", ("f", pl.Float32), b, ("Typed", pl.Float64)),
        ("scalar", b, None, ("Unsupported", "expected two columns")),
    ]
    assert result.rows() == [(6, 9, 1.5, 6, 6, 5)]


def test_optimized_field_is_not_the_schema_only_field():
    query = pl.LazyFrame({"a": [2]}, schema={"a": pl.UInt8}).select(
        out=pl.col("a") * (pl.lit(300) + pl.lit(-1))
    )
    planned, before, plans = pl._plr._trace_native_mul(query.clone().collect_schema)
    result, calls, optimized = pl._plr._trace_native_mul(query.collect)
    assert (
        before
        == calls
        == [("out", ("a", pl.UInt8), None, ("Unsupported", "expected two columns"))]
    )
    assert planned == {"out": pl.Int16}
    assert plans == []
    [(_, fields)] = optimized
    assert fields == result.schema == {"out": pl.UInt16}
    assert result.item() == 598


def test_nested_trace_restored_after_error():
    frame = pl.LazyFrame({"a": [2]}, schema={"a": pl.Int32})
    query = frame.select(pl.col("a") * pl.col("a"))

    def collect():
        with pytest.raises(pl.exceptions.ColumnNotFoundError):
            pl._plr._trace_native_mul(frame.select("missing").collect)
        return query.collect()

    result, calls, _ = pl._plr._trace_native_mul(collect)
    a = ("a", pl.Int32)
    assert calls == [("a", a, a, ("Typed", pl.Int32))]
    assert result.item() == 4
