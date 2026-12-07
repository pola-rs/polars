from decimal import Decimal

import pytest
from _dtype_prototype import resolve
from harness import assert_typed, observe

import polars as pl


@pytest.mark.parametrize(
    ("element", "needle", "items", "values", "expected"),
    [
        (
            pl.UInt8,
            pl.Int64,
            [None, 0, 255],
            [-1, 0, 255, 256],
            [False, True, True, False],
        ),
        (pl.Float32, pl.Float64, [None, 2**24], [2**24, 2**24 + 1], [True, False]),
        (
            pl.Int64,
            pl.Decimal(6, 2),
            [None, 1],
            [Decimal("1.00"), Decimal("1.50")],
            [True, False],
        ),
        (
            pl.Decimal(6, 2),
            pl.Int16,
            [Decimal("2.50"), Decimal("4.00")],
            [2, 4],
            [False, True],
        ),
    ],
)
def test_exact_membership_29487(element, needle, items, values, expected):
    df = pl.DataFrame(
        {"h": [items] * len(values), "n": values},
        schema={"h": pl.List(element), "n": needle},
    )
    q = df.lazy().select(out=pl.col("h").list.contains(pl.col("n")))
    result = assert_typed(observe(df, ["h", "n"], "list.contains", q), pl.Boolean)
    assert result.to_list() == expected


@pytest.mark.parametrize(
    ("element", "needle"),
    [(pl.Int64, pl.Float64), (pl.Decimal(6, 2), pl.Float32), (pl.Float32, pl.Int16)],
)
def test_incompatible_membership(element, needle):
    df = pl.DataFrame(schema={"h": pl.List(element), "n": needle})
    q = df.lazy().select(out=pl.col("h").list.contains(pl.col("n")))
    spec, planned, result = observe(df, ["h", "n"], "list.contains", q)
    assert spec[0] == "invalid"
    assert isinstance(planned, pl.exceptions.InvalidOperationError)
    assert isinstance(result, pl.exceptions.InvalidOperationError)


@pytest.mark.resolver_only
def test_string_membership_outside_numeric_rules():
    assert resolve("list.contains", [pl.List(pl.String), pl.String]) == (
        "unsupported",
        None,
        "only numeric membership covered",
    )
