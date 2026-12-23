import polars as pl

from typing_checks import check_query


def test_in_range_conditional_results():
    x = pl.col("x")
    query = pl.LazyFrame({"x": [0, 1, None]}, schema={"x": pl.UInt8}).select(
        then_lit=pl.when(x == 0).then(255).otherwise(x),
        else_lit=pl.when(x != 0).then(x).otherwise(255),
        coalesce=pl.coalesce(x, 255),
        fill=x.fill_null(255),
    )
    check_query(
        query,
        schema=dict.fromkeys(["then_lit", "else_lit", "coalesce", "fill"], pl.UInt8),
        rows=[(255, 255, 0, 0), (1, 1, 1, 1), (None, 255, 255, 255)],
    )


def test_conditional_order():
    u = pl.col("u")
    hi = 2**63 - 1
    query = pl.LazyFrame({"u": [0, 1, 2, None]}, schema={"u": pl.UInt32}).select(
        first=pl.when(u == 0).then(-1).when(u == 1).then(hi).otherwise(u),
        second=pl.when(u == 1).then(hi).when(u == 0).then(-1).otherwise(u),
        high_first=pl.coalesce(u, hi, -1),
        low_first=pl.coalesce(u, -1, hi),
    )
    check_query(
        query,
        schema={
            "first": pl.Int128,
            "second": pl.Int64,
            "high_first": pl.Int128,
            "low_first": pl.Int64,
        },
        rows=[(-1, -1, 0, 0), (hi, hi, 1, 1), (2, 2, 2, 2), (None, None, hi, -1)],
    )
