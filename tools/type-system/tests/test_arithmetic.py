from decimal import Decimal as D

import polars as pl
import pytest

from typing_checks import check_query, check_sql


def test_native_integer_overflow():
    lo, hi = -(2**63), 2**63 - 1
    query = pl.LazyFrame(
        {"a": [hi, lo, None], "b": [1, -1, 1]}, schema={"a": pl.Int64, "b": pl.Int64}
    ).select(out=pl.col("a") + pl.col("b"))
    check_query(query, schema={"out": pl.Int64}, rows=[(lo,), (hi,), (None,)])


def test_invalid_division():
    query = pl.LazyFrame(schema={"s": pl.String, "i": pl.Int32}).select(
        out=pl.col("s") / pl.col("i")
    )
    with pytest.raises(pl.exceptions.InvalidOperationError, match="division.*String"):
        query.clone().collect_schema()
    with pytest.raises(pl.exceptions.InvalidOperationError, match="division.*String"):
        query.collect()


@pytest.mark.parametrize(
    ("left", "right", "dtype"),
    [(pl.Int32, pl.Int32, pl.Int32), (pl.Int16, pl.Int32, pl.Int32)],
)
@pytest.mark.parametrize("shape", ["nullable", "empty", "all_null"])
def test_integer_multiplication(left, right, dtype, shape):
    df = pl.DataFrame(
        {"a": [-5, 7, None], "b": [2, -3, None]}, schema={"a": left, "b": right}
    )
    rows = [(-10,), (-21,), (None,)]
    if shape == "empty":
        df, rows = df.clear(), []
    elif shape == "all_null":
        df, rows = df.clear(2), [(None,), (None,)]
    check_query(
        df.lazy().select(out=pl.col("a") * pl.col("b")),
        schema={"out": dtype},
        rows=rows,
    )
    check_sql(df, "a * b", dtype, rows)


def test_decimal_multiplication():
    df = pl.DataFrame(
        {
            "a": [D("1.20"), D("1.23"), D("-1.23"), None],
            "b": [D("1.234567"), D("1.234567"), D("1.234567"), D("1.00")],
        },
        schema={"a": pl.Decimal(10, 2), "b": pl.Decimal(20, 6)},
    )
    check_query(
        df.lazy().select(out=pl.col("a") * pl.col("b")),
        schema={"out": pl.Decimal(38, 6)},
        rows=[(D("1.481480"),), (D("1.518517"),), (D("-1.518517"),), (None,)],
    )
    check_sql(
        df,
        "a * b",
        pl.Decimal(38, 8),
        [(D("1.48148040"),), (D("1.51851741"),), (D("-1.51851741"),), (None,)],
    )


def test_remainder_and_modulus_in_one_plan():
    df = pl.DataFrame({"i": [-5, 5, None]}, schema={"i": pl.Int32})
    sql = pl.sql_expr("i % 3")
    native = pl.col("i") % 3
    check_query(
        df.lazy().select(sql=sql, native=native, mixed=sql + native),
        schema={"sql": pl.Int32, "native": pl.Int32, "mixed": pl.Int32},
        rows=[(-2, 1, -1), (2, 2, 4), (None, None, None)],
    )
    check_sql(df, "i % 3", pl.Int32, [(-2,), (2,), (None,)])


def test_sql_case_literal_boundary():
    case = "CASE WHEN p THEN 1.20 ELSE 2.30 END"
    df = pl.DataFrame(
        {"p": [True, False], "f": [3.0, 3.0]}, schema_overrides={"f": pl.Float32}
    )
    inline = f"f + ({case})"
    check_sql(df, inline, pl.Float32, [(4.199999809265137,), (5.300000190734863,)])
    query = (
        df.lazy()
        .with_columns(d=pl.sql_expr(case))
        .select(
            "d",
            inline=pl.sql_expr(inline),
            column=pl.sql_expr("f + d"),
            native=pl.col("f") + pl.sql_expr(case),
        )
    )
    check_query(
        query,
        schema={
            "d": pl.Decimal(3, 2),
            "inline": pl.Float32,
            "column": pl.Float64,
            "native": pl.Float64,
        },
        rows=[
            (D("1.20"), 4.199999809265137, 4.2, 4.2),
            (D("2.30"), 5.300000190734863, 5.3, 5.3),
        ],
    )
