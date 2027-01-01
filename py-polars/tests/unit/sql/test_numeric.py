from __future__ import annotations

import re
from decimal import Decimal as D
from decimal import localcontext
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.exceptions import (
    ComputeError,
    SchemaError,
    SQLInterfaceError,
    SQLSyntaxError,
)
from polars.testing import assert_frame_equal, assert_series_equal
from tests.unit.sql import assert_sql_matches

if TYPE_CHECKING:
    from polars._typing import EngineType, PolarsDataType


def test_div() -> None:
    res = pl.sql(
        """
        SELECT label, DIV(a, b) AS a_div_b, DIV(tbl.b, tbl.a) AS b_div_a
        FROM (
          VALUES
            ('a', 20.5, 6),
            ('b', NULL, 12),
            ('c', 10.0, 24),
            ('d', 5.0, NULL),
            ('e', 2.5, 5)
        ) AS tbl(label, a, b)
        """
    ).collect()

    assert res.to_dict(as_series=False) == {
        "label": ["a", "b", "c", "d", "e"],
        "a_div_b": [3, None, 0, None, 0],
        "b_div_a": [0, None, 2, None, 2],
    }


def test_erf_erfc() -> None:
    df = pl.DataFrame({"a": [-1.0, 0.0, 0.5, None]})
    res = df.sql("SELECT ERF(a) AS erf_a, ERFC(a) AS erfc_a FROM self")
    expected = df.select(
        erf_a=pl.col("a").erf(),
        erfc_a=pl.col("a").erfc(),
    )
    assert_frame_equal(res, expected)


def test_modulo() -> None:
    df = pl.DataFrame(
        {
            "a": [1.5, None, 3.0, 13 / 3, 5.0],
            "b": [6, 7, 8, 9, 10],
            "c": [11, 12, 13, 14, 15],
            "d": [16.5, 17.0, 18.5, None, 20.0],
        }
    )
    out = df.sql(
        """
        SELECT
          ROW_NUMBER() AS idx,
          a % 2 AS a2,
          b % 3 AS b3,
          MOD(c, 4) AS c4,
          MOD(d, 5.5) AS d55
        FROM self
        """
    )
    assert_frame_equal(
        out,
        pl.DataFrame(
            {
                "idx": [1, 2, 3, 4, 5],
                "a2": [1.5, None, 1.0, 1 / 3, 1.0],
                "b3": [0, 1, 2, 0, 1],
                "c4": [3, 0, 1, 2, 3],
                "d55": [0.0, 0.5, 2.0, None, 3.5],
            },
            schema_overrides={"idx": pl.Int64},
        ),
    )


@pytest.mark.parametrize(
    ("value", "sqltype", "prec_scale", "expected_value", "expected_dtype"),
    [
        (64.5, "numeric", "(3,1)", D("64.5"), pl.Decimal(3, 1)),
        (512.5, "decimal", "(4,1)", D("512.5"), pl.Decimal(4, 1)),
        (512.5, "numeric", "(4,0)", D("513"), pl.Decimal(4, 0)),
        (-1024.75, "decimal", "(10,0)", D("-1025"), pl.Decimal(10, 0)),
        (-1024.75, "numeric", "(10)", D("-1025"), pl.Decimal(10, 0)),
        (-1024.75, "dec", "", D("-1024.75"), pl.Decimal(38, 9)),
    ],
)
def test_numeric_decimal_type(
    value: float,
    sqltype: str,
    prec_scale: str,
    expected_value: D,
    expected_dtype: PolarsDataType,
) -> None:
    df = pl.DataFrame({"n": [value]})
    with pl.SQLContext(df=df) as ctx:
        result = ctx.execute(
            f"""
            SELECT n::{sqltype}{prec_scale} AS "dec" FROM df
            """
        )
    expected = pl.LazyFrame(
        data={"dec": [expected_value]},
        schema={"dec": expected_dtype},
    )
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("sqltype", "error"),
    [
        ("DECIMAL(2, 3)", r"invalid DECIMAL scale \(expected 0-2, found 3\)"),
        ("NUMERIC(10, 2147483648)", r"invalid DECIMAL scale \(expected 0-10"),
        ("DECIMAL(39, 2)", r"invalid DECIMAL precision \(expected 1-38, found 39\)"),
        ("DECIMAL(0)", r"invalid DECIMAL precision \(expected 1-38, found 0\)"),
        ("DECIMAL(10, -1)", r"invalid DECIMAL scale \(expected 0-10, found -1\)"),
        ("DEC(5, 6)", r"invalid DECIMAL scale \(expected 0-5, found 6\)"),
        ("DECIMAL(2, 3)[]", r"invalid DECIMAL scale \(expected 0-2, found 3\)"),
    ],
)
def test_numeric_decimal_type_invalid(sqltype: str, error: str) -> None:
    # an error, not a panic in the cast
    for query in (
        f"SELECT CAST(1 AS {sqltype})",
        f"SELECT TRY_CAST(1 AS {sqltype})",
        f"SELECT 1::{sqltype}",
    ):
        with pytest.raises(SQLSyntaxError, match=error):
            pl.sql(query, eager=True)


@pytest.mark.parametrize("prec_scale", [(1, 0), (1, 1), (38, 0), (38, 38)])
def test_numeric_decimal_type_bounds(prec_scale: tuple[int, int]) -> None:
    precision, scale = prec_scale
    res = pl.sql(f"SELECT CAST(0 AS DECIMAL({precision}, {scale})) AS d", eager=True)
    assert res.schema["d"] == pl.Decimal(precision, scale)


@pytest.mark.parametrize(
    ("decimals", "expected"),
    [
        (0, [-8192.0, -4.0, -2.0, 2.0, 4.0, 8193.0]),
        (1, [-8192.5, -4.0, -1.5, 2.5, 3.6, 8192.5]),
        (2, [-8192.5, -3.96, -1.54, 2.46, 3.6, 8192.5]),
        (3, [-8192.499, -3.955, -1.543, 2.457, 3.599, 8192.5]),
        (4, [-8192.499, -3.955, -1.5432, 2.4568, 3.599, 8192.5001]),
    ],
)
def test_round_ndigits(decimals: int, expected: list[float]) -> None:
    df = pl.DataFrame(
        {"n": [-8192.499, -3.9550, -1.54321, 2.45678, 3.59901, 8192.5001]},
    )
    with pl.SQLContext(df=df, eager=True) as ctx:
        if decimals == 0:
            out = ctx.execute("SELECT ROUND(n) AS n FROM df")
            assert_series_equal(out["n"], pl.Series("n", values=expected))

        out = ctx.execute(f'SELECT ROUND("n",{decimals}) AS n FROM df')
        assert_series_equal(out["n"], pl.Series("n", values=expected))


@pytest.mark.parametrize(
    ("decimals", "expected"),
    [
        (0, [-8192.0, -3.0, -1.0, 2.0, 3.0, 8192.0]),
        (1, [-8192.4, -3.9, -1.5, 2.4, 3.5, 8192.5]),
        (2, [-8192.49, -3.95, -1.54, 2.45, 3.59, 8192.50]),
        (3, [-8192.499, -3.955, -1.543, 2.456, 3.599, 8192.5001]),
    ],
)
def test_truncate_ndigits(decimals: int, expected: list[float]) -> None:
    df = pl.DataFrame(
        {"n": [-8192.499, -3.9550, -1.54321, 2.45678, 3.59901, 8192.5001]},
    )
    with pl.SQLContext(df=df, eager=True) as ctx:
        if decimals == 0:
            out = ctx.execute("SELECT TRUNCATE(n) AS n FROM df")
            assert_series_equal(out["n"], pl.Series("n", values=expected))

        out = ctx.execute(f'SELECT TRUNCATE("n",{decimals}) AS n FROM df')
        assert_series_equal(out["n"], pl.Series("n", values=expected))

        out = ctx.execute(f'SELECT TRUNC("n",{decimals}) AS n FROM df')
        assert_series_equal(out["n"], pl.Series("n", values=expected))


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_round_column_of_decimals_31770(engine: EngineType) -> None:
    df = pl.DataFrame(
        {
            "x": [1.25, 3.25, -2.345, None, 2.5, 1e300, 0.12345],
            "n": [0, 2, 1, 3, None, 400, 4],
        }
    ).with_columns(f=pl.col("x").cast(pl.Float32), i=pl.col("n") * 7)
    query = """
      SELECT
        ROUND(x, n) AS a,
        ROUND(1.98765e0, n) AS b,
        ROUND(x, NULL) AS c,
        ROUND(i, n) AS d
      FROM self
    """
    res = df.lazy().sql(query).collect(engine=engine)
    assert res.to_dict(as_series=False) == {
        "a": [1.0, 3.25, -2.3, None, None, 1e300, 0.1234],
        "b": [2.0, 1.99, 2.0, 1.988, None, 1.98765, 1.9876],
        "c": [None] * 7,
        "d": [0, 14, 7, 21, None, 2800, 28],
    }
    # Every row is rounded as with a literal.
    for n in (0, 1, 2, 4):
        for x in ("x", "f", "CAST(x % 10 AS DECIMAL(6, 3))"):
            res = df.sql(
                f"SELECT ROUND({x}, n) AS a, ROUND({x}, {n}) AS b FROM self WHERE n = {n}"
            )
            assert_series_equal(
                res["a"], res["b"], check_names=False, check_dtypes=False
            )


@pytest.mark.parametrize("n", ["n", "0"])
def test_round_null_decimal_31770(n: str) -> None:
    query = f"""
      SELECT ROUND(MAX(x), {n}) AS a FROM (VALUES (0, NULL), (1, 1.2)) AS t(n, x)
      GROUP BY n ORDER BY n
    """
    res = pl.sql(query).collect(engine="streaming")
    assert res["a"].to_list()[0] is None


@pytest.mark.parametrize("dtype", [pl.UInt64, pl.Int128, pl.UInt128])
def test_round_large_number_of_decimals_31770(dtype: PolarsDataType) -> None:
    data = {"x": [1.25, 1.25, 1.25], "n": [1, 2**63, None]}
    df = pl.DataFrame(data, schema={"x": pl.Float64, "n": dtype})
    res = df.sql("SELECT ROUND(x, n) AS a FROM self")
    assert res["a"].to_list() == [1.2, 1.25, None]


@pytest.mark.parametrize("expr", ["ROUND(x)", "ROUND(x, 2)", "ROUND(x, n)"])
def test_round_meta_without_schema(expr: str) -> None:
    assert pl.sql_expr(expr).meta.is_length_preserving()


def test_round_column_of_decimals_groups_31770() -> None:
    df = pl.DataFrame({"g": [1, 1, 2], "x": [1.234, 5.678, 9.876], "n": [1, 2, 2]})
    query = """
      SELECT g, SUM(ROUND(x, n)) AS a, ROUND(SUM(x), MIN(n)) AS b
      FROM self GROUP BY g ORDER BY g
    """
    res = df.sql(query)
    expected = pl.DataFrame({"g": [1, 2], "a": [6.88, 9.88], "b": [6.9, 9.88]})
    assert_frame_equal(res, expected)
    for n in ("n", "1 + 1", "NULL"):
        res = df.clear().sql(f"SELECT ROUND(x, {n}) AS a FROM self")
        assert res.schema == {"a": pl.Float64}
        assert res.height == 0


def test_round_ndigits_errors() -> None:
    df = pl.DataFrame({"n": [99.999]})
    with pl.SQLContext(df=df, eager=True) as ctx:
        with pytest.raises(
            SQLSyntaxError, match=r"invalid value for ROUND decimals \('!!'\)"
        ):
            ctx.execute("SELECT ROUND(n,'!!') AS n FROM df")

        with pytest.raises(
            SQLInterfaceError, match=r"ROUND .* negative decimals value \(-1\)"
        ):
            ctx.execute("SELECT ROUND(n,-1) AS n FROM df")

        with pytest.raises(
            pl.exceptions.InvalidOperationError, match="negative number of decimals"
        ):
            ctx.execute("SELECT ROUND(n, x) AS n FROM (SELECT n, -1 AS x FROM df) s")

        with pytest.raises(
            pl.exceptions.InvalidOperationError, match="expects an integer number"
        ):
            ctx.execute("SELECT ROUND(n, n) AS n FROM df")

        with pytest.raises(
            SQLSyntaxError, match=r"ROUND expects 1-2 arguments \(found 4\)"
        ):
            ctx.execute("SELECT ROUND(1.2345,6,7,8) AS n FROM df")


def test_stddev_variance() -> None:
    df = pl.DataFrame(
        {
            "v1": [-1.0, 0.0, 1.0],
            "v2": [5.5, 0.0, 3.0],
            "v3": [-10, None, 10],
            "v4": [-100.0, 0.0, -50.0],
        }
    )
    with pl.SQLContext(df=df) as ctx:
        # note: we support all common aliases for std/var
        out = ctx.execute(
            """
            SELECT
              STDEV(v1) AS "v1_std",
              STDDEV(v2) AS "v2_std",
              STDEV_SAMP(v3) AS "v3_std",
              STDDEV_SAMP(v4) AS "v4_std",
              VAR(v1) AS "v1_var",
              VARIANCE(v2) AS "v2_var",
              VARIANCE(v3) AS "v3_var",
              VAR_SAMP(v4) AS "v4_var"
            FROM df
            """
        ).collect()

        assert_frame_equal(
            out,
            pl.DataFrame(
                {
                    "v1_std": [1.0],
                    "v2_std": [2.7537852736431],
                    "v3_std": [14.142135623731],
                    "v4_std": [50.0],
                    "v1_var": [1.0],
                    "v2_var": [7.5833333333333],
                    "v3_var": [200.0],
                    "v4_var": [2500.0],
                }
            ),
        )


def test_population_stddev_variance_31768() -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 1, 2, 2, 3],
            "x": [1.0, 2.0, 4.0, None, 5.0, None],
            "n": [1, 3, None, 7, 7, None],
        }
    )
    aggs = """
        VAR_POP(x) AS vx,
        STDDEV_POP(x) AS sx,
        STDEV_POP(n) AS sn,
        VAR_POP(x) FILTER (WHERE n > 1) AS vf
    """
    # DuckDB has no `STDEV_POP`.
    duckdb_aggs = aggs.replace("STDEV_POP", "STDDEV_POP")

    for query in [
        "SELECT {} FROM self",
        "SELECT {} FROM self WHERE g > 9",
        "SELECT g, {} FROM self GROUP BY g ORDER BY g",
    ]:
        assert_sql_matches(
            df,
            query=query.format(duckdb_aggs),
            compare_with="duckdb",
            check_dtypes=True,
            engines=["in-memory", "streaming"],
        )
        assert_frame_equal(
            df.sql(query.format(aggs)), df.sql(query.format(duckdb_aggs))
        )

    assert_sql_matches(
        df,
        query="""
            SELECT g, x, VAR_POP(x) OVER (PARTITION BY g) AS v, STDDEV_POP(x) OVER () AS s
            FROM self ORDER BY g, x NULLS LAST
        """,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


def test_decimal_literal_arithmetic_is_exact() -> None:
    df = pl.DataFrame(
        {
            "disc": [D("0.04"), D("0.05"), D("0.06"), D("0.07"), D("0.08")],
            "qty": [1, 2, 3, 4, 5],
        },
        schema={"disc": pl.Decimal(15, 2), "qty": pl.Int64},
    )
    assert_sql_matches(
        df,
        query="""
            SELECT disc, qty
            FROM self
            WHERE disc BETWEEN .06 - 0.01 AND .06 + 0.01
              AND disc <= (0.03 + .01) * 2 - -0.01
            ORDER BY disc
        """,
        expected={"disc": [D("0.05"), D("0.06"), D("0.07")], "qty": [2, 3, 4]},
        compare_with="duckdb",
    )
    res = df.sql("SELECT 0.1 + 0.2 AS x, 1 + 2 AS y, 2 * 1.5 AS z FROM self LIMIT 1")
    assert res.row(0) == (D("0.3"), 3, D("3.0"))
    assert res.schema == {"x": pl.Decimal(1, 1), "y": pl.Int32, "z": pl.Decimal(2, 1)}


@pytest.mark.parametrize(
    "expr",
    [
        "0.1 + 0.2",
        "-.5 + .5",
        "-(0.5) * 2",
        "+1.5 + 1",
        "-(-1.5)",
        "1.5 - 3",
        "3 * 0.1",
        "1.10 * 1.10",
        "(1.5 + 0.5) * (2 - 0.5)",
        "1.5 + 2 * 0.25",
        "0.0000000000000000001 * 0.0000000000000000001",
        "12345678901234567890.123456789 + 0.000000001",
        # aligning 10^37 to scale 1 exceeds 38 digits, but the difference fits
        "10000000000000000000000000000000000000 - 9999999999999999999999999999999999999.9",
    ],
)
def test_literal_arithmetic_folds_exactly(expr: str) -> None:
    # literal-only `+`/`-`/`*` folds to one exact decimal literal, at scale max(s1, s2)
    # for `+`/`-` and s1 + s2 for `*`; Python's Decimal uses the same scales
    decimal_expr = re.sub(r"\d*\.\d+|\d+", lambda m: f"D('{m.group()}')", expr)
    with localcontext() as ctx:
        ctx.prec = 80
        expected = eval(decimal_expr)
    lf = pl.sql(f"SELECT {expr} AS x")
    assert lf.explain().startswith('DF ["x"]')
    res = lf.collect()
    assert res.item() == expected
    assert res.schema["x"].scale == -expected.as_tuple().exponent  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "expr",
    [
        # two valid scale-20 literals multiply to scale 40
        "0.00000000000000000001 * 0.00000000000000000001",
        # the exact sum needs 39 digits
        "9999999999999999999999999999999999999.9 + 0.1",
        "(0.5 * 99999999999999999999999999999999999999) * 3",
    ],
)
def test_literal_arithmetic_folding_overflow(expr: str) -> None:
    # folding does not round, unlike decimal arithmetic on columns
    with pytest.raises(SQLInterfaceError, match="numeric value out of range"):
        pl.sql(f"SELECT {expr} AS x", eager=True)


@pytest.mark.parametrize(
    ("expr", "expected", "dtype"),
    [
        # integer-only arithmetic stays on the ordinary path
        ("1 + 2", 3, pl.Int32),
        # eligible children fold even when the parent cannot
        ("0.1 + 0.2 + a", D("1.3"), pl.Decimal(38, 1)),
        ("0.1 + 0.2 = 0.3", True, pl.Boolean),
        # division is left to the engine, at scale max(s1, 16)
        ("0.5 / 0.25", D("2.0000000000000000"), pl.Decimal(38, 16)),
        ("1.5 + 0.5 / 2", D("1.7500000000000000"), pl.Decimal(38, 16)),
        # an exact literal combined with a float is approximate
        ("1.5 + CAST(1 AS FLOAT)", 2.5, pl.Float64),
        ("0.0 - 0.0", D("0.0"), pl.Decimal(1, 1)),
        # an exponent makes the literal approximate
        (
            "1.70141183460469231731687303715884105727e38 + 1.0",
            1.7014118346046923e38,
            pl.Float64,
        ),
    ],
)
def test_literal_arithmetic_fallback(
    expr: str, expected: object, dtype: pl.DataType
) -> None:
    res = pl.DataFrame({"a": [1]}).sql(f"SELECT {expr} AS x FROM self")
    assert res.schema == {"x": dtype}
    assert res.item() == expected


def test_literal_scientific_notation_arithmetic() -> None:
    result = pl.sql("SELECT 1e2 + 0.5 AS x", eager=True)
    assert_frame_equal(result, pl.DataFrame({"x": [100.5]}))


def test_int_div_true_division() -> None:
    df = pl.DataFrame({"num": [1], "denum": [3]})
    with pl.SQLContext(df=df, eager=True) as ctx:
        result = ctx.execute("SELECT num / denum AS div FROM df")
        assert_frame_equal(
            result,
            pl.DataFrame({"div": [1 / 3]}),
        )


def test_decimal_mul_div_result_scale() -> None:
    df = pl.DataFrame(
        {
            "a": [D("0.05")],
            "b": [D("0.05")],
            "c": [D("0.01")],
            "big": [D(10**35)],
            "i": [2],
        },
        schema={
            "a": pl.Decimal(15, 2),
            "b": pl.Decimal(15, 2),
            "c": pl.Decimal(38, 2),
            "big": pl.Decimal(38, 2),
            "i": pl.Int64,
        },
    )
    res = df.sql(
        """
        SELECT
          a * b AS mul, c * big AS mul_small_big, big * c AS mul_big_small,
          a * i AS mul_int, a * 3 AS mul_lit,
          big / big AS div_big, a / b AS div, a / i AS div_int, i / a AS int_div
        FROM self
        """
    )
    assert res.schema == pl.Schema(
        {
            "mul": pl.Decimal(38, 4),
            "mul_small_big": pl.Decimal(38, 4),
            "mul_big_small": pl.Decimal(38, 4),
            "mul_int": pl.Decimal(38, 2),
            "mul_lit": pl.Decimal(38, 2),
            "div_big": pl.Decimal(38, 16),
            "div": pl.Decimal(38, 16),
            "div_int": pl.Decimal(38, 16),
            "int_div": pl.Decimal(38, 16),
        }
    )
    assert res.row(0) == (
        D("0.0025"),
        D(10**33),
        D(10**33),
        D("0.10"),
        D("0.15"),
        D("1.0000000000000000"),
        D("1.0000000000000000"),
        D("0.0250000000000000"),
        D("40.0000000000000000"),
    )


@pytest.mark.parametrize(
    ("expr", "expected", "dtype"),
    [
        # scale max(s1, 16)
        ("CAST(5.0 AS DECIMAL(2,1)) / 2", D("2.5000000000000000"), pl.Decimal(38, 16)),
        ("CAST(2.0 AS DECIMAL(2,1)) / 3", D("0.6666666666666667"), pl.Decimal(38, 16)),
        (
            "CAST(-2.0 AS DECIMAL(2,1)) / 3",
            D("-0.6666666666666667"),
            pl.Decimal(38, 16),
        ),
        ("CAST(2 AS DECIMAL(5,0)) / 3", D("0.6666666666666667"), pl.Decimal(38, 16)),
        # a dividend scale above 16 is kept
        (
            "CAST(2 AS DECIMAL(20,18)) / 3",
            D("0.666666666666666667"),
            pl.Decimal(38, 18),
        ),
        # half-even: half-up would give ±0.0000000000000003
        (
            "CAST(0.0000000000000005 AS DECIMAL(38,16)) / 2",
            D("0.0000000000000002"),
            pl.Decimal(38, 16),
        ),
        (
            "CAST(-0.0000000000000005 AS DECIMAL(38,16)) / 2",
            D("-0.0000000000000002"),
            pl.Decimal(38, 16),
        ),
        (
            "CAST(0.0000000000000015 AS DECIMAL(38,16)) / 2",
            D("0.0000000000000008"),
            pl.Decimal(38, 16),
        ),
    ],
)
def test_decimal_div_scale_and_rounding(
    expr: str, expected: D, dtype: pl.DataType
) -> None:
    res = pl.sql(f"SELECT {expr} AS x", eager=True)
    assert res.schema == pl.Schema({"x": dtype})
    assert res.item() == expected


def test_decimal_mul_scale_limit() -> None:
    # A product is exact if the digits fit or if no operand has 16 or more decimals.
    # Others are rounded half-even to the larger scale of the operands.
    df = pl.DataFrame(
        {
            "a": [D("0.0000000001")],
            "b": [D("0.0000000001")],
            "q": [D("1.0000000000000005")],
            "r": [D("0.1")],
            "s": [D("2")],
        },
        schema={
            "a": pl.Decimal(10, 10),
            "b": pl.Decimal(38, 10),
            "q": pl.Decimal(38, 16),
            "r": pl.Decimal(19, 16),
            "s": pl.Decimal(38, 25),
        },
    )
    query = "a * a AS aa, b * b AS bb, r * r AS rr, q * r AS qr, q * s AS qs"
    res = df.sql(f"SELECT {query} FROM self")
    assert res.schema == {
        "aa": pl.Decimal(38, 20),
        "bb": pl.Decimal(38, 20),
        "rr": pl.Decimal(38, 32),
        "qr": pl.Decimal(38, 16),
        "qs": pl.Decimal(38, 25),
    }
    assert res.row(0) == (
        D("1e-20"),
        D("1e-20"),
        D("0.01"),
        D("0.1000000000000000"),
        D("2.000000000000001"),
    )
    assert_frame_equal(df.select(*pl.sql_expr(query.split(", "))), res)
    assert df.sql("SELECT a / (a * a) AS x FROM self").item() == D(10**10)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT (a / b) * (a / b) AS p FROM self",
        "SELECT SUM(a / b) * SUM(a / b) AS p FROM self GROUP BY b",
        "SELECT q * q AS p FROM (SELECT a / b AS q FROM self) t",
        "SELECT l.q * r.q AS p FROM (SELECT b, a / b AS q FROM self) l"
        " JOIN (SELECT b, a / b AS q FROM self) r ON l.b = r.b",
        "SELECT q * (SELECT MAX(a / b) FROM self) AS p FROM (SELECT a / b AS q FROM self) t",
    ],
)
def test_decimal_mul_of_quotients(query: str) -> None:
    # The exact product of two quotients of 10^10 needs more than 38 digits.
    df = pl.DataFrame(
        {"a": [D(10**10)], "b": [D(1)]},
        schema=dict.fromkeys("ab", pl.Decimal(15, 2)),
    )
    res = df.sql(query)
    assert res.schema == {"p": pl.Decimal(38, 16)}
    assert res.item() == D(10**20)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_decimal_mul_scale_depends_only_on_operand_dtypes(engine: EngineType) -> None:
    # The same value and dtype, as a column, a quotient and a collected quotient.
    column = pl.DataFrame(
        {"k": [1], "x": [D("0.5")]}, schema_overrides={"x": pl.Decimal(38, 16)}
    )
    quotient = "(SELECT k, k / 2.0 AS x FROM k)"
    with pl.SQLContext(c=column, k=column.select("k")) as ctx:
        ctx.register("q", ctx.execute(f"SELECT * FROM {quotient} t").collect())
        for source in (
            "c",
            "q",
            quotient,
            f"(SELECT l.* FROM c l SEMI JOIN {quotient} r ON l.k = r.k)",
            f"(SELECT l.* FROM c l ANTI JOIN {quotient} r ON l.k = r.k + 1)",
        ):
            query = f"SELECT x * x AS p, TYPEOF(x * x) AS t FROM {source} s"
            lf = ctx.execute(query)
            assert lf.collect_schema() == {"p": pl.Decimal(38, 16), "t": pl.String}
            assert lf.collect(engine=engine).rows() == [(D("0.25"), "DECIMAL(38,16)")]

            query = f"SELECT s.k FROM {source} s JOIN c ON s.x * s.x = c.x * c.x"
            assert ctx.execute(query).collect(engine=engine).rows() == [(1,)]


def test_decimal_chained_ratios() -> None:
    df = pl.DataFrame(
        {"price": [D("12345.67"), D("9876543.21")], "rate": [D("100.50"), D("7.25")]},
        schema=dict.fromkeys(("price", "rate"), pl.Decimal(15, 2)),
    )
    res = df.sql(
        """
        SELECT
          (price / rate) * (price / rate) * (rate / price) AS ratios,
          price * (1 - rate / 100.0) * (1 + rate / 100.0) AS net
        FROM self
        """
    )
    assert res.schema == dict.fromkeys(("ratios", "net"), pl.Decimal(38, 16))
    with localcontext() as ctx:
        ctx.prec = 80
        for (ratio, net), (price, rate) in zip(res.rows(), df.rows(), strict=True):
            assert abs(ratio / (price / rate) - 1) < D("1e-9")
            assert net == price * (1 - (rate / 100) ** 2)


def test_decimal_ratio_with_large_integer() -> None:
    n = 2**63 - 1
    df = pl.DataFrame({"x": [1], "n": [n]})
    res = df.sql(
        """
        SELECT
          (n / 1.0) * 1.0000 AS product,
          CASE WHEN x = 1 THEN x / 1.0 * 1.0000 ELSE n END AS branch
        FROM self
        """
    )
    assert res.rows() == [(D(n), D(1))]


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
def test_decimal_sum_and_avg_of_quotients(engine: EngineType) -> None:
    df = pl.DataFrame({"g": [1, 1, 1], "x": [9_500_000_000] * 3}).set_sorted("g")
    lf = df.lazy().sql("SELECT SUM((x / 1.0) * (x / 1.0)) AS x FROM self GROUP BY g")
    assert lf.collect(engine=engine).item() == D(270750000000000000000)

    lf = pl.LazyFrame({"g": [1, 1], "x": [8999999999999998, -8999999999999997]})
    for query in (
        "SELECT AVG(x / 1000000.0) FROM self",
        "SELECT AVG(x / 1000000.0) FROM self GROUP BY g",
        "SELECT DISTINCT AVG(x / 1000000.0) OVER (PARTITION BY g) FROM self",
    ):
        assert lf.sql(query).collect(engine=engine).item() == 5e-7


def test_decimal_mul_div_out_of_range() -> None:
    df = pl.DataFrame(
        {"a": [D("10")], "big": [D(10**33)]},
        schema={"a": pl.Decimal(38, 36), "big": pl.Decimal(38, 0)},
    )
    with pytest.raises(pl.exceptions.ComputeError, match="overflow in decimal"):
        df.sql("SELECT a * a FROM self")
    # 10^33 at scale 16 loses leading digits
    with pytest.raises(pl.exceptions.ComputeError, match="overflow in decimal"):
        df.sql("SELECT big / 1 FROM self")


def test_decimal_mul_skips_values_under_null_lists() -> None:
    # The masked first row would overflow.
    mask = pl.Series([False, True])
    df = pl.DataFrame(
        {"a": [[D(10**37)], [D(1)]]}, schema={"a": pl.List(pl.Decimal(38, 0))}
    ).with_columns(b=pl.col("a").list.to_array(1))
    out = df.select(
        pl.when(mask).then("a").list.eval(pl.sql_expr('"" * 100')),
        pl.when(mask).then("b").arr.eval(pl.sql_expr('"" * 100')),
    )
    assert out.rows() == [(None, None), ([D(100)], [D(100)])]


def test_decimal_mul_div_float_and_int_unchanged() -> None:
    df = pl.DataFrame(
        {"a": [D("1.50")], "f": [2.0], "i": [3], "j": [2]},
        schema={"a": pl.Decimal(10, 2), "f": pl.Float64, "i": pl.Int64, "j": pl.Int64},
    )
    res = df.sql(
        "SELECT a * f AS af, a / f AS adf, i / j AS ij, i * j AS imj FROM self"
    )
    assert res.schema == pl.Schema(
        {"af": pl.Float64, "adf": pl.Float64, "ij": pl.Float64, "imj": pl.Int64}
    )
    assert res.row(0) == (3.0, 0.75, 1.5, 6)


def test_decimal_div_scale_ignores_dividend_precision() -> None:
    # `a * 1` and `a + 0` widen the dividend to precision 38 but keep its scale,
    # so the division scale, and the result, must not change
    df = pl.DataFrame(
        {"a": [D("1.00"), D("0.05")], "b": [D("3.01"), D("0.03")]},
        schema={"a": pl.Decimal(7, 2), "b": pl.Decimal(7, 2)},
    )
    dividends = df.sql("SELECT a, a * 1 AS a_mul, a + 0 AS a_add FROM self")
    assert dividends.schema == pl.Schema(
        {"a": pl.Decimal(7, 2), "a_mul": pl.Decimal(38, 2), "a_add": pl.Decimal(38, 2)}
    )
    res = df.sql("SELECT a / b AS x, (a * 1) / b AS y, (a + 0) / b AS z FROM self")
    assert res.schema == pl.Schema(dict.fromkeys("xyz", pl.Decimal(38, 16)))
    assert res.rows() == [
        (D("0.3322259136212625"),) * 3,
        (D("1.6666666666666667"),) * 3,
    ]


def test_decimal_ratio_comparison_uses_division_scale() -> None:
    # Both ratios are 0.33 at scale 2, but 0.33333333 < 0.33557047 at scale 8.
    df = pl.DataFrame(
        {
            "g": [1, 1, 2],
            "x": [D("0.50"), D("0.50"), D("1.00")],
            "y": [D("1.50"), D("1.50"), D("2.00")],
            "z": [D("0.50"), D("0.50"), D("1.00")],
            "w": [D("1.49"), D("1.49"), D("2.00")],
        },
        schema={
            "g": pl.Int64,
            "x": pl.Decimal(7, 2),
            "y": pl.Decimal(7, 2),
            "z": pl.Decimal(7, 2),
            "w": pl.Decimal(7, 2),
        },
    )
    res = df.sql(
        """
        SELECT g, SUM(x) / SUM(y) AS xy, SUM(z) / SUM(w) AS zw,
               SUM(z) / SUM(w) > SUM(x) / SUM(y) AS gt
        FROM self GROUP BY g ORDER BY g
        """
    )
    assert res.schema == pl.Schema(
        {
            "g": pl.Int64(),
            "xy": pl.Decimal(38, 16),
            "zw": pl.Decimal(38, 16),
            "gt": pl.Boolean(),
        }
    )
    assert res.to_dict(as_series=False) == {
        "g": [1, 2],
        "xy": [D("0.3333333333333333"), D("0.5000000000000000")],
        "zw": [D("0.3355704697986577"), D("0.5000000000000000")],
        "gt": [True, False],
    }

    res = df.sql(
        "SELECT g FROM self GROUP BY g HAVING SUM(z) / SUM(w) > SUM(x) / SUM(y)"
    )
    assert res["g"].to_list() == [1]

    res = df.sql(
        """
        WITH s AS (
          SELECT g, SUM(x) AS sx, SUM(y) AS sy, SUM(z) AS sz, SUM(w) AS sw
          FROM self GROUP BY g
        )
        SELECT g FROM s WHERE sz / sw > sx / sy
        """
    )
    assert res["g"].to_list() == [1]


@pytest.mark.parametrize("expr", ["a * b", "a / b", "a / i", "i / a", "a * f", "i / i"])
def test_decimal_mul_div_same_for_every_sql_entry_point(expr: str) -> None:
    # the result scale depends on the operand types, which `sql_expr` only learns when
    # the expression is planned against a frame
    df = pl.DataFrame(
        {"a": [D("0.05")], "b": [D("0.07")], "i": [3], "f": [2.0]},
        schema={
            "a": pl.Decimal(7, 2),
            "b": pl.Decimal(7, 2),
            "i": pl.Int64,
            "f": pl.Float64,
        },
    )
    expected = df.sql(f"SELECT {expr} AS x FROM self")
    assert_frame_equal(df.select(pl.sql_expr(f"{expr} AS x")), expected)
    assert_frame_equal(
        df.lazy().select(pl.sql_expr(expr).alias("x")).collect(), expected
    )
    assert (
        pl.SQLContext(t=df)
        .execute(f"SELECT {expr} AS x FROM t", eager=True)
        .equals(expected)
    )


@pytest.mark.parametrize(
    ("expr", "dtype"),
    [
        ("1.5", pl.Decimal(2, 1)),
        ("-1.5", pl.Decimal(2, 1)),
        ("+1.5", pl.Decimal(2, 1)),
        ("1.0000", pl.Decimal(5, 4)),
        (".05", pl.Decimal(2, 2)),
        ("1e2", pl.Float64),
        ("1.5E0", pl.Float64),
    ],
)
def test_exact_numeric_literal_dtype(expr: str, dtype: pl.DataType) -> None:
    # digits with a decimal point are an exact decimal at the spelled scale; an
    # exponent makes the literal approximate
    assert pl.sql(f"SELECT {expr} AS x").collect_schema() == {"x": dtype}


@pytest.mark.parametrize(
    "expr",
    [
        "5.0 / 2",
        "2.0 / 3",
        "-2.0 / 3",
        "0.000005 / 2",
        "-0.000005 / 2",
        "0.00000001 / 3",
    ],
)
def test_exact_literal_division_matches_cast(expr: str) -> None:
    # a bare literal is the same exact decimal as its spelled cast
    def spelled_cast(m: re.Match[str]) -> str:
        int_digits, frac = m.group(2).lstrip("0"), m.group(3)
        return (
            f"CAST({m.group(1)} AS DECIMAL({len(int_digits) + len(frac)}, {len(frac)}))"
        )

    cast = re.sub(r"(-?(\d*)\.(\d+))", spelled_cast, expr)
    assert_frame_equal(
        pl.sql(f"SELECT {expr} AS x", eager=True),
        pl.sql(f"SELECT {cast} AS x", eager=True),
    )


def test_exact_literal_with_columns() -> None:
    df = pl.DataFrame(
        {
            "i": [1, 2, 3],
            "f": [0.1, 0.2, 0.3],
            "f32": pl.Series([1.0, 2.0, 3.0], dtype=pl.Float32),
            "a": pl.Series([D("1.00"), D("0.05"), D("3.01")], dtype=pl.Decimal(7, 2)),
            "b": pl.Series([D("3.01"), D("1.00"), D("3.01")], dtype=pl.Decimal(7, 2)),
        }
    )
    res = df.sql(
        """
        SELECT i * 0.5 AS i_half, i / 2.0 AS i_div, a * 1.0000 AS a_one,
               (a * 1.0000) / b AS ratio, f32 * 1.5 AS f32_mul, f * 1.5 AS f_mul,
               a * f32 AS a_f32, i > 1.5 AS i_gt, a > 0.333 AS a_gt
        FROM self
        """
    )
    assert res.schema == pl.Schema(
        {
            "i_half": pl.Decimal(38, 1),
            "i_div": pl.Decimal(38, 16),
            "a_one": pl.Decimal(38, 6),
            "ratio": pl.Decimal(38, 16),
            # a literal combined with a float is approximate at the float's width;
            # a decimal column with a Float32 column is Float64, as in Postgres
            "f32_mul": pl.Float32(),
            "f_mul": pl.Float64(),
            "a_f32": pl.Float64(),
            "i_gt": pl.Boolean(),
            "a_gt": pl.Boolean(),
        }
    )
    assert res.select("i_half", "i_div", "a_one", "ratio", "i_gt", "a_gt").rows() == [
        (
            D("0.5"),
            D("0.5000000000000000"),
            D("1.000000"),
            D("0.3322259136212625"),
            False,
            True,
        ),
        (
            D("1.0"),
            D("1.0000000000000000"),
            D("0.050000"),
            D("0.0500000000000000"),
            True,
            False,
        ),
        (
            D("1.5"),
            D("1.5000000000000000"),
            D("3.010000"),
            D("1.0000000000000000"),
            True,
            True,
        ),
    ]
    assert res["f32_mul"].to_list() == [1.5, 3.0, 4.5]


@pytest.mark.parametrize(
    ("literal", "values", "dtype"),
    [
        ("2", [4, 4, 2, None], pl.Int64),
        ("1.5e0", [3.0, 3.0, 1.5, None], pl.Float64),
        ("1.5", [D("3.0"), D("3.0"), D("1.5"), None], pl.Decimal(38, 1)),
        ("+1.5", [D("3.0"), D("3.0"), D("1.5"), None], pl.Decimal(38, 1)),
        ("(1.5)", [D("3.0"), D("3.0"), D("1.5"), None], pl.Decimal(38, 1)),
        ("-1.5", [D("-3.0"), D("-3.0"), D("-1.5"), None], pl.Decimal(38, 1)),
    ],
)
def test_sum_of_literal(literal: str, values: list[object], dtype: pl.DataType) -> None:
    # SUM of a literal counts it once per row, including under unary +/-
    df = pl.DataFrame({"g": [1, 1, 2]})
    ctx = pl.SQLContext(t=df, e=df.clear())

    grouped = ctx.execute(
        f"SELECT g, SUM({literal}) AS s FROM t GROUP BY g ORDER BY g", eager=True
    )
    assert grouped.schema["s"] == dtype
    assert grouped["s"].to_list() == values[1:3]

    total = ctx.execute(f"SELECT SUM({literal}) AS s FROM t", eager=True)
    assert total.item() == values[0] + values[2]  # type: ignore[operator]

    windowed = ctx.execute(
        f"SELECT SUM({literal}) OVER (PARTITION BY g) AS s FROM t", eager=True
    )
    assert windowed["s"].to_list() == values[:3]

    distinct = ctx.execute(f"SELECT SUM(DISTINCT {literal}) AS s FROM t", eager=True)
    assert distinct.item() == values[2]

    empty = ctx.execute(f"SELECT SUM({literal}) AS s FROM e", eager=True)
    assert empty.item() is None


def test_values_and_arrays_take_the_supertype_of_all_elements() -> None:
    res = pl.sql("SELECT * FROM (VALUES (1.5, 1), (2.25, 2.5e0)) AS v(a, b)").collect()
    assert res.schema == pl.Schema({"a": pl.Decimal(3, 2), "b": pl.Float64()})
    assert res.rows() == [(D("1.50"), 1.0), (D("2.25"), 2.5)]

    res = pl.sql("SELECT ARRAY[1, 2.5] AS a, ARRAY[1.5, 2.25] AS b", eager=True)
    assert res.schema == pl.Schema(
        {"a": pl.List(pl.Decimal(38, 1)), "b": pl.List(pl.Decimal(3, 2))}
    )
    assert res.row(0) == ([D("1.0"), D("2.5")], [D("1.50"), D("2.25")])


def test_in_list_of_exact_literals() -> None:
    df = pl.DataFrame(
        {
            "f": [0.1, 0.2, 0.3],
            "a": pl.Series([D("1.00"), D("0.05"), D("3.01")], dtype=pl.Decimal(7, 2)),
        }
    )
    res = df.sql(
        """
        SELECT f IN (0.1, 0.2) AS f_in,
               -- 0.051 and 123456789.00 can't equal any Decimal(7, 2) value
               a IN (1, 0.050, 0.051, 123456789.00) AS a_in,
               a NOT IN (1.0) AS a_not_in
        FROM self
        """
    )
    assert res.to_dict(as_series=False) == {
        "f_in": [True, True, False],
        "a_in": [True, True, False],
        "a_not_in": [False, True, True],
    }


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("POWER(4, 0.5)", 2.0),
        ("SIN(0.0)", 0.0),
        ("DEGREES(0.0)", 0.0),
        ("ATAN2(0.0, 1)", 0.0),
        ("SUBSTR('abc', 1, 1.5)", "a"),
        ("APPROX_QUANTILE(v, 0.5)", 2),
        ("SQRT(4.0)", 2.0),
    ],
)
def test_float_only_functions_take_exact_literals(expr: str, expected: object) -> None:
    # these are only defined on floats, so an exact literal argument is approximate
    df = pl.DataFrame({"v": [1, 2, 3]})
    assert df.sql(f"SELECT {expr} AS x FROM self LIMIT 1").item() == expected


def test_decimal_mod_and_integer_division() -> None:
    # exact, for literals and columns alike
    df = pl.DataFrame({"a": [D("7.50"), D("3.01")], "b": [D("2.00"), D("1.00")]})
    res = df.sql(
        """
        SELECT a % b AS m, MOD(a, b) AS f, a // b AS d, DIV(a, b) AS q,
               7.5 % 2 AS lm, 7.5 // 2 AS ld
        FROM self
        """
    )
    assert res.schema == pl.Schema(
        {
            "m": pl.Decimal(38, 2),
            "f": pl.Decimal(38, 2),
            # the integer quotient of decimals is an exact decimal, as in Postgres
            "d": pl.Decimal(38, 0),
            "q": pl.Decimal(38, 0),
            "lm": pl.Decimal(38, 1),
            "ld": pl.Decimal(38, 0),
        }
    )
    assert res.rows() == [
        (D("1.50"), D("1.50"), D("3"), D("3"), D("1.5"), D("3")),
        (D("0.01"), D("0.01"), D("3"), D("3"), D("1.5"), D("3")),
    ]


def test_quantile_rejects_exact_literal_out_of_range() -> None:
    df = pl.DataFrame({"v": [1, 2, 3]})
    with pytest.raises(ComputeError, match=r"between 0\.0 and 1\.0"):
        df.sql("SELECT APPROX_QUANTILE(v, 1.5) FROM self")


@pytest.mark.parametrize(
    ("quantile", "error", "match"),
    [
        ("1.5", ComputeError, r"between 0\.0 and 1\.0"),
        ("NULL", ComputeError, "got null"),
        ("TRUE", SchemaError, "dtype 'numeric'"),
    ],
)
@pytest.mark.parametrize(
    "func",
    [
        "QUANTILE_CONT(v, {q})",
        "QUANTILE_DISC(v, {q})",
        "APPROX_QUANTILE(v, {q})",
        "PERCENTILE_CONT({q}) WITHIN GROUP (ORDER BY v)",
    ],
)
def test_quantile_invalid_literal(
    func: str, quantile: str, error: type[Exception], match: str
) -> None:
    df = pl.DataFrame({"v": [1, 2, 3]})
    with pytest.raises(error, match=match):
        df.sql(f"SELECT {func.format(q=quantile)} FROM self")


def test_mod_and_integer_division_truncate() -> None:
    # SQL `%`/MOD take the dividend's sign and DIV/`//` round toward zero, for every
    # numeric type (the expression API floors instead)
    df = pl.DataFrame(
        {
            "i": [-7, 7, -8],
            "j": [2, -2, 2],
            "f": [-7.5, 7.5, -8.0],
            "a": [D("-7.50"), D("7.50"), D("-8.00")],
            "b": [D("2.0"), D("-2.0"), D("2.0")],
        },
        schema={
            "i": pl.Int32,
            "j": pl.Int32,
            "f": pl.Float64,
            "a": pl.Decimal(7, 2),
            "b": pl.Decimal(3, 1),
        },
    )
    assert_sql_matches(
        df,
        query="""
            SELECT i % j AS ii, MOD(i, j) AS mi, f % j AS fi, a % b AS ab,
                   a % j AS aj, i % b AS ib
            FROM self
        """,
        compare_with="duckdb",
        expected={
            "ii": [-1, 1, 0],
            "mi": [-1, 1, 0],
            "fi": [-1.5, 1.5, -0.0],
            "ab": [D("-1.50"), D("1.50"), D("0.00")],
            "aj": [D("-1.50"), D("1.50"), D("0.00")],
            "ib": [D("-1.0"), D("1.0"), D("0.0")],
        },
    )
    res = df.sql(
        "SELECT DIV(i, j) AS di, i // j AS fi, DIV(a, b) AS da, a // b AS fa FROM self"
    )
    assert res.schema == pl.Schema(
        {
            "di": pl.Int64(),
            "fi": pl.Int64(),
            "da": pl.Decimal(38, 0),
            "fa": pl.Decimal(38, 0),
        }
    )
    assert res.to_dict(as_series=False) == {
        "di": [-3, -3, -4],
        "fi": [-3, -3, -4],
        "da": [D("-3"), D("-3"), D("-4")],
        "fa": [D("-3"), D("-3"), D("-4")],
    }


@pytest.mark.parametrize(
    ("expr", "expected", "dtype"),
    [
        # rounding can carry into another integer digit: 0.5 -> 1.0
        ("CEIL(0.5)", D("1.0"), pl.Decimal(2, 1)),
        ("FLOOR(-0.5)", D("-1.0"), pl.Decimal(2, 1)),
        ("ROUND(9.5)", D("10.0"), pl.Decimal(3, 1)),
        # decimals round half away from zero, as in Postgres
        ("ROUND(0.5)", D("1.0"), pl.Decimal(2, 1)),
        ("ROUND(-0.5)", D("-1.0"), pl.Decimal(2, 1)),
        ("ROUND(1.25, 1)", D("1.30"), pl.Decimal(4, 2)),
        # floats keep rounding half to even, as in Postgres
        ("ROUND(2.5e0)", 2.0, pl.Float64),
    ],
)
def test_rounding_exact_literals(
    expr: str, expected: object, dtype: pl.DataType
) -> None:
    res = pl.sql(f"SELECT {expr} AS x", eager=True)
    assert res.schema == {"x": dtype}
    assert res.item() == expected


@pytest.mark.parametrize(
    ("expr", "expected", "dtype"),
    [
        # the unused branch of a floored-and-corrected lowering would overflow
        ("0.01 % 10000000000000000000000000000000000000", D("0.01"), pl.Decimal(38, 2)),
        (
            "DIV(0.01, -10000000000000000000000000000000000000)",
            D("0"),
            pl.Decimal(38, 0),
        ),
        (
            "DIV(CAST(0.1 AS DECIMAL(38,38)), CAST(0.9 AS DECIMAL(38,38)))",
            D("0"),
            pl.Decimal(38, 0),
        ),
        # a floored float remainder can't be corrected back to 1e-20
        ("1e-20 % -1e0", 1e-20, pl.Float64),
        ("7 % 0", None, pl.Int32),
        # a large quotient is exact rather than null
        (
            "DIV(CAST(100000000000000000000000000000 AS DECIMAL(38,0)), 1)",
            D(10**29),
            pl.Decimal(38, 0),
        ),
        # the quotient 9 fits Decimal(38, 0) but not the operands' Decimal(38, 38)
        (
            "DIV(CAST(0.9 AS DECIMAL(38,38)), CAST(0.1 AS DECIMAL(38,38)))",
            D("9"),
            pl.Decimal(38, 0),
        ),
        # the quotient 128 fits the Int64 result but not the operands' Int8
        ("DIV(CAST(-128 AS TINYINT), CAST(-1 AS TINYINT))", 128, pl.Int64),
        ("CAST(-128 AS TINYINT) // CAST(-1 AS TINYINT)", 128, pl.Int64),
        ("CAST(-128 AS TINYINT) % CAST(-1 AS TINYINT)", 0, pl.Int8),
    ],
)
def test_truncating_mod_and_div_edge_cases(
    expr: str, expected: object, dtype: pl.DataType
) -> None:
    res = pl.sql(f"SELECT {expr} AS x", eager=True)
    assert res.schema == {"x": dtype}
    assert res.item() == expected


def test_integer_division_overflow_raises() -> None:
    # the quotient doesn't fit Int64: raise instead of producing null
    with pytest.raises(pl.exceptions.InvalidOperationError, match="conversion from"):
        pl.sql("SELECT DIV(3.7e19, 1) AS x", eager=True)
    df = pl.DataFrame({"x": pl.Series([-(2**63)], dtype=pl.Int64)})
    with pytest.raises(
        pl.exceptions.ComputeError, match="overflow in integer division"
    ):
        df.sql("SELECT DIV(x, -1) FROM self")


@pytest.mark.parametrize(
    "expr",
    [
        "a * b",
        "a / b",
        "a % 0.03",
        "DIV(a, 0.02)",
        "f4 + 2.0",
        "f4 % 2.0",
        "f4 * 1.5",
        "f4 = 2.5",
        "f = 0.1",
        "f4 IN (2.5, 3.5)",
        "a IN (0.050, 1)",
        "(CASE WHEN f4 > 0 THEN 2.5 ELSE 1.5 END) = f4",
        "SIN(a)",
        "ROUND(a, 1)",
    ],
)
def test_exact_literal_semantics_same_for_every_sql_entry_point(expr: str) -> None:
    # literal and decimal semantics depend on the operand types, which `sql_expr` only
    # learns when the expression is planned against a frame
    df = pl.DataFrame(
        {
            "a": [D("0.05")],
            "b": [D("0.07")],
            "f4": pl.Series([2.5], dtype=pl.Float32),
            "f": [0.1],
        },
        schema_overrides={"a": pl.Decimal(7, 2), "b": pl.Decimal(7, 2)},
    )
    expected = df.sql(f"SELECT {expr} AS x FROM self")
    assert_frame_equal(df.select(pl.sql_expr(f"{expr} AS x")), expected)
    assert_frame_equal(
        df.lazy().select(pl.sql_expr(expr).alias("x")).collect(), expected
    )


def test_decimal_literal_takes_float_width() -> None:
    df = pl.DataFrame({"f4": pl.Series([2.5, 0.1], dtype=pl.Float32)})
    res = df.select(
        add=pl.sql_expr("f4 + 2.0"),
        rem=pl.sql_expr("f4 % 2.0"),
        eq=pl.sql_expr("f4 = 0.1"),
    )
    assert res.schema == pl.Schema(
        {"add": pl.Float32(), "rem": pl.Float32(), "eq": pl.Boolean()}
    )
    # 0.1 compared at Float32, as a float literal would be
    assert res["eq"].to_list() == [False, True]


@pytest.mark.parametrize(
    "expr",
    [
        "f = 0.9728340843400927",
        "f IN (0.9728340843400927, 1.5)",
        "(CASE WHEN f > 0 THEN 0.9728340843400927 ELSE 0.1 END) = f",
        "f - 0.9728340843400927 = 0",
    ],
)
def test_decimal_literal_converts_to_the_nearest_float(expr: str) -> None:
    # rounding the mantissa before dividing by 10^16 is one ULP off here
    df = pl.DataFrame({"f": [0.9728340843400927]})
    assert df.sql(f"SELECT {expr} AS x FROM self").item() is True


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_random(engine: EngineType) -> None:
    t = pl.DataFrame({"x": range(100)})
    ctx = pl.SQLContext(t=t)

    res = ctx.execute(
        "SELECT RANDOM() AS a, RANDOM() AS b FROM t WHERE x >= 10"
    ).collect(engine=engine)
    assert res.schema == pl.Schema({"a": pl.Float64, "b": pl.Float64})
    assert res.height == 90
    for s in res.iter_columns():
        assert 0.0 <= s.min() <= s.max() < 1.0  # type: ignore[operator]
        assert s.n_unique() == 90
    assert not (res["a"] == res["b"]).any()

    pl.set_random_seed(0)
    first = ctx.execute("SELECT RANDOM() AS r FROM t").collect(engine=engine)
    pl.set_random_seed(0)
    second = ctx.execute("SELECT RANDOM() AS r FROM t").collect(engine=engine)
    assert_frame_equal(first, second)

    queries = {
        "SELECT COUNT(*) FROM t WHERE RANDOM() < 0": 0,
        "SELECT COUNT(*) FROM t WHERE RANDOM() < 1": 100,
        "SELECT COUNT(*) FROM t AS a JOIN t AS b ON a.x < 3 AND RANDOM() < 1": 300,
        "SELECT RANDOM() < 1": True,
        (
            "SELECT COUNT(b.x) FROM t AS a LEFT JOIN t AS b "
            "ON b.x = (SELECT x FROM t ORDER BY RANDOM() LIMIT 1)"
        ): 100,
        "SELECT (SELECT x FROM t ORDER BY RANDOM() LIMIT 1) BETWEEN 0 AND 99": True,
        "SELECT MIN(FLOOR(RANDOM() * 10)) >= 0 AND MAX(FLOOR(RANDOM() * 10)) <= 9 FROM t": True,
    }
    for query, expected in queries.items():
        assert ctx.execute(query).collect(engine=engine).item() == expected


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_random_with_aggregates(engine: EngineType) -> None:
    t = pl.DataFrame({"g": [1, 1, 2, 2, 2], "x": range(5)})
    ctx = pl.SQLContext(t=t)

    # Outside the aggregates, RANDOM() runs on the aggregated rows.
    for query, height in [
        ("SELECT RANDOM() AS r, COUNT(*) AS n FROM t", 1),
        ("SELECT COUNT(*) AS n, RANDOM() AS r FROM t WHERE FALSE", 1),
        ("SELECT g, FLOOR(RANDOM() * 10) AS r FROM t GROUP BY g", 2),
        ("SELECT g, AVG(RANDOM()) AS r FROM t GROUP BY g", 2),
        ("SELECT g, COUNT(*) AS n FROM t GROUP BY g HAVING AVG(RANDOM()) < 1", 2),
        ("SELECT COUNT(*) AS n FROM t HAVING RANDOM() < 1", 1),
        ("SELECT g, COUNT(*) AS n FROM t GROUP BY g ORDER BY RANDOM()", 2),
    ]:
        res = ctx.execute(query).collect(engine=engine)
        assert res.height == height
        assert all(dt.is_numeric() for dt in res.dtypes)

    # Two calls are two draws.
    u = pl.DataFrame({"y": range(10_000)})
    n = (
        pl.SQLContext(t=u, u=u)
        .execute(
            """
            SELECT COUNT(*) FROM t WHERE EXISTS (
                SELECT 1 FROM u WHERE u.y = t.y AND (RANDOM() < 0.5 OR RANDOM() < 0.5)
            )
            """
        )
        .collect(engine=engine)
        .item()
    )
    assert 7_000 < n < 8_000

    # Equal subqueries are separate draws too.
    res = (
        pl.SQLContext(t=u, u=u)
        .execute(
            """
            SELECT
                EXISTS (SELECT 1 FROM u WHERE u.y = t.y AND RANDOM() < 0.5) AS a,
                EXISTS (SELECT 1 FROM u WHERE u.y = t.y AND RANDOM() < 0.5) AS b
            FROM t
            """
        )
        .collect(engine=engine)
    )
    assert 0.45 < (res["a"] == res["b"]).mean() < 0.55  # type: ignore[operator]

    # GROUP BY and ORDER BY read a drawn value by its alias or position.
    ctx = pl.SQLContext(t=u)
    for group_by in ["r", "1"]:
        res = ctx.execute(
            "SELECT FLOOR(RANDOM() * 2) AS r, COUNT(*) AS n FROM t "
            f"GROUP BY {group_by} ORDER BY r"
        ).collect(engine=engine)
        assert res["r"].to_list() == [0.0, 1.0]
    res = ctx.execute("SELECT RANDOM() AS r FROM t ORDER BY r").collect(engine=engine)
    assert res["r"].is_sorted()


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_random_aggregate_per_group(engine: EngineType) -> None:
    ctx = pl.SQLContext(t=pl.DataFrame({"x": range(100), "g": [1] * 100}))
    for query, n_groups in [
        ("SELECT x, MAX(RANDOM()) AS r FROM t GROUP BY x", 100),
        ("SELECT x % 5 AS y, SUM(g * RANDOM()) AS r FROM t GROUP BY x % 5", 5),
        ("SELECT x, MAX(RANDOM()) + 1 AS r FROM t GROUP BY x ORDER BY x", 100),
        # The sets read the same draws, so the total equals the largest group.
        ("SELECT MAX(RANDOM()) AS r FROM t GROUP BY GROUPING SETS ((x), ())", 100),
    ]:
        res = ctx.execute(query).collect(engine=engine)
        assert res["r"].n_unique() == n_groups

    lf = ctx.execute("SELECT x FROM t GROUP BY x HAVING MAX(RANDOM()) < 0.5")
    assert 0 < lf.collect(engine=engine).height < 100

    # The name of an unnamed item stays the same.
    lf = ctx.execute("SELECT MAX(RANDOM() + g), SUM(RANDOM()) FROM t GROUP BY x")
    assert lf.collect_schema().names() == ["literal", "literal:1"]


@pytest.mark.parametrize(
    "condition",
    ["RANDOM() < 0.5", "FLOOR(RANDOM() * 2) = 0", "(RANDOM() < 0.5) = TRUE"],
)
def test_random_join_condition(condition: str) -> None:
    a = pl.DataFrame({"i": range(1000)})
    ctx = pl.SQLContext(a=a, b=a.rename({"i": "j"}))

    # The other conditions still pick how the join runs.
    query = f"SELECT COUNT(*) FROM a JOIN b ON i = j AND {condition}"
    plan = ctx.execute(query).explain()
    assert "INNER JOIN" in plan
    assert 'LEFT PLAN ON: [col("i")]' in plan
    assert 400 < ctx.execute(query, eager=True).item() < 600

    query = f"SELECT COUNT(*) FROM a JOIN b ON i < 10 AND j < 10 AND {condition}"
    assert 20 < ctx.execute(query, eager=True).item() < 80


@pytest.mark.parametrize(
    ("query", "err"),
    [
        ("SELECT RANDOM(1)", "RANDOM"),
        ("SELECT * FROM t LEFT JOIN t AS u ON RANDOM() < 0.5", "INNER JOIN"),
        (
            "SELECT * FROM t FULL JOIN t AS u ON t.x = u.x AND RANDOM() < 0.5",
            "INNER JOIN",
        ),
        ("SELECT x FROM t GROUP BY x HAVING RANDOM() < 0.5", "HAVING"),
        ("SELECT COUNT(*) FROM t GROUP BY FLOOR(RANDOM() * 2)", "GROUP BY"),
        (
            "SELECT FLOOR(RANDOM() * 2) AS r, COUNT(*) FROM t "
            "GROUP BY ROLLUP (FLOOR(RANDOM() * 2))",
            "GROUP BY",
        ),
        ("SELECT RANDOM() AS r FROM t ORDER BY (random())", "ORDER BY"),
        ("SELECT ARRAY_AGG(DISTINCT RANDOM() ORDER BY RANDOM()) FROM t", "DISTINCT"),
        (
            "SELECT ARRAY_AGG(DISTINCT x * (SELECT RANDOM()) "
            "ORDER BY x * (SELECT RANDOM())) FROM t",
            "DISTINCT",
        ),
        (
            "SELECT STRING_AGG(DISTINCT CAST(RANDOM() AS VARCHAR), ',' "
            "ORDER BY CAST(RANDOM() AS VARCHAR)) FROM t",
            "DISTINCT",
        ),
        (
            "SELECT x, RANDOM() AS r FROM t GROUP BY GROUPING SETS ((x)) HAVING r < 0.5",
            "HAVING",
        ),
    ],
)
def test_random_errors(query: str, err: str) -> None:
    with pytest.raises(SQLInterfaceError, match=err):
        pl.SQLContext(t=pl.DataFrame({"x": [1, 2]})).execute(query, eager=True)


def test_factorial() -> None:
    df = pl.DataFrame({"n": [0, 1, 5, 20, 33, None]}, schema={"n": pl.Int32})
    assert_sql_matches(
        df,
        query="SELECT n, FACTORIAL(n) AS f FROM self",
        compare_with="duckdb",
        expected={
            "n": [0, 1, 5, 20, 33, None],
            "f": [
                1,
                1,
                120,
                2432902008176640000,
                8683317618811886495518194401280000000,
                None,
            ],
        },
        engines=["in-memory", "streaming"],
    )
    assert pl.sql("SELECT FACTORIAL(5) AS f", eager=True).schema == {"f": pl.Int128}

    # Rows that don't reach FACTORIAL don't raise.
    df = pl.DataFrame({"n": [3, -1, 40]}, schema={"n": pl.Int32})
    query = """
      SELECT
        CASE WHEN n BETWEEN 0 AND 33 THEN FACTORIAL(n) END AS f,
        CASE WHEN n BETWEEN 0 AND 10 THEN FACTORIAL(n) + 1 END AS g
      FROM self
    """
    assert_sql_matches(
        df,
        query=query,
        compare_with="duckdb",
        expected={"f": [6, None, None], "g": [7, None, None]},
        engines=["in-memory", "streaming"],
    )
    with pytest.raises(ComputeError, match="only defined for integers"):
        pl.sql("SELECT FACTORIAL(2.5)", eager=True)
    with pytest.raises(ComputeError, match="only defined for integers"):
        pl.DataFrame({"f": [2.5]}).select(pl.sql_expr("FACTORIAL(f)"))
    with pytest.raises(SQLInterfaceError, match="FACTORIAL expects a number"):
        pl.sql("SELECT FACTORIAL(DATE '1970-01-03')", eager=True)
    for n, msg in [(-1, "factorial of a negative number"), (34, "above 33")]:
        for engine in ("in-memory", "streaming"):
            with pytest.raises(ComputeError, match=msg):
                df.lazy().sql(f"SELECT FACTORIAL(n + {n} - n) AS f FROM self").collect(
                    engine=engine
                )


def test_log_one_argument() -> None:
    df = pl.DataFrame({"x": [1.0, 100.0, 1000]})
    assert_sql_matches(
        df,
        query="SELECT LOG(x) AS a, LOG(100) AS b, LOG(x, 10) AS c FROM self",
        compare_with=None,
        expected={"a": [0.0, 2.0, 3.0], "b": [2.0] * 3, "c": [0.0, 2.0, 3.0]},
    )
    assert_sql_matches(
        df, query="SELECT LOG(x) AS a, LOG(100) AS b FROM self", compare_with="duckdb"
    )


def test_log_exact_powers_31358() -> None:
    df = pl.DataFrame({"x": [1000.0, 1e15], "y": [8.0, 2.0**29]})
    result = df.sql(
        "SELECT LOG(x) AS log, LOG10(x) AS log10, LOG2(y) AS log2 FROM self"
    )
    expected = pl.DataFrame(
        {"log": [3.0, 15.0], "log10": [3.0, 15.0], "log2": [3.0, 29.0]}
    )
    assert_frame_equal(result, expected, check_exact=True)


def test_decimal_div_preserves_precision_for_day_count() -> None:
    res = pl.sql(
        "SELECT 152 / 365.0 AS a, pow(1.1, 152 / 365.0) AS b",
        eager=True,
    )
    assert res.schema == pl.Schema({"a": pl.Decimal(38, 16), "b": pl.Float64()})
    a, b = res.row(0)
    assert a == D("0.4164383561643836")
    assert b == pytest.approx(1.040489020443774, rel=1e-14)
