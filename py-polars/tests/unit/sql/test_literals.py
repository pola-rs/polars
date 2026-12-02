from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal as D

import pytest

import polars as pl
from polars.exceptions import InvalidOperationError, SQLInterfaceError, SQLSyntaxError
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches


def test_bit_hex_literals() -> None:
    with pl.SQLContext(df=pl.DataFrame(height=1), eager=True) as ctx:
        out = ctx.execute(
            """
            SELECT *,
              -- bit strings
              b''                 AS b0,
              b'1001'             AS b1,
              b'11101011'         AS b2,
              b'1111110100110010' AS b3,
              -- hex strings
              x''                 AS x0,
              x'FF'               AS x1,
              x'4142'             AS x2,
              x'DeadBeef'         AS x3,
            FROM df
            """
        )

    assert out.to_dict(as_series=False) == {
        "b0": [b""],
        "b1": [b"\t"],
        "b2": [b"\xeb"],
        "b3": [b"\xfd2"],
        "x0": [b""],
        "x1": [b"\xff"],
        "x2": [b"AB"],
        "x3": [b"\xde\xad\xbe\xef"],
    }


def test_bit_hex_filter() -> None:
    df = pl.DataFrame(
        {"bin": [b"\x01", b"\x02", b"\x03", b"\x04"], "val": [9, 8, 7, 6]}
    )
    with pl.SQLContext(test=df) as ctx:
        for two in ("b'10'", "x'02'", "'\x02'", "b'0010'"):
            out = ctx.execute(f"SELECT val FROM test WHERE bin > {two}", eager=True)
            assert out.to_series().to_list() == [7, 6]


def test_bit_hex_errors() -> None:
    with pl.SQLContext(test=None) as ctx:
        with pytest.raises(
            SQLSyntaxError,
            match="bit string literal should contain only 0s and 1s",
        ):
            ctx.execute("SELECT b'007' FROM test", eager=True)

        with pytest.raises(
            SQLSyntaxError,
            match="hex string literal must have an even number of digits",
        ):
            ctx.execute("SELECT x'00F' FROM test", eager=True)

        with pytest.raises(
            SQLSyntaxError,
            match="hex string literal must have an even number of digits",
        ):
            pl.sql_expr("colx IN (x'FF',x'123')")

        with pytest.raises(
            SQLSyntaxError,
            match="invalid hex string literal",
        ):
            ctx.execute("SELECT x'ZZZZ' FROM test", eager=True)

        with pytest.raises(
            SQLSyntaxError,
            match="invalid hex string literal",
        ):
            pl.sql_expr("colx IN (x'FF',x'GHIJ')")

        with pytest.raises(
            SQLInterfaceError,
            match="value `N'hmmm'` is not a supported literal",
        ):
            pl.sql_expr("N'hmmm'")


def test_bit_hex_membership() -> None:
    df = pl.DataFrame(
        {
            "x": [b"\x05", b"\xff", b"\xcc", b"\x0b"],
            "y": [1, 2, 3, 4],
        }
    )
    # this checks the internal `visit_any_value` codepath
    for values in (
        "b'0101', b'1011'",
        "x'05', x'0b'",
    ):
        dff = df.filter(pl.sql_expr(f"x IN ({values})"))
        assert dff["y"].to_list() == [1, 4]


def test_dollar_quoted_literals() -> None:
    df = pl.sql(
        """
        SELECT
          $$xyz$$ AS dq1,
          $q$xyz$q$ AS dq2,
          $tag$xyz$tag$ AS dq3,
          $QUOTE$xyz$QUOTE$ AS dq4,
        """
    ).collect()
    assert df.to_dict(as_series=False) == {f"dq{n}": ["xyz"] for n in range(1, 5)}

    df = pl.sql("SELECT $$x$z$$ AS dq").collect()
    assert df.item() == "x$z"


def test_escape_string_literals() -> None:
    df = pl.DataFrame({"s": ["a\nb", "a-b"]})
    res = df.sql(
        r"""
        SELECT
          E'a\nb' AS e1,
          e'it\'s\t' AS e2,
          'a\nb' AS plain,
          REPLACE(s, '-', E'\n') AS r,
          s = E'a\nb' AS eq
        FROM self
        """
    )
    assert res.rows() == [
        ("a\nb", "it's\t", "a\\nb", "a\nb", True),
        ("a\nb", "it's\t", "a\\nb", "a\nb", False),
    ]


def test_fixed_intervals() -> None:
    with pl.SQLContext(df=pl.DataFrame(height=1), eager=True) as ctx:
        out = ctx.execute(
            """
            SELECT
              -- short form with/without spaces
              INTERVAL '1w2h3m4s' AS i1,
              INTERVAL '100ms 100us' AS i2,
              -- long form with/without commas (case-insensitive)
              INTERVAL '1 week, 2 hours, 3 minutes, 4 seconds' AS i3
            FROM df
            """
        )
        expected = pl.DataFrame(
            {
                "i1": [timedelta(weeks=1, hours=2, minutes=3, seconds=4)],
                "i2": [timedelta(microseconds=100100)],
                "i3": [timedelta(weeks=1, hours=2, minutes=3, seconds=4)],
            },
        ).cast(pl.Duration("ns"))

        assert_frame_equal(expected, out)

        out = ctx.execute(
            """
            SELECT
              INTERVAL '-7d' AS i1,
              INTERVAL '-1 day, -2 hours' AS i2,
              INTERVAL '+3 minutes' AS i3,
              INTERVAL '-2' HOUR AS i4,
              -INTERVAL '1 day' AS i5,
              INTERVAL '-0 days' AS i6
            FROM df
            """
        )
        expected = pl.DataFrame(
            {
                "i1": [timedelta(days=-7)],
                "i2": [timedelta(days=-1, hours=-2)],
                "i3": [timedelta(minutes=3)],
                "i4": [timedelta(hours=-2)],
                "i5": [timedelta(days=-1)],
                "i6": [timedelta(0)],
            },
        ).cast(pl.Duration("ns"))
        assert_frame_equal(expected, out)

        with pytest.raises(
            SQLInterfaceError,
            match="interval parts with different signs are not supported; found '-1 day 2 hours'",
        ):
            ctx.execute("SELECT INTERVAL '-1 day 2 hours' FROM df")

        with pytest.raises(
            SQLSyntaxError,
            match="a sign in an interval string must come before a number",
        ):
            ctx.execute("SELECT INTERVAL '1 day -' FROM df")

        with pytest.raises(
            SQLSyntaxError,
            match="unary ops are not valid on interval strings; found -'7d'",
        ):
            ctx.execute("SELECT INTERVAL -'7d' AS one_week_ago FROM df")

        with pytest.raises(
            SQLSyntaxError,
            match="fixed-duration interval cannot contain years, quarters, or months",
        ):
            ctx.execute("SELECT INTERVAL '1 quarter 1 month' AS q FROM df")


def test_interval_offsets() -> None:
    df = pl.DataFrame(
        {
            "dtm": [
                datetime(1899, 12, 31, 8),
                datetime(1999, 6, 8, 10, 30),
                datetime(2010, 5, 7, 20, 20, 20),
            ],
            "dt": [
                date(1950, 4, 10),
                date(2048, 1, 20),
                date(2026, 8, 5),
            ],
        }
    )

    out = df.sql(
        """
        SELECT
            dtm + INTERVAL '2 months, 30 minutes' AS dtm_plus_2mo30m,
            dt + INTERVAL '100 years' AS dt_plus_100y,
            dt - INTERVAL '1 quarter' AS dt_minus_1q
        FROM self
        ORDER BY 1
        """
    )
    assert out.to_dict(as_series=False) == {
        "dtm_plus_2mo30m": [
            datetime(1900, 2, 28, 8, 30),
            datetime(1999, 8, 8, 11, 0),
            datetime(2010, 7, 7, 20, 50, 20),
        ],
        "dt_plus_100y": [
            date(2050, 4, 10),
            date(2148, 1, 20),
            date(2126, 8, 5),
        ],
        "dt_minus_1q": [
            date(1950, 1, 10),
            date(2047, 10, 20),
            date(2026, 5, 5),
        ],
    }


@pytest.mark.parametrize(
    ("interval_comparison", "expected_result"),
    [
        ("INTERVAL '3 days' <= INTERVAL '3 days, 1 microsecond'", True),
        ("INTERVAL '3 days, 1 microsecond' <= INTERVAL '3 days'", False),
        ("INTERVAL '3 months' >= INTERVAL '3 months'", True),
        ("INTERVAL '2 quarters' < INTERVAL '2 quarters'", False),
        ("INTERVAL '2 quarters' > INTERVAL '2 quarters'", False),
        ("INTERVAL '3 years' <=> INTERVAL '3 years'", True),
        ("INTERVAL '3 years' == INTERVAL '1008 weeks'", False),
        ("INTERVAL '8 weeks' != INTERVAL '2 months'", True),
        ("INTERVAL '8 weeks' = INTERVAL '2 months'", False),
        ("INTERVAL '1 year' != INTERVAL '365 days'", True),
        ("INTERVAL '1 year' = INTERVAL '1 year'", True),
        ("INTERVAL '24 hours' = INTERVAL '1 day'", True),
        ("INTERVAL '1 month, 24 hours' = INTERVAL '1 month, 1 day'", True),
        ("INTERVAL '400 years' = INTERVAL '400 years'", True),
        ("INTERVAL '400 years' > INTERVAL '1 day'", True),
    ],
)
def test_interval_comparisons(interval_comparison: str, expected_result: bool) -> None:
    with pl.SQLContext() as ctx:
        res = ctx.execute(f"SELECT {interval_comparison} AS res")
        assert res.collect().to_dict(as_series=False) == {"res": [expected_result]}


def test_select_literals_no_table() -> None:
    res = pl.sql("SELECT 1 AS one, '2' AS two, 3.0 AS three", eager=True)
    assert res.to_dict(as_series=False) == {
        "one": [1],
        "two": ["2"],
        "three": [3.0],
    }

    res = pl.sql("SELECT 1 AS one, '2' AS two, 3.0 AS three ORDER BY 1", eager=True)
    assert res.to_dict(as_series=False) == {
        "one": [1],
        "two": ["2"],
        "three": [3.0],
    }


def test_literal_only_select() -> None:
    """Check that literal-only SELECT broadcasts to the source table's height."""
    df = pl.DataFrame({"x": [1, 2, 3], "y": [4.0, 5.0, 6.0]})

    assert_sql_matches(
        df,
        query="SELECT 1 AS one, 2.5 AS two FROM self",
        expected={"one": [1, 1, 1], "two": [2.5, 2.5, 2.5]},
        compare_with="sqlite",
    )
    assert_sql_matches(
        df,
        query="SELECT 1 + 2 AS sum, 'abc' || 'def' AS concat FROM self",
        expected={"sum": [3, 3, 3], "concat": ["abcdef", "abcdef", "abcdef"]},
        compare_with="sqlite",
    )

    # empty table should result in zero rows
    df = df.clear()

    assert_sql_matches(
        df,
        query="SELECT 42 AS the_answer, 'test' AS str FROM self",
        expected={"the_answer": [], "str": []},
        compare_with="sqlite",
    )


def test_literal_only_select_distinct() -> None:
    """Test literal-only SELECT with DISTINCT clause."""
    df = pl.DataFrame({"x": [1, 2, 3, 4, 5]})

    # DISTINCT on broadcast literals should collapse to 1 row
    assert_sql_matches(
        df,
        query="SELECT DISTINCT 42 AS val FROM self",
        expected={"val": [42]},
        compare_with="sqlite",
    )


def test_literal_only_select_order_by() -> None:
    """Test literal-only SELECT with ORDER BY (edge case: no-op but shouldn't error)."""
    df = pl.DataFrame({"x": [3, 1, 2]})

    # ORDER BY on literal column is a no-op but should still work
    assert_sql_matches(
        df,
        query="SELECT 1 AS one FROM self ORDER BY one",
        expected={"one": [1, 1, 1]},
        compare_with="sqlite",
    )


def test_literal_only_select_where() -> None:
    """Test literal-only SELECT respects WHERE filtering."""
    df = pl.DataFrame({"x": [1, 2, 3, 4, 5]})

    # WHERE clause should filter, then literals broadcast to the filtered height
    assert_sql_matches(
        df,
        query="SELECT 99 AS lit FROM self WHERE x > 3",
        expected={"lit": [99, 99]},
        compare_with="sqlite",
    )
    assert_sql_matches(
        df,
        query="SELECT 99 AS lit FROM self WHERE x > 100000000",
        expected={"lit": []},
        compare_with="sqlite",
    )


def test_literal_only_select_limit() -> None:
    """Test literal-only SELECT with LIMIT clause."""
    df = pl.DataFrame({"x": list(range(10))})

    assert_sql_matches(
        df,
        query="SELECT 'val' AS s FROM self LIMIT 3",
        expected={"s": ["val", "val", "val"]},
        compare_with="sqlite",
    )


def test_literal_only_select_nested_expressions() -> None:
    """Test literal-only SELECT with complex nested expressions (no column refs)."""
    df = pl.DataFrame({"x": [1, 2]})

    assert_sql_matches(
        df,
        query="""
            SELECT
                CASE WHEN 1 > 0 THEN 'yes' ELSE 'no' END AS cond,
                COALESCE(NULL, 'fallback') AS coal,
                ABS(-5) AS absval
            FROM self
        """,
        expected={
            "cond": ["yes", "yes"],
            "coal": ["fallback", "fallback"],
            "absval": [5, 5],
        },
        compare_with="sqlite",
    )


def test_mixed_literal_and_column() -> None:
    """Test basic mixed literal/column SELECT."""
    df = pl.DataFrame({"x": [10, 20, 30]})

    # When there's at least one column reference, normal behavior applies
    assert_sql_matches(
        df,
        query="SELECT x, 99 AS lit FROM self",
        expected={"x": [10, 20, 30], "lit": [99, 99, 99]},
        compare_with="sqlite",
    )


def test_select_from_table_with_reserved_names() -> None:
    select = pl.DataFrame({"select": [1, 2, 3], "from": [4, 5, 6]})
    out = pl.sql(
        query="""
            SELECT "from", "select"
            FROM "select"
            WHERE "from" >= 5 AND "select" % 2 != 1
        """,
        eager=True,
    )
    assert out.rows() == [(5, 2)]


@pytest.mark.parametrize("literal", ["1e-5", "1E5", "2e3", "-2e+3", "+1E-05", "1.5e2"])
def test_scientific_notation_literals(literal: str) -> None:
    value = float(literal)
    result = pl.sql(f"SELECT {literal} AS value", eager=True)
    assert_frame_equal(result, pl.DataFrame({"value": [value]}))
    result = pl.sql(f"SELECT ARRAY[{literal}] AS values", eager=True)
    assert_frame_equal(result, pl.DataFrame({"values": [[value]]}))
    frame = pl.DataFrame({"value": [value, None, 42.0]})
    assert_frame_equal(
        frame.sql(f"SELECT * FROM self WHERE value IN ({literal})"),
        frame.head(1),
    )


@pytest.mark.parametrize(
    ("literal", "dtype"),
    [
        ("9223372036854775808", pl.Decimal(19, 0)),
        ("18446744073709551615", pl.Decimal(20, 0)),
        ("99999999999999999999999999999999999999", pl.Decimal(38, 0)),
    ],
)
def test_integer_literal_beyond_i64(literal: str, dtype: pl.Decimal) -> None:
    # an exact numeric literal that doesn't fit Int64 is an exact decimal
    res = pl.sql(
        f"SELECT {literal} AS v, ARRAY[{literal}] AS a, 1 IN ({literal}) AS i",
        eager=True,
    )
    assert res.schema == {"v": dtype, "a": pl.List(dtype), "i": pl.Boolean()}
    assert res.row(0) == (D(literal), [D(literal)], False)


@pytest.mark.parametrize(
    "literal",
    [
        "123456789012345678901234567890123456789",
        "1.23456789012345678901234567890123456789",
    ],
)
def test_exact_literal_beyond_38_digits_raises(literal: str) -> None:
    # approximating it would make e.g. two literals differing by one compare equal
    with pytest.raises(SQLInterfaceError, match="needs more than 38 digits"):
        pl.sql(f"SELECT {literal} AS v", eager=True)
    # an exponent asks for an approximate value
    assert pl.sql("SELECT 1.5e40 AS v", eager=True).schema == {"v": pl.Float64}


def test_numeric_typed_literals() -> None:
    df = pl.DataFrame({"x": [5, 7, 10]}, schema={"x": pl.Int16})
    res = df.sql(
        """
        SELECT
          x,
          SMALLINT '5' AS a,
          BIGINT '-3' AS b,
          DOUBLE '1.5' AS c,
          DECIMAL(10, 2) '2.25' AS d,
          VARCHAR 'xy' AS e
        FROM self
        WHERE x IN (SMALLINT '5', SMALLINT '10')
        """
    )
    assert res.schema == {
        "x": pl.Int16,
        "a": pl.Int16,
        "b": pl.Int64,
        "c": pl.Float64,
        "d": pl.Decimal(10, 2),
        "e": pl.String,
    }
    assert res.rows() == [
        (5, 5, -3, 1.5, D("2.25"), "xy"),
        (10, 5, -3, 1.5, D("2.25"), "xy"),
    ]
    with pytest.raises(SQLSyntaxError, match="invalid SMALLINT literal 'abc'"):
        pl.sql("SELECT SMALLINT 'abc' AS v", eager=True)
    with pytest.raises(SQLInterfaceError, match="typed literal should be"):
        pl.sql("SELECT BOOLEAN 'true' AS v", eager=True)


def test_struct_literal() -> None:
    res = pl.sql(
        """SELECT {'a': 1, b: 'x', "C": {'d': [1, 2]}, 'n': NULL} AS s""", eager=True
    )
    assert res.schema == {
        "s": pl.Struct(
            {
                "a": pl.Int32,
                "b": pl.String,
                "C": pl.Struct({"d": pl.List(pl.Int64)}),
                "n": pl.Null,
            }
        )
    }
    assert res.item() == {"a": 1, "b": "x", "C": {"d": [1, 2]}, "n": None}
    # built from literals: one literal, which VALUES takes
    res = pl.sql("SELECT * FROM (VALUES ({'a': 1 + 1})) AS v(s)", eager=True)
    assert res.item() == {"a": 2}
    assert pl.sql("SELECT {'a': 1}, MAP {'k': 1}", eager=True).columns == [
        "literal",
        "literal:1",
    ]


def test_struct_literal_from_columns() -> None:
    df = pl.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    res = df.sql("SELECT {'x': a, 'y': b || 'z'} FROM self")
    # named after its first entry, as an expression is named after its first input
    assert res.to_dict(as_series=False) == {
        "a": [{"x": 1, "y": "xz"}, {"x": 2, "y": "yz"}]
    }


def test_map_literal() -> None:
    res = pl.sql(
        "SELECT MAP {'k': 1, 'j': 10000000000} AS m, MAP {1: [1, 2]} AS n, "
        "MAP {100000 * 100000: 'a'} AS c",
        eager=True,
    )
    assert res.schema == {
        "m": pl.Map(pl.String, pl.Int64),
        "n": pl.Map(pl.Int32, pl.List(pl.Int64)),
        "c": pl.Map(pl.Int64, pl.String),
    }
    assert res.row(0) == (
        {"k": 1, "j": 10000000000},
        {1: [1, 2]},
        {10000000000: "a"},
    )


def test_map_literal_from_columns() -> None:
    df = pl.DataFrame({"k": ["a"], "j": ["b"], "l": ["a"], "v": [1]})
    res = df.sql("SELECT MAP {k: v, j: 0, l: 2} FROM self")
    assert res.columns == ["k"]
    # a key repeated at run time keeps its first position and its last value
    assert list(res.item().items()) == [("a", 2), ("b", 0)]


def test_map_literal_null_key_at_run_time() -> None:
    df = pl.DataFrame({"k": ["a", None], "v": [1, 2]})
    with pytest.raises(InvalidOperationError, match="cannot be null"):
        df.sql("SELECT MAP {k: v} FROM self")


def test_map_literal_mixed_keys() -> None:
    df = pl.DataFrame({"k": ["x"], "i": [5]})
    # constant keys compare in the type of all keys: '1' and '1.0' differ
    res = df.sql("SELECT MAP {1: 'a', 1.0: 'b', k: 'c'} AS m FROM self")
    assert res.item() == {"1": "a", "1.0": "b", "x": "c"}
    with pytest.raises(SQLInterfaceError, match="duplicate key 1"):
        df.sql("SELECT MAP {1: 'a', 1: 'b', i: 'c'} AS m FROM self")


def test_map_literal_cast() -> None:
    res = pl.sql(
        """
        SELECT
          CAST(MAP {1: '2'} AS MAP(BIGINT, INT)) AS m,
          CAST((MAP {'k': '2020-01-02'}) AS MAP(VARCHAR, DATE)) AS d,
          TRY_CAST(MAP {1: 'x'} AS MAP(BIGINT, INT)) AS t,
          MAP {}::MAP(VARCHAR, INT) AS e,
          CAST(MAP {'a': MAP {1: 2}} AS MAP(VARCHAR, MAP(BIGINT, BIGINT))) AS n
        """,
        eager=True,
    )
    assert res.schema == {
        "m": pl.Map(pl.Int64, pl.Int32),
        "d": pl.Map(pl.String, pl.Date),
        "t": pl.Map(pl.Int64, pl.Int32),
        "e": pl.Map(pl.String, pl.Int32),
        "n": pl.Map(pl.String, pl.Map(pl.Int64, pl.Int64)),
    }
    assert res.row(0) == (
        {1: 2},
        {"k": date(2020, 1, 2)},
        {1: None},
        {},
        {"a": {1: 2}},
    )


@pytest.mark.parametrize(
    ("sql", "exc", "error"),
    [
        ("SELECT {} AS s", SQLSyntaxError, "needs at least one field"),
        ("SELECT {'a': 1, 'a': 2} AS s", SQLInterfaceError, "duplicate field name 'a'"),
        # compared in the keys' common type, or once converted
        ("SELECT MAP {1: 'a', 1.0: 'b'} AS m", SQLInterfaceError, "duplicate key 1.0"),
        (
            "SELECT CAST(MAP {'1': 'a', '01': 'b'} AS MAP(INT, VARCHAR)) AS m",
            SQLInterfaceError,
            "duplicate key 1",
        ),
        ("SELECT MAP {NULL: 1} AS m", SQLInterfaceError, "cannot be NULL"),
        ("SELECT MAP {} AS m", SQLInterfaceError, r"CAST\(MAP \{\} AS MAP"),
    ],
)
def test_nested_literal_errors(sql: str, exc: type[Exception], error: str) -> None:
    with pytest.raises(exc, match=error):
        pl.sql(sql, eager=True)


def test_nested_literals_in_values() -> None:
    res = pl.sql(
        "SELECT * FROM (VALUES (1, {'a': 1}, MAP {'k': 1}), (2, {'a': 5}, MAP {'j': 2}))"
        " AS v(i, s, m)",
        eager=True,
    )
    assert res.schema == {
        "i": pl.Int32,
        "s": pl.Struct({"a": pl.Int32}),
        "m": pl.Map(pl.String, pl.Int32),
    }
    assert res.rows() == [(1, {"a": 1}, {"k": 1}), (2, {"a": 5}, {"j": 2})]


def test_map_subscript() -> None:
    df = pl.DataFrame(
        {"m": [{"a": 1, "b": 2}, {"c": 3}]}, schema={"m": pl.Map(pl.String, pl.Int64)}
    )
    res = df.sql("SELECT m['a'] AS a, m['c'] AS c FROM self")
    assert res.rows() == [(1, None), (None, 3)]
    # by key, not by position
    df = pl.DataFrame(
        {"m": [{2: "x", 1: "y"}]}, schema={"m": pl.Map(pl.Int64, pl.String)}
    )
    assert df.sql("SELECT m[1] FROM self").item() == "y"


def test_odbc_escape_is_not_a_struct_literal() -> None:
    assert pl.sql("SELECT {d '2024-01-01'} AS d", eager=True).item() == date(2024, 1, 1)
