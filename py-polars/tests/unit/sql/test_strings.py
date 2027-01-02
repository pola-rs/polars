from __future__ import annotations

import math
import re
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.exceptions import (
    ComputeError,
    InvalidOperationError,
    SchemaError,
    SQLInterfaceError,
    SQLSyntaxError,
)
from polars.testing import assert_frame_equal, assert_series_equal
from tests.unit.sql import assert_sql_matches

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import EngineType


# TODO: Do not rely on I/O for these tests
@pytest.fixture
def foods_ipc_path() -> Path:
    return Path(__file__).parent.parent / "io" / "files" / "foods1.ipc"


def test_string_case() -> None:
    df = pl.DataFrame({"words": ["Test SOME words"]})

    with pl.SQLContext(frame=df) as ctx:
        res = ctx.execute(
            """
            SELECT
              words,
              INITCAP(words) as cap,
              UPPER(words) as upper,
              LOWER(words) as lower,
            FROM frame
            """
        ).collect()

        assert res.to_dict(as_series=False) == {
            "words": ["Test SOME words"],
            "cap": ["Test Some Words"],
            "upper": ["TEST SOME WORDS"],
            "lower": ["test some words"],
        }


def test_string_concat() -> None:
    lf = pl.LazyFrame(
        {
            "x": ["a", None, "c"],
            "y": ["d", "e", "f"],
            "z": [1, 2, 3],
        }
    )
    res = lf.sql(
        """
        SELECT
          ("x" || "x" || "y")           AS c0,
          ("x" || "y" || "z")           AS c1,
          CONCAT(("x" || '-'), "y")     AS c2,
          CONCAT("x", "x", "y")         AS c3,
          CONCAT("x", "y", ("z" * 2))   AS c4,
          CONCAT_WS(':', "x", "y", "z") AS c5,
          CONCAT_WS('', "y", "z", '!')  AS c6
        FROM self
        """,
    ).collect()

    assert res.to_dict(as_series=False) == {
        "c0": ["aad", None, "ccf"],
        "c1": ["ad1", None, "cf3"],
        "c2": ["a-d", "e", "c-f"],
        "c3": ["aad", "e", "ccf"],
        "c4": ["ad2", "e4", "cf6"],
        "c5": ["a:d:1", "e:2", "c:f:3"],
        "c6": ["d1!", "e2!", "f3!"],
    }


@pytest.mark.parametrize(
    "invalid_concat", ["CONCAT()", "CONCAT_WS()", "CONCAT_WS(':')"]
)
def test_string_concat_errors(invalid_concat: str) -> None:
    lf = pl.LazyFrame({"x": ["a", "b", "c"]})
    with pytest.raises(
        SQLSyntaxError,
        match=r"CONCAT.*expects at least \d argument[s]? \(found \d\)",
    ):
        pl.SQLContext(data=lf).execute(f"SELECT {invalid_concat} FROM data").collect()


@pytest.mark.parametrize(
    "func",
    [
        "UPPER(NULL)",
        "LOWER(NULL)",
        "LENGTH(NULL)",
        "TRIM(NULL)",
        "LTRIM(NULL, 'x')",
        "LTRIM(' a', NULL)",
        "RTRIM('a ', CAST(NULL AS VARCHAR))",
        "REVERSE(NULL)",
        "LEFT(NULL, 2)",
        "SUBSTR(NULL, 1, 2)",
        "SUBSTRING(NULL FROM 2)",
        "REPLACE(NULL, 'a', 'b')",
        "REPLACE('a', NULL, 'b')",
        "STARTS_WITH(NULL, 'a')",
        "LPAD(NULL, 3, 'x')",
        "SPLIT_PART(NULL, ',', 1)",
        "REGEXP_LIKE(NULL, 'a')",
        "NULL ILIKE 'a'",
        "DATE(NULL)",
        "STRPTIME(NULL, '%Y-%m-%d')",
        "TIMESTAMP(NULL)",
    ],
)
def test_string_functions_null_literal(func: str) -> None:
    res = pl.sql(f"SELECT {func} AS r FROM (VALUES (1), (2)) t(i)", eager=True)
    assert res["r"].to_list() == [None, None]


def test_replace_null_pattern_aggregate() -> None:
    for query in [
        "SELECT REPLACE(MAX(s), NULL, 'x') AS r FROM (VALUES ('a'), ('b')) t(s)",
        "SELECT REPLACE(MAX(s), 'a', NULL) AS r FROM (VALUES ('a'), ('b')) t(s)",
        "SELECT REPLACE('a', NULL, MAX(s)) AS r FROM (VALUES ('a'), ('b')) t(s)",
        "SELECT REPLACE('a', MAX(s), NULL) AS r FROM (VALUES ('a'), ('b')) t(s)",
        "SELECT REPLACE('b', MAX(s), NULL) AS r FROM (VALUES ('a'), ('b')) t(s) WHERE FALSE",
    ]:
        assert pl.sql(query, eager=True).rows() == [(None,)]


def test_replace_empty_pattern() -> None:
    # as in Postgres
    df = pl.DataFrame({"s": ["ab", "cd", None], "p": ["", "c", "a"]})
    res = df.sql("SELECT REPLACE(s, '', 'x') AS a, REPLACE(s, p, 'x') AS b FROM self")
    assert res.rows() == [("ab", "ab"), ("cd", "xd"), (None, None)]
    res = df.sql("SELECT REPLACE(MAX(s), '', 'x') AS a FROM self")
    assert res.rows() == [("cd",)]
    df = pl.DataFrame({"g": [1, 1, 2, 2], "r": ["x", None, "x", ""]})
    res = df.sql(
        "SELECT g, ARRAY_AGG(REPLACE('a', '', r)) AS a FROM self GROUP BY g ORDER BY g"
    )
    assert res["a"].to_list() == [["a", None], ["a", "a"]]
    # A NULL replacement still gives NULL.
    df = pl.DataFrame({"s": ["ab", "cd", None], "r": ["x", None, "x"]})
    res = df.select(pl.sql_expr("REPLACE(s, '', r)"))
    assert res.to_dict(as_series=False) == {"s": ["ab", None, None]}


@pytest.mark.parametrize("arg", ["i", "MAX(i)", "1"])
@pytest.mark.parametrize("pattern", ["''", "NULL"])
@pytest.mark.parametrize("n_rows", [0, 2])
def test_replace_checks_type(arg: str, pattern: str, n_rows: int) -> None:
    df = pl.DataFrame({"i": [1, 2]}).head(n_rows)
    expr = f"REPLACE({arg}, {pattern}, 'x')"
    with pytest.raises(InvalidOperationError, match="expected String type"):
        df.sql(f"SELECT {expr} FROM self")
    # The type is known only once the expression is used on a frame.
    with pytest.raises(InvalidOperationError, match="expected String type"):
        df.select(pl.sql_expr(expr))


def test_string_chr() -> None:
    df = pl.DataFrame(
        {
            "n": [65, None, 233, 128512, 0, 0x10FFFF],
            "small": pl.Series([97, None, 98, 99, 100, 101], dtype=pl.Int8),
            "big": pl.Series([10, None, 66, 67, 68, 69], dtype=pl.UInt64),
            "g": [1, 1, 2, 2, 3, 3],
        }
    )
    ctx = pl.SQLContext(df=df)
    res = ctx.execute(
        "SELECT CHR(n) AS c, CHR(small) || CHR(big) AS d, CHR(65) AS a, CHR(NULL) AS z FROM df",
        eager=True,
    )
    assert res.schema == {
        "c": pl.String,
        "d": pl.String,
        "a": pl.String,
        "z": pl.String,
    }
    assert res.rows() == [
        ("A", "a\n", "A", None),
        (None, None, "A", None),
        ("é", "bB", "A", None),
        ("😀", "cC", "A", None),
        ("\x00", "dD", "A", None),
        ("\U0010ffff", "eE", "A", None),
    ]
    res = ctx.execute(
        "SELECT g, STRING_AGG(CHR(small), '' ORDER BY small) AS s FROM df GROUP BY g ORDER BY g",
        eager=True,
    )
    assert res.rows() == [(1, "a"), (2, "bc"), (3, "de")]

    # negative, above the last code point, and a UTF-16 surrogate
    for n in (-1, 0x110000, 0xD800):
        with pytest.raises(ComputeError, match=f"invalid Unicode code point: {n}"):
            ctx.execute(f"SELECT CHR({n}) FROM df", eager=True)
    # one invalid value: when the rows are split, the part that fails first is reported
    with pytest.raises(ComputeError, match="invalid Unicode code point: -1"):
        ctx.execute("SELECT CHR(small - 98) FROM df", eager=True)
    for arg in ("65.5", "TRUE", "'65'"):
        with pytest.raises(
            InvalidOperationError, match="expected an integer code point"
        ):
            ctx.execute(f"SELECT CHR({arg}) FROM df", eager=True)


def test_string_printf() -> None:
    df = pl.DataFrame(
        {
            "s": ["a", "bcd", None],
            "i": [42, -7, 1234567],
            "f": [3.14159, -0.5, 2.5],
        }
    )
    ctx = pl.SQLContext(df=df)
    res = ctx.execute(
        """
        SELECT
          PRINTF('%s|%5s|%-5s|%.2s', s, s, s, s) AS s,
          PRINTF('%d|%5i|%-5d|%05d|%+ld|%,d|%+x|% #X|%+o', i, i, i, i, i, i, i, i, i) AS i,
          PRINTF('%.2f|%8.3f|%e|%.3g|%%', f, f, f, f) AS f,
          PRINTF('%2$d-%1$s', s, i) AS numbered,
          PRINTF('%s/%s', f, i > 0) AS cast,
          PRINTF('{%c%c}', 72, 105) AS chars,
          PRINTF('plain') AS plain,
          PRINTF('%f|%e|%.1f', 0.5, 0.5, 2.25) AS decimals,
          PRINTF(NULL, i) AS null_format
        FROM df
        """,
        eager=True,
    )
    assert res.schema == dict.fromkeys(res.columns, pl.String)
    assert res.rows() == [
        (
            "a|    a|a    |a",
            "42|   42|42   |00042|+42|42|2a|0X2A|52",
            "3.14|   3.142|3.141590e+00|3.14|%",
            "42-a",
            "3.14159/true",
            "{Hi}",
            "plain",
            "0.500000|5.000000e-01|2.2",
            None,
        ),
        (
            "bcd|  bcd|bcd  |bc",
            "-7|   -7|-7   |-0007|-7|-7|-7|-0X7|-7",
            "-0.50|  -0.500|-5.000000e-01|-0.5|%",
            "-7-bcd",
            "-0.5/false",
            "{Hi}",
            "plain",
            "0.500000|5.000000e-01|2.2",
            None,
        ),
        (
            None,
            "1234567|1234567|1234567|1234567|+1234567|1,234,567|12d687|0X12D687|4553207",
            "2.50|   2.500|2.500000e+00|2.5|%",
            None,
            "2.5/true",
            "{Hi}",
            "plain",
            "0.500000|5.000000e-01|2.2",
            None,
        ),
    ]


def test_string_printf_non_finite_and_null_rows() -> None:
    df = pl.DataFrame({"x": [math.inf, -math.inf, math.nan, 1.5, None]})
    res = df.sql("SELECT PRINTF('%08f|%+08.1f|%08e|%08F', x, x, x, x) AS a FROM self")
    # as in C, the `0` flag pads infinity and NaN with spaces
    assert res.to_series().to_list() == [
        "     inf|    +inf|     inf|     INF",
        "    -inf|    -inf|    -inf|    -INF",
        "     nan|    +nan|     nan|     NAN",
        "1.500000|+00001.5|1.500000e+00|1.500000",
        None,
    ]

    df = pl.DataFrame({"s": ["x", None], "code": [65, -1]})
    res = df.sql(
        "SELECT PRINTF('%s%c', s, code) AS a, FORMAT('{}{:c}', s, code) AS b FROM self"
    )
    assert res.rows() == [("xA", "xA"), (None, None)]

    # `%s` converts the value of a null row only after the row is known to be null
    df = pl.DataFrame({"s": ["x", None], "b": [b"a", b"\xff"]})
    res = df.sql(
        """
        SELECT PRINTF('%s%4s', s, b) AS a, FORMAT('{}{:>4}', s, b) AS b,
          PRINTF('%s%.2s', s, b) AS c
        FROM self
        """
    )
    assert res.rows() == [("x   a", "x   a", "xa"), (None, None, None)]

    res = pl.sql(
        "SELECT PRINTF('%s|%5s|%-6s|%s', {'a': 1}, 42, 2.5, CAST(1.50 AS DECIMAL(4, 2)))",
        eager=True,
    )
    assert res.item() == "{1}|   42|2.5   |1.50"


@pytest.mark.parametrize(
    ("query", "error", "match"),
    [
        ("SELECT PRINTF(s, i) FROM df", SQLSyntaxError, "must be a string literal"),
        ("SELECT PRINTF('%#o', i) FROM df", SQLSyntaxError, "does not support '%#o'"),
        (
            "SELECT PRINTF('%.2x', i) FROM df",
            InvalidOperationError,
            "a precision is not allowed",
        ),
        (
            "SELECT PRINTF('%s', [1, 2]) FROM df",
            InvalidOperationError,
            "cannot cast List type",
        ),
        ("SELECT PRINTF() FROM df", SQLSyntaxError, "at least 1 argument"),
        ("SELECT PRINTF('%d %d', i) FROM df", SQLSyntaxError, "needs more arguments"),
        ("SELECT PRINTF('%y', i) FROM df", SQLSyntaxError, "does not support '%y'"),
        (
            "SELECT PRINTF('%.2d', i) FROM df",
            SQLSyntaxError,
            r"does not support '%\.2d'",
        ),
        ("SELECT PRINTF('%*d', i) FROM df", SQLSyntaxError, r"does not support '%\*'"),
        ("SELECT PRINTF('%', i) FROM df", SQLSyntaxError, "does not support '%'"),
        ("SELECT PRINTF('%1$d %d', i) FROM df", SQLSyntaxError, "cannot mix"),
        (
            "SELECT PRINTF('%0$d', i) FROM df",
            SQLSyntaxError,
            r"does not support '%0\$d'",
        ),
        (
            "SELECT PRINTF('%d', f) FROM df",
            InvalidOperationError,
            "'d' is not supported for f64",
        ),
        (
            "SELECT PRINTF('%f', s) FROM df",
            InvalidOperationError,
            "'f' is not supported for str",
        ),
    ],
)
def test_string_printf_errors(query: str, error: type[Exception], match: str) -> None:
    df = pl.DataFrame({"s": ["a"], "i": [1], "f": [1.5]})
    with pytest.raises(error, match=match):
        pl.SQLContext(df=df).execute(query, eager=True)


def test_string_format() -> None:
    df = pl.DataFrame(
        {
            "s": ["a", "bcd", None],
            "i": [42, -7, 1234567],
            "f": [3.14159, -0.5, 2.5],
        }
    )
    res = df.sql(
        """
        SELECT
          FORMAT('{} has {:.1f} ({:>5})', s, f, i) AS a,
          FORMAT('{1:,}-{0}', s, i) AS b,
          FORMAT('{{}} {:+.2e}', f) AS c,
          FORMAT('{:.1%}|{:%}', f, 0.25) AS d
        FROM self
        """
    )
    assert res.rows() == [
        ("a has 3.1 (   42)", "42-a", "{} +3.14e+00", "314.2%|25%"),
        ("bcd has -0.5 (   -7)", "-7-bcd", "{} -5.00e-01", "-50.0%|25%"),
        (None, None, "{} +2.50e+00", "250.0%|25%"),
    ]
    with pytest.raises(InvalidOperationError, match="'d' is not supported for f64"):
        df.sql("SELECT FORMAT('{:d}', f) FROM self")
    with pytest.raises(
        SQLSyntaxError, match=r"does not support the placeholder '\{s\}'"
    ):
        df.sql("SELECT FORMAT('{s}') FROM self")
    with pytest.raises(SQLSyntaxError, match="cannot mix numbered and unnumbered"):
        df.sql("SELECT FORMAT('{} {0}', s) FROM self")
    for placeholder in ("{+0}", "{00}", "{-1}"):
        with pytest.raises(SQLSyntaxError, match="does not support the placeholder"):
            df.sql(f"SELECT FORMAT('{placeholder}', s) FROM self")
    with pytest.raises(SQLSyntaxError, match="unmatched brace"):
        df.sql("SELECT FORMAT('{} }', s) FROM self")


def test_string_format_unused_args() -> None:
    df = pl.DataFrame({"x": [1, 2], "s": ["a", None], "l": [[1], None]})
    res = df.sql(
        """
        SELECT
          FORMAT('{0}{0}', x, s) AS a,
          PRINTF('%d', x, 'unused') AS b,
          FORMAT(NULL, x) AS c,
          PRINTF('ok', l, x'ff') AS d
        FROM self
        """
    )
    assert res.rows() == [("11", "1", None, "ok"), (None, "2", None, None)]

    # Unused and null-format arguments still aggregate.
    for query in (
        "SELECT PRINTF('total', SUM(x)) AS r FROM self",
        "SELECT PRINTF(NULL, SUM(x)) AS r FROM self",
        "SELECT FORMAT('n={}', COUNT(*)) AS r FROM self WHERE x > 5",
    ):
        assert df.sql(query).height == 1
    assert (
        df.sql("SELECT FORMAT('n={}', COUNT(*)) AS r FROM self WHERE x > 5").item()
        == "n=0"
    )
    with pytest.raises(SQLSyntaxError, match="must be a string literal"):
        df.sql("SELECT FORMAT(s) FROM self")


def test_string_left_right_reverse() -> None:
    df = pl.DataFrame({"txt": ["abcde", "abc", "a", None]})
    ctx = pl.SQLContext(df=df)
    res = ctx.execute(
        """
        SELECT
          LEFT(txt,2) AS "l",
          RIGHT(txt,2) AS "r",
          REVERSE(txt) AS "rev"
        FROM df
        """,
    ).collect()

    assert res.to_dict(as_series=False) == {
        "l": ["ab", "ab", "a", None],
        "r": ["de", "bc", "a", None],
        "rev": ["edcba", "cba", "a", None],
    }
    for func, invalid_arg, invalid_err in (
        ("LEFT", "'xyz'", '"xyz"'),
        ("RIGHT", "6.66", "6.66"),
    ):
        with pytest.raises(
            SQLSyntaxError,
            match=rf"""invalid 'n_chars' for {func} \({invalid_err}\)""",
        ):
            ctx.execute(f"""SELECT {func}(txt,{invalid_arg}) FROM df""").collect()


def test_string_right_beyond_length() -> None:
    df = pl.DataFrame({"s": ["abc", "abc", "héllo"], "n": [4, -4, 2]})
    res = df.sql(
        "SELECT RIGHT(s, n) AS a, RIGHT(s, 4) AS b, RIGHT(s, -1) AS c FROM self"
    )
    assert res.rows() == [
        ("abc", "abc", "bc"),
        ("", "abc", "bc"),
        ("lo", "éllo", "éllo"),
    ]


@pytest.mark.parametrize(
    "expr",
    [
        "LEFT(MIN(s), NULL)",
        "RIGHT(MIN(s), NULL)",
        "SUBSTR(MIN(s), NULL)",
        "SUBSTR(MIN(s), 2, NULL)",
        "SUBSTRING(MIN(s) FROM NULL FOR 2)",
        "REPLACE(MIN(s), NULL, 'x')",
        "DATE_DIFF(NULL, MIN(d), MAX(d))",
        "DATE_TRUNC(NULL, MIN(d))",
        "TRANSLATE(MIN(s), NULL, 'x')",
    ],
)
@pytest.mark.parametrize("n_rows", [0, 3])
def test_null_argument_keeps_aggregate(expr: str, n_rows: int) -> None:
    df = pl.DataFrame({"s": ["abc", "de", "f"], "d": [date(2024, 1, 1)] * 3}).head(
        n_rows
    )
    assert df.sql(f"SELECT {expr} AS x FROM self").rows() == [(None,)]


@pytest.mark.parametrize(
    "expr",
    [
        "REPLACE(s, NULL, 'x')",
        "REPLACE(s, 'a', NULL)",
        "REPLACE('a', s, NULL)",
        "REPLACE('a', NULL, s)",
        "LEFT(s, NULL)",
        "RIGHT(s, NULL)",
        "SUBSTR(s, NULL)",
        "SUBSTR(s, 1, NULL)",
        "SUBSTRING(s FROM NULL FOR 2)",
        "DATE_TRUNC(NULL, s)",
        "DATE_DIFF(NULL, s, s)",
        "TRANSLATE(s, NULL, 'x')",
    ],
)
def test_null_argument_keeps_grouping_check(expr: str) -> None:
    df = pl.DataFrame({"g": [1, 1, 2], "s": ["a", "b", "c"]})
    for query in [
        f"SELECT g, {expr} AS x FROM self GROUP BY g",
        f"SELECT g FROM self GROUP BY g HAVING {expr} IS NULL",
        f"SELECT {expr} AS x, MIN(s) AS m FROM self",
    ]:
        with pytest.raises(SQLSyntaxError, match="'s' should participate"):
            df.sql(query)


def test_replace_null_argument() -> None:
    df = pl.DataFrame(
        {"s": ["ab", "cd", "ab"], "r": [None, "x", "y"]},
        schema_overrides={"r": pl.Enum(["x", "y"])},
    )
    res = df.sql(
        """
        SELECT
          REPLACE(s, CAST(NULL AS VARCHAR), 'z') AS a,
          REPLACE(s, 'a', r) AS b,
          REPLACE(s, 'a', CAST(NULL AS VARCHAR)) AS c
        FROM self
        """
    )
    assert res.to_dict(as_series=False) == {
        "a": [None, None, None],
        "b": [None, "cd", "yb"],
        "c": [None, None, None],
    }
    # The result is a string, named as the first argument.
    for expr in ["REPLACE(s, NULL, i)", "REPLACE(s, r, NULL)"]:
        res = df.with_columns(i=1).select(pl.sql_expr(expr))
        assert_frame_equal(
            res, pl.DataFrame({"s": [None] * 3}, schema={"s": pl.String})
        )
    res = df.head(0).sql(
        "SELECT REPLACE(MAX(s), 'a', LEFT(MIN(s), NULL)) AS x FROM self"
    )
    assert res.rows() == [(None,)]


def test_null_argument_shortcuts() -> None:
    df = pl.DataFrame({"d": [date(2024, 1, 1)]})
    res = df.sql(
        """
        SELECT
          REPLACE('abc', 'a', LEFT('abc', NULL)) AS a,
          EXTRACT(HOUR FROM DATE_TRUNC(NULL, MIN(d))) AS b,
          EXTRACT(HOUR FROM DATE_TRUNC(NULL, d)) AS c
        FROM self GROUP BY d
        """
    )
    assert res.rows() == [(None, None, None)]


def test_null_argument_name_and_type() -> None:
    # As with any other constant argument.
    df = pl.DataFrame({"s": ["abc", "de"], "d": [date(2024, 1, 1)] * 2})
    for func in ["LEFT(s, {})", "RIGHT(s, {})", "SUBSTR(s, {})", "SUBSTR(s, 1, {})"]:
        null, other = (df.select(pl.sql_expr(func.format(n))) for n in ("NULL", "1"))
        assert null.schema == other.schema
        assert null.rows() == [(None,), (None,)]
    res = df.sql(
        "SELECT DATE_TRUNC(NULL, d) AS t, DATE_DIFF(NULL, d, d) AS n FROM self"
    )
    assert res.schema == {"t": pl.Datetime("us"), "n": pl.Int64}
    assert res.rows() == [(None, None), (None, None)]


def test_string_left_right_zero_count() -> None:
    df = pl.DataFrame({"s": ["ab", None, "ab"], "x": [None, None, None]})
    res = df.sql(
        """
        SELECT LEFT(s, 0), RIGHT(s, 0), LEFT(x, 0) AS lx, RIGHT(x, 0) AS rx
        FROM self
        """
    )
    assert res.columns == ["literal", "literal:1", "lx", "rx"]
    assert res.rows() == [
        ("", "", None, None),
        (None, None, None, None),
        ("", "", None, None),
    ]
    res = df.sql("SELECT s, LEFT(s, 0) FROM self GROUP BY s ORDER BY s NULLS FIRST")
    assert res.rows() == [(None, None), ("ab", "")]
    res = df.sql("SELECT LEFT(MIN(s), 0) AS a, RIGHT(MAX(x), 0) AS b FROM self")
    assert res.rows() == [("", None)]


def test_string_left_negative_expr() -> None:
    # negative values and expressions
    df = pl.DataFrame({"s": ["alphabet", "alphabet"], "n": [-6, 6]})
    with pl.SQLContext(df=df, eager=True) as sql:
        res = sql.execute(
            """
            SELECT
              LEFT("s",-50)      AS l0,  -- empty string
              LEFT("s",-3)       AS l1,  -- all but last three chars
              LEFT("s",SIGN(-1)) AS l2,  -- all but last char (expr => -1)
              LEFT("s",0)        AS l3,  -- empty string
              LEFT("s",NULL)     AS l4,  -- null
              LEFT("s",1)        AS l5,  -- first char
              LEFT("s",SIGN(1))  AS l6,  -- first char (expr => 1)
              LEFT("s",3)        AS l7,  -- first three chars
              LEFT("s",50)       AS l8,  -- entire string
              LEFT("s","n")      AS l9,  -- from other col
            FROM df
            """
        )
        assert res.to_dict(as_series=False) == {
            "l0": ["", ""],
            "l1": ["alpha", "alpha"],
            "l2": ["alphabe", "alphabe"],
            "l3": ["", ""],
            "l4": [None, None],
            "l5": ["a", "a"],
            "l6": ["a", "a"],
            "l7": ["alp", "alp"],
            "l8": ["alphabet", "alphabet"],
            "l9": ["al", "alphab"],
        }


def test_string_right_negative_expr() -> None:
    # negative values and expressions
    df = pl.DataFrame({"s": ["alphabet", "alphabet"], "n": [-6, 6]})
    with pl.SQLContext(df=df, eager=True) as sql:
        res = sql.execute(
            """
            SELECT
              RIGHT("s",-50)      AS l0,  -- empty string
              RIGHT("s",-3)       AS l1,  -- all but first three chars
              RIGHT("s",SIGN(-1)) AS l2,  -- all but first char (expr => -1)
              RIGHT("s",0)        AS l3,  -- empty string
              RIGHT("s",NULL)     AS l4,  -- null
              RIGHT("s",1)        AS l5,  -- last char
              RIGHT("s",SIGN(1))  AS l6,  -- last char (expr => 1)
              RIGHT("s",3)        AS l7,  -- last three chars
              RIGHT("s",50)       AS l8,  -- entire string
              RIGHT("s","n")      AS l9,  -- from other col
            FROM df
            """
        )
        assert res.to_dict(as_series=False) == {
            "l0": ["", ""],
            "l1": ["habet", "habet"],
            "l2": ["lphabet", "lphabet"],
            "l3": ["", ""],
            "l4": [None, None],
            "l5": ["t", "t"],
            "l6": ["t", "t"],
            "l7": ["bet", "bet"],
            "l8": ["alphabet", "alphabet"],
            "l9": ["et", "phabet"],
        }


def test_string_lengths() -> None:
    df = pl.DataFrame({"words": ["Café", None, "東京", ""]})

    with pl.SQLContext(frame=df) as ctx:
        res = ctx.execute(
            """
            SELECT
              words,
              LENGTH(words) AS n_chrs1,
              CHAR_LENGTH(words) AS n_chrs2,
              CHARACTER_LENGTH(words) AS n_chrs3,
              OCTET_LENGTH(words) AS n_bytes,
              BIT_LENGTH(words) AS n_bits
            FROM frame
            """
        ).collect()

    assert res.to_dict(as_series=False) == {
        "words": ["Café", None, "東京", ""],
        "n_chrs1": [4, None, 2, 0],
        "n_chrs2": [4, None, 2, 0],
        "n_chrs3": [4, None, 2, 0],
        "n_bytes": [5, None, 6, 0],
        "n_bits": [40, None, 48, 0],
    }


@pytest.mark.parametrize(
    ("pattern", "like", "expected"),
    [
        ("a%", "LIKE", [1, 4]),
        ("a%", "ILIKE", [0, 1, 3, 4]),
        ("ab%", "LIKE", [1]),
        ("AB%", "ILIKE", [0, 1]),
        ("ab_", "LIKE", [1]),
        ("A__", "ILIKE", [0, 1]),
        ("_0%_", "LIKE", [2, 4]),
        ("%0", "LIKE", [2]),
        ("0%", "LIKE", [2]),
        ("__0%", "~~", [2, 3]),
        ("%*%", "~~*", [3]),
        ("____", "~~", [4]),
        ("a%C", "~~", []),
        ("a%C", "~~*", [0, 1, 3]),
        ("%C?", "~~*", [4]),
        ("a0c?", "~~", [4]),
        ("000", "~~", [2]),
        ("00", "~~", []),
    ],
)
def test_string_like(pattern: str, like: str, expected: list[int]) -> None:
    df = pl.DataFrame(
        {
            "idx": [0, 1, 2, 3, 4],
            "txt": ["ABC", "abc", "000", "A[0]*C", "a0c?"],
        }
    )
    with pl.SQLContext(df=df) as ctx:
        for not_ in ("", ("NOT " if like.endswith("LIKE") else "!")):
            out = ctx.execute(
                f"SELECT idx FROM df WHERE txt {not_}{like} '{pattern}'"
            ).collect()

            res = out["idx"].to_list()
            if not_:
                expected = [i for i in df["idx"] if i not in expected]
            assert res == expected


def test_string_like_multiline() -> None:
    s1 = "Hello World"
    s2 = "Hello\nWorld"
    s3 = "hello\nWORLD"

    df = pl.DataFrame({"idx": [0, 1, 2], "txt": [s1, s2, s3]})

    # starts with...
    res1 = df.sql("SELECT * FROM self WHERE txt LIKE 'Hello%' ORDER BY idx")
    res2 = df.sql("SELECT * FROM self WHERE txt ILIKE 'HELLO%' ORDER BY idx")

    assert res1["txt"].to_list() == [s1, s2]
    assert res2["txt"].to_list() == [s1, s2, s3]

    # ends with...
    res3 = df.sql("SELECT * FROM self WHERE txt LIKE '%WORLD' ORDER BY idx")
    res4 = df.sql("SELECT * FROM self WHERE txt ILIKE '%\nWORLD' ORDER BY idx")

    assert res3["txt"].to_list() == [s3]
    assert res4["txt"].to_list() == [s2, s3]

    # exact match
    for s in (s1, s2, s3):
        assert df.sql(f"SELECT txt FROM self WHERE txt LIKE '{s}'").item() == s


@pytest.mark.parametrize(
    "pattern",
    [
        "%a%b%",
        "%ab%ab%",
        "a%b",
        "a%a",
        "a%",
        "%b",
        "a%b%",
        "%a%b",
        "%b%a%",
        "%€%b%",
        "%a_b%",
        "_%a%",
        "%",
        "%%",
        "%a%%b%",
        "%.%*%",
    ],
)
def test_string_like_wildcards(pattern: str) -> None:
    txt = [
        "", "a", "b", "ab", "ba", "aab", "abab", "a\nb", "xaybz", "aXb",
        "abXab", "é€b", "bXa", "a.b*c", None,
    ]  # fmt: skip
    rx = re.compile(re.escape(pattern).replace("%", ".*").replace("_", "."), re.DOTALL)
    df = pl.DataFrame({"txt": txt})

    res = df.sql(f"SELECT txt LIKE '{pattern}' AS m FROM self")["m"].to_list()
    assert res == [None if s is None else rx.fullmatch(s) is not None for s in txt]

    res = df.sql(f"SELECT txt NOT LIKE '{pattern}' AS m FROM self")["m"].to_list()
    assert res == [None if s is None else rx.fullmatch(s) is None for s in txt]


@pytest.mark.parametrize(
    "pattern",
    [
        "'%' || needle || '%'",
        "('%' || needle || '%')",
        "CONCAT('%', needle, '%')",
    ],
)
@pytest.mark.parametrize("like", ["LIKE", "NOT LIKE", "ILIKE", "NOT ILIKE"])
def test_string_like_column_substring(like: str, pattern: str) -> None:
    txt = ["abc", "a.c", "a%c", "AbC", "a\nc", "(a)", "a\\c", "x$0y", "", None]
    needle = [
        "b", ".", "%", "_", "B", "", None, "\n", "(", "\\", "a_c", "a%c", "*",
        "%b%", "%%", "_.", "(%)", "$0", "$0%", "\\_",
    ]  # fmt: skip
    df = pl.DataFrame(
        [(t, n) for t in txt for n in needle],
        schema={"txt": pl.String, "needle": pl.String},
        orient="row",
    )
    q = f"SELECT txt {like} {pattern} AS m FROM self"
    res = df.lazy().sql(q).collect(engine="in-memory")["m"]
    assert_series_equal(df.lazy().sql(q).collect(engine="streaming")["m"], res)

    # CONCAT reads a null as an empty string.
    null_needle = "" if pattern.startswith("CONCAT") else None
    flags = re.DOTALL | (re.IGNORECASE if "ILIKE" in like else 0)
    expected: list[bool | None] = []
    for t, n in df.rows():
        n = null_needle if n is None else n
        if t is None or n is None:
            expected.append(None)
            continue
        rx = re.escape(n).replace("%", ".*").replace("_", ".")
        expected.append((re.search(rx, t, flags) is not None) != like.startswith("NOT"))
    assert res.to_list() == expected


@pytest.mark.parametrize(
    ("pattern", "value"),
    [
        ("needle", lambda n: n),
        ("needle || '%'", lambda n: n + "%"),
        ("'%' || needle", lambda n: "%" + n),
        ("'a' || needle || 'c'", lambda n: "a" + n + "c"),
        ("UPPER(needle)", lambda n: n.upper()),
        ("CONCAT('a', needle)", lambda n: "a" + n),
    ],
)
@pytest.mark.parametrize("like", ["LIKE", "NOT LIKE", "ILIKE", "NOT ILIKE"])
def test_string_like_column_pattern(
    like: str, pattern: str, value: Callable[[str], str]
) -> None:
    txt = ["abc", "a.c", "a%c", "AbC", "a\nc", "(a)", "a\\c", "x$0y", "", None]
    needle = ["b", ".", "%", "_", "B", "", None, "abc", "a_c", "(", "\\", "$0", "%b%"]
    df = pl.DataFrame(
        [(t, n) for t in txt for n in needle],
        schema={"txt": pl.String, "needle": pl.String},
        orient="row",
    )
    q = f"SELECT txt {like} {pattern} AS m FROM self"
    res = df.lazy().sql(q).collect(engine="in-memory")["m"]
    assert_series_equal(df.lazy().sql(q).collect(engine="streaming")["m"], res)

    flags = re.DOTALL | (re.IGNORECASE if "ILIKE" in like else 0)
    expected: list[bool | None] = []
    for t, n in df.rows():
        if n is None and pattern.startswith("CONCAT"):
            n = ""
        elif n is None:
            expected.append(None)
            continue
        if t is None:
            expected.append(None)
            continue
        rx = re.escape(value(n)).replace("%", ".*").replace("_", ".")
        expected.append(
            (re.fullmatch(rx, t, flags) is not None) != like.startswith("NOT")
        )
    assert res.to_list() == expected


@pytest.mark.parametrize(
    "modifier", ["WITHIN GROUP (ORDER BY txt)", "IGNORE NULLS", "RESPECT NULLS"]
)
def test_string_like_concat_pattern_modifier_unsupported(modifier: str) -> None:
    df = pl.DataFrame({"txt": ["abc"], "pat": ["b"]})
    with pytest.raises(SQLInterfaceError, match="is not currently supported"):
        df.sql(f"SELECT txt LIKE CONCAT('%', pat, '%') {modifier} FROM self")


def test_string_like_constant_concat_pattern() -> None:
    df = pl.DataFrame({"txt": ["Brand#12", "brand#1", "Other"]})
    res = df.sql("SELECT txt FROM self WHERE txt LIKE CONCAT('Brand%', '%')")
    assert res["txt"].to_list() == ["Brand#12"]


def test_string_like_column_substring_non_string() -> None:
    df = pl.DataFrame({"txt": ["a12b", "a3b", None], "n": [12, 4, 3]})
    res = df.sql("SELECT txt FROM self WHERE txt LIKE '%' || n || '%'")
    assert res["txt"].to_list() == ["a12b"]


@pytest.mark.parametrize("escape", ["'!'", "('!')", "UPPER('!')"])
@pytest.mark.parametrize("like", ["LIKE", "ILIKE"])
def test_string_like_escape_unsupported(like: str, escape: str) -> None:
    df = pl.DataFrame({"txt": ["a_b"]})
    with pytest.raises(SQLInterfaceError, match="ESCAPE char for LIKE/ILIKE"):
        df.sql(f"SELECT txt {like} 'a!_b' ESCAPE {escape} FROM self")


@pytest.mark.parametrize("form", ["NFKC", "NFKD"])
def test_string_normalize(form: str) -> None:
    df = pl.DataFrame({"txt": ["Ｔｅｓｔ", "𝕋𝕖𝕤𝕥", "𝕿𝖊𝖘𝖙", "𝗧𝗲𝘀𝘁", "Ⓣⓔⓢⓣ"]})  # noqa: RUF001
    res = df.sql(
        f"""
        SELECT txt, NORMALIZE(txt,{form}) AS norm_txt
        FROM self
        """
    )
    assert res.to_dict(as_series=False) == {
        "txt": ["Ｔｅｓｔ", "𝕋𝕖𝕤𝕥", "𝕿𝖊𝖘𝖙", "𝗧𝗲𝘀𝘁", "Ⓣⓔⓢⓣ"],  # noqa: RUF001
        "norm_txt": ["Test", "Test", "Test", "Test", "Test"],
    }


def test_string_position() -> None:
    df = pl.Series(
        name="city",
        values=["Dubai", "Abu Dhabi", "Sharjah", "Al Ain", "Ajman", "Ras Al Khaimah"],
    ).to_frame()

    with pl.SQLContext(cities=df, eager=True) as ctx:
        res = ctx.execute(
            """
            SELECT
              POSITION('a' IN city) AS a_lc1,
              POSITION('A' IN city) AS a_uc1,
              STRPOS(city,'a') AS a_lc2,
              STRPOS(city,'A') AS a_uc2,
            FROM cities
            """
        )
        expected_lc = [4, 7, 3, 0, 4, 2]
        expected_uc = [0, 1, 0, 1, 1, 5]

        assert res.to_dict(as_series=False) == {
            "a_lc1": expected_lc,
            "a_uc1": expected_uc,
            "a_lc2": expected_lc,
            "a_uc2": expected_uc,
        }

    df = pl.DataFrame({"txt": ["AbCdEXz", "XyzFDkE"]})
    with pl.SQLContext(txt=df) as ctx:
        res = ctx.execute(
            """
            SELECT
              txt,
              POSITION('E' IN txt) AS match_E,
              STRPOS(txt,'X') AS match_X
            FROM txt
            """,
            eager=True,
        )
        assert_frame_equal(
            res,
            pl.DataFrame(
                data={
                    "txt": ["AbCdEXz", "XyzFDkE"],
                    "match_E": [5, 7],
                    "match_X": [6, 1],
                },
                schema={
                    "txt": pl.String,
                    "match_E": pl.Int64,
                    "match_X": pl.Int64,
                },
            ),
        )

    res = pl.sql(
        """
        SELECT
          STRPOS('héllo', 'l') AS a,
          POSITION('テ' IN '日本語テキスト') AS b,
          POSITION('.' IN 'abc') AS c,
          STRPOS('a(b', '(') AS d
        """,
        eager=True,
    )
    assert_frame_equal(
        res,
        pl.DataFrame(
            {"a": [3], "b": [4], "c": [0], "d": [2]},
            schema=dict.fromkeys("abcd", pl.Int64),
        ),
    )


def test_string_replace() -> None:
    df = pl.DataFrame({"words": ["Yemeni coffee is the best coffee", "", None]})
    with pl.SQLContext(df=df) as ctx:
        out = ctx.execute(
            """
            SELECT
              REPLACE(
                REPLACE(words, 'coffee', 'tea'),
                'Yemeni',
                'English breakfast'
              )
            FROM df
            """
        ).collect()

        res = out["words"].to_list()
        assert res == ["English breakfast tea is the best tea", "", None]

        with pytest.raises(
            SQLSyntaxError, match=r"REPLACE expects 3 arguments \(found 2\)"
        ):
            ctx.execute("SELECT REPLACE(words,'coffee') FROM df").collect()


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ("'12345', '143', 'ax'", "a2x5"),
        ("'abcabc', 'abb', 'X'", "XcXc"),
        ("'aa', 'aa', 'xy'", "xx"),
        ("'ab', 'ab', 'ba'", "ba"),
        ("'aba', 'ab', ''", ""),
        ("'abc', 'a', 'xyz'", "xbc"),
        ("'abc', '', 'xyz'", "abc"),
        ("'', 'a', 'b'", ""),
        ("'a.b*c', '.*', '-+'", "a-b+c"),
        ("'héllo a😀b', 'é😀b', 'e€😀'", "hello a€😀"),
        ("'e\u0301', 'e', 'E'", "E\u0301"),
        ("'a' || CHR(10) || 'b', CHR(13) || CHR(10), ' '", "ab"),
        ("NULL, 'a', 'b'", None),
        ("'abc', NULL, 'b'", None),
        ("'abc', 'a', CAST(NULL AS VARCHAR)", None),
    ],
)
def test_string_translate(args: str, expected: str | None) -> None:
    # The expected values are those of Postgres.
    assert pl.sql(f"SELECT TRANSLATE({args}) AS x", eager=True).rows() == [(expected,)]


def test_string_translate_column() -> None:
    df = pl.DataFrame({"g": [1, 1, 2], "s": ["abc", None, "cab"]})
    res = df.sql(
        """
        SELECT s, TRANSLATE(s, 'ab', 'x') AS a, TRANSLATE(s, NULL, 'x') AS b FROM self
        """
    )
    expected = pl.DataFrame(
        {"s": ["abc", None, "cab"], "a": ["xc", None, "cx"], "b": [None, None, None]},
        schema_overrides={"b": pl.String},
    )
    assert_frame_equal(res, expected)

    res = df.sql(
        """
        SELECT g, TRANSLATE(MAX(s), 'ab', 'x') AS a, TRANSLATE(MAX(s), 'a', NULL) AS b
        FROM self WHERE TRANSLATE(s, 'abc', '') = '' GROUP BY g ORDER BY g
        """
    )
    assert res.rows() == [(1, "xc", None), (2, "cx", None)]


@pytest.mark.parametrize(
    ("args", "error", "match"),
    [
        ("s, 'a'", SQLSyntaxError, r"TRANSLATE expects 3 arguments \(found 2\)"),
        ("s, s, 'a'", SQLInterfaceError, "takes only a constant 'from' string"),
        ("s, 'a', s", SQLInterfaceError, "takes only a constant 'to' string"),
        ("s, 1, 'a'", SQLSyntaxError, "expects a string for 'from'"),
        ("s, 'a', 1", SQLSyntaxError, "expects a string for 'to'"),
        ("s, CAST(NULL AS INT), 'a'", SQLSyntaxError, "expects a string for 'from'"),
        ("i, 'a', 'b'", InvalidOperationError, "i64"),
        ("i, 'a', NULL", InvalidOperationError, "i64"),
    ],
)
def test_string_translate_errors(args: str, error: type[Exception], match: str) -> None:
    df = pl.DataFrame({"s": ["a"], "i": [1]})
    with pytest.raises(error, match=match):
        df.sql(f"SELECT TRANSLATE({args}) FROM self")


def test_string_split() -> None:
    df = pl.DataFrame({"s": ["xx,yy,zz", "abc,,xyz", "", None]})
    res = df.sql("SELECT *, STRING_TO_ARRAY(s,',') AS s_array FROM self")

    assert res.schema == {"s": pl.String, "s_array": pl.List(pl.String)}
    assert res.to_dict(as_series=False) == {
        "s": ["xx,yy,zz", "abc,,xyz", "", None],
        "s_array": [["xx", "yy", "zz"], ["abc", "", "xyz"], [""], None],
    }


def test_string_split_part() -> None:
    df = pl.DataFrame({"s": ["xx,yy,zz", "abc,,xyz,???,hmm", "", None]})
    res = df.sql(
        """
        SELECT
          SPLIT_PART(s,',',1) AS "s+1",
          SPLIT_PART(s,',',3) AS "s+3",
          SPLIT_PART(s,',',-2) AS "s-2",
        FROM self
        """
    )
    assert res.to_dict(as_series=False) == {
        "s+1": ["xx", "abc", "", None],
        "s+3": ["zz", "xyz", "", None],
        "s-2": ["yy", "???", "", None],
    }


def test_string_split_part_null_args() -> None:
    df = pl.DataFrame(
        {"s": ["a,b", "a,b", "a,b"], "sep": [",", None, ","], "i": [2, 2, None]}
    )
    res = df.sql(
        """
        SELECT
          SPLIT_PART(s, sep, i) AS a,
          SPLIT_PART(s, ',', NULL) AS b,
          SPLIT_PART(s, NULL, 1) AS c,
          SPLIT_PART(s, ',', 3) AS d
        FROM self
        """
    )
    assert res.rows() == [
        ("b", None, None, ""),
        (None, None, None, ""),
        (None, None, None, ""),
    ]

    df = pl.DataFrame({"s": ["a", "b"], "sep": [None, None]})
    res = df.sql(
        """
        SELECT s, FIRST(SPLIT_PART(s, sep, 1)) AS a, FIRST(SPLIT_PART(NULL, s, 1)) AS b
        FROM self GROUP BY s ORDER BY s
        """
    )
    assert res.rows() == [("a", None, None), ("b", None, None)]

    df = pl.DataFrame({"g": [1, 1], "i": [1, 2], "s": [None, None]})
    res = df.sql(
        """
        SELECT g, ARRAY_AGG(SPLIT_PART('a,b', NULL, i)) AS a,
          FIRST(SPLIT_PART(s, ',', NULL)) AS b
        FROM self GROUP BY g
        """
    )
    assert res.rows() == [(1, [None, None], None)]


def test_string_substr() -> None:
    df = pl.DataFrame(
        {
            "scol": ["abcdefg", "abcde", "abc", None],
            "n": [-2, 3, 2, None],
        }
    )
    # test both forms of SUBSTRING:
    # >> SUBSTR(s, pos [, len]) and SUBSTRING(s FROM pos [FOR len])
    for func, sep1, sep2 in (
        ("SUBSTR", ",", ","),
        ("SUBSTRING", " FROM ", " FOR "),
    ):
        with pl.SQLContext(df=df) as ctx:
            res = ctx.execute(
                f"""
                SELECT
                  -- note: sql is 1-indexed
                  {func}(scol{sep1}1) AS s1,
                  {func}(scol{sep1}2) AS s2,
                  {func}(scol{sep1}3) AS s3,
                  {func}(scol{sep1}1{sep2}5) AS s1_5,
                  {func}(scol{sep1}2{sep2}2) AS s2_2,
                  {func}(scol{sep1}3{sep2}1) AS s3_1,
                  {func}(scol{sep1}-3) AS "s-3",
                  {func}(scol{sep1}-3{sep2}3) AS "s-3_3",
                  {func}(scol{sep1}-3{sep2}4) AS "s-3_4",
                  {func}(scol{sep1}-3{sep2}5) AS "s-3_5",
                  {func}(scol{sep1}-10{sep2}13) AS "s-10_13",
                  {func}(scol{sep1}"n"{sep2}2) AS "s-n2",
                  {func}(scol{sep1}2{sep2}"n"+3) AS "s-2n3",
                  {func}(scol{sep1}"n") AS "s-n",
                  {func}(scol{sep1}1{sep2}"n") AS "s-1n"
                FROM df
                """
            ).collect()

            with pytest.raises(
                SQLSyntaxError,
                match=r"SUBSTR does not support negative length \(-99\)",
            ):
                ctx.execute("SELECT SUBSTR(scol,2,-99) FROM df").collect()

            with pytest.raises(
                SQLSyntaxError,
                match=r"SUBSTR expects 2-3 arguments \(found 1\)",
            ):
                pl.sql_expr("SUBSTR(s)")

        assert res.to_dict(as_series=False) == {
            "s1": ["abcdefg", "abcde", "abc", None],
            "s2": ["bcdefg", "bcde", "bc", None],
            "s3": ["cdefg", "cde", "c", None],
            "s1_5": ["abcde", "abcde", "abc", None],
            "s2_2": ["bc", "bc", "bc", None],
            "s3_1": ["c", "c", "c", None],
            "s-3": ["abcdefg", "abcde", "abc", None],
            "s-3_3": ["", "", "", None],
            "s-3_4": ["", "", "", None],
            "s-3_5": ["a", "a", "a", None],
            "s-10_13": ["ab", "ab", "ab", None],
            "s-n2": ["", "cd", "bc", None],
            "s-2n3": ["b", "bcde", "bc", None],
            "s-n": ["abcdefg", "cde", "bc", None],
            "s-1n": ["", "abc", "ab", None],
        }


def test_string_length_arithmetic() -> None:
    df = pl.DataFrame({"s": ["ab", "a b", "", None]})
    assert_sql_matches(
        df,
        query="""
            SELECT
              LENGTH(s) - 3 AS len,
              CHAR_LENGTH(s) - 3 AS char_len,
              BIT_LENGTH(s) - 24 AS bit_len,
              POSITION(' ' IN s) - 1 AS pos,
              STRPOS(s, ' ') - 1 AS strpos,
              SUBSTRING(s, 1, POSITION(' ' IN s) - 1) AS head
            FROM self
        """,
        compare_with="duckdb",
        check_dtypes=True,
        expected={
            "len": [-1, 0, -3, None],
            "char_len": [-1, 0, -3, None],
            "bit_len": [-8, 0, -24, None],
            "pos": [-1, 1, -1, None],
            "strpos": [-1, 1, -1, None],
            "head": ["", "a", "", None],
        },
    )
    assert df.sql("SELECT OCTET_LENGTH(s) - 3 AS n FROM self").to_dict(
        as_series=False
    ) == {"n": [-1, 0, -3, None]}
    assert pl.sql(
        "SELECT STRPOS(NULL, 'a') AS a, POSITION('a' IN NULL) AS b", eager=True
    ).to_dict(as_series=False) == {"a": [None], "b": [None]}


def test_string_substr_unsigned_start() -> None:
    df = pl.DataFrame(
        {"s": ["abc", "abc"], "n": [0, 2]}, schema_overrides={"n": pl.UInt32}
    )
    res = df.sql("SELECT SUBSTR(s, n) AS a, SUBSTRING(s, n, 2) AS b FROM self")
    assert res.to_dict(as_series=False) == {"a": ["abc", "bc"], "b": ["a", "bc"]}

    df = pl.DataFrame({"s": ["abc"], "n": ["bad"]})
    with pytest.raises(InvalidOperationError):
        df.sql("SELECT SUBSTRING(s FROM n) FROM self")


def test_string_substr_null_length() -> None:
    df = pl.DataFrame({"s": ["hello", "abc"], "n": [None, 2]})
    res = df.sql(
        """
        SELECT
          LEFT(s, n) AS a,
          LEFT(s, -n) AS b,
          SUBSTR(s, 2, n) AS c,
          SUBSTRING(s FROM 2 FOR n) AS d,
          SUBSTR(s, 2, CAST(NULL AS INT)) AS e
        FROM self
        """
    )
    assert res.rows() == [
        (None, None, None, None, None),
        ("ab", "a", "bc", "bc", None),
    ]

    df = pl.DataFrame({"s": ["abc"], "n": [None]})
    res = df.sql(
        """
        SELECT
          LEFT(s, n) AS a,
          SUBSTR(s, 2, n) AS b,
          SUBSTRING(s FROM 2 FOR n) AS c,
          SUBSTR(s, 2, (SELECT NULL)) AS d
        FROM self
        """
    )
    assert res.rows() == [(None, None, None, None)]
    res = df.sql("SELECT s, ARRAY_AGG(LEFT(s, n)) AS a FROM self GROUP BY s")
    assert res.rows() == [("abc", [None])]
    res = df.select(pl.sql_expr("SUBSTR(s, 1, n)").over("s"))
    assert res.rows() == [(None,)]

    df = pl.DataFrame({"s": ["cat"], "n": pl.Series([2**63], dtype=pl.UInt64)})
    res = df.sql(
        "SELECT SUBSTR(s, 1, n) AS a, SUBSTRING(s FROM 2 FOR n) AS b FROM self"
    )
    assert res.rows() == [("cat", "at")]


def test_string_lpad_rpad() -> None:
    df = pl.DataFrame({"txt": ["hello", "hi", "a", None, "longstring"]})

    res = df.sql(
        """
        SELECT
          LPAD(txt, 7, 'x')  AS lpad_x,
          LPAD(txt, 7)        AS lpad_sp,
          RPAD(txt, 7, '-')   AS rpad_d,
          RPAD(txt, 7)        AS rpad_sp,
          LPAD(txt, 4, '#')   AS lpad_trunc,
          RPAD(txt, 4, '#')   AS rpad_trunc
        FROM self
        """
    )
    assert res.to_dict(as_series=False) == {
        "lpad_x": ["xxhello", "xxxxxhi", "xxxxxxa", None, "longstr"],
        "lpad_sp": ["  hello", "     hi", "      a", None, "longstr"],
        "rpad_d": ["hello--", "hi-----", "a------", None, "longstr"],
        "rpad_sp": ["hello  ", "hi     ", "a      ", None, "longstr"],
        "lpad_trunc": ["hell", "##hi", "###a", None, "long"],
        "rpad_trunc": ["hell", "hi##", "a###", None, "long"],
    }

    # error: multi-char fill string
    for pad_func in ("LPAD", "RPAD"):
        with pytest.raises(
            SQLSyntaxError,
            match=f"{pad_func} fill value must be a single character",
        ):
            df.sql(f"SELECT {pad_func}(txt, 5, 'xy') FROM self")


def test_string_trim(foods_ipc_path: Path) -> None:
    lf = pl.scan_ipc(foods_ipc_path)
    out = lf.sql(
        """
        SELECT DISTINCT TRIM(LEADING 'vmf' FROM category) as new_category
        FROM self ORDER BY new_category DESC
        """
    ).collect()
    assert out.to_dict(as_series=False) == {
        "new_category": ["seafood", "ruit", "egetables", "eat"]
    }
    with pytest.raises(
        SQLSyntaxError,
        match="unsupported TRIM syntax",
    ):
        # currently unsupported (snowflake-style) trim syntax
        lf.sql(
            "SELECT DISTINCT TRIM('*^xxxx^*', '^*') as new_category FROM self"
        ).collect()


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_string_ltrim_rtrim_null_chars_31468(engine: EngineType) -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 2, 2],
            "s": ["xxabxx", "  ab  ", None, "xxab"],
            "chars": ["x", None, "x", None],
        }
    )
    res = (
        df.lazy()
        .sql(
            """
            SELECT
              LTRIM(s, chars) AS a,
              RTRIM(s, chars) AS b,
              LTRIM(s, NULL) AS c,
              LTRIM('xxa', chars) AS d,
              LTRIM(s) AS e,
              RTRIM(s) AS f,
              LTRIM(s, 'x') AS h
            FROM self
            """
        )
        .collect(engine=engine)
    )
    expected = pl.DataFrame(
        {
            "a": ["abxx", None, None, None],
            "b": ["xxab", None, None, None],
            "c": [None, None, None, None],
            "d": ["a", None, "a", None],
            "e": ["xxabxx", "ab  ", None, "xxab"],
            "f": ["xxabxx", "  ab", None, "xxab"],
            "h": ["abxx", "  ab  ", None, "ab"],
        },
        schema_overrides={"c": pl.String},
    )
    assert_frame_equal(res, expected)

    res = (
        df.lazy()
        .sql("SELECT g, MAX(LTRIM(s, chars)) AS r FROM self GROUP BY g ORDER BY g")
        .collect(engine=engine)
    )
    assert res.rows() == [(1, "abxx"), (2, None)]


def test_string_ltrim_null_chars_non_string_input() -> None:
    # Also with a NULL character set.
    df = pl.DataFrame(
        {"i": [1, 2], "chars": [None, None]}, schema_overrides={"chars": pl.String}
    )
    for func in ["LTRIM(42, NULL)", "RTRIM(i, NULL)", "LTRIM(i, chars)"]:
        with pytest.raises(SchemaError, match="expected `String`"):
            df.sql(f"SELECT {func} AS r FROM self")


def test_string_repeat() -> None:
    df = pl.DataFrame({"s": ["ab", "c", "d", None], "n": [2, 0, -1, 1]})
    res = df.sql(
        """
        SELECT
          REPEAT(s, n) AS r1,
          REPEAT('*', n) AS r2,
          REPEAT(s, 2) AS r3,
          REPEAT(s, NULL) AS r4
        FROM self
        """
    )
    assert res.to_dict(as_series=False) == {
        "r1": ["abab", "", "", None],
        "r2": ["**", "", "", "*"],
        "r3": ["abab", "cc", "dd", None],
        "r4": [None, None, None, None],
    }


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT REPEAT(NULL, 2) AS r FROM self", [None, None]),
        ("SELECT REPEAT(z, 2) AS r FROM self", [None, None]),
        ("SELECT REPEAT('', 4294967296) AS r FROM self", ["", ""]),
        (
            "SELECT REPEAT(CAST(NULL AS VARCHAR), 4294967296) AS r FROM self",
            [None, None],
        ),
    ],
)
def test_string_repeat_null_and_empty(query: str, expected: list[str | None]) -> None:
    df = pl.DataFrame({"z": [None, None]})
    assert df.sql(query)["r"].to_list() == expected


def test_string_repeat_invalid_count() -> None:
    with pytest.raises(InvalidOperationError, match="conversion"):
        pl.sql("SELECT REPEAT('x', 'bad')", eager=True)


def test_ascii_unicode() -> None:
    df = pl.DataFrame({"s": ["A", "é", "€uro", "", None]})
    assert_sql_matches(
        df,
        query="SELECT s, ASCII(s) AS a, UNICODE(s) AS u, ASCII(NULL) AS n FROM self",
        compare_with="duckdb",
        expected={
            "s": ["A", "é", "€uro", "", None],
            "a": [65, 233, 8364, 0, None],
            "u": [65, 233, 8364, -1, None],
            "n": [None] * 5,
        },
        check_dtypes=True,
        engines=["in-memory", "streaming"],
    )
    df = pl.DataFrame({"s": [None, None]})
    res = df.sql("SELECT ASCII(s) AS a, UNICODE(s) AS u FROM self")
    assert res.rows() == [(None, None), (None, None)]
