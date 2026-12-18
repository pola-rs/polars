from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.exceptions import (
    ComputeError,
    InvalidOperationError,
    SQLInterfaceError,
    SQLSyntaxError,
)
from polars.io.plugins import register_io_source
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches

if TYPE_CHECKING:
    from collections.abc import Sequence


@pytest.mark.parametrize(
    ("cols", "join_type", "constraint"),
    [
        ("x", "INNER", ""),
        ("y", "INNER", ""),
        ("x", "LEFT", "WHERE y IN (0,1,2,3,4,5)"),
        ("y", "LEFT", "WHERE y >= 0"),
        ("df1.*", "FULL", "WHERE y >= 0"),
        ("df2.*", "FULL", "WHERE x >= 0"),
        ("* EXCLUDE y", "LEFT", "WHERE y >= 0"),
        ("* EXCLUDE x", "LEFT", "WHERE x >= 0"),
    ],
)
def test_from_subquery(cols: str, join_type: str, constraint: str) -> None:
    df1 = pl.DataFrame({"x": [-1, 0, 3, 1, 2, -1]})
    df2 = pl.DataFrame({"y": [0, 1, 2, 3]})

    sql = pl.SQLContext(df1=df1, df2=df2)
    res = sql.execute(
        query=f"""
          SELECT {cols} FROM (SELECT * FROM df1) AS df1
          {join_type} JOIN (SELECT * FROM df2) AS df2
          ON df1.x = df2.y {constraint}
        """,
        eager=True,
    )
    assert sorted(res.to_series()) == [0, 1, 2, 3]


def test_in_subquery() -> None:
    df = pl.DataFrame(
        {
            "x": [1, 2, 3, 4, 5, 6],
            "y": [2, 3, 4, 5, 6, 7],
        }
    )
    df_other = pl.DataFrame(
        {
            "w": [1, 2, 3, 4, 5, 6],
            "z": [2, 3, 4, 5, 6, 7],
        }
    )
    df_chars = pl.DataFrame(
        {
            "one": ["a", "b", "c", "d", "e", "f"],
            "two": ["b", "c", "d", "e", "f", "g"],
        }
    )

    ctx = pl.SQLContext(df=df, df_other=df_other, df_chars=df_chars)
    res_same = ctx.execute(
        query="""
          SELECT df.x as x
          FROM df
          WHERE x IN (SELECT y FROM df)
        """,
        eager=True,
    )
    df_expected_same = pl.DataFrame({"x": [2, 3, 4, 5, 6]})
    assert_frame_equal(
        left=df_expected_same,
        right=res_same,
    )

    res_double = ctx.execute(
        query="""
          SELECT df.x as x
          FROM df
          WHERE x IN (SELECT y FROM df)
            AND y IN (SELECT w FROM df_other)
        """,
        eager=True,
    )
    df_expected_double = pl.DataFrame({"x": [2, 3, 4, 5]})
    assert_frame_equal(
        left=df_expected_double,
        right=res_double,
    )

    res_expressions = ctx.execute(
        query="""
          SELECT
          df.x as x
          FROM df
          WHERE x+1 IN (SELECT y FROM df)
            AND y IN (SELECT w-1 FROM df_other)
        """,
        eager=True,
    )
    df_expected_expressions = pl.DataFrame({"x": [1, 2, 3, 4]})
    assert_frame_equal(
        left=df_expected_expressions,
        right=res_expressions,
    )

    res_not_in = ctx.execute(
        query="""
          SELECT
          df.x as x
          FROM df
          WHERE x NOT IN (SELECT y-5 FROM df)
            AND y NOT IN (SELECT w+5 FROM df_other)
        """,
        eager=True,
    )
    df_not_in = pl.DataFrame({"x": [3, 4]})
    assert_frame_equal(
        left=df_not_in,
        right=res_not_in,
    )

    res_chars = ctx.execute(
        query="""
          SELECT
          df_chars.one
          FROM df_chars
          WHERE one IN (SELECT two FROM df_chars)
        """,
        eager=True,
    )
    df_expected_chars = pl.DataFrame({"one": ["b", "c", "d", "e", "f"]})
    assert_frame_equal(
        left=res_chars,
        right=df_expected_chars,
    )

    with pytest.raises(
        expected_exception=SQLSyntaxError,
        match="SQL subquery returns more than one column",
    ):
        ctx.execute(
            query="""
              SELECT
              df_chars.one
              FROM df_chars
              WHERE one IN (SELECT one, two FROM df_chars)
            """
        ).collect()


def test_row_value_in_subquery() -> None:
    frames = {
        "a": pl.DataFrame(
            {
                "x": [1, 2, 3, None, 1, 1],
                "y": [1, 2, 3, 4, None, 1],
                "z": [0, 1, 2, 3, 4, 5],
            }
        ),
        "b": pl.DataFrame(
            {"p": [1.0, 3.0, None, 1.0], "q": [1, 9, 4, 1], "g": [0, 0, 1, 1]}
        ),
    }
    for query in [
        "SELECT z FROM a WHERE (x, y) IN (SELECT p, q FROM b) ORDER BY z",
        "SELECT z FROM a WHERE ((x, y)) IN (SELECT p, q FROM b)",
        "SELECT z FROM a WHERE (y, x) IN (SELECT q, p FROM b WHERE q < 5) AND z > 0",
        "SELECT z FROM a WHERE (x, y) IN (SELECT MAX(p), MIN(q) FROM b GROUP BY g)",
    ]:
        assert_sql_matches(
            frames=frames,
            query=query,
            compare_with="duckdb",
            check_row_order=False,
            engines=["in-memory", "streaming"],
        )
    res = pl.SQLContext(frames=frames).execute(
        "DELETE FROM a WHERE (x, y) IN (SELECT p, q FROM b)", eager=True
    )
    assert res["z"].to_list() == [1, 2, 3, 4]
    with pytest.raises(SQLSyntaxError, match="returns 3 columns for a row value of 2"):
        pl.SQLContext(frames=frames).execute(
            "SELECT z FROM a WHERE (x, y) IN (SELECT p, q, g FROM b)", eager=True
        )


@pytest.mark.parametrize(
    ("condition", "z"),
    [
        ("b > (SELECT avg(b) FROM u WHERE u.a = t.a)", [11, 12, 13, 14]),
        ("EXISTS (SELECT 1 FROM u WHERE u.a = t.a) AND COLUMNS(*) >= 1", [13]),
    ],
)
def test_delete_with_subquery(condition: str, z: list[int]) -> None:
    frames = {
        "t": pl.DataFrame(
            {
                "a": [3, 1, 2, 1, 3, 2],
                "b": [5, 1, 6, 0, 2, 9],
                "z": [10, 11, 12, 13, 14, 15],
            }
        ),
        "u": pl.DataFrame({"a": [1, 2, 3], "b": [1, 7, 3]}),
    }
    res = pl.SQLContext(frames=frames).execute(f"DELETE FROM t WHERE {condition}")
    expected = frames["t"].filter(pl.col("z").is_in(z))
    assert_frame_equal(res.collect(), expected)


def test_subquery_20732() -> None:
    lf = pl.concat(
        [
            pl.LazyFrame([{"id": 1, "s": "a"}]),
            pl.LazyFrame([{"id": 2, "s": "b"}]),
        ]
    )
    res = pl.sql("SELECT * FROM lf WHERE id IN (SELECT MAX(id) FROM lf)", eager=True)
    assert res.to_dict(as_series=False) == {"id": [2], "s": ["b"]}


@pytest.mark.parametrize("op", ["=", "!=", "<", "<=", ">", ">="])
def test_scalar_subquery_comparison_operators(op: str) -> None:
    df = pl.DataFrame({"value": [1000, 2000, 3000, 4000]})

    assert_sql_matches(
        frames={"df": df},
        query=f"SELECT value FROM df WHERE value {op} (SELECT MAX(value) FROM df WHERE value < 4000)",
        compare_with="duckdb",
    )
    assert_sql_matches(
        frames={"df": df},
        query=f"SELECT value FROM df WHERE (SELECT MAX(value) FROM df WHERE value < 4000) {op} value",
        compare_with="duckdb",
    )


def test_scalar_subquery_arithmetic_operand() -> None:
    df = pl.DataFrame({"value": [1000, 2000, 3000]})

    assert_sql_matches(
        frames={"df": df},
        query="SELECT value, value + (SELECT MAX(value) FROM df) AS z FROM df",
        compare_with="duckdb",
    )


def test_scalar_subquery_in_select_list() -> None:
    df = pl.DataFrame({"value": [1000, 2000, 3000]})

    assert_sql_matches(
        frames={"df": df},
        query="SELECT value, (SELECT MAX(value) FROM df) AS mx FROM df",
        compare_with="duckdb",
    )


def test_scalar_subquery_in_having() -> None:
    df = pl.DataFrame(
        {
            "grp": ["a", "a", "b", "b", "c"],
            "value": [10, 20, 30, 40, 50],
        }
    )
    assert_sql_matches(
        frames={"df": df},
        query="""
            SELECT grp, SUM(value) AS s FROM df
            GROUP BY grp
            HAVING SUM(value) > (SELECT AVG(value) FROM df)
            ORDER BY grp
        """,
        compare_with="duckdb",
    )


def test_scalar_subquery_with_own_cte() -> None:
    df = pl.DataFrame({"value": [1000, 2000, 3000]})

    assert_sql_matches(
        frames={"df": df},
        query="""
            SELECT value FROM df
            WHERE value = (
                WITH cte AS (SELECT MAX(value) AS m FROM df)
                SELECT m FROM cte
            )
        """,
        compare_with="duckdb",
    )


def test_scalar_subquery_null_result() -> None:
    df = pl.DataFrame({"value": [1000, 2000, 3000]})

    # an empty subquery result compares as NULL, so it matches nothing
    assert_sql_matches(
        frames={"df": df},
        query="SELECT value FROM df WHERE value = (SELECT value FROM df WHERE value > 10000)",
        compare_with="duckdb",
    )
    assert_sql_matches(
        frames={"df": df},
        query="""
            SELECT value FROM df
            WHERE (SELECT value FROM df WHERE value > 10000) IS NULL
        """,
        compare_with="duckdb",
    )


@pytest.mark.parametrize(
    ("lhs", "kept", "deleted"),
    [
        # A float literal compares in the column's precision, on its own or
        # inside an expression that also reads a column.
        ("0.1", [0, 1, 2], []),
        ("(CASE WHEN x > 0 THEN 0.1 ELSE 0.2 END)", [1, 2], [0]),
    ],
)
def test_scalar_subquery_literal_key(
    lhs: str, kept: list[int], deleted: list[int]
) -> None:
    frames = {
        "a": pl.DataFrame({"x": [0, 1, 2]}),
        "b": pl.DataFrame({"y": pl.Series([0.1], dtype=pl.Float32)}),
    }
    assert_sql_matches(
        frames=frames,
        query=f"SELECT x FROM a WHERE {lhs} = (SELECT y FROM b) ORDER BY x",
        compare_with="duckdb",
        expected={"x": kept},
    )
    res = pl.SQLContext(frames=frames).execute(
        f"DELETE FROM a WHERE {lhs} = (SELECT y FROM b)", eager=True
    )
    assert res["x"].to_list() == deleted


@pytest.mark.parametrize(
    ("query", "error", "match"),
    [
        (
            "SELECT x FROM a WHERE x = (SELECT y FROM b)",
            pl.exceptions.ComputeError,
            "cannot compare string",
        ),
        (
            "SELECT x FROM a WHERE x IN (SELECT y FROM b)",
            pl.exceptions.InvalidOperationError,
            "cannot check",
        ),
    ],
)
def test_subquery_key_of_incomparable_type_errors(
    query: str, error: type[Exception], match: str
) -> None:
    # Numeric and string operands are rejected as any comparison would.
    ctx = pl.SQLContext(a=pl.DataFrame({"x": [1, 2]}), b=pl.DataFrame({"y": ["1"]}))
    with pytest.raises(error, match=match):
        ctx.execute(query).collect()


def test_scalar_subquery_multi_row_errors() -> None:
    # PostgreSQL semantics: a scalar subquery returning more than one row is a
    # runtime error.
    df = pl.DataFrame({"value": [1000, 2000, 3000]})
    with pytest.raises(pl.exceptions.ComputeError, match="aggregation 'item'"):
        pl.sql(
            "SELECT value FROM df WHERE value = (SELECT value FROM df ORDER BY value)",
            eager=True,
        )
    with pytest.raises(pl.exceptions.ComputeError, match="aggregation 'item'"):
        pl.sql(
            "SELECT value FROM df WHERE value > (SELECT value FROM df ORDER BY value)",
            eager=True,
        )


def test_unaliased_scalar_subquery_in_select_list() -> None:
    df = pl.DataFrame({"value": [1000, 2000, 3000]})
    res = pl.sql("SELECT (SELECT MAX(value) FROM df) FROM df", eager=True)
    assert res.height == 3
    assert res.to_series().to_list() == [3000, 3000, 3000]


def test_scalar_subquery_with_limit() -> None:
    df = pl.DataFrame({"x": range(10)})
    small = pl.DataFrame({"y": [1, 5, 3]})
    query = "SELECT x, (SELECT MAX(y) FROM small) AS m FROM df"

    for suffix, rows in [("LIMIT 4", range(4)), ("LIMIT 2 OFFSET 3", range(3, 5))]:
        expected = pl.DataFrame({"x": rows, "m": [5] * len(rows)})
        out = pl.sql(f"{query} {suffix}", eager=True)
        assert_frame_equal(out, expected)


def test_scalar_subquery_with_head() -> None:
    df = pl.DataFrame({"x": range(10)})
    small = pl.DataFrame({"y": [1, 5, 3]})
    lf = pl.sql("SELECT x, (SELECT MAX(y) FROM small) AS m FROM df", eager=False)
    expected = pl.DataFrame({"x": range(4), "m": [5] * 4})
    assert_frame_equal(lf.head(4).collect(), expected)
    assert_frame_equal(lf.slice(1, 2).collect(), expected.slice(1, 2))


def test_scalar_subquery_with_head_bounds_rows_read() -> None:
    rows_read = 0

    def source(
        with_columns: Any, predicate: Any, n_rows: int | None, batch_size: Any
    ) -> Any:
        nonlocal rows_read
        stop = 10_000 if n_rows is None else min(10_000, n_rows)
        for start in range(0, stop, 1_000):
            end = min(start + 1_000, stop)
            rows_read += end - start
            yield pl.DataFrame({"a": range(start, end)})

    big = register_io_source(source, schema={"a": pl.Int64})
    ctx = pl.SQLContext(big=big)
    lf = ctx.execute("SELECT a FROM (SELECT a, (SELECT 1) AS c FROM big)").head(4)
    # The slice stays above the broadcasting concat, and the large input only reads
    # what it needs.
    assert_frame_equal(lf.collect(engine="in-memory"), pl.DataFrame({"a": range(4)}))
    assert rows_read == 4

    # A head of one row still bounds the input, to two rows: one row could turn a
    # height-two input into a unit-length one.
    rows_read = 0
    lf = ctx.execute("SELECT a FROM (SELECT a, (SELECT 1) AS c FROM big)").head(1)
    assert_frame_equal(lf.collect(engine="in-memory"), pl.DataFrame({"a": [0]}))
    assert 1 <= rows_read <= 2


def test_derived_table_without_alias() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})

    # basic unaliased subquery
    with pl.SQLContext(df=df) as ctx:
        res = ctx.execute("SELECT * FROM (SELECT a, b FROM df) ORDER BY a", eager=True)
        assert_frame_equal(res, df)

        # set operation without subquery aliases
        res = ctx.execute(
            """
            FROM (
                SELECT a, b FROM df WHERE a <= 2
                UNION ALL
                SELECT a, b FROM df WHERE a > 2
            )
            ORDER BY a
            """
        ).collect()
        assert_frame_equal(res, df)

        # unqualified (but unambiguous) column refs from unaliased derived table
        res = ctx.execute("SELECT a FROM (SELECT a, b FROM df) ORDER BY a", eager=True)
        assert_frame_equal(res, df.select("a"))


def test_derived_table_alias_errors() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})

    # joining on unaliased derived table should raise
    for join_type in ("INNER", "LEFT", "CROSS"):
        constraint = "" if join_type == "CROSS" else "ON df.a = a2"
        with pytest.raises(
            expected_exception=SQLInterfaceError,
            match="cannot JOIN on unnamed relation",
        ):
            pl.sql(
                query=f"""
                  SELECT * FROM df
                  {join_type} JOIN (SELECT a AS a2 FROM df) {constraint}
                """
            ).collect()

    # unaliased derived tables in a join
    with pytest.raises(
        expected_exception=SQLInterfaceError,
        match="cannot JOIN on unnamed relation",
    ):
        pl.sql(
            query="""
              SELECT *
              FROM (SELECT a FROM df)
              INNER JOIN (SELECT b FROM df) ON a = b
            """,
        ).collect()

    # qualified wildcard on nonexistent alias
    with pytest.raises(
        expected_exception=SQLInterfaceError,
        match="no table or struct column named 'sq' found",
    ):
        pl.sql(
            query="SELECT sq.* FROM (SELECT a, b FROM df)",
            eager=True,
        )

    # qualified column reference on nonexistent alias
    with pytest.raises(
        expected_exception=SQLInterfaceError,
        match="no table or struct column named 'sq' found",
    ):
        pl.sql(
            query="SELECT sq.a FROM (SELECT a, b FROM df)",
            eager=True,
        )

    # qualified reference in different clauses
    with pytest.raises(
        expected_exception=SQLInterfaceError,
        match="no table or struct column named 'sq' found",
    ):
        pl.sql(
            query="SELECT a FROM (SELECT a, b FROM df) WHERE sq.a > 1",
            eager=True,
        )

    with pytest.raises(
        expected_exception=SQLInterfaceError,
        match="no table or struct column named 'sq' found",
    ):
        pl.sql(
            query="SELECT a, COUNT(*) FROM (SELECT a, b FROM df) GROUP BY sq.a",
            eager=True,
        )

    with pytest.raises(
        expected_exception=SQLInterfaceError,
        match="no table or struct column named 'sq' found",
    ):
        pl.sql(
            query="SELECT a FROM (SELECT a, b FROM df) ORDER BY sq.a",
            eager=True,
        )


def _subquery_ctx() -> pl.SQLContext[pl.LazyFrame]:
    # One shared fixture for all subquery-to-join tests. The data placement is
    # deliberate: NULL keys on both sides (the NULL-semantics rows) and the
    # same-named composite columns a/b in both tables (the correlation-
    # resolution rows) — several expectations depend on exactly this layout.
    customer = pl.LazyFrame(
        {
            "c_custkey": [1, 2, 3, 4, 5, None],
            "c_acctbal": [10, 20, 30, 40, 50, 60],
            "a": [1, 1, 2, 1, 2, 2],
            "b": [10, 20, 10, 20, 20, 30],
        }
    )
    orders = pl.LazyFrame(
        {
            "o_custkey": [2, 3, 5, None],
            "o_amt": [20, 99, 99, 99],
            "a": [1, 2, 2, 9],
            "b": [20, 20, 30, 9],
        }
    )
    lineitem = pl.LazyFrame({"l_okey": [2, 5]})
    return pl.SQLContext(customer=customer, orders=orders, lineitem=lineitem)


@pytest.mark.parametrize(
    ("query", "expect_join", "expected"),
    [
        # Positive EXISTS must map to a semi join (every other EXISTS row
        # below is anti).
        (
            "SELECT c_custkey FROM customer WHERE EXISTS"
            " (SELECT 1 FROM orders WHERE o_custkey = c_custkey)",
            "SEMI JOIN",
            [2, 3, 5],
        ),
        # A subquery conjunct must rewrite even when AND-combined with
        # ordinary predicates (which must stay behind as a filter).
        (
            "SELECT c_custkey FROM customer WHERE c_custkey > 1 AND NOT EXISTS"
            " (SELECT 1 FROM orders WHERE o_custkey = c_custkey)",
            "ANTI JOIN",
            [4],
        ),
        # DISTINCT must not prevent the rewrite (only DISTINCT ON bails).
        (
            "SELECT c_custkey FROM customer"
            " WHERE c_custkey IN (SELECT DISTINCT o_custkey FROM orders)",
            "SEMI JOIN",
            [2, 3, 5],
        ),
        # Inner-only predicates must filter the inner relation before the join.
        (
            "SELECT c_custkey FROM customer WHERE NOT EXISTS"
            " (SELECT 1 FROM orders WHERE o_custkey = c_custkey AND o_amt = 99)",
            "ANTI JOIN",
            [1, 2, 4, None],
        ),
        # A correlated IN must join on both the membership key and the
        # correlation key.
        (
            "SELECT c_custkey FROM customer WHERE c_acctbal IN"
            " (SELECT o_amt FROM orders WHERE o_custkey = c_custkey)",
            "SEMI JOIN",
            [2],
        ),
        (
            "SELECT c_custkey FROM customer WHERE NOT EXISTS (SELECT 1 FROM"
            " orders JOIN lineitem ON o_custkey = l_okey WHERE o_custkey = c_custkey)",
            "ANTI JOIN",
            [1, 3, 4, None],
        ),
        # Same-named correlation columns must resolve via the qualifier
        # (schema membership alone is ambiguous), and composite correlation
        # must join on all key pairs, not just the first.
        (
            "SELECT a, b FROM customer c"
            " WHERE NOT EXISTS (SELECT 1 FROM orders o WHERE o.a = c.a AND o.b = c.b)",
            "ANTI JOIN",
            [(1, 10), (2, 10)],
        ),
        # Outer query joins the same table the subquery reads.
        (
            "SELECT c_custkey FROM customer, lineitem WHERE l_okey = c_custkey"
            " AND c_custkey IN (SELECT c_custkey FROM customer WHERE c_acctbal >= 20)",
            "SEMI JOIN",
            [2, 5],
        ),
        # Same, with the inner columns reached through the alias.
        (
            "SELECT c_custkey FROM customer, lineitem WHERE l_okey = c_custkey"
            " AND c_custkey IN (SELECT x.c_custkey FROM customer x WHERE x.c_acctbal >= 20)",
            "SEMI JOIN",
            [2, 5],
        ),
        # NOT IN should follow SQL three-valued logic (ref: issue #28433).
        (
            "SELECT c_custkey FROM customer"
            " WHERE c_custkey NOT IN (SELECT o_custkey FROM orders)",
            "ANTI JOIN",
            [],
        ),
        # NULL-free value set: unmatched keys are kept, but NULL outer key is dropped.
        (
            "SELECT c_custkey FROM customer"
            " WHERE c_custkey NOT IN (SELECT o_custkey FROM orders WHERE o_custkey IS NOT NULL)",
            "ANTI JOIN",
            [1, 4],
        ),
        # Correlated NOT IN applies 3VL per correlation group.
        (
            "SELECT c_custkey FROM customer c"
            " WHERE c_custkey NOT IN (SELECT o_custkey FROM orders o WHERE o.a = c.a)",
            "ANTI JOIN",
            [1, 4],
        ),
        # NOT EXISTS, by contrast, must keep a NULL outer key — even with a
        # NULL in the haystack (NULL = NULL must not count as a match).
        (
            "SELECT c_custkey FROM customer"
            " WHERE NOT EXISTS (SELECT 1 FROM orders WHERE o_custkey = c_custkey)",
            "ANTI JOIN",
            [1, 4, None],
        ),
        # DELETE must keep rows whose predicate is NULL (it drops only the
        # predicate-true rows; DELETE yields whole rows).
        (
            "DELETE FROM customer WHERE c_custkey IN (SELECT o_custkey FROM orders)",
            "ANTI JOIN",
            [(1, 10, 1, 10), (4, 40, 1, 20), (None, 60, 2, 30)],
        ),
        (
            "DELETE FROM customer"
            " WHERE EXISTS (SELECT 1 FROM orders WHERE o_custkey = c_custkey)",
            "ANTI JOIN",
            [(1, 10, 1, 10), (4, 40, 1, 20), (None, 60, 2, 30)],
        ),
        # An uncorrelated IN over a subquery shape the decorrelating rewrite
        # declines (an aggregate, a nested scalar subquery) is evaluated whole and
        # still joined.
        (
            "SELECT c_custkey FROM customer"
            " WHERE c_custkey IN (SELECT MAX(o_custkey) FROM orders GROUP BY a)",
            "SEMI JOIN",
            [2, 5],
        ),
        (
            "SELECT c_custkey FROM customer WHERE c_acctbal IN"
            " (SELECT o_amt FROM orders WHERE a = (SELECT MIN(a) FROM orders))",
            "SEMI JOIN",
            [2],
        ),
        # `= (scalar subquery)` is membership in a one-row set.
        (
            "SELECT c_custkey FROM customer"
            " WHERE c_custkey = (SELECT MAX(o_custkey) FROM orders)",
            "SEMI JOIN",
            [5],
        ),
        # Keys of different numeric types compare as their supertype.
        (
            "SELECT c_custkey FROM customer"
            " WHERE (SELECT MIN(o_amt) FROM orders) = CAST(c_acctbal AS DOUBLE)",
            "SEMI JOIN",
            [2],
        ),
        (
            "SELECT c_custkey FROM customer"
            " WHERE CAST(c_acctbal AS DOUBLE) IN (SELECT o_amt FROM orders)",
            "SEMI JOIN",
            [2],
        ),
        # SQL `*` is lowered once the dtypes are known, and is still elementwise.
        (
            "SELECT c_custkey FROM customer"
            " WHERE c_custkey * a IN (SELECT o_custkey FROM orders)",
            "SEMI JOIN",
            [2],
        ),
        # An empty scalar subquery is NULL, which nothing equals.
        (
            "SELECT c_custkey FROM customer"
            " WHERE c_custkey = (SELECT o_custkey FROM orders WHERE o_amt > 1000)",
            "SEMI JOIN",
            [],
        ),
        (
            "DELETE FROM customer"
            " WHERE c_custkey = (SELECT MAX(o_custkey) FROM orders)",
            "ANTI JOIN",
            [
                (1, 10, 1, 10),
                (2, 20, 1, 20),
                (3, 30, 2, 10),
                (4, 40, 1, 20),
                (None, 60, 2, 30),
            ],
        ),
        # NOT IN over an evaluated-whole subquery keeps SQL three-valued logic.
        (
            "SELECT c_custkey FROM customer"
            " WHERE c_custkey NOT IN (SELECT MAX(o_custkey) FROM orders GROUP BY b)",
            "ANTI JOIN",
            [],
        ),
        (
            "SELECT c_custkey FROM customer WHERE c_custkey NOT IN"
            " (SELECT MAX(o_custkey) FROM orders WHERE o_custkey IS NOT NULL GROUP BY b)",
            "ANTI JOIN",
            [1, 2, 4],
        ),
    ],
)
def test_sql_subquery_to_join(
    query: str,
    expect_join: str,
    expected: list[int | None | tuple[int | None, ...]],
) -> None:
    lf = _subquery_ctx().execute(query)

    plan = lf.explain(optimized=True)
    assert expect_join in plan, plan
    assert "implode" not in plan.lower(), plan

    result = lf.collect()
    expected_rows = [t if isinstance(t, tuple) else (t,) for t in expected]
    expected_df = pl.DataFrame(expected_rows, schema=result.schema, orient="row")
    assert_frame_equal(result, expected_df, check_row_order=False)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT a FROM t1 WHERE EXISTS"
            " (SELECT 1 FROM t1 AS x WHERE x.b < t1.b) ORDER BY a",
            {"a": [3]},
        ),
        (
            "SELECT a FROM t1 WHERE NOT EXISTS"
            " (SELECT 1 FROM t1 AS x WHERE x.b < t1.b) ORDER BY a",
            {"a": [1, 2]},
        ),
    ],
)
def test_self_referencing_subquery_qualified_correlation(
    query: str, expected: dict[str, Sequence[Any]]
) -> None:
    assert_sql_matches(
        frames={"t1": pl.DataFrame({"a": [1, 2, 3], "b": [10, 10, 30]})},
        query=query,
        compare_with="duckdb",
        expected=expected,
    )


@pytest.mark.parametrize(
    "subquery",
    [
        # A nested subquery must not rewrite (its SubPlan node is only valid
        # after subquery lowering, not inside a plain filter expression).
        "SELECT 1 FROM orders WHERE o_custkey = c_custkey"
        " AND o_custkey IN (SELECT l_okey FROM lineitem)",
        # Clauses that change which rows the subquery yields must make the
        # rewrite bail, never be silently ignored. Each clause here empties
        # the subquery, so a rewrite that ignored it would get every row's
        # NOT EXISTS wrong.
        "SELECT 1 FROM orders WHERE o_custkey = c_custkey LIMIT 0",
        "SELECT TOP 0 1 FROM orders WHERE o_custkey = c_custkey",
        "SELECT 1 FROM orders WHERE o_custkey = c_custkey QUALIFY FALSE",
    ],
)
def test_sql_subquery_not_rewritten(subquery: str) -> None:
    sql = f"SELECT c_custkey FROM customer WHERE NOT EXISTS ({subquery})"
    with pytest.raises(SQLInterfaceError, match="not currently supported"):
        _subquery_ctx().execute(sql, eager=True)


@pytest.mark.parametrize(
    ("projection", "value"),
    [
        ("(SELECT MAX(value) FROM df) + 1", 3001),
        ("CASE WHEN (SELECT MAX(value) FROM df) > 5 THEN 'y' ELSE 'n' END", "y"),
    ],
)
def test_scalar_subquery_only_projections_keep_table_height(
    projection: str, value: Any
) -> None:
    # Every projection derives its height from the subquery, so there is no plain
    # column to supply the frame height; the scalar must still broadcast to it.
    # (`expected=` isn't usable here: an unaliased scalar subquery gets an internal
    # output name, and the helper keys the expected frame by the polars column names.)
    frames = {"df": pl.DataFrame({"value": [1000, 2000, 3000]})}
    query = f"SELECT {projection} FROM df"

    res = pl.SQLContext(frames=frames, eager=True).execute(query)
    assert res.height == 3
    assert res.to_series().to_list() == [value] * 3

    assert_sql_matches(
        frames=frames,
        query=query,
        compare_with="duckdb",
        check_column_names=False,
    )


def test_subquery_unsupported_positions_report_sql_errors() -> None:
    # These positions don't resolve subqueries; they must say so in SQL terms rather
    # than surfacing the engine's internal "subplan not allowed here".
    df1 = pl.DataFrame({"a": [1, 2, 3]})
    df2 = pl.DataFrame({"b": [1, 2]})

    with pytest.raises(
        SQLInterfaceError, match="not currently supported in the GROUP BY"
    ):
        pl.sql("SELECT COUNT(*) FROM df1 GROUP BY (SELECT MAX(b) FROM df2)", eager=True)

    with pytest.raises(SQLInterfaceError, match=r"not currently supported in the JOIN"):
        pl.sql(
            "SELECT * FROM df1 JOIN df2 ON df1.a + df2.b = ANY (SELECT b FROM df2)",
            eager=True,
        )


@pytest.fixture
def correlated_in_frames() -> dict[str, pl.DataFrame]:
    # Nulls on both sides, and an outer row whose candidate set is empty.
    return {
        "t1": pl.DataFrame(
            {"a": [1, 2, 3, 4, None], "b": [10, None, 30, 10, 20]},
            schema={"a": pl.Int64, "b": pl.Int64},
        )
    }


@pytest.mark.parametrize(
    "predicate",
    [
        "b IN (SELECT x.b FROM t1 AS x WHERE x.a < o.a)",
        "b NOT IN (SELECT x.b FROM t1 AS x WHERE x.a < o.a)",
        "b IN (SELECT x.b FROM t1 AS x WHERE x.a = o.a)",
        "b NOT IN (SELECT x.b FROM t1 AS x WHERE x.a = o.a)",
        # Correlated, but no inner row ever matches: the candidate set is empty
        # for every outer row.
        "b IN (SELECT x.b FROM t1 AS x WHERE x.a < o.a AND x.b > 999)",
        "b NOT IN (SELECT x.b FROM t1 AS x WHERE x.a < o.a AND x.b > 999)",
        # A constant value
        "1 IN (SELECT 1 FROM t1 AS x WHERE x.a = o.a)",
        "b NOT IN (SELECT 10 FROM t1 AS x WHERE x.a = o.a)",
        "b IN (SELECT 10 FROM t1 AS x WHERE x.a < o.a)",
    ],
)
def test_correlated_in_subquery(
    predicate: str, correlated_in_frames: dict[str, pl.DataFrame]
) -> None:
    assert_sql_matches(
        frames=correlated_in_frames,
        query=f"SELECT a FROM t1 o WHERE {predicate} ORDER BY a",
        compare_with="duckdb",
    )


@pytest.mark.parametrize(
    "predicate",
    [
        "a IN (SELECT x.a - x.b FROM t AS x WHERE x.a = o.a)",
        "a NOT IN (SELECT x.a - x.b FROM t AS x WHERE x.a = o.a)",
        "a NOT IN (SELECT x.a - x.b FROM t AS x WHERE x.a = o.a AND x.a = o.b)",
    ],
)
def test_correlated_in_subquery_keys_named_alike(predicate: str) -> None:
    # value and correlation keys both named `a`
    assert_sql_matches(
        frames={"t": pl.DataFrame({"a": [1, 2, 3, 4, None], "b": [1, None, 0, 2, 0]})},
        query=f"SELECT a FROM t o WHERE {predicate} ORDER BY a",
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize("value", ["x.b", "10", "NULL"])
def test_correlated_in_subquery_in_select_list(
    value: str, correlated_in_frames: dict[str, pl.DataFrame]
) -> None:
    assert_sql_matches(
        frames=correlated_in_frames,
        query=(
            f"SELECT a, b IN (SELECT {value} FROM t1 AS x WHERE x.a < o.a) AS m"
            " FROM t1 o ORDER BY a"
        ),
        compare_with="duckdb",
    )


@pytest.mark.parametrize(
    "predicate",
    [
        "b = ANY (SELECT x.b FROM t1 AS x WHERE x.a < o.a)",
        "b <> ALL (SELECT x.b FROM t1 AS x WHERE x.a < o.a)",
        "b = ANY (SELECT x.b FROM t1 AS x WHERE x.a = o.a)",
        "b <> ALL (SELECT x.b FROM t1 AS x WHERE x.a = o.a)",
        "b = ANY (SELECT b FROM t1 WHERE a > 1)",
        "b <> ALL (SELECT b FROM t1 WHERE a > 999)",
    ],
)
def test_quantified_subquery_matches_in(
    predicate: str, correlated_in_frames: dict[str, pl.DataFrame]
) -> None:
    assert_sql_matches(
        frames=correlated_in_frames,
        query=f"SELECT a FROM t1 o WHERE {predicate} ORDER BY a",
        compare_with="duckdb",
    )


@pytest.mark.slow
@pytest.mark.parametrize("op", [">", "<", ">=", "<=", "=", "<>"])
@pytest.mark.parametrize("quantifier", ["ANY", "ALL"])
@pytest.mark.parametrize(
    "subquery",
    [
        "SELECT x.b FROM t1 AS x WHERE x.a < o.a",
        "SELECT x.b FROM t1 AS x WHERE x.a = o.a",
        "SELECT DISTINCT x.b + 5 FROM t1 AS x WHERE x.a > o.a AND x.b IS NOT NULL",
    ],
)
def test_quantified_subquery_correlated(
    op: str,
    quantifier: str,
    subquery: str,
    correlated_in_frames: dict[str, pl.DataFrame],
) -> None:
    assert_sql_matches(
        frames=correlated_in_frames,
        query=(
            f"SELECT a FROM t1 o WHERE o.a > 1 AND o.b {op} {quantifier} ({subquery})"
            " ORDER BY a"
        ),
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        # `b` would read the subquery's own column
        "SELECT a FROM t1 WHERE b > ALL (SELECT x.b FROM t1 AS x WHERE x.a < t1.a)",
        "SELECT a FROM t1 WHERE t1.b > ALL (SELECT MAX(x.b) FROM t1 AS x WHERE x.a < t1.a)",
        "SELECT a FROM t1 WHERE NOT t1.b > ALL (SELECT x.b FROM t1 AS x WHERE x.a < t1.a)",
        "SELECT t1.b > ANY (SELECT x.b FROM t1 AS x WHERE x.a < t1.a) FROM t1",
        # the aggregate gives one row, also when no row matches
        "SELECT a FROM t1 WHERE t1.b > ANY "
        "(SELECT 1 FROM t1 AS x WHERE x.a < t1.a ORDER BY COUNT(*))",
        # these would read the subquery's rows, or draw once per pair of rows
        "SELECT a FROM t1 WHERE COLUMNS('^b$') > ANY "
        "(SELECT x.b FROM t1 AS x WHERE x.a < t1.a)",
        "SELECT a FROM t1 WHERE RANDOM() < ANY "
        "(SELECT x.b FROM t1 AS x WHERE x.a < t1.a)",
        # a row number depends on the rows of the query it is in
        "SELECT a FROM t1 WHERE 2 > ANY "
        "(SELECT ROW_NUMBER() FROM t1 AS x WHERE x.a < t1.a)",
        "SELECT a FROM t1 WHERE ROW_NUMBER() > ANY "
        "(SELECT x.b FROM t1 AS x WHERE x.a < t1.a)",
    ],
)
def test_quantified_subquery_correlated_ordering_rejected(query: str) -> None:
    ctx = pl.SQLContext(t1=pl.DataFrame({"a": [1, 2], "b": [3, 4]}))
    with pytest.raises(SQLInterfaceError, match="correlated subquery"):
        ctx.execute(query).collect()


@pytest.mark.parametrize("op", [">", "<", ">=", "<="])
@pytest.mark.parametrize("quantifier", ["ANY", "ALL"])
def test_quantified_subquery_uncorrelated_ordering(op: str, quantifier: str) -> None:
    assert_sql_matches(
        frames={
            "t1": pl.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]}),
            "t2": pl.DataFrame({"y": [5, 15, 25]}),
        },
        query=f"SELECT a FROM t1 WHERE b {op} {quantifier} (SELECT y FROM t2) ORDER BY a",
        compare_with="duckdb",
    )


@pytest.mark.parametrize("op", [">", "<", ">=", "<=", "=", "<>"])
@pytest.mark.parametrize("quantifier", ["ANY", "ALL"])
@pytest.mark.parametrize(
    "subquery",
    [
        "SELECT y FROM t2",
        "SELECT y FROM t2 WHERE y > 99",
        "SELECT z FROM t3",
        "SELECT z FROM t3 WHERE z IS NULL",
        # NaN is equal to itself and larger than any other value.
        "SELECT f FROM t4",
        "SELECT f FROM t5",
    ],
)
def test_quantified_subquery_uncorrelated(
    op: str, quantifier: str, subquery: str
) -> None:
    nan = float("nan")
    assert_sql_matches(
        frames={
            "t1": pl.DataFrame(
                {"a": [1, 2, 3, 4, 5, 6], "b": [1.0, 10.0, 15.0, 30.0, nan, None]}
            ),
            "t2": pl.DataFrame({"y": [5.0, 15.0, 25.0]}),
            "t3": pl.DataFrame({"z": [5.0, None, 25.0]}),
            "t4": pl.DataFrame({"f": [1.0, nan]}),
            "t5": pl.DataFrame({"f": [nan, nan]}),
        },
        query=f"SELECT a, b {op} {quantifier} ({subquery}) AS r FROM t1 ORDER BY a",
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "predicate",
    [
        "b = ALL (SELECT k FROM t2)",
        "b <> ANY (SELECT k FROM t2)",
        "b <> ANY (SELECT d FROM t2)",
        "b < ANY (SELECT k FROM t2)",
        "b >= ALL (SELECT k FROM t2)",
        "(SELECT b FROM t1 WHERE a = 1) = ALL (SELECT k FROM t2)",
        "(SELECT b FROM t1 WHERE a = 1) <> ANY (SELECT k FROM t2)",
    ],
)
def test_quantified_subquery_compared_after_cast(predicate: str) -> None:
    # 2^53 and 2^53 + 1 are equal as Float64.
    big = 2**53
    assert_sql_matches(
        frames={
            "t1": pl.DataFrame({"a": [1, 2, 3], "b": [float(big), 1.5, None]}),
            "t2": pl.DataFrame(
                {
                    "k": [big, big + 1],
                    "d": pl.Series([big, big + 1], dtype=pl.Decimal(20, 0)),
                }
            ),
        },
        query=f"SELECT a, {predicate} AS r FROM t1 ORDER BY a",
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


def test_scalar_subquery_on_multi_chunk_frame() -> None:
    t1 = pl.DataFrame({"a": [1, 2, 3], "b": [1.0, 2.0, 3.0]})
    t1 = pl.concat([t1[:1], t1[1:]], rechunk=False)
    t2 = pl.DataFrame({"k": [1, 1]})
    out = pl.SQLContext(t1=t1, t2=t2).execute(
        "SELECT a, (SELECT b FROM t1 WHERE a = 1) = ALL (SELECT k FROM t2) AS r "
        "FROM t1 ORDER BY a",
        eager=True,
    )
    assert out.to_dict(as_series=False) == {"a": [1, 2, 3], "r": [True, True, True]}


@pytest.mark.parametrize(
    "predicate",
    [
        "b IN (SELECT k FROM t2)",
        "b NOT IN (SELECT d FROM t2)",
        "b = ANY (SELECT d FROM t2)",
        "b <> ALL (SELECT k FROM t2)",
        "a IN (SELECT f FROM t2)",
        "b IN (SELECT k FROM t2 WHERE t2.g = t1.g)",
        "a NOT IN (SELECT f FROM t2 WHERE t2.g = t1.g)",
        "0.1 IN (SELECT h FROM t2)",
        "0.1 NOT IN (SELECT h FROM t2 WHERE t2.g = t1.g)",
    ],
)
def test_in_subquery_float_with_integer_or_decimal(predicate: str) -> None:
    # Compared as Float64, as with `=`, so 2^53 and 2^53 + 1 are equal. A decimal
    # literal takes the type of the Float32 column `h`, so 0.1 is in it.
    big = 2**53
    assert_sql_matches(
        frames={
            "t1": pl.DataFrame(
                {"a": [1, 2, 3], "b": [float(big), 1.5, None], "g": [1, 1, 2]}
            ),
            "t2": pl.DataFrame(
                {
                    "k": [big + 1, 2, 3],
                    "d": pl.Series([big + 1, 2, 3], dtype=pl.Decimal(20, 0)),
                    "f": [2.0, 2.5, 3.0],
                    "h": pl.Series([0.1, 0.5, 2.0], dtype=pl.Float32),
                    "g": [1, 1, 2],
                }
            ),
        },
        query=f"SELECT a, {predicate} AS r FROM t1 ORDER BY a",
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "predicate",
    [
        "d IN (SELECT dt FROM t2)",
        "dt NOT IN (SELECT d FROM t2)",
        "d = ANY (SELECT dt FROM t2)",
        "dt IN (SELECT d FROM t2 WHERE t2.g = t1.g)",
        "d IN (TIMESTAMP '2000-01-01 00:00:00', TIMESTAMP '2000-01-02 05:00:00')",
        "dt IN (DATE '2000-01-01', DATE '2000-01-02')",
        "lf IN (SELECT li FROM t2)",
        "li NOT IN (SELECT lf FROM t2)",
        "ld IN (SELECT ldt FROM t2)",
        "s IN (SELECT sf FROM t2)",
        "ad IN (SELECT adt FROM t2)",
    ],
)
def test_in_date_with_datetime_or_nested(predicate: str) -> None:
    assert_sql_matches(
        frames={
            "t1": pl.DataFrame(
                {
                    "a": [1, 2, 3],
                    "d": [date(2000, 1, 1), date(2000, 1, 2), None],
                    "dt": [datetime(2000, 1, 1), datetime(2000, 1, 1, 12), None],
                    "g": [1, 1, 2],
                    "lf": [[1.0, 2.0], [3.0], None],
                    "li": [[1, 2], [4], None],
                    "ld": [[date(2000, 1, 1)], [date(2000, 1, 2)], None],
                    "s": [{"x": 1}, {"x": 2}, None],
                    "ad": pl.Series(
                        [[date(2000, 1, 1)], [date(2000, 1, 2)], None],
                        dtype=pl.Array(pl.Date, 1),
                    ),
                }
            ),
            "t2": pl.DataFrame(
                {
                    "d": [date(2000, 1, 1), None, date(2000, 1, 3)],
                    "dt": [datetime(2000, 1, 1), datetime(2000, 1, 2, 5), None],
                    "g": [1, 1, 2],
                    "li": [[1, 2], [3], None],
                    "lf": [[1.0, 2.0], [3.5], None],
                    "ldt": [[datetime(2000, 1, 1)], [datetime(2000, 1, 2, 1)], []],
                    "sf": [{"x": 1.0}, {"x": 2.5}, {"x": 3.0}],
                    "adt": pl.Series(
                        [[datetime(2000, 1, 1)], [datetime(2000, 1, 2, 1)], None],
                        dtype=pl.Array(pl.Datetime("us"), 1),
                    ),
                }
            ),
        },
        query=f"SELECT a, {predicate} AS r FROM t1 ORDER BY a",
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    ("needle", "values"),
    [
        (pl.Series([{"x": 1}]), pl.Series([{"y": 1.0}])),
        (
            pl.Series([[date(2000, 1, 1)]], dtype=pl.Array(pl.Date, 1)),
            pl.Series([[datetime(2000, 1, 1)]]),
        ),
        (
            pl.Series(
                [{"k": {"x": None}}],
                dtype=pl.Map(pl.String, pl.Struct({"x": pl.Int64})),
            ),
            pl.Series(
                [{"k": {"y": None}}],
                dtype=pl.Map(pl.String, pl.Struct({"y": pl.Float64})),
            ),
        ),
    ],
)
def test_in_nested_shapes_differ(needle: pl.Series, values: pl.Series) -> None:
    ctx = pl.SQLContext(
        t1=pl.DataFrame({"a": needle}),
        t2=pl.DataFrame({"b": values}),
    )
    with pytest.raises(InvalidOperationError, match="'is_in' cannot check"):
        ctx.execute("SELECT a IN (SELECT b FROM t2) FROM t1").collect()


def test_quantified_subquery_type_errors() -> None:
    ctx = pl.SQLContext(
        t1=pl.DataFrame({"s": ["10"], "l": [[1.0]]}),
        t2=pl.DataFrame({"f": [10.0], "l": [[1]]}),
    )
    with pytest.raises(ComputeError, match="cannot compare string"):
        ctx.execute("SELECT s <> ANY (SELECT f FROM t2) FROM t1").collect()
    with pytest.raises(SQLInterfaceError, match="nested values of different types"):
        ctx.execute("SELECT l <> ANY (SELECT l FROM t2) FROM t1").collect()


def test_quantified_subquery_enum() -> None:
    # Strings order with an Enum in the order of the Enum: "z" < "a" < "b". For
    # equality, a string that is not in the Enum is just another value.
    enum = pl.Enum(["z", "a", "b"])
    assert_sql_matches(
        frames={
            "t1": pl.DataFrame(
                {
                    "a": [1, 2, 3, 4],
                    "x": pl.Series(["z", "a", "b", None], dtype=enum),
                    "s": ["z", "a", "b", None],
                }
            ),
            "t2": pl.DataFrame(
                {
                    "k": ["z", "a"],
                    "ke": pl.Series(["z", "a"], dtype=enum),
                    "q": ["z", "q"],
                }
            ),
        },
        query="""
            SELECT
              a,
              x < ANY (SELECT k FROM t2) AS x_lt_any,
              x >= ALL (SELECT k FROM t2) AS x_ge_all,
              s < ANY (SELECT ke FROM t2) AS s_lt_any,
              x <> ANY (SELECT q FROM t2) AS x_ne_any,
              x = ALL (SELECT q FROM t2) AS x_eq_all
            FROM t1 ORDER BY a
        """,
        compare_with=None,
        expected={
            "a": [1, 2, 3, 4],
            "x_lt_any": [True, False, False, None],
            "x_ge_all": [False, True, True, None],
            "s_lt_any": [True, False, False, None],
            "x_ne_any": [True, True, True, None],
            "x_eq_all": [False, False, False, None],
        },
        engines=["in-memory", "streaming"],
    )


def test_quantified_subquery_cast_to_null() -> None:
    # Values out of range of the type they are compared in compare as null, as
    # UInt128 2^127 does as Int128, and the year 3000 as Datetime("ns").
    assert_sql_matches(
        frames={
            "t1": pl.DataFrame(
                {
                    "a": [1, 2, 3],
                    "x": [-1, 1, None],
                    "d": pl.Series(
                        [datetime(2000, 1, 1), datetime(2002, 1, 1), None],
                        dtype=pl.Datetime("ns"),
                    ),
                }
            ),
            "t2": pl.DataFrame(
                {
                    "k": pl.Series([0, 2**127], dtype=pl.UInt128),
                    "kd": [date(2001, 1, 1), date(3000, 1, 1)],
                }
            ),
        },
        query="""
            SELECT
              a,
              x < ANY (SELECT k FROM t2) AS x_lt_any,
              x >= ALL (SELECT k FROM t2) AS x_ge_all,
              d < ANY (SELECT kd FROM t2) AS d_lt_any,
              d >= ALL (SELECT kd FROM t2) AS d_ge_all
            FROM t1 ORDER BY a
        """,
        compare_with=None,
        expected={
            "a": [1, 2, 3],
            "x_lt_any": [True, None, None],
            "x_ge_all": [False, None, None],
            "d_lt_any": [True, None, None],
            "d_ge_all": [False, None, None],
        },
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize("op", ["=", "<>"])
@pytest.mark.parametrize("quantifier", ["ANY", "ALL"])
@pytest.mark.parametrize("subquery", ["SELECT k FROM t2", "SELECT k FROM t3"])
@pytest.mark.parametrize("values", [[[1], [2]], [{"a": 1}, {"a": 2}]])
def test_quantified_subquery_nested_values(
    op: str, quantifier: str, subquery: str, values: list[Any]
) -> None:
    v1, v2 = values
    assert_sql_matches(
        frames={
            "t1": pl.DataFrame({"a": [1, 2, 3], "b": [v1, v2, None]}),
            "t2": pl.DataFrame({"k": [v1, v1]}),
            "t3": pl.DataFrame({"k": [v1, v2]}),
        },
        query=f"SELECT a, b {op} {quantifier} ({subquery}) AS r FROM t1 ORDER BY a",
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        # An alias replaces the table name, as in Postgres.
        "SELECT t1.a FROM t1 AS f",
        # Shapes no lowering claims, which reach qualifier resolution.
        "SELECT a FROM t1 WHERE b IN"
        " (SELECT DISTINCT x.b FROM t1 AS x WHERE x.a < t1.a LIMIT 5)",
        "SELECT a FROM t1 WHERE b IN"
        " (SELECT x.b FROM t1 AS x WHERE x.a < t1.a GROUP BY x.b)",
    ],
)
def test_qualifier_must_name_a_declared_relation(query: str) -> None:
    ctx = pl.SQLContext(t1=pl.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]}))
    with pytest.raises(SQLInterfaceError, match="no table or struct column named"):
        ctx.execute(query).collect()


@pytest.mark.parametrize(
    "query",
    [
        "SELECT f.a FROM t1 AS f ORDER BY a",
        "SELECT t1.a FROM t1 ORDER BY a",
        "SELECT t1.a FROM t1 JOIN t2 ON t1.a = t2.a ORDER BY a",
        "SELECT a FROM t1 o WHERE b IN"
        " (SELECT x.b FROM t1 AS x WHERE x.a < o.a) ORDER BY a",
    ],
)
def test_qualifier_naming_a_declared_relation(query: str) -> None:
    assert_sql_matches(
        frames={
            "t1": pl.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]}),
            "t2": pl.DataFrame({"a": [2, 3, 4]}),
        },
        query=query,
        compare_with="duckdb",
    )


def _scalar_subquery_frames() -> dict[str, pl.DataFrame]:
    return {
        "t1": pl.DataFrame({"k": [1, 2], "v": [10, 20]}),
        "t2": pl.DataFrame({"b": [1, 2], "a": [100, 200]}),
        "foo": pl.DataFrame({"a": [7, 7, 7]}),
    }


@pytest.mark.parametrize("aggregate", ["SUM(x.a)", "SUM(a)", "COUNT(*)", "MAX(x.a)"])
def test_correlated_scalar_subquery_aggregate(aggregate: str) -> None:
    assert_sql_matches(
        frames=_scalar_subquery_frames(),
        query=(
            f"SELECT k, (SELECT {aggregate} FROM t2 x WHERE x.b = t1.k) AS s"
            f" FROM t1 ORDER BY k"
        ),
        compare_with="duckdb",
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT k, (SELECT COUNT(*) FROM t2 x WHERE x.b = t1.k AND x.b = t1.j) AS s "
        "FROM t1 ORDER BY k",
        "SELECT k FROM t1 WHERE k IN (SELECT x.b FROM t2 x WHERE x.b = t1.k "
        "AND x.b = t1.j) ORDER BY k",
    ],
)
def test_correlated_subquery_inner_column_repeated(query: str) -> None:
    assert_sql_matches(
        frames={
            "t1": pl.DataFrame({"k": [1, 2, None], "j": [1, 3, None]}),
            "t2": pl.DataFrame({"b": [1, 1, 2]}),
        },
        query=query,
        compare_with="duckdb",
    )


def test_correlated_scalar_subquery_rejects_foreign_qualifier() -> None:
    # `foo` is registered but is not a relation of the subquery, so its column
    # must not be read as one of the subquery's own.
    ctx = pl.SQLContext(frames=_scalar_subquery_frames())
    with pytest.raises(SQLInterfaceError, match="no table or struct column named"):
        ctx.execute(
            "SELECT k, (SELECT SUM(foo.a) FROM t2 x WHERE x.b = t1.k) AS s FROM t1"
        ).collect()


@pytest.mark.parametrize(
    "query",
    [
        "SELECT id, (SELECT AVG(x) FROM t2 WHERE t2.d < t1.d) AS r FROM t1",
        "SELECT id, (SELECT COUNT(*) FROM t2 WHERE t2.d <> t1.d) AS r FROM t1",
        "SELECT id, (SELECT MAX(x) FROM t2 WHERE t2.f > t1.f) AS r FROM t1",
        "SELECT id FROM t1 WHERE EXISTS (SELECT 1 FROM t2 WHERE t2.d > t1.d)",
        "SELECT id FROM t1 WHERE NOT EXISTS (SELECT 1 FROM t2 WHERE t2.d > t1.d)",
        "SELECT id, EXISTS (SELECT 1 FROM t2 WHERE t2.d > t1.d) AS r FROM t1",
        "SELECT id FROM t1 WHERE id * 10 IN (SELECT x FROM t2 WHERE t2.d >= t1.d)",
    ],
)
def test_non_equi_correlated_subquery_repeated_outer_values(query: str) -> None:
    assert_sql_matches(
        frames={
            "t1": pl.DataFrame(
                {
                    "id": [1, 2, 3, 4, 5, 6, 7],
                    "d": [1, 1, 2, None, 3, 3, 2],
                    "f": [0.0, -0.0, 1.5, None, 1.5, 2.0, 0.0],
                }
            ),
            "t2": pl.DataFrame(
                {
                    "d": [1, 2, 2, 3, None],
                    "x": [10, 20, 30, 40, 50],
                    "f": [-4.0, 0.0, 1.5, 4.0, None],
                }
            ),
        },
        query=f"{query} ORDER BY id",
        compare_with="duckdb",
    )


def test_non_equi_correlated_subquery_signed_zero() -> None:
    df = pl.DataFrame({"id": [1, 2, 3], "f": [0.0, -0.0, 0.0]})
    t2 = pl.DataFrame({"f": [-4.0, 0.0, 1.5]})
    res = pl.SQLContext(t1=df, t2=t2).execute(
        """
        SELECT id, (SELECT COUNT(*) FROM t2 WHERE t2.f < ATAN2(t1.f, -1.0)) AS r
        FROM t1 ORDER BY id
        """
    )
    assert res.collect()["r"].to_list() == [3, 1, 3]


@pytest.mark.parametrize(
    "predicate",
    [
        "cost > (SELECT avg(cost) FROM sales s2)",
        "state = 'GA' AND order_no IN (SELECT order_no FROM sales s2 WHERE s2.cost > 6)",
        "state = 'GA' AND EXISTS ("
        " SELECT * FROM sales s2"
        " WHERE sales.order_no = s2.order_no AND sales.warehouse <> s2.warehouse)",
    ],
)
def test_delete_with_subquery_preserves_schema(predicate: str) -> None:
    # the flag and placeholder columns a subquery predicate binds are internal;
    # DELETE returns whole rows, so they must not survive the filter
    frames = {
        "sales": pl.DataFrame(
            {
                "order_no": [1, 1, 2, 2, 3, 4],
                "warehouse": [10, 20, 10, 10, 30, 40],
                "state": ["GA", "GA", "GA", "GA", "CA", "GA"],
                "cost": [5, 6, 7, 8, 9, 10],
            }
        ),
    }
    with pl.SQLContext(frames=frames) as ctx:
        remaining = ctx.execute(f"DELETE FROM sales WHERE {predicate}").collect()

    assert remaining.columns == ["order_no", "warehouse", "state", "cost"]
    assert remaining.schema == frames["sales"].schema


def test_derived_table_alias_does_not_replace_registered_table() -> None:
    s = pl.DataFrame({"a": [1, 2], "q": [10, 20]})
    expected = pl.DataFrame({"a": [1, 2], "v": [11, 21]})
    query = "SELECT * FROM (SELECT a, q + 1 AS v FROM s) s"

    with pl.SQLContext(s=s, eager=True) as ctx:
        assert_frame_equal(ctx.execute(query), expected)
        assert_frame_equal(ctx.execute(query), expected)
        assert ctx.execute(f"{query} WHERE s.v > 11").rows() == [(2, 21)]
        assert_frame_equal(ctx.execute("SELECT * FROM s"), s)

        ctx.execute(f"CREATE TABLE t AS {query}")
        assert_frame_equal(ctx.execute("SELECT * FROM t"), expected)
        assert_frame_equal(ctx.execute("SELECT * FROM s"), s)
        assert ctx.tables() == ["s", "t"]


@pytest.mark.parametrize(
    "query",
    [
        "SELECT g, SUM((SELECT MAX(x) FROM t)) AS s FROM t GROUP BY g ORDER BY g",
        "SELECT SUM((SELECT MAX(x) FROM t)) AS s FROM t",
        "SELECT g, COUNT((SELECT MAX(x) FROM t)) AS s FROM t GROUP BY g ORDER BY g",
        "SELECT g FROM t GROUP BY g HAVING SUM((SELECT 2)) > 2 ORDER BY g",
        "SELECT g, SUM((SELECT MAX(y) FROM u WHERE u.k = t.x)) AS s FROM t GROUP BY g ORDER BY g",
    ],
)
def test_scalar_subquery_in_aggregate(query: str) -> None:
    # The aggregate reads the subquery value once per row.
    frames = {
        "t": pl.DataFrame({"g": [1, 2, 2], "x": [1, 2, 3]}),
        "u": pl.DataFrame({"k": [1, 2, 3, 3], "y": [10, 20, 30, 40]}),
    }
    assert_sql_matches(frames, query=query, compare_with="duckdb")


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT STRING_AGG(x, (SELECT ',')) AS a FROM t",
            {"a": ["a,b,c"]},
        ),
        (
            "SELECT g, STRING_AGG(x, (SELECT '-')) AS a FROM t GROUP BY g ORDER BY g",
            {"g": [1, 2], "a": ["a-b", "c"]},
        ),
    ],
)
def test_scalar_subquery_as_aggregate_parameter(
    query: str, expected: dict[str, Sequence[Any]]
) -> None:
    # A parameter, as the separator, reads the subquery value once.
    df = pl.DataFrame({"g": [1, 1, 2], "x": ["a", "b", "c"]})
    assert_sql_matches(
        {"t": df},
        query=query,
        compare_with=None,
        check_dtypes=True,
        expected=expected,
        engines=["in-memory", "streaming"],
    )


def test_scalar_subquery_from_table_without_columns() -> None:
    empty = pl.LazyFrame({"x": [1]}).filter(False).select([])
    other = pl.LazyFrame({"y": [10, 20]})
    with pl.SQLContext(t1=empty, t2=other) as ctx:
        result = ctx.execute("SELECT (SELECT max(y) FROM t2) AS m FROM t1").collect()
    assert_frame_equal(result, pl.DataFrame(schema={"m": pl.Int64}))
