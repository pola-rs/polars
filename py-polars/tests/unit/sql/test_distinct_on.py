from __future__ import annotations

import pytest

import polars as pl
from polars.exceptions import SQLInterfaceError, SQLSyntaxError
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches

# Note: SQLite does not support "DISTINCT ON", so only compare results against DuckDB


def test_distinct_on_single_column(df_distinct: pl.DataFrame) -> None:
    """Test DISTINCT ON with single column - keeps first row per distinct value."""
    assert_sql_matches(
        df_distinct,
        query="""
              SELECT DISTINCT ON (category)
                  category, subcategory, value, status, score
              FROM self
              ORDER BY category NULLS FIRST, value
              """,
        compare_with="duckdb",
        expected={
            "category": [None, "A", "B", "C"],
            "subcategory": ["x", "x", "y", "x"],
            "value": [600, 100, 200, 400],
            "status": ["active", "active", "active", "inactive"],
            "score": [70, 10, 30, 50],
        },
    )


def test_distinct_on_multiple_columns(df_distinct: pl.DataFrame) -> None:
    """Test DISTINCT ON with multiple columns."""
    assert_sql_matches(
        df_distinct,
        query="""
            SELECT DISTINCT ON (category, subcategory)
                category, subcategory, value, status, score
            FROM self
            ORDER BY category NULLS FIRST, subcategory, score
        """,
        compare_with="duckdb",
        expected={
            "category": [None, None, "A", "B", "B", "C", "C"],
            "subcategory": ["x", "y", "x", "y", "z", "x", "y"],
            "value": [600, 700, 100, 200, 300, 400, 500],
            "status": [
                "active",
                "inactive",
                "active",
                "active",
                "active",
                "inactive",
                "active",
            ],
            "score": [70, 80, 10, 30, 40, 50, 60],
        },
    )


def test_distinct_on_after_join(df_distinct: pl.DataFrame) -> None:
    """Test DISTINCT ON applied after a JOIN operation."""
    df_supplements = pl.DataFrame(
        {
            "category": ["A", "A", "B", "B", "C"],
            "supplement_id": [1, 2, 3, 4, 5],
            "supplement_score": [95, 85, 75, 90, 80],
        }
    )
    assert_sql_matches(
        frames={"data": df_distinct, "supplements": df_supplements},
        query="""
              SELECT DISTINCT ON (d.category)
                  d.category,
                  d.value,
                  s.supplement_id,
                  s.supplement_score
              FROM data d
                  INNER JOIN supplements s ON d.category = s.category
              ORDER BY
                  d.category,
                  s.supplement_score DESC,
                  d.value ASC
              """,
        compare_with="duckdb",
        expected={
            "category": ["A", "B", "C"],
            "value": [100, 200, 400],
            "supplement_id": [1, 4, 5],
            "supplement_score": [95, 90, 80],
        },
    )


def test_distinct_on_with_ordering(df_distinct: pl.DataFrame) -> None:
    """Test DISTINCT ON where ORDER BY determines which row is kept."""
    # ascending 'value' order
    assert_sql_matches(
        df_distinct,
        query="""
            SELECT DISTINCT ON (status)
                status, value
            FROM self
            WHERE category IS NOT NULL
            ORDER BY status, value ASC
        """,
        compare_with="duckdb",
        expected={
            "status": ["active", "inactive"],
            "value": [100, 200],
        },
    )

    # descending 'value' order
    assert_sql_matches(
        df_distinct,
        query="""
            SELECT DISTINCT ON (status)
                status, value
            FROM self
            WHERE category IS NOT NULL
            ORDER BY status, value DESC
        """,
        compare_with="duckdb",
        expected={
            "status": ["active", "inactive"],
            "value": [500, 400],
        },
    )

    # ascending category with 'nulls first', descending score
    assert_sql_matches(
        df_distinct,
        query="""
            SELECT DISTINCT ON (category)
                category, subcategory, value, score
            FROM self
            ORDER BY category NULLS FIRST, score DESC
        """,
        compare_with="duckdb",
        expected={
            "category": [None, "A", "B", "C"],
            "subcategory": ["y", "x", "z", "y"],
            "value": [700, 100, 300, 500],
            "score": [80, 20, 40, 60],
        },
    )

    # mixed ordering, multiple 'distinct on' cols
    assert_sql_matches(
        df_distinct,
        query="""
            SELECT DISTINCT ON (category, status)
                category, status, subcategory, value, score
            FROM self
            ORDER BY category NULLS FIRST, status, value DESC, score ASC
        """,
        compare_with="duckdb",
        expected={
            "category": [None, None, "A", "B", "B", "C", "C"],
            "status": [
                "active",
                "inactive",
                "active",
                "active",
                "inactive",
                "active",
                "inactive",
            ],
            "subcategory": ["x", "y", "x", "z", "y", "y", "x"],
            "value": [600, 700, 100, 300, 200, 500, 400],
            "score": [70, 80, 10, 40, 30, 60, 50],
        },
    )


def test_distinct_on_with_distinct_aggregation_in_join(
    df_distinct: pl.DataFrame,
) -> None:
    """Test DISTINCT COUNT in aggregations used within JOINs."""
    df_targets = pl.DataFrame(
        {
            "category": ["A", "B", "C", "A"],
            "target_subcats": [1, 2, 3, 4],
        }
    )
    assert_sql_matches(
        frames={"dist": df_distinct, "targets": df_targets},
        query="""
              SELECT DISTINCT ON (a.category)
                  a.category,
                  a.unique_subcats,
                  t.target_subcats,
                  CASE
                  WHEN a.unique_subcats >= t.target_subcats THEN 'yes'
                  ELSE 'no'
              END AS met_target
            FROM (
                SELECT
                    category,
                    COUNT(DISTINCT subcategory) AS unique_subcats
                FROM dist
                WHERE category IS NOT NULL
                GROUP BY category
            ) a
            INNER JOIN targets t ON a.category = t.category
            ORDER BY a.category, target_subcats DESC
              """,
        compare_with=["duckdb"],
        expected={
            "category": ["A", "B", "C"],
            "unique_subcats": [1, 2, 2],
            "target_subcats": [4, 2, 3],
            "met_target": ["no", "yes", "no"],
        },
    )


@pytest.fixture
def frames_31452() -> dict[str, pl.DataFrame]:
    return {
        "t": pl.DataFrame(
            {
                "a": [10, 20, 30, 40, 50, 60],
                "b": [1, 1, 2, 2, 3, None],
                "c": [5, 4, 3, 2, 1, 0],
            }
        ),
        "u": pl.DataFrame({"b": [1, 2, 3], "d": [7, 8, 9]}),
    }


@pytest.mark.parametrize(
    "query",
    [
        # a qualified key reads the input column, not an output of that name
        "SELECT DISTINCT ON (t.b) t.a, -t.b AS b FROM t "
        "ORDER BY t.b NULLS FIRST, t.a DESC",
        "SELECT DISTINCT ON (t.b) t.a, t.c AS b FROM t "
        "ORDER BY t.b NULLS FIRST, t.a DESC",
        "SELECT DISTINCT ON (u.d) t.a, t.c AS d FROM t JOIN u ON t.b = u.b "
        "ORDER BY u.d, t.a DESC",
        "SELECT DISTINCT ON (u.b) t.a, -u.b AS b FROM t JOIN u ON t.b = u.b "
        "ORDER BY u.b, t.a",
        # a key or ORDER BY column that is not selected
        "SELECT DISTINCT ON (t.b) t.a FROM t ORDER BY t.b NULLS FIRST, t.a DESC",
        "SELECT DISTINCT ON (b) b, c FROM t ORDER BY b NULLS FIRST, a DESC",
        "SELECT DISTINCT ON (t.b) t.b AS k FROM t ORDER BY k NULLS FIRST",
        # expression keys, ordinals, and an output name inside an expression
        "SELECT DISTINCT ON (t.b + 0) t.a, t.b FROM t "
        "ORDER BY t.b + 0 NULLS FIRST, t.a DESC",
        "SELECT DISTINCT ON (2) a, b FROM t ORDER BY 2 NULLS FIRST, 1 DESC",
        "SELECT DISTINCT ON ((2)) a, b FROM t ORDER BY (2) NULLS FIRST, a DESC",
        "SELECT DISTINCT ON (b + 0) a, c AS b FROM t ORDER BY b + 0 NULLS FIRST, a",
        "SELECT DISTINCT ON (b) a, a AS c FROM t ORDER BY b NULLS FIRST, c + 0 DESC",
        "SELECT DISTINCT ON (COALESCE(b, 0)) a, b FROM t "
        "ORDER BY COALESCE(b, 0), a DESC",
        # whole-item output names
        "SELECT DISTINCT ON (k) t.b AS k, t.a FROM t ORDER BY k NULLS FIRST, t.a DESC",
        "SELECT DISTINCT ON (b) t.a, t.c AS b FROM t ORDER BY t.b NULLS FIRST, b",
        # window and IN-subquery keys
        "SELECT DISTINCT ON (ROW_NUMBER() OVER (ORDER BY a) > 3) a, b FROM t "
        "ORDER BY ROW_NUMBER() OVER (ORDER BY a) > 3, a DESC",
        "SELECT DISTINCT ON (SUM(a) OVER (PARTITION BY b)) a, b FROM t "
        "ORDER BY SUM(a) OVER (PARTITION BY b), a",
        "SELECT DISTINCT ON (b IN (SELECT b FROM u WHERE d > 7)) a, b FROM t "
        "ORDER BY b IN (SELECT b FROM u WHERE d > 7), a DESC",
        # correlated subquery key, window in the SELECT list, QUALIFY, LIMIT/OFFSET
        "SELECT DISTINCT ON ((SELECT u.d FROM u WHERE u.b = t.b)) t.a FROM t "
        "ORDER BY (SELECT u.d FROM u WHERE u.b = t.b) NULLS FIRST, t.a DESC",
        "SELECT DISTINCT ON (t.b) t.a, ROW_NUMBER() OVER (ORDER BY t.a) AS r FROM t "
        "ORDER BY t.b NULLS FIRST, r DESC",
        "SELECT DISTINCT ON (t.b) t.a FROM t "
        "QUALIFY ROW_NUMBER() OVER (ORDER BY t.a) > 1 ORDER BY t.b NULLS FIRST, t.a",
        "SELECT DISTINCT ON (t.b) t.a, -t.b AS b FROM t "
        "ORDER BY t.b NULLS FIRST, t.a LIMIT 2 OFFSET 1",
        # joins: self join, USING, wildcard options
        "SELECT DISTINCT ON (x.b) x.a, y.a AS a2 FROM t AS x JOIN t AS y ON x.b = y.b "
        "ORDER BY x.b, x.a DESC, y.a",
        "SELECT DISTINCT ON (u.b) t.a, u.d FROM t JOIN u USING (b) ORDER BY u.b, t.a",
        "SELECT DISTINCT ON (t.b) * EXCLUDE (b) FROM t ORDER BY t.b NULLS FIRST, a DESC",
        "SELECT DISTINCT ON (t.b) * REPLACE (c AS b) FROM t "
        "ORDER BY t.b NULLS FIRST, a DESC",
        # GROUP BY
        "SELECT DISTINCT ON (t.b) t.b AS k, t.c AS b, SUM(t.a) AS s FROM t "
        "GROUP BY t.b, t.c ORDER BY t.b NULLS FIRST, s DESC",
        "SELECT DISTINCT ON (t.b) t.b, -t.c AS c FROM t GROUP BY t.b, t.c "
        "ORDER BY t.b NULLS FIRST, t.c",
        "SELECT DISTINCT ON (t.c) t.b FROM t GROUP BY t.b, t.c ORDER BY t.c",
        "SELECT DISTINCT ON (b) b, c FROM t GROUP BY b, c "
        "ORDER BY b NULLS FIRST, SUM(a) DESC",
        "SELECT DISTINCT ON (t.b) t.b, COUNT(*) AS n FROM t GROUP BY t.b, t.c "
        "HAVING COUNT(*) > 0 ORDER BY t.b NULLS FIRST, n, t.c",
        "SELECT DISTINCT ON (b) t.b AS x, SUM(t.a) AS b FROM t GROUP BY x "
        "ORDER BY b DESC",
        "SELECT DISTINCT ON (x) t.b AS x, t.c AS b, SUM(t.a) AS s FROM t "
        "GROUP BY 1, 2 ORDER BY x NULLS FIRST, b",
        # ORDER BY ALL, no FROM, GROUP BY ordinal in parentheses
        "SELECT DISTINCT ON (b) a, b FROM t ORDER BY ALL",
        "SELECT DISTINCT ON (1) 1 AS x ORDER BY 1",
        "SELECT DISTINCT ON (a) a, COUNT(*) AS n FROM t GROUP BY (1) ORDER BY 1",
        "SELECT DISTINCT ON (t.b + 1) t.b, t.c FROM t GROUP BY t.b, t.c "
        "ORDER BY t.b + 1 NULLS FIRST, t.c",
        'SELECT DISTINCT ON (u.b) u.b AS "b:u", t.c, SUM(t.a) AS s '
        "FROM t JOIN u ON t.b = u.b GROUP BY 1, 2 ORDER BY 1, 2",
        "SELECT DISTINCT ON (g) b, GROUPING(b) AS g FROM t "
        "GROUP BY ROLLUP (b) ORDER BY g, b NULLS FIRST",
        # in a derived table, a CTE used twice, and a set operation
        "SELECT * FROM (SELECT DISTINCT ON (t.b) t.a, t.c AS b FROM t "
        "ORDER BY t.b NULLS FIRST, t.a DESC) AS q ORDER BY a",
        "WITH q AS (SELECT DISTINCT ON (t.b) t.a, -t.b AS b FROM t "
        "ORDER BY t.b NULLS FIRST, t.a DESC) "
        "SELECT q1.a, q2.b FROM q AS q1 JOIN q AS q2 ON q1.a = q2.a ORDER BY q1.a",
        "(SELECT DISTINCT ON (t.b) t.a, t.c AS b FROM t ORDER BY t.b, t.a DESC) "
        "UNION ALL (SELECT a, b FROM t WHERE a = 10) ORDER BY a",
    ],
)
def test_distinct_on_keys_follow_order_by_rules_31452(
    frames_31452: dict[str, pl.DataFrame], query: str
) -> None:
    assert_sql_matches(
        frames_31452,
        query=query,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT DISTINCT ON (t.b) t.b AS k FROM t",
        "SELECT DISTINCT ON (t.b + 1) t.b + 1 AS k FROM t",
        "SELECT DISTINCT ON (b) b FROM t GROUP BY b, c",
    ],
)
def test_distinct_on_without_order_by_31452(
    frames_31452: dict[str, pl.DataFrame], query: str
) -> None:
    # Without ORDER BY the row kept per key is arbitrary, so select only the keys.
    assert_sql_matches(
        frames_31452,
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


def test_order_by_group_key_renamed_output_name_31452(
    frames_31452: dict[str, pl.DataFrame],
) -> None:
    # The whole item `b` reads the output, not the GROUP BY key that is `t.b`.
    for query in (
        "SELECT t.b AS x, SUM(t.a) AS b FROM t GROUP BY x ORDER BY b DESC",
        "SELECT t.b AS x, SUM(t.a) AS b FROM t GROUP BY 1 ORDER BY (b) DESC",
        "SELECT t.b AS x, t.c AS b, SUM(t.a) AS s FROM t "
        "GROUP BY 1, 2 ORDER BY x NULLS FIRST, b",
    ):
        assert_sql_matches(
            frames_31452,
            query=query,
            compare_with="duckdb",
            engines=["in-memory", "streaming"],
        )


@pytest.mark.parametrize(
    ("query", "error", "match"),
    [
        ("SELECT DISTINCT ON () a FROM t", SQLSyntaxError, "at least one expression"),
        (
            "SELECT DISTINCT ON (0) a FROM t",
            SQLInterfaceError,
            "DISTINCT ON ordinal value must refer to a valid column; found 0",
        ),
        (
            "SELECT DISTINCT ON (3) a, b FROM t",
            SQLInterfaceError,
            "DISTINCT ON ordinal value must refer to a valid column; found 3",
        ),
        (
            "SELECT DISTINCT ON (2.0) a, b FROM t",
            SQLSyntaxError,
            r"DISTINCT ON ordinal value must be a positive integer; found 2\.0",
        ),
        (
            "SELECT DISTINCT ON (SUM(a)) a FROM t",
            SQLInterfaceError,
            "DISTINCT ON does not support aggregate keys",
        ),
        (
            "SELECT DISTINCT ON (SUM(a)) b FROM t GROUP BY b",
            SQLInterfaceError,
            "DISTINCT ON does not support aggregate or window keys",
        ),
        (
            "SELECT DISTINCT ON (ROW_NUMBER() OVER (ORDER BY b)) b FROM t GROUP BY b",
            SQLInterfaceError,
            "DISTINCT ON does not support aggregate or window keys",
        ),
        (
            "SELECT DISTINCT ON (CASE WHEN b < 3 THEN 10 ELSE 20 END) "
            "CASE WHEN b < 3 THEN 10 ELSE 20 END AS b, c FROM t GROUP BY 1, c",
            SQLInterfaceError,
            "columns named in GROUP BY",
        ),
        (
            "SELECT DISTINCT ON (t.b) t.b AS z, t.c AS b, SUM(a) AS s FROM t "
            "GROUP BY 1, 2",
            SQLInterfaceError,
            "columns named in GROUP BY",
        ),
        (
            "SELECT DISTINCT ON (FLOOR(a / 25)) FLOOR(a / 25) AS a, c FROM t "
            "GROUP BY FLOOR(a / 25), c",
            SQLInterfaceError,
            "columns named in GROUP BY",
        ),
        (
            "SELECT DISTINCT ON (FLOOR(a / 25)) FLOOR(a / 25) AS z, COUNT(*) AS n "
            "FROM t GROUP BY ROLLUP (FLOOR(a / 25))",
            SQLInterfaceError,
            "columns named in GROUP BY",
        ),
        (
            "SELECT DISTINCT ON (b) t.b AS z, SUM(a) AS s FROM t GROUP BY 1",
            SQLInterfaceError,
            "columns named in GROUP BY",
        ),
        (
            "SELECT DISTINCT ON ((SELECT u.d FROM u WHERE u.b = t.b)) t.b, COUNT(*) AS n "
            "FROM t GROUP BY t.b",
            SQLInterfaceError,
            "does not support subquery keys",
        ),
        (
            "SELECT DISTINCT ON (GROUPING(b)) b, COUNT(*) AS n FROM t GROUP BY ROLLUP(b)",
            SQLInterfaceError,
            "columns named in GROUP BY",
        ),
        (
            "SELECT DISTINCT ON (-b) t.a, u.b FROM t JOIN u ON t.b = u.b",
            SQLInterfaceError,
            "ambiguous",
        ),
    ],
)
def test_distinct_on_errors_31452(
    frames_31452: dict[str, pl.DataFrame],
    query: str,
    error: type[Exception],
    match: str,
) -> None:
    with pytest.raises(error, match=match):
        pl.SQLContext(frames_31452).execute(query, eager=True)


def test_distinct_on_helper_columns_31452(
    frames_31452: dict[str, pl.DataFrame],
) -> None:
    frames = {**frames_31452, "v": pl.DataFrame({"__POLARS_DISTINCT_ON_0": [1, 1]})}
    ctx = pl.SQLContext(frames)

    # helper key columns are not in the result, also when a column has the name
    res = ctx.execute(
        "SELECT DISTINCT ON (t.b) * FROM t ORDER BY t.b NULLS FIRST, a", eager=True
    )
    assert res.columns == ["a", "b", "c"]
    res = ctx.execute(
        'SELECT DISTINCT ON (v."__POLARS_DISTINCT_ON_0" + 0) * FROM v', eager=True
    )
    assert_frame_equal(res, pl.DataFrame({"__POLARS_DISTINCT_ON_0": [1]}))

    # no helper column for keys that are selected columns, and no extra sort
    for query in (
        "SELECT DISTINCT ON (b) a, b FROM t",
        "SELECT DISTINCT ON (2) a, b FROM t",
        "SELECT DISTINCT ON (t.b) t.a, t.b FROM t ORDER BY t.b, t.a",
    ):
        plan = ctx.execute(query).explain()
        assert "__POLARS_DISTINCT_ON" not in plan
        assert plan.count("SORT BY") == ("ORDER BY" in query)


@pytest.mark.xfail(
    reason="an implicit output name (`b` of `ABS(b - 2)`) is read as the output",
    strict=True,
)
def test_distinct_on_implicit_output_name(
    frames_31452: dict[str, pl.DataFrame],
) -> None:
    assert_sql_matches(
        frames_31452,
        query="SELECT DISTINCT ON (b) ABS(b - 2), a FROM t ORDER BY b, a",
        compare_with="duckdb",
    )


def test_distinct_on_subquery_key_keeps_first_row_31452() -> None:
    # Without ORDER BY, the first row per key in frame order, also through the join
    # that a correlated subquery key adds.
    frames = {
        "t": pl.DataFrame(
            {"a": [10, 20, 30, 40, 50, 60, 70, 80], "b": [2, 4, 6, 8, 2, 4, 6, 8]}
        ),
        "u": pl.DataFrame({"b": [2, 4, 6, 8], "d": [1, 1, 1, 1]}),
    }
    query = "SELECT DISTINCT ON ((SELECT d FROM u WHERE u.b = t.b)) a, b FROM t"
    lf = pl.SQLContext(frames).execute(query)
    for engine in ("in-memory", "streaming"):
        for _ in range(10):
            assert lf.collect(engine=engine).rows() == [(10, 2)]
