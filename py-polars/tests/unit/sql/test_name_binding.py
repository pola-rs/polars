from __future__ import annotations

import pytest

import polars as pl
from polars.exceptions import SQLInterfaceError
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches


@pytest.fixture
def frames() -> dict[str, pl.DataFrame]:
    return {
        "o": pl.DataFrame({"x": [1, 2, 6], "v": [0, 2, 5]}),
        "i": pl.DataFrame({"k": [1, 1, 2, 3], "w": [1, 4, 2, 7]}),
    }


@pytest.mark.parametrize(
    "query",
    [
        # an item without an alias doesn't hide the outer column that it is named after
        """
        SELECT v, (
            SELECT COUNT(*) FROM (SELECT x, v + 1 FROM o) AS d WHERE v >= x
        ) AS n FROM o
        """,
        """
        SELECT x, (
            SELECT COUNT(*) FROM (SELECT k, w AS a, ABS(w) FROM i) AS d WHERE w > 1
        ) AS n FROM (SELECT x, v AS w FROM o) AS p
        """,
        # an alias does
        """
        SELECT x, (
            SELECT COUNT(*) FROM (SELECT k, w AS v FROM i) AS d WHERE v > 2
        ) AS n FROM o
        """,
        # the outer relation has the name of an inner one
        "SELECT x FROM o WHERE EXISTS (SELECT 1 FROM (SELECT k FROM i) AS o WHERE k = v)",
        "SELECT x, (SELECT SUM(k) FROM i AS o WHERE w > v) AS n FROM o",
        """
        SELECT x, l.a FROM o, LATERAL (
            SELECT o.w AS a FROM i AS o WHERE k = x UNION ALL SELECT v
        ) AS l
        """,
        # or no name
        "SELECT x FROM (SELECT x, v FROM o) WHERE EXISTS (SELECT 1 FROM i WHERE k = v)",
        "SELECT x FROM (SELECT x, v FROM o) WHERE x IN (SELECT k FROM i WHERE w >= v)",
        # two levels
        """
        SELECT x FROM o WHERE x = (
            SELECT MIN(k) FROM i WHERE k = (SELECT MAX(y.x) FROM o AS y WHERE y.x <= x)
        )
        """,
        """
        SELECT x, l.a FROM o, LATERAL (
            SELECT d.a FROM (SELECT w AS a, v + k AS b FROM i) AS d WHERE b > x
        ) AS l
        """,
        # a SELECT alias of the query around it
        "SELECT -v AS z FROM o ORDER BY (SELECT MAX(w) FROM i WHERE k = -z), z",
        # the names on the left of ALL are not those of the subquery
        "SELECT x FROM o WHERE v > ALL (SELECT y.v FROM o AS y WHERE y.x < o.x)",
        "SELECT x FROM o WHERE x > ALL (SELECT y.x FROM o AS y WHERE y.v > o.v)",
    ],
)
def test_outer_column_in_nested_query(
    frames: dict[str, pl.DataFrame], query: str
) -> None:
    assert_sql_matches(
        frames, query=query, compare_with="duckdb", check_row_order=False
    )


@pytest.mark.parametrize(
    "join",
    [
        "JOIN j USING (k)",
        "LEFT JOIN j USING (k)",
        "RIGHT JOIN j USING (k)",
        "FULL JOIN j USING (k)",
        "NATURAL FULL JOIN j",
    ],
)
def test_outer_join_key_in_nested_query(
    frames: dict[str, pl.DataFrame], join: str
) -> None:
    assert_sql_matches(
        {**frames, "j": pl.DataFrame({"k": [1, 6]})},
        query=f"SELECT k, (SELECT COUNT(*) FROM o WHERE x = k) AS n FROM i {join}",
        compare_with="duckdb",
        check_row_order=False,
    )


def test_group_by_and_having_read_outer_column_before_item() -> None:
    frames = {
        "o": pl.DataFrame({"x": [2]}),
        "t": pl.DataFrame({"s": [{"x": -1}, {"x": 1}]}),
    }
    query = """
    SELECT l.x FROM o, LATERAL (
        SELECT t.s.x FROM t GROUP BY t.s.x HAVING x > 0
    ) AS l ORDER BY 1
    """
    assert_sql_matches(frames, query=query, compare_with="duckdb")


def test_ambiguous_outer_column(frames: dict[str, pl.DataFrame]) -> None:
    query = """
    SELECT 1 FROM o CROSS JOIN o AS p WHERE EXISTS (SELECT 1 FROM i WHERE k = v)
    """
    with pytest.raises(SQLInterfaceError, match='ambiguous reference to column "v"'):
        pl.SQLContext(frames).execute(query, eager=True)


def test_error_names_the_outer_column(frames: dict[str, pl.DataFrame]) -> None:
    query = """
    SELECT (SELECT k + v FROM i ORDER BY k LIMIT 1) FROM (SELECT x, v FROM o)
    """
    with pytest.raises(SQLInterfaceError, match="reads column 'v' of a query around"):
        pl.SQLContext(frames).execute(query, eager=True)


def test_outer_column_in_view_and_dml(frames: dict[str, pl.DataFrame]) -> None:
    subquery = "SELECT 1 FROM (SELECT k, w FROM i) AS o WHERE k = v"
    with pl.SQLContext(frames) as ctx:
        ctx.execute(
            f"CREATE VIEW matched AS SELECT x FROM o WHERE EXISTS ({subquery})",
            eager=True,
        )
        assert ctx.execute("SELECT * FROM matched", eager=True).rows() == [(2,)]
        ctx.execute(f"DELETE FROM o WHERE EXISTS ({subquery})", eager=True)
        assert_frame_equal(
            ctx.execute("SELECT * FROM o", eager=True),
            pl.DataFrame({"x": [1, 6], "v": [0, 5]}),
        )
