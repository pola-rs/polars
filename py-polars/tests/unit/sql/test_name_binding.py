from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.exceptions import SQLInterfaceError
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches

if TYPE_CHECKING:
    from pathlib import Path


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
    SELECT (SELECT ROW_NUMBER() OVER (ORDER BY k + v) FROM i LIMIT 1)
    FROM (SELECT x, v FROM o)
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


@pytest.mark.parametrize(
    ("query", "columns", "expected"),
    [
        (
            """
            SELECT y FROM (VALUES (7)) o(y) WHERE EXISTS (SELECT 1 FROM (SELECT
            * RENAME (x AS y, y AS z) FROM (VALUES (1,2)) t(x,y)) d WHERE y = 7)
            """,
            ["y"],
            [],
        ),
        (
            """
            SELECT k, (SELECT k) AS v FROM ((VALUES (1)) a(k) FULL JOIN (VALUES
            (2)) b(k) USING (k)) j FULL JOIN (VALUES (3)) c(k) USING (k) ORDER
            BY 1
            """,
            ["k", "v"],
            [(1, 1), (2, 2), (3, 3)],
        ),
        (
            """
            SELECT k, (SELECT k) AS v FROM (VALUES (1)) a(k) FULL JOIN ((VALUES
            (2)) b(k) CROSS JOIN (VALUES (3)) c(z)) j USING (k) ORDER BY 1
            """,
            ["k", "v"],
            [(1, 1), (2, 2)],
        ),
        (
            """
            SELECT k, (SELECT k) AS v FROM (VALUES (1)) a(k) JOIN (VALUES (1))
            b(k) USING (k) RIGHT SEMI JOIN (VALUES (1)) c(k) USING (k) FULL JOIN
            (VALUES (2)) d(k) USING (k) ORDER BY 1
            """,
            ["k", "v"],
            [(1, 1), (2, 2)],
        ),
        (
            """
            WITH RECURSIVE t AS (SELECT 1 a UNION ALL BY NAME SELECT 2 b) SELECT
            (SELECT b FROM t WHERE a IS NULL) AS v FROM (VALUES (7)) o(b)
            """,
            ["v"],
            [(2,)],
        ),
        (
            """
            SELECT (SELECT s.x FROM (VALUES ({'x':1})) d(s)) v FROM (VALUES (7))
            s(x)
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            SELECT (SELECT s.x FROM (VALUES ({'x':1})) d(s)) v FROM (VALUES (7))
            s(z)
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            WITH t AS (SELECT {'x':1,'y':2} AS s) SELECT (SELECT a FROM (SELECT
            s.* RENAME (x AS a) FROM t) d) v FROM (VALUES (7)) o(a)
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            WITH t AS (SELECT {'x':1,'y':2} AS s) SELECT (SELECT x FROM (SELECT
            s.* EXCLUDE (x) FROM t) d) v FROM (VALUES (7)) o(x)
            """,
            ["v"],
            [(7,)],
        ),
        (
            """
            SELECT (SELECT x FROM (VALUES (1)) o(y)) AS a, (SELECT o.x FROM
            (VALUES (2)) f(x)) AS b FROM (VALUES (5)) o(x)
            """,
            ["a", "b"],
            [(5, 5)],
        ),
        (
            """
            SELECT v FROM (VALUES (3)) o("ALL"), LATERAL (SELECT v FROM (VALUES
            (2),(1)) i(v) ORDER BY ALL LIMIT 1) d
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            SELECT (SELECT v FROM (VALUES (2),(1)) i(v) ORDER BY ALL LIMIT 1) v
            FROM (VALUES (3)) o("ALL")
            """,
            ["v"],
            [(1,)],
        ),
        (
            "SELECT (SELECT x FROM (VALUES (1)) d) v FROM (VALUES (7)) o(x)",
            ["v"],
            [(7,)],
        ),
        (
            """
            SELECT (SELECT x FROM (SELECT COUNT(*)) d) v FROM (VALUES (7)) o(x)
            """,
            ["v"],
            [(7,)],
        ),
        (
            """
            SELECT (SELECT x FROM (SELECT COLUMNS('y') FROM (VALUES (1)) i(y))
            d) v FROM (VALUES (7)) o(x)
            """,
            ["v"],
            [(7,)],
        ),
        (
            """
            SELECT (SELECT x FROM (SELECT * ILIKE 'y' FROM (VALUES (1)) i(y)) d)
            v FROM (VALUES (7)) o(x)
            """,
            ["v"],
            [(7,)],
        ),
        (
            """
            SELECT (SELECT n) v FROM (VALUES (2)) o(x) CROSS JOIN
            generate_series(1,x) g(n) ORDER BY 1
            """,
            ["v"],
            [(1,), (2,)],
        ),
        (
            """
            SELECT (SELECT n) v FROM (VALUES ([1,2])) o(xs) CROSS JOIN
            UNNEST(xs) u(n) ORDER BY 1
            """,
            ["v"],
            [(1,), (2,)],
        ),
        (
            """
            SELECT * FROM (VALUES (2)) o(x) CROSS JOIN generate_series(1,x) g(n)
            CROSS JOIN generate_series(1,n) h(y) ORDER BY n,y
            """,
            ["x", "n", "y"],
            [(2, 1, 1), (2, 2, 1), (2, 2, 2)],
        ),
        (
            """
            SELECT * FROM generate_series(1, (SELECT (SELECT n) FROM (VALUES
            (2)) o(n))) g(i)
            """,
            ["i"],
            [(1,), (2,)],
        ),
        (
            """
            WITH v AS (SELECT 'x' AS k, 3 AS y) SELECT (SELECT x) AS s FROM v
            PIVOT (SUM(y) FOR k IN ('x')) AS p
            """,
            ["s"],
            [(3,)],
        ),
        (
            """
            WITH src AS (SELECT 3 AS y) SELECT (SELECT v) AS s FROM src UNPIVOT
            (v FOR n IN (y)) AS p
            """,
            ["s"],
            [(3,)],
        ),
        (
            """
            SELECT (SELECT y FROM (SELECT 1 x EXCEPT BY NAME SELECT 2 x, 3 y) d)
            v FROM (VALUES (7)) o(y)
            """,
            ["v"],
            [(7,)],
        ),
        (
            """
            SELECT (SELECT y FROM (SELECT 1 x INTERSECT BY NAME SELECT 1 x, 3 y)
            d) v FROM (VALUES (7)) o(y)
            """,
            ["v"],
            [(7,)],
        ),
        (
            """
            WITH RECURSIVE t AS (SELECT 1 a UNION ALL SELECT 2 a ORDER BY a
            LIMIT (SELECT (SELECT n) FROM (VALUES (1)) o(n))) SELECT * FROM t
            """,
            ["a"],
            [(1,)],
        ),
        (
            """
            WITH RECURSIVE t AS (SELECT 1 a UNION ALL SELECT 2 a ORDER BY
            (SELECT (SELECT n) FROM (VALUES (2)) o(n)), a LIMIT 1) SELECT * FROM
            t
            """,
            ["a"],
            [(1,)],
        ),
        (
            """
            SELECT t.s.*, (SELECT z FROM (VALUES (4)) t(k)) v FROM (VALUES
            ({'x':1},3)) t(s,z)
            """,
            ["x", "v"],
            [(1, 3)],
        ),
        (
            """
            SELECT *, (SELECT y FROM (VALUES (0)) b(z)) v FROM (VALUES (1)) a(x)
            CROSS JOIN (VALUES (2,3)) b(x,y)
            """,
            ["x", "x:b", "y", "v"],
            [(1, 2, 3, 3)],
        ),
        (
            """
            SELECT "x:b", (SELECT y FROM (VALUES (0)) b(z)) v FROM (VALUES (1))
            a(x) CROSS JOIN (VALUES (2,3)) b(x,y)
            """,
            ["x:b", "v"],
            [(2, 3)],
        ),
        (
            """
            SELECT (SELECT "x:b") FROM (VALUES (1)) a(x) CROSS JOIN (VALUES (2))
            b(x)
            """,
            ["x:b"],
            [(2,)],
        ),
        (
            """
            SELECT k, (SELECT "k:b") v FROM (VALUES (1)) a(k) JOIN (VALUES (1))
            b(k) USING (k)
            """,
            ["k", "v"],
            [(1, 1)],
        ),
        (
            """
            SELECT *, (SELECT y FROM (VALUES (0)) b(z)) v FROM (VALUES (1)) a(x)
            JOIN (VALUES (1,3)) b(x,y) ON a.x = b.x
            """,
            ["x", "x:b", "y", "v"],
            [(1, 1, 3, 3)],
        ),
        (
            """
            SELECT *, (SELECT y FROM (VALUES (0)) b(z)) v FROM (VALUES (1))
            a(x), (VALUES (1,3)) b(x,y) WHERE a.x = b.x
            """,
            ["x", "x:b", "y", "v"],
            [(1, 1, 3, 3)],
        ),
        (
            """
            SELECT *, (SELECT y FROM (VALUES (0)) b(z)) v FROM (VALUES (1)) a(x)
            FULL JOIN (VALUES (2,3)) b(x,y) USING (x) ORDER BY 1
            """,
            ["x", "x:b", "y", "v"],
            [(1, None, None, None), (2, 2, 3, 3)],
        ),
        (
            """
            SELECT x, (SELECT n) v FROM (SELECT 2 AS x) AS o, LATERAL (SELECT x
            + 1 AS n) AS l
            """,
            ["x", "v"],
            [(2, 3)],
        ),
        (
            """
            SELECT x FROM (VALUES (7)) o(x) WHERE EXISTS (SELECT 1 FROM
            ((VALUES(1)) a(m) CROSS JOIN (VALUES(2)) b(n)) j(x,y) WHERE x=7)
            """,
            ["x"],
            [],
        ),
        (
            """
            SELECT (SELECT a.k FROM ((VALUES(1)) a(k) CROSS JOIN (VALUES(3))
            b(z)) j) v FROM (VALUES(7)) a(k)
            """,
            ["v"],
            [(7,)],
        ),
        (
            """
            SELECT (SELECT x FROM (SELECT x, y+x, COLUMNS('z') FROM
            (VALUES(1,2,3)) i(x,y,z)) d) v FROM (VALUES(7)) o(x)
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            WITH t AS (SELECT 1 y,2 x) SELECT (SELECT x FROM t UNPIVOT (v FOR n
            IN (y))) v FROM (VALUES(7)) o(x)
            """,
            ["v"],
            [(2,)],
        ),
        (
            """
            SELECT (SELECT ordinality FROM (VALUES([2])) a(xs) CROSS JOIN
            UNNEST(xs) WITH ORDINALITY u(y)) v FROM (VALUES(7)) o(ordinality)
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            SELECT (SELECT s.x FROM (VALUES({'x':1})) a(s) NATURAL FULL JOIN
            (VALUES({'x':1})) b(s)) v FROM (VALUES(7)) s(x)
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            SELECT x FROM (VALUES(7)) o(x) WHERE EXISTS(SELECT 1 FROM (SELECT
            s.* FROM (SELECT s FROM (VALUES({'a':1})) t(s) UNION ALL SELECT
            {'x':2}) u) d WHERE x=7)
            """,
            ["x"],
            [],
        ),
        (
            """
            SELECT (SELECT x FROM (SELECT * RENAME ("k:b" AS x) FROM (VALUES(1))
            a(k) JOIN (VALUES(1)) b(k) USING(k)) d) v FROM (VALUES(7)) o(x)
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            SELECT (SELECT "x_SUM(t.v)" FROM (VALUES('x',1)) t(k,v)
            PIVOT(SUM(t.v), MAX(t.v) FOR k IN ('x'))) v FROM (VALUES(7))
            o("x_SUM(t.v)")
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            WITH RECURSIVE t AS (SELECT COLUMNS('n') FROM (VALUES(1)) a(n) UNION
            ALL SELECT (SELECT n)+1 FROM t WHERE n<2) SELECT * FROM t ORDER BY 1
            """,
            ["n"],
            [(1,), (2,)],
        ),
        (
            """
            SELECT n FROM (SELECT COLUMNS('n') FROM (VALUES(2)) t(n) UNION ALL
            SELECT 1 ORDER BY EXISTS(SELECT 1 FROM (VALUES(1)) d(x) WHERE x=n)
            DESC LIMIT 1) q
            """,
            ["n"],
            [(1,)],
        ),
        (
            """
            SELECT l.v FROM (VALUES(7)) o(x), LATERAL (SELECT {'x':y} a,a.*,v
            FROM (VALUES(2,1),(1,2)) i(y,v) ORDER BY x LIMIT 1) l
            """,
            ["v"],
            [(2,)],
        ),
        (
            """
            SELECT o.x, l.jan FROM (VALUES (1)) o(x), LATERAL (SELECT p.jan FROM
            (VALUES('jan',1)) t(k,v) PIVOT(SUM(t.v) FOR t.k IN ('jan')) p WHERE
            p.jan = o.x) l
            """,
            ["x", "jan"],
            [(1, 1)],
        ),
        (
            """
            SELECT id FROM (VALUES (7)) dst(id) WHERE EXISTS (SELECT 1 FROM
            (SELECT ROW_NUMBER() OVER (ORDER BY id), COLUMNS('id') FROM
            (VALUES(1,2)) t(id,ts)) d WHERE id=dst.id)
            """,
            ["id"],
            [],
        ),
        (
            """
            SELECT id, hits FROM (VALUES(1),(2)) customer(id), LATERAL (SELECT
            COUNT(*) AS hits FROM (VALUES({'id':1})) events(customer) WHERE
            events.customer.id=id) e ORDER BY id
            """,
            ["id", "hits"],
            [(1, 1), (2, 0)],
        ),
        (
            """
            SELECT id FROM (VALUES(1,10),(2,20)) t(id,jan) UNPIVOT(amount FOR
            month IN (jan)) p LEFT JOIN (VALUES(1)) b(id) USING(id) WHERE EXISTS
            (SELECT 1 FROM (VALUES(2)) c(customer_id) WHERE customer_id=id)
            """,
            ["id"],
            [(2,)],
        ),
        (
            """
            SELECT x FROM (SELECT * RENAME ("k:b" AS x) FROM (VALUES(1),(2))
            a(k) JOIN (VALUES(1),(2)) b(k) USING(k)) d LEFT JOIN (VALUES(1))
            c(x) USING (x) WHERE EXISTS (SELECT 1 FROM (VALUES(2)) e(m) WHERE
            m=x)
            """,
            ["x"],
            [(2,)],
        ),
        (
            """
            SELECT id FROM (VALUES(1),(2)) c(id) WHERE EXISTS (SELECT 1 FROM
            (VALUES(1,10,20)) t(customer_id,jan,feb) UNPIVOT(amount FOR month IN
            (jan,feb)) p WHERE customer_id=id)
            """,
            ["id"],
            [(1,)],
        ),
        (
            """
            SELECT id FROM (VALUES(1),(2)) c(id) WHERE EXISTS (SELECT 1 FROM
            (VALUES(1,'jan',20)) t(customer_id,m,v) PIVOT(SUM(v) FOR m IN
            ('jan')) p WHERE customer_id=id)
            """,
            ["id"],
            [(1,)],
        ),
        (
            """
            SELECT x FROM (VALUES(7)) s(x) WHERE EXISTS (SELECT 1 FROM (SELECT s
            FROM (VALUES(NULL)) t(s) UNION ALL SELECT {'x':2}) u WHERE s.x=7)
            """,
            ["x"],
            [],
        ),
        (
            """
            SELECT * FROM (SELECT ABS(x) FROM (VALUES(2)) a(x) UNION ALL SELECT
            1 ORDER BY EXISTS (SELECT 1 FROM (VALUES(1)) d(k) WHERE k=x) DESC
            LIMIT 1) q
            """,
            ["x"],
            [(1,)],
        ),
        (
            """
            SELECT * FROM (SELECT COUNT(*) FROM (VALUES(2),(3)) a(x) UNION ALL
            SELECT 1 ORDER BY EXISTS (SELECT 1 FROM (VALUES(1)) d(k) WHERE
            k=len) DESC LIMIT 1) q
            """,
            ["len"],
            [(1,)],
        ),
        (
            """
            SELECT n FROM (VALUES([1,2])) a(xs) FULL JOIN (VALUES([1,2])) b(xs)
            USING(xs) CROSS JOIN UNNEST(xs) u(n) WHERE EXISTS (SELECT 1 FROM
            (VALUES(1)) d(k) WHERE k=n)
            """,
            ["n"],
            [(1,)],
        ),
        (
            """
            WITH z AS (SELECT 1 AS x) SELECT (SELECT x FROM (VALUES(3)) i(k)
            CROSS JOIN (VALUES(4)) a(m)) AS v FROM z
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            SELECT x FROM (VALUES(7)) o(x) WHERE EXISTS (SELECT * RENAME (k AS
            z) FROM (VALUES(7)) i(k) WHERE k=x AND EXISTS(SELECT 1))
            """,
            ["x"],
            [(7,)],
        ),
        (
            """
            SELECT k FROM (VALUES (1),(NULL)) o(k) WHERE EXISTS (SELECT 1 FROM
            (SELECT s.* FROM ((VALUES (1,2,2)) s(a,b,k) CROSS JOIN (VALUES
            (2,{'a':1,'b':1})) t4(b,s)) t2) d WHERE k = 1)
            """,
            ["k"],
            [(1,)],
        ),
        (
            """
            SELECT l.r FROM (VALUES (2,1),(2,1)) s(b,s), LATERAL (SELECT b AS r
            FROM (SELECT s+1 FROM (VALUES (3,{'a':2,'b':2})) t2(k,s)) t1 WHERE b
            >= 1) l
            """,
            ["r"],
            [(2,), (2,)],
        ),
        (
            """
            SELECT e FROM (VALUES ('a'),('b')) users(e) WHERE EXISTS (SELECT 1
            FROM (SELECT * RENAME (email AS e) FROM (SELECT LOWER(email) FROM
            (VALUES ('A')) t(email)) a) blocked WHERE e = users.e)
            """,
            ["e"],
            [("a",)],
        ),
        (
            """
            SELECT p.id, l.id AS alternative FROM (VALUES (1),(2)) p(id),
            LATERAL (SELECT id FROM UNNEST([1,2]) AS u(id) WHERE id <> p.id AND
            EXISTS (SELECT 1 FROM (VALUES (1)) stock(product_id) WHERE
            product_id = id)) l ORDER BY 1,2
            """,
            ["id", "alternative"],
            [(2, 1)],
        ),
        (
            """
            SELECT p.id, l.id AS alternative FROM (VALUES (1),(2)) p(id),
            LATERAL (SELECT id FROM (VALUES ([1,2])) a(xs) CROSS JOIN UNNEST(xs)
            AS u(id) WHERE id <> p.id AND EXISTS (SELECT 1 FROM (VALUES (1))
            stock(product_id) WHERE product_id = id)) l ORDER BY 1,2
            """,
            ["id", "alternative"],
            [(2, 1)],
        ),
        (
            """
            SELECT * FROM (VALUES (1),(2)) p(id) WHERE EXISTS (SELECT 1 FROM
            UNNEST([1,2]) AS u(id) WHERE (SELECT id)=1 AND id<>p.id) ORDER BY 1
            """,
            ["id"],
            [(2,)],
        ),
        (
            """
            SELECT id, (SELECT price FROM (SELECT payload.price FROM (VALUES
            (1,{'price':5}),(2,{'price':6})) events(customer_id,payload) WHERE
            customer_id = c.id) d) AS price FROM (VALUES (1),(2)) c(id) ORDER BY
            id
            """,
            ["id", "price"],
            [(1, 5), (2, 6)],
        ),
        (
            """
            WITH events AS (SELECT ARRAY_AGG({'id':1}) AS customer) SELECT id,
            hits FROM (VALUES (1),(2)) customer(id), LATERAL (SELECT COUNT(*) AS
            hits FROM (SELECT * FROM events CROSS JOIN UNNEST(customer) AS
            u(customer)) d WHERE d.customer.id = id) l ORDER BY 1
            """,
            ["id", "hits"],
            [(1, 1), (2, 0)],
        ),
        (
            """
            WITH c AS (SELECT 2 k) SELECT id FROM ((WITH c AS (SELECT 2 k,9 id)
            SELECT 1 AS id UNION ALL SELECT 2) ORDER BY EXISTS (SELECT 1 FROM c
            WHERE k=id) DESC, id LIMIT 1) q
            """,
            ["id"],
            [(1,)],
        ),
        (
            """
            SELECT id FROM ((WITH c AS (SELECT 2 k,9 id) SELECT 1 AS id UNION
            ALL SELECT 2) ORDER BY EXISTS (SELECT 1 FROM c WHERE k=id) DESC, id
            LIMIT 1) q
            """,
            ["id"],
            [(1,)],
        ),
        (
            """
            SELECT id FROM (SELECT * EXCLUDE (event.id) FROM (VALUES (1,2))
            t("event.id",id)) d LEFT JOIN (VALUES (1)) b(id) USING(id) WHERE
            EXISTS (SELECT 1 FROM (VALUES (2)) c(k) WHERE k=id)
            """,
            ["id"],
            [(2,)],
        ),
        (
            """
            SELECT id FROM (VALUES (1),(2)) o(id) WHERE EXISTS (SELECT 1 FROM
            (SELECT 1 AS x) o(v) WHERE v=id)
            """,
            ["id"],
            [(1,)],
        ),
        (
            """
            SELECT p.id, l.id AS alternative FROM (VALUES (1),(2)) p(id),
            LATERAL (SELECT id FROM generate_series(1,2) AS u(id) WHERE id <>
            p.id AND EXISTS (SELECT 1 FROM (VALUES (1)) stock(product_id) WHERE
            product_id = id)) l ORDER BY 1,2
            """,
            ["id", "alternative"],
            [(2, 1)],
        ),
        (
            """
            SELECT n, (SELECT COUNT(*) FROM (VALUES (1),(1)) u(a) WHERE a = n) v
            FROM UNNEST([1,2]) u(n) ORDER BY 1
            """,
            ["n", "v"],
            [(1, 2), (2, 0)],
        ),
        (
            """
            SELECT l.r FROM (VALUES (1,2),(1,3)) s(k,s), LATERAL (SELECT s AS r
            FROM (VALUES (3,3),(1,2)) o(b,s) WHERE 1 <= k) l ORDER BY 1
            """,
            ["r"],
            [(2,), (2,), (3,), (3,)],
        ),
        (
            """
            SELECT xs, (SELECT COUNT(*) FROM (VALUES (1), (1)) t(k) WHERE k = xs) AS v
            FROM (VALUES ([1,2])) a(xs) CROSS JOIN UNNEST(xs) u(xs) ORDER BY 1
            """,
            ["xs", "v"],
            [(1, 2), (2, 0)],
        ),
        (
            """
            WITH t AS (SELECT ARRAY_AGG({'id':1}) items), d AS (SELECT
            UNNEST(items) FROM t) SELECT id FROM (VALUES (1),(3)) o(id) WHERE id
            IN (SELECT items.id FROM d)
            """,
            ["id"],
            [(1,)],
        ),
        (
            """
            SELECT k, (SELECT k*k) AS v FROM (SELECT 50000::BIGINT k) a RIGHT
            JOIN (SELECT 50000::INT k) b USING(k)
            """,
            ["k", "v"],
            [(50000, 2500000000)],
        ),
        (
            """
            SELECT k, (SELECT k*k) AS v FROM (SELECT 50000::INT k) a LEFT JOIN
            (SELECT 50000::BIGINT k) b USING(k)
            """,
            ["k", "v"],
            [(50000, -1794967296)],
        ),
        (
            """
            SELECT k, (SELECT k*k) AS v FROM (SELECT 50000::INT k) a JOIN
            (SELECT 50000::BIGINT k) b USING(k)
            """,
            ["k", "v"],
            [(50000, -1794967296)],
        ),
        (
            """
            SELECT id, (SELECT id) AS v FROM (VALUES (1)) a(id) FULL JOIN
            (VALUES (2)) b(id) USING(id) GROUP BY id ORDER BY 1
            """,
            ["id", "v"],
            [(1, 1), (2, 2)],
        ),
        (
            """
            SELECT id, (SELECT id) AS v FROM (VALUES (1)) a(id) RIGHT JOIN
            (VALUES (2)) b(id) USING(id) GROUP BY id ORDER BY 1
            """,
            ["id", "v"],
            [(2, 2)],
        ),
        (
            """
            SELECT id, (SELECT COUNT(*) FROM (VALUES (1),(2),(2)) t(m) WHERE m =
            id) AS v FROM (VALUES (1)) a(id) FULL JOIN (VALUES (2)) b(id)
            USING(id) ORDER BY 1
            """,
            ["id", "v"],
            [(1, 1), (2, 2)],
        ),
        (
            """
            SELECT id FROM (VALUES (1),(2)) o(id) WHERE EXISTS (SELECT 1 FROM
            (VALUES ([1,3])) i(id) CROSS JOIN UNNEST(id) u(n) WHERE n=id)
            """,
            ["id"],
            [(1,)],
        ),
        (
            """
            SELECT (SELECT len) AS v FROM (SELECT COUNT(*)) a CROSS JOIN (VALUES
            (1)) b
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            SELECT (SELECT "id:1" FROM (SELECT a.*, b.* FROM (SELECT 1 id) a
            CROSS JOIN (SELECT 2 id) b) d) AS v FROM (SELECT 7 "id:1") o
            """,
            ["v"],
            [(7,)],
        ),
        (
            """
            SELECT id FROM (SELECT MAX(id) FROM (VALUES (1),(2)) t(id)) a LEFT
            JOIN (SELECT 1 id) b USING(id) WHERE EXISTS (SELECT 1 FROM (SELECT 2
            k) i WHERE k=id)
            """,
            ["id"],
            [(2,)],
        ),
        (
            """
            SELECT id FROM (VALUES (1),(7)) o(id) WHERE EXISTS (SELECT 1 FROM
            (SELECT [1,2] id) t CROSS JOIN UNNEST(id) u(item) JOIN (SELECT 1 id)
            p ON item=p.id WHERE id=o.id) ORDER BY 1
            """,
            ["id"],
            [(1,)],
        ),
        (
            """
            SELECT xs FROM (VALUES ([[1,2],[3]])) a(xs) CROSS JOIN UNNEST(xs)
            u(xs) CROSS JOIN UNNEST(xs) w(xs) WHERE EXISTS (SELECT 1 FROM
            (VALUES (1),(3)) t(k) WHERE k = xs) ORDER BY 1
            """,
            ["xs"],
            [(1,), (3,)],
        ),
        (
            """
            SELECT (SELECT len FROM (SELECT COUNT(*)) i) v FROM (SELECT ABS(len)
            FROM (SELECT 7 len) t) o
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            WITH T AS (SELECT 1 x), t AS (SELECT 2 k) SELECT (SELECT k FROM T)
            AS v FROM (SELECT 7 k) o
            """,
            ["v"],
            [(2,)],
        ),
        (
            """
            WITH t AS (SELECT 1 x), t AS (SELECT x, COUNT(*) FROM t GROUP BY x)
            SELECT (SELECT len FROM t) AS v FROM (SELECT 7 k) o
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            SELECT (SELECT x FROM (SELECT 1 k) i WHERE k=x ORDER BY x LIMIT 1) v
            FROM (SELECT 1 x) o
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            WITH RECURSIVE t AS (SELECT 1 n UNION ALL SELECT n+1 FROM t WHERE n
            < 3), z AS (SELECT * RENAME (n AS m) FROM t) SELECT (SELECT COUNT(*)
            FROM z WHERE m <= k) v FROM (SELECT 2 k) o
            """,
            ["v"],
            [(2,)],
        ),
        (
            """
            WITH t AS (SELECT 1 k) SELECT (SELECT s FROM (WITH t AS (SELECT k +
            1 AS j, k FROM t) SELECT * RENAME (j AS s) FROM t) q WHERE q.k =
            o.k) v FROM t o
            """,
            ["v"],
            [(2,)],
        ),
        (
            """
            SELECT l.* FROM (VALUES (5,1),(9,2)) o(id,x), LATERAL (SELECT id,
            generate_series FROM generate_series(1,x)) l ORDER BY 1,2
            """,
            ["id", "generate_series"],
            [(5, 1), (9, 1), (9, 2)],
        ),
        (
            """
            SELECT l.* FROM (VALUES (5,1),(9,2)) o(id,x), LATERAL (SELECT id,
            generate_series FROM generate_series(1,x) g) l ORDER BY 1,2
            """,
            ["id", "generate_series"],
            [(5, 1), (9, 1), (9, 2)],
        ),
        (
            """
            SELECT l.* FROM (VALUES (5,1),(9,2)) o(id,x), LATERAL (SELECT id,
            range FROM range(0,x)) l ORDER BY 1,2
            """,
            ["id", "range"],
            [(5, 0), (9, 0), (9, 1)],
        ),
        (
            """
            SELECT x FROM (SELECT 7 x) s WHERE EXISTS (SELECT 1 FROM (SELECT
            {'x':1} s) a JOIN (SELECT {'x':1} s) b USING(s) WHERE (SELECT
            s.x)=7)
            """,
            ["x"],
            [],
        ),
        (
            """
            SELECT x FROM (SELECT 7 x) s WHERE EXISTS (SELECT 1 FROM (SELECT
            {'x':1} s) a JOIN (SELECT {'x':1} s) b USING(s) WHERE (SELECT
            s.x)=1)
            """,
            ["x"],
            [(7,)],
        ),
        (
            """
            SELECT column_0, (SELECT column_0) v FROM (VALUES(1)) a NATURAL FULL
            JOIN (VALUES(2)) b ORDER BY 1
            """,
            ["column_0", "v"],
            [(1, 1), (2, 2)],
        ),
        (
            """
            SELECT (SELECT x::INT FROM (SELECT 1 k) i WHERE k=x ORDER BY x LIMIT
            1) v FROM (SELECT 1 x) o
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            SELECT (SELECT id FROM (SELECT id, k AS o FROM (SELECT 2 k) t) d) v
            FROM (SELECT 7 id) o
            """,
            ["v"],
            [(7,)],
        ),
        (
            """
            SELECT * FROM range(1,3) CROSS JOIN range(0,range) ORDER BY 1,2
            """,
            ["range", "range:range"],
            [(1, 0), (2, 0), (2, 1)],
        ),
        (
            """
            SELECT * FROM generate_series(1,2) CROSS JOIN
            generate_series(1,generate_series) ORDER BY 1,2
            """,
            ["generate_series", "generate_series:generate_series"],
            [(1, 1), (2, 1), (2, 2)],
        ),
        (
            """
            SELECT (SELECT x FROM (SELECT s.x) d) v FROM (SELECT {'x':1} s) a
            FULL JOIN (SELECT {'x':2} s) b USING(s) ORDER BY 1
            """,
            ["v"],
            [(1,), (2,)],
        ),
        (
            """
            SELECT (SELECT x FROM (SELECT s.x) d) v FROM (SELECT {'x':1} s) a
            ORDER BY 1
            """,
            ["v"],
            [(1,)],
        ),
        (
            """
            SELECT (SELECT s.x FROM (SELECT 1 id, {'x':2} s) i WHERE id=o.k
            ORDER BY x LIMIT 1) v FROM (SELECT 1 k, 7 x) o
            """,
            ["v"],
            [(2,)],
        ),
        (
            """
            SELECT (SELECT s.x FROM (SELECT 1 id, 3 x, {'x':2} s UNION ALL
            SELECT 1, 1, {'x':5}) i WHERE id=o.k ORDER BY x LIMIT 1) v FROM
            (SELECT 1 k) o
            """,
            ["v"],
            [(5,)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT 2 AS x, x.k AS
            r) l
            """,
            ["x", "r"],
            [(2, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT z AS x, x.k AS
            r FROM (SELECT 2 z) i) l
            """,
            ["x", "r"],
            [(2, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT {'k':4} AS x,
            x.k AS r) l
            """,
            ["x", "r"],
            [({"k": 4}, 9)],
        ),
        (
            """
            SELECT (SELECT k FROM (SELECT * EXCLUDE (x) RENAME (y AS k) FROM
            (SELECT 1 x, 2 y) i) d) v FROM (SELECT 7 k, 8 x) o
            """,
            ["v"],
            [(2,)],
        ),
        (
            """
            SELECT (SELECT x FROM (SELECT * EXCLUDE (x) FROM (SELECT 1 x, 2 y)
            i) d) v FROM (SELECT 7 k, 8 x) o
            """,
            ["v"],
            [(8,)],
        ),
        (
            """
            SELECT l.* FROM (SELECT 7 x, 1 k) foo, LATERAL (SELECT foo.x FROM
            (SELECT s AS foo FROM (SELECT 1 a) a CROSS JOIN (SELECT {'x':5} s) b
            WHERE foo.k = 1) d) l
            """,
            ["x"],
            [(5,)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT CAST(2 AS INT)
            AS x, x.k AS r) l
            """,
            ["x", "r"],
            [(2, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT 2+1 AS x, x.k
            AS r) l
            """,
            ["x", "r"],
            [(3, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT {'k':5} + 1 AS
            x, x.k AS r) l
            """,
            ["x", "r"],
            [({"k": 6}, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT ABS(-2) AS x,
            x.k AS r) l
            """,
            ["x", "r"],
            [(2, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT COUNT(*) AS x,
            x.k AS r) l
            """,
            ["x", "r"],
            [(1, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT 2 AS y, y+1 AS
            x, x.k AS r) l
            """,
            ["y", "x", "r"],
            [(2, 3, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x, 1 z) o, LATERAL (SELECT o.z + a
            AS x, x.k AS r FROM (SELECT 3 a) i) l
            """,
            ["x", "r"],
            [(4, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'x':7} foo, 1 k) o, LATERAL (SELECT foo.x,
            d.foo.x AS y FROM (SELECT foo, s AS foo FROM (SELECT 1 foo, {'x':5}
            s) a WHERE o.k=1) d) l
            """,
            ["x", "y"],
            [(5, 5)],
        ),
        (
            """
            SELECT l.* FROM (SELECT 7 x, 1 k) foo, LATERAL (SELECT foo.x FROM
            (SELECT s FROM (SELECT 1 a) a CROSS JOIN (SELECT {'x':5} s) b WHERE
            foo.k = 1) d(foo)) l
            """,
            ["x"],
            [(5,)],
        ),
        (
            """
            SELECT l.* FROM (SELECT 7 x, 1 k) foo, LATERAL (SELECT foo.x FROM
            (SELECT s AS foo, foo.k AS z FROM (SELECT 1 a) a CROSS JOIN (SELECT
            {'x':5} s) b) d) l
            """,
            ["x"],
            [(5,)],
        ),
        (
            """
            SELECT l.* FROM (SELECT 7 x, 1 k) foo, LATERAL (SELECT foo.x FROM
            (SELECT s AS foo FROM (SELECT 1 a) a JOIN (SELECT {'x':5} s, 1 k) b
            ON b.k = foo.k) d) l
            """,
            ["x"],
            [(5,)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT x.k, i.x.k AS
            u FROM (SELECT o.x + 1 x) i) l
            """,
            ["k", "u"],
            [(10, 10)],
        ),
        (
            """
            SELECT l.* FROM (SELECT 7 x, 1 k) foo, LATERAL (SELECT foo.x,
            d.foo.x AS y FROM (SELECT k AS foo FROM (SELECT foo.k FROM (SELECT
            {'x':5} k) foo) t WHERE foo.k = 1) d) l
            """,
            ["x", "y"],
            [(5, 5)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x, 2 z) o, LATERAL (SELECT o.z + o.z
            AS x, x.k AS r) l
            """,
            ["x", "r"],
            [(4, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT NULL AS x, x.k
            AS r) l
            """,
            ["x", "r"],
            [(None, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x, {'k':5} s) o, LATERAL (SELECT
            (o.s).k AS y, 2 AS x, x.k AS r) l
            """,
            ["y", "x", "r"],
            [(5, 2, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT z AS x, x.k AS
            r FROM (SELECT 2 z) a JOIN (SELECT 2 z) b USING (z)) l
            """,
            ["x", "r"],
            [(2, 9)],
        ),
        (
            """
            SELECT l.* FROM (SELECT {'k':9} x) o, LATERAL (SELECT z + 1 AS x,
            x.k AS r FROM (SELECT 2 z) a NATURAL JOIN (SELECT 2 z) b) l
            """,
            ["x", "r"],
            [(3, 9)],
        ),
        (
            """
            SELECT p AS info, info.k AS c FROM (SELECT 1 id, {'k':3} p) e WHERE
            id IN (SELECT 1)
            """,
            ["info", "c"],
            [({"k": 3}, 3)],
        ),
    ],
)
def test_columns_of_nested_query(
    query: str, columns: list[str], expected: list[tuple[int, ...]]
) -> None:
    result = pl.SQLContext().execute(query, eager=True)
    assert result.columns == columns
    assert result.rows() == expected


def test_outer_column_in_sql_expr() -> None:
    expr = pl.sql_expr("""
        EXISTS (
            SELECT COUNT(*) FROM (VALUES (2)) AS o(n)
            WHERE EXISTS (SELECT 1 FROM (VALUES (2)) AS z(x) WHERE x = n)
        )
    """)
    assert pl.select(expr).item()


def test_delete_keeps_row_that_renamed_column_does_not_match() -> None:
    with pl.SQLContext(dst=pl.DataFrame({"y": [7]}), eager=True) as ctx:
        ctx.execute("""
            DELETE FROM dst WHERE EXISTS (
                SELECT 1 FROM (
                    SELECT * RENAME (x AS y, y AS z) FROM (VALUES (1, 2)) AS t(x, y)
                ) AS d WHERE y = 7
            )
        """)
        assert ctx.execute("SELECT * FROM dst").rows() == [(7,)]


def test_column_aliases_of_file_path(tmp_path: Path) -> None:
    path = tmp_path / "prices.csv"
    path.write_text("a,b\nx,60\n")
    query = f"""
        SELECT price FROM (VALUES (7), (60)) AS o(price)
        WHERE price IN (SELECT price FROM '{path}' AS p(name, price))
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(60,)]


def test_ambiguous_column_error_names_relations_as_written() -> None:
    query = """
        SELECT id, (SELECT x FROM (SELECT 1 AS k) AS a) AS v
        FROM (SELECT 1 AS id, 11 AS x) AS a CROSS JOIN (SELECT 2 AS id) AS b
    """
    with pytest.raises(SQLInterfaceError, match="ambiguous reference") as exc:
        pl.SQLContext().execute(query, eager=True)
    assert "__POLARS" not in str(exc.value)


def test_field_of_outer_struct_or_select_alias() -> None:
    # The outer `x` has no fields, so `x.k` reads the SELECT item.
    query = """
    SELECT l.r FROM (SELECT 1 AS x) AS o, LATERAL (SELECT {'k': 4} AS x, x.k AS r) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(4,)]


@pytest.mark.parametrize(
    "item",
    [
        "x.x",
        "{'k': -x.v} AS x",
        "{'k': x.v} AS x ORDER BY x.v",
        "{'k': 5} AS x WHERE x.len > 0",
    ],
)
def test_column_of_unknown_dtype_with_name_of_outer_relation(item: str) -> None:
    def query(column: str) -> str:
        return f"""
        SELECT l.* FROM (
            SELECT 9 AS k, 5 AS v, {{'k': 5}} AS x, COUNT(*) FROM (SELECT 1) AS t
        ) AS x, LATERAL (SELECT {column}.k FROM (SELECT {item}) AS i) AS l
        """

    with pytest.raises(SQLInterfaceError, match=r"ambiguous reference `x\.k`"):
        pl.SQLContext().execute(query("x"), eager=True)
    expected = -5 if "-x.v" in item else 5
    for column in ["(x)", "i.x"]:
        df = pl.SQLContext().execute(query(column), eager=True)
        assert df.rows() == [(expected,)]


@pytest.mark.parametrize(
    ("derived", "expected"),
    [
        ("SELECT a.v AS x, (SELECT x) AS r", [(1, 1), (2, 2)]),
        ("SELECT a.v AS x, 7 AS y, (SELECT x + y) AS r WHERE a.v > 1", [(2, 7, 9)]),
        (
            "SELECT a.v AS x, (SELECT x) AS r UNION ALL SELECT a.v + 5 AS x, (SELECT x) AS r",
            [(1, 1), (2, 2), (6, 6), (7, 7)],
        ),
    ],
)
def test_nested_query_reads_select_alias_without_from(
    derived: str, expected: list[tuple[int, ...]]
) -> None:
    query = f"""
    SELECT l.* FROM (VALUES (9, 1), (8, 2)) AS a(x, v), LATERAL ({derived}) AS l
    ORDER BY l.x
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == expected


@pytest.mark.parametrize("item", ["*", "* EXCLUDE (z)"])
def test_wildcard_without_from(item: str) -> None:
    query = f"SELECT {item}, 1 AS x, (SELECT x) AS r"
    df = pl.SQLContext().execute(query, eager=True)
    assert df.to_dict(as_series=False) == {"x": [1], "r": [1]}


@pytest.mark.parametrize("item", ["COLUMNS(*)", "COLUMNS(*) + 1 AS n"])
def test_column_selector_without_from(item: str) -> None:
    query = f"SELECT {item}, 1 AS x, (SELECT x) AS r"
    with pytest.raises(SQLInterfaceError, match="needs a FROM clause"):
        pl.SQLContext().execute(query, eager=True)


@pytest.mark.parametrize(
    "item",
    [
        "*",
        "COUNT(*) AS n",
        "COUNT(*) + 1 AS n",
        "COUNT(*) FILTER (WHERE TRUE) AS n",
        "(SELECT COUNT(*))",
        "(SELECT COUNT(*)) AS n",
        "(SELECT COUNT(*) FROM (SELECT 1 AS q) t) + 1",
        "(SELECT COLUMNS(*) FROM (SELECT 1 AS q) t)",
        "EXISTS (SELECT * FROM (SELECT 1 AS q) t)",
    ],
)
def test_alias_without_from_beside_wildcard(item: str) -> None:
    query = f"""
        SELECT l.r
        FROM (VALUES (9, 1)) AS a(x, v),
        LATERAL (SELECT a.v AS x, (SELECT x) AS r, {item}) AS l
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1,)]


@pytest.mark.parametrize(
    "derived",
    [
        "SELECT ABS(x), z FROM t",
        "SELECT ABS(x), * ILIKE 'z' FROM t",
        "SELECT ABS(x), t.* ILIKE 'z' FROM t",
        "SELECT ABS(x), COLUMNS('z') FROM t",
        "SELECT * FROM (SELECT ABS(x), * ILIKE 'z' FROM t) AS e",
        "SELECT * ILIKE '%' FROM (SELECT ABS(x), z FROM t) AS e",
        "SELECT COLUMNS('.*') FROM (SELECT ABS(x), z FROM t) AS e",
        "SELECT ABS(x), s.* ILIKE 'z' FROM (SELECT x, {'z': z} AS s FROM t) AS e",
        """
        SELECT * FROM (SELECT ABS(x), z, 'z' AS b FROM t)
        PIVOT (SUM(z) FOR b IN ('z' AS z)) AS p
        """,
        "SELECT * FROM (SELECT ABS(x), z FROM t) UNPIVOT (v FOR n IN (z)) AS p",
        # There is no `b` to rename.
        "SELECT * RENAME (b AS x) FROM (SELECT z FROM t) AS e",
        "SELECT * RENAME (b AS x) FROM (SELECT ABS(z) FROM t) AS e",
    ],
)
def test_name_of_polars_does_not_hide_outer_column(derived: str) -> None:
    frames = {"t": pl.DataFrame({"x": [3], "z": [1]}), "o": pl.DataFrame({"x": [3, 5]})}
    ctx = pl.SQLContext(frames, eager=True)
    query = f"SELECT x, (SELECT x FROM ({derived}) AS d) AS r FROM o ORDER BY x"
    assert ctx.execute(query).rows() == [(3, 3), (5, 5)]
    ctx.execute(
        f"DELETE FROM o WHERE EXISTS (SELECT 1 FROM ({derived}) AS d WHERE x = 3)"
    )
    assert ctx.execute("SELECT x FROM o").rows() == [(5,)]


@pytest.mark.parametrize(
    "derived",
    [
        "SELECT ABS(z), * ILIKE 'x' FROM t",
        "SELECT ABS(z), COLUMNS('x') FROM t",
        "SELECT * RENAME (z AS x) FROM (SELECT ABS(z) FROM (SELECT 3 AS z) AS f) AS e",
        """
        SELECT * FROM (SELECT ABS(z), x AS v, 'b' AS b FROM t)
        PIVOT (SUM(v) FOR b IN ('b' AS x)) AS p
        """,
        "SELECT * FROM (SELECT ABS(z), x AS v FROM t) UNPIVOT (x FOR n IN (v)) AS p",
    ],
)
def test_name_of_sql_hides_outer_column(derived: str) -> None:
    query = f"""
    WITH t(x, z) AS (VALUES (3, 1))
    SELECT (SELECT x FROM ({derived}) AS d) AS r FROM (VALUES (5)) AS o(x)
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(3,)]


@pytest.mark.parametrize(
    "name", ["__POLARS_OUTER", '"__POLARS_OUTER:"', '"__POLARS_FROM_0:a"']
)
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT {t}.x FROM a CROSS JOIN b AS {t}", 2),
        ("SELECT {t}.* FROM a CROSS JOIN b AS {t}", 2),
        ("SELECT {t}.k FROM (SELECT {{'k': 3}} AS {t}, 4 AS k) AS s", 3),
        (
            "SELECT (SELECT MAX(v) FROM i WHERE k = {t}.x) AS r FROM a CROSS JOIN b AS {t}",
            20,
        ),
        ("SELECT (SELECT MAX({t}.v) FROM i AS {t} WHERE {t}.k = a.x) AS r FROM a", 10),
        (
            "SELECT l.r FROM a CROSS JOIN b AS {t}, LATERAL (SELECT {t}.x + 1 AS r) AS l",
            3,
        ),
        (
            "SELECT (SELECT y FROM (SELECT {t}.x AS y) AS d) AS r FROM a CROSS JOIN b AS {t}",
            2,
        ),
        ("SELECT l.r FROM b AS {t}, LATERAL (SELECT 7 AS x, (SELECT x) AS r) AS l", 7),
    ],
)
def test_relation_with_internal_name(name: str, query: str, expected: int) -> None:
    ctx = pl.SQLContext(
        a=pl.DataFrame({"x": [1]}),
        b=pl.DataFrame({"x": [2]}),
        i=pl.DataFrame({"k": [1, 2], "v": [10, 20]}),
        eager=True,
    )
    assert ctx.execute(query.format(t=name)).rows() == [(expected,)]


@pytest.mark.parametrize("name", ["q", *(f"__POLARS_FROM_{i}:a" for i in range(3))])
def test_relation_with_name_like_an_internal_alias(name: str) -> None:
    ctx = pl.SQLContext(
        a=pl.DataFrame({"x": [1, 4]}),
        b=pl.DataFrame({"z": [3]}),
        c=pl.DataFrame({"x": [4]}),
        eager=True,
    )
    # The first subquery hides the relation `a` from its own names.
    hides_a = "EXISTS (SELECT 1 FROM b AS a WHERE x > 0)"
    for alias in [name, name.lower()]:
        reads_a = f'EXISTS (SELECT 1 FROM c AS "{alias}" WHERE a.x = 4)'
        assert ctx.execute(f"SELECT * FROM a WHERE {hides_a} AND {reads_a}").rows() == [
            (4,)
        ]
        assert ctx.execute(
            f'WITH "{alias}" AS (SELECT 4 AS x) SELECT * FROM a WHERE {hides_a} '
            f'AND EXISTS (SELECT 1 FROM "{alias}" WHERE a.x = 4)'
        ).rows() == [(4,)]
    df = ctx.execute(f'SELECT * FROM a JOIN c AS "{name}" ON a.x = "{name}".x')
    assert df.columns == ["x", f"x:{name}"]
    ctx.execute(f"DELETE FROM a WHERE {hides_a} AND {reads_a}")
    assert ctx.execute("SELECT x FROM a").rows() == [(1,)]


def test_rename_of_column_that_is_not_listed() -> None:
    # SQL gives the column of `z` no name, so the subquery reads `d.y`.
    query = """
        WITH RECURSIVE t(n) AS (
          SELECT 1
          UNION ALL
          SELECT (SELECT y FROM (SELECT y + 1 FROM (VALUES (7)) a(y)) z) + 1
          FROM (SELECT * RENAME (n AS y) FROM (SELECT COLUMNS(*) FROM t) u) d
          WHERE y < 2
        )
        SELECT * FROM t
    """
    assert pl.SQLContext().execute(query, eager=True).rows() == [(1,), (2,)]
