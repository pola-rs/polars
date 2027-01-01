from decimal import Decimal as D

import pytest

import polars as pl
from polars.exceptions import ColumnNotFoundError, SQLInterfaceError
from tests.unit.sql import assert_sql_matches


def _frames() -> dict[str, pl.DataFrame]:
    return {
        "t1": pl.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]}),
        "t2": pl.DataFrame({"g": [10, 10, 20], "w": [1, 2, 3]}),
    }


def test_equality_correlated_exists_still_works() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 WHERE EXISTS "
            "(SELECT 1 FROM t2 WHERE t2.g = t1.b) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2]},
    )
    # an equality correlation must still be lowered to a semi join, not routed
    # through the general (decorrelated flag column) EXISTS path
    with pl.SQLContext(frames=_frames()) as ctx:
        plan = ctx.execute(
            "SELECT a FROM t1 WHERE EXISTS (SELECT 1 FROM t2 WHERE t2.g = t1.b)"
        ).explain()
        assert "SEMI JOIN" in plan, plan


def test_equality_correlated_not_exists_still_works() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 WHERE NOT EXISTS "
            "(SELECT 1 FROM t2 WHERE t2.g = t1.b) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [3]},
    )
    # an equality correlation must still be lowered to an anti join, not
    # routed through the general (decorrelated flag column) EXISTS path
    with pl.SQLContext(frames=_frames()) as ctx:
        plan = ctx.execute(
            "SELECT a FROM t1 WHERE NOT EXISTS (SELECT 1 FROM t2 WHERE t2.g = t1.b)"
        ).explain()
        assert "ANTI JOIN" in plan, plan


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ("<", [2, 3]),
        ("<=", [1, 2, 3]),
        (">", [1, 2]),
        (">=", [1, 2, 3]),
        ("<>", [1, 2, 3]),
    ],
)
def test_exists_inequality_correlation(op: str, expected: list[int]) -> None:
    # Correlation through a self-referencing alias (`t1 AS x` vs outer `t1`).
    assert_sql_matches(
        frames=_frames(),
        query=(
            f"SELECT a FROM t1 WHERE EXISTS "
            f"(SELECT 1 FROM t1 AS x WHERE x.b {op} t1.b) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": expected},
    )


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ("<", [1]),
        ("<=", []),
        (">", [3]),
        (">=", []),
        ("<>", []),
    ],
)
def test_not_exists_inequality_correlation(op: str, expected: list[int]) -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            f"SELECT a FROM t1 WHERE NOT EXISTS "
            f"(SELECT 1 FROM t1 AS x WHERE x.b {op} t1.b) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": expected},
    )


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ("EXISTS (SELECT COUNT(*) FROM t2 WHERE FALSE)", [1, 2, 3]),
        ("NOT EXISTS (SELECT COUNT(*) FROM t2 WHERE FALSE)", []),
        ("EXISTS (SELECT MAX(w) + 1 FROM t2 WHERE w > 100)", [1, 2, 3]),
        ("EXISTS (SELECT COUNT(*) FROM t2 WHERE t2.g = t1.b)", [1, 2, 3]),
        ("a = 1 OR NOT EXISTS (SELECT COUNT(*) FROM t2 WHERE t2.g = t1.b)", [1]),
        ("EXISTS (SELECT COUNT(*) OVER () FROM t2 WHERE FALSE)", []),
        ("EXISTS (SELECT (SELECT COUNT(*) FROM t2) FROM t2 WHERE FALSE)", []),
        ("EXISTS (SELECT 1 FROM t2 WHERE FALSE ORDER BY COUNT(*))", [1, 2, 3]),
        (
            "EXISTS (SELECT COUNT(*) OVER win FROM t2 WHERE FALSE "
            "WINDOW win AS (ORDER BY SUM(g)))",
            [1, 2, 3],
        ),
    ],
)
def test_exists_over_aggregate(condition: str, expected: list[int]) -> None:
    assert_sql_matches(
        frames=_frames(),
        query=f"SELECT a FROM t1 WHERE {condition} ORDER BY a",
        compare_with="duckdb",
        expected={"a": expected},
    )


@pytest.mark.parametrize(
    "subquery",
    [
        # the aggregate reads only outer columns, so it belongs to the outer query
        "SELECT COUNT(t1.a) FROM t2 WHERE FALSE",
        "SELECT COUNT(*) FILTER (WHERE t1.a > 0) FROM t2 WHERE FALSE",
        "SELECT UNNEST(ARRAY_AGG(w)) FROM t2 WHERE FALSE",
    ],
)
def test_exists_over_aggregate_unsupported(subquery: str) -> None:
    with pytest.raises(SQLInterfaceError, match="EXISTS subquery is not currently"):
        pl.SQLContext(_frames()).execute(
            f"SELECT a, EXISTS ({subquery}) AS e FROM t1", eager=True
        )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT COUNT(*) AS n, EXISTS (SELECT 1 FROM t2 WHERE w > 2) AS e FROM t1",
        "SELECT COUNT(*) AS n, NOT EXISTS (SELECT 1 FROM t2 WHERE w > 5) AS e FROM t1",
        "SELECT COUNT(*) AS n, EXISTS (SELECT COUNT(*) FROM t2 WHERE FALSE) AS e FROM t1",
        "SELECT COUNT(*) AS n FROM t1 WHERE FALSE HAVING EXISTS (SELECT 1 FROM t2)",
        "SELECT COUNT(*) + CASE WHEN EXISTS (SELECT 1 FROM t2) THEN 1 END AS n FROM t1",
    ],
)
def test_uncorrelated_exists_in_aggregate_query(query: str) -> None:
    assert_sql_matches(frames=_frames(), query=query, compare_with="duckdb")


@pytest.mark.parametrize(
    "subquery",
    [
        "SELECT CAST('bad' AS INT) FROM t2",
        "SELECT w, w FROM t2",
    ],
)
def test_uncorrelated_exists_ignores_projection(subquery: str) -> None:
    res = pl.SQLContext(_frames()).execute(
        f"SELECT a, EXISTS ({subquery}) AS e FROM t1 ORDER BY a", eager=True
    )
    assert res["e"].to_list() == [True, True, True]


def test_uncorrelated_exists_simple_case_operand() -> None:
    res = pl.SQLContext(_frames()).execute(
        "SELECT CASE EXISTS (SELECT w, w FROM t2) WHEN TRUE THEN 1 WHEN FALSE THEN 0 "
        "END AS x FROM t1",
        eager=True,
    )
    assert res["x"].to_list() == [1, 1, 1]


@pytest.mark.parametrize("op", ["~~", "LIKE"])
def test_uncorrelated_exists_over_aggregate_in_like(op: str) -> None:
    res = pl.SQLContext(_frames()).execute(
        "SELECT CAST(EXISTS (SELECT 1 FROM t2 WHERE FALSE ORDER BY COUNT(*)) "
        f"AS VARCHAR) {op} 'true' AS x",
        eager=True,
    )
    assert res["x"].to_list() == [True]


@pytest.mark.parametrize(
    "where",
    ["(SELECT FALSE)", "g IN (SELECT g FROM t2)", "NOT EXISTS (SELECT 1 FROM t2)"],
)
def test_exists_over_aggregate_without_from(where: str) -> None:
    res = pl.SQLContext(_frames()).execute(
        f"SELECT EXISTS (SELECT COUNT(*) FROM t2 WHERE {where}) AS x", eager=True
    )
    assert res["x"].to_list() == [True]


def test_uncorrelated_exists_over_union() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 WHERE EXISTS "
            "(SELECT g FROM t2 WHERE FALSE UNION ALL SELECT g FROM t2) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2, 3]},
    )


def test_uncorrelated_exists_missing_column() -> None:
    with pytest.raises(ColumnNotFoundError, match="missing"):
        pl.SQLContext(_frames()).execute(
            "SELECT a FROM t1 WHERE EXISTS (SELECT 1 FROM t2 WHERE missing = 1)",
            eager=True,
        )


def test_correlated_exists_unqualified_outer_column() -> None:
    frames = {
        "l": pl.DataFrame({"k": [1, 2, 3]}),
        "r": pl.DataFrame({"v": [2, None]}),
    }
    assert_sql_matches(
        frames=frames,
        query="SELECT k, EXISTS (SELECT 1 FROM r WHERE v = k) AS e FROM l ORDER BY k",
        compare_with="duckdb",
        expected={"k": [1, 2, 3], "e": [False, True, False]},
    )


def test_exists_empty_inner_result() -> None:
    # No `x.b` value is ever both less than and greater than the same
    # `t1.b`, so EXISTS is false for every outer row.
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 WHERE EXISTS "
            "(SELECT 1 FROM t1 AS x WHERE x.b < t1.b AND x.b > t1.b) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": []},
    )


def test_not_exists_all_rows_match() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 WHERE NOT EXISTS "
            "(SELECT 1 FROM t1 AS x WHERE x.b < t1.b AND x.b > t1.b) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2, 3]},
    )


def test_exists_inequality_combined_with_other_where_conjunct() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 WHERE a > 1 AND EXISTS "
            "(SELECT 1 FROM t1 AS x WHERE x.b < t1.b) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [2, 3]},
    )


def test_exists_inequality_with_inner_local_filter() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 WHERE EXISTS "
            "(SELECT 1 FROM t2 WHERE t2.g < t1.b AND t2.w > 1) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [2, 3]},
    )


def test_not_exists_inequality_null_edge_case() -> None:
    # A NULL correlation column makes every comparison NULL (never true), so
    # the subquery matches zero rows and NOT EXISTS is true.
    frames = {"t3": pl.DataFrame({"a": [1, 2, 3], "b": [10, None, 30]})}
    assert_sql_matches(
        frames=frames,
        query=(
            "SELECT a FROM t3 WHERE NOT EXISTS "
            "(SELECT 1 FROM t3 AS x WHERE x.b < t3.b) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2]},
    )


# --- EXISTS in general expression position (OR / CASE / SELECT list) -------
#
# None of these shapes are a whole WHERE filter or a top-level AND-conjunct
# of it, so they can't be lowered to a semi/anti join or count-filter; they
# exercise the decorrelated boolean flag column path instead.


def test_exists_or_predicate() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 WHERE a = 99 "
            "OR EXISTS (SELECT 1 FROM t1 AS x WHERE x.b < t1.b) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [2, 3]},
    )


def test_not_exists_or_predicate() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 WHERE a = 99 "
            "OR NOT EXISTS (SELECT 1 FROM t1 AS x WHERE x.b < t1.b) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1]},
    )


def test_equality_correlated_exists_in_or_position() -> None:
    # An equality correlation, but not a top-level AND-conjunct, so this must
    # go through the general decorrelation path rather than the semi-join
    # fast path.
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 WHERE a = 99 "
            "OR EXISTS (SELECT 1 FROM t2 WHERE t2.g = t1.b) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2]},
    )


def test_exists_in_case_expression() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a, CASE WHEN EXISTS "
            "(SELECT 1 FROM t1 AS x WHERE x.b < t1.b) THEN 1 ELSE 0 END AS flag "
            "FROM t1 ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1, 2, 3], "flag": [0, 1, 1]},
    )


def test_exists_in_select_list() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a, EXISTS (SELECT 1 FROM t1 AS x WHERE x.b < t1.b) AS e "
            "FROM t1 ORDER BY a"
        ),
        compare_with=None,
        expected={"a": [1, 2, 3], "e": [False, True, True]},
    )


def test_not_exists_in_select_list() -> None:
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a, NOT EXISTS (SELECT 1 FROM t1 AS x WHERE x.b < t1.b) AS e "
            "FROM t1 ORDER BY a"
        ),
        compare_with=None,
        expected={"a": [1, 2, 3], "e": [True, False, False]},
    )


def test_uncorrelated_exists_in_expression_position() -> None:
    # Uncorrelated EXISTS is a constant boolean, broadcast onto every row.
    assert_sql_matches(
        frames=_frames(),
        query="SELECT a FROM t1 WHERE a = 1 OR EXISTS (SELECT 1 FROM t2) ORDER BY a",
        compare_with="duckdb",
        expected={"a": [1, 2, 3]},
    )
    assert_sql_matches(
        frames=_frames(),
        query=(
            "SELECT a FROM t1 WHERE a = 1 "
            "OR EXISTS (SELECT 1 FROM t2 WHERE g > 1000) ORDER BY a"
        ),
        compare_with="duckdb",
        expected={"a": [1]},
    )


@pytest.mark.slow
def test_decorrelated_exists_is_order_independent() -> None:
    # Needs several morsels and a joined outer frame: a smaller or unjoined
    # fixture has a stable row order and passes either way.
    n = 20_000
    fact = pl.DataFrame(
        {
            "ord": [i // 2 for i in range(n)],
            "wh": [(i % 2) if (i // 2) % 5 else 0 for i in range(n)],
            "dk": [i % 500 for i in range(n)],
            "ak": [i % 300 for i in range(n)],
            "v": [float(i % 97) for i in range(n)],
        }
    )
    dim_d = pl.DataFrame(
        {"dk": list(range(500)), "keep_d": [i % 2 == 0 for i in range(500)]}
    )
    dim_a = pl.DataFrame(
        {
            "ak": list(range(300)),
            "st": ["GA" if i % 3 == 0 else "XX" for i in range(300)],
        }
    )
    query = """
        SELECT count(DISTINCT ord) AS n_ord, sum(v) AS sv
        FROM fact, dim_d, dim_a
        WHERE fact.dk = dim_d.dk AND dim_d.keep_d = TRUE
          AND fact.ak = dim_a.ak AND dim_a.st = 'GA'
          AND EXISTS (SELECT 1 FROM fact AS f2
                      WHERE fact.ord = f2.ord AND fact.wh <> f2.wh)
        ORDER BY count(DISTINCT ord)
    """
    ctx = pl.SQLContext(fact=fact, dim_d=dim_d, dim_a=dim_a)
    expected = ctx.execute(query).collect(engine="in-memory").row(0)
    results = {ctx.execute(query).collect(engine="streaming").row(0) for _ in range(8)}
    assert results == {expected}


def test_exists_subquery_multi_relation_inner_from() -> None:
    frames = {
        "customer": pl.DataFrame({"c_customer_sk": [1, 2, 3]}),
        "store_sales": pl.DataFrame(
            {"ss_customer_sk": [1, 1, 2], "ss_sold_date_sk": [1, 2, 2]}
        ),
        "date_dim": pl.DataFrame({"d_date_sk": [1, 2], "d_year": [2000, 2001]}),
    }
    assert_sql_matches(
        frames=frames,
        query="""
            SELECT c_customer_sk FROM customer c
            WHERE EXISTS (
                SELECT * FROM store_sales, date_dim
                WHERE c.c_customer_sk = ss_customer_sk
                  AND ss_sold_date_sk = d_date_sk
                  AND d_year = 2001
            )
            ORDER BY c_customer_sk
        """,
        compare_with="duckdb",
    )


def test_exists_and_not_exists_multi_relation_inner_from() -> None:
    frames = {
        "customer": pl.DataFrame({"c_customer_sk": [1, 2, 3, 4]}),
        "store_sales": pl.DataFrame(
            {"ss_customer_sk": [1, 2], "ss_sold_date_sk": [2, 2]}
        ),
        "web_sales": pl.DataFrame({"ws_customer_sk": [2], "ws_sold_date_sk": [2]}),
        "date_dim": pl.DataFrame({"d_date_sk": [1, 2], "d_year": [2000, 2001]}),
    }
    assert_sql_matches(
        frames=frames,
        query="""
            SELECT c_customer_sk FROM customer c
            WHERE EXISTS (
                SELECT * FROM store_sales, date_dim
                WHERE c.c_customer_sk = ss_customer_sk
                  AND ss_sold_date_sk = d_date_sk AND d_year = 2001
            )
            AND NOT EXISTS (
                SELECT * FROM web_sales, date_dim
                WHERE c.c_customer_sk = ws_customer_sk
                  AND ws_sold_date_sk = d_date_sk AND d_year = 2001
            )
            ORDER BY c_customer_sk
        """,
        compare_with="duckdb",
    )


def _q16_frames() -> dict[str, pl.DataFrame]:
    # the TPC-DS q16 shape: outer predicates alongside a self-correlated
    # EXISTS whose correlation is not equality-only
    return {
        "sales": pl.DataFrame(
            {
                "order_no": [1, 1, 2, 2, 3, 4],
                "warehouse": [10, 20, 10, 10, 30, 40],
                "state": ["GA", "GA", "GA", "GA", "CA", "GA"],
                "cost": [5, 6, 7, 8, 9, 10],
            }
        ),
    }


_Q16_QUERY = """
    SELECT sum(cost) AS total FROM sales s1
    WHERE s1.state = 'GA'
      AND EXISTS (
          SELECT * FROM sales s2
          WHERE s1.order_no = s2.order_no
            AND s1.warehouse <> s2.warehouse
      )
"""


def test_exists_does_not_block_predicate_pushdown() -> None:
    # the outer predicate must be applied below the row index the EXISTS
    # introduces, or it never reaches the scan
    query = _Q16_QUERY.replace("<> s2.warehouse", "<> s2.warehouse + 0")
    with pl.SQLContext(frames=_q16_frames()) as ctx:
        plan = ctx.execute(query).explain()

    assert "ROW INDEX" in plan, plan
    assert plan.index("ROW INDEX") < plan.index('col("state") == "GA"'), plan

    # without a row index, it must be applied before the outer rows are cached
    with pl.SQLContext(frames=_q16_frames()) as ctx:
        plan = ctx.execute(_Q16_QUERY).explain()
    assert "ROW INDEX" not in plan, plan
    assert plan.index("CACHE") < plan.index('col("state") == "GA"'), plan


def test_exists_with_outer_predicates_matches_duckdb() -> None:
    assert_sql_matches(
        frames=_q16_frames(),
        query=_Q16_QUERY,
        compare_with="duckdb",
        expected={"total": [11]},
    )


def test_exists_outer_predicate_in_disjunction_not_split() -> None:
    # an OR is a single conjunct, so nothing may be applied early
    assert_sql_matches(
        frames=_q16_frames(),
        query="""
            SELECT sum(cost) AS total FROM sales s1
            WHERE (s1.state = 'CA' OR s1.warehouse = 40)
              AND EXISTS (
                  SELECT * FROM sales s2
                  WHERE s1.order_no = s2.order_no
                    AND s1.warehouse <> s2.warehouse
              )
        """,
        compare_with="duckdb",
    )


def test_exists_outer_predicate_with_nulls() -> None:
    # a NULL outer predicate is neither true nor false
    frames = {
        "sales": pl.DataFrame(
            {
                "order_no": [1, 1, 2, 2, 3],
                "warehouse": [10, 20, 10, 20, 30],
                "state": ["GA", None, "GA", "GA", None],
                "cost": [5, 6, 7, 8, 9],
            }
        ),
    }
    assert_sql_matches(
        frames=frames,
        query="""
            SELECT order_no, warehouse FROM sales s1
            WHERE s1.state = 'GA'
              AND EXISTS (
                  SELECT * FROM sales s2
                  WHERE s1.order_no = s2.order_no
                    AND s1.warehouse <> s2.warehouse
              )
            ORDER BY order_no, warehouse
        """,
        compare_with="duckdb",
    )


def test_delete_with_exists_and_outer_predicate() -> None:
    # DELETE negates the conjunction as a whole, so no conjunct may be applied
    # on its own
    with pl.SQLContext(frames=_q16_frames()) as ctx:
        remaining = ctx.execute(
            """
            DELETE FROM sales
            WHERE state = 'GA'
              AND EXISTS (
                  SELECT * FROM sales s2
                  WHERE sales.order_no = s2.order_no
                    AND sales.warehouse <> s2.warehouse
              )
            """
        ).collect()

    assert remaining.to_dict(as_series=False) == {
        "order_no": [2, 2, 3, 4],
        "warehouse": [10, 10, 30, 40],
        "state": ["GA", "GA", "CA", "GA"],
        "cost": [7, 8, 9, 10],
    }


def test_in_subquery_does_not_block_predicate_pushdown() -> None:
    # `IN (subquery)` reaches the same rewrite as EXISTS
    frames = {
        "sales": pl.DataFrame(
            {
                "cust": [1, 2, 3, 4],
                "state": ["GA", "GA", "CA", "GA"],
                "amt": [5, 6, 7, 8],
            }
        ),
        "returns": pl.DataFrame({"cust": [2, 3, 4]}),
    }
    query = """
        SELECT sum(amt) AS total FROM sales
        WHERE state = 'GA'
          AND cust IN (SELECT cust FROM returns)
    """
    assert_sql_matches(
        frames=frames,
        query=query,
        compare_with="duckdb",
        expected={"total": [14]},
    )


def _exists_frames() -> dict[str, pl.DataFrame]:
    return {
        "a": pl.DataFrame({"k": [1, 2, 3, 4, None], "v": [1, 6, 3, 9, 2]}),
        "b": pl.DataFrame({"k": [1, 1, 2, 3, None], "v": [1, 2, -1, 5, 7]}),
        "c": pl.DataFrame({"k": [1, 3], "v": [2, 5]}),
    }


@pytest.mark.parametrize(
    "query",
    [
        "SELECT k FROM a WHERE EXISTS "
        "(SELECT 1 FROM b WHERE b.k = a.k HAVING SUM(b.v) > 2)",
        "SELECT k FROM a WHERE NOT EXISTS "
        "(SELECT 1 FROM b WHERE b.k = a.k HAVING COUNT(*) > 1)",
        "SELECT k FROM a WHERE EXISTS "
        "(SELECT 1 FROM b WHERE b.k = a.k HAVING COUNT(*) = 0)",
        "SELECT k FROM a WHERE a.v > 5 OR EXISTS "
        "(SELECT 1 FROM b WHERE b.k = a.k AND b.v > 0 HAVING MAX(b.v) < 2)",
        "SELECT k, EXISTS (SELECT 1 FROM b WHERE b.k = a.k HAVING MAX(b.v) > 1) AS e FROM a",
    ],
)
def test_correlated_exists_having(query: str) -> None:
    assert_sql_matches(
        frames=_exists_frames(),
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT k FROM a WHERE EXISTS (SELECT 1 FROM b WHERE a.k IN (SELECT k FROM c))",
        "SELECT k FROM a WHERE NOT EXISTS "
        "(SELECT 1 FROM b WHERE b.k = a.k AND a.k IN (SELECT k FROM c))",
        "SELECT k FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.k = a.k "
        "AND b.k IN (SELECT k FROM c) AND a.v > (SELECT COUNT(*) FROM c))",
        "SELECT k FROM a WHERE EXISTS (SELECT 1 FROM b WHERE b.v > 0 "
        "AND (CASE WHEN a.k > 2 THEN NULL ELSE a.k END) IN (SELECT k FROM c))",
        "SELECT a.k, c.v FROM a LEFT JOIN c ON EXISTS "
        "(SELECT 1 FROM b WHERE c.v = (SELECT MAX(v) FROM b))",
        "SELECT k, EXISTS (SELECT 1 FROM b WHERE b.k = a.k "
        "AND a.v > (SELECT MIN(v) FROM c)) AS e FROM a",
        "SELECT k FROM a WHERE EXISTS (SELECT * RENAME (k AS v) FROM b "
        "WHERE b.k = a.k AND v > (SELECT MIN(v) FROM c))",
        # `v` is the inner alias, not the outer column
        "SELECT k FROM a WHERE EXISTS (SELECT b.k AS v FROM b WHERE b.k = a.k "
        "AND v > (SELECT MIN(v) FROM c))",
        # the nested subquery reads the inner `b.v`
        "SELECT k FROM a WHERE EXISTS "
        "(SELECT 1 FROM b WHERE a.k IN (SELECT c.k FROM c WHERE c.v = b.v))",
        # an aggregate without GROUP BY yields a row however WHERE filters
        "SELECT k FROM a WHERE EXISTS "
        "(SELECT COUNT(*) FROM b WHERE a.k IN (SELECT k FROM c))",
    ],
)
def test_exists_outer_subquery_conjunct(query: str) -> None:
    assert_sql_matches(
        frames=_exists_frames(),
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        # the projection may expand to no rows
        "SELECT k FROM a WHERE EXISTS "
        "(SELECT UNNEST(ARRAY_AGG(b.v)) FROM b WHERE b.k = a.k HAVING COUNT(*) > 0)",
    ],
)
def test_exists_outer_subquery_conjunct_unsupported(query: str) -> None:
    with pytest.raises(SQLInterfaceError, match="EXISTS subquery is not currently"):
        pl.SQLContext(_exists_frames()).execute(query, eager=True)


def test_exists_outer_conjunct_keeps_inner_row_number() -> None:
    frames = {"b": pl.DataFrame({"k": [1, 1, 1, 1]})}
    query = "SELECT EXISTS (SELECT 1 FROM b WHERE ROW_NUMBER() > {}) AS e"
    expected = pl.SQLContext(frames).execute(query.format("1"), eager=True)
    result = pl.SQLContext(frames).execute(query.format("(SELECT 1)"), eager=True)
    assert result.rows() == expected.rows() == [(True,)]


@pytest.mark.parametrize("op", ["<>", "<", "<=", ">", ">="])
@pytest.mark.parametrize("negated", [False, True])
@pytest.mark.parametrize("dtype", [pl.Int16, pl.Date, pl.Decimal(10, 2)])
def test_exists_with_one_comparison_reads_group_extremes(
    op: str, negated: bool, dtype: pl.DataType
) -> None:
    # Keys without inner rows, with one inner row, with equal and different values,
    # with only nulls and with null keys, each compared with lower, equal, higher and
    # null outer values.
    values = [None, 1, 2, 3, 4]
    outer = pl.DataFrame(
        {
            "id": range(40),
            "k": [k for k in [None, *range(7)] for _ in values],
            "v": values * 8,
        },
        schema_overrides={"v": pl.Int16},
    )
    inner = pl.DataFrame(
        {
            "k": [None, None, 0, 1, 1, 2, 2, 2, 3, 4, 4, 5, 5],
            "v": [1, 3, 2, 3, 3, 1, 4, 2, None, None, 2, None, None],
            "w": [1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1],
        },
        schema_overrides={"v": pl.Int16},
    )
    frames = {
        "o": outer.with_columns(pl.col("v").cast(dtype)),
        "i": inner.with_columns(pl.col("v").cast(dtype)),
    }
    exists = "NOT EXISTS" if negated else "EXISTS"
    for comparison in (f"i.v {op} o.v", f"o.v {op} i.v"):
        query = (
            f"SELECT id, k, v FROM o WHERE {exists} "
            f"(SELECT * FROM i WHERE i.k = o.k AND {comparison} AND i.w = 1) ORDER BY id"
        )
        assert_sql_matches(frames=frames, query=query, compare_with="duckdb")
        with pl.SQLContext(frames=frames) as ctx:
            plan = ctx.execute(query).explain()
        assert "ROW INDEX" not in plan, plan
        # The inner frame is smaller than the outer one.
        assert "SEMI JOIN" not in plan, plan


@pytest.mark.parametrize("negated", [False, True])
@pytest.mark.parametrize("n_keys", [50, 20_000])
def test_exists_with_one_comparison_keeps_outer_order(
    negated: bool, n_keys: int
) -> None:
    n = 20_000
    i = pl.int_range(n)
    frames = {
        "o": pl.select(id=i, k=(i * 7919) % n_keys, v=i % 3),
        "i": pl.select(k=(i * 31) % n_keys, v=pl.lit(1, pl.Int64)),
    }
    exists = "NOT EXISTS" if negated else "EXISTS"
    query = (
        f"SELECT id FROM o WHERE {exists} "
        "(SELECT * FROM i WHERE i.k = o.k AND i.v <> o.v)"
    )
    with pl.SQLContext(frames=frames) as ctx:
        lf = ctx.execute(query)
    expected = [v for v in range(n) if (v % 3 == 1) == negated]
    for engine in ("in-memory", "streaming"):
        assert lf.collect(engine=engine)["id"].to_list() == expected


def test_exists_comparing_floats_sees_nan() -> None:
    frames = {
        "o": pl.DataFrame({"id": [1, 2, 3], "k": [1, 1, 2], "v": [1.0, 2.0, 1.0]}),
        "i": pl.DataFrame({"k": [1, 1, 2], "v": [1.0, float("nan"), 1.0]}),
    }
    assert_sql_matches(
        frames=frames,
        query=(
            "SELECT id FROM o WHERE EXISTS "
            "(SELECT * FROM i WHERE i.k = o.k AND i.v > o.v) ORDER BY id"
        ),
        compare_with="duckdb",
        expected={"id": [1, 2]},
    )


@pytest.mark.parametrize(
    ("outer_keys", "inner_keys"),
    [
        # Casting the inner key to the scale of the outer one would overflow.
        (
            pl.Series([D("1"), D("2")], dtype=pl.Decimal(38, 4)),
            pl.Series([D("1"), D(10) ** 36], dtype=pl.Decimal(38, 0)),
        ),
        (
            pl.Series(["a", "b"], dtype=pl.Categorical),
            pl.Series(["a", "c"], dtype=pl.String),
        ),
        (pl.Series([1, 2], dtype=pl.Int64), pl.Series([1, 3], dtype=pl.UInt8)),
    ],
)
def test_exists_with_one_comparison_keys_of_different_types(
    outer_keys: pl.Series, inner_keys: pl.Series
) -> None:
    frames = {
        "o": pl.DataFrame({"id": [1, 2], "k": outer_keys, "v": [5, 5]}),
        "i": pl.DataFrame({"k": inner_keys, "v": [6, 6]}),
    }
    subquery = "(SELECT * FROM i WHERE i.k = o.k AND i.v <> o.v)"
    with pl.SQLContext(frames=frames) as ctx:
        found = ctx.execute(f"SELECT id FROM o WHERE EXISTS {subquery}", eager=True)
        missing = ctx.execute(
            f"SELECT id FROM o WHERE NOT EXISTS {subquery}", eager=True
        )
    assert found["id"].to_list() == [1]
    assert missing["id"].to_list() == [2]
