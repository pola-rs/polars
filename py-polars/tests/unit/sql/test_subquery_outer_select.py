from __future__ import annotations

from typing import Literal

import pytest

import polars as pl
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches


@pytest.fixture
def frames() -> dict[str, pl.DataFrame]:
    return {
        "t": pl.DataFrame(
            {"a": [1, 2, 3, None], "b": [1, 5, None, 2], "c": ["1", "x", "3", None]}
        ),
        "u": pl.DataFrame({"p": [10, 20, 20], "q": [1, 3, 4]}),
        "s": pl.DataFrame({"st": [{"a": 7}, {"a": 8}]}),
    }


@pytest.mark.parametrize(
    "query",
    [
        # IN and NOT IN over an empty and a non-empty subquery, NULL on either side.
        "SELECT a FROM t WHERE a IN (SELECT b FROM u WHERE p > 10)",
        "SELECT a FROM t WHERE a IN (SELECT b FROM u WHERE p > 100)",
        "SELECT a FROM t WHERE a NOT IN (SELECT b FROM u WHERE p > 10)",
        "SELECT a FROM t WHERE a NOT IN (SELECT b FROM u WHERE p > 100)",
        "SELECT a FROM t WHERE a IN (SELECT t.b FROM u WHERE p > 10)",
        "SELECT a FROM t AS x WHERE a IN (SELECT x.b - 4 FROM u)",
        "SELECT a, a IN (SELECT b FROM u) AS m, a NOT IN (SELECT b FROM u) AS n FROM t",
        "SELECT a, a IN (SELECT b FROM u WHERE FALSE) AS m FROM t",
        # The rows of the subquery decide only whether it is empty.
        "SELECT a FROM t WHERE a IN (SELECT DISTINCT b FROM u)",
        "SELECT a FROM t WHERE a IN (SELECT b FROM u GROUP BY q HAVING q > 3)",
        "SELECT a FROM t WHERE a IN (SELECT b FROM u ORDER BY q LIMIT 1 OFFSET 2)",
        "SELECT a FROM t WHERE a IN (SELECT b FROM u ORDER BY q LIMIT 1 OFFSET 3)",
        # A correlated WHERE in the subquery.
        "SELECT a FROM t WHERE a IN (SELECT b FROM u WHERE q = t.b)",
        "SELECT a FROM t WHERE a NOT IN (SELECT b FROM u WHERE q = t.b)",
        # Scalar subqueries over no row and one row.
        "SELECT a, (SELECT b FROM u WHERE p = 10) AS v FROM t",
        "SELECT a, (SELECT t.b + a FROM u WHERE p = 30) AS v FROM t",
        "SELECT a, (SELECT DISTINCT b FROM u WHERE p = 20) AS v FROM t",
        "SELECT a FROM t WHERE a = (SELECT b FROM u WHERE p = 10)",
        "SELECT a, (SELECT b FROM u WHERE q = t.a) AS v FROM t",
        # The item is not evaluated when the subquery has no rows.
        "SELECT a, a IN (SELECT CAST(t.c AS INT) FROM u WHERE FALSE) AS m FROM t",
        "SELECT a, a NOT IN (SELECT CAST(t.c AS INT) FROM u WHERE q = t.a) AS m FROM t",
        # Without FROM.
        "SELECT a, (SELECT t.b) AS v, a IN (SELECT t.b) AS m FROM t",
        # Other positions.
        "SELECT b, COUNT(*) AS n FROM t GROUP BY b HAVING b IN (SELECT b FROM u)",
        "SELECT t.a, u.q FROM t JOIN u ON t.a = u.q AND t.b IN (SELECT t.b FROM s)",
        "SELECT a FROM (SELECT a FROM t WHERE a IN (SELECT b FROM u)) AS d",
        # A column of the subquery's own relation shadows the outer one.
        "SELECT a FROM t WHERE a IN (SELECT q FROM u AS t)",
        "SELECT a FROM t WHERE a IN (SELECT a FROM t AS x WHERE x.a > 1)",
        # The alias is read by HAVING.
        "SELECT a FROM t WHERE b IN (SELECT t.b AS v FROM u HAVING v > 1)",
        # Without FROM, a clause can remove the only row.
        "SELECT b, (SELECT t.b WHERE FALSE) AS v FROM t",
        "SELECT b, b IN (SELECT t.b WHERE b IS NULL) AS v FROM t",
    ],
)
def test_subquery_outer_select_item(
    query: str, frames: dict[str, pl.DataFrame]
) -> None:
    assert_sql_matches(
        frames=frames, query=query, compare_with="duckdb", check_row_order=False
    )
    lf = pl.SQLContext(frames).execute(query)
    assert_frame_equal(
        lf.collect(engine="streaming"),
        lf.collect(engine="in-memory"),
        check_row_order=False,
    )


def test_subquery_struct_field_stays_inner(frames: dict[str, pl.DataFrame]) -> None:
    res = pl.SQLContext(frames).execute(
        "SELECT a FROM t WHERE a + 6 IN (SELECT st.a FROM s) ORDER BY a", eager=True
    )
    assert res["a"].to_list() == [1, 2]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_subquery_outer_select_item_multiple_rows(
    engine: Literal["in-memory", "streaming"], frames: dict[str, pl.DataFrame]
) -> None:
    with pytest.raises(Exception, match="single value"):
        pl.SQLContext(frames).execute(
            "SELECT a, (SELECT b FROM u WHERE p = 20) AS v FROM t"
        ).collect(engine=engine)


@pytest.mark.parametrize(
    "query",
    [
        # A grouping set null-extends the item.
        "SELECT a FROM t WHERE 99 IN (SELECT t.b FROM u GROUP BY ROLLUP(1))",
        # The item reads the subquery's columns through a selector.
        "SELECT (SELECT COLUMNS('^p$') + t.b FROM u LIMIT 1) AS v FROM t",
        # The item numbers the rows of the subquery.
        "SELECT b, (SELECT ROW_NUMBER() + t.b FROM u LIMIT 1) AS v FROM t",
        # The item depends on the grouping of the subquery.
        "SELECT b, (SELECT GROUPING(t.b) FROM u GROUP BY t.b) AS s FROM t GROUP BY b",
    ],
)
def test_subquery_outer_select_item_not_moved(
    query: str, frames: dict[str, pl.DataFrame]
) -> None:
    with pytest.raises(Exception):  # noqa: B017
        pl.SQLContext(frames).execute(query, eager=True)


@pytest.mark.parametrize(
    ("subquery", "expected"),
    [
        ("SELECT p + q FROM (SELECT ABS(x) AS p, 3 AS q) AS s", [4, 5, None]),
        ("SELECT s.p * 2 FROM (SELECT ABS(t.x) AS p) AS s", [2, 4, None]),
        (
            "SELECT p + p FROM (SELECT CASE WHEN x > 0 THEN 1 ELSE 0 END AS p)",
            [2, 0, 0],
        ),
        ("SELECT x FROM (SELECT x + 1 AS x) AS s", [2, -1, None]),
    ],
)
def test_one_row_derived_table_needs_no_join_31849(
    subquery: str, expected: list[int | None]
) -> None:
    t = pl.DataFrame({"x": [1, -2, None]})
    lf = pl.SQLContext(t=t).execute(f"SELECT x, ({subquery}) AS r FROM t")
    assert "JOIN" not in lf.explain()
    assert lf.collect().to_dict(as_series=False) == {"x": [1, -2, None], "r": expected}


@pytest.mark.parametrize(
    ("subquery", "expected"),
    [
        ("SELECT p FROM (SELECT ABS(x) AS p, 1 AS q) AS s WHERE p > q", [None, 2]),
        ("SELECT SUM(p) FROM (SELECT ABS(x) AS p) AS s", [1, 2]),
        ("SELECT p + (SELECT p) FROM (SELECT ABS(x) AS p) AS s", [2, 4]),
        ("SELECT p + q FROM (SELECT ABS(x) AS p) AS a, (SELECT 3 AS q) AS b", [4, 5]),
        ("SELECT p FROM (SELECT ABS(x) AS p LIMIT 0) AS s", [None, None]),
    ],
)
def test_one_row_derived_table_other_shapes_31849(
    subquery: str, expected: list[int | None]
) -> None:
    ctx = pl.SQLContext(t=pl.DataFrame({"x": [1, -2]}), eager=True)
    res = ctx.execute(f"SELECT ({subquery}) AS r FROM t")
    assert res["r"].to_list() == expected


@pytest.mark.parametrize(
    ("subquery", "expected"),
    [
        ("SELECT (p).x FROM (SELECT {'y': x, 'x': y} AS p) AS s", [10, 20]),
        ("SELECT {'a': p} FROM (SELECT ABS(x) AS p) AS s", [{"a": 1}, {"a": 2}]),
        ("SELECT MAP {'k': p} FROM (SELECT ABS(x) AS p) AS s", [{"k": 1}, {"k": 2}]),
        (
            "SELECT p FROM (SELECT LIST_TRANSFORM([1], lambda i: {'k': i + x}) AS p) s",
            [[{"k": 2}], [{"k": -1}]],
        ),
    ],
)
def test_one_row_derived_table_field_names_31849(
    subquery: str, expected: list[object]
) -> None:
    ctx = pl.SQLContext(t=pl.DataFrame({"x": [1, -2], "y": [10, 20]}), eager=True)
    res = ctx.execute(f"SELECT ({subquery}) AS r FROM t")
    assert res["r"].to_list() == expected
