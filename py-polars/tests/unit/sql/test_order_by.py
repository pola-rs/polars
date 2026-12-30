from __future__ import annotations

from pathlib import Path

import pytest

import polars as pl
from polars.exceptions import SQLInterfaceError, SQLSyntaxError
from polars.testing import assert_frame_equal
from tests.unit.sql.asserts import assert_sql_matches


@pytest.fixture
def foods_ipc_path() -> Path:
    return Path(__file__).parent.parent / "io" / "files" / "foods1.ipc"


def test_order_by_basic(foods_ipc_path: Path) -> None:
    foods = pl.scan_ipc(foods_ipc_path)

    order_by_distinct_res = foods.sql(
        """
        SELECT DISTINCT category
        FROM self
        ORDER BY category DESC
        """
    ).collect()
    assert order_by_distinct_res.to_dict(as_series=False) == {
        "category": ["vegetables", "seafood", "meat", "fruit"]
    }

    for category in ("category", "category AS cat"):
        category_col = category.split(" ")[-1]
        order_by_group_by_res = foods.sql(
            f"""
            SELECT {category}
            FROM self
            GROUP BY category
            ORDER BY {category_col} DESC
            """
        ).collect()
        assert order_by_group_by_res.to_dict(as_series=False) == {
            category_col: ["vegetables", "seafood", "meat", "fruit"]
        }

    order_by_constructed_group_by_res = foods.sql(
        """
        SELECT category, SUM(calories) as summed_calories
        FROM self
        GROUP BY category
        ORDER BY summed_calories DESC
        """
    ).collect()
    assert order_by_constructed_group_by_res.to_dict(as_series=False) == {
        "category": ["seafood", "meat", "fruit", "vegetables"],
        "summed_calories": [1250, 540, 410, 192],
    }

    order_by_unselected_res = foods.sql(
        """
        SELECT SUM(calories) as summed_calories
        FROM self
        GROUP BY category
        ORDER BY summed_calories DESC
        """
    ).collect()
    assert order_by_unselected_res.to_dict(as_series=False) == {
        "summed_calories": [1250, 540, 410, 192],
    }


def test_order_by_misc_selection() -> None:
    df = pl.DataFrame({"x": [None, 1, 2, 3], "y": [4, 2, None, 8]})

    # order by aliased col
    res = df.sql("SELECT x, y AS y2 FROM self ORDER BY y2")
    assert res.to_dict(as_series=False) == {"x": [1, None, 3, 2], "y2": [2, 4, 8, None]}

    res = df.sql("SELECT x, y AS y2 FROM self ORDER BY y2 DESC")
    assert res.to_dict(as_series=False) == {"x": [2, 3, None, 1], "y2": [None, 8, 4, 2]}

    # order by col found in wildcard
    res = df.sql("SELECT *, y AS y2 FROM self ORDER BY y")
    assert res.to_dict(as_series=False) == {
        "x": [1, None, 3, 2],
        "y": [2, 4, 8, None],
        "y2": [2, 4, 8, None],
    }
    res = df.sql("SELECT *, y AS y2 FROM self ORDER BY y NULLS FIRST")
    assert res.to_dict(as_series=False) == {
        "x": [2, 1, None, 3],
        "y": [None, 2, 4, 8],
        "y2": [None, 2, 4, 8],
    }

    # order by col found in qualified wildcard
    res = df.sql("SELECT self.* FROM self ORDER BY x NULLS FIRST")
    assert res.to_dict(as_series=False) == {"x": [None, 1, 2, 3], "y": [4, 2, None, 8]}

    res = df.sql("SELECT self.* FROM self ORDER BY y NULLS FIRST")
    assert res.to_dict(as_series=False) == {"x": [2, 1, None, 3], "y": [None, 2, 4, 8]}

    # order by col excluded from wildcard
    res = df.sql("SELECT * EXCLUDE y FROM self ORDER BY y")
    assert res.to_dict(as_series=False) == {"x": [1, None, 3, 2]}

    res = df.sql("SELECT * EXCLUDE y FROM self ORDER BY y NULLS FIRST")
    assert res.to_dict(as_series=False) == {"x": [2, 1, None, 3]}

    # order by col excluded from qualified wildcard
    res = df.sql("SELECT self.* EXCLUDE y FROM self ORDER BY y")
    assert res.to_dict(as_series=False) == {"x": [1, None, 3, 2]}

    # order by expression
    res = df.sql("SELECT (x % y) AS xmy FROM self ORDER BY -(x % y)")
    assert res.to_dict(as_series=False) == {"xmy": [3, 1, None, None]}

    res = df.sql("SELECT (x % y) AS xmy FROM self ORDER BY x % y NULLS FIRST")
    assert res.to_dict(as_series=False) == {"xmy": [None, None, 1, 3]}

    # confirm that 'order by all' syntax prioritises cols
    df = pl.DataFrame({"SOME": [0, 1], "ALL": [1, 0]})
    res = df.sql("SELECT * FROM self ORDER BY ALL")
    assert res.to_dict(as_series=False) == {"SOME": [1, 0], "ALL": [0, 1]}

    res = df.sql("SELECT * FROM self ORDER BY ALL DESC")
    assert res.to_dict(as_series=False) == {"SOME": [0, 1], "ALL": [1, 0]}


def test_order_by_misc_16579() -> None:
    res = pl.DataFrame(
        {
            "x": ["apple", "orange"],
            "y": ["sheep", "alligator"],
            "z": ["hello", "world"],
        }
    ).sql(
        """
        SELECT z, y, x
        FROM self ORDER BY y DESC
        """
    )
    assert res.columns == ["z", "y", "x"]
    assert res.to_dict(as_series=False) == {
        "z": ["hello", "world"],
        "y": ["sheep", "alligator"],
        "x": ["apple", "orange"],
    }


def test_order_by_multi_nulls_first_last() -> None:
    df = pl.DataFrame({"x": [None, 1, None, 3], "y": [3, 2, None, 1]})
    # ┌──────┬──────┐
    # │ x    ┆ y    │
    # │ ---  ┆ ---  │
    # │ i64  ┆ i64  │
    # ╞══════╪══════╡
    # │ null ┆ 3    │
    # │ 1    ┆ 2    │
    # │ null ┆ null │
    # │ 3    ┆ 1    │
    # └──────┴──────┘

    res1 = df.sql("SELECT * FROM self ORDER BY x, y")
    res2 = df.sql("SELECT * FROM self ORDER BY ALL")
    for res in (res1, res2):
        assert res.to_dict(as_series=False) == {
            "x": [1, 3, None, None],
            "y": [2, 1, 3, None],
        }

    res = df.sql("SELECT * FROM self ORDER BY x NULLS FIRST, y")
    assert res.to_dict(as_series=False) == {
        "x": [None, None, 1, 3],
        "y": [3, None, 2, 1],
    }

    res = df.sql("SELECT * FROM self ORDER BY x, y NULLS FIRST")
    assert res.to_dict(as_series=False) == {
        "x": [1, 3, None, None],
        "y": [2, 1, None, 3],
    }

    res1 = df.sql("SELECT * FROM self ORDER BY x NULLS FIRST, y NULLS FIRST")
    res2 = df.sql("SELECT * FROM self ORDER BY All NULLS FIRST")
    for res in (res1, res2):
        assert res.to_dict(as_series=False) == {
            "x": [None, None, 1, 3],
            "y": [None, 3, 2, 1],
        }

    res1 = df.sql("SELECT * FROM self ORDER BY x DESC NULLS FIRST, y DESC NULLS FIRST")
    res2 = df.sql("SELECT * FROM self ORDER BY all DESC NULLS FIRST")
    for res in (res1, res2):
        assert res.to_dict(as_series=False) == {
            "x": [None, None, 3, 1],
            "y": [None, 3, 1, 2],
        }

    res = df.sql("SELECT * FROM self ORDER BY x DESC NULLS FIRST, y DESC NULLS LAST")
    assert res.to_dict(as_series=False) == {
        "x": [None, None, 3, 1],
        "y": [3, None, 1, 2],
    }

    res = df.sql("SELECT * FROM self ORDER BY y DESC NULLS FIRST, x NULLS LAST")
    assert res.to_dict(as_series=False) == {
        "x": [None, None, 1, 3],
        "y": [None, 3, 2, 1],
    }


def test_order_by_ordinal() -> None:
    df = pl.DataFrame({"x": [None, 1, None, 3], "y": [3, 2, None, 1]})

    res = df.sql("SELECT * FROM self ORDER BY 1, 2")
    assert res.to_dict(as_series=False) == {
        "x": [1, 3, None, None],
        "y": [2, 1, 3, None],
    }

    res = df.sql("SELECT * FROM self ORDER BY 1 DESC, 2")
    assert res.to_dict(as_series=False) == {
        "x": [None, None, 3, 1],
        "y": [3, None, 1, 2],
    }

    res = df.sql("SELECT * FROM self ORDER BY 1 DESC NULLS LAST, 2 ASC")
    assert res.to_dict(as_series=False) == {
        "x": [3, 1, None, None],
        "y": [1, 2, 3, None],
    }

    res = df.sql("SELECT * FROM self ORDER BY 1 DESC NULLS LAST, 2 ASC NULLS FIRST")
    assert res.to_dict(as_series=False) == {
        "x": [3, 1, None, None],
        "y": [1, 2, None, 3],
    }

    res = df.sql("SELECT * FROM self ORDER BY 1 DESC, 2 DESC NULLS FIRST")
    assert res.to_dict(as_series=False) == {
        "x": [None, None, 3, 1],
        "y": [None, 3, 1, 2],
    }


def test_order_by_errors() -> None:
    df = pl.DataFrame({"a": ["w", "x", "y", "z"], "b": [1, 2, 3, 4]})

    with pytest.raises(
        SQLInterfaceError,
        match="ORDER BY ordinal value must refer to a valid column; found 99",
    ):
        df.sql("SELECT * FROM self ORDER BY 99")

    with pytest.raises(
        SQLSyntaxError,
        match="negative ordinal values are invalid for ORDER BY; found -1",
    ):
        df.sql("SELECT * FROM self ORDER BY -1")

    with pytest.raises(
        SQLInterfaceError,
        match="ORDER BY ordinal value must refer to a valid column; found 0",
    ):
        df.sql("SELECT * FROM self ORDER BY 0")

    with pytest.raises(
        SQLSyntaxError,
        match=r"ORDER BY ordinal value must be a positive integer; found 2\.5",
    ):
        df.sql("SELECT * FROM self ORDER BY 2.5")


def test_order_by_parenthesized_ordinal() -> None:
    df = pl.DataFrame({"a": ["w", "x", "y", "z"], "b": [3, 1, 4, 2]})
    for query in (
        "SELECT * FROM self ORDER BY (2)",
        "SELECT * FROM self ORDER BY ((2)) DESC",
    ):
        assert_sql_matches(df, query=query, compare_with=["duckdb", "sqlite"])
    # a parameter is a value, as in PostgreSQL
    res = df.sql("SELECT * FROM self ORDER BY ($1), b", params=[2])
    assert res["b"].to_list() == [1, 2, 3, 4]


@pytest.mark.parametrize(
    "query",
    [
        # basic aliasing: ORDER BY original column name after aliasing
        "SELECT a b FROM self GROUP BY a ORDER BY a",
        "SELECT a AS b FROM self GROUP BY a ORDER BY a",
        # table-qualified aliasing
        "SELECT self.a b FROM self GROUP BY self.a ORDER BY self.a",
        "SELECT self.a AS b FROM self GROUP BY self.a ORDER BY self.a",
        # mixed qualified/unqualified
        "SELECT a b FROM self GROUP BY a ORDER BY self.a",
        "SELECT self.a b FROM self GROUP BY a ORDER BY a",
        # ORDER BY alias name (should still work)
        "SELECT a b FROM self GROUP BY a ORDER BY b",
        "SELECT a AS b FROM self GROUP BY a ORDER BY b",
    ],
)
def test_order_by_aliased_group_key(query: str) -> None:
    """Test ORDER BY with original column name when aliased in SELECT."""
    df = pl.DataFrame({"a": [3, 1, 2], "b": [30, 10, 20]})
    assert_sql_matches(df, query=query, compare_with="sqlite")


@pytest.mark.parametrize(
    "query",
    [
        # cross-aliasing: columns swap names
        "SELECT a AS b, b AS a FROM self GROUP BY a, b ORDER BY self.a",
        "SELECT a AS b, b AS a FROM self GROUP BY a, b ORDER BY self.b",
        # cross-aliasing with expressions
        "SELECT a AS b, -b AS a FROM self GROUP BY a, b ORDER BY self.a",
        "SELECT a AS b, -b AS a FROM self GROUP BY a, b ORDER BY self.b",
        # cross-aliasing with aggregate
        "SELECT a AS b, SUM(b) AS a FROM self GROUP BY a ORDER BY self.a",
        "SELECT a AS b, SUM(b) AS a FROM self GROUP BY a ORDER BY self.b",
    ],
)
def test_order_by_cross_aliased_columns(query: str) -> None:
    """Test ORDER BY with cross-aliasing where columns swap names."""
    df = pl.DataFrame({"a": [3, 1, 2], "b": [30, 10, 20]})
    assert_sql_matches(df, query=query, compare_with="sqlite")


@pytest.mark.parametrize(
    "query",
    [
        # multiple columns with various aliasing patterns
        "SELECT a x, b y, a + b z FROM self GROUP BY a, b ORDER BY a",
        "SELECT a x, b y, a + b z FROM self GROUP BY a, b ORDER BY self.a",
        "SELECT a x, b y, a + b z FROM self GROUP BY a, b ORDER BY b DESC",
        "SELECT a x, b y, a + b z FROM self GROUP BY a, b ORDER BY self.b DESC",
        # ORDER BY referencing original columns
        "SELECT a x, b y FROM self GROUP BY a, b ORDER BY a + b",
        "SELECT a x, b y FROM self GROUP BY a, b ORDER BY self.a + self.b",
        # ORDER BY with ordinal
        "SELECT a x, b y FROM self GROUP BY a, b ORDER BY 1",
        "SELECT a x, b y FROM self GROUP BY a, b ORDER BY 2 DESC",
    ],
)
def test_order_by_multi_column_aliasing(query: str) -> None:
    """Test ORDER BY with multiple aliased columns and expressions."""
    df = pl.DataFrame({"a": [3, 1, 2, 4], "b": [30, 10, 20, 15]})
    assert_sql_matches(df, query=query, compare_with="sqlite")


@pytest.mark.parametrize(
    "query",
    [
        # aggregate with aliased group key
        "SELECT a grp, SUM(b) total FROM self GROUP BY a ORDER BY a",
        "SELECT a grp, SUM(b) total FROM self GROUP BY a ORDER BY self.a",
        "SELECT a grp, SUM(b) total FROM self GROUP BY a ORDER BY grp",
        "SELECT a grp, SUM(b) total FROM self GROUP BY a ORDER BY total DESC",
        # multiple aggregates
        "SELECT a grp, SUM(b) s, AVG(b) avg FROM self GROUP BY a ORDER BY a",
        "SELECT a grp, SUM(b) s, AVG(b) avg FROM self GROUP BY a ORDER BY self.a DESC",
    ],
)
def test_order_by_aggregate_with_aliased_key(query: str) -> None:
    """Test ORDER BY with aggregates and aliased group keys."""
    df = pl.DataFrame({"a": [1, 1, 2, 2, 3], "b": [10, 20, 30, 40, 50]})
    assert_sql_matches(df, query=query, compare_with="sqlite")


def test_order_by_scalar_subquery() -> None:
    # Ordering by a constant is a no-op, so the trailing key decides the order; the
    # point is that the subquery resolves at all and leaves no placeholder column.
    frames = {
        "t1": pl.DataFrame({"k": [1, 2, 3]}),
        "t2": pl.DataFrame({"k": [1, 1, 2], "w": [5, 7, 9]}),
    }
    assert_sql_matches(
        frames=frames,
        query="SELECT k FROM t1 ORDER BY (SELECT MIN(k) FROM t2), k DESC",
        compare_with="duckdb",
        expected={"k": [3, 2, 1]},
    )


def test_order_by_correlated_subquery() -> None:
    # Per-row sort keys are 12, 9 and NULL, so DESC NULLS LAST gives k = 1, 2, 3.
    # An unlowered correlated subquery would sort by a single constant instead.
    frames = {
        "t1": pl.DataFrame({"k": [1, 2, 3]}),
        "t2": pl.DataFrame({"k": [1, 1, 2], "w": [5, 7, 9]}),
    }
    assert_sql_matches(
        frames=frames,
        query=(
            "SELECT k FROM t1 "
            "ORDER BY (SELECT SUM(w) FROM t2 WHERE t2.k = t1.k) DESC NULLS LAST"
        ),
        compare_with="duckdb",
        expected={"k": [1, 2, 3]},
    )


def test_order_by_subquery_over_set_operation() -> None:
    # Not compared against a reference engine: standard SQL only lets an ORDER BY
    # after a set operation name output columns, and DuckDB rejects the query
    # ("add the expression to every SELECT, or move the UNION into a FROM clause").
    # Polars is more permissive here; rewriting the query to satisfy DuckDB would
    # move the ORDER BY onto an outer SELECT and stop exercising the set-op path.
    frames = {
        "t1": pl.DataFrame({"k": [1, 2, 3]}),
        "t2": pl.DataFrame({"k": [1, 1, 2]}),
    }
    res = pl.SQLContext(frames=frames, eager=True).execute(
        "SELECT k FROM t1 UNION ALL SELECT k FROM t2 ORDER BY (SELECT MIN(k) FROM t2), k"
    )
    assert res.columns == ["k"]
    assert res["k"].to_list() == [1, 1, 1, 2, 2, 3]


def test_order_by_restated_aggregate() -> None:
    frames = {"t": pl.DataFrame({"g": ["a", "a", "b", "c"], "x": [1, 2, 9, 5]})}
    assert_sql_matches(
        frames=frames,
        query="SELECT g, SUM(x) AS sx FROM t GROUP BY g ORDER BY SUM(x) DESC",
        compare_with="duckdb",
        expected={"g": ["b", "c", "a"], "sx": [9, 5, 3]},
    )


def test_order_by_aggregate_not_selected() -> None:
    frames = {
        "t": pl.DataFrame(
            {"g": ["a", "a", "b", "c"], "x": [1, 2, 9, 5], "y": [4, 4, 1, 7]}
        )
    }
    assert_sql_matches(
        frames=frames,
        query="SELECT g, SUM(x) AS sx FROM t GROUP BY g ORDER BY SUM(y) DESC, g",
        compare_with="duckdb",
        expected={"g": ["a", "c", "b"], "sx": [3, 5, 9]},
    )


def test_order_by_count_star() -> None:
    frames = {"t": pl.DataFrame({"g": ["a", "a", "b", "c", "c", "c"]})}
    assert_sql_matches(
        frames=frames,
        query="SELECT g FROM t GROUP BY g ORDER BY COUNT(*) DESC, g",
        compare_with="duckdb",
        expected={"g": ["c", "a", "b"]},
    )


def test_order_by_aggregate_expression() -> None:
    frames = {"t": pl.DataFrame({"g": ["a", "a", "b", "c"], "x": [1, 2, 9, 5]})}
    assert_sql_matches(
        frames=frames,
        query=(
            "SELECT g, MAX(x) AS mx FROM t GROUP BY g ORDER BY MIN(x) * -1, AVG(x) DESC"
        ),
        compare_with="duckdb",
        expected={"g": ["b", "c", "a"], "mx": [9, 5, 2]},
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("VALUES (3, 'c'), (1, 'a'), (2, 'b') ORDER BY 1", [1, 2, 3]),
        ("VALUES (3, 'c'), (1, 'a'), (2, 'b') ORDER BY column_1 DESC", [3, 2, 1]),
        ("VALUES (3, 'c'), (1, 'a'), (2, 'b') ORDER BY 1 LIMIT 2 OFFSET 1", [2, 3]),
    ],
)
def test_order_by_values(query: str, expected: list[int]) -> None:
    res = pl.SQLContext().execute(query, eager=True)
    assert res["column_0"].to_list() == expected


@pytest.mark.parametrize(
    "agg",
    [
        "QUANTILE_CONT(x, 0.5)",
        "PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY x)",
        "CORR(x, y)",
        "COVAR_SAMP(x, y)",
        "MAX_BY(s, x)",
        "APPROX_COUNT_DISTINCT(x)",
        "COALESCE(CORR(x, y), 0) * 2",
    ],
)
@pytest.mark.parametrize(
    ("select", "order_by", "offset"),
    [
        ("{agg} AS a", "1", 0),
        ("COUNT(*) AS n, {agg} AS a", "n DESC", 0),
        ("{agg} AS a", "x DESC", 0),
        ("{agg} AS a", "1", 1),
    ],
)
@pytest.mark.parametrize("empty", [False, True])
def test_order_by_ungrouped_aggregate_29118(
    agg: str, select: str, order_by: str, offset: int, empty: bool
) -> None:
    df = pl.DataFrame(
        {"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 1.0, 4.0, 3.0], "s": list("abcd")}
    )
    if empty:
        df = df.clear()
    query = f"SELECT {select.format(agg=agg)} FROM self"
    expected = df.sql(query)
    assert expected.height == 1
    assert_frame_equal(
        df.sql(f"{query} ORDER BY {order_by} OFFSET {offset}"), expected.slice(offset)
    )


def test_order_by_ungrouped_aggregate_in_scalar_subquery_29118() -> None:
    frames = {"t": pl.DataFrame({"k": [1, 2, 3, 4], "x": [1.0, 2.0, 3.0, 4.0]})}
    assert_sql_matches(
        frames=frames,
        query=(
            "SELECT k FROM t "
            "WHERE k > (SELECT QUANTILE_CONT(x, 0.5) FROM t ORDER BY 1) ORDER BY k"
        ),
        compare_with="duckdb",
        expected={"k": [3, 4]},
    )


@pytest.mark.parametrize("empty", [False, True])
def test_first_of_scalar_subquery_is_one_row(empty: bool) -> None:
    f = pl.DataFrame({"x": [1, 2, 3]})
    frames = {"f": f.clear() if empty else f, "t2": pl.DataFrame({"k": [5, 7]})}
    assert_sql_matches(
        frames=frames,
        query="SELECT FIRST((SELECT MAX(k) FROM t2)) AS a FROM f",
        compare_with="duckdb",
        expected={"a": [None if empty else 7]},
    )


@pytest.mark.parametrize("agg", ["QUANTILE_CONT(v, 0.5)", "MEDIAN(v)"])
@pytest.mark.parametrize(
    ("other", "select"),
    [
        ("v_right", "{agg} AS v, COUNT(*) AS n"),
        ("__PL_INDEX", "{agg} AS v, COUNT(*) AS n"),
        (None, "{agg} AS v, COUNT(*) AS v_right"),
        (None, "{agg} AS __PL_INDEX, COUNT(*) AS n"),
    ],
)
def test_order_by_ungrouped_aggregate_helper_name_collision(
    agg: str, other: str | None, select: str
) -> None:
    df = pl.DataFrame({"v": [1.0, 2.0, 3.0, 4.0]})
    if other is not None:
        df = df.with_columns(pl.lit(0).alias(other))
    query = f"SELECT {select.format(agg=agg)} FROM self"
    expected = df.sql(query)
    assert expected.height == 1
    assert_frame_equal(df.sql(f"{query} ORDER BY 1"), expected)


def test_order_by_ungrouped_aggregate_default_helper_names() -> None:
    # Without a collision the default helper names are kept.
    df = pl.DataFrame({"v": [3, 1, 2], "w": [10, 30, 20]})
    query = "SELECT UNNEST(ARRAY_AGG(w)) AS v FROM self"
    assert df.sql(f"{query} ORDER BY v_right")["v"].to_list() == [30, 20, 10]
    assert df.sql(f"{query} ORDER BY __PL_INDEX DESC")["v"].to_list() == [20, 30, 10]


@pytest.fixture
def frames_31452() -> dict[str, pl.DataFrame]:
    return {
        "t": pl.DataFrame(
            {"a": [10, 20, 30, 40], "b": [1, 2, 3, 4], "c": [4, 3, 2, 1]}
        ),
        "u": pl.DataFrame({"b": [1, 2, 3, 4], "d": [7, 5, 9, 6]}),
    }


@pytest.mark.parametrize(
    "query",
    [
        "SELECT t.a, -t.b AS b FROM t ORDER BY t.b DESC LIMIT 2",
        "SELECT t.a AS x, t.c AS a FROM t ORDER BY t.a LIMIT 2",
        "SELECT t.b AS c, t.c AS b FROM t ORDER BY t.b DESC LIMIT 2",
        "SELECT t.a, -t.b AS b FROM t ORDER BY -t.b, t.a",
        "SELECT t.a, -t.b AS b FROM t ORDER BY CASE WHEN t.b > 2 THEN 0 ELSE 1 END, t.a",
        "SELECT t.a, -t.b AS b FROM t ORDER BY ROW_NUMBER() OVER (ORDER BY t.b DESC)",
        "SELECT t.a, -t.b AS b FROM t "
        "ORDER BY (SELECT MAX(u.d) FROM u WHERE u.b = t.b) DESC, t.a",
        "SELECT t.a, -t.b AS b FROM t "
        "ORDER BY EXISTS (SELECT 1 FROM u WHERE u.b = t.b AND u.d > 6), t.a",
        "SELECT t.a, -t.b AS b FROM t "
        "ORDER BY t.b IN (SELECT u.b FROM u WHERE u.d > 6), t.a",
        "SELECT x.a, -x.b AS b FROM t AS x ORDER BY x.b DESC LIMIT 2",
        "SELECT b.a, -b.b AS b FROM t AS b ORDER BY b.b DESC LIMIT 2",
        "SELECT t1.a, -t2.b AS b FROM t AS t1 JOIN t AS t2 ON t1.a = t2.a "
        "ORDER BY t1.b DESC LIMIT 2",
        "SELECT t.a, -u.d AS d FROM t JOIN u ON t.b = u.b ORDER BY u.d LIMIT 2",
        "SELECT t.a, -t.b AS b FROM t GROUP BY t.a, t.b ORDER BY t.b + 0 DESC LIMIT 2",
    ],
)
def test_order_by_qualified_column_shadowed_by_alias_31452(
    frames_31452: dict[str, pl.DataFrame], query: str
) -> None:
    # A qualified name reads the input column, not a SELECT output of that name.
    assert_sql_matches(
        frames_31452,
        query=query,
        compare_with=["duckdb", "sqlite"],
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * REPLACE (-b AS b) FROM t ORDER BY t.b DESC LIMIT 2",
        "SELECT * RENAME (a AS c, c AS a) FROM t ORDER BY t.a LIMIT 2",
    ],
)
def test_order_by_qualified_column_select_modifiers_31452(
    frames_31452: dict[str, pl.DataFrame], query: str
) -> None:
    assert_sql_matches(
        frames_31452,
        query=query,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT t.a, t.b AS s FROM t ORDER BY t.s.x DESC LIMIT 2", [10, 20]),
        ("SELECT t.a, t.b AS s FROM t ORDER BY s.x DESC LIMIT 2", [10, 20]),
    ],
)
def test_order_by_qualified_struct_field_31452(query: str, expected: list[int]) -> None:
    t = pl.DataFrame(
        {"a": [10, 20, 30], "b": [3, 2, 1], "s": [{"x": 9}, {"x": 8}, {"x": 7}]}
    )
    assert_sql_matches(
        {"t": t},
        query=query,
        compare_with="duckdb",
        expected={"a": expected, "s": [3, 2]},
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        # bare names and ordinals still read the SELECT outputs
        "SELECT t.a, -t.b AS b FROM t ORDER BY b, t.a",
        "SELECT t.a, -t.b AS b FROM t ORDER BY 2 DESC",
        "SELECT t.a AS b, t.b AS a FROM t ORDER BY a DESC, b",
        "SELECT t.a, -t.b AS b FROM t GROUP BY t.a, t.b ORDER BY b DESC",
        "SELECT SUM(t.a) AS c FROM t GROUP BY t.c ORDER BY t.c DESC",
        # a relation qualifier that is also an output's name
        "SELECT b.a, u.b FROM t AS b JOIN u ON b.b = u.b ORDER BY b.c + 0, b.a",
        # a hidden output's name taken by another output
        'SELECT -t.b AS b, t.a AS "__POLARS_OUTPUT_0" FROM t ORDER BY b',
        # names only the SELECT list has
        "SELECT t.a, -t.b AS x FROM t ORDER BY x + 0, t.a",
        "SELECT t.a, -t.b AS x FROM t ORDER BY (SELECT MAX(u.d) FROM u WHERE u.b = -x)",
        # an inner column wins over the outer output
        "SELECT t.a, -t.b AS b FROM t ORDER BY (SELECT MAX(b) FROM u), t.a",
    ],
)
def test_order_by_output_names_unchanged_31452(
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
        "SELECT *, a + b AS c FROM t ORDER BY a",
        'SELECT t.a, u.b AS "b:u" FROM t JOIN u ON t.a = u.d ORDER BY u.b',
    ],
)
def test_order_by_plan_without_shadowing_outputs_31452(query: str) -> None:
    # Outputs that shadow no input column keep their names in the plan.
    frames = {
        "t": pl.LazyFrame({"a": [2, 1], "b": [3, 4]}),
        "u": pl.LazyFrame({"b": [5, 6], "d": [1, 2]}),
    }
    plan = pl.SQLContext(frames).execute(query).explain(optimized=False)
    assert "__POLARS_OUTPUT" not in plan


@pytest.mark.parametrize(
    "query",
    [
        # only the whole ORDER BY item (also in parentheses) reads the output
        "SELECT t.a, -t.b AS b FROM t ORDER BY (b), t.a",
        "SELECT t.a, -t.b AS b FROM t ORDER BY ((b)) DESC, t.a",
        "SELECT t.a, -t.b AS b FROM t ORDER BY b + 0 DESC, t.a",
        "SELECT t.a, -t.b AS b FROM t ORDER BY -b, t.a",
        "SELECT t.a, -t.c AS c FROM t "
        "ORDER BY (SELECT MAX(u.d) FROM u WHERE u.b = c) DESC, t.a",
        "SELECT t.a, CAST(t.b AS VARCHAR) AS b FROM t ORDER BY b + 0 DESC",
        "SELECT -t.b AS b FROM t GROUP BY t.b ORDER BY b + 0 DESC",
    ],
)
def test_order_by_output_name_inside_expression_31452(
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
        "SELECT t.a, u.b FROM t JOIN u ON t.a = u.d ORDER BY -b",
        "SELECT t.a, u.s FROM t JOIN u ON t.a = u.d ORDER BY s.x",
        "SELECT t.a, u.b FROM t JOIN u ON t.a = u.d "
        "WINDOW w AS (ORDER BY b) ORDER BY ROW_NUMBER() OVER w",
        "SELECT t.a, -t.b AS b FROM t JOIN u ON t.a = u.d "
        "GROUP BY t.a, t.b ORDER BY b + SUM(t.a)",
        "SELECT t.a, -t.b AS b FROM t JOIN u ON t.a = u.d "
        "GROUP BY t.a, t.b ORDER BY ROW_NUMBER() OVER (ORDER BY b)",
        "SELECT t.a, u.b FROM t JOIN u ON t.a = u.d "
        "WINDOW w AS (PARTITION BY t.a) ORDER BY ROW_NUMBER() OVER (w ORDER BY b)",
    ],
)
def test_order_by_output_name_ambiguous_inside_expression_31452(query: str) -> None:
    # Inside an expression the name reads an input column, which both inputs have.
    frames = {
        "t": pl.DataFrame({"a": [1, 2], "b": [3, 4], "s": [{"x": 1}, {"x": 2}]}),
        "u": pl.DataFrame({"b": [5, 6], "d": [1, 2], "s": [{"x": 2}, {"x": 1}]}),
    }
    with pytest.raises(SQLInterfaceError, match="ambiguous"):
        pl.SQLContext(frames).execute(query, eager=True)
