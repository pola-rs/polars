from __future__ import annotations

from datetime import date
from decimal import Decimal as D
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.exceptions import (
    ColumnNotFoundError,
    ComputeError,
    InvalidOperationError,
    SQLInterfaceError,
    SQLSyntaxError,
)
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches

if TYPE_CHECKING:
    from typing import Any, Literal

    from polars._typing import EngineType


@pytest.fixture
def foods_ipc_path() -> Path:
    return Path(__file__).parent.parent / "io" / "files" / "foods1.ipc"


def test_group_by(foods_ipc_path: Path) -> None:
    lf = pl.scan_ipc(foods_ipc_path)

    ctx = pl.SQLContext(eager=True)
    ctx.register("foods", lf)

    out = ctx.execute(
        """
        SELECT
            count(category) as n,
            category,
            max(calories) as max_cal,
            median(calories) as median_cal,
            min(fats_g) as min_fats
        FROM foods
        GROUP BY category
        HAVING n > 5
        ORDER BY n, category DESC
        """
    )
    assert out.to_dict(as_series=False) == {
        "n": [7, 7, 8],
        "category": ["vegetables", "fruit", "seafood"],
        "max_cal": [45, 130, 200],
        "median_cal": [25.0, 50.0, 145.0],
        "min_fats": [0.0, 0.0, 1.5],
    }

    lf = pl.LazyFrame(
        {
            "grp": ["a", "b", "c", "c", "b"],
            "att": ["x", "y", "x", "y", "y"],
        }
    )
    assert ctx.tables() == ["foods"]

    ctx.register("test", lf)
    assert ctx.tables() == ["foods", "test"]

    out = ctx.execute(
        """
        SELECT
            grp,
            COUNT(DISTINCT att) AS n_dist_attr
        FROM test
        GROUP BY grp
        HAVING n_dist_attr > 1
        """
    )
    assert out.to_dict(as_series=False) == {"grp": ["c"], "n_dist_attr": [2]}


def test_group_by_all() -> None:
    df = pl.DataFrame(
        {
            "a": ["xx", "yy", "xx", "yy", "xx", "zz"],
            "b": [1, 2, 3, 4, 5, 6],
            "c": [99, 99, 66, 66, 66, 66],
        }
    )

    # basic group/agg
    res = df.sql(
        """
        SELECT
            a,
            SUM(b),
            SUM(c),
            COUNT(*) AS n
        FROM self
        GROUP BY ALL
        ORDER BY ALL
        """
    )
    expected = pl.DataFrame(
        {
            "a": ["xx", "yy", "zz"],
            "b": [9, 6, 6],
            "c": [231, 165, 66],
            "n": [3, 2, 1],
        }
    )
    assert_frame_equal(expected, res, check_dtypes=False)

    # more involved determination of agg/group columns
    res = df.sql(
        """
        SELECT
            SUM(b) AS sum_b,
            SUM(c) AS sum_c,
            (SUM(b) + SUM(c)) / 2.0 AS sum_bc_over_2,  -- nested agg
            a as grp, --aliased group key
        FROM self
        GROUP BY ALL
        ORDER BY grp
        """
    )
    expected = pl.DataFrame(
        {
            "sum_b": [9, 6, 6],
            "sum_c": [231, 165, 66],
            "sum_bc_over_2": [D("120.000000"), D("85.500000"), D("36.000000")],
            "grp": ["xx", "yy", "zz"],
        },
        schema_overrides={"sum_bc_over_2": pl.Decimal(38, 16)},
    )
    assert_frame_equal(expected, res.sort(by="grp"))


@pytest.mark.parametrize(
    "agg", ["CORR(x, y)", "COVAR_POP(x, y)", "QUANTILE_CONT(x, 0.5)"]
)
@pytest.mark.parametrize(
    "query",
    [
        "SELECT g, {agg} AS a FROM t GROUP BY ALL ORDER BY g",
        "SELECT g, {agg} AS a FROM t GROUP BY g ORDER BY {agg}, g",
    ],
)
def test_group_by_aggregates_lowered_to_functions(agg: str, query: str) -> None:
    # These aggregates lower to plain functions, not to aggregation expressions.
    df = pl.DataFrame(
        {
            "g": [1, 1, 2, 2, 2],
            "x": [3.0, 1.0, 2.0, 5.0, 4.0],
            "y": [1.0, 2.0, 2.0, 1.0, 3.0],
        }
    )
    assert_sql_matches(
        {"t": df},
        query=query.format(agg=agg),
        compare_with="duckdb",
    )


@pytest.mark.parametrize(
    "query",
    [
        'SELECT g AS "__POLARS_AGGREGATE" FROM t ORDER BY "__POLARS_AGGREGATE"',
        'SELECT g, SUM(x) AS "__POLARS_AGGREGATE" FROM t GROUP BY g ORDER BY g',
        'SELECT SUM(x) AS "__POLARS_AGGREGATE", COUNT(*) OVER () AS n FROM t',
    ],
)
def test_alias_named_like_internal_column(query: str) -> None:
    df = pl.DataFrame({"g": [1, 2, 2], "x": [1, 2, 3]})
    assert_sql_matches({"t": df}, query=query, compare_with="duckdb")


@pytest.mark.parametrize(
    "query",
    [
        "SELECT g, SUM(MAX(x)) FROM self GROUP BY g",
        "SELECT SUM(x) + AVG(COUNT(*)) FROM self",
        "SELECT g FROM self GROUP BY g HAVING SUM(MAX(x)) > 1",
        "SELECT g FROM self GROUP BY g ORDER BY SUM(MAX(x))",
        "SELECT g FROM self WHERE g = 1 GROUP BY g ORDER BY SUM(MAX(x))",
        "SELECT SUM(x) FROM self ORDER BY SUM(MAX(x))",
    ],
)
def test_nested_aggregates_error(query: str) -> None:
    df = pl.DataFrame({"g": [1, 2, 2], "x": [1, 2, 3]})
    with pytest.raises(
        SQLSyntaxError, match="aggregate function calls cannot be nested"
    ):
        df.sql(query)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT g FROM t GROUP BY g HAVING g IS NOT NULL ORDER BY g",
        "SELECT g, SUM(x) AS sx FROM t GROUP BY g HAVING g > 1 AND SUM(x) > 0",
        "SELECT g + 1 AS k FROM t GROUP BY k HAVING k > 2",
        "SELECT g, s FROM t GROUP BY g, s HAVING s LIKE 'b%' OR g IS NULL ORDER BY g",
        "SELECT g FROM t GROUP BY g HAVING MAX(x) > g + 1",
    ],
)
def test_having_on_group_key(query: str) -> None:
    df = pl.DataFrame(
        {"g": [1, 2, 2, None], "s": ["a", "b", "b", "c"], "x": [1, 2, 3, 4]}
    )
    assert_sql_matches({"t": df}, query=query, compare_with="duckdb")


@pytest.mark.parametrize(
    ("query", "pushed", "expected"),
    [
        ("SELECT g, SUM(x) AS s FROM self GROUP BY g HAVING g > 1", True, [(2, 5)]),
        (
            "SELECT SUM(x) AS s FROM self GROUP BY g HAVING SUM(x) < 9 AND g > 1",
            True,
            [(5,)],
        ),
        ("SELECT g AS k FROM self GROUP BY g HAVING k IS NULL", True, [(None,)]),
        # An output takes the name of the key.
        ("SELECT MAX(x) AS g FROM self GROUP BY g HAVING g = 2", True, [(3,)]),
        ("SELECT g + 1 AS k FROM self GROUP BY k HAVING k > 2", True, [(3,)]),
        (
            "SELECT g FROM self GROUP BY g HAVING g IN (2, 5) OR NOT g BETWEEN 0 AND 9",
            True,
            [(2,)],
        ),
        ("SELECT g FROM self GROUP BY g HAVING g > 1.5", False, [(2,)]),
        ("SELECT COUNT(*) AS n FROM self GROUP BY g HAVING g > SUM(x)", False, []),
        (
            "SELECT g FROM self GROUP BY g HAVING g > 1 OR COUNT(*) > 1",
            False,
            [(2,)],
        ),
        ("SELECT g FROM self GROUP BY g HAVING MAX(g) > 1", False, [(2,)]),
    ],
)
def test_having_on_group_key_pushdown_31950(
    query: str, pushed: bool, expected: list[tuple[Any, ...]]
) -> None:
    lf = pl.LazyFrame({"g": [1, 2, 2, None], "x": [1, 2, 3, 4]})
    q = lf.sql(query)
    before_grouping = q.explain().split("AGGREGATE")[1]
    assert ("FILTER" in before_grouping) == pushed
    assert q.collect().rows() == expected


def test_having_on_group_key_runs_after_where() -> None:
    # The cast only works on the rows that WHERE keeps.
    df = pl.DataFrame({"g": ["1", "2", "a"]})
    res = df.sql(
        """
        SELECT g FROM self WHERE g IN ('1', '2')
        GROUP BY g HAVING CAST(g AS INT) > 1
        """
    )
    assert res.rows() == [("2",)]

    # The cast to nanoseconds only works on the rows that WHERE keeps.
    lf = pl.LazyFrame({"g": [date(1970, 1, 1), date(2500, 1, 1)], "i": [0, 1]})
    out = lf.sql(
        """
        SELECT g FROM self WHERE i = 0
        GROUP BY g HAVING g IN (TIMESTAMP(9) '1970-01-01 00:00:00')
        """
    )
    assert out.collect().rows() == [(date(1970, 1, 1),)]


def test_having_on_float_group_key_reads_whole_group() -> None:
    # `0.0` and `-0.0` are one group.
    df = pl.DataFrame({"g": [0.0, -0.0], "x": [10, 20]})
    res = df.sql("SELECT SUM(x) AS s FROM self GROUP BY g HAVING 1.0 / g > 0")
    assert res.rows() == [(30,)]


def test_having_on_group_key_any_reads_own_row() -> None:
    df = pl.DataFrame({"g": [1, 2], "h": [2, 1]})
    res = df.sql("SELECT g, h FROM self GROUP BY g, h HAVING g = ANY(h)")
    assert res.rows() == []


def test_having_on_struct_group_key_reads_whole_group() -> None:
    df = pl.DataFrame({"g": [{"a": 0.0}, {"a": -0.0}], "x": [10, 20]})
    res = df.sql("SELECT SUM(x) AS s FROM self GROUP BY g HAVING g = {'a': '0.0'}")
    assert res.rows() == [(30,)]


def test_having_on_group_key_and_non_boolean() -> None:
    df = pl.DataFrame({"g": [1, 2]})
    with pytest.raises(ComputeError, match="on Boolean and Int64 is not supported"):
        df.sql("SELECT g FROM self GROUP BY g HAVING g > 1 AND COUNT(*)")


@pytest.mark.parametrize(
    "query",
    [
        "SELECT SUM(x), x FROM self",
        "SELECT x / SUM(x) FROM self",
        "SELECT *, COUNT(*) FROM self",
        "SELECT * EXCLUDE (g), SUM(x) AS s FROM self",
        "SELECT * EXCLUDE (g) REPLACE (x + SUM(x) AS x) FROM self",
        "SELECT SUM(x) FROM self HAVING x > 1",
        "SELECT x + 1 FROM self HAVING SUM(x) > 1",
        "SELECT x + SUM(x) FROM self HAVING TRUE",
        "SELECT ABS(x) FROM self HAVING TRUE",
    ],
)
def test_column_outside_aggregate_without_group_by_error(query: str) -> None:
    df = pl.DataFrame({"x": [1, 2, 3], "g": [1, 1, 2]})
    with pytest.raises(SQLSyntaxError, match="'x' should participate in the GROUP BY"):
        df.sql(query)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT g FROM self GROUP BY g HAVING x > 1",
        "SELECT g FROM self GROUP BY g HAVING g + x > 1",
        "SELECT g FROM self GROUP BY GROUPING SETS ((g), ()) HAVING x > 1",
        "SELECT g, SUM(x), x + 1 FROM self GROUP BY g",
        "SELECT g, x + SUM(x) FROM self GROUP BY g",
        "SELECT g, ABS(x) FROM self GROUP BY g",
    ],
)
def test_column_outside_aggregate_with_group_by_error(query: str) -> None:
    df = pl.DataFrame({"x": [1, 2, 3], "g": [1, 1, 2]})
    with pytest.raises(SQLSyntaxError, match="'x' should participate in the GROUP BY"):
        df.sql(query)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT SUM(x) AS s FROM self HAVING SUM(x) > 1",
        "SELECT SUM(x) AS s FROM self HAVING s > 100",
        "SELECT COUNT(*) AS n FROM self WHERE x > 10 HAVING COUNT(*) = 0",
        "SELECT 1 AS a FROM self HAVING COUNT(*) > 1",
        "SELECT 1 AS a FROM self HAVING 1 = 0",
        "SELECT SUM(x) AS s FROM self HAVING SUM((SELECT 1)) = 3",
        "SELECT SUM(x) AS s, COUNT(*) OVER () AS w FROM self HAVING SUM(x) > 1",
        "SELECT SUM(x) AS s FROM self HAVING NULL",
    ],
)
def test_having_without_group_by(query: str) -> None:
    df = pl.DataFrame({"x": [1, 2, 3], "g": [1, 1, 2]})
    assert_sql_matches(
        df, query=query, compare_with="duckdb", engines=["in-memory", "streaming"]
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT g, SUM(x) AS s FROM self GROUP BY g ORDER BY SUM((SELECT 1)), g",
        "SELECT g, SUM(x) AS s FROM self GROUP BY g ORDER BY MAX(x) + (SELECT 10) DESC",
        "SELECT g, SUM(x) AS s FROM self GROUP BY GROUPING SETS ((g), ()) ORDER BY SUM((SELECT 1)), g",
        "SELECT g, SUM(x) AS s FROM self GROUP BY GROUPING SETS ((g), ()) HAVING SUM((SELECT 1)) > 1 ORDER BY g",
    ],
)
def test_subquery_in_aggregate_after_group_by(query: str) -> None:
    df = pl.DataFrame({"x": [1, 2, 3], "g": [1, 1, 2]})
    assert_sql_matches(
        df, query=query, compare_with="duckdb", engines=["in-memory", "streaming"]
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT COUNT(*) AS n FROM self WHERE x > 5 HAVING (SELECT 1) = 1",
        "SELECT COUNT(*) AS n, (SELECT 1) AS s FROM self WHERE x > 5",
        "SELECT COUNT(*) AS n, (SELECT 1) + COUNT(*) AS s FROM self WHERE x > 5",
        "SELECT SUM(x) AS s, SUM((SELECT 1)) OVER () AS w FROM self WHERE x > 5",
        "SELECT COUNT(*) AS n FROM (SELECT (SELECT 1) AS s FROM self WHERE x > 5)",
    ],
)
def test_subquery_without_input_rows(query: str) -> None:
    df = pl.DataFrame({"x": [1, 2, 3], "g": [1, 1, 2]})
    assert_sql_matches(
        df, query=query, compare_with="duckdb", engines=["in-memory", "streaming"]
    )


def test_aggregate_with_excluded_columns() -> None:
    df = pl.DataFrame({"g": [1, 1, 2], "x": [3, 1, 2]})
    assert_sql_matches(
        df,
        query="SELECT * EXCLUDE (g, x), SUM(x) AS s FROM self",
        compare_with="duckdb",
        expected={"s": [6]},
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * EXCLUDE (g) REPLACE (SUM(x) AS x) FROM self",
        "SELECT * EXCLUDE (g) REPLACE (SUM(x) AS x) FROM self ORDER BY x",
        "SELECT * EXCLUDE (g) REPLACE (SUM(x) + 1 AS x) FROM self WHERE g > 5",
        "SELECT * REPLACE (MAX(g) AS g, SUM(x) AS x) FROM self",
        "SELECT * EXCLUDE (g, x), SUM(x) AS s FROM self ORDER BY s",
        "SELECT * REPLACE (MAX(x) AS x) FROM self GROUP BY g ORDER BY g",
        "SELECT * REPLACE (x + 1 AS x) FROM self GROUP BY ALL ORDER BY ALL",
    ],
)
def test_replace_with_aggregates(query: str) -> None:
    df = pl.DataFrame({"g": [1, 1, 2], "x": [3, 1, 2]})
    assert_sql_matches(df, query=query, compare_with="duckdb")


def test_group_by_all_multi() -> None:
    dt1 = date(1999, 12, 31)
    dt2 = date(2028, 7, 5)

    df = pl.DataFrame(
        {
            "key": ["xx", "yy", "xx", "yy", "xx", "xx"],
            "dt": [dt1, dt1, dt1, dt2, dt2, dt2],
            "value": [10.5, -5.5, 20.5, 8.0, -3.0, 5.0],
        }
    )
    expected = pl.DataFrame(
        {
            "dt": [dt1, dt1, dt2, dt2],
            "key": ["xx", "yy", "xx", "yy"],
            "sum_value": [31.0, -5.5, 2.0, 8.0],
            "ninety_nine": [99, 99, 99, 99],
        },
        schema_overrides={"ninety_nine": pl.Int16},
    )

    # the following groupings should all be equivalent
    for group in (
        "ALL",
        "1, 2",
        "dt, key",
    ):
        res = df.sql(
            f"""
            SELECT dt, key, sum_value, ninety_nine::int2 FROM
            (
                SELECT
                  dt,
                  key,
                  SUM(value) AS sum_value,
                  99 AS ninety_nine
                FROM self
                GROUP BY {group}
                ORDER BY dt, key
            ) AS grp
            """
        )
        assert_frame_equal(expected, res)


def test_group_by_ordinal_position() -> None:
    df = pl.DataFrame(
        {
            "a": ["xx", "yy", "xx", "yy", "xx", "zz"],
            "b": [1, None, 3, 4, 5, 6],
            "c": [99, 99, 66, 66, 66, 66],
        }
    )
    expected = pl.LazyFrame(
        {
            "c": [66, 99],
            "total_b": [18, 1],
            "count_b": [4, 1],
            "count_star": [4, 2],
        }
    )

    with pl.SQLContext(frame=df) as ctx:
        res1 = ctx.execute(
            """
            SELECT
              c,
              SUM(b) AS total_b,
              COUNT(b) AS count_b,
              COUNT(*) AS count_star
            FROM frame
            GROUP BY 1
            ORDER BY c
            """
        )
        assert_frame_equal(res1, expected, check_dtypes=False)

        res2 = ctx.execute(
            """
            WITH "grp" AS (
              SELECT NULL::date as dt, c, SUM(b) AS total_b
              FROM frame
              GROUP BY 2, 1
            )
            SELECT c, total_b FROM grp ORDER BY c"""
        )
        assert_frame_equal(res2, expected.select(pl.nth(0, 1)))


def test_group_by_errors() -> None:
    df = pl.DataFrame(
        {
            "a": ["xx", "yy", "xx"],
            "b": [10, 20, 30],
            "c": [99, 99, 66],
        }
    )
    with pytest.raises(
        SQLSyntaxError,
        match=r"negative ordinal values are invalid for GROUP BY; found -99",
    ):
        df.sql("SELECT a, SUM(b) FROM self GROUP BY -99, a")

    with pytest.raises(
        SQLSyntaxError,
        match=r"'a' should participate in the GROUP BY clause or an aggregate function",
    ):
        df.sql("SELECT a, SUM(b) FROM self GROUP BY b")

    with pytest.raises(
        SQLSyntaxError,
        match=r"'a' should participate in the GROUP BY clause or an aggregate function",
    ):
        df.sql("SELECT a, COUNT(a) AS n FROM self HAVING n > 1")


def test_group_by_having_aggregate_not_in_select() -> None:
    """Test HAVING with aggregate functions not present in SELECT."""
    df = pl.DataFrame(
        {"grp": ["a", "a", "a", "b", "b", "c"], "val": [1, 2, 3, 4, 5, 6]}
    )
    # COUNT(*) not in SELECT - only group 'a' has 3 rows
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING COUNT(*) > 2",
        compare_with="sqlite",
        expected={"grp": ["a"]},
    )

    # SUM not in SELECT
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING SUM(val) > 5 ORDER BY grp",
        compare_with="sqlite",
        expected={"grp": ["a", "b", "c"]},
    )

    # AVG not in SELECT
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING AVG(val) > 4 ORDER BY grp",
        compare_with="sqlite",
        expected={"grp": ["b", "c"]},
    )

    # MIN/MAX not in SELECT
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING MIN(val) >= 4 ORDER BY grp",
        compare_with="sqlite",
        expected={"grp": ["b", "c"]},
    )


def test_group_by_having_aggregate_in_select() -> None:
    """Test HAVING properly references an aggregate already computed in SELECT."""
    df = pl.DataFrame(
        {"grp": ["a", "a", "a", "b", "b", "c"], "val": [1, 2, 3, 4, 5, 6]}
    )
    # COUNT(*) in SELECT and HAVING
    for count_expr in ("COUNT(*)", "cnt"):
        assert_sql_matches(
            df,
            query=f"SELECT grp, COUNT(*) AS cnt FROM self GROUP BY grp HAVING {count_expr} > 2",
            compare_with="sqlite",
            expected={"grp": ["a"], "cnt": [3]},
        )

    # SUM in SELECT and HAVING
    for sum_expr in ("total", "SUM(val)"):
        assert_sql_matches(
            df,
            query=f"SELECT grp, SUM(val) AS total FROM self GROUP BY grp HAVING {sum_expr} > 5 ORDER BY grp",
            compare_with="sqlite",
            expected={"grp": ["a", "b", "c"], "total": [6, 9, 6]},
        )


def test_group_by_having_multiple_aggregates() -> None:
    """Test HAVING with multiple aggregate conditions."""
    df = pl.DataFrame(
        {"grp": ["a", "a", "a", "b", "b", "c"], "val": [1, 2, 3, 4, 5, 6]}
    )
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING COUNT(*) >= 2 AND SUM(val) > 5 ORDER BY grp",
        compare_with="sqlite",
        expected={"grp": ["a", "b"]},
    )
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING COUNT(*) = 1 OR SUM(val) >= 9 ORDER BY grp",
        compare_with="sqlite",
        expected={"grp": ["b", "c"]},
    )


def test_group_by_having_compound_expressions() -> None:
    """Test HAVING with compound expressions involving aggregates."""
    df = pl.DataFrame(
        {"grp": ["a", "a", "c", "b", "b"], "val": [10, 20, 100, 5, 15]},
    )
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING SUM(val) / COUNT(*) > 10 ORDER BY grp",
        compare_with="sqlite",
        expected={"grp": ["a", "c"]},
    )
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING MAX(val) - MIN(val) > 5 ORDER BY grp DESC",
        compare_with="sqlite",
        expected={"grp": ["b", "a"]},
    )
    for sum_expr, count_expr in (
        ("SUM(val)", "COUNT(*)"),
        ("total", "COUNT(*)"),
        ("SUM(val)", "n"),
        ("total", "n"),
    ):
        assert_sql_matches(
            df,
            query=f"""
                SELECT grp, SUM(val) AS total, COUNT(*) AS n
                FROM self
                GROUP BY grp
                HAVING {sum_expr} / {count_expr} > 10 ORDER BY grp
            """,
            compare_with="sqlite",
            expected={
                "grp": ["a", "c"],
                "total": [30, 100],
                "n": [2, 1],
            },
        )


def test_group_by_having_with_nulls() -> None:
    """Test HAVING behaviour with NULL values."""
    df = pl.DataFrame(
        {"grp": ["a", "b", "a", "b", "c"], "val": [None, None, 1, None, 5]}
    )
    # COUNT(*) counts all rows, including NULLs...
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING COUNT(*) > 1 ORDER BY grp",
        compare_with="sqlite",
        expected={"grp": ["a", "b"]},
    )

    # ...whereas COUNT(col) excludes NULLs
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING COUNT(val) > 0 ORDER BY grp",
        compare_with="sqlite",
        expected={"grp": ["a", "c"]},
    )


def test_group_by_having_composite_aggregates() -> None:
    df = pl.DataFrame(
        {
            "grp": ["a", "a", "b", "b", "c"],
            "val": [10, 20, 5, 15, 100],
        }
    )
    # SUM (null-guarded wrapper) as a bare HAVING predicate operand
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING SUM(val) > 25 ORDER BY grp",
        compare_with="sqlite",
        expected={"grp": ["a", "c"]},
    )
    # SUM wrapped in a further scalar function
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING ABS(SUM(val)) > 25 ORDER BY grp",
        compare_with="sqlite",
        expected={"grp": ["a", "c"]},
    )
    # composite SUM combined with another aggregate
    assert_sql_matches(
        df,
        query="SELECT grp FROM self GROUP BY grp HAVING SUM(val) / COUNT(*) > 10 ORDER BY grp",
        compare_with="sqlite",
        expected={"grp": ["a", "c"]},
    )
    # STRING_AGG (implode+join composite) as a HAVING predicate
    txt = pl.DataFrame({"grp": ["a", "a", "b"], "s": ["x", "y", "z"]})
    assert_sql_matches(
        txt,
        query="SELECT grp FROM self GROUP BY grp HAVING STRING_AGG(s, ',') = 'x,y'",
        compare_with="duckdb",
        expected={"grp": ["a"]},
    )
    # CORR (null-guarded composite) as a HAVING predicate
    corr = pl.DataFrame(
        {
            "grp": [1, 1, 1, 2, 2, 2],
            "x": [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
            "y": [2.0, 4.0, 6.0, 6.0, 4.0, 2.0],
        }
    )
    assert_sql_matches(
        corr,
        query="SELECT grp FROM self GROUP BY grp HAVING CORR(x, y) > 0 ORDER BY grp",
        compare_with="duckdb",
        expected={"grp": [1]},
    )


@pytest.mark.parametrize(
    ("having_clause", "expected"),
    [
        # basic count conditions
        ("COUNT(*) > 2", [1]),
        ("COUNT(*) >= 2 AND COUNT(*) <= 3", [1, 2]),
        ("(COUNT(*) > 1)", [1, 2]),
        ("NOT COUNT(*) < 2", [1, 2]),
        # range / membership
        ("COUNT(*) BETWEEN 2 AND 3", [1, 2]),
        ("COUNT(*) NOT BETWEEN 1 AND 2", [1]),
        ("COUNT(*) IN (1, 3)", [1, 3]),
        ("COUNT(*) NOT IN (1, 2)", [1]),
        # conditional
        ("CASE WHEN COUNT(*) > 2 THEN 1 ELSE 0 END = 1", [1]),
    ],
)
def test_group_by_having_misc_01(
    having_clause: str,
    expected: list[int],
) -> None:
    df = pl.DataFrame({"a": [1, 1, 1, 2, 2, 3]})
    assert_sql_matches(
        df,
        query=f"SELECT a FROM self GROUP BY a HAVING {having_clause} ORDER BY a",
        compare_with="sqlite",
        expected={"a": expected},
    )


@pytest.mark.parametrize(
    ("having_clause", "expected"),
    [
        ("SUM(b) > 50", [1, 3]),
        ("AVG(b) > 15", [1, 3]),
        ("ABS(SUM(b)) > 50", [1, 3]),
        ("ROUND(ABS(AVG(b))) > 15", [1, 3]),
        ("ABS(SUM(b)) + ABS(AVG(b)) > 100", [3]),
        ("CASE WHEN SUM(b) < 10 THEN 0 ELSE SUM(b) END > 50", [1, 3]),
    ],
)
def test_group_by_having_misc_02(
    having_clause: str,
    expected: list[int],
) -> None:
    df = pl.DataFrame({"a": [1, 1, 1, 2, 2, 3], "b": [10, 20, 30, 5, 15, 100]})
    assert_sql_matches(
        df,
        query=f"SELECT a FROM self GROUP BY a HAVING {having_clause} ORDER BY a",
        compare_with="sqlite",
        expected={"a": expected},
    )


@pytest.mark.parametrize(
    ("having_clause", "expected"),
    [
        ("MAX(b) IS NULL", [1]),
        ("MAX(b) IS NOT NULL", [2]),
    ],
)
def test_group_by_having_misc_03(
    having_clause: str,
    expected: list[int],
) -> None:
    df = pl.DataFrame({"a": [1, 1, 2], "b": [None, None, 5]})
    assert_sql_matches(
        df,
        query=f"SELECT a FROM self GROUP BY a HAVING {having_clause}",
        compare_with="sqlite",
        expected={"a": expected},
    )


def test_group_by_output_struct() -> None:
    df = pl.DataFrame({"g": [1], "x": [2], "y": [3]})
    out = df.group_by("g").agg(pl.struct(pl.col.x.min(), pl.col.y.sum()))
    assert out.rows() == [(1, {"x": 2, "y": 3})]


@pytest.mark.parametrize(
    "maintain_order",
    [False, True],
)
def test_group_by_list_cat_24049(maintain_order: bool) -> None:
    df = pl.DataFrame(
        {
            "x": [["a"], ["b", "c"], ["a"], ["a"], ["d"], ["b", "c"]],
            "y": [1, 2, 3, 4, 5, 10],
        },
        schema={"x": pl.List(pl.Categorical), "y": pl.Int32},
    )

    expected = pl.DataFrame(
        {"x": [["a"], ["b", "c"], ["d"]], "y": [8, 12, 5]},
        schema={"x": pl.List(pl.Categorical), "y": pl.Int32},
    )
    assert_frame_equal(
        df.group_by("x", maintain_order=maintain_order).agg(pl.col.y.sum()),
        expected,
        check_row_order=maintain_order,
    )


@pytest.mark.parametrize(
    "maintain_order",
    [False, True],
)
def test_group_by_struct_cat_24049(maintain_order: bool) -> None:
    a = {"k1": "a2", "k2": "a2"}
    b = {"k1": "b2", "k2": "b2"}
    c = {"k1": "c2", "k2": "c2"}
    s = pl.Struct({"k1": pl.Categorical, "k2": pl.Categorical})

    df = pl.DataFrame(
        {
            "x": [a, b, a, a, c, b],
            "y": [1, 2, 3, 4, 5, 10],
        },
        schema={"x": s, "y": pl.Int32},
    )

    expected = pl.DataFrame(
        {"x": [a, b, c], "y": [8, 12, 5]},
        schema={"x": s, "y": pl.Int32},
    )
    assert_frame_equal(
        df.group_by("x", maintain_order=maintain_order).agg(pl.col.y.sum()),
        expected,
        check_row_order=maintain_order,
    )


def test_group_by_aggregate_name_is_group_key() -> None:
    """Unaliased aggregation with a column that's also used in the GROUP BY key."""
    df = pl.DataFrame({"c0": [1, 2]})

    # 'COUNT(col)' where 'col' is also part of the group key
    for query in (
        "SELECT COUNT(c0) FROM self GROUP BY c0",
        "SELECT COUNT(c0) AS c0 FROM self GROUP BY c0",
    ):
        assert_sql_matches(
            df,
            query=query,
            compare_with="sqlite",
            check_column_names=False,
            expected={"c0": [1, 1]},
        )

    # Same condition with a table prefix (and a different aggfunc)
    query = "SELECT SUM(self.c0) FROM self GROUP BY self.c0"
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        check_row_order=False,
        check_column_names=False,
        expected={"c0": [1, 2]},
    )


@pytest.mark.parametrize(
    "query",
    [
        # GROUP BY referencing SELECT alias for arithmetic expression
        "SELECT COUNT(*) AS n, value / 10.0 AS bucket FROM self GROUP BY bucket ORDER BY bucket",
        # Multiple aliased expressions in GROUP BY
        "SELECT COUNT(*) AS n, value / 10.0 AS tens, value % 3 AS rem FROM self GROUP BY tens, rem ORDER BY tens, rem",
        # GROUP BY alias with additional aggregation
        "SELECT SUM(id) AS total, value / 20.0 AS grp FROM self GROUP BY grp ORDER BY grp",
        # GROUP BY ordinal position with aliased column
        "SELECT value / 10 AS bucket, COUNT(*) AS n FROM self GROUP BY 1 ORDER BY 1",
        # GROUP BY ordinal with multiple aliased columns
        "SELECT id % 2 AS parity, value / 10.0 AS tens, SUM(id) AS total FROM self GROUP BY 1, 2 ORDER BY 1, 2",
    ],
)
def test_group_by_select_alias(query: str) -> None:
    """Test GROUP BY can reference SELECT aliases for computed expressions."""
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "value": [10, 20, 30, 40, 50],
        }
    )
    assert_sql_matches(df, query=query, compare_with="sqlite")


@pytest.mark.parametrize(
    "query",
    [
        "SELECT (x >= 5) AS x_gt_5, COUNT(*) AS n FROM self GROUP BY (x >= 5) ORDER BY x_gt_5",
        "SELECT (x * 10) AS x10, COUNT(*) AS n FROM self GROUP BY (x * 10) ORDER BY x10",
        "SELECT (x = 5) AS x_eq_5, COUNT(*) AS n FROM self GROUP BY (x = 5) ORDER BY x_eq_5",
        "SELECT (x >= 5) AS x_gt_5, COUNT(*) AS n FROM self GROUP BY ALL ORDER BY x_gt_5",
    ],
)
def test_group_by_computed_key_repeated_27735(query: str) -> None:
    comparison_backend: Literal["sqlite", "duckdb"] = (
        "duckdb" if "GROUP BY ALL" in query else "sqlite"
    )
    df = pl.DataFrame({"x": [3, 5, 7]})
    assert_sql_matches(
        frames=df,
        query=query,
        compare_with=comparison_backend,
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT ip, ip - 1, ip - 2, COUNT(*) AS c FROM self GROUP BY ip, ip - 1, ip - 2 ORDER BY c DESC, ip",
        "SELECT ip - 1, ip, COUNT(*) AS c FROM self GROUP BY ip - 1, ip ORDER BY ip",
        "SELECT ip, ip - 1, COUNT(*) AS c FROM self GROUP BY 1, 2 ORDER BY ip - 1",
        "SELECT ip, ip - 1 AS m, COUNT(*) AS c FROM self GROUP BY ip, ip - 1 HAVING ip - 1 > 0 ORDER BY ip",
        "SELECT ip, COUNT(*) AS c FROM self GROUP BY ip, ip ORDER BY ip",
        "SELECT COUNT(*) AS c FROM self GROUP BY ip, ip - 1 ORDER BY c",
        "SELECT ip, ip - 1, COUNT(*) AS c FROM self GROUP BY ALL ORDER BY ip",
        "SELECT (ip * 2) + 1 AS y, COUNT(*) AS c FROM self GROUP BY ip * 2 ORDER BY y",
        "SELECT ip % 3 AS x, (ip % 2) + 10 AS y FROM self GROUP BY ip % 3, ip % 2 ORDER BY x, y",
        "SELECT ip % 3 AS x, ip % 2 AS y FROM self GROUP BY ip % 3, ip % 2 ORDER BY ip % 2, x",
        "SELECT ip % 3 AS x, (ip % 2) * COUNT(*) AS y FROM self GROUP BY ip % 3, ip % 2 ORDER BY x, y",
        "SELECT ip * 2 AS x, COUNT(*) AS c FROM self GROUP BY ip * 2 HAVING ip * 2 + 1 > 4 ORDER BY x",
        "SELECT ip * 2 AS x, SUM(COUNT(*)) OVER (PARTITION BY (ip * 2) % 4) AS w FROM self GROUP BY ip * 2 ORDER BY x",
        "SELECT ip * 2 AS x, COUNT(*) AS c FROM self GROUP BY ROLLUP (ip * 2) ORDER BY ip * 2 NULLS FIRST",
    ],
)
def test_group_by_computed_keys(query: str) -> None:
    df = pl.DataFrame({"ip": [0, 1, 2, 2, 3, 3, 3, 4]})
    assert_sql_matches(
        frames=df,
        query=query,
        compare_with="duckdb",
        check_column_names=False,
    )


def test_group_by_empty_or_scalar_key_exprs_23397() -> None:
    lf = pl.LazyFrame({"a": [0, 1, 2, 3, 4]})

    q = lf.group_by().agg(pl.len())
    plan = q.explain()

    assert plan.startswith("SELECT")
    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"len": pl.Series([5], dtype=pl.get_index_type())}),
    )

    q = lf.group_by().agg("a")
    plan = q.explain()

    assert plan.startswith("SELECT")
    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"a": pl.Series([[0, 1, 2, 3, 4]])}),
    )

    q = lf.group_by().agg("a")
    plan = q.explain()

    assert plan.startswith("SELECT")
    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"a": pl.Series([[0, 1, 2, 3, 4]])}),
    )

    q = lf.group_by().agg("a", a_sum=pl.sum("a"))
    plan = q.explain()

    assert plan.startswith("SELECT")
    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {"a": pl.Series([[0, 1, 2, 3, 4]]), "a_sum": 10},
            schema_overrides={"a_sum": pl.Int64},
        ),
    )

    q = lf.group_by(
        pl.lit(1).alias("1"),
        pl.lit(2).alias("2"),
        a_max=pl.max("a"),
    ).agg(pl.len())
    plan = q.explain()

    assert plan.startswith("SELECT")
    assert_frame_equal(
        q.collect(),
        pl.DataFrame(
            {
                "1": 1,
                "2": 2,
                "a_max": 4,
                "len": pl.Series([5], dtype=pl.get_index_type()),
            },
            schema_overrides={"a_max": pl.Int64},
        ),
    )

    q = lf.group_by().map_groups(lambda df: df, schema=lf.collect_schema())
    with pytest.raises(pl.exceptions.ComputeError, match="not implemented"):
        q.collect()

    q = lf.group_by().having(pl.len() != 5).agg(pl.len())
    plan = q.explain()

    assert "AGGREGATE" not in plan
    assert q.collect().shape == (0, 1)

    q = lf.group_by().having(pl.len() == 5).agg(pl.len())
    plan = q.explain()

    assert "AGGREGATE" not in plan
    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"len": pl.Series([5], dtype=pl.get_index_type())}),
    )


def test_sum_and_total_28434() -> None:
    # `SUM` over an empty/all-null input should return NULL (SQL standard).
    # `TOTAL` is the (SQLite) non-standard counterpart that returns zero, and
    # (per SQLite) always returns a floating point value.
    all_null = pl.DataFrame({"a": [None, None]}, schema={"a": pl.Int64})
    grp = pl.DataFrame(
        {"g": [1, 1, 2, 2], "a": [None, None, 3, 4]},
        schema={"g": pl.Int64, "a": pl.Int64},
    )
    mixed = pl.DataFrame({"a": [1, None, 2]}, schema={"a": pl.Int64})

    # scalar: all-null -> SUM is NULL, TOTAL is 0.0
    expected = pl.DataFrame(
        data={"s": [None], "t": [0.0]},
        schema={"s": pl.Int64, "t": pl.Float64},
    )
    assert_frame_equal(
        all_null.sql("SELECT SUM(a) AS s, TOTAL(a) AS t FROM self"), expected
    )
    # a window keeps one row per input row
    assert_frame_equal(
        all_null.sql("""
            SELECT
              SUM(a) OVER () AS s,
              TOTAL(a) OVER () AS t,
            FROM self
        """),
        pl.concat([expected, expected]),
    )

    # all-null group -> (NULL, 0.0); a group with values sums identically for both
    # (aside from TOTAL's REAL dtype)
    assert_frame_equal(
        grp.sql("SELECT g, SUM(a) AS s, TOTAL(a) AS t FROM self GROUP BY g ORDER BY g"),
        pl.DataFrame(
            {"g": [1, 2], "s": [None, 7], "t": [0.0, 7.0]},
            schema={"g": pl.Int64, "s": pl.Int64, "t": pl.Float64},
        ),
    )
    # a mix of null and non-null values sums identically for both
    assert_frame_equal(
        mixed.sql("SELECT SUM(a) AS s, TOTAL(a) AS t FROM self"),
        pl.DataFrame({"s": [3], "t": [3.0]}, schema={"s": pl.Int64, "t": pl.Float64}),
    )
    # `TOTAL` is always REAL/Float64, regardless of the input's numeric dtype
    all_null_f32 = pl.DataFrame({"a": [None, None]}, schema={"a": pl.Float32})
    assert_frame_equal(
        all_null_f32.sql("SELECT SUM(a) AS s, TOTAL(a) AS t FROM self"),
        pl.DataFrame(
            {"s": [None], "t": [0.0]}, schema={"s": pl.Float32, "t": pl.Float64}
        ),
    )

    # `TOTAL(DISTINCT ...)` dedups like `SUM(DISTINCT ...)` before summing
    dupes = pl.DataFrame({"a": [1, 1, 2, 2, None]}, schema={"a": pl.Int64})
    assert_frame_equal(
        dupes.sql("SELECT SUM(DISTINCT a) AS s, TOTAL(DISTINCT a) AS t FROM self"),
        pl.DataFrame({"s": [3], "t": [3.0]}, schema={"s": pl.Int64, "t": pl.Float64}),
    )
    assert_frame_equal(
        all_null.sql("SELECT SUM(DISTINCT a) AS s, TOTAL(DISTINCT a) AS t FROM self"),
        pl.DataFrame(
            data={"s": [None], "t": [0.0]},
            schema={"s": pl.Int64, "t": pl.Float64},
        ),
    )

    # `SUM`-specific NULL conformance (no `TOTAL` analog), checked against sqlite
    assert_sql_matches(
        all_null,
        query="SELECT COALESCE(SUM(a), -99) AS s FROM self",
        compare_with="sqlite",
        expected={"s": [-99]},
    )
    assert_sql_matches(
        all_null,
        query="SELECT SUM(a) AS s, AVG(a) AS m FROM self",
        compare_with="sqlite",
        expected={"s": [None], "m": [None]},
    )


def test_corr_no_complete_pairs_returns_null() -> None:
    # `CORR` returns NULL when there are no complete (both-non-null) pairs
    allnull = pl.DataFrame(
        {"a": [None, None], "b": [None, None]},
        schema={"a": pl.Float64, "b": pl.Float64},
    )
    assert_sql_matches(
        allnull,
        query="SELECT CORR(a, b) AS c FROM self",
        compare_with="duckdb",
        expected={"c": [None]},
    )

    # rows exist, but no single row has both values non-null -> NULL
    no_pairs = pl.DataFrame(
        {"a": [1.0, None], "b": [None, 2.0]},
        schema={"a": pl.Float64, "b": pl.Float64},
    )
    assert_sql_matches(
        no_pairs,
        query="SELECT CORR(a, b) AS c FROM self",
        compare_with="duckdb",
        expected={"c": [None]},
    )

    # a well-defined correlation is unaffected by the fix
    corr = pl.DataFrame(
        {"a": [1.0, 2.0, 3.0], "b": [2.0, 4.0, 6.0]},
        schema={"a": pl.Float64, "b": pl.Float64},
    )
    assert_sql_matches(
        corr,
        query="SELECT CORR(a, b) AS c FROM self",
        compare_with="duckdb",
        expected={"c": [1.0]},
    )

    # an all-null group yields NULL; a group with a real correlation is computed
    grp = pl.DataFrame(
        {
            "g": [1, 1, 2, 2, 2],
            "a": [None, None, 1.0, 2.0, 3.0],
            "b": [None, None, 2.0, 4.0, 6.0],
        },
        schema={"g": pl.Int64, "a": pl.Float64, "b": pl.Float64},
    )
    assert_sql_matches(
        grp,
        query="SELECT g, CORR(a, b) AS c FROM self GROUP BY g ORDER BY g",
        compare_with="duckdb",
        expected={"g": [1, 2], "c": [None, 1.0]},
    )


def test_correlated_subquery_in_group_by_select_list() -> None:
    # Previously rejected as not participating in the GROUP BY, leaking an internal
    # column name into the error.
    frames = {
        "t1": pl.DataFrame({"k": [1, 2, 3]}),
        "t2": pl.DataFrame({"k": [1, 1, 2], "w": [5, 7, 9]}),
    }
    assert_sql_matches(
        frames=frames,
        query=(
            "SELECT k, (SELECT SUM(w) FROM t2 WHERE t2.k = t1.k) AS s "
            "FROM t1 GROUP BY k ORDER BY k"
        ),
        compare_with="duckdb",
        expected={"k": [1, 2, 3], "s": [12, 9, None]},
    )


def test_group_by_same_column_from_two_relation_aliases() -> None:
    frames = {
        "sales": pl.DataFrame(
            {
                "bill_addr": [10, 10, 11],
                "ship_addr": [20, 21, 20],
                "amount": [5, 7, 9],
            }
        ),
        "addr": pl.DataFrame(
            {
                "addr_sk": [10, 11, 20, 21],
                "street": ["main", "oak", "elm", "ash"],
                "city": ["ams", "ams", "rtm", "utr"],
            }
        ),
    }
    assert_sql_matches(
        frames=frames,
        query="""
            SELECT a1.street AS b_street, a2.street AS c_street, SUM(amount) AS total
            FROM sales, addr a1, addr a2
            WHERE bill_addr = a1.addr_sk AND ship_addr = a2.addr_sk
            GROUP BY a1.street, a2.street
            ORDER BY b_street, c_street
        """,
        compare_with="duckdb",
        expected={
            "b_street": ["main", "main", "oak"],
            "c_street": ["ash", "elm", "elm"],
            "total": [7, 5, 9],
        },
    )


def test_group_by_relation_alias_key_not_projected() -> None:
    frames = {
        "sales": pl.DataFrame({"bill_addr": [10, 10, 11], "amount": [5, 7, 9]}),
        "addr": pl.DataFrame({"addr_sk": [10, 11], "city": ["ams", "rtm"]}),
    }
    assert_sql_matches(
        frames=frames,
        query="""
            SELECT SUM(amount) AS total
            FROM sales, addr a1
            WHERE bill_addr = a1.addr_sk
            GROUP BY a1.city
            ORDER BY total
        """,
        compare_with="duckdb",
        expected={"total": [9, 12]},
    )


def test_group_by_relation_alias_key_projected_unqualified() -> None:
    frames = {
        "sales": pl.DataFrame({"a1k": [10, 11, 10], "a2k": [20, 21, 21]}),
        "addr": pl.DataFrame({"addr_sk": [10, 11, 20, 21], "city": [*"abcd"]}),
    }
    assert_sql_matches(
        frames=frames,
        query="""
            SELECT a2.city, COUNT(*) AS n
            FROM sales, addr a1, addr a2
            WHERE a1k = a1.addr_sk AND a2k = a2.addr_sk
            GROUP BY a2.city
            ORDER BY city
        """,
        compare_with="duckdb",
        expected={"city": ["c", "d"], "n": [1, 2]},
    )


def test_group_by_approx_quantile() -> None:
    # small groups are exact, so the approximation is checked against known values
    df = pl.DataFrame(
        {
            "g": ["a"] * 5 + ["b"] * 5,
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    assert_sql_matches(
        df,
        query="""
            SELECT g, APPROX_QUANTILE(x, 0.5) AS q FROM self
            GROUP BY g ORDER BY g
        """,
        compare_with=None,
        expected={"g": ["a", "b"], "q": [3.0, 30.0]},
    )


def test_group_by_approx_quantile_having() -> None:
    df = pl.DataFrame(
        {
            "g": ["a"] * 5 + ["b"] * 5,
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0],
        }
    )
    assert_sql_matches(
        df,
        query="""
            SELECT g FROM self
            GROUP BY g HAVING APPROX_QUANTILE(x, 0.5) > 10 ORDER BY g
        """,
        compare_with=None,
        expected={"g": ["b"]},
    )


@pytest.mark.parametrize("quantile", [0.25, 0.5, 0.75])
def test_approx_quantile_matches_expr_api(quantile: float) -> None:
    df = pl.DataFrame({"x": [1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0]})
    assert_frame_equal(
        df.sql(f"SELECT APPROX_QUANTILE(x, {quantile}) AS q FROM self"),
        df.select(pl.col("x").approx_quantile(quantile).alias("q")),
    )
    assert_frame_equal(
        df.sql(f"SELECT APPROX_QUANTILE(x, {quantile}, 0.01) AS q FROM self"),
        df.select(pl.col("x").approx_quantile(quantile, error=0.01).alias("q")),
    )


@pytest.mark.parametrize("method", ["auto", "kll", "req_lo", "req_hi", "req_both"])
def test_approx_quantile_method_arg(method: str) -> None:
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    assert_frame_equal(
        df.sql(f"SELECT APPROX_QUANTILE(x, 0.5, 0.01, '{method}') AS q FROM self"),
        df.select(
            pl.col("x").approx_quantile(0.5, error=0.01, method=method).alias("q")  # type: ignore[arg-type]
        ),
    )


@pytest.mark.parametrize("quantile", ["-1", "2", "-0.01", "1.01", "1.5"])
def test_approx_quantile_out_of_range(quantile: str) -> None:
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0]})
    with pytest.raises(ComputeError, match=r"between 0\.0 and 1\.0"):
        df.sql(f"SELECT APPROX_QUANTILE(x, {quantile}) FROM self")


@pytest.mark.parametrize("error", ["0.0", "1.0", "2.0", "-0.1", "-1"])
def test_approx_quantile_bad_error(error: str) -> None:
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0]})
    with pytest.raises(InvalidOperationError, match="`error` must be in the range"):
        df.sql(f"SELECT APPROX_QUANTILE(x, 0.5, {error}) FROM self")


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ("x, 0.5", 3.0),
        ("x, 0.5, 0.01", 3.0),
        ("x, 0.5, 0.01, 'kll'", 3.0),
        ("x, 0.99, 0.01, 'req_hi'", 5.0),
    ],
)
def test_approx_quantile_optional_args(args: str, expected: float) -> None:
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0]})
    assert_sql_matches(
        df,
        query=f"SELECT APPROX_QUANTILE({args}) AS q FROM self",
        compare_with=None,
        expected={"q": [expected]},
    )


@pytest.mark.parametrize(
    ("query", "exc", "match"),
    [
        (
            "SELECT APPROX_QUANTILE(x, y) FROM self",
            SQLSyntaxError,
            "invalid value for APPROX_QUANTILE",
        ),
        (
            "SELECT APPROX_QUANTILE(x) FROM self",
            SQLSyntaxError,
            "APPROX_QUANTILE expects 2-4 arguments",
        ),
        (
            "SELECT APPROX_QUANTILE(x, 0.5, 0.01, 'kll', 1) FROM self",
            SQLSyntaxError,
            "APPROX_QUANTILE expects 2-4 arguments",
        ),
        (
            "SELECT APPROX_QUANTILE(x, 0.5, 0.01, 'nope') FROM self",
            InvalidOperationError,
            "`method` must be one of",
        ),
        (
            "SELECT APPROX_QUANTILE(x, 0.5, y) FROM self",
            SQLSyntaxError,
            "invalid error value for APPROX_QUANTILE",
        ),
    ],
)
def test_approx_quantile_invalid_args(
    query: str, exc: type[Exception], match: str
) -> None:
    df = pl.DataFrame({"x": [1.0, 2.0, 3.0], "y": [0.5, 0.5, 0.5]})
    with pytest.raises(exc, match=match):
        df.sql(query)


GROUP_BY_ENGINES: list[EngineType] = ["in-memory", "streaming"]


def assert_group_by_matches(
    frame: pl.DataFrame,
    query: str,
    expected: pl.DataFrame,
    *,
    compare_with_duckdb: bool = True,
) -> None:
    """Run `query` on both engines and require the exact `expected` frame."""
    assert_sql_matches(
        {"t": frame},
        query=query,
        compare_with=None,
        expected=expected,
        check_dtypes=True,
        engines=GROUP_BY_ENGINES,
    )
    if compare_with_duckdb:
        # DuckDB names and types literals differently; only the values matter
        assert_sql_matches(
            {"t": frame},
            query=query,
            compare_with="duckdb",
            check_column_names=False,
        )


@pytest.fixture
def grouped() -> pl.DataFrame:
    return pl.DataFrame({"a": [0, 0, 1, 2, 2], "b": [1, 2, 3, 4, 5]})


def test_group_by_unaliased_constant(grouped: pl.DataFrame) -> None:
    # https://github.com/pola-rs/polars/issues/29346
    assert_group_by_matches(
        grouped,
        "SELECT 2 FROM t GROUP BY a",
        pl.DataFrame({"literal": [2, 2, 2]}, schema={"literal": pl.Int32}),
    )
    # aliased constants keep working
    assert_group_by_matches(
        grouped,
        "SELECT 2 AS two FROM t GROUP BY a",
        pl.DataFrame({"two": [2, 2, 2]}, schema={"two": pl.Int32}),
    )


@pytest.mark.parametrize(
    ("constant", "value", "dtype"),
    [
        ("2", 2, pl.Int32),
        ("2.5", D("2.5"), pl.Decimal(2, 1)),
        ("TRUE", True, pl.Boolean),
        ("'x'", "x", pl.String),
        ("NULL", None, pl.Null),
        ("1 + 2", 3, pl.Int32),
        ("ABS(-3)", 3, pl.Int32),
        ("COALESCE(NULL, 4)", 4, pl.Int32),
        ("2 BETWEEN 1 AND 3", True, pl.Boolean),
        ("2 IN (1, 2)", True, pl.Boolean),
    ],
)
def test_group_by_composed_constants(
    grouped: pl.DataFrame,
    constant: str,
    value: object,
    dtype: pl.DataType,
) -> None:
    assert_group_by_matches(
        grouped,
        f"SELECT {constant} FROM t GROUP BY a",
        pl.DataFrame({"literal": [value] * 3}, schema={"literal": dtype}),
        compare_with_duckdb=False,
    )


def test_group_by_constants_with_keys_and_aggregates(grouped: pl.DataFrame) -> None:
    assert_group_by_matches(
        grouped,
        "SELECT 2, a, 'x', COUNT(*) AS n, 3 FROM t GROUP BY a ORDER BY a",
        pl.DataFrame(
            {
                "literal": [2, 2, 2],
                "a": [0, 1, 2],
                "literal:1": ["x", "x", "x"],
                "n": [2, 1, 2],
                "literal:2": [3, 3, 3],
            },
            schema={
                "literal": pl.Int32,
                "a": pl.Int64,
                "literal:1": pl.String,
                "n": pl.Int64,
                "literal:2": pl.Int32,
            },
        ),
    )
    # ordering by a group key that is not selected
    assert_group_by_matches(
        grouped,
        "SELECT 2, SUM(b) AS s FROM t GROUP BY a ORDER BY a DESC",
        pl.DataFrame(
            {"literal": [2, 2, 2], "s": [9, 3, 3]},
            schema={"literal": pl.Int32, "s": pl.Int64},
        ),
    )
    # computed key
    assert_group_by_matches(
        grouped,
        "SELECT 2, a + 1 AS a1 FROM t GROUP BY a + 1 ORDER BY a1",
        pl.DataFrame(
            {"literal": [2, 2, 2], "a1": [1, 2, 3]},
            schema={"literal": pl.Int32, "a1": pl.Int64},
        ),
    )


def test_group_by_constant_argument_aggregates(grouped: pl.DataFrame) -> None:
    # aggregates over constants still run in the group context, also those
    # that lower to plain functions rather than `Expr::Agg` (COVAR_POP)
    assert_group_by_matches(
        grouped,
        "SELECT a, COVAR_POP(1, 2), AVG(1), MIN(3), 7 FROM t GROUP BY a ORDER BY a",
        pl.DataFrame(
            {
                "a": [0, 1, 2],
                "literal": [0.0, 0.0, 0.0],
                "literal:1": [1.0, 1.0, 1.0],
                "literal:2": [3, 3, 3],
                "literal:3": [7, 7, 7],
            },
            schema={
                "a": pl.Int64,
                "literal": pl.Float64,
                "literal:1": pl.Float64,
                "literal:2": pl.Int32,
                "literal:3": pl.Int32,
            },
        ),
    )
    plan = pl.SQLContext(t=grouped).execute(
        "SELECT a, COVAR_POP(1, 2) FROM t GROUP BY a"
    )
    assert "covariance" in plan.explain(optimized=False).split("AGGREGATE")[1]
    assert "covariance" not in plan.explain(optimized=False).split("AGGREGATE")[0]


def test_group_by_constants_empty_and_having(grouped: pl.DataFrame) -> None:
    empty = pl.DataFrame({"literal": []}, schema={"literal": pl.Int32})
    assert_group_by_matches(grouped.clear(), "SELECT 2 FROM t GROUP BY a", empty)
    assert_group_by_matches(
        grouped, "SELECT 2 FROM t GROUP BY a HAVING COUNT(*) > 10", empty
    )
    assert_group_by_matches(
        grouped,
        "SELECT 2 FROM t GROUP BY a HAVING COUNT(*) > 1",
        pl.DataFrame({"literal": [2, 2]}, schema={"literal": pl.Int32}),
    )


@pytest.mark.parametrize(
    "key", ["'all'", "NULL", "'a', UPPER('b')", "1 + 1", "1 + 1, UPPER('b')"]
)
def test_group_by_constant_keys(grouped: pl.DataFrame, key: str) -> None:
    # one group, and no group over no rows
    query = f"SELECT 'all' AS k, SUM(b) AS s, COUNT(*) AS n FROM t GROUP BY {key}"
    assert_group_by_matches(
        grouped,
        query,
        pl.DataFrame(
            {"k": ["all"], "s": [15], "n": [5]}, schema_overrides={"n": pl.Int64}
        ),
    )
    assert_group_by_matches(
        grouped.clear(),
        query,
        pl.DataFrame(schema={"k": pl.String, "s": pl.Int64, "n": pl.Int64}),
    )
    # next to a column key
    assert_group_by_matches(
        grouped,
        f"SELECT a, SUM(b) AS s FROM t GROUP BY a, {key} ORDER BY a",
        pl.DataFrame({"a": [0, 1, 2], "s": [3, 3, 9]}),
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT a, GROUPING(1 + 1) AS g FROM t GROUP BY a, 1 + 1 ORDER BY a",
        "SELECT a, GROUPING_ID(a, 'x') AS g FROM t GROUP BY a, 'x' ORDER BY a",
        "SELECT a FROM t GROUP BY a, 1 + 1 HAVING GROUPING(1 + 1) = 0 ORDER BY a",
        "SELECT GROUPING(1 + 1, UPPER('b')) AS g FROM t GROUP BY 1 + 1, UPPER('b')",
        "SELECT COUNT(*) AS n FROM t GROUP BY ROLLUP (1 + 1, UPPER('b')) ORDER BY n",
    ],
)
def test_group_by_constant_key_in_grouping(grouped: pl.DataFrame, query: str) -> None:
    assert_sql_matches(
        {"t": grouped},
        query=query,
        compare_with="duckdb",
        engines=GROUP_BY_ENGINES,
    )


def test_group_by_constant_key_errors_are_kept(grouped: pl.DataFrame) -> None:
    for key in ["a, CAST('bad' AS INT)", "'x', CAST('bad' AS INT)"]:
        with pytest.raises(InvalidOperationError, match="conversion"):
            pl.SQLContext(t=grouped).execute(
                f"SELECT COUNT(*) AS n FROM t GROUP BY {key}", eager=True
            )


def test_group_by_constant_named_like_key() -> None:
    frame = pl.DataFrame({"literal": [0, 0, 1]})
    assert_group_by_matches(
        frame,
        "SELECT 2 FROM t GROUP BY literal",
        pl.DataFrame({"literal": [2, 2]}, schema={"literal": pl.Int32}),
    )
    assert_group_by_matches(
        frame,
        "SELECT literal, 2 FROM t GROUP BY literal ORDER BY literal",
        pl.DataFrame(
            {"literal": [0, 1], "literal:1": [2, 2]},
            schema={"literal": pl.Int64, "literal:1": pl.Int32},
        ),
    )
    assert_group_by_matches(
        frame,
        "SELECT 2, literal FROM t GROUP BY literal ORDER BY 2",
        pl.DataFrame(
            {"literal": [2, 2], "literal:1": [0, 1]},
            schema={"literal": pl.Int32, "literal:1": pl.Int64},
        ),
        compare_with_duckdb=False,
    )


def test_group_by_empty_grouping_constant(grouped: pl.DataFrame) -> None:
    one_row = pl.DataFrame({"literal": [2]}, schema={"literal": pl.Int32})
    assert_group_by_matches(grouped, "SELECT 2 FROM t GROUP BY ()", one_row)
    assert_group_by_matches(grouped.clear(), "SELECT 2 FROM t GROUP BY ()", one_row)
    assert_group_by_matches(
        grouped,
        "SELECT 2, COUNT(*) AS n FROM t GROUP BY ()",
        pl.DataFrame(
            {"literal": [2], "n": [5]}, schema={"literal": pl.Int32, "n": pl.Int64}
        ),
    )


def test_having_reads_alias_types() -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 2],
            "d": [date(2024, 5, 17), date(2024, 6, 2), date(2024, 4, 1)],
            "s": ["2024-05-17", "2024-06-02", "2024-04-01"],
        }
    )
    for having in [
        "m + 1 > DATE '2024-05-01'",
        "m > '2024-05-01'",
        "DATE_TRUNC('month', m + 1) > DATE '2024-05-01'",
    ]:
        out = df.sql(f"SELECT g, MAX(d) AS m FROM self GROUP BY g HAVING {having}")
        assert out.rows() == [(1, date(2024, 6, 2))]

    out = df.sql(
        """
        SELECT g, MAX(s) AS m FROM self GROUP BY g
        HAVING CAST(m AS DATE) > DATE '2024-05-01'
        """
    )
    assert out.rows() == [(1, "2024-06-02")]


def test_having_alias_types_in_comparisons() -> None:
    t = pl.DataFrame(
        {"g": [1, 1, 2], "e": ["c", "b", "a"], "s": ["1", "x", "2"]},
        schema_overrides={"e": pl.Enum(["c", "b", "a"])},
    )
    r = pl.DataFrame({"s": ["a", "c"]})
    ctx = pl.SQLContext(t=t, r=r)

    # Enum order, not string order.
    out = ctx.execute(
        """
        SELECT g, MAX(e) AS m FROM t GROUP BY g
        HAVING m > ANY(SELECT s FROM r) ORDER BY g
        """,
        eager=True,
    )
    assert out.rows() == [(1, "b"), (2, "a")]

    out = ctx.execute(
        "SELECT g, MIN(s) AS m FROM t GROUP BY g HAVING m = 1", eager=True
    )
    assert out.rows() == [(1, "1")]


@pytest.mark.parametrize(
    "query",
    [
        "SELECT g, PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY x) AS p FROM t GROUP BY g",
        "SELECT g, PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY x) AS p FROM t GROUP BY g",
        "SELECT g, PERCENTILE_CONT(0) WITHIN GROUP (ORDER BY x ASC) AS p FROM t GROUP BY g",
        "SELECT PERCENTILE_CONT(1) WITHIN GROUP (ORDER BY x NULLS FIRST) AS p FROM t",
        "SELECT PERCENTILE_DISC(1) WITHIN GROUP (ORDER BY x) AS p FROM t",
        "SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x * 2 + 1) AS p FROM t",
        "SELECT g, PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY 7) AS p FROM t GROUP BY g",
        "SELECT g, PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY n) AS p FROM t GROUP BY g",
        (
            "SELECT g, PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY x) "
            "FILTER (WHERE x > 1) AS p FROM t GROUP BY g"
        ),
        "SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x) AS p FROM t WHERE FALSE",
        (
            "SELECT g, PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY x) AS p "
            "FROM t WHERE FALSE GROUP BY g"
        ),
        (
            "SELECT EXISTS (SELECT PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY u.x) "
            "FROM t AS u WHERE FALSE) AS e FROM t"
        ),
    ],
)
def test_percentile_within_group(query: str) -> None:
    t = pl.DataFrame(
        {
            "g": [1, 1, 1, 1, 2, 2, 2, 3],
            "x": [1, 2, 3, 4, 5, None, 1, None],
            "n": [None, None, None, None, None, None, None, None],
        },
        schema_overrides={"n": pl.Int64},
    )
    assert_sql_matches(
        frames={"t": t},
        query=query,
        compare_with="duckdb",
        check_dtypes=False,
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_percentile_within_group_over(engine: EngineType) -> None:
    t = pl.DataFrame({"g": [1, 1, 1, 2, 2], "x": [3, 1, 2, 5, None]})
    ctx = pl.SQLContext(t=t)
    res = ctx.execute(
        "SELECT g, x, PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x) "
        "OVER (PARTITION BY g) AS p, PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY x) "
        "OVER (PARTITION BY g) AS d FROM t"
    ).collect(engine=engine)
    expected = ctx.execute(
        "SELECT g, x, QUANTILE_CONT(x, 0.5) OVER (PARTITION BY g) AS p, "
        "QUANTILE_DISC(x, 0.5) OVER (PARTITION BY g) AS d FROM t"
    ).collect(engine=engine)
    assert_frame_equal(res, expected)


@pytest.mark.parametrize(
    ("clause", "err"),
    [
        ("PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY x DESC)", "ascending"),
        ("PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x DESC)", "ascending"),
        ("PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x, g)", "expects one argument"),
        ("PERCENTILE_CONT(0.5)", "expects one argument"),
        ("PERCENTILE_CONT(x, 0.5)", "expects one argument"),
        ("PERCENTILE_CONT(1.5) WITHIN GROUP (ORDER BY x)", r"between 0\.0 and 1\.0"),
        ("QUANTILE_CONT(x, 0.5) WITHIN GROUP (ORDER BY x)", "WITHIN GROUP"),
        (
            "PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x) FILTER (WHERE x > 1) "
            "OVER (PARTITION BY g)",
            "FILTER",
        ),
        (
            "PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY x) OVER (ORDER BY g)",
            "ORDER BY in OVER",
        ),
        # The aggregate reads only the outer query.
        (
            "EXISTS (SELECT PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY t.x) "
            "FROM t AS u WHERE FALSE)",
            "EXISTS",
        ),
    ],
)
def test_percentile_within_group_errors(clause: str, err: str) -> None:
    t = pl.DataFrame({"g": [1, 2], "x": [1, 2]})
    with pytest.raises(Exception, match=err):
        pl.SQLContext(t=t).execute(f"SELECT {clause} AS p FROM t", eager=True)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT g AS k, UPPER(g) AS u, SUM(a) AS s FROM self GROUP BY k ORDER BY k",
        "SELECT g AS k, g || '!' AS e FROM self GROUP BY 1 ORDER BY k",
        "SELECT a AS k, COUNT(*) AS n, k * 10 AS k10 FROM self GROUP BY k ORDER BY k",
        "SELECT a AS b, b AS c, COUNT(*) AS n FROM self GROUP BY 1, 2 ORDER BY 1, 2",
        "SELECT a AS k, k + 1 AS k1, COUNT(*) AS n FROM self "
        "GROUP BY ROLLUP(k) ORDER BY 1 NULLS LAST",
        "SELECT g AS k, UPPER(k) AS u FROM self GROUP BY CUBE(k) ORDER BY 1 NULLS LAST",
        "SELECT a AS k, k + 1 AS k1 FROM self "
        "GROUP BY GROUPING SETS ((k), ()) ORDER BY 1 NULLS LAST",
        "SELECT a AS k, k + 1 AS k1, GROUPING(k) AS gk FROM self GROUP BY k ORDER BY 1",
    ],
)
def test_group_by_renamed_column(query: str) -> None:
    df = pl.DataFrame({"a": [1, 2, 3, 3], "b": [1, 1, 2, 3], "g": ["x", "x", "y", "y"]})
    assert_sql_matches(df, query=query, compare_with="duckdb")


def test_group_by_key_expression_without_key_name() -> None:
    df = pl.DataFrame({"s": ["a", None, "a"], "n": [1, 2, 3]})
    res = df.sql(
        """
        SELECT
          s,
          CASE WHEN s IS NULL THEN 'x' ELSE 'y' END,
          CASE WHEN s IS NULL THEN 1 ELSE 2 END,
          SUM(n) AS total
        FROM self
        GROUP BY s
        ORDER BY s NULLS FIRST
        """
    )
    assert res.columns == ["s", "literal", "literal:1", "total"]
    assert res.rows() == [(None, "x", 1, 2), ("a", "y", 2, 4)]


def test_group_by_constant_projection_with_literal_key() -> None:
    df = pl.DataFrame({"n": [1, 2]})
    res = df.sql(
        "SELECT 1 AS k, SUBSTRING('abc' FROM 2) FROM self GROUP BY ROLLUP(k) ORDER BY k NULLS LAST"
    )
    assert res.rows() == [(1, "bc"), (None, "bc")]
    res = df.sql("SELECT 42 AS k, 42 + 1 FROM self GROUP BY GROUPING SETS ((k))")
    assert res.rows() == [(42, 43)]


def test_group_by_window_named_like_key() -> None:
    df = pl.DataFrame({"s": [1, None, 1]})
    res = df.sql(
        """
        SELECT
          CASE WHEN s IS NULL THEN 'x' ELSE 'y' END AS c,
          s + 1 AS t,
          ROW_NUMBER() OVER (ORDER BY s NULLS LAST) AS s
        FROM self
        GROUP BY self.s
        ORDER BY s
        """
    )
    assert res.rows() == [("y", 2, 1), ("x", None, 2)]


def test_aggregate_in_where() -> None:
    # WHERE filters rows before aggregating, as in Postgres
    df = pl.DataFrame({"g": [1, 1, 2], "x": [4000, 2000, 100]})
    with pytest.raises(
        SQLSyntaxError, match="aggregate functions are not allowed in WHERE"
    ):
        df.sql("SELECT g FROM self WHERE x > 0 AND SUM(x) > 5000 GROUP BY g")
    res = df.sql("SELECT g, x FROM self WHERE x > (SELECT AVG(x) FROM self)")
    assert res.rows() == [(1, 4000)]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_aggregate_order_by(engine: EngineType) -> None:
    df = pl.DataFrame(
        {
            "g": [1, 1, 1, 2, 2],
            "a": [1, 2, 3, 5, 4],
            "k": [3, 2, 1, 1, 2],
            "b": [7, 7, 1, 2, 2],
        }
    )
    assert_sql_matches(
        df,
        query="""
        SELECT
          g,
          SUM(a ORDER BY k DESC) AS s,
          MIN(a ORDER BY k) AS mn,
          COUNT(a ORDER BY k) AS c,
          FIRST(a ORDER BY k DESC) AS f,
          LAST(a ORDER BY k DESC) AS l,
          ANY_VALUE(a ORDER BY k) AS av,
          ARG_MAX(a, b ORDER BY k DESC) AS mb,
          ARG_MIN(a, b ORDER BY k) AS nb,
          FIRST(a ORDER BY k) FILTER (WHERE a > 1) AS ff
        FROM self
        GROUP BY g
        ORDER BY g
        """,
        compare_with="duckdb",
        engines=[engine],
    )
    # The ORDER BY picks which of the rows tied on `b` gives the value.
    query = "SELECT MAX_BY(a, b ORDER BY a DESC) AS m FROM self"
    assert df.lazy().sql(query).collect(engine=engine).item() == 2

    # An ORDER BY that is not applied is still checked.
    with pytest.raises(ColumnNotFoundError, match="missing"):
        df.sql("SELECT SUM(a ORDER BY missing) FROM self")
    with pytest.raises(SQLSyntaxError, match="cannot be nested"):
        df.sql("SELECT SUM(a ORDER BY SUM(a)) FROM self")
    with pytest.raises(ColumnNotFoundError, match="missing"):
        df.sql("SELECT FIRST(1 ORDER BY missing) FROM self")


@pytest.mark.parametrize(
    "query",
    [
        "SELECT (SELECT t.a % 2) AS p, COUNT(*) AS n FROM t GROUP BY (SELECT t.a % 2)",
        "SELECT COUNT(*) AS n FROM t GROUP BY (SELECT t.a % 2)",
        "SELECT {v} AS p, COUNT(*) AS n FROM t GROUP BY {v}",
        "SELECT g, {v} AS p, SUM(a) AS n FROM t GROUP BY g, {v}",
        "SELECT {v} + 1 AS p, COUNT(*) AS n FROM t GROUP BY {v} + 1 HAVING COUNT(*) > 1",
        "SELECT COUNT(*) AS n FROM t GROUP BY {v}",
        "SELECT COUNT(*) AS n, a + (SELECT 1) AS p FROM t GROUP BY a + (SELECT 1)",
        "SELECT (SELECT MAX(v) FROM u) AS p, COUNT(*) AS n FROM t GROUP BY (SELECT MAX(v) FROM u)",
        "SELECT a IN (SELECT k FROM u WHERE v = 5) AS p, COUNT(*) AS n FROM t GROUP BY a IN (SELECT k FROM u WHERE v = 5)",
        "SELECT {v} AS p, COUNT(*) AS n FROM t WHERE FALSE GROUP BY {v}",
    ],
)
def test_group_by_subquery_31851(query: str) -> None:
    frames = {
        "t": pl.DataFrame({"a": [1, 2, 3, 3], "g": [1, 2, 1, 2]}),
        "u": pl.DataFrame({"k": [1, 2, 3], "v": [5, 6, 5]}),
    }
    assert_sql_matches(
        frames,
        query=query.format(v="(SELECT v FROM u WHERE u.k = t.a)"),
        compare_with="duckdb",
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


def test_group_by_subquery_in_grouping_set_31851() -> None:
    t = pl.DataFrame({"a": [1, 2, 3, 3]})
    ctx = pl.SQLContext(t=t)
    with pytest.raises(SQLInterfaceError, match="not currently supported in the GROUP"):
        ctx.execute(
            "SELECT COUNT(*) FROM t GROUP BY ROLLUP(a + (SELECT 1))", eager=True
        )
    query = "SELECT (SELECT t.a) AS p, a FROM t GROUP BY GROUPING SETS ((p), (a))"
    assert ctx.execute(query, eager=True).height == 6


def test_group_by_subquery_alias_of_other_key_31851() -> None:
    t = pl.DataFrame({"a": [1, 1, 3]})
    query = """
      SELECT NOT EXISTS (SELECT COUNT(*) FROM t) AS a, COUNT(*) AS n
      FROM t GROUP BY t.a, NOT EXISTS (SELECT COUNT(*) FROM t) ORDER BY n
    """
    res = pl.SQLContext(t=t).execute(query, eager=True)
    assert res.rows() == [(False, 1), (False, 2)]
