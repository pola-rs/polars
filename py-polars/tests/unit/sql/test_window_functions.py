from __future__ import annotations

from datetime import date
from typing import Any

import pytest

import polars as pl
from polars.exceptions import (
    InvalidOperationError,
    SQLInterfaceError,
    SQLSyntaxError,
)
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches


@pytest.fixture
def df_test() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7],
            "category": ["A", "A", "A", "B", "B", "B", "C"],
            "value": [20, 10, 30, 15, 40, 25, 35],
        }
    )


def test_over_with_order_by(df_test: pl.DataFrame) -> None:
    query = """
        SELECT
            id,
            value,
            SUM(value) OVER (ORDER BY value) AS sum_by_value
        FROM self
        ORDER BY id
    """
    assert_sql_matches(
        df_test,
        query=query,
        compare_with="sqlite",
        expected={
            "id": [1, 2, 3, 4, 5, 6, 7],
            "value": [20, 10, 30, 15, 40, 25, 35],
            "sum_by_value": [45, 10, 100, 25, 175, 70, 135],
        },
    )


def test_over_with_partition_by(df_test: pl.DataFrame) -> None:
    df = df_test.remove(pl.col("id") == 6)
    query = """
        SELECT
            category,
            value,
            ROW_NUMBER() OVER (PARTITION BY category ORDER BY value) AS row_num,
            COUNT(*) OVER w0 AS cat_count,
            SUM(value) OVER w0 AS cat_sum
        FROM self
        WINDOW w0 AS (PARTITION BY category)
        ORDER BY category, value
    """
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        expected={
            "category": ["A", "A", "A", "B", "B", "C"],
            "value": [10, 20, 30, 15, 40, 35],
            "row_num": [1, 2, 3, 1, 2, 1],
            "cat_count": [3, 3, 3, 2, 2, 1],
            "cat_sum": [60, 60, 60, 55, 55, 35],
        },
    )


def test_over_with_cumulative_window_funcs(df_test: pl.DataFrame) -> None:
    query = """
        SELECT
            category,
            value,
            SUM(value) OVER (PARTITION BY category ORDER BY value) AS cumsum,
            MIN(value) OVER (PARTITION BY category ORDER BY value) AS cummin,
            MAX(value) OVER (PARTITION BY category ORDER BY value) AS cummax
        FROM self
        ORDER BY category, value
    """
    assert_sql_matches(
        df_test,
        query=query,
        compare_with="sqlite",
        expected={
            "category": ["A", "A", "A", "B", "B", "B", "C"],
            "value": [10, 20, 30, 15, 25, 40, 35],
            "cumsum": [10, 30, 60, 15, 40, 80, 35],
            "cummin": [10, 10, 10, 15, 15, 15, 35],
            "cummax": [10, 20, 30, 15, 25, 40, 35],
        },
    )


def test_window_function_over_empty(df_test: pl.DataFrame) -> None:
    query = """
        SELECT
            id,
            COUNT(*) OVER () AS total_count,
            SUM(value) OVER () AS total_sum
        FROM self
        ORDER BY id
    """
    assert_sql_matches(
        df_test,
        query=query,
        compare_with="sqlite",
        expected={
            "id": [1, 2, 3, 4, 5, 6, 7],
            "total_count": [7, 7, 7, 7, 7, 7, 7],
            "total_sum": [175, 175, 175, 175, 175, 175, 175],
        },
    )


def test_window_function_order_by_asc_desc(df_test: pl.DataFrame) -> None:
    query = """
        SELECT
            id,
            value,
            SUM(value) OVER (ORDER BY value ASC) AS sum_asc,
            SUM(value) OVER (ORDER BY value DESC) AS sum_desc,
            ROW_NUMBER() OVER (ORDER BY value DESC) AS row_num_desc
        FROM self
        ORDER BY id
    """
    assert_sql_matches(
        df_test,
        query=query,
        compare_with="sqlite",
        expected={
            "id": [1, 2, 3, 4, 5, 6, 7],
            "value": [20, 10, 30, 15, 40, 25, 35],
            "sum_asc": [45, 10, 100, 25, 175, 70, 135],
            "sum_desc": [150, 175, 105, 165, 40, 130, 75],
            "row_num_desc": [5, 7, 3, 6, 1, 4, 2],
        },
    )


def test_window_function_misc_aggregations(df_test: pl.DataFrame) -> None:
    df = df_test.filter(pl.col("id").is_in([1, 3, 4, 5, 7]))
    query = """
        SELECT
            category,
            value,
            COUNT(*) OVER (PARTITION BY category) AS cat_count,
            SUM(value) OVER (PARTITION BY category) AS cat_sum,
            AVG(value) OVER (PARTITION BY category) AS cat_avg,
            COUNT(*) OVER () AS total_count
        FROM self
        ORDER BY category, value
    """
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        expected={
            "category": ["A", "A", "B", "B", "C"],
            "value": [20, 30, 15, 40, 35],
            "cat_count": [2, 2, 2, 2, 1],
            "cat_sum": [50, 50, 55, 55, 35],
            "cat_avg": [25.0, 25.0, 27.5, 27.5, 35.0],
            "total_count": [5, 5, 5, 5, 5],
        },
    )


def test_window_function_partition_by_multi() -> None:
    df = pl.DataFrame(
        {
            "region": ["North", "North", "North", "South", "South", "South"],
            "category": ["A", "A", "B", "A", "B", "B"],
            "value": [10, 20, 15, 30, 25, 35],
        }
    )
    query = """
        SELECT
            region,
            category,
            value,
            COUNT(*) OVER (PARTITION BY region, category) AS group_count,
            SUM(value) OVER (PARTITION BY region, category) AS group_sum
        FROM self
        ORDER BY region, category, value
    """
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        expected={
            "region": ["North", "North", "North", "South", "South", "South"],
            "category": ["A", "A", "B", "A", "B", "B"],
            "value": [10, 20, 15, 30, 25, 35],
            "group_count": [2, 2, 1, 1, 2, 2],
            "group_sum": [30, 30, 15, 30, 60, 60],
        },
    )


def test_window_function_order_by_multi() -> None:
    df = pl.DataFrame(
        {
            "category": ["A", "A", "A", "B", "B"],
            "subcategory": ["X", "Y", "X", "Y", "X"],
            "value": [10, 20, 15, 30, 25],
        }
    )
    # The ROWS frame gives each row its own running value: (A,X) → [10, 25, ...].
    # Without a frame, rows with equal ORDER BY values get the same value:
    # (A,X) → [25, 25, ...].
    query = """
        SELECT
            category,
            subcategory,
            value,
            SUM(value) OVER (
                ORDER BY category ASC, subcategory ASC
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS sum_asc
        FROM self
        ORDER BY category, subcategory, value
    """
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        expected={
            "category": ["A", "A", "A", "B", "B"],
            "subcategory": ["X", "X", "Y", "X", "Y"],
            "value": [10, 15, 20, 25, 30],
            "sum_asc": [10, 25, 45, 70, 100],
        },
    )

    query = """
        SELECT
            category,
            subcategory,
            value,
            SUM(value) OVER (
                ORDER BY category DESC, subcategory DESC
                ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS sum_desc
        FROM self
        ORDER BY category DESC, subcategory DESC, value
    """
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        expected={
            "category": ["B", "B", "A", "A", "A"],
            "subcategory": ["Y", "X", "Y", "X", "X"],
            "value": [30, 25, 20, 10, 15],
            "sum_desc": [30, 55, 75, 85, 100],
        },
    )


def test_window_function_with_nulls() -> None:
    df = pl.DataFrame(
        {
            "category": ["A", "A", None, "B", "B"],
            "value": [10, None, 15, 30, 25],
        }
    )
    # COUNT with PARTITION BY (where NULL is in the partition)
    query = """
        SELECT
            category,
            value,
            COUNT(*) OVER (PARTITION BY category) AS cat_count,
            COUNT(value) OVER (PARTITION BY category) AS value_count,
            COUNT(category) OVER () AS cat_count_global
        FROM self
        ORDER BY category NULLS LAST, value NULLS FIRST
    """
    assert_sql_matches(
        df,
        query=query,
        check_dtypes=False,
        compare_with="sqlite",
        expected={
            "category": ["A", "A", "B", "B", None],
            "value": [None, 10, 25, 30, 15],
            "cat_count": [2, 2, 2, 2, 1],
            "value_count": [1, 1, 2, 2, 1],
            "cat_count_global": [4, 4, 4, 4, 4],
        },
    )


def test_window_cumulative_agg_with_nulls() -> None:
    df = pl.DataFrame(
        {
            "idx": [3, 1, 5, 2, 2, 4, 1, 3],
            "grp": ["yy", "xx", "xx", "yy", "xx", "xx", "yy", "xx"],
            "val": [None, 10.0, 50.0, 40.0, 20.0, None, None, 30.0],
        }
    )
    query = """
        SELECT
            *,
            SUM(val) OVER w AS cum_sum,
            MIN(val) OVER w AS cum_min,
            MAX(val) OVER w AS cum_max
        FROM self
        WINDOW w AS (
            PARTITION BY grp
            ORDER BY idx ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        )
        ORDER BY grp, idx
    """
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        expected={
            "grp": ["xx", "xx", "xx", "xx", "xx", "yy", "yy", "yy"],
            "idx": [1, 2, 3, 4, 5, 1, 2, 3],
            "val": [10.0, 20.0, 30.0, None, 50.0, None, 40.0, None],
            "cum_sum": [10.0, 30.0, 60.0, 60.0, 110.0, None, 40.0, 40.0],
            "cum_min": [10.0, 10.0, 10.0, 10.0, 10.0, None, 40.0, 40.0],
            "cum_max": [10.0, 20.0, 30.0, 30.0, 50.0, None, 40.0, 40.0],
        },
    )


def test_window_function_min_max(df_test: pl.DataFrame) -> None:
    df = df_test.filter(pl.col("id").is_in([1, 3, 4, 5, 7]))
    query = """
        SELECT
            category,
            value,
            MIN(value) OVER (PARTITION BY category) AS cat_min,
            MAX(value) OVER (PARTITION BY category) AS cat_max,
            MIN(value) OVER () AS global_min,
            MAX(value) OVER () AS global_max
        FROM self
        ORDER BY category, value
    """
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        expected={
            "category": ["A", "A", "B", "B", "C"],
            "value": [20, 30, 15, 40, 35],
            "cat_min": [20, 20, 15, 15, 35],
            "cat_max": [30, 30, 40, 40, 35],
            "global_min": [15, 15, 15, 15, 15],
            "global_max": [40, 40, 40, 40, 40],
        },
    )


def test_window_function_first_last() -> None:
    df = pl.DataFrame(
        {
            "idx": [6, 5, 4, 3, 2, 1, 0],
            "category": ["A", "A", "A", "A", "B", "B", "C"],
            "value": [10, 20, 15, 30, None, 25, 5],
        }
    )
    for first, last, expected_first_last in (
        (
            "FIRST_VALUE(value) OVER (PARTITION BY category ORDER BY idx ASC) AS first_val",
            "LAST_VALUE(value) OVER (PARTITION BY category ORDER BY idx DESC) AS last_val",
            {
                "first_val": [30, 30, 30, 30, 25, 25, 5],
                "last_val": [10, 15, 20, 30, 25, None, 5],
            },
        ),
        (
            "FIRST_VALUE(value) OVER (PARTITION BY category ORDER BY idx DESC) AS first_val",
            "LAST_VALUE(value) OVER (PARTITION BY category ORDER BY idx ASC) AS last_val",
            {
                "first_val": [10, 10, 10, 10, None, None, 5],
                "last_val": [10, 15, 20, 30, 25, None, 5],
            },
        ),
    ):
        query = f"""
            SELECT category, value, {first}, {last},
            FROM self ORDER BY category, value
        """
        expected = pl.DataFrame(
            {
                "category": ["A", "A", "A", "A", "B", "B", "C"],
                "value": [10, 15, 20, 30, 25, None, 5],
                **expected_first_last,
            }
        )
        assert_frame_equal(df.sql(query), expected)
        assert_sql_matches(df, query=query, compare_with="duckdb", expected=expected)


def test_window_function_over_clause_misc() -> None:
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "category": ["A", "A", "B", "B"],
            "value": [10, 20, 30, 40],
        }
    )

    # OVER with empty spec
    query = "SELECT id, COUNT(*) OVER () AS cnt FROM self ORDER BY id"
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        expected={"id": [1, 2, 3, 4], "cnt": [4, 4, 4, 4]},
    )

    # OVER with only PARTITION BY
    query = """
        SELECT id, category, COUNT(*) OVER (PARTITION BY category) AS count
        FROM self ORDER BY id
    """
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        expected={
            "id": [1, 2, 3, 4],
            "category": ["A", "A", "B", "B"],
            "count": [2, 2, 2, 2],
        },
    )

    # OVER with only ORDER BY
    query = """
        SELECT id, value, SUM(value) OVER (ORDER BY value) AS sum_val
        FROM self ORDER BY id
    """
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        expected={
            "id": [1, 2, 3, 4],
            "value": [10, 20, 30, 40],
            "sum_val": [10, 30, 60, 100],
        },
    )

    # OVER with both PARTITION BY and ORDER BY
    query = """
        SELECT
            id,
            category,
            value,
            COUNT(*) OVER (PARTITION BY category ORDER BY value) AS cnt
        FROM self ORDER BY id
    """
    assert_sql_matches(
        df,
        query=query,
        compare_with="sqlite",
        expected={
            "id": [1, 2, 3, 4],
            "category": ["A", "A", "B", "B"],
            "value": [10, 20, 30, 40],
            "cnt": [1, 2, 1, 2],
        },
    )


def test_window_named_window(df_test: pl.DataFrame) -> None:
    # One named window, applied multiple times
    query = """
        SELECT
            category,
            value,
            SUM(value) OVER w AS cumsum,
            MIN(value) OVER w AS cummin,
            MAX(value) OVER w AS cummax
        FROM self
        WINDOW w AS (PARTITION BY category ORDER BY value)
        ORDER BY category, value
    """
    assert_sql_matches(
        df_test,
        query=query,
        compare_with="sqlite",
        expected=pl.DataFrame(
            {
                "category": ["A", "A", "A", "B", "B", "B", "C"],
                "value": [10, 20, 30, 15, 25, 40, 35],
                "cumsum": [10, 30, 60, 15, 40, 80, 35],
                "cummin": [10, 10, 10, 15, 15, 15, 35],
                "cummax": [10, 20, 30, 15, 25, 40, 35],
            }
        ),
    )


def test_window_multiple_named_windows(df_test: pl.DataFrame) -> None:
    # Multiple named windows with different properties
    query = """
        SELECT
            category,
            value,
            AVG(value) OVER w1 AS category_avg,
            SUM(value) OVER w2 AS running_sum,
            COUNT(*) OVER w3 AS total_count
        FROM self
        WINDOW
            w1 AS (PARTITION BY category),
            w2 AS (ORDER BY value),
            w3 AS ()
        ORDER BY category, value
    """
    assert_sql_matches(
        df_test,
        query=query,
        compare_with="sqlite",
        expected=pl.DataFrame(
            {
                "category": ["A", "A", "A", "B", "B", "B", "C"],
                "value": [10, 20, 30, 15, 25, 40, 35],
                "category_avg": [
                    20.0,
                    20.0,
                    20.0,
                    26.666667,
                    26.666667,
                    26.666667,
                    35.0,
                ],
                "running_sum": [10, 45, 100, 25, 70, 175, 135],
                "total_count": [7, 7, 7, 7, 7, 7, 7],
            }
        ),
    )


def test_window_frame_validation() -> None:
    df = pl.DataFrame({"lbl": ["aa", "cc", "bb", "bb"], "value": [50, 75, -100, 10]})

    # Without a frame, rows with equal ORDER BY values (peers) share one value
    for frame in (
        "",
        "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
        "GROUPS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
    ):
        query = f"""
            SELECT lbl, SUM(value) OVER (ORDER BY lbl {frame}) AS sum_value
            FROM self ORDER BY lbl, value
        """
        assert df.sql(query).rows() == [
            ("aa", 50),
            ("bb", -40),
            ("bb", -40),
            ("cc", 35),
        ]
        assert_sql_matches(df, query=query, compare_with="sqlite")

    # Rejected: offsets in GROUPS frames, and FOLLOWING offsets
    for frame in (
        "ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING",
        "GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW",
    ):
        with pytest.raises(
            SQLInterfaceError,
            match=f"SUM with window frame '{frame}' is not supported",
        ):
            df.sql(f"SELECT SUM(value) OVER (ORDER BY lbl {frame}) FROM self")
    with pytest.raises(
        SQLInterfaceError,
        match="RANGE window frame with an offset needs an integer, date or timestamp",
    ):
        df.sql("SELECT SUM(value) OVER (ORDER BY lbl RANGE 1 PRECEDING) FROM self")


@pytest.mark.parametrize(
    "window_expr",
    [
        "AVG(SUM(value)) OVER (PARTITION BY category)",
        "SUM(SUM(value)) OVER (PARTITION BY category)",
        "MAX(SUM(value)) OVER (PARTITION BY category)",
        "AVG(COUNT(value)) OVER (PARTITION BY category)",
        "RANK() OVER (PARTITION BY category ORDER BY SUM(value) DESC)",
        "ROW_NUMBER() OVER (ORDER BY SUM(value) DESC)",
    ],
)
def test_window_over_aggregate(window_expr: str) -> None:
    # window functions are evaluated *after* GROUP BY, on the aggregated rows
    lf = pl.LazyFrame(
        {
            "category": ["A", "A", "A", "B", "B", "C"],
            "grp": ["x", "y", "z", "x", "y", "x"],
            "value": [10, 20, 30, 40, 50, 60],
        }
    )
    assert_sql_matches(
        {"df": lf},
        query=f"""
            SELECT category, grp, SUM(value) AS total, {window_expr} AS win
            FROM df
            GROUP BY category, grp
            ORDER BY category, grp
        """,
        compare_with="duckdb",
    )


def test_window_over_aggregate_partition_by_subset() -> None:
    # the aggregate feeding the window is not itself in the SELECT list
    lf = pl.LazyFrame(
        {
            "category": ["A", "A", "B", "B"],
            "grp": ["x", "y", "x", "y"],
            "value": [10, 20, 30, 40],
        }
    )
    assert_sql_matches(
        {"df": lf},
        query="""
            SELECT category, grp,
                   SUM(value) - AVG(SUM(value)) OVER (PARTITION BY category) AS delta
            FROM df
            GROUP BY category, grp
            ORDER BY category, grp
        """,
        compare_with="duckdb",
    )


def test_window_over_aggregate_having() -> None:
    lf = pl.LazyFrame(
        {
            "category": ["A", "A", "B", "B", "C"],
            "grp": ["x", "y", "x", "y", "x"],
            "value": [10, 20, 30, 40, 50],
        }
    )
    assert_sql_matches(
        {"df": lf},
        query="""
            SELECT category, grp, SUM(value) AS total,
                   AVG(SUM(value)) OVER (PARTITION BY category) AS avg_total
            FROM df
            GROUP BY category, grp
            HAVING SUM(value) > 15
            ORDER BY category, grp
        """,
        compare_with="duckdb",
    )


@pytest.mark.parametrize(
    "order_by",
    [
        "a ASC NULLS LAST",
        "a ASC NULLS FIRST",
        "a DESC NULLS LAST",
        "a DESC NULLS FIRST",
    ],
)
def test_window_order_by_nulls_placement(order_by: str) -> None:
    lf = pl.LazyFrame({"a": [30.0, 40.0, 10.0, None, 20.0, 50.0]})
    assert_sql_matches(
        {"df": lf},
        query=f"""
            SELECT a,
                   ROW_NUMBER() OVER (ORDER BY {order_by}) AS rn,
                   COUNT(*) OVER (ORDER BY {order_by}) AS cnt,
                   SUM(a) OVER (ORDER BY {order_by}) AS total
            FROM df
            ORDER BY rn
        """,
        compare_with="duckdb",
    )


def test_window_order_by_nulls_placement_partitioned() -> None:
    lf = pl.LazyFrame(
        {
            "grp": ["x", "x", "x", "y", "y", "y"],
            "a": [20.0, None, 10.0, None, 40.0, 30.0],
        }
    )
    assert_sql_matches(
        {"df": lf},
        query="""
            SELECT grp, a,
                   ROW_NUMBER() OVER (PARTITION BY grp ORDER BY a NULLS LAST) AS rn
            FROM df
            ORDER BY grp, rn
        """,
        compare_with="duckdb",
    )


def test_window_order_by_nulls_default_placement() -> None:
    # unless stated otherwise, nulls sort last on ASC and first on DESC
    df = pl.DataFrame({"a": [30.0, 10.0, None, 20.0]})
    with pl.SQLContext(df=df, eager=True) as ctx:
        res = ctx.execute(
            """
            SELECT a,
                   ROW_NUMBER() OVER (ORDER BY a) AS asc_rn,
                   ROW_NUMBER() OVER (ORDER BY a DESC) AS desc_rn
            FROM df
            """
        )
    assert res.to_dict(as_series=False) == {
        "a": [30.0, 10.0, None, 20.0],
        "asc_rn": [3, 1, 4, 2],
        "desc_rn": [2, 4, 1, 3],
    }


def test_window_order_by_mixed_directions() -> None:
    df = pl.DataFrame({"a": [1.0, None, 1.0, None], "b": [2, 1, None, 2]})
    query = """
        SELECT
            a,
            b,
            ROW_NUMBER() OVER (ORDER BY a NULLS LAST, b NULLS FIRST) AS x,
            ROW_NUMBER() OVER (ORDER BY a DESC, b) AS y,
            SUM(b) OVER (ORDER BY a NULLS FIRST, b DESC) AS z
        FROM self
        ORDER BY a, b
    """
    assert_sql_matches(df, query=query, compare_with="duckdb")


@pytest.mark.parametrize(
    "agg",
    [
        "CORR(a, b)",
        "COVAR_POP(a, b)",
        "COVAR_SAMP(a, b)",
        "QUANTILE_CONT(a, 0.5)",
        "QUANTILE_DISC(a, 0.5)",
        "STRING_AGG(g, '-')",
    ],
)
def test_window_multi_arg_aggregate_partition_by(agg: str) -> None:
    lf = pl.LazyFrame(
        {
            "i": [0, 1, 2, 3, 4],
            "g": ["a", "a", "a", "b", "b"],
            "a": [1, 2, 3, 4, 5],
            "b": [1, 3, 2, 10, 20],
        }
    )
    assert_sql_matches(
        {"df": lf},
        query=f"""
            SELECT i, g, {agg} OVER (PARTITION BY g) AS res
            FROM df
            ORDER BY i
        """,
        compare_with="duckdb",
    )


def test_window_approx_quantile_partition_by() -> None:
    # not compared against a reference backend: other engines use a different sketch
    lf = pl.LazyFrame(
        {
            "i": [0, 1, 2, 3, 4],
            "g": ["a", "a", "a", "b", "b"],
            "a": [1, 2, 3, 4, 5],
        }
    )
    assert_sql_matches(
        {"df": lf},
        query="""
            SELECT i, g, APPROX_QUANTILE(a, 0.5) OVER (PARTITION BY g) AS res
            FROM df
            ORDER BY i
        """,
        compare_with=None,
        expected={
            "i": [0, 1, 2, 3, 4],
            "g": ["a", "a", "a", "b", "b"],
            "res": [2, 2, 2, 5, 5],
        },
    )


def test_window_array_agg_partition_by() -> None:
    lf = pl.LazyFrame(
        {
            "i": [0, 1, 2, 3, 4],
            "g": ["a", "a", "a", "b", "b"],
            "a": [1, 2, 3, 4, 5],
        }
    )
    assert_sql_matches(
        lf,
        query="SELECT i, ARRAY_AGG(a) OVER (PARTITION BY g) AS res FROM self ORDER BY i",
        compare_with=None,
        expected={
            "i": [0, 1, 2, 3, 4],
            "res": [[1, 2, 3], [1, 2, 3], [1, 2, 3], [4, 5], [4, 5]],
        },
    )


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("nulls_last", [False, True])
def test_window_order_by_nulls_multiple_keys_29390(
    descending: bool, nulls_last: bool
) -> None:
    df = pl.DataFrame(
        {
            "grp": ["x", "x", "x", "y", "y", "y"],
            "a": [20.0, None, 10.0, None, 40.0, 30.0],
        }
    )
    opts = (
        f"{'DESC' if descending else 'ASC'} NULLS {'LAST' if nulls_last else 'FIRST'}"
    )
    single = df.sql(
        f"SELECT a, ROW_NUMBER() OVER (ORDER BY a {opts}) AS rn FROM self ORDER BY rn"
    )
    multi_query = f"SELECT a, ROW_NUMBER() OVER (ORDER BY a {opts}, grp {opts}) AS rn FROM self ORDER BY rn"
    assert_sql_matches(df, query=multi_query, compare_with="sqlite")
    # nulls land in the same rows with or without the tiebreak key
    multi = df.sql(multi_query)
    assert multi["a"].is_null().to_list() == single["a"].is_null().to_list()


@pytest.mark.parametrize(
    "order_by",
    [
        "a, CAST(0 AS BIGINT)",
        "a, 1",
        "CASE WHEN a > 1 THEN 1 ELSE 0 END, a",
    ],
)
def test_window_order_by_scalar_and_literal_keys(order_by: str) -> None:
    df = pl.DataFrame({"a": [3, 1, 2]})
    assert_sql_matches(
        df,
        query=f"SELECT a, ROW_NUMBER() OVER (ORDER BY {order_by}) AS rn FROM self ORDER BY a",
        compare_with="sqlite",
        engines=["in-memory", "streaming"],
    )


@pytest.fixture
def df_window() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7],
            "g": [1, 1, 1, 2, 2, None, None],
            "x": [5, 3, None, 2, 2, 4, None],
        }
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT id, SUM(x) OVER (w ORDER BY id) AS a FROM t WINDOW w AS (PARTITION BY g)",
        "SELECT id, RANK() OVER (w ORDER BY id DESC) AS a FROM t WINDOW w AS (PARTITION BY g)",
        "SELECT id, LAG(x) OVER (w ORDER BY id) AS a FROM t WINDOW w AS (PARTITION BY g)",
        "SELECT id, COUNT(*) OVER w AS a, COUNT(x) OVER w AS b, SUM(x) OVER w AS c FROM t WINDOW w AS (PARTITION BY g ORDER BY id)",
        "SELECT id, ROW_NUMBER() OVER v AS a FROM t WINDOW w AS (PARTITION BY g), v AS (w ORDER BY id DESC)",
        "SELECT id, SUM(x) OVER (w ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS a FROM t WINDOW w AS (PARTITION BY g ORDER BY id)",
    ],
)
def test_window_named_window_extended(df_window: pl.DataFrame, query: str) -> None:
    assert_sql_matches(
        {"t": df_window}, query=query, compare_with="duckdb", check_row_order=False
    )


@pytest.mark.parametrize(
    ("query", "error_type", "error"),
    [
        (
            "SELECT SUM(x) OVER (w PARTITION BY id) FROM t WINDOW w AS (PARTITION BY g)",
            SQLSyntaxError,
            "cannot override PARTITION BY of window 'w'",
        ),
        (
            "SELECT SUM(x) OVER (w ORDER BY x) FROM t WINDOW w AS (ORDER BY id)",
            SQLSyntaxError,
            "cannot override ORDER BY of window 'w'",
        ),
        (
            "SELECT SUM(x) OVER (w ORDER BY id) FROM t WINDOW w AS (ROWS UNBOUNDED PRECEDING)",
            SQLSyntaxError,
            "cannot copy window 'w' because it has a frame clause",
        ),
        (
            "SELECT SUM(x) OVER v FROM t WINDOW v AS (w ORDER BY id)",
            SQLInterfaceError,
            "named window 'w' was not found",
        ),
    ],
)
def test_window_named_window_errors(
    df_window: pl.DataFrame, query: str, error_type: type[Exception], error: str
) -> None:
    with pytest.raises(error_type, match=error):
        pl.SQLContext(t=df_window).execute(query, eager=True)


def test_window_last_value(df_window: pl.DataFrame) -> None:
    query = """
        SELECT
            id,
            LAST_VALUE(x) OVER (PARTITION BY g) AS a,
            LAST_VALUE(x) OVER () AS b,
            LAST_VALUE(x) OVER (PARTITION BY g ORDER BY id) AS c,
            LAST_VALUE(x) OVER (
                ORDER BY id DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
            ) AS d
        FROM t
        ORDER BY id
    """
    assert_sql_matches(
        {"t": df_window},
        query=query,
        compare_with=None,
        expected={
            "id": [1, 2, 3, 4, 5, 6, 7],
            "a": [None, None, None, 2, 2, None, None],
            "b": [None] * 7,
            "c": [5, 3, None, 2, 2, 4, None],
            "d": [5, 3, None, 2, 2, 4, None],
        },
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT LAST_VALUE(x) OVER () AS a FROM t",
        "SELECT FIRST_VALUE(x) OVER () AS a FROM t",
        "SELECT SUM(x) OVER () AS a FROM t",
        "SELECT COUNT(*) OVER () AS a FROM t",
        "SELECT AVG(x) OVER w AS a FROM t WINDOW w AS ()",
        "SELECT 1 + MAX(x) OVER () AS a FROM t",
        "SELECT LAST_VALUE(x) OVER (PARTITION BY 1) AS a FROM t",
        "SELECT FIRST_VALUE(x) OVER (PARTITION BY 'a') AS a FROM t",
        "SELECT COUNT(*) OVER (PARTITION BY 1 + 1) AS a FROM t",
        "SELECT LAST_VALUE(x) OVER (PARTITION BY LOWER('A')) AS a FROM t",
        "SELECT LAST_VALUE(x) OVER (PARTITION BY ABS(1)) AS a FROM t",
        "SELECT LAST_VALUE(x) OVER (PARTITION BY COALESCE(NULL, 1)) AS a FROM t",
        "SELECT * REPLACE (SUM(x) OVER () AS x) FROM t",
        "SELECT NTH_VALUE(x, 2) OVER () AS a FROM t",
        # a window over aggregates makes the query an aggregation, with one row
        "SELECT SUM(SUM(x)) OVER () AS a FROM t",
        "SELECT NTH_VALUE(SUM(x), 1) OVER () AS a FROM t",
        "SELECT AVG(MAX(x)) OVER () AS a FROM t",
        "SELECT APPROX_QUANTILE(SUM(x), 0.5) OVER () AS a FROM t",
        "SELECT CORR(SUM(x), SUM(x)) OVER () AS a FROM t",
        # so does an aggregate next to a window, which then reads that one row
        "SELECT SUM(x) AS s, COUNT(*) OVER () AS a FROM t",
        "SELECT COUNT(*) AS c, ROW_NUMBER() OVER () AS a FROM t",
        "SELECT RANK() OVER (ORDER BY SUM(x)) AS a FROM t",
        "SELECT 1 AS one, MAX(x) AS m, LAG(MAX(x), 1, 0) OVER (ORDER BY MAX(x)) AS a FROM t",
    ],
)
@pytest.mark.parametrize("n_rows", [0, 3])
def test_window_over_whole_frame_row_count(query: str, n_rows: int) -> None:
    df = pl.DataFrame({"x": [7, 8, 9][:n_rows]}, schema={"x": pl.Int64})
    assert_sql_matches(
        {"t": df},
        query=query,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "partition_by",
    ["COUNT(*)", "COUNT(*) > 1", "1, COUNT(*)"],
)
def test_window_partition_by_aggregate_after_group_by(partition_by: str) -> None:
    df = pl.DataFrame({"g": [1, 2, 2, 3, 3, 3]})
    assert_sql_matches(
        df,
        query=f"""
            SELECT g, ROW_NUMBER() OVER (PARTITION BY {partition_by} ORDER BY g) AS r
            FROM self GROUP BY g ORDER BY g
        """,
        compare_with="duckdb",
    )


@pytest.fixture
def df_grouped() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "g": [1, 1, 1, 2, 2, 3, 3, None],
            "h": ["a", "b", "a", "a", "b", "a", None, "b"],
            "x": [5, 3, None, 2, 4, 1, 1, 6],
        }
    )


@pytest.mark.parametrize(
    "window",
    [
        # group keys
        "SUM(g) OVER ()",
        "MAX(g) OVER (ORDER BY g DESC)",
        "COUNT(g) OVER (ORDER BY g ROWS BETWEEN 1 PRECEDING AND CURRENT ROW)",
        "LAST_VALUE(g) OVER (ORDER BY g ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)",
        "COUNT(*) OVER ()",
        "COUNT(*) FILTER (WHERE g > 1) OVER ()",
        # aggregates
        "SUM(COUNT(*)) OVER ()",
        "SUM(COUNT(*)) OVER (PARTITION BY MAX(x) > 4)",
        "SUM(SUM(x)) FILTER (WHERE COUNT(*) > 2) OVER ()",
        "SUM(g * COUNT(*)) OVER (ORDER BY g)",
        "SUM(x) * 100 / SUM(SUM(x)) OVER ()",
        "AVG(SUM(x)) OVER (ORDER BY COUNT(*))",
        "LAG(COUNT(*)) OVER (ORDER BY g)",
        "LEAD(SUM(x), 1, 0) OVER (ORDER BY g)",
        "FIRST_VALUE(g) OVER (ORDER BY COUNT(*) DESC, g)",
        "NTH_VALUE(SUM(x), 2) OVER (ORDER BY g)",
        # ties of an aggregate ORDER BY key
        "RANK() OVER (ORDER BY COUNT(*) DESC)",
        "DENSE_RANK() OVER (ORDER BY COUNT(*))",
        "PERCENT_RANK() OVER (ORDER BY COUNT(*))",
        "CUME_DIST() OVER (ORDER BY COUNT(*))",
        "RANK() OVER (ORDER BY COUNT(*), MAX(h) DESC)",
    ],
)
def test_window_over_grouped_rows(df_grouped: pl.DataFrame, window: str) -> None:
    assert_sql_matches(
        {"t": df_grouped},
        query=f"SELECT g, {window} AS w FROM t GROUP BY g ORDER BY g",
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        """
        SELECT g, h, COUNT(*) AS c, SUM(COUNT(*)) OVER (PARTITION BY g) AS w
        FROM t GROUP BY g, h ORDER BY g, h
        """,
        """
        SELECT g, h, RANK() OVER (PARTITION BY h ORDER BY SUM(x) DESC) AS w
        FROM t GROUP BY g, h ORDER BY g, h
        """,
        "SELECT g AS k, SUM(g) OVER (ORDER BY g) AS w FROM t GROUP BY k ORDER BY k",
        "SELECT g % 2 AS k, SUM(g % 2) OVER () AS w FROM t GROUP BY g % 2 ORDER BY k",
        """
        SELECT g, RANK() OVER (ORDER BY SUM(x)) AS w
        FROM t GROUP BY g HAVING COUNT(*) > 1 ORDER BY g
        """,
        """
        SELECT g, h, SUM(g) OVER () AS w
        FROM t GROUP BY GROUPING SETS ((g), (h)) ORDER BY g, h
        """,
        """
        SELECT g, h, RANK() OVER (PARTITION BY GROUPING(g, h) ORDER BY SUM(x) DESC) AS w
        FROM t GROUP BY ROLLUP(g, h) ORDER BY g, h, w
        """,
        # SELECT aliases of aggregates in a window of the ORDER BY
        """
        SELECT g, COUNT(*) AS n
        FROM t GROUP BY g ORDER BY LAG(n, 1, 0) OVER (ORDER BY g) DESC, g
        """,
        """
        SELECT g, SUM(x) AS s
        FROM t GROUP BY g ORDER BY SUM(s) OVER (ORDER BY g DESC), g
        """,
    ],
)
def test_window_over_grouped_rows_queries(df_grouped: pl.DataFrame, query: str) -> None:
    assert_sql_matches(
        {"t": df_grouped},
        query=query,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT SUM(SUM(x)) OVER () FROM t",
        "SELECT COUNT(COUNT(*)) OVER () FROM t",
        "SELECT g, SUM(SUM(x)) OVER () FROM t GROUP BY g ORDER BY g",
        """
        SELECT g, SUM(COUNT(*)) OVER (PARTITION BY GROUPING(g))
        FROM t GROUP BY ROLLUP(g) ORDER BY g
        """,
    ],
)
def test_window_over_aggregates_unaliased(df_grouped: pl.DataFrame, query: str) -> None:
    assert_sql_matches(
        {"t": df_grouped},
        query=query,
        compare_with="duckdb",
        check_column_names=False,
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT x, SUM((SELECT 2)) OVER () AS w FROM t ORDER BY x",
        "SELECT x, COUNT((SELECT 2)) OVER (ORDER BY x) AS w FROM t ORDER BY x",
        "SELECT x, LAG((SELECT 2)) OVER (ORDER BY x) AS w FROM t ORDER BY x",
        "SELECT g, SUM((SELECT 2)) OVER () AS w FROM t GROUP BY g ORDER BY g",
        """
        SELECT g, LAG((SELECT 2) + COUNT(*)) OVER (ORDER BY g) AS w
        FROM t GROUP BY g ORDER BY g
        """,
        "SELECT COUNT(*) AS c, SUM((SELECT 2)) OVER () AS w FROM t",
        "SELECT g, SUM(MAX(g + (SELECT 2))) OVER () AS w FROM t GROUP BY g ORDER BY g",
        "SELECT SUM(MAX(g + (SELECT 2))) OVER () AS w FROM t",
        """
        SELECT g, SUM(MAX(g + ARRAY_LENGTH(ARRAY_REVERSE((SELECT ARRAY[1, 2])))))
            OVER () AS w
        FROM t GROUP BY g ORDER BY g
        """,
        "SELECT SUM(MAX(g + ARRAY_LENGTH(ARRAY_REVERSE((SELECT ARRAY[1, 2]))))) OVER () AS w FROM t",
        "SELECT x, SUM(ABS(CAST(1 IN (SELECT x FROM t) AS INT))) OVER () AS w FROM t ORDER BY x",
    ],
)
def test_window_of_scalar_subquery(query: str) -> None:
    # A scalar subquery has its value on every row of the window.
    df = pl.DataFrame({"g": [1, 1, 2], "x": [3, 1, 2]})
    assert_sql_matches(
        {"t": df},
        query=query,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    ("query", "error"),
    [
        (
            "SELECT g, SUM(x) OVER () FROM t GROUP BY g",
            "'x' should participate in the GROUP BY clause",
        ),
        (
            "SELECT g, RANK() OVER (ORDER BY x) FROM t GROUP BY g",
            "'x' should participate in the GROUP BY clause",
        ),
        (
            "SELECT SUM(x), SUM(x) OVER () FROM t",
            "'x' should participate in the GROUP BY clause",
        ),
        (
            "SELECT g, SUM(SUM(COUNT(*))) OVER () FROM t GROUP BY g",
            "aggregate function calls cannot be nested",
        ),
        (
            "SELECT g, SUM(MAX(ARRAY_LENGTH(ARRAY_REVERSE(ARRAY_AGG(x))))) OVER () FROM t GROUP BY g",
            "aggregate function calls cannot be nested",
        ),
    ],
)
def test_window_over_grouped_rows_errors(
    df_grouped: pl.DataFrame, query: str, error: str
) -> None:
    with pytest.raises(SQLSyntaxError, match=error):
        df_grouped.sql(query.replace("FROM t", "FROM self"))


@pytest.mark.parametrize(
    "frame",
    [
        "ROWS 2 PRECEDING",
        "ROWS BETWEEN 1 PRECEDING AND CURRENT ROW",
        "ROWS BETWEEN CURRENT ROW AND CURRENT ROW",
        "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
        "GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW",
    ],
)
def test_window_last_value_frame_ends_at_current_row(
    df_window: pl.DataFrame, frame: str
) -> None:
    query = f"SELECT id, LAST_VALUE(x) OVER (PARTITION BY g ORDER BY id {frame}) AS a FROM t"
    assert_sql_matches(
        {"t": df_window}, query=query, compare_with="duckdb", check_row_order=False
    )


@pytest.mark.parametrize(
    ("window_fn", "error"),
    [
        ("STDDEV(x) OVER (ORDER BY id)", "STDDEV with ORDER BY in OVER"),
        ("VARIANCE(x) OVER w", "VARIANCE with ORDER BY in OVER"),
        ("STDDEV_POP(x) OVER (ORDER BY id)", "STDDEV_POP with ORDER BY in OVER"),
        ("VAR_POP(x) OVER w", "VAR_POP with ORDER BY in OVER"),
        ("MEDIAN(x) OVER (w)", "MEDIAN with ORDER BY in OVER"),
        ("STRING_AGG(x, ',') OVER (ORDER BY id)", "STRING_AGG with ORDER BY in OVER"),
        ("LAST(x) OVER (ORDER BY id)", "LAST with ORDER BY in OVER"),
        ("COUNT(DISTINCT x) OVER (ORDER BY id)", "COUNT with ORDER BY in OVER"),
        (
            "SUM(x) OVER (PARTITION BY g ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW)",
            "SUM with a ROWS window frame but no ORDER BY is not supported",
        ),
        (
            "SUM(DISTINCT x) OVER (PARTITION BY g)",
            r"SUM\(DISTINCT ...\) is not supported with this OVER clause",
        ),
        ("AVG(DISTINCT x) OVER w", r"AVG\(DISTINCT ...\) is not supported"),
        (
            "COUNT(x) OVER (ORDER BY id ROWS BETWEEN 1 FOLLOWING AND 2 FOLLOWING)",
            "COUNT with window frame 'ROWS BETWEEN 1 FOLLOWING AND 2 FOLLOWING' "
            "is not supported",
        ),
        (
            "LAST_VALUE(x) OVER (ORDER BY id RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING)",
            "LAST_VALUE with window frame 'RANGE BETWEEN 1 PRECEDING AND 1 FOLLOWING' "
            "is not supported",
        ),
        (
            "NTH_VALUE(x, 2) OVER (ORDER BY id GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW)",
            "NTH_VALUE with window frame 'GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW' "
            "is not supported",
        ),
        (
            "FIRST_VALUE(x) OVER (PARTITION BY g ROWS 1 PRECEDING)",
            "FIRST_VALUE with a ROWS window frame but no ORDER BY is not supported",
        ),
    ],
)
def test_window_unsupported_shapes(
    df_window: pl.DataFrame, window_fn: str, error: str
) -> None:
    query = f"SELECT id, {window_fn} AS a FROM t WINDOW w AS (ORDER BY id)"
    with pytest.raises(SQLInterfaceError, match=error):
        pl.SQLContext(t=df_window).execute(query, eager=True)


@pytest.fixture
def df_frames() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6, 7, 8, 9],
            "g": [1, 1, 1, 1, 2, 2, 2, None, None],
            "o": [2, 1, 1, None, 5, 5, None, 1, 1],
            "x": [10, None, 20, 5, 1, None, 4, None, 7],
            "f": [1.5, 2.5, None, -1.0, 0.5, 2.0, None, None, 3.0],
            "s": ["b", "a", None, "c", "z", None, "x", None, "q"],
        }
    )


# Frames that start or end at the peers of the current row.
PEER_FRAMES = [
    "",
    "RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW",
    "GROUPS UNBOUNDED PRECEDING",
    "RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING",
    "GROUPS BETWEEN CURRENT ROW AND CURRENT ROW",
    "RANGE BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING",
]
# ROWS frames depend on the order of peers, so they get an ORDER BY without ties.
ROWS_FRAMES = [
    "ROWS UNBOUNDED PRECEDING",
    "ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING",
    "ROWS BETWEEN CURRENT ROW AND CURRENT ROW",
    "ROWS 2 PRECEDING",
]


@pytest.mark.parametrize(
    ("frame", "order_by"),
    [
        *(
            (frame, order_by)
            for frame in PEER_FRAMES
            for order_by in ("o", "o DESC, x")
        ),
        *(
            (frame, order_by)
            for frame in ROWS_FRAMES
            for order_by in ("o, id", "o DESC, id DESC")
        ),
    ],
)
@pytest.mark.parametrize("partition_by", ["", "PARTITION BY g"])
def test_window_aggregate_frames(
    df_frames: pl.DataFrame, frame: str, order_by: str, partition_by: str
) -> None:
    aggs = ["SUM(x)", "COUNT(x)", "COUNT(*)", "MIN(x)", "MAX(x)", "AVG(x)", "AVG(f)"]
    if frame not in ("ROWS BETWEEN CURRENT ROW AND CURRENT ROW", "ROWS 2 PRECEDING"):
        # There is no rolling MIN/MAX of strings yet
        aggs += ["MIN(s)", "MAX(s)"]
    select = ", ".join(f"{agg} OVER w AS a{i}" for i, agg in enumerate(aggs))
    assert_sql_matches(
        {"t": df_frames},
        query=f"""
            SELECT id, {select} FROM t
            WINDOW w AS ({partition_by} ORDER BY {order_by} {frame})
            ORDER BY id
        """,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "window_fn",
    [
        "SUM(1) OVER (ORDER BY o)",
        "SUM(2) OVER (PARTITION BY g ORDER BY o, id ROWS 1 PRECEDING)",
        "COUNT(1) OVER (PARTITION BY g ORDER BY o)",
        "MAX(1) OVER (ORDER BY o RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)",
        "AVG(1) OVER (ORDER BY o)",
        "SUM(x) OVER (ORDER BY 1)",
        "SUM(x) OVER (PARTITION BY g ORDER BY 1, LOWER('A'))",
        "COUNT(*) OVER (ORDER BY 1 RANGE BETWEEN CURRENT ROW AND CURRENT ROW)",
        "SUM(x) OVER (PARTITION BY g RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)",
        "AVG(DISTINCT x) OVER (PARTITION BY g)",
        "MAX(DISTINCT x) OVER (ORDER BY o)",
        "SUM(1) FILTER (WHERE TRUE) OVER ()",
        "COUNT(*) FILTER (WHERE TRUE) OVER (PARTITION BY g)",
        "SUM(1 + 1) OVER (ORDER BY o RANGE BETWEEN CURRENT ROW AND CURRENT ROW)",
        "SUM(CAST(x AS DECIMAL(10, 2))) OVER (ORDER BY id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)",
        "COUNT(*) OVER (ORDER BY id ROWS 9223372036854775807 PRECEDING)",
        "SUM(x) OVER (ORDER BY id ROWS 9223372036854775807 PRECEDING)",
    ],
)
@pytest.mark.parametrize("n_rows", [0, 9])
def test_window_aggregate_shapes(
    df_frames: pl.DataFrame, window_fn: str, n_rows: int
) -> None:
    assert_sql_matches(
        {"t": df_frames.head(n_rows)},
        query=f"SELECT id, {window_fn} AS a FROM t ORDER BY id",
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "window_fn",
    [
        "SUM(1) OVER ()",
        "SUM(1) FILTER (WHERE TRUE) OVER ()",
        "COUNT(*) FILTER (WHERE TRUE) OVER ()",
        "SUM(1 + 1) OVER ()",
        "AVG(1 + 1) OVER ()",
        "SUM(1) OVER (ORDER BY id)",
        "SUM(x) OVER ()",
        "SUM(SUM(x)) OVER ()",
        "COUNT(COUNT(*)) OVER ()",
    ],
)
@pytest.mark.parametrize("n_rows", [0, 3])
def test_window_aggregate_output_height(
    df_frames: pl.DataFrame, window_fn: str, n_rows: int
) -> None:
    assert_sql_matches(
        {"t": df_frames.head(n_rows)},
        query=f"SELECT {window_fn} AS a FROM t",
        compare_with="duckdb",
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


def test_window_avg_of_large_integers() -> None:
    df = pl.DataFrame(
        {"id": [1, 2, 3], "x": [2_000_000_000, 2_000_000_000, 2_000_000_000]},
        schema_overrides={"x": pl.Int32},
    )
    assert_sql_matches(
        {"t": df},
        query="""
            SELECT
              id,
              AVG(x) OVER (ORDER BY id) AS a,
              AVG(x) OVER (ORDER BY id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) AS b,
              AVG(x) OVER (ORDER BY id ROWS 1 PRECEDING) AS c
            FROM t ORDER BY id
        """,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


# ROWS frames for FIRST_VALUE, LAST_VALUE and NTH_VALUE, including empty frames.
VALUE_ROWS_FRAMES = [
    "ROWS UNBOUNDED PRECEDING",
    "ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING",
    "ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING",
    "ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING",
    "ROWS BETWEEN 3 FOLLOWING AND 1 FOLLOWING",
    "ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING",
    "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING",
    "ROWS BETWEEN 9223372036854775807 PRECEDING AND 9223372036854775807 FOLLOWING",
]


@pytest.mark.parametrize(
    ("frame", "order_by", "values"),
    [
        # With peers in the frame, read the ORDER BY key, which peers share.
        *(
            (frame, order_by, "o")
            for frame in PEER_FRAMES
            for order_by in ("o", "o DESC")
        ),
        *(
            (frame, order_by, value)
            for frame in VALUE_ROWS_FRAMES
            for order_by in ("o, id", "o DESC, id DESC")
            for value in ("x", "s")
        ),
    ],
)
@pytest.mark.parametrize("partition_by", ["", "PARTITION BY g"])
def test_window_value_frames(
    df_frames: pl.DataFrame, frame: str, order_by: str, values: str, partition_by: str
) -> None:
    funcs = [
        f"FIRST_VALUE({values})",
        f"LAST_VALUE({values})",
        f"NTH_VALUE({values}, 2)",
        f"NTH_VALUE({values}, 4)",
    ]
    select = ", ".join(f"{func} OVER w AS a{i}" for i, func in enumerate(funcs))
    assert_sql_matches(
        {"t": df_frames},
        query=f"""
            SELECT id, {select} FROM t
            WINDOW w AS ({partition_by} ORDER BY {order_by} {frame})
            ORDER BY id
        """,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "frame",
    [
        "RANGE 1 PRECEDING",
        "RANGE BETWEEN CURRENT ROW AND 2 FOLLOWING",
        "RANGE BETWEEN 1 PRECEDING AND 3 FOLLOWING",
        "RANGE BETWEEN UNBOUNDED PRECEDING AND 1 FOLLOWING",
        "RANGE BETWEEN 3 PRECEDING AND UNBOUNDED FOLLOWING",
    ],
)
@pytest.mark.parametrize("order", ["o", "o DESC NULLS LAST", "o NULLS FIRST"])
def test_window_range_offsets(df_frames: pl.DataFrame, frame: str, order: str) -> None:
    assert_sql_matches(
        {"t": df_frames},
        query=f"""
            SELECT
              id,
              SUM(x) OVER (PARTITION BY g ORDER BY {order} {frame}) AS s,
              AVG(x) OVER (PARTITION BY g ORDER BY {order} {frame}) AS a,
              COUNT(x) OVER (ORDER BY {order} {frame}) AS c,
              COUNT(*) OVER (ORDER BY {order} {frame}) AS n,
              MIN(f) OVER (PARTITION BY g ORDER BY {order} {frame}) AS lo,
              MAX(x) OVER (ORDER BY {order} {frame}) AS hi
            FROM t ORDER BY id
        """,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "frame",
    [
        "RANGE BETWEEN INTERVAL 2 DAY PRECEDING AND CURRENT ROW",
        "RANGE BETWEEN INTERVAL 1 DAY PRECEDING AND INTERVAL 1 WEEK FOLLOWING",
        "RANGE BETWEEN CURRENT ROW AND INTERVAL 2 DAY FOLLOWING",
    ],
)
@pytest.mark.parametrize("order", ["d", "d DESC", "ts", "ts DESC"])
def test_window_range_interval_offsets(frame: str, order: str) -> None:
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "d": [
                date(2024, 1, 1),
                date(2024, 1, 3),
                date(2024, 1, 3),
                None,
                date(2024, 1, 9),
            ],
            "x": [1, 2, 4, 8, 16],
        }
    ).with_columns(ts=pl.col("d").cast(pl.Datetime("us")))
    assert_sql_matches(
        {"t": df},
        query=f"SELECT id, SUM(x) OVER (ORDER BY {order} {frame}) AS s FROM t ORDER BY id",
        compare_with="duckdb",
    )


def test_window_range_calendar_offsets() -> None:
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "d": [date(2024, 1, 31), date(2024, 2, 29), None, date(2024, 3, 30)],
            "x": [1, 2, 4, 8],
        }
    )
    assert_sql_matches(
        {"t": df},
        query="""
            SELECT id, SUM(x) OVER (ORDER BY d RANGE INTERVAL 1 MONTH PRECEDING) AS s
            FROM t ORDER BY id
        """,
        compare_with="duckdb",
    )
    with pytest.raises(SQLInterfaceError, match="INTERVAL offset is not supported"):
        df.sql(
            "SELECT SUM(x) OVER (ORDER BY d RANGE BETWEEN CURRENT ROW "
            "AND INTERVAL 1 MONTH FOLLOWING) FROM self"
        )


def test_window_range_offset_edges() -> None:
    def sums(k: pl.Series | list[int], frame: str) -> list[int]:
        df = pl.DataFrame({"k": k, "v": [1, 2, 4]})
        return df.sql(f"SELECT SUM(v) OVER (ORDER BY k {frame}) AS s FROM self")[
            "s"
        ].to_list()

    lowest = -(2**63)
    frame = "DESC RANGE 1 PRECEDING"
    assert sums([lowest, lowest + 1, 0], frame) == [3, 2, 4]
    # an interval below the precision of the key reaches the peers only
    ms = pl.Series([0, 0, 1], dtype=pl.Datetime("ms"))
    frame = "RANGE BETWEEN CURRENT ROW AND INTERVAL 1 MICROSECOND FOLLOWING"
    assert sums(ms, frame) == [3, 3, 4]

    df = pl.DataFrame({"k": [1, 2], "s": ["b", "a"]})
    with pytest.raises(SQLInterfaceError, match="needs a number value"):
        df.sql("SELECT MIN(s) OVER (ORDER BY k RANGE 1 PRECEDING) FROM self")
    with pytest.raises(SQLInterfaceError, match="INTERVAL offset is not supported"):
        sums(ms, "RANGE INTERVAL 1 MONTH PRECEDING")
    # a calendar day in a time zone is not a fixed duration
    with pytest.raises(SQLInterfaceError, match="INTERVAL offset is not supported"):
        sums(
            ms.dt.replace_time_zone("Europe/Amsterdam"),
            "RANGE INTERVAL 1 DAY PRECEDING",
        )
    tz_sums = sums(
        ms.dt.replace_time_zone("Europe/Amsterdam"), "RANGE INTERVAL 1 HOUR PRECEDING"
    )
    assert tz_sums == [3, 3, 7]
    with pytest.raises(SQLInterfaceError, match="number offset over a number"):
        sums([0, 1, 2], "RANGE INTERVAL 1 DAY PRECEDING")


@pytest.mark.parametrize(
    "frame",
    [
        "GROUPS BETWEEN 1 PRECEDING AND CURRENT ROW",
        "RANGE BETWEEN 2 PRECEDING AND CURRENT ROW",
    ],
)
def test_window_last_value_range_offset_start(
    df_frames: pl.DataFrame, frame: str
) -> None:
    assert_sql_matches(
        {"t": df_frames},
        query=f"""
            SELECT id, LAST_VALUE(o) OVER (PARTITION BY g ORDER BY o {frame}) AS a
            FROM t ORDER BY id
        """,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "window_fn",
    [
        "FIRST_VALUE(1) OVER ()",
        "LAST_VALUE(1) OVER (ORDER BY id)",
        "LAST_VALUE('a') OVER (ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING)",
        "FIRST_VALUE(1 + 1) OVER (ORDER BY id ROWS BETWEEN 2 FOLLOWING AND 3 FOLLOWING)",
        "NTH_VALUE(1, 2) OVER ()",
        "NTH_VALUE(1, 2) OVER (ORDER BY id)",
        "NTH_VALUE(1, 4) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)",
        "LAG(1) OVER (ORDER BY id)",
        "LAG(1, 1, 99) OVER (ORDER BY id)",
        "LEAD('a', 2) OVER (ORDER BY id)",
    ],
)
@pytest.mark.parametrize("n_rows", [0, 3])
def test_window_value_of_scalar(
    df_frames: pl.DataFrame, window_fn: str, n_rows: int
) -> None:
    assert_sql_matches(
        {"t": df_frames.head(n_rows)},
        query=f"SELECT {window_fn} AS a FROM t",
        compare_with="duckdb",
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    ("query", "error"),
    [
        ("SELECT NTH_VALUE(x, 2) FROM t", "NTH_VALUE requires an OVER clause"),
        (
            "SELECT NTH_VALUE(x, 0) OVER (ORDER BY id) FROM t",
            "NTH_VALUE expects a positive integer literal as the position",
        ),
        (
            "SELECT FIRST_VALUE(x) OVER (ORDER BY id ROWS BETWEEN 1 FOLLOWING AND CURRENT ROW) FROM t",
            "invalid window frame 'ROWS BETWEEN 1 FOLLOWING AND CURRENT ROW'",
        ),
        (
            "SELECT LAST_VALUE(x) OVER (ORDER BY id RANGE BETWEEN CURRENT ROW AND 1 PRECEDING) FROM t",
            "invalid window frame 'RANGE BETWEEN CURRENT ROW AND 1 PRECEDING'",
        ),
        (
            "SELECT LAST_VALUE(x) OVER (ORDER BY id GROUPS BETWEEN -1 PRECEDING AND CURRENT ROW) FROM t",
            "window frame offset must be a non-negative integer",
        ),
        (
            "SELECT LAST_VALUE(x) OVER (ORDER BY id RANGE BETWEEN -1.5 PRECEDING AND CURRENT ROW) FROM t",
            "window frame offset must be a non-negative literal",
        ),
        (
            "SELECT LAST_VALUE(x) OVER (ORDER BY id RANGE BETWEEN x PRECEDING AND CURRENT ROW) FROM t",
            "window frame offset must be a non-negative literal",
        ),
        (
            "SELECT FIRST_VALUE(x) OVER (ORDER BY id RANGE BETWEEN CURRENT ROW AND NULL FOLLOWING) FROM t",
            "window frame offset must be a non-negative literal",
        ),
        (
            "SELECT LAST_VALUE(x) OVER (ORDER BY id RANGE BETWEEN TRUE PRECEDING AND CURRENT ROW) FROM t",
            "window frame offset must be a non-negative literal",
        ),
        (
            "SELECT LAST_VALUE(x) OVER (ORDER BY id RANGE BETWEEN DATE '2024-01-01' PRECEDING AND CURRENT ROW) FROM t",
            "window frame offset must be a non-negative literal",
        ),
        (
            "SELECT LAST_VALUE(x) OVER (ORDER BY id RANGE BETWEEN (1 - 2) PRECEDING AND CURRENT ROW) FROM t",
            "window frame offset must be a non-negative literal",
        ),
        (
            "SELECT LAST_VALUE(x) OVER (ORDER BY id RANGE BETWEEN CAST(-1 AS BIGINT) PRECEDING AND CURRENT ROW) FROM t",
            "window frame offset must be a non-negative literal",
        ),
        (
            "SELECT LAST_VALUE(x) OVER (ORDER BY id RANGE BETWEEN -INTERVAL '1 day' PRECEDING AND CURRENT ROW) FROM t",
            "window frame offset must be a non-negative literal",
        ),
    ],
)
def test_window_value_errors(df_frames: pl.DataFrame, query: str, error: str) -> None:
    with pytest.raises(SQLSyntaxError, match=error):
        pl.SQLContext(t=df_frames).execute(query, eager=True)


@pytest.mark.parametrize("partition_by", ["", "PARTITION BY g"])
@pytest.mark.parametrize("order_by", ["id", "o DESC, id DESC"])
def test_window_lag_lead_default(
    df_frames: pl.DataFrame, partition_by: str, order_by: str
) -> None:
    funcs = [
        "LAG(x, 2, 0)",
        "LEAD(x, 1, -1)",
        "LAG(s, 1, 'none')",
        "LEAD(x, 2, x)",
        "LAG(x, 1, NULL)",
        "LAG(x, 0)",
        "LEAD(x, 0, 99)",
        "LAG(x, -1)",
        "LEAD(x, -2, 7)",
        "LAG(x, 100, 3)",
    ]
    select = ", ".join(f"{func} OVER w AS a{i}" for i, func in enumerate(funcs))
    assert_sql_matches(
        {"t": df_frames},
        query=f"""
            SELECT id, {select} FROM t
            WINDOW w AS ({partition_by} ORDER BY {order_by})
            ORDER BY id
        """,
        compare_with="duckdb",
        engines=["in-memory", "streaming"],
    )


def test_window_total(df_frames: pl.DataFrame) -> None:
    assert_sql_matches(
        {"t": df_frames},
        query="""
            SELECT
              id,
              TOTAL(x) OVER (ORDER BY o NULLS LAST) AS a,
              TOTAL(x) OVER (PARTITION BY g) AS b,
              TOTAL(x) OVER (ORDER BY o NULLS LAST, id ROWS 1 PRECEDING) AS c
            FROM t ORDER BY id
        """,
        compare_with="sqlite",
        check_dtypes=True,
        engines=["in-memory", "streaming"],
    )


def test_window_rolling_min_of_strings_unsupported(df_frames: pl.DataFrame) -> None:
    query = "SELECT MIN(s) OVER (ORDER BY id ROWS 2 PRECEDING) FROM t"
    with pytest.raises(InvalidOperationError, match="rolling_min"):
        pl.SQLContext(t=df_frames).execute(query, eager=True)


EMPTY_FRAME = (None, 0, 0, None, None)


@pytest.mark.parametrize(
    ("frame", "expected"),
    [
        (
            "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING",
            [
                EMPTY_FRAME,
                (10, 1, 1, 10, 10.0),
                (10, 1, 2, 10, 10.0),
                (40, 2, 3, 30, 20.0),
                EMPTY_FRAME,
                (5, 1, 1, 5, 5.0),
            ],
        ),
        (
            "ROWS BETWEEN 2 PRECEDING AND 1 PRECEDING",
            [
                EMPTY_FRAME,
                (10, 1, 1, 10, 10.0),
                (10, 1, 2, 10, 10.0),
                (30, 1, 2, 30, 30.0),
                EMPTY_FRAME,
                (5, 1, 1, 5, 5.0),
            ],
        ),
        # a frame that starts after it ends holds no row
        ("ROWS BETWEEN 1 PRECEDING AND 2 PRECEDING", [EMPTY_FRAME] * 6),
    ],
)
def test_window_frame_ending_before_the_row(
    frame: str, expected: list[tuple[Any, ...]]
) -> None:
    # the rows before the current one, with the values Postgres gives
    df = pl.DataFrame(
        {"g": [1, 1, 1, 1, 2, 2], "t": [1, 2, 3, 4, 1, 2], "v": [10, None, 30, 4, 5, 7]}
    )
    over = f"OVER (PARTITION BY g ORDER BY t {frame})"
    res = df.sql(
        f"""
        SELECT SUM(v) {over} AS s, COUNT(v) {over} AS c, COUNT(*) {over} AS n,
          MAX(v) {over} AS m, AVG(v) {over} AS a
        FROM self ORDER BY g, t
        """
    )
    assert res.rows() == expected


EMPTY_FRAME_ROWS = "ROWS BETWEEN 1 PRECEDING AND 2 PRECEDING"


@pytest.mark.parametrize("where", ["", "WHERE FALSE"])
def test_window_empty_frame_of_aggregate(where: str) -> None:
    # One row, as the inner aggregate gives.
    df = pl.DataFrame({"i": [1, 2, 3]})
    over = f"OVER (ORDER BY 1 {EMPTY_FRAME_ROWS})"
    for func, value in [("SUM", None), ("COUNT", 0)]:
        res = df.sql(f"SELECT {func}(SUM(i)) {over} AS x FROM self {where}")
        expected = pl.DataFrame({"x": [value]}, schema={"x": pl.Int64})
        assert_frame_equal(res, expected)


def test_window_empty_frame_keeps_grouping_check() -> None:
    df = pl.DataFrame({"g": [1, 1, 2], "i": [1, 2, 3]})
    over = f"OVER (ORDER BY g {EMPTY_FRAME_ROWS})"
    with pytest.raises(SQLSyntaxError, match="'i' should participate"):
        df.sql(f"SELECT g, SUM(i) {over} FROM self GROUP BY g")


def test_window_empty_frame_type() -> None:
    df = pl.DataFrame({"g": [1, 2], "f": [1.5, 2.5]})
    over = f"OVER (ORDER BY g {EMPTY_FRAME_ROWS})"
    res = df.sql(f"SELECT MAX(f) {over} AS m, SUM((SELECT 42)) {over} AS s FROM self")
    assert res["m"].dtype == pl.Float64
    assert res["s"].dtype.is_integer()
    assert res.rows() == [(None, None)] * 2

    # COUNT(*) has its usual name.
    assert df.sql(f"SELECT COUNT(*) {over} FROM self").columns == ["len"]

    # Without a schema, the type is known only once the expression is used on a frame.
    res = df.select(pl.sql_expr(f"MAX(f) {over}"))
    assert_frame_equal(res, pl.DataFrame({"f": [None, None]}, schema={"f": pl.Float64}))
