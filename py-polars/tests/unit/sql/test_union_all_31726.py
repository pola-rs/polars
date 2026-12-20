from __future__ import annotations

import pytest

import polars as pl
from polars.exceptions import SQLInterfaceError
from polars.testing import assert_frame_equal


def test_union_all_long_chain_31726() -> None:
    n = 800
    sql = " UNION ALL ".join(f"SELECT {i} AS x" for i in range(n))
    result = pl.SQLContext().execute(sql, eager=False).collect()
    assert result.columns == ["x"]
    assert sorted(result["x"].to_list()) == list(range(n))


def test_union_all_positional_names_and_duplicates_31726() -> None:
    sql = """
        SELECT 1 AS a, 10 AS b
        UNION ALL SELECT 2 AS b, 20 AS a
        UNION ALL SELECT 1 AS c, 10 AS d
        UNION ALL SELECT 3 AS e, 30 AS f
        ORDER BY a
    """
    result = pl.SQLContext().execute(sql, eager=True)
    assert result.columns == ["a", "b"]
    assert result.rows() == [(1, 10), (1, 10), (2, 20), (3, 30)]


def test_union_all_early_width_error_31726() -> None:
    sql = """
        SELECT 1 AS x
        UNION ALL SELECT 2 AS x, 3 AS y
        UNION ALL SELECT * FROM missing_table_31726
    """
    with pytest.raises(SQLInterfaceError, match="UNION requires equal number"):
        pl.SQLContext().execute(sql, eager=False).collect()


def test_union_all_distinct_boundary_31726() -> None:
    sql = """
        SELECT 1 AS x UNION SELECT 1 AS x
        UNION ALL SELECT 1 AS x
        UNION ALL SELECT 1 AS x
    """
    assert pl.SQLContext().execute(sql, eager=True).rows() == [(1,), (1,), (1,)]


def test_union_all_nested_limit_31726() -> None:
    sql = """
        (SELECT 3 AS x UNION ALL SELECT 1 AS x ORDER BY x LIMIT 1)
        UNION ALL SELECT 2 AS x
        UNION ALL SELECT 4 AS x
        ORDER BY x DESC LIMIT 2
    """
    assert pl.SQLContext().execute(sql, eager=True).rows() == [(4,), (2,)]


def test_union_all_intermediate_cast_31726() -> None:
    # A BIGINT above 2**53 can lose precision when cast to DOUBLE before text.
    # Force a binary reference plan with a parenthesized first pair.
    pair = (
        "SELECT CAST(9007199254740993 AS BIGINT) AS x "
        "UNION ALL SELECT CAST(2 AS DOUBLE) AS x"
    )
    tail = " UNION ALL SELECT 'end' AS x ORDER BY x"
    ctx = pl.SQLContext()
    expected = ctx.execute(f"({pair}){tail}", eager=True)
    actual = ctx.execute(pair + tail, eager=True)
    assert_frame_equal(actual, expected)


def test_union_all_by_name_boundary_31726() -> None:
    sql = """
        SELECT 1 AS x UNION ALL BY NAME SELECT 2 AS y
        UNION ALL SELECT 3 AS a, 4 AS b
        UNION ALL SELECT 5 AS c, 6 AS d
    """
    result = pl.SQLContext().execute(sql, eager=True)
    assert result.columns == ["x", "y"]
    assert set(result.rows()) == {(1, None), (None, 2), (3, 4), (5, 6)}
    assert result.height == 4
