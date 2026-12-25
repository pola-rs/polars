from __future__ import annotations

from decimal import Decimal as D
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.exceptions import DuplicateError, SQLInterfaceError, SQLSyntaxError
from polars.testing import assert_frame_equal
from tests.unit.sql.asserts import assert_sql_matches

if TYPE_CHECKING:
    from polars._typing import EngineType

# ---------------------------------------------------------------------------------
# NOTE: 'UNNEST' is available as both a table function and a select-level function
# ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "array_keyword",
    ["ARRAY", ""],
)
def test_unnest_table_function(array_keyword: str) -> None:
    with pl.SQLContext(df=None, eager=True) as ctx:
        res = ctx.execute(
            f"""
            SELECT * FROM
              UNNEST(
                {array_keyword}[1, 2, 3, 4],
                {array_keyword}['ww','xx','yy','zz'],
                {array_keyword}[23.0, 24.5, 28.0, 27.5],
              ) AS tbl (x,y,z);
            """
        )
        assert_frame_equal(
            res,
            pl.DataFrame(
                {
                    "x": [1, 2, 3, 4],
                    "y": ["ww", "xx", "yy", "zz"],
                    "z": [D("23.0"), D("24.5"), D("28.0"), D("27.5")],
                },
                schema_overrides={"z": pl.Decimal(3, 1)},
            ),
        )


def test_unnest_table_function_errors() -> None:
    with pl.SQLContext(df=None, eager=True) as ctx:
        with pytest.raises(
            SQLSyntaxError,
            match=r'UNNEST table alias must also declare column names, eg: "frame data" \(a,b,c\)',
        ):
            ctx.execute('SELECT * FROM UNNEST([1, 2, 3]) AS "frame data"')

        with pytest.raises(
            SQLSyntaxError,
            match="UNNEST table alias requires 1 column name, found 2",
        ):
            ctx.execute("SELECT * FROM UNNEST([1, 2, 3]) AS tbl (a, b)")

        with pytest.raises(
            SQLSyntaxError,
            match="UNNEST table alias requires 2 column names, found 1",
        ):
            ctx.execute("SELECT * FROM UNNEST([1,2,3], [3,4,5]) AS tbl (a)")

        with pytest.raises(
            SQLSyntaxError,
            match=r"UNNEST table must have an alias",
        ):
            ctx.execute("SELECT * FROM UNNEST([1, 2, 3])")

        with pytest.raises(
            SQLInterfaceError,
            match=r"UNNEST tables do not \(yet\) support WITH OFFSET|ORDINALITY",
        ):
            ctx.execute("SELECT * FROM UNNEST([1, 2, 3]) tbl (colx) WITH OFFSET")


@pytest.mark.parametrize(
    "query",
    [
        "SELECT u.x FROM UNNEST([1, 2]) AS u(x) CROSS JOIN t",
        "SELECT u.x, t.a FROM t JOIN UNNEST([5, 6]) AS u(x) ON t.a = u.x",
        "SELECT a FROM t WHERE EXISTS (SELECT 1 FROM UNNEST([5, 6]) AS u(x) WHERE u.x = t.a)",
    ],
)
def test_unnest_alias_qualifies_columns(query: str) -> None:
    assert_sql_matches(
        {"t": pl.DataFrame({"a": [5]})},
        query=query,
        compare_with="duckdb",
        check_row_order=False,
    )


def test_unnest_alias_named_like_table_is_ambiguous() -> None:
    ctx = pl.SQLContext(t=pl.LazyFrame({"a": [5]}))
    with pytest.raises(SQLInterfaceError, match='ambiguous reference to table "t"'):
        ctx.execute("SELECT t.a FROM UNNEST([1, 2]) AS t(a), t", eager=True)


def test_unnest_select_expressions() -> None:
    # Multiple expressions should be exploded inline/together
    df = pl.DataFrame(
        {
            "id": [1, 2],
            "data1": ["a,b", "c,d,e,f"],
            "data2": ["x,x", "y,y,z,z"],
        }
    )
    query = """
        SELECT
            id,
            UNNEST(STRING_TO_ARRAY(data1,',')) AS d1,
            UNNEST(STRING_TO_ARRAY(data2,',')) AS d2
        FROM self
        ORDER BY ALL
    """
    expected = pl.DataFrame(
        {
            "id": [1, 1, 2, 2, 2, 2],
            "d1": ["a", "b", "c", "d", "e", "f"],
            "d2": ["x", "x", "y", "y", "z", "z"],
        }
    )
    res = df.sql(query)
    assert_frame_equal(res, expected)

    assert_sql_matches(
        df,
        query=query,
        compare_with="duckdb",
        expected=expected,
    )


def test_unnest_empty_or_null_list() -> None:
    # as in Postgres and DuckDB: an empty or NULL list gives no row, a NULL element does
    df = pl.DataFrame({"id": [1, 2, 3, 4], "xs": [[10, 11], [], None, [None]]})
    expected = pl.DataFrame({"id": [1, 1, 4], "x": [10, 11, None]})
    for query in [
        "SELECT id, UNNEST(xs) AS x FROM self ORDER BY id, x",
        "SELECT id, x FROM self CROSS JOIN UNNEST(xs) AS u(x) ORDER BY id, x",
    ]:
        assert_sql_matches(df, query=query, compare_with="duckdb", expected=expected)


def test_unnest_aggregates() -> None:
    df = pl.DataFrame({"a": [i // 100 for i in range(1, 1000)]})
    query = """
        SELECT
            UNNEST(ARRAY_AGG(DISTINCT a)) AS x,
            UNNEST(ARRAY_AGG(DISTINCT a ORDER BY a)) AS y,
            UNNEST(ARRAY_AGG(DISTINCT a ORDER BY a DESC)) AS z
        FROM self
    """
    res = df.sql(query)
    assert res.to_dict(as_series=False) == {
        "x": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        "y": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        "z": [9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
    }


def test_unnest_select_height_filter_order_by() -> None:
    # Note: SQL UNNEST equates to `pl.Dataframe.explode()`
    # (ordering is applied after the explode/unnest)
    df = pl.DataFrame(
        {
            "list_long": [[1, 2, 3], [4, 5, 6]],
            "sort_key": [2, 1],
            "filter_mask": [False, True],
            "filter_mask_all_true": True,
        }
    )

    # Unnest/explode is applied at the dataframe level, sort is applied afterward
    assert_frame_equal(
        df.sql("SELECT UNNEST(list_long) as list FROM self ORDER BY sort_key"),
        pl.Series("list", [4, 5, 6, 1, 2, 3]).to_frame(),
    )

    # No NULLS: since order is applied after explode on the dataframe level
    assert_frame_equal(
        df.sql(
            "SELECT UNNEST(list_long) as list FROM self ORDER BY sort_key NULLS FIRST"
        ),
        pl.Series("list", [4, 5, 6, 1, 2, 3]).to_frame(),
    )

    # Literals are broadcasted to output height of UNNEST:
    assert_frame_equal(
        df.sql("SELECT UNNEST(list_long) as list, 1 as x FROM self ORDER BY sort_key"),
        pl.select(pl.Series("list", [4, 5, 6, 1, 2, 3]), x=1),
    )

    # Note: Filter applies before projections in SQL
    assert_frame_equal(
        df.sql(
            "SELECT UNNEST(list_long) as list FROM self WHERE filter_mask ORDER BY sort_key"
        ),
        pl.Series("list", [4, 5, 6]).to_frame(),
    )
    assert_frame_equal(
        df.sql(
            "SELECT UNNEST(list_long) as list FROM self WHERE filter_mask_all_true ORDER BY sort_key"
        ),
        pl.Series("list", [4, 5, 6, 1, 2, 3]).to_frame(),
    )


def test_unnest_with_ordinality() -> None:
    # as in Postgres: the 1-based position of each element in its list
    df = pl.DataFrame({"id": [1, 2], "xs": [["a", "b"], ["c"]]})
    res = df.sql(
        "SELECT id, x, n FROM self "
        "CROSS JOIN UNNEST(xs) WITH ORDINALITY AS u(x, n) ORDER BY id, n"
    )
    assert res.rows() == [(1, "a", 1), (1, "b", 2), (2, "c", 1)]
    res = pl.sql(
        "SELECT * FROM UNNEST(ARRAY['x', 'y']) WITH ORDINALITY AS t(v, pos)",
        eager=True,
    )
    assert res.rows() == [("x", 1), ("y", 2)]
    # a fixed-size array, and a name that is a column already, which is refused
    df = pl.DataFrame({"ordinality": [9], "xs": [[1, 2]]}).cast(
        {"xs": pl.Array(pl.Int64, 2)}
    )
    query = "SELECT x, n FROM self CROSS JOIN UNNEST(xs) WITH ORDINALITY AS u(x, n)"
    assert df.sql(query).rows() == [(1, 1), (2, 2)]
    with pytest.raises(SQLInterfaceError, match="is a column already"):
        df.sql("SELECT * FROM self CROSS JOIN UNNEST(xs) WITH ORDINALITY AS u(x)")


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT COUNT(DISTINCT k.a) FROM t k CROSS JOIN UNNEST(k.a) AS u(a)",
            [(2,)],
        ),
        (
            "SELECT k.a, u.a FROM t k CROSS JOIN UNNEST(k.a) AS u(a)",
            [([1, 2], 1), ([1, 2], 2), ([2, 3], 2), ([2, 3], 3)],
        ),
        (
            "SELECT k.a, u.x FROM t k CROSS JOIN UNNEST(k.a) AS u(x) WHERE u.x = k.id",
            [([1, 2], 1), ([2, 3], 2)],
        ),
        (
            "SELECT k.* FROM t k CROSS JOIN UNNEST(k.a) AS u(a) WHERE a = 1",
            [(1, [1, 2], [7])],
        ),
        (
            "SELECT k.a, SUM(u.a) FROM t k CROSS JOIN UNNEST(k.a) AS u(a) GROUP BY k.a",
            [([1, 2], 3), ([2, 3], 5)],
        ),
        # A name that another column has.
        (
            "SELECT k.id, u.id FROM t k CROSS JOIN UNNEST(k.a) AS u(id)",
            [(1, 1), (1, 2), (2, 2), (2, 3)],
        ),
        # The same list twice, and the list of another relation.
        (
            """
            SELECT k.a, u.a, w.a FROM t k CROSS JOIN UNNEST(k.a) AS u(a)
            CROSS JOIN UNNEST(k.a) AS w(a) WHERE u.a < w.a
            """,
            [([1, 2], 1, 2), ([2, 3], 2, 3)],
        ),
        (
            """
            SELECT k.a, p.a, u.a FROM t k JOIN p ON k.id = p.id
            CROSS JOIN UNNEST(p.a) AS u(a)
            """,
            [([1, 2], [4], 4), ([2, 3], [5, 6], 5), ([2, 3], [5, 6], 6)],
        ),
        (
            "SELECT k.a, p.a, u.a FROM t k JOIN p USING (id) CROSS JOIN UNNEST(k.b) AS u(a)",
            [([1, 2], [4], 7), ([2, 3], [5, 6], 8)],
        ),
        # The same list twice in one UNNEST.
        (
            "SELECT u.id, u.x, k.a FROM t k CROSS JOIN UNNEST(k.a, k.a) AS u(id, x)",
            [(1, 1, [1, 2]), (2, 2, [1, 2]), (2, 2, [2, 3]), (3, 3, [2, 3])],
        ),
        (
            """
            SELECT x, y, z, n FROM t k
            CROSS JOIN UNNEST(a, k.a, a) WITH ORDINALITY AS u(x, y, z, n)
            """,
            [(1, 1, 1, 1), (2, 2, 2, 1), (2, 2, 2, 2), (3, 3, 3, 2)],
        ),
        # Read by a subquery.
        (
            """
            SELECT k.id, (SELECT COUNT(*) FROM p WHERE p.id = u.a) AS n,
                   (SELECT COUNT(*) FROM t j WHERE j.a = k.a) AS m
            FROM t k CROSS JOIN UNNEST(k.a) AS u(a)
            """,
            [(1, 1, 1), (1, 1, 1), (2, 0, 1), (2, 1, 1)],
        ),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_unnest_qualified_columns(
    query: str, expected: list[tuple[Any, ...]], engine: EngineType
) -> None:
    frames = {
        "t": pl.LazyFrame({"id": [1, 2], "a": [[1, 2], [2, 3]], "b": [[7], [8]]}),
        "p": pl.LazyFrame({"id": [1, 2], "a": [[4], [5, 6]]}),
    }
    result = pl.SQLContext(frames).execute(query).collect(engine=engine)
    assert sorted(result.rows()) == expected


def test_unnest_wildcard_and_struct_items() -> None:
    df = pl.DataFrame({"id": [1], "s": [[{"k": 5}, {"k": 6}]]})
    # The values take the place of the list in `*`.
    res = df.sql("SELECT * FROM self CROSS JOIN UNNEST(self.s) AS s ORDER BY s.k")
    assert res.rows() == [(1, {"k": 5}), (1, {"k": 6})]
    res = df.sql("SELECT self.s, s.k FROM self CROSS JOIN UNNEST(self.s) AS s")
    assert sorted(res["k"]) == [5, 6]
    assert res["s"].to_list() == [[{"k": 5}, {"k": 6}]] * 2


def test_unnest_repeated_list_without_column_names() -> None:
    df = pl.DataFrame({"a": [[1, 2]]})
    with pytest.raises(DuplicateError, match="column 'a' is duplicate"):
        df.sql("SELECT * FROM self CROSS JOIN UNNEST(self.a, self.a) AS u")


def test_wildcard_keeps_columns_named_like_hidden_ones() -> None:
    df = pl.DataFrame({"__POLARS_HIDDEN_FROM_id": [7], "b": [8]})
    assert df.sql("SELECT * FROM self").rows() == [(7, 8)]


def test_unnest_ambiguous_column() -> None:
    df = pl.DataFrame({"id": [1], "a": [[1, 2]]})
    with pytest.raises(SQLInterfaceError, match="ambiguous reference to column"):
        df.sql("SELECT id FROM self CROSS JOIN UNNEST(self.a) AS u(id)")
