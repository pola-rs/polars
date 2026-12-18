from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pytest

import polars as pl
from polars.exceptions import (
    ArgumentRemovedError,
    ColumnNotFoundError,
    SQLInterfaceError,
    SQLSyntaxError,
)
from polars.testing import assert_frame_equal
from tests.unit.utils.pycapsule_utils import PyCapsuleStreamHolder

if TYPE_CHECKING:
    from polars.datatypes import DataType


@pytest.fixture
def foods_ipc_path() -> Path:
    return Path(__file__).parent.parent / "io" / "files" / "foods1.ipc"


def test_any_all() -> None:
    df = pl.DataFrame(
        {
            "x": [-1, 0, 1, 2, 3, 4],
            "y": [1, 0, 0, 1, 2, 3],
        }
    )
    res = pl.sql(
        """
        SELECT
          x >= ALL(df.y) AS "All Geq",
          x  > ALL(df.y) AS "All G",
          x  < ALL(df.y) AS "All L",
          x <= ALL(df.y) AS "All Leq",
          x >= ANY(df.y) AS "Any Geq",
          x  > ANY(df.y) AS "Any G",
          x  < ANY(df.y) AS "Any L",
          x <= ANY(df.y) AS "Any Leq",
          x == ANY(df.y) AS "Any eq",
          x != ANY(df.y) AS "Any Neq",
        FROM df
        """,
    ).collect()

    assert res.to_dict(as_series=False) == {
        "All Geq": [0, 0, 0, 0, 1, 1],
        "All G": [0, 0, 0, 0, 0, 1],
        "All L": [1, 0, 0, 0, 0, 0],
        "All Leq": [1, 1, 0, 0, 0, 0],
        "Any Geq": [0, 1, 1, 1, 1, 1],
        "Any G": [0, 0, 1, 1, 1, 1],
        "Any L": [1, 1, 1, 1, 0, 0],
        "Any Leq": [1, 1, 1, 1, 1, 0],
        "Any eq": [0, 1, 1, 1, 1, 0],
        "Any Neq": [1, 0, 0, 0, 0, 1],
    }


@pytest.mark.parametrize(
    ("data", "schema"),
    [
        ({"x": [1, 2, 3, 4]}, None),
        ({"x": [9, 8, 7, 6]}, {"x": pl.Int8}),
        ({"x": ["aa", "bb"]}, {"x": pl.Struct}),
        ({"x": [None, None], "y": [None, None]}, {"x": pl.Date, "y": pl.Float64}),
    ],
)
def test_boolean_where_clauses(
    data: dict[str, Any], schema: dict[str, DataType] | None
) -> None:
    df = pl.DataFrame(data=data, schema=schema)
    empty_df = df.clear()

    for true in ("TRUE", "1=1", "2 == 2", "'xx' = 'xx'", "TRUE AND 1=1"):
        assert_frame_equal(df, df.sql(f"SELECT * FROM self WHERE {true}"))

    for false in ("false", "1!=1", "2 != 2", "'xx' != 'xx'", "FALSE OR 1!=1"):
        assert_frame_equal(empty_df, df.sql(f"SELECT * FROM self WHERE {false}"))


def test_count() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4, 5],
            "b": [1, 1, 22, 22, 333],
            "c": [1, 1, None, None, 2],
        }
    )
    res = df.sql(
        """
        SELECT
          -- count
          COUNT(a) AS count_a,
          COUNT(b) AS count_b,
          COUNT(c) AS count_c,
          COUNT(*) AS count_star,
          COUNT(1) AS count_one,
          COUNT(NULL) AS count_null,
          -- count distinct
          COUNT(DISTINCT a) AS count_unique_a,
          COUNT(DISTINCT b) AS count_unique_b,
          COUNT(DISTINCT c) AS count_unique_c,
          COUNT(DISTINCT NULL) AS count_unique_null,
        FROM self
        """,
    )
    assert res.to_dict(as_series=False) == {
        "count_a": [5],
        "count_b": [5],
        "count_c": [3],
        "count_star": [5],
        "count_one": [5],
        "count_null": [0],
        "count_unique_a": [5],
        "count_unique_b": [3],
        "count_unique_c": [2],
        "count_unique_null": [0],
    }

    df = pl.DataFrame({"x": [None, None, None]})
    res = df.sql(
        """
        SELECT
          COUNT(x) AS count_x,
          COUNT(*) AS count_star,
          COUNT(1) AS count_one,
          COUNT('hello') AS count_hello,
          COUNT(DISTINCT x) AS count_unique_x
        FROM self
        """
    )
    assert res.to_dict(as_series=False) == {
        "count_x": [0],
        "count_star": [3],
        "count_one": [3],
        "count_hello": [3],
        "count_unique_x": [0],
    }


def test_cte_aliasing() -> None:
    df1 = pl.DataFrame({"colx": ["aa", "bb"], "coly": [40, 30]})
    df2 = pl.DataFrame({"colx": "aa", "colz": 20})
    df3 = pl.sql(
        query="""
            WITH
              test1 AS (SELECT * FROM df1),
              test2 AS (SELECT * FROM df2),
              test3 AS (
                SELECT ROW_NUMBER() OVER (ORDER BY t1.colx) AS n, t1.colx, t2.colz
                FROM test1 t1
                LEFT JOIN test2 t2 ON t1.colx = t2.colx
            )
            SELECT * FROM test3 t3 ORDER BY colx DESC
        """,
        eager=True,
    )
    expected = [(2, "bb", None), (1, "aa", 20)]
    assert expected == df3.rows()


def test_distinct() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 1, 1, 2, 2, 3],
            "b": [1, 2, 3, 4, 5, 6],
        }
    )
    ctx = pl.SQLContext(register_globals=True, eager=True)
    res1 = ctx.execute("SELECT DISTINCT a FROM df ORDER BY a DESC")
    assert_frame_equal(
        left=df.select("a").unique().sort(by="a", descending=True),
        right=res1,
    )

    res2 = ctx.execute(
        """
        SELECT DISTINCT
          a * 2 AS two_a,
          b / 2 AS half_b
        FROM df
        ORDER BY two_a ASC, half_b DESC
        """,
    )
    assert res2.to_dict(as_series=False) == {
        "two_a": [2, 2, 2, 4, 4, 6],
        "half_b": [1.5, 1.0, 0.5, 2.5, 2.0, 3.0],
    }

    # test unregistration
    ctx.unregister("df")
    with pytest.raises(SQLInterfaceError, match="relation 'df' was not found"):
        ctx.execute("SELECT * FROM df")


def test_frame_sql_globals_error() -> None:
    df1 = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    df2 = pl.DataFrame({"a": [2, 3, 4], "b": [7, 6, 5]})

    query = """
        SELECT df1.a, df2.b
        FROM df2 JOIN df1 ON df1.a = df2.a
        ORDER BY b DESC
    """
    with pytest.raises(SQLInterfaceError, match=r"relation.*not found.*"):
        df1.sql(query=query)

    res = pl.sql(query=query, eager=True)
    assert res.to_dict(as_series=False) == {"a": [2, 3], "b": [7, 6]}


def test_global_misc_lookup() -> None:
    # check that `col` in global namespace is not incorrectly identified
    # as supporting pycapsule (as it can look like it has *any* attr)
    from polars import col  # noqa: F401

    df = pl.DataFrame({"col": [90, 80, 70]})
    df_res = pl.sql("SELECT col FROM df WHERE col > 75", eager=True)
    assert df_res.rows() == [(90,), (80,)]


def test_in_no_ops_11946() -> None:
    lf = pl.LazyFrame(
        [
            {"i1": 1},
            {"i1": 2},
            {"i1": 3},
        ]
    )
    out = lf.sql(
        query="SELECT * FROM frame_data WHERE i1 in (1, 3)",
        table_name="frame_data",
    ).collect()
    assert out.to_dict(as_series=False) == {"i1": [1, 3]}


def test_limit_offset() -> None:
    n_values = 11
    lf = pl.LazyFrame({"a": range(n_values), "b": reversed(range(n_values))})
    ctx = pl.SQLContext(tbl=lf)

    assert ctx.execute("SELECT * FROM tbl LIMIT 3 OFFSET 4", eager=True).rows() == [
        (4, 6),
        (5, 5),
        (6, 4),
    ]
    for offset, limit in [(0, 3), (1, n_values), (2, 3), (5, 3), (8, 5), (n_values, 1)]:
        out = ctx.execute(
            f"SELECT * FROM tbl LIMIT {limit} OFFSET {offset}", eager=True
        )
        assert_frame_equal(out, lf.slice(offset, limit).collect())
        assert len(out) == min(limit, n_values - offset)


def test_nested_subquery_table_leakage() -> None:
    a = pl.LazyFrame({"id": [1, 2, 3]})
    b = pl.LazyFrame({"val": [2, 3, 4]})

    ctx = pl.SQLContext(a=a, b=b)
    ctx.execute("""
      SELECT *
      FROM a
      WHERE id IN (
          SELECT derived.val
          FROM (SELECT val FROM b) AS derived
      )
    """)

    # after execution of the above query, confirm that we don't see the
    # inner "derived" table alias still being registered in the context
    with pytest.raises(
        SQLInterfaceError,
        match="relation 'derived' was not found",
    ):
        ctx.execute("SELECT * FROM derived").collect()


def test_register_context() -> None:
    # context manager usage should unregister tables created in each
    # scope on context exit; supports arbitrary levels of nesting.
    with pl.SQLContext() as ctx:
        _lf1 = pl.LazyFrame({"a": [1, 2, 3], "b": ["m", "n", "o"]})
        _lf2 = pl.LazyFrame({"a": [2, 3, 4], "c": ["p", "q", "r"]})

        ctx.register_globals()
        assert ctx.tables() == ["_lf1", "_lf2"]

        with ctx:
            _lf3 = pl.LazyFrame({"a": [3, 4, 5], "b": ["s", "t", "u"]})
            _lf4 = pl.LazyFrame({"a": [4, 5, 6], "c": ["v", "w", "x"]})
            ctx.register_globals(n=2)
            assert ctx.tables() == ["_lf1", "_lf2", "_lf3", "_lf4"]

        assert ctx.tables() == ["_lf1", "_lf2"]

    assert ctx.tables() == []


def test_sql_on_compatible_frame_types() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})

    # create various different frame types
    dfp = df.to_pandas()
    dfa = df.to_arrow()
    dfb = dfa.to_batches()[0]
    dfo = PyCapsuleStreamHolder(df)

    # run polars sql query against all frame types
    for dfs in (  # noqa: B007
        (df["a"] * 2).rename("c"),  # polars series
        (dfp["a"] * 2).rename("c"),  # pandas series
    ):
        res = pl.sql(
            """
            SELECT a, b, SUM(c) AS cc FROM (
              SELECT * FROM df               -- polars frame
                UNION ALL SELECT * FROM dfp  -- pandas frame
                UNION ALL SELECT * FROM dfa  -- pyarrow table
                UNION ALL SELECT * FROM dfb  -- pyarrow record batch
                UNION ALL SELECT * FROM dfo  -- arbitrary pycapsule object
            ) tbl
            INNER JOIN dfs ON dfs.c == tbl.b -- join on pandas/polars series
            GROUP BY "a", "b"
            ORDER BY "a", "b"
            """
        ).collect()

        expected = pl.DataFrame({"a": [1, 3], "b": [4, 6], "cc": [20, 30]})
        assert_frame_equal(left=expected, right=res)

    # register and operate on non-polars frames
    for obj in (dfa, dfp):
        with pl.SQLContext(obj=obj) as ctx:
            res = ctx.execute("SELECT * FROM obj", eager=True)
            assert_frame_equal(df, res)

    # don't register all compatible objects
    with pytest.raises(SQLInterfaceError, match="relation 'dfp' was not found"):
        pl.SQLContext(register_globals=True).execute("SELECT * FROM dfp").collect()


def test_nested_cte_column_aliasing() -> None:
    # trace through nested CTEs with multiple levels of column & table aliasing
    df = pl.sql(
        """
        WITH
          x AS (SELECT w.* FROM (VALUES(1,2), (3,4)) AS w(a, b)),
          y (m, n) AS (
            WITH z(c, d) AS (SELECT a, b FROM x)
              SELECT d*2 AS d2, c*3 AS c3 FROM z
        )
        SELECT n, m FROM y
        """,
        eager=True,
    )
    assert df.to_dict(as_series=False) == {
        "n": [3, 9],
        "m": [4, 8],
    }


def test_cte_in_derived_table_29877() -> None:
    df = pl.DataFrame({"id": ["A", "B"]})
    with pl.SQLContext(s=df, eager=True) as ctx:
        for query in (
            "SELECT * FROM (WITH x AS (SELECT id FROM s) SELECT * FROM x) AS t",
            "SELECT * FROM (WITH x AS (SELECT id FROM s) SELECT * FROM x)",
            "WITH t AS (WITH x AS (SELECT id FROM s) SELECT * FROM x) SELECT * FROM t",
            "(WITH x AS (SELECT id FROM s) SELECT * FROM x) ORDER BY id",
        ):
            assert_frame_equal(ctx.execute(query), df)

        # the inner CTE shadows the outer one only inside the derived table
        res = ctx.execute(
            """
            WITH x AS (SELECT 'C' AS id)
            SELECT t.id, x.id AS outer_id
            FROM (WITH x AS (SELECT id FROM s) SELECT * FROM x) AS t, x
            ORDER BY t.id
            """
        )
        assert res.to_dict(as_series=False) == {
            "id": ["A", "B"],
            "outer_id": ["C", "C"],
        }

        res = ctx.execute(
            """
            WITH x AS (SELECT 'C' AS id)
            SELECT * FROM (
              (WITH x AS (SELECT id FROM s) SELECT * FROM x)
              UNION ALL
              SELECT * FROM x
            ) AS t
            ORDER BY id
            """
        )
        assert res.to_series().to_list() == ["A", "B", "C"]

        # the ORDER BY of a nested query can still see its relations
        res = ctx.execute(
            "(WITH x AS (SELECT id FROM s) SELECT * FROM x) ORDER BY x.id DESC"
        )
        assert res.to_series().to_list() == ["B", "A"]
        res = ctx.execute(
            """
            WITH x AS (SELECT 'C' AS id)
            SELECT * FROM (
              ((WITH x AS (SELECT id FROM s) SELECT * FROM x))
              ORDER BY id = (SELECT MAX(id) FROM x) DESC
            ) AS t
            """
        )
        assert res.to_series().to_list() == ["B", "A"]

        # names are case-insensitive, so `X` shadows the outer `x`
        res = ctx.execute(
            """
            WITH x AS (SELECT 'C' AS id)
            SELECT * FROM (WITH X AS (SELECT id FROM s) SELECT * FROM x) AS t
            """
        )
        assert_frame_equal(res, df)

        # the inner CTE is not visible outside the derived table
        with pytest.raises(SQLInterfaceError, match="relation 'x' was not found"):
            ctx.execute(
                "SELECT * FROM (WITH x AS (SELECT id FROM s) SELECT * FROM x) AS t, x"
            )

        # nor in the next statement, even if this one fails
        with pytest.raises(SQLInterfaceError, match="no column named 'missing'"):
            ctx.execute(
                """
                (WITH x AS (SELECT id FROM s) SELECT * FROM (SELECT * FROM x) t)
                ORDER BY t.missing
                """
            )
        with pytest.raises(SQLInterfaceError, match="relation 'x' was not found"):
            ctx.execute("SELECT * FROM x")


def test_invalid_derived_table_column_aliases() -> None:
    values_query = "SELECT * FROM (VALUES (1,2), (3,4))"

    with pytest.raises(
        SQLSyntaxError,
        match=r"columns \(5\) in alias 'tbl' does not match .* the table/query \(2\)",
    ):
        pl.sql(f"{values_query} AS tbl(a, b, c, d, e)", eager=True)

    assert pl.sql(f"{values_query} tbl", eager=True).rows() == [(1, 2), (3, 4)]


def test_values_clause_derived_table() -> None:
    with pl.SQLContext(frames=None, eager=True) as ctx:
        res = ctx.execute("SELECT * FROM (VALUES (-1,1)) AS tbl(x, y)")
        assert res.to_dict(as_series=False) == {"x": [-1], "y": [1]}

        assert ctx.tables() == []
        with pytest.raises(SQLInterfaceError, match="relation 'tbl' was not found"):
            ctx.execute("SELECT x, y FROM tbl")


def test_values_clause_expressions() -> None:
    ctx = pl.SQLContext(t=pl.DataFrame({"x": [1, 2]}), eager=True)
    res = ctx.execute(
        """
        SELECT * FROM (
          VALUES (1 + 1, UPPER('a'), (SELECT MAX(x) FROM t)), (3, 'b', NULL)
        ) AS v(a, b, m)
        ORDER BY a DESC
        """
    )
    assert res.rows() == [(3, "b", None), (2, "A", 2)]

    res = ctx.execute(
        "VALUES (CAST(1 AS DOUBLE), DATE '2020-01-01' + INTERVAL '1 day'), (2, NULL)"
    )
    assert res.rows() == [(1.0, date(2020, 1, 2)), (2.0, None)]
    assert res.schema == {"column_0": pl.Float64, "column_1": pl.Date}

    # a column of literals is typed as when all cells are literals
    res = ctx.execute(
        """
        SELECT COUNT(DISTINCT x) AS n FROM (
          VALUES (TIME '12:34:56.789123', 0 + 0), ('12:34:56.789123', 0)
        ) AS v(x, y)
        """
    )
    assert res.item() == 1

    for query in ["VALUES (x + 1)", "VALUES (1 + 1, column_0)"]:
        with pytest.raises(ColumnNotFoundError):
            ctx.execute(query)


def test_read_csv(tmp_path: Path) -> None:
    # check empty string vs null, parsing of dates, etc
    df = pl.DataFrame(
        {
            "label": ["lorem", None, "", "ipsum"],
            "num": [-1, None, 0, 1],
            "dt": [
                date(1969, 7, 5),
                date(1999, 12, 31),
                date(2077, 10, 10),
                None,
            ],
        }
    )
    csv_target = tmp_path / "test_sql_read.csv"
    df.write_csv(csv_target)

    res = pl.sql(f"SELECT * FROM read_csv('{csv_target}')").collect()
    assert_frame_equal(df, res)

    with pytest.raises(
        SQLSyntaxError,
        match=r"`read_csv` options must be named with '=>' \(found: 'b'\)",
    ):
        pl.sql("SELECT * FROM read_csv('a','b','c')").collect()


def test_global_variable_inference_17398() -> None:
    users = pl.DataFrame({"id": "1"})

    res = pl.sql(
        query="""
          WITH user_by_email AS (SELECT id FROM users)
          SELECT * FROM user_by_email
        """,
        eager=True,
    )
    assert_frame_equal(res, users)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT invalid_column FROM self",
        "SELECT key, invalid_column FROM self",
        "SELECT invalid_column * 2 FROM self",
        "SELECT * FROM self ORDER BY invalid_column",
        "SELECT * FROM self WHERE invalid_column = 200",
        "SELECT * FROM self WHERE invalid_column = '200'",
        "SELECT key, SUM(n) AS sum_n FROM self GROUP BY invalid_column",
    ],
)
def test_invalid_cols(query: str) -> None:
    df = pl.DataFrame(
        {
            "key": ["xx", "xx", "yy"],
            "n": ["100", "200", "300"],
        }
    )
    with pytest.raises(ColumnNotFoundError, match="invalid_column"):
        df.sql(query)


@pytest.mark.slow
@pytest.mark.parametrize("filter_expr", ["", "WHERE 1 = 1", "WHERE a == 1 OR a != 1"])
@pytest.mark.parametrize("order_expr", ["", "ORDER BY 1", "ORDER BY a"])
def test_select_output_heights_20058_21084(filter_expr: str, order_expr: str) -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})

    # Queries that maintain original height

    assert_frame_equal(
        df.sql(f"SELECT 1 as a FROM self {filter_expr} {order_expr}").cast(pl.Int64),
        pl.select(a=pl.Series([1, 1, 1])),
    )

    assert_frame_equal(
        df.sql(f"SELECT 1 + 1 as a, 1 as b FROM self {filter_expr} {order_expr}").cast(
            pl.Int64
        ),
        pl.DataFrame({"a": [2, 2, 2], "b": [1, 1, 1]}),
    )

    # Queries that aggregate to unit height

    assert_frame_equal(
        df.sql(f"SELECT COUNT(*) as a FROM self {filter_expr} {order_expr}").cast(
            pl.Int64
        ),
        pl.DataFrame({"a": 3}),
    )

    assert_frame_equal(
        df.sql(
            f"SELECT COUNT(*) as a, 1 as b FROM self {filter_expr} {order_expr}"
        ).cast(pl.Int64),
        pl.DataFrame({"a": 3, "b": 1}),
    )

    assert_frame_equal(
        df.sql(
            f"SELECT FIRST(a) as a, 1 as b FROM self {filter_expr} {order_expr}"
        ).cast(pl.Int64),
        pl.DataFrame({"a": 1, "b": 1}),
    )

    assert_frame_equal(
        df.sql(f"SELECT SUM(a) as a, 1 as b FROM self {filter_expr} {order_expr}").cast(
            pl.Int64
        ),
        pl.DataFrame({"a": 6, "b": 1}),
    )

    assert_frame_equal(
        df.sql(
            f"SELECT FIRST(1) as a, 1 as b FROM self {filter_expr} {order_expr}"
        ).cast(pl.Int64),
        pl.DataFrame({"a": 1, "b": 1}),
    )

    assert_frame_equal(
        df.sql(
            f"SELECT FIRST(1) + 1 as a, 1 as b FROM self {filter_expr} {order_expr}"
        ).cast(pl.Int64),
        pl.DataFrame({"a": 2, "b": 1}),
    )

    assert_frame_equal(
        df.sql(
            f"SELECT FIRST(1 + 1) as a, 1 as b FROM self {filter_expr} {order_expr}"
        ).cast(pl.Int64),
        pl.DataFrame({"a": 2, "b": 1}),
    )


@pytest.mark.parametrize(
    ("where", "order_by", "n_rows"),
    [
        ("WHERE FALSE", "", 0),
        ("WHERE NULL", "", 0),
        ("WHERE 1 = 2", "ORDER BY a", 0),
        ("WHERE TRUE", "", 1),
        ("WHERE 1 = 1", "ORDER BY 1", 1),
    ],
)
def test_select_without_from_where(where: str, order_by: str, n_rows: int) -> None:
    res = pl.sql(f"SELECT 1 AS a, 'x' AS b {where} {order_by}", eager=True)
    assert res.rows() == [(1, "x")] * n_rows


@pytest.mark.parametrize(
    "query",
    [
        'SELECT x AS "^x$", x + 10 AS y FROM t ORDER BY x',
        'SELECT x AS "*", x + 10 AS y FROM t ORDER BY "*"',
        'SELECT g AS "^x$", COUNT(*) AS y FROM t GROUP BY g ORDER BY y',
        'SELECT DISTINCT g AS "*", 1 AS y FROM t ORDER BY 1',
        'SELECT * FROM (SELECT x AS "^x$", x + 10 AS y FROM t) AS s ORDER BY y',
        'SELECT s."^x$", s.y FROM (SELECT x AS "^x$", x + 10 AS y FROM t) AS s',
        'WITH c AS (SELECT x AS "*", x + 10 AS y FROM t) SELECT * FROM c ORDER BY y',
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_select_regex_like_column_names(
    query: str, engine: Literal["in-memory", "streaming"]
) -> None:
    t = pl.DataFrame({"x": [2, 1, 3], "g": [1, 1, 2]})
    res = pl.SQLContext(t=t).execute(query).collect(engine=engine)
    assert len(res.columns) == 2
    assert res.columns[1] == "y"
    assert res.columns[0] in ("^x$", "*")


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT COLUMNS('x') FROM t", {"x": [7], "^x$": [8]}),
        ("SELECT COLUMNS('[*^]') FROM t", {"*": [9], "^x$": [8]}),
        ('SELECT t."*" AS v FROM t', {"v": [9]}),
        ('SELECT t."^x$" AS v FROM t', {"v": [8]}),
        ('SELECT st."^x$" AS v FROM s', {"v": [2]}),
        ('SELECT s.st."*" AS v FROM s', {"v": [3]}),
        ("SELECT st.* FROM s", {"a": [1], "^x$": [2], "*": [3]}),
        ("SELECT st->'^x$' AS v FROM s", {"v": [2]}),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_regex_like_column_and_field_names(
    query: str, expected: dict[str, Any], engine: Literal["in-memory", "streaming"]
) -> None:
    t = pl.DataFrame({"x": [7], "*": [9], "^x$": [8], "other": [1]})
    s = pl.DataFrame({"st": [{"a": 1, "^x$": 2, "*": 3}]})
    res = pl.SQLContext(t=t, s=s).execute(query).collect(engine=engine)
    assert res.to_dict(as_series=False) == expected


def test_select_explode_height_filter_order_by() -> None:
    # Note: `UNNEST()` in SQL equates to `pl.DataFrame.explode()`.
    # The ordering is applied after the explode/unnest, at the dataframe level.

    # Note: This test was updated due to https://github.com/pola-rs/polars/issues/27976.
    # `ORDER BY` uses an unstable sort (matching the SQL standard), so the
    # order of rows within a tied `sort_key` group is not guaranteed. Each tied
    # `sort_key` group is therefore checked as an unordered set within its
    # expected slice.
    df = pl.DataFrame(
        {
            "list_long": [[1, 2, 3], [4, 5, 6]],
            "sort_key": [2, 1],
            "filter_mask": [False, True],
            "filter_mask_all_true": True,
        }
    )

    # Unnest/explode is applied at the dataframe level, sort is applied afterward
    result = df.sql("SELECT UNNEST(list_long) as list FROM self ORDER BY sort_key")[
        "list"
    ]
    assert result.len() == 6
    assert set(result[0:3].to_list()) == {4, 5, 6}
    assert set(result[3:6].to_list()) == {1, 2, 3}

    # No NULLS: since order is applied after explode on the dataframe level
    result = df.sql(
        "SELECT UNNEST(list_long) as list FROM self ORDER BY sort_key NULLS FIRST"
    )["list"]
    assert result.len() == 6
    assert set(result[0:3].to_list()) == {4, 5, 6}
    assert set(result[3:6].to_list()) == {1, 2, 3}

    # Literals are broadcasted to output height of UNNEST:
    result_df = df.sql(
        "SELECT UNNEST(list_long) as list, 1 as x FROM self ORDER BY sort_key"
    )
    assert result_df.height == 6
    assert set(result_df["list"][0:3].to_list()) == {4, 5, 6}
    assert set(result_df["list"][3:6].to_list()) == {1, 2, 3}
    assert result_df["x"].to_list() == [1] * 6

    # Note: Filter applies before projections in SQL
    result = df.sql(
        "SELECT UNNEST(list_long) as list FROM self WHERE filter_mask ORDER BY sort_key"
    )["list"]
    assert result.len() == 3
    assert set(result.to_list()) == {4, 5, 6}

    result = df.sql(
        "SELECT UNNEST(list_long) as list FROM self WHERE filter_mask_all_true ORDER BY sort_key"
    )["list"]
    assert result.len() == 6
    assert set(result[0:3].to_list()) == {4, 5, 6}
    assert set(result[3:6].to_list()) == {1, 2, 3}


@pytest.mark.parametrize(
    ("query", "result"),
    [
        (
            """SELECT a, COUNT(*) OVER (PARTITION BY a) AS b FROM self""",
            [3, 3, 3, 1, 3, 3, 3],
        ),
        (
            """SELECT a, COUNT() OVER (PARTITION BY a) AS b FROM self""",
            [3, 3, 3, 1, 3, 3, 3],
        ),
        (
            """SELECT a, COUNT(1) OVER (PARTITION BY a) AS b FROM self""",
            [3, 3, 3, 1, 3, 3, 3],
        ),
        (
            """SELECT a, COUNT(i) OVER (PARTITION BY a) AS b FROM self""",
            [3, 3, 3, 1, 1, 1, 1],
        ),
        (
            """SELECT a, COUNT(DISTINCT i) OVER (PARTITION BY a) AS b FROM self""",
            [2, 2, 2, 1, 1, 1, 1],
        ),
    ],
)
def test_count_partition_22665(query: str, result: list[Any]) -> None:
    df = pl.DataFrame(
        {
            "a": [1, 1, 1, 2, 3, 3, 3],
            "i": [0, 0, 1, 2, 3, None, None],
        }
    )
    out = df.sql(query).select("b")
    expected = pl.DataFrame({"b": result}).cast({"b": pl.Int64})
    assert_frame_equal(out, expected)


@pytest.mark.parametrize(
    "query",
    [
        # ClickHouse-specific PREWHERE clause
        "SELECT x, y FROM df PREWHERE z IS NOT NULL",
        # LATERAL VIEW syntax
        "SELECT * FROM person LATERAL VIEW EXPLODE(ARRAY(0,125)) tableName AS age",
        # Oracle-style hierarchical queries
        """
        SELECT employee_id, employee_name, manager_id, LEVEL AS hierarchy_level
        FROM employees
        START WITH manager_id IS NULL
        CONNECT BY PRIOR employee_id = manager_id
        """,
    ],
)
def test_unsupported_select_clauses(query: str) -> None:
    # ensure we're actively catching unsupported clauses
    with (
        pl.SQLContext() as ctx,
        pytest.raises(
            SQLInterfaceError,
            match=r"not.*supported",
        ),
    ):
        ctx.execute(query).collect()


def test_sql_context_eager_execution_removed() -> None:
    msg = "It was renamed to 'eager'."
    with pytest.raises(ArgumentRemovedError, match=re.escape(msg)):
        pl.SQLContext(eager_execution=True)  # type: ignore[call-arg]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT top FROM t ORDER BY top", [(1,), (2,), (3,)]),
        ("SELECT top.x FROM t top ORDER BY 1", [(1,), (2,), (3,)]),
        ("SELECT x, top FROM t AS top WHERE top.top > 1 ORDER BY x", [(1, 3), (3, 2)]),
        (
            "WITH top AS (SELECT * FROM t) "
            "SELECT CONCAT_WS(',', top.x, TOP.top) AS s FROM top ORDER BY s",
            [("1,3",), ("2,1",), ("3,2",)],
        ),
    ],
)
def test_top_as_identifier(query: str, expected: list[tuple[Any, ...]]) -> None:
    t = pl.DataFrame({"top": [3, 1, 2], "x": [1, 2, 3]})
    assert pl.SQLContext(t=t).execute(query, eager=True).rows() == expected


@pytest.mark.parametrize(
    "query",
    [
        "SELECT TOP 2 x FROM t",
        "SELECT TOP (1) x FROM t",
        "SELECT DISTINCT TOP 1 x FROM t",
    ],
)
def test_top_clause_unsupported(query: str) -> None:
    t = pl.DataFrame({"x": [1, 2, 3]})
    with pytest.raises(SQLInterfaceError, match="`TOP` clause is not supported"):
        pl.SQLContext(t=t).execute(query, eager=True)


def test_typeof() -> None:
    df = pl.DataFrame(
        {"i": [1, 2], "s": ["a", "b"], "d": [date(2024, 1, 1), None], "l": [[1], []]}
    )
    res = df.sql(
        """
        SELECT
          TYPEOF(i) AS i,
          TYPEOF(s) AS s,
          TYPEOF(d) AS d,
          TYPEOF(l) AS l,
          TYPEOF(i * CAST(1.5 AS DOUBLE)) AS f,
          TYPEOF(1) AS lit,
          TYPEOF(NULL) AS n,
          TYPEOF((SELECT MAX(s) FROM self)) AS sub
        FROM self
        """
    )
    # The SQL names, which `CAST` reads back; a type without one keeps its Polars name.
    names = (
        "BIGINT",
        "VARCHAR",
        "DATE",
        "BIGINT[]",
        "DOUBLE PRECISION",
        "INTEGER",
        "null",
        "VARCHAR",
    )
    assert res.rows() == [names] * 2
    assert df.sql("SELECT TYPEOF(SUM(i)) AS t FROM self").rows() == [("BIGINT",)]
    # The aggregate is not computed, so a value that would fail does not matter.
    assert df.sql("SELECT TYPEOF(SUM(CAST(s AS INT))) AS t FROM self").rows() == [
        ("INTEGER",)
    ]
    assert df.sql(
        "SELECT s, TYPEOF(s) AS t FROM self GROUP BY s ORDER BY s"
    ).rows() == [
        ("a", "VARCHAR"),
        ("b", "VARCHAR"),
    ]
    assert df.sql("SELECT TYPEOF(SUM(i) + i) AS t FROM self GROUP BY i").rows() == [
        ("BIGINT",),
        ("BIGINT",),
    ]
    with pytest.raises(SQLSyntaxError, match="'i' should participate in the GROUP BY"):
        df.sql("SELECT TYPEOF(SUM(i) + i) FROM self")
    with pytest.raises(SQLSyntaxError, match="'i' should participate in the GROUP BY"):
        df.sql("SELECT SUM(i), TYPEOF(i) FROM self")
    assert pl.sql("SELECT TYPEOF(UNNEST([1, 2, 3])) AS t", eager=True).height == 3
    assert df.sql("SELECT TYPEOF(UNNEST(ARRAY_AGG(i))) AS t FROM self").height == 2
    with pytest.raises(SQLSyntaxError, match=r"TYPEOF expects 1 argument \(found 2\)"):
        df.sql("SELECT TYPEOF(i, s) FROM self")


def test_version() -> None:
    res = pl.sql("SELECT version()", eager=True)
    assert res.schema == {"version": pl.String}
    assert res.item() == pl.__version__
    with pytest.raises(SQLSyntaxError, match="window function"):
        pl.sql("SELECT version() OVER ()", eager=True)


def test_show_functions() -> None:
    with pl.SQLContext() as ctx:
        names = ctx.execute("SHOW FUNCTIONS", eager=True)["name"].to_list()
        assert {
            "abs",
            "array_agg",
            "read_csv",
            "regexp_replace",
            "string_agg",
            "version",
        } <= set(names)
        assert names == sorted(names)
        res = ctx.execute("SHOW FUNCTIONS LIKE 'REGEXP_R%'", eager=True)
        assert res["name"].to_list() == ["regexp_replace"]
        # a backslash escapes, as in Postgres
        res = ctx.execute(r"SHOW FUNCTIONS LIKE 'read\_csv%'", eager=True)
        assert res["name"].to_list() == ["read_csv"]


def test_cte_materialized_hint() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    for hint in ("MATERIALIZED", "NOT MATERIALIZED", "not   materialized"):
        res = df.sql(
            f"WITH x AS {hint} (SELECT a FROM self), y AS (SELECT a FROM x) SELECT * FROM y"
        )
        assert_frame_equal(res, df)

    # Elsewhere, "materialized" is a name.
    res = df.sql(
        """
        WITH materialized AS (SELECT a AS materialized FROM self)
        SELECT materialized AS not_materialized FROM materialized
        """
    )
    assert res.to_series().to_list() == [1, 2, 3]
    res = df.sql("SELECT a FROM self AS materialized(a)")
    assert_frame_equal(res, df)
    res = df.sql("SELECT n FROM UNNEST([7, 8]) WITH ORDINALITY AS materialized(v, n)")
    assert res.to_series().to_list() == [1, 2]
    res = df.sql("WITH time AS MATERIALIZED (SELECT a FROM self) SELECT * FROM time")
    assert_frame_equal(res, df)
    res = df.sql(
        "WITH x AS MATERIALIZED (SELECT a FROM self) SELECT * FROM x AS materialized(a)"
    )
    assert_frame_equal(res, df)
    res = df.sql("SELECT * FROM self AS materialized(a) POSITIONAL JOIN self")
    assert res.rows() == [(1, 1), (2, 2), (3, 3)]
    res = df.sql("SELECT * FROM self AS materialized(values) POSITIONAL JOIN self")
    assert res.rows() == [(1, 1), (2, 2), (3, 3)]
    res = df.sql(
        """
        WITH x(b) AS NOT MATERIALIZED (SELECT a FROM self),
          y AS MATERIALIZED ((SELECT b FROM x))
        SELECT * FROM y POSITIONAL JOIN self
        """
    )
    assert res.rows() == [(1, 1), (2, 2), (3, 3)]
    res = df.sql(
        """
        WITH x AS MATERIALIZED (SELECT a FROM self)
        SELECT x.a FROM x, self AS materialized(a) WHERE x.a = materialized.a
        """
    )
    assert_frame_equal(res, df, check_row_order=False)
    # Only a CTE takes the hint.
    with pytest.raises(SQLInterfaceError, match="MATERIALIZED"):
        pl.SQLContext().execute("CREATE TABLE t AS MATERIALIZED (SELECT 1 AS a)")

    res = df.sql(
        """
        WITH x AS MATERIALIZED (SELECT a FROM self),
          y AS NOT MATERIALIZED (WITH z AS MATERIALIZED (SELECT a FROM x) SELECT * FROM z)
        SELECT * FROM y
        """
    )
    assert_frame_equal(res, df)
    res = pl.sql(
        """
        WITH RECURSIVE r(n) AS MATERIALIZED (SELECT 1 UNION ALL SELECT n + 1 FROM r WHERE n < 3)
        SELECT * FROM r
        """,
        eager=True,
    )
    assert res.to_series().to_list() == [1, 2, 3]
