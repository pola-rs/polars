from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

import pytest

import polars as pl
from polars.exceptions import SQLInterfaceError
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches


def test_except_intersect() -> None:
    df1 = pl.DataFrame({"x": [1, 9, 1, 1], "y": [2, 3, 4, 4], "z": [5, 5, 5, 5]})
    df2 = pl.DataFrame({"x": [1, 9, 1], "y": [2, None, 4], "z": [7, 6, 5]})

    res_e = pl.sql("SELECT x, y, z FROM df1 EXCEPT SELECT * FROM df2", eager=True)
    res_i = pl.sql("SELECT * FROM df1 INTERSECT SELECT x, y, z FROM df2", eager=True)

    assert sorted(res_e.rows()) == [(1, 2, 5), (9, 3, 5)]
    assert sorted(res_i.rows()) == [(1, 4, 5)]

    res_e = pl.sql("SELECT * FROM df2 EXCEPT TABLE df1", eager=True)
    res_i = pl.sql(
        """
        SELECT * FROM df2
        INTERSECT
        SELECT x::int8, y::int8, z::int8
          FROM (VALUES (1,2,5),(9,3,5),(1,4,5),(1,4,5)) AS df1(x,y,z)
        """,
        eager=True,
    )
    assert sorted(res_e.rows()) == [(1, 2, 7), (9, None, 6)]
    assert sorted(res_i.rows()) == [(1, 4, 5)]

    # check null behaviour of nulls
    with pl.SQLContext(
        tbl1=pl.DataFrame({"x": [2, 9, 1], "y": [2, None, 4]}),
        tbl2=pl.DataFrame({"x": [1, 9, 1], "y": [2, None, 4]}),
    ) as ctx:
        res = ctx.execute("SELECT * FROM tbl1 EXCEPT SELECT * FROM tbl2", eager=True)
        assert_frame_equal(pl.DataFrame({"x": [2], "y": [2]}), res)


def test_except_intersect_by_name() -> None:
    df1 = pl.DataFrame(
        {
            "x": [1, 9, 1, 1],
            "y": [2, 3, 4, 4],
            "z": [5, 5, 5, 5],
        }
    )
    df2 = pl.DataFrame(
        {
            "y": [2, None, 4],
            "w": ["?", "!", "%"],
            "z": [7, 6, 5],
            "x": [1, 9, 1],
        }
    )
    res_e = pl.sql(
        "SELECT x, y, z FROM df1 EXCEPT BY NAME SELECT * FROM df2",
        eager=True,
    )
    res_i = pl.sql(
        "SELECT * FROM df1 INTERSECT BY NAME SELECT * FROM df2",
        eager=True,
    )
    assert sorted(res_e.rows()) == [(1, 2, 5), (9, 3, 5)]
    assert sorted(res_i.rows()) == [(1, 4, 5)]
    assert res_e.columns == ["x", "y", "z"]
    assert res_i.columns == ["x", "y", "z"]


@pytest.mark.parametrize(
    ("op", "op_subtype"),
    [
        ("EXCEPT", "ALL BY NAME"),
        ("INTERSECT", "ALL BY NAME"),
    ],
)
def test_except_intersect_all_by_name_unsupported(op: str, op_subtype: str) -> None:
    df1 = pl.DataFrame({"n": [1, 1, 1, 2, 2, 2, 3]})
    df2 = pl.DataFrame({"n": [1, 1, 2, 2]})

    with pytest.raises(
        SQLInterfaceError,
        match=f"'{op} {op_subtype}' is not supported",
    ):
        pl.sql(f"SELECT * FROM df1 {op} {op_subtype} SELECT * FROM df2", eager=True)


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ("EXCEPT ALL", [1, 2, 3]),
        ("INTERSECT ALL", [1, 1, 2, 2]),
    ],
)
def test_except_intersect_all_bag_semantics(op: str, expected: list[int]) -> None:
    # df1 has three 1s and three 2s, one 3; df2 has two 1s and two 2s
    df1 = pl.DataFrame({"n": [1, 1, 1, 2, 2, 2, 3]})
    df2 = pl.DataFrame({"n": [1, 1, 2, 2]})

    res = pl.sql(f"SELECT n FROM df1 {op} SELECT n FROM df2 ORDER BY n", eager=True)
    assert res["n"].to_list() == expected


def test_except_intersect_all_nulls() -> None:
    # NULLs compare equal for set-op purposes; bag counts still apply
    df1 = pl.DataFrame({"n": [1, None, None]})
    df2 = pl.DataFrame({"n": [1, None]})

    res_e = pl.sql("SELECT n FROM df1 EXCEPT ALL SELECT n FROM df2", eager=True)
    assert res_e["n"].to_list() == [None]

    res_i = pl.sql("SELECT n FROM df1 INTERSECT ALL SELECT n FROM df2", eager=True)
    assert sorted(res_i["n"].to_list(), key=lambda v: (v is None, v)) == [1, None]


def test_except_distinct_nulls_compare_equal() -> None:
    # NULLs must compare equal for (non-ALL/DISTINCT) set-op purposes too: the
    # NULL row in df1 is matched away by the NULL row in df2.
    df1 = pl.DataFrame({"x": [1, 2, None]}, schema={"x": pl.Int64})
    df2 = pl.DataFrame({"x": [2, None]}, schema={"x": pl.Int64})

    res = pl.sql("SELECT x FROM df1 EXCEPT SELECT x FROM df2", eager=True)
    assert res["x"].to_list() == [1]


def test_mixed_chain_set_ops() -> None:
    a = pl.DataFrame({"v": [1, 2]})
    b = pl.DataFrame({"v": [2, 3]})
    c = pl.DataFrame({"v": [2]})

    with pl.SQLContext(a=a, b=b, c=c, eager=True) as ctx:
        # (a UNION b) EXCEPT c
        res = ctx.execute(
            "SELECT v FROM a UNION SELECT v FROM b EXCEPT SELECT v FROM c ORDER BY v"
        )
        assert res["v"].to_list() == [1, 3]

        # INTERSECT has higher precedence than UNION/EXCEPT:
        # `a UNION b INTERSECT c` parses as `a UNION (b INTERSECT c)`
        d = pl.DataFrame({"v": [1, 3]})
        ctx.register("d", d)
        res = ctx.execute(
            "SELECT v FROM a UNION SELECT v FROM b INTERSECT SELECT v FROM d ORDER BY v"
        )
        # b INTERSECT d = {3}; a UNION {3} = {1, 2, 3}
        assert res["v"].to_list() == [1, 2, 3]


def test_four_term_mixed_chain_set_ops() -> None:
    # (a UNION ALL b) EXCEPT (c INTERSECT d): c INTERSECT d = {1, 3};
    # a UNION ALL b = [1, 2, 2, 3]; removing {1, 3} then DISTINCT -> {2}
    a = pl.DataFrame({"v": [1, 2]})
    b = pl.DataFrame({"v": [2, 3]})
    c = pl.DataFrame({"v": [1, 3]})
    d = pl.DataFrame({"v": [1, 2, 3, 4]})

    with pl.SQLContext(a=a, b=b, c=c, d=d, eager=True) as ctx:
        res = ctx.execute(
            "SELECT v FROM a UNION ALL SELECT v FROM b "
            "EXCEPT SELECT v FROM c INTERSECT SELECT v FROM d ORDER BY v"
        )
        assert res["v"].to_list() == [2]


def test_except_positional_column_matching_differing_names() -> None:
    # set-op columns are matched positionally, using the first operand's
    # names for the output -- names need not match between operands
    df1 = pl.DataFrame({"a": [1, 2, 3], "b": [10, 20, 30]})
    df2 = pl.DataFrame({"x": [2, 3, 4], "y": [20, 30, 40]})

    res = pl.sql(
        "SELECT a, b FROM df1 EXCEPT SELECT x, y FROM df2 ORDER BY a", eager=True
    )
    assert res.columns == ["a", "b"]
    assert res.rows() == [(1, 10)]


def test_union_chain_order_by_and_limit_on_whole_chain() -> None:
    # ORDER BY/LIMIT applies to the whole 3-way (plain, deduping) UNION chain
    a = pl.DataFrame({"v": [3, 1]})
    b = pl.DataFrame({"v": [5, 2]})
    c = pl.DataFrame({"v": [4, 6]})

    res = pl.sql(
        "SELECT v FROM a UNION SELECT v FROM b UNION SELECT v FROM c "
        "ORDER BY v LIMIT 3",
        eager=True,
    )
    assert res["v"].to_list() == [1, 2, 3]


def test_update_statement_error() -> None:
    df_large = pl.DataFrame(
        {
            "FQDN": ["c.ORG.na", "a.COM.na"],
            "NS1": ["ns1.c.org.na", "ns1.d.net.na"],
            "NS2": ["ns2.c.org.na", "ns2.d.net.na"],
            "NS3": ["ns3.c.org.na", "ns3.d.net.na"],
        }
    )
    df_small = pl.DataFrame(
        {
            "FQDN": ["c.org.na"],
            "NS1": ["ns1.c.org.na|127.0.0.1"],
            "NS2": ["ns2.c.org.na|127.0.0.1"],
            "NS3": ["ns3.c.org.na|127.0.0.1"],
        }
    )

    # Create a context and register the tables
    ctx = pl.SQLContext()
    ctx.register("large", df_large)
    ctx.register("small", df_small)

    with pytest.raises(
        SQLInterfaceError,
        match=r"UPDATE does not support a WITH clause",
    ):
        ctx.execute("""
            WITH u AS (
                SELECT
                    small.FQDN,
                    small.NS1,
                    small.NS2,
                    small.NS3
                FROM small
                INNER JOIN large ON small.FQDN = large.FQDN
            )
            UPDATE large
            SET
                FQDN = u.FQDN,
                NS1 = u.NS1,
                NS2 = u.NS2,
                NS3 = u.NS3
            FROM u
            WHERE large.FQDN = u.FQDN
        """)


@pytest.mark.parametrize("op", ["EXCEPT", "INTERSECT", "UNION"])
def test_except_intersect_union_errors(op: str) -> None:
    df1 = pl.DataFrame({"x": [1, 9, 1, 1], "y": [2, 3, 4, 4], "z": [5, 5, 5, 5]})
    df2 = pl.DataFrame({"x": [1, 9, 1], "y": [2, None, 4], "z": [7, 6, 5]})

    with pytest.raises(
        SQLInterfaceError,
        match=f"{op} requires equal number of columns in each table",
    ):
        pl.sql(f"SELECT x FROM df1 {op} SELECT x, y FROM df2", eager=False).collect()

    if op != "UNION":
        with pytest.raises(
            SQLInterfaceError,
            match=f"{op} requires equal number of columns in each table",
        ):
            pl.sql(
                f"SELECT x FROM df1 {op} ALL SELECT x, y FROM df2", eager=False
            ).collect()


@pytest.mark.parametrize(
    ("cols1", "cols2", "union_subtype", "expected"),
    [
        (
            ["*"],
            ["*"],
            "",
            [(1, "zz"), (2, "yy"), (3, "xx")],
        ),
        (
            ["*"],
            ["frame2.*"],
            "ALL",
            [(1, "zz"), (2, "yy"), (2, "yy"), (3, "xx")],
        ),
        (
            ["frame1.*"],
            ["c1", "c2"],
            "DISTINCT",
            [(1, "zz"), (2, "yy"), (3, "xx")],
        ),
        (
            ["*"],
            ["c2", "c1"],
            "ALL BY NAME",
            [(1, "zz"), (2, "yy"), (2, "yy"), (3, "xx")],
        ),
        (
            ["c1", "c2"],
            ["c1 AS x1", "c2 AS x2"],
            "",
            [(1, "zz"), (2, "yy"), (3, "xx")],
        ),
        (
            ["c1", "c2"],
            ["c2", "c1"],
            "BY NAME",
            [(1, "zz"), (2, "yy"), (3, "xx")],
        ),
        pytest.param(
            ["c1", "c2"],
            ["c2", "c1"],
            "DISTINCT BY NAME",
            [(1, "zz"), (2, "yy"), (3, "xx")],
        ),
    ],
)
def test_union(
    cols1: list[str],
    cols2: list[str],
    union_subtype: str,
    expected: list[tuple[int, str]],
) -> None:
    with pl.SQLContext(
        frame1=pl.DataFrame({"c1": [1, 2], "c2": ["zz", "yy"]}),
        frame2=pl.DataFrame({"c1": [2, 3], "c2": ["yy", "xx"]}),
        eager=True,
    ) as ctx:
        query = f"""
            SELECT {", ".join(cols1)} FROM frame1
            UNION {union_subtype}
            SELECT {", ".join(cols2)} FROM frame2
        """
        assert sorted(ctx.execute(query).rows()) == expected


def test_union_nonmatching_colnames() -> None:
    # SQL allows "UNION" (aka: polars `concat`) on column names that don't match;
    # this behaves positionally, with column names coming from the first table
    with pl.SQLContext(
        df1=pl.DataFrame(
            data={"Value": [100, 200], "Tag": ["hello", "foo"]},
            schema_overrides={"Value": pl.Int16},
        ),
        df2=pl.DataFrame(
            data={"Number": [300, 400], "String": ["world", "bar"]},
            schema_overrides={"Number": pl.Int32},
        ),
        eager=True,
    ) as ctx:
        res = ctx.execute(
            query="""
                SELECT u.* FROM (
                    SELECT * FROM df1
                    UNION
                    SELECT * FROM df2
                ) u ORDER BY Value
            """
        )
        assert res.schema == {
            "Value": pl.Int32,
            "Tag": pl.String,
        }
        assert res.rows() == [
            (100, "hello"),
            (200, "foo"),
            (300, "world"),
            (400, "bar"),
        ]


def test_union_with_join_state_isolation() -> None:
    # confirm each branch of a UNION executes with isolated join state;
    # ensures that aliases from one branch don't leak into the other
    res = pl.sql(
        query="""
            -- start CTEs
            WITH
              a AS (SELECT 0 AS k),
              b AS (SELECT 1 AS k),
              c AS (SELECT 0 AS k)
            -- end of CTEs
            SELECT a.k FROM a JOIN c ON a.k = c.k
            UNION ALL
            SELECT b.k FROM b JOIN c ON b.k = c.k
        """,
        eager=True,
    )
    assert res.to_series().to_list() == [0]


def test_set_operations_order_by() -> None:
    df1 = pl.DataFrame({"id": [1, 2, 3], "value": [100, 200, 300]})
    df2 = pl.DataFrame({"id": [4, 5, 6], "value": [400, 500, 600]})
    df3 = pl.DataFrame({"id": [2, 3, 4], "value": [200, 300, 400]})

    # overall ORDER BY applies to the combined UNION result
    assert_sql_matches(
        frames={"df1": df1, "df2": df2},
        query="""
            SELECT * FROM df1
            UNION ALL
            SELECT * FROM df2
            ORDER BY id DESC
        """,
        expected={
            "id": [6, 5, 4, 3, 2, 1],
            "value": [600, 500, 400, 300, 200, 100],
        },
        compare_with="sqlite",
    )

    # ORDER BY with LIMIT on the final result
    assert_sql_matches(
        frames={"df1": df1, "df2": df2},
        query="""
            SELECT * FROM df1
            UNION ALL
            SELECT * FROM df2
            ORDER BY value DESC
            LIMIT 3
        """,
        expected={"id": [6, 5, 4], "value": [600, 500, 400]},
        compare_with="sqlite",
    )

    # ORDER BY with FETCH on the final result
    assert_sql_matches(
        frames={"df1": df1, "df2": df2},
        query="""
            SELECT * FROM df1
            UNION ALL
            SELECT * FROM df2
            ORDER BY value DESC
            FETCH FIRST 3 ROWS ONLY
        """,
        expected={"id": [6, 5, 4], "value": [600, 500, 400]},
        compare_with="duckdb",
    )

    # Nested ORDER BY in subqueries (top-N from each side) with LIMIT
    assert_sql_matches(
        frames={"df1": df1, "df2": df2},
        query="""
            SELECT * FROM (SELECT * FROM df1 ORDER BY value DESC LIMIT 2) AS top1
            UNION ALL
            SELECT * FROM (SELECT * FROM df2 ORDER BY value ASC LIMIT 2) AS top2
            ORDER BY id
        """,
        expected={"id": [2, 3, 4, 5], "value": [200, 300, 400, 500]},
        compare_with="sqlite",
    )

    # Nested ORDER BY in subqueries with LIMIT, with an outer ORDER BY/LIMIT
    assert_sql_matches(
        {"df1": df1, "df2": df2},
        query="""
            SELECT * FROM (
              SELECT * FROM (SELECT * FROM df1 ORDER BY value DESC LIMIT 2) t1
              UNION ALL
              SELECT * FROM (SELECT * FROM df2 ORDER BY value ASC LIMIT 2) t2
            ) t3
            ORDER BY id
            LIMIT 3
        """,
        expected={"id": [2, 3, 4], "value": [200, 300, 400]},
        compare_with="sqlite",
    )

    # EXCEPT with ORDER BY
    assert_sql_matches(
        {"df1": df1, "df3": df3},
        query="""
            SELECT * FROM df1
            EXCEPT
            SELECT * FROM df3
            ORDER BY id
        """,
        expected={"id": [1], "value": [100]},
        compare_with="sqlite",
    )

    # INTERSECT with ORDER BY
    assert_sql_matches(
        {"df1": df1, "df3": df3},
        query="""
            SELECT * FROM df1
            INTERSECT
            SELECT * FROM df3
            ORDER BY id DESC
        """,
        expected={"id": [3, 2], "value": [300, 200]},
        compare_with="sqlite",
    )

    # INTERSECT with ORDER BY and FETCH (df1 ∩ df3 = {(2,200), (3,300)})
    assert_sql_matches(
        {"df1": df1, "df2": df2, "df3": df3},
        query="""
            (
              SELECT * FROM df1
              UNION
              SELECT * FROM df2
              INTERSECT
              SELECT * FROM df3
            )
            ORDER BY id
            FETCH FIRST 4 ROWS ONLY
        """,
        expected={
            "id": [1, 2, 3, 4],
            "value": [100, 200, 300, 400],
        },
        compare_with="duckdb",
    )

    # Chained UNION with overall ORDER BY
    for open_paren, close_paren, compare_with in (
        ("", "", "sqlite"),
        ("", "", "duckdb"),
        ("(", ")", "duckdb"),
    ):
        assert_sql_matches(
            {"df1": df1, "df2": df2, "df3": df3},
            query=f"""
                {open_paren}
                SELECT * FROM df1
                UNION
                SELECT * FROM df2
                UNION
                SELECT * FROM df3
                {close_paren}
                ORDER BY value
            """,
            expected={
                "id": [1, 2, 3, 4, 5, 6],
                "value": [100, 200, 300, 400, 500, 600],
            },
            compare_with=compare_with,  # type: ignore[arg-type]
        )

    # UNION with ORDER BY on expression (wrapped in subquery)
    assert_sql_matches(
        {"df1": df1, "df2": df2},
        query="""
            SELECT * FROM (
                SELECT id, value FROM df1
                UNION ALL
                SELECT id, value FROM df2
            ) AS combined
            ORDER BY value % 200, id
        """,
        expected={
            "id": [2, 4, 6, 1, 3, 5],
            "value": [200, 400, 600, 100, 300, 500],
        },
        compare_with="sqlite",
    )


def test_except_all_with_reserved_internal_column_name() -> None:
    # `EXCEPT ALL` numbers duplicate rows in a helper column; that name must not be
    # able to collide with a user column.
    name = "__POLARS_SQL_SETOP_OCCURRENCE"
    frames = {
        "x": pl.DataFrame({name: [1, 1, 2]}),
        "y": pl.DataFrame({name: [1]}),
    }
    res = pl.SQLContext(frames=frames, eager=True).execute(
        "SELECT * FROM x EXCEPT ALL SELECT * FROM y"
    )
    assert res.columns == [name]
    assert sorted(res[name].to_list()) == [1, 2]


@pytest.mark.parametrize("op", ["EXCEPT", "INTERSECT", "EXCEPT ALL", "INTERSECT ALL"])
def test_except_intersect_column_supertypes(op: str) -> None:
    df = pl.DataFrame(
        {"k": [1, 2, 2], "v": [Decimal("1.50"), Decimal("0"), Decimal("0")]},
        schema={"k": pl.Int32, "v": pl.Decimal(15, 2)},
    )
    assert_sql_matches(
        frames={"t": df},
        query=f"SELECT k, SUM(v) AS s FROM t GROUP BY k {op} SELECT k, 0 FROM t",
        compare_with="duckdb",
        check_row_order=False,
        check_dtypes=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize("op", ["EXCEPT", "INTERSECT", "EXCEPT ALL", "INTERSECT ALL"])
def test_except_intersect_cast_overflow_raises(op: str) -> None:
    query = f"""
        SELECT CAST(99999999999999999999999999999999999999 AS DECIMAL(38,0)) AS x
        {op}
        SELECT CAST(NULL AS DECIMAL(38,1))
    """
    with pytest.raises(pl.exceptions.InvalidOperationError):
        pl.sql(query, eager=True)


@pytest.mark.parametrize("op", ["EXCEPT", "INTERSECT"])
def test_except_intersect_struct_fields_by_name(op: str) -> None:
    # Struct fields are matched by name, as in UNION.
    df = pl.DataFrame(
        {"ab": [{"a": 1, "b": 2}], "ba": [{"b": 2, "a": 1}], "a": [{"a": 1}]}
    )
    res = df.sql(f"SELECT ab AS s FROM self {op} SELECT ba AS s FROM self")
    assert res["s"].to_list() == ([] if op == "EXCEPT" else [{"a": 1, "b": 2}])
    res = df.sql(f"SELECT a AS s FROM self {op} SELECT ab AS s FROM self")
    assert res["s"].to_list() == ([{"a": 1, "b": None}] if op == "EXCEPT" else [])


@pytest.mark.parametrize("nesting", ["struct", "list", "map"])
@pytest.mark.parametrize("op", ["EXCEPT", "INTERSECT"])
def test_except_intersect_nested_struct_fields_by_name(op: str, nesting: str) -> None:
    # One side misses a field and has another dtype for the field they share.
    def nest(dtype: pl.DataType, value: Any) -> tuple[pl.DataType, Any]:
        if nesting == "list":
            return pl.List(dtype), [value]
        if nesting == "map":
            return pl.Map(pl.String, dtype), {"k": value}
        return dtype, value

    narrow_dtype, narrow_value = nest(pl.Struct({"x": pl.Int64}), {"x": 1})
    wide_dtype, wide_value = nest(
        pl.Struct({"x": pl.Float64, "y": pl.String}), {"x": 1.0, "y": None}
    )
    ctx = pl.SQLContext(
        a=pl.DataFrame({"m": [narrow_value]}, schema={"m": narrow_dtype}),
        b=pl.DataFrame({"m": [wide_value]}, schema={"m": wide_dtype}),
    )
    res = ctx.execute(f"SELECT m FROM a {op} SELECT m FROM b", eager=True)
    assert res.schema == {"m": wide_dtype}
    assert res["m"].to_list() == ([] if op == "EXCEPT" else [wide_value])


@pytest.mark.parametrize("op", ["EXCEPT", "INTERSECT"])
def test_except_intersect_struct_cast_overflow_raises(op: str) -> None:
    df = pl.DataFrame(
        {"l": [{"a": Decimal(10**37)}], "r": [{"a": None, "b": 1}]},
        schema={
            "l": pl.Struct({"a": pl.Decimal(38, 0)}),
            "r": pl.Struct({"a": pl.Decimal(38, 2), "b": pl.Int64}),
        },
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.sql(f"SELECT l AS s FROM self {op} SELECT r AS s FROM self")


@pytest.mark.parametrize("op", ["EXCEPT", "INTERSECT"])
def test_except_intersect_temporal_cast_overflow_raises(op: str) -> None:
    ctx = pl.SQLContext(
        a=pl.DataFrame({"s": [date(2500, 1, 1)]}),
        b=pl.DataFrame({"s": pl.Series([None], dtype=pl.Datetime("ns"))}),
    )
    with pytest.raises(pl.exceptions.InvalidOperationError):
        ctx.execute(f"SELECT s FROM a {op} SELECT s FROM b", eager=True)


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


@pytest.mark.parametrize(
    ("last", "expected"),
    [("UNION", [1, 2]), ("UNION ALL", [1, 1, 1, 2])],
)
def test_union_alternating_quantifiers(last: str, expected: list[int]) -> None:
    sql = f"""
        SELECT 1 AS x
        UNION ALL SELECT 1 AS y
        UNION SELECT 2
        UNION ALL SELECT 2
        UNION DISTINCT SELECT 1
        UNION ALL SELECT 1
        {last} SELECT 1
        ORDER BY x
    """
    assert pl.SQLContext().execute(sql, eager=True)["x"].to_list() == expected


def test_union_alternating_before_cast() -> None:
    sql = """
        SELECT CAST('-0.0' AS DOUBLE) AS x
        UNION SELECT CAST('0.0' AS DOUBLE)
        UNION ALL SELECT CAST('0.0' AS DOUBLE)
        UNION ALL SELECT 'end'
        ORDER BY x
    """
    # Only the first pair is deduplicated, before the conversion to text.
    assert pl.SQLContext().execute(sql, eager=True)["x"].to_list() in (
        ["-0.0", "0.0", "end"],
        ["0.0", "0.0", "end"],
    )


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


@pytest.mark.parametrize("op", ["UNION ALL", "UNION", "UNION DISTINCT"])
def test_union_decimal_integer_string_31726(op: str) -> None:
    sql = f"""
        SELECT CAST(1.5 AS DECIMAL(38, 1)) AS x
        {op} SELECT 2
        {op} SELECT 'end'
        ORDER BY x
    """
    result = pl.SQLContext().execute(sql, eager=True)
    assert result["x"].to_list() == ["1.5", "2.0", "end"]


def test_union_implicit_and_explicit_distinct_31726() -> None:
    sql = """
        SELECT 2 AS x
        UNION DISTINCT SELECT 1 AS y
        UNION SELECT 1 AS z
        UNION DISTINCT SELECT 2
        ORDER BY x
    """
    result = pl.SQLContext().execute(sql, eager=True)
    assert result["x"].to_list() == [1, 2]


@pytest.mark.parametrize(
    ("op", "expected"),
    [("EXCEPT", [4]), ("INTERSECT", [None, 2])],
)
def test_distinct_set_chain_31726(op: str, expected: list[int | None]) -> None:
    ctx = pl.SQLContext(
        a=pl.DataFrame({"x": [None, None, 1, 2, 3, 4, 4]}),
        b=pl.DataFrame({"y": [None, 1, 2, 2]}),
        c=pl.DataFrame({"z": [2, 3, None]}),
        d=pl.DataFrame({"w": [None, 2]}),
    )
    sql = f"""
        SELECT * FROM a
        {op} SELECT * FROM b
        {op} DISTINCT SELECT * FROM c
        {op} SELECT * FROM d
        ORDER BY x NULLS FIRST
    """
    assert_frame_equal(ctx.execute(sql, eager=True), pl.DataFrame({"x": expected}))


@pytest.mark.parametrize("op", ["EXCEPT", "INTERSECT"])
def test_set_chain_cast_boundary_31726(op: str) -> None:
    ctx = pl.SQLContext()
    pair = f"SELECT 1 AS x {op} SELECT 1 AS y"
    tail = f" {op} SELECT 1.0::DOUBLE AS z {op} SELECT 1.0::DOUBLE AS w"
    assert_frame_equal(
        ctx.execute(pair + tail, eager=True),
        ctx.execute(f"({pair}){tail}", eager=True),
    )


@pytest.mark.parametrize(
    ("op", "xs"),
    [
        ("UNION ALL BY NAME", [1, 1, 2, None]),
        ("UNION BY NAME", [1, 2, None]),
        ("UNION DISTINCT BY NAME", [1, 2, None]),
    ],
)
def test_union_chain_by_name_31726(op: str, xs: list[int | None]) -> None:
    sql = f"""
        SELECT 1 AS a, 10 AS b
        {op} SELECT 20 AS b, 2 AS a
        {op} SELECT 99 AS c
        {op} SELECT 1 AS a, 10 AS b
        ORDER BY a NULLS LAST
    """
    expected = pl.DataFrame(
        {
            "a": xs,
            "b": [None if x is None else x * 10 for x in xs],
            "c": [None] * (len(xs) - 1) + [99],
        },
        schema={"a": pl.Int32, "b": pl.Int32, "c": pl.Int32},
    )
    assert_frame_equal(pl.SQLContext().execute(sql, eager=True), expected)


def test_union_by_name_duplicate_boundaries_31726() -> None:
    sql = """
        SELECT 1 AS x
        UNION BY NAME SELECT 1 AS x
        UNION DISTINCT BY NAME SELECT 1 AS x
        UNION ALL BY NAME SELECT 1 AS x
        UNION ALL BY NAME SELECT 1 AS x
    """
    assert pl.SQLContext().execute(sql, eager=True).rows() == [(1,), (1,), (1,)]


@pytest.mark.parametrize("op", ["UNION ALL BY NAME", "UNION BY NAME"])
def test_union_by_name_intermediate_cast_31726(op: str) -> None:
    sql = f"""
        SELECT CAST(1.5 AS DECIMAL(38, 1)) AS x
        {op} SELECT 1 AS y
        {op} SELECT 2 AS x
        {op} SELECT 'end' AS x
        ORDER BY x NULLS LAST
    """
    assert pl.SQLContext().execute(sql, eager=True).rows() == [
        ("1.5", None),
        ("2.0", None),
        ("end", None),
        (None, 1),
    ]


def test_union_by_name_distinct_before_cast_31726() -> None:
    sql = """
        SELECT CAST('-0.0' AS DOUBLE) AS x
        UNION BY NAME SELECT CAST('0.0' AS DOUBLE) AS x
        UNION DISTINCT BY NAME SELECT 'end' AS x
        ORDER BY x
    """
    # Either signed zero may survive DISTINCT before the conversion to text.
    assert pl.SQLContext().execute(sql, eager=True)["x"].to_list() in (
        ["-0.0", "end"],
        ["0.0", "end"],
    )


@pytest.fixture
def set_op_time_zones() -> pl.SQLContext[pl.LazyFrame]:
    def frame(ms: int, zone: str) -> pl.DataFrame:
        return pl.DataFrame({"ts": [ms]}, schema={"ts": pl.Datetime("ms", zone)})

    # The first and last inputs represent the same instant in different zones.
    return pl.SQLContext(
        a=frame(0, "Asia/Tokyo"),
        b=frame(1, "Asia/Tokyo"),
        c=frame(2, "Europe/Paris"),
        d=frame(0, "America/New_York"),
    )


@pytest.mark.parametrize(
    ("op", "expected"),
    [("UNION", [0, 1, 2]), ("UNION ALL", [0, 0, 1, 2])],
)
def test_union_chain_time_zones_31726(
    set_op_time_zones: pl.SQLContext[pl.LazyFrame], op: str, expected: list[int]
) -> None:
    sql = f"""
        SELECT ts FROM a
        {op} SELECT ts FROM b
        {op} SELECT ts AS other FROM c
        {op} SELECT ts FROM d
        ORDER BY ts
    """
    assert_frame_equal(
        set_op_time_zones.execute(sql, eager=True),
        pl.DataFrame({"ts": expected}, schema={"ts": pl.Datetime("ms", "UTC")}),
    )


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        ("UNION BY NAME", [0, 2, None]),
        ("UNION DISTINCT BY NAME", [0, 2, None]),
        ("UNION ALL BY NAME", [0, 0, 2, None]),
    ],
)
def test_union_by_name_chain_time_zones_31726(
    set_op_time_zones: pl.SQLContext[pl.LazyFrame], op: str, expected: list[int | None]
) -> None:
    sql = f"""
        SELECT ts, 1 AS id FROM a
        {op} SELECT 1 AS id FROM b
        {op} SELECT 1 AS id, ts FROM c
        {op} SELECT ts, 1 AS id FROM d
        ORDER BY ts NULLS LAST
    """
    assert_frame_equal(
        set_op_time_zones.execute(sql, eager=True),
        pl.DataFrame(
            {"ts": expected, "id": [1] * len(expected)},
            schema={"ts": pl.Datetime("ms", "UTC"), "id": pl.Int32},
        ),
    )
