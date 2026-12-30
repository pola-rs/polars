from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import pytest

import polars as pl
from polars.exceptions import (
    ColumnNotFoundError,
    ComputeError,
    InvalidOperationError,
    SchemaError,
    SQLInterfaceError,
    SQLSyntaxError,
)
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches


@pytest.fixture
def foods_ipc_path() -> Path:
    return Path(__file__).parent.parent / "io" / "files" / "foods1.ipc"


@pytest.mark.parametrize(
    ("sql", "expected"),
    [
        (
            "SELECT * FROM tbl_a LEFT SEMI JOIN tbl_b USING (a,c)",
            pl.DataFrame({"a": [2], "b": [0], "c": ["y"]}),
        ),
        (
            "SELECT * FROM tbl_a SEMI JOIN tbl_b USING (a,c)",
            pl.DataFrame({"a": [2], "b": [0], "c": ["y"]}),
        ),
        (
            "SELECT * FROM tbl_a LEFT SEMI JOIN tbl_b USING (a)",
            pl.DataFrame({"a": [1, 2, 3], "b": [4, 0, 6], "c": ["w", "y", "z"]}),
        ),
        (
            "SELECT * FROM tbl_a LEFT ANTI JOIN tbl_b USING (a)",
            pl.DataFrame(schema={"a": pl.Int64, "b": pl.Int64, "c": pl.String}),
        ),
        (
            "SELECT * FROM tbl_a ANTI JOIN tbl_b USING (a)",
            pl.DataFrame(schema={"a": pl.Int64, "b": pl.Int64, "c": pl.String}),
        ),
        (
            "SELECT * FROM tbl_a LEFT SEMI JOIN tbl_b USING (b) LEFT SEMI JOIN tbl_c USING (c)",
            pl.DataFrame({"a": [1, 3], "b": [4, 6], "c": ["w", "z"]}),
        ),
        (
            "SELECT * FROM tbl_a LEFT ANTI JOIN tbl_b USING (b) LEFT SEMI JOIN tbl_c USING (c)",
            pl.DataFrame({"a": [2], "b": [0], "c": ["y"]}),
        ),
        (
            "SELECT * FROM tbl_a RIGHT ANTI JOIN tbl_b USING (b) LEFT SEMI JOIN tbl_c USING (c)",
            pl.DataFrame({"a": [2], "b": [5], "c": ["y"]}),
        ),
        (
            "SELECT * FROM tbl_a RIGHT SEMI JOIN tbl_b USING (b) RIGHT SEMI JOIN tbl_c USING (c)",
            pl.DataFrame({"c": ["z"], "d": [25.5]}),
        ),
        (
            "SELECT * FROM tbl_a RIGHT SEMI JOIN tbl_b USING (b) RIGHT ANTI JOIN tbl_c USING (c)",
            pl.DataFrame({"c": ["w", "y"], "d": [10.5, -50.0]}),
        ),
    ],
)
def test_join_anti_semi(sql: str, expected: pl.DataFrame) -> None:
    frames = {
        "tbl_a": pl.DataFrame({"a": [1, 2, 3], "b": [4, 0, 6], "c": ["w", "y", "z"]}),
        "tbl_b": pl.DataFrame({"a": [3, 2, 1], "b": [6, 5, 4], "c": ["x", "y", "z"]}),
        "tbl_c": pl.DataFrame({"c": ["w", "y", "z"], "d": [10.5, -50.0, 25.5]}),
    }
    ctx = pl.SQLContext(frames, eager=True)
    assert_frame_equal(expected, ctx.execute(sql))


@pytest.mark.parametrize(
    ("join", "expected"),
    [
        ("RIGHT SEMI JOIN r ON l.lk = r.rk", [2, 3]),
        ("RIGHT SEMI JOIN r ON rk = lk", [2, 3]),
        ("RIGHT ANTI JOIN r ON l.lk = r.rk", [4]),
        ("RIGHT SEMI JOIN r ON l.v = r.v", [2, 4]),
        ("RIGHT SEMI JOIN r ON l.lk = r.rk AND l.v = r.v", [2]),
        ("RIGHT SEMI JOIN r ON TRUE", [2, 3, 4]),
        ("RIGHT ANTI JOIN r ON TRUE", []),
        ("JOIN m ON l.lk = m.mk RIGHT SEMI JOIN r ON m.mk = r.rk", [3]),
        ("JOIN m ON l.lk = m.mk RIGHT ANTI JOIN r ON r.rk = m.mk", [2, 4]),
    ],
)
def test_join_right_semi_anti_on(join: str, expected: list[int]) -> None:
    frames = {
        "l": pl.DataFrame({"lk": [1, 2, 3], "v": [10, 20, 40]}),
        "m": pl.DataFrame({"mk": [1, 3]}),
        "r": pl.DataFrame({"rk": [2, 3, 4], "v": [20, 30, 10]}),
    }
    out = pl.SQLContext(frames).execute(
        f"SELECT * FROM l {join} ORDER BY rk", eager=True
    )
    r = frames["r"]
    assert_frame_equal(out, r.filter(pl.col("rk").is_in(expected)))


@pytest.mark.parametrize(
    ("query", "relation"),
    [
        ("SELECT r.v FROM l SEMI JOIN r ON l.lk = r.rk", "r"),
        ("SELECT * FROM l ANTI JOIN r ON l.lk = r.rk WHERE r.v > 0", "r"),
        ("SELECT l.lk FROM l SEMI JOIN r ON l.lk = r.rk ORDER BY r.v", "r"),
        ("SELECT l.v FROM l RIGHT SEMI JOIN r ON l.lk = r.rk", "l"),
        ("SELECT l.lk FROM l SEMI JOIN r ON l.lk = r.rk JOIN m ON m.mk = r.rk", "r"),
        ("SELECT m.mk FROM m, l SEMI JOIN r ON l.lk = r.rk WHERE m.mk = r.rk", "r"),
    ],
)
def test_join_semi_anti_drops_relation(query: str, relation: str) -> None:
    frames = {
        "l": pl.DataFrame({"lk": [1, 2, 3], "v": [10, 20, 40]}),
        "m": pl.DataFrame({"mk": [1, 3]}),
        "r": pl.DataFrame({"rk": [2, 3, 4], "v": [20, 30, 10]}),
    }
    with pytest.raises(
        SQLInterfaceError, match=f"no table or struct column named '{relation}'"
    ):
        pl.SQLContext(frames).execute(query, eager=True)


def test_join_right_semi_in_implicit_join() -> None:
    frames = {
        "m": pl.DataFrame({"k": [1]}),
        "l": pl.DataFrame({"k": [2]}),
        "r": pl.DataFrame({"k": [2]}),
    }
    res = pl.SQLContext(frames).execute(
        "SELECT r.k AS rk, m.k AS mk FROM m, l RIGHT SEMI JOIN r ON l.k = r.k "
        "WHERE m.k + 1 = r.k",
        eager=True,
    )
    assert res.rows() == [(2, 1)]


def test_join_cross() -> None:
    frames = {
        "tbl_a": pl.DataFrame({"a": [1, 2, 3], "b": [4, 0, 6], "c": ["w", "y", "z"]}),
        "tbl_b": pl.DataFrame({"a": [3, 2, 1], "b": [6, 5, 4], "c": ["x", "y", "z"]}),
    }
    with pl.SQLContext(frames, eager=True) as ctx:
        out = ctx.execute(
            """
            SELECT *
            FROM tbl_a
            CROSS JOIN tbl_b
            ORDER BY a, b, c
            """
        )
        assert out.rows() == [
            (1, 4, "w", 3, 6, "x"),
            (1, 4, "w", 2, 5, "y"),
            (1, 4, "w", 1, 4, "z"),
            (2, 0, "y", 3, 6, "x"),
            (2, 0, "y", 2, 5, "y"),
            (2, 0, "y", 1, 4, "z"),
            (3, 6, "z", 3, 6, "x"),
            (3, 6, "z", 2, 5, "y"),
            (3, 6, "z", 1, 4, "z"),
        ]


def test_join_cross_11927() -> None:
    df1 = pl.DataFrame({"id": [1, 2, 3]})
    df2 = pl.DataFrame({"id": [3, 4, 5]})
    df3 = pl.DataFrame({"id": [4, 5, 6]})

    res = pl.sql("SELECT df1.id FROM df1 CROSS JOIN df2 WHERE df1.id = df2.id")
    assert_frame_equal(res.collect(), pl.DataFrame({"id": [3]}))

    res = pl.sql("SELECT * FROM df1 CROSS JOIN df3 WHERE df1.id = df3.id")
    assert res.collect().is_empty()


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_cross_join_filter_decimal_scales_29762(engine: Any) -> None:
    pv = pl.DataFrame(
        {"ps_partkey": [1, 2, 3], "value": ["10.50", "2.25", "7.00"]},
        schema_overrides={"value": pl.Decimal(38, 2)},
    )
    src = pl.DataFrame({"v": ["100.00"]}, schema_overrides={"v": pl.Decimal(38, 2)})
    res = pl.SQLContext(pv=pv, src=src).execute(
        """
        WITH gv AS (SELECT SUM(v) * (0.0001 / 30) AS threshold FROM src)
        SELECT pv.ps_partkey FROM pv CROSS JOIN gv
        WHERE pv.value > gv.threshold ORDER BY pv.value DESC
        """
    )
    assert res.collect(engine=engine)["ps_partkey"].to_list() == [1, 3, 2]


def test_cross_join_unnest_from_table() -> None:
    df = pl.DataFrame({"id": [1, 2], "items": [[100, 200], [300, 400, 500]]})
    assert_sql_matches(
        frames=df,
        query="""
            SELECT id, item
            FROM self CROSS JOIN UNNEST(items) AS item
            ORDER BY id DESC, item ASC
        """,
        compare_with="duckdb",
        expected={
            "id": [2, 2, 2, 1, 1],
            "item": [300, 400, 500, 100, 200],
        },
    )


def test_cross_join_unnest_from_cte() -> None:
    assert_sql_matches(
        {},
        query="""
            WITH data AS (
                SELECT 'xyz' AS id, [0,1,2] AS items
                UNION ALL
                SELECT 'abc', [3,4]
            )
            SELECT id, item
            FROM data CROSS JOIN UNNEST(items) AS item
            ORDER BY item
        """,
        compare_with="duckdb",
        expected={
            "id": ["xyz", "xyz", "xyz", "abc", "abc"],
            "item": [0, 1, 2, 3, 4],
        },
    )


@pytest.mark.parametrize(
    "join_clause",
    [
        "ON f1.category = f2.category",
        "ON f2.category = f1.category",
        "USING (category)",
    ],
)
def test_join_inner(foods_ipc_path: Path, join_clause: str) -> None:
    foods1 = pl.scan_ipc(foods_ipc_path)
    foods2 = foods1
    schema = foods1.collect_schema()

    out = pl.sql(
        f"""
        SELECT *
        FROM
          (SELECT * FROM foods1 WHERE fats_g != 0) f1
        INNER JOIN
          (SELECT * FROM foods2 WHERE fats_g = 0) f2
        {join_clause}
        ORDER BY ALL
        LIMIT 2
        """,
        eager=True,
    )
    expected = pl.DataFrame(
        {
            "category": ["fruit", "fruit"],
            "calories": [50, 50],
            "fats_g": [4.5, 4.5],
            "sugars_g": [0, 0],
            "category:f2": ["fruit", "fruit"],
            "calories:f2": [30, 30],
            "fats_g:f2": [0.0, 0.0],
            "sugars_g:f2": [3, 5],
        }
    )
    assert_frame_equal(expected, out, check_dtypes=False)


def test_join_inner_15663() -> None:
    df_a = pl.DataFrame({"LOCID": [1, 2, 3], "VALUE": [0.1, 0.2, 0.3]})
    df_b = pl.DataFrame({"LOCID": [1, 2, 3], "VALUE": [25.6, 53.4, 12.7]})
    df_expected = pl.DataFrame(
        {
            "LOCID": [1, 2, 3],
            "VALUE_A": [0.1, 0.2, 0.3],
            "VALUE_B": [25.6, 53.4, 12.7],
        }
    )
    with pl.SQLContext(register_globals=True, eager=True) as ctx:
        query = """
            SELECT
                a.LOCID,
                a.VALUE AS VALUE_A,
                b.VALUE AS VALUE_B
            FROM df_a AS a INNER JOIN df_b AS b USING (LOCID)
            ORDER BY LOCID
        """
        actual = ctx.execute(query)
        assert_frame_equal(df_expected, actual)


@pytest.mark.parametrize(
    ("join_clause", "expected_error"),
    [
        (
            """
            INNER JOIN tbl_b USING (a,b)
            INNER JOIN tbl_c USING (c)
            """,
            None,
        ),
        (
            """
            INNER JOIN tbl_b ON tbl_a.a = tbl_b.a AND tbl_a.b = tbl_b.b
            INNER JOIN tbl_c ON tbl_b.c = tbl_c.c
            """,
            None,
        ),
        (
            """
            INNER JOIN tbl_b ON tbl_a.a = tbl_b.a AND tbl_a.b = tbl_b.b
            INNER JOIN tbl_c ON tbl_a.c = tbl_c.c  --<< (no "c" in 'tbl_a')
            """,
            "no column named 'c' found in table 'tbl_a'",
        ),
    ],
)
def test_join_inner_multi(join_clause: str, expected_error: str | None) -> None:
    frames = {
        "tbl_a": pl.DataFrame({"a": [1, 2, 3], "b": [4, None, 6]}),
        "tbl_b": pl.DataFrame({"a": [3, 2, 1], "b": [6, 5, 4], "c": ["x", "y", "z"]}),
        "tbl_c": pl.DataFrame({"c": ["w", "y", "z"], "d": [10.5, -50.0, 25.5]}),
    }
    with pl.SQLContext(frames) as ctx:
        assert ctx.tables() == ["tbl_a", "tbl_b", "tbl_c"]
        query = f"""
            SELECT tbl_a.a, tbl_a.b, tbl_b.c, tbl_c.d
            FROM tbl_a {join_clause}
            ORDER BY tbl_a.a DESC
        """
        try:
            out = ctx.execute(query)
            assert out.collect().rows() == [(1, 4, "z", 25.5)]

        except SQLInterfaceError as err:
            if not (expected_error and expected_error in str(err)):
                raise


@pytest.mark.parametrize(
    "join_clause",
    [
        """
        LEFT JOIN tbl_b USING (a,b)
        LEFT JOIN tbl_c USING (c)
        """,
        """
        LEFT JOIN tbl_b ON tbl_a.a = tbl_b.a AND tbl_a.b = tbl_b.b
        LEFT JOIN tbl_c ON tbl_b.c = tbl_c.c
        """,
    ],
)
def test_join_left_multi(join_clause: str) -> None:
    frames = {
        "tbl_a": pl.DataFrame({"a": [1, 2, 3], "b": [4, None, 6]}),
        "tbl_b": pl.DataFrame({"a": [3, 2, 1], "b": [6, 5, 4], "c": ["x", "y", "z"]}),
        "tbl_c": pl.DataFrame({"c": ["w", "y", "z"], "d": [10.5, -50.0, 25.5]}),
    }
    with pl.SQLContext(frames) as ctx:
        for select_cols in (
            "tbl_a.a, tbl_a.b, tbl_b.c, tbl_c.d",
            "tbl_a.a, tbl_a.b, tbl_b.c, d",
        ):
            out = ctx.execute(
                f"SELECT {select_cols} FROM tbl_a {join_clause} ORDER BY a DESC"
            )
            assert out.collect().rows() == [
                (3, 6, "x", None),
                (2, None, None, None),
                (1, 4, "z", 25.5),
            ]


def test_join_left_multi_nested() -> None:
    frames = {
        "tbl_a": pl.DataFrame({"a": [1, 2, 3], "b": [4, None, 6]}),
        "tbl_b": pl.DataFrame({"a": [3, 2, 1], "b": [6, 5, 4], "c": ["x", "y", "z"]}),
        "tbl_c": pl.DataFrame({"c": ["w", "y", "z"], "d": [10.5, -50.0, 25.5]}),
    }
    with pl.SQLContext(frames) as ctx:
        out = ctx.execute(
            """
            SELECT tbl_x.a, tbl_x.b, tbl_x.c, tbl_c.d FROM (
                SELECT *
                FROM tbl_a
                LEFT JOIN tbl_b ON tbl_a.a = tbl_b.a AND tbl_a.b = tbl_b.b
            ) tbl_x
            LEFT JOIN tbl_c ON tbl_x.c = tbl_c.c
            ORDER BY tbl_x.a ASC
            """
        ).collect()

        assert out.rows() == [
            (1, 4, "z", 25.5),
            (2, None, None, None),
            (3, 6, "x", None),
        ]


def test_join_misc_13618() -> None:
    import polars as pl

    df = pl.DataFrame(
        {
            "A": [1, 2, 3, 4, 5],
            "B": [5, 4, 3, 2, 1],
            "fruits": ["banana", "banana", "apple", "apple", "banana"],
            "cars": ["beetle", "audi", "beetle", "beetle", "beetle"],
        }
    )
    res = (
        pl.SQLContext(t=df, t1=df, eager=True)
        .execute(
            """
            SELECT t.A, t.fruits, t1.B, t1.cars
            FROM t
            JOIN t1 ON t.A = t1.B
            ORDER BY t.A DESC
            """
        )
        .to_dict(as_series=False)
    )
    assert res == {
        "A": [5, 4, 3, 2, 1],
        "fruits": ["banana", "apple", "apple", "banana", "banana"],
        "B": [5, 4, 3, 2, 1],
        "cars": ["beetle", "audi", "beetle", "beetle", "beetle"],
    }


def test_join_misc_16255() -> None:
    df1 = pl.read_csv(BytesIO(b"id,data\n1,open"))
    df2 = pl.read_csv(BytesIO(b"id,data\n1,closed"))
    res = pl.sql(
        """
        SELECT a.id, a.data AS d1, b.data AS d2
        FROM df1 AS a JOIN df2 AS b
        ON a.id = b.id
        """,
        eager=True,
    )
    assert res.rows() == [(1, "open", "closed")]


@pytest.mark.parametrize(
    "constraint",
    [
        # single non-equi operators (resolved via `join_where`)
        "orders.amount > thresholds.min_amount",
        "orders.amount >= thresholds.min_amount",
        "orders.amount < thresholds.min_amount",
        "orders.amount <= thresholds.min_amount",
        "orders.amount != thresholds.min_amount",
        # range condition (two inequalities)
        "orders.amount > thresholds.min_amount AND orders.amount < 60",
        # mixed equi + non-equi
        "orders.region = thresholds.region AND orders.amount > thresholds.min_amount",
    ],
)
def test_non_equi_joins(constraint: str) -> None:
    frames = {
        "orders": pl.DataFrame({"region": [1, 1, 2, 2], "amount": [10, 40, 20, 50]}),
        "thresholds": pl.DataFrame({"region": [1, 2], "min_amount": [25, 25]}),
    }
    assert_sql_matches(
        frames=frames,
        query=f"""
            SELECT orders.amount, thresholds.min_amount
            FROM orders INNER JOIN thresholds ON {constraint}
        """,
        compare_with=("sqlite", "duckdb"),
        check_dtypes=False,
        check_row_order=False,
    )


def test_non_equi_left_join() -> None:
    # https://github.com/pola-rs/polars/issues/28875
    ctx = pl.SQLContext(
        v=pl.LazyFrame({"key": ["A", "B", "C"], "lo": [0, 0, 0], "hi": [10, 10, 10]}),
        s=pl.LazyFrame({"key": ["A", "A", "B"], "t": [5, 7, 50]}),
    )
    got = ctx.execute(
        """
        SELECT v.key AS key, s.t AS t
        FROM v LEFT JOIN s
          ON s.key = v.key AND s.t > v.lo AND s.t <= v.hi
        """
    ).collect()
    assert sorted(got.iter_rows(), key=str) == [
        ("A", 5),
        ("A", 7),
        ("B", None),
        ("C", None),
    ]


def test_non_equi_left_join_null_keys() -> None:
    # Rows with a null join-key value can never satisfy an inequality predicate and
    # must be null-extended, not silently dropped.
    ctx = pl.SQLContext(
        v=pl.LazyFrame({"lo": [0, None, 5]}),
        s=pl.LazyFrame({"t": [1, 2, 3]}),
    )
    got = ctx.execute("SELECT v.lo, s.t FROM v LEFT JOIN s ON s.t > v.lo").collect()
    assert sorted(got.iter_rows(), key=str) == [
        (0, 1),
        (0, 2),
        (0, 3),
        (5, None),
        (None, None),
    ]


def test_non_equi_right_join_pure() -> None:
    # A pure (no equality key) non-equi RIGHT JOIN is implemented by flipping the
    # inputs, so verify the flip preserves column naming/order and null-extension.
    ctx = pl.SQLContext(
        v=pl.LazyFrame({"lo": [0, 5]}),
        s=pl.LazyFrame({"t": [1, 6]}),
    )
    got = ctx.execute("SELECT v.lo, s.t FROM v RIGHT JOIN s ON s.t > v.lo").collect()
    assert sorted(got.iter_rows(), key=str) == [
        (0, 1),
        (0, 6),
        (5, 6),
    ]


@pytest.mark.parametrize("join_type", ["RIGHT", "FULL"])
@pytest.mark.parametrize(
    "condition",
    [
        "s.key = v.key AND s.t > v.lo AND s.t <= v.hi",
        "s.t > v.lo AND s.t <= v.hi",
        "v.hi > 5",
        "s.key IS NOT NULL",
    ],
)
def test_non_equi_right_and_full_join(join_type: str, condition: str) -> None:
    assert_sql_matches(
        frames={
            "v": pl.DataFrame(
                {
                    "key": ["A", "B", "C", None],
                    "lo": [0, 0, 6, 1],
                    "hi": [10, 10, 10, 4],
                }
            ),
            "s": pl.DataFrame({"key": ["A", "A", "B", None], "t": [5, 7, 50, 3]}),
        },
        query=f"SELECT v.key, v.lo, s.key AS s_key, s.t FROM v {join_type} JOIN s ON {condition}",
        compare_with="duckdb",
        check_row_order=False,
    )


@pytest.mark.parametrize("join_type", ["LEFT SEMI", "LEFT ANTI"])
def test_non_equi_semi_anti_joins_unsupported(join_type: str) -> None:
    # A non-equi ON clause routes through `join_where`, which has no semi or anti join.
    ctx = pl.SQLContext(
        v=pl.LazyFrame({"key": ["A", "B", "C"], "lo": [0, 0, 0], "hi": [10, 10, 10]}),
        s=pl.LazyFrame({"key": ["A", "A", "B"], "t": [5, 7, 50]}),
    )
    with pytest.raises(
        InvalidOperationError,
        match="join is not supported with non-equi join conditions",
    ):
        ctx.execute(
            f"""
            SELECT v.key AS key
            FROM v {join_type} JOIN s
              ON s.key = v.key AND s.t > v.lo AND s.t <= v.hi
            """
        ).collect()


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # two-table equi-join (comma syntax with the join key in WHERE)
        (
            "SELECT df1.a, df1.b, df3.c FROM df1, df3 WHERE df1.a = df3.a",
            {"a": [2, 3], "b": [3, 4], "c": [3, 4]},
        ),
        # two-table join with an additional residual (non-join) filter
        (
            "SELECT df1.a, df3.c FROM df1, df3 WHERE df1.a = df3.a AND df1.b > 3",
            {"a": [3], "c": [4]},
        ),
        # implicit join with a non-equi bridging condition (no equi key)
        (
            "SELECT df1.a, df3.c FROM df1, df3 WHERE df1.a < df3.a",
            {"a": [1, 1, 1, 2, 2, 3], "c": [3, 4, 8, 4, 8, 8]},
        ),
        # three tables, each bridged back to the base table
        (
            """
            SELECT df1.a, df1.b, df3.c
            FROM df1, df2, df3
            WHERE df1.a = df2.a AND df1.b = df2.b
              AND df3.a = df1.a AND df3.b = df1.b
            """,
            {"a": [2, 3], "b": [3, 4], "c": [3, 4]},
        ),
        # three tables bridged via an *intermediate* table (df2.x = df3.x),
        # not the base table; exercises chained-join key resolution
        (
            """
            SELECT df1.a, df3.c
            FROM df1, df2, df3
            WHERE df1.a = df2.a AND df2.b = df3.b
            """,
            {"a": [2, 3], "c": [3, 4]},
        ),
        # bridging table listed *after* the relation it connects: df3 has no predicate
        # against df1, only against df2, which comes later in the FROM clause.
        (
            """
            SELECT df1.a, df3.c
            FROM df1, df3, df2
            WHERE df1.a = df2.a AND df2.b = df3.b
            """,
            {"a": [2, 3], "c": [3, 4]},
        ),
        # no bridging predicate at all => cross join (cartesian product)
        (
            "SELECT df1.a, df3.c FROM df1, df3",
            {
                "a": [1, 1, 1, 2, 2, 2, 3, 3, 3],
                "c": [3, 4, 8, 3, 4, 8, 3, 4, 8],
            },
        ),
        # unqualified column on one side of the join predicate
        (
            "SELECT df1.a, df3.c FROM df1, df3 WHERE df1.a = c",
            {"a": [3], "c": [3]},
        ),
        # unqualified column on the other side of the comparison
        (
            "SELECT df1.a, df3.c FROM df1, df3 WHERE c = df1.a",
            {"a": [3], "c": [3]},
        ),
    ],
)
def test_implicit_joins(query: str, expected: dict[str, Any]) -> None:
    frames = {
        "df1": pl.DataFrame({"a": [1, 2, 3], "b": [2, 3, 4]}),
        "df2": pl.DataFrame({"a": [2, 3, 9], "b": [3, 4, 9]}),
        "df3": pl.DataFrame({"a": [2, 3, 8], "b": [3, 4, 8], "c": [3, 4, 8]}),
    }
    assert_sql_matches(
        frames=frames,
        query=query,
        compare_with=("sqlite", "duckdb"),
        expected=expected,
        check_dtypes=False,
        check_row_order=False,
    )


@pytest.mark.parametrize(
    "from_clause",
    [
        "df1, df2, df3",  # already connected in source order
        "df1, df3, df2",  # df3 only reaches df1 through df2, which is listed later
        "df3, df1, df2",  # base table is the one needing an intermediary
    ],
)
def test_implicit_joins_avoid_cartesian_product(from_clause: str) -> None:
    # every permutation here is fully connected by the WHERE predicates
    ctx = pl.SQLContext(
        df1=pl.DataFrame({"a": [1, 2, 3], "b": [2, 3, 4]}),
        df2=pl.DataFrame({"a": [2, 3, 9], "b": [3, 4, 9]}),
        df3=pl.DataFrame({"a": [2, 3, 8], "b": [3, 4, 8], "c": [3, 4, 8]}),
    )
    query = f"""
        SELECT df1.a, df3.c
        FROM {from_clause}
        WHERE df1.a = df2.a AND df2.b = df3.b
    """
    assert "CROSS JOIN" not in ctx.execute(query).explain()

    result = ctx.execute(query).collect().sort("a")
    assert result.to_dict(as_series=False) == {"a": [2, 3], "c": [3, 4]}


def test_implicit_self_join() -> None:
    # same table referenced twice via aliases in a comma join
    frames = {"t": pl.DataFrame({"id": [1, 2, 3], "val": [10, 20, 30]})}
    assert_sql_matches(
        frames=frames,
        query="""
            SELECT a.id, a.val AS val_a, b.val AS val_b
            FROM t AS a, t AS b
            WHERE a.id = b.id
        """,
        compare_with=("sqlite", "duckdb"),
        expected={"id": [1, 2, 3], "val_a": [10, 20, 30], "val_b": [10, 20, 30]},
        check_dtypes=False,
        check_row_order=False,
    )


def _frames_31485() -> dict[str, pl.DataFrame]:
    return {
        "a": pl.DataFrame({"ak": [1, 2]}),
        "b": pl.DataFrame({"bk": [10, 20]}),
        "c": pl.DataFrame({"ck": [1, 2]}),
        "d": pl.DataFrame({"dk": [10, 30]}),
    }


@pytest.mark.parametrize(
    ("query", "compare_with"),
    [
        ("SELECT * FROM a, b, c WHERE a.ak = c.ck", ("sqlite", "duckdb")),
        (
            "SELECT * FROM a, b, c, d WHERE c.ck = a.ak AND d.dk = b.bk",
            ("sqlite", "duckdb"),
        ),
        (
            "SELECT * FROM a, b JOIN d ON b.bk = d.dk, c WHERE a.ak = c.ck",
            ("sqlite", "duckdb"),
        ),
        (
            "SELECT * FROM a, (SELECT bk FROM b) AS t, c WHERE a.ak = c.ck",
            ("sqlite", "duckdb"),
        ),
        (
            "SELECT * FROM a, b, c WHERE a.ak = c.ck ORDER BY 2 DESC, 1, 3 LIMIT 1",
            ("sqlite", "duckdb"),
        ),
        (
            "SELECT * FROM a, b, c WHERE a.ak = c.ck AND b.bk = 10 "
            "UNION ALL SELECT * FROM a, b, c WHERE a.ak = 1 AND b.bk = 20 AND c.ck = 2",
            ("sqlite", "duckdb"),
        ),
        (
            "SELECT * FROM a, b, c WHERE a.ak = c.ck "
            "EXCEPT SELECT * FROM a, b, c WHERE a.ak = 1",
            ("sqlite", "duckdb"),
        ),
        (
            "SELECT * FROM a, b, c WHERE a.ak = c.ck "
            "INTERSECT SELECT * FROM a, b, c WHERE a.ak = 1 AND b.bk = 10 AND c.ck = 1",
            ("sqlite", "duckdb"),
        ),
        (
            "WITH t(x, y, z) AS (SELECT * FROM a, b, c WHERE a.ak = c.ck) SELECT y FROM t",
            ("sqlite", "duckdb"),
        ),
        ("SELECT * FROM a, b, c WHERE a.ak = c.ck ORDER BY ALL", "duckdb"),
        (
            "SELECT * FROM a, LATERAL (SELECT c.ck FROM c WHERE c.ck = a.ak) AS l, d, b "
            "WHERE a.ak * 10 = b.bk",
            "duckdb",
        ),
        ("SELECT * FROM a, (VALUES (7), (8)) AS v(vk), c WHERE a.ak = c.ck", "duckdb"),
        (
            "SELECT *, (SELECT COUNT(*) FROM d WHERE d.dk = b.bk) AS n FROM a, b, c "
            "WHERE a.ak = c.ck AND (SELECT COUNT(*) FROM d WHERE d.dk = b.bk) = 1",
            ("sqlite", "duckdb"),
        ),
        (
            "SELECT * FROM a, generate_series(1, a.ak) AS g(n), c WHERE a.ak = c.ck",
            "duckdb",
        ),
        (
            "SELECT * FROM a, b, c, LATERAL (SELECT b.bk + c.ck AS s) AS l "
            "WHERE a.ak = c.ck",
            "duckdb",
        ),
    ],
)
def test_implicit_join_wildcard_follows_from_order_31485(
    query: str, compare_with: Any
) -> None:
    assert_sql_matches(
        _frames_31485(),
        query=query,
        compare_with=compare_with,
        check_row_order="ORDER BY" in query,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT * FROM a AS x, b, a AS y WHERE x.ak = y.ak",
            {"ak": [1, 1, 2, 2], "bk": [10, 20, 10, 20], "ak:y": [1, 1, 2, 2]},
        ),
        (
            "SELECT * FROM a, (SELECT * FROM b, c, a WHERE a.ak = c.ck) AS t, c "
            "WHERE a.ak = c.ck",
            {
                "ak": [1, 1, 1, 1, 2, 2, 2, 2],
                "bk": [10, 10, 20, 20, 10, 10, 20, 20],
                "ck:t": [1, 2, 1, 2, 1, 2, 1, 2],
                "ak:t": [1, 2, 1, 2, 1, 2, 1, 2],
                "ck": [1, 1, 1, 1, 2, 2, 2, 2],
            },
        ),
    ],
)
def test_implicit_join_wildcard_follows_from_order_duplicates_31485(
    query: str, expected: dict[str, Any]
) -> None:
    assert_sql_matches(
        _frames_31485(),
        query=query,
        compare_with=None,
        expected=pl.DataFrame(expected),
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


def test_implicit_join_wildcard_insert_and_ctas_31485() -> None:
    ctx = pl.SQLContext(_frames_31485())
    ctx.register(
        "t", pl.DataFrame(schema={"p": pl.Int64, "q": pl.Int64, "r": pl.Int64})
    )
    ctx.execute("INSERT INTO t SELECT * FROM a, b, c WHERE a.ak = c.ck AND b.bk = 10")
    ctx.execute(
        "CREATE TABLE u AS SELECT * FROM a, b, c WHERE a.ak = c.ck AND b.bk = 20"
    )
    assert ctx.execute("SELECT * FROM t ORDER BY p", eager=True).rows() == [
        (1, 10, 1),
        (2, 10, 2),
    ]
    res = ctx.execute("SELECT * FROM u ORDER BY ak", eager=True)
    assert res.columns == ["ak", "bk", "ck"]
    assert res.rows() == [(1, 20, 1), (2, 20, 2)]


def test_implicit_join_wildcard_duplicate_names_31485() -> None:
    # pins current names: the bare duplicate still follows join order
    ctx = pl.SQLContext(
        a=pl.DataFrame({"ak": [1, 2]}),
        b2=pl.DataFrame({"bk": [10, 20], "x": [100, 200]}),
        c2=pl.DataFrame({"ck": [1, 2], "x": [3, 4]}),
    )
    for engine in ("in-memory", "streaming"):
        df = ctx.execute(
            "SELECT * FROM a, b2, c2 WHERE a.ak = c2.ck ORDER BY a.ak, b2.bk"
        ).collect(engine=engine)
        assert df.columns == ["ak", "bk", "x:b2", "ck", "x"]
        assert df.rows() == [
            (1, 10, 100, 1, 3),
            (1, 20, 200, 1, 3),
            (2, 10, 100, 2, 4),
            (2, 20, 200, 2, 4),
        ]
        df = ctx.execute(
            "SELECT b2.x AS bx, c2.x AS cx FROM a, b2, c2 "
            "WHERE a.ak = c2.ck ORDER BY bx, cx"
        ).collect(engine=engine)
        assert df.rows() == [(100, 3), (100, 4), (200, 3), (200, 4)]


def test_implicit_join_wildcard_reorders_only_when_needed_31485() -> None:
    ctx = pl.SQLContext(_frames_31485())
    in_order = ctx.execute("SELECT * FROM a, c, b WHERE a.ak = c.ck")
    out_of_order = ctx.execute("SELECT * FROM a, b, c WHERE a.ak = c.ck")
    assert in_order.explain(optimized=False).count("SELECT [") == 1
    assert out_of_order.explain(optimized=False).count("SELECT [") == 2


@pytest.mark.parametrize(
    "predicate",
    [
        "f.fk1 IN (SELECT sk FROM s)",
        "EXISTS (SELECT 1 FROM s WHERE s.sk = f.fk1)",
        "NOT EXISTS (SELECT 1 FROM s WHERE s.sk = f.fk1)",
    ],
)
def test_implicit_join_reorder_keeps_semi_join_pushdown_31485(predicate: str) -> None:
    ctx = pl.SQLContext(
        d1=pl.DataFrame({"k1": [1, 2]}),
        d2=pl.DataFrame({"k2": [1, 2]}),
        f=pl.DataFrame({"fk1": [1, 2], "fk2": [1, 2]}),
        s=pl.DataFrame({"sk": [1]}),
    )
    where = f"WHERE f.fk2 = d2.k2 AND d1.k1 = f.fk1 AND {predicate}"
    for from_clause in ("d1, f, d2", "d1, d2, f"):
        plan = ctx.execute(f"SELECT * FROM {from_clause} {where}").explain()
        top = next(ln.strip() for ln in plan.splitlines() if "simple π" not in ln)
        assert top == "INNER JOIN:"


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT l.k AS lk, m.k AS mk FROM l, r NATURAL JOIN m "
            "WHERE l.k + 1 = m.k + r.k",
            {"lk": [1, 3], "mk": [1, 2]},
        ),
        (
            "SELECT l.k AS lk, m.k AS mk FROM l, r AS x JOIN m USING (k) "
            "WHERE l.k + 1 = m.k + x.k",
            {"lk": [1, 3], "mk": [1, 2]},
        ),
        (
            "SELECT l.k AS lk FROM l WHERE EXISTS (SELECT 1 FROM l AS a, "
            "r NATURAL JOIN m WHERE a.k + 1 = m.k + r.k AND a.k = l.k)",
            {"lk": [1, 3]},
        ),
    ],
)
def test_implicit_join_with_joined_relation(
    query: str, expected: dict[str, Any]
) -> None:
    # the columns of every relation of the joined item are renamed, not only the first
    frames = {
        "l": pl.DataFrame({"k": [1, 2, 3]}),
        "r": pl.DataFrame({"k": [1, 2]}),
        "m": pl.DataFrame({"k": [1, 2, 3]}),
    }
    assert_sql_matches(
        frames=frames,
        query=query,
        compare_with="duckdb",
        expected=expected,
        check_row_order=False,
    )


@pytest.mark.parametrize("alias", ["a", "x"])
def test_aliased_nested_join_as_relation(alias: str) -> None:
    frames = {
        "l": pl.DataFrame({"k": [1, 2, 3]}),
        "r": pl.DataFrame({"k": [1, 2]}),
        "m": pl.DataFrame({"k": [1, 2, 3]}),
    }
    assert_sql_matches(
        frames=frames,
        query=(
            f"SELECT {alias}.k AS ak, r.k AS rk "
            f"FROM (l AS a NATURAL JOIN m AS b) AS {alias} JOIN r ON r.k + 1 = {alias}.k"
        ),
        compare_with="duckdb",
        expected={"ak": [2, 3], "rk": [1, 2]},
        check_row_order=False,
    )


def test_aliased_nested_join_does_not_hide_table() -> None:
    frames = {"l": pl.LazyFrame({"k": [1]}), "m": pl.LazyFrame({"k": [1]})}
    with pl.SQLContext(frames) as ctx:
        res = ctx.execute(
            "WITH x AS (SELECT 99 AS k) "
            "SELECT x.k AS a, y.k AS b FROM (l NATURAL JOIN m) AS x, x AS y",
            eager=True,
        )
        assert res.rows() == [(1, 99)]

        res = ctx.execute(
            "WITH x AS (SELECT 99 AS k) SELECT x.k AS a, "
            "(SELECT k FROM l WHERE FALSE UNION ALL TABLE x LIMIT 1) AS b "
            "FROM (l NATURAL JOIN m) AS x",
            eager=True,
        )
        assert res.rows() == [(1, 99)]

        ctx.execute("CREATE TABLE made AS SELECT * FROM (l NATURAL JOIN m) AS x")
        assert sorted(ctx.tables()) == ["l", "m", "made"]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        # INNER joins
        (
            "SELECT df1.* FROM df1 INNER JOIN df2 USING (a)",
            {"a": [1, 3], "b": ["x", "z"], "c": [100, 300]},
        ),
        (
            "SELECT df2.* FROM df1 INNER JOIN df2 USING (a)",
            {"a": [1, 3], "b": ["qq", "pp"], "c": [400, 500]},
        ),
        (
            "SELECT df1.* FROM df2 INNER JOIN df1 USING (a)",
            {"a": [1, 3], "b": ["x", "z"], "c": [100, 300]},
        ),
        (
            "SELECT df2.* FROM df2 INNER JOIN df1 USING (a)",
            {"a": [1, 3], "b": ["qq", "pp"], "c": [400, 500]},
        ),
        # LEFT joins
        (
            "SELECT df1.* FROM df1 LEFT JOIN df2 USING (a)",
            {"a": [1, 2, 3], "b": ["x", "y", "z"], "c": [100, 200, 300]},
        ),
        (
            "SELECT df2.* FROM df1 LEFT JOIN df2 USING (a)",
            {"a": [1, 3, None], "b": ["qq", "pp", None], "c": [400, 500, None]},
        ),
        (
            "SELECT df1.* FROM df2 LEFT JOIN df1 USING (a)",
            {"a": [1, 3, None], "b": ["x", "z", None], "c": [100, 300, None]},
        ),
        (
            "SELECT df2.* FROM df2 LEFT JOIN df1 USING (a)",
            {"a": [1, 3, 4], "b": ["qq", "pp", "oo"], "c": [400, 500, 600]},
        ),
        # RIGHT joins
        (
            "SELECT df1.* FROM df1 RIGHT JOIN df2 USING (a)",
            {"a": [1, 3, None], "b": ["x", "z", None], "c": [100, 300, None]},
        ),
        (
            "SELECT df2.* FROM df1 RIGHT JOIN df2 USING (a)",
            {"a": [1, 3, 4], "b": ["qq", "pp", "oo"], "c": [400, 500, 600]},
        ),
        (
            "SELECT df1.* FROM df2 RIGHT JOIN df1 USING (a)",
            {"a": [1, 2, 3], "b": ["x", "y", "z"], "c": [100, 200, 300]},
        ),
        (
            "SELECT df2.* FROM df2 RIGHT JOIN df1 USING (a)",
            {"a": [1, 3, None], "b": ["qq", "pp", None], "c": [400, 500, None]},
        ),
        # FULL joins
        (
            "SELECT df1.* FROM df1 FULL JOIN df2 USING (a)",
            {
                "a": [1, 2, 3, None],
                "b": ["x", "y", "z", None],
                "c": [100, 200, 300, None],
            },
        ),
        (
            "SELECT df2.* FROM df1 FULL JOIN df2 USING (a)",
            {
                "a": [1, 3, 4, None],
                "b": ["qq", "pp", "oo", None],
                "c": [400, 500, 600, None],
            },
        ),
        (
            "SELECT df1.* FROM df2 FULL JOIN df1 USING (a)",
            {
                "a": [1, 2, 3, None],
                "b": ["x", "y", "z", None],
                "c": [100, 200, 300, None],
            },
        ),
        (
            "SELECT df2.* FROM df2 FULL JOIN df1 USING (a)",
            {
                "a": [1, 3, 4, None],
                "b": ["qq", "pp", "oo", None],
                "c": [400, 500, 600, None],
            },
        ),
    ],
)
def test_wildcard_resolution_and_join_order(
    query: str, expected: dict[str, Any]
) -> None:
    df1 = pl.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"], "c": [100, 200, 300]})
    df2 = pl.DataFrame({"a": [1, 3, 4], "b": ["qq", "pp", "oo"], "c": [400, 500, 600]})

    res = pl.sql(query).collect()
    assert_frame_equal(
        res,
        pl.DataFrame(expected),
        check_row_order=False,
    )


def test_natural_joins_01() -> None:
    df1 = pl.DataFrame(
        {
            "CharacterID": [1, 2, 3, 4],
            "FirstName": ["Jernau Morat", "Cheradenine", "Byr", "Diziet"],
            "LastName": ["Gurgeh", "Zakalwe", "Genar-Hofoen", "Sma"],
        }
    )
    df2 = pl.DataFrame(
        {
            "CharacterID": [1, 2, 3, 5],
            "Role": ["Protagonist", "Protagonist", "Protagonist", "Antagonist"],
            "Book": [
                "Player of Games",
                "Use of Weapons",
                "Excession",
                "Consider Phlebas",
            ],
        }
    )
    df3 = pl.DataFrame(
        {
            "CharacterID": [1, 2, 3, 4],
            "Affiliation": ["Culture", "Culture", "Culture", "Shellworld"],
            "Species": ["Pan-human", "Human", "Human", "Oct"],
        }
    )
    df4 = pl.DataFrame(
        {
            "CharacterID": [1, 2, 3, 6],
            "Ship": [
                "Limiting Factor",
                "Xenophobe",
                "Grey Area",
                "Falling Outside The Normal Moral Constraints",
            ],
            "Drone": ["Flere-Imsaho", "Skaffen-Amtiskaw", "Eccentric", "Psychopath"],
        }
    )
    with pl.SQLContext(
        {"df1": df1, "df2": df2, "df3": df3, "df4": df4}, eager=True
    ) as ctx:
        res = ctx.execute(
            """
            SELECT *
            FROM df1
            NATURAL LEFT JOIN df2
            NATURAL INNER JOIN df3
            NATURAL LEFT JOIN df4
            ORDER BY ALL
            """
        )
        assert res.rows(named=True) == [
            {
                "CharacterID": 1,
                "FirstName": "Jernau Morat",
                "LastName": "Gurgeh",
                "Role": "Protagonist",
                "Book": "Player of Games",
                "Affiliation": "Culture",
                "Species": "Pan-human",
                "Ship": "Limiting Factor",
                "Drone": "Flere-Imsaho",
            },
            {
                "CharacterID": 2,
                "FirstName": "Cheradenine",
                "LastName": "Zakalwe",
                "Role": "Protagonist",
                "Book": "Use of Weapons",
                "Affiliation": "Culture",
                "Species": "Human",
                "Ship": "Xenophobe",
                "Drone": "Skaffen-Amtiskaw",
            },
            {
                "CharacterID": 3,
                "FirstName": "Byr",
                "LastName": "Genar-Hofoen",
                "Role": "Protagonist",
                "Book": "Excession",
                "Affiliation": "Culture",
                "Species": "Human",
                "Ship": "Grey Area",
                "Drone": "Eccentric",
            },
            {
                "CharacterID": 4,
                "FirstName": "Diziet",
                "LastName": "Sma",
                "Role": None,
                "Book": None,
                "Affiliation": "Shellworld",
                "Species": "Oct",
                "Ship": None,
                "Drone": None,
            },
        ]

    # misc errors
    with pytest.raises(SQLSyntaxError, match=r"did you mean COLUMNS\(\*\)\?"):
        pl.sql("SELECT * FROM df1 NATURAL JOIN df2 WHERE COLUMNS('*') >= 5").collect()

    with pytest.raises(SQLSyntaxError, match=r"COLUMNS expects a regex"):
        pl.sql("SELECT COLUMNS(1234) FROM df1 NATURAL JOIN df2").collect()


@pytest.mark.parametrize(
    ("cols_constraint", "expect_data"),
    [
        (">= 5", [(8, 8, 6)]),
        ("< 7", [(5, 4, 4)]),
        ("< 8", [(5, 4, 4), (7, 4, 4), (0, 7, 2)]),
        ("!= 4", [(8, 8, 6), (2, 8, 6), (0, 7, 2)]),
    ],
)
def test_natural_joins_02(cols_constraint: str, expect_data: list[tuple[int]]) -> None:
    df1 = pl.DataFrame(
        {
            "x": [1, 5, 3, 8, 6, 7, 4, 0, 2],
            "y": [3, 4, 6, 8, 3, 4, 1, 7, 8],
        }
    )
    df2 = pl.DataFrame(
        {
            "y": [0, 4, 0, 8, 0, 4, 0, 7, None],
            "z": [9, 8, 7, 6, 5, 4, 3, 2, 1],
        },
    )
    actual = pl.sql(
        f"""
        SELECT *
        FROM df1 NATURAL JOIN df2
        WHERE COLUMNS(*) {cols_constraint}
        """
    ).collect()

    df_expected = pl.DataFrame(expect_data, schema=actual.columns, orient="row")
    assert_frame_equal(actual, df_expected, check_row_order=False)


@pytest.mark.parametrize(
    "join_clause",
    [
        """
        df2 JOIN df3 ON
        df2.CharacterID = df3.CharacterID
        """,
        """
        df2 INNER JOIN (
          df3 JOIN df4 ON df3.CharacterID = df4.CharacterID
        ) AS r0 ON df2.CharacterID = df3.CharacterID
        """,
    ],
)
def test_nested_join(join_clause: str) -> None:
    df1 = pl.DataFrame(
        {
            "CharacterID": [1, 2, 3, 4],
            "FirstName": ["Jernau Morat", "Cheradenine", "Byr", "Diziet"],
            "LastName": ["Gurgeh", "Zakalwe", "Genar-Hofoen", "Sma"],
        }
    )
    df2 = pl.DataFrame(
        {
            "CharacterID": [1, 2, 3, 5],
            "Role": ["Protagonist", "Protagonist", "Protagonist", "Antagonist"],
            "Book": [
                "Player of Games",
                "Use of Weapons",
                "Excession",
                "Consider Phlebas",
            ],
        }
    )
    df3 = pl.DataFrame(
        {
            "CharacterID": [1, 2, 5, 6],
            "Affiliation": ["Culture", "Culture", "Culture", "Shellworld"],
            "Species": ["Pan-human", "Human", "Human", "Oct"],
        }
    )
    df4 = pl.DataFrame(
        {
            "CharacterID": [1, 2, 3, 6],
            "Ship": [
                "Limiting Factor",
                "Xenophobe",
                "Grey Area",
                "Falling Outside The Normal Moral Constraints",
            ],
            "Drone": ["Flere-Imsaho", "Skaffen-Amtiskaw", "Eccentric", "Psychopath"],
        }
    )

    with pl.SQLContext(
        {"df1": df1, "df2": df2, "df3": df3, "df4": df4}, eager=True
    ) as ctx:
        res = ctx.execute(
            f"""
            SELECT df1.CharacterID, df1.FirstName, df2.Role, df3.Species
            FROM df1
            INNER JOIN ({join_clause}) AS r99
            ON df1.CharacterID = df2.CharacterID
            ORDER BY ALL
            """
        )
        assert res.rows(named=True) == [
            {
                "CharacterID": 1,
                "FirstName": "Jernau Morat",
                "Role": "Protagonist",
                "Species": "Pan-human",
            },
            {
                "CharacterID": 2,
                "FirstName": "Cheradenine",
                "Role": "Protagonist",
                "Species": "Human",
            },
        ]


def test_join_derived_table_isolated_state() -> None:
    # ref: https://github.com/pola-rs/polars/issues/24268
    df1 = pl.DataFrame({"IDT": ["1"], "INFO1": ["my_info1"]})
    df2 = pl.DataFrame({"IDT": ["1"], "INFO2": ["my_info2"], "INFO3": ["my_info3"]})
    assert_sql_matches(
        frames={"df1": df1, "df2": df2},
        query="""
            SELECT df1.*, t2.INFO2, t3.INFO3
            FROM df1
                LEFT JOIN (SELECT IDT, INFO2 FROM df2) t2 ON df1.IDT = t2.IDT
                LEFT JOIN (SELECT IDT, INFO3 FROM df2) t3 ON df1.IDT = t3.IDT
        """,
        compare_with="sqlite",
        expected={
            "IDT": ["1"],
            "INFO1": ["my_info1"],
            "INFO2": ["my_info2"],
            "INFO3": ["my_info3"],
        },
        check_dtypes=False,
        check_row_order=False,
    )


def test_join_nested_isolated_state() -> None:
    # ref: https://github.com/pola-rs/polars/issues/24268
    base = pl.DataFrame({"id": [1, 2], "info": ["a", "b"]})
    tbl1 = pl.DataFrame({"id": [1, 2], "val": [10, 20]})
    tbl2 = pl.DataFrame({"id": [1, 2], "val": [30, 40]})

    res = pl.SQLContext(base=base, tbl1=tbl1, tbl2=tbl2).execute(
        """
        SELECT base.id, val
        FROM base
        JOIN (tbl1 JOIN tbl2 ON tbl1.id = tbl2.id) AS nested
        ON base.id = tbl1.id
        ORDER BY base.id
        """,
        eager=True,
    )
    # `val` unambiguously resolves to tbl1's column (tbl2's is suffixed to "val:tbl2")
    assert_frame_equal(res, pl.DataFrame({"id": [1, 2], "val": [10, 20]}))


def test_miscellaneous_cte_join_aliasing() -> None:
    ctx = pl.SQLContext()
    res = ctx.execute(
        """
        WITH t AS (SELECT a FROM (VALUES(1),(2)) tbl(a))
        SELECT * FROM t CROSS JOIN t
        """,
        eager=True,
    )
    assert sorted(res.rows()) == [
        (1, 1),
        (1, 2),
        (2, 1),
        (2, 2),
    ]


def test_cte_join_no_leak_ambiguity_27981() -> None:
    # the join inside the CTE body must not leak alias state into the
    # outer query; unqualified "key" should resolve to the CTE column
    left = pl.DataFrame({"key": [1, 2], "value": ["a", "b"]})
    right = pl.DataFrame({"key": [2, 3]})

    query = """
        WITH join_results AS (
            SELECT left.key AS key, value
            FROM left
            FULL JOIN right ON left.key = right.key
        )
        SELECT {col} FROM join_results ORDER BY key
    """
    expected = {"key": [1, 2, None]}
    for col in ("key", "join_results.key"):
        res = pl.sql(query.format(col=col), eager=True)
        assert res.to_dict(as_series=False) == expected


def test_nested_joins_17381() -> None:
    df = pl.DataFrame({"id": ["one", "two"]})

    ctx = pl.SQLContext({"a": df})
    res = ctx.execute(
        """
        -- the interaction of the (unused) CTE and the nested subquery resulted
        -- in arena mutation/cleanup that wasn't accounted for, affecting state
        WITH c AS (SELECT a.id FROM a)
        SELECT *
        FROM a
        WHERE id IN (
            SELECT a2.id
            FROM a
            INNER JOIN a AS a2 ON a.id = a2.id
        )
        """,
        eager=True,
    )
    assert set(res["id"]) == {"one", "two"}


def test_parenthesized_join_relation_29153() -> None:
    # ref: https://github.com/pola-rs/polars/issues/29153
    # bare parens around a join don't introduce a new scope, so the
    # relation aliases they declare remain visible to the SELECT
    frames = {
        "lft": pl.DataFrame({"a": [1, 2, 3], "bob": [4, 5, 6]}),
        "rgt": pl.DataFrame({"a": [1, 2, 3], "co": [4, 5, 7]}),
        "other": pl.DataFrame({"co": [4, 5, 7], "z": ["x", "y", "z"]}),
    }
    for from_clause in (
        "(lft AS lhs LEFT JOIN rgt AS rhs ON lhs.bob = rhs.co)",
        "lft AS lhs LEFT JOIN rgt AS rhs ON lhs.bob = rhs.co",
    ):
        assert_sql_matches(
            frames=frames,
            query=f"""
                SELECT lhs.a, lhs.bob, rhs.a AS a_right
                FROM {from_clause}
                ORDER BY lhs.a
            """,
            compare_with="sqlite",
        )

    assert_sql_matches(
        frames=frames,
        query="""
            SELECT lhs.a, rhs.co, t.z
            FROM (lft AS lhs INNER JOIN rgt AS rhs ON lhs.bob = rhs.co)
            INNER JOIN other AS t ON rhs.co = t.co
            ORDER BY lhs.a
        """,
        compare_with="sqlite",
    )


def test_unnamed_nested_join_relation() -> None:
    df = pl.DataFrame({"a": 1})

    with (
        pl.SQLContext({"left": df, "right": df}) as ctx,
        pytest.raises(SQLInterfaceError, match="cannot JOIN on unnamed relation"),
    ):
        ctx.execute(
            """
            SELECT *
            FROM left
            JOIN (right AS r1 JOIN right AS r2 ON r1.a = r2.a)
            ON left.a = r1.a
            """
        ).collect()


def test_nulls_equal_19624() -> None:
    df1 = pl.DataFrame({"a": [1, 2, None, None]})
    df2 = pl.DataFrame({"a": [1, 1, 2, 2, None], "b": [0, 1, 2, 3, 4]})

    # left join
    res_df = df1.join(df2, how="left", on="a", nulls_equal=False, validate="1:m")
    expected_df = pl.DataFrame(
        {"a": [1, 1, 2, 2, None, None], "b": [0, 1, 2, 3, None, None]}
    )
    assert_frame_equal(res_df, expected_df)
    res_df = df2.join(df1, how="left", on="a", nulls_equal=False, validate="m:1")
    expected_df = pl.DataFrame({"a": [1, 1, 2, 2, None], "b": [0, 1, 2, 3, 4]})
    assert_frame_equal(res_df, expected_df)

    # inner join
    res_df = df1.join(df2, how="inner", on="a", nulls_equal=False, validate="1:m")
    expected_df = pl.DataFrame({"a": [1, 1, 2, 2], "b": [0, 1, 2, 3]})
    assert_frame_equal(res_df, expected_df)
    res_df = df2.join(df1, how="inner", on="a", nulls_equal=False, validate="m:1")
    expected_df = pl.DataFrame({"a": [1, 1, 2, 2], "b": [0, 1, 2, 3]})
    assert_frame_equal(res_df, expected_df)


@pytest.mark.parametrize("join_type", ["INNER", "LEFT"])
@pytest.mark.parametrize(
    ("extra_condition", "filtered_side"),
    [
        # left-table column = constant (and reversed / unqualified)
        ("df1.role = 'admin'", "left"),
        ("'admin' = df1.role", "left"),
        ("role = 'admin'", "left"),
        # right-table column = constant (and reversed / unqualified)
        # ref: https://github.com/pola-rs/polars/issues/28641
        ("df2.dept = 'IT'", "right"),
        ("'IT' = df2.dept", "right"),
        ("dept = 'IT'", "right"),
        # the constant operand needn't be a bare literal
        ("df2.dept = UPPER('it')", "right"),
        ("UPPER('it') = df2.dept", "right"),
    ],
)
def test_join_on_literal_string_comparison(
    join_type: str, extra_condition: str, filtered_side: str
) -> None:
    frames = {
        "df1": pl.DataFrame(
            {
                "name": ["alice", "bob", "adam", "charlie"],
                "role": ["admin", "user", "admin", "user"],
            }
        ),
        "df2": pl.DataFrame(
            {
                "name": ["alice", "bob", "charlie", "adam"],
                "dept": ["IT", "HR", "IT", "SEC"],
            }
        ),
    }
    # the outer join cases are what distinguish a correctly-placed join key from a
    # post-join filter: a row that fails the constant comparison must still be
    # emitted (null-extended) rather than dropped
    expected_rows: dict[tuple[str, str], list[tuple[str, str, str | None]]] = {
        ("left", "INNER"): [("adam", "admin", "SEC"), ("alice", "admin", "IT")],
        ("left", "LEFT"): [
            ("adam", "admin", "SEC"),
            ("alice", "admin", "IT"),
            ("bob", "user", None),
            ("charlie", "user", None),
        ],
        ("right", "INNER"): [("alice", "admin", "IT"), ("charlie", "user", "IT")],
        ("right", "LEFT"): [
            ("adam", "admin", None),
            ("alice", "admin", "IT"),
            ("bob", "user", None),
            ("charlie", "user", "IT"),
        ],
    }

    assert_sql_matches(
        frames,
        query=f"""
            SELECT df1.name, df1.role, df2.dept
            FROM df1
            {join_type} JOIN df2 ON df1.name = df2.name AND {extra_condition}
            ORDER BY df1.name
        """,
        compare_with="sqlite",
        expected=pl.DataFrame(
            data=expected_rows[filtered_side, join_type],
            schema={"name": str, "role": str, "dept": str},
            orient="row",
        ),
    )


@pytest.mark.parametrize("join_type", ["INNER", "LEFT"])
@pytest.mark.parametrize(
    "extra_condition",
    [
        "df1.flag = 'y'",
        "'y' = df1.flag",
        "df2.flag = 'y'",
        "'y' = df2.flag",
    ],
)
def test_join_on_literal_comparison_ambiguous_column(
    join_type: str, extra_condition: str
) -> None:
    # "flag" exists in both frames and isn't part of the equi-join condition, so the
    # table qualifier (and not the operand order) has to decide which side it filters
    frames = {
        "df1": pl.DataFrame({"id": [1, 2, 3], "flag": ["y", "n", "y"]}),
        "df2": pl.DataFrame({"id": [1, 2, 3], "flag": ["n", "y", "n"]}),
    }
    assert_sql_matches(
        frames,
        query=f"""
            SELECT df1.id, df1.flag AS flag1, df2.flag AS flag2
            FROM df1
            {join_type} JOIN df2 ON df1.id = df2.id AND {extra_condition}
            ORDER BY df1.id
        """,
        compare_with="sqlite",
    )


@pytest.mark.parametrize(
    ("extra_condition", "exc", "err"),
    [
        ("nope = 'x'", ColumnNotFoundError, 'unable to find column "nope"'),
        (
            "df2.nope = 'x'",
            SQLInterfaceError,
            "no column named 'nope' found in table 'df2'",
        ),
    ],
)
def test_join_on_literal_comparison_unknown_column(
    extra_condition: str, exc: type[Exception], err: str
) -> None:
    # a constant comparison against an unresolvable column must still surface as an
    # error, rather than being silently reassigned to the other side of the join
    frames = {
        "df1": pl.DataFrame({"id": [1, 2]}),
        "df2": pl.DataFrame({"id": [1], "value": ["x"]}),
    }
    query = f"SELECT * FROM df1 LEFT JOIN df2 ON df1.id = df2.id AND {extra_condition}"
    with pytest.raises(exc, match=err):
        pl.SQLContext(frames).execute(query).collect()


@pytest.mark.parametrize(
    ("expression", "expected_length"),
    [
        ("LOWER(df1.text) = df2.text", 2),  # case conversion
        ("SUBSTR(df1.code, 1, 2) = SUBSTR(df2.code, 1, 2)", 3),  # first letter match
        ("LENGTH(df1.text) = LENGTH(df2.text)", 5),  # cartesian on matching lengths
    ],
)
def test_join_on_expression_conditions(expression: str, expected_length: int) -> None:
    df1 = pl.DataFrame(
        {
            "text": ["HELLO", "WORLD", "FOO"],
            "code": ["ABC", "DEF", "GHI"],
        }
    )
    df2 = pl.DataFrame(
        {
            "text": ["hello", "world", "bar"],
            "code": ["ABX", "DEY", "GHZ"],
        }
    )
    query = f"""
        SELECT df1.text AS text1, df2.text AS text2
        FROM df1
        INNER JOIN df2 ON {expression}
        ORDER BY text1
    """
    res = pl.sql(query, eager=True)
    assert len(res) == expected_length


@pytest.fixture
def join_subquery_frames() -> dict[str, pl.DataFrame]:
    return {
        "a": pl.DataFrame({"id": [1, 2, 3, 4], "v": [10, 20, 30, None]}),
        "b": pl.DataFrame({"id": [1, 2, 3, 5], "v": [10, 25, 30, 40]}),
        "c": pl.DataFrame({"x": [10, 30, None]}),
    }


@pytest.mark.parametrize(
    "join",
    [
        # the issue example: a filter on the right input of a LEFT JOIN
        "LEFT JOIN b ON a.id = b.id AND b.v = (SELECT MAX(v) FROM b)",
        # a flag on the left input of a LEFT JOIN
        "LEFT JOIN b ON a.id = b.id AND a.v IN (SELECT x FROM c)",
        "LEFT JOIN b ON a.id = b.id AND a.v NOT IN (SELECT x FROM c)",
        "LEFT JOIN b ON a.id = b.id AND a.v = (SELECT x FROM c WHERE x > 99)",
        "LEFT JOIN b ON a.v IN (SELECT x FROM c)",
        "LEFT JOIN b ON a.id < b.id AND a.v = (SELECT MAX(x) FROM c)",
        "LEFT JOIN b ON (SELECT COUNT(*) FROM c) > 5",
        # a condition that is not a boolean is cast to one
        "LEFT JOIN b ON (SELECT NULL)",
        "LEFT JOIN b ON (SELECT 1)",
        "JOIN b ON a.id = b.id AND b.v > (SELECT AVG(x) FROM c) AND a.v IN (SELECT x FROM c)",
        "JOIN b ON (SELECT COUNT(*) FROM c) > 0 AND a.id = b.id",
        "RIGHT JOIN b ON a.id = b.id AND a.v IN (SELECT x FROM c)",
        "RIGHT JOIN b ON a.id = b.id AND b.v IN (SELECT x FROM c)",
        "FULL JOIN b ON a.id = b.id AND a.v IN (SELECT x FROM c) AND b.v IN (SELECT x FROM c)",
        "FULL JOIN b ON a.v IN (SELECT x FROM c)",
        "LEFT JOIN b ON a.id = b.id AND EXISTS (SELECT 1 FROM c WHERE x > 20)",
        "LEFT JOIN b ON a.id = b.id AND NOT EXISTS (SELECT 1 FROM c WHERE x > 20)",
        # the left input holds two relations
        "JOIN b AS d ON a.id = d.id LEFT JOIN b ON b.id = d.id AND d.v IN (SELECT x FROM c)",
    ],
)
def test_join_on_uncorrelated_subquery(
    join: str, join_subquery_frames: dict[str, pl.DataFrame]
) -> None:
    assert_sql_matches(
        frames=join_subquery_frames,
        query=f"SELECT a.id, b.id AS bid FROM a {join} ORDER BY a.id, bid",
        compare_with="sqlite",
        check_row_order=False,
    )


@pytest.mark.parametrize(
    ("join", "expected"),
    [
        ("SEMI JOIN b ON a.id = b.id AND a.v IN (SELECT x FROM c)", [1, 3]),
        ("ANTI JOIN b ON a.id = b.id AND a.v IN (SELECT x FROM c)", [2, 4]),
        ("ANTI JOIN b ON a.id = b.id AND b.v IN (SELECT x FROM c)", [2, 4]),
        ("ANTI JOIN b ON (SELECT COUNT(*) FROM c) > 5", [1, 2, 3, 4]),
        ("RIGHT SEMI JOIN b ON a.id = b.id AND a.v IN (SELECT x FROM c)", [1, 3]),
        ("RIGHT ANTI JOIN b ON a.id = b.id AND b.v IN (SELECT x FROM c)", [2, 5]),
        ("RIGHT ANTI JOIN b ON a.id = b.id AND a.v IN (SELECT x FROM c)", [2, 5]),
    ],
)
def test_join_on_uncorrelated_subquery_semi_anti(
    join: str, expected: list[int], join_subquery_frames: dict[str, pl.DataFrame]
) -> None:
    res = pl.SQLContext(join_subquery_frames).execute(
        f"SELECT id FROM a {join} ORDER BY id", eager=True
    )
    assert res["id"].to_list() == expected


def test_join_on_subquery_keeps_columns(
    join_subquery_frames: dict[str, pl.DataFrame],
) -> None:
    res = pl.SQLContext(join_subquery_frames).execute(
        "SELECT * FROM a LEFT JOIN b ON a.id = b.id AND a.v IN (SELECT x FROM c) "
        "ORDER BY a.id",
        eager=True,
    )
    assert res.rows() == [
        (1, 10, 1, 10),
        (2, 20, None, None),
        (3, 30, 3, 30),
        (4, None, None, None),
    ]
    assert res.columns == ["id", "v", "id:b", "v:b"]


@pytest.mark.parametrize("join", ["JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL JOIN"])
@pytest.mark.parametrize(
    "condition",
    [
        "a.id = b.id OR (a.id IS NULL AND EXISTS (SELECT 1 FROM b WHERE v IS NULL))",
        "a.id = b.id OR (a.id IS NULL AND EXISTS (SELECT 1 FROM b WHERE v > 99))",
        "a.id = b.id OR NOT EXISTS (SELECT 1 FROM b WHERE v > 99)",
        "a.id = b.id OR EXISTS (SELECT 1 FROM b WHERE v IS NULL) = (b.v IS NULL)",
        "(a.id = b.id OR EXISTS (SELECT 1 FROM b)) AND b.v > (SELECT MIN(id) FROM b)",
    ],
)
def test_join_on_exists_under_or_31413(join: str, condition: str) -> None:
    frames = {
        "a": pl.DataFrame({"id": [1, None, 3]}),
        "b": pl.DataFrame({"id": [1, 2], "v": [20, None]}),
    }
    assert_sql_matches(
        frames,
        query=f"SELECT a.id, b.id AS bid FROM a {join} b ON {condition}",
        compare_with="duckdb",
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


def test_join_on_subquery_reading_struct_field() -> None:
    frames = {
        "k": pl.DataFrame({"k": [10, 20]}),
        "c": pl.DataFrame({"s": [{"x": 10}]}),
    }
    res = pl.SQLContext(frames).execute(
        "SELECT k.k, c.s.x FROM k LEFT JOIN c ON k.k = (SELECT s.x FROM c) ORDER BY k.k",
        eager=True,
    )
    assert res.rows() == [(10, 10), (20, None)]


@pytest.mark.parametrize(
    ("condition", "err"),
    [
        # an unqualified column of both joined tables
        ("b.v IN (SELECT x FROM c WHERE x = id)", 'ambiguous reference to column "id"'),
        # reads both tables
        ("v IN (SELECT x FROM c)", "not currently supported in the JOIN"),
        # more than one row
        ("a.v = (SELECT x FROM c)", "expected no or a single value"),
    ],
)
def test_join_on_subquery_unsupported(
    condition: str, err: str, join_subquery_frames: dict[str, pl.DataFrame]
) -> None:
    with pytest.raises(Exception, match=err):
        pl.SQLContext(join_subquery_frames).execute(
            f"SELECT * FROM a LEFT JOIN b ON a.id = b.id AND {condition}", eager=True
        )


@pytest.fixture
def both_input_frames() -> dict[str, pl.DataFrame]:
    return {
        "a": pl.DataFrame({"k": [1, 2, 3, 4, None, 2], "v": [10, 20, 30, 40, 50, 20]}),
        "b": pl.DataFrame({"k": [1, 2, 3, 5], "s": [2, 3, None, 1]}),
        "c": pl.DataFrame({"x": [1, 2, 3]}),
        "e": pl.DataFrame({"k": [], "v": []}, schema={"k": pl.Int64, "v": pl.Int64}),
    }


@pytest.mark.parametrize("join_type", ["INNER", "LEFT", "RIGHT", "FULL"])
@pytest.mark.parametrize(
    "condition",
    [
        # an operand reads both inputs
        "a.k % b.s = 0",
        "(a.k + b.s) = b.k",
        "a.v = b.s * a.k",
        "b.s = COALESCE(a.k, b.s)",
        "v % s = 0",
        "a.k = b.k AND a.v % b.s = 0",
        # an uncorrelated subquery in a condition that reads both inputs
        "a.k % (SELECT COUNT(*) FROM c) = b.k",
        "b.k = a.k % (SELECT COUNT(*) FROM c)",
        "b.s % (SELECT COUNT(*) FROM c) = a.k",
        "a.k + (SELECT MIN(x) FROM c) = b.k + (SELECT MAX(x) FROM c) - 1",
        "a.v + b.k > (SELECT MAX(x) FROM c) * 10",
        "a.k = b.k AND a.v + b.s > (SELECT MIN(x) FROM c) * 25",
        "a.k % b.s = (SELECT MIN(x) FROM c) - 1",
        "b.s = a.k % (SELECT COUNT(b.x) FROM c AS b)",
        "a.k + b.s = (SELECT x FROM c WHERE x < 0)",
        "a.k + b.s IS NOT DISTINCT FROM (SELECT MAX(x) FROM c WHERE x < 0)",
    ],
)
def test_join_on_condition_reading_both_inputs(
    join_type: str, condition: str, both_input_frames: dict[str, pl.DataFrame]
) -> None:
    assert_sql_matches(
        frames=both_input_frames,
        query=(
            f"SELECT a.k, a.v, b.k AS bk, b.s FROM a {join_type} JOIN b ON {condition}"
        ),
        compare_with="duckdb",
        check_row_order=False,
    )


@pytest.mark.parametrize("join_type", ["INNER", "LEFT", "RIGHT", "FULL"])
def test_join_on_subquery_key_with_empty_input(
    join_type: str, both_input_frames: dict[str, pl.DataFrame]
) -> None:
    assert_sql_matches(
        frames=both_input_frames,
        query=(
            f"SELECT e.k, b.k AS bk FROM e {join_type} JOIN b "
            "ON e.k % (SELECT COUNT(*) FROM c) = b.k"
        ),
        compare_with="duckdb",
        check_row_order=False,
    )


@pytest.mark.parametrize(
    ("join", "expected"),
    [
        ("SEMI JOIN b ON a.k % (SELECT COUNT(*) FROM c) = b.k", [1, 2, 2, 4]),
        ("ANTI JOIN b ON a.k % (SELECT COUNT(*) FROM c) = b.k", [3, None]),
        ("RIGHT SEMI JOIN b ON a.k % (SELECT COUNT(*) FROM c) = b.k", [1, 2]),
        ("RIGHT ANTI JOIN b ON a.k % (SELECT COUNT(*) FROM c) = b.k", [3, 5]),
        ("SEMI JOIN b ON a.k + (SELECT 1) = b.k + (SELECT 1)", [1, 2, 2, 3]),
        ("ANTI JOIN b ON a.k + (SELECT 1) = b.k + (SELECT 1)", [4, None]),
        ("RIGHT SEMI JOIN b ON a.k + (SELECT 1) = b.k + (SELECT 1)", [1, 2, 3]),
        ("RIGHT ANTI JOIN b ON a.k + (SELECT 1) = b.k + (SELECT 1)", [5]),
    ],
)
def test_join_on_subquery_key_semi_anti(
    join: str, expected: list[int | None], both_input_frames: dict[str, pl.DataFrame]
) -> None:
    res = pl.SQLContext(both_input_frames).execute(
        f"SELECT * FROM a {join}", eager=True
    )
    assert sorted(res["k"].to_list(), key=lambda k: (k is None, k)) == expected
    assert res.columns == (["k", "s"] if join.startswith("RIGHT") else ["k", "v"])


@pytest.mark.parametrize("join_type", ["INNER", "LEFT", "RIGHT", "FULL"])
@pytest.mark.parametrize(
    "condition",
    [
        "a.k + (SELECT 1) = b.k + (SELECT 1)",
        "b.s % (SELECT COUNT(*) FROM c) = a.k",
    ],
)
def test_join_on_subquery_key_keeps_equi_join(
    join_type: str, condition: str, both_input_frames: dict[str, pl.DataFrame]
) -> None:
    plan = (
        pl.SQLContext(both_input_frames)
        .execute(f"SELECT a.k FROM a {join_type} JOIN b ON {condition}")
        .explain()
    )
    assert "LEFT PLAN ON" in plan
    assert "NESTED LOOP" not in plan


@pytest.mark.parametrize(
    ("query", "err"),
    [
        (
            "SELECT a.k FROM a JOIN b ON a.v = b.s JOIN c ON a.v + c.x + k = 14",
            'ambiguous reference to column "k"',
        ),
        (
            "SELECT a.k FROM a JOIN b ON a.v = b.s JOIN c "
            "ON a.v + c.x + k = (SELECT 14)",
            'ambiguous reference to column "k"',
        ),
        ("SELECT * FROM a JOIN b ON SUM(a.k + b.s) = 12", "references both"),
        (
            "SELECT * FROM a JOIN b ON ROW_NUMBER() OVER (ORDER BY a.k + b.s) = 1",
            "references both",
        ),
        (
            "SELECT c.x FROM (a JOIN b ON a.k = b.k) AS r JOIN c ON b.s + c.x = 2",
            "references both",
        ),
        ("SELECT * FROM a JOIN b ON a.k % (SELECT x FROM c) = b.k", "single value"),
        (
            "SELECT * FROM a JOIN b ON a.k % (SELECT x, x + 1 FROM c) = b.k",
            "more than one column",
        ),
        (
            "SELECT * FROM a JOIN b ON a.k + b.s = ANY (SELECT x FROM c)",
            "not currently supported in the JOIN",
        ),
        ("SELECT * FROM a SEMI JOIN b ON a.k % b.s = 0", "non-equi"),
    ],
)
def test_join_on_condition_reading_both_inputs_unsupported(
    query: str, err: str, both_input_frames: dict[str, pl.DataFrame]
) -> None:
    with pytest.raises(Exception, match=err):
        pl.SQLContext(both_input_frames).execute(query, eager=True)


@pytest.mark.parametrize(
    "join",
    [
        "JOIN b ON a.v = b.s * 10 JOIN c ON a.v + c.x + a.k = 14",
        "JOIN b USING (k) JOIN c ON a.v + c.x + k = 14",
    ],
)
def test_join_on_condition_reading_chained_inputs(
    join: str, both_input_frames: dict[str, pl.DataFrame]
) -> None:
    assert_sql_matches(
        frames=both_input_frames,
        query=f"SELECT a.k, c.x FROM a {join}",
        compare_with="duckdb",
        check_row_order=False,
    )


@pytest.mark.parametrize(
    "join",
    [
        "JOIN r ON {on}",
        "LEFT JOIN r ON {on}",
        "FULL JOIN r ON {on}",
        ", r WHERE {on}",
    ],
)
@pytest.mark.parametrize("on", ["r.k + 1 = m.k", "m.k = r.k + 1"])
def test_join_on_expression_over_chained_left_input(join: str, on: str) -> None:
    # `m` is not the first relation, but is part of the left input
    assert_sql_matches(
        frames={
            "l": pl.DataFrame({"k": [1, 2, 3]}),
            "m": pl.DataFrame({"k": [2, 3, 4]}),
            "r": pl.DataFrame({"k": [1, 2, 3, 4]}),
        },
        query=(
            f"SELECT l.k AS lk, r.k AS rk FROM l NATURAL JOIN m {join.format(on=on)} "
            "ORDER BY lk, rk"
        ),
        compare_with="duckdb",
    )


@pytest.mark.parametrize(
    ("df1", "df2", "join_constraint", "select_cols", "expected", "schema"),
    [
        (
            pl.DataFrame(
                {
                    "category": ["fruit", "fruit", "vegetable"],
                    "name": ["apple", "banana", "carrot"],
                    "code": [1, 2, 3],
                }
            ),
            pl.DataFrame(
                {
                    "category": ["fruit", "fruit", "vegetable"],
                    "type": ["sweet", "tropical", "root"],
                    "code_doubled": [2, 4, 6],
                }
            ),
            "df1.category = df2.category AND (df1.code * 2) = df2.code_doubled",
            "df1.name, df1.code, df2.type",
            [("apple", 1, "sweet"), ("banana", 2, "tropical"), ("carrot", 3, "root")],
            ["name", "code", "type"],
        ),
        (
            pl.DataFrame({"id": [1, 2, 3], "name": ["ALICE", "BOB", "CHARLIE"]}),
            pl.DataFrame({"id": [1, 2, 3], "match": ["alice", "bob", "charlie"]}),
            "df1.id = df2.id AND LOWER(df1.name) = df2.match",
            "df1.id, df1.name, df2.match",
            [(1, "ALICE", "alice"), (2, "BOB", "bob"), (3, "CHARLIE", "charlie")],
            ["id", "name", "match"],
        ),
        (
            pl.DataFrame({"x": [2, 4, 6], "y": [1, 2, 3]}),
            pl.DataFrame({"a": [4, 8, 12], "b": [1, 2, 3]}),
            "df1.x * 2 = df2.a AND df1.y = df2.b",
            "df1.x, df1.y, df2.a",
            [(2, 1, 4), (4, 2, 8), (6, 3, 12)],
            ["x", "y", "a"],
        ),
    ],
)
def test_join_on_mixed_expression_conditions(
    df1: pl.DataFrame,
    df2: pl.DataFrame,
    join_constraint: str,
    select_cols: str,
    expected: list[tuple[Any, ...]],
    schema: list[str],
) -> None:
    query = f"""
        SELECT {select_cols}
        FROM df1
        INNER JOIN df2 ON {join_constraint}
        ORDER BY ALL
    """
    df_expected = pl.DataFrame(expected, schema=schema, orient="row")
    res = pl.sql(query, eager=True)
    assert_frame_equal(res, df_expected)


@pytest.mark.parametrize(
    ("df1", "df2", "join_constraint", "expected"),
    [
        (
            pl.DataFrame({"text": ["  Hello  ", "  World  ", "  Test  "]}),
            pl.DataFrame({"text": ["hello", "world", "other"]}),
            "LOWER(TRIM(df1.text)) = df2.text",
            [("  Hello  ", "hello"), ("  World  ", "world")],
        ),
        (
            pl.DataFrame({"code": ["PREFIX_A", "SECOND_B", "OTHERS_C"]}),
            pl.DataFrame({"code": ["prefix", "second", "others"]}),
            "LOWER(SUBSTR(df1.code,1,6)) = df2.code",
            [("OTHERS_C", "others"), ("PREFIX_A", "prefix"), ("SECOND_B", "second")],
        ),
        (
            pl.DataFrame({"name": ["abc", "abcde", "x"]}),
            pl.DataFrame({"len": [3, 5, 1]}),
            "LENGTH(df1.name) = df2.len",
            [("x", 1), ("abc", 3), ("abcde", 5)],
        ),
    ],
)
def test_join_on_nested_function_expressions(
    df1: pl.DataFrame,
    df2: pl.DataFrame,
    join_constraint: str,
    expected: list[tuple[Any, ...]],
) -> None:
    col1 = df1.columns[0]
    col2 = df2.columns[0]

    query = f"""
        SELECT df1.{col1} AS col1, df2.{col2} AS col2
        FROM df1
        INNER JOIN df2 ON {join_constraint}
        ORDER BY df2.{col2}
    """
    df_expected = pl.DataFrame(expected, schema=["col1", "col2"], orient="row")
    res = pl.sql(query, eager=True)
    assert_frame_equal(res, df_expected)


@pytest.mark.parametrize(
    ("df1", "df2", "join_constraint", "select_cols", "expected", "schema"),
    [
        (
            pl.DataFrame(
                {"id": [1, 2, 3], "category": ["A", "B", "A"], "multiplier": [2, 3, 4]}
            ),
            pl.DataFrame(
                {"id": [1, 2, 3], "base": [5, 15, 20], "category": ["A", "B", "C"]}
            ),
            "df1.id = df2.id AND df1.multiplier * 5 = df2.base AND df1.category = 'A'",
            "df1.id, df1.multiplier, df2.base",
            [(3, 4, 20)],
            ["id", "multiplier", "base"],
        ),
        (
            pl.DataFrame({"id": [1, 2, 3], "value": [10, 20, 30]}),
            pl.DataFrame({"id": [1, 2, 3], "target": [20, 40, 60]}),
            "df1.id = df2.id AND (df1.value * 2) = df2.target AND df1.id = 2",
            "df1.id, df1.value, df2.target",
            [(2, 20, 40)],
            ["id", "value", "target"],
        ),
        (
            pl.DataFrame(
                {
                    "x": [1, 2, 3],
                    "type": ["A", "B", "A"],
                    "status": ["active", "inactive", "active"],
                }
            ),
            pl.DataFrame({"x": [1, 2, 3], "data": ["foo", "bar", "baz"]}),
            "df1.x = df2.x AND df1.type = 'A' AND df1.status = 'active'",
            "df1.x, df2.data",
            [(1, "foo"), (3, "baz")],
            ["x", "data"],
        ),
    ],
)
def test_join_on_expression_with_literals(
    df1: pl.DataFrame,
    df2: pl.DataFrame,
    join_constraint: str,
    select_cols: str,
    expected: list[tuple[Any, ...]],
    schema: list[str],
) -> None:
    query = f"""
        SELECT {select_cols}
        FROM df1
        INNER JOIN df2 ON {join_constraint}
        ORDER BY ALL
    """
    df_expected = pl.DataFrame(
        expected,
        schema=schema,
        orient="row",
    )
    res = pl.sql(query, eager=True)
    assert_frame_equal(res, df_expected)


@pytest.mark.parametrize(
    ("df1", "df2", "join_constraint", "reversed_join_constraint", "expected", "schema"),
    [
        (
            pl.DataFrame({"id": [1, 2, 3], "val": ["a", "b", "c"]}),
            pl.DataFrame({"id": [2, 3, 4], "val": ["x", "y", "z"]}),
            "df1.id = df2.id",
            "df2.id = df1.id",
            [(2, "b", "x"), (3, "c", "y")],
            ["id", "val1", "val2"],
        ),
        (
            pl.DataFrame({"x": [1, 2, 3]}),
            pl.DataFrame({"y": [2, 4, 6]}),
            "df1.x * 2 = df2.y",
            "df2.y = (df1.x * 2)",
            [(1, 2), (2, 4), (3, 6)],
            ["x", "y"],
        ),
        (
            pl.DataFrame({"a": [5, 10, 15]}),
            pl.DataFrame({"b": [10, 20, 30]}),
            "(df1.a + df1.a) = df2.b",
            "df2.b = (df1.a + df1.a)",
            [(5, 10), (10, 20), (15, 30)],
            ["a", "b"],
        ),
    ],
)
def test_join_on_reversed_constraint_order(
    df1: pl.DataFrame,
    df2: pl.DataFrame,
    join_constraint: str,
    reversed_join_constraint: str,
    expected: list[tuple[Any, ...]],
    schema: list[str],
) -> None:
    select_cols = (
        "df1.id, df1.val AS val1, df2.val AS val2"
        if len(schema) == 3
        else ", ".join(f"df{i + 1}.{col}" for i, col in enumerate(schema))
    )
    df_expected = pl.DataFrame(
        expected,
        schema=schema,
        orient="row",
    )
    for constraint in (join_constraint, reversed_join_constraint):
        res = pl.sql(
            query=f"""
                SELECT {select_cols}
                FROM df1
                INNER JOIN df2 ON {constraint}
                ORDER BY ALL
            """,
            eager=True,
        )
        assert_frame_equal(res, df_expected)


@pytest.mark.parametrize(
    ("df1", "df2", "join_constraint", "expected", "schema"),
    [
        (
            pl.DataFrame({"a": [1, 2, 3]}),
            pl.DataFrame({"b": [2, 4, 6]}),
            "a * 2 = b",
            [(1, 2), (2, 4), (3, 6)],
            ["a", "b"],
        ),
        (
            pl.DataFrame({"x": [5, 10, 15], "y": [3, 5, 7]}),
            pl.DataFrame({"sum": [8, 15, 22]}),
            "x + y = sum",
            [(5, 3, 8), (10, 5, 15), (15, 7, 22)],
            ["x", "y", "sum"],
        ),
        (
            pl.DataFrame({"name": ["abc", "hello", "test"]}),
            pl.DataFrame({"len": [3, 5, 4]}),
            "LENGTH(name) = len",
            [("abc", 3), ("hello", 5), ("test", 4)],
            ["name", "len"],
        ),
    ],
)
def test_join_on_unqualified_expressions(
    df1: pl.DataFrame,
    df2: pl.DataFrame,
    join_constraint: str,
    expected: list[tuple[Any, ...]],
    schema: list[str],
) -> None:
    df1_cols = ", ".join(f"df1.{col}" for col in df1.columns)
    df2_cols = ", ".join(f"df2.{col}" for col in df2.columns)

    query = f"""
        SELECT {df1_cols}, {df2_cols}
        FROM df1
        INNER JOIN df2 ON {join_constraint}
        ORDER BY ALL
    """
    df_expected = pl.DataFrame(
        expected,
        schema=schema,
        orient="row",
    )
    res = pl.sql(query, eager=True)
    assert_frame_equal(res, df_expected)


def test_multiway_join_chain_with_aliased_cols() -> None:
    # tracking/resolving constraints for 3-way (or more) joins can be... "fun" :)
    # ref: https://github.com/pola-rs/polars/issues/25126

    df1 = pl.DataFrame({"a": [111, 222], "x1": ["df1", "df1"]})
    df2 = pl.DataFrame({"a": [333, 111], "b": [444, 222], "x2": ["df2", "df2"]})
    df3 = pl.DataFrame({"a": [222, 111], "x3": ["df3", "df3"]})

    for query, expected_cols, expected_row in (
        (
            # three-way join where "a" exists in all three frames (df1, df2, df3)
            """
            SELECT * FROM df3
            INNER JOIN df2 ON df2.b = df3.a
            INNER JOIN df1 ON df1.a = df2.a
            """,
            ["a", "x3", "a:df2", "b", "x2", "a:df1", "x1"],
            (222, "df3", 111, 222, "df2", 111, "df1"),
        ),
        (
            # almost the same, but the final constraint on "a" refers back to df1
            """
            SELECT * FROM df3
            INNER JOIN df2 ON df2.b = df3.a
            INNER JOIN df1 ON df1.a = df3.a
            """,
            ["a", "x3", "a:df2", "b", "x2", "a:df1", "x1"],
            (222, "df3", 111, 222, "df2", 222, "df1"),
        ),
    ):
        res = pl.sql(query, eager=True)

        assert res.height == 1
        assert res.columns == expected_cols
        assert res.row(0) == expected_row


def test_ambiguous_column_detection_in_joins() -> None:
    # unqualified column references that exist in multiple tables should raise
    # an error (with a helpful suggestion about qualifying the reference)
    with pytest.raises(
        SQLInterfaceError,
        match=r'ambiguous reference to column "k" \(use one of: a\.k, c\.k\)',
    ):
        pl.sql(
            query="""
                WITH
                  a AS (SELECT 0 AS k),
                  c AS (SELECT 0 AS k)
                SELECT k FROM a JOIN c ON a.k = c.k
            """,
            eager=True,
        )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT s.f FROM a JOIN c ON a.k = c.k",
        "SELECT a.k FROM a JOIN c ON a.k = c.k WHERE s.f > 15",
        "SELECT s.* FROM a JOIN c ON a.k = c.k",
    ],
)
def test_ambiguous_struct_path_in_joins(query: str) -> None:
    # `s` is a struct column of both relations, as `k` is a column of both
    frames = {
        "a": pl.DataFrame({"k": [1, 2], "s": [{"f": 10}, {"f": 20}]}),
        "c": pl.DataFrame({"k": [1, 2], "s": [{"f": 77}, {"f": 88}]}),
    }
    with pytest.raises(
        SQLInterfaceError,
        match=r'ambiguous reference to column "s" \(use one of: a\.s, c\.s\)',
    ):
        pl.SQLContext(frames).execute(query, eager=True)

    res = pl.SQLContext(frames).execute(
        "SELECT a.s.f AS x, c.s.f AS y FROM a JOIN c ON a.k = c.k ORDER BY x",
        eager=True,
    )
    assert res.rows() == [(10, 77), (20, 88)]

    # a USING column is one column
    frames["c"] = pl.DataFrame({"k": [1, 2], "s": [{"f": 10}, {"f": 99}]})
    res = pl.SQLContext(frames).execute(
        "SELECT s.f FROM a JOIN c USING (s)", eager=True
    )
    assert res.rows() == [(10,)]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT s.f FROM a JOIN b ON a.id = b.id RIGHT SEMI JOIN c ON a.id = c.id",
            30,
        ),
        (
            "SELECT s.* FROM a JOIN b ON a.id = b.id RIGHT SEMI JOIN c ON a.id = c.id",
            30,
        ),
        (
            "SELECT s.f FROM a JOIN b ON a.id = b.id RIGHT SEMI JOIN c ON a.id = c.id "
            "JOIN c AS d USING (s)",
            30,
        ),
        ("SELECT id FROM a JOIN b ON a.id = b.id RIGHT SEMI JOIN c ON a.id = c.id", 1),
    ],
)
def test_columns_after_right_semi_join(query: str, expected: int) -> None:
    # only the columns of `c` survive the right semi join, also one named like the
    # joined `b.s`
    frames = {
        "a": pl.DataFrame({"id": [1], "s": [{"f": 10}]}),
        "b": pl.DataFrame({"id": [1], "s": [{"f": 20}]}),
        "c": pl.DataFrame({"id": [1], "s": [{"f": 30}], "s:b": [{"f": 40}]}),
    }
    res = pl.SQLContext(frames).execute(query, eager=True)
    assert res.rows() == [(expected,)]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT b.x FROM a JOIN b ON a.id = b.id, c RIGHT SEMI JOIN d ON c.id = d.id",
            2,
        ),
        (
            "SELECT id FROM o WHERE EXISTS (SELECT 1 FROM a JOIN b ON a.id = b.id, "
            "c RIGHT SEMI JOIN d ON c.id = d.id WHERE b.x = 2 AND o.id = a.id)",
            1,
        ),
    ],
)
def test_right_semi_join_keeps_earlier_from_item(query: str, expected: int) -> None:
    # the right semi join drops `c`, not `b` of the earlier FROM item
    frames = {
        name: pl.DataFrame({"id": [1], "x": [x]})
        for name, x in [("a", 1), ("b", 2), ("c", 3), ("d", 4)]
    }
    frames["o"] = pl.DataFrame({"id": [1]})
    res = pl.SQLContext(frames).execute(query, eager=True)
    assert res.rows() == [(expected,)]


def test_join_relations_sharing_last_name_part() -> None:
    # `tpch.lineitem` and `tpch_sf100.lineitem` are both called `lineitem`; the join
    # itself is fine, only a qualifier naming both is ambiguous
    frames = {
        "tpch.lineitem": pl.LazyFrame({"k": [1, 2], "v": ["a", "b"]}),
        "tpch_sf100.lineitem": pl.LazyFrame({"k": [1, 2], "v": ["c", "d"]}),
    }
    from_clause = "FROM tpch.lineitem JOIN tpch_sf100.lineitem USING (k)"
    with pl.SQLContext(frames) as ctx:
        res = ctx.execute(f"SELECT * {from_clause} ORDER BY k", eager=True)
        assert res.rows() == [(1, "a", 1, "c"), (2, "b", 2, "d")]

        res = ctx.execute(
            f"""
            SELECT tpch.lineitem.v AS v1, tpch_sf100.lineitem.v AS v2
            {from_clause} ORDER BY k
            """,
            eager=True,
        )
        assert res.rows() == [("a", "c"), ("b", "d")]

        with pytest.raises(
            SQLInterfaceError,
            match=r'ambiguous reference to table "lineitem" \(use: tpch\.lineitem or tpch_sf100\.lineitem\)',
        ):
            ctx.execute(f"SELECT lineitem.v {from_clause}", eager=True)

        with pytest.raises(
            SQLInterfaceError,
            match=r"use one of: tpch\.lineitem\.v, tpch_sf100\.lineitem\.v\)",
        ):
            ctx.execute(f"SELECT v {from_clause}", eager=True)


def test_join_relation_named_by_prefix_of_another() -> None:
    # `a.b.k` names relation `a.b`, not `a`, so the WHERE equality is a join key
    frames = {"a": pl.LazyFrame({"k": [1, 2]}), "a.b": pl.LazyFrame({"k": [2, 3]})}
    with pl.SQLContext(frames) as ctx:
        lf = ctx.execute("SELECT a.k, a.b.k AS k2 FROM a, a.b WHERE a.k = a.b.k")
        assert "CROSS JOIN" not in lf.explain(optimized=False)
        assert lf.collect().rows() == [(2, 2)]


def test_join_relations_differing_in_case() -> None:
    # an exact-case qualifier wins over one matching only ignoring case
    frames = {
        "a": pl.LazyFrame({"k": [1, 2], "x": [10, 20]}),
        "b": pl.LazyFrame({"k": [1, 2], "y": [30, 40]}),
    }
    with pl.SQLContext(frames) as ctx:
        res = ctx.execute(
            'SELECT "X".x, "x".y FROM a AS "X" JOIN b AS "x" USING (k) ORDER BY k',
            eager=True,
        )
        assert res.rows() == [(10, 30), (20, 40)]

        with pytest.raises(
            SQLInterfaceError,
            match=r'ambiguous reference to table "xy" \(use: Xy or XY\)',
        ):
            ctx.execute(
                'SELECT xy.x FROM a AS "Xy" JOIN b AS "XY" USING (k)', eager=True
            )


def test_self_join_without_aliases() -> None:
    # `SELECT *` works, but a qualifier naming both sides is ambiguous
    cte = "WITH t AS (SELECT a FROM (VALUES (1), (2)) tbl(a)) "
    ctx = pl.SQLContext()
    res = ctx.execute(f"{cte} SELECT * FROM t CROSS JOIN t", eager=True)
    assert sorted(res.rows()) == [(1, 1), (1, 2), (2, 1), (2, 2)]

    for select in ("t.a", "a"):
        with pytest.raises(SQLInterfaceError, match=r"ambiguous reference.*alias"):
            ctx.execute(f"{cte} SELECT {select} FROM t CROSS JOIN t", eager=True)


def test_aliased_nested_join_qualifier_scope() -> None:
    # inside the aliased nested join `a.s.k` is struct field `s.k` of `a`, not
    # column `k` of the registered (but out of scope) table `a.s`
    frames = {
        "a.s": pl.LazyFrame({"z": [0]}),
        "a": pl.LazyFrame({"k": [9, 9], "s": [{"k": 1}, {"k": 2}]}),
        "b": pl.LazyFrame({"k": [1, 2]}),
    }
    with pl.SQLContext(frames) as ctx:
        res = ctx.execute(
            'SELECT * FROM "a.s" CROSS JOIN (a JOIN b ON a.s.k = b.k) AS j',
            eager=True,
        )
        assert res.sort(res.columns[-1]).rows() == [
            (0, 9, {"k": 1}, 1),
            (0, 9, {"k": 2}, 2),
        ]


def test_join_condition_sees_relations_joined_so_far() -> None:
    # `a.s.k` in the ON clause is field `s.k` of `a`; relation `a.s` joins later
    frames = {
        "a": pl.LazyFrame({"k": [9, 9], "s": [{"k": 1}, {"k": 2}]}),
        "b": pl.LazyFrame({"k": [1, 2]}),
        "a.s": pl.LazyFrame({"k": [1]}),
    }
    with pl.SQLContext(frames) as ctx:
        res = ctx.execute(
            "SELECT a.k FROM a JOIN b ON a.s.k = b.k CROSS JOIN a.s", eager=True
        )
        assert res.rows() == [(9,), (9,)]


def test_qualifier_exact_alias_with_case_variant_joins() -> None:
    # `ab` names the base relation exactly; `aB` and `Ab` matching it ignoring case
    # don't make the column lookup ambiguous
    frames = {
        "d": pl.LazyFrame({"k": [1], "x": [10]}),
        "b": pl.LazyFrame({"k": [1], "y": [20]}),
        "c": pl.LazyFrame({"k": [1], "w": [30]}),
    }
    with pl.SQLContext(frames) as ctx:
        res = ctx.execute(
            "SELECT ab.x, aB.y, Ab.w "
            "FROM d AS ab JOIN b AS aB USING (k) JOIN c AS Ab USING (k)",
            eager=True,
        )
        assert res.rows() == [(10, 20, 30)]


def test_nested_join_alias_named_like_child() -> None:
    # the alias `a` hides the nested `a`; they are one relation, not two
    frames = {"a": pl.LazyFrame({"k": [1, 2]}), "b": pl.LazyFrame({"k": [1, 2]})}
    with pl.SQLContext(frames) as ctx:
        res = ctx.execute(
            "SELECT a.k FROM (a JOIN b USING (k)) AS a ORDER BY a.k", eager=True
        )
        assert res.rows() == [(1,), (2,)]


@pytest.mark.parametrize(
    "where_clause",
    [
        "s.DUID IN (SELECT DUID FROM dd)",
        "EXISTS (SELECT 1 FROM dd WHERE dd.DUID = s.DUID AND DUID IS NOT NULL)",
        "s.v = (SELECT MIN(v) FROM (SELECT 1 AS v, DUID FROM dd))",
    ],
)
def test_unqualified_column_in_subquery_after_join(where_clause: str) -> None:
    # https://github.com/pola-rs/polars/issues/29876
    s = pl.DataFrame({"DUID": ["A", "B"], "v": [1, 2]})
    d = pl.DataFrame({"DUID": ["A", "B"], "region": ["X", "Y"]})
    dd = pl.DataFrame({"DUID": ["A"]})

    res = pl.SQLContext(s=s, d=d, dd=dd).execute(
        f"""
        SELECT s.DUID, (SELECT COUNT(DUID) FROM dd) AS n
        FROM s JOIN d ON s.DUID = d.DUID
        WHERE {where_clause}
        """,
        eager=True,
    )
    assert_frame_equal(
        res,
        pl.DataFrame({"DUID": ["A"], "n": [1]}),
        check_dtypes=False,
    )


@pytest.mark.parametrize(
    "where_clause",
    [
        # outer reference that is ambiguous in the outer query
        "EXISTS (SELECT 1 FROM dd WHERE dd.x = id)",
        "EXISTS (SELECT 999 AS id FROM dd WHERE dd.x = id)",
        "EXISTS (SELECT 1 FROM dd, a WHERE dd.x = id)",
        "s.id IN (SELECT x FROM dd WHERE x = id)",
        "s.v = (SELECT MIN(x) FROM dd WHERE x = id)",
        # reference that is ambiguous in the subquery's own join
        "s.id IN (SELECT id FROM s JOIN d ON s.v = d.v)",
        "EXISTS (SELECT 1 FROM s JOIN d ON s.v = d.v WHERE id = 1)",
        "s.id IN (SELECT id FROM s, d)",
        "EXISTS (SELECT 1 FROM s, d WHERE s.v = d.v AND id = 1)",
        "s.v = (SELECT MIN(id) FROM s, d)",
    ],
)
def test_ambiguous_column_in_subquery_after_join(where_clause: str) -> None:
    s = pl.DataFrame({"id": [1, 2], "v": [10, 20]})
    d = pl.DataFrame({"id": [3, 4], "v": [10, 20]})
    dd = pl.DataFrame({"x": [1]})
    a = pl.DataFrame({"k": [1]})

    with pytest.raises(
        SQLInterfaceError,
        match=r'ambiguous reference to column "id" \(use one of: d\."id", s\."id"\)',
    ):
        pl.SQLContext(s=s, d=d, dd=dd, a=a).execute(
            f"SELECT s.id FROM s JOIN d ON s.v = d.v WHERE {where_clause}",
            eager=True,
        )


@pytest.mark.parametrize(
    ("where_clause", "expected"),
    [
        ("EXISTS (SELECT 1 FROM dd WHERE dd.x = s.id)", [1]),
        ("EXISTS (SELECT 1 FROM dd WHERE dd.x = d.id)", [2]),
        ("s.id IN (SELECT x FROM dd WHERE x = d.id)", []),
        ("s.v > (SELECT MIN(x) FROM dd WHERE x = d.id)", [2]),
    ],
)
def test_qualified_outer_column_in_subquery_after_join(
    where_clause: str, expected: list[int]
) -> None:
    s = pl.DataFrame({"id": [1, 2], "v": [10, 20]})
    d = pl.DataFrame({"id": [3, 4], "v": [10, 20]})
    dd = pl.DataFrame({"x": [1, 4]})

    res = pl.SQLContext(s=s, d=d, dd=dd).execute(
        f"SELECT s.id FROM s JOIN d ON s.v = d.v WHERE {where_clause} ORDER BY s.id",
        eager=True,
    )
    assert res["id"].to_list() == expected


@pytest.mark.parametrize(
    "where_clause",
    [
        "k IN (SELECT d.id FROM s JOIN d ON s.v = d.v)",
        "k IN (SELECT d.id FROM s, d WHERE s.v = d.v)",
        "EXISTS (SELECT 1 FROM s JOIN d ON s.v = d.v WHERE d.id = a.k)",
        "EXISTS (SELECT 1 FROM s, d WHERE s.v = d.v AND d.id = a.k)",
        "k = (SELECT MAX(d.id) FROM s JOIN d ON s.v = d.v WHERE d.id = a.k)",
    ],
)
def test_qualified_inner_column_in_subquery_join(where_clause: str) -> None:
    s = pl.DataFrame({"id": [1, 2], "v": [10, 20]})
    d = pl.DataFrame({"id": [3, 4], "v": [10, 20]})
    a = pl.DataFrame({"k": [1, 2, 3, 4]})

    res = pl.SQLContext(s=s, d=d, a=a).execute(
        f"SELECT k FROM a WHERE {where_clause} ORDER BY k",
        eager=True,
    )
    assert res["k"].to_list() == [3, 4]


@pytest.mark.parametrize(
    "query",
    [
        "SELECT id AS k FROM s, d JOIN e USING(id) ORDER BY k",
        "SELECT k FROM a WHERE k IN (SELECT id FROM s, d JOIN e USING(id)) ORDER BY k",
    ],
)
def test_using_column_in_later_from_entry(query: str) -> None:
    a = pl.DataFrame({"k": [1, 2, 3, 4]})
    s = pl.DataFrame({"x": [1]})
    d = pl.DataFrame({"id": [1, 2]})
    e = pl.DataFrame({"id": [1, 2]})

    res = pl.SQLContext(a=a, s=s, d=d, e=e).execute(query, eager=True)
    assert res["k"].to_list() == [1, 2]

    # USING only merges `d.id` and `e.id`, not `s.id`
    s = pl.DataFrame({"id": [9]})
    with pytest.raises(
        SQLInterfaceError,
        match=r'ambiguous reference to column "id" \(use one of: d\."id", s\."id"\)',
    ):
        pl.SQLContext(a=a, s=s, d=d, e=e).execute(query, eager=True)


@pytest.mark.parametrize("join", ["FULL JOIN", "RIGHT JOIN"])
def test_using_key_of_outer_join(join: str) -> None:
    # as in Postgres: `k` from either side, `l.k` and `r.k` from their own
    frames = {
        "l": pl.DataFrame({"k": [1, 2], "lv": ["l1", "l2"]}),
        "r": pl.DataFrame({"k": [2, 3], "rv": ["r2", "r3"]}),
        "m": pl.DataFrame({"k": [3, 4], "mv": ["m3", "m4"]}),
    }
    for query in [
        f"SELECT k, l.k AS lk, r.k AS rk, lv, rv FROM l {join} r USING (k) ORDER BY k",
        f"SELECT l.*, rv FROM l {join} r USING (k) WHERE k = 3",
        f"SELECT k, lv, rv, mv FROM l {join} r USING (k) JOIN m USING (k) ORDER BY k",
    ]:
        assert_sql_matches(frames, query=query, compare_with="duckdb")
    for query in [
        f"SELECT * FROM l {join} r USING (k)",
        f"SELECT j.* FROM (l {join} r USING (k)) AS j",
        f"SELECT COLUMNS('.*') FROM l {join} r USING (k)",
        f"SELECT COLUMNS(*) FROM l {join} r USING (k)",
        f"SELECT * FROM (l {join} r USING (k)) AS j(a, b, c, d)",
    ]:
        res = pl.SQLContext(frames).execute(query)
        assert not any(name.startswith("__POLARS") for name in res.collect_schema())


def test_duplicate_column_detection_via_wildcard() -> None:
    # selecting a column explicitly that is already included in a qualified
    # wildcard from the same table should raise a duplicate column error
    a = pl.DataFrame({"id": [1, 2], "x": [10, 20]})
    b = pl.DataFrame({"id": [1, 2], "y": [30, 40]})

    with pytest.raises(
        SQLInterfaceError,
        match=r"column 'id' is duplicated in the SELECT",
    ):
        pl.sql("SELECT a.*, a.id FROM a JOIN b ON a.id = b.id", eager=True)


def test_qualified_wildcard_multiway_join() -> None:
    df1 = pl.DataFrame({"id": [1, 2], "a": ["x", "y"]})
    df2 = pl.DataFrame({"id": [1, 2], "b": ["p", "q"]})
    df3 = pl.DataFrame({"id": [1, 2], "c": ["m", "n"]})

    res = pl.sql("""
        SELECT df1.*, df2.*, df3.*
        FROM df1
        INNER JOIN df2 ON df1.id = df2.id
        INNER JOIN df3 ON df1.id = df3.id
        ORDER BY id
    """).collect()
    expected = pl.DataFrame(
        {
            "id": [1, 2],
            "a": ["x", "y"],
            "id:df2": [1, 2],
            "b": ["p", "q"],
            "id:df3": [1, 2],
            "c": ["m", "n"],
        }
    )
    assert_frame_equal(res, expected)


def test_qualified_wildcard_self_join() -> None:
    df = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "parent": [None, 1, 1],
            "name": ["root", "child1", "child2"],
        }
    )
    res = pl.sql("""
        SELECT child.*, parent.*
        FROM df AS child
        LEFT JOIN df AS parent ON child.parent = parent.id
        ORDER BY id
    """).collect()

    expected = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "parent": [None, 1, 1],
            "name": ["root", "child1", "child2"],
            "id:parent": [None, 1, 1],
            "parent:parent": [None, None, None],
            "name:parent": [None, "root", "root"],
        },
        schema_overrides={"parent:parent": pl.Int64},
    )
    assert_frame_equal(res, expected)


@pytest.mark.parametrize(
    ("join_type", "result"),
    [
        (
            "INNER",
            {"k": [1], "v": ["a"], "k:df2": [1], "v:df2": ["x"]},
        ),
        (
            "LEFT",
            {"k": [1, 2], "v": ["a", "b"], "k:df2": [1, None], "v:df2": ["x", None]},
        ),
        (
            "RIGHT",
            {"k": [1, None], "v": ["a", None], "k:df2": [1, 3], "v:df2": ["x", "y"]},
        ),
    ],
)
def test_qualified_wildcard_join_types(join_type: str, result: dict[str, Any]) -> None:
    df1 = pl.DataFrame({"k": [1, 2], "v": ["a", "b"]})
    df2 = pl.DataFrame({"k": [1, 3], "v": ["x", "y"]})

    actual = pl.sql(
        query=f"""
        SELECT df1.*, df2.*
        FROM df1 {join_type} JOIN df2 ON df1.k = df2.k
        """,
        eager=True,
    )
    expected = pl.DataFrame(result)
    assert_frame_equal(
        left=expected,
        right=actual,
        check_row_order=False,
    )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (  # specific column conflicts with wildcard
            "SELECT a.id, b.* FROM a JOIN b ON a.id = b.id",
            {"id": [1, 2], "id:b": [1, 2], "y": [30, 40]},
        ),
        (  # specific column doesn't conflict with wildcard
            "SELECT b.y, a.* FROM a JOIN b ON a.id = b.id",
            {"y": [30, 40], "id": [1, 2], "x": [10, 20]},
        ),
        (  # single-table wildcard (no conflict, uses original names)
            "SELECT b.* FROM a JOIN b ON a.id = b.id",
            {"id": [1, 2], "y": [30, 40]},
        ),
        (  # table aliases (disambiguation should use the alias)
            "SELECT t1.*, t2.* FROM a AS t1 JOIN b AS t2 ON t1.id = t2.id",
            {"id": [1, 2], "x": [10, 20], "id:t2": [1, 2], "y": [30, 40]},
        ),
        (  # no column overlap (expect no disambiguation)
            "SELECT a.*, c.* FROM a JOIN c ON a.id = c.k",
            {"id": [1, 2], "x": [10, 20], "k": [1, 2], "z": [50, 60]},
        ),
        (  # reverse wildcard order (disambiguation follows *table* order)
            "SELECT b.*, a.* FROM a JOIN b ON a.id = b.id",
            {"id:b": [1, 2], "y": [30, 40], "id": [1, 2], "x": [10, 20]},
        ),
    ],
)
def test_qualified_wildcard_combinations(query: str, expected: dict[str, Any]) -> None:
    a = pl.DataFrame({"id": [1, 2], "x": [10, 20]})
    b = pl.DataFrame({"id": [1, 2], "y": [30, 40]})
    c = pl.DataFrame({"k": [1, 2], "z": [50, 60]})

    assert_frame_equal(
        left=pl.DataFrame(expected),
        right=pl.sql(query).collect(),
        check_row_order=False,
    )


@pytest.mark.parametrize(
    ("join_clause", "on_expr", "expected"),
    [
        ("INNER JOIN", "1 IS NOT NULL", {"a": [1, 1, 2, 2], "b": [10, 20, 10, 20]}),
        ("INNER JOIN", "NULL IS NOT NULL", {"a": [], "b": []}),
        (
            "LEFT OUTER JOIN",
            "1 IS NOT NULL",
            {"a": [1, 1, 2, 2], "b": [10, 20, 10, 20]},
        ),
        (
            "LEFT OUTER JOIN",
            "NULL IS NOT NULL",
            {"a": [1, 2], "b": [None, None]},
        ),
    ],
)
def test_join_on_constant_predicate(
    join_clause: str, on_expr: str, expected: dict[str, Any]
) -> None:
    df1 = pl.DataFrame({"a": [1, 2]})
    df2 = pl.DataFrame({"b": [10, 20]})

    query = f"""
        SELECT * FROM df1 {join_clause} df2 ON {on_expr}
        ORDER BY ALL
    """
    res = pl.sql(query, eager=True)
    expected_df = pl.DataFrame(expected, schema={"a": pl.Int64, "b": pl.Int64})
    assert_frame_equal(res, expected_df, check_row_order=False)


@pytest.mark.parametrize("join_type", ["JOIN", "LEFT JOIN"])
@pytest.mark.parametrize(
    "constraint",
    [
        "(df1.a = df2.a)",
        "(df1.a = df2.a AND df1.b = df2.b)",
        "((df1.a = df2.a) AND (df1.b = df2.b))",
        "(((df1.a = df2.a)))",
        "(df1.a = df2.a) AND (df1.b = df2.b)",
        "(df1.a = df2.a AND df1.b < df2.b)",
    ],
)
def test_join_on_parenthesized_constraint(constraint: str, join_type: str) -> None:
    frames = {
        "df1": pl.DataFrame({"a": [1, 2, 3], "b": [2, 3, 4]}),
        "df2": pl.DataFrame({"a": [2, 3, 9], "b": [3, 9, 9]}),
    }
    assert_sql_matches(
        frames=frames,
        query=f"""
            SELECT df1.a AS a1, df1.b AS b1, df2.a AS a2, df2.b AS b2
            FROM df1 {join_type} df2 ON {constraint}
        """,
        compare_with=("sqlite", "duckdb"),
        check_dtypes=False,
        check_row_order=False,
    )


def test_join_on_invalid_expr() -> None:
    frames = {
        "df1": pl.DataFrame({"a": [1, 2, 3]}),
        "df2": pl.DataFrame({"a": [2, 3, 9]}),
    }
    with pytest.raises(ComputeError, match="predicates must resolve to boolean"):
        pl.SQLContext(frames, eager=True).execute(
            "SELECT * FROM df1 JOIN df2 ON (df1.a)"
        )


@pytest.fixture
def sales_frame() -> pl.LazyFrame:
    return pl.LazyFrame(
        {
            "cid": [1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3],
            "yr": [2001, 2002, 2001, 2002] * 3,
            "kind": ["s", "s", "w", "w"] * 3,
            "amt": [10.0, 30.0, 5.0, 25.0, 20.0, 10.0, 8.0, 9.0, 4.0, 40.0, 7.0, 14.0],
        }
    )


_YEAR_TOTAL_CTE = """
    WITH yt AS (
        SELECT cid, yr, kind, SUM(amt) AS total FROM self GROUP BY cid, yr, kind
    )
"""


def test_join_non_equi_case_predicate(sales_frame: pl.LazyFrame) -> None:
    # a self-joined CTE suffixes its repeated column names; the alias that
    # resolution adds for them must not reach the join predicate
    assert_sql_matches(
        sales_frame,
        query=f"""{_YEAR_TOTAL_CTE}
            SELECT a.cid, b.total AS b_total, d.total AS d_total
            FROM yt a, yt b, yt c, yt d
            WHERE b.cid = a.cid AND c.cid = a.cid AND d.cid = a.cid
              AND a.kind = 's' AND b.kind = 's' AND c.kind = 'w' AND d.kind = 'w'
              AND a.yr = 2001 AND b.yr = 2002 AND c.yr = 2001 AND d.yr = 2002
              AND a.total > 0 AND c.total > 0
              AND CASE WHEN c.total > 0 THEN d.total / c.total ELSE NULL END
                > CASE WHEN a.total > 0 THEN b.total / a.total ELSE NULL END
            ORDER BY a.cid
        """,
        compare_with="sqlite",
    )


def test_join_predicate_spanning_later_relation(sales_frame: pl.LazyFrame) -> None:
    # the predicate names `d`, which is joined after `c`
    assert_sql_matches(
        sales_frame,
        query=f"""{_YEAR_TOTAL_CTE}
            SELECT a.cid, c.total AS c_total, d.total AS d_total
            FROM yt a, yt c, yt d
            WHERE c.cid = a.cid AND d.cid = a.cid
              AND a.kind = 's' AND c.kind = 'w' AND d.kind = 'w'
              AND a.yr = 2001 AND c.yr = 2001 AND d.yr = 2002
              AND d.total > c.total
            ORDER BY a.cid, c_total, d_total
        """,
        compare_with="sqlite",
    )


def test_join_non_equi_nested_alias_in_equi_key(sales_frame: pl.LazyFrame) -> None:
    assert_sql_matches(
        sales_frame,
        query=f"""{_YEAR_TOTAL_CTE}
            SELECT a.cid FROM yt a, yt b
            WHERE a.cid + 0 = b.cid + 0 AND a.kind = 's' AND b.kind = 'w'
            ORDER BY a.cid
        """,
        compare_with="sqlite",
    )


def test_join_predicate_operand_spanning_both_sides() -> None:
    # `(ws2.w)/ws1.w` names two relations that a join puts on opposite sides,
    # so the condition stays a filter rather than becoming a join predicate
    frames = {
        "ss_src": pl.DataFrame(
            {
                "k": ["A", "A", "A", "B", "B", "B"],
                "q": [1, 2, 3] * 2,
                "v": [10.0, 8.0, 20.0, 10.0, 30.0, 40.0],
            }
        ),
        "ws_src": pl.DataFrame(
            {
                "k": ["A", "A", "A", "B", "B", "B"],
                "q": [1, 2, 3] * 2,
                "v": [10.0, 5.0, 50.0, 10.0, 40.0, 80.0],
            }
        ),
    }
    assert_sql_matches(
        frames=frames,
        query="""
            WITH ss AS (SELECT k, q, SUM(v) AS s FROM ss_src GROUP BY k, q),
                 ws AS (SELECT k, q, SUM(v) AS w FROM ws_src GROUP BY k, q)
            SELECT ss1.k,
                   ws2.w / ws1.w AS web_q1_q2, ss2.s / ss1.s AS store_q1_q2,
                   ws3.w / ws2.w AS web_q2_q3, ss3.s / ss2.s AS store_q2_q3
            FROM ss ss1, ss ss2, ss ss3, ws ws1, ws ws2, ws ws3
            WHERE ss1.q = 1 AND ss1.k = ss2.k AND ss2.q = 2
              AND ss2.k = ss3.k AND ss3.q = 3
              AND ss1.k = ws1.k AND ws1.q = 1
              AND ws1.k = ws2.k AND ws2.q = 2
              AND ws1.k = ws3.k AND ws3.q = 3
              AND CASE WHEN ws1.w > 0 THEN ws2.w / ws1.w ELSE NULL END
                > CASE WHEN ss1.s > 0 THEN ss2.s / ss1.s ELSE NULL END
              AND CASE WHEN ws2.w > 0 THEN ws3.w / ws2.w ELSE NULL END
                > CASE WHEN ss2.s > 0 THEN ss3.s / ss2.s ELSE NULL END
            ORDER BY ss1.k
        """,
        compare_with="sqlite",
    )


@pytest.mark.parametrize(
    "join_type",
    [
        "INNER JOIN",
        "LEFT JOIN",
        "RIGHT JOIN",
        "FULL OUTER JOIN",
        "SEMI JOIN",
        "ANTI JOIN",
    ],
)
@pytest.mark.parametrize(
    "condition",
    [
        "TRUE",
        "FALSE",
        "NULL",
        "1 = 1",
        "1 = 0",
        "NULL = NULL",
        "1 < 2",
        "'13' = 13",
        "UPPER('x') = 'X'",
        "(1 = 1) AND (2 > 1)",
        "CASE WHEN 1 = 1 THEN TRUE ELSE FALSE END",
        "1 IN (1, 2)",
        "3 NOT IN (1, 2)",
        "'b' IN ('a', 'c')",
        "(1 + 0) IN (1, 2)",
        "UPPER('a') IN ('A', 'B')",
        "CAST(1 AS INT) NOT IN (1, 2)",
        "ARRAY_LENGTH(ARRAY[1, 2]) IN (2, 3)",
        "ARRAY_CONTAINS(ARRAY[1, 2], 1)",
    ],
)
@pytest.mark.parametrize("empty_side", [None, "a", "b"])
def test_join_on_constant_condition(
    join_type: str, condition: str, empty_side: str | None
) -> None:
    frames = {
        "a": pl.DataFrame({"k": [1, 2], "x": ["p", "q"]}),
        "b": pl.DataFrame({"k": [2, 3], "y": ["r", "s"]}),
    }
    if empty_side:
        frames[empty_side] = frames[empty_side].clear()

    if "SEMI" in join_type or "ANTI" in join_type:
        query = f"SELECT a.k, a.x FROM a {join_type} b ON {condition} ORDER BY 1, 2"
    else:
        query = f"""
            SELECT a.k, a.x, b.k AS bk, b.y
            FROM a {join_type} b ON {condition}
            ORDER BY 1, 2, 3, 4
        """
    assert_sql_matches(frames, query=query, compare_with="duckdb")


@pytest.mark.parametrize(
    "join_type",
    [
        "INNER JOIN",
        "LEFT JOIN",
        "RIGHT JOIN",
        "FULL OUTER JOIN",
        "SEMI JOIN",
        "ANTI JOIN",
    ],
)
def test_join_on_constant_any_condition(join_type: str) -> None:
    # DuckDB does not support ANY(array) outside inner joins; compare with TRUE/FALSE
    frames = {
        "a": pl.DataFrame({"k": [1, 2]}),
        "b": pl.DataFrame({"v": ["r", "s"]}),
    }
    ctx = pl.SQLContext(frames=frames)
    for condition, verdict in [
        ("1 = ANY(ARRAY[1, 2])", "TRUE"),
        ("3 = ANY(ARRAY[1, 2])", "FALSE"),
    ]:
        res = ctx.execute(f"SELECT * FROM a {join_type} b ON {condition}").collect()
        expected = ctx.execute(f"SELECT * FROM a {join_type} b ON {verdict}").collect()
        assert_frame_equal(res, expected, check_row_order=False)


@pytest.mark.parametrize(
    "join_type", ["INNER JOIN", "LEFT JOIN", "RIGHT JOIN", "FULL OUTER JOIN"]
)
@pytest.mark.parametrize(
    "condition",
    [
        "a.k = a.v",
        "x = a.k",
        "b.k = b.v",
        "a.k = b.k AND a.k = a.v",
    ],
)
@pytest.mark.parametrize(
    "columns", ["a.k, a.v, a.x, b.k AS bk, b.v AS bv", "a.k, b.k AS bk"]
)
def test_join_on_equality_within_one_input(
    join_type: str, condition: str, columns: str
) -> None:
    # `v` is in both inputs.
    frames = {
        "a": pl.DataFrame({"k": [1, 2, 3], "v": [1, 5, 3], "x": [1, 2, 4]}),
        "b": pl.DataFrame({"k": [1, 3, 4], "v": [1, 7, 4]}),
    }
    query = f"SELECT {columns} FROM a {join_type} b ON {condition}"
    assert_sql_matches(
        frames, query=query, compare_with="sqlite", check_row_order=False
    )


def test_join_on_constant_true_plans_cross_join() -> None:
    frames = {
        "a": pl.LazyFrame({"k": [1, 2]}),
        "b": pl.LazyFrame({"v": ["r", "s"]}),
    }
    ctx = pl.SQLContext(frames=frames)
    for condition in ["TRUE", "1 = 1", "1 < 2"]:
        plan = ctx.execute(f"SELECT * FROM a JOIN b ON {condition}").explain()
        assert plan.startswith("CROSS JOIN")
    # an always-true outer join is not a cross join: it must keep unmatched rows
    plan = ctx.execute("SELECT * FROM a LEFT JOIN b ON TRUE").explain()
    assert "CROSS JOIN" not in plan


@pytest.mark.parametrize(
    ("join_type", "x", "y"),
    [
        ("INNER", [1, 3, 4], [10, 20, 20]),
        ("LEFT", [1, 2, 3, 4], [10, None, 20, 20]),
        ("FULL", [1, 2, 3, 4, None], [10, None, 20, 20, 30]),
    ],
)
def test_join_on_is_not_distinct_from_plans_equi_join(
    join_type: str, x: list[int | None], y: list[int | None]
) -> None:
    frames = {
        "a": pl.LazyFrame({"k": [1, 2, None, None], "x": [1, 2, 3, 4]}),
        "b": pl.LazyFrame({"k": [1, None, 5], "y": [10, 20, 30]}),
    }
    lf = pl.SQLContext(frames=frames).execute(
        f"SELECT a.x, b.y FROM a {join_type} JOIN b "
        "ON a.k IS NOT DISTINCT FROM b.k ORDER BY a.x NULLS LAST"
    )
    assert 'LEFT PLAN ON: [col("k")]' in lf.explain()
    assert_frame_equal(
        lf.collect(),
        pl.DataFrame({"x": x, "y": y}, schema={"x": pl.Int64, "y": pl.Int64}),
    )


@pytest.mark.parametrize(
    ("join_type", "expected"),
    [
        ("SEMI", {"x": [1, 3]}),
        ("ANTI", {"x": [2, 4]}),
        ("RIGHT SEMI", {"y": [10, 20]}),
        ("RIGHT ANTI", {"y": [30]}),
    ],
)
def test_semi_anti_join_on_is_not_distinct_from(
    join_type: str, expected: dict[str, list[int]]
) -> None:
    frames = {
        "a": pl.LazyFrame(
            {"k": [1, 2, None, None], "g": [0, 0, 0, None], "x": [1, 2, 3, 4]}
        ),
        "b": pl.LazyFrame({"k": [1, None, 5], "g": [0, 0, 0], "y": [10, 20, 30]}),
    }
    (column,) = expected
    result = pl.SQLContext(frames=frames).execute(
        f"SELECT {column} FROM a {join_type} JOIN b ON a.k IS NOT DISTINCT FROM b.k "
        f"AND a.g IS NOT DISTINCT FROM b.g ORDER BY {column}",
        eager=True,
    )
    assert_frame_equal(result, pl.DataFrame(expected))


def test_join_on_decimal_mul_range_fused() -> None:
    frames = {
        "a": pl.LazyFrame({"x": [10, 11, 13, None]}, schema={"x": pl.Decimal(10, 2)}),
        "b": pl.LazyFrame(
            {"lo": [9, 10, 12, None], "k": [1, 2, 3, 4]},
            schema={"lo": pl.Decimal(10, 2), "k": pl.Int64},
        ),
    }
    query = "SELECT x, k FROM a JOIN b ON a.x BETWEEN b.lo AND b.lo * 1.2"
    lf = pl.SQLContext(frames=frames).execute(query)
    plan = lf.explain()
    assert plan.startswith(("IEJOIN JOIN", "simple π"))
    assert "FILTER" not in plan
    assert sorted(lf.collect().rows()) == [
        (Decimal("10.00"), 1),
        (Decimal("10.00"), 2),
        (Decimal("11.00"), 2),
        (Decimal("13.00"), 3),
    ]


def test_constant_key_join_keeps_validation() -> None:
    a = pl.LazyFrame({"k": [1, 2]})
    b = pl.LazyFrame({"v": ["r", "s"]})
    assert a.join(b, left_on=pl.lit(1), right_on=pl.lit(1)).collect().height == 4
    for validate in ["1:1", "1:m", "m:1"]:
        with pytest.raises(ComputeError, match="join keys did not fulfill"):
            a.join(
                b,
                left_on=pl.lit(1),
                right_on=pl.lit(1),
                validate=validate,  # type: ignore[arg-type]
            ).collect()


@pytest.mark.parametrize("join_type", ["INNER", "LEFT"])
def test_join_on_pattern_predicates(join_type: str) -> None:
    frames = {
        "customer": pl.DataFrame({"c_key": [1, 2, 3], "c_name": ["a", "b", "c"]}),
        "orders": pl.DataFrame(
            {
                "o_key": [1, 1, 2, 3],
                "o_comment": ["special requests", "no", "special packages", "no"],
                "c_name": ["x", "x", "y", "z"],
            }
        ),
    }
    assert_sql_matches(
        frames,
        query=f"""
            SELECT c_key, COUNT(o_key) AS n_orders
            FROM customer
            {join_type} JOIN orders
              ON c_key = o_key AND o_comment NOT LIKE '%special%requests%'
            GROUP BY c_key
            ORDER BY c_key
        """,
        compare_with="duckdb",
    )
    # predicates on a right-table column that also exists on the left
    assert_sql_matches(
        frames,
        query=f"""
            SELECT customer.c_name, orders.c_name AS o_name, o_comment
            FROM customer
            {join_type} JOIN orders
              ON customer.c_key = orders.o_key
              AND orders.c_name IN ('x', 'z')
              AND o_comment ILIKE 'NO%'
            ORDER BY 1, 2, 3
        """,
        compare_with="duckdb",
    )
    # the same clashing column name on both sides of one predicate
    assert_sql_matches(
        frames,
        query=f"""
            SELECT c_key, orders.c_name AS o_name
            FROM customer
            {join_type} JOIN orders
              ON c_key = o_key AND customer.c_name < orders.c_name
              AND orders.c_name NOT IN (customer.c_name, 'y')
            ORDER BY 1, 2
        """,
        compare_with="duckdb",
    )


def test_join_disjunction_over_several_relations() -> None:
    # Each OR branch pairs a dimension condition with a fact condition. What the
    # disjunction implies about each relation alone is pushed into the scans; the
    # disjunction itself is applied where the relations meet, after reordering.
    frames = {
        "sales": pl.DataFrame(
            {
                "cust": [1, 2, 3, 4, 1, 2, 3, 4],
                "addr": [10, 20, 30, 40, 40, 30, 20, 10],
                "price": [120, 75, 175, 10, 60, 130, 5, 160],
                "profit": [150, 200, 100, 999, 250, 160, 60, 20],
                "qty": [1, 2, 3, 4, 5, 6, 7, 8],
            }
        ),
        "demo": pl.DataFrame(
            {
                "cust": [1, 2, 3, 4],
                "marital": ["M", "S", "W", "M"],
                "education": ["Advanced Degree", "College", "2 yr Degree", "College"],
            }
        ),
        "address": pl.DataFrame(
            {
                "addr": [10, 20, 30, 40],
                "state": ["TX", "OR", "VA", "NY"],
                "country": ["United States"] * 4,
            }
        ),
    }
    query = """
        SELECT SUM(qty) AS total
        FROM sales, demo, address
        WHERE sales.cust = demo.cust
          AND ((marital = 'M' AND education = 'Advanced Degree'
                AND price BETWEEN 100 AND 150)
            OR (marital = 'S' AND education = 'College'
                AND price BETWEEN 50 AND 100)
            OR (marital = 'W' AND education = '2 yr Degree'
                AND price BETWEEN 150 AND 200))
          AND ((sales.addr = address.addr AND country = 'United States'
                AND state IN ('TX', 'OH') AND profit BETWEEN 100 AND 200)
            OR (sales.addr = address.addr AND country = 'United States'
                AND state IN ('OR', 'NM') AND profit BETWEEN 150 AND 300)
            OR (sales.addr = address.addr AND country = 'United States'
                AND state IN ('VA', 'MS') AND profit BETWEEN 50 AND 250))
    """
    assert_sql_matches(frames, query=query, compare_with="duckdb")

    plan = pl.SQLContext(frames=frames).execute(query).explain()
    # Every relation is filtered before it is joined.
    for derived in ('col("state")', 'col("marital")', 'col("price")', 'col("profit")'):
        assert plan.rindex(derived) > plan.rindex("INNER JOIN:"), plan


@pytest.mark.parametrize("join_type", ["INNER", "LEFT", "RIGHT"])
@pytest.mark.parametrize("qualified", [False, True])
@pytest.mark.parametrize("with_key", [False, True])
def test_join_on_input_filter(join_type: str, qualified: bool, with_key: bool) -> None:
    frames = {
        "a": pl.DataFrame({"k": [1, 2, 3, None], "comment": ["ok", "bad", None, "ok"]}),
        "b": pl.DataFrame(
            {
                "k": [1, 1, 2, 3, 4, None],
                "comment": ["bad", "ok", None, "bad", "ok", "ok"],
            }
        ),
    }
    side = "a" if join_type == "RIGHT" else "b"
    if qualified:
        column = f"{side}.comment"
    else:
        frames[side] = frames[side].rename({"comment": "note"})
        column = "note"
    condition = f"{column} NOT LIKE '%bad%'"
    if with_key:
        condition = f"a.k = b.k AND {condition}"
    query = f"SELECT a.k, b.k AS bk FROM a {join_type} JOIN b ON {condition}"
    assert_sql_matches(
        frames, query=query, compare_with="duckdb", check_row_order=False
    )
    plan = pl.SQLContext(frames).execute(query).explain()
    assert "NESTED LOOP JOIN" not in plan


@pytest.mark.parametrize("join_type", ["LEFT", "RIGHT", "FULL"])
def test_join_on_preserved_input_filter(join_type: str) -> None:
    frames = {
        "a": pl.DataFrame({"k": [1, 2, 3, 4], "v": [1, -1, None, 2]}),
        "b": pl.DataFrame({"k": [1, 2, 3, 4], "v": [-1, 1, None, 2]}),
    }
    query = f"""
        SELECT a.k, b.k AS bk
        FROM a {join_type} JOIN b ON a.k = b.k AND a.v > 0 AND b.v > 0
    """
    assert_sql_matches(
        frames, query=query, compare_with="duckdb", check_row_order=False
    )
    assert "NESTED LOOP JOIN" not in pl.SQLContext(frames).execute(query).explain()


@pytest.mark.parametrize("how", ["inner", "left"])
def test_join_on_filter_with_aggregate_key(how: Literal["inner", "left"]) -> None:
    left = pl.LazyFrame({"k": [3]})
    right = pl.LazyFrame({"v": [1, 2]})
    query = f"SELECT * FROM l {how} JOIN r ON k = SUM(v) AND v < 2"
    sql = pl.SQLContext(l=left, r=right).execute(query)
    api = left.join_where(
        right, pl.col("k") == pl.col("v").sum(), pl.col("v") < 2, how=how
    )
    expected = pl.DataFrame({"k": [3], "v": [1]})
    for result in [sql, api]:
        assert_frame_equal(result.collect(), expected, check_row_order=False)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT a.k, b.v FROM a JOIN b ON a.k = b.j AND b.j = a.k",
        "SELECT a.k, b.v FROM a, b WHERE b.j = a.k AND a.k = b.j",
    ],
)
def test_join_on_repeated_key(query: str) -> None:
    frames = {
        "a": pl.DataFrame({"k": [1, 2, 3]}),
        "b": pl.DataFrame({"j": [2, 3, 4], "v": ["x", "y", "z"]}),
    }
    assert_sql_matches(
        frames, query=query, compare_with="duckdb", check_row_order=False
    )


@pytest.fixture
def asof_frames() -> dict[str, pl.DataFrame]:
    # neither frame is sorted on `ts`
    return {
        "trades": pl.DataFrame(
            {
                "id": [1, 2, 3, 4, 5],
                "sym": ["a", "b", "a", "b", None],
                "ts": [5, 5, 2, 12, 5],
            }
        ),
        "quotes": pl.DataFrame(
            {
                "sym": ["a", "b", "a", "b", "a", None],
                "ts": [6, 1, 2, 9, 4, 5],
                "px": [60, 10, 20, 90, 40, 50],
            }
        ),
    }


@pytest.mark.parametrize(
    ("match_condition", "px"),
    [
        ("t.ts >= q.ts", [40, 10, 20, 90, None]),
        ("q.ts <= t.ts", [40, 10, 20, 90, None]),
        ("t.ts > q.ts", [40, 10, None, 90, None]),
        ("q.ts < t.ts", [40, 10, None, 90, None]),
        ("t.ts <= q.ts", [60, 90, 20, None, None]),
        ("q.ts >= t.ts", [60, 90, 20, None, None]),
        ("(t.ts < q.ts)", [60, 90, 40, None, None]),
        ("q.ts > t.ts", [60, 90, 40, None, None]),
    ],
)
@pytest.mark.parametrize("constraint", ["ON t.sym = q.sym", "USING (sym)"])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_asof_join(
    asof_frames: dict[str, pl.DataFrame],
    match_condition: str,
    px: list[int | None],
    constraint: str,
    engine: Literal["in-memory", "streaming"],
) -> None:
    query = f"""
        SELECT t.id, q.px
        FROM trades t ASOF JOIN quotes q MATCH_CONDITION ({match_condition})
        {constraint}
        ORDER BY t.id
    """
    result = pl.SQLContext(asof_frames).execute(query).collect(engine=engine)
    expected = pl.DataFrame({"id": [1, 2, 3, 4, 5], "px": px})
    assert_frame_equal(result, expected)


def test_asof_join_without_keys(asof_frames: dict[str, pl.DataFrame]) -> None:
    query = """
        SELECT t.id, q.px
        FROM trades t ASOF JOIN quotes q MATCH_CONDITION (t.ts >= q.ts)
        ORDER BY t.id
    """
    result = pl.SQLContext(asof_frames, eager=True).execute(query)
    expected = pl.DataFrame({"id": [1, 2, 3, 4, 5], "px": [50, 50, 20, 90, 50]})
    assert_frame_equal(result, expected)


def test_asof_join_nested_qualifier_case(asof_frames: dict[str, pl.DataFrame]) -> None:
    # inside an aliased nested join, qualifiers match relation names ignoring case
    query = """
        SELECT id, px FROM (
          trades ASOF JOIN quotes MATCH_CONDITION (QUOTES.ts <= TRADES.ts)
        ) AS n
        ORDER BY id
    """
    result = pl.SQLContext(asof_frames, eager=True).execute(query)
    expected = pl.DataFrame({"id": [1, 2, 3, 4, 5], "px": [50, 50, 20, 90, 50]})
    assert_frame_equal(result, expected)


def test_asof_join_select_star() -> None:
    population = pl.DataFrame(
        {
            "date": [date(2019, 1, 1), date(2015, 6, 1), date(2018, 8, 1)],
            "population": [83.12, 81.5, 82.66],
        }
    )
    gdp = pl.DataFrame(
        {
            "date": pl.date_range(date(2016, 1, 1), date(2020, 1, 1), "1y", eager=True),
            "gdp": [4164, 4411, 4566, 4696, 4827],
        }
    )
    query = """
        SELECT * FROM population p
        ASOF JOIN gdp g MATCH_CONDITION (p.date >= g.date)
        ORDER BY p.date
    """
    result = pl.SQLContext(population=population, gdp=gdp, eager=True).execute(query)
    expected = pl.DataFrame(
        {
            "date": [date(2015, 6, 1), date(2018, 8, 1), date(2019, 1, 1)],
            "population": [81.5, 82.66, 83.12],
            "date:g": [None, date(2018, 1, 1), date(2019, 1, 1)],
            "gdp": [None, 4566, 4696],
        }
    )
    assert_frame_equal(result, expected)


def test_asof_join_key_expressions_and_dtypes() -> None:
    left = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "sym": ["A", "b", "a"],
            "region": pl.Series([1, 2, 1], dtype=pl.Int8),
            "d": [date(2024, 1, 2), date(2024, 1, 2), date(2024, 1, 1)],
        }
    )
    right = pl.DataFrame(
        {
            "sym": ["a", "b", "a"],
            "region": pl.Series([1, 2, 1], dtype=pl.Int64),
            "ts": [
                datetime(2024, 1, 1, 12),
                datetime(2024, 1, 1, 6),
                datetime(2024, 1, 2, 0),
            ],
            "v": [10, 20, 30],
        }
    )
    query = """
        SELECT l.id, r.v, r.sym
        FROM l ASOF JOIN r MATCH_CONDITION (l.d > r.ts - INTERVAL '1 hour')
        ON LOWER(l.sym) = r.sym AND l.region = r.region
        ORDER BY l.id
    """
    result = pl.SQLContext(l=left, r=right, eager=True).execute(query)
    expected = pl.DataFrame(
        {"id": [1, 2, 3], "v": [30, 20, None], "sym": ["a", "b", None]}
    )
    assert_frame_equal(result, expected)


def test_asof_join_keeps_finest_time_unit() -> None:
    left = pl.DataFrame(
        {"ts": pl.Series([datetime(2024, 1, 1, 0, 0, 2)], dtype=pl.Datetime("ms"))}
    )
    right = pl.DataFrame(
        {
            "ts": pl.Series(
                [datetime(2024, 1, 1, 0, 0, 1, 2), datetime(2024, 1, 1, 0, 0, 1, 1)],
                dtype=pl.Datetime("us"),
            ),
            "v": [2, 1],
        }
    )
    query = "SELECT r.v FROM l ASOF JOIN r MATCH_CONDITION (l.ts >= r.ts)"
    result = pl.SQLContext(l=left, r=right, eager=True).execute(query)
    assert result.to_series().to_list() == [2]


@pytest.mark.parametrize(
    "left_ts",
    [
        pl.Series([datetime(2500, 1, 1)], dtype=pl.Datetime("ms", "UTC")),
        pl.Series([date(2500, 1, 1)]),
    ],
)
def test_asof_join_keeps_time_range(left_ts: pl.Series) -> None:
    left = pl.DataFrame({"ts": left_ts})
    right = pl.DataFrame(
        {
            "ts": pl.Series([datetime(2024, 1, 1)], dtype=pl.Datetime("ns", "UTC")),
            "v": [1],
        }
    )
    query = "SELECT r.v FROM l ASOF JOIN r MATCH_CONDITION (l.ts >= r.ts)"
    result = pl.SQLContext(l=left, r=right, eager=True).execute(query)
    assert result.to_series().to_list() == [1]


@pytest.mark.parametrize("match_condition", ["y.ts >= z.ts", "z.ts <= y.ts"])
def test_asof_join_after_join(match_condition: str) -> None:
    frames = {
        "x": pl.DataFrame({"id": [1, 2]}),
        "y": pl.DataFrame({"id": [1, 2], "ts": [5, 10]}),
        "z": pl.DataFrame({"ts": [1, 7], "v": [10, 70]}),
    }
    query = f"""
        SELECT x.id, z.v
        FROM x JOIN y ON x.id = y.id
        ASOF JOIN z MATCH_CONDITION ({match_condition})
        ORDER BY x.id
    """
    result = pl.SQLContext(frames, eager=True).execute(query)
    assert_frame_equal(result, pl.DataFrame({"id": [1, 2], "v": [10, 70]}))


@pytest.mark.parametrize("match_condition", ["L.lt >= R.rt", "R.rt <= L.lt"])
def test_asof_join_qualifier_case(match_condition: str) -> None:
    left = pl.DataFrame({"lt": [5]})
    right = pl.DataFrame({"rt": [4], "v": [1]})
    query = f"SELECT r.v FROM l ASOF JOIN r MATCH_CONDITION ({match_condition})"
    result = pl.SQLContext(l=left, r=right, eager=True).execute(query)
    assert result.to_series().to_list() == [1]


@pytest.mark.parametrize(
    "match_condition", ["nested.x >= rnested.x", "rnested.x <= nested.x"]
)
def test_asof_join_struct_fields(match_condition: str) -> None:
    left = pl.DataFrame({"nested": [{"x": 5}, {"x": 3}]})
    right = pl.DataFrame({"rnested": [{"x": 4}], "v": [1]})
    query = f"""
        SELECT l.nested.x, r.v
        FROM l ASOF JOIN r MATCH_CONDITION ({match_condition})
        ORDER BY l.nested.x
    """
    result = pl.SQLContext(l=left, r=right, eager=True).execute(query)
    assert result.rows() == [(3, None), (5, 1)]


@pytest.mark.parametrize(
    ("join", "error"),
    [
        ("MATCH_CONDITION (t.ts = q.ts)", "single `>=`, `>`, `<=` or `<` comparison"),
        ("MATCH_CONDITION (t.ts >= 5)", "must compare a column of each table"),
        ("MATCH_CONDITION (t.ts >= t.ts)", "must compare a column of each table"),
        ("MATCH_CONDITION (q.ts < q.ts)", "must compare a column of each table"),
        ("MATCH_CONDITION (ts >= ts)", "MATCH_CONDITION is ambiguous"),
        (
            "MATCH_CONDITION (t.ts >= q.ts) ON t.sym = q.sym AND t.id > q.px",
            "only supports `=` conditions in ON",
        ),
    ],
)
def test_asof_join_errors(
    asof_frames: dict[str, pl.DataFrame], join: str, error: str
) -> None:
    query = f"SELECT * FROM trades t ASOF JOIN quotes q {join}"
    with pytest.raises(SQLSyntaxError, match=error):
        pl.SQLContext(asof_frames).execute(query).collect()


@pytest.fixture
def key_dtype_frames() -> dict[str, pl.DataFrame]:
    return {
        "a": pl.DataFrame({"k": [1, 2, 3, None], "x": [10, 20, 30, 40]}),
        "b": pl.DataFrame(
            {
                "d": pl.Series(
                    [Decimal("1.00"), Decimal("2.50"), Decimal("3.00"), None],
                    dtype=pl.Decimal(15, 2),
                ),
                "y": [100, 200, 300, 400],
            }
        ),
        "c": pl.DataFrame(
            {
                "d": pl.Series(
                    [Decimal("1.0000"), Decimal("2.5000"), Decimal("4.0000")],
                    dtype=pl.Decimal(38, 4),
                ),
                "z": [7, 8, 9],
            }
        ),
        "f": pl.DataFrame({"x": [1.0, 2.5, 3.0, None], "w": [1, 2, 3, 4]}),
        "f32": pl.DataFrame({"f": pl.Series([0.1, 0.5], dtype=pl.Float32)}),
        "n": pl.DataFrame({"k": [1, 2], "nk": [None, None]}),
        "dt": pl.DataFrame({"d": [date(2024, 1, 1), date(2024, 1, 2)], "i": [1, 2]}),
        "ts": pl.DataFrame(
            {"ts": [datetime(2024, 1, 1), datetime(2024, 1, 2, 12)], "j": [1, 2]}
        ),
        "ms": pl.DataFrame(
            {
                "tm": pl.Series(
                    [datetime(2024, 1, 1), datetime(2024, 1, 2, 12)],
                    dtype=pl.Datetime("ms"),
                ),
                "m": [1, 2],
            }
        ),
    }


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT a.k, b.y FROM a LEFT JOIN b ON a.k = b.d ORDER BY a.k",
            [(1, 100), (2, None), (3, 300), (None, None)],
        ),
        (
            "SELECT b.y, c.z FROM b FULL JOIN c ON b.d = c.d ORDER BY b.y, c.z",
            [(100, 7), (200, 8), (300, None), (400, None), (None, 9)],
        ),
        (
            "SELECT a.k, f.w FROM a JOIN f ON a.k = f.x ORDER BY a.k",
            [(1, 1), (3, 3)],
        ),
        (
            "SELECT b.y, f.w FROM b JOIN f ON b.d = f.x ORDER BY b.y",
            [(100, 1), (200, 2), (300, 3)],
        ),
        (
            "SELECT a.k, n.k AS j FROM a LEFT JOIN n ON a.k = n.nk ORDER BY a.k",
            [(1, None), (2, None), (3, None), (None, None)],
        ),
        (
            "SELECT a.k FROM f32 JOIN a ON f32.f = 0.1 ORDER BY a.k",
            [(1,), (2,), (3,), (None,)],
        ),
        (
            "SELECT dt.i, ts.j FROM dt LEFT JOIN ts ON dt.d = ts.ts ORDER BY dt.i",
            [(1, 1), (2, None)],
        ),
        (
            "SELECT ts.j, ms.m FROM ts JOIN ms ON ts.ts = ms.tm ORDER BY ts.j",
            [(1, 1), (2, 2)],
        ),
        # `join_where` conditions
        (
            "SELECT a.k, f.w FROM a LEFT JOIN f ON a.k > f.x / 2 AND f.w < 3 ORDER BY a.k, f.w",
            [(1, 1), (2, 1), (2, 2), (3, 1), (3, 2), (None, None)],
        ),
        (
            "SELECT a.k, f.w FROM a JOIN f ON a.k = f.w AND a.k <> f.x ORDER BY a.k",
            [(2, 2)],
        ),
        (
            "SELECT a.k, n.k AS j FROM a JOIN n ON a.k IS NOT DISTINCT FROM n.nk ORDER BY j",
            [(None, 1), (None, 2)],
        ),
        # correlated subqueries
        (
            "SELECT a.k, (SELECT MAX(b.y) FROM b WHERE b.d = a.k) AS m FROM a ORDER BY a.k",
            [(1, 100), (2, None), (3, 300), (None, None)],
        ),
        (
            "SELECT a.k, (SELECT COUNT(*) FROM b WHERE b.d = a.k) AS m FROM a ORDER BY a.k",
            [(1, 1), (2, 0), (3, 1), (None, 0)],
        ),
        (
            "SELECT dt.i, (SELECT COUNT(*) FROM ts WHERE ts.ts = dt.d) AS n FROM dt ORDER BY dt.i",
            [(1, 1), (2, 0)],
        ),
        (
            "SELECT a.k FROM a WHERE a.x IN (SELECT b.y / 10 FROM b WHERE b.d = a.k) ORDER BY a.k",
            [(1,), (3,)],
        ),
        (
            "SELECT a.k FROM a WHERE NOT EXISTS (SELECT 1 FROM b WHERE b.d = a.k) ORDER BY a.k",
            [(2,), (None,)],
        ),
        (
            "SELECT a.k, (SELECT MAX(f.w) FROM f WHERE f.x > a.k + 1) AS m FROM a ORDER BY a.k",
            [(1, 3), (2, None), (3, None), (None, None)],
        ),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_join_keys_of_different_dtypes(
    key_dtype_frames: dict[str, pl.DataFrame],
    query: str,
    expected: list[tuple[Any, ...]],
    engine: Literal["in-memory", "streaming"],
) -> None:
    result = pl.SQLContext(key_dtype_frames).execute(query).collect(engine=engine)
    assert result.rows() == expected


def test_natural_join_decimal_scales(key_dtype_frames: dict[str, pl.DataFrame]) -> None:
    result = pl.SQLContext(key_dtype_frames).execute(
        "SELECT * FROM b NATURAL JOIN c ORDER BY y", eager=True
    )
    expected = pl.DataFrame(
        {
            "d": pl.Series([Decimal("1"), Decimal("2.5")], dtype=pl.Decimal(38, 4)),
            "y": [100, 200],
            "z": [7, 8],
        }
    )
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("join", "expected"),
    [
        ("NATURAL JOIN", pl.DataFrame({"k": [datetime(2024, 1, 1)]})),
        ("NATURAL SEMI JOIN", pl.DataFrame({"k": [date(2024, 1, 1)]})),
        ("NATURAL ANTI JOIN", pl.DataFrame({"k": [date(2024, 1, 2)]})),
    ],
)
def test_natural_join_date_timestamp_31041(join: str, expected: pl.DataFrame) -> None:
    ctx = pl.SQLContext(
        a=pl.DataFrame({"k": [date(2024, 1, 1), date(2024, 1, 2)]}),
        b=pl.DataFrame({"k": [datetime(2024, 1, 1)]}),
    )
    result = ctx.execute(f"SELECT * FROM a {join} b", eager=True)
    assert_frame_equal(result, expected)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT * FROM o WHERE EXISTS (SELECT 1 FROM i WHERE i.k = o.k)", 1),
        ("SELECT * FROM o WHERE NOT EXISTS (SELECT 1 FROM i WHERE i.k = o.k)", 2),
        ("SELECT * FROM o WHERE k IN (SELECT i.k FROM i)", 1),
        ("SELECT * FROM o WHERE k NOT IN (SELECT i.k FROM i)", 2),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_semi_join_decimal_scales_not_rescaled(
    query: str, expected: int, engine: Literal["in-memory", "streaming"]
) -> None:
    # Rescaling `10**36` to scale 4 overflows.
    o = pl.DataFrame(
        {"k": pl.Series([Decimal(1), Decimal(2)], dtype=pl.Decimal(38, 4))}
    )
    i = pl.DataFrame(
        {"k": pl.Series([Decimal(1), Decimal(10**36)], dtype=pl.Decimal(38, 0))}
    )
    result = pl.SQLContext(o=o, i=i).execute(query).collect(engine=engine)
    assert result["k"].to_list() == [Decimal(expected)]


@pytest.mark.parametrize(
    "condition",
    ["a.k IS NOT DISTINCT FROM b.s", "a.k > b.s", "a.k = b.s AND a.k > b.n"],
)
def test_join_where_number_with_string_raises(condition: str) -> None:
    a = pl.DataFrame({"k": [2]})
    b = pl.DataFrame({"s": ["02"], "n": [1]})
    with pytest.raises(SchemaError, match="cannot compare"):
        pl.SQLContext(a=a, b=b).execute(
            f"SELECT a.k, b.s FROM a JOIN b ON {condition}", eager=True
        )


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT a.k, d.k2, d.s FROM a JOIN (SELECT a.k AS k2, SUM(b.v) AS s "
            "FROM b WHERE b.k = a.k GROUP BY a.k) d ON d.k2 = a.k ORDER BY a.k",
            [(1, 1, 201), (2, 2, 200)],
        ),
        (
            "SELECT a.x, d.v FROM a LEFT JOIN (SELECT a.x, b.v FROM b WHERE b.v > 150) d "
            "ON d.x = a.x ORDER BY a.x, d.v",
            [(10, 200), (10, 500), (20, 200), (20, 500), (30, 200), (30, 500)],
        ),
        (
            "SELECT a.x, d.v FROM a LEFT JOIN (SELECT b.v FROM b JOIN b AS b2 "
            "ON b2.v = b.v AND b.k = a.k) d ON TRUE ORDER BY a.x, d.v",
            [(10, 100), (10, 101), (20, 200), (30, None)],
        ),
        (
            "SELECT a.x, d.y FROM a JOIN LATERAL (SELECT a.x * 2 AS y) d "
            "ON d.y > 20 ORDER BY a.x",
            [(20, 40), (30, 60)],
        ),
        (
            "SELECT a.x, d.v FROM a CROSS JOIN (SELECT b.v FROM b WHERE b.k = a.k) d "
            "ORDER BY a.x, d.v",
            [(10, 100), (10, 101), (20, 200)],
        ),
        (
            "SELECT a.x, d.v FROM a LEFT JOIN (SELECT b.v FROM b "
            "WHERE b.k IS NOT DISTINCT FROM a.k) d ON TRUE ORDER BY a.x, d.v",
            [(10, 100), (10, 101), (20, 200), (30, 500)],
        ),
        (
            "SELECT a.x, d.n FROM a JOIN (SELECT k, x + COUNT(*) AS n FROM b "
            "GROUP BY k) d ON d.k = a.k ORDER BY a.x",
            [(10, 12), (20, 21)],
        ),
        (
            "SELECT a.x, d.v FROM a, LATERAL (SELECT b.v FROM b WHERE b.k = a.k) d "
            "ORDER BY a.x, d.v",
            [(10, 100), (10, 101), (20, 200)],
        ),
        (
            "SELECT a.x, d.v, e.w FROM a, (SELECT b.v FROM b WHERE b.k = a.k) d, "
            "LATERAL (SELECT d.v + a.x AS w) e WHERE e.w > 120 ORDER BY a.x, d.v",
            [(20, 200, 220)],
        ),
        (
            "SELECT a.x, d.m, d.n FROM a, LATERAL (SELECT MAX(b.v) AS m, "
            "COUNT(*) AS n FROM b WHERE b.k = a.k) d ORDER BY a.x",
            [(10, 101, 2), (20, 200, 1), (30, None, 0)],
        ),
        (
            "SELECT a.x, d.m FROM a CROSS JOIN LATERAL (SELECT "
            "COALESCE(MAX(b.v), 0) + a.x AS m FROM b WHERE b.k = a.k) d ORDER BY a.x",
            [(10, 111), (20, 220), (30, 30)],
        ),
        (
            "SELECT a.x, d.m FROM a LEFT JOIN LATERAL (SELECT MAX(b.v) AS m FROM b "
            "WHERE b.k = a.k HAVING COUNT(*) > 1) d ON TRUE ORDER BY a.x",
            [(10, 101), (20, None), (30, None)],
        ),
        (
            "SELECT a.x, d.n FROM a, LATERAL (SELECT COUNT(*) AS n FROM b "
            "WHERE b.k = a.k HAVING n > 1) d ORDER BY a.x",
            [(10, 2)],
        ),
        (
            "SELECT a.x, d.v FROM a, LATERAL (SELECT 0 AS v FROM b "
            "WHERE b.k = a.k HAVING MAX(v) > 100) d ORDER BY a.x",
            [(10, 0), (20, 0)],
        ),
        (
            "SELECT a.x, d.s FROM a, LATERAL (SELECT SUM(b.v * a.x) AS s FROM b "
            "WHERE b.k = a.k) d ORDER BY a.x",
            [(10, 2010), (20, 4000), (30, None)],
        ),
        (
            "SELECT a.x, d.n FROM a, LATERAL (SELECT COUNT(*) AS n WHERE a.k > 1) d "
            "ORDER BY a.x",
            [(10, 0), (20, 1), (30, 0)],
        ),
        (
            "SELECT a.x, d.n FROM a, LATERAL (SELECT COUNT(*) AS n FROM b) d "
            "ORDER BY a.x",
            [(10, 4), (20, 4), (30, 4)],
        ),
        (
            "SELECT a.x, d.v FROM a, LATERAL (SELECT a.x + 1 AS v LIMIT 1) d "
            "ORDER BY a.x",
            [(10, 11), (20, 21), (30, 31)],
        ),
        (
            "SELECT a.x, d.v FROM a, LATERAL (SELECT b.v FROM b WHERE b.k = a.k "
            "ORDER BY b.v DESC LIMIT 1) d ORDER BY a.x",
            [(10, 101), (20, 200)],
        ),
        (
            "SELECT a.x, d.v FROM a LEFT JOIN LATERAL (SELECT b.v FROM b "
            "WHERE b.k = a.k ORDER BY b.v LIMIT 1 OFFSET 1) d ON TRUE ORDER BY a.x",
            [(10, 101), (20, None), (30, None)],
        ),
        (
            "SELECT a.x, d.v FROM a, LATERAL (SELECT b.v FROM b WHERE b.k = a.k "
            "ORDER BY b.v FETCH FIRST 1 ROW ONLY) d ORDER BY a.x",
            [(10, 100), (20, 200)],
        ),
        (
            "SELECT a.x, d.n FROM a, LATERAL (SELECT COUNT(*) AS n FROM b "
            "WHERE b.k = a.k LIMIT 1) d ORDER BY a.x",
            [(10, 2), (20, 1), (30, 0)],
        ),
        (
            "SELECT a.x, d.v FROM a, LATERAL (SELECT a.x AS v LIMIT 0) d",
            [],
        ),
        (
            "SELECT a.x, d.v FROM a, LATERAL (SELECT b.v FROM b WHERE b.k = a.k "
            "ORDER BY b.v OFFSET 1) d ORDER BY a.x",
            [(10, 101)],
        ),
        (
            "SELECT a.x, d.y, d.z FROM a, LATERAL (SELECT a.x + 1, a.x * 2) d(y, z) "
            "ORDER BY a.x",
            [(10, 11, 20), (20, 21, 40), (30, 31, 60)],
        ),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lateral_derived_table(
    query: str,
    expected: list[tuple[Any, ...]],
    engine: Literal["in-memory", "streaming"],
) -> None:
    a = pl.DataFrame({"k": [1, 2, None], "x": [10, 20, 30]})
    b = pl.DataFrame({"k": [1, 1, 2, None], "v": [100, 101, 200, 500]})
    result = pl.SQLContext(a=a, b=b).execute(query).collect(engine=engine)
    assert result.rows() == expected


def test_lateral_derived_table_column_names() -> None:
    a = pl.DataFrame({"k": [1], "x": [10]})
    b = pl.DataFrame({"k": [1], "v": [100]})
    result = pl.SQLContext(a=a, b=b).execute(
        "SELECT * FROM a JOIN (SELECT a.x, 1 + a.x, "
        "CASE WHEN a.x > 0 THEN b.v END FROM b) d ON d.v > 0",
        eager=True,
    )
    assert result.columns == ["k", "x", "x:d", "literal", "v"]


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lateral_derived_table_reads_left_input_once(
    engine: Literal["in-memory", "streaming"],
) -> None:
    big = pl.DataFrame({"k": list(range(2000))})
    result = (
        pl.SQLContext(big=big)
        .execute(
            "SELECT l.k, d.k2 FROM (SELECT k FROM big GROUP BY k LIMIT 10) l "
            "CROSS JOIN (SELECT l.k AS k2) d"
        )
        .collect(engine=engine)
    )
    assert result.height == 10
    assert (result["k"] == result["k2"]).all()


@pytest.mark.parametrize(
    "derived",
    [
        "SELECT a.x, c.v FROM b RIGHT JOIN c ON b.v = c.v",
        "SELECT COUNT(*) AS n FROM b WHERE b.v = a.k GROUP BY ()",
        "SELECT MAX(b.v) FROM b WHERE b.v > a.k",
        "SELECT a.k AS z FROM b ORDER BY SUM(b.v)",
        "SELECT SUM(a.x) AS s FROM b GROUP BY b.v",
        "SELECT a.k FROM b GROUP BY 2",
        "WITH b AS (SELECT 100 AS x) SELECT a.k AS ak, x AS z FROM b",
        "SELECT a.k AS ak, b.* RENAME (v AS x) FROM b WHERE x > 5",
        "SELECT SUM(a.x + (SELECT MAX(b.v) FROM b)) AS s FROM b GROUP BY b.v",
    ],
)
def test_lateral_derived_table_unsupported(derived: str) -> None:
    a = pl.DataFrame({"k": [1, 2], "x": [10, 20]})
    b = pl.DataFrame({"v": [3, 4]})
    c = pl.DataFrame({"k": [9], "v": [30]})
    with pytest.raises(SQLInterfaceError, match="no table or struct column named 'a'"):
        pl.SQLContext(a=a, b=b, c=c).execute(
            f"SELECT a.k FROM a CROSS JOIN ({derived}) d", eager=True
        )


def test_lateral_comma_form_reads_earlier_tables_only() -> None:
    a = pl.DataFrame({"k": [1, 2]})
    c = pl.DataFrame({"k": [9]})
    with pytest.raises(ColumnNotFoundError):
        pl.SQLContext(a=a, c=c).execute(
            "SELECT a.k FROM a, LATERAL (SELECT c.k AS v) d, c", eager=True
        )


@pytest.mark.parametrize(
    ("derived", "check"),
    [
        (
            "SELECT MIN(r.v) AS x, MAX(r.w) AS y FROM "
            "(SELECT v, w FROM b GROUP BY v, w LIMIT 1) r WHERE r.v > a.k",
            "d.x = d.y",
        ),
        (
            "SELECT COUNT(*) AS x, SUM(1) AS y FROM b "
            "WHERE b.v > a.k AND RANDOM() > 0.5 HAVING COUNT(*) > 0",
            "d.x = d.y AND d.x > 0",
        ),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_lateral_aggregates_read_the_same_rows(
    derived: str, check: str, engine: Literal["in-memory", "streaming"]
) -> None:
    a = pl.DataFrame({"k": [-1]})
    b = pl.DataFrame({"v": range(2000), "w": range(2000)})
    result = (
        pl.SQLContext(a=a, b=b)
        .execute(f"SELECT {check} AS ok FROM a, LATERAL ({derived}) d")
        .collect(engine=engine)
    )
    assert result["ok"].to_list() == [True]


def test_lateral_derived_table_ambiguous_outer_column() -> None:
    a = pl.DataFrame({"k": [1]})
    b = pl.DataFrame({"v": [3]})
    c = pl.DataFrame({"k": [9]})
    with pytest.raises(SQLInterfaceError, match='ambiguous reference to column "k"'):
        pl.SQLContext(a=a, b=b, c=c).execute(
            "SELECT a.k FROM a CROSS JOIN c CROSS JOIN (SELECT k + b.v AS z FROM b) d",
            eager=True,
        )


@pytest.mark.parametrize(
    "on",
    [
        "1 = CASE WHEN b.k IS NULL THEN 0 ELSE 1 END",
        "CASE WHEN a.k > 1 THEN 1 ELSE 0 END = 1",
        "a.k = 2",
        "1.5 = b.k",
        "CASE WHEN a.k = 1 THEN 16777217 ELSE 0 END = b.f",
    ],
)
@pytest.mark.parametrize("how", ["INNER", "LEFT"])
def test_join_untyped_literal_keys(on: str, how: str) -> None:
    assert_sql_matches(
        frames={
            "a": pl.DataFrame({"k": [1, 2]}, schema={"k": pl.Int32}),
            "b": pl.DataFrame(
                {"k": [1, None], "f": [16777216.0, None]},
                schema={"k": pl.Int16, "f": pl.Float32},
            ),
        },
        query=f"SELECT a.k, b.k AS bk FROM a {how} JOIN b ON {on}",
        compare_with="duckdb",
        check_row_order=False,
        check_dtypes=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "on",
    [
        "a.k = b.k AND b.k = 1 AND b.k = 2",
        "a.k = b.k AND a.k = 1 AND a.k = 2",
        "a.k = b.k AND b.k = 1 AND 1 = b.k",
        "a.k = b.k AND a.k * a.k = b.k",
        "ABS(a.k - 1) = b.k AND a.k = b.k",
    ],
)
@pytest.mark.parametrize("how", ["INNER", "LEFT", "RIGHT", "FULL", "SEMI", "ANTI"])
def test_join_keys_with_repeated_names(on: str, how: str) -> None:
    # keys named alike (two constants are both `literal`), as in Postgres
    assert_sql_matches(
        frames={
            "a": pl.DataFrame({"k": [1, 2, None]}),
            "b": pl.DataFrame({"k": [1, 2, None]}),
        },
        query=f"SELECT * FROM a {how} JOIN b ON {on}",
        compare_with="duckdb",
        check_row_order=False,
        check_column_names=False,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "query",
    [
        "SELECT * FROM a POSITIONAL JOIN b",
        "SELECT * FROM b POSITIONAL JOIN a",
        "SELECT x.k, y.k AS k2 FROM a AS x POSITIONAL JOIN a y",
        "SELECT * FROM a POSITIONAL JOIN (SELECT v FROM b WHERE v > 7) AS c",
        "SELECT a.k, b.v, c.s FROM a POSITIONAL JOIN b JOIN a AS c ON c.k = b.v - 7",
        "SELECT o.k, p.v FROM a AS o CROSS JOIN LATERAL (SELECT b.v FROM a POSITIONAL JOIN b) AS p",
    ],
)
def test_positional_join(query: str) -> None:
    assert_sql_matches(
        {
            "a": pl.LazyFrame({"k": [1, 2], "s": ["x", "y"]}),
            "b": pl.LazyFrame({"v": [7, 8, 9]}),
        },
        query=query,
        compare_with="duckdb",
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


def test_positional_join_names_and_errors() -> None:
    a = pl.DataFrame({"k": [1, 2]})
    b = pl.DataFrame({"k": [7, 8, 9]})
    tables = {
        "a": a,
        "b": b,
        "positional": a,
        "update": a,
        "ns.positional": a,
        "ns.table": a,
    }
    with pl.SQLContext(tables) as ctx:
        # names that are keywords
        for left in [
            "a",
            "a AS x",
            "a x",
            "(SELECT * FROM a) AS s",
            "a AS update",
            "a update",
            "ns.table",
            "update",
            "a AS using",
        ]:
            assert_frame_equal(
                ctx.execute(f"SELECT * FROM {left} POSITIONAL JOIN b", eager=True),
                pl.DataFrame({"k": [1, 2, None], "k:b": [7, 8, 9]}),
            )
        assert_frame_equal(
            ctx.execute(
                "SELECT * FROM b POSITIONAL JOIN update POSITIONAL JOIN a", eager=True
            ),
            pl.DataFrame(
                {"k": [7, 8, 9], "k:update": [1, 2, None], "k:a": [1, 2, None]}
            ),
        )
        # where a name or a column goes, the word is a name
        assert ctx.execute(
            "SELECT b.k FROM b JOIN (SELECT 8 AS positional) AS p ON b.k = positional "
            "JOIN a ON a.k = 1",
            eager=True,
        ).rows() == [(8,)]
        for query in [
            # an alias followed by its join condition
            "SELECT positional.k FROM b JOIN a positional ON positional.k = b.k - 6 "
            "JOIN a ON a.k = positional.k",
            "SELECT positional.k FROM a JOIN a positional USING (k) "
            "JOIN b ON b.k - 6 = positional.k",
            "SELECT positional.k FROM a AS positional JOIN b ON positional.k = b.k - 6",
            "SELECT positional.k FROM positional JOIN b ON positional.k = b.k - 6",
            "SELECT p.k FROM (positional AS p JOIN b ON p.k = b.k - 6)",
            "SELECT ns.positional.k FROM ns.positional JOIN b ON ns.positional.k = b.k - 6",
        ]:
            assert sorted(ctx.execute(query, eager=True).rows()) == [(1,), (2,)]
        ctx.execute("CREATE VIEW v AS SELECT * FROM a POSITIONAL JOIN b")
        assert ctx.execute("SELECT count(*) AS n FROM v", eager=True).item() == 3
        # a correlated LATERAL would pair the rows of the outer values
        with pytest.raises(SQLInterfaceError):
            ctx.execute(
                "SELECT o.k, p.k FROM a AS o CROSS JOIN LATERAL "
                "(SELECT b.k FROM a POSITIONAL JOIN b WHERE a.k = o.k) AS p",
                eager=True,
            )
        for constraint in ["ON a.k = b.k", "USING (k)"]:
            with pytest.raises(
                SQLInterfaceError, match="does not take a join condition"
            ):
                ctx.execute(f"SELECT * FROM a POSITIONAL JOIN b {constraint}")
