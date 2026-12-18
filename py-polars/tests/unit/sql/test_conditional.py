from __future__ import annotations

from datetime import date, datetime, time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.exceptions import (
    ComputeError,
    InvalidOperationError,
    SQLInterfaceError,
    SQLSyntaxError,
)
from polars.testing import assert_frame_equal
from tests.unit.sql import assert_sql_matches

if TYPE_CHECKING:
    from polars._typing import EngineType


@pytest.fixture
def foods_ipc_path() -> Path:
    return Path(__file__).parent.parent / "io" / "files" / "foods1.ipc"


def test_case_when() -> None:
    lf = pl.LazyFrame(
        {
            "v1": [None, 2, None, 4],
            "v2": [101, 202, 303, 404],
        }
    )
    with pl.SQLContext(test_data=lf, eager=True) as ctx:
        out = ctx.execute(
            """
            SELECT *, CASE WHEN COALESCE(v1, v2) % 2 != 0 THEN 'odd' ELSE 'even' END as "v3"
            FROM test_data
            """
        )
        assert out.to_dict(as_series=False) == {
            "v1": [None, 2, None, 4],
            "v2": [101, 202, 303, 404],
            "v3": ["odd", "even", "odd", "even"],
        }


def test_case_when_nested_deeply() -> None:
    # https://github.com/pola-rs/polars/issues/31043
    df = pl.DataFrame({"a": [1, -1]})

    def nested_case(n: int) -> str:
        return f"SELECT {'CASE WHEN a > 0 THEN ' * n}a{' ELSE 0 END' * n} FROM self"

    assert df.sql(nested_case(100)).to_series().to_list() == [1, 0]
    for n in (125, 300):
        with pytest.raises(SQLInterfaceError, match="recursion limit exceeded"):
            df.sql(nested_case(n))
    with pytest.raises(SQLInterfaceError, match="recursion limit exceeded"):
        df.sql(f"SELECT {'NOT ' * 200}(a > 0) FROM self")


@pytest.mark.parametrize("else_clause", ["ELSE NULL ", ""])
def test_case_when_optional_else(else_clause: str) -> None:
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, 6, 7],
            "b": [7, 6, 5, 4, 3, 2, 1],
            "c": [3, 4, 0, 3, 4, 1, 1],
        }
    )
    query = f"""
        SELECT
          AVG(CASE WHEN a <= b THEN c {else_clause}END) AS conditional_mean
          FROM self
    """
    res = df.sql(query)
    assert res.to_dict(as_series=False) == {"conditional_mean": [2.5]}


def test_control_flow(foods_ipc_path: Path) -> None:
    nums = pl.LazyFrame(
        {
            "x": [1, None, 2, 3, None, 4],
            "y": [5, 4, None, 3, None, 2],
            "z": [3, 4, None, 3, 6, None],
        }
    )
    res = pl.SQLContext(df=nums).execute(
        """
        SELECT
          COALESCE(x,y,z) as "coalsc",
          NULLIF(x, y) as "nullif x_y",
          NULLIF(y, z) as "nullif y_z",
          IFNULL(x, y) as "ifnull x_y",
          IFNULL(y,-1) as "inullf y_z",
          COALESCE(x, NULLIF(y,z)) as "both",
          IF(x = y, 'eq', 'ne') as "x_eq_y",
        FROM df
        """,
        eager=True,
    )
    assert res.to_dict(as_series=False) == {
        "coalsc": [1, 4, 2, 3, 6, 4],
        "nullif x_y": [1, None, 2, None, None, 4],
        "nullif y_z": [5, None, None, None, None, 2],
        "ifnull x_y": [1, 4, 2, 3, None, 4],
        "inullf y_z": [5, 4, -1, 3, -1, 2],
        "both": [1, None, 2, 3, None, 4],
        "x_eq_y": ["ne", "ne", "ne", "eq", "ne", "ne"],
    }

    for null_func in ("IFNULL", "NULLIF"):
        with pytest.raises(
            SQLSyntaxError,
            match=r"(IFNULL|NULLIF) expects 2 arguments \(found 3\)",
        ):
            pl.SQLContext(df=nums).execute(
                f"SELECT {null_func}(x,y,z) FROM df"
            ).collect()


def test_greatest_least() -> None:
    df = pl.DataFrame(
        {
            "a": [-100, None, 200, 99],
            "b": [None, -0.1, 99.0, 100.0],
            "c": ["bb", "aa", "dd", "cc"],
            "d": ["cc", "bb", "aa", "dd"],
            "e": [date(1969, 12, 31), date(2021, 1, 2), None, date(2021, 1, 4)],
            "f": [date(1970, 1, 1), date(2000, 10, 20), date(2077, 7, 5), None],
        }
    )
    with pl.SQLContext(df=df) as ctx:
        df_max_horizontal = ctx.execute(
            """
            SELECT
              GREATEST("a", 0, "b") AS max_ab_zero,
              GREATEST("a", "b") AS max_ab,
              GREATEST("c", "d", ) AS max_cd,
              GREATEST("e", "f") AS max_ef,
              GREATEST(DATE('1999-12-31'), "e", "f") AS max_efx
            FROM df
            """
        ).collect()

        assert_frame_equal(
            df_max_horizontal,
            pl.DataFrame(
                {
                    "max_ab_zero": [0.0, 0.0, 200.0, 100.0],
                    "max_ab": [-100.0, -0.1, 200.0, 100.0],
                    "max_cd": ["cc", "bb", "dd", "dd"],
                    "max_ef": [
                        date(1970, 1, 1),
                        date(2021, 1, 2),
                        date(2077, 7, 5),
                        date(2021, 1, 4),
                    ],
                    "max_efx": [
                        date(1999, 12, 31),
                        date(2021, 1, 2),
                        date(2077, 7, 5),
                        date(2021, 1, 4),
                    ],
                }
            ),
        )

        df_min_horizontal = ctx.execute(
            """
            SELECT
              LEAST("b", "a", 0) AS min_ab_zero,
              LEAST("a", "b") AS min_ab,
              LEAST("c", "d") AS min_cd,
              LEAST("e", "f") AS min_ef,
              LEAST("f", "e", DATE('1999-12-31')) AS min_efx
            FROM df
            """
        ).collect()

        assert_frame_equal(
            df_min_horizontal,
            pl.DataFrame(
                {
                    "min_ab_zero": [-100.0, -0.1, 0.0, 0.0],
                    "min_ab": [-100.0, -0.1, 99.0, 99.0],
                    "min_cd": ["bb", "aa", "aa", "cc"],
                    "min_ef": [
                        date(1969, 12, 31),
                        date(2000, 10, 20),
                        date(2077, 7, 5),
                        date(2021, 1, 4),
                    ],
                    "min_efx": [
                        date(1969, 12, 31),
                        date(1999, 12, 31),
                        date(1999, 12, 31),
                        date(1999, 12, 31),
                    ],
                }
            ),
        )


@pytest.mark.parametrize("func", ["GREATEST", "LEAST", "COALESCE"])
def test_variadic_no_arguments(func: str) -> None:
    with pytest.raises(
        SQLSyntaxError, match=f"{func} expects at least 1 argument \\(found 0\\)"
    ):
        pl.sql(f"SELECT {func}() AS x").collect()


@pytest.mark.parametrize(
    "expr",
    [
        "COALESCE(d, '1900-01-01')",
        "IFNULL(d, '1900-01-01')",
        "NULLIF(d, '1997-01-01')",
        "GREATEST(d, '1996-01-01')",
        "LEAST('1996-01-01', d)",
        "COALESCE(ts, '2000-01-01 10:30:00')",
        "NULLIF(ts, '1997-01-01 12:00:00')",
        "COALESCE(d, ts, '2000-01-01 10:30:00')",
        "GREATEST(ts, d, '1996-01-01 10:30:00')",
    ],
)
def test_conditional_temporal_strings(expr: str) -> None:
    df = pl.DataFrame(
        {
            "d": [date(1995, 6, 1), None, date(1997, 1, 1)],
            "ts": [datetime(1995, 6, 1), None, datetime(1997, 1, 1, 12)],
        }
    )
    assert_sql_matches(
        frames={"t": df},
        query=f"SELECT {expr} AS x FROM t",
        compare_with="duckdb",
        check_row_order=False,
        engines=["in-memory", "streaming"],
    )


def _temporal_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "i": [0, 1, 2],
            "d": [date(2020, 1, 1), date(2020, 1, 2), None],
            "ts": [datetime(2020, 1, 1, 12), datetime(2020, 1, 2), None],
            "tm": [time(12), time(13), None],
            "s": ["2020-01-01", "x", None],
        }
    )


DT = pl.Datetime("us")


# expected values as in PostgreSQL, up to the rows that keep the branches as they are
@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (
            "CASE WHEN ts IS NULL THEN '2021-01-01' ELSE ts END",
            pl.Series(
                [datetime(2020, 1, 1, 12), datetime(2020, 1, 2), datetime(2021, 1, 1)],
                dtype=DT,
            ),
        ),
        (
            "CASE i WHEN 2 THEN '2021-01-01' ELSE ts END",
            pl.Series(
                [datetime(2020, 1, 1, 12), datetime(2020, 1, 2), datetime(2021, 1, 1)],
                dtype=DT,
            ),
        ),
        (
            "IF(ts IS NULL, '2021-01-01 10:30:00', ts)",
            pl.Series(
                [
                    datetime(2020, 1, 1, 12),
                    datetime(2020, 1, 2),
                    datetime(2021, 1, 1, 10, 30),
                ],
                dtype=DT,
            ),
        ),
        (
            "CASE WHEN d IS NULL THEN '2021-01-01' ELSE d END",
            pl.Series([date(2020, 1, 1), date(2020, 1, 2), date(2021, 1, 1)]),
        ),
        (
            "CASE WHEN tm IS NULL THEN '10:30' ELSE tm END",
            pl.Series([time(12), time(13), time(10, 30)]),
        ),
        (
            "CASE WHEN i = 0 THEN d WHEN i = 1 THEN ts ELSE '2021-01-01' END",
            pl.Series(
                [datetime(2020, 1, 1), datetime(2020, 1, 2), datetime(2021, 1, 1)],
                dtype=DT,
            ),
        ),
        (
            "CASE WHEN i = 0 THEN '2021-01-01' WHEN i = 1 THEN ts END",
            pl.Series([datetime(2021, 1, 1), datetime(2020, 1, 2), None], dtype=DT),
        ),
        (
            "CASE WHEN i = 0 THEN NULL::timestamp ELSE '2021-01-01' END",
            pl.Series([None, datetime(2021, 1, 1), datetime(2021, 1, 1)], dtype=DT),
        ),
        (
            "CASE WHEN i = 0 THEN (SELECT MAX(ts) FROM t) ELSE '2021-01-01' END",
            pl.Series(
                [datetime(2020, 1, 2), datetime(2021, 1, 1), datetime(2021, 1, 1)],
                dtype=DT,
            ),
        ),
        (
            "CASE WHEN i = 0 THEN (CASE WHEN ts IS NULL THEN '2021-01-01' ELSE ts END) "
            "ELSE '2022-01-01' END",
            pl.Series(
                [datetime(2020, 1, 1, 12), datetime(2022, 1, 1), datetime(2022, 1, 1)],
                dtype=DT,
            ),
        ),
        (
            "CASE ts WHEN '2020-01-02' THEN '2000-01-01' ELSE ts END",
            pl.Series([datetime(2020, 1, 1, 12), datetime(2000, 1, 1), None], dtype=DT),
        ),
        (
            "CASE ts WHEN '2020-01-02' THEN 'hit' ELSE 'miss' END",
            pl.Series(["miss", "hit", "miss"]),
        ),
        (
            "CASE WHEN i = 0 THEN (SELECT MAX(ts) FROM t WHERE i > 5) "
            "WHEN i = 1 THEN ts ELSE '2021-01-01' END",
            pl.Series([None, datetime(2020, 1, 2), datetime(2021, 1, 1)], dtype=DT),
        ),
        (
            "CASE WHEN ts IS NULL THEN '2021-01-01' ELSE CAST(d AS TIMESTAMP) END",
            pl.Series(
                [datetime(2020, 1, 1), datetime(2020, 1, 2), datetime(2021, 1, 1)],
                dtype=DT,
            ),
        ),
        (
            "COALESCE((SELECT MAX(ts) FROM t WHERE i > 5), '2021-01-01')",
            pl.Series([datetime(2021, 1, 1)] * 3, dtype=DT),
        ),
        # a branch that is not a date/time, or a literal that does not read as one,
        # leaves every branch as it is
        (
            "CASE WHEN ts IS NULL THEN 'n/a' ELSE ts END",
            pl.Series(
                ["2020-01-01 12:00:00.000000", "2020-01-02 00:00:00.000000", "n/a"]
            ),
        ),
        (
            "CASE WHEN ts IS NULL THEN '2021-01-01' WHEN i = 0 THEN s ELSE ts END",
            pl.Series(["2020-01-01", "2020-01-02 00:00:00.000000", "2021-01-01"]),
        ),
        (
            "CASE WHEN ts IS NULL THEN '2021-01-01'::text ELSE ts END",
            pl.Series(
                [
                    "2020-01-01 12:00:00.000000",
                    "2020-01-02 00:00:00.000000",
                    "2021-01-01",
                ]
            ),
        ),
        (
            "COALESCE(NULLIF(ts, ts), '2021-01-01', 'n/a')",
            pl.Series(["2021-01-01"] * 3),
        ),
        (
            "CASE WHEN i >= 0 THEN 'n/a' WHEN i < 0 THEN NULL::timestamp(9) "
            "ELSE '3000-01-01' END",
            pl.Series(["n/a"] * 3),
        ),
        (
            "COALESCE(NULLIF(i, i), NULLIF(ts, ts), '2021-01-01')",
            pl.Series(["2021-01-01"] * 3),
        ),
    ],
)
def test_case_temporal_strings(expr: str, expected: pl.Series) -> None:
    assert_sql_matches(
        frames={"t": _temporal_frame()},
        query=f"SELECT {expr} AS x FROM t ORDER BY i",
        compare_with=None,
        expected=expected.alias("x").to_frame(),
        check_dtypes=True,
        engines=["in-memory", "streaming"],
    )


@pytest.mark.parametrize(
    "predicate",
    [
        "CASE WHEN ts IS NULL THEN '2021-01-01' ELSE ts END = '2020-01-02'",
        "IF(ts IS NULL, '2021-01-01', ts) = '2020-01-02'",
        "CASE ts WHEN '2020-01-02' THEN true ELSE false END",
        "CASE WHEN ts IS NULL THEN '2021-01-01' ELSE ts END IN ('2020-01-02', '2022-01-01')",
        "'2020-01-02' IN (CASE WHEN d IS NULL THEN '2021-01-01' ELSE d END)",
        "(d + 1) IN ('2020-01-03')",
        "COALESCE((SELECT MAX(d) FROM t WHERE i > 5), d) IN ('2020-01-02')",
        "CASE WHEN i = 0 THEN (SELECT NULL::date) ELSE d END = '2020-01-02'",
        "(SELECT MAX(ts) FROM t) = '2020-01-02' AND i = 1",
        "CASE WHEN i = 0 THEN (SELECT NULL::date) ELSE d END "
        "BETWEEN '2020-01-02' AND '2020-01-03'",
    ],
)
def test_case_temporal_strings_filter(predicate: str) -> None:
    assert_sql_matches(
        frames={"t": _temporal_frame()},
        query=f"SELECT i FROM t WHERE {predicate}",
        compare_with=None,
        expected={"i": [1]},
        engines=["in-memory", "streaming"],
    )


def test_case_temporal_strings_null_branch() -> None:
    df = _temporal_frame().with_columns(n=pl.lit(None))
    res = df.sql(
        "SELECT COALESCE(n, ts, '2021-01-01') AS a, GREATEST(n, ts, '2020-01-01 18:00:00') AS b"
        " FROM self ORDER BY i"
    )
    assert res.schema == {"a": DT, "b": DT}
    assert res["a"].to_list() == [
        datetime(2020, 1, 1, 12),
        datetime(2020, 1, 2),
        datetime(2021, 1, 1),
    ]
    assert res["b"].to_list() == [
        datetime(2020, 1, 1, 18),
        datetime(2020, 1, 2),
        datetime(2020, 1, 1, 18),
    ]


def test_case_temporal_strings_without_schema() -> None:
    # without a schema, the typed branches still read the literal
    df = _temporal_frame()
    res = df.select(
        a=pl.sql_expr("COALESCE(d, DATE '2020-05-05', '2021-01-01')"),
        b=pl.sql_expr(
            "CASE WHEN d IS NULL THEN '2021-01-01' ELSE DATE '2020-05-05' END"
        ),
    )
    assert res.schema == {"a": pl.Date, "b": pl.Date}
    assert res["a"].to_list() == [date(2020, 1, 1), date(2020, 1, 2), date(2020, 5, 5)]
    assert res["b"].to_list() == [date(2020, 5, 5), date(2020, 5, 5), date(2021, 1, 1)]


def test_case_temporal_strings_mixed_branch_types() -> None:
    # a numeric branch keeps the literal as text, which the engine cannot compare
    with pytest.raises(InvalidOperationError, match="invalid or ambiguous dtypes"):
        _temporal_frame().sql("SELECT GREATEST(i, ts, '2021-01-01') AS x FROM self")


@pytest.mark.parametrize(
    "predicate",
    [
        "ts IN ('2020-01-02', 'unknown')",
        "CASE WHEN ts IS NULL THEN '2021-01-01' ELSE ts END NOT IN ('2020-01-02', 'unknown')",
    ],
)
def test_temporal_in_list_unreadable_string(predicate: str) -> None:
    # as with `=`, rather than an element that is silently NULL
    with pytest.raises(InvalidOperationError, match="cannot compare"):
        _temporal_frame().sql(f"SELECT i FROM self WHERE {predicate}")


def test_case_temporal_string_invalid_date() -> None:
    df = _temporal_frame()
    with pytest.raises(ComputeError):
        df.sql(
            "SELECT CASE WHEN ts IS NULL THEN '2021-02-30' ELSE ts END AS x FROM self"
        )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_error_function(engine: EngineType) -> None:
    lf = pl.LazyFrame({"g": [1, 1, 2], "a": [1, 2, 3]})

    def run(query: str) -> pl.DataFrame:
        return lf.sql(query).collect(engine=engine)

    # Only rows that reach ERROR raise.
    for msg in ["'boom'", "'boom ' || a"]:
        query = (
            f"SELECT CASE WHEN a > {{n}} THEN ERROR({msg}) ELSE a END AS r FROM self"
        )
        assert run(query.format(n=5))["r"].to_list() == [1, 2, 3]
        with pytest.raises(ComputeError, match=r"^boom"):
            run(query.format(n=2))
    with pytest.raises(ComputeError, match=r"(?m)^boom 3$"):
        run("SELECT CASE WHEN a > 2 THEN ERROR('boom ' || a) END FROM self")

    # The same ERROR in several places, in WHERE, and in an aggregate.
    res = run(
        """
        SELECT
          g,
          SUM(CASE WHEN a > 5 THEN ERROR('x') ELSE a END) AS s,
          MAX(CASE WHEN a < 0 THEN ERROR('x') WHEN a > 9 THEN ERROR('x') ELSE a END) AS m
        FROM self
        WHERE CASE WHEN a > 5 THEN ERROR('x') ELSE TRUE END
        GROUP BY g
        ORDER BY g
        """
    )
    assert res.rows() == [(1, 3, 2), (2, 3, 3)]
    guarded = lf.with_columns(msg=pl.lit("unused"), flag=pl.lit(False)).sql(
        "SELECT g, SUM(CASE WHEN flag THEN ERROR(msg) ELSE 3 END) AS s FROM self GROUP BY g ORDER BY g"
    )
    assert guarded.collect(engine=engine).rows() == [(1, 6), (2, 3)]
    res = run(
        """
        SELECT g, CASE WHEN SUM(a) > 0 THEN 1 ELSE ERROR('x') END AS c, FACTORIAL(COUNT(*)) AS f
        FROM self GROUP BY g ORDER BY g
        """
    )
    assert res.rows() == [(1, 1, 2), (2, 1, 1)]
    res = run(
        "SELECT CASE WHEN COUNT(*) > 0 THEN 42 ELSE ERROR('x') + MAX(a) END AS c FROM self"
    )
    assert res.rows() == [(42,)]
    res = run(
        "SELECT CASE WHEN a > 0 THEN a ELSE ERROR('x') END AS c FROM self WHERE FALSE"
    )
    assert res.schema == {"c": pl.Int64}
    assert res.height == 0
    res = run(
        "SELECT CASE WHEN a > 0 THEN a + ERROR('x') ELSE 0 END AS c FROM self WHERE FALSE"
    )
    assert res.height == 0
    res = run(
        """
        SELECT
          CASE WHEN a > 5 THEN ERROR('x' || a) ELSE a END AS r1,
          CASE WHEN a > 6 THEN ERROR('x' || a) ELSE a END + 1 AS r2
        FROM self
        """
    )
    assert res.rows() == [(1, 2), (2, 3), (3, 4)]

    # A NULL message gives NULL, and ERROR takes the type of the other branches.
    res = run(
        "SELECT ERROR(NULL) AS e, CASE WHEN a > 5 THEN ERROR('x') ELSE a END AS r FROM self"
    )
    assert res.schema == {"e": pl.Null, "r": pl.Int64}
    with pytest.raises(ComputeError, match=r"(?m)^unconditional$"):
        run("SELECT a, ERROR('unconditional') FROM self")
