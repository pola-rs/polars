from __future__ import annotations

from datetime import date, datetime
from typing import Literal

import pytest

import polars as pl
from polars.exceptions import (
    InvalidOperationError,
    SQLInterfaceError,
    SQLSyntaxError,
)
from polars.testing import assert_frame_equal


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SELECT * FROM generate_series(3)", [0, 1, 2, 3]),
        ("SELECT * FROM generate_series(1, 3)", [1, 2, 3]),
        ("SELECT * FROM generate_series(1, 6, 2)", [1, 3, 5]),
        ("SELECT * FROM generate_series(1, 7, 2)", [1, 3, 5, 7]),
        ("SELECT * FROM generate_series(3, 1, -1)", [3, 2, 1]),
        ("SELECT * FROM generate_series(3, 1)", []),
        ("SELECT * FROM range(3)", [0, 1, 2]),
        ("SELECT * FROM range(1, 3)", [1, 2]),
        ("SELECT * FROM range(1, 7, 2)", [1, 3, 5]),
        ("SELECT * FROM range(3, 0, -1)", [3, 2, 1]),
        ("SELECT * FROM range(3, 1)", []),
    ],
)
def test_series_table_function_int(query: str, expected: list[int]) -> None:
    res = pl.sql(query, eager=True)
    name = "generate_series" if "generate_series" in query else "range"
    assert_frame_equal(res, pl.DataFrame({name: expected}, schema={name: pl.Int64}))


def test_series_table_function_temporal() -> None:
    res = pl.sql(
        """
        SELECT * FROM generate_series(
          DATE '2026-01-30', DATE '2026-04-30', INTERVAL '1 month'
        ) AS cal(d)
        """,
        eager=True,
    )
    expected = [datetime(2026, 1, 30), datetime(2026, 2, 28), datetime(2026, 3, 30)]
    expected.append(datetime(2026, 4, 30))
    assert_frame_equal(res, pl.DataFrame({"d": expected}))

    res = pl.sql(
        """
        SELECT * FROM range(
          TIMESTAMP '2026-01-01 00:00', TIMESTAMP '2026-01-01 01:00', INTERVAL 20 MINUTE
        )
        """,
        eager=True,
    )
    assert res["range"].to_list() == [
        datetime(2026, 1, 1, 0, 0),
        datetime(2026, 1, 1, 0, 20),
        datetime(2026, 1, 1, 0, 40),
    ]


@pytest.mark.parametrize(
    "step",
    [
        "2 * INTERVAL '1 day'",
        "INTERVAL '1 day' * 2",
        "(1 + 1) * INTERVAL '1 day'",
    ],
)
def test_series_interval_step_expression_31042(step: str) -> None:
    res = pl.sql(
        f"""
        SELECT * FROM generate_series(
          TIMESTAMP '2024-01-01', TIMESTAMP '2024-01-05', {step}
        )
        """,
        eager=True,
    )
    expected = [datetime(2024, 1, 1), datetime(2024, 1, 3), datetime(2024, 1, 5)]
    assert res["generate_series"].to_list() == expected

    df = pl.DataFrame({"start": [date(2024, 1, 1)], "stop": [date(2024, 1, 5)]})
    res = pl.sql(f"SELECT range(start, stop, {step}) AS d FROM df", eager=True)
    assert res["d"].to_list() == [expected[:2]]


def test_series_null_interval_step() -> None:
    res = pl.sql(
        """
        SELECT * FROM generate_series(
          DATE '2024-01-01', DATE '2024-01-03', CAST(NULL AS INTERVAL)
        )
        """,
        eager=True,
    )
    assert res.schema == {"generate_series": pl.Datetime("us")}
    assert res.height == 0

    df = pl.DataFrame({"stop": [date(2024, 1, 3)] * 3})
    res = pl.sql(
        "SELECT range(DATE '2024-01-01', MAX(stop), CAST(NULL AS INTERVAL)) AS d FROM df",
        eager=True,
    )
    assert_frame_equal(
        res, pl.DataFrame({"d": [None]}, schema={"d": pl.List(pl.Datetime("us"))})
    )


def test_series_table_function_in_query() -> None:
    df = pl.DataFrame({"n": [2, 4]})
    res = pl.sql(
        """
        SELECT g.i, df.n
        FROM generate_series(1, 4) AS g(i)
        JOIN df ON g.i = df.n
        WHERE g.i > (SELECT MIN(n) FROM df) - 1
        ORDER BY g.i
        """,
        eager=True,
    )
    assert_frame_equal(res, pl.DataFrame({"i": [2, 4], "n": [2, 4]}))

    res = pl.sql(
        "SELECT * FROM generate_series(1, (SELECT MAX(n) FROM df))", eager=True
    )
    assert res["generate_series"].to_list() == [1, 2, 3, 4]


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT * FROM t, generate_series(t.a, 2)",
            [(1, 1), (1, 2), (2, 2)],
        ),
        (
            "SELECT t.a, g.v FROM t, generate_series(1, t.a) AS g(v)",
            [(1, 1), (2, 1), (2, 2)],
        ),
        (
            "SELECT a, v FROM t CROSS JOIN LATERAL generate_series(1, a) AS g(v)",
            [(1, 1), (2, 1), (2, 2)],
        ),
        (
            "SELECT t.a, g.generate_series FROM t, generate_series(1, t.a) AS g",
            [(1, 1), (2, 1), (2, 2)],
        ),
        (
            "SELECT t.a, r.v FROM t, range(0, t.a) AS r(v)",
            [(1, 0), (2, 0), (2, 1)],
        ),
        (
            "SELECT t.a, r.a FROM t, range(a) AS r(a)",
            [(1, 0), (2, 0), (2, 1)],
        ),
        (
            "SELECT t.a, g.v FROM t LEFT JOIN LATERAL generate_series(1, t.a) AS g(v) "
            "ON TRUE",
            [(None, None), (1, 1), (2, 1), (2, 2)],
        ),
        (
            "SELECT t.a, g.v FROM t JOIN LATERAL generate_series(1, t.a) AS g(v) "
            "ON g.v > 1",
            [(2, 2)],
        ),
    ],
)
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_series_table_function_reads_earlier_table(
    query: str,
    expected: list[tuple[int | None, int | None]],
    engine: Literal["in-memory", "streaming"],
) -> None:
    t = pl.DataFrame({"a": [1, 2, None]})
    res = pl.SQLContext(t=t).execute(query).collect(engine=engine)
    assert sorted(res.rows(), key=lambda r: (r[0] is not None, r)) == expected


def test_series_table_function_named_as_written() -> None:
    t = pl.DataFrame({"range": [1, 2]})
    res = pl.SQLContext(t=t).execute(
        "SELECT t.range AS n, RANGE.range AS i FROM t CROSS JOIN LATERAL RANGE(t.range)",
        eager=True,
    )
    assert sorted(res.rows()) == [(1, 0), (2, 0), (2, 1)]


def test_series_scalar_function() -> None:
    df = pl.DataFrame({"a": [1, 5, 3], "b": [3, 6, 1], "s": [1, 1, -1]})
    res = pl.sql(
        """
        SELECT
          generate_series(a, b, s) AS gs,
          range(a, b, s) AS r,
          generate_series(b) AS gs_one
        FROM df
        """,
        eager=True,
    )
    expected = pl.DataFrame(
        {
            "gs": [[1, 2, 3], [5, 6], [3, 2, 1]],
            "r": [[1, 2], [5], [3, 2]],
            "gs_one": [[0, 1, 2, 3], [0, 1, 2, 3, 4, 5, 6], [0, 1]],
        },
        schema={k: pl.List(pl.Int64) for k in ("gs", "r", "gs_one")},
    )
    assert_frame_equal(res, expected)


def test_series_unnest_calendar() -> None:
    res = pl.sql(
        """
        SELECT unnest(
          generate_series(DATE '2026-01-01', DATE '2026-01-03', INTERVAL 1 DAY)
        ) AS d
        """,
        eager=True,
    )
    expected = [datetime(2026, 1, 1), datetime(2026, 1, 2), datetime(2026, 1, 3)]
    assert_frame_equal(res, pl.DataFrame({"d": expected}))

    df = pl.DataFrame({"start": [date(2026, 1, 1)], "stop": [date(2026, 1, 2)]})
    res = pl.sql(
        "SELECT range(start, stop, INTERVAL '12 hours') AS d FROM df", eager=True
    )
    assert res["d"].to_list() == [[datetime(2026, 1, 1), datetime(2026, 1, 1, 12)]]


def test_series_errors() -> None:
    df = pl.DataFrame({"a": [1]})
    with pytest.raises(SQLInterfaceError, match="takes only constant arguments"):
        pl.sql("SELECT * FROM generate_series(df.a, 3)", eager=True)
    with pytest.raises(SQLSyntaxError, match="expects positional arguments"):
        pl.sql("SELECT * FROM df, range(stop => df.a)", eager=True)
    with pytest.raises(SQLSyntaxError, match="expects 1 to 3 arguments"):
        pl.sql("SELECT * FROM range(1, 2, 3, 4)", eager=True)
    with pytest.raises(SQLSyntaxError, match="expects 1 to 3 arguments"):
        pl.sql("SELECT generate_series()", eager=True)
    with pytest.raises(InvalidOperationError, match="step must not be zero"):
        pl.sql("SELECT * FROM generate_series(1, 3, 0)", eager=True)
    with pytest.raises(SQLInterfaceError, match="negative INTERVAL steps"):
        pl.sql(
            "SELECT * FROM range(DATE '2026-01-02', DATE '2026-01-01', INTERVAL '-1 day')",
            eager=True,
        )
    with pytest.raises(InvalidOperationError, match="step must not be zero"):
        pl.sql(
            "SELECT * FROM range(DATE '2026-01-01', DATE '2026-01-02', 0 * INTERVAL '1 day')",
            eager=True,
        )
    with pytest.raises(SQLInterfaceError, match="expects date or timestamp bounds"):
        pl.sql(
            "SELECT * FROM generate_series(1, 3, 1 * INTERVAL '1 microsecond')",
            eager=True,
        )


def test_series_interval_expression_step() -> None:
    res = pl.sql(
        """
        SELECT * FROM generate_series(
          TIMESTAMP '2024-01-01 00:00:00',
          TIMESTAMP '2024-01-05 00:00:00',
          (SELECT 2) * INTERVAL '1 day'
        ) AS g(v)
        """,
        eager=True,
    )
    assert res["v"].to_list() == [
        datetime(2024, 1, 1),
        datetime(2024, 1, 3),
        datetime(2024, 1, 5),
    ]

    # Negative steps count down.
    res = pl.sql(
        """
        SELECT
          range(DATE '2026-01-03', DATE '2026-01-01', -INTERVAL 1 DAY) AS r,
          generate_series(DATE '2026-01-03', DATE '2026-01-01', -2 * INTERVAL '1 day') AS gs
        """,
        eager=True,
    )
    assert res.row(0) == (
        [datetime(2026, 1, 3), datetime(2026, 1, 2)],
        [datetime(2026, 1, 3), datetime(2026, 1, 1)],
    )

    # A step per row; a NULL step gives a NULL series.
    df = pl.DataFrame(
        {
            "start": [date(2026, 1, 1)] * 3,
            "stop": [date(2026, 1, 2)] * 3,
            "a": [12, 24, None],
        }
    )
    res = pl.sql(
        "SELECT range(start, stop, a * INTERVAL '1 hour') AS r FROM df", eager=True
    )
    assert res["r"].to_list() == [
        [datetime(2026, 1, 1), datetime(2026, 1, 1, 12)],
        [datetime(2026, 1, 1)],
        None,
    ]
    assert res["r"].dtype == pl.List(pl.Datetime("us"))

    # The time unit and time zone of a timestamp start are kept.
    df = pl.DataFrame(
        {"t": [datetime(2024, 3, 9)]},
        schema={"t": pl.Datetime("ms", "Europe/Amsterdam")},
    )
    res = pl.sql(
        "SELECT generate_series(t, t + INTERVAL '2 hours', (SELECT 1) * INTERVAL '1 hour') AS s FROM df",
        eager=True,
    )
    assert res["s"].dtype == pl.List(pl.Datetime("ms", "Europe/Amsterdam"))
    assert res["s"].list.len().item() == 3

    # A date bound is local midnight, as with an INTERVAL literal step.
    df = pl.DataFrame(
        {"d": [date(2024, 3, 10)], "t": [datetime(2024, 3, 10, 3)]}
    ).with_columns(pl.col("t").dt.replace_time_zone("America/New_York"))
    res = pl.sql(
        """
        SELECT
          generate_series(d, t, 1 * INTERVAL '1 hour') AS a,
          generate_series(d, t, INTERVAL '1 hour') AS b
        FROM df
        """,
        eager=True,
    )
    assert res["a"].to_list() == res["b"].to_list()
    assert len(res["a"].item()) == 3

    # Bounds of different time units take their common type.
    df = pl.DataFrame(
        {"a": [datetime(2024, 1, 1)], "b": [datetime(2500, 1, 1)]},
        schema={"a": pl.Datetime("ns"), "b": pl.Datetime("us")},
    )
    res = pl.sql(
        "SELECT generate_series(a, b, 1 * INTERVAL '36500 days') AS s FROM df",
        eager=True,
    )
    assert res["s"].dtype == pl.List(pl.Datetime("us"))
    assert res["s"].list.len().item() == 5

    # Without a schema, a constant step still works.
    df = pl.DataFrame({"d": [date(2024, 1, 1)]})
    res = df.select(pl.sql_expr("generate_series(d, d, 1 * INTERVAL '1 day')"))
    assert res["d"].to_list() == [[datetime(2024, 1, 1)]]
    res = df.select(pl.sql_expr("generate_series(d, d, CAST(NULL AS INTERVAL))"))
    assert res["d"].to_list() == [None]
    # The series has the type of its bounds.
    df = df.with_columns(ns=pl.lit(datetime(2024, 1, 2), dtype=pl.Datetime("ns")))
    res = df.select(pl.sql_expr("generate_series(d, ns, CAST(NULL AS INTERVAL))"))
    assert res.schema == {"d": pl.List(pl.Datetime("ns"))}
