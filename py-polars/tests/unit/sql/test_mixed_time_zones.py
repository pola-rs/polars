"""SQL operations on timestamps of different time zones, or with and without one."""

from __future__ import annotations

import io
from datetime import date, datetime, time, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo

import pytest

import polars as pl
from polars.exceptions import SchemaError
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from polars._typing import PolarsDataType, TimeUnit

NAIVE = pl.Datetime("us")
UTC = pl.Datetime("us", "UTC")
SYDNEY = pl.Datetime("us", "Australia/Sydney")

# A timestamp in each query below, without a time zone or in UTC.
LITERAL = "TIMESTAMP '2020-01-02 01:00:00'"
UTC_LITERAL = f"CAST({LITERAL} AS TIMESTAMPTZ)"


@pytest.fixture(scope="module")
def t() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [1, 2, 3, 4],
            "d": [date(2020, 1, 1), date(2020, 1, 2), date(2020, 1, 3), None],
            "ts": [
                datetime(2020, 1, 1),
                datetime(2020, 1, 2, 1),
                None,
                datetime(2020, 6, 4),
            ],
            "ts2": [datetime(2020, 1, 1, 12)] * 4,
            "lag": [timedelta(days=1)] * 4,
        }
    )


@pytest.fixture(scope="module")
def o() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "oid": [1, 2, 3],
            "ots": [datetime(2020, 1, 2, 1), datetime(2020, 6, 4), None],
        }
    )


def in_zone(df: pl.DataFrame, column: str, dtype: pl.Datetime) -> pl.DataFrame:
    return df.with_columns(pl.col(column).cast(dtype))


def without_zones(df: pl.DataFrame) -> pl.DataFrame:
    """The instants in `df`, whatever their time zone."""

    def naive(dtype: Any) -> Any:
        if isinstance(dtype, pl.Datetime):
            return pl.Datetime(dtype.time_unit)
        if isinstance(dtype, pl.List):
            return pl.List(naive(dtype.inner))
        if isinstance(dtype, pl.Struct):
            return pl.Struct({f.name: naive(f.dtype) for f in dtype.fields})
        return dtype

    df = df.with_columns(
        pl.col(name).map.entries()
        for name, dtype in df.schema.items()
        if isinstance(dtype, pl.Map)
    )
    return df.cast({name: naive(dtype) for name, dtype in df.schema.items()})  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "query",
    [
        # comparisons
        "SELECT ts > {X} a, {X} <= ts b, ts = {X} c, ts <> {X} d FROM t",
        "SELECT ts IS DISTINCT FROM {X} a, ts IS NOT DISTINCT FROM {X} b FROM t",
        "SELECT ts BETWEEN {X} - INTERVAL '1 day' AND {X} a FROM t",
        "SELECT ts NOT BETWEEN {X} AND {X} + INTERVAL '1 day' a FROM t",
        "SELECT ts > DATE_TRUNC('day', {X}) a, ts > {X} - lag b FROM t",
        "SELECT ts - {X} a, {X} - ts b FROM t",
        "SELECT CASE ts WHEN {X} THEN 1 ELSE 2 END a, NULLIF(ts, {X}) b FROM t",
        "SELECT ts > d a, {X} > d b FROM t",
        "SELECT {X} > ANY(ts) a, {X} < ALL(ts) b, {X} = ANY(ts) c FROM t",
        "SELECT {'a': ts, 'b': 1} = {'a': {X}, 'b': 1} a FROM t",
        "SELECT MAX(ts) > {X} a, SUM(CASE WHEN ts < {X} THEN 1 ELSE 0 END) b FROM t",
        # membership
        "SELECT ts IN ({X}, TIMESTAMP '2020-01-01') a, {X} NOT IN (ts, ts2) b FROM t",
        "SELECT ts IN (SELECT {X}) a, ts IN (SELECT ots FROM o) b FROM t",
        "SELECT ARRAY_CONTAINS(ARRAY_AGG(ts), {X}) a FROM t",
        "SELECT * FROM t WHERE ts NOT IN (SELECT ots FROM o WHERE oid < 2)",
        "SELECT * FROM t WHERE (id, ts) IN (SELECT 2, {X})",
        "SELECT * FROM t WHERE (id, ts) IN (SELECT oid + 1, ots FROM o)",
        # subqueries
        "SELECT ts > ANY(SELECT ots FROM o) a FROM t",
        "SELECT ts >= ALL(SELECT ots FROM o WHERE oid < 3) a FROM t",
        "SELECT * FROM t WHERE EXISTS (SELECT 1 FROM o WHERE ots = ts AND ots <= {X})",
        "SELECT * FROM t WHERE EXISTS (SELECT 1 FROM o WHERE ots > ts)",
        "SELECT id, (SELECT COUNT(*) FROM o WHERE ots <= ts) a FROM t ORDER BY id",
        "SELECT id, (SELECT MAX(oid) FROM o WHERE ots = ts OR oid = id) a FROM t ORDER BY id",
        # results
        "SELECT COALESCE(ts, {X}) a, COALESCE(ts, '2020-01-05', {X}) b FROM t",
        "SELECT GREATEST(ts, {X}) a, LEAST(ts, {X}, '2020-01-01 12:00') b FROM t",
        "SELECT IFNULL(ts, {X}) a, IF(id = 1, ts, {X}) b FROM t",
        "SELECT CASE id WHEN 1 THEN ts WHEN 2 THEN {X} WHEN 3 THEN '2020-01-05' END a FROM t",
        "SELECT CASE WHEN id = 1 THEN {'a': ts} ELSE {'a': {X}} END a FROM t",
        "SELECT LAG(ts, 1, {X}) OVER (ORDER BY id) a FROM t",
        "SELECT DATE_DIFF('day', ts, {X}) a, DATE_DIFF('hour', {X}, ts) b FROM t",
        "SELECT generate_series(ts, {X}, INTERVAL '6 hours') a FROM t WHERE id < 3",
        "SELECT generate_series(ts, {X}, lag / 4) a FROM t WHERE id < 3",
        "SELECT * FROM generate_series(TIMESTAMP '2020-01-01', {X}, INTERVAL '6 hours')",
        # maps
        "SELECT MAP {'a': ts, 'b': {X}} a FROM t",
        "SELECT MAP {{X}: 1, TIMESTAMP '2020-03-01': 2} a",
        "SELECT MAP {{X}: 1}[ts] a, MAP {{X}: id}[{X}] b FROM t",
        "SELECT MAP {TIMESTAMP '2020-01-02 01:00:00': id}[{X}] a FROM t",
        "SELECT MAP {{'k': ts2}: id}[{'k': {X}}] a, MAP {{'k': {X}}: 1}[{'k': ts}] b FROM t",
        "SELECT CASE id WHEN 1 THEN MAP {ts2: 1} WHEN 2 THEN MAP {{X}: 2} END a FROM t",
        "SELECT a[{X}] a FROM (SELECT MAP {ts: id} a FROM t WHERE id < 3 UNION ALL SELECT MAP {{X}: 5}) ORDER BY a",
        # rows
        "SELECT ts FROM t UNION ALL SELECT {X} ORDER BY ts",
        "SELECT ts FROM t UNION BY NAME SELECT ots ts FROM o ORDER BY ts",
        "SELECT ts FROM t INTERSECT SELECT ots FROM o ORDER BY ts",
        "SELECT ts FROM t EXCEPT ALL SELECT ots FROM o ORDER BY ts",
        "SELECT * FROM (VALUES ({X}, 1), (TIMESTAMP '2020-03-01', 2), (NULL, 3)) v",
        "SELECT * FROM (SELECT id, ts, {X} n FROM t) UNPIVOT (v FOR k IN (ts, n)) ORDER BY id, k",
        "SELECT * FROM (SELECT {'x': ts} a, {'x': {X}} b, {'x': NULL} c FROM t) UNPIVOT (v FOR k IN (a, b, c)) ORDER BY k, v",
        # joins
        "SELECT id, oid FROM t LEFT JOIN o ON ts = ots ORDER BY id",
        "SELECT id, oid FROM t JOIN o ON ts = ots AND ots > {X} ORDER BY id",
        "SELECT id, oid FROM t JOIN o ON ts > ots AND ts > {X} ORDER BY id, oid",
        "SELECT id, oid FROM t LEFT JOIN o ON ts > ots AND id <> oid ORDER BY id, oid",
        "SELECT id, oid FROM (SELECT id, MAP {ts2: 1} m FROM t) l JOIN (SELECT oid, MAP {{X}: 1} n FROM o) r ON m <> n AND id < oid ORDER BY id, oid",
        "SELECT id, oid, ts FROM t FULL JOIN (SELECT oid, ots ts FROM o) o USING (ts) ORDER BY id, oid",
        "SELECT id, oid, ts FROM t RIGHT JOIN (SELECT oid, ots ts FROM o) o USING (ts) ORDER BY id, oid",
        "SELECT id, oid, ts FROM t NATURAL JOIN (SELECT oid, ots ts FROM o) o ORDER BY id",
        "SELECT id, oid FROM t ASOF JOIN o MATCH_CONDITION (ts >= ots) ORDER BY id",
    ],
)
def test_mixed_time_zones(query: str, t: pl.DataFrame, o: pl.DataFrame) -> None:
    naive_query, utc_query = (query.replace("{X}", x) for x in (LITERAL, UTC_LITERAL))
    expected = pl.SQLContext(t=t, o=o).execute(naive_query, eager=True)
    for t_zone, o_zone, q in [
        (NAIVE, NAIVE, utc_query),
        (NAIVE, UTC, naive_query),
        (UTC, NAIVE, naive_query),
        (SYDNEY, UTC, naive_query),
    ]:
        ctx = pl.SQLContext(t=in_zone(t, "ts", t_zone), o=in_zone(o, "ots", o_zone))
        result = ctx.execute(q, eager=True)
        assert_frame_equal(without_zones(result), expected.pipe(without_zones))


@pytest.mark.parametrize(
    "expr",
    [
        "ts > {X}",
        "ts > {X} - lag",
        "ts > LAG({X}) OVER (ORDER BY id)",
        "ts > MAX({X} - lag)",
        "ts > ts2",
        "ts - ts2",
        "ts BETWEEN ts2 AND {X}",
        "ts IS DISTINCT FROM ts2",
        "ts IN (ts2, {X})",
        "ts > ANY(ts2)",
        "ARRAY_CONTAINS(ARRAY_AGG(ts), {X})",
        "COLUMNS('^ts') > {X}",
        "COALESCE(ts, {X})",
        "COALESCE(ts, {X} - lag)",
        "COALESCE(COLUMNS('^ts'), {X})",
        "COALESCE(COLUMNS('^ts'))",
        "COALESCE({'x': ts}, {'x': ts2}, {'x': NULL})",
        "GREATEST(ts, ts2)",
        "LEAST(ts, {X})",
        "IFNULL(ts, ts2)",
        "NULLIF(ts, ts2)",
        "IF(id = 1, ts, ts2)",
        "CASE WHEN id = 1 THEN ts WHEN id = 2 THEN {X} ELSE ts2 END",
        "CASE ts WHEN ts2 THEN 1 ELSE 0 END",
        "LAG(ts, 1, ts2) OVER (ORDER BY id)",
        "DATE_DIFF('day', ts, {X})",
        "MAP {'a': ts, 'b': ts2}",
        "MAP {{X}: 1}[ts]",
        "generate_series(ts2, {X}, INTERVAL '6 hours')",
    ],
)
def test_mixed_time_zones_unknown_types(expr: str, t: pl.DataFrame) -> None:
    # `sql_expr` knows no column types
    naive_expr, utc_expr = (expr.replace("{X}", x) for x in (LITERAL, UTC_LITERAL))
    expected = t.select(pl.sql_expr(naive_expr))
    for ts_zone, ts2_zone, e in [
        (NAIVE, NAIVE, utc_expr),
        (NAIVE, UTC, naive_expr),
        (SYDNEY, UTC, utc_expr),
    ]:
        df = in_zone(in_zone(t, "ts", ts_zone), "ts2", ts2_zone)
        result = df.select(pl.sql_expr(e))
        assert_frame_equal(without_zones(result), expected.pipe(without_zones))


def test_result_time_zone(t: pl.DataFrame) -> None:
    df = in_zone(in_zone(t, "ts", SYDNEY), "ts2", UTC)
    sydney = "CAST('2020-01-02' AS DATETIME64(6, 'Australia/Sydney'))"
    for expr, expected in [
        # One shared time zone stays, two time zones meet in UTC.
        ("COALESCE(ts, {X})", {sydney: SYDNEY, "ts2": UTC, LITERAL: UTC}),
        ("GREATEST(ts, {X})", {sydney: SYDNEY, "ts2": UTC, LITERAL: UTC}),
        ("CASE id WHEN 1 THEN ts ELSE {X} END", {sydney: SYDNEY, "ts2": UTC}),
        ("LAG(ts, 1, {X}) OVER (ORDER BY id)", {sydney: SYDNEY, "ts2": UTC}),
        ("NULLIF(ts, {X})", {sydney: SYDNEY, "ts2": SYDNEY, LITERAL: SYDNEY}),
    ]:
        for value, dtype in expected.items():
            e = expr.replace("{X}", value)
            assert df.sql(f"SELECT {e} AS x FROM self").schema == {"x": dtype}
            assert df.select(x=pl.sql_expr(e)).schema == {"x": dtype}

    # Each field of a struct on its own
    query = """
        SELECT {'a': ts, 'b': ts} AS x FROM self
        UNION ALL
        SELECT {'a': ts, 'b': ts2} FROM self
    """
    assert df.sql(query).schema == {"x": pl.Struct({"a": SYDNEY, "b": UTC})}

    hour = pl.sql_expr(f"EXTRACT(HOUR FROM COALESCE(ts, {sydney}))")
    assert df.select(hour).to_series()[0] == 11


def test_mixed_time_zones_and_units() -> None:
    df = pl.DataFrame({"a": [datetime(2020, 1, 1)]}).select(
        pl.col("a").cast(pl.Datetime("ms")),
        b=pl.col("a").cast(pl.Datetime("ns", "UTC")),
    )
    result = df.sql(
        "SELECT a = b AS eq, a - b AS diff, COALESCE(a, b) AS c FROM self WHERE a IN (b)"
    )
    assert result.rows()[0][:2] == (True, timedelta(0))
    assert result.schema["c"].time_zone == "UTC"  # type: ignore[attr-defined]
    ctx = pl.SQLContext(l=df.select("a"), r=df.select("b"))
    for join in ("JOIN r ON a = b", "ASOF JOIN r MATCH_CONDITION (a >= b)"):
        assert ctx.execute(f"SELECT b FROM l {join}", eager=True).height == 1


def test_time_zone_with_daylight_saving() -> None:
    # The hour from 01:00 UTC repeats in Amsterdam
    ts = [datetime(2020, 10, 25, 0, 30), datetime(2020, 10, 25, 1, 30)]
    df = pl.DataFrame({"ts": ts}).with_columns(
        ams=pl.col("ts").cast(pl.Datetime("us", "Europe/Amsterdam"))
    )
    assert df.sql("SELECT ts = ams AS x FROM self")["x"].to_list() == [True, True]
    assert df.sql("SELECT a.ts FROM self a JOIN self b ON a.ts = b.ams").height == 2


def test_constant_takes_time_zone_of_column(t: pl.DataFrame) -> None:
    # A filter on a cast of the column could not use its statistics.
    lf = pl.SQLContext(t=t.lazy()).execute(
        f"SELECT id FROM t WHERE ts > {UTC_LITERAL} - INTERVAL '1 day' AND ts IN ({UTC_LITERAL})"
    )
    assert 'col("ts").cast' not in lf.explain()
    assert lf.collect().rows() == [(2,)]


def test_sql_expr_without_timestamps_is_unchanged() -> None:
    a, b = pl.col("a"), pl.col("b")
    for expr, expected in {
        "a > 1": a > 1,
        "a = 'x'": a == pl.lit("x"),
        "a - 1": a - 1,
        "COALESCE(a, b, 0)": pl.coalesce(a, b, pl.lit(0, dtype=None)),
    }.items():
        assert str(pl.sql_expr(expr)) == str(expected)


def test_expression_api_does_not_mix_time_zones(t: pl.DataFrame) -> None:
    df = in_zone(t, "ts2", UTC)
    with pytest.raises(SchemaError):
        df.select(pl.col("ts") > pl.col("ts2"))


def test_literals_of_mixed_time_zones() -> None:
    values = "(TIMESTAMP '2020-01-01'), (TIMESTAMPTZ '2020-01-02'), (NULL)"
    expected = pl.Series([datetime(2020, 1, 1), datetime(2020, 1, 2), None], dtype=UTC)
    assert pl.sql(f"VALUES {values}", eager=True).to_series().equals(expected)

    # A string without a type of its own is read in the time zone of the result.
    sydney = "CAST('2020-01-02 11:00' AS DATETIME64(6, 'Australia/Sydney'))"
    array = f"ARRAY[TIMESTAMP '2020-01-01', {sydney}, NULL]"
    assert pl.sql(f"SELECT {array}", eager=True).to_series()[0].equals(expected)
    array = f"ARRAY[{sydney}, '2020-01-02 11:00']"
    result = pl.sql(f"SELECT {array}", eager=True).to_series()[0]
    assert result.dtype == SYDNEY
    assert result.n_unique() == 1

    # The finest time unit is kept, also in nested arrays.
    ms, us = "'2020-01-01'::TIMESTAMP(3)", "TIMESTAMPTZ '2020-01-01 00:00:00.000001'"
    result = pl.sql(f"VALUES ({ms}), ({us})", eager=True).to_series()
    assert result.n_unique() == 2
    result = pl.sql(f"SELECT ARRAY[ARRAY[{ms}], ARRAY[{us}]]", eager=True).to_series()
    assert result.explode().explode().n_unique() == 2
    result = pl.sql(f"SELECT ARRAY[0::TIMESTAMP(3), {us}]", eager=True).to_series()
    assert result.explode().n_unique() == 2
    result = pl.sql(
        "SELECT ARRAY['a'::VARCHAR, 0::TIMESTAMP, 0::TIMESTAMPTZ]", eager=True
    )
    assert result.to_series().dtype == pl.List(pl.String)


def test_in_list_of_mixed_time_zones_reads_strings_as_column(t: pl.DataFrame) -> None:
    df = in_zone(t, "ts", SYDNEY)
    values = "TIMESTAMP '2020-03-01', TIMESTAMPTZ '2020-03-02'"
    result = df.sql(f"SELECT id FROM self WHERE ts IN ({values}, '2020-01-01 11:00')")
    assert result.rows() == [(1,)]
    # A match would need the second value in milliseconds.
    for null in ("NULL::TIMESTAMP(3)", "0::TIMESTAMP, NULL::TIMESTAMPTZ(3)"):
        values = f"{null}, TIMESTAMPTZ '2020-01-01 00:00:00.000001'"
        result = df.sql(f"SELECT ts IN ({values}) FROM self")
        assert result.to_series().null_count() == 4


def test_mixed_time_zones_with_text(t: pl.DataFrame) -> None:
    df = in_zone(t, "ts2", UTC).with_columns(text=pl.lit("a"))
    for query in (
        "SELECT COALESCE(text, ts, ts2) AS v FROM self",
        "SELECT COALESCE(ts, ts2, text) AS v FROM self",
        "SELECT v FROM self UNPIVOT (v FOR k IN (ts, ts2, text)) WHERE k = 'text'",
    ):
        result = df.sql(query)
        assert result.schema == {"v": pl.String}, query
        assert result["v"].count() == 4, query

    query = "SELECT COALESCE(MAP {'x': ts}, MAP {'x': ts2}, MAP {'x': 'a'}) FROM self"
    assert df.sql(query).to_series().dtype == pl.Map(pl.String, pl.String)


def test_string_with_offset_and_unknown_type(t: pl.DataFrame) -> None:
    # The type of `ts2` decides whether the offset counts.
    df = in_zone(t, "ts2", UTC)
    query = "LEAST(ts2, '2000-01-01 01:00:00+01:00', TIMESTAMP '2020-01-01')"
    for data in (t, df):
        expected = data.sql(f"SELECT {query} AS x FROM self")
        assert_frame_equal(data.select(x=pl.sql_expr(query)), expected)

    # A string next to timestamps that are known to differ is a timestamp in UTC.
    ts2 = "CAST(ts2 AS TIMESTAMP)"
    for query in (
        f"LEAST(ts, {ts2}, {UTC_LITERAL}, '2030-01-01')",
        f"CASE WHEN id > 0 THEN {ts2} WHEN id > 1 THEN {UTC_LITERAL} ELSE '2030-01-01' END",
    ):
        assert df.select(pl.sql_expr(query)).to_series().dtype == UTC

    # The type of the sum is unknown, but not that it is in UTC.
    expr = pl.sql_expr(f"COALESCE(ts2, {UTC_LITERAL} + d, '2020-01-01T00:00:00Z')")
    durations = df.with_columns(d=pl.duration(days=1))
    assert durations.select(expr).to_series().dtype == UTC
    query = f"LEAST({ts2}, {UTC_LITERAL} + d, '2000-01-01 04:00:00+02:00')"
    result = durations.select(pl.sql_expr(query).dt.hour()).to_series()
    assert result.to_list() == [2] * df.height

    # With a known UTC timestamp the result is in UTC.
    expr = pl.sql_expr(f"LEAST(ts2, '2020-01-01T02:00:00+01:00', {UTC_LITERAL})")
    assert df.select(expr.dt.hour()).to_series()[0] == 1


@pytest.mark.parametrize(
    "query",
    [
        # The difference is a duration, so the sum has the time zone of `ts`.
        f"COALESCE(naive, ts + ({UTC_LITERAL} - ts), {{}})",
        f"COALESCE(naive, ts - ({UTC_LITERAL} - ts), {{}})",
        f"CASE WHEN id < 0 THEN naive WHEN id < 1 THEN {UTC_LITERAL} - d ELSE {{}} END",
        f"IF(id < 0, ts + ({UTC_LITERAL} - ts), {{}})",
        "GREATEST(naive, ts, ns, {})",
        f"COALESCE(NULLIF({UTC_LITERAL} - d, {{}}), ts)",
        f"NULLIF({{}}, ts + ({UTC_LITERAL} - ts))",
        "COALESCE(naive, text, {})",
        f"COALESCE(COALESCE(ts, {UTC_LITERAL} - d, {{}}), {{}})",
    ],
)
@pytest.mark.parametrize("zone", [NAIVE, UTC, SYDNEY])
@pytest.mark.parametrize("value", [None, datetime(2020, 1, 2)])
def test_string_next_to_unknown_types_as_known(
    query: str, zone: pl.Datetime, value: datetime | None
) -> None:
    df = (
        pl.DataFrame(
            {
                "id": [1],
                "naive": [None],
                "ts": [value],
                "ns": [None],
                "d": [timedelta(1)],
            },
            schema_overrides={
                "naive": NAIVE,
                "ts": NAIVE,
                "ns": pl.Datetime("ns"),
            },
        )
        .cast({"ts": zone})
        .with_columns(text=pl.lit(None, pl.String))
    )
    for text in ("2020-01-02 11:00:00+03:00", "2020-01-02 11:00:00", "2020-01-02"):
        # `naive` is the only column of a known type.
        q = query.replace("naive", "CAST(naive AS TIMESTAMP)").format(
            *[f"'{text}'"] * 2
        )
        expected = df.sql(f"SELECT {q} AS x FROM self")
        assert_frame_equal(df.select(x=pl.sql_expr(q)), expected)


def test_string_next_to_unknown_types_per_column() -> None:
    df = pl.DataFrame(
        {"ts_a": [None], "ts_b": [None], "backup": [None]},
        schema={"ts_a": NAIVE, "ts_b": UTC, "backup": NAIVE},
    )
    expr = pl.sql_expr(
        "CASE WHEN FALSE THEN COLUMNS('^ts_') WHEN FALSE THEN CAST(backup AS TIMESTAMP) "
        "ELSE '2024-01-01 03:00:00+02:00' END"
    )
    result = df.select(expr.name.keep())
    assert result.schema == {"ts_a": NAIVE, "ts_b": UTC}
    assert [s.dt.hour().item() for s in result] == [3, 1]


def test_string_next_to_text_of_unknown_type() -> None:
    df = pl.DataFrame(
        {"label": [None], "ms": [None], "us": [None]},
        schema={"label": pl.String, "ms": pl.Datetime("ms"), "us": NAIVE},
    )
    text = "2024-01-01 03:04:05.123456"
    query = f"COALESCE(label, ms, CAST(us AS TIMESTAMP), '{text}')"
    assert df.select(pl.sql_expr(query)).item() == text


@pytest.mark.parametrize(
    "query",
    [
        "MIN(COALESCE(a, b, {}))",
        "COALESCE(a, {})",
        "COALESCE(a, i, {})",
        "COALESCE(a, CAST(d AS DATE), {})",
        "LEAST({}, a)",
        "IF(id = 1, a, {})",
        "CASE WHEN id = 1 THEN a WHEN id = 2 THEN {} END",
        "NULLIF(a, {})",
        "NULLIF({}, a)",
        "COALESCE(a, {}) >= {}",
        "{} < COALESCE(a, {})",
        "COALESCE(a, {}) BETWEEN {} AND {}",
        "COALESCE(a, {}) IN ({}, NULL)",
        "COALESCE(a, {}) NOT IN ({})",
        "COALESCE(a, {}) IS DISTINCT FROM {}",
        "CASE COALESCE(a, {}) WHEN {} THEN 1 ELSE 0 END",
        "a > {}",
        "a IN ({})",
        "a - {}",
    ],
)
@pytest.mark.parametrize(
    ("dtypes", "value"),
    [
        ((NAIVE, NAIVE), datetime(2020, 1, 2, 9)),
        ((NAIVE, UTC), datetime(2020, 1, 2, 9)),
        ((SYDNEY, UTC), datetime(2020, 1, 2, 9)),
        ((pl.Date, pl.Date), date(2020, 1, 2)),
        ((pl.Date, UTC), date(2020, 1, 2)),
        ((pl.Time, pl.Time), time(9)),
        ((pl.String, pl.String), "2020-01-02 09:00:00"),
        ((pl.Int64, NAIVE), 7),
    ],
)
def test_string_next_to_only_unknown_types(
    query: str, dtypes: tuple[PolarsDataType, PolarsDataType], value: object
) -> None:
    df = pl.DataFrame({"id": [1, 2]}).with_columns(
        a=pl.Series([value, None]).cast(dtypes[0]),
        b=pl.lit(None, dtypes[1]),
        d=pl.lit(None, pl.Date),
        i=pl.lit(None, pl.Int64),
    )
    for text in (
        "2020-01-02 11:00:00+03:00",
        "2020-01-02 09:00",
        "2020-01-02",
        "09:00:00",
        "x",
    ):
        q = query.replace("{}", f"'{text}'")
        try:
            expected = df.sql(f"SELECT {q} AS x FROM self")
        except pl.exceptions.PolarsError:
            with pytest.raises(pl.exceptions.PolarsError):
                df.select(x=pl.sql_expr(q))
        else:
            assert_frame_equal(df.select(x=pl.sql_expr(q)), expected)


@pytest.mark.parametrize("zone", [None, "UTC", "Australia/Sydney"])
@pytest.mark.parametrize("unit", ["ms", "us", "ns"])
def test_string_layouts_next_to_unknown_type(zone: str | None, unit: TimeUnit) -> None:
    df = pl.DataFrame({"a": [None]}, schema={"a": pl.Datetime(unit, zone)})
    texts = [
        f"{date}{time}{offset}"
        for date in ("2020-01-02", "1969-12-31", "2020-04-05")
        for time in ("T11:00", " 02:30:15", " 23:59:59.123456789")
        for offset in ("", "Z", "+03", "-0330", "+05:45")
    ]
    exprs = ", ".join(f"COALESCE(a, '{text}') AS \"{text}\"" for text in texts)
    expected = df.sql(f"SELECT {exprs} FROM self")
    result = df.select(
        pl.sql_expr(f"COALESCE(a, '{text}')").alias(text) for text in texts
    )
    assert_frame_equal(result, expected)


def test_filter_with_string_and_unknown_type_reaches_scan() -> None:
    df = pl.DataFrame({"ts": [datetime(2020, 1, 1)], "x": [1]})
    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)
    for query in (
        "ts > '2020-01-02'",
        "ts IN ('2020-01-02', '2020-01-03')",
        "ts BETWEEN '2020-01-02' AND '2020-01-03 10:00'",
    ):
        lf = pl.scan_parquet(f).filter(pl.sql_expr(query))
        expected = pl.scan_parquet(f).sql(f"SELECT * FROM self WHERE {query}")
        assert "SELECTION" in lf.explain()
        assert lf.explain() == expected.explain()


@pytest.mark.parametrize(
    "query", ["LAG({}, 1, '2020-01-01')", "LAG('2020-01-01', 1, {})"]
)
def test_lag_string_and_unknown_type(query: str) -> None:
    df = pl.DataFrame({"i": [1, 2], "ts": [datetime(2020, 1, 1), datetime(2020, 1, 2)]})
    query += " OVER (ORDER BY i)"
    expected = df.sql(f"SELECT {query.format('ts')} AS x FROM self")
    result = df.select(pl.sql_expr(query.format("COLUMNS('^ts$')")).alias("x"))
    assert_frame_equal(result, expected)


def test_string_out_of_range_of_unknown_type() -> None:
    df = pl.DataFrame({"ts": [None]}, schema={"ts": pl.Datetime("ns")})
    for zone, text in (
        (None, "9999-12-31"),
        # only out of range in UTC
        ("America/New_York", "2262-04-11 23:47:16.854775807"),
    ):
        result = df.cast(pl.Datetime("ns", zone)).select(
            pl.sql_expr(f"COALESCE(ts, '{text}')")
        )
        assert result.item() == text
    with pytest.raises(pl.exceptions.InvalidOperationError):
        df.select(pl.sql_expr("ts IN ('2020-01-01', ' 9999-12-31', 'x')"))

    # just in range
    df = df.cast(pl.Datetime("ns", "UTC"))
    for text in ("1677-09-22", "2262-04-11 23:47:16", "2262-04-12 00:00:00+01:00"):
        query = f"COALESCE(ts, '{text}')"
        expected = df.sql(f"SELECT {query} AS x FROM self")
        assert_frame_equal(df.select(x=pl.sql_expr(query)), expected)


def test_invalid_date_next_to_unknown_type() -> None:
    df = pl.DataFrame({"i": [1, 2], "ts": [datetime(2020, 1, 1), None]})
    with pytest.raises(pl.exceptions.ComputeError):
        df.select(pl.sql_expr("COALESCE(ts, '2020-02-30')"))
    for query in (
        "CASE i WHEN 1 THEN '2020-02-30' WHEN 3 THEN 'unknown' ELSE ts END",
        "IF(FALSE, '2020-02-30', ts)",
    ):
        expected = df.sql(f"SELECT {query} AS x FROM self")
        assert_frame_equal(df.select(x=pl.sql_expr(query)), expected)


@pytest.mark.parametrize(
    "text",
    [
        *["2020-02-01T00:00:00z", "2020-02-01 00:00:00 +00:00", "2020-02-01T000000Z"],
        *["2020/2/1", "2020-02-01T0000", " 2020-02-01"],
        *["2020-02-01 00:00:00+001234567890123456", "2020-02-01 00:00:00+00:60"],
        *["2020-02-01 00:00:00+24", "2020-02-01 00:00:00+0", "2020-02-01 00:00:00+01:"],
        *["2020-02-01 00:00:00+01:00+02:00", "2020-02-01 00:00:00Z01:00", "x"],
    ],
)
@pytest.mark.parametrize("dtype", [pl.Date, NAIVE, UTC, pl.Datetime("ns", "UTC")])
def test_in_list_layouts_next_to_unknown_type(text: str, dtype: PolarsDataType) -> None:
    df = pl.DataFrame({"a": [datetime(2020, 2, 1), None]}).cast(dtype)
    for query in (
        f"a IN ('{text}')",
        f"COALESCE(a, '2020-01-01') IN ('2020-01-01', '{text}')",
    ):
        try:
            expected = df.sql(f"SELECT {query} AS x FROM self")
        except pl.exceptions.PolarsError:
            with pytest.raises(pl.exceptions.PolarsError):
                df.select(x=pl.sql_expr(query))
        else:
            assert_frame_equal(df.select(x=pl.sql_expr(query)), expected)


def test_nullif_string_next_to_categorical_of_unknown_type() -> None:
    df = pl.DataFrame({"a": ["a"]}, schema={"a": pl.Enum(["a"])})
    result = df.select(pl.sql_expr("NULLIF('2020-01-02', a)")).to_series()
    assert result.dtype == pl.String
    assert result.to_list() == ["2020-01-02"]


def test_strings_in_list_next_to_unknown_type() -> None:
    df = pl.DataFrame({"ts": [datetime(2020, 1, 2, 8), datetime(2020, 1, 3), None]})
    df = in_zone(df, "ts", UTC)
    # The strings have different layouts.
    expr = pl.sql_expr("ts IN ('2020-01-02 11:00:00+03:00', '2020-01-03')")
    assert df.select(expr).to_series().to_list() == [True, True, None]
    expr = pl.sql_expr("ts IN ('2020-01-02', '2020/01/03', '2020-01-03T000000Z')")
    assert df.select(expr).to_series().to_list() == [False, True, None]
    expr = pl.sql_expr("ts = ANY(ARRAY['2020-01-03', '2020-01-04 01:00'])")
    assert df.select(expr).to_series().to_list() == [False, True, None]

    df = pl.DataFrame({"t": [time(9), time(10, 0, 1), None]})
    expr = pl.sql_expr("t IN ('09:00', '10:00:01')")
    assert df.select(expr).to_series().to_list() == [True, True, None]


def test_string_with_other_digits_next_to_unknown_type() -> None:
    # Full-width digits are no timestamp.
    df = pl.DataFrame({"a": [None], "b": [None]}, schema={"a": NAIVE, "b": NAIVE})
    text = "\uff12\uff10\uff12\uff14-01-01"
    expr = pl.sql_expr(f"COALESCE(a, CAST(b AS TIMESTAMP), '{text}')")
    assert df.select(expr).item() == text


def test_nested_strings_next_to_unknown_types() -> None:
    query = f"{UTC_LITERAL} - d"
    for _ in range(24):
        query = f"IF(id = 1, {query}, '2020-01-01')"
    df = pl.DataFrame({"id": [1], "d": [timedelta(hours=1)]})
    assert df.select(pl.sql_expr(query)).item().hour == 0


def test_nested_map_keys_of_different_time_zones() -> None:
    maps = [f"MAP {{{LITERAL}: 1}}", f"MAP {{{UTC_LITERAL}: 1}}"]
    key = datetime(2020, 1, 2, 1, tzinfo=ZoneInfo("UTC"))
    map_dtype = pl.Map(UTC, pl.Int32)
    for wrap, dtype in (
        ("{{'m': {}}}", pl.Struct({"m": map_dtype})),
        ("{{'s': {{'m': {}}}}}", pl.Struct({"s": pl.Struct({"m": map_dtype})})),
        ("MAP {{'k': {}}}", pl.Map(pl.String, map_dtype)),
    ):
        a, b = (wrap.format(m) for m in maps)
        for query in (
            f"SELECT {a} AS x UNION ALL SELECT {b}",
            f"SELECT CASE WHEN i = 1 THEN {a} ELSE {b} END AS x FROM (VALUES (1), (2)) v(i)",
            f"SELECT COALESCE({a}, {b}) AS x UNION ALL SELECT {b}",
        ):
            res = pl.sql(query, eager=True)
            assert res.schema == {"x": dtype}, query
            assert res["x"][0] == res["x"][1], query
    lists = " UNION ALL ".join(
        f"SELECT ARRAY_AGG(m) AS x FROM (SELECT {m} AS m)" for m in maps
    )
    res = pl.sql(lists, eager=True)
    assert res.schema == {"x": pl.List(map_dtype)}
    assert res["x"].to_list() == [[{key: 1}]] * 2


def test_array_contains_unknown_types() -> None:
    null = pl.List(pl.Null)
    df = pl.DataFrame(
        {"xs": [[], [None]], "y": [[None], [None]]},
        schema={"xs": pl.List(null), "y": null},
    )
    query = "ARRAY_CONTAINS(xs, y)"
    expected = df.sql(f"SELECT {query} FROM self")
    assert_frame_equal(df.select(pl.sql_expr(query)), expected)


@pytest.mark.parametrize(
    "query",
    [
        "SELECT a.ts FROM t a ASOF JOIN u b MATCH_CONDITION (a.ts >= b.ts)",
        "SELECT a.ts FROM u b JOIN t a ON a.ts = b.ts",
        "SELECT ts FROM t NATURAL JOIN u",
        "SELECT ts FROM u RIGHT JOIN t USING (ts)",
        "SELECT ts FROM t INTERSECT SELECT ts FROM u",
        "SELECT ts FROM t EXCEPT SELECT ts + INTERVAL '1 day' FROM u WHERE ts > '2020-01-02'",
        "SELECT ts FROM t WHERE ts IN (SELECT ts FROM u)",
        f"SELECT ts FROM t WHERE ts <= COALESCE(ts, {UTC_LITERAL})",
    ],
)
def test_filter_reaches_timestamps_without_time_zone(
    query: str, tmp_path: Path
) -> None:
    # The other side of a comparison is cast, so a filter on `t.ts` reaches the scan.
    path = tmp_path / "t.parquet"
    df = pl.DataFrame({"ts": [datetime(2020, 1, i) for i in (1, 2, 3)]})
    df.write_parquet(path)
    ctx = pl.SQLContext(t=pl.scan_parquet(path), u=df.lazy().cast(UTC))
    result = ctx.execute(f"SELECT * FROM ({query}) WHERE ts >= {LITERAL} ORDER BY ts")
    selection = result.explain().partition("SELECTION: ")[2].partition("\n")[0]
    assert 'col("ts") >= 2020-01-02 01:00:00' in selection
    assert_frame_equal(result.collect(), df[2:])


def test_text_with_utc_offset_as_timestamp(t: pl.DataFrame) -> None:
    df = in_zone(t, "ts", UTC)
    query = "SELECT id FROM self WHERE CAST(CAST(ts AS VARCHAR) AS TIMESTAMP) = ts"
    assert df.sql(query)["id"].to_list() == [1, 2, 4]

    for parse in (
        "CAST({} AS TIMESTAMP)",
        "CAST({} AS TIMESTAMPTZ)",
        "TIMESTAMP({})",
        "TO_TIMESTAMP({})",
    ):
        value = parse.format(f"COALESCE(x, {UTC_LITERAL})")
        df = pl.sql(
            f"SELECT EXTRACT(HOUR FROM {value}) AS h "
            "FROM (VALUES ('2020-01-01 10:00:00'), (NULL)) v(x)",
            eager=True,
        )
        assert df["h"].to_list() == [10, 1]

    # Values with and without an offset in one column.
    text = pl.DataFrame({"x": ["2020-01-01 10:00:00", "2020-01-01 11:00:00+00:00"]})
    for dtype in ("TIMESTAMP", "TIMESTAMPTZ"):
        df = text.sql(f"SELECT EXTRACT(HOUR FROM TRY_CAST(x AS {dtype})) h FROM self")
        assert df["h"].to_list() == [10, 11]


@pytest.mark.parametrize("how", ["INNER", "LEFT", "RIGHT", "FULL"])
@pytest.mark.parametrize(("left", "right"), [(SYDNEY, UTC), (UTC, NAIVE), (NAIVE, UTC)])
def test_natural_join_time_zone_as_using(
    how: str, left: pl.Datetime, right: pl.Datetime
) -> None:
    ts = pl.Series("ts", [datetime(2020, 1, 1), datetime(2020, 1, 2)]).to_frame()
    ctx = pl.SQLContext(
        l=in_zone(ts, "ts", left), r=in_zone(ts[1:], "ts", right), eager=True
    )
    natural = ctx.execute(f"SELECT ts FROM l NATURAL {how} JOIN r ORDER BY ts")
    using = ctx.execute(f"SELECT ts FROM l {how} JOIN r USING (ts) ORDER BY ts")
    assert_frame_equal(natural, using)
    expected = {"FULL": UTC, "RIGHT": right}.get(how, left)
    assert natural.schema == {"ts": expected}


@pytest.mark.parametrize("unit", ["ms", "ns"])
def test_right_join_using_other_unit_and_time_zone(unit: str) -> None:
    ts = pl.DataFrame({"ts": [datetime(2020, 1, 1)]})
    ctx = pl.SQLContext(
        l=ts.cast(pl.Datetime(unit)),  # type: ignore[arg-type]
        r=in_zone(ts, "ts", UTC),
        eager=True,
    )
    res = ctx.execute("SELECT ts FROM l RIGHT JOIN r USING (ts)")
    assert_frame_equal(res, in_zone(ts, "ts", UTC).cast(res.schema))
    assert res.schema["ts"].time_zone == "UTC"  # type: ignore[attr-defined]


def test_write_map_with_keys_of_other_time_zone() -> None:
    with pl.SQLContext() as ctx:
        ctx.execute("CREATE TABLE s (m MAP(TIMESTAMP, INT))")
        ctx.execute(f"INSERT INTO s SELECT MAP {{{UTC_LITERAL}: 1}}")
        ctx.execute(f"UPDATE s SET m = MAP {{{UTC_LITERAL}: 2}}")
        res = ctx.execute(f"SELECT m[{LITERAL}] AS x FROM s", eager=True)
        assert res.rows() == [(2,)]

        ctx.execute("CREATE TABLE n (s STRUCT<m MAP(TIMESTAMP, INT)>)")
        ctx.execute(f"INSERT INTO n SELECT {{'m': MAP {{{UTC_LITERAL}: 3}}}}")
        res = ctx.execute("SELECT s FROM n", eager=True)
        assert res["s"].to_list() == [{"m": {datetime(2020, 1, 2, 1): 3}}]
