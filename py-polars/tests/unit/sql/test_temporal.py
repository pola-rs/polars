from __future__ import annotations

import time as time_module
from datetime import UTC, date, datetime, time, timedelta
from typing import Any, Literal

import pytest

import polars as pl
from polars.exceptions import (
    ComputeError,
    InvalidOperationError,
    SQLInterfaceError,
    SQLSyntaxError,
)
from polars.testing import assert_frame_equal, assert_series_equal
from tests.unit.sql import assert_sql_matches


def test_make_date() -> None:
    df = pl.DataFrame(
        {
            "y": [2024, None, 2023, -44, 0, 2024, 2024],
            "m": pl.Series([2, 1, 2, 3, 1, 1, 1], dtype=pl.UInt8),
            "d": pl.Series([29, 1, 28, 15, 1, 1, 1], dtype=pl.Int16),
            "f": [1.0, 1.0, 1.0, 1.0, 1.0, 2.7, 1.0],
            "big": [1, 1, 1, 1, 1, 1, 300],
        }
    )
    ctx = pl.SQLContext(df=df)
    # MAKE_DATE is `pl.date`
    res = ctx.execute(
        """
        SELECT
          MAKE_DATE(y, m, d) AS a,
          MAKE_DATE(y, f, d) AS b,
          MAKE_DATE(y, m, big) AS c,
          MAKE_DATE(2024, 2, 29) AS lit,
          MAKE_DATE('2024', '1', '2') AS s,
          MAKE_DATE(NULL, 1, 1) AS n
        FROM df
        """,
        eager=True,
    )
    expected = df.select(
        a=pl.date("y", "m", "d"),
        b=pl.date("y", "f", "d"),
        c=pl.date("y", "m", "big"),
        lit=pl.date(2024, 2, 29),
        s=pl.date(pl.lit("2024"), pl.lit("1"), pl.lit("2")),
        n=pl.date(pl.lit(None), 1, 1),
    )
    assert_frame_equal(res, expected)
    assert res["a"].cast(pl.Int32).to_list() == [
        19782,
        None,
        19416,
        -735525,
        -719528,
        19723,
        19723,
    ]

    for args in ("2023, 2, 29", "2024, 13, 1", "2024, 0, 1", "y, m, d + 1"):
        with pytest.raises(ComputeError, match="Invalid date components"):
            ctx.execute(f"SELECT MAKE_DATE({args}) FROM df WHERE y = 2023", eager=True)
    with pytest.raises(SQLSyntaxError, match="MAKE_DATE expects 3 arguments"):
        ctx.execute("SELECT MAKE_DATE(2024, 1) FROM df", eager=True)


def test_date_func() -> None:
    df = pl.DataFrame(
        {
            "date": [
                date(2021, 3, 15),
                date(2021, 3, 28),
                date(2021, 4, 4),
            ],
            "version": ["0.0.1", "0.7.3", "0.7.4"],
        }
    )
    with pl.SQLContext(df=df, eager=True) as ctx:
        result = ctx.execute("SELECT date < DATE('2021-03-20') FROM df")

    expected = pl.DataFrame({"date": [True, False, False]})
    assert_frame_equal(result, expected)

    df = pl.DataFrame({"a": ["2021-03-20", None], "b": ["2021-03-21", "2021-03-22"]})
    result = df.select(pl.sql_expr("DATE(*)"))
    assert result.rows() == [
        (date(2021, 3, 20), date(2021, 3, 21)),
        (None, date(2021, 3, 22)),
    ]

    result = pl.select(pl.sql_expr("CAST(DATE('2023-03', '%Y-%m') as STRING)"))
    expected = pl.DataFrame({"literal": ["2023-03-01"]})
    assert_frame_equal(result, expected)

    with pytest.raises(
        SQLSyntaxError,
        match=r"DATE expects 1-2 arguments \(found 0\)",
    ):
        df.sql("SELECT DATE() FROM self")

    with pytest.raises(InvalidOperationError):
        df.sql("SELECT DATE('2077-07-07','not_a_valid_strftime_format') FROM self")


@pytest.mark.parametrize("time_unit", ["ms", "us", "ns"])
def test_datetime_to_time(time_unit: Literal["ns", "us", "ms"]) -> None:
    s = pl.Series(
        name="dtm",
        values=[
            datetime(2099, 12, 31, 23, 59, 59),
            datetime(1999, 12, 31, 12, 30, 30),
            datetime(1969, 12, 31, 1, 1, 1),
            datetime(1899, 12, 31, 0, 0, 0),
        ],
        dtype=pl.Datetime(time_unit),
    )
    df = s.to_frame()
    lf = df.lazy()

    select = "SELECT dtm::time AS tm"
    for res in (
        pl.sql(f"{select} FROM df").collect(),
        pl.sql(f"{select} FROM s").collect(),
        lf.sql(f"{select} FROM self").collect(),
        df.sql(f"{select} FROM self"),
        s.sql(f"{select} FROM self"),
    ):
        assert isinstance(res, pl.DataFrame)
        assert res["tm"].to_list() == [
            time(23, 59, 59),
            time(12, 30, 30),
            time(1, 1, 1),
            time(0, 0, 0),
        ]


@pytest.mark.parametrize(
    ("parts", "dtype", "expected"),
    [
        (["decade", "decades"], pl.Int64, [202, 202, 200]),
        (["isoyear"], pl.Int64, [2024, 2020, 2005]),
        (["year", "y"], pl.Int64, [2024, 2020, 2006]),
        (["quarter"], pl.Int64, [1, 4, 1]),
        (["month", "months", "mon", "mons"], pl.Int64, [1, 12, 1]),
        (["week", "weeks"], pl.Int64, [1, 53, 52]),
        (["doy"], pl.Int64, [7, 365, 1]),
        (["isodow"], pl.Int64, [7, 3, 7]),
        (["dow"], pl.Int64, [0, 3, 0]),
        (["day", "days", "d"], pl.Int64, [7, 30, 1]),
        (["hour", "hours", "h"], pl.Int64, [1, 10, 23]),
        (["minute", "min", "mins", "m"], pl.Int64, [2, 30, 59]),
        (["second", "seconds", "secs", "sec"], pl.Int64, [3, 45, 59]),
        (
            ["millisecond", "milliseconds", "ms"],
            pl.Float64,
            [3123.456, 45987.654, 59555.555],
        ),
        (
            ["microsecond", "microseconds", "us"],
            pl.Float64,
            [3123456.0, 45987654.0, 59555555.0],
        ),
        (
            ["nanosecond", "nanoseconds", "ns"],
            pl.Float64,
            [3123456000.0, 45987654000.0, 59555555000.0],
        ),
        (
            ["time"],
            pl.Time,
            [time(1, 2, 3, 123456), time(10, 30, 45, 987654), time(23, 59, 59, 555555)],
        ),
        (
            ["epoch"],
            pl.Float64,
            [1704589323.123456, 1609324245.987654, 1136159999.555555],
        ),
    ],
)
def test_extract(parts: list[str], dtype: pl.DataType, expected: list[Any]) -> None:
    df = pl.DataFrame(
        {
            "dt": [
                # note: these values test several edge-cases, such as isoyear,
                # the mon/sun wrapping of dow vs isodow, epoch rounding, etc,
                # and the results have been validated against postgresql.
                datetime(2024, 1, 7, 1, 2, 3, 123456),
                datetime(2020, 12, 30, 10, 30, 45, 987654),
                datetime(2006, 1, 1, 23, 59, 59, 555555),
            ],
        }
    )
    with pl.SQLContext(frame_data=df, eager=True) as ctx:
        for part in parts:
            for fn in (
                f"EXTRACT({part} FROM dt)",
                f"DATE_PART('{part}',dt)",
            ):
                res = ctx.execute(f"SELECT {fn} AS {part} FROM frame_data").to_series()
                assert res.dtype == dtype
                assert res.to_list() == expected


def test_extract_arithmetic() -> None:
    df = pl.DataFrame({"dt": [datetime(2024, 12, 31, 23, 59, 58), None]})
    assert_sql_matches(
        df,
        query="""
            SELECT
              EXTRACT(MONTH FROM dt) * 100 AS month,
              EXTRACT(DAY FROM dt) * EXTRACT(MONTH FROM dt) AS day_month,
              EXTRACT(HOUR FROM dt) * 3600 AS hour,
              EXTRACT(MINUTE FROM dt) * 60 AS minute,
              EXTRACT(SECOND FROM dt) * 60 AS second,
              EXTRACT(DOY FROM dt) * 1000 AS doy,
              EXTRACT(DOW FROM dt) - 10 AS dow,
              EXTRACT(YEAR FROM dt) * 1000000 AS year
            FROM self
        """,
        compare_with="duckdb",
        check_dtypes=True,
        expected={
            "month": [1200, None],
            "day_month": [372, None],
            "hour": [82800, None],
            "minute": [3540, None],
            "second": [3480, None],
            "doy": [366000, None],
            "dow": [-8, None],
            "year": [2024000000, None],
        },
    )


def test_extract_year_filter_uses_dates() -> None:
    lf = pl.LazyFrame({"d": [date(2019, 12, 31), date(2020, 1, 1)]})
    q = pl.SQLContext(frame=lf).execute(
        "SELECT d FROM frame WHERE EXTRACT(YEAR FROM d) = 2020"
    )
    assert "year" not in q.explain()
    assert q.collect()["d"].to_list() == [date(2020, 1, 1)]


def test_extract_errors() -> None:
    df = pl.DataFrame({"dt": [datetime(2024, 1, 7, 1, 2, 3, 123456)]})

    with pl.SQLContext(frame_data=df, eager=True) as ctx:
        for part in ("femtosecond", "stroopwafel"):
            with pytest.raises(
                SQLSyntaxError,
                match=f"EXTRACT/DATE_PART does not support '{part}' part",
            ):
                ctx.execute(f"SELECT EXTRACT({part} FROM dt) FROM frame_data")

        with pytest.raises(
            SQLSyntaxError,
            match=r"EXTRACT/DATE_PART does not support 'week\(tuesday\)' part",
        ):
            ctx.execute("SELECT DATE_PART('week(tuesday)', dt) FROM frame_data")


@pytest.mark.parametrize(
    ("dt", "expected"),
    [
        (date(1, 1, 1), [1, 1]),
        (date(100, 1, 1), [1, 1]),
        (date(101, 1, 1), [1, 2]),
        (date(1000, 1, 1), [1, 10]),
        (date(1001, 1, 1), [2, 11]),
        (date(1899, 12, 31), [2, 19]),
        (date(1900, 12, 31), [2, 19]),
        (date(1901, 1, 1), [2, 20]),
        (date(2000, 12, 31), [2, 20]),
        (date(2001, 1, 1), [3, 21]),
        (date(5555, 5, 5), [6, 56]),
        (date(9999, 12, 31), [10, 100]),
    ],
)
def test_extract_century_millennium(dt: date, expected: list[int]) -> None:
    with pl.SQLContext(frame_data=pl.DataFrame({"dt": [dt]}), eager=True) as ctx:
        res = ctx.execute(
            """
            SELECT
              EXTRACT(MILLENNIUM FROM dt) AS c1,
              DATE_PART('century',dt) AS c2,
              EXTRACT(millennium FROM dt) AS c3,
              DATE_PART('CENTURY',dt) AS c4,
            FROM frame_data
            """
        )
        assert_frame_equal(
            left=res,
            right=pl.DataFrame(
                data=[expected + expected],
                schema=["c1", "c2", "c3", "c4"],
                orient="row",
            ).cast(pl.Int64),
        )


@pytest.mark.parametrize(
    ("constraint", "expected"),
    [
        ("dtm >= '2020-12-30T10:30:45.987'", [0, 2]),
        ("dtm::date > '2006-01-01'", [0, 2]),
        ("dtm > '2006-01-01'", [0, 1, 2]),  # << implies '2006-01-01 00:00:00'
        ("dtm <= '2006-01-01'", []),  # << implies '2006-01-01 00:00:00'
        ("dt != '1960-01-07'", [0, 1]),
        ("tm != '22:10:30'", [0, 2]),
        ("tm >= '11:00:00' AND tm < '22:00'", [0]),
        ("tm >= '11:00' AND tm < '22:00:00.000'", [0]),
        ("tm BETWEEN '12:00' AND '23:59:58'", [0, 1]),
        ("tm BETWEEN '12:00:00' AND '23:59:58'", [0, 1]),
        ("dt BETWEEN '2050-01-01' AND '2100-12-31'", [1]),
        ("dt::datetime = '1960-01-07'", [2]),
        ("dt::datetime = '1960-01-07 00:00'", [2]),
        ("dt::datetime = '1960-01-07 00:00:00'", [2]),
        ("dtm BETWEEN '2020-12-30 10:30:44' AND '2023-01-01 00:00'", [2]),
        ("dt IN (DATE '1960-01-07', DATE '2077-01-01' , DATE '2222-02-22')", [1, 2]),
        (
            "dtm = '2024-01-07 01:02:03.123456000' OR dtm = '2020-12-30 10:30:45.987654'",
            [0, 2],
        ),
        # string on the left
        ("'2020-12-30T10:30:45.987' <= dtm", [0, 2]),
        ("'2006-01-01' < dtm::date", [0, 2]),
        ("'2006-01-01' < dtm", [0, 1, 2]),
        ("'2006-01-01' >= dtm", []),
        ("'1960-01-07' <> dt", [0, 1]),
        ("'22:10:30' != tm", [0, 2]),
        ("'1960-01-07 00:00' = dt::datetime", [2]),
        ("'2021-01-01' BETWEEN dt AND dtm", [0]),
        ("'2021-01-01' NOT BETWEEN dt AND dtm", [1, 2]),
        ("'12:00' BETWEEN tm AND '23:00'", [2]),
        # string against an expression
        ("dt + INTERVAL '1 day' = '1960-01-08'", [2]),
        ("'2006-01-02 01:00' <= dtm + INTERVAL '1 hour'", [0, 2]),
        ("COALESCE(dt, dt) > '2050-01-01'", [1]),
    ],
)
def test_implicit_temporal_strings(constraint: str, expected: list[int]) -> None:
    df = pl.DataFrame(
        {
            "idx": [0, 1, 2],
            "dtm": [
                datetime(2024, 1, 7, 1, 2, 3, 123456),
                datetime(2006, 1, 1, 23, 59, 59, 555555),
                datetime(2020, 12, 30, 10, 30, 45, 987654),
            ],
            "dt": [
                date(2020, 12, 30),
                date(2077, 1, 1),
                date(1960, 1, 7),
            ],
            "tm": [
                time(17, 30, 45),
                time(22, 10, 30),
                time(10, 25, 15),
            ],
        }
    )
    res = df.sql(f"SELECT idx FROM self WHERE {constraint}")
    actual = sorted(res["idx"])
    assert actual == expected


@pytest.mark.parametrize(
    "dtval",
    [
        # none of these are valid dates
        "2020-12-30T10:30:45",
        "yyyy-mm-dd",
        "2222-22-22",
        "10:30:45",
        "foo",
    ],
)
def test_implicit_temporal_string_errors(dtval: str) -> None:
    df = pl.DataFrame({"dt": [date(2020, 12, 30)]})

    with pytest.raises(
        InvalidOperationError,
        match=r"(conversion.*failed)|(cannot compare.*string.*temporal)",
    ):
        df.sql(f"SELECT * FROM self WHERE dt = '{dtval}'")
    with pytest.raises(
        InvalidOperationError,
        match=r"(conversion.*failed)|(cannot compare.*string.*temporal)",
    ):
        df.sql(f"SELECT * FROM self WHERE '{dtval}' = dt")


def test_implicit_temporal_strings_without_schema() -> None:
    df = pl.DataFrame({"dtm": [datetime(2000, 1, 1, 12), datetime(2000, 1, 2, 12)]})
    res = df.select(
        a=pl.sql_expr("CAST(dtm AS DATE) = '2000-01-01'"),
        b=pl.sql_expr("'2000-01-01' < dtm::date"),
    )
    assert res.rows() == [(True, False), (False, True)]


def test_string_literal_minus_temporal() -> None:
    df = pl.DataFrame(
        {"dt": [date(2000, 1, 1), None], "dtm": [datetime(1999, 12, 31, 12), None]}
    )
    res = df.sql(
        "SELECT '2000-01-02' - dt AS a, '2000-01-01 00:00:00' - dtm AS b FROM self"
    )
    expected = pl.DataFrame(
        {"a": [timedelta(days=1), None], "b": [timedelta(hours=12), None]}
    )
    assert_frame_equal(res, expected)


def test_strftime() -> None:
    df = pl.DataFrame(
        {
            "dtm": [
                None,
                datetime(1980, 9, 30, 1, 25, 50),
                datetime(2077, 7, 17, 11, 30, 55),
            ],
            "dt": [date(1978, 7, 5), date(1969, 12, 31), date(2020, 4, 10)],
            "tm": [time(10, 10, 10), time(22, 33, 55), None],
        }
    )
    res = df.sql(
        """
        SELECT
          STRFTIME(dtm,'%m.%d.%Y/%T') AS s_dtm,
          STRFTIME(dt ,'%B %d, %Y') AS s_dt,
          STRFTIME(tm ,'%S.%M.%H') AS s_tm,
        FROM self
        """
    )
    assert res.to_dict(as_series=False) == {
        "s_dtm": [None, "09.30.1980/01:25:50", "07.17.2077/11:30:55"],
        "s_dt": ["July 05, 1978", "December 31, 1969", "April 10, 2020"],
        "s_tm": ["10.10.10", "55.33.22", None],
    }

    with pytest.raises(
        SQLSyntaxError,
        match=r"STRFTIME expects 2 arguments \(found 4\)",
    ):
        pl.sql_expr("STRFTIME(dtm,'%Y-%m-%d','[extra]','[param]')")


def test_strptime() -> None:
    df = pl.DataFrame(
        {
            "s_dtm": [None, "09.30.1980/01:25:50", "07.17.2077/11:30:55"],
            "s_dt": ["July 5, 1978", "December 31, 1969", "April 10, 2020"],
            "s_tm": ["10.10.10", "55.33.22", None],
        }
    )
    res = df.sql(
        """
        SELECT
          STRPTIME(s_dtm,'%m.%d.%Y/%T') AS dtm,
          STRPTIME(s_dt ,'%B %d, %Y')::date AS dt,
          STRPTIME(s_tm ,'%S.%M.%H')::time AS tm
        FROM self
        """
    )
    assert res.to_dict(as_series=False) == {
        "dtm": [
            None,
            datetime(1980, 9, 30, 1, 25, 50),
            datetime(2077, 7, 17, 11, 30, 55),
        ],
        "dt": [date(1978, 7, 5), date(1969, 12, 31), date(2020, 4, 10)],
        "tm": [time(10, 10, 10), time(22, 33, 55), None],
    }
    with pytest.raises(
        SQLSyntaxError,
        match=r"STRPTIME expects 2 arguments \(found 3\)",
    ):
        pl.sql_expr("STRPTIME(s,'%Y.%m.%d',false) AS dt")


def test_try_strptime() -> None:
    df = pl.DataFrame(
        {
            "s": ["2024-02-29", "2023-02-29", "garbage", None, "2024-01-02 extra"],
            "g": [1, 1, 2, 2, 2],
        }
    )
    ctx = pl.SQLContext(df=df)
    res = ctx.execute(
        """
        SELECT
          TRY_STRPTIME(s, '%Y-%m-%d') AS dt,
          TRY_STRPTIME(s, '%Y-%m-%d')::date AS d,
          TRY_STRPTIME('10:11:12', '%H:%M:%S')::time AS t,
          TRY_STRPTIME('2024-01-02 10:11:12+02:00', '%Y-%m-%d %H:%M:%S%z') AS tz
        FROM df
        """,
        eager=True,
    )
    assert res.schema == {
        "dt": pl.Datetime("us"),
        "d": pl.Date,
        "t": pl.Time,
        "tz": pl.Datetime("us", "UTC"),
    }
    assert res["dt"].to_list() == [datetime(2024, 2, 29), None, None, None, None]
    assert res["d"].to_list() == [date(2024, 2, 29), None, None, None, None]
    assert res["t"].to_list() == [time(10, 11, 12)] * 5
    assert res["tz"].to_list() == [datetime(2024, 1, 2, 8, 11, 12, tzinfo=UTC)] * 5

    res = ctx.execute(
        """
        SELECT g, COUNT(TRY_STRPTIME(s, '%Y-%m-%d')) AS n
        FROM df GROUP BY g ORDER BY g
        """,
        eager=True,
    )
    assert res.rows() == [(1, 1), (2, 0)]

    # STRPTIME raises where TRY_STRPTIME gives null
    with pytest.raises(InvalidOperationError, match="conversion from `str`"):
        ctx.execute("SELECT STRPTIME(s, '%Y-%m-%d') FROM df", eager=True)
    with pytest.raises(
        SQLSyntaxError, match=r"TRY_STRPTIME expects 2 arguments \(found 1\)"
    ):
        ctx.execute("SELECT TRY_STRPTIME(s) FROM df", eager=True)

    # an invalid format raises, also for TRY_STRPTIME
    for func in ["STRPTIME(s, '%Q')", "TRY_STRPTIME(s, '%Y-%')", "DATE(s, '%Q')"]:
        with pytest.raises(SQLInterfaceError, match="invalid date/time format"):
            ctx.execute(f"SELECT {func} FROM df", eager=True)


def test_temporal_strings_to_datetime() -> None:
    df = pl.DataFrame(
        {
            "s_dt": ["2077-10-10", "1942-01-08", "2000-07-05"],
            "s_dtm1": [
                "1999-12-31 10:30:45",
                "2020-06-10",
                "2022-08-07T00:01:02.654321",
            ],
            "s_dtm2": ["31-12-1999 10:30", "10-06-2020 00:00", "07-08-2022 00:01"],
            "s_tm": ["02:04:06", "12:30:45.999", "23:59:59.123456"],
        }
    )
    res = df.sql(
        """
        SELECT
          DATE(s_dt) AS dt1,
          DATETIME(s_dt) AS dt2,
          DATETIME(s_dtm1) AS dtm1,
          DATETIME(s_dtm2,'%d-%m-%Y %H:%M') AS dtm2,
          TIME(s_tm) AS tm
        FROM self
        """
    )
    assert res.schema == {
        "dt1": pl.Date,
        "dt2": pl.Datetime("us"),
        "dtm1": pl.Datetime("us"),
        "dtm2": pl.Datetime("us"),
        "tm": pl.Time,
    }
    assert res.rows() == [
        (
            date(2077, 10, 10),
            datetime(2077, 10, 10, 0, 0),
            datetime(1999, 12, 31, 10, 30, 45),
            datetime(1999, 12, 31, 10, 30),
            time(2, 4, 6),
        ),
        (
            date(1942, 1, 8),
            datetime(1942, 1, 8, 0, 0),
            datetime(2020, 6, 10, 0, 0),
            datetime(2020, 6, 10, 0, 0),
            time(12, 30, 45, 999000),
        ),
        (
            date(2000, 7, 5),
            datetime(2000, 7, 5, 0, 0),
            datetime(2022, 8, 7, 0, 1, 2, 654321),
            datetime(2022, 8, 7, 0, 1),
            time(23, 59, 59, 123456),
        ),
    ]
    for fn in ("DATE", "TIME", "DATETIME"):
        with pytest.raises(
            SQLSyntaxError,
            match=rf"{fn} expects 1-2 arguments \(found 3\)",
        ):
            pl.sql_expr(rf"{fn}(s,fmt,misc) AS xyz")


def test_temporal_typed_literals() -> None:
    res = pl.sql(
        """
        SELECT
          -- typed literals
          DATE('2020-12-30') AS dt,
          TIME('00:01:02') AS tm1,
          TIME('23:59:59.123456') AS tm2,
          TIMESTAMP '1930-01-01 12:30:00' AS dtm1,
          TIMESTAMP '2077-04-27T23:45:30.123456' AS dtm2,
          -- arrays of typed literals
          ARRAY[DATE '1960-10-10', DATE '2000-01-23', DATE '2067-07-20'] AS arr_dt,
          [[DATE '1960-10-10', DATE '2000-01-23'], [DATE '2067-07-20']] AS arr_dt_nested,
        FROM
          (VALUES (0)) tbl (x)
        """,
        eager=True,
    )
    assert res.to_dict(as_series=False) == {
        "dt": [date(2020, 12, 30)],
        "tm1": [time(0, 1, 2)],
        "tm2": [time(23, 59, 59, 123456)],
        "dtm1": [datetime(1930, 1, 1, 12, 30)],
        "dtm2": [datetime(2077, 4, 27, 23, 45, 30, 123456)],
        "arr_dt": [[date(1960, 10, 10), date(2000, 1, 23), date(2067, 7, 20)]],
        "arr_dt_nested": [
            [  # array of arrays
                [date(1960, 10, 10), date(2000, 1, 23)],
                [date(2067, 7, 20)],
            ]
        ],
    }


@pytest.mark.parametrize("fn", ["DATE", "TIME", "TIMESTAMP"])
def test_typed_literals_errors(fn: str) -> None:
    with pytest.raises(SQLSyntaxError, match=f"invalid {fn} literal '999'"):
        pl.sql_expr(f"{fn} '999'")


@pytest.mark.parametrize(
    ("unit", "expected"),
    [
        ("ms", [1704589323123, 1609324245987, 1136159999555]),
        ("us", [1704589323123456, 1609324245987654, 1136159999555555]),
        ("ns", [1704589323123456000, 1609324245987654000, 1136159999555555000]),
    ],
)
def test_timestamp_time_unit(unit: str | None, expected: list[int]) -> None:
    df = pl.DataFrame(
        {
            "ts": [
                datetime(2024, 1, 7, 1, 2, 3, 123456),
                datetime(2020, 12, 30, 10, 30, 45, 987654),
                datetime(2006, 1, 1, 23, 59, 59, 555555),
            ],
        }
    )
    precision = {"ms": 3, "us": 6, "ns": 9}

    with pl.SQLContext(frame_data=df, eager=True) as ctx:
        prec = f"({precision[unit]})" if unit else ""
        res = ctx.execute(f"SELECT ts::timestamp{prec} FROM frame_data").to_series()

        assert res.dtype == pl.Datetime(time_unit=unit)  # type: ignore[arg-type]
        assert res.to_physical().to_list() == expected


def test_timestamp_time_unit_errors() -> None:
    df = pl.DataFrame({"ts": [datetime(2024, 1, 7, 1, 2, 3, 123456)]})

    with pl.SQLContext(frame_data=df, eager=True) as ctx:
        for prec in (0, 15):
            with pytest.raises(
                SQLSyntaxError,
                match=rf"invalid temporal type precision \(expected 1-9, found {prec}\)",
            ):
                ctx.execute(f"SELECT ts::timestamp({prec}) FROM frame_data")

        with pytest.raises(
            SQLInterfaceError,
            match="sql parser error: Expected: literal int, found: - ",
        ):
            ctx.execute("SELECT ts::timestamp(-3) FROM frame_data")


def test_typed_temporal_literal_comparison() -> None:
    df = pl.DataFrame(
        {
            "d": [date(2019, 6, 1), date(2020, 1, 1), date(2021, 1, 1)],
            "ts": [
                datetime(2019, 6, 1, 12),
                datetime(2020, 1, 1, 8),
                datetime(2021, 1, 1, 0),
            ],
        }
    )
    for query in (
        "SELECT d FROM self WHERE d > DATE '2019-12-31' ORDER BY d",
        "SELECT d FROM self WHERE d BETWEEN DATE '2019-01-01' AND DATE '2020-06-01' ORDER BY d",
        "SELECT ts FROM self WHERE ts > TIMESTAMP '2019-12-31 00:00:00' ORDER BY ts",
    ):
        assert_sql_matches(df, query=query, compare_with="duckdb")


@pytest.mark.parametrize("op", ["<", "<=", ">", ">=", "=", "!=", "<>"])
@pytest.mark.parametrize(
    "timestamp", ["2020-01-01 00:00:00", "2020-01-01 08:30:00", "2019-12-31"]
)
def test_date_compared_with_timestamp_literal(op: str, timestamp: str) -> None:
    df = pl.DataFrame(
        {"d": [date(2019, 12, 31), date(2020, 1, 1), date(2020, 1, 2), None]}
    )
    for where in (f"d {op} TIMESTAMP '{timestamp}'", f"TIMESTAMP '{timestamp}' {op} d"):
        assert_sql_matches(
            df,
            query=f"SELECT d FROM self WHERE {where} ORDER BY d",
            compare_with="duckdb",
        )


def test_date_compared_with_timestamp_literal_keeps_output_name() -> None:
    df = pl.DataFrame({"d": [date(2019, 12, 31), date(2020, 1, 2)]})
    for query, name in (
        ("SELECT TIMESTAMP '2020-01-01' < d FROM self ORDER BY literal", "literal"),
        ("SELECT d < TIMESTAMP '2020-01-01' FROM self ORDER BY d", "d"),
        (
            "SELECT TIMESTAMP '2020-01-01' BETWEEN d AND d FROM self ORDER BY literal",
            "literal",
        ),
    ):
        assert df.sql(query).columns == [name]


@pytest.mark.parametrize("negated", ["", "NOT"])
def test_date_between_timestamp_literals(negated: str) -> None:
    df = pl.DataFrame(
        {
            "d": [
                date(2019, 12, 31),
                date(2020, 1, 1),
                date(2020, 1, 2),
                date(2020, 1, 3),
                None,
            ]
        }
    )
    assert_sql_matches(
        df,
        query=f"""
            SELECT d FROM self
            WHERE d {negated} BETWEEN TIMESTAMP '2020-01-01 12:00:00'
                AND TIMESTAMP '2020-01-02 12:00:00'
            ORDER BY d
        """,
        compare_with="duckdb",
    )


def test_date_filter_bounds_are_date_literals() -> None:
    lf = pl.LazyFrame({"d": [date(1993, 12, 31), date(1994, 6, 1), date(1995, 1, 1)]})
    for lower, upper in (
        ("TIMESTAMP '1994-01-01'", "TIMESTAMP '1994-01-01' + INTERVAL '1' YEAR"),
        ("TIMESTAMP '1994-01-01'", "DATE '1994-01-01' + INTERVAL '1' YEAR"),
        ("DATE '1994-01-01'", "DATE '1995-01-01'"),
        ("'1994-01-01'", "'1995-01-01'"),
        ("CAST('1994-01-01' AS DATE)", "'1994-01-01'::date + INTERVAL '1' YEAR"),
    ):
        query = f"SELECT d FROM self WHERE d >= {lower} AND d < {upper}"
        res = lf.sql(query)
        plan = res.explain()
        assert "cast" not in plan
        assert "strptime" not in plan
        assert "offset_by" not in plan
        assert 'col("d") >= 1994-01-01' in plan
        assert 'col("d") < 1995-01-01' in plan
        assert res.collect()["d"].to_list() == [date(1994, 6, 1)]


def test_date_compared_with_timestamp_literal_out_of_timestamp_range() -> None:
    # A Date past the range of Datetime("us") is compared as a date, not as a
    # timestamp it cannot be cast to.
    far = pl.Series("d", [200_000_000, -200_000_000], dtype=pl.Int32).cast(pl.Date)
    df = pl.DataFrame({"d": far})
    res = df.sql("SELECT d FROM self WHERE d >= TIMESTAMP '1994-01-01'")
    assert res["d"].to_physical().to_list() == [200_000_000]


def test_typed_literal_interval_arithmetic() -> None:
    df = pl.DataFrame({"a": [1]})
    assert_sql_matches(
        df,
        query="""
            SELECT
              DATE '2020-01-31' + INTERVAL '1' MONTH AS d1,
              DATE '2020-03-31' - INTERVAL '1' MONTH AS d2,
              TIMESTAMP '2020-01-01 23:00:00' + INTERVAL '2' HOUR AS ts
            FROM self
        """,
        compare_with="duckdb",
    )


def test_negative_interval_arithmetic() -> None:
    df = pl.DataFrame(
        {
            "d": [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 1)],
            "ts": [datetime(2024, 1, 31, 10, 30)] * 3,
        }
    )
    res = df.sql(
        """
        SELECT
          d + INTERVAL '-1 months' AS d1,
          d - INTERVAL '-1 month' AS d2,
          d + INTERVAL '-1 month -2 days' AS d3,
          d + INTERVAL '-3' MONTH AS d4,
          ts - INTERVAL '-2 hours' AS ts1,
          INTERVAL '-1 day' < INTERVAL '1 hour' AS lt,
          INTERVAL '-1 month' = INTERVAL '1 month' AS eq
        FROM self
        """
    )
    assert res.rows() == [
        (
            date(2023, 12, 31),
            date(2024, 2, 29),
            date(2023, 12, 29),
            date(2023, 10, 31),
            datetime(2024, 1, 31, 12, 30),
            True,
            False,
        ),
        (
            date(2024, 1, 29),
            date(2024, 3, 29),
            date(2024, 1, 27),
            date(2023, 11, 29),
            datetime(2024, 1, 31, 12, 30),
            True,
            False,
        ),
        (
            date(2024, 2, 1),
            date(2024, 4, 1),
            date(2024, 1, 30),
            date(2023, 12, 1),
            datetime(2024, 1, 31, 12, 30),
            True,
            False,
        ),
    ]


def test_interval_with_months_times_column() -> None:
    df = pl.DataFrame(
        {
            "d": [date(2024, 1, 31), date(2024, 2, 29), date(2024, 3, 1)],
            "ts": [datetime(2024, 1, 31, 10, 30)] * 3,
            "n": [2, -1, None],
            "f": [1.5, 2.0, 3.0],
        }
    )
    res = df.sql(
        """
        SELECT
          d + n * INTERVAL '1 month' AS a,
          d - n * INTERVAL '1 month' AS b,
          d + INTERVAL '1 month 1 day' * n AS c,
          n * INTERVAL '-1 month' + d AS e,
          d + (2 * INTERVAL '1 month') AS f,
          ts + n * INTERVAL '1 month 2 hours' AS g,
          d + (SELECT 1) * INTERVAL '1 year' AS h
        FROM self
        """
    )
    assert res.to_dict(as_series=False) == {
        "a": [date(2024, 3, 31), date(2024, 1, 29), None],
        "b": [date(2023, 11, 30), date(2024, 3, 29), None],
        "c": [date(2024, 4, 2), date(2024, 1, 28), None],
        "e": [date(2023, 11, 30), date(2024, 3, 29), None],
        "f": [date(2024, 3, 31), date(2024, 4, 29), date(2024, 5, 1)],
        "g": [datetime(2024, 3, 31, 14, 30), datetime(2023, 12, 31, 8, 30), None],
        "h": [date(2025, 1, 31), date(2025, 2, 28), date(2025, 3, 1)],
    }

    # The left operand names the result.
    res = df.sql(
        """
        SELECT
          n * INTERVAL '1 hour' + ts,
          n * INTERVAL '1 month' + d,
          INTERVAL '1 month' * n + d,
          INTERVAL '2 hours' + d
        FROM self
        """
    )
    assert res.columns == ["n", "n:1", "literal", "literal:1"]

    with pytest.raises(
        SQLInterfaceError,
        match="an INTERVAL with years, quarters or months can only be multiplied by an integer",
    ):
        df.sql("SELECT d + f * INTERVAL '1 month' FROM self")


def test_extract_time_parts_from_date() -> None:
    df = pl.DataFrame({"d": [date(2024, 1, 31), None]})
    res = df.sql(
        """
        SELECT
          EXTRACT(HOUR FROM d) AS h,
          EXTRACT(MINUTE FROM d) AS m,
          EXTRACT(SECOND FROM d) AS s,
          EXTRACT(MILLISECOND FROM d) AS ms,
          DATE_PART('minute', d) AS dp,
          HOUR(d) AS hf,
          EXTRACT(DAY FROM d) AS day
        FROM self
        """
    )
    assert res.rows() == [(0, 0, 0, 0.0, 0, 0, 31), (None,) * 7]
    assert df.select(pl.sql_expr("YEAR(*)")).rows() == [(2024,), (None,)]

    res = pl.sql(
        """
        SELECT
          DATE_PART('hour', (SELECT DATE '2024-01-01')) AS a,
          HOUR((SELECT DATE '2024-01-01')) AS b,
          EXTRACT(HOUR FROM (SELECT DATE '2024-01-01')) AS c,
          EXTRACT(EPOCH FROM DATE '2500-01-01') AS e
        """,
        eager=True,
    )
    assert res.row(0) == (0, 0, 0, 16725225600.0)


def test_signed_interval_keeps_calendar_days() -> None:
    df = pl.DataFrame(
        {"t": [datetime(2024, 3, 10, 12)]},
        schema={"t": pl.Datetime("us", "America/New_York")},
    )
    res = df.sql(
        """
        SELECT
          t + -INTERVAL '1 day' AS a,
          t - INTERVAL '1 day' AS b,
          t + INTERVAL '-1 day' AS c,
          t - -(INTERVAL '1 day') AS d,
          t + -INTERVAL '1 month' AS e
        FROM self
        """
    )
    day_before = df["t"].dt.offset_by("-1d").item()
    assert res.row(0) == (
        day_before,
        day_before,
        day_before,
        df["t"].dt.offset_by("1d").item(),
        df["t"].dt.offset_by("-1mo").item(),
    )


def test_duration_plus_interval() -> None:
    df = pl.DataFrame({"x": [timedelta(days=2)]})
    res = df.sql(
        """
        SELECT
          x + (INTERVAL '1 hour') AS a,
          x - INTERVAL '1 hour' AS b,
          INTERVAL '1 day' + INTERVAL '2 hours' AS c
        FROM self
        """
    )
    assert res.row(0) == (
        timedelta(days=2, hours=1),
        timedelta(days=1, hours=23),
        timedelta(days=1, hours=2),
    )
    with pytest.raises(SQLSyntaxError, match="fixed-duration interval"):
        df.sql("SELECT x + INTERVAL '1 month' FROM self")
    assert df.select(pl.sql_expr("x + (INTERVAL '1 hour')")).item() == timedelta(
        days=2, hours=1
    )
    res = pl.sql("SELECT (INTERVAL '2 hours') / (INTERVAL '1 hour') AS r", eager=True)
    assert res.item() == 2.0


def test_negative_zero_interval_frame_offset() -> None:
    df = pl.DataFrame(
        {"d": [date(2024, 1, 1), date(2024, 1, 1), date(2024, 1, 2)], "n": [1, 2, 3]}
    )
    res = df.sql(
        """
        SELECT SUM(n) OVER (
          ORDER BY d RANGE BETWEEN INTERVAL '-0 days' PRECEDING AND CURRENT ROW
        ) AS s
        FROM self
        """
    )
    assert res["s"].to_list() == [3, 3, 3]


def test_signed_interval_comparison() -> None:
    res = pl.sql(
        """
        SELECT
          -INTERVAL '1 month' = INTERVAL '-1 month' AS a,
          (-INTERVAL '1 month') < (INTERVAL '1 day') AS b
        """,
        eager=True,
    )
    assert res.row(0) == (True, True)


def test_date_plus_interval_with_time_gives_timestamp() -> None:
    df = pl.DataFrame({"d": [date(2024, 1, 31)], "n": [1]})
    res = df.sql(
        """
        SELECT
          d + INTERVAL '2 hours' AS a,
          d - INTERVAL '2 hours' AS b,
          d + n * INTERVAL '1 month 2 hours' AS c,
          d + INTERVAL '1 day' AS e,
          d + (n * INTERVAL '2 hours') AS f,
          INTERVAL '2 hours' + d AS g,
          d - 2 * INTERVAL '2 hours' AS h
        FROM self
        """
    )
    assert res.row(0) == (
        datetime(2024, 1, 31, 2),
        datetime(2024, 1, 30, 22),
        datetime(2024, 2, 29, 2),
        date(2024, 2, 1),
        datetime(2024, 1, 31, 2),
        datetime(2024, 1, 31, 2),
        datetime(2024, 1, 30, 20),
    )
    res = pl.sql(
        "SELECT EXTRACT(NANOSECOND FROM DATE '2024-01-01' + INTERVAL '1500 nanoseconds') AS ns",
        eager=True,
    )
    assert res.item() == 1500.0


def test_typed_literal_invalid_date() -> None:
    with pytest.raises(SQLSyntaxError, match="invalid DATE literal '2023-02-30'"):
        pl.LazyFrame({"a": [1]}).sql(
            "SELECT DATE '2023-02-30' AS d FROM self"
        ).collect()


@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        ("DATE '2020-02-29'", date(2020, 2, 29)),
        ("TIME '12:30:05'", time(12, 30, 5)),
        ("TIMESTAMP '2020-01-01 08:00:00'", datetime(2020, 1, 1, 8)),
    ],
)
def test_typed_temporal_literal(literal: str, expected: Any) -> None:
    df = pl.DataFrame({"a": [1]})
    with pl.SQLContext(frames={"tbl": df}, eager=True) as ctx:
        assert ctx.execute(f"SELECT {literal} AS x FROM tbl").item() == expected


@pytest.mark.parametrize(
    ("precision", "time_unit"),
    [(3, "ms"), (6, "us"), (9, "ns")],
)
def test_typed_timestamp_literal_precision(precision: int, time_unit: str) -> None:
    # the declared precision selects the time unit
    df = pl.DataFrame({"a": [1]})
    with pl.SQLContext(frames={"tbl": df}, eager=True) as ctx:
        res = ctx.execute(
            f"SELECT TIMESTAMP({precision}) '2020-01-01 08:00:00.123' AS x FROM tbl"
        )
    assert res.schema["x"] == pl.Datetime(time_unit)  # type: ignore[arg-type]


def test_date_plus_integer_days() -> None:
    df = pl.DataFrame(
        {
            "dt": [date(2020, 1, 1), date(2020, 2, 28), date(2021, 2, 28)],
            "n": [5, 2, 2],
        }
    )
    with pl.SQLContext(frames={"tbl": df}, eager=True) as ctx:
        res = ctx.execute(
            """
            SELECT
              dt + 5 AS plus_lit,
              5 + dt AS lit_plus,
              dt - 5 AS minus_lit,
              dt + n AS plus_col,
              dt - n AS minus_col
            FROM tbl
            """
        )
    assert res.to_dict(as_series=False) == {
        "plus_lit": [date(2020, 1, 6), date(2020, 3, 4), date(2021, 3, 5)],
        "lit_plus": [date(2020, 1, 6), date(2020, 3, 4), date(2021, 3, 5)],
        "minus_lit": [date(2019, 12, 27), date(2020, 2, 23), date(2021, 2, 23)],
        "plus_col": [date(2020, 1, 6), date(2020, 3, 1), date(2021, 3, 2)],
        "minus_col": [date(2019, 12, 27), date(2020, 2, 26), date(2021, 2, 26)],
    }


def test_date_integer_arithmetic_in_filter() -> None:
    df = pl.DataFrame({"dt": [date(2020, 1, 1), date(2020, 1, 8), date(2020, 1, 15)]})
    with pl.SQLContext(frames={"tbl": df}, eager=True) as ctx:
        res = ctx.execute("SELECT dt FROM tbl WHERE dt > DATE '2020-01-01' + 7")
    assert res.to_series().to_list() == [date(2020, 1, 15)]


def test_date_arithmetic_leaves_other_dtypes_alone() -> None:
    df = pl.DataFrame({"a": [1, 2], "dt": [date(2020, 1, 1), date(2020, 3, 5)]})
    with pl.SQLContext(frames={"tbl": df}, eager=True) as ctx:
        res = ctx.execute("SELECT a + 5 AS x, dt - dt AS y FROM tbl")
    assert res.schema["x"] == pl.Int64
    assert res.schema["y"] == pl.Duration("us")


@pytest.mark.parametrize("fn", ["TIMESTAMP", "DATETIME"])
def test_typed_timestamp_literal_bare_date(fn: str) -> None:
    df = pl.DataFrame(
        {
            "ts": [
                datetime(1993, 12, 31, 23, 59),
                datetime(1994, 1, 1),
                datetime(1994, 1, 2),
            ]
        }
    )
    assert_sql_matches(
        df,
        query=f"SELECT ts FROM self WHERE ts >= {fn} '1994-01-01' ORDER BY ts",
        expected={"ts": [datetime(1994, 1, 1), datetime(1994, 1, 2)]},
        compare_with="duckdb",
    )


def test_interval_leading_field() -> None:
    df = pl.DataFrame(
        {
            "dt": [date(1994, 1, 1), date(1994, 3, 31), date(1994, 4, 1)],
            "dtm": [
                datetime(1994, 1, 1),
                datetime(1994, 1, 1, 2),
                datetime(1994, 1, 1, 3),
            ],
        }
    )
    assert_sql_matches(
        df,
        query="""
            SELECT
              dt + INTERVAL '3' MONTH AS m3,
              dt + INTERVAL 1 YEAR AS y1,
              dt - INTERVAL '2' DAY AS d2,
              dtm + INTERVAL '90' MINUTE AS min90
            FROM self
            WHERE dt < DATE '1994-01-01' + INTERVAL '3' MONTH
              AND dtm < TIMESTAMP '1994-01-01' + INTERVAL 2 HOUR
            ORDER BY dt
        """,
        expected={
            "m3": [date(1994, 4, 1)],
            "y1": [date(1995, 1, 1)],
            "d2": [date(1993, 12, 30)],
            "min90": [datetime(1994, 1, 1, 1, 30)],
        },
        compare_with="duckdb",
    )
    with pytest.raises(SQLSyntaxError, match="invalid interval"):
        df.sql("SELECT dt + INTERVAL '1 2' MONTH FROM self")


@pytest.mark.parametrize(
    "part",
    [
        "microsecond",
        "millisecond",
        "second",
        "minute",
        "hour",
        "day",
        "week",
        "month",
        "quarter",
        "year",
        "MINUTES",
    ],
)
def test_date_trunc(part: str) -> None:
    df = pl.DataFrame(
        {
            "dtm": [
                datetime(1994, 3, 6, 13, 45, 30, 123456),
                datetime(2000, 12, 31, 23, 59, 59, 999999),
                None,
            ]
        }
    )
    assert_sql_matches(
        df,
        query=f"SELECT DATE_TRUNC('{part}', dtm) AS t FROM self",
        compare_with="duckdb",
    )


def test_date_trunc_date_and_null() -> None:
    df = pl.DataFrame({"d": [date(2024, 5, 17), None]})
    out = df.sql(
        """
        SELECT
          DATE_TRUNC('month', d) AS month,
          DATE_TRUNC('hour', d) + INTERVAL '1 hour' AS hour,
          DATE_TRUNC(NULL, d) AS null_part
        FROM self
        """
    )
    assert out.to_dict(as_series=False) == {
        "month": [datetime(2024, 5, 1), None],
        "hour": [datetime(2024, 5, 17, 1), None],
        "null_part": [None, None],
    }
    out = df.sql(
        """
        SELECT
          DATE_TRUNC('month', (SELECT MAX(d) FROM self)) AS month,
          DATE_TRUNC(NULL, (SELECT MAX(d) FROM self)) AS null_part
        FROM self LIMIT 1
        """
    )
    assert out.rows() == [(datetime(2024, 5, 1), None)]
    assert out.dtypes == [pl.Datetime("us"), pl.Datetime("us")]


def test_date_trunc_input_type_in_clauses() -> None:
    t = pl.DataFrame(
        {
            "g": [1, 1, 2],
            "d": [date(2024, 5, 17), date(2024, 6, 2), date(2024, 4, 1)],
        }
    )
    r = pl.DataFrame({"g": [1, 2], "d": [date(2024, 7, 9), date(2024, 3, 3)]})
    ctx = pl.SQLContext(t=t, r=r)

    out = ctx.execute(
        """
        SELECT g, MAX(d) AS m FROM t GROUP BY g
        HAVING DATE_TRUNC('hour', m) + INTERVAL '1 hour' > TIMESTAMP '2024-05-01'
        """,
        eager=True,
    )
    assert out.rows() == [(1, date(2024, 6, 2))]

    # A selector in HAVING does not match the SELECT aliases.
    out = ctx.execute(
        """
        SELECT g, MAX(d) AS md FROM t GROUP BY g
        HAVING MIN(COLUMNS('d')) > DATE '2024-05-01'
        """,
        eager=True,
    )
    assert out.rows() == [(1, date(2024, 6, 2))]

    out = ctx.execute(
        "SELECT DATE_TRUNC('month', MAX(d) OVER ()) AS m FROM t", eager=True
    )
    assert out.to_series().to_list() == [datetime(2024, 6, 1)] * 3

    out = ctx.execute(
        """
        SELECT g FROM t
        ORDER BY DATE_TRUNC('month', (SELECT MAX(r.d) FROM r WHERE r.g = t.g)), d
        """,
        eager=True,
    )
    assert out.to_series().to_list() == [2, 1, 1]


def test_date_trunc_errors() -> None:
    df = pl.DataFrame({"dtm": [datetime(2000, 1, 1)], "part": ["day"]})
    with pytest.raises(SQLSyntaxError, match="DATE_TRUNC does not support 'century'"):
        df.sql("SELECT DATE_TRUNC('century', dtm) FROM self")
    with pytest.raises(SQLSyntaxError, match="invalid 'part' for DATE_TRUNC"):
        df.sql("SELECT DATE_TRUNC(part, dtm) FROM self")
    with pytest.raises(SQLInterfaceError, match="DATE_TRUNC cannot determine the type"):
        pl.sql_expr("DATE_TRUNC('day', dtm)")


def test_date_diff() -> None:
    df = pl.DataFrame(
        {
            "d": [date(2024, 1, 31), date(2024, 12, 31), None],
            "ts": [
                datetime(2024, 2, 1, 10, 30),
                datetime(2025, 1, 1),
                datetime(2024, 1, 1),
            ],
            "t": [time(10), time(12, 30), None],
        }
    )
    out = df.sql(
        """
        SELECT
          DATE_DIFF('month', d, ts) AS months,
          DATEDIFF('Days', d, ts) AS days,
          date_diff('hrs', d, ts) AS hours,
          DATE_DIFF('year', d, ts) AS years,
          DATE_DIFF('week', d, ts) AS weeks,
          DATE_DIFF('minute', TIME '09:15:00', t) AS minutes,
          DATE_DIFF('day', d, '2025-03-01') AS days_to,
          DATE_DIFF('hour', '2024-01-01 00:00:00', ts) AS hours_from,
          DATE_DIFF('minute', '09:15:00', t) AS minutes_from,
          DATE_DIFF(NULL, d, ts) AS null_part
        FROM self
        """
    )
    assert out.schema == dict.fromkeys(out.columns, pl.Int64)
    assert out.rows() == [
        (1, 1, 34, 0, 0, 45, 395, 754, 45, None),
        (1, 1, 24, 1, 0, 195, 60, 8784, 195, None),
        (None, None, None, None, None, None, None, 0, None, None),
    ]

    # a string literal takes the type of a scalar subquery
    assert (
        pl.sql(
            "SELECT DATE_DIFF('day', (SELECT DATE '2024-01-01'), '2024-01-02') AS n",
            eager=True,
        ).item()
        == 1
    )

    # weeks start on Monday
    assert (
        pl.sql(
            "SELECT DATE_DIFF('week', DATE '2024-01-07', DATE '2024-01-08') AS w",
            eager=True,
        ).item()
        == 1
    )

    lf = pl.LazyFrame({"g": [1, 1, 2], "d": [date(2024, 1, 1), date(2024, 3, 5), None]})
    out = lf.sql(
        """
        SELECT g, MAX(DATE_DIFF('day', DATE '2024-01-01', d)) AS n
        FROM self GROUP BY g ORDER BY g
        """
    ).collect()
    assert out.rows() == [(1, 64), (2, None)]


def test_date_diff_errors() -> None:
    df = pl.DataFrame({"d": [date(2024, 1, 1)], "t": [time(1)], "part": ["day"]})
    with pytest.raises(SQLSyntaxError, match="DATE_DIFF does not support 'decade'"):
        df.sql("SELECT DATE_DIFF('decade', d, d) FROM self")
    with pytest.raises(SQLSyntaxError, match="invalid 'part' for DATE_DIFF"):
        df.sql("SELECT DATE_DIFF(part, d, d) FROM self")
    with pytest.raises(SQLInterfaceError, match="no function matches"):
        df.sql("SELECT DATEDIFF(d, d) FROM self")
    with pytest.raises(InvalidOperationError, match="not supported for Time"):
        df.sql("SELECT DATE_DIFF('day', t, t) FROM self")
    with pytest.raises(InvalidOperationError, match="got str"):
        df.sql("SELECT DATE_DIFF('day', '2024-01-01', '2024-02-01') FROM self")


def test_date_part_functions() -> None:
    df = pl.DataFrame(
        {
            "dtm": [
                datetime(1994, 3, 6, 13, 45, 30),
                datetime(2000, 12, 31, 0, 1, 2),
            ]
        }
    )
    assert_sql_matches(
        df,
        query="""
            SELECT
              YEAR(dtm) AS y,
              QUARTER(dtm) AS q,
              MONTH(dtm) AS mo,
              WEEK(dtm) AS w,
              DAY(dtm) AS d,
              DAYOFWEEK(dtm) AS dow,
              DAYOFYEAR(dtm) AS doy,
              HOUR(dtm) AS h,
              MINUTE(dtm) AS mi,
              SECOND(dtm) AS s
            FROM self
            WHERE YEAR(dtm) IN (1994, 2000)
            ORDER BY dtm
        """,
        expected={
            "y": [1994, 2000],
            "q": [1, 4],
            "mo": [3, 12],
            "w": [9, 52],
            "d": [6, 31],
            "dow": [0, 0],
            "doy": [65, 366],
            "h": [13, 0],
            "mi": [45, 1],
            "s": [30, 2],
        },
        compare_with="duckdb",
    )


@pytest.mark.parametrize(
    "sql_type",
    ["TIMESTAMPTZ", "TIMESTAMP WITH TIME ZONE", "TIMESTAMP(3) WITH TIME ZONE"],
)
def test_cast_to_timestamp_with_time_zone(sql_type: str) -> None:
    df = pl.DataFrame(
        {
            "with_offset": ["2026-09-17 04:30:00+10:00", "2026-09-17 04:30:00Z"],
            "naive": ["2026-09-17 04:30:00", None],
            "dt": [datetime(2026, 9, 17, 4, 30), None],
        }
    )
    res = df.sql(
        f"""
        SELECT
          CAST(with_offset AS {sql_type}) AS with_offset,
          CAST(naive AS {sql_type}) AS naive,
          CAST(dt AS {sql_type}) AS dt,
          CAST('2026-09-17 04:30:00-02:00' AS {sql_type}) AS lit
        FROM self
        """
    )
    tu = "ms" if "(3)" in sql_type else "us"
    dtype = pl.Datetime(tu, "UTC")  # type: ignore[arg-type]
    utc = UTC
    expected = pl.DataFrame(
        {
            "with_offset": [
                datetime(2026, 9, 16, 18, 30, tzinfo=utc),
                datetime(2026, 9, 17, 4, 30, tzinfo=utc),
            ],
            "naive": [datetime(2026, 9, 17, 4, 30, tzinfo=utc), None],
            "dt": [datetime(2026, 9, 17, 4, 30, tzinfo=utc), None],
            "lit": [datetime(2026, 9, 17, 6, 30, tzinfo=utc)] * 2,
        },
        schema=dict.fromkeys(["with_offset", "naive", "dt", "lit"], dtype),
    )
    assert_frame_equal(res, expected)


def test_timestamp_without_time_zone() -> None:
    res = pl.sql(
        """
        SELECT
          CAST('2026-09-17 04:30:00' AS TIMESTAMP WITHOUT TIME ZONE) AS ts,
          CAST('04:30:00' AS TIME WITHOUT TIME ZONE) AS t,
          TIMESTAMP WITHOUT TIME ZONE '2026-09-17 04:30:00-05:00' AS lit
        """,
        eager=True,
    )
    assert res.schema == {
        "ts": pl.Datetime("us"),
        "t": pl.Time,
        "lit": pl.Datetime("us"),
    }
    assert res.row(0) == (
        datetime(2026, 9, 17, 4, 30),
        time(4, 30),
        datetime(2026, 9, 17, 4, 30),
    )


@pytest.mark.parametrize(
    ("literal", "expected"),
    [
        # a naive timestamp ignores the offset
        ("TIMESTAMP '2026-09-17 04:30:00+10:00'", datetime(2026, 9, 17, 4, 30)),
        ("TIMESTAMP '2026-09-17T04:30:00Z'", datetime(2026, 9, 17, 4, 30)),
        (
            "TIMESTAMPTZ '2026-09-17 04:30:00.5-0130'",
            datetime(2026, 9, 17, 6, 0, 0, 500000, tzinfo=UTC),
        ),
        (
            "TIMESTAMPTZ '2026-09-17 04:30:00'",
            datetime(2026, 9, 17, 4, 30, tzinfo=UTC),
        ),
    ],
)
def test_timestamp_literal_with_offset(literal: str, expected: datetime) -> None:
    assert pl.sql(f"SELECT {literal} AS x", eager=True).item() == expected


def test_at_time_zone() -> None:
    df = pl.DataFrame(
        {
            "ts": [datetime(2026, 1, 15, 12), datetime(2026, 7, 15, 12), None],
            "tz": [datetime(2026, 1, 15, 12), datetime(2026, 7, 15, 12), None],
        },
        schema={"ts": pl.Datetime("us"), "tz": pl.Datetime("us", "UTC")},
    )
    res = df.sql(
        """
        SELECT
          ts AT TIME ZONE 'Europe/Amsterdam' AS naive_to_utc,
          tz AT TIME ZONE 'Europe/Amsterdam' AS aware_to_naive,
          ts AT TIME ZONE 'UTC' AT TIME ZONE 'America/New_York' AS utc_to_local,
          CAST('2026-07-15 12:00:00+02:00' AS TIMESTAMPTZ) AT TIME ZONE 'UTC' AS lit
        FROM self
        """
    )
    assert res.schema == {
        "naive_to_utc": pl.Datetime("us", "UTC"),
        "aware_to_naive": pl.Datetime("us"),
        "utc_to_local": pl.Datetime("us"),
        "lit": pl.Datetime("us"),
    }
    assert res["naive_to_utc"].to_list() == [
        datetime(2026, 1, 15, 11, tzinfo=UTC),
        datetime(2026, 7, 15, 10, tzinfo=UTC),
        None,
    ]
    assert res["aware_to_naive"].to_list() == [
        datetime(2026, 1, 15, 13),
        datetime(2026, 7, 15, 14),
        None,
    ]
    assert res["utc_to_local"].to_list() == [
        datetime(2026, 1, 15, 7),
        datetime(2026, 7, 15, 8),
        None,
    ]
    assert res["lit"].to_list() == [datetime(2026, 7, 15, 10)] * 3


def test_at_time_zone_errors() -> None:
    df = pl.DataFrame({"d": [date(2026, 1, 1)], "ts": [datetime(2026, 1, 1)]})
    with pytest.raises(SQLInterfaceError, match="AT TIME ZONE expects a timestamp"):
        df.sql("SELECT d AT TIME ZONE 'UTC' FROM self")
    with pytest.raises(SQLInterfaceError, match="AT TIME ZONE expects a timestamp"):
        df.sql("SELECT '2026-01-01 00:00:00' AT TIME ZONE 'UTC' FROM self")
    with pytest.raises(SQLInterfaceError, match="string literal time zone"):
        df.sql("SELECT ts AT TIME ZONE d FROM self")
    with pytest.raises(ComputeError, match="unable to parse time zone"):
        df.sql("SELECT ts AT TIME ZONE 'Mars/Olympus' FROM self")
    with pytest.raises(SQLInterfaceError, match="expects a time zone; found ''"):
        df.sql("SELECT ts AT TIME ZONE '' FROM self")


def test_at_time_zone_compare_and_add() -> None:
    res = pl.sql(
        """
        SELECT
          TIMESTAMP '2026-01-01 01:00:00' AT TIME ZONE 'Europe/Amsterdam'
            = '2026-01-01 00:00:00' AS eq_str,
          TIMESTAMP '2026-01-01 01:00:00' AT TIME ZONE 'Europe/Amsterdam'
            = TIMESTAMPTZ '2026-01-01 00:00:00Z' AS eq_tz,
          (TIMESTAMP '2026-03-28 12:00:00' AT TIME ZONE 'Europe/Amsterdam'
            + INTERVAL '1 day') AT TIME ZONE 'UTC' AS plus_day
        """,
        eager=True,
    )
    assert res.row(0) == (True, True, datetime(2026, 3, 29, 11))


def test_at_time_zone_sql_expr() -> None:
    df = pl.DataFrame({"ts": [datetime(2026, 1, 15, 12)]})
    expr = pl.sql_expr("CAST(ts AS TIMESTAMP) AT TIME ZONE 'Europe/Amsterdam'")
    assert df.select(expr).item() == datetime(2026, 1, 15, 11, tzinfo=UTC)


def test_timestamptz_array_literal_mixed_offsets() -> None:
    res = pl.sql(
        """
        SELECT
          [TIMESTAMPTZ '2026-01-01 00:00:00Z', TIMESTAMPTZ '2026-01-02 00:00:00'] AS tz,
          [TIMESTAMP '2026-01-01 00:00:00+05:00', TIMESTAMP '2026-01-02'] AS naive
        """,
        eager=True,
    )
    utc = UTC
    assert res.row(0) == (
        [datetime(2026, 1, 1, tzinfo=utc), datetime(2026, 1, 2, tzinfo=utc)],
        [datetime(2026, 1, 1), datetime(2026, 1, 2)],
    )


def test_timestamp_array_literal_invalid_value() -> None:
    res = pl.sql(
        "SELECT [TIMESTAMP '2026-01-01', TRY_CAST('bad' AS TIMESTAMP)] AS x",
        eager=True,
    )
    assert res.item().to_list() == [datetime(2026, 1, 1), None]
    with pytest.raises(ComputeError, match="could not find an appropriate format"):
        pl.sql("SELECT [CAST('bad' AS TIMESTAMP)] AS x", eager=True)


@pytest.mark.parametrize("zone", ["$$UTC$$", "('UTC')"])
def test_at_time_zone_string_forms(zone: str) -> None:
    res = pl.sql(f"SELECT TIMESTAMP '2026-01-01' AT TIME ZONE {zone} AS x", eager=True)
    assert res.item() == datetime(2026, 1, 1, tzinfo=UTC)


def test_current_date_and_time() -> None:
    before = datetime.now(UTC)
    res = pl.sql(
        """
        SELECT
          CURRENT_DATE AS d,
          CURRENT_TIME AS t,
          CURRENT_TIMESTAMP AS ts,
          NOW() AS now,
          LOCALTIME AS lt,
          LOCALTIMESTAMP AS lts,
          CURRENT_TIMESTAMP = (SELECT NOW()) AS same_in_subquery,
          LOCALTIMESTAMP = NOW() AS same_instant,
          CURRENT_DATE = CAST(CURRENT_TIMESTAMP AS DATE) AS same_date,
          CURRENT_TIME = CAST(CURRENT_TIMESTAMP AS TIME) AS same_time
        """,
        eager=True,
    )
    after = datetime.now(UTC)
    assert res.schema == {
        "d": pl.Date,
        "t": pl.Time,
        "ts": pl.Datetime("us", "UTC"),
        "now": pl.Datetime("us", "UTC"),
        "lt": pl.Time,
        "lts": pl.Datetime("us"),
        "same_in_subquery": pl.Boolean,
        "same_instant": pl.Boolean,
        "same_date": pl.Boolean,
        "same_time": pl.Boolean,
    }
    row = res.row(0, named=True)
    assert before <= row["ts"] <= after
    assert row["now"] == row["ts"]
    assert row["lts"] == row["ts"].replace(tzinfo=None)
    assert row["d"] == row["ts"].date()
    assert row["t"] == row["lt"] == row["ts"].time()
    assert row["same_in_subquery"]
    assert row["same_instant"]
    assert row["same_date"]
    assert row["same_time"]


def test_current_date_arithmetic() -> None:
    today = datetime.now(UTC).date()
    df = pl.DataFrame({"d": [today - timedelta(days=400), today, None]})
    res = df.sql(
        """
        SELECT
          d,
          d >= CURRENT_DATE - INTERVAL '6 months' AS recent,
          CURRENT_DATE - d AS age,
          EXTRACT(YEAR FROM CURRENT_DATE) AS year,
        FROM self
        """
    )
    assert res["recent"].to_list() == [False, True, None]
    assert res["age"].to_list() == [timedelta(days=400), timedelta(0), None]
    assert res["year"].to_list() == [today.year] * 3


@pytest.mark.skipif(not hasattr(time_module, "tzset"), reason="needs time.tzset")
def test_current_timestamp_ignores_local_time_zone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "Australia/Brisbane")
    time_module.tzset()
    try:
        before = datetime.now(UTC)
        df = pl.DataFrame({"ts": [before.replace(tzinfo=None), None]})
        res = df.sql(
            """
            SELECT
              NOW() AS now,
              CURRENT_DATE = CAST(NOW() AS DATE) AS same_date,
              COALESCE(ts, NOW()) AT TIME ZONE 'Australia/Brisbane' AS brisbane,
            FROM self
            WHERE ts IS NULL OR ts > NOW() - INTERVAL '1 hour'
            """
        )
        after = datetime.now(UTC)
    finally:
        monkeypatch.undo()
        time_module.tzset()
    assert res["same_date"].to_list() == [True, True]
    assert before <= res["now"][0] <= after
    # `AT TIME ZONE` of a timestamp with a time zone gives the local time there.
    brisbane = res["brisbane"].dt.replace_time_zone("Australia/Brisbane")
    assert brisbane[0] == before
    assert before <= brisbane[1] <= after


def test_date_compared_with_now_stays_a_date_filter() -> None:
    lf = pl.LazyFrame({"d": [date(2020, 1, 1), date(2999, 1, 1)]})
    res = pl.SQLContext(t=lf).execute("SELECT d FROM t WHERE d >= NOW()")
    assert "cast" not in res.explain()
    assert res.collect()["d"].to_list() == [date(2999, 1, 1)]


def test_write_now_to_tables() -> None:
    with pl.SQLContext() as ctx:
        ctx.execute("CREATE TABLE t (id INT, ts TIMESTAMP, tz TIMESTAMPTZ, d DATE)")
        ctx.execute(
            "INSERT INTO t VALUES (1, NOW(), NOW(), NOW()), (2, NULL, NULL, NULL)"
        )
        ctx.execute(
            "INSERT INTO t SELECT 3, COALESCE(ts, NOW()), COALESCE(tz, NOW()), d FROM t WHERE id = 2"
        )
        ctx.execute("UPDATE t SET ts = NOW(), tz = LOCALTIMESTAMP WHERE id = 2")
        query = "SELECT ts, tz, ts = tz AS same FROM t WHERE ts <= NOW() ORDER BY id"
        res = ctx.execute(query, eager=True)
        assert res.schema == {
            "ts": pl.Datetime("us"),
            "tz": pl.Datetime("us", "UTC"),
            "same": pl.Boolean,
        }
        assert res["same"].to_list() == [True, True, True]

        ctx.execute("CREATE TABLE c AS SELECT NOW() AS ts")
        assert ctx.execute("SELECT * FROM c").collect_schema() == {
            "ts": pl.Datetime("us", "UTC")
        }


def test_current_timestamp_precision_unsupported() -> None:
    with pytest.raises(SQLInterfaceError):
        pl.sql("SELECT CURRENT_TIMESTAMP(3)", eager=True)


@pytest.mark.parametrize(
    ("template", "expected"),
    [
        ("YYYY-MM-DD HH24:MI:SS", "2024-01-02 15:04:05"),
        ("yyyy-mm-dd hh24:mi:ss.us", "2024-01-02 15:04:05.123456"),
        ("HH12:MI:SS.MS AM", "03:04:05.123 PM"),
        ("FMHH:MI am", "3:04 pm"),
        ("Month|MONTH|month|FMMonth", "January  |JANUARY  |january  |January"),
        ("Mon MON mon Dy DY dy", "Jan JAN jan Tue TUE tue"),
        ("Day|FMDAY", "Tuesday  |TUESDAY"),
        ("FMDD/FMMM/YY DDD IYYY-IW-ID", "2/1/24 002 2024-01-2"),
        ('"Year" YYYY, "MM" MM', "Year 2024, MM 01"),
        ('"a\\qb\\"" YYYY', 'aqb" 2024'),
        ("%d.%m.%Y", "02.01.2024"),
    ],
)
def test_to_char(template: str, expected: str) -> None:
    df = pl.DataFrame({"dt": [datetime(2024, 1, 2, 15, 4, 5, 123456), None]})
    res = df.sql(f"SELECT TO_CHAR(dt, '{template}') AS s FROM self")
    assert res["s"].to_list() == [expected, None]


def test_to_char_date_and_time() -> None:
    df = pl.DataFrame({"d": [date(2024, 3, 9)], "t": [time(7, 8, 9)]})
    res = df.sql(
        """
        SELECT
          TO_CHAR(d, 'DD Mon YYYY HH24:MI') AS d,
          TO_CHAR(t, 'HH12.MI.SS am') AS t,
          TO_CHAR(NULL, 'YYYY') AS n
        FROM self
        """
    )
    assert res.row(0) == ("09 Mar 2024 00:00", "07.08.09 am", None)


def test_to_char_errors() -> None:
    df = pl.DataFrame({"dt": [datetime(2024, 1, 2)], "n": [1]})
    with pytest.raises(SQLInterfaceError, match="template pattern 'Q'"):
        df.sql("SELECT TO_CHAR(dt, 'YYYY-Q') FROM self")
    with pytest.raises(SQLInterfaceError, match="template pattern 'TH'"):
        df.sql("SELECT TO_CHAR(dt, 'DDTH') FROM self")
    with pytest.raises(SQLInterfaceError, match="TO_CHAR does not support numbers"):
        df.sql("SELECT TO_CHAR(n, '999') FROM self")
    with pytest.raises(
        SQLSyntaxError, match=r"TO_CHAR expects 2 arguments \(found 1\)"
    ):
        df.sql("SELECT TO_CHAR(dt) FROM self")


@pytest.mark.parametrize(
    ("func", "expected"),
    [
        ("TO_DATE(s, 'DD Mon YYYY')", date(2024, 1, 2)),
        ("TO_DATE(UPPER(s), 'dd mon yyyy')", date(2024, 1, 2)),
        ("TO_DATE('January 2, 2024', 'FMMonth DD, YYYY')", date(2024, 1, 2)),
        ("TO_DATE('2024-002', 'YYYY-DDD')", date(2024, 1, 2)),
        ("TO_DATE('2024/01/02', '%Y/%m/%d')", date(2024, 1, 2)),
        ("TO_DATE('2024-01-02')", date(2024, 1, 2)),
        (
            "TO_TIMESTAMP('2024-01-02 03:04:05 PM', 'YYYY-MM-DD HH12:MI:SS AM')",
            datetime(2024, 1, 2, 15, 4, 5),
        ),
        (
            "TO_TIMESTAMP('02.01.2024 15:04:05.123', 'DD.MM.YYYY HH24:MI:SS.MS')",
            datetime(2024, 1, 2, 15, 4, 5, 123000),
        ),
        ("TO_TIMESTAMP('2024-01-02 15:04:05')", datetime(2024, 1, 2, 15, 4, 5)),
        (
            "TO_TIMESTAMP('2024-01-02 15:04:05.3', 'YYYY-MM-DD HH24:MI:SS.MS')",
            datetime(2024, 1, 2, 15, 4, 5, 300000),
        ),
        (
            "TO_TIMESTAMP('2024-01-02 03:04:05', 'YYYY-MM-DD HH:MI:SS')",
            datetime(2024, 1, 2, 3, 4, 5),
        ),
        (
            "TO_TIMESTAMP('12:30 01/02/2024', 'HH12:MI MM/DD/YYYY')",
            datetime(2024, 1, 2, 0, 30),
        ),
        ("TO_DATE('2024-02', 'IYYY-IW')", date(2024, 1, 8)),
        ("TO_DATE('2024-01 Tue', 'IYYY-IW Dy')", date(2024, 1, 2)),
        ("TO_DATE('2024 May', 'YYYY Month')", date(2024, 5, 1)),
        ("TO_DATE('2024', 'YYYY')", date(2024, 1, 1)),
        (
            "TO_TIMESTAMP('2024-05 10:30', 'YYYY-MM HH24:MI')",
            datetime(2024, 5, 1, 10, 30),
        ),
        (
            "TO_DATE(TO_CHAR(DATE '2024-01-02', 'IYYY-IW DAY'), 'IYYY-IW DAY')",
            date(2024, 1, 2),
        ),
        (
            "TO_DATE(TO_CHAR(DATE '2024-05-02', 'Month-DD-YYYY'), 'Month-DD-YYYY')",
            date(2024, 5, 2),
        ),
        ("TO_TIMESTAMP('2024-01-02 15', 'YYYY-MM-DD HH24')", datetime(2024, 1, 2, 15)),
        ("TO_TIMESTAMP('2024-01-02 03', 'YYYY-MM-DD HH')", datetime(2024, 1, 2, 3)),
        ("TO_TIMESTAMP('2024-01-02 30', 'YYYY-MM-DD MI')", datetime(2024, 1, 2, 0, 30)),
        (
            "TO_TIMESTAMP('2024-01-02 15:04.123', 'YYYY-MM-DD HH24:MI.MS')",
            datetime(2024, 1, 2, 15, 4, 0, 123000),
        ),
        ("TO_DATE(NULL, 'YYYY-MM-DD')", None),
        ("TO_TIMESTAMP(NULL)", None),
    ],
)
def test_to_date_to_timestamp(func: str, expected: date | datetime | None) -> None:
    df = pl.DataFrame({"s": ["02 Jan 2024", None]})
    res = df.sql(f"SELECT {func} AS v FROM self")
    dtype = pl.Date if func.startswith("TO_DATE") else pl.Datetime("us")
    assert res.schema["v"] == dtype
    assert res["v"].to_list()[0] == expected


def test_to_timestamp_epoch() -> None:
    df = pl.DataFrame(
        {
            "i": [0, -86400, None],
            "f": [1.5, 1700000000.1234567, -0.25],
            "d": ["1.5", "1700000000.1234506", "-0.25"],
            "big": [1, 18446744073710, None],
        }
    )
    res = df.sql(
        """
        SELECT
          TO_TIMESTAMP(i) AS ti,
          TO_TIMESTAMP(f) AS tf,
          TO_TIMESTAMP(CAST(d AS DECIMAL(20, 7))) AS td,
          TO_TIMESTAMP(CAST('0.9999999' AS DECIMAL(38, 38))) AS tone,
          TO_TIMESTAMP(big) AS tbig
        FROM self
        """
    )
    utc = pl.Datetime("us", "UTC")
    assert res.schema == pl.Schema(
        {"ti": utc, "tf": utc, "td": utc, "tone": utc, "tbig": utc}
    )
    assert res["tone"].to_list() == [datetime(1970, 1, 1, 0, 0, 1, tzinfo=UTC)] * 3
    # out of the range of a datetime
    assert res["tbig"].to_list()[1:] == [None, None]
    assert res.drop("tone", "tbig").rows() == [
        (
            datetime(1970, 1, 1, tzinfo=UTC),
            datetime(1970, 1, 1, 0, 0, 1, 500000, tzinfo=UTC),
            datetime(1970, 1, 1, 0, 0, 1, 500000, tzinfo=UTC),
        ),
        (
            datetime(1969, 12, 31, tzinfo=UTC),
            datetime(2023, 11, 14, 22, 13, 20, 123457, tzinfo=UTC),
            datetime(2023, 11, 14, 22, 13, 20, 123451, tzinfo=UTC),
        ),
        (
            None,
            datetime(1969, 12, 31, 23, 59, 59, 750000, tzinfo=UTC),
            datetime(1969, 12, 31, 23, 59, 59, 750000, tzinfo=UTC),
        ),
    ]


def test_to_date_errors() -> None:
    df = pl.DataFrame({"s": ["2024-01-02"]})
    with pytest.raises(
        SQLInterfaceError, match="TO_DATE does not support the template pattern 'J'"
    ):
        df.sql("SELECT TO_DATE(s, 'J') FROM self")
    with pytest.raises(InvalidOperationError):
        df.sql("SELECT TO_DATE(s, 'DD-MM-YYYY') FROM self")
    with pytest.raises(SQLInterfaceError, match="TO_DATE needs IW to parse IYYY or IY"):
        df.sql("SELECT TO_DATE(s, 'IYYY') FROM self")
    with pytest.raises(SQLInterfaceError, match="more than one fraction of a second"):
        df.sql("SELECT TO_TIMESTAMP(s, 'SS.MS.US') FROM self")
    with pytest.raises(SQLSyntaxError, match=r"TO_TIMESTAMP expects 1-2 arguments"):
        df.sql("SELECT TO_TIMESTAMP(s, 'YYYY', 'x') FROM self")


def test_last_day() -> None:
    df = pl.DataFrame(
        {
            "d": [date(2024, 2, 10), date(2023, 2, 28), date(2024, 12, 1), None],
            "ts": [datetime(2024, 2, 10, 10), None, datetime(2024, 4, 30, 23), None],
        }
    )
    assert_sql_matches(
        df,
        query="SELECT LAST_DAY(d) AS d, LAST_DAY(ts) AS ts, LAST_DAY(DATE '2024-02-10') AS l FROM self",
        compare_with="duckdb",
        expected={
            "d": [date(2024, 2, 29), date(2023, 2, 28), date(2024, 12, 31), None],
            "ts": [date(2024, 2, 29), None, date(2024, 4, 30), None],
            "l": [date(2024, 2, 29)] * 4,
        },
        check_dtypes=True,
        engines=["in-memory", "streaming"],
    )
    # The month is that of the local date.
    df = pl.DataFrame({"ts": [datetime(2024, 2, 29, 23)]}).with_columns(
        pl.col("ts").dt.replace_time_zone("America/New_York")
    )
    assert df.sql("SELECT LAST_DAY(ts) AS d FROM self").item() == date(2024, 2, 29)
    assert df.select(pl.sql_expr("LAST_DAY(ts)")).item() == date(2024, 2, 29)
    res = pl.sql("SELECT LAST_DAY(NULL) AS n, LAST_DAY('2024-02-01') AS s", eager=True)
    assert res.schema == {"n": pl.Date, "s": pl.Date}
    assert res.row(0) == (None, date(2024, 2, 29))


def test_timezone_function() -> None:
    df = pl.DataFrame({"ts": [datetime(2024, 1, 1, 10), datetime(2024, 7, 1, 10)]})
    res = df.sql(
        """
        SELECT
          TIMEZONE('Europe/Amsterdam', ts) AS a,
          ts AT TIME ZONE 'Europe/Amsterdam' AS b,
          TIMEZONE('UTC', TIMEZONE('Europe/Amsterdam', ts)) AS c
        FROM self
        """
    )
    assert_series_equal(res["a"], res["b"], check_names=False)
    assert res["a"].dtype == pl.Datetime("us", "UTC")
    assert res["a"].to_list() == [
        datetime(2024, 1, 1, 9, tzinfo=UTC),
        datetime(2024, 7, 1, 8, tzinfo=UTC),
    ]
    assert res["c"].to_list() == [datetime(2024, 1, 1, 9), datetime(2024, 7, 1, 8)]
    with pytest.raises(SQLSyntaxError, match="TIMEZONE expects 2 arguments"):
        df.sql("SELECT TIMEZONE(ts) FROM self")
