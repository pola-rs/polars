from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.convert._spark import from_pyspark
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from pyspark.sql.connect.session import SparkSession


def test_spark_date_parts(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "dates.parquet"
    dates = [date(1969, 12, 28), date(1969, 12, 29), date(2020, 2, 29), None]
    pl.DataFrame({"d": dates}).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.year("d").alias("year"),
        F.quarter("d").alias("quarter"),
        F.month("d").alias("month"),
        F.dayofmonth("d").alias("day"),
        F.dayofyear("d").alias("ordinal"),
        F.weekofyear("d").alias("week"),
        F.dayofweek("d").alias("sunday_one"),
        F.weekday("d").alias("monday_zero"),
        F.date_part(F.lit("YEAROFWEEK"), "d").alias("iso_year"),
        F.datepart(F.lit("dow_iso"), "d").alias("monday_one"),
        F.extract(F.lit("Dow"), "d").alias("dow"),
        F.unix_date("d").alias("days"),
    )
    expected = pl.DataFrame(
        {
            "year": [1969, 1969, 2020, None],
            "quarter": [4, 4, 1, None],
            "month": [12, 12, 2, None],
            "day": [28, 29, 29, None],
            "ordinal": [362, 363, 60, None],
            "week": [52, 1, 9, None],
            "sunday_one": [1, 2, 7, None],
            "monday_zero": [6, 0, 5, None],
            "iso_year": [1969, 1970, 2020, None],
            "monday_one": [7, 1, 6, None],
            "dow": [1, 2, 7, None],
            "days": [-4, -3, 18321, None],
        }
    ).cast(pl.Int32)
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_timestamp_parts(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "timestamps.parquet"
    micros = [-1, 3_723_456_789, None]
    pl.DataFrame(
        {"t": micros}, schema={"t": pl.Datetime("us", "America/New_York")}
    ).write_parquet(path)
    df = spark.read.parquet(str(path))
    query = df.select(
        F.day("t").alias("day"),
        F.hour("t").alias("hour"),
        F.minute("t").alias("minute"),
        F.second("t").alias("second"),
        F.unix_seconds("t").alias("s"),
        F.unix_millis("t").alias("ms"),
        F.unix_micros("t").alias("us"),
    )
    expected = pl.DataFrame(
        {
            "day": [31, 1, None],
            "hour": [23, 1, None],
            "minute": [59, 2, None],
            "second": [59, 3, None],
            "s": [-1, 3723, None],
            "ms": [-1, 3_723_456, None],
            "us": micros,
        },
        schema_overrides=dict.fromkeys(["day", "hour", "minute", "second"], pl.Int32),
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)

    # EXTRACT(SECOND) returns a decimal, not the integer returned by second().
    with pytest.raises(pl.exceptions.InvalidOperationError, match="extract"):
        from_pyspark(df.select(F.extract(F.lit("SECOND"), "t").alias("s")))


def test_spark_from_epoch(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "epoch.parquet"
    pl.DataFrame({"n": [-1, 1234, None]}).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.timestamp_micros("n").alias("us"),
        F.timestamp_millis("n").alias("ms"),
    )
    expected = pl.DataFrame(
        {"us": [-1, 1234, None], "ms": [-1000, 1_234_000, None]},
        schema={"us": pl.Datetime("us", "UTC"), "ms": pl.Datetime("us", "UTC")},
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_calendar_days(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "days.parquet"
    pl.DataFrame({"days": [-1, 18320, None]}, schema={"days": pl.Int32}).write_parquet(
        path
    )
    d = F.date_from_unix_date("days")
    epoch = F.make_date(F.lit(1970), F.lit(1), F.lit(1))
    query = spark.read.parquet(str(path)).select(
        F.dayname(d).alias("day"),
        F.monthname(d).alias("month"),
        F.last_day(d).alias("last"),
        F.date_add(d, 1).alias("next"),
        F.date_sub(d, 1).alias("previous"),
        F.datediff(epoch, d).alias("diff"),
    )
    expected = pl.DataFrame(
        {
            "day": ["Wed", "Fri", None],
            "month": ["Dec", "Feb", None],
            "last": [date(1969, 12, 31), date(2020, 2, 29), None],
            "next": [date(1970, 1, 1), date(2020, 2, 29), None],
            "previous": [date(1969, 12, 30), date(2020, 2, 27), None],
            "diff": [1, -18320, None],
        },
        schema_overrides={"diff": pl.Int32},
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_make_date_components(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "components.parquet"
    pl.DataFrame(
        {"y": [2020, None], "m": [2, 1], "d": [29, 1]},
        schema={"y": pl.Int32, "m": pl.Int32, "d": pl.Int32},
    ).write_parquet(path)
    df = spark.read.parquet(str(path))
    result = from_pyspark(df.select(F.make_date("y", "m", "d").alias("date")))
    expected = pl.DataFrame({"date": [date(2020, 2, 29), None]})
    assert_frame_equal(result.collect(), expected, check_row_order=False)

    invalid = df.select(F.make_date(F.lit(2020), F.lit(2), F.lit(30)).alias("date"))
    with pytest.raises(pl.exceptions.ComputeError, match="Invalid date"):
        from_pyspark(invalid).collect()


def test_spark_temporal_truncation(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "timestamps.parquet"
    utc = pl.Datetime("us", "UTC")
    pl.DataFrame({"t": [-1, 3_723_456_789, None]}, schema={"t": utc}).write_parquet(
        path
    )
    query = spark.read.parquet(str(path)).select(
        F.trunc("t", "MON").alias("month"),
        F.trunc("t", "quarter").alias("quarter"),
        F.trunc("t", "minute").alias("invalid_date_unit"),
        F.date_trunc("week", "t").alias("week"),
        F.date_trunc("minute", "t").alias("minute"),
        F.date_trunc("millisecond", "t").alias("millis"),
        F.date_trunc("microsecond", "t").alias("micros"),
    )
    expected = pl.DataFrame(
        {
            "month": [date(1969, 12, 1), date(1970, 1, 1), None],
            "quarter": [date(1969, 10, 1), date(1970, 1, 1), None],
            "invalid_date_unit": [None, None, None],
            "week": [-259_200_000_000, -259_200_000_000, None],
            "minute": [-60_000_000, 3_720_000_000, None],
            "millis": [-1_000, 3_723_456_000, None],
            "micros": [-1, 3_723_456_789, None],
        },
        schema_overrides={
            "invalid_date_unit": pl.Date,
            **dict.fromkeys(["week", "minute", "millis", "micros"], utc),
        },
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_next_day(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "dates.parquet"
    pl.DataFrame({"d": [date(1969, 12, 28), date(1969, 12, 29), None]}).write_parquet(
        path
    )
    query = spark.read.parquet(str(path)).select(
        F.next_day("d", "monday").alias("next")
    )
    expected = pl.DataFrame({"next": [date(1969, 12, 29), date(1970, 1, 5), None]})
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)
