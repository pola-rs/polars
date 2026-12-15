from __future__ import annotations

import math
from typing import TYPE_CHECKING

import polars as pl
from polars.convert._spark import from_pyspark
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from pyspark.sql.connect.session import SparkSession


def test_spark_remainder(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "numbers.parquet"
    df = pl.DataFrame(
        {"x": [-7, -7, 7, 7, -(2**31), None], "y": [3, -3, 3, -3, -1, 3]},
        schema={"x": pl.Int32, "y": pl.Int32},
    )
    df.write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        "x",
        "y",
        (F.col("x") % F.col("y")).alias("integer"),
        (F.col("x") % -2.5).alias("floating"),
    )
    expected = df.with_columns(
        pl.Series("integer", [-1, -1, 1, 1, 0, None], dtype=pl.Int32),
        pl.Series("floating", [-2.0, -2.0, 2.0, 2.0, -0.5, None]),
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_pmod(spark: SparkSession) -> None:
    from pyspark.sql.connect import functions as F

    query = spark.range(-5, 6, 5).select(
        F.pmod("id", F.lit(3)).alias("positive"),
        F.pmod("id", F.lit(-3)).alias("negative"),
    )
    expected = pl.DataFrame({"positive": [1, 0, 2], "negative": [-2, 0, 2]})
    assert_frame_equal(from_pyspark(query).collect(), expected)


def test_spark_bitwise(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "bits.parquet"
    pl.DataFrame({"x": [-1, 0, 2, None]}, schema={"x": pl.Int32}).write_parquet(path)
    x = F.col("x")
    query = spark.read.parquet(str(path)).select(
        F.bit_count(x).alias("count"),
        F.bitwise_not(x).alias("not"),
        x.bitwiseAND(1).alias("and"),
        x.bitwiseOR(1).alias("or"),
        x.bitwiseXOR(1).alias("xor"),
    )
    expected = pl.DataFrame(
        {
            "count": [64, 0, 1, None],
            "not": [0, -1, -3, None],
            "and": [1, 0, 0, None],
            "or": [-1, 1, 3, None],
            "xor": [-2, 1, 3, None],
        }
    ).cast(pl.Int32)
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_unary_math(spark: SparkSession) -> None:
    from pyspark.sql.connect import functions as F

    query = spark.range(-2, 3, 2).select(
        F.abs("id").alias("abs"),
        (-F.col("id")).alias("negative"),
        F.sign("id").alias("sign"),
        F.atan2("id", F.lit(0)).alias("angle"),
        F.atan2(F.lit(-0.0), F.lit(-1.0)).alias("negative_axis"),
    )
    expected = pl.DataFrame(
        {
            "abs": [2, 0, 2],
            "negative": [2, 0, -2],
            "sign": [-1.0, 0.0, 1.0],
            "angle": [-math.pi / 2, 0.0, math.pi / 2],
            "negative_axis": [math.pi] * 3,
        }
    )
    assert_frame_equal(from_pyspark(query).collect(), expected)


def test_spark_log_domains(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "logs.parquet"
    values = [-1.0, -0.5, 0.0, 2.0, math.nan, None]
    pl.DataFrame({"x": values}, schema={"x": pl.Float32}).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.ln("x").alias("ln"),
        F.log(2.0, "x").alias("log"),
        F.log(0.5, "x").alias("fractional_base"),
        F.log(-1.0, "x").alias("invalid_base"),
        F.log1p("x").alias("log1p"),
    )
    expected = pl.DataFrame(
        {
            "ln": [None, None, None, math.log(2), math.nan, None],
            "log": [None, None, None, 1.0, math.nan, None],
            "fractional_base": [None, None, None, -1.0, math.nan, None],
            "invalid_base": pl.Series([None] * len(values), dtype=pl.Float64),
            "log1p": [None, math.log(0.5), 0.0, math.log(3), math.nan, None],
        }
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_rounding(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "rounding.parquet"
    values = [-1.5, -0.5, 1.5, 2.5, math.nan, None]
    pl.DataFrame({"x": values}, schema={"x": pl.Float32}).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.ceil("x").alias("ceil"),
        F.floor("x").alias("floor"),
        F.rint("x").alias("rint"),
        F.ceil(F.lit(2**60 + 1)).alias("large"),
    )
    expected = pl.DataFrame(
        {
            "ceil": [-1, 0, 2, 3, 0, None],
            "floor": [-2, -1, 1, 2, 0, None],
            "rint": [-2.0, 0.0, 2.0, 2.0, math.nan, None],
            "large": [2**60 + 1] * len(values),
        }
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_double_math(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "double.parquet"
    values = [-1.0, 0.0, 1.0, 2.0, math.nan, None]
    pl.DataFrame({"x": values}, schema={"x": pl.Float32}).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.sqrt("x").alias("sqrt"),
        F.signum("x").alias("signum"),
        F.acosh("x").alias("acosh"),
        F.atanh("x").alias("atanh"),
    )
    expected = pl.DataFrame(
        {
            "sqrt": [math.nan, 0.0, 1.0, math.sqrt(2), math.nan, None],
            "signum": [-1.0, 0.0, 1.0, 1.0, math.nan, None],
            "acosh": [math.nan, math.nan, 0.0, math.acosh(2), math.nan, None],
            "atanh": [-math.inf, 0.0, math.inf, math.nan, math.nan, None],
        }
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_power_and_try_divide(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "binary.parquet"
    df = pl.DataFrame(
        {
            "x": [1.0, -1.0, 0.0, 2.0, -math.inf, math.nan, None],
            "y": [math.nan, math.inf, -0.0, -1.0, 0.5, 0.0, math.nan],
        }
    ).cast(pl.Float32)
    df.write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.pow("x", "y").alias("pow"),
        F.pow("x", 0.5).alias("half"),
        F.pow("x", 0.0).alias("zero"),
        F.pow(1.0, F.lit(None)).alias("null_exponent"),
        F.try_divide("x", "y").alias("quotient"),
    )
    expected = pl.DataFrame(
        {
            "pow": [math.nan, math.nan, 1.0, 0.5, math.inf, 1.0, None],
            "half": [1.0, math.nan, 0.0, math.sqrt(2), math.inf, math.nan, None],
            "zero": [1.0] * 6 + [None],
            "null_exponent": pl.Series([None] * df.height, dtype=pl.Float64),
            "quotient": [math.nan, 0.0, None, -2.0, -math.inf, None, None],
        }
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)
