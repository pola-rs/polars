from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.convert._spark import from_pyspark
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from pyspark.sql.connect.session import SparkSession


def test_spark_isin(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F
    from pyspark.sql.connect.functions.builtin import _invoke_function

    path = tmp_path / "values.parquet"
    nan = float("nan")
    pl.DataFrame(
        {"x": [1.0, 2.0, None, nan], "y": [None, 1.0, 2.0, nan]}
    ).write_parquet(path)
    x = F.col("x")
    source = spark.read.parquet(str(path))
    with_null = x.isin(1.0, None)
    query = source.select(
        with_null.alias("with_null"),
        x.isin(1.0, F.col("y")).alias("with_column"),
        (with_null & F.lit(False)).alias("and_false"),
        (with_null | F.lit(False)).alias("or_false"),
        # PySpark's `~` emits `not`, while Scala emits `!`.
        _invoke_function("!", x.isin(1.0, nan)).alias("negated"),
    )
    expected = pl.DataFrame(
        {
            "with_null": [True, None, None, None],
            "with_column": [True, False, None, True],
            "and_false": [False] * 4,
            "or_false": [True, None, None, None],
            "negated": [False, True, None, False],
        }
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)
    assert_frame_equal(
        from_pyspark(source.select(x.isin().alias("empty"))).collect(),
        pl.DataFrame({"empty": [False] * 4}),
    )
    assert_frame_equal(
        from_pyspark(source.filter(x < 0).select(x.isin().alias("empty"))).collect(),
        pl.DataFrame(schema={"empty": pl.Boolean}),
    )


def test_spark_coalesce(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "values.parquet"
    nan = float("nan")
    pl.DataFrame(
        {"x": [None, nan, 3.0, None, 4.0], "y": [None, 1, 2, 4, None]}
    ).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.coalesce(F.lit(None), "x", "y", F.lit(7)).alias("first"),
        F.nvl("x", "y").alias("nvl"),
        F.ifnull("y", F.lit(7)).alias("ifnull"),
        F.nvl2("x", "y", F.lit(-1)).alias("nvl2"),
        F.coalesce("y").alias("unchanged"),
        F.coalesce(F.lit(None), F.lit(None)).alias("all_null"),
    )
    expected = pl.DataFrame(
        {
            "first": [7.0, nan, 3.0, 4.0, 4.0],
            "nvl": [None, nan, 3.0, 4.0, 4.0],
            "ifnull": [7, 1, 2, 4, 7],
            "nvl2": [-1, 1, 2, -1, None],
            "unchanged": [None, 1, 2, 4, None],
            "all_null": [None] * 5,
        }
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_null_comparisons(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "values.parquet"
    nan = float("nan")
    pl.DataFrame(
        {"x": [None, None, nan, nan, 1.0, 2.0], "y": [None, 7.0, nan, 4.0, 1.0, None]}
    ).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.equal_null("x", "y").alias("equal"),
        F.nullif("x", "y").alias("nullif"),
        F.nullif(F.lit(2), "x").alias("integer"),
        F.isnan("x").alias("nan"),
    )
    expected = pl.DataFrame(
        {
            "equal": [True, False, True, False, True, False],
            "nullif": [None, None, None, nan, None, 2.0],
            "integer": [2, 2, 2, 2, 2, None],
            "nan": [False, False, True, True, False, False],
        },
        schema_overrides={"integer": pl.Int32},
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_when(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "values.parquet"
    pl.DataFrame({"x": [None, 1, 2, 4]}).write_parquet(path)
    x = F.col("x")
    query = spark.read.parquet(str(path)).select(
        F.when(x < 2, 1).when(x.isin(1, 2), 2).otherwise(3).alias("explicit"),
        F.when(x < 2, 0).when(x < 3, x).alias("implicit"),
        F.when(x.isNull(), F.coalesce(x, F.lit(1.5))).otherwise(x).alias("mixed"),
    )
    expected = pl.DataFrame(
        {
            "explicit": [3, 1, 2, 3],
            "implicit": [None, 0, 2, None],
            "mixed": [1.5, 1.0, 2.0, 4.0],
        },
        schema_overrides={"explicit": pl.Int32},
    )
    plan = from_pyspark(query)
    assert_frame_equal(plan.collect(), expected, check_row_order=False)
    restored = pl.LazyFrame.deserialize(plan.serialize())
    assert_frame_equal(restored.collect(), expected, check_row_order=False)


def test_spark_unsupported_conditional_branches(spark: SparkSession) -> None:
    from pyspark.sql.connect import functions as F

    x = F.col("id")
    for expr in (
        F.when(x == 0, 0).otherwise(1 / x),
        F.when(x == 0, 0).when(1 / x > 0, 1),
        F.when(x == 0, 0).when(F.length(1 / x) > 0, 1),
        F.coalesce(x, 1 / x),
        F.nullif(x, 1 / x),
    ):
        with pytest.raises(pl.exceptions.InvalidOperationError, match="conditional"):
            from_pyspark(spark.range(2).select(expr.alias("result")))
