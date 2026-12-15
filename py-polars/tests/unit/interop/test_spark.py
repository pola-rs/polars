from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars._plr import PyLazyFrame
from polars.convert._spark import from_pyspark
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from pyspark.sql.connect.session import SparkSession


def test_spark_parquet(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "orders.parquet"
    query = (
        spark.read.parquet(str(path))
        .filter(F.col("amount") > 100)
        .groupBy(F.col("country"))
        .agg(F.sum("amount").alias("total"), F.count("*").alias("n"))
    )
    lf = from_pyspark(query)
    # Translation must not try to read the file, even for its schema.
    pl.DataFrame(
        {"country": ["a", "a", "a", "b", "c"], "amount": [101, 100, 103, None, 200]}
    ).write_parquet(path)
    expected = pl.DataFrame({"country": ["a", "c"], "total": [204, 200], "n": [2, 1]})
    assert_frame_equal(lf.collect(), expected, check_row_order=False)


def test_spark_nested_functions(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "events.parquet"
    query = spark.read.parquet(str(path)).select(
        F.sqrt(F.length(F.trim(F.coalesce("label", F.lit("null"))))).alias("root"),
        F.array(F.year("d"), F.month("d")).alias("calendar"),
        F.when(F.isnull("label"), 1)
        .when(F.length("label") > 0, 2)
        .otherwise(3)
        .alias("bucket"),
    )
    lf = from_pyspark(query)
    pl.DataFrame(
        {
            "label": ["  ABCD ", "é", None, " x ", ""],
            "d": [date(2020, 2, 29), None, date(1999, 12, 31), None, date(2021, 9, 10)],
        }
    ).write_parquet(path)
    expected = pl.DataFrame(
        {
            "root": [2.0, 1.0, 2.0, 1.0, 0.0],
            "calendar": [[2020, 2], [None, None], [1999, 12], [None, None], [2021, 9]],
            "bucket": [2, 2, 1, 2, 3],
        },
        schema_overrides={"calendar": pl.List(pl.Int32), "bucket": pl.Int32},
    )
    assert_frame_equal(lf.collect(), expected, check_row_order=False)


def test_spark_range(spark: SparkSession) -> None:
    from pyspark.sql.connect import functions as F

    df = spark.range(7, -1, -2)
    query = df.select("id", (F.col("id") + 2).alias("plus")).limit(2)
    expected = pl.DataFrame({"id": [7, 5], "plus": [9, 7]})
    assert_frame_equal(from_pyspark(query).collect(), expected)


def test_spark_global_aggregate(spark: SparkSession) -> None:
    from pyspark.sql.connect import functions as F

    query = spark.range(0).agg(F.count("id").alias("n"), F.sum("id").alias("total"))
    expected = pl.DataFrame(
        {"n": [0], "total": [None]}, schema_overrides={"total": pl.Int64}
    )
    assert_frame_equal(from_pyspark(query).collect(), expected)

    query = spark.range(5).agg(F.sum("id"), F.count("*"), F.avg("id"))
    expected = pl.DataFrame({"sum(id)": [10], "count(1)": [5], "avg(id)": [2.0]})
    assert_frame_equal(from_pyspark(query).collect(), expected)


def test_spark_literal_projection(spark: SparkSession) -> None:
    from pyspark.sql.connect import functions as F

    query = spark.range(3).select(F.lit(42).alias("constant"))
    expected = pl.DataFrame({"constant": [42] * 3}, schema={"constant": pl.Int32})
    assert_frame_equal(from_pyspark(query).collect(), expected)


def test_spark_unsupported(spark: SparkSession) -> None:
    from pyspark.sql.connect import functions as F

    with pytest.raises(pl.exceptions.InvalidOperationError, match="SQL expression"):
        from_pyspark(spark.range(3).filter("id > 0"))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="distinct"):
        from_pyspark(spark.range(3).agg(F.sum_distinct("id").alias("s")))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="options"):
        from_pyspark(spark.read.option("mergeSchema", "true").parquet("orders.parquet"))


@pytest.mark.skipif(
    not hasattr(PyLazyFrame, "from_spark_plan"), reason="requires polars-python/spark"
)
def test_spark_invalid_plan() -> None:
    with pytest.raises(pl.exceptions.InvalidOperationError, match="decode"):
        PyLazyFrame.from_spark_plan(b"\xff")
    proto = pytest.importorskip("pyspark.sql.connect.proto")
    plan = proto.Plan(root=proto.Relation(filter=proto.Filter()))
    with pytest.raises(pl.exceptions.InvalidOperationError, match=r"filter\.input"):
        PyLazyFrame.from_spark_plan(plan.SerializeToString())
    plan = proto.Plan(root=proto.Relation(range=proto.Range(step=0)))
    with pytest.raises(pl.exceptions.InvalidOperationError, match="step"):
        PyLazyFrame.from_spark_plan(plan.SerializeToString())

    plan = proto.Plan()
    project = plan.root.project
    project.input.common.plan_id = 1
    project.input.range.step = 1
    column = project.expressions.add().unresolved_attribute
    column.unparsed_identifier = "id"
    column.plan_id = 2
    with pytest.raises(pl.exceptions.InvalidOperationError, match="different input"):
        PyLazyFrame.from_spark_plan(plan.SerializeToString())
