from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from polars.convert._spark import from_pyspark
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from pyspark.sql.connect.session import SparkSession


def test_spark_array_construction(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "arrays.parquet"
    ints = pl.List(pl.Int32)
    pl.DataFrame(
        {"xs": [[2, None, 2], [], None], "value": [None, 4, 5], "n": [2, -1, None]},
        schema={"xs": ints, "value": pl.Int32, "n": pl.Int32},
    ).write_parquet(path)
    result = spark.read.parquet(str(path)).select(
        F.array().alias("empty"),
        F.array("xs", "xs").alias("nested"),
        F.array_append("xs", F.col("value")).alias("append"),
        F.array_prepend("xs", F.col("value")).alias("prepend"),
        F.array_repeat("value", "n").alias("repeat"),
    )
    expected = pl.DataFrame(
        {
            "empty": [[], [], []],
            "nested": [[[2, None, 2], [2, None, 2]], [[], []], [None, None]],
            "append": [[2, None, 2, None], [4], None],
            "prepend": [[None, 2, None, 2], [4], None],
            "repeat": [[None, None], [], None],
        },
        schema={
            "empty": pl.List(pl.Null),
            "nested": pl.List(ints),
            "append": ints,
            "prepend": ints,
            "repeat": ints,
        },
    )
    assert_frame_equal(from_pyspark(result).collect(), expected, check_row_order=False)


def test_spark_array_order_and_nulls(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "arrays.parquet"
    ints = pl.List(pl.Int32)
    nan = float("nan")
    pl.DataFrame(
        {
            "xs": [[3, None, 2, 1, 2, None], [], None, [None]],
            "floats": [[1.0, nan, None], [], None, [nan]],
        },
        schema={"xs": ints, "floats": pl.List(pl.Float32)},
    ).write_parquet(path)
    xs = spark.read.parquet(str(path))
    result = xs.select(
        F.array_compact("xs").alias("compact"),
        F.array_distinct("xs").alias("distinct"),
        F.array_sort("xs").alias("sort"),
        F.sort_array("xs").alias("asc"),
        F.sort_array("xs", asc=False).alias("desc"),
        F.array_min("xs").alias("min"),
        F.array_max("xs").alias("max"),
        F.array_size("xs").alias("size"),
        F.array_min("floats").alias("float_min"),
        F.array_max("floats").alias("float_max"),
    )
    expected = pl.DataFrame(
        {
            "compact": [[3, 2, 1, 2], [], None, []],
            "distinct": [[3, None, 2, 1], [], None, [None]],
            "sort": [[1, 2, 2, 3, None, None], [], None, [None]],
            "asc": [[None, None, 1, 2, 2, 3], [], None, [None]],
            "desc": [[3, 2, 2, 1, None, None], [], None, [None]],
            "min": [1, None, None, None],
            "max": [3, None, None, None],
            "size": [6, 0, None, 1],
            "float_min": [1.0, None, None, nan],
            "float_max": [nan, None, None, nan],
        },
        schema=dict.fromkeys(["compact", "distinct", "sort", "asc", "desc"], ints)
        | dict.fromkeys(["min", "max", "size"], pl.Int32)
        | dict.fromkeys(["float_min", "float_max"], pl.Float32),
    )
    assert_frame_equal(from_pyspark(result).collect(), expected, check_row_order=False)


def test_spark_array_lookup(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "arrays.parquet"
    pl.DataFrame(
        {
            "xs": [[1, 2, 2], [None, 2], [None], [], None, [1]],
            "i": [-1, 1, 4, 0, 0, None],
        },
        schema={"xs": pl.List(pl.Int32), "i": pl.Int32},
    ).write_parquet(path)
    result = spark.read.parquet(str(path)).select(
        F.get("xs", F.col("i")).alias("get"),
        F.array_contains("xs", 2).alias("contains"),
        F.array_position("xs", 2).alias("position"),
    )
    expected = pl.DataFrame(
        {
            "get": [None, 2, None, None, None, None],
            "contains": [True, True, None, False, None, False],
            "position": [2, 2, 0, 0, None, 0],
        },
        schema={"get": pl.Int32, "contains": pl.Boolean, "position": pl.Int64},
    )
    assert_frame_equal(from_pyspark(result).collect(), expected, check_row_order=False)


def test_spark_array_sets(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "arrays.parquet"
    ints = pl.List(pl.Int32)
    pl.DataFrame(
        {
            "xs": [[2, 3, 1, 3, None, 4], [None], [], None, [3], [None]],
            "ys": [[1, 2], [None], [None], [1], None, []],
        },
        schema={"xs": ints, "ys": ints},
    ).write_parquet(path)
    rhs = F.array(F.lit(1), F.lit(2))
    result = spark.read.parquet(str(path)).select(
        F.array_except("xs", "ys").alias("except"),
        F.array_intersect("xs", rhs).alias("intersect"),
        F.array_union("xs", rhs).alias("union"),
        F.array_remove("xs", 2).alias("remove"),
        F.arrays_overlap("xs", rhs).alias("overlap"),
        F.arrays_overlap("xs", "ys").alias("overlap_cols"),
    )
    expected = pl.DataFrame(
        {
            "except": [[3, None, 4], [], [], None, None, [None]],
            "intersect": [[2, 1], [], [], None, [], []],
            "union": [
                [2, 3, 1, None, 4],
                [None, 1, 2],
                [1, 2],
                None,
                [3, 1, 2],
                [None, 1, 2],
            ],
            "remove": [[3, 1, 3, None, 4], [None], [], None, [3], [None]],
            "overlap": [True, None, False, None, False, None],
            "overlap_cols": [True, None, False, None, None, False],
        },
        schema=dict.fromkeys(["except", "intersect", "union", "remove"], ints)
        | dict.fromkeys(["overlap", "overlap_cols"], pl.Boolean),
    )
    assert_frame_equal(from_pyspark(result).collect(), expected, check_row_order=False)


def test_spark_array_set_element_types(spark: SparkSession) -> None:
    from pyspark.sql.connect import functions as F

    left = F.lit([[1], [2], [1]])
    right = F.lit([[2]])
    query = spark.range(1).select(
        F.array_intersect(left, right).alias("nested"),
        F.array_except(left, right).alias("except"),
        F.arrays_overlap(left, right).alias("overlap"),
        F.array_intersect(F.lit([True, False]), F.lit([True])).alias("bools"),
        F.array_intersect(F.array(), F.array()).alias("empty"),
        F.arrays_overlap(F.array(), F.array()).alias("disjoint"),
    )
    expected = pl.DataFrame(
        {
            "nested": [[[2]]],
            "except": [[[1]]],
            "overlap": [True],
            "bools": [[True]],
            "empty": [[]],
            "disjoint": [False],
        },
        schema_overrides=dict.fromkeys(
            ["nested", "except"], pl.List(pl.List(pl.Int32))
        ),
    )
    assert_frame_equal(from_pyspark(query).collect(), expected)


def test_spark_array_flatten_and_join(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "arrays.parquet"
    ints = pl.List(pl.Int32)
    pl.DataFrame(
        {
            "nested": [[[1, None], [], [2]], [None, [3]], [], None],
            "xs": [[1, None, 2], [None], [], None],
        },
        schema={"nested": pl.List(ints), "xs": ints},
    ).write_parquet(path)
    result = spark.read.parquet(str(path)).select(
        F.flatten("nested").alias("flat"),
        F.array_join("xs", ";").alias("join"),
        F.array_join("xs", ";", "?").alias("replace"),
    )
    expected = pl.DataFrame(
        {
            "flat": [[1, None, 2], None, [], None],
            "join": ["1;2", "", "", None],
            "replace": ["1;?;2", "?", "", None],
        },
        schema={"flat": ints, "join": pl.String, "replace": pl.String},
    )
    assert_frame_equal(from_pyspark(result).collect(), expected, check_row_order=False)
