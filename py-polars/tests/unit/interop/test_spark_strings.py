from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.convert._spark import from_pyspark
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from pyspark.sql.connect.session import SparkSession


def test_spark_string_lengths_and_case(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "strings.parquet"
    pl.DataFrame({"s": ["😺Éa ", "e\u0301", "", None]}).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.length("s").alias("chars"),
        F.octet_length("s").alias("bytes"),
        F.bit_length("s").alias("bits"),
        F.ascii("s").alias("first"),
        F.upper("s").alias("upper"),
        F.lower("s").alias("lower"),
    )
    expected = pl.DataFrame(
        {
            "chars": [4, 2, 0, None],
            "bytes": [8, 3, 0, None],
            "bits": [64, 24, 0, None],
            "first": [ord("😺"), ord("e"), 0, None],
            "upper": ["😺ÉA ", "E\u0301", "", None],
            "lower": ["😺éa ", "e\u0301", "", None],
        },
        schema_overrides=dict.fromkeys(["chars", "bytes", "bits", "first"], pl.Int32),
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_chr(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "codes.parquet"
    pl.DataFrame({"n": [-1, 0, 233, 256, 321, None]}).write_parquet(path)
    query = spark.read.parquet(str(path)).select(F.chr("n").alias("s"))
    expected = pl.DataFrame({"s": ["", "\0", "é", "\0", "A", None]})
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_binary_lengths_and_search(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "binary.parquet"
    pl.DataFrame(
        {
            "s": [b"\xff\x00", b"\xc3\xa9", b"", None],
            "pat": [b"\xff", b"\xa9", b"", b""],
        }
    ).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.length("s").alias("length"),
        F.octet_length("s").alias("bytes"),
        F.bit_length("s").alias("bits"),
        F.contains("s", "pat").alias("contains"),
        F.startswith("s", "pat").alias("starts"),
        F.endswith("s", "pat").alias("ends"),
    )
    expected = pl.DataFrame(
        {
            "length": [2, 2, 0, None],
            "bytes": [2, 2, 0, None],
            "bits": [16, 16, 0, None],
            "contains": [True, True, True, None],
            "starts": [True, False, True, None],
            "ends": [False, True, True, None],
        },
        schema_overrides=dict.fromkeys(["length", "bytes", "bits"], pl.Int32),
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_trim(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "strings.parquet"
    pl.DataFrame(
        {"s": [" \ta\n ", "é.x.é", "abc", None], "chars": [" ", ".é", None, "a"]}
    ).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.trim("s").alias("default"),
        F.trim("s", "chars").alias("both"),
        F.btrim("s", "chars").alias("btrim"),
        F.ltrim("s", "chars").alias("left"),
        F.rtrim("s", "chars").alias("right"),
    )
    expected = pl.DataFrame(
        {
            "default": ["\ta\n", "é.x.é", "abc", None],
            "both": ["\ta\n", "x", None, None],
            "btrim": ["\ta\n", "x", None, None],
            "left": ["\ta\n ", "x.é", None, None],
            "right": [" \ta\n", "é.x", None, None],
        }
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_string_search(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "strings.parquet"
    pl.DataFrame(
        {
            "s": ["é😺.a.", "abc", "aa", "a", "", None, "a", "a"],
            "pat": [".", ".", "a", "", "", "x", None, "a"],
            "start": [4, 1, 0, 5, 1, 1, 1, None],
        }
    ).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.contains("s", "pat").alias("contains"),
        F.startswith("s", "pat").alias("starts"),
        F.endswith("s", "pat").alias("ends"),
        F.instr("s", F.col("pat")).alias("first"),
        F.position("pat", "s", "start").alias("pos"),
        F.locate(".", "s", 4).alias("dot"),
    )
    expected = pl.DataFrame(
        {
            "contains": [True, False, True, True, True, None, None, True],
            "starts": [False, False, True, True, True, None, None, True],
            "ends": [True, False, True, True, True, None, None, True],
            "first": [3, 0, 1, 1, 1, None, None, 1],
            "pos": [5, 0, 0, 1, 1, None, None, 0],
            "dot": [5, 0, 0, 0, 0, None, 0, 0],
        },
        schema_overrides=dict.fromkeys(["first", "pos", "dot"], pl.Int32),
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_substring(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "strings.parquet"
    pl.DataFrame(
        {"s": ["é😺abc"] * 6 + [None], "pos": [0, 2, -2, -6, 8, None, 1]}
    ).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.substring("s", "pos", 2).alias("part"),
        F.substr("s", "pos").alias("rest"),
        F.substring("s", 1, -2).alias("empty"),
        F.substring("s", 1, F.lit(None)).alias("null_length"),
        F.left("s", F.lit(2)).alias("left"),
        F.right("s", F.lit(2)).alias("right"),
    )
    expected = pl.DataFrame(
        {
            "part": ["é😺", "😺a", "bc", "é", "", None, None],
            "rest": ["é😺abc", "😺abc", "bc", "é😺abc", "", None, None],
            "empty": [""] * 6 + [None],
            "null_length": [None] * 7,
            "left": ["é😺"] * 6 + [None],
            "right": ["bc"] * 6 + [None],
        },
        schema_overrides={"null_length": pl.String},
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_string_pad(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "strings.parquet"
    pl.DataFrame({"s": ["😺", "é中ab", "", None]}).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.lpad("s", 3, "é").alias("left"),
        F.rpad("s", 3, "*").alias("right"),
        F.rpad("s", -1, "*").alias("empty"),
        F.rpad("s", 3, "").alias("empty_pad"),
    )
    expected = pl.DataFrame(
        {
            "left": ["éé😺", "é中a", "ééé", None],
            "right": ["😺**", "é中a", "***", None],
            "empty": ["", "", "", None],
            "empty_pad": ["😺", "é中a", "", None],
        }
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_concat(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "strings.parquet"
    pl.DataFrame(
        {"a": ["é", None, "", "x", None], "b": ["x", "y", "z", None, None]}
    ).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.concat("a", "b").alias("concat"),
        F.concat_ws(":", "a", "b").alias("ws"),
        F.concat_ws(None, "a").alias("null_sep"),  # type: ignore[arg-type]
    )
    expected = pl.DataFrame(
        {
            "concat": ["éx", None, "z", None, None],
            "ws": ["é:x", "y", ":z", "x", ""],
            "null_sep": [None] * 5,
        },
        schema_overrides={"null_sep": pl.String},
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)


def test_spark_concat_defers_binary_overload(
    spark: SparkSession, tmp_path: Path
) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "binary.parquet"
    pl.DataFrame({"s": [b"a", None]}).write_parquet(path)
    query = spark.read.parquet(str(path)).select(F.concat("s", "s").alias("result"))
    with pytest.raises(pl.exceptions.PolarsError, match="unsupported Spark binary"):
        from_pyspark(query).collect()


def test_spark_replace(spark: SparkSession, tmp_path: Path) -> None:
    from pyspark.sql.connect import functions as F

    path = tmp_path / "strings.parquet"
    pl.DataFrame(
        {
            "s": ["é.a.", "abc", "abc", "abc", None],
            "pat": [".", "", None, "b", "a"],
            "new": ["$1", "x", "a", None, "x"],
        }
    ).write_parquet(path)
    query = spark.read.parquet(str(path)).select(
        F.replace("s", "pat", "new").alias("replace"),
        F.replace("s", "pat").alias("remove"),
    )
    expected = pl.DataFrame(
        {
            "replace": ["é$1a$1", "abc", None, None, None],
            "remove": ["éa", "abc", None, "ac", None],
        }
    )
    assert_frame_equal(from_pyspark(query).collect(), expected, check_row_order=False)
