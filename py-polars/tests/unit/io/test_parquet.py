from __future__ import annotations

import base64
import decimal
import functools
import io
import math
import re
import subprocess
import sys
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from itertools import chain
from typing import TYPE_CHECKING, Any, Literal, cast
from zoneinfo import ZoneInfo

import fsspec
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from hypothesis import given
from hypothesis import strategies as st

import polars as pl
from polars._utils.polars_version import get_polars_build_commit
from polars._utils.various import parse_version
from polars.testing import assert_frame_equal, assert_series_equal
from polars.testing.parametric import column, dataframes
from polars.testing.parametric.strategies.core import series

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from polars._typing import (
        EngineType,
        ParallelStrategy,
        ParquetCompression,
        ParquetMetadata,
        ParquetMetadataContext,
        TimeUnit,
    )
    from tests.conftest import PlMonkeyPatch
    from tests.unit.conftest import MemoryUsage


def test_round_trip(df: pl.DataFrame) -> None:
    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


def test_scan_round_trip(df: pl.DataFrame) -> None:
    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)
    assert_frame_equal(pl.scan_parquet(f).collect(), df)
    f.seek(0)
    assert_frame_equal(pl.scan_parquet(f).head().collect(), df.head())


COMPRESSIONS = [
    "lz4",
    "uncompressed",
    "snappy",
    "gzip",
    "brotli",
    "zstd",
]


@pytest.mark.write_disk
def test_write_parquet_using_pyarrow_9753(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    df = pl.DataFrame({"a": [1, 2, 3]})
    df.write_parquet(
        tmp_path / "test.parquet",
        compression="zstd",
        statistics=True,
        use_pyarrow=True,
        pyarrow_options={"coerce_timestamps": "us"},
    )


@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_write_parquet_using_pyarrow_write_to_dataset_with_partitioning(
    tmp_path: Path,
    compression: ParquetCompression,
) -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "partition_col": ["one", "two", "two"]})
    path_to_write = tmp_path / "test_folder"
    path_to_write.mkdir(exist_ok=True)
    df.write_parquet(
        file=path_to_write,
        statistics=True,
        use_pyarrow=True,
        row_group_size=128,
        pyarrow_options={
            "partition_cols": ["partition_col"],
            "compression": compression,
        },
    )

    # cast is necessary as pyarrow writes partitions as categorical type
    read_df = pl.read_parquet(path_to_write, use_pyarrow=True).with_columns(
        pl.col("partition_col").cast(pl.String)
    )
    assert_frame_equal(df, read_df)


@pytest.fixture
def small_parquet_path(io_files_path: Path) -> Path:
    return io_files_path / "small.parquet"


@pytest.mark.parametrize("compression", COMPRESSIONS)
@pytest.mark.parametrize("use_pyarrow", [True, False])
def test_to_from_buffer(
    df: pl.DataFrame, compression: ParquetCompression, use_pyarrow: bool
) -> None:
    df = df[["list_str"]]
    buf = io.BytesIO()
    df.write_parquet(buf, compression=compression, use_pyarrow=use_pyarrow)
    buf.seek(0)
    read_df = pl.read_parquet(buf, use_pyarrow=use_pyarrow)
    assert_frame_equal(df, read_df, categorical_as_str=True)


@pytest.mark.parametrize("use_pyarrow", [True, False])
@pytest.mark.parametrize("rechunk_and_expected_chunks", [(True, 1), (False, 3)])
@pytest.mark.may_fail_cloud  # reason: chunking
def test_read_parquet_respects_rechunk_16416(
    use_pyarrow: bool, rechunk_and_expected_chunks: tuple[bool, int]
) -> None:
    # Create a dataframe with 3 chunks. The values have to differ: concatenating
    # chunks that hold the same single value keeps them as one scalar column.
    df = pl.concat([pl.DataFrame({"a": [i]}) for i in range(3)])
    buf = io.BytesIO()
    df.write_parquet(buf, row_group_size=1)
    buf.seek(0)

    rechunk, expected_chunks = rechunk_and_expected_chunks
    result = pl.read_parquet(buf, use_pyarrow=use_pyarrow)

    if rechunk:
        result = result.rechunk()

    assert result.n_chunks() == expected_chunks


@pytest.mark.write_disk
@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_to_from_file(
    df: pl.DataFrame, compression: ParquetCompression, tmp_path: Path
) -> None:
    tmp_path.mkdir(exist_ok=True)

    file_path = tmp_path / "small.avro"
    df.write_parquet(file_path, compression=compression)
    read_df = pl.read_parquet(file_path)
    assert_frame_equal(df, read_df, categorical_as_str=True)


def test_select_columns() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": [True, False, True], "c": ["a", "b", "c"]})
    expected = pl.DataFrame({"b": [True, False, True], "c": ["a", "b", "c"]})

    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)

    read_df = pl.read_parquet(f, columns=["b", "c"], use_pyarrow=False)
    assert_frame_equal(expected, read_df)


def test_select_projection() -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": [True, False, True], "c": ["a", "b", "c"]})
    expected = pl.DataFrame({"b": [True, False, True], "c": ["a", "b", "c"]})
    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)

    read_df = pl.read_parquet(f, columns=[1, 2], use_pyarrow=False)
    assert_frame_equal(expected, read_df)


@pytest.mark.parametrize("compression", COMPRESSIONS)
@pytest.mark.parametrize("use_pyarrow", [True, False])
def test_parquet_datetime(compression: ParquetCompression, use_pyarrow: bool) -> None:
    # This failed because parquet writers cast datetime to Date
    f = io.BytesIO()
    data = {
        "datetime": [  # unix timestamp in ms
            1618354800000,
            1618354740000,
            1618354680000,
            1618354620000,
            1618354560000,
        ],
        "value1": [73.1999969482, 71.0999984741, 74.5, 69.5999984741, 69.6999969482],
        "value2": [59.5999984741, 61.0, 62.2999992371, 56.9000015259, 60.0],
    }
    df = pl.DataFrame(data)
    df = df.with_columns(df["datetime"].cast(pl.Datetime))

    df.write_parquet(f, use_pyarrow=use_pyarrow, compression=compression)
    f.seek(0)
    read = pl.read_parquet(f)
    assert_frame_equal(read, df)


def test_nested_parquet() -> None:
    f = io.BytesIO()
    data = [
        {"a": [{"b": 0}]},
        {"a": [{"b": 1}, {"b": 2}]},
    ]
    df = pd.DataFrame(data)
    df.to_parquet(f)

    read = pl.read_parquet(f, use_pyarrow=True)
    assert read.columns == ["a"]
    assert isinstance(read.dtypes[0], pl.datatypes.List)
    assert isinstance(read.dtypes[0].inner, pl.datatypes.Struct)


@pytest.mark.write_disk
def test_glob_parquet(df: pl.DataFrame, tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "small.parquet"
    df.write_parquet(file_path)

    path_glob = tmp_path / "small*.parquet"
    assert pl.read_parquet(path_glob).shape == (3, df.width)
    assert pl.scan_parquet(path_glob).collect().shape == (3, df.width)


def test_chunked_round_trip() -> None:
    df1 = pl.DataFrame(
        {
            "a": [1] * 2,
            "l": [[1] for j in range(2)],
        }
    )
    df2 = pl.DataFrame(
        {
            "a": [2] * 3,
            "l": [[2] for j in range(3)],
        }
    )

    df = df1.vstack(df2)

    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


@pytest.mark.write_disk
def test_lazy_self_join_file_cache_prop_3979(df: pl.DataFrame, tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    file_path = tmp_path / "small.parquet"
    df.write_parquet(file_path)

    a = pl.scan_parquet(file_path)
    b = pl.DataFrame({"a": [1]}).lazy()

    expected_shape = (3, df.width + b.collect_schema().len())
    assert a.join(b, how="cross").collect().shape == expected_shape
    assert b.join(a, how="cross").collect().shape == expected_shape


def test_recursive_logical_type() -> None:
    df = pl.DataFrame({"str": ["A", "B", "A", "B", "C"], "group": [1, 1, 2, 1, 2]})
    df = df.with_columns(pl.col("str").cast(pl.Categorical))

    df_groups = df.group_by("group").agg([pl.col("str").alias("cat_list")])
    f = io.BytesIO()
    df_groups.write_parquet(f, use_pyarrow=True)
    f.seek(0)
    read = pl.read_parquet(f, use_pyarrow=True)
    assert read.dtypes == [pl.Int64, pl.List(pl.Categorical)]
    assert read.shape == (2, 2)


def test_nested_dictionary() -> None:
    df = (
        pl.DataFrame({"str": ["A", "B", "A", "B", "C"], "group": [1, 1, 2, 1, 2]})
        .with_columns(pl.col("str").cast(pl.Categorical))
        .group_by("group")
        .agg([pl.col("str").alias("cat_list")])
    )
    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)

    read_df = pl.read_parquet(f)
    assert_frame_equal(df, read_df)


def test_row_group_size_saturation() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    f = io.BytesIO()

    # request larger chunk than rows in df
    df.write_parquet(f, row_group_size=1024)
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


def test_nested_sliced() -> None:
    for df in [
        pl.Series([[1, 2], [3, 4], [5, 6]]).slice(2, 2).to_frame(),
        pl.Series([[None, 2], [3, 4], [5, 6]]).to_frame(),
        pl.Series([[None, 2], [3, 4], [5, 6]]).slice(2, 2).to_frame(),
        pl.Series([["a", "a"], ["", "a"], ["c", "de"]]).slice(3, 2).to_frame(),
        pl.Series([[None, True], [False, False], [True, True]]).slice(2, 2).to_frame(),
    ]:
        f = io.BytesIO()
        df.write_parquet(f)
        f.seek(0)
        assert_frame_equal(pl.read_parquet(f), df)


def test_parquet_5795() -> None:
    df_pd = pd.DataFrame(
        {
            "a": [
                "V",
                "V",
                "V",
                "V",
                "V",
                "V",
                "V",
                "V",
                "V",
                "V",
                "V",
                "V",
                "V",
                "V",
                None,
                None,
                None,
                None,
                None,
                None,
            ]
        }
    )
    f = io.BytesIO()
    df_pd.to_parquet(f)
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), pl.from_pandas(df_pd))


def test_parquet_nesting_structs_list() -> None:
    f = io.BytesIO()
    df = pl.from_records(
        [
            {
                "id": 1,
                "list_of_structs_col": [
                    {"a": 10, "b": [10, 11, 12]},
                    {"a": 11, "b": [13, 14, 15]},
                ],
            },
            {
                "id": 2,
                "list_of_structs_col": [
                    {"a": 44, "b": [12]},
                ],
            },
        ]
    )

    df.write_parquet(f)
    f.seek(0)

    assert_frame_equal(pl.read_parquet(f), df)


def test_parquet_nested_dictionaries_6217() -> None:
    _type = pa.dictionary(pa.int64(), pa.string())

    fields = [("a_type", _type)]
    struct_type = pa.struct(fields)

    col1 = pa.StructArray.from_arrays(
        [pa.DictionaryArray.from_arrays([0, 0, 1], ["A", "B"])],
        fields=struct_type,
    )

    table = pa.table({"Col1": col1})

    df = pl.from_arrow(table)

    f = io.BytesIO()
    import pyarrow.parquet as pq

    pq.write_table(table, f, compression="snappy")
    f.seek(0)
    read = pl.read_parquet(f)
    assert_frame_equal(read, df)  # type: ignore[arg-type]


@pytest.mark.write_disk
def test_head_union(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    df1 = pl.DataFrame({"a": [0, 1, 2], "b": [1, 2, 3]})
    df2 = pl.DataFrame({"a": [3, 4, 5], "b": [4, 5, 6]})

    file_path_1 = tmp_path / "df_fetch_1.parquet"
    file_path_2 = tmp_path / "df_fetch_2.parquet"
    file_path_glob = tmp_path / "df_fetch_*.parquet"

    df1.write_parquet(file_path_1)
    df2.write_parquet(file_path_2)

    result_one = pl.scan_parquet(file_path_1).head(1).collect()
    result_glob = pl.scan_parquet(file_path_glob).head(1).collect()

    expected = pl.DataFrame({"a": [0], "b": [1]})
    assert_frame_equal(result_one, expected)

    # Both fetch 1 per file or 1 per dataset would be ok, as we don't guarantee anything
    # currently we have one per dataset.
    expected = pl.DataFrame({"a": [0], "b": [1]})
    assert_frame_equal(result_glob, expected)


@pytest.mark.slow
def test_struct_pyarrow_dataset_5796(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    num_rows = 2**17 + 1

    df = pl.from_records([{"id": i, "nested": {"a": i}} for i in range(num_rows)])
    file_path = tmp_path / "out.parquet"
    df.write_parquet(file_path, use_pyarrow=True)
    tbl = ds.dataset(file_path).to_table()
    result = pl.from_arrow(tbl)

    assert_frame_equal(result, df)  # type: ignore[arg-type]


@pytest.mark.slow
@pytest.mark.parametrize("case", [1048576, 1048577])
def test_parquet_chunks_545(case: int) -> None:
    f = io.BytesIO()
    # repeat until it has case instances
    values: list[Any] = [1.0, pd.to_datetime("2010-10-10")]
    df = pd.DataFrame(np.tile(values, [case, 1]), columns=["floats", "dates"])

    # write as parquet
    df.to_parquet(f)
    f.seek(0)

    # read it with polars
    polars_df = pl.read_parquet(f)
    assert_frame_equal(pl.DataFrame(df), polars_df)


def test_nested_null_roundtrip() -> None:
    f = io.BytesIO()
    df = pl.DataFrame(
        {
            "experiences": [
                [
                    {"company": "Google", "years": None},
                    {"company": "Facebook", "years": None},
                ],
            ]
        }
    )

    df.write_parquet(f)
    f.seek(0)
    df_read = pl.read_parquet(f)
    assert_frame_equal(df_read, df)


def test_parquet_nested_list_pandas() -> None:
    # pandas/pyarrow writes as nested null dict
    df_pd = pd.DataFrame({"listcol": [[] * 10]})
    f = io.BytesIO()
    df_pd.to_parquet(f)
    f.seek(0)
    df = pl.read_parquet(f)
    assert df.dtypes == [pl.List(pl.Null)]
    assert df.to_dict(as_series=False) == {"listcol": [[]]}


def test_parquet_cat_roundtrip() -> None:
    f = io.BytesIO()

    df = pl.DataFrame({"a": ["a", "b", "c", "d"]}).with_columns(
        pl.col("a").cast(pl.Categorical)
    )

    df.write_parquet(f, row_group_size=2)
    f.seek(0)
    assert_series_equal(pl.read_parquet(f)["a"], df["a"])


def test_tz_aware_parquet_9586(io_files_path: Path) -> None:
    result = pl.read_parquet(io_files_path / "tz_aware.parquet")
    expected = pl.DataFrame(
        {"UTC_DATETIME_ID": [datetime(2023, 6, 26, 14, 15, 0, tzinfo=UTC)]}
    ).select(pl.col("*").cast(pl.Datetime("ns", "UTC")))
    assert_frame_equal(result, expected)


def test_nested_list_page_reads_to_end_11548() -> None:
    df = pl.select(
        pl.repeat(pl.arange(0, 2048, dtype=pl.UInt64).implode(), 2).alias("x"),
    )

    f = io.BytesIO()

    pq.write_table(df.to_arrow(), f, data_page_size=1)

    f.seek(0)

    result = pl.read_parquet(f).select(pl.col("x").list.len())
    assert result.to_series().to_list() == [2048, 2048]


def test_parquet_nano_second_schema() -> None:
    value = time(9, 0, 0)
    f = io.BytesIO()
    df = pd.DataFrame({"Time": [value]})
    df.to_parquet(f)
    f.seek(0)
    assert pl.read_parquet(f).item() == value


def test_nested_struct_read_12610() -> None:
    n = 1_025
    expect = pl.select(a=pl.int_range(0, n), b=pl.repeat(1, n)).with_columns(
        struct=pl.struct(pl.all())
    )

    f = io.BytesIO()
    expect.write_parquet(
        f,
        use_pyarrow=True,
    )
    f.seek(0)

    actual = pl.read_parquet(f)
    assert_frame_equal(expect, actual)


@pytest.mark.write_disk
def test_decimal_parquet(tmp_path: Path) -> None:
    path = tmp_path / "foo.parquet"
    df = pl.DataFrame(
        {
            "foo": [1, 2, 3],
            "bar": ["6", "7", "8"],
        }
    )

    df = df.with_columns(pl.col("bar").cast(pl.Decimal(scale=3)))

    df.write_parquet(path, statistics=True)
    out = pl.scan_parquet(path).filter(foo=2).collect().to_dict(as_series=False)
    assert out == {"foo": [2], "bar": [Decimal("7")]}


@pytest.mark.write_disk
def test_decimal32_64_scan_parquet(tmp_path: Path) -> None:
    # Write a parquet file using PyArrow with decimal32/64 columns.
    # PyArrow embeds the Arrow schema in the parquet metadata, so Polars
    # will see Decimal32/Decimal64 types when inferring the schema.
    arrow_schema = pa.schema(
        [
            ("d32", pa.decimal32(4, 1)),
            ("d64", pa.decimal64(6, 2)),
        ]
    )
    tbl = pa.Table.from_pydict(
        mapping={
            "d32": [Decimal("1.1"), Decimal("2.2"), Decimal("3.3")],
            "d64": [Decimal("10.01"), Decimal("20.02"), Decimal("30.03")],
        },
        schema=arrow_schema,
    )
    path = tmp_path / "decimals.parquet"
    pq.write_table(tbl, path)
    assert pq.read_schema(path) == arrow_schema

    result = pl.scan_parquet(path).collect()
    assert result.shape == (3, 2)
    assert result.dtypes == [pl.Decimal(4, 1), pl.Decimal(6, 2)]
    assert result["d32"].to_list() == [Decimal("1.1"), Decimal("2.2"), Decimal("3.3")]
    assert result["d64"].to_list() == [
        Decimal("10.01"),
        Decimal("20.02"),
        Decimal("30.03"),
    ]


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize("use_dictionary", [True, False])
def test_fixed_len_byte_array_decimal(tmp_path: Path, use_dictionary: bool) -> None:
    # pyarrow stores decimal128 as FIXED_LEN_BYTE_ARRAY of the smallest width that fits
    # the precision; these precisions cover widths 1 to 16.
    precisions = [1, 3, 5, 7, 10, 12, 15, 17, 19, 22, 24, 27, 29, 32, 34, 38]
    n = 3_000
    fields = [pa.field("k", pa.int64())]
    data = {"k": pa.array(range(n), pa.int64())}
    for p in precisions:
        scale = min(p, 2)
        base = [10**p - 1, -(10**p - 1), 0, 1, -1, 10 ** (p - 1), None]
        values = [
            None if (v := base[i % len(base)]) is None else Decimal(f"{v}e-{scale}")
            for i in range(n)
        ]
        no_nulls = [v if v is not None else Decimal(0) for v in values]
        dtype = pa.decimal128(p, scale)
        # With nulls, nullable without nulls, non-nullable, and nested.
        fields += [
            pa.field(f"d{p}", dtype),
            pa.field(f"n{p}", dtype),
            pa.field(f"r{p}", dtype, nullable=False),
            pa.field(f"l{p}", pa.list_(dtype)),
        ]
        data[f"d{p}"] = pa.array(values, dtype)
        data[f"n{p}"] = pa.array(no_nulls, dtype)
        data[f"r{p}"] = pa.array(no_nulls, dtype)
        data[f"l{p}"] = pa.array([values[i : i + 3] for i in range(n)], pa.list_(dtype))
    tbl = pa.table(data, schema=pa.schema(fields))
    path = tmp_path / "flba.parquet"
    pq.write_table(tbl, path, use_dictionary=use_dictionary, data_page_size=1024)

    schema = pq.ParquetFile(path).schema
    widths = {schema.column(i).length for i in range(1, len(schema))}
    assert widths == set(range(1, 17))
    assert {schema.column(i).physical_type for i in range(1, len(schema))} == {
        "FIXED_LEN_BYTE_ARRAY"
    }

    expected = pl.from_arrow(tbl)
    assert isinstance(expected, pl.DataFrame)
    lf = pl.scan_parquet(path)
    assert_frame_equal(lf.collect(), expected)
    assert_frame_equal(
        lf.filter(pl.col("k") % 3 == 0).collect(),
        expected.filter(pl.col("k") % 3 == 0),
    )
    assert_frame_equal(
        lf.filter(pl.col("k").is_between(1_234, 1_900)).collect(),
        expected.filter(pl.col("k").is_between(1_234, 1_900)),
    )
    assert_frame_equal(lf.slice(1_000, 700).collect(), expected.slice(1_000, 700))
    for c in ["d7", "d19", "d38"]:
        for pred in [pl.col(c) == expected[c][5], pl.col(c) > 0, pl.col(c) < 0]:
            assert_frame_equal(lf.filter(pred).collect(), expected.filter(pred))


@pytest.mark.write_disk
def test_enum_parquet(tmp_path: Path) -> None:
    path = tmp_path / "enum.parquet"
    df = pl.DataFrame(
        [pl.Series("e", ["foo", "bar", "ham"], dtype=pl.Enum(["foo", "bar", "ham"]))]
    )
    df.write_parquet(path)
    out = pl.read_parquet(path)
    assert_frame_equal(df, out)


def test_parquet_rle_non_nullable_12814() -> None:
    column = (
        pl.select(x=pl.arange(0, 1025, dtype=pl.Int64) // 10).to_series().to_arrow()
    )
    schema = pa.schema([pa.field("foo", pa.int64(), nullable=False)])
    table = pa.Table.from_arrays([column], schema=schema)

    f = io.BytesIO()
    pq.write_table(table, f, data_page_size=1)

    f.seek(0)
    expect = pl.DataFrame(table).tail(10)
    actual = pl.read_parquet(f).tail(10)

    assert_frame_equal(expect, actual)


@pytest.mark.slow
def test_parquet_12831() -> None:
    n = 70_000
    df = pl.DataFrame({"x": ["aaaaaa"] * n})
    f = io.BytesIO()
    df.write_parquet(f, row_group_size=int(1e8), data_page_size=512)
    f.seek(0)
    assert_frame_equal(pl.from_arrow(pq.read_table(f)), df)  # type: ignore[arg-type]


@pytest.mark.write_disk
def test_parquet_struct_categorical(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    df = pl.DataFrame(
        [
            pl.Series("a", ["bob"], pl.Categorical),
            pl.Series("b", ["foo"], pl.Categorical),
        ]
    )

    file_path = tmp_path / "categorical.parquet"
    df.write_parquet(file_path)

    out = pl.read_parquet(file_path).select(pl.col("b").value_counts())
    assert out.to_dict(as_series=False) == {"b": [{"b": "foo", "count": 1}]}


@pytest.mark.write_disk
def test_null_parquet(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    df = pl.DataFrame([pl.Series("foo", [], dtype=pl.Int8)])
    file_path = tmp_path / "null.parquet"
    df.write_parquet(file_path)
    out = pl.read_parquet(file_path)
    assert_frame_equal(out, df)


@pytest.mark.write_disk
def test_write_parquet_with_null_col(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    df1 = pl.DataFrame({"nulls": [None] * 2, "ints": [1] * 2})
    df2 = pl.DataFrame({"nulls": [None] * 2, "ints": [1] * 2})
    df3 = pl.DataFrame({"nulls": [None] * 3, "ints": [1] * 3})
    df = df1.vstack(df2)
    df = df.vstack(df3)
    file_path = tmp_path / "with_null.parquet"
    df.write_parquet(file_path, row_group_size=3)
    out = pl.read_parquet(file_path)
    assert_frame_equal(out, df)


@pytest.mark.write_disk
def test_scan_parquet_binary_buffered_reader(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    df = pl.DataFrame({"a": [1, 2, 3]})
    file_path = tmp_path / "test.parquet"
    df.write_parquet(file_path)

    with file_path.open("rb") as f:
        out = pl.scan_parquet(f).collect()
    assert_frame_equal(out, df)


@pytest.mark.write_disk
def test_read_parquet_binary_buffered_reader(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    df = pl.DataFrame({"a": [1, 2, 3]})
    file_path = tmp_path / "test.parquet"
    df.write_parquet(file_path)

    with file_path.open("rb") as f:
        out = pl.read_parquet(f)
    assert_frame_equal(out, df)


@pytest.mark.write_disk
def test_read_parquet_binary_file_io(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    df = pl.DataFrame({"a": [1, 2, 3]})
    file_path = tmp_path / "test.parquet"
    df.write_parquet(file_path)

    with file_path.open("rb", buffering=0) as f:
        out = pl.read_parquet(f)
    assert_frame_equal(out, df)


# https://github.com/pola-rs/polars/issues/15760
@pytest.mark.write_disk
def test_read_parquet_binary_fsspec(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    df = pl.DataFrame({"a": [1, 2, 3]})
    file_path = tmp_path / "test.parquet"
    df.write_parquet(file_path)

    with fsspec.open(file_path) as f:
        out = pl.read_parquet(f)
    assert_frame_equal(out, df)


def test_read_parquet_binary_bytes_io() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)

    out = pl.read_parquet(f)
    assert_frame_equal(out, df)


def test_read_parquet_binary_bytes() -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    f = io.BytesIO()
    df.write_parquet(f)
    bytes = f.getvalue()

    out = pl.read_parquet(bytes)
    assert_frame_equal(out, df)


def test_utc_timezone_normalization_13670(tmp_path: Path) -> None:
    """'+00:00' timezones becomes 'UTC' timezone."""
    utc_path = tmp_path / "utc.parquet"
    zero_path = tmp_path / "00_00.parquet"
    utc_lowercase_path = tmp_path / "utc_lowercase.parquet"
    for tz, path in [
        ("+00:00", zero_path),
        ("UTC", utc_path),
        ("utc", utc_lowercase_path),
    ]:
        pq.write_table(
            pa.table(
                {"c1": [1234567890123] * 10},
                schema=pa.schema([pa.field("c1", pa.timestamp("ms", tz=tz))]),
            ),
            path,
        )

    df = pl.scan_parquet([utc_path, zero_path]).head(5).collect()
    assert cast("pl.Datetime", df.schema["c1"]).time_zone == "UTC"
    df = pl.scan_parquet([zero_path, utc_path]).head(5).collect()
    assert cast("pl.Datetime", df.schema["c1"]).time_zone == "UTC"
    df = pl.scan_parquet([zero_path, utc_lowercase_path]).head(5).collect()
    assert cast("pl.Datetime", df.schema["c1"]).time_zone == "UTC"


def test_parquet_rle_14333() -> None:
    vals = [True, False, True, False, True, False, True, False, True, False]
    table = pa.table({"a": vals})

    f = io.BytesIO()
    pq.write_table(table, f, data_page_version="2.0")
    f.seek(0)
    assert pl.read_parquet(f)["a"].to_list() == vals


def test_parquet_rle_null_binary_read_14638() -> None:
    df = pl.DataFrame({"x": [None]}, schema={"x": pl.String})

    f = io.BytesIO()
    df.write_parquet(f, use_pyarrow=True)
    f.seek(0)
    assert "RLE_DICTIONARY" in pq.read_metadata(f).row_group(0).column(0).encodings
    f.seek(0)
    assert_frame_equal(df, pl.read_parquet(f))


def test_parquet_string_rle_encoding() -> None:
    n = 3
    data = {
        "id": ["abcdefgh"] * n,
    }

    df = pl.DataFrame(data)
    f = io.BytesIO()
    df.write_parquet(f, use_pyarrow=False)
    f.seek(0)

    assert (
        "RLE_DICTIONARY"
        in pq.ParquetFile(f).metadata.to_dict()["row_groups"][0]["columns"][0][
            "encodings"
        ]
    )


def test_sliced_dict_with_nulls_14904() -> None:
    df = (
        pl.DataFrame({"x": [None, None]})
        .cast(pl.Categorical)
        .with_columns(y=pl.concat_list("x"))
        .slice(0, 1)
    )
    test_round_trip(df)


@pytest.fixture
def empty_compressed_datapage_v2_path(io_files_path: Path) -> Path:
    return io_files_path / "empty_datapage_v2.snappy.parquet"


def test_read_empty_compressed_datapage_v2_22170(
    empty_compressed_datapage_v2_path: Path,
) -> None:
    df = pl.DataFrame({"value": [None]}, schema={"value": pl.Float32})
    assert_frame_equal(df, pl.read_parquet(empty_compressed_datapage_v2_path))


def test_parquet_array_dtype() -> None:
    df = pl.DataFrame({"x": []})
    df = df.cast({"x": pl.Array(pl.Int64, shape=3)})
    test_round_trip(df)


def test_parquet_array_dtype_nulls() -> None:
    df = pl.DataFrame({"x": [[1, 2], None, [None, 3]]})
    df = df.cast({"x": pl.Array(pl.Int64, shape=2)})
    test_round_trip(df)


@pytest.mark.parametrize(
    ("series", "dtype"),
    [
        ([[1, 2, 3]], pl.List(pl.Int64)),
        ([[1, None, 3]], pl.List(pl.Int64)),
        (
            [{"a": []}, {"a": [1]}, {"a": [1, 2, 3]}],
            pl.Struct({"a": pl.List(pl.Int64)}),
        ),
        ([{"a": None}, None, {"a": [1, 2, None]}], pl.Struct({"a": pl.List(pl.Int64)})),
        (
            [[{"a": []}, {"a": [1]}, {"a": [1, 2, 3]}], None, [{"a": []}, {"a": [42]}]],
            pl.List(pl.Struct({"a": pl.List(pl.Int64)})),
        ),
        (
            [
                [1, None, 3],
                None,
                [1, 3, 4],
                None,
                [9, None, 4],
                [None, 42, 13],
                [37, 511, None],
            ],
            pl.List(pl.Int64),
        ),
        ([[1, 2, 3]], pl.Array(pl.Int64, 3)),
        ([[1, None, 3], None, [1, 2, None]], pl.Array(pl.Int64, 3)),
        ([[1, 2], None, [None, 3]], pl.Array(pl.Int64, 2)),
        pytest.param(
            [[], [], []],
            pl.Array(pl.Int64, 0),
            marks=pytest.mark.may_fail_cloud,
        ),  # reason: zero-width array
        pytest.param(
            [[], None, []],
            pl.Array(pl.Int64, 0),
            marks=pytest.mark.may_fail_cloud,
        ),
        pytest.param(
            [[[], None], None, [], [[]]],
            pl.List(pl.Array(pl.Int64, 0)),
            marks=pytest.mark.may_fail_cloud,
        ),
        pytest.param(
            [[[], None], None, [[], []]],
            pl.Array(pl.Array(pl.Int64, 0), 2),
            marks=pytest.mark.may_fail_cloud,
        ),
        (
            [[[1, 5, 2], [42, 13, 37]], [[1, 2, 3], [5, 2, 3]], [[1, 2, 1], [3, 1, 3]]],
            pl.Array(pl.Array(pl.Int8, 3), 2),
        ),
        (
            [[[1, 5, 2], [42, 13, 37]], None, [None, [3, 1, 3]]],
            pl.Array(pl.Array(pl.Int8, 3), 2),
        ),
        (
            [
                [[[2, 1], None, [4, 1], None], []],
                None,
                [None, [[4, 4], None, [1, 2]]],
            ],
            pl.Array(pl.List(pl.Array(pl.Int8, 2)), 2),
        ),
        ([[[], []]], pl.Array(pl.List(pl.Array(pl.Int8, 2)), 2)),
        (
            [
                [
                    [[[42, 13, 37, 15, 9, 20, 0, 0, 5, 10], None]],
                    [None, [None, [1, 2, 3, 4, 5, 6, 7, 8, 9, 0]], None],
                ]
            ],
            pl.Array(pl.List(pl.Array(pl.Array(pl.Int8, 10), 2)), 2),
        ),
        (
            [
                None,
                [None],
                [[None]],
                [[[None]]],
                [[[[None]]]],
                [[[[[None]]]]],
                [[[[[1]]]]],
            ],
            pl.Array(pl.Array(pl.Array(pl.Array(pl.Array(pl.Int8, 1), 1), 1), 1), 1),
        ),
        (
            [
                None,
                [None],
                [[]],
                [[None]],
                [[[None], None]],
                [[[None], [None]]],
                [[[[None]], [[[1]]]]],
                [[[[[None]]]]],
                [[[[[1]]]]],
            ],
            pl.Array(pl.List(pl.Array(pl.List(pl.Array(pl.Int8, 1)), 1)), 1),
        ),
    ],
)
def test_complex_types(series: list[Any], dtype: pl.DataType) -> None:
    xs = pl.Series(series, dtype=dtype)
    df = pl.DataFrame({"x": xs})

    test_round_trip(df)


@pytest.mark.write_disk
def test_parquet_array_statistics(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    df = pl.DataFrame({"a": [[1, 2, 3], [4, 5, 6], [7, 8, 9]], "b": [1, 2, 3]})
    file_path = tmp_path / "test.parquet"

    df.with_columns(a=pl.col("a").list.to_array(3)).lazy().filter(
        pl.col("a") != [1, 2, 3]
    ).collect()
    df.with_columns(a=pl.col("a").list.to_array(3)).lazy().sink_parquet(file_path)

    result = pl.scan_parquet(file_path).filter(pl.col("a") != [1, 2, 3]).collect()
    assert result.to_dict(as_series=False) == {"a": [[4, 5, 6], [7, 8, 9]], "b": [2, 3]}


@pytest.mark.slow
@pytest.mark.write_disk
def test_read_parquet_only_loads_selected_columns_15098(
    memory_usage_without_pyarrow: MemoryUsage, tmp_path: Path
) -> None:
    """Only requested columns are loaded by ``read_parquet()``."""
    tmp_path.mkdir(exist_ok=True)

    # Each column will be about 8MB of RAM
    series = pl.arange(0, 1_000_000, dtype=pl.Int64, eager=True)

    file_path = tmp_path / "multicolumn.parquet"
    df = pl.DataFrame(
        {
            "a": series,
            "b": series,
        }
    )
    df.write_parquet(file_path)
    del df, series

    memory_usage_without_pyarrow.reset_tracking()

    # Only load one column:
    df = pl.read_parquet([file_path], columns=["b"])
    del df
    # Only one column's worth of memory should be used; 2 columns would be
    # 16_000_000 at least, but there's some overhead.
    # assert 8_000_000 < memory_usage_without_pyarrow.get_peak() < 13_000_000


@pytest.mark.release
def test_max_statistic_parquet_writer() -> None:
    # this hits the maximal page size
    # so the row group will be split into multiple pages
    # the page statistics need to be correctly reduced
    # for this query to make sense
    n = 150_000

    # int64 is important to hit the page size
    df = pl.int_range(0, n, eager=True, dtype=pl.Int64).alias("int").to_frame()
    f = io.BytesIO()
    df.write_parquet(f, statistics=True, use_pyarrow=False, row_group_size=n)
    f.seek(0)
    result = pl.scan_parquet(f).filter(pl.col("int") > n - 3).collect()
    expected = pl.DataFrame({"int": [149998, 149999]})
    assert_frame_equal(result, expected)


@pytest.mark.slow
def test_hybrid_rle() -> None:
    # 10_007 elements to test if not a nice multiple of 8
    n = 10_007
    literal_literal = []
    literal_rle = []
    for i in range(500):
        literal_literal.append(np.repeat(i, 5))
        literal_literal.append(np.repeat(i + 2, 11))
        literal_rle.append(np.repeat(i, 5))
        literal_rle.append(np.repeat(i + 2, 15))
    literal_literal.append(np.random.randint(0, 10, size=2007))
    literal_rle.append(np.random.randint(0, 10, size=7))

    literal_literal_flat = np.concatenate(literal_literal)
    literal_rle_flat = np.concatenate(literal_rle)
    df = pl.DataFrame(
        {
            # Primitive types
            "i64": pl.Series([1, 2], dtype=pl.Int64).sample(n, with_replacement=True),
            "u64": pl.Series([1, 2], dtype=pl.UInt64).sample(n, with_replacement=True),
            "i8": pl.Series([1, 2], dtype=pl.Int8).sample(n, with_replacement=True),
            "u8": pl.Series([1, 2], dtype=pl.UInt8).sample(n, with_replacement=True),
            "string": pl.Series(["abc", "def"], dtype=pl.String).sample(
                n, with_replacement=True
            ),
            "categorical": pl.Series(["aaa", "bbb"], dtype=pl.Categorical).sample(
                n, with_replacement=True
            ),
            # Fill up bit-packing buffer in middle of consecutive run
            "large_bit_pack": np.concatenate(
                [np.repeat(i, 5) for i in range(2000)]
                + [np.random.randint(0, 10, size=7)]
            ),
            # Literal run that is not a multiple of 8 followed by consecutive
            # run initially long enough to RLE but not after padding literal
            "literal_literal": literal_literal_flat,
            # Literal run that is not a multiple of 8 followed by consecutive
            # run long enough to RLE even after padding literal
            "literal_rle": literal_rle_flat,
            # Final run not long enough to RLE
            "final_literal": np.concatenate(
                [np.random.randint(0, 100, 10_000), np.repeat(-1, 7)]
            ),
            # Final run long enough to RLE
            "final_rle": np.concatenate(
                [np.random.randint(0, 100, 9_998), np.repeat(-1, 9)]
            ),
            # Test filling up bit-packing buffer for encode_bool,
            # which is only used to encode validities
            "large_bit_pack_validity": [0, None] * 4092
            + [0] * 9
            + [1] * 9
            + [2] * 10
            + [0] * 1795,
        }
    )
    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)
    for col in pq.ParquetFile(f).metadata.to_dict()["row_groups"][0]["columns"]:
        assert "RLE_DICTIONARY" in col["encodings"]
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


@given(
    df=dataframes(
        allowed_dtypes=[
            pl.Null,
            pl.List,
            pl.Array,
            pl.Int8,
            pl.Int16,
            pl.Int32,
            pl.Int64,
            pl.Int128,
            pl.UInt8,
            pl.UInt32,
            pl.UInt64,
            pl.UInt128,
            pl.Date,
            pl.Time,
            pl.Binary,
            pl.Float16,
            pl.Float32,
            pl.Float64,
            pl.String,
            pl.Boolean,
        ],
        min_size=1,
        max_size=500,
    )
)
@pytest.mark.slow
def test_roundtrip_parametric(df: pl.DataFrame) -> None:
    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)
    result = pl.read_parquet(f)

    assert_frame_equal(df, result)


def test_parquet_statistics_uint64_16683() -> None:
    u64_max = (1 << 64) - 1
    df = pl.Series("a", [u64_max, 0], dtype=pl.UInt64).to_frame()
    file = io.BytesIO()
    df.write_parquet(file, statistics=True)
    file.seek(0)
    statistics = pq.read_metadata(file).row_group(0).column(0).statistics

    assert statistics.min == 0
    assert statistics.max == u64_max


@pytest.mark.parametrize(("dtype", "bits"), [(pl.UInt32, 32), (pl.UInt64, 64)])
def test_parquet_statistics_unsigned_multiple_pages_30043(
    dtype: pl.DataType, bits: int
) -> None:
    high = 1 << (bits - 1)
    values = list(range(100)) + [high + i for i in range(100)]
    df = pl.Series("a", values, dtype=dtype).to_frame()
    file = io.BytesIO()
    df.write_parquet(file, statistics=True, data_page_size=64)
    file.seek(0)
    statistics = pq.read_metadata(file).row_group(0).column(0).statistics

    assert statistics.min == 0
    assert statistics.max == high + 99
    file.seek(0)
    assert pl.scan_parquet(file).filter(pl.col("a") < 100).collect().height == 100


@pytest.mark.parametrize(
    ("statistics", "expected"),
    [
        ({}, (1, 3, 1)),
        ({"min": False, "max": False}, (None, None, 1)),
        ({"distinct_count": True}, (1, 3, 1)),
    ],
)
def test_parquet_statistics_dict_defaults(
    statistics: dict[str, bool], expected: tuple[int | None, int | None, int]
) -> None:
    # Keys missing from the `statistics` dict keep their default.
    df = pl.DataFrame({"a": [1, None, 3]})
    file = io.BytesIO()
    df.write_parquet(file, statistics=statistics)
    file.seek(0)
    stats = pq.read_metadata(file).row_group(0).column(0).statistics

    assert (stats.min, stats.max, stats.null_count) == expected


def test_parquet_enum_statistics() -> None:
    df = pl.Series(
        "a", ["d", "b", "d", None, None, None], dtype=pl.Enum(["z", "d", "b", "a"])
    ).to_frame()
    file = io.BytesIO()
    df.write_parquet(file, row_group_size=3)
    metadata = pq.read_metadata(file)

    statistics = metadata.row_group(0).column(0).statistics
    assert (statistics.min, statistics.max, statistics.null_count) == ("b", "d", 0)
    statistics = metadata.row_group(1).column(0).statistics
    assert (statistics.min, statistics.max, statistics.null_count) == (None, None, 3)
    file.seek(0)
    assert_frame_equal(pl.read_parquet(file), df)


def test_parquet_enum_statistics_null_keys() -> None:
    # Non-strict conversion leaves an out-of-range physical key beneath the null.
    df = (
        pl.Series("a", [0, 255], dtype=pl.UInt8)
        .cat.to(pl.Enum(["a", "b"]), strict=False)
        .to_frame()
    )
    file = io.BytesIO()
    df.write_parquet(file)

    statistics = pq.read_metadata(file).row_group(0).column(0).statistics
    assert (statistics.min, statistics.max, statistics.null_count) == ("a", "a", 1)
    file.seek(0)
    assert_frame_equal(pl.read_parquet(file), df)


def test_parquet_decimal_statistics_29347() -> None:
    # The bug needs a precision of 19 or more, so that the values are stored as a fixed
    # length byte array rather than an INT64, a chunk spanning more than one page, and a
    # page holding values of only one sign.
    n = 4000
    values = [Decimal(i) for i in range(-(n // 2), n // 2)]
    df = pl.Series("a", values, dtype=pl.Decimal(19, 0)).to_frame()

    file = io.BytesIO()
    df.write_parquet(file, statistics=True, row_group_size=n, data_page_size=1024)
    file.seek(0)
    statistics = pq.read_metadata(file).row_group(0).column(0).statistics

    assert statistics.min <= statistics.max
    assert statistics.min == values[0]
    assert statistics.max == values[-1]


@pytest.mark.slow
@pytest.mark.parametrize("nullable", [True, False])
def test_read_byte_stream_split(nullable: bool) -> None:
    rng = np.random.default_rng(123)
    num_rows = 1_000
    values = rng.uniform(-1.0e6, 1.0e6, num_rows)
    if nullable:
        validity_mask = rng.integers(0, 2, num_rows).astype(np.bool_)
    else:
        validity_mask = None

    schema = pa.schema(
        [
            pa.field("floats", type=pa.float32(), nullable=nullable),
            pa.field("doubles", type=pa.float64(), nullable=nullable),
        ]
    )
    arrays = [pa.array(values, type=field.type, mask=validity_mask) for field in schema]
    table = pa.Table.from_arrays(arrays, schema=schema)
    df = cast("pl.DataFrame", pl.from_arrow(table))

    f = io.BytesIO()
    pq.write_table(
        table, f, compression="snappy", use_dictionary=False, use_byte_stream_split=True
    )

    f.seek(0)
    read = pl.read_parquet(f)

    assert_frame_equal(read, df)


@pytest.mark.slow
@pytest.mark.parametrize("rows_nullable", [True, False])
@pytest.mark.parametrize("item_nullable", [True, False])
def test_read_byte_stream_split_arrays(
    item_nullable: bool, rows_nullable: bool
) -> None:
    rng = np.random.default_rng(123)
    num_rows = 1_000
    max_array_len = 10
    array_lengths = rng.integers(0, max_array_len + 1, num_rows)
    if rows_nullable:
        row_validity_mask = rng.integers(0, 2, num_rows).astype(np.bool_)
        array_lengths[row_validity_mask] = 0
        row_validity_mask = pa.array(row_validity_mask)
    else:
        row_validity_mask = None

    offsets = np.zeros(num_rows + 1, dtype=np.int64)
    np.cumsum(array_lengths, out=offsets[1:])
    num_values = offsets[-1]
    values = rng.uniform(-1.0e6, 1.0e6, num_values)

    if item_nullable:
        element_validity_mask = rng.integers(0, 2, num_values).astype(np.bool_)
    else:
        element_validity_mask = None

    schema = pa.schema(
        [
            pa.field(
                "floats",
                type=pa.list_(pa.field("", pa.float32(), nullable=item_nullable)),
                nullable=rows_nullable,
            ),
            pa.field(
                "doubles",
                type=pa.list_(pa.field("", pa.float64(), nullable=item_nullable)),
                nullable=rows_nullable,
            ),
        ]
    )
    arrays = [
        pa.ListArray.from_arrays(
            pa.array(offsets),
            pa.array(values, type=field.type.field(0).type, mask=element_validity_mask),
            mask=row_validity_mask,
        )
        for field in schema
    ]
    table = pa.Table.from_arrays(arrays, schema=schema)
    df = cast("pl.DataFrame", pl.from_arrow(table))

    f = io.BytesIO()
    pq.write_table(
        table, f, compression="snappy", use_dictionary=False, use_byte_stream_split=True
    )

    f.seek(0)
    read = pl.read_parquet(f)

    assert_frame_equal(read, df)


def test_parquet_nested_null_array_17795() -> None:
    f = io.BytesIO()
    pl.DataFrame([{"struct": {"field": None}}]).write_parquet(f)
    f.seek(0)
    pq.read_table(f)


def test_parquet_record_batches_pyarrow_fixed_size_list_16614() -> None:
    # @NOTE:
    # The minimum that I could get it to crash which was ~132000, but let's
    # just do 150000 to be sure.
    n = 150000
    x = pl.DataFrame(
        {"x": np.linspace((1, 2), (2 * n, 2 * n * 1), n, dtype=np.float32)},
        schema={"x": pl.Array(pl.Float32, 2)},
    )

    f = io.BytesIO()
    x.write_parquet(f)
    f.seek(0)
    b = pl.read_parquet(f, use_pyarrow=True)

    assert b["x"].shape[0] == n
    assert_frame_equal(b, x)


def test_parquet_list_element_field_name() -> None:
    f = io.BytesIO()
    (
        pl.DataFrame(
            {
                "a": [[1, 2], [1, 1, 1]],
            },
            schema={"a": pl.List(pl.Int64)},
        ).write_parquet(f, use_pyarrow=False)
    )

    f.seek(0)
    schema_str = str(pq.read_schema(f))
    assert "<element: int64>" in schema_str
    assert "child 0, element: int64" in schema_str


def test_nested_decimal() -> None:
    df = pl.DataFrame(
        {
            "a": [
                {"f0": None},
                None,
            ]
        },
        schema={"a": pl.Struct({"f0": pl.Decimal(precision=38, scale=8)})},
    )
    test_round_trip(df)


def test_nested_non_uniform_primitive() -> None:
    df = pl.DataFrame(
        {"a": [{"x": 0, "y": None}]},
        schema={
            "a": pl.Struct(
                {
                    "x": pl.Int16,
                    "y": pl.Int64,
                }
            )
        },
    )
    test_round_trip(df)


def test_parquet_nested_struct_17933() -> None:
    df = pl.DataFrame(
        {"a": [{"x": {"u": None}, "y": True}]},
        schema={
            "a": pl.Struct(
                {
                    "x": pl.Struct({"u": pl.String}),
                    "y": pl.Boolean(),
                }
            )
        },
    )
    test_round_trip(df)


def test_parquet_pyarrow_map() -> None:
    xs = [
        [
            (0, 5),
            (1, 10),
            (2, 19),
            (3, 96),
        ]
    ]

    table = pa.table(
        [xs],
        schema=pa.schema(
            [
                ("x", pa.map_(pa.int32(), pa.int32(), keys_sorted=True)),
            ]
        ),
    )

    f = io.BytesIO()
    pq.write_table(table, f)

    expected = pl.DataFrame(
        {"x": [{0: 5, 1: 10, 2: 19, 3: 96}]},
        schema={"x": pl.Map(pl.Int32, pl.Int32)},
    )
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), expected)

    # Test for https://github.com/pola-rs/polars/issues/21317
    # Specifying schema/missing_columns
    for missing_columns in ["insert", "raise"]:
        f.seek(0)
        assert_frame_equal(
            pl.read_parquet(
                f,
                schema={"x": pl.Map(pl.Int32, pl.Int32)},
                missing_columns=missing_columns,  # type: ignore[arg-type]
            ),
            expected,
        )


def test_parquet_map_duplicate_keys() -> None:
    # Parquet allows duplicate keys and defines the recovery as first position, last
    # value. `Map` requires unique keys, so the reader has to repair the entries -
    # including for maps nested inside other columns.
    entries = [(1, "a"), (2, "b"), (1, "c")]

    table = pa.table(
        {"i": [0, 1], "x": [entries, []], "y": [{"m": entries}, {"m": []}]},
        schema=pa.schema(
            [
                ("i", pa.int32()),
                ("x", pa.map_(pa.int32(), pa.string())),
                ("y", pa.struct([("m", pa.map_(pa.int32(), pa.string()))])),
            ]
        ),
    )

    f = io.BytesIO()
    pq.write_table(table, f)

    deduped = {1: "c", 2: "b"}
    expected = pl.DataFrame(
        {"i": [0, 1], "x": [deduped, {}], "y": [{"m": deduped}, {"m": {}}]},
        schema={
            "i": pl.Int32,
            "x": pl.Map(pl.Int32, pl.String),
            "y": pl.Struct({"m": pl.Map(pl.Int32, pl.String)}),
        },
    )

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), expected)

    # Hits the prefiltered decoding path for the map columns.
    f.seek(0)
    assert_frame_equal(
        pl.scan_parquet(f).filter(pl.col("i") == 0).collect(), expected.head(1)
    )


@pytest.mark.parametrize(
    ("s", "elem"),
    [
        (pl.Series(["", "hello", "hi", ""], dtype=pl.String), ""),
        (pl.Series([0, 1, 2, 0], dtype=pl.Int64), 0),
        (pl.Series([[0], [1], [2], [0]], dtype=pl.Array(pl.Int64, 1)), [0]),
        (
            pl.Series([[0, 1], [1, 2], [2, 3], [0, 1]], dtype=pl.Array(pl.Int64, 2)),
            [0, 1],
        ),
    ],
)
def test_parquet_high_nested_null_17805(
    s: pl.Series, elem: str | int | list[int]
) -> None:
    test_round_trip(
        pl.DataFrame({"a": s}).select(
            pl.when(pl.col("a") == elem)
            .then(pl.lit(None))
            .otherwise(pl.concat_list(pl.col("a").alias("b")))
            .alias("c")
        )
    )


def test_struct_plain_encoded_statistics() -> None:
    df = pl.DataFrame(
        {
            "a": [None, None, None, None, {"x": None, "y": 0}],
        },
        schema={"a": pl.Struct({"x": pl.Int8, "y": pl.Int8})},
    )

    test_scan_round_trip(df)


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=5,
        excluded_dtypes=[pl.Decimal, pl.Categorical],
        allow_masked_out=False,  # PyArrow does not support this
    )
)
def test_scan_round_trip_parametric(df: pl.DataFrame) -> None:
    test_scan_round_trip(df)


def test_empty_rg_no_dict_page_18146() -> None:
    df = pl.DataFrame(
        {
            "a": [],
        },
        schema={"a": pl.String},
    )

    f = io.BytesIO()
    pq.write_table(df.to_arrow(), f, compression="NONE", use_dictionary=False)
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


def test_write_sliced_lists_18069() -> None:
    f = io.BytesIO()
    a = pl.Series(3 * [None, ["$"] * 3], dtype=pl.List(pl.String))

    before = pl.DataFrame({"a": a}).slice(4, 2)
    before.write_parquet(f)

    f.seek(0)
    after = pl.read_parquet(f)

    assert_frame_equal(before, after)


def test_null_array_dict_pages_18085() -> None:
    test = pd.DataFrame(
        [
            {"A": float("NaN"), "B": 3, "C": None},
            {"A": float("NaN"), "B": None, "C": None},
        ]
    )

    f = io.BytesIO()
    test.to_parquet(f)
    f.seek(0)
    pl.read_parquet(f)


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=1,
        max_size=1000,
        allowed_dtypes=[
            pl.List,
            pl.Float16,
            pl.Float32,
            pl.Float64,
        ],
        allow_masked_out=False,  # PyArrow does not support this
    ),
    row_group_size=st.integers(min_value=10, max_value=1000),
)
def test_byte_stream_split_encoding_roundtrip(
    df: pl.DataFrame, row_group_size: int
) -> None:
    f = io.BytesIO()
    pq.write_table(
        df.to_arrow(),
        f,
        compression="NONE",
        use_dictionary=False,
        column_encoding="BYTE_STREAM_SPLIT",
        write_statistics=False,
        row_group_size=row_group_size,
    )

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=1,
        max_size=1000,
        allowed_dtypes=[
            pl.List,
            pl.Int8,
            pl.Int16,
            pl.Int32,
            pl.Int64,
            pl.UInt8,
            pl.UInt16,
            pl.UInt32,
            pl.UInt64,
        ],
        allow_masked_out=False,  # PyArrow does not support this
    ),
    row_group_size=st.integers(min_value=10, max_value=1000),
)
def test_delta_encoding_roundtrip(df: pl.DataFrame, row_group_size: int) -> None:
    f = io.BytesIO()
    pq.write_table(
        df.to_arrow(),
        f,
        compression="NONE",
        use_dictionary=False,
        column_encoding="DELTA_BINARY_PACKED",
        write_statistics=False,
        row_group_size=row_group_size,
    )

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


@pytest.mark.slow
@given(
    df=dataframes(min_size=1, max_size=1000, allowed_dtypes=[pl.String, pl.Binary]),
    row_group_size=st.integers(min_value=10, max_value=1000),
)
def test_delta_length_byte_array_encoding_roundtrip(
    df: pl.DataFrame, row_group_size: int
) -> None:
    f = io.BytesIO()
    pq.write_table(
        df.to_arrow(),
        f,
        compression="NONE",
        use_dictionary=False,
        column_encoding="DELTA_LENGTH_BYTE_ARRAY",
        write_statistics=False,
        row_group_size=row_group_size,
    )

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


@pytest.mark.slow
@given(
    df=dataframes(min_size=1, max_size=1000, allowed_dtypes=[pl.String, pl.Binary]),
    row_group_size=st.integers(min_value=10, max_value=1000),
)
def test_delta_strings_encoding_roundtrip(
    df: pl.DataFrame, row_group_size: int
) -> None:
    f = io.BytesIO()
    pq.write_table(
        df.to_arrow(),
        f,
        compression="NONE",
        use_dictionary=False,
        column_encoding="DELTA_BYTE_ARRAY",
        write_statistics=False,
        row_group_size=row_group_size,
    )

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


EQUALITY_OPERATORS = ["__eq__", "__lt__", "__le__", "__gt__", "__ge__"]
BOOLEAN_OPERATORS = ["__or__", "__and__"]


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=0, max_size=100, min_cols=2, max_cols=5, allowed_dtypes=[pl.Int32]
    ),
    first_op=st.sampled_from(EQUALITY_OPERATORS),
    second_op=st.sampled_from(
        [None]
        + [
            (booljoin, eq)
            for booljoin in BOOLEAN_OPERATORS
            for eq in EQUALITY_OPERATORS
        ]
    ),
    l1=st.integers(min_value=0, max_value=1000),
    l2=st.integers(min_value=0, max_value=1000),
    r1=st.integers(min_value=0, max_value=1000),
    r2=st.integers(min_value=0, max_value=1000),
)
@pytest.mark.parametrize("parallel_st", ["auto", "prefiltered"])
def test_predicate_filtering(
    df: pl.DataFrame,
    first_op: str,
    second_op: None | tuple[str, str],
    l1: int,
    l2: int,
    r1: int,
    r2: int,
    parallel_st: Literal["auto", "prefiltered"],
) -> None:
    f = io.BytesIO()
    df.write_parquet(f, row_group_size=5)

    cols = df.columns

    l1s = cols[l1 % len(cols)]
    l2s = cols[l2 % len(cols)]
    expr = (getattr(pl.col(l1s), first_op))(pl.col(l2s))

    if second_op is not None:
        r1s = cols[r1 % len(cols)]
        r2s = cols[r2 % len(cols)]
        expr = getattr(expr, second_op[0])(
            (getattr(pl.col(r1s), second_op[1]))(pl.col(r2s))
        )

    f.seek(0)
    result = pl.scan_parquet(f, parallel=parallel_st).filter(expr).collect()
    assert_frame_equal(result, df.filter(expr))


@pytest.mark.slow
@pytest.mark.parametrize(
    "use_dictionary",
    [False, True],
)
@pytest.mark.parametrize(
    "data_page_size",
    [1, None],
)
@given(
    s=series(
        min_size=1,
        max_size=10,
        excluded_dtypes=[
            pl.Int128,
            pl.UInt128,
            pl.Decimal,
            pl.Categorical,
            pl.Enum,
            pl.Struct,  # See #19612.
        ],
        allow_masked_out=False,  # PyArrow does not support this
    ),
    offset=st.integers(0, 10),
    length=st.integers(0, 10),
)
def test_pyarrow_slice_roundtrip(
    s: pl.Series,
    use_dictionary: bool,
    data_page_size: int | None,
    offset: int,
    length: int,
) -> None:
    offset %= len(s) + 1
    length %= len(s) - offset + 1

    f = io.BytesIO()
    df = s.to_frame()
    pq.write_table(
        df.to_arrow(),
        f,
        compression="NONE",
        use_dictionary=use_dictionary,
        data_page_size=data_page_size,
    )

    f.seek(0)
    scanned = pl.scan_parquet(f).slice(offset, length).collect()
    assert_frame_equal(scanned, df.slice(offset, length))


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=1,
        max_size=5,
        min_cols=1,
        max_cols=1,
        excluded_dtypes=[pl.Decimal, pl.Categorical, pl.Enum],
    ),
    offset=st.integers(0, 100),
    length=st.integers(0, 100),
)
def test_slice_roundtrip(df: pl.DataFrame, offset: int, length: int) -> None:
    offset %= df.height + 1
    length %= df.height - offset + 1

    f = io.BytesIO()
    df.write_parquet(f)

    f.seek(0)
    scanned = pl.scan_parquet(f).slice(offset, length).collect()
    assert_frame_equal(scanned, df.slice(offset, length))


def test_struct_prefiltered() -> None:
    df = pl.DataFrame({"a": {"x": 1, "y": 2}})
    f = io.BytesIO()
    df.write_parquet(f)

    f.seek(0)
    (
        pl.scan_parquet(f, parallel="prefiltered")
        .filter(pl.col("a").struct.field("x") == 1)
        .collect()
    )


@pytest.mark.parametrize(
    "data",
    [
        (
            [{"x": ""}, {"x": "0"}],
            pa.struct([pa.field("x", pa.string(), nullable=True)]),
        ),
        (
            [{"x": ""}, {"x": "0"}],
            pa.struct([pa.field("x", pa.string(), nullable=False)]),
        ),
        ([[""], ["0"]], pa.list_(pa.field("item", pa.string(), nullable=False))),
        ([[""], ["0"]], pa.list_(pa.field("item", pa.string(), nullable=True))),
        ([[""], ["0"]], pa.list_(pa.field("item", pa.string(), nullable=False), 1)),
        ([[""], ["0"]], pa.list_(pa.field("item", pa.string(), nullable=True), 1)),
        (
            [["", "1"], ["0", "2"]],
            pa.list_(pa.field("item", pa.string(), nullable=False), 2),
        ),
        (
            [["", "1"], ["0", "2"]],
            pa.list_(pa.field("item", pa.string(), nullable=True), 2),
        ),
    ],
)
@pytest.mark.parametrize("nullable", [False, True])
def test_nested_skip_18303(
    data: tuple[list[dict[str, str] | list[str]], pa.DataType],
    nullable: bool,
) -> None:
    schema = pa.schema([pa.field("a", data[1], nullable=nullable)])
    tb = pa.table({"a": data[0]}, schema=schema)

    f = io.BytesIO()
    pq.write_table(tb, f)

    f.seek(0)
    scanned = pl.scan_parquet(f).slice(1, 1).collect()

    assert_frame_equal(scanned, pl.DataFrame(tb).slice(1, 1))


def test_nested_span_multiple_pages_18400() -> None:
    width = 4100
    df = pl.DataFrame(
        [
            pl.Series(
                "a",
                [
                    list(range(width)),
                    list(range(width)),
                ],
                pl.Array(pl.Int64, width),
            ),
        ]
    )

    f = io.BytesIO()
    pq.write_table(
        df.to_arrow(),
        f,
        use_dictionary=False,
        data_page_size=1024,
        column_encoding={"a": "PLAIN"},
    )

    f.seek(0)
    assert_frame_equal(df.head(1), pl.read_parquet(f, n_rows=1))


def _write_parquet_with_arrow_schema(
    path: Path, tbl: pa.Table, arrow_type: pa.DataType
) -> None:
    """Write `tbl`, declaring `arrow_type` for column "a" in the Arrow schema."""
    arrow_schema = pa.schema([pa.field("a", arrow_type)]).serialize()
    with pq.ParquetWriter(path, tbl.schema, store_schema=False) as writer:
        writer.write_table(tbl)
        writer.add_key_value_metadata(
            {"ARROW:schema": base64.b64encode(arrow_schema.to_pybytes()).decode()}
        )


@pytest.mark.parametrize("rows", [[[1, 2, 3], [4]], [[1, 2, 3]], [[1]]])
def test_read_parquet_fixed_size_list_row_width_mismatch_raises(
    rows: list[list[int]], tmp_path: Path
) -> None:
    # Variable-size list levels under an Arrow schema that declares `Array(Int64, 2)`.
    tbl = pa.table({"a": pa.array(rows, pa.list_(pa.int64()))})
    path = tmp_path / "misaligned.parquet"
    _write_parquet_with_arrow_schema(path, tbl, pa.list_(pa.int64(), 2))
    with pytest.raises(
        pl.exceptions.ComputeError,
        match=r"fixed-size list row whose number of elements differs from its width \(2\)",
    ):
        pl.read_parquet(path)


@pytest.mark.may_fail_cloud  # reason: zero-width array
@pytest.mark.parametrize(
    ("values", "pa_dtype"),
    [
        ([[], None, []], pa.list_(pa.int64(), 0)),
        ([[]], pa.list_(pa.field("item", pa.int64(), nullable=False), 0)),
    ],
)
def test_read_parquet_zero_width_array_with_elements_raises(
    values: list[list[int] | None], pa_dtype: pa.DataType
) -> None:
    # Arrow C++ writes non-null zero-width fixed-size lists as holding one element.
    f = io.BytesIO()
    pq.write_table(pa.table({"a": pa.array(values, pa_dtype)}), f)
    f.seek(0)
    with pytest.raises(
        pl.exceptions.ComputeError,
        match=r"differs from its width \(0\) \(pyarrow writes non-null zero-width",
    ):
        pl.read_parquet(f)


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        ([[1, None], None, [3, 4]], pl.Array(pl.Int64, 2)),
        ([[[1, 2], None], None, [], [[3, 4]]], pl.List(pl.Array(pl.Int64, 2))),
        ([[[1], []], None, [None, [2, 3]]], pl.Array(pl.List(pl.Int64), 2)),
        (
            [[[1, 2], None], None, [[3, None], [5, 6]]],
            pl.Array(pl.Array(pl.Int64, 2), 2),
        ),
        ([{"x": [1, 2]}, None, {"x": None}], pl.Struct({"x": pl.Array(pl.Int64, 2)})),
    ],
)
@pytest.mark.parametrize("use_pyarrow", [False, True])
def test_read_parquet_fixed_size_list_roundtrip(
    values: list[Any], dtype: pl.DataType, use_pyarrow: bool, tmp_path: Path
) -> None:
    values = values * 4
    df = pl.DataFrame(
        {"idx": range(len(values)), "a": values},
        schema={"idx": pl.Int64, "a": dtype},
    )
    path = tmp_path / "fixed_size_list.parquet"
    df.write_parquet(path, use_pyarrow=use_pyarrow, row_group_size=5)

    assert_frame_equal(pl.read_parquet(path), df)
    assert_frame_equal(pl.scan_parquet(path).slice(3, 6).collect(), df.slice(3, 6))
    assert_frame_equal(
        pl.scan_parquet(path, parallel="prefiltered")
        .filter(pl.col("idx") % 3 != 1)
        .collect(),
        df.filter(pl.col("idx") % 3 != 1),
    )


def test_read_parquet_fixed_size_list_rows_across_pages(io_files_path: Path) -> None:
    # Current writers keep each row within a data page, so this file was written by
    # pyarrow (uncompressed, without dictionary) and then split into V1 data pages of 7
    # levels each by an out-of-tree tool. Most pages start in the middle of a row.
    n = 40
    a = [
        None if i % 7 == 3 else [None if j == i % 5 else i + j for j in range(3)]
        for i in range(n)
    ]
    arrays = [
        [None if (i + j) % 13 == 0 else i + j for j in range(9)] for i in range(n)
    ]
    b = [None if i % 11 == 5 else arrays[i : i + i % 3] for i in range(n)]
    c = [
        None
        if i % 9 == 4
        else [None if (i + j) % 4 == 0 else i + j for j in range(i % 7)]
        for i in range(n)
    ]
    df = pl.DataFrame(
        {"idx": range(n), "a": a, "b": b, "c": c},
        schema={
            "idx": pl.Int32,
            "a": pl.Array(pl.Int32, 3),
            "b": pl.List(pl.Array(pl.Int32, 9)),
            "c": pl.List(pl.Int32),
        },
    )
    path = io_files_path / "fixed_size_list_rows_across_pages.parquet"
    _assert_nested_reads(path, df, offset=11, length=17)


@pytest.mark.parametrize("width", [2, 20])
@pytest.mark.parametrize("in_list", [False, True])
def test_read_parquet_fixed_size_list_mismatch_in_long_run_raises(
    width: int, in_list: bool, tmp_path: Path
) -> None:
    # One row is too long and the next one too short, so there are 1000 * width elements
    # in total and only the check of each row can catch it.
    rows = [list(range(width)) for _ in range(1000)]
    rows[600].append(0)
    rows[601].pop()
    values: list[Any] = rows
    physical, declared = pa.list_(pa.int64()), pa.list_(pa.int64(), width)
    if in_list:
        values = [rows[i : i + 2] for i in range(0, 1000, 2)]
        physical, declared = pa.list_(physical), pa.list_(declared)
    path = tmp_path / "misaligned.parquet"
    _write_parquet_with_arrow_schema(
        path, pa.table({"a": pa.array(values, physical)}), declared
    )
    with pytest.raises(
        pl.exceptions.ComputeError, match=rf"differs from its width \({width}\)"
    ):
        pl.read_parquet(path)


def _assert_nested_reads(
    path: Path, expected: pl.DataFrame, *, offset: int = 1234, length: int = 1500
) -> None:
    """Check a full read, a slice, and prefiltered reads with and without statistics."""
    assert_frame_equal(pl.read_parquet(path), expected)
    assert_frame_equal(
        pl.scan_parquet(path).slice(offset, length).collect(),
        expected.slice(offset, length),
    )
    idx = pl.col("idx")
    for use_statistics in (False, True):
        scan = pl.scan_parquet(
            path, parallel="prefiltered", use_statistics=use_statistics
        )
        for predicate in (
            idx % 3 != 1,
            idx % 2 == 0,
            (idx * 7919) % 1000 < 20,
            idx.is_between(offset, offset + length),
            idx < 0,
        ):
            assert_frame_equal(
                scan.filter(predicate).collect(), expected.filter(predicate)
            )


def _write_small_pages(
    path: Path, columns: dict[str, Any], schema: pa.Schema, **options: Any
) -> None:
    """Write pages of a few dozen values, so slice and mask edges fall inside pages."""
    pq.write_table(
        pa.table(columns, schema=schema),
        path,
        data_page_size=512,
        write_batch_size=64,
        row_group_size=1000,
        **options,
    )


_NESTED_STRUCT = pl.Struct({"x": pl.Int64, "y": pl.Struct({"z": pl.Int64})})


def _nested_struct_type(nullable: bool) -> pa.DataType:
    """The Arrow type of `_NESTED_STRUCT`, with nullable fields if `nullable`."""
    field = functools.partial(pa.field, nullable=nullable)
    return pa.struct(
        [field("x", pa.int64()), field("y", pa.struct([field("z", pa.int64())]))]
    )


def _nested_struct_value(i: int, nullable: bool) -> dict[str, Any]:
    """A `_NESTED_STRUCT` value with each field null for some `i` if `nullable`."""
    return {
        "x": None if nullable and i % 5 == 1 else i,
        "y": None
        if nullable and i % 4 == 2
        else {"z": None if nullable and i % 3 == 0 else -i},
    }


@pytest.mark.parametrize("struct_nullable", [False, True])
@pytest.mark.parametrize("fields_nullable", [False, True])
def test_read_parquet_struct_without_list(
    struct_nullable: bool, fields_nullable: bool, tmp_path: Path
) -> None:
    # Without a list, each value is a row, whose definition level gives the validity of
    # each struct and of the leaf.
    n = 3000
    rows = [
        None
        if struct_nullable and i % 7 == 3
        else _nested_struct_value(i, fields_nullable)
        for i in range(n)
    ]
    schema = pa.schema(
        [
            pa.field("idx", pa.int32()),
            pa.field(
                "s", _nested_struct_type(fields_nullable), nullable=struct_nullable
            ),
        ]
    )
    path = tmp_path / "structs.parquet"
    _write_small_pages(path, {"idx": range(n), "s": rows}, schema)
    expected = pl.DataFrame(
        {"idx": range(n), "s": rows}, schema={"idx": pl.Int32, "s": _NESTED_STRUCT}
    )
    _assert_nested_reads(path, expected)


@pytest.mark.parametrize("use_dictionary", [False, True])
def test_read_parquet_struct_leaf_types(use_dictionary: bool, tmp_path: Path) -> None:
    # Each leaf type of a struct, read in full, sliced and masked.
    n = 3000
    rows = [
        None
        if i % 7 == 3
        else {
            "b": None if i % 5 == 1 else i % 3 == 0,
            "f": None if i % 4 == 2 else i / 4,
            "i": i % 50,
            "s": None if i % 6 == 5 else str(i) * (i % 4),
        }
        for i in range(n)
    ]
    dtype = pl.Struct({"b": pl.Boolean, "f": pl.Float64, "i": pl.Int8, "s": pl.String})
    columns = {"idx": range(n), "s": rows}
    expected = pl.DataFrame(columns, schema={"idx": pl.Int32, "s": dtype})
    path = tmp_path / "leaves.parquet"
    schema = expected.to_arrow().schema
    _write_small_pages(path, columns, schema, use_dictionary=use_dictionary)
    _assert_nested_reads(path, expected)


def test_read_parquet_nullable_struct_required_delta_and_bss_leaves(
    tmp_path: Path,
) -> None:
    # Note: only the second half of each row group has null structs, so some
    # pages, and some masked pages, have no nulls while later ones do.
    n = 3000
    rows = [
        None
        if i % 1000 >= 500 and i % 7 == 3
        else {"d": i - 1500, "f": i / 4, "j": i % 50}
        for i in range(n)
    ]
    struct_type = pa.struct(
        [
            pa.field("d", pa.int64(), nullable=False),
            pa.field("f", pa.float64(), nullable=False),
            pa.field("j", pa.int32(), nullable=False),
        ]
    )
    schema = pa.schema([pa.field("idx", pa.int32()), pa.field("s", struct_type)])
    path = tmp_path / "required_leaves.parquet"
    _write_small_pages(
        path,
        {"idx": range(n), "s": rows},
        schema,
        use_dictionary=False,
        column_encoding={
            "idx": "PLAIN",
            "s.d": "DELTA_BINARY_PACKED",
            "s.f": "BYTE_STREAM_SPLIT",
            "s.j": "BYTE_STREAM_SPLIT",
        },
    )
    dtype = pl.Struct({"d": pl.Int64, "f": pl.Float64, "j": pl.Int32})
    expected = pl.DataFrame(
        {"idx": range(n), "s": rows}, schema={"idx": pl.Int32, "s": dtype}
    )
    _assert_nested_reads(path, expected)


def _write_v1(
    path: Path, columns: dict[str, Any], *fields: pa.Field, **options: Any
) -> bytearray:
    """Write `idx` and `columns` as uncompressed V1 pages without statistics."""
    num_rows = len(next(iter(columns.values())))
    schema = pa.schema([pa.field("idx", pa.int32(), nullable=False), *fields])
    table = pa.table({"idx": range(num_rows), **columns}, schema=schema)
    options = {"use_dictionary": False, "write_statistics": False, **options}
    pq.write_table(table, path, compression="none", data_page_version="1.0", **options)
    return bytearray(path.read_bytes())


def _write_half_null_struct(path: Path) -> bytearray:
    """Write a struct that is null in the first 500 of 1000 rows."""
    rows = [None] * 500 + [{"a": i} for i in range(500)]
    return _write_v1(path, {"s": rows}, pa.field("s", pa.struct([("a", pa.int64())])))


def _assert_reads_raise(path: Path, match: str) -> None:
    """Check full and prefiltered reads, keeping and discarding the last row."""
    with pytest.raises(pl.exceptions.ComputeError, match=match):
        pl.read_parquet(path)
    scan = pl.scan_parquet(path, parallel="prefiltered", use_statistics=False)
    for parity in (0, 1):
        with pytest.raises(pl.exceptions.ComputeError, match=match):
            scan.filter(pl.col("idx") % 2 == parity).collect()


def test_read_parquet_struct_with_missing_levels_raises(tmp_path: Path) -> None:
    # The definition levels of `s.a` are RLE runs of 500 zeros and 500 twos. Shortening
    # the second run to 484 leaves the page 16 levels short.
    path = tmp_path / "missing_levels.parquet"
    data = _write_half_null_struct(path)
    runs = b"\xe8\x07\x00\xe8\x07\x02"
    assert data.count(runs) == 1

    data[data.index(runs) + 3] = 0xC8
    path.write_bytes(data)
    _assert_reads_raise(
        path,
        r"page of column 's\.a' has fewer definition or repetition levels than values",
    )


def test_read_parquet_struct_chunk_shorter_than_row_group_raises(
    tmp_path: Path,
) -> None:
    # Make `s.a` hold 999 values in a row group of 1000 rows: in its page header (the
    # i32 `num_values`) and its column metadata (the i64 `num_values`, which follows
    # `path_in_schema`, a list of the 2 strings "s" and "a").
    path = tmp_path / "short_chunk.parquet"
    data = _write_half_null_struct(path)
    page_offset = pq.ParquetFile(path).metadata.row_group(0).column(1).data_page_offset
    path_in_schema = b"\x28\x01s\x01a"
    assert data.count(path_in_schema) == 1

    for num_values, start in (
        (b"\x15\xd0\x0f", page_offset),
        (b"\x16\xd0\x0f", data.index(path_in_schema)),
    ):
        data[data.index(num_values, start) + 1] = 0xCE  # zigzag varint 1000 -> 999
    path.write_bytes(data)
    metadata = pq.ParquetFile(path).metadata
    assert metadata.num_rows == 1000
    assert [metadata.row_group(0).column(i).num_values for i in (0, 1)] == [1000, 999]
    # A full read names the column, a prefiltered one the Parquet column of its field.
    _assert_reads_raise(path, r"column 's(\.a)?' has 999 rows where 1000 were expected")


@pytest.mark.parametrize("dictionary", [False, True])
@pytest.mark.parametrize(
    ("in_footer", "patch", "msg"),
    [
        # the first byte of the zigzag varints of -2000 (an i64), -1000 and 1023
        (True, 0x9F, r"has a negative number of values \(-"),
        (False, 0xCF, r"has a negative number of values \(-"),
        (False, 0xFE, "has 1023 values, but its column chunk has 1000 left"),
    ],
)
def test_read_parquet_invalid_num_values_raises(
    dictionary: bool, in_footer: bool, patch: int, msg: str, tmp_path: Path
) -> None:
    # Patch the i32 `num_values` in the header of the second page of a struct field or
    # of a dictionary-encoded string column (whose page headers are read ahead to decide
    # whether to decode it as dictionary codes), or the i64 one of its column chunk.
    path = tmp_path / "invalid_num_values.parquet"
    values = [str(i % 4) if dictionary else {"a": i} for i in range(2000)]
    dtype = pa.string() if dictionary else pa.struct([("a", pa.int64())])
    data = _write_v1(
        path,
        {"s": values},
        pa.field("s", dtype),
        use_dictionary=["s"] if dictionary else False,
        write_batch_size=1000,
        data_page_size=1,
    )
    if in_footer:
        # The i64 2000 follows `path_in_schema`, the strings "s" (and "a"), and codec 0.
        path_in_schema = b"\x18\x01s" if dictionary else b"\x28\x01s\x01a"
        num_values = path_in_schema + b"\x15\x00\x16\xa0\x1f"
        assert data.count(num_values) == 1
        data[data.index(num_values) + len(num_values) - 2] = patch
    else:
        column = pq.ParquetFile(path).metadata.row_group(0).column(1)
        start = column.dictionary_page_offset if dictionary else column.data_page_offset
        end = start + column.total_compressed_size
        page_num_values = b"\x15\xd0\x0f"
        assert data.count(page_num_values, start, end) == 2
        data[data.rindex(page_num_values, start, end) + 1] = patch
    path.write_bytes(data)
    name = "s" if dictionary else r"s\.a"
    _assert_reads_raise(path, rf"column '{name}' {msg}")


@pytest.mark.parametrize(
    ("column", "message"),
    [
        ("v", "990 of its 1000"),
        ("w", "989 of its 999"),
        ("s.a", "990 of its 1000"),
    ],
)
def test_read_parquet_page_with_too_few_values_raises(
    column: str, message: str, tmp_path: Path
) -> None:
    # Drop 10 of the int64 values of a required, an optional (with 1 null) and a struct
    # column, which a prefiltered read decodes without a validity, from their pages.
    path = tmp_path / "too_few_values.parquet"
    struct_type = pa.struct([pa.field("a", pa.int64(), nullable=False)])
    data = _write_v1(
        path,
        {
            "v": range(1000),
            "w": [None, *range(1, 1000)],
            "s": [{"a": i} for i in range(1000)],
        },
        pa.field("v", pa.int64(), nullable=False),
        pa.field("w", pa.int64()),
        pa.field("s", struct_type, nullable=False),
    )
    index = ["idx", "v", "w", "s.a"].index(column)
    offset = pq.ParquetFile(path).metadata.row_group(0).column(index).data_page_offset
    # The page header starts with its type and sizes: zigzag varints of 2 bytes here.
    sizes = re.compile(rb"\x15\x00(\x15[\x80-\xff][\x00-\x7f])\1").match(data, offset)
    assert sizes is not None
    zigzag = (sizes[1][1] & 0x7F | sizes[1][2] << 7) - 2 * 80
    size = bytes([0x15, zigzag & 0x7F | 0x80, zigzag >> 7])
    data[sizes.start(1) : sizes.end()] = size * 2
    path.write_bytes(data)
    match = rf"column '{re.escape(column)}': a page holds {message} values"
    _assert_reads_raise(path, match)
    # Predicates on a flat column, specialized (==) or not (!=), run while decoding.
    for predicate in [pl.col(column) == 5, pl.col(column) != 5] * (column != "s.a"):
        with pytest.raises(pl.exceptions.ComputeError, match=match):
            pl.scan_parquet(path).filter(predicate).collect()


@pytest.mark.slow
@pytest.mark.parametrize("nullable", [False, True])
@pytest.mark.parametrize("width", [None, 3])
def test_read_parquet_structs_in_list(
    nullable: bool, width: int | None, tmp_path: Path
) -> None:
    # Each value of a list of structs has an item in each struct, valid as far as its
    # definition level reaches, among null structs, null rows and empty rows (`List`).
    n = 3000
    rows = [
        None
        if nullable and i % 7 == 3
        else [
            None
            if nullable and (i + j) % 6 == 5
            else _nested_struct_value(i + j, nullable)
            for j in range(width or i % 4)
        ]
        for i in range(n)
    ]
    item = pa.field("item", _nested_struct_type(nullable), nullable=nullable)
    schema = pa.schema(
        [
            pa.field("idx", pa.int32()),
            pa.field("a", pa.list_(item, width or -1), nullable=nullable),
        ]
    )
    path = tmp_path / "structs_in_list.parquet"
    _write_small_pages(path, {"idx": range(n), "a": rows}, schema)
    dtype = pl.Array(_NESTED_STRUCT, width) if width else pl.List(_NESTED_STRUCT)
    expected = pl.DataFrame(
        {"idx": range(n), "a": rows}, schema={"idx": pl.Int32, "a": dtype}
    )
    _assert_nested_reads(path, expected)


def test_read_parquet_map_with_nulls(tmp_path: Path) -> None:
    # A map is a list of key-value structs, with null and empty maps and null values.
    n = 3000
    rows = [
        None
        if i % 7 == 3
        else {f"k{j}": None if (i + j) % 5 == 0 else i * j for j in range(i % 4)}
        for i in range(n)
    ]
    schema = pa.schema(
        [pa.field("idx", pa.int32()), pa.field("m", pa.map_(pa.string(), pa.int64()))]
    )
    path = tmp_path / "map.parquet"
    _write_small_pages(
        path,
        {"idx": range(n), "m": [r if r is None else list(r.items()) for r in rows]},
        schema,
    )
    expected = pl.DataFrame(
        {"idx": range(n), "m": rows},
        schema={"idx": pl.Int32, "m": pl.Map(pl.String, pl.Int64)},
    )
    _assert_nested_reads(path, expected)


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=0,
        max_size=1000,
        min_cols=2,
        max_cols=5,
        excluded_dtypes=[pl.Decimal, pl.Categorical, pl.Enum, pl.Array],
        include_cols=[column("filter_col", pl.Boolean, allow_null=False)],
    ),
)
def test_parametric_small_page_mask_filtering(df: pl.DataFrame) -> None:
    f = io.BytesIO()
    df.write_parquet(f, data_page_size=1024)

    expr = pl.col("filter_col")
    f.seek(0)
    result = pl.scan_parquet(f, parallel="prefiltered").filter(expr).collect()
    assert_frame_equal(result, df.filter(expr))


@pytest.mark.parametrize(
    "value",
    [
        "abcd",
        0,
        0.0,
        False,
    ],
)
def test_different_page_validity_across_pages(value: str | int | float | bool) -> None:
    df = pl.DataFrame(
        {
            "a": [None] + [value] * 4000,
        }
    )

    f = io.BytesIO()
    pq.write_table(
        df.to_arrow(),
        f,
        use_dictionary=False,
        data_page_size=1024,
        column_encoding={"a": "PLAIN"},
    )

    f.seek(0)
    assert_frame_equal(df, pl.read_parquet(f))


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=0,
        max_size=100,
        min_cols=2,
        max_cols=5,
        allowed_dtypes=[pl.String, pl.Binary],
        include_cols=[
            column("filter_col", pl.Int8, st.integers(0, 1), allow_null=False)
        ],
    ),
)
def test_delta_length_byte_array_prefiltering(df: pl.DataFrame) -> None:
    cols = df.columns

    encodings = dict.fromkeys(cols, "DELTA_LENGTH_BYTE_ARRAY")
    encodings["filter_col"] = "PLAIN"

    f = io.BytesIO()
    pq.write_table(
        df.to_arrow(),
        f,
        use_dictionary=False,
        column_encoding=encodings,
    )

    f.seek(0)
    expr = pl.col("filter_col") == 0
    result = pl.scan_parquet(f, parallel="prefiltered").filter(expr).collect()
    assert_frame_equal(result, df.filter(expr))


def _assert_delta_matches_reference(
    tbl: pa.Table,
    leaf: str = "x",
    expected: pl.DataFrame | None = None,
    *,
    predicate: pl.Expr | None = None,
    offset: int = 37,
    prefix: int = 1_234,
) -> None:
    def scan(encoding: str) -> pl.LazyFrame:
        f = io.BytesIO()
        pq.write_table(
            tbl,
            f,
            compression="none",
            use_dictionary=False,
            column_encoding={"k": "PLAIN", leaf: encoding},
            store_decimal_as_integer=True,
            # ensure pages are split within row groups
            data_page_size=512,
            row_group_size=700,
            write_batch_size=64,
        )
        return pl.scan_parquet(f.getvalue(), parallel="prefiltered")

    delta = scan("DELTA_BINARY_PACKED")
    reference = expected.lazy() if expected is not None else scan("PLAIN")
    queries: list[Callable[[pl.LazyFrame], pl.LazyFrame]] = [
        lambda lf: lf,
        lambda lf: lf.head(prefix),
        lambda lf: lf.slice(offset, 1_000),
        lambda lf: lf.filter(pl.col("k") % 3 == 0),
    ]
    if predicate is not None:
        queries.append(lambda lf: lf.filter(predicate))

    for query in queries:
        for engine in ("in-memory", "streaming"):
            assert_frame_equal(
                query(delta).collect(engine=engine),
                query(reference).collect(engine=engine),
            )


@pytest.mark.parametrize(
    ("dtype", "low", "high"),
    [
        (pa.int8(), -(2**7), 2**7 - 1),
        (pa.int16(), -(2**15), 2**15 - 1),
        (pa.int32(), -(2**31), 2**31 - 1),
        (pa.int64(), -(2**63), 2**63 - 1),
        (pa.uint8(), 0, 2**8 - 1),
        (pa.uint16(), 0, 2**16 - 1),
        (pa.uint32(), 0, 2**32 - 1),
        (pa.uint64(), 0, 2**64 - 1),
        (pa.date32(), -(10**6), 10**6),
        (pa.date64(), -(10**11), 10**11),
        (pa.timestamp("us"), -(2**55), 2**55),
        (pa.decimal128(9, 2), -(10**7) + 1, 10**7 - 1),
        (pa.decimal128(18, 3), -(10**15) + 1, 10**15 - 1),
    ],
)
@pytest.mark.parametrize("null_probability", [0.0, 0.2])
def test_delta_binary_packed_read(
    dtype: pa.DataType, low: int, high: int, null_probability: float
) -> None:
    n = 2_000
    rng = np.random.default_rng(0)

    # Values over the full range give wrapping deltas and bit widths up to the
    # full width; the two runs have constant deltas (bit width 0 miniblocks).
    values = rng.integers(low, high, n, dtype=np.uint64 if high > 2**63 else np.int64)
    values[500:700] = low + np.arange(200, dtype=values.dtype)
    values[1000:1200] = high - np.arange(200, dtype=values.dtype)

    x = pa.array(values, mask=rng.random(n) < null_probability)
    if dtype == pa.date32():
        x = x.cast(pa.int32())
    elif pa.types.is_decimal(dtype):
        # pyarrow only casts integers to decimals that hold every integer.
        x = x.cast(pa.decimal128(38, dtype.scale))

    # Without nulls the column is required.
    field = pa.field("x", dtype, nullable=null_probability > 0)
    tbl = pa.table({"k": np.arange(n), "x": x.cast(dtype)})
    tbl = tbl.cast(tbl.schema.set(1, field))

    x_sorted = pl.Series(tbl["x"]).sort()
    median = pl.lit(x_sorted[n // 2], dtype=x_sorted.dtype)
    _assert_delta_matches_reference(tbl, predicate=pl.col("x") > median)


@pytest.mark.parametrize("dtype", [pl.Int32, pl.Int64])
@pytest.mark.parametrize("step", [0, 1, -7, 2**20])
@pytest.mark.parametrize("null_probability", [0.0, 0.2])
def test_delta_binary_packed_constant_deltas(
    dtype: pl.DataType, step: int, null_probability: float
) -> None:
    n = 2_000
    rng = np.random.default_rng(0)
    info = np.iinfo(np.int32 if dtype == pl.Int32 else np.int64)

    # Every miniblock has bit width 0, and the values wrap around after 100 steps.
    start = info.max - 100 * step if step > 0 else info.min - 100 * step
    valid = rng.random(n) >= null_probability
    with np.errstate(over="ignore"):
        values = (start + step * (np.cumsum(valid) - 1)).astype(info.dtype)

    x = pl.Series(values).set(pl.Series(~valid), None)
    df = pl.DataFrame({"k": np.arange(n), "x": x})
    _assert_delta_matches_reference(
        df.to_arrow(),
        expected=df,
        offset=150,
        prefix=77,
        predicate=pl.col("x") > values[n // 2],
    )


@pytest.mark.parametrize("nested", ["list", "struct"])
@pytest.mark.parametrize("null_probability", [0.0, 0.2])
def test_delta_binary_packed_nested(nested: str, null_probability: float) -> None:
    n = 2_000
    rng = np.random.default_rng(0)
    if nested == "list":
        offsets = np.concatenate([[0], np.cumsum(rng.integers(0, 6, n))])
        num_items = int(offsets[-1])
        items = pa.array(
            rng.integers(-(2**62), 2**62, num_items),
            mask=rng.random(num_items) < null_probability,
        )
        mask = pa.array(rng.random(n) < null_probability)
        x = pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), items, mask=mask)
        leaf = "x.list.element"
    else:
        a = pa.array(
            rng.integers(-(2**62), 2**62, n), mask=rng.random(n) < null_probability
        )
        mask = pa.array(rng.random(n) < null_probability)
        x = pa.StructArray.from_arrays([a], names=["a"], mask=mask)
        leaf = "x.a"

    _assert_delta_matches_reference(pa.table({"k": np.arange(n), "x": x}), leaf)


def test_delta_binary_packed_required_leaf_in_nullable_struct() -> None:
    n = 2_000
    # Null structs only on the first page: the leaf has no validity on later pages.
    a = pa.array(np.random.default_rng(0).integers(-(2**62), 2**62, n))
    mask = pa.array([i < 50 and i % 3 == 0 for i in range(n)])
    x = pa.StructArray.from_arrays(
        [a], fields=[pa.field("a", pa.int64(), nullable=False)], mask=mask
    )
    _assert_delta_matches_reference(pa.table({"k": np.arange(n), "x": x}), "x.a")


def test_delta_binary_packed_required_struct() -> None:
    # Without a nullable level, a row mask leaves the definition levels uncollected.
    n = 2_000
    a = pa.array(np.random.default_rng(0).integers(-(2**62), 2**62, n))
    x = pa.StructArray.from_arrays([a], fields=[pa.field("a", pa.int64(), False)])
    schema = pa.schema([("k", pa.int64()), pa.field("x", x.type, nullable=False)])
    tbl = pa.table({"k": np.arange(n), "x": x}, schema=schema)
    _assert_delta_matches_reference(tbl, "x.a")


def test_delta_binary_packed_short_page_raises() -> None:
    f = io.BytesIO()
    pq.write_table(
        pa.table({"x": pa.array(range(100), pa.int64())}),
        f,
        compression="none",
        use_dictionary=False,
        column_encoding={"x": "DELTA_BINARY_PACKED"},
        write_statistics=False,
    )
    # The page header says 100 values; make its delta header say 50.
    data = bytearray(f.getvalue())
    delta_header = bytes([0x80, 0x02, 0x04, 100])  # 256 values per block, 4 miniblocks
    assert data.count(delta_header) == 1

    data[data.index(delta_header) + 3] = 50
    with pytest.raises(
        pl.exceptions.ComputeError,
        match="expected at least 100 values in delta-encoded page, found 50",
    ):
        pl.read_parquet(bytes(data))


def test_delta_binary_packed_prefilter_multi_page_28536() -> None:
    rows = 10
    ts = [None if i == 1 else i for i in range(rows)]
    ticker = ["WANTED" if i in {1, 6, 9} else "OTHER" for i in range(rows)]

    f = io.BytesIO()
    pq.write_table(
        pa.table({"ts": pa.array(ts, pa.int64()), "ticker": pa.array(ticker)}),
        f,
        compression="none",
        column_encoding={"ts": "DELTA_BINARY_PACKED"},
        use_dictionary=["ticker"],
        data_page_size=1,
        write_batch_size=5,
    )
    f.seek(0)
    result = (
        pl.scan_parquet(f, parallel="prefiltered")
        .filter(pl.col("ticker") == "WANTED")
        .select("ts")
        .collect()
    )
    assert_frame_equal(
        result, pl.DataFrame({"ts": [None, 6, 9]}, schema={"ts": pl.Int64})
    )


@pytest.mark.parametrize("keep_per_mille", [1, 300, 500, 900, 999])
def test_prefilter_dictionary_columns(keep_per_mille: int, tmp_path: Path) -> None:
    # Dictionary pages under sparse and dense masks, with and without nulls.
    n = 5000
    df = pl.DataFrame(
        {
            "idx": range(n),
            "i8": [i % 7 for i in range(n)],
            "i64": [None if i % 11 == 3 else i % 13 for i in range(n)],
            "f64": [i % 5 / 2 for i in range(n)],
            "s": [None if i % 9 == 4 else f"v{i % 17}" for i in range(n)],
        },
        schema_overrides={"i8": pl.Int8},
    )
    path = tmp_path / "dict.parquet"
    pq.write_table(
        df.to_arrow(),
        path,
        data_page_size=512,
        write_batch_size=64,
        row_group_size=2000,
        use_dictionary=True,
    )
    predicate = (pl.col("idx") * 7919) % 1000 < keep_per_mille
    assert_frame_equal(
        pl.scan_parquet(path, parallel="prefiltered", use_statistics=False)
        .filter(predicate)
        .collect(),
        df.filter(predicate),
    )


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=0,
        max_size=10,
        min_cols=1,
        max_cols=5,
        excluded_dtypes=[pl.Decimal],
        include_cols=[
            column("filter_col", pl.Int8, st.integers(0, 1), allow_null=False)
        ],
    ),
)
def test_general_prefiltering(df: pl.DataFrame) -> None:
    f = io.BytesIO()
    df.write_parquet(f)

    expr = pl.col("filter_col") == 0

    f.seek(0)
    result = pl.scan_parquet(f, parallel="prefiltered").filter(expr).collect()
    assert_frame_equal(result, df.filter(expr))


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=0,
        max_size=10,
        min_cols=1,
        max_cols=5,
        excluded_dtypes=[pl.Decimal],
        include_cols=[column("filter_col", pl.Boolean, allow_null=False)],
    ),
)
def test_row_index_prefiltering(df: pl.DataFrame) -> None:
    f = io.BytesIO()
    df.write_parquet(f)

    expr = pl.col("filter_col")

    f.seek(0)
    result = (
        pl.scan_parquet(
            f, row_index_name="ri", row_index_offset=42, parallel="prefiltered"
        )
        .filter(expr)
        .collect()
    )
    assert_frame_equal(result, df.with_row_index("ri", 42).filter(expr))


@pytest.mark.slow
@given(
    df=dataframes(
        min_size=0,
        max_size=40,
        min_cols=1,
        max_cols=4,
        excluded_dtypes=[pl.Decimal],
        include_cols=[
            column("filter_col", pl.Int8, st.integers(0, 3), allow_null=False),
            column("a", pl.Int32, allow_null=True),
            column("b", pl.Int32, allow_null=True),
        ],
    ),
)
def test_staged_prefiltering(df: pl.DataFrame) -> None:
    f = io.BytesIO()
    df.write_parquet(f, row_group_size=7)

    expr = (pl.col("filter_col") == 0) & ((pl.col("a") > 3) | (pl.col("b") > 3))

    f.seek(0)
    result = pl.scan_parquet(f, parallel="prefiltered").filter(expr).collect()
    assert_frame_equal(result, df.filter(expr))


def _staged_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "a": [1, 5, None, 7, 2, 9, None, 3, 8, 4, 6, 0],
            "q": [0, 1, 0, None, 0, 1, 0, 0, 1, 0, None, 0],
            "b": [3, 3, None, 3, 3, 3, 3, None, 3, 3, 3, 3],
            "c": [str(i) for i in range(12)],
        }
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "expr",
    [
        # Only the second pass reads `a` and `b`.
        (pl.col("q") == 0) & (pl.col("a") < pl.col("b")),
        # `q` is read by both passes.
        (pl.col("q") >= 0) & (pl.col("q") < pl.col("a")),
        # Every predicate column has a conjunct of its own.
        (pl.col("a") > 0) & (pl.col("b") > 0) & (pl.col("a") > pl.col("b")),
        # Only single-column conjuncts.
        (pl.col("q") == 0) & (pl.col("a") > 2) & (pl.col("b") == 3),
        # First pass keeps every row / no row.
        (pl.col("q").is_not_null() | pl.col("q").is_null())
        & (pl.col("a") < pl.col("b")),
        (pl.col("q") > 100) & (pl.col("a") < pl.col("b")),
        # The rest of the predicate reads no column of its own.
        (pl.col("q") == 0) & (pl.col("a") > 0) & ((pl.col("q") + pl.col("a")) < 5),
    ],
)
@pytest.mark.parametrize("q_dtype", [pl.Int64, pl.Float64, pl.Decimal(7, 2)])
@pytest.mark.parametrize("projection", [None, ["a", "q", "b"], ["c", "b", "q", "a"]])
@pytest.mark.parametrize("row_index", [False, True])
def test_staged_prefiltering_passes(
    expr: pl.Expr,
    q_dtype: pl.DataType,
    projection: list[str] | None,
    row_index: bool,
    tmp_path: Path,
) -> None:
    df = _staged_df().with_columns(pl.col("q").cast(q_dtype))
    path = tmp_path / "staged.parquet"
    df.write_parquet(path, row_group_size=4)

    def scan(head: int | None) -> pl.LazyFrame:
        lf = pl.scan_parquet(
            path,
            parallel="prefiltered",
            row_index_name="ri" if row_index else None,
        )
        if projection is not None:
            lf = lf.select((["ri"] if row_index else []) + projection)
        if head is not None:
            lf = lf.head(head)
        return lf.filter(expr)

    expected = df.with_row_index("ri") if row_index else df
    if projection is not None:
        expected = expected.select((["ri"] if row_index else []) + projection)

    for engine in ("streaming", "in-memory"):
        assert_frame_equal(scan(None).collect(engine=engine), expected.filter(expr))
        # Row groups 0-1 are complete, row group 2 is partial.
        assert_frame_equal(
            scan(9).collect(engine=engine), expected.head(9).filter(expr)
        )


@pytest.mark.parametrize("q_dtype", [pl.Int64, pl.Float64])
@pytest.mark.parametrize("projection", [None, ["q", "b", "s", "a"]])
def test_staged_prefiltering_density_changes(
    q_dtype: pl.DataType,
    projection: list[str] | None,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Row groups of 4 rows alternate between a first pass that keeps every row and
    # one that keeps a single row, which turns the two passes off and on again.
    # Every row group keeps at least one row.
    dense = [0, 0, 0, 0]
    selective = [0, 1, 1, 1]
    df = pl.DataFrame(
        {
            "a": [1, 9, 1, 9] * 8,
            "q": (dense + selective) * 4,
            "b": [5] * 32,
            "s": [1, 2, 3, 4] * 8,
            "c": [str(i) for i in range(32)],
        }
    ).with_columns(pl.col("q").cast(q_dtype))
    f = io.BytesIO()
    df.write_parquet(f, row_group_size=4)
    # `q` and `s` are read first, `a` and `b` are between them in the file.
    expr = (pl.col("q") == 0) & (pl.col("s") > 0) & (pl.col("a") < pl.col("b"))

    expected = df if projection is None else df.select(projection)
    assert expected.filter(expr).height == 12

    f.seek(0)
    lf = pl.scan_parquet(f, parallel="prefiltered", use_statistics=False)
    if projection is not None:
        lf = lf.select(projection)
    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        capfd.readouterr()
        result = lf.filter(expr).collect()
        capture = capfd.readouterr().err

    non_live = 1 if projection is None else 0
    assert (
        f"Pre-filtered decode enabled (4 live [2 column predicates, 2 rest], {non_live} non-live)"
        in capture
    )
    assert_frame_equal(result, expected.filter(expr))


def test_staged_prefiltering_orders_by_selectivity(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # `s` keeps half the rows, `q` a quarter, `a` every row; the passes are replanned
    # after the first row group.
    n = 64
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4] * (n // 4),
            "q": [0, 1, 2, 3] * (n // 4),
            "s": ([0] * 8 + [1] * 8) * (n // 16),
            "b": [5] * n,
            "c": [str(i) for i in range(n)],
        }
    )
    f = io.BytesIO()
    df.write_parquet(f, row_group_size=16)
    expr = (
        (pl.col("q") == 0)
        & (pl.col("s") == 0)
        & (pl.col("a") > 0)
        & (pl.col("b") > pl.col("a"))
    )

    f.seek(0)
    lf = pl.scan_parquet(f, parallel="prefiltered", use_statistics=False)
    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        capfd.readouterr()
        result = lf.filter(expr).collect()
        capture = capfd.readouterr().err

    assert 'Predicate passes: [["q"], ["s"], ["a"]]' in capture
    assert_frame_equal(result, df.filter(expr))


def test_staged_prefiltering_order_shared_by_files(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Each file has one row group, so the second file uses the order of the first.
    df = pl.DataFrame({"a": [0, 1] * 8, "q": [0, 1, 2, 3] * 4})
    f = io.BytesIO()
    df.write_parquet(f)
    files = [f.getvalue()] * 2

    expr = (pl.col("a") == 0) & (pl.col("q") == 0)
    lf = pl.scan_parquet(files, parallel="prefiltered", use_statistics=False)
    with plmonkeypatch.context() as cx:
        cx.setenv("POLARS_VERBOSE", "1")
        cx.setenv("POLARS_ROW_GROUP_PREFETCH_SIZE", "1")
        capfd.readouterr()
        result = lf.filter(expr).collect(engine="streaming")
        capture = capfd.readouterr().err

    assert capture.count("Predicate passes:") == 1
    assert_frame_equal(result, pl.concat([df.filter(expr)] * 2))


def test_staged_prefiltering_nested_column() -> None:
    df = _staged_df().with_columns(s=pl.struct(pl.col("a"), pl.col("c")))
    f = io.BytesIO()
    df.write_parquet(f, row_group_size=4)
    expr = (pl.col("q") == 0) & (pl.col("a") < pl.col("b"))

    f.seek(0)
    result = pl.scan_parquet(f, parallel="prefiltered").filter(expr).collect()
    assert_frame_equal(result, df.filter(expr))


def test_staged_prefiltering_hive_and_missing_columns(tmp_path: Path) -> None:
    df = _staged_df()
    for part in [1, 2]:
        d = tmp_path / f"part={part}"
        d.mkdir()
        cols = df.columns if part == 1 else ["a", "q", "c"]
        df.select(cols).write_parquet(d / "0.parquet", row_group_size=4)

    full = pl.concat(
        [
            df.with_columns(part=pl.lit(1, pl.Int64)),
            df.with_columns(b=pl.lit(None, pl.Int64), part=pl.lit(2, pl.Int64)),
        ]
    )

    exprs = [
        # The hive column stays inside the second pass.
        (pl.col("q") == 0) & ((pl.col("part") == 1) | (pl.col("a") > 5)),
        # A missing column read by the second pass.
        (pl.col("q") == 0) & (pl.col("a") < pl.col("b").fill_null(4)),
        # A missing column read by the first pass.
        pl.col("b").is_null() & (pl.col("q") < pl.col("a")),
        # The second pass reads only constant columns in the second file.
        (pl.col("q") == 0) & ((pl.col("part") == 2) | pl.col("b").is_null()),
    ]
    for expr in exprs:
        result = (
            pl.scan_parquet(
                tmp_path,
                parallel="prefiltered",
                hive_partitioning=True,
                missing_columns="insert",
            )
            .filter(expr)
            .collect()
        )
        assert_frame_equal(
            result.sort("part", "c"),
            full.filter(expr).sort("part", "c"),
            check_column_order=False,
        )


def test_empty_parquet() -> None:
    f_pd = io.BytesIO()
    f_pl = io.BytesIO()

    pd.DataFrame().to_parquet(f_pd)
    pl.DataFrame().write_parquet(f_pl)

    f_pd.seek(0)
    f_pl.seek(0)

    empty_from_pd = pl.read_parquet(f_pd)
    assert empty_from_pd.shape == (0, 0)

    empty_from_pl = pl.read_parquet(f_pl)
    assert empty_from_pl.shape == (0, 0)


@pytest.mark.parametrize(
    "strategy",
    ["columns", "row_groups", "prefiltered"],
)
@pytest.mark.write_disk
def test_row_index_projection_pushdown_18463(
    tmp_path: Path, strategy: ParallelStrategy
) -> None:
    tmp_path.mkdir(exist_ok=True)
    f = tmp_path / "test.parquet"

    pl.DataFrame({"A": [1, 4], "B": [2, 5]}).write_parquet(f)

    df = pl.scan_parquet(f, parallel=strategy).with_row_index()

    assert_frame_equal(df.select("index").collect(), df.collect().select("index"))

    df = pl.scan_parquet(f, parallel=strategy).with_row_index("other_idx_name")

    assert_frame_equal(
        df.select("other_idx_name").collect(), df.collect().select("other_idx_name")
    )

    df = pl.scan_parquet(f, parallel=strategy).with_row_index(offset=42)

    assert_frame_equal(df.select("index").collect(), df.collect().select("index"))

    df = pl.scan_parquet(f, parallel=strategy).with_row_index()

    assert_frame_equal(
        df.select("index").slice(1, 1).collect(),
        df.collect().select("index").slice(1, 1),
    )


@pytest.mark.write_disk
def test_write_binary_open_file(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})

    path = tmp_path / "test.parquet"

    with path.open("wb") as f_write:
        df.write_parquet(f_write)

    out = pl.read_parquet(path)
    assert_frame_equal(out, df)


def test_prefilter_with_projection() -> None:
    f = io.BytesIO()
    pl.DataFrame({"a": [1], "b": [2]}).write_parquet(f)

    f.seek(0)
    (
        pl.scan_parquet(f, parallel="prefiltered")
        .filter(pl.col.a == 1)
        .select(pl.col.a)
        .collect()
    )


@pytest.mark.parametrize("parallel_strategy", ["prefiltered", "row_groups"])
@pytest.mark.parametrize(
    "df",
    [
        pl.DataFrame({"x": 1, "y": 1}),
        pl.DataFrame({"x": 1, "b": 1, "y": 1}),  # hive columns in file
    ],
)
@pytest.mark.write_disk
def test_prefilter_with_hive_19766(
    tmp_path: Path, df: pl.DataFrame, parallel_strategy: str
) -> None:
    tmp_path.mkdir(exist_ok=True)
    (tmp_path / "a=1/b=1").mkdir(exist_ok=True, parents=True)

    df.write_parquet(tmp_path / "a=1/b=1/1")
    expect = df.with_columns(a=pl.lit(1, dtype=pl.Int64), b=pl.lit(1, dtype=pl.Int64))

    lf = pl.scan_parquet(tmp_path, parallel=parallel_strategy)  # type: ignore[arg-type]

    for predicate in [
        pl.col("a") == 1,
        pl.col("x") == 1,
        (pl.col("a") == 1) & (pl.col("x") == 1),
        pl.col("b") == 1,
        pl.col("y") == 1,
        (pl.col("a") == 1) & (pl.col("b") == 1),
    ]:
        assert_frame_equal(
            lf.filter(predicate).collect(),
            expect,
        )


@pytest.mark.parametrize("parallel", ["columns", "row_groups", "prefiltered", "none"])
@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize("projection", [pl.all(), pl.col("b")])
@pytest.mark.write_disk
def test_scan_parquet_missing_columns(
    tmp_path: Path,
    parallel: str,
    streaming: bool,
    projection: pl.Expr,
) -> None:
    tmp_path.mkdir(exist_ok=True)
    dfs = [pl.DataFrame({"a": 1, "b": 1}), pl.DataFrame({"a": 2})]
    paths = [tmp_path / "1", tmp_path / "2"]

    for df, path in zip(dfs, paths, strict=True):
        df.write_parquet(path)

    expected_full = pl.DataFrame({"a": [1, 2], "b": [1, None]})
    expected = expected_full.select(projection)

    with pytest.raises(
        pl.exceptions.ColumnNotFoundError,
        match="passing `missing_columns='insert'`",
    ):
        pl.read_parquet(paths, parallel=parallel)  # type: ignore[arg-type]

    with pytest.raises(
        pl.exceptions.ColumnNotFoundError,
        match="passing `missing_columns='insert'`",
    ):
        pl.scan_parquet(paths, parallel=parallel).select(projection).collect(  # type: ignore[arg-type]
            engine="streaming" if streaming else "in-memory"
        )

    assert_frame_equal(
        pl.read_parquet(
            paths,
            parallel=parallel,  # type: ignore[arg-type]
            missing_columns="insert",
        ).select(projection),
        expected,
    )

    assert_frame_equal(
        pl.scan_parquet(paths, parallel=parallel, missing_columns="insert")  # type: ignore[arg-type]
        .select(projection)
        .collect(engine="streaming" if streaming else "in-memory"),
        expected,
    )


def test_nested_nonnullable_19158() -> None:
    # Bug is based on the top-level struct being nullable and the inner list
    # not being nullable.
    tbl = pa.table(
        {
            "a": [{"x": [1]}, None, {"x": [1, 2]}, None],
        },
        schema=pa.schema(
            [
                pa.field(
                    "a",
                    pa.struct([pa.field("x", pa.list_(pa.int8()), nullable=False)]),
                    nullable=True,
                )
            ]
        ),
    )

    f = io.BytesIO()
    pq.write_table(tbl, f)

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), pl.DataFrame(tbl))


D = Decimal


@pytest.mark.parametrize("precision", range(1, 37, 2))
@pytest.mark.parametrize(
    "nesting",
    [
        # Struct
        lambda t: ([{"x": None}, None], pl.Struct({"x": t})),
        lambda t: ([None, {"x": None}], pl.Struct({"x": t})),
        lambda t: ([{"x": D("1.5")}, None], pl.Struct({"x": t})),
        lambda t: ([{"x": D("1.5")}, {"x": D("4.8")}], pl.Struct({"x": t})),
        # Array
        lambda t: ([[None, None, D("8.2")], None], pl.Array(t, 3)),
        lambda t: ([None, [None, D("8.9"), None]], pl.Array(t, 3)),
        lambda t: ([[D("1.5"), D("3.7"), D("4.1")], None], pl.Array(t, 3)),
        lambda t: (
            [[D("1.5"), D("3.7"), D("4.1")], [D("2.8"), D("5.2"), D("8.9")]],
            pl.Array(t, 3),
        ),
        # List
        lambda t: ([[None, D("8.2")], None], pl.List(t)),
        lambda t: ([None, [D("8.9"), None]], pl.List(t)),
        lambda t: ([[D("1.5"), D("4.1")], None], pl.List(t)),
        lambda t: ([[D("1.5"), D("3.7"), D("4.1")], [D("2.8"), D("8.9")]], pl.List(t)),
    ],
)
def test_decimal_precision_nested_roundtrip(
    nesting: Callable[[pl.DataType], tuple[list[Any], pl.DataType]],
    precision: int,
) -> None:
    # Limit the context as to not disturb any other tests
    with decimal.localcontext() as ctx:
        ctx.prec = precision

        decimal_dtype = pl.Decimal(precision=precision)
        values, dtype = nesting(decimal_dtype)

    df = pl.Series("a", values, dtype).to_frame()

    test_round_trip(df)


@pytest.mark.may_fail_cloud  # reason: sortedness flag
@pytest.mark.parametrize("parallel", ["prefiltered", "columns", "row_groups", "auto"])
def test_conserve_sortedness(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    parallel: ParallelStrategy,
) -> None:
    f = io.BytesIO()

    df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4, 5, None],
            "b": [1.0, 2.0, 3.0, 4.0, 5.0, None],
            "c": [None, 5, 4, 3, 2, 1],
            "d": [None, 5.0, 4.0, 3.0, 2.0, 1.0],
            "a_nosort": [1, 2, 3, 4, 5, None],
            "f": range(6),
        }
    )

    for col, descending, nulls_first in [("a", False, False), ("c", True, True)]:
        col_idx = df.get_column_index(col)
        f.seek(0)
        pq.write_table(
            df.to_arrow(),
            f,
            sorting_columns=[
                pq.SortingColumn(col_idx, descending, nulls_first),
            ],
        )
        f.truncate()
        f.seek(0)

        plmonkeypatch.setenv("POLARS_VERBOSE", "1")

        # drop a middle row, so the null at either end is kept
        out = pl.scan_parquet(f, parallel=parallel).filter(pl.col.f != 2).collect()
        assert out[col].null_count() == 1
        assert out[col].flags["SORTED_DESC" if descending else "SORTED_ASC"]

        captured = capfd.readouterr().err

        # @NOTE: We don't conserve sortedness for anything except integers at the
        # moment.
        assert (
            captured.count("Parquet conserved SortingColumn for column chunk of") == 1
        )
        assert (
            f"Parquet conserved SortingColumn for column chunk of '{col}' to {'Descending' if descending else 'Ascending'}"
            in captured
        )


@pytest.mark.parametrize("use_dictionary", [True, False])
@pytest.mark.parametrize(
    "values",
    [
        (size, x)
        for size in [1, 2, 3, 4, 8, 12, 15, 16, 32]
        for x in [
            [list(range(size)), list(range(7, 7 + size))],
            [list(range(size)), None],
            [list(range(i, i + size)) for i in range(13)],
            [list(range(i, i + size)) if i % 3 < 2 else None for i in range(13)],
        ]
    ],
)
@pytest.mark.parametrize(
    "filt",
    [
        lambda _: None,
        lambda _: pl.col.f > 0,
        lambda _: pl.col.f > 1,
        lambda _: pl.col.f < 5,
        lambda _: pl.col.f % 2 == 0,
        lambda _: pl.col.f % 5 < 4,
        lambda values: (0, min(1, len(values))),
        lambda _: (1, 1),
        lambda _: (-2, 1),
        lambda values: (1, len(values) - 2),
    ],
)
def test_fixed_size_binary(
    use_dictionary: bool,
    values: tuple[int, list[None | list[int]]],
    filt: Callable[[list[None | list[int]]], None | pl.Expr | tuple[int, int]],
) -> None:
    size, elems = values
    bs = [bytes(v) if v is not None else None for v in elems]

    tbl = pa.table(
        {
            "a": bs,
            "f": range(len(bs)),
        },
        schema=pa.schema(
            [
                pa.field("a", pa.binary(length=size), nullable=True),
                pa.field("f", pa.int32(), nullable=True),
            ]
        ),
    )

    df = pl.DataFrame(tbl)

    f = io.BytesIO()
    pq.write_table(tbl, f, use_dictionary=use_dictionary)

    f.seek(0)

    loaded: pl.DataFrame
    if isinstance(filt, pl.Expr):
        loaded = pl.scan_parquet(f).filter(filt).collect()
        df = df.filter(filt)
    elif isinstance(filt, tuple):
        loaded = pl.scan_parquet(f).slice(filt[0], filt[1]).collect()
        df = df.slice(filt[0], filt[1])
    else:
        loaded = pl.read_parquet(f)

    assert_frame_equal(loaded, df)


def test_decode_f16() -> None:
    values = [float("nan"), 0.0, 0.5, 1.0, 1.5]

    table = pa.Table.from_pydict(
        {
            "x": pa.array(np.array(values, dtype=np.float16), type=pa.float16()),
        }
    )

    df = pl.Series("x", values, pl.Float16).to_frame()

    f = io.BytesIO()
    pq.write_table(table, f)

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)

    f.seek(0)
    assert_frame_equal(
        pl.scan_parquet(f).filter(pl.col.x > 0.5).collect(),
        df.filter(pl.col.x > 0.5),
    )

    f.seek(0)
    assert_frame_equal(
        pl.scan_parquet(f).slice(1, 3).collect(),
        df.slice(1, 3),
    )


def test_invalid_utf8_binary() -> None:
    a = pl.Series("a", [b"\x80"], pl.Binary).to_frame()
    f = io.BytesIO()

    a.write_parquet(f)
    f.seek(0)
    out = pl.read_parquet(f)

    assert_frame_equal(a, out)


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Null,
        pl.Int8,
        pl.Int32,
        pl.Datetime(),
        pl.String,
        pl.Binary,
        pl.Boolean,
        pl.Struct({"x": pl.Int32}),
        pl.List(pl.Int32),
        pytest.param(
            pl.Array(pl.Int32, 0), marks=pytest.mark.may_fail_cloud
        ),  # reason: zero-width array
        pl.Array(pl.Int32, 2),
    ],
)
@pytest.mark.parametrize(
    "filt",
    [
        pl.col.f == 0,
        pl.col.f != 0,
        pl.col.f == 1,
        pl.col.f != 1,
        pl.col.f == 2,
        pl.col.f != 2,
        pl.col.f == 3,
        pl.col.f != 3,
    ],
)
def test_filter_only_invalid(dtype: pl.DataType, filt: pl.Expr) -> None:
    df = pl.DataFrame(
        [
            pl.Series("a", [None, None, None], dtype),
            pl.Series("f", range(3), pl.Int32),
        ]
    )

    f = io.BytesIO()

    df.write_parquet(f)
    f.seek(0)
    out = pl.scan_parquet(f, parallel="prefiltered").filter(filt).collect()

    assert_frame_equal(df.filter(filt), out)


def test_nested_nulls() -> None:
    df = pl.Series(
        "a",
        [
            [None, None],
            None,
            [None, 1],
            [None, None],
            [2, None],
        ],
        pl.Array(pl.Int32, 2),
    ).to_frame()

    f = io.BytesIO()
    df.write_parquet(f)

    f.seek(0)
    out = pl.read_parquet(f)
    assert_frame_equal(out, df)


@pytest.mark.parametrize("content", [[], [None], [None, 0.0]])
def test_nested_dicts(content: list[float | None]) -> None:
    df = pl.Series("a", [content], pl.List(pl.Float64)).to_frame()

    f = io.BytesIO()
    df.write_parquet(f, use_pyarrow=True)
    f.seek(0)
    assert_frame_equal(df, pl.read_parquet(f))


@pytest.mark.parametrize(
    "leading_nulls",
    [
        [],
        [None] * 7,
    ],
)
@pytest.mark.parametrize(
    "trailing_nulls",
    [
        [],
        [None] * 7,
    ],
)
@pytest.mark.parametrize(
    "first_chunk",
    # Create both RLE and Bitpacked chunks
    [
        [1] * 57,
        [1 if i % 7 < 3 and i % 5 > 3 else None for i in range(57)],
        list(range(57)),
        [i if i % 7 < 3 and i % 5 > 3 else None for i in range(57)],
    ],
)
@pytest.mark.parametrize(
    "second_chunk",
    # Create both RLE and Bitpacked chunks
    [
        [2] * 57,
        [2 if i % 7 < 3 and i % 5 > 3 else None for i in range(57)],
        list(range(57)),
        [i if i % 7 < 3 and i % 5 > 3 else None for i in range(57)],
    ],
)
@pytest.mark.slow
def test_dict_slices(
    leading_nulls: list[None],
    trailing_nulls: list[None],
    first_chunk: list[None | int],
    second_chunk: list[None | int],
) -> None:
    df = pl.Series(
        "a", leading_nulls + first_chunk + second_chunk + trailing_nulls, pl.Int64
    ).to_frame()

    f = io.BytesIO()
    df.write_parquet(f)

    for offset in chain([0, 1, 2], range(3, df.height, 3)):
        for length in chain([df.height, 1, 2], range(3, df.height - offset, 3)):
            f.seek(0)
            assert_frame_equal(
                pl.scan_parquet(f).slice(offset, length).collect(),
                df.slice(offset, length),
            )


@pytest.mark.parametrize(
    "mask",
    [
        [i % 13 < 3 and i % 17 > 3 for i in range(57 * 2)],
        [False] * 23 + [True] * 68 + [False] * 23,
        [False] * 23 + [True] * 24 + [False] * 20 + [True] * 24 + [False] * 23,
        [True] + [False] * 22 + [True] * 24 + [False] * 20 + [True] * 24 + [False] * 23,
        [False] * 23 + [True] * 24 + [False] * 20 + [True] * 24 + [False] * 22 + [True],
        [True]
        + [False] * 22
        + [True] * 24
        + [False] * 20
        + [True] * 24
        + [False] * 22
        + [True],
        [False] * 56 + [True] * 58,
        [False] * 57 + [True] * 57,
        [False] * 58 + [True] * 56,
        [True] * 56 + [False] * 58,
        [True] * 57 + [False] * 57,
        [True] * 58 + [False] * 56,
    ],
)
@pytest.mark.parametrize(
    "first_chunk",
    # Create both RLE and Bitpacked chunks
    [
        [1] * 57,
        [1 if i % 7 < 3 and i % 5 > 3 else None for i in range(57)],
        list(range(57)),
        [i if i % 7 < 3 and i % 5 > 3 else None for i in range(57)],
    ],
)
@pytest.mark.parametrize(
    "second_chunk",
    # Create both RLE and Bitpacked chunks
    [
        [2] * 57,
        [2 if i % 7 < 3 and i % 5 > 3 else None for i in range(57)],
        list(range(57)),
        [i if i % 7 < 3 and i % 5 > 3 else None for i in range(57)],
    ],
)
def test_dict_masked(
    mask: list[bool],
    first_chunk: list[None | int],
    second_chunk: list[None | int],
) -> None:
    df = pl.DataFrame(
        [
            pl.Series("a", first_chunk + second_chunk, pl.Int64),
            pl.Series("f", mask, pl.Boolean),
        ]
    )

    f = io.BytesIO()
    df.write_parquet(f)

    f.seek(0)
    assert_frame_equal(
        pl.scan_parquet(f, parallel="prefiltered").filter(pl.col.f).collect(),
        df.filter(pl.col.f),
    )


def test_categorical_sliced_20017() -> None:
    f = io.BytesIO()
    df = (
        pl.Series("a", ["a", None])
        .to_frame()
        .with_columns(pl.col.a.cast(pl.Categorical))
    )
    df.write_parquet(f)

    f.seek(0)
    assert_frame_equal(
        pl.read_parquet(f, n_rows=1),
        df.head(1),
    )


@pytest.mark.slow
@given(
    s=series(name="a", dtype=pl.String, min_size=7, max_size=7),
    mask=series(
        name="mask", dtype=pl.Boolean, min_size=7, max_size=7, allow_null=False
    ),
)
def test_categorical_parametric_masked(s: pl.Series, mask: pl.Series) -> None:
    f = io.BytesIO()

    df = pl.DataFrame([s, mask]).with_columns(pl.col.a.cast(pl.Categorical))
    df.write_parquet(f)

    f.seek(0)
    assert_frame_equal(
        pl.scan_parquet(f, parallel="prefiltered").filter(pl.col.mask).collect(),
        df.filter(pl.col.mask),
    )


@pytest.mark.slow
@given(
    s=series(name="a", dtype=pl.String, min_size=7, max_size=7),
    start=st.integers(0, 6),
    length=st.integers(1, 7),
)
def test_categorical_parametric_sliced(s: pl.Series, start: int, length: int) -> None:
    length = min(7 - start, length)

    f = io.BytesIO()

    df = s.to_frame().with_columns(pl.col.a.cast(pl.Categorical))
    df.write_parquet(f)

    f.seek(0)
    assert_frame_equal(
        pl.scan_parquet(f).slice(start, length).collect(),
        df.slice(start, length),
    )


@pytest.mark.write_disk
def test_prefilter_with_projection_column_order_20175(tmp_path: Path) -> None:
    path = tmp_path / "1"

    pl.DataFrame({"a": 1, "b": 1, "c": 1, "d": 1, "e": 1}).write_parquet(path)

    q = (
        pl.scan_parquet(path, parallel="prefiltered")
        .filter(pl.col("a") == 1)
        .select("a", "d", "c")
    )

    assert_frame_equal(q.collect(), pl.DataFrame({"a": 1, "d": 1, "c": 1}))

    f = io.BytesIO()

    pl.read_csv(b"""\
c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10
1,1,1,1,1,1,1,1,1,1,1
1,1,1,1,1,1,1,1,1,1,1
""").write_parquet(f)

    f.seek(0)

    q = (
        pl.scan_parquet(f, parallel="prefiltered")
        .filter(
            pl.col("c0") == 1,
        )
        .select("c0", "c9", "c3")
    )

    assert_frame_equal(
        q.collect(),
        pl.read_csv(b"""\
c0,c9,c3
1,1,1
1,1,1
"""),
    )


def test_utf8_verification_with_slice_20174() -> None:
    f = io.BytesIO()
    pq.write_table(
        pl.Series("s", ["a", "a" * 128]).to_frame().to_arrow(), f, use_dictionary=False
    )

    f.seek(0)
    assert_frame_equal(
        pl.scan_parquet(f).head(1).collect(),
        pl.Series("s", ["a"]).to_frame(),
    )


@pytest.mark.parametrize("compression", ["snappy", "none"])
def test_invalid_utf8_at_end_of_inline_string(compression: str) -> None:
    # The invalid bytes are in the last 4 bytes of a string that is inlined in its
    # view, next to a string of at least 128 bytes.
    for value in [b"yyyyyabc\xe6\x9d", b"yyyyyyyyyyy\xff"]:
        f = io.BytesIO()
        s = pa.array([b"a" * 200, value], pa.binary()).view(pa.string())
        pq.write_table(
            pa.table({"s": s}), f, use_dictionary=False, compression=compression
        )
        f.seek(0)
        with pytest.raises(pl.exceptions.ComputeError, match=r"(?i)invalid utf-?8"):
            pl.read_parquet(f)


@pytest.mark.parametrize("parallel", ["prefiltered", "row_groups"])
@pytest.mark.parametrize(
    "projection",
    [
        {"a": pl.Int64(), "b": pl.Int64()},
        {"b": pl.Int64(), "a": pl.Int64()},
    ],
)
def test_parquet_prefiltered_unordered_projection_20175(
    parallel: str, projection: dict[str, pl.DataType]
) -> None:
    df = pl.DataFrame(
        [
            pl.Series("a", [0], pl.Int64),
            pl.Series("b", [0], pl.Int64),
        ]
    )

    f = io.BytesIO()
    df.write_parquet(f)

    f.seek(0)
    out = (
        pl.scan_parquet(f, parallel=parallel)  # type: ignore[arg-type]
        .filter(pl.col.a >= 0)
        .select(*projection.keys())
        .collect()
    )

    assert out.schema == projection


def test_parquet_unsupported_dictionary_to_pl_17945() -> None:
    t = pa.table(
        {
            "col1": pa.DictionaryArray.from_arrays([0, 0, None, 1], [42, 1337]),
        },
        schema=pa.schema({"col1": pa.dictionary(pa.uint32(), pa.int64())}),
    )

    f = io.BytesIO()
    pq.write_table(t, f, use_dictionary=False)
    f.truncate()

    f.seek(0)
    assert_series_equal(
        pl.Series("col1", [42, 42, None, 1337], pl.Int64),
        pl.read_parquet(f).to_series(),
    )

    f.seek(0)
    pq.write_table(t, f)
    f.truncate()

    f.seek(0)
    assert_series_equal(
        pl.Series("col1", [42, 42, None, 1337], pl.Int64),
        pl.read_parquet(f).to_series(),
    )


def test_parquet_cast_to_cat() -> None:
    t = pa.table(
        {
            "col1": pa.DictionaryArray.from_arrays([0, 0, None, 1], ["A", "B"]),
        },
        schema=pa.schema({"col1": pa.dictionary(pa.uint32(), pa.string())}),
    )

    f = io.BytesIO()
    pq.write_table(t, f, use_dictionary=False)
    f.truncate()

    f.seek(0)
    assert_series_equal(
        pl.Series("col1", ["A", "A", None, "B"], pl.Categorical),
        pl.read_parquet(f).to_series(),
    )

    f.seek(0)
    pq.write_table(t, f)
    f.truncate()

    f.seek(0)
    assert_series_equal(
        pl.Series("col1", ["A", "A", None, "B"], pl.Categorical),
        pl.read_parquet(f).to_series(),
    )


def test_from_parquet_20271() -> None:
    f = io.BytesIO()
    df = pl.Series("b", ["D", "E"], pl.Categorical).to_frame()
    df.write_parquet(f)
    del df
    f.seek(0)
    df = pl.read_parquet(f)
    assert_series_equal(df.to_series(), pl.Series("b", ["D", "E"], pl.Categorical))


def test_boolean_slice_pushdown_20314() -> None:
    s = pl.Series("a", [None, False, True])
    f = io.BytesIO()

    s.to_frame().write_parquet(f)

    f.seek(0)
    assert pl.scan_parquet(f).slice(2, 1).collect().item()


def test_load_pred_pushdown_fsl_19241() -> None:
    f = io.BytesIO()

    fsl = pl.Series("a", [[[1, 2]]], pl.Array(pl.Array(pl.Int8, 2), 1))
    filt = pl.Series("f", [1])

    pl.DataFrame([fsl, filt]).write_parquet(f)

    f.seek(0)
    q = pl.scan_parquet(f, parallel="prefiltered").filter(pl.col.f != 4)

    assert_frame_equal(q.collect(), pl.DataFrame([fsl, filt]))


def test_struct_list_statistics_20510() -> None:
    # Test PyArrow - Utf8ViewArray
    data = {
        "name": ["a", "b"],
        "data": [
            {"title": "Title", "data": [0, 1, 3]},
            {"title": "Title", "data": [0, 1, 3]},
        ],
    }
    df = pl.DataFrame(
        data,
        schema=pl.Schema(
            {
                "name": pl.String(),
                "data": pl.Struct(
                    {
                        "title": pl.String,
                        "data": pl.List(pl.Int64),
                    }
                ),
            }
        ),
    )

    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)
    result = pl.scan_parquet(f).filter(pl.col("name") == "b").collect()

    assert_frame_equal(result, df.filter(pl.col("name") == "b"))

    # Test PyArrow - Utf8Array
    tb = pa.table(
        data,
        schema=pa.schema(
            [
                ("name", pa.string()),
                (
                    "data",
                    pa.struct(
                        [
                            ("title", pa.string()),
                            ("data", pa.list_(pa.int64())),
                        ]
                    ),
                ),
            ]
        ),
    )

    f.seek(0)
    pq.write_table(tb, f)
    f.truncate()
    f.seek(0)
    result = pl.scan_parquet(f).filter(pl.col("name") == "b").collect()

    assert_frame_equal(result, df.filter(pl.col("name") == "b"))


def test_required_masked_skip_values_20809() -> None:
    df = pl.DataFrame(
        [pl.Series("a", list(range(20)) + [42] * 15), pl.Series("b", range(35))]
    )
    needle = [16, 33]

    f = io.BytesIO()
    df.write_parquet(f)

    f.seek(0)
    df1 = (
        pl.scan_parquet(f, parallel="prefiltered")
        .filter(pl.col.b.is_in(needle))
        .collect()
    )

    f.seek(0)
    df2 = pl.read_parquet(f, parallel="columns").filter(pl.col.b.is_in(needle))

    assert_frame_equal(df1, df2)


def get_tests_from_dtype(
    dtype: pl.DataType, f: Callable[[int], Any]
) -> list[tuple[pl.DataType, list[Any], list[Any]]]:
    return [
        (dtype, [f(i) for i in range(10)], [f(i) for i in range(11)]),
        (
            dtype,
            [f(i) for i in range(1337)],
            [f(i) for i in [0, 1, 5, 7, 101, 1023, 1336, 1337, 1338]],
        ),
        (
            dtype,
            list(
                functools.reduce(
                    lambda x, y: list(x) + y,
                    ([f(i)] * (i % 13) for i in range(1337)),
                    [],
                )
            ),
            [f(i) for i in [0, 1, 5, 7, 101, 1023, 1336, 1337, 1338]],
        ),
        (
            dtype,
            [f(5)] * 37 + [f(10)] * 61 + [f(1996)] * 21,
            [f(i) for i in [1, 5, 10, 1996]],
        ),
    ]


@pytest.mark.slow
@pytest.mark.parametrize("strategy", ["columns", "prefiltered"])
@pytest.mark.parametrize(
    ("dtype", "values", "needles"),
    get_tests_from_dtype(pl.Int8(), lambda x: (x % 256) - 128)
    + get_tests_from_dtype(pl.Int32(), lambda x: x % 256)
    + get_tests_from_dtype(pl.Date(), lambda x: date(year=1 + x, month=10, day=5))
    + get_tests_from_dtype(pl.String(), lambda x: str(x))
    + get_tests_from_dtype(pl.String(), lambda x: "i" * x)
    + get_tests_from_dtype(pl.String(), lambda x: f"long_strings_with_the_number_{x}"),
)
def test_equality_filter(
    strategy: ParallelStrategy,
    dtype: pl.DataType,
    values: list[Any],
    needles: list[Any],
) -> None:
    df = pl.DataFrame(
        [
            pl.Series("a", values, dtype),
        ]
    )

    f = io.BytesIO()
    df.write_parquet(f)

    for needle in needles:
        f.seek(0)
        scan = pl.scan_parquet(f, parallel=strategy)
        try:
            assert_frame_equal(
                df.filter(pl.col.a == pl.lit(needle, dtype)),
                scan.filter(pl.col.a == pl.lit(needle, dtype)).collect(),
            )
        except:
            import sys

            print(f"needle: {needle}", file=sys.stderr)
            raise


def test_nested_string_slice_utf8_21202() -> None:
    s = pl.Series(
        "a",
        [
            ["A" * 128],
            ["A"],
        ],
        pl.List(pl.String()),
    )

    f = io.BytesIO()
    s.to_frame().write_parquet(f)

    f.seek(0)
    assert_series_equal(
        pl.scan_parquet(f).slice(1, 1).collect().to_series(),
        s.slice(1, 1),
    )


def test_filter_true_predicate_21204() -> None:
    f = io.BytesIO()

    df = pl.DataFrame({"a": [1]})
    df.write_parquet(f)
    f.seek(0)
    lf = pl.scan_parquet(f).filter(pl.lit(True))
    assert_frame_equal(lf.collect(), df)


def test_nested_deprecated_int96_timestamps_21332() -> None:
    f = io.BytesIO()

    df = pl.DataFrame({"a": [{"t": datetime(2025, 1, 1)}]})

    pq.write_table(
        df.to_arrow(),
        f,
        use_deprecated_int96_timestamps=True,
    )

    f.seek(0)
    assert_frame_equal(
        pl.read_parquet(f),
        df,
    )


def test_int96_timestamps_respect_scan_schema_time_unit_29184() -> None:
    f = io.BytesIO()

    values = [
        datetime(9999, 12, 31, 23, 59, 59, 999999),
        datetime(1000, 1, 1),
        datetime(2024, 6, 1, 12),
        None,
    ]
    df = pl.DataFrame({"a": values, "b": [{"t": v} for v in values]})

    pq.write_table(
        df.to_arrow(),
        f,
        use_deprecated_int96_timestamps=True,
        store_schema=False,
    )

    f.seek(0)
    assert_frame_equal(pl.scan_parquet(f, schema=df.collect_schema()).collect(), df)


@pytest.mark.parametrize(("unit", "microsecond"), [("ms", 456_000), ("us", 456_789)])
def test_parquet_time_units_from_parquet_type_17440_21392(
    unit: TimeUnit, microsecond: int
) -> None:
    # The Arrow schema stored by pyarrow records the types before they were converted
    # to the units Parquet supports. The Parquet types decide the unit.
    t = datetime(2025, 4, 2, 1, 2, 3, 456_789, tzinfo=UTC)
    tm = time(1, 2, 3)
    d = timedelta(microseconds=5)
    tbl = pa.table(
        {
            "time": pa.array([tm, None], pa.time32("s")),
            "ts": pa.array([t, None], pa.timestamp("ns")),
            "ts_tz": pa.array([t, None], pa.timestamp("ns", "Europe/Amsterdam")),
            "dur": pa.array([d, None], pa.duration("ns")),
            "list": pa.array([[tm, None], None], pa.list_(pa.time32("s"))),
            "struct": pa.array(
                [{"t": t, "d": d}, None],
                pa.struct(
                    [("t", pa.timestamp("ns", "Asia/Tokyo")), ("d", pa.duration("ns"))]
                ),
            ),
            "array": pa.array([[t, None], None], pa.list_(pa.timestamp("ns"), 2)),
            "map": pa.array(
                [[("k", t)], None], pa.map_(pa.string(), pa.timestamp("ns", "UTC"))
            ),
        }
    )
    f = io.BytesIO()
    pq.write_table(tbl, f, coerce_timestamps=unit, allow_truncated_timestamps=True)

    t = t.replace(microsecond=microsecond)
    naive = t.replace(tzinfo=None)
    expected = pl.DataFrame(
        [
            pl.Series("time", [tm, None], pl.Time),
            pl.Series("ts", [naive, None], pl.Datetime(unit)),
            pl.Series("ts_tz", [t, None], pl.Datetime(unit, "Europe/Amsterdam")),
            pl.Series("dur", [d, None], pl.Duration("ns")),
            pl.Series("list", [[tm, None], None], pl.List(pl.Time)),
            pl.Series(
                "struct",
                [{"t": t, "d": d}, None],
                pl.Struct(
                    {"t": pl.Datetime(unit, "Asia/Tokyo"), "d": pl.Duration("ns")}
                ),
            ),
            pl.Series("array", [[naive, None], None], pl.Array(pl.Datetime(unit), 2)),
            pl.Series(
                "map", [{"k": t}, None], pl.Map(pl.String, pl.Datetime(unit, "UTC"))
            ),
        ]
    )

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), expected)
    f.seek(0)
    assert_frame_equal(pl.scan_parquet(f).collect(), expected)


@pytest.mark.parametrize(
    "s",
    [
        pl.Series([timedelta(days=1), None], dtype=pl.Duration("ms")),
        pl.Series([timedelta(microseconds=3), None], dtype=pl.Duration("ns")),
        pl.Series(
            [datetime(2020, 1, 1), None], dtype=pl.Datetime("ns", "Europe/Amsterdam")
        ),
        pl.Series([b"a", None], dtype=pl.Binary),
        pl.Series([1.5, None], dtype=pl.Float16),
        pl.Series(
            [[datetime(2020, 1, 1), None], None],
            dtype=pl.Array(pl.Datetime("us", "Asia/Tokyo"), 2),
        ),
        pl.Series(
            [[[timedelta(1), None]] * 3, None],
            dtype=pl.Array(pl.Array(pl.Duration("ns"), 2), 3),
        ),
        pl.Series(
            [{"x": [Decimal("1.5"), None]}, None],
            dtype=pl.Struct({"x": pl.Array(pl.Decimal(20, 3), 2)}),
        ),
        pl.Series(
            [
                [{"d": timedelta(1), "c": "x", "e": "q", "t": datetime(2020, 1, 1)}],
                None,
            ],
            dtype=pl.List(
                pl.Struct(
                    {
                        "d": pl.Duration("us"),
                        "c": pl.Categorical,
                        "e": pl.Enum(["q", "r"]),
                        "t": pl.Datetime("ns", "America/New_York"),
                    }
                )
            ),
        ),
        pl.Series(
            [{"k": timedelta(1)}, None], dtype=pl.Map(pl.String, pl.Duration("ms"))
        ),
        pl.Series(
            [{"k": "v"}, None], dtype=pl.Map(pl.Categorical, pl.Enum(["v", "w"]))
        ),
    ],
)
def test_parquet_roundtrip_types_from_arrow_schema(s: pl.Series) -> None:
    df = s.alias("a").to_frame()
    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


def test_parquet_map_with_custom_field_names_keeps_arrow_types() -> None:
    # The writer renames the key and value to `key` and `value` in Parquet.
    t = datetime(2020, 1, 1, 12, tzinfo=UTC)
    tbl = pa.table(
        {
            "m": pa.array(
                [[(t, t)], None, [(t, None)]],
                pa.map_(
                    pa.field("k", pa.timestamp("ms", "Asia/Tokyo"), nullable=False),
                    pa.field("v", pa.timestamp("us", "Europe/Amsterdam")),
                ),
            ),
            "l": pa.array(
                [[[("a", t)]], None, []],
                pa.list_(
                    pa.map_(
                        pa.field("kk", pa.string(), nullable=False),
                        pa.field("vv", pa.timestamp("ns", "America/New_York")),
                    )
                ),
            ),
        }
    )
    f = io.BytesIO()
    pq.write_table(tbl, f)

    expected = pl.Schema(
        {
            "m": pl.Map(
                pl.Datetime("ms", "Asia/Tokyo"), pl.Datetime("us", "Europe/Amsterdam")
            ),
            "l": pl.List(pl.Map(pl.String, pl.Datetime("ns", "America/New_York"))),
        }
    )
    f.seek(0)
    assert pl.read_parquet_schema(f) == expected
    f.seek(0)
    df = pl.read_parquet(f)
    assert df.schema == expected
    assert df.to_dicts() == [
        {"m": {t: t}, "l": [{"a": t}]},
        {"m": None, "l": None},
        {"m": {t: None}, "l": []},
    ]
    f.seek(0)
    assert_frame_equal(pl.scan_parquet(f).collect(), df)


def test_parquet_incompatible_arrow_schema_uses_parquet_types() -> None:
    df = pl.DataFrame(
        {
            "i": pl.Series([1, None], dtype=pl.Int32),
            "s": ["x", None],
            "t": [datetime(2020, 1, 1), None],
            "l": [[1], None],
        }
    )
    arrow_schema = pa.schema(
        [
            ("i", pa.string()),
            ("s", pa.int64()),
            ("t", pa.dictionary(pa.int32(), pa.string())),
            ("l", pa.struct([("x", pa.int64())])),
        ]
    )
    encoded = base64.b64encode(arrow_schema.serialize().to_pybytes()).decode()
    f = io.BytesIO()
    df.write_parquet(f, metadata={"ARROW:schema": encoded})

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


def test_final_masked_optional_iteration_21378() -> None:
    # fmt: off
    values = [
        1, 0, 0, 0, 0, 1, 1, 1,
        1, 0, 0, 1, 1, 1, 1, 0,
        0, 1, 1, 1, 0, 1, 0, 0,
        1, 1, 0, 0, 0, 1, 1, 1,
        0, 1, 0, 0, 1, 1, 1, 1,
        0, 1, 1, 1, 0, 1, 0, 1,
        0, 1, 1, 0, 1, 0, 1, 1,
        0, 0, 0, 0, 1, 0, 0, 0,
        0, 1, 1, 1, 0, 0, 1, 1,
        0, 0, 1, 1, 0, 0, 0, 1,
        1, 1, 0, 1, 1, 1, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        1, 1, 1, 1, 1, 1, 1, 0,
        0, 0, 1, 0, 1, 1, 0, 0,
        0, 1, 1, 0, 0, 1, 0, 0,
        1, 1, 1, 1, 0, 0, 1, 0,
        0, 1, 1, 0, 0, 1, 1, 1,
        1, 1, 1, 0, 1, 1, 0, 1,
        0, 1, 0, 1, 0, 1, 0, 1,
        0, 0, 0, 1, 1, 0, 0, 0,
        1, 1, 0, 1, 0, 1, 0, 1,
        0, 1, 0, 0, 0, 0, 0, 1,
        0, 0, 1, 1, 0, 0, 1, 1,
        0, 1, 0, 0, 0, 1, 1, 1,
        1, 0, 1, 0, 1, 0, 1, 1,
        1, 0, 1, 0, 0, 1, 0, 1,
        0, 1, 1, 1, 0, 0, 0, 1,
        1, 1, 1, 1, 1, 1, 0, 0,
        1, 0, 0, 0, 0, 0, 0, 1,
        1, 1, 1, 0, 0, 0, 0, 0,
        1, 1, 1, 0, 0, 0, 1, 1,
        0, 0, 0, 0, 0, 1, 1, 0,
        0, 0, 1, 0, 0, 0, 0, 1,
        0, 0, 0, 0, 0, 1, 0, 0,
        1, 0, 1, 0, 0, 1, 0, 0,
        0, 1, 1, 1, 0, 0, 1, 1,
        1, 0, 1, 1, 0, 0, 0, 1,
        0, 0, 1, 1, 0, 1, 0, 1,
        0, 1, 1, 1, 0, 0, 0, 1,
        0, 0, 0, 1, 0, 1, 0, 1,
        0, 1, 0, 1, 0, 1, 1, 1,
        1, 0, 1, 1, 1, 1, 1, 0,
        1, 0, 1, 0, 0, 0, 1, 1,
        0, 0, 0, 1, 0, 0, 1, 0,
        0, 1, 0, 0, 1, 0, 1, 1,
        1, 0, 0, 1, 0, 1, 1, 0,
        0, 1, 0, 1, 1, 0, 1, 0,
        0, 0, 0, 1, 1, 1, 0, 0,
        0, 1, 0, 1, 1, 0, 1, 1,
        1, 1, 0, 1, 0, 1, 0, 1,
        1, 1, 0, 1, 0, 0, 1, 0,
        1, 1, 0, 1, 1, 0, 0, 1,
        0, 0, 0, 0, 0, 1, 0, 0,
        0, 1, 0, 0, 1, 1, 1, 1,
        1, 0, 1, 1, 1, 0, 1, 1,
        1, 1, 0, 0, 0, 0, 1, 1,
    ]

    df = pl.DataFrame(
        [
            pl.Series("x", [None if x == 1 else 0.0 for x in values], pl.Float32),
            pl.Series(
                "f",
                [False] * 164 +
                [True] * 10 +
                [False] * 264 +
                [True] * 10,
                pl.Boolean(),
            ),
        ]
    )

    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)

    output = pl.scan_parquet(f, parallel="prefiltered").filter(pl.col.f).collect()
    assert_frame_equal(df.filter(pl.col.f), output)


def test_predicate_empty_is_in_21450() -> None:
    f = io.BytesIO()
    df = pl.DataFrame({"a": [1, 2], "b": [3, 4]})
    df.write_parquet(f)

    f.seek(0)
    assert_frame_equal(
        df.clear(),
        pl.scan_parquet(f).filter(pl.col("a").is_in([])).collect(),
    )


@pytest.mark.write_disk
def test_scan_parquet_filter_statistics_load_missing_column_21391(
    tmp_path: Path,
) -> None:
    root = tmp_path
    dfs = [pl.DataFrame({"x": 1, "y": 1}), pl.DataFrame({"x": 2})]

    for i, df in enumerate(dfs):
        df.write_parquet(root / f"{i}.parquet")

    assert_frame_equal(
        (
            pl.scan_parquet(root, missing_columns="insert")
            .filter(pl.col("y") == 1)
            .collect()
        ),
        pl.DataFrame({"x": 1, "y": 1}),
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "ty",
    [
        (lambda i: i, pl.Int8, True),
        (lambda i: datetime(year=2025, month=9, day=i), pl.Datetime, True),
        (lambda i: float(i), pl.Float32, True),
        (lambda i: str(i), pl.String, True),
        (lambda i: str(i) + "make it a bit longer", pl.String, True),
        (lambda i: [i, i + 7] * (i % 3), pl.List(pl.Int32), True),
        (lambda i: {"x": i}, pl.Struct({"x": pl.Int32}), True),
        (lambda i: [i, i + 3, i + 7], pl.Array(pl.Int32, 3), False),
    ],
)
def test_filter_nulls_21538(ty: tuple[Callable[[int], Any], pl.DataType, bool]) -> None:
    i_to_value, dtype, do_no_dicts = ty

    patterns: list[list[int | None]] = [
        [None, None, None, None, None],
        [1, None, None, 2, None],
        [None, 1, 2, 3, 4],
        [1, 2, 3, 4, None],
        [None, 1, 2, 3, None],
        [None, 1, None, 3, None],
        [1, 2, 3, 4, 5],
    ]

    df = pl.DataFrame(
        [
            pl.Series(
                f"p{i}", [None if v is None else i_to_value(v) for v in pattern], dtype
            )
            for i, pattern in enumerate(patterns)
        ]
    )

    fs = []

    dicts_f = io.BytesIO()
    df.write_parquet(dicts_f)
    fs += [dicts_f]

    if do_no_dicts:
        no_dicts_f = io.BytesIO()
        pq.write_table(df.to_arrow(), no_dicts_f, use_dictionary=False)
        fs += [no_dicts_f]

    for f in fs:
        for i in range(len(patterns)):
            f.seek(0)
            assert_frame_equal(
                pl.scan_parquet(f).filter(pl.col(f"p{i}").is_null()).collect(),
                df.filter(pl.col(f"p{i}").is_null()),
            )

            f.seek(0)
            assert_frame_equal(
                pl.scan_parquet(f).filter(pl.col(f"p{i}").is_not_null()).collect(),
                df.filter(pl.col(f"p{i}").is_not_null()),
            )


def test_unspecialized_decoding_prefiltering() -> None:
    df = pl.DataFrame(
        {
            "a": [None, None, None, "abc"],
            "b": [False, True, False, True],
        }
    )

    cols = df.columns

    encodings = dict.fromkeys(cols, "DELTA_LENGTH_BYTE_ARRAY")
    encodings["b"] = "PLAIN"

    f = io.BytesIO()
    pq.write_table(
        df.to_arrow(),
        f,
        use_dictionary=False,
        column_encoding=encodings,
    )

    f.seek(0)
    expr = pl.col("b")
    result = (
        pl.scan_parquet(f, parallel="prefiltered")
        .filter(expr)
        .collect(engine="streaming")
    )
    assert_frame_equal(result, df.filter(expr))


@pytest.mark.parametrize("parallel", ["columns", "row_groups"])
def test_filtering_on_other_parallel_modes_with_statistics(
    parallel: ParallelStrategy,
) -> None:
    f = io.BytesIO()

    pl.DataFrame(
        {
            "a": [1, 4, 9, 2, 4, 8, 3, 4, 7],
        }
    ).write_parquet(f, row_group_size=3)

    f.seek(0)
    assert_series_equal(
        pl.scan_parquet(f, parallel=parallel)
        .filter(pl.col.a == 4)
        .collect()
        .to_series(),
        pl.Series("a", [4, 4, 4]),
    )


def test_filter_on_logical_dtype_22252() -> None:
    f = io.BytesIO()
    pl.Series("a", [datetime(1996, 10, 5)]).to_frame().write_parquet(f)
    f.seek(0)
    pl.scan_parquet(f).filter(pl.col.a.dt.weekday() == 6).collect()


@pytest.mark.parametrize("parallel", ["prefiltered", "none"])
@pytest.mark.parametrize("coerce_timestamps", ["ms", "us"])
def test_filter_pyarrow_timestamp_seconds_28609(
    parallel: ParallelStrategy,
    coerce_timestamps: Literal["ms", "us"],
) -> None:
    f = io.BytesIO()
    pq.write_table(
        pa.table(
            {
                "ts": pa.array([datetime(2022, 1, 1)] * 5, type=pa.timestamp("s")),
                "val": pa.array(range(5), type=pa.int64()),
            }
        ),
        f,
        coerce_timestamps=coerce_timestamps,
    )

    f.seek(0)
    target = pl.read_parquet(f)["ts"][0]
    f.seek(0)
    result = (
        pl.scan_parquet(f, parallel=parallel).filter(pl.col("ts") == target).collect()
    )

    assert result.height == 5


def test_filter_nan_22289() -> None:
    f = io.BytesIO()
    pl.DataFrame(
        {"a": [1, 2, float("nan")], "b": [float("nan"), 5, 6]}, strict=False
    ).write_parquet(f)

    f.seek(0)
    lf = pl.scan_parquet(f)

    assert_frame_equal(
        lf.collect().filter(pl.col.a.is_not_nan()),
        lf.filter(pl.col.a.is_not_nan()).collect(),
    )

    assert_frame_equal(
        lf.collect().filter(pl.col.a.is_nan()),
        lf.filter(pl.col.a.is_nan()).collect(),
    )


def test_encode_utf8_check_22467() -> None:
    f = io.BytesIO()
    values = ["😀" * 129, "😀"]

    pq.write_table(pl.Series(values).to_frame().to_arrow(), f, use_dictionary=False)

    f.seek(0)
    pl.scan_parquet(f).slice(1, 1).collect()


def test_reencode_categoricals_22385() -> None:
    tbl = pl.Series("a", ["abc"], pl.Categorical()).to_frame().to_arrow()
    tbl = tbl.cast(
        pa.schema(
            [
                pa.field(
                    "a",
                    pa.dictionary(pa.int32(), pa.large_string()),
                    metadata=tbl.schema[0].metadata,
                ),
            ]
        )
    )

    f = io.BytesIO()
    pq.write_table(tbl, f)

    f.seek(0)
    pl.scan_parquet(f).collect()


def test_categorical_dictionary_columns_with_plain_page_28959() -> None:
    values = [f"category_value_{i}" for i in range(100)]
    df = pl.DataFrame({"cat": values}).with_columns(pl.col("cat").cast(pl.Categorical))

    f = io.BytesIO()
    pq.write_table(df.to_arrow(), f, use_dictionary=False)

    f.seek(0)
    result = pl.read_parquet(f)

    assert result["cat"].dtype == pl.Categorical
    assert_frame_equal(result, df, categorical_as_str=True)


@pytest.mark.parametrize(
    ("data_page_version", "encoding"),
    [
        # `num_values` 1000, `encoding` PLAIN
        ("1.0", b"\x2c\x15\xd0\x0f\x15\x00"),
        # `num_values` 1000, `num_nulls` 0, `num_rows` 1000, `encoding` PLAIN
        ("2.0", b"\x5c\x15\xd0\x0f\x15\x00\x15\xd0\x0f\x15\x00"),
    ],
)
def test_categorical_dictionary_encoded_page_without_dictionary_raises(
    tmp_path: Path, data_page_version: str, encoding: bytes
) -> None:
    # Mark the PLAIN page of a column chunk without a dictionary page as RLE_DICTIONARY.
    path = tmp_path / "no_dictionary.parquet"
    df = pl.DataFrame({"idx": range(1000), "cat": [str(i % 7) for i in range(1000)]})
    df = df.cast({"idx": pl.Int32, "cat": pl.Categorical})
    pq.write_table(
        df.to_arrow(),
        path,
        compression="none",
        use_dictionary=False,
        data_page_version=data_page_version,
    )
    offset = pq.ParquetFile(path).metadata.row_group(0).column(1).data_page_offset
    data = bytearray(path.read_bytes())
    data[data.index(encoding, offset) + len(encoding) - 1] = 0x10  # RLE_DICTIONARY
    path.write_bytes(data)
    _assert_reads_raise(path, r'"RleDictionary"-encoded optional parquet pages')


@pytest.mark.parametrize("use_dictionary", [False, True])
def test_required_categorical_in_nullable_struct(
    tmp_path: Path, use_dictionary: bool
) -> None:
    cat_field = pl.Series("cat", ["a"], pl.Categorical).to_frame().to_arrow().schema[0]
    struct_type = pa.struct([cat_field.with_nullable(False)])
    rows = [None] * 64 + [{"cat": f"a{i}"} for i in range(16)]
    rows += [None] * 16 + [{"cat": f"b{i}"} for i in range(16)] + [None] * 16
    table = pa.table(
        {
            "idx": pa.array(range(len(rows)), pa.int32()),
            "s": pa.array(rows, struct_type),
        }
    )
    path = tmp_path / "required_categorical.parquet"
    pq.write_table(
        table,
        path,
        use_dictionary=use_dictionary,
        dictionary_pagesize_limit=1,
        row_group_size=64,
        data_page_size=1,
        write_batch_size=8,
    )
    _assert_nested_reads(path, pl.DataFrame(table), offset=3, length=12)


@pytest.mark.parametrize("dtype", [pl.Categorical(), pl.Enum(["a", "b", "c", "d"])])
@pytest.mark.parametrize(
    "writer", ["polars", "pyarrow_plain", "pyarrow_fallback", "pyarrow_no_metadata"]
)
def test_categorical_prefiltering(dtype: pl.DataType, writer: str) -> None:
    # The first two row groups have no nulls, the last two do.
    values: list[str | None] = ["a", "b", "c", "a", "d", "b", "a", "c"] * 2
    values += ["a", None, "b", None, "c", "a", None, "d"] * 2
    df = pl.DataFrame(
        {
            "cat": pl.Series(values, dtype=dtype),
            "other": pl.Series(values[::-1], dtype=dtype),
            "i": range(len(values)),
        }
    )

    f = io.BytesIO()
    if writer == "polars":
        df.write_parquet(f, row_group_size=8)
    elif writer == "pyarrow_no_metadata":
        tbl = df.to_arrow()
        schema = pa.schema([field.remove_metadata() for field in tbl.schema])
        pq.write_table(tbl.cast(schema), f, row_group_size=8)
    else:
        pq.write_table(
            df.to_arrow(),
            f,
            row_group_size=8,
            use_dictionary=writer == "pyarrow_fallback",
            dictionary_pagesize_limit=1,
            data_page_size=1,
            write_batch_size=2,
        )

    for expr in [
        pl.col("cat") == "a",
        pl.col("cat") != "a",
        pl.col("cat").is_in(["b", "d"]),
        pl.col("cat").is_null(),
        pl.col("cat").is_null() | (pl.col("cat") == "c"),
        pl.col("i") % 3 == 0,
    ]:
        f.seek(0)
        result = pl.scan_parquet(f, parallel="prefiltered").filter(expr).collect()
        assert_frame_equal(
            result,
            df.filter(expr),
            check_dtypes=writer != "pyarrow_no_metadata",
            categorical_as_str=True,
        )


@pytest.mark.parametrize("use_dictionary", [True, False])
def test_enum_prefiltering_unknown_values(use_dictionary: bool) -> None:
    tbl = pl.DataFrame(
        {"e": pl.Series(["a", "b", None, "a"], dtype=pl.Enum(["a", "b"]))}
    ).to_arrow()
    metadata = (
        pl.Series("e", [], pl.Enum(["a"])).to_frame().to_arrow().schema[0].metadata
    )
    schema = pa.schema([tbl.schema[0].with_metadata(metadata)])

    f = io.BytesIO()
    pq.write_table(tbl.cast(schema), f, use_dictionary=use_dictionary)

    f.seek(0)
    df = pl.read_parquet(f)
    assert df["e"].to_list() == ["a", None, None, "a"]

    for expr in [
        pl.col("e").is_null(),
        pl.col("e").is_not_null(),
        pl.col("e") == "a",
        pl.col("e") == "b",
        pl.col("e").is_in(["a", "b"]),
        pl.col("e").is_in(["b"]),
        pl.col("e").is_in(["a", None], nulls_equal=True),
        pl.col("e").eq_missing("a"),
    ]:
        f.seek(0)
        result = (
            pl.scan_parquet(f, parallel="prefiltered", use_statistics=False)
            .filter(expr)
            .collect()
        )
        assert_frame_equal(result, df.filter(expr))


@pytest.mark.parametrize("use_dictionary", [True, False])
def test_categorical_equal_prefiltering_adds_no_unused_values(
    use_dictionary: bool,
) -> None:
    dtype = pl.Categorical(pl.Categories.random())
    dictionary = pa.array(["used", "other"] + [f"unused{i}" for i in range(10)])
    keys = pa.array([0, None, 1, 0] * 25, pa.uint32())
    metadata = pl.Series("c", [], dtype).to_frame().to_arrow().schema[0].metadata
    tbl = pa.table({"c": pa.DictionaryArray.from_arrays(keys, dictionary)})
    tbl = tbl.cast(pa.schema([tbl.schema[0].with_metadata(metadata)]))

    f = io.BytesIO()
    pq.write_table(tbl, f, use_dictionary=use_dictionary)

    for expr, expected in [
        (pl.col("c") == "used", ["used"] * 50),
        (pl.col("c").is_in(["used", "other"]), ["used", "other", "used"] * 25),
    ]:
        f.seek(0)
        result = (
            pl.scan_parquet(f, parallel="prefiltered", use_statistics=False)
            .filter(expr)
            .collect()
        )
        assert result["c"].cast(pl.String).to_list() == expected
    assert sorted(dtype.categories.to_series().to_list()) == ["other", "used"]


@pytest.mark.parametrize("key_type", [pa.uint8(), pa.int32()])
@pytest.mark.parametrize("use_dictionary", [True, False])
def test_categorical_prefiltering_unused_dictionary_values(
    key_type: pa.DataType, use_dictionary: bool
) -> None:
    dtype = pl.Categorical(pl.Categories.random(physical=pl.UInt8))
    filler = pl.Series([f"x{i}" for i in range(250)], dtype=dtype)

    # The unused dictionary values do not fit in the categories.
    dictionary = pa.array(["used"] + [f"unused{i}" for i in range(10)])
    keys = pa.array([None, 0, 0, None] * 25, key_type)
    metadata = pl.Series("c", [], dtype).to_frame().to_arrow().schema[0].metadata
    tbl = pa.table({"c": pa.DictionaryArray.from_arrays(keys, dictionary)})
    tbl = tbl.cast(pa.schema([tbl.schema[0].with_metadata(metadata)]))

    f = io.BytesIO()
    pq.write_table(tbl, f, use_dictionary=use_dictionary)

    for expr in [pl.col("c").is_not_null(), pl.col("c") == "used"]:
        f.seek(0)
        result = (
            pl.scan_parquet(f, parallel="prefiltered", use_statistics=False)
            .filter(expr)
            .collect()
        )
        f.seek(0)
        assert_frame_equal(result, pl.read_parquet(f).filter(expr))
    assert dtype.categories.to_series().len() == 251
    assert filler.len() == 250


@pytest.mark.parametrize(
    "dtype", [pl.Categorical, pl.Enum(["1", "2"]), pl.String, pl.Int64]
)
@pytest.mark.parametrize("has_nulls", [False, True])
def test_prefiltering_null_predicate_fails(dtype: pl.DataType, has_nulls: bool) -> None:
    values = ["1", None, "2", "1"] if has_nulls else ["1", "2"]
    df = pl.DataFrame(
        {"c": pl.Series(values * 25).cast(dtype), "x": range(len(values) * 25)}
    )
    f = io.BytesIO()
    df.write_parquet(f)

    # Evaluating this on a null fails.
    expr = pl.col("c").cast(pl.String).fill_null("invalid").cast(pl.Int64) == 1
    f.seek(0)
    q = pl.scan_parquet(f, parallel="prefiltered", use_statistics=False).filter(expr)
    if has_nulls:
        with pytest.raises(pl.exceptions.InvalidOperationError):
            df.filter(expr)
        with pytest.raises(pl.exceptions.PolarsError):
            q.collect()
    else:
        assert_frame_equal(q.collect(), df.filter(expr))


@pytest.mark.parametrize("null_rows", [[0], [1], [3], [0, 1, 3]])
@pytest.mark.parametrize("use_dictionary", [False, True])
def test_prefiltering_fallible_predicate_skips_null_slots_28521(
    null_rows: list[int], use_dictionary: bool
) -> None:
    df = pl.DataFrame(
        {
            "d": [None if i in null_rows else "2021-06-15" for i in range(4)],
            "n": [None if i in null_rows else "7" for i in range(4)],
        }
    )
    f = io.BytesIO()
    pq.write_table(df.to_arrow(), f, use_dictionary=use_dictionary)

    # These raise on the values under null rows, e.g. "".
    parsed = pl.col("d").str.strptime(pl.Date, "%Y-%m-%d", strict=True)
    for expr in [
        parsed.is_not_null(),
        parsed.is_null(),
        parsed > date(2021, 1, 1),
        pl.col("d").str.to_date("%Y-%m-%d") > date(2021, 1, 1),
        pl.col("n").str.to_integer() > 5,
        pl.col("n").cast(pl.Int64) > 5,
        pl.col("n").str.json_decode(pl.Int64) > 5,
    ]:
        f.seek(0)
        q = pl.scan_parquet(f, parallel="prefiltered", use_statistics=False)
        assert_frame_equal(q.filter(expr).collect(), df.filter(expr))


def test_prefiltering_fallible_predicate_raises_on_invalid_value_28521() -> None:
    df = pl.DataFrame({"d": ["2021-06-15", "invalid", None]})
    f = io.BytesIO()
    df.write_parquet(f)

    expr = pl.col("d").str.strptime(pl.Date, "%Y-%m-%d", strict=True).is_not_null()
    f.seek(0)
    q = pl.scan_parquet(f, parallel="prefiltered", use_statistics=False).filter(expr)
    with pytest.raises(pl.exceptions.PolarsError):
        q.collect()


def test_parquet_read_timezone_22506() -> None:
    f = io.BytesIO()

    pd.DataFrame(
        {
            "a": [1, 2],
            "b": pd.to_datetime(
                ["2020-01-01T00:00:00+01:00", "2020-01-02T00:00:00+01:00"]
            ),
        }
    ).to_parquet(f)

    assert b'"metadata": {"timezone": "+01:00"}}' in f.getvalue()

    f.seek(0)

    pd_version = parse_version(pd.__version__)
    time_unit: TimeUnit = "us" if pd_version >= (3,) else "ns"

    assert_frame_equal(
        pl.read_parquet(f),
        pl.DataFrame(
            {
                "a": [1, 2],
                "b": [
                    datetime(2020, 1, 1, tzinfo=ZoneInfo("Etc/GMT-1")),
                    datetime(2020, 1, 2, tzinfo=ZoneInfo("Etc/GMT-1")),
                ],
            },
            schema={
                "a": pl.Int64,
                "b": pl.Datetime(time_unit=time_unit, time_zone="Etc/GMT-1"),
            },
        ),
    )


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize("lazy", [True, False])
def test_read_write_metadata(static: bool, lazy: bool) -> None:
    metadata = {"hello": "world", "something": "else"}
    md: ParquetMetadata = metadata
    if not static:
        md = lambda ctx: metadata  # noqa: E731

    df = pl.DataFrame({"a": [1, 2, 3]})

    f = io.BytesIO()
    if lazy:
        df.lazy().sink_parquet(f, metadata=md)
    else:
        df.write_parquet(f, metadata=md)

    f.seek(0)
    actual = pl.read_parquet_metadata(f)
    assert "ARROW:schema" in actual
    assert metadata == {k: v for k, v in actual.items() if k != "ARROW:schema"}


@pytest.mark.write_disk
def test_metadata_callback_info(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": [1, 2, 3]})
    num_writes = 0

    def fn_metadata(ctx: ParquetMetadataContext) -> dict[str, str]:
        nonlocal num_writes
        num_writes += 1
        return {}

    df.write_parquet(tmp_path, partition_by="a", metadata=fn_metadata)

    assert num_writes == len(df)


def test_multiple_sorting_columns() -> None:
    df = pl.DataFrame(
        {
            "a": [1, 1, 1, 2, 2, 2],
            "b": [1, 2, 3, 1, 2, 3],
        }
    )

    f = io.BytesIO()
    pq.write_table(
        df.to_arrow(),
        f,
        sorting_columns=[pq.SortingColumn(0), pq.SortingColumn(1)],
    )

    f.seek(0)
    roundtrip = pl.read_parquet(f)
    assert roundtrip.get_column("a").is_sorted()
    assert not roundtrip.get_column("b").is_sorted()
    assert_frame_equal(roundtrip.sort("b"), df.sort("b"))


@pytest.mark.write_disk
def test_read_parquet_duplicate_range_start_fetch_23139(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "data.parquet"

    df = pl.DataFrame(
        schema={
            "a": pl.Boolean,
            "b": pl.Boolean,
        }
    )

    df.write_parquet(path, use_pyarrow=True)

    assert_frame_equal(pl.read_parquet(path), df)


@pytest.mark.parametrize(
    ("value", "scan_dtype", "filter_expr"),
    [
        (pl.lit(1, dtype=pl.Int8), pl.Int16, pl.col("x") > 1),
        (pl.lit(1.0, dtype=pl.Float64), pl.Float32, pl.col("x") < 0.0),
        (pl.lit(1.0, dtype=pl.Float32), pl.Float64, pl.col("x") < 0.0),
        (
            pl.lit(
                datetime(2025, 1, 1),
                dtype=pl.Datetime(time_unit="ns", time_zone="Europe/Amsterdam"),
            ),
            pl.Datetime(time_unit="ms", time_zone="Australia/Sydney"),
            pl.col("x")
            != pl.lit(
                datetime(2025, 1, 1, 10),
                dtype=pl.Datetime(time_unit="ms", time_zone="Australia/Sydney"),
            ),
        ),
        # Note: This is not implemented at all
        # (
        #     pl.lit({"a": 1}, dtype=pl.Struct({"a": pl.Int8})),
        #     pl.Struct({"a": pl.Int64}),
        #     pl.col("x").struct.field("a") > 1,
        # ),
    ],
)
def test_scan_parquet_skip_row_groups_with_cast(
    value: Any,
    scan_dtype: pl.DataType,
    filter_expr: pl.Expr,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    f = io.BytesIO()

    df = pl.select(x=value)

    df.write_parquet(f)
    f.seek(0)

    q = pl.scan_parquet(
        f,
        schema={"x": scan_dtype},
        cast_options=pl.ScanCastOptions(
            integer_cast="upcast",
            float_cast=["upcast", "downcast"],
            datetime_cast=("convert-timezone", "nanosecond-downcast"),
            missing_struct_fields="insert",
        ),
    ).filter(filter_expr)

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = q.collect()
    assert "reading 0 / 1 row groups" in capfd.readouterr().err

    assert_frame_equal(out, pl.DataFrame(schema={"x": scan_dtype}))


@pytest.mark.parametrize(
    ("value", "scan_dtype", "filter_expr"),
    [
        (pl.lit(1, dtype=pl.Int8), pl.Int16, pl.col("x") == 1),
        (pl.lit(1.0, dtype=pl.Float64), pl.Float32, pl.col("x") == 1.0),
        (pl.lit(1.0, dtype=pl.Float32), pl.Float64, pl.col("x") == 1.0),
        (
            pl.lit(
                datetime(2025, 1, 1),
                dtype=pl.Datetime(time_unit="ns", time_zone="Europe/Amsterdam"),
            ),
            pl.Datetime(time_unit="ms", time_zone="Australia/Sydney"),
            pl.col("x")
            == pl.lit(
                datetime(2025, 1, 1, 10),
                dtype=pl.Datetime(time_unit="ms", time_zone="Australia/Sydney"),
            ),
        ),
        (
            pl.lit({"a": 1}, dtype=pl.Struct({"a": pl.Int8})),
            pl.Struct({"a": pl.Int64}),
            pl.col("x").struct.field("a") == 1,
        ),
    ],
)
@pytest.mark.may_fail_cloud  # reason: looks at stdout
def test_scan_parquet_skip_row_groups_with_cast_inclusions(
    value: Any,
    scan_dtype: pl.DataType,
    filter_expr: pl.Expr,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    f = io.BytesIO()
    df = pl.select(x=value)
    df.write_parquet(f)

    f.seek(0)
    q = pl.scan_parquet(
        f,
        schema={"x": scan_dtype},
        cast_options=pl.ScanCastOptions(
            integer_cast="upcast",
            float_cast=["upcast", "downcast"],
            datetime_cast=("convert-timezone", "nanosecond-downcast"),
            missing_struct_fields="insert",
        ),
    ).filter(filter_expr)

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = q.collect()
    assert "reading 1 / 1 row groups" in capfd.readouterr().err

    assert_frame_equal(out, pl.select(x=value).select(pl.first().cast(scan_dtype)))


@pytest.mark.parametrize(
    ("write_value", "scan_dtype", "filter_expr", "expected_value"),
    [
        (
            {"a": 1},
            pl.Struct({"a": pl.Int64, "b": pl.Int64}),
            pl.col("s").struct.field("b").is_null(),
            {"a": 1, "b": None},
        ),
        (
            {"t": {"a": 1}},
            pl.Struct({"t": pl.Struct({"a": pl.Int64, "b": pl.Int64})}),
            pl.col("s").struct.field("t").struct.field("b").is_null(),
            {"t": {"a": 1, "b": None}},
        ),
    ],
)
def test_scan_parquet_skip_row_groups_missing_struct_field(
    write_value: dict[str, Any],
    scan_dtype: pl.DataType,
    filter_expr: pl.Expr,
    expected_value: dict[str, Any],
) -> None:
    # Missing struct field.
    f = io.BytesIO()
    pl.DataFrame({"s": [write_value, write_value]}).write_parquet(f)
    f.seek(0)

    q = pl.scan_parquet(
        f,
        schema={"s": scan_dtype},
        cast_options=pl.ScanCastOptions(missing_struct_fields="insert"),
    ).filter(filter_expr)

    expected = pl.DataFrame(
        {"s": [expected_value, expected_value]}, schema={"s": scan_dtype}
    )

    assert_frame_equal(q.collect(), expected)
    assert_frame_equal(
        q.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)), expected
    )


def test_scan_parquet_skip_row_groups_missing_struct_field_whole_struct_is_null(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Null structs must not be skipped because of an inserted field.
    f = io.BytesIO()
    pl.DataFrame(
        {"s": [{"a": 1}, {"a": 2}, None, None]},
        schema={"s": pl.Struct({"a": pl.Int64})},
    ).write_parquet(f, row_group_size=2, statistics="full")
    f.seek(0)

    q = pl.scan_parquet(
        f,
        schema={"s": pl.Struct({"a": pl.Int64, "b": pl.Int64})},
        cast_options=pl.ScanCastOptions(missing_struct_fields="insert"),
    ).filter(pl.col("s").is_null())

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = q.collect()
    assert "reading 1 / 2 row groups" in capfd.readouterr().err

    expected = pl.DataFrame(
        {"s": [None, None]}, schema={"s": pl.Struct({"a": pl.Int64, "b": pl.Int64})}
    )
    assert_frame_equal(out, expected)


def test_scan_parquet_skip_row_groups_struct_cast_keeps_null_count(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # A cast struct field keeps its null count.
    f = io.BytesIO()
    pl.DataFrame(
        {"s": [{"a": 1}, {"a": 2}]}, schema={"s": pl.Struct({"a": pl.Int8})}
    ).write_parquet(f)
    f.seek(0)

    q = pl.scan_parquet(
        f,
        schema={"s": pl.Struct({"a": pl.Int64})},
        cast_options=pl.ScanCastOptions(integer_cast="upcast"),
    ).filter(pl.col("s").struct.field("a").is_null())

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = q.collect()
    assert "reading 0 / 1 row groups" in capfd.readouterr().err
    assert_frame_equal(out, pl.DataFrame(schema={"s": pl.Struct({"a": pl.Int64})}))


@pytest.mark.parametrize(
    ("write_values", "scan_dtype", "filter_expr", "expected_value"),
    [
        (
            [{"a": 1}, {"a": 2}, {"a": None}, {"a": None}],
            pl.Struct({"a": pl.Int64, "b": pl.Int64}),
            pl.col("s").struct.field("a").is_null(),
            {"a": None, "b": None},
        ),
        (
            [{"t": {"a": 1}}, {"t": {"a": 2}}, {"t": {"a": None}}, {"t": {"a": None}}],
            pl.Struct({"t": pl.Struct({"a": pl.Int64, "b": pl.Int64})}),
            pl.col("s").struct.field("t").struct.field("a").is_null(),
            {"t": {"a": None, "b": None}},
        ),
    ],
)
def test_scan_parquet_skip_row_groups_struct_insert_keeps_sibling_null_count(
    write_values: list[dict[str, Any]],
    scan_dtype: pl.DataType,
    filter_expr: pl.Expr,
    expected_value: dict[str, Any],
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # An inserted field keeps the null count of its siblings.
    f = io.BytesIO()
    pl.DataFrame({"s": write_values}).write_parquet(
        f, row_group_size=2, statistics="full"
    )
    f.seek(0)

    q = pl.scan_parquet(
        f,
        schema={"s": scan_dtype},
        cast_options=pl.ScanCastOptions(missing_struct_fields="insert"),
    ).filter(filter_expr)

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = q.collect()
    assert "reading 1 / 2 row groups" in capfd.readouterr().err

    expected = pl.DataFrame(
        {"s": [expected_value, expected_value]}, schema={"s": scan_dtype}
    )
    assert_frame_equal(out, expected)


def test_scan_parquet_skip_row_groups_struct_null_upcast(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # A null-upcast field keeps the null count of its siblings.
    arrow_schema = pa.schema([("s", pa.struct([("a", pa.int64()), ("x", pa.null())]))])
    tbl = pa.table(
        {
            "s": [
                {"a": 1, "x": None},
                {"a": 2, "x": None},
                {"a": None, "x": None},
                {"a": None, "x": None},
            ]
        },
        schema=arrow_schema,
    )
    f = io.BytesIO()
    pq.write_table(tbl, f, row_group_size=2, write_statistics=True)
    f.seek(0)

    q = pl.scan_parquet(
        f, schema={"s": pl.Struct({"a": pl.Int64, "x": pl.Struct({"y": pl.Int64})})}
    ).filter(pl.col("s").struct.field("a").is_null())

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = q.collect()
    assert "reading 1 / 2 row groups" in capfd.readouterr().err

    expected = pl.DataFrame(
        {"s": [{"a": None, "x": None}, {"a": None, "x": None}]},
        schema={"s": pl.Struct({"a": pl.Int64, "x": pl.Struct({"y": pl.Int64})})},
    )
    assert_frame_equal(out, expected)


def test_scan_parquet_skip_row_groups_struct_extra_field_dropped(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    # Dropped extra struct field.
    f = io.BytesIO()
    pl.DataFrame(
        {
            "s": [
                {"a": 1, "b": 1},
                {"a": 2, "b": 1},
                {"a": None, "b": 1},
                {"a": None, "b": 1},
            ]
        }
    ).write_parquet(f, row_group_size=2, statistics="full")
    f.seek(0)

    q = pl.scan_parquet(
        f,
        schema={"s": pl.Struct({"a": pl.Int64})},
        cast_options=pl.ScanCastOptions(extra_struct_fields="ignore"),
    ).filter(pl.col("s").struct.field("a").is_null())

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = q.collect()
    assert "reading 1 / 2 row groups" in capfd.readouterr().err

    expected = pl.DataFrame(
        {"s": [{"a": None}, {"a": None}]}, schema={"s": pl.Struct({"a": pl.Int64})}
    )
    assert_frame_equal(out, expected)


@pytest.mark.may_fail_cloud  # reason: looks at stdout
@pytest.mark.parametrize(
    ("df", "predicate", "reading"),
    [
        # Per-field pruning: `s.field("a")` uses field a's own min/max, so rg0 (a == 0)
        # and rg2 (a == 2) are skipped even though sibling b varies within every group.
        pytest.param(
            pl.DataFrame(
                {
                    "s": [
                        {"a": 0, "b": 100},
                        {"a": 0, "b": 200},
                        {"a": 1, "b": 300},
                        {"a": 1, "b": 400},
                        {"a": 2, "b": 500},
                        {"a": 2, "b": 600},
                    ]
                }
            ),
            pl.col("s").struct.field("a") == 1,
            "1 / 3",
            id="field",
        ),
        # Whole-struct is_null via per-field null counts: a struct is null only where
        # every field is null, so groups with no null struct are skipped (#26239).
        pytest.param(
            pl.DataFrame(
                {
                    "s": [
                        None,
                        None,
                        {"x": 1, "y": 1},
                        {"x": 2, "y": 2},
                        {"x": 3, "y": 3},
                        {"x": 4, "y": 4},
                    ]
                }
            ),
            pl.col("s").is_null(),
            "1 / 3",
            id="is_null_26239",
        ),
        # is_null needs only *one* never-null field to rule out a null struct (a null
        # struct nulls every field), so rg0 is pruned via x despite y's field-null and
        # rg2 is non-null. rg1's genuine null structs are matched (read). rg3's present
        # all-null structs ({x: None, y: None}) are not null structs but bump x_nc/y_nc
        # like one, so rg3 is read on its own merit and excluded by is_null.
        pytest.param(
            pl.DataFrame(
                {
                    "s": [
                        {"x": 1, "y": None},
                        {"x": 2, "y": 20},
                        None,
                        None,
                        {"x": 3, "y": 30},
                        {"x": 4, "y": 40},
                        {"x": None, "y": None},
                        {"x": None, "y": None},
                    ]
                }
            ),
            pl.col("s").is_null(),
            "2 / 4",
            id="is_null_field_null_pruned",
        ),
    ],
)
def test_scan_parquet_skip_row_groups_struct(
    df: pl.DataFrame,
    predicate: pl.Expr,
    reading: str,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Struct statistics prune parquet row groups: only the groups that can match the
    # predicate are read; the rest are skipped using the struct's per-field
    # min/max/null-count statistics.
    f = io.BytesIO()
    df.write_parquet(f, row_group_size=2, statistics="full")
    f.seek(0)

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = pl.scan_parquet(f).filter(predicate).collect()

    assert_frame_equal(out, df.filter(predicate))
    assert f"Predicate pushdown: reading {reading} row groups" in capfd.readouterr().err


@pytest.mark.parametrize("dtype", [pl.Int128, pl.UInt128])
def test_skip_row_groups_without_bounds_uses_null_count(
    dtype: pl.DataType,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # 128-bit statistics give no min/max, but their null counts still prune.
    df = pl.DataFrame({"k": pl.Series([1, None, 3, 4, 5, 6, 7, 8], dtype=dtype)})
    f = io.BytesIO()
    df.write_parquet(f, row_group_size=2, statistics="full")
    f.seek(0)

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = pl.scan_parquet(f).filter(pl.col("k").is_null()).collect(engine="streaming")
    assert out.height == 1
    assert "Predicate pushdown: reading 1 / 4 row groups" in capfd.readouterr().err

    f.seek(0)
    capfd.readouterr()
    out = pl.scan_parquet(f).filter(pl.col("k") > 6).collect(engine="streaming")
    assert out.get_column("k").to_list() == [7, 8]
    assert "Predicate pushdown: reading 4 / 4 row groups" in capfd.readouterr().err


@pytest.mark.may_fail_cloud  # reason: looks at stdout
def test_is_in_string_pushdown_27416(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Simplified repro of the user's setup.
    # `is_in(["0","9"])` over 5 row groups whose value ranges tile [0..9].
    # Only RG1 (contains "0") and RG5 (contains "9") match, 3 RGs must be pruned.
    df = pl.DataFrame({"sym": [str(i) for i in range(10)], "val": list(range(10))})

    def fixture() -> io.BytesIO:
        f = io.BytesIO()
        df.write_parquet(f, row_group_size=2, statistics="full")
        f.seek(0)
        return f

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = pl.scan_parquet(fixture()).filter(pl.col("sym").is_in(["0", "9"])).collect()

    assert_frame_equal(
        out.sort("val"), pl.DataFrame({"sym": ["0", "9"], "val": [0, 9]})
    )

    assert "Predicate pushdown: reading 2 / 5 row groups" in capfd.readouterr().err


@pytest.mark.may_fail_cloud  # reason: looks at stdout
def test_is_in_string_pushdown_null_haystack(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    # Under `nulls_equal=True`, a null in the haystack matches column-null
    # rows so the all-null row group must not be skipped; row groups that
    # contain neither "1" nor "9" nor nulls are still pruned.
    df = pl.DataFrame(
        {
            "sym": ["0", "1", "2", "3", None, None, "6", "7", "8", "9"],
            "val": list(range(10)),
        }
    )
    f = io.BytesIO()
    df.write_parquet(f, row_group_size=2, statistics="full")
    f.seek(0)

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    out = (
        pl.scan_parquet(f)
        .filter(pl.col("sym").is_in([None, "1", "9"], nulls_equal=True))
        .collect()
    )

    assert_frame_equal(
        out.sort("val"),
        pl.DataFrame({"sym": ["1", None, None, "9"], "val": [1, 4, 5, 9]}),
    )
    assert "Predicate pushdown: reading 3 / 5 row groups" in capfd.readouterr().err


def test_roundtrip_int128() -> None:
    f = io.BytesIO()
    s = pl.Series("a", [1, 2, 3], pl.Int128)
    s.to_frame().write_parquet(f)
    f.seek(0)
    assert_series_equal(pl.read_parquet(f).to_series(), s)


def test_write_nested_categoricals() -> None:
    df = pl.select(
        pl.lit(pl.Series("col", ["a", "b"], dtype=pl.Categorical)).implode().implode(),
    )

    f = io.BytesIO()
    df.lazy().sink_parquet(f)

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


def test_literal_predicate_23901() -> None:
    df = pl.DataFrame({"x": range(10)})

    f = io.BytesIO()
    df.write_parquet(f, row_group_size=1)

    f.seek(0)
    assert_frame_equal(pl.scan_parquet(f).filter(pl.lit(1) == 1).collect(), df)


def test_str_plain_is_in_more_than_4_values_24167() -> None:
    f = io.BytesIO()

    df = pl.DataFrame({"a": ["a"]})
    pq.write_table(df.to_arrow(), f, use_dictionary=False)

    f.seek(0)
    lf = pl.scan_parquet(f).filter(pl.col.a.is_in(["a", "y", "z", "w", "x"]))

    assert_frame_equal(
        lf.collect(),
        lf.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)),
    )


@pytest.mark.may_fail_lazy_schema  # TODO: panic
def test_binary_offset_roundtrip() -> None:
    f = io.BytesIO()
    pl.LazyFrame(
        {
            "a": [1, 2, 3],
        }
    ).select(pl.col.a._row_encode()).sink_parquet(f)

    f.seek(0)
    lf = pl.scan_parquet(f)

    assert "binary[offset]" in str(lf.collect())


@pytest.mark.parametrize(
    "df",
    [
        pl.Series("a", [], pl.Struct([])).to_frame(),
        pl.Series("a", [{}]).to_frame(),
        pl.Series("a", [{}, None, {}]).to_frame(),
        pl.Series("a", [[{}, None], [{}]], pl.List(pl.Struct([]))).to_frame(),
        pl.Series("a", [[{}, None], None, []], pl.List(pl.Struct([]))).to_frame(),
        pl.DataFrame(
            {
                "a": [{}, None, {}],
                "b": [1, 2, 3],
            }
        ),
        pl.DataFrame(
            {
                "b": [1, 2, 3],
                "a": [{}, None, {}],
            }
        ),
        pl.DataFrame(
            {
                "x": [2, 3, 4],
                "a": [{}, None, {}],
                "b": [1, 2, 3],
            }
        ),
    ],
)
def test_empty_struct_roundtrip(df: pl.DataFrame, plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_ALLOW_PQ_EMPTY_STRUCT", "1")

    f = io.BytesIO()
    df.write_parquet(f)

    f.seek(0)
    assert_frame_equal(df, pl.read_parquet(f))


def test_parquet_is_in_multiple_pages_25312() -> None:
    tbl = pl.DataFrame(
        {
            "a": ["a"] * 5000 + [None],
        }
    ).to_arrow()

    f = io.BytesIO()
    pq.write_table(tbl, f, data_page_size=1, use_dictionary=False)
    f.seek(0)

    assert_frame_equal(
        pl.scan_parquet(f).filter(pl.col.a.is_in(["a"])).collect(),
        pl.DataFrame(
            {
                "a": ["a"] * 5000,
            }
        ),
    )


@pytest.mark.slow
@given(s=series(name="a", dtype=pl.String()))
def test_regex_prefiltering_parametric(s: pl.Series) -> None:
    f = io.BytesIO()
    s.to_frame().write_parquet(f)

    predicates = [
        pl.col.a.str.starts_with("aaa"),
        pl.col.a.str.ends_with("aaa"),
        pl.col.a.str.contains("aaa"),
    ]

    if (it := s.first()) is not None:
        assert isinstance(it, str)
        escape = pl.escape_regex(it)
        predicates += [
            pl.col.a.str.starts_with(it),
            pl.col.a.str.starts_with(it[1:]),
            pl.col.a.str.starts_with(it[:-1]),
            pl.col.a.str.ends_with(it),
            pl.col.a.str.ends_with(it[1:]),
            pl.col.a.str.ends_with(it[:-1]),
            pl.col.a.str.contains(escape),
            pl.col.a.str.contains(it, literal=True),
            pl.col.a.str.contains(it[1:], literal=True),
        ]

    if (it := s.last()) is not None:
        assert isinstance(it, str)
        escape = pl.escape_regex(it)
        predicates += [
            pl.col.a.str.starts_with(it),
            pl.col.a.str.starts_with(it[1:]),
            pl.col.a.str.starts_with(it[:-1]),
            pl.col.a.str.ends_with(it),
            pl.col.a.str.ends_with(it[1:]),
            pl.col.a.str.ends_with(it[:-1]),
            pl.col.a.str.contains(escape),
            pl.col.a.str.contains(it, literal=True),
            pl.col.a.str.contains(it[1:], literal=True),
        ]

    for p in predicates:
        f.seek(0)
        assert_series_equal(
            pl.scan_parquet(f).filter(p).collect().to_series(),
            s.to_frame().filter(p).to_series(),
        )


def test_literal_contains_prefiltering(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_OUTPUT_COLUMN_PREDS", "1")
    # No nulls and no dictionary, so the decoder matches the pattern on the values.
    df = pl.DataFrame({"a": ["a.b", "axb", "(x", "x(", "a+"], "b": range(5)})
    f = io.BytesIO()
    pq.write_table(df.to_arrow(), f, use_dictionary=False)

    for pat in ["a.b", "(", "a+", ""]:
        p = pl.col.a.str.contains(pat, literal=True)
        f.seek(0)
        capfd.readouterr()
        assert_frame_equal(
            pl.scan_parquet(f, parallel="prefiltered").filter(p).collect(),
            df.filter(p),
        )
        assert "RegexMatch" in capfd.readouterr().err

    f.seek(0)
    assert_frame_equal(
        pl.scan_parquet(f, parallel="prefiltered")
        .sql("SELECT * FROM self WHERE a LIKE '%(%'")
        .collect(),
        df.filter(pl.col.a.str.contains("(", literal=True)),
    )
    assert "RegexMatch" in capfd.readouterr().err


def test_regex_contains_prefiltering(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_OUTPUT_COLUMN_PREDS", "1")
    values = ["", "foo", "xfoo", "x\nfoo", "foo\nbar", "FOO", "xf"]
    df = pl.DataFrame({"a": values, "b": range(len(values))})
    f = io.BytesIO()
    pq.write_table(df.to_arrow(), f, use_dictionary=False)

    for pat in [".*foo", "foo.*", ".*foo.*bar", "(?i).*FOO", ".*x(?:o{2}?)?f.*"]:
        f.seek(0)
        capfd.readouterr()
        assert_frame_equal(
            pl.scan_parquet(f, parallel="prefiltered")
            .filter(pl.col.a.str.contains(pat))
            .collect(),
            df.filter(pl.Series([re.search(pat, v) is not None for v in values])),
        )
        assert "RegexMatch" in capfd.readouterr().err


@pytest.mark.slow
@given(
    s=series(
        name="a",
        allowed_dtypes=[pl.Int8, pl.UInt8, pl.Int32, pl.UInt32, pl.Int64, pl.UInt64],
    ),
    start=st.integers(),
    end=st.integers(),
)
def test_between_prefiltering_parametric(s: pl.Series, start: int, end: int) -> None:
    f = io.BytesIO()
    s.to_frame().write_parquet(f)

    if s.dtype.is_unsigned_integer():
        start = abs(start)
        end = abs(end)

    start %= s.upper_bound().item() + 1
    end %= s.upper_bound().item() + 1

    if start > end:
        t = start
        start = end
        end = t

    predicates = [
        pl.col.a.is_between(pl.lit(start, s.dtype), pl.lit(end, s.dtype)),
        pl.col.a > pl.lit(start, s.dtype),
        pl.col.a < pl.lit(end, s.dtype),
        pl.col.a >= pl.lit(start, s.dtype),
        pl.col.a <= pl.lit(end, s.dtype),
        pl.col.a.is_in(pl.lit([start, end], pl.List(s.dtype))),
        pl.col.a == pl.lit(start, s.dtype),
        pl.lit(True, pl.Boolean),
        pl.lit(False, pl.Boolean),
    ]

    for p in predicates:
        f.seek(0)
        assert_series_equal(
            pl.scan_parquet(f).filter(p).collect().to_series(),
            s.to_frame().filter(p).to_series(),
        )


@pytest.mark.parametrize(
    ("pl_dtype", "pa_dtype"),
    [
        (pl.Null, pa.null()),
        (pl.Boolean, pa.bool_()),
        (pl.String, pa.large_string()),
        (pl.Binary, pa.large_binary()),
        (pl.Int8, pa.int8()),
        (pl.Int16, pa.int16()),
        (pl.Int32, pa.int32()),
        (pl.Int64, pa.int64()),
        # Int128 is a custom polars type
        (pl.UInt8, pa.uint8()),
        (pl.UInt16, pa.uint16()),
        (pl.UInt32, pa.uint32()),
        (pl.UInt64, pa.uint64()),
        # UInt128 is a custom polars type
        (pl.Float16, pa.float16()),
        (pl.Float32, pa.float32()),
        (pl.Float64, pa.float64()),
        (pl.Decimal(38, 10), pa.decimal128(38, 10)),
        (pl.Categorical, pa.dictionary(pa.uint32(), pa.string())),
        (
            pl.Enum(["x", "y", "z"]),
            pa.dictionary(pa.uint8(), pa.string(), ordered=True),
        ),
        (pl.List(pl.Int32), pa.large_list(pa.int32())),
        (pl.Array(pl.Int32, 3), pa.list_(pa.int32(), 3)),
        (
            pl.Struct({"x": pl.Int32, "y": pl.Utf8}),
            pa.struct(
                [
                    pa.field("x", pa.int32()),
                    pa.field("y", pa.large_string()),
                ]
            ),
        ),
        (pl.Date, pa.date32()),
        (pl.Datetime(time_unit="ms"), pa.timestamp("ms")),
        (
            pl.Datetime(time_unit="ms", time_zone="CET"),
            pa.timestamp("ms", tz="CET"),
        ),
        (pl.Duration(time_unit="ms"), pa.duration("ms")),
        (pl.Time, pa.time64("ns")),
    ],
)
def test_parquet_schema_correctness(
    pl_dtype: pl.DataType, pa_dtype: pa.DataType
) -> None:
    f = io.BytesIO()
    df = pl.DataFrame({"a": []}, schema={"a": pl_dtype})
    df.write_parquet(f, use_pyarrow=False)
    f.seek(0)
    table = pq.read_table(f)
    assert table["a"].type == pa_dtype

    f.truncate(0)
    df = pl.DataFrame({"a": []}, schema={"a": pl.Struct([pl.Field("f0", pl_dtype)])})
    df.write_parquet(f, use_pyarrow=False)
    f.seek(0)
    table = pq.read_table(f)
    assert table["a"].type == pa.struct([pa.field("f0", pa_dtype)])


@pytest.mark.slow
def test_parquet_is_in_pushdown_large_26007() -> None:
    # Create parquet with large_string type and ZSTD compression.
    df = pl.DataFrame(
        {
            "id": list(range(161877)),
            "symbol": pl.Series([f"SYM{i:06d} VALUE" for i in range(161877)]),
            "val": pl.Series([f"SYM{i:06d} VALUE" for i in range(161877)]),
            "currency": ["USD"] * 161877,
        }
    )

    buf = io.BytesIO()
    df.write_parquet(buf, compression="zstd")
    buf.seek(0)

    # Large filter.
    filter_keys = [f"SYM{i:06d} VALUE" for i in range(0, 161877, 100)] * 10

    lf = pl.scan_parquet(buf)
    result = lf.filter(pl.col("symbol").is_in(filter_keys)).collect()
    expected = pl.DataFrame(
        {
            "id": list(range(0, 161877, 100)),
            "symbol": pl.Series([f"SYM{i:06d} VALUE" for i in range(0, 161877, 100)]),
            "val": pl.Series([f"SYM{i:06d} VALUE" for i in range(0, 161877, 100)]),
            "currency": ["USD"] * (1 + 161877 // 100),
        }
    )
    assert_frame_equal(result, expected)


@pytest.mark.write_disk
def test_parquet_ordered_cat_26174(tmp_path: Path) -> None:
    df_pandas = pd.DataFrame(
        {
            "dummy": pd.Categorical(
                ["alpha", "beta", "gamma", "alpha", "delta", "beta", "gamma"],
                ordered=True,
            )
        }
    )
    df_pandas.to_parquet(tmp_path / "test.parquet", index=False)

    df = pl.scan_parquet(tmp_path / "test.parquet").collect()
    assert_frame_equal(
        df,
        pl.DataFrame(
            {"dummy": ["alpha", "beta", "gamma", "alpha", "delta", "beta", "gamma"]},
            schema={"dummy": pl.Categorical},
        ),
    )


def test_scan_parquet_is_in_with_long_string_26332() -> None:
    short_values = [f"s{i:04d}" for i in range(200)]
    long_value = "L" * 64
    values = short_values[:100] + [long_value] + short_values[100:]

    df = pl.DataFrame({"id": range(len(values)), "s": values})

    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)

    result = pl.scan_parquet(f).filter(pl.col("s").is_in(["s0001"])).collect()
    expected = pl.DataFrame({"id": [1], "s": ["s0001"]})

    assert_frame_equal(result, expected)


@pytest.mark.slow
def test_parquet_data_page_size_dictionary_encoding_20141(tmp_path: Path) -> None:
    df = pl.DataFrame({"a": ["A"] * 10_000}, schema={"a": pl.Enum(["A"])})

    tmp_file = tmp_path / "test_20141.parquet"
    df.write_parquet(tmp_file, data_page_size=1)

    assert_frame_equal(df, pl.read_parquet(tmp_file))

    if sys.platform.startswith("win"):
        return

    code = f'import os; os.environ["PARQUET_DO_VERBOSE"]="1"; import polars as pl; pl.read_parquet("{tmp_file}")'
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    data_pages = result.stderr.count("DataPageV1")
    dict_pages = result.stderr.count("DictPage")

    tmp_file.unlink()

    assert data_pages == 10_000, (
        f"BUG #20141: Expected 10000 data pages, got {data_pages}"
    )
    assert dict_pages == 1, f"Expected 1 dict page, got {dict_pages}"


def test_parquet_nested_dictionary_multipage(tmp_path: Path) -> None:
    # Math
    # 5 rows, 28 bytes
    # bytes_per_row = ceil(28/5) = 6
    # data_page_size = 20
    # rows_per_page = ceil(20/6) = 4
    # 5 rows / 4 rows per page = 2 pages
    df = pl.DataFrame(
        {"a": [["A", "B"], ["C"], ["A", "C", "B"], [], ["B"]]},
        schema={"a": pl.List(pl.Categorical)},
    )

    path = tmp_path / "test.parquet"
    df.write_parquet(path, data_page_size=20)

    assert_frame_equal(df, pl.read_parquet(path))

    if sys.platform.startswith("win"):
        return

    code = f'import os; os.environ["PARQUET_DO_VERBOSE"]="1"; import polars as pl; pl.read_parquet("{path}")'
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )

    data_pages = result.stderr.count("DataPageV1")
    dict_pages = result.stderr.count("DictPage")

    assert dict_pages == 1, f"Expected 1 dict page, got {dict_pages}"
    assert data_pages == 2, f"Expected 2 data pages, got {data_pages}"


def test_parquet_dict_and_data_page_offset_26531(tmp_path: Path) -> None:
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "empty_dict_col": pl.Series(
                [None, None, None, None, None], dtype=pl.Categorical
            ),
        }
    )

    filename = tmp_path / "file_native.parquet"
    df.write_parquet(filename, use_pyarrow=False)

    meta = pq.read_metadata(filename)
    rg = meta.row_group(0)
    col = rg.column(1)  # empty_dict_col

    assert "RLE_DICTIONARY" in str(col.encodings)
    assert col.dictionary_page_offset is not None
    assert col.data_page_offset > col.dictionary_page_offset


@pytest.mark.parametrize(
    "to_df",
    [
        lambda v: pl.Series("col", [v]).to_frame(),
        lambda v: pl.Series("col", [v.encode()], dtype=pl.Binary).to_frame(),
        lambda v: pl.from_arrow(pa.table({"col": pa.array([v], type=pa.large_utf8())})),
        lambda v: pl.from_arrow(
            pa.table({"col": pa.array([v.encode()], type=pa.large_binary())})
        ),
    ],
)
def test_parquet_binary_statistics_truncation_file_size_23498(
    to_df: Callable[[str], pl.DataFrame],
) -> None:
    """Large values must not bloat the file via untruncated statistics."""
    f = io.BytesIO()
    to_df("A" * 1_000_000).write_parquet(f)
    assert len(f.getvalue()) < 5_000


@pytest.mark.parametrize(
    "to_df",
    [
        lambda v: pl.Series("col", [v]).to_frame(),
        lambda v: pl.from_arrow(pa.table({"col": pa.array([v], type=pa.large_utf8())})),
    ],
)
@pytest.mark.parametrize(
    ("value", "expected_min", "expected_max"),
    [
        # short value: no truncation
        ("short", "short", "short"),
        # ASCII truncation
        ("A" * 100, "A" * 64, "A" * 63 + "B"),
        # 2-byte char (\u00e9) split at 64-byte boundary
        ("A" * 63 + "\u00e9" + "z" * 3, "A" * 63, "A" * 62 + "B"),
        # exact char boundary (32x\u00e9 = 64 bytes)
        ("\u00e9" * 50, "\u00e9" * 32, "\u00e9" * 31 + "\u00ea"),
        # 3-byte char (\u20ac) split at 64-byte boundary
        ("A" * 63 + "\u20ac" + "z" * 3, "A" * 63, "A" * 62 + "B"),
        # 4-byte char (\U00010348) split at 64-byte boundary
        ("A" * 62 + "\U00010348" + "z" * 3, "A" * 62, "A" * 61 + "B"),
    ],
)
def test_parquet_binary_statistics_truncation_utf8_23498(
    to_df: Callable[[str], pl.DataFrame],
    value: str,
    expected_min: str,
    expected_max: str,
) -> None:
    f = io.BytesIO()
    to_df(value).write_parquet(f, compression="uncompressed")
    f.seek(0)
    stats = pq.read_metadata(f).row_group(0).column(0).statistics
    assert stats.min == expected_min
    assert stats.max == expected_max


def test_parquet_binary_statistics_truncation_23498(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_PARQUET_BINARY_STATISTICS_TRUNCATE_LEN", "1")

    f = io.BytesIO()
    df = pl.DataFrame(
        {
            "a": [b"\xe0\xb8\x90".decode()],
            "b": [b"\xe0\xb8\x90\xe0\xb8\x90".decode()],
            "c": [b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\xff\xff\xff\xff\xff\xff"],
        },
        height=1,
    )

    df.write_parquet(f)

    md = pq.read_metadata(f)
    rg = md.row_group(0)

    assert rg.column(0).statistics.min == b"\xe0\xb8\x90".decode()
    assert rg.column(0).statistics.max == b"\xe0\xb8\x90".decode()

    assert rg.column(1).statistics.min == b"\xe0\xb8\x90".decode()
    assert rg.column(1).statistics.max == b"\xe0\xb8\x91".decode()

    assert rg.column(2).statistics.min == b"\xff"
    assert rg.column(2).statistics.max == b"\xff\xff\xff\xff\xff\xff\xff\xff\x01"

    plmonkeypatch.setenv("POLARS_PARQUET_BINARY_STATISTICS_TRUNCATE_LEN", "0")

    df.write_parquet(f)

    md = pq.read_metadata(f)
    rg = md.row_group(0)

    assert rg.column(0).statistics.min == b"\xe0\xb8\x90".decode()
    assert rg.column(0).statistics.max == b"\xe0\xb8\x90".decode()

    assert rg.column(1).statistics.min == b"\xe0\xb8\x90\xe0\xb8\x90".decode()
    assert rg.column(1).statistics.max == b"\xe0\xb8\x90\xe0\xb8\x90".decode()

    assert (
        rg.column(2).statistics.min
        == b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\xff\xff\xff\xff\xff\xff"
    )
    assert (
        rg.column(2).statistics.max
        == b"\xff\xff\xff\xff\xff\xff\xff\xff\x00\xff\xff\xff\xff\xff\xff"
    )


@pytest.mark.parametrize(
    "to_df",
    [
        lambda v: pl.Series("col", [v], dtype=pl.Binary).to_frame(),
        lambda v: pl.from_arrow(
            pa.table({"col": pa.array([v], type=pa.large_binary())})
        ),
    ],
)
@pytest.mark.parametrize(
    ("value", "expected_min", "expected_max"),
    [
        # ASCII truncation
        (b"A" * 100, b"A" * 64, b"A" * 63 + b"B"),
        # raw byte truncation ignores UTF-8 char boundaries
        (
            ("A" * 63 + "\u00e9" + "z" * 3).encode(),
            b"A" * 63 + b"\xc3",
            b"A" * 63 + b"\xc4",
        ),
    ],
)
def test_parquet_binary_statistics_truncation_parametric_23498(
    to_df: Callable[[bytes], pl.DataFrame],
    value: bytes,
    expected_min: bytes,
    expected_max: bytes,
) -> None:
    f = io.BytesIO()
    to_df(value).write_parquet(f, compression="uncompressed")
    f.seek(0)
    stats = pq.read_metadata(f).row_group(0).column(0).statistics
    assert stats.min == expected_min
    assert stats.max == expected_max


@pytest.mark.parametrize(
    "values",
    [
        # Min zero must be -0.0 per Parquet spec.
        [0.0, 1.0],
        [-0.0, 1.0],
        [0.0, -0.0, 1.0],
        [-0.0, 0.0, 1.0],
        # Max zero must be +0.0 per Parquet spec.
        [-1.0, 0.0],
        [-1.0, -0.0],
        [-1.0, 0.0, -0.0],
        [-1.0, -0.0, 0.0],
    ],
)
def test_parquet_float_zero_normalization_26733(values: list[float]) -> None:
    df = pl.DataFrame({"x": values})
    f = io.BytesIO()
    df.write_parquet(f, statistics=True)
    f.seek(0)

    stats = pq.read_metadata(f).row_group(0).column(0).statistics
    result = pl.DataFrame(
        {
            "min_sign": [math.copysign(1.0, stats.min)],
            "max_sign": [math.copysign(1.0, stats.max)],
        }
    )
    expected = pl.DataFrame({"min_sign": [-1.0], "max_sign": [1.0]})
    assert_frame_equal(result, expected)


def test_predicate_pushdown_null_column_schema_override_26974() -> None:
    f = io.BytesIO()
    pl.LazyFrame({"x": [None]}).sink_parquet(f)
    f.seek(0)

    lf = pl.scan_parquet(f, schema={"x": pl.Boolean}).filter("x")

    assert_frame_equal(
        lf.collect(),
        lf.collect(optimizations=pl.QueryOptFlags(predicate_pushdown=False)),
    )


@pytest.mark.write_disk
def test_parquet_duplicate_column_names_27393(tmp_path: Path) -> None:
    schema = pa.schema([("ra", pa.int64()), ("ra", pa.int64())])
    table = pa.Table.from_arrays(
        [pa.array([1, 2, 3]), pa.array([4, 5, 6])],
        schema=schema,
    )
    path = tmp_path / "duplicated.parquet"
    pq.write_table(table, path)

    with pytest.raises(pl.exceptions.DuplicateError):
        pl.read_parquet(path)

    with pytest.raises(pl.exceptions.DuplicateError):
        pl.scan_parquet(path).collect_schema()


@pytest.mark.write_disk
def test_parquet_duplicate_column_names_truncated_arrow_schema(tmp_path: Path) -> None:
    schema = pa.schema([("ra", pa.int64()), ("ra", pa.int64())])
    table = pa.Table.from_arrays([pa.array([1]), pa.array([2])], schema=schema)
    path = tmp_path / "duplicated.parquet"
    with pq.ParquetWriter(path, schema, store_schema=False) as writer:
        writer.write_table(table)
        writer.add_key_value_metadata(
            {"ARROW:schema": base64.b64encode(b"\xff").decode()}
        )

    with pytest.raises(pl.exceptions.DuplicateError):
        pl.scan_parquet(path).collect_schema()


@pytest.mark.write_disk
def test_parquet_duplicate_struct_field_names(tmp_path: Path) -> None:
    dtype = pa.list_(pa.struct([("a", pa.int64()), ("a", pa.int64())]))
    path = tmp_path / "duplicated.parquet"
    pq.write_table(pa.table({"x": pa.array([[{"a": 1}]], type=dtype)}), path)

    with pytest.raises(pl.exceptions.DuplicateError):
        pl.scan_parquet(path).collect_schema()


@pytest.mark.write_disk
def test_read_parquet_use_pyarrow_int_columns_27389(tmp_path: Path) -> None:
    path = tmp_path / "test.parquet"
    pl.DataFrame({"h1": [1, 2], "h2": [2, 3]}).write_parquet(path)

    expected = pl.DataFrame({"h1": [1, 2]})
    assert_frame_equal(
        pl.read_parquet(path, columns=[0], use_pyarrow=True),
        expected,
    )


def test_read_parquet_legacy_nested_maps_27159(io_files_path: Path) -> None:
    path = io_files_path / "nested_maps.snappy.parquet"

    expected = pl.DataFrame(
        {
            "a": [
                {"a": {1: True, 2: False}},
                {"b": {1: True}},
                {"c": None},
                {"d": {}},
                {"e": {1: True}},
                {"f": {3: True, 4: False, 5: True}},
            ],
            "b": [1, 1, 1, 1, 1, 1],
            "c": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        },
        schema={
            "a": pl.Map(pl.String, pl.Map(pl.Int32, pl.Boolean)),
            "b": pl.Int32,
            "c": pl.Float64,
        },
    )

    assert_frame_equal(pl.read_parquet(path), expected)
    assert_frame_equal(pl.scan_parquet(path).collect(), expected)


def test_read_parquet_legacy_list_of_lists_29133(io_files_path: Path) -> None:
    """
    A list of lists in parquet-avro's legacy 2-level layout.

    `a (LIST) { repeated group array (LIST) { repeated int32 array } }`: the repeated
    group holding a repeated field is itself the element.

    `old_list_structure.parquet` is an unmodified copy of
    https://github.com/apache/parquet-testing/blob/56653c437c8092f704a092d0d1d4e600124cd49f/data/old_list_structure.parquet
    """
    path = io_files_path / "old_list_structure.parquet"

    expected = pl.DataFrame(
        {"a": [[[1, 2], [3, 4]]]},
        schema={"a": pl.List(pl.List(pl.Int32))},
    )

    assert_frame_equal(pl.read_parquet(path), expected)
    assert_frame_equal(pl.scan_parquet(path).collect(), expected)


def test_read_parquet_repeated_group_without_list_annotation_29133(
    io_files_path: Path,
) -> None:
    """
    A repeated group that is a list without being annotated as one.

    `phoneNumbers { repeated group phone { required int64 number; optional binary
    kind } }`.

    `repeated_no_annotation.parquet` is a copy of
    https://github.com/apache/parquet-testing/blob/56653c437c8092f704a092d0d1d4e600124cd49f/data/repeated_no_annotation.parquet
    with one byte patched. Its writer (a 2018 parquet-rs build) never set the footer's
    `FileMetaData.num_rows`, so the file declares 0 rows while its only row group has
    6, and polars trusts the footer. The zigzag-encoded count at byte offset 428 is
    changed from `0x00` to `0x0c` (6).
    """
    path = io_files_path / "repeated_no_annotation.parquet"

    phone = pl.Struct({"number": pl.Int64, "kind": pl.String})
    expected = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "phoneNumbers": [
                None,
                None,
                {"phone": []},
                {"phone": [{"number": 5555555555, "kind": None}]},
                {"phone": [{"number": 1111111111, "kind": "home"}]},
                {
                    "phone": [
                        {"number": 1111111111, "kind": "home"},
                        {"number": 2222222222, "kind": None},
                        {"number": 3333333333, "kind": "mobile"},
                    ]
                },
            ],
        },
        schema={"id": pl.Int32, "phoneNumbers": pl.Struct({"phone": pl.List(phone)})},
    )

    assert_frame_equal(pl.read_parquet(path), expected)
    assert_frame_equal(pl.scan_parquet(path).collect(), expected)


def test_read_parquet_legacy_hive_list_29133() -> None:
    """
    A 3-level list whose levels are not named `list`/`element`, as hive and avro write.

    `my_list (LIST) { repeated group bagg { optional int64 arr_elm } }`. pyarrow cannot
    write these names, so they are renamed in its footer. The renames keep the byte
    lengths, so the data pages stay valid.
    """
    values = [[1, None, 3], None, [], [4]]
    buf = io.BytesIO()
    pq.write_table(pa.table({"my_list": values}), buf, store_schema=False)
    data = buf.getvalue()
    data = data.replace(b"\x04list", b"\x04bagg")
    data = data.replace(b"\x07element", b"\x07arr_elm")
    assert (
        pq.ParquetFile(io.BytesIO(data)).schema.column(0).path == "my_list.bagg.arr_elm"
    )

    expected = pl.DataFrame({"my_list": values}, schema={"my_list": pl.List(pl.Int64)})

    assert_frame_equal(pl.read_parquet(io.BytesIO(data)), expected)
    assert_frame_equal(pl.scan_parquet(io.BytesIO(data)).collect(), expected)


def test_read_parquet_concatenated_gzip_members_28787(io_files_path: Path) -> None:
    path = io_files_path / "concatenated_gzip_members.parquet"

    expected = pl.DataFrame({"long_col": range(1, 514)}, schema={"long_col": pl.UInt64})

    assert_frame_equal(pl.read_parquet(path), expected)
    assert_frame_equal(pl.scan_parquet(path).collect(), expected)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("mode", "expected_est"),
    [("none", 6), ("row_counts", 8), ("full", 8)],
)
def test_multi_file_resolve_metadata_level(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    mode: str,
    expected_est: int,
) -> None:
    # Skewed layout: file 0 = 2 rows, files 1-2 = 3 each (true total 8).
    # `none` extrapolates 2 * 3 = 6; `row_counts`/`full` sum exactly. (`sampled`
    # is covered by the dedicated test below, with its sample wave pinned via
    # `POLARS_RESOLVE_SAMPLE_LIMIT`.)
    for i, n in enumerate([2, 3, 3]):
        pl.DataFrame({"x": range(n)}).write_parquet(tmp_path / f"part_{i}.parquet")

    plmonkeypatch.setenv("POLARS_RESOLVE_METADATA_LEVEL", mode)

    lf = pl.scan_parquet(tmp_path / "part_*.parquet")
    assert lf.collect().height == 8
    assert f"ESTIMATED ROWS: {expected_est}" in lf.explain(optimized=True)


@pytest.mark.write_disk
def test_resolve_metadata_sampled_byte_weighted(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # `sampled` weights its row extrapolation by per-file byte size (retained
    # from path expansion) when every source has a known size, and falls back
    # to the per-file mean otherwise. Pin the sample wave to 2 footers so the
    # 3-file layout stays a *partial* sample regardless of this machine's
    # concurrency budget. Layout [2, 2, 1000]: the wave reads file 0 + file 1
    # (a two-footer wave is always file 0 plus index 1; the strided spread
    # only kicks in from three footers up); file 2 (large) is not read.
    rows = [2, 2, 1000]
    for i, n in enumerate(rows):
        pl.DataFrame({"x": range(n)}).write_parquet(tmp_path / f"part_{i}.parquet")

    if sys.platform.startswith("win"):
        return

    sizes = [(tmp_path / f"part_{i}.parquet").stat().st_size for i in range(3)]
    sampled_rows = rows[0] + rows[1]
    # Mirror the engine's overhead-calibrated estimate: from the sampled
    # footers (files 0 and 1), data bytes = sum of column-chunk compressed
    # sizes; the mean per-file overhead then sizes the unread file's data
    # bytes from its listed size.
    metas = [pq.ParquetFile(tmp_path / f"part_{i}.parquet").metadata for i in range(2)]
    data = [
        min(
            sum(
                md.row_group(rg).column(c).total_compressed_size
                for rg in range(md.num_row_groups)
                for c in range(md.num_columns)
            ),
            sizes[i],
        )
        for i, md in enumerate(metas)
    ]
    sampled_data = data[0] + data[1]
    mean_overhead = ((sizes[0] - data[0]) + (sizes[1] - data[1])) // 2
    unresolved_data = max(sizes[2] - mean_overhead, 0)
    byte_weighted = sampled_rows + unresolved_data * sampled_rows // sampled_data
    count_based = sampled_rows * 3 // 2
    # Must differ, else the scenarios below cannot distinguish byte weighting
    # from the count-based fallback.
    assert byte_weighted != count_based

    plmonkeypatch.setenv("POLARS_RESOLVE_METADATA_LEVEL", "sampled")
    plmonkeypatch.setenv("POLARS_RESOLVE_SAMPLE_LIMIT", "2")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    def check(lf: pl.LazyFrame, expected_est: int, expected_kind: str) -> None:
        capfd.readouterr()
        # Resolution runs on the first plan build and prints its verbose trace.
        plan = lf.explain(optimized=True)
        assert f"ESTIMATED ROWS: {expected_est}" in plan, plan
        assert (
            f"parquet sampled resolve: read 2 / 3 footers, "
            f"estimated rows: {expected_est} ({expected_kind})"
        ) in capfd.readouterr().err
        assert lf.collect().height == sum(rows)

    # Globbed scan, local sync expansion: sizes retained -> byte-weighted.
    check(pl.scan_parquet(tmp_path / "part_*.parquet"), byte_weighted, "byte-weighted")

    # Globbed scan through the object-store expansion path (the same route
    # cloud scans take): sizes come from the listing -> byte-weighted.
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")
    check(pl.scan_parquet(tmp_path / "part_*.parquet"), byte_weighted, "byte-weighted")
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")

    # Explicit file list: no listing happens, so no sizes are known -> the
    # estimate falls back to the per-file mean over the sampled row counts.
    paths = [tmp_path / f"part_{i}.parquet" for i in range(3)]
    check(pl.scan_parquet(paths), count_based, "count-based")

    # Wave covers the whole set (2 files, wave 2): `sampled` classifies as
    # read-all and routes through the `Full` arm. The count is the exact sum
    # of both footers, and the partial-sample trace must NOT appear -- its
    # absence is the proof of the routing, since a wave that covers every
    # file lands on the exact total through either arm.
    capfd.readouterr()
    lf = pl.scan_parquet([tmp_path / "part_0.parquet", tmp_path / "part_2.parquet"])
    plan = lf.explain(optimized=True)
    assert f"ESTIMATED ROWS: {rows[0] + rows[2]}" in plan, plan
    assert "parquet sampled resolve" not in capfd.readouterr().err
    assert lf.collect().height == rows[0] + rows[2]


@pytest.mark.write_disk
def test_resolve_metadata_cache_distinguishes_source_sets(tmp_path: Path) -> None:
    # Scans sharing the first file must not reuse metadata for different source sets.
    rows = [2, 2, 1000]
    paths = [tmp_path / f"part_{i}.parquet" for i in range(len(rows))]
    for path, n in zip(paths, rows, strict=True):
        pl.DataFrame({"x": range(n)}).write_parquet(path)

    def scan(*indices: int) -> pl.LazyFrame:
        selected = [paths[i] for i in indices]
        return pl.scan_parquet(
            selected,
            _source_sizes=[p.stat().st_size for p in selected],
            _resolve_heavy_sources=4,
        ).select(pl.len())

    # Keep both scans to exercise the shared metadata cache.
    combined = pl.concat([scan(0, 1), scan(0, 2)])
    assert combined.collect(
        optimizations=pl.QueryOptFlags(comm_subplan_elim=False)
    ).to_dict(as_series=False) == {"len": [rows[0] + rows[1], rows[0] + rows[2]]}


@pytest.mark.write_disk
def test_resolve_metadata_cache_distinguishes_resolution_strength(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # Different sampling options must not share a cached result.
    rows = [2, 2, 2, 1000]
    paths = [tmp_path / f"part_{i}.parquet" for i in range(len(rows))]
    for path, n in zip(paths, rows, strict=True):
        pl.DataFrame({"x": range(n)}).write_parquet(path)
    sizes = [p.stat().st_size for p in paths]

    plmonkeypatch.setenv("POLARS_RESOLVE_METADATA_LEVEL", "sampled")
    plmonkeypatch.setenv("POLARS_RESOLVE_SAMPLE_LIMIT", "2")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    def scan(heavy: int | None) -> pl.LazyFrame:
        return pl.scan_parquet(
            paths, _source_sizes=sizes, _resolve_heavy_sources=heavy
        ).select(pl.len())

    capfd.readouterr()
    pl.concat([scan(None), scan(4)]).explain(optimized=True)
    # Heavy-source selection and sampling use separate log prefixes.
    traces = [
        ln
        for ln in capfd.readouterr().err.splitlines()
        if ln.startswith(("parquet resolve: ", "parquet sampled resolve: "))
    ]

    # Each scan must resolve its own metadata.
    assert len([ln for ln in traces if "footers" in ln]) == 2, traces
    # Both read two footers, but only one prioritizes the heavy file.
    assert all("read 2 / 4 footers" in ln for ln in traces if "footers" in ln), traces
    assert sizes[3] * 4 >= sum(sizes)
    assert [ln for ln in traces if "pinned 1 / 1 heavy sources" in ln], traces


@pytest.mark.write_disk
def test_resolve_metadata_sampled_heavy_files(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    rows = [2, 2, 2, 1000]
    for i, n in enumerate(rows):
        pl.DataFrame({"x": range(n)}).write_parquet(tmp_path / f"part_{i}.parquet")

    sizes = [(tmp_path / f"part_{i}.parquet").stat().st_size for i in range(len(rows))]
    # Only the last file exceeds a quarter of the total size.
    total = sum(sizes)
    assert sizes[3] > total / 4
    assert all(size < total / 4 for size in sizes[:3])

    plmonkeypatch.setenv("POLARS_RESOLVE_METADATA_LEVEL", "sampled")
    # Keep the sample partial regardless of the machine's concurrency limit.
    plmonkeypatch.setenv("POLARS_RESOLVE_SAMPLE_LIMIT", "2")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    # Heavy-source selection and sampling use separate log prefixes.
    prefixes = ("parquet resolve: ", "parquet sampled resolve: ")

    def resolve_traces(lf: pl.LazyFrame) -> list[str]:
        capfd.readouterr()
        # Build the plan to trigger metadata resolution.
        lf.explain(optimized=True)
        err = capfd.readouterr().err
        traces = []
        for ln in err.splitlines():
            for prefix in prefixes:
                if ln.startswith(prefix):
                    traces.append(ln[len(prefix) :].split(",")[0])
                    break
        return traces

    glob = tmp_path / "part_*.parquet"

    # Default sampling does not prioritize heavy files.
    plain = pl.scan_parquet(glob)
    assert resolve_traces(plain) == ["read 2 / 4 footers"]
    assert plain._ldf._retained_parquet_footers() == [[(0, 1), (1, 1)]]

    # The heavy file replaces a sampled file, keeping the footer count at two.
    heavy = pl.scan_parquet(glob, _resolve_heavy_sources=4)
    assert resolve_traces(heavy) == [
        "pinned 1 / 1 heavy sources (footer budget 2)",
        "read 2 / 4 footers",
    ]
    # Source 3 is heavy and has one row group.
    assert heavy._ldf._retained_parquet_footers() == [[(0, 1), (3, 1)]]

    # No file is as large as the total size.
    assert resolve_traces(pl.scan_parquet(glob, _resolve_heavy_sources=1)) == [
        "pinned 0 / 0 heavy sources (footer budget 2)",
        "read 2 / 4 footers",
    ]

    # All files qualify, but the budget allows only one in addition to source 0.
    assert resolve_traces(pl.scan_parquet(glob, _resolve_heavy_sources=1000)) == [
        "pinned 1 / 3 heavy sources (footer budget 2)",
        "read 2 / 4 footers",
    ]

    # Full resolution gives an exact row count and skips sampling traces.
    plmonkeypatch.setenv("POLARS_RESOLVE_SAMPLE_LIMIT", "4")
    lf = pl.scan_parquet(glob, _resolve_heavy_sources=1000)
    assert resolve_traces(lf) == []
    assert f"ESTIMATED ROWS: {sum(rows)}" in lf.explain(optimized=True)
    assert lf.collect().height == sum(rows)
    plmonkeypatch.setenv("POLARS_RESOLVE_SAMPLE_LIMIT", "2")

    # Explicit paths without byte sizes fall back to ordinary sampling.
    paths = [tmp_path / f"part_{i}.parquet" for i in range(len(rows))]
    assert resolve_traces(pl.scan_parquet(paths, _resolve_heavy_sources=4)) == [
        "read 2 / 4 footers"
    ]


def _write_heavy_table(tmp_path: Path, rows: list[int]) -> tuple[list[Path], list[int]]:
    """Write one Parquet file per row count; return the paths and their sizes."""
    paths = [tmp_path / f"part_{i}.parquet" for i in range(len(rows))]
    for path, n in zip(paths, rows, strict=True):
        pl.DataFrame({"x": range(n)}).write_parquet(path, row_group_size=500)
    return paths, [p.stat().st_size for p in paths]


@pytest.mark.write_disk
def test_resolve_heavy_sources_retains_the_heavy_footer(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> None:
    paths, sizes = _write_heavy_table(tmp_path, [20, 20, 4000, 20])

    # Four sources otherwise fit the default budget and resolve in full.
    plmonkeypatch.setenv("POLARS_RESOLVE_SAMPLE_LIMIT", "2")

    # Heavy source 2 replaces source 1 in the default sample.
    with_flag = pl.scan_parquet(paths, _source_sizes=sizes, _resolve_heavy_sources=4)
    assert with_flag._ldf._retained_parquet_footers() == [[(0, 1), (2, 8)]]

    without_flag = pl.scan_parquet(paths, _source_sizes=sizes)
    assert without_flag._ldf._retained_parquet_footers() == [[(0, 1), (1, 1)]]


@pytest.mark.write_disk
def test_resolve_heavy_sources_with_a_provided_schema(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> None:
    # A supplied schema must not prevent heavy-footer resolution.
    paths, sizes = _write_heavy_table(tmp_path, [20, 20, 4000, 20])
    schema = pl.Schema({"x": pl.Int64})

    plmonkeypatch.setenv("POLARS_RESOLVE_SAMPLE_LIMIT", "2")

    with_flag = pl.scan_parquet(
        paths, schema=schema, _source_sizes=sizes, _resolve_heavy_sources=4
    )
    assert with_flag._ldf._retained_parquet_footers() == [[(0, 1), (2, 8)]]
    assert with_flag.collect().height == 4060

    # Without the flag, a provided schema needs no planning footer reads.
    without_flag = pl.scan_parquet(paths, schema=schema, _source_sizes=sizes)
    assert without_flag._ldf._retained_parquet_footers() == [[]]


@pytest.mark.write_disk
def test_resolve_heavy_sources_samples_for_statistics(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> None:
    # Keeping chunk statistics also reads a sample of the other footers, for their
    # statistics. The four sources fit the default footer budget, so all are read.
    paths, sizes = _write_heavy_table(tmp_path, [20, 20, 4000, 20])

    def retained() -> list[list[tuple[int, int]]]:
        lf = pl.scan_parquet(
            paths,
            schema=pl.Schema({"x": pl.Int64}),
            _source_sizes=sizes,
            _resolve_heavy_sources=4,
        )
        return lf._ldf._retained_parquet_footers()

    assert retained() == [[(0, 1), (2, 8)]]
    plmonkeypatch.setenv("POLARS_SCAN_CHUNK_STATISTICS", "1")
    assert retained() == [[(0, 1), (1, 1), (2, 8), (3, 1)]]


@pytest.mark.write_disk
def test_resolve_heavy_sources_samples_within_the_budget(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> None:
    # Six sources exceed a footer budget of four: source 0, the heavy source 2, and
    # an evenly spaced sample of two of the others.
    paths, sizes = _write_heavy_table(tmp_path, [20, 20, 4000, 20, 20, 20])
    plmonkeypatch.setenv("POLARS_RESOLVE_SAMPLE_LIMIT", "4")
    plmonkeypatch.setenv("POLARS_SCAN_CHUNK_STATISTICS", "1")

    lf = pl.scan_parquet(
        paths,
        schema=pl.Schema({"x": pl.Int64}),
        _source_sizes=sizes,
        _resolve_heavy_sources=4,
    )
    assert lf._ldf._retained_parquet_footers() == [[(0, 1), (1, 1), (2, 8), (4, 1)]]


@pytest.mark.parametrize("mode", ["none", "row_counts"])
@pytest.mark.write_disk
def test_resolve_heavy_sources_is_disabled_by_the_resolve_mode(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    tmp_path: Path,
    mode: str,
) -> None:
    # These modes disable splitting reads, not schema or row-count resolution.
    paths, sizes = _write_heavy_table(tmp_path, [20, 20, 4000, 20])

    plmonkeypatch.setenv("POLARS_RESOLVE_METADATA_LEVEL", mode)
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()

    # The ordinary scan still needs source 0 for the schema.
    ordinary = pl.scan_parquet(paths, _source_sizes=sizes, _resolve_heavy_sources=4)
    assert ordinary._ldf._retained_parquet_footers() == [[(0, 1)]]

    # A provided schema needs no planning footer reads.
    provided = pl.scan_parquet(
        paths,
        schema=pl.Schema({"x": pl.Int64}),
        _source_sizes=sizes,
        _resolve_heavy_sources=4,
    )
    assert provided._ldf._retained_parquet_footers() == [[]]

    assert "heavy sources" not in capfd.readouterr().err


@pytest.mark.write_disk
def test_resolve_heavy_sources_survives_an_unreadable_footer(tmp_path: Path) -> None:
    # Failed footer reads leave sources unresolved; execution still raises.
    paths, sizes = _write_heavy_table(tmp_path, [20, 4000, 20])
    with paths[1].open("r+b") as f:
        f.write(b"x" * sizes[1])

    lf = pl.scan_parquet(
        paths,
        schema=pl.Schema({"x": pl.Int64}),
        _source_sizes=sizes,
        _resolve_heavy_sources=4,
    )

    lf.explain(optimized=True)
    assert lf._ldf._retained_parquet_footers() == [[(0, 1)]]

    with pytest.raises(pl.exceptions.ComputeError, match="parquet magic bytes"):
        lf.collect()


@pytest.mark.write_disk
def test_resolve_heavy_sources_cache_key_covers_the_source_sizes(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> None:
    # Scans with different size hints must not share cached metadata.
    paths, sizes = _write_heavy_table(tmp_path, [20, 20, 4000, 20])

    plmonkeypatch.setenv("POLARS_RESOLVE_SAMPLE_LIMIT", "2")

    combined = pl.concat(
        [
            pl.scan_parquet(paths, _source_sizes=sizes, _resolve_heavy_sources=4),
            pl.scan_parquet(paths, _resolve_heavy_sources=4),
        ],
    )

    # Sizes pin the heavy source 2; without them the sample falls back to source 1.
    # The concat becomes one scan, where the second scan's sources start at 4.
    assert combined._ldf._retained_parquet_footers() == [
        [(0, 1), (2, 8), (4, 1), (5, 1)]
    ]


def test_resolve_heavy_sources_rejects_zero() -> None:
    with pytest.raises(ValueError, match="must be at least 1"):
        pl.scan_parquet("x.parquet", _resolve_heavy_sources=0)


@pytest.mark.write_disk
def test_parquet_known_source_sizes(tmp_path: Path) -> None:
    path = tmp_path / "data.parquet"
    expected = pl.DataFrame({"a": [1, 2, 3]})
    expected.write_parquet(path)

    assert_frame_equal(
        pl.scan_parquet(
            path,
            schema=expected.schema,
            glob=False,
            _source_sizes=[path.stat().st_size],
        ).collect(),
        expected,
    )

    with pytest.raises(pl.exceptions.ComputeError, match="parquet magic bytes"):
        pl.scan_parquet(
            path,
            schema=expected.schema,
            glob=False,
            _source_sizes=[8],
        ).collect()

    with pytest.raises(pl.exceptions.ShapeError, match="number of source sizes"):
        pl.scan_parquet(
            path,
            schema=expected.schema,
            glob=False,
            _source_sizes=[],
        ).collect()


def test_parquet_prefilter_fixed_size_binary_27781() -> None:
    val = b"0x004521bdf6bf838e71c0b977678adae368c3ac5d5c665cef09cbd61a9d591d3f"

    table = pa.table(
        {
            "market": pa.array([val, val], type=pa.binary(66)),
            "asset_id": ["abc", "def"],
        }
    )

    f = io.BytesIO()
    pq.write_table(table, f)
    f.seek(0)

    assert_frame_equal(
        pl.scan_parquet(f).filter(pl.col("market") == val).collect(),
        pl.DataFrame(table),
    )


@pytest.mark.write_disk
def test_parquet_writes_field_id(tmp_path: Path) -> None:
    lf = pl.LazyFrame(
        {"a": [1, 2, 3], "b": ["a", "b", "c"], "c": ["x", "y", "z"]},
        schema={"a": pl.Int32, "b": pl.Enum(["a", "b", "c"]), "c": pl.Categorical},
    )

    schema = lf.collect_schema().to_arrow()
    schema = pa.schema(
        [
            schema.field(i).with_metadata({"PARQUET:field_id": str(i + 1)})
            for i in range(len(schema))
        ]
    )

    path = tmp_path / "test.parquet"
    lf.sink_parquet(path, arrow_schema=schema)

    written_schema = pq.read_schema(path)
    field_ids = [
        written_schema.field(i).metadata[b"PARQUET:field_id"]
        for i in range(len(written_schema))
    ]
    assert field_ids == [b"1", b"2", b"3"]


@pytest.mark.parametrize("n", [8, 9, 10])
@pytest.mark.write_disk
def test_parquet_max_cached_scans_28661(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    tmp_path: Path,
    n: int,
) -> None:
    tmp_path.mkdir(exist_ok=True)
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    frames = []
    for i in range(n):
        p = tmp_path / f"{i}.parquet"
        pl.DataFrame({"a": [i], "b": [float(i)]}).write_parquet(p)
        frames.append(pl.scan_parquet(p))

    capfd.readouterr()
    pl.concat(frames).collect()

    # Test becomes stale if the following raises. Unfortunately this
    # only works when running the test in isolation.
    err = capfd.readouterr().err
    if "parquet max cached metadata scans:" in err:
        assert "parquet max cached metadata scans: 8" in err, err


@pytest.mark.parametrize("lazy", [True, False])
def test_parquet_created_by_field(df: pl.DataFrame, lazy: bool) -> None:
    f = io.BytesIO()
    if lazy:
        df.lazy().sink_parquet(f)
    else:
        df.write_parquet(f)
    f.seek(0)
    metadata = pq.read_metadata(f)

    # Exact regex used by parquet-java. See https://github.com/pola-rs/polars/issues/15910
    rgx = re.compile(
        r"(.*?)\s+version\s*(?:([^(]*?)\s*(?:\(\s*build\s*([^)]*?)\s*\))?)?"
    )
    match = rgx.fullmatch(metadata.created_by)

    assert match is not None
    assert match.group(1) == "Polars (python)"
    assert match.group(2) == pl.__version__
    assert match.group(3) == get_polars_build_commit()


def _write_df_mixed_offset(
    path: Path, n_rows: int, row_group_size: int
) -> pl.DataFrame:
    # Mix of fixed- and variable-width columns, so column chunks
    # land at offsets that are not multiples of the block size.
    df = pl.select(
        a=pl.int_range(0, n_rows, dtype=pl.Int64),
        b=pl.int_range(0, n_rows, dtype=pl.Int32),
        # Variable-length values push subsequent chunks off any alignment.
        c=pl.format("row-{}", pl.int_range(0, n_rows)),
    )
    df.write_parquet(path, row_group_size=row_group_size)
    return df


@pytest.mark.write_disk
def test_o_direct_read_roundtrip(tmp_path: Path, plmonkeypatch: PlMonkeyPatch) -> None:
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "aligned.parquet"
    expect = _write_df_mixed_offset(path, n_rows=10_000, row_group_size=1024)

    plmonkeypatch.setenv("POLARS_DIRECT_IO", "1")
    assert_frame_equal(pl.scan_parquet(path).collect(), expect)


@pytest.mark.write_disk
@pytest.mark.parametrize("n_rows", [1, 2, 1023, 1024, 1025, 4096, 4097])
def test_o_direct_eof_tail(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, n_rows: int
) -> None:
    # Arbitrary offset, so the aligned span runs past EOF.
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / f"eof_{n_rows}.parquet"
    expect = _write_df_mixed_offset(
        path, n_rows=n_rows, row_group_size=max(n_rows // 2, 1)
    )

    plmonkeypatch.setenv("POLARS_DIRECT_IO", "1")
    assert_frame_equal(pl.scan_parquet(path).collect(), expect)


@pytest.mark.write_disk
def test_o_direct_multi_file(tmp_path: Path, plmonkeypatch: PlMonkeyPatch) -> None:
    tmp_path.mkdir(exist_ok=True)
    frames = [
        _write_df_mixed_offset(tmp_path / f"part_{i}.parquet", 500 + i * 37, 128)
        for i in range(8)
    ]
    expect = pl.concat(frames)

    plmonkeypatch.setenv("POLARS_DIRECT_IO", "1")
    got = pl.scan_parquet(tmp_path / "part_*.parquet").collect()
    assert_frame_equal(got, expect)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "projection",
    [
        ["a"],
        ["c"],
        ["a", "c"],
        ["c", "a"],
        ["a", "b", "c"],
        ["a", "c", "b"],
        ["c", "b", "a"],
    ],
)
def test_o_direct_projection(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, projection: list[str]
) -> None:
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "projected.parquet"
    expect = _write_df_mixed_offset(path, n_rows=5_000, row_group_size=512)

    plmonkeypatch.setenv("POLARS_DIRECT_IO", "1")
    got = pl.scan_parquet(path).select(projection).collect()
    assert_frame_equal(got, expect.select(projection))


@pytest.mark.write_disk
def test_o_direct_matches_buffered(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "compare.parquet"
    _write_df_mixed_offset(
        path, n_rows=20_000, row_group_size=997
    )  # prime, to avoid tidy offsets

    plmonkeypatch.setenv("POLARS_DIRECT_IO", "0")
    buffered = pl.scan_parquet(path).collect()

    plmonkeypatch.setenv("POLARS_DIRECT_IO", "1")
    direct = pl.scan_parquet(path).collect()

    assert_frame_equal(direct, buffered)


@pytest.mark.write_disk
@pytest.mark.parametrize(
    "advice",
    ["normal", "sequential", "random", "willneed", "foo_blah"],
)
def test_file_posix_fadv(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, advice: str
) -> None:
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / f"fadv_{advice or 'empty'}.parquet"
    expect = _write_df_mixed_offset(path, n_rows=10_000, row_group_size=997)

    plmonkeypatch.setenv("POLARS_FILE_POSIX_FADV", advice)
    assert_frame_equal(pl.scan_parquet(path).collect(), expect)


@pytest.mark.write_disk
@pytest.mark.parametrize("defer_cached_reads", ["1", "0"])
def test_parquet_defer_cached_reads(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, defer_cached_reads: str
) -> None:
    # Files written by tests are in the page cache, so by default ("1") they take
    # the deferred path wherever cachestat(2) is available; "0" keeps the prefetch
    # path covered.
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "defer_cached_reads.parquet"
    expect = _write_df_mixed_offset(path, n_rows=20_000, row_group_size=997)

    plmonkeypatch.setenv("POLARS_FILE_DEFER_CACHED_READS", defer_cached_reads)
    lf = pl.scan_parquet(path)
    assert_frame_equal(lf.collect(), expect)
    assert_frame_equal(lf.select("c", "a").collect(), expect.select("c", "a"))
    # Pre-filtered decode reads the predicate column before the others.
    pred = pl.col("b") % 7 == 0
    assert_frame_equal(
        pl.scan_parquet(path, parallel="prefiltered").filter(pred).collect(),
        expect.filter(pred),
    )


@pytest.mark.write_disk
@pytest.mark.parametrize("direct_io", ["0", "1"])
def test_scan_parquet_from_file_handle(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, direct_io: str
) -> None:
    # An open file object takes a different route than a path. The reader is
    # handed a descriptor it did not open, so it cannot add O_DIRECT to it --
    # POLARS_DIRECT_IO=1 must degrade to buffered reads and still be correct,
    # rather than failing.
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "handle.parquet"
    expect = _write_df_mixed_offset(path, n_rows=20_000, row_group_size=997)

    plmonkeypatch.setenv("POLARS_DIRECT_IO", direct_io)
    with path.open("rb") as f:
        assert_frame_equal(pl.scan_parquet(f).collect(), expect)

    # Trigger coalescing path
    with path.open("rb") as f:
        assert_frame_equal(
            pl.scan_parquet(f).select("a", "c").collect(), expect.select("a", "c")
        )


def _write_enum_parquet(path: Path, *, logical_type: bool) -> None:
    # No writer reachable from Python emits the ENUM logical type, so rewrite a
    # string column's SchemaElement in the footer. Thrift encodes a field header
    # as a nibble of id-delta and a nibble of type, so the edits below keep the
    # surrounding footer intact.
    import pyarrow as pa
    import pyarrow.parquet as pq

    I32, STRUCT, STOP = 5, 12, b"\x00"

    def header(prev_id: int, field_id: int, field_type: int) -> bytes:
        return bytes([(field_id - prev_id) << 4 | field_type])

    def schema_element(converted_type: int, logical_type_id: int | None) -> bytes:
        # SchemaElement.name is field 4, converted_type 6 and logicalType 10.
        out = header(3, 4, 8) + b"\x05color" + header(4, 6, I32)
        out += bytes([converted_type << 1])  # zigzag varint, single byte
        if logical_type_id is not None:
            # LogicalType is a union, so its variant is a struct-typed field.
            out += header(6, 10, STRUCT) + header(0, logical_type_id, STRUCT)
            out += STOP + STOP
        return out

    utf8, enum = 0, 4  # ConvertedType
    string_type, enum_type = 1, 4  # LogicalType union

    pq.write_table(
        pa.table({"color": pa.array(["RED", "GREEN", "BLUE", "RED", "BLUE"])}),
        path,
    )

    old = schema_element(utf8, string_type)
    new = schema_element(enum, enum_type if logical_type else None)
    data = path.read_bytes()
    assert data.count(old) == 1
    data = data.replace(old, new)

    # The footer length trailing the file must account for any dropped bytes.
    footer_len = int.from_bytes(data[-8:-4], "little") - (len(old) - len(new))
    path.write_bytes(data[:-8] + footer_len.to_bytes(4, "little") + b"PAR1")

    assert pq.ParquetFile(path).metadata.schema.column(0).converted_type == "ENUM"


@pytest.mark.write_disk
@pytest.mark.parametrize("logical_type", [True, False])
def test_scan_parquet_enum_logical_type_29235(
    tmp_path: Path, logical_type: bool
) -> None:
    # The ENUM logical type annotates BYTE_ARRAY and must be UTF-8 encoded, so
    # it reads back as String. Polars itself writes String; ENUM comes from
    # writers converting out of Avro, Thrift or Protobuf.
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "enum.parquet"
    _write_enum_parquet(path, logical_type=logical_type)

    expect = pl.DataFrame({"color": ["RED", "GREEN", "BLUE", "RED", "BLUE"]})

    assert pl.scan_parquet(path).collect_schema() == {"color": pl.String}
    assert_frame_equal(pl.read_parquet(path), expect)
    assert_frame_equal(pl.scan_parquet(path).collect(), expect)


@pytest.mark.write_disk
def test_scan_parquet_enum_invalid_utf8_29235(tmp_path: Path) -> None:
    # The UTF-8 requirement is verified, not assumed.
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "enum.parquet"
    _write_enum_parquet(path, logical_type=True)
    path.write_bytes(path.read_bytes().replace(b"RED", b"R\xffD"))

    with pytest.raises(pl.exceptions.ComputeError, match=r"(?i)invalid utf-?8"):
        pl.read_parquet(path)


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
@pytest.mark.parametrize(
    ("nested", "enum_statistics"), [(False, False), (True, False), (False, True)]
)
def test_enum_table_statistics(
    engine: EngineType, nested: bool, enum_statistics: bool
) -> None:
    # String bounds [a, c] must include b, which precedes a in enum order.
    df = pl.DataFrame(
        {"e": ["a", "b", "c", None]}, schema={"e": pl.Enum(["b", "a", "c"])}
    )
    bounds = pl.col("e") if enum_statistics else pl.col("e").cast(pl.String)
    stats = df.select(
        pl.len(),
        bounds.min().alias("e_min"),
        bounds.max().alias("e_max"),
        pl.col("e").null_count().alias("e_nc"),
    )
    col = pl.col("e")
    if nested:
        df = df.select(pl.struct("e").alias("s"))
        stats = stats.select(
            "len",
            *(
                pl.struct(pl.col(f"e_{suffix}").alias("e")).alias(f"s_{suffix}")
                for suffix in ["min", "max", "nc"]
            ),
        )
        col = pl.col("s").struct.field("e")

    f = io.BytesIO()
    df.write_parquet(f)
    f.seek(0)
    predicate = col < "a"
    out = (
        pl.scan_parquet(f, _table_statistics=stats)
        .filter(predicate)
        .collect(engine=engine)
    )
    assert_frame_equal(out, df.filter(predicate))


@pytest.mark.parametrize("engine", ["streaming", "in-memory"])
@pytest.mark.parametrize(
    "dtype", [pl.Enum(["banana", "pear", "apple", "zebra"]), pl.Categorical()]
)
@pytest.mark.parametrize(
    "operation", ["eq", "ne", "lt", "le", "gt", "ge", "eq_missing", "is_between"]
)
def test_scan_categorical_literal_predicate(
    engine: EngineType, dtype: pl.DataType, operation: str
) -> None:
    df = pl.DataFrame({"x": ["apple", "banana", "pear", None]}, schema={"x": dtype})
    value = pl.lit("pear", dtype=dtype)
    if operation == "is_between":
        predicate = pl.col("x").is_between(value, pl.lit("apple", dtype=dtype))
    else:
        predicate = getattr(pl.col("x"), operation)(value)

    f = io.BytesIO()
    df.write_parquet(f)
    out = pl.scan_parquet(f.getvalue()).filter(predicate).collect(engine=engine)

    assert_frame_equal(out, df.filter(predicate))


def test_enum_table_statistics_prune() -> None:
    dtype = pl.Enum(["b", "a", "c"])
    stats = pl.DataFrame(
        {"len": [1], "e_min": ["b"], "e_max": ["b"], "e_nc": [0]},
        schema_overrides={"len": pl.get_index_type(), "e_nc": pl.get_index_type()},
    )
    # Pruning must avoid reading the invalid file: b < a in enum order.
    out = (
        pl.scan_parquet(b"unreadable", schema={"e": dtype}, _table_statistics=stats)
        .filter(pl.col("e") > "a")
        .collect(engine="streaming")
    )
    assert_frame_equal(out, pl.DataFrame(schema={"e": dtype}))


@pytest.mark.parametrize(
    ("dtype", "values"),
    [
        (pl.Decimal(9, 2), [Decimal("1.25"), Decimal("-3.00")]),
        (pl.Date, [date(2000, 1, 1), date(1960, 1, 1)]),
        (pl.Datetime("us", "UTC"), [datetime(2000, 1, 1), datetime(1960, 1, 1)]),
        (pl.Time, [time(1), time(2)]),
    ],
)
def test_filter_struct_field_with_logical_type_sibling(
    dtype: pl.DataType, values: list[Any]
) -> None:
    df = pl.DataFrame(
        {"s": [{"u": 5, "v": values[0]}, {"u": 1, "v": values[1]}, None]},
        schema={"s": pl.Struct({"u": pl.Int32, "v": dtype})},
    )
    f = io.BytesIO()
    df.write_parquet(f)

    for predicate in [
        pl.col("s").struct.field("u") > 1,
        pl.col("s").struct.field("v") == pl.lit(values[0], dtype=dtype),
        pl.col("s").struct.field("v") < pl.lit(values[0], dtype=dtype),
    ]:
        f.seek(0)
        assert_frame_equal(
            pl.scan_parquet(f).filter(predicate).collect(), df.filter(predicate)
        )


@pytest.mark.write_disk
def test_filter_struct_column_missing_in_file(tmp_path: Path) -> None:
    schema: dict[str, pl.DataType] = {
        "id": pl.Int64(),
        "st": pl.Struct({"x": pl.Int64}),
    }
    pl.DataFrame({"id": [1]}).write_parquet(tmp_path / "a.parquet")
    pl.DataFrame({"id": [2], "st": [{"x": 1}]}, schema=schema).write_parquet(
        tmp_path / "b.parquet"
    )
    df = pl.DataFrame({"id": [1, 2], "st": [None, {"x": 1}]}, schema=schema)

    for predicate in [
        pl.col("st").struct.field("x") == 1,
        pl.col("st").is_null(),
        pl.col("st").is_not_null(),
    ]:
        assert_frame_equal(
            pl.scan_parquet(
                [tmp_path / "a.parquet", tmp_path / "b.parquet"],
                schema=schema,
                missing_columns="insert",
            )
            .filter(predicate)
            .collect(),
            df.filter(predicate),
        )


@pytest.mark.parametrize("nullable", [True, False])
@pytest.mark.parametrize("use_byte_stream_split", [True, False])
@pytest.mark.parametrize("use_dictionary", [True, False])
def test_read_float16_without_arrow_schema_29829(
    nullable: bool, use_byte_stream_split: bool, use_dictionary: bool
) -> None:
    schema = pa.schema([pa.field("x", pa.float16(), nullable=nullable)])
    values = [1.5, -2.25, 3.0] + ([None] if nullable else [])
    mask = np.array([v is None for v in values])
    arr = np.array([0.0 if v is None else v for v in values], dtype=np.float16)
    table = pa.table({"x": pa.array(arr, type=pa.float16(), mask=mask)}, schema=schema)

    f = io.BytesIO()
    pq.write_table(
        table,
        f,
        use_dictionary=use_dictionary and not use_byte_stream_split,
        use_byte_stream_split=["x"] if use_byte_stream_split else False,
        store_schema=False,
    )

    f.seek(0)
    assert_frame_equal(
        pl.read_parquet(f),
        pl.DataFrame({"x": values}, schema={"x": pl.Float16}),
    )


@pytest.mark.parametrize("dtype", [pl.Float16, pl.Float32, pl.Float64])
@pytest.mark.parametrize(
    ("statistics", "expected"),
    [
        (True, {"nan": True, "all_nan": False, "no_nan": True, "all_null": True}),
        (
            {"min": True, "max": True, "null_count": False},
            {"nan": True, "all_nan": False, "no_nan": True, "all_null": True},
        ),
        (
            {"min": False, "max": False, "null_count": True},
            {"nan": False, "all_nan": False, "no_nan": False, "all_null": True},
        ),
        (
            {"min": True, "max": False, "null_count": True},
            {"nan": False, "all_nan": False, "no_nan": False, "all_null": True},
        ),
    ],
)
def test_write_column_index_without_min_max(
    dtype: pl.DataType, statistics: bool | dict[str, bool], expected: dict[str, bool]
) -> None:
    # The column index may only leave out the min/max of a page without non-null values.
    # So a page with values but without min/max leaves the column chunk without a column
    # index. This happens if all values are NaN or if min/max are turned off.
    df = pl.DataFrame(
        {
            "nan": [1.0, None, float("nan"), 2.0],
            "all_nan": [float("nan")] * 4,
            "no_nan": [1.0, None, 3.0, 2.0],
            "all_null": [None] * 4,
        },
        schema=dict.fromkeys(expected, dtype),
    )

    f = io.BytesIO()
    df.write_parquet(f, statistics=statistics)

    f.seek(0)
    row_group = pq.ParquetFile(f).metadata.row_group(0)
    has_column_index = {
        row_group.column(i).path_in_schema: row_group.column(i).has_column_index
        for i in range(row_group.num_columns)
    }
    assert has_column_index == expected

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)

    # pyarrow can't read Int128 files, so only check that writing one succeeds. Int128
    # always turns min/max off, and without null_count its pages have no statistics.
    df = df.with_columns(int128=pl.Series([1, None, 3, 2], dtype=pl.Int128))
    f = io.BytesIO()
    df.write_parquet(f, statistics=statistics)
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


def test_write_column_index_list_null_pages() -> None:
    # Each row is a page. Pages with only null lists, empty lists or null values are
    # null pages, so "l" keeps its column index. The page with only NaN in "l_nan" is
    # not a null page, but it has no min/max, so "l_nan" has no column index.
    df = pl.DataFrame(
        {
            "l": [[1.0, None], None, [], [None], [2.0]],
            "l_nan": [[1.0, None], None, [], [float("nan")], [2.0]],
        }
    )

    f = io.BytesIO()
    df.write_parquet(f, data_page_size=1)

    f.seek(0)
    row_group = pq.ParquetFile(f).metadata.row_group(0)
    assert row_group.column(0).has_column_index
    assert not row_group.column(1).has_column_index

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


@pytest.mark.parametrize("dtype", [pl.Float32, pl.Float64])
def test_write_statistics_without_nan_29640(dtype: pl.DataType) -> None:
    df = pl.DataFrame(
        {
            "nan": [float("nan"), 0.0, 3.0, None],
            "all_nan": [float("nan"), None, float("nan"), None],
        },
        schema={"nan": dtype, "all_nan": dtype},
    )

    f = io.BytesIO()
    df.write_parquet(f)

    # The bounds leave out NaN, and a zero minimum is written as -0.0.
    f.seek(0)
    row_group = pq.ParquetFile(f).metadata.row_group(0)
    statistics = row_group.column(0).statistics
    assert (statistics.min, statistics.max) == (0.0, 3.0)
    assert math.copysign(1.0, statistics.min) == -1.0
    assert not row_group.column(1).statistics.has_min_max


@pytest.mark.parametrize("dtype", [pl.Float16, pl.Float32, pl.Float64])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_scan_parquet_nan_in_page_29640(dtype: pl.DataType, engine: EngineType) -> None:
    # The row group has many pages, and every page in the second half has a NaN.
    # The NaN used to drop the min/max of its page, so the row group got the max of
    # the first half, and the scan skipped the row group for x == 100.
    df = pl.DataFrame(
        {"x": [1.0] * 100 + [float("nan"), 100.0] * 100}, schema={"x": dtype}
    )

    f = io.BytesIO()
    df.write_parquet(f, data_page_size=64)

    f.seek(0)
    expr = pl.col("x") == 100.0
    assert_frame_equal(
        pl.scan_parquet(f).filter(expr).collect(engine=engine), df.filter(expr)
    )


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
@pytest.mark.parametrize(
    "expr",
    [
        pl.col("x").is_nan(),
        pl.col("x") == float("nan"),
        pl.col("x") > 10,
        pl.col("x") >= 10,
        pl.col("x") != 1.0,
        pl.col("x").is_in([float("nan")]),
        pl.col("x").is_not_null(),
    ],
)
def test_scan_parquet_nan_predicates_29640(expr: pl.Expr, engine: EngineType) -> None:
    # This guards the reader now that the written statistics leave out NaN. For example,
    # the row group [1.0, NaN] gets the bounds [1, 1], and `x > 10` must still keep it.
    # NaN is larger than every other value and equal to itself, so none of these
    # predicates can skip a row group with a NaN.
    df = pl.DataFrame({"x": [1.0, 2.0, 1.0, float("nan"), float("nan"), None, 1.0]})

    f = io.BytesIO()
    df.write_parquet(f, row_group_size=2)

    f.seek(0)
    assert_frame_equal(
        pl.scan_parquet(f).filter(expr).collect(engine=engine), df.filter(expr)
    )


@pytest.mark.parametrize("data_page_size", [None, 1])
def test_write_list_null_count(data_page_size: int | None) -> None:
    # The null count of a column under a list counts null values, null lists and empty
    # lists, as pyarrow does. With one row per page, the null count of each page must
    # count its null and empty lists as well.
    df = pl.DataFrame({"l": [[1, None], None, [], [], [2]]})

    f = io.BytesIO()
    df.write_parquet(f, data_page_size=data_page_size)
    f.seek(0)
    statistics = pq.read_metadata(f).row_group(0).column(0).statistics

    f_pa = io.BytesIO()
    pq.write_table(df.to_arrow(), f_pa)
    f_pa.seek(0)
    statistics_pa = pq.read_metadata(f_pa).row_group(0).column(0).statistics

    assert statistics.null_count == statistics_pa.null_count == 4


STRING_ENCODINGS = ["PLAIN", "DELTA_LENGTH_BYTE_ARRAY", "DELTA_BYTE_ARRAY"]


@pytest.mark.parametrize("encoding", STRING_ENCODINGS)
@pytest.mark.parametrize("compression", ["snappy", "zstd", "none"])
@pytest.mark.parametrize("data_page_version", ["1.0", "2.0"])
def test_strings_small_pages(
    encoding: str, compression: str, data_page_version: str
) -> None:
    values = [
        "a" * 12,
        "b" * 13,
        "é" * 64,
        None,
        "",
        "東" * 43,
        "x" * 128,
        "😀" * 64,
        "ab",
        "c" * 300,
    ]
    df = pl.DataFrame({"s": values * 30}).with_row_index()
    df = df.with_columns(l=pl.concat_list("s", "s"))

    f = io.BytesIO()
    pq.write_table(
        df.to_arrow(),
        f,
        compression=compression,
        use_dictionary=False,
        column_encoding={"s": encoding, "l.list.element": encoding},
        data_page_size=512,
        data_page_version=data_page_version,
    )
    f.seek(0)
    row_group = pq.read_metadata(f).row_group(0)
    assert encoding in row_group.column(1).encodings  # s
    assert encoding in row_group.column(2).encodings  # l

    f.seek(0)
    out = pl.read_parquet(f)
    assert_frame_equal(out, df)

    for expr in [
        pl.col("index") % 10 == 3,
        pl.col("index") % 10 != 3,
        pl.col("s").str.contains("é"),
        pl.col("s") != "ab",
    ]:
        f.seek(0)
        assert_frame_equal(pl.scan_parquet(f).filter(expr).collect(), df.filter(expr))

    f.seek(0)
    assert_frame_equal(pl.scan_parquet(f).slice(25, 100).collect(), df.slice(25, 100))

    ipc = io.BytesIO()
    out.write_ipc(ipc)
    ipc.seek(0)
    assert_frame_equal(pl.read_ipc(ipc), df)
    assert_frame_equal(pl.from_arrow(out.to_arrow()), df)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "invalid",
    [b"\x80abc", b"abc\xe6\x9d", b"ab\xbfcd" + b"y" * 20, b"y" * 200 + b"\xff"],
)
@pytest.mark.parametrize("neighbor", [b"x" * 5, "é".encode() * 100])
@pytest.mark.parametrize("invalid_first", [True, False])
@pytest.mark.parametrize("encoding", STRING_ENCODINGS)
def test_strings_invalid_utf8(
    invalid: bytes, neighbor: bytes, invalid_first: bool, encoding: str
) -> None:
    values = [invalid, neighbor] if invalid_first else [neighbor, invalid]
    tbl = pa.table({"s": pa.array(values, pa.binary()).view(pa.string())})
    f = io.BytesIO()
    pq.write_table(
        tbl,
        f,
        use_dictionary=False,
        compression="snappy",
        column_encoding=encoding,
    )
    f.seek(0)
    with pytest.raises(pl.exceptions.ComputeError, match=r"(?i)invalid utf-?8"):
        pl.read_parquet(f)


@pytest.mark.parametrize("encoding", ["DELTA_LENGTH_BYTE_ARRAY", "DELTA_BYTE_ARRAY"])
@pytest.mark.parametrize("data_page_size", [256, None])
def test_delta_strings_shared_prefixes(
    encoding: str, data_page_size: int | None
) -> None:
    values = [
        # These share the first byte of their only character.
        "é",
        "è",
        # A long shared prefix, followed by a short and a long suffix.
        "prefix_" * 4 + "a",
        "prefix_" * 4 + "b" * 30,
        "pre",
        "",
        "x" * 12,
        "x" * 13,
        "x" * 12 + "é",
        "🦆" * 5,
        "🦆" * 4 + "🐍",
        None,
    ]
    # Mostly values short enough to be inlined, with a single long one.
    short = [f"s{i}" for i in range(200)] + ["L" * 40]
    df = pl.DataFrame({"s": values * 20 + short + values}).with_row_index()

    f = io.BytesIO()
    pq.write_table(
        df.to_arrow(),
        f,
        compression="none",
        use_dictionary=False,
        column_encoding={"s": encoding},
        data_page_size=data_page_size,
    )
    f.seek(0)
    assert encoding in pq.read_metadata(f).row_group(0).column(1).encodings

    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)
    for expr in [
        pl.col("index") % 3 == 0,
        pl.col("s").str.starts_with("prefix"),
        pl.col("s").is_null(),
    ]:
        f.seek(0)
        out = pl.scan_parquet(f, parallel="prefiltered").filter(expr).collect()
        assert_frame_equal(out, df.filter(expr))
    f.seek(0)
    assert_frame_equal(pl.scan_parquet(f).slice(7, 230).collect(), df.slice(7, 230))


def test_delta_strings_invalid_utf8_in_prefix() -> None:
    # The second value takes the first byte of the character of the first value.
    values = pa.array(["é".encode(), b"\xc3x"], pa.binary()).view(pa.string())
    f = io.BytesIO()
    pq.write_table(
        pa.table({"s": values}),
        f,
        use_dictionary=False,
        column_encoding="DELTA_BYTE_ARRAY",
    )
    f.seek(0)
    with pytest.raises(pl.exceptions.ComputeError, match=r"(?i)invalid utf-?8"):
        pl.read_parquet(f)


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.skipif(
    sys.platform == "win32",
    reason="needs unix-only `resource` module to measure memory usage",
)
@pytest.mark.parametrize("values_per_page", [4096, 1024])
def test_delta_strings_keep_only_selected_values(
    tmp_path: Path, values_per_page: int
) -> None:
    # A repeated value is stored as just its prefix length, so a page under 100 KB holds
    # up to 256 MiB of values. Reading one row, by a limit or a filter and also from a
    # list, must not keep the others in memory.
    tmp_path.mkdir(exist_ok=True)
    paths = {}
    for name, value in [("small", "x"), ("large", "x" * 65536)]:
        values = pa.array([value] * 4096)
        lists = pa.ListArray.from_arrays(pa.array(range(4097), pa.int32()), values)
        paths[name] = tmp_path / f"{name}.parquet"
        pq.write_table(
            pa.table({"i": range(4096), "s": values, "l": lists}),
            paths[name],
            use_dictionary=False,
            column_encoding={
                "i": "PLAIN",
                "s": "DELTA_BYTE_ARRAY",
                "l.list.element": "DELTA_BYTE_ARRAY",
            },
            compression="none",
            data_page_size=1,
            write_batch_size=values_per_page,
        )
    assert paths["large"].stat().st_size < 1_000_000

    code = """\
import resource
import sys

import polars as pl

lf = pl.scan_parquet(sys.argv[1], parallel="prefiltered")
expected = [int(sys.argv[2])]
for out in (
    lf.head(1).collect(),
    lf.filter(pl.col("i") == 7).collect(),
):
    assert out["s"].str.len_bytes().to_list() == expected
    assert out["l"].explode().str.len_bytes().to_list() == expected

print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
"""

    def peak_rss(name: str, value_len: int) -> int:
        return min(
            int(
                subprocess.check_output(
                    [sys.executable, "-c", code, str(paths[name]), str(value_len)]
                )
            )
            for _ in range(3)
        )

    assert peak_rss("large", 65536) < 1.3 * peak_rss("small", 1)


@pytest.mark.parametrize(
    ("encoding", "values", "header", "corrupt"),
    [
        # The first length is 2, as zigzag 4; make it 50, past the end of the values.
        ("DELTA_LENGTH_BYTE_ARRAY", ["ab", "c"], b"\x80\x01\x04\x02\x04", 0x64),
        # The first prefix length is 0; make it 1, longer than the previous value.
        ("DELTA_BYTE_ARRAY", ["ab", "abc"], b"\x80\x01\x04\x02\x00", 0x02),
    ],
)
def test_delta_strings_corrupt_lengths(
    encoding: str, values: list[str], header: bytes, corrupt: int
) -> None:
    f = io.BytesIO()
    pq.write_table(
        pa.table({"s": values}),
        f,
        compression="none",
        use_dictionary=False,
        column_encoding=encoding,
        write_statistics=False,
    )
    data = bytearray(f.getvalue())
    # The header of the delta-encoded lengths ends with the first length.
    assert data.count(header) == 1
    data[data.index(header) + len(header) - 1] = corrupt

    with pytest.raises(pl.exceptions.ComputeError, match="does not match given length"):
        pl.read_parquet(io.BytesIO(data))


def _encoded_parquet(table: pa.Table, encoding: str, **options: Any) -> bytes:
    f = io.BytesIO()
    pq.write_table(
        table,
        f,
        compression="none",
        use_dictionary=False,
        column_encoding=encoding,
        write_statistics=False,
        **options,
    )
    return f.getvalue()


@pytest.mark.parametrize(
    ("encoding", "values", "header_hex", "bad_byte", "message"),
    [
        # Groups are block size, miniblocks, count, then the first value if present.
        # Extending the count consumes the first value, and the shifted blocks still
        # consume the entire payload.
        (
            "DELTA_BINARY_PACKED",
            [7] + [8] * 256 + [72],
            "8002 04 8202",
            0x82,
            "in a 3-byte varint, longer than a count of 258 needs",
        ),
        # Zero widths identify the suffix stream; its count consumes the first length.
        (
            "DELTA_BYTE_ARRAY",
            [b"", b"a", b"bb", b"ccc"],
            "00000000 8001 04 04",
            0x85,
            "in a 2-byte varint, longer than a count of 4 needs",
        ),
        # The count does not end within the 10 bytes of a 64-bit integer.
        (
            "DELTA_BINARY_PACKED",
            [-(2**63)],
            "8002 04 01",
            0x81,
            "Truncated or overlong varint in delta encoding header",
        ),
        # The first value runs past the end of the page.
        (
            "DELTA_BINARY_PACKED",
            [7],
            "8002 04 01 0e",
            0x8F,
            "Truncated or overlong varint in delta encoding header",
        ),
        # The first value exceeds 64 bits.
        (
            "DELTA_BINARY_PACKED",
            [-(2**63)],
            "8002 04 01" + "ff" * 9 + "01",
            0x02,
            "Truncated or overlong varint in delta encoding header",
        ),
        # The min delta of the first block exceeds 64 bits.
        (
            "DELTA_BINARY_PACKED",
            [0, -(2**63)],
            "8002 04 02 00" + "ff" * 9 + "01",
            0x02,
            "Truncated or overlong min delta in delta encoding block",
        ),
    ],
)
def test_delta_corrupt_header_raises(
    encoding: str, values: list[Any], header_hex: str, bad_byte: int, message: str
) -> None:
    data = bytearray(_encoded_parquet(pa.table({"x": values}), encoding))
    header = bytes.fromhex(header_hex)
    assert data.count(header) == 1
    data[data.index(header) + len(header) - 1] = bad_byte

    with pytest.raises(pl.exceptions.ComputeError, match=message):
        pl.read_parquet(bytes(data))


@pytest.mark.parametrize(
    # first value is zigzag-encoded: 7 is 0x0E, the length 1 is 0x02
    ("encoding", "values", "first_value"),
    [
        ("DELTA_BINARY_PACKED", [7] * 200, 0x0E),
        ("DELTA_LENGTH_BYTE_ARRAY", ["x"] * 200, 0x02),
        # patch prefix lengths (all 0) rather than the suffix lengths (all 1)
        ("DELTA_BYTE_ARRAY", [bytes([i]) for i in range(200)], 0x00),
    ],
)
@pytest.mark.parametrize("with_nulls", [False, True])
@pytest.mark.parametrize("data_page_version", ["1.0", "2.0"])
def test_delta_header_claims_more_values_than_page(
    encoding: str,
    values: list[Any],
    first_value: int,
    with_nulls: bool,
    data_page_version: str,
) -> None:
    if with_nulls:
        values = [None if i % 4 == 0 else v for i, v in enumerate(values)]

    # null values become null lists, empty lists and lists of a null in turn, so
    # every column holds the same non-null leaves
    lists = [
        [v] if v is not None else [None, [], [None]][i // 4 % 3]
        for i, v in enumerate(values)
    ]
    df = pl.DataFrame({"a": values, "l": lists}).with_columns(s=pl.struct("a"))

    # delta header after the block size: <4 miniblocks> <2-byte count> <first value>
    count = df["a"].count()
    header = bytes([0x04, (count & 0x7F) | 0x80, count >> 7, first_value])
    data = _encoded_parquet(
        df.to_arrow(), encoding, data_page_version=data_page_version
    )
    assert data.count(header) == df.width

    # claim 257 values: with every bit width 0, they fit the blocks already written
    data = data.replace(header, bytes([0x04, 0x81, 0x02, first_value]))
    assert_frame_equal(pl.read_parquet(data), df)
    assert_frame_equal(pl.scan_parquet(data).slice(40, 40).collect(), df.slice(40, 40))

    expr = pl.col("a").is_not_null()
    out = pl.scan_parquet(data, parallel="prefiltered").filter(expr).collect()
    assert_frame_equal(out, df.filter(expr))


@pytest.mark.parametrize(
    "encoding", ["DELTA_BINARY_PACKED", "DELTA_LENGTH_BYTE_ARRAY", "DELTA_BYTE_ARRAY"]
)
def test_delta_header_claims_values_beyond_written_blocks(encoding: str) -> None:
    integers = encoding == "DELTA_BINARY_PACKED"
    values = [1] * 200 if integers else [bytes([i % 3]) for i in range(200)]
    data = _encoded_parquet(pa.table({"a": values}), encoding)

    # the first value or (suffix) length is 1, zigzag-encoded as 0x02
    header = bytes([0x04, 0xC8, 0x01, 0x02])
    assert data.count(header) == 1

    # claim 600 values: they need more blocks than the page has
    data = data.replace(header, bytes([0x04, 0xD8, 0x04, 0x02]))
    if integers:
        # nothing follows an integer page's values, so it can stop short of the claim
        df = pl.DataFrame({"a": values})
        assert_frame_equal(pl.read_parquet(data), df)
        assert_frame_equal(pl.scan_parquet(data).head(10).collect(), df.head(10))
        return

    # the string bytes (0, 1 or 2) also parse as delta blocks, so the extra claimed
    # blocks would consume the start of the string data
    msg = "claims 600 values, but its page holds at most 200"
    with pytest.raises(pl.exceptions.ComputeError, match=msg):
        pl.read_parquet(data)
    with pytest.raises(pl.exceptions.ComputeError, match=msg):
        pl.scan_parquet(data).head(10).collect()


def test_delta_header_claim_needs_zero_width_unused_miniblocks() -> None:
    # 200 lengths of 1 take two blocks of four miniblocks, all of width 0; the last
    # miniblock is unused and so has no bytes, whatever its width says
    df = pl.DataFrame({"a": ["x"] * 200})
    data = _encoded_parquet(df.to_arrow(), "DELTA_LENGTH_BYTE_ARRAY")
    lengths = bytes.fromhex("8001 04 c801 02") + bytes(10) + b"x"
    assert data.count(lengths) == 1

    unused_width_1 = lengths[:-2] + b"\x01x"
    assert_frame_equal(pl.read_parquet(data.replace(lengths, unused_width_1)), df)

    # 257 values need the unused miniblock, whose width now gives it bytes
    claims_257 = unused_width_1.replace(bytes.fromhex("c801"), bytes.fromhex("8102"))
    msg = "claims 257 values, but its page holds at most 200"
    with pytest.raises(pl.exceptions.ComputeError, match=msg):
        pl.read_parquet(data.replace(lengths, claims_257))


def test_delta_header_claims_values_on_all_null_page() -> None:
    table = pa.table({"a": ["x"] * 10 + [None] * 10})
    data = _encoded_parquet(table, "DELTA_LENGTH_BYTE_ARRAY")

    # make the definition level runs of 10 ones and 10 zeros all zeros, so the
    # page holds no values but its lengths header still claims 10
    runs = bytes.fromhex("1401 1400")
    assert data.count(runs) == 1
    data = data.replace(runs, bytes.fromhex("1400 1400"))

    msg = "claims 10 values, but its page holds at most 0"
    with pytest.raises(pl.exceptions.ComputeError, match=msg):
        pl.read_parquet(data)


def test_delta_binary_packed_trailing_bytes_raises() -> None:
    # the 149 deltas of 150 values fill three of the four miniblocks of a block
    values = [(i * 7919) % 1000 for i in range(150)] + [None] * 150
    table = pa.table({"x": pa.array(values, pa.int64())})
    data = _encoded_parquet(table, "DELTA_BINARY_PACKED")

    # definition level runs of 150 ones and 150 zeros become 128 and 172, so the
    # page holds 128 values, which fit two miniblocks and leave the third behind
    runs = bytes.fromhex("ac02 01 ac02 00")
    assert data.count(runs) == 1
    data = data.replace(runs, bytes.fromhex("8002 01 d802 00"))

    msg = (
        r"Trailing bytes in delta-encoded integer page: \d+ bytes follow its 128 "
        r"values, but its header claims 150"
    )
    with pytest.raises(pl.exceptions.ComputeError, match=msg):
        pl.read_parquet(data)


@pytest.mark.parametrize(
    ("data_page_version", "encoding"),
    [
        # `num_values` 3, `encoding` PLAIN
        ("1.0", b"\x2c\x15\x06\x15\x00"),
        # `num_values` 3, `num_nulls` 3, `num_rows` 3, `encoding` PLAIN
        ("2.0", b"\x5c\x15\x06\x15\x06\x15\x06\x15\x00"),
    ],
)
def test_nested_null_page_with_unknown_encoding(
    data_page_version: str, encoding: bytes
) -> None:
    table = pa.table({"a": pa.array([[None], [], [None]], pa.list_(pa.null()))})
    data = _encoded_parquet(table, "PLAIN", data_page_version=data_page_version)

    # Encoding ID 10 is undefined, but the nested Null decoder only needs row counts.
    assert data.count(encoding) == 1
    data = data.replace(encoding, encoding[:-1] + b"\x14")
    assert_frame_equal(pl.read_parquet(data), pl.DataFrame(table))


@pytest.mark.write_disk
@pytest.mark.parametrize("defer_cached_reads", ["1", "0"])
@pytest.mark.parametrize("row_group_sizes", [[0, 2], [2, 0], [2, 0, 2]])
def test_parquet_empty_row_groups_29995(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    defer_cached_reads: str,
    row_group_sizes: list[int],
) -> None:
    # pyarrow writes no pages for the columns of an empty row group.
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "empty_row_groups.parquet"
    schema = pa.schema([("a", pa.int64()), ("b", pa.bool_()), ("c", pa.bool_())])
    expect = pl.DataFrame(schema={"a": pl.Int64, "b": pl.Boolean, "c": pl.Boolean})
    with pq.ParquetWriter(path, schema) as writer:
        for n in row_group_sizes:
            df = pl.DataFrame(
                {
                    "a": range(expect.height, expect.height + n),
                    "b": [True] * n,
                    "c": [None] * n,
                },
                schema=expect.schema,
            )
            writer.write_table(df.to_arrow())
            expect = expect.vstack(df)

    plmonkeypatch.setenv("POLARS_FILE_DEFER_CACHED_READS", defer_cached_reads)
    assert_frame_equal(pl.read_parquet(path), expect)
    lf = pl.scan_parquet(path)
    assert_frame_equal(lf.collect(), expect)
    assert_frame_equal(lf.select("b", "c").collect(), expect.select("b", "c"))
    assert_frame_equal(lf.select("a").collect(), expect.select("a"))
    pred = pl.col("a") > 0
    assert_frame_equal(
        pl.scan_parquet(path, parallel="prefiltered").filter(pred).collect(),
        expect.filter(pred),
    )


def test_dict_strings_selected_rows_do_not_keep_dictionary(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "dict_strings.parquet"
    df = pl.DataFrame(
        {"a": range(1000), "s": [f"{i:04}" + "x" * 100 for i in range(1000)]}
    )
    pq.write_table(df.to_arrow(compat_level=pl.CompatLevel.oldest()), path)
    assert (
        "RLE_DICTIONARY"
        in pq.ParquetFile(path).metadata.row_group(0).column(1).encodings
    )

    def data_buffers_size(s: pl.Series) -> int:
        arr = s.to_arrow(compat_level=pl.CompatLevel.newest())
        return sum(b.size for b in arr.buffers()[2:] if b is not None)

    out = pl.scan_parquet(path).filter(pl.col("a") == 5).collect()
    assert_frame_equal(out, df.filter(pl.col("a") == 5))
    assert data_buffers_size(out["s"]) < 1000

    out = pl.read_parquet(path, n_rows=3)
    assert_frame_equal(out, df.head(3))
    assert data_buffers_size(out["s"]) < 1000

    out = pl.read_parquet(path)
    assert_frame_equal(out, df)


def test_dict_strings_selected_nulls_do_not_keep_dictionary(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)
    path = tmp_path / "dict_strings_nulls.parquet"
    # The nulls are inside a run of one long value, so the decoder can fill their views
    # with that value.
    long = "y" * 50_000
    s = [long if i % 2 == 0 else None for i in range(100)]
    s += [f"{i:04}" + "x" * 1000 for i in range(200)]
    df = pl.DataFrame({"a": range(len(s)), "s": s})
    pq.write_table(df.to_arrow(compat_level=pl.CompatLevel.oldest()), path)
    assert (
        "RLE_DICTIONARY"
        in pq.ParquetFile(path).metadata.row_group(0).column(1).encodings
    )

    out = pl.scan_parquet(path).filter(pl.col("a") == 51).collect()
    assert_frame_equal(out, df.filter(pl.col("a") == 51))
    arr = out["s"].to_arrow(compat_level=pl.CompatLevel.newest())
    assert sum(b.size for b in arr.buffers()[2:] if b is not None) < 1000


@pytest.mark.parametrize("version", ["1.0", "2.0"])
@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize("dtype", [pa.int64(), pa.string()])
def test_is_in_null_needle_page_without_validity(
    tmp_path: Path, version: str, required: bool, dtype: pa.DataType
) -> None:
    # A nullable column whose pages hold no nulls has no validity bitmap, where the
    # null needle must be ignored rather than unwrapped.
    values = [1, 2, 3, 4, 5] if dtype == pa.int64() else ["a", "b", "c", "d", "e"]
    needles: list[int | str | None] = [1, None] if dtype == pa.int64() else ["a", None]
    path = tmp_path / "t.parquet"
    pq.write_table(
        pa.table(
            {"v": values},
            schema=pa.schema([pa.field("v", dtype, nullable=not required)]),
        ),
        path,
        data_page_version=version,
        use_dictionary=False,
    )
    pred = pl.col("v").is_in(needles, nulls_equal=True)
    expected = pl.read_parquet(path).filter(pred)
    assert expected.height == 1
    assert_frame_equal(
        pl.scan_parquet(path).filter(pred).collect(engine="streaming"), expected
    )
    # Only null needles.
    only_null = pl.col("v").is_in([None], nulls_equal=True)
    assert (
        pl.scan_parquet(path).filter(only_null).collect(engine="streaming").height == 0
    )


def _write_patched_parquet(
    tbl: pa.Table, patches: dict[bytes, bytes], **kwargs: Any
) -> io.BytesIO:
    # write `tbl` (without an Arrow schema unless asked), then replace every
    # occurrence of each key of `patches` (which must be present), in order,
    # in the Thrift footer
    buf = io.BytesIO()
    pq.write_table(tbl, buf, **{"store_schema": False, **kwargs})
    data = buf.getvalue()
    footer_len = int.from_bytes(data[-8:-4], "little")
    body, footer = data[: -8 - footer_len], data[-8 - footer_len : -8]
    for old, new in patches.items():
        assert old in footer
        footer = footer.replace(old, new)
    return io.BytesIO(body + footer + len(footer).to_bytes(4, "little") + b"PAR1")


def _unrecognized_type(prev_field_id: int, payload: bytes = b"") -> bytes:
    # `logical_type` (id 10) following field `prev_field_id` of a `SchemaElement`,
    # set to a union variant (id 100) this reader doesn't know, with fields `payload`
    header = (10 - prev_field_id) << 4 | 0x0C  # struct field
    return bytes([header, 0x0C, 0xC8, 0x01]) + payload + b"\x00\x00"


UINT64_TYPE, STRING_TYPE = b"\x4c\xac\x13\x40\x12\x00\x00", b"\x4c\x1c\x00\x00"
UNRECOGNIZED_GROUP_X = b"\x18\x01x\x15\x02" + _unrecognized_type(5) + b"\x00"
UNRECOGNIZED_X = b"\x18\x01x" + _unrecognized_type(4) + b"\x00"
UNTYPED_GROUP_X = b"\x18\x01x\x15\x02\x00"
UNTYPED_X = b"\x18\x01x\x00"


@pytest.mark.parametrize(
    ("values", "patches", "store_schema", "expected"),
    [
        pytest.param(
            pa.array([2**64 - 1], pa.uint64()),
            {UINT64_TYPE: _unrecognized_type(6)},  # keeps converted type UINT_64
            False,
            [-1],
            id="variant",
        ),
        pytest.param(
            pa.array(["a"]),
            {STRING_TYPE: _unrecognized_type(6)},  # keeps converted type UTF8
            True,  # nor does the stored Arrow schema's `string` type
            [b"a"],
            id="string-with-arrow-schema",
        ),
        pytest.param(
            pa.array([{"a": 1}]),
            {UNTYPED_GROUP_X: UNRECOGNIZED_GROUP_X},  # as with duckdb's VARIANT
            False,
            [{"a": 1}],
            id="group",
        ),
    ],
)
def test_read_parquet_unrecognized_type_28627(
    values: pa.Array,
    patches: dict[bytes, bytes],
    store_schema: bool,
    expected: list[Any],
) -> None:
    # a field with a logical type polars doesn't recognise is read as if it had
    # none, instead of erroring: a leaf by its physical type (whatever its
    # converted type or Arrow schema type say), a group as a struct
    f = _write_patched_parquet(
        pa.table({"x": values}), patches, store_schema=store_schema
    )
    assert pl.read_parquet(f).to_series().to_list() == expected


def test_read_parquet_logical_type_without_variant_28627() -> None:
    # an empty `logical_type` union is malformed, rather than unrecognised
    f = _write_patched_parquet(pa.table({"x": ["a"]}), {STRING_TYPE: b"\x4c\x00"})
    with pytest.raises(pl.exceptions.ComputeError, match="union has no variant set"):
        pl.read_parquet(f)


def test_read_parquet_repeated_schema_unrecognized_type_28627() -> None:
    # a footer that (wrongly) repeats its schema uses the last one, and
    # the unrecognised types of an earlier one don't carry over to it
    tbl = pa.table({"t": pa.array([10], pa.uint64())})
    data = _write_patched_parquet(tbl, {}).getvalue()
    footer = data[-8 - int.from_bytes(data[-8:-4], "little") : -8]

    # `version` (id 1), then `schema` (id 2) up to `num_rows` (id 3) of 1
    num_rows = b"\x16\x02\x19"
    assert (footer[0], footer[2]) == (0x15, 0x19)
    schema = footer[3 : footer.index(num_rows)]

    # repeat `schema` (long field-header form) after one with an unrecognised type
    repeated = {
        UINT64_TYPE: _unrecognized_type(6),
        num_rows: b"\x09\x04" + schema + num_rows,
    }
    f = _write_patched_parquet(tbl, repeated)
    assert pl.read_parquet(f).schema == {"t": pl.UInt64}


def test_read_parquet_unrecognized_type_keeps_extension_28627() -> None:
    # an Arrow extension type stored over the physical type still describes those bytes
    class BinaryExtension(pa.ExtensionType):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__(pa.binary(), "polars.test.binary")

        def __arrow_ext_serialize__(self) -> bytes:
            return b""

        @classmethod
        def __arrow_ext_deserialize__(cls, storage_type: Any, serialized: Any) -> Any:
            return cls()

    values = pa.ExtensionArray.from_storage(BinaryExtension(), pa.array([b"a"]))
    tbl = pa.table({"x": values})
    patched = _write_patched_parquet(
        tbl, {UNTYPED_X: UNRECOGNIZED_X}, store_schema=True
    )
    schema = pl.read_parquet(_write_patched_parquet(tbl, {}, store_schema=True)).schema
    assert schema["x"] != pl.Binary
    assert pl.read_parquet(patched).schema == schema


def test_read_parquet_unrecognized_type_ignores_bounds_28627() -> None:
    # the min/max of a leaf with a logical type polars doesn't recognise should not
    # be using metadata to prune rows based on bounds/ordering of the physical
    # type - no guarantee that physical/logical values are ordered the same
    patches = {
        UNTYPED_X: UNRECOGNIZED_X,
        # `column_orders` (id 7) of `x`: TYPE_ORDER -> IEEE_754_TOTAL_ORDER
        b"\x19\x2c\x1c\x00\x00": b"\x19\x2c\x2c\x00\x00",
        np.float64(2.5).tobytes(): np.float64(9.5).tobytes(),
        np.float64(2.75).tobytes(): np.float64(9.75).tobytes(),
    }
    f = _write_patched_parquet(pa.table({"x": [2.5], "y": [2.75]}), patches)
    assert pl.scan_parquet(f).filter(pl.col("x") == 2.5).collect().height == 1
    assert pl.scan_parquet(f).filter(pl.col("y") == 2.75).collect().height == 0


def test_read_parquet_unrecognized_type_ignores_sorting_columns_28627() -> None:
    # rows sorted by a logical type polars doesn't recognise need not be
    # sorted by the physical values it reads, nor by a later sorting column
    tbl = pa.table({"x": pa.array([1, 2**64 - 1], pa.uint64()), "y": [2, 1]})
    f = _write_patched_parquet(
        tbl,
        {UINT64_TYPE: _unrecognized_type(6)},
        sorting_columns=[pq.SortingColumn(0), pq.SortingColumn(1)],
    )
    df = pl.read_parquet(f)
    assert not df["x"].flags["SORTED_ASC"]
    assert not df["y"].flags["SORTED_ASC"]


@pytest.mark.may_fail_cloud  # reason: sortedness flag
@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("prune_metadata", [False, True])
def test_read_parquet_sorting_column_leaf(
    prune_metadata: bool, descending: bool, plmonkeypatch: PlMonkeyPatch
) -> None:
    # sorting columns are leaf indices: "x" is leaf 2 (field 1) after the two leaves
    # of "s". pruned metadata must renumber x's sorting column when "x" is selected,
    # and drop it (and y's, which only orders x's ties) when "x" is not
    plmonkeypatch.setenv("POLARS_PRUNE_PARQUET_METADATA", str(int(prune_metadata)))
    s = [{"a": 1, "b": 3}, {"a": 2, "b": 1}, {"a": 3, "b": 2}]
    x = [3, 2, 1] if descending else [1, 2, 3]
    tbl = pa.table({"s": s, "x": x, "y": [3, 1, 2]})
    f = io.BytesIO()
    sorting_columns = [pq.SortingColumn(2, descending), pq.SortingColumn(3)]
    pq.write_table(tbl, f, sorting_columns=sorting_columns)
    f.seek(0)
    lf = pl.scan_parquet(f)
    flag = "SORTED_DESC" if descending else "SORTED_ASC"

    assert lf.select("x").collect()["x"].flags[flag]
    assert lf.select("s", "x").collect()["x"].flags[flag]

    # dropping a row on "y" decodes "x" prefiltered
    assert lf.filter(pl.col("y") > 1).select("x").collect()["x"].flags[flag]
    assert not lf.select("s", "y").collect()["y"].flags["SORTED_ASC"]


@pytest.mark.parametrize(
    "field",
    [
        # list<bool> of one out-of-spec byte (3), skipped as a raw byte
        pytest.param(b"\xb9\x11\x03", id="bool-list"),
        pytest.param(b"\xbb\x00", id="empty-map"),
        # list<map<i32, set<i32>>> of [{1: {1}}]
        pytest.param(b"\xb9\x1b\x01\x5a\x02\x15\x02", id="nested-collections"),
    ],
)
@pytest.mark.parametrize("in_logical_type", [False, True])
def test_read_parquet_skips_unknown_collection_field(
    field: bytes, in_logical_type: bool
) -> None:
    # insert an unknown field into the leaf's `SchemaElement` (id 15, delta 0xb from
    # its `name`), or into a logical type variant polars doesn't know (id 11)
    if in_logical_type:
        field = _unrecognized_type(4, payload=field)
    tbl = pa.table({"x": [2.5]})
    f = _write_patched_parquet(tbl, {UNTYPED_X: b"\x18\x01x" + field + b"\x00"})
    assert pq.read_table(f)["x"].to_pylist() == [2.5]  # the bytes are valid Thrift
    f.seek(0)
    assert pl.read_parquet(f)["x"].to_list() == [2.5]


@pytest.mark.parametrize(
    ("field", "match"),
    [
        # 64 nested lists or maps, the innermost holding values past the skip depth
        pytest.param(
            b"\xb9" + b"\x19" * 63 + b"\x11\x01",
            "cannot parse past Byte",
            id="bool-too-deep",
        ),
        pytest.param(
            b"\xbb" + b"\x01\x5b\x02" * 63 + b"\x01\x51\x02\x01",
            "cannot parse past I32",
            id="map-too-deep",
        ),
        # a set or map of 2^31 elements (collection sizes are i32)
        pytest.param(
            b"\xba\xf5\x80\x80\x80\x80\x08",
            "Collection size 2147483648",
            id="set-too-large",
        ),
        pytest.param(
            b"\xbb\x80\x80\x80\x80\x08",
            "Collection size 2147483648",
            id="map-too-large",
        ),
        # a map whose key type is 0
        pytest.param(b"\xbb\x01\x05", "map element type 0", id="map-key-type"),
        # a list<i32> count padded to 11 bytes, or with bit 64 set
        pytest.param(
            b"\xb9\xf5\x81" + b"\x80" * 9 + b"\x00\x02",
            "Invalid varint",
            id="varint-too-long",
        ),
        pytest.param(
            b"\xb9\xf5\x81" + b"\x80" * 8 + b"\x02\x02",
            "Invalid varint",
            id="varint-overflow",
        ),
        # bit 63 set: a valid varint, but too large a count
        pytest.param(
            b"\xb9\xf5\x81" + b"\x80" * 8 + b"\x01",
            "Collection size 9223372036854775809",
            id="varint-bit-63",
        ),
    ],
)
def test_read_parquet_rejects_malformed_unknown_field(field: bytes, match: str) -> None:
    tbl = pa.table({"x": [2.5]})
    f = _write_patched_parquet(tbl, {UNTYPED_X: b"\x18\x01x" + field + b"\x00"})
    with pytest.raises(pl.exceptions.ComputeError, match=match):
        pl.read_parquet(f)


@pytest.mark.parametrize(
    ("old", "new", "match"),
    [
        # more schema elements than remaining footer bytes
        pytest.param(
            b"\x15\x04\x19\x2c",
            b"\x15\x04\x19\xfc\xff\xff\xff\xff\x07",
            "list count 2147483647 exceeds remaining input",
            id="schema-count",
        ),
        # a `max_value` length of 2^32 + 8 (must not be truncated to 8)
        pytest.param(
            b"\x28\x08",
            b"\x28\x88\x80\x80\x80\x10",
            "binary length 4294967304 exceeds u32::MAX",
            id="statistics-length",
        ),
    ],
)
def test_read_parquet_rejects_oversized_footer_length(
    old: bytes, new: bytes, match: str
) -> None:
    with pytest.raises(pl.exceptions.ComputeError, match=match):
        pl.read_parquet(_write_patched_parquet(pa.table({"x": [2.5]}), {old: new}))
