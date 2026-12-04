from __future__ import annotations

import gzip
import io
import os
import re
import subprocess
import sys
import tempfile
import textwrap
from collections import OrderedDict
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

import numpy as np
import pytest
import zstandard

import polars as pl
from polars.exceptions import (
    ComputeError,
    SchemaError,
)
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import CsvCompression
    from tests.conftest import PlMonkeyPatch


@pytest.fixture
def foods_file_path(io_files_path: Path) -> Path:
    return io_files_path / "foods1.csv"


def test_scan_csv(io_files_path: Path) -> None:
    df = pl.scan_csv(io_files_path / "small.csv")
    assert df.collect().shape == (4, 3)


def test_scan_csv_no_cse_deadlock(io_files_path: Path) -> None:
    dfs = [pl.scan_csv(io_files_path / "small.csv")] * (pl.thread_pool_size() + 1)
    pl.concat(dfs, parallel=True).collect(
        optimizations=pl.QueryOptFlags(comm_subplan_elim=False)
    )


def test_scan_empty_csv(io_files_path: Path) -> None:
    with pytest.raises(Exception) as excinfo:
        pl.scan_csv(io_files_path / "empty.csv").collect()
    assert "empty CSV" in str(excinfo.value)

    lf = pl.scan_csv(io_files_path / "empty.csv", raise_if_empty=False)
    assert_frame_equal(lf, pl.LazyFrame())


@pytest.mark.write_disk
def test_invalid_utf8(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    np.random.seed(1)
    bts = bytes(np.random.randint(0, 255, 200))

    file_path = tmp_path / "nonutf8.csv"
    file_path.write_bytes(bts)

    a = pl.read_csv(file_path, has_header=False, encoding="utf8-lossy")
    b = pl.scan_csv(file_path, has_header=False, encoding="utf8-lossy").collect()

    assert_frame_equal(a, b)


def test_row_index(foods_file_path: Path) -> None:
    df = pl.read_csv(foods_file_path, row_index_name="row_index")
    assert df["row_index"].to_list() == list(range(27))

    df = (
        pl.scan_csv(foods_file_path, row_index_name="row_index")
        .filter(pl.col("category") == pl.lit("vegetables"))
        .collect()
    )

    assert df["row_index"].to_list() == [0, 6, 11, 13, 14, 20, 25]

    df = (
        pl.scan_csv(foods_file_path, row_index_name="row_index")
        .with_row_index("foo", 10)
        .filter(pl.col("category") == pl.lit("vegetables"))
        .collect()
    )

    assert df["foo"].to_list() == [10, 16, 21, 23, 24, 30, 35]


@pytest.mark.parametrize("file_name", ["foods1.csv", "foods*.csv"])
def test_scan_csv_schema_overwrite_and_dtypes_overwrite(
    io_files_path: Path, file_name: str
) -> None:
    file_path = io_files_path / file_name
    q = pl.scan_csv(
        file_path,
        schema_overrides={"calories_foo": pl.String, "fats_g_foo": pl.Float32},
        with_column_names=lambda names: [f"{a}_foo" for a in names],
    )

    assert q.collect_schema().dtypes() == [pl.String, pl.String, pl.Float32, pl.Int64]

    df = q.collect()

    assert df.dtypes == [pl.String, pl.String, pl.Float32, pl.Int64]
    assert df.columns == [
        "category_foo",
        "calories_foo",
        "fats_g_foo",
        "sugars_g_foo",
    ]


@pytest.mark.parametrize("file_name", ["foods1.csv", "foods*.csv"])
@pytest.mark.parametrize("dtype", [pl.Int8, pl.UInt8, pl.Int16, pl.UInt16])
def test_scan_csv_schema_overwrite_and_small_dtypes_overwrite(
    io_files_path: Path, file_name: str, dtype: pl.DataType
) -> None:
    file_path = io_files_path / file_name
    df = pl.scan_csv(
        file_path,
        schema_overrides={"calories_foo": pl.String, "sugars_g_foo": dtype},
        with_column_names=lambda names: [f"{a}_foo" for a in names],
    ).collect()
    assert df.dtypes == [pl.String, pl.String, pl.Float64, dtype]
    assert df.columns == [
        "category_foo",
        "calories_foo",
        "fats_g_foo",
        "sugars_g_foo",
    ]


@pytest.mark.parametrize("file_name", ["foods1.csv", "foods*.csv"])
def test_scan_csv_schema_new_columns_dtypes(
    io_files_path: Path, file_name: str
) -> None:
    file_path = io_files_path / file_name

    for dtype in [pl.Int8, pl.UInt8, pl.Int16, pl.UInt16]:
        # assign 'new_columns', providing partial dtype overrides
        df1 = pl.scan_csv(
            file_path,
            schema_overrides={"calories": pl.String, "sugars": dtype},
            new_columns=["category", "calories", "fats", "sugars"],
        ).collect()
        assert df1.dtypes == [pl.String, pl.String, pl.Float64, dtype]
        assert df1.columns == ["category", "calories", "fats", "sugars"]

        # assign 'new_columns' with 'dtypes' list
        df2 = pl.scan_csv(
            file_path,
            schema_overrides=[pl.String, pl.String, pl.Float64, dtype],
            new_columns=["category", "calories", "fats", "sugars"],
        ).collect()
        assert df1.rows() == df2.rows()

    # rename existing columns, then lazy-select disjoint cols
    lf = pl.scan_csv(
        file_path,
        new_columns=["colw", "colx", "coly", "colz"],
    )
    schema = lf.collect_schema()
    assert schema.dtypes() == [pl.String, pl.Int64, pl.Float64, pl.Int64]
    assert schema.names() == ["colw", "colx", "coly", "colz"]
    assert (
        lf.select("colz", "colx").collect().rows()
        == df1.select("sugars", pl.col("calories").cast(pl.Int64)).rows()
    )

    with pytest.raises(
        SchemaError,
        match=r"new_columns.*does not match number of columns in file",
    ):
        pl.scan_csv(
            file_path,
            schema_overrides=[pl.String, pl.String],
            new_columns=["category", "calories"],
        ).collect()

    # cannot have len(new_columns) > len(actual columns)
    with pytest.raises(SchemaError):
        pl.scan_csv(
            file_path,
            schema_overrides=[pl.String, pl.String],
            new_columns=["category", "calories", "c3", "c4", "c5"],
        ).collect()

    # cannot set both 'new_columns' and 'with_column_names'
    with pytest.raises(ValueError, match=r"mutually.exclusive"):
        pl.scan_csv(
            file_path,
            schema_overrides=[pl.String, pl.String],
            new_columns=["category", "calories", "fats", "sugars"],
            with_column_names=lambda cols: [col.capitalize() for col in cols],
        ).collect()


def test_scan_csv_headers_but_no_data_13770() -> None:
    schema = {"name": pl.String, "age": pl.Int32}
    df = (
        pl.scan_csv(
            b"name, age\n",
            schema=schema,
            new_columns=[*schema],
        )
        .head()
        .collect(engine="streaming")
    )
    assert df.height == 0
    assert df.schema == schema


@pytest.mark.write_disk
def test_scan_csv_schema_overrides_dtype_list_file_info_cache(
    tmp_path: Path,
) -> None:
    path = tmp_path / "data.csv"
    path.write_text("a,b\n1,2\n3,4\n")

    strings = pl.scan_csv(path, schema_overrides=[pl.String, pl.Int64]).select(
        pl.col("a").alias("a_string")
    )
    floats = pl.scan_csv(path, schema_overrides=[pl.Float64, pl.Int64]).select(
        pl.col("a").alias("a_float")
    )

    result = pl.concat([strings, floats], how="horizontal_extend").collect()
    expected = pl.DataFrame({"a_string": ["1", "3"], "a_float": [1.0, 3.0]})
    assert_frame_equal(result, expected)


def test_scan_csv_invalid_schema_overrides_length() -> None:
    csv = io.StringIO(
        textwrap.dedent(
            """\
            a,b
            1,foo
            2,bar
            """
        )
    )

    with pytest.raises(
        SchemaError,
        match="The number of dtypes in schema override must be equal to the number of fields",
    ):
        pl.scan_csv(csv, schema_overrides=[pl.Int64, pl.String, pl.Boolean]).collect()


def test_lazy_n_rows(foods_file_path: Path) -> None:
    df = (
        pl.scan_csv(foods_file_path, n_rows=4, row_index_name="idx")
        .filter(pl.col("idx") > 2)
        .collect()
    )
    assert df.to_dict(as_series=False) == {
        "idx": [3],
        "category": ["fruit"],
        "calories": [60],
        "fats_g": [0.0],
        "sugars_g": [11],
    }


def test_lazy_row_index_no_push_down(foods_file_path: Path) -> None:
    q = (
        pl.scan_csv(foods_file_path)
        .with_row_index()
        .filter(pl.col("index") > 13)
        .filter(pl.col("category") == pl.lit("vegetables"))
    )

    plan = q.explain()

    assert "FILTER" not in plan

    assert_frame_equal(
        q,
        pl.LazyFrame(
            [
                pl.Series("index", [14, 20, 25], dtype=pl.get_index_type()),
                pl.Series(
                    "category",
                    ["vegetables", "vegetables", "vegetables"],
                    dtype=pl.String,
                ),
                pl.Series("calories", [25, 25, 30], dtype=pl.Int64),
                pl.Series("fats_g", [0.0, 0.0, 0.0], dtype=pl.Float64),
                pl.Series("sugars_g", [4, 3, 5], dtype=pl.Int64),
            ]
        ),
    )


@pytest.mark.write_disk
def test_glob_skip_rows(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    for i in range(2):
        file_path = tmp_path / f"test_{i}.csv"
        file_path.write_text(
            f"""
metadata goes here
file number {i}
foo,bar,baz
1,2,3
4,5,6
7,8,9
"""
        )
    file_path = tmp_path / "*.csv"
    assert pl.read_csv(file_path, skip_rows=2).to_dict(as_series=False) == {
        "foo": [1, 4, 7, 1, 4, 7],
        "bar": [2, 5, 8, 2, 5, 8],
        "baz": [3, 6, 9, 3, 6, 9],
    }


def test_glob_n_rows(io_files_path: Path) -> None:
    file_path = io_files_path / "foods*.csv"
    df = pl.scan_csv(file_path, n_rows=40).collect()

    # 27 rows from foods1.csv and 13 from foods2.csv
    assert df.shape == (40, 4)

    # take first and last rows
    assert df[[0, 39]].to_dict(as_series=False) == {
        "category": ["vegetables", "seafood"],
        "calories": [45, 146],
        "fats_g": [0.5, 6.0],
        "sugars_g": [2, 2],
    }


def test_scan_csv_schema_overwrite_not_projected_8483(foods_file_path: Path) -> None:
    df = (
        pl.scan_csv(
            foods_file_path,
            schema_overrides={"calories": pl.String, "sugars_g": pl.Int8},
        )
        .select(pl.len())
        .collect()
    )
    expected = pl.DataFrame({"len": 27}, schema={"len": pl.get_index_type()})
    assert_frame_equal(df, expected)


def test_csv_list_arg(io_files_path: Path) -> None:
    first = io_files_path / "foods1.csv"
    second = io_files_path / "foods2.csv"

    df = pl.scan_csv(source=[first, second]).collect()
    assert df.shape == (54, 4)
    assert df.row(-1) == ("seafood", 194, 12.0, 1)
    assert df.row(0) == ("vegetables", 45, 0.5, 2)


# https://github.com/pola-rs/polars/issues/9887
def test_scan_csv_slice_offset_zero(io_files_path: Path) -> None:
    lf = pl.scan_csv(io_files_path / "small.csv")
    result = lf.slice(0)
    assert result.collect().height == 4


@pytest.mark.write_disk
def test_scan_empty_csv_with_row_index(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "small.csv"
    df = pl.DataFrame({"a": []})
    df.write_csv(file_path)

    read = pl.scan_csv(file_path).with_row_index("idx")
    assert read.collect().schema == OrderedDict([("idx", pl.UInt32), ("a", pl.String)])


@pytest.mark.write_disk
def test_csv_null_values_with_projection_15515() -> None:
    data = """IndCode,SireCode,BirthDate,Flag
ID00316,.,19940315,
"""

    with tempfile.NamedTemporaryFile() as f:
        f.write(data.encode())
        f.seek(0)

        q = (
            pl.scan_csv(f.name, null_values={"SireCode": "."})
            .with_columns(pl.col("SireCode").alias("SireKey"))
            .select("SireKey", "BirthDate")
        )

        assert q.collect().to_dict(as_series=False) == {
            "SireKey": [None],
            "BirthDate": [19940315],
        }


def test_csv_respect_user_schema_ragged_lines_15254() -> None:
    buf = b"""
A,B,C
1,2,3
4,5,6,7,8
9,10,11
"""

    df = pl.scan_csv(
        buf,
        schema=dict.fromkeys("ABCDE", pl.String),
        missing_columns="insert",
    ).collect()
    assert df.to_dict(as_series=False) == {
        "A": ["1", "4", "9"],
        "B": ["2", "5", "10"],
        "C": ["3", "6", "11"],
        "D": [None, "7", None],
        "E": [None, "8", None],
    }


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.parametrize(
    "dfs",
    [
        [pl.DataFrame({"a": [1, 2, 3]}), pl.DataFrame({"b": [4, 5, 6]})],
        [
            pl.DataFrame({"a": [1, 2, 3]}),
            pl.DataFrame({"b": [4, 5, 6], "c": [7, 8, 9]}),
        ],
    ],
)
def test_file_list_schema_mismatch(
    tmp_path: Path, dfs: list[pl.DataFrame], streaming: bool
) -> None:
    tmp_path.mkdir(exist_ok=True)

    paths = [f"{tmp_path}/{i}.csv" for i in range(len(dfs))]

    for df, path in zip(dfs, paths, strict=True):
        df.write_csv(path)

    lf = pl.scan_csv(paths)

    with pytest.raises((ComputeError, pl.exceptions.ColumnNotFoundError)):
        lf.collect(engine="streaming" if streaming else "in-memory")

    if len({df.width for df in dfs}) == 1:
        expect = pl.concat(df.select(x=pl.first().cast(pl.Int8)) for df in dfs)
        out = pl.scan_csv(
            paths,
            schema={"x": pl.Int8},
            new_columns=["x"],
            extra_columns="ignore",
        ).collect(  # type: ignore[call-overload]
            engine="streaming" if streaming else "in-memory"  # type: ignore[redundant-expr]
        )

        assert_frame_equal(out, expect)


def test_scan_csv_missing_columns_insert() -> None:
    # Union of all columns, NULLs where a file lacks a column
    result = pl.scan_csv(
        [b"x,y\n1,2", b"x,z\n3,4"],
        missing_columns="insert",
    ).collect()
    expected = pl.DataFrame(
        {
            "x": [1, 3],
            "y": [2, None],
            "z": [None, 4],
        }
    )
    assert_frame_equal(result, expected)


def test_scan_csv_new_columns_missing_columns_insert() -> None:
    # added columns are String, unless another file has them
    options: dict[str, Any] = {
        "separator": "|",
        "new_columns": ["a", "b", "c", "d"],
        "missing_columns": "insert",
    }
    assert_frame_equal(
        pl.scan_csv(b"a|b\n1|2|x|7\n3|4", **options).collect(),
        pl.DataFrame({"a": [1, 3], "b": [2, 4], "c": ["x", None], "d": ["7", None]}),
    )
    assert_frame_equal(
        pl.scan_csv([b"a|b\n1|2", b"a|b|c|d\n5|6|7|8"], **options).collect(),
        pl.DataFrame({"a": [1, 5], "b": [2, 6], "c": [None, 7], "d": [None, 8]}),
    )


@pytest.mark.parametrize("streaming", [True, False])
def test_file_list_schema_supertype(tmp_path: Path, streaming: bool) -> None:
    tmp_path.mkdir(exist_ok=True)

    data_lst = [
        """\
a
1
2
""",
        """\
a
b
c
""",
    ]

    paths = [f"{tmp_path}/{i}.csv" for i in range(len(data_lst))]

    for data, path in zip(data_lst, paths, strict=True):
        with Path(path).open("w") as f:
            f.write(data)

    expect = pl.Series("a", ["1", "2", "b", "c"]).to_frame()
    out = pl.scan_csv(paths).collect(engine="streaming" if streaming else "in-memory")

    assert_frame_equal(out, expect)


@pytest.mark.parametrize("streaming", [True, False])
def test_file_list_comment_skip_rows_16327(tmp_path: Path, streaming: bool) -> None:
    tmp_path.mkdir(exist_ok=True)

    data_lst = [
        """\
# comment
a
b
c
""",
        """\
a
b
c
""",
    ]

    paths = [f"{tmp_path}/{i}.csv" for i in range(len(data_lst))]

    for data, path in zip(data_lst, paths, strict=True):
        with Path(path).open("w") as f:
            f.write(data)

    expect = pl.Series("a", ["b", "c", "b", "c"]).to_frame()
    out = pl.scan_csv(paths, comment_prefix="#").collect(
        engine="streaming" if streaming else "in-memory"
    )

    assert_frame_equal(out, expect)


@pytest.mark.xfail(reason="Bug: https://github.com/pola-rs/polars/issues/17634")
def test_scan_csv_with_column_names_nonexistent_file() -> None:
    path_str = "my-nonexistent-data.csv"
    path = Path(path_str)
    assert not path.exists()

    # Just calling the scan function should not raise any errors
    result = pl.scan_csv(path, with_column_names=lambda x: [c.upper() for c in x])
    assert isinstance(result, pl.LazyFrame)

    # Upon collection, it should fail
    with pytest.raises(FileNotFoundError):
        result.collect()


def test_select_nonexistent_column() -> None:
    csv = "a\n1"
    f = io.StringIO(csv)

    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        pl.scan_csv(f).select("b").collect()


def test_scan_csv_provided_schema_with_extra_fields_22531() -> None:
    data = b"""\
a,b,c
a,b,c
"""

    schema = dict.fromkeys(["a", "b", "c", "d", "e"], pl.String)

    assert_frame_equal(
        pl.scan_csv(data, schema=schema, missing_columns="insert").collect(),
        pl.DataFrame(
            {
                "a": "a",
                "b": "b",
                "c": "c",
                "d": None,
                "e": None,
            },
            schema=schema,
        ),
    )


def test_csv_negative_slice_comment_char_22996() -> None:
    f = b"""\
a,b
1,1
"""

    q = pl.scan_csv(2 * [f], comment_prefix="#").tail(100)
    assert_frame_equal(q.collect(), pl.DataFrame({"a": [1, 1], "b": [1, 1]}))


def test_csv_io_object_utf8_23629() -> None:
    n_repeats = 10_000
    for df in [
        pl.DataFrame({"a": ["é,è"], "b": ["c,d"]}),
        pl.DataFrame({"a": ["Ú;и"], "b": ["c;d"]}),
        pl.DataFrame({"a": ["a,b"], "b": ["c,d"]}),
        pl.DataFrame({"a": ["é," * n_repeats + "è"], "b": ["c," * n_repeats + "d"]}),
    ]:
        # bytes
        f_bytes = io.BytesIO()
        df.write_csv(f_bytes)
        f_bytes.seek(0)
        df_bytes = pl.read_csv(f_bytes)
        assert_frame_equal(df, df_bytes)

        # str
        f_str = io.StringIO()
        df.write_csv(f_str)
        f_str.seek(0)
        df_str = pl.read_csv(f_str)
        assert_frame_equal(df, df_str)


def test_scan_csv_multiple_files_skip_rows_overflow_26127() -> None:
    files: list[IO[bytes]] = [
        io.BytesIO(b"foo,bar,baz\n1,2,3\n4,5,6") for _ in range(2)
    ]
    assert_frame_equal(
        pl.scan_csv(
            files,
            n_rows=4,
            skip_rows=2,
        ).collect(),
        pl.DataFrame(schema={"4": pl.String, "5": pl.String, "6": pl.String}),
    )


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize("compression", ["uncompressed", "zstd", "gzip"])
def test_scan_csv_progressive_infer_schema_length(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, compression: CsvCompression
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    n_rows = 60_000
    df = (
        pl.DataFrame(height=n_rows)
        .with_columns(pl.int_range(n_rows).alias("a"))
        .with_columns(pl.col.a.cast(pl.Float64).alias("b"))
    )

    df.lazy().sink_csv(file_path, compression=compression, check_extension=False)

    for infer_len in [1, 2, 100, n_rows - 1, n_rows, n_rows + 1, None]:
        out = pl.scan_csv(file_path, infer_schema_length=infer_len).collect()
        assert df.schema == out.schema


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("compression", "prefix_len"),
    [("uncompressed", 64 * 1024), ("zstd", 256 * 1024), ("gzip", 256 * 1024)],
)
def test_scan_csv_progressive_infer_schema_truncated_row_29950(
    plmonkeypatch: PlMonkeyPatch,
    tmp_path: Path,
    compression: CsvCompression,
    prefix_len: int,
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # The first downloaded (and decompressed) prefix of `prefix_len` bytes ends right
    # after the '-' of '-1.5' in the second row. Inferring from that cut-off row gives
    # String for 'b'.
    pad = prefix_len - len("a,b\nx,-1.5\n") - len(",-")
    df = pl.DataFrame({"a": ["x", "x" * pad, "x"], "b": [-1.5, -1.5, -1.5]})
    assert df.write_csv().encode()[:prefix_len].endswith(b"x,-")
    df.lazy().sink_csv(file_path, compression=compression, check_extension=False)

    out = pl.scan_csv(file_path, infer_schema_length=2).collect()
    assert_frame_equal(out, df)


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize("compression", ["zstd", "gzip"])
def test_scan_csv_progressive_infer_schema_long_compressed_rows(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, compression: CsvCompression
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # Long, poorly compressible rows, so that the downloaded compressed prefix ends
    # shortly after the rows needed for schema inference.
    rng = np.random.default_rng(0)
    for row_len in [20_000, 50_000, 100_000]:
        df = pl.DataFrame(
            {"a": [rng.bytes(row_len).hex() for _ in range(6)], "b": [-1.5] * 6}
        )
        df.lazy().sink_csv(file_path, compression=compression, check_extension=False)

        out = pl.scan_csv(file_path, infer_schema_length=2).collect()
        assert_frame_equal(out, df)


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize("infer_schema_length", [0, 1])
def test_scan_csv_progressive_infer_schema_wide_header(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, infer_schema_length: int
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # The header line alone is longer than the first downloaded prefix.
    df = pl.DataFrame({f"column_{i:05}": [1, 2] for i in range(10_000)})
    df.write_csv(file_path)

    out = pl.scan_csv(file_path, infer_schema_length=infer_schema_length).collect()
    assert out.columns == df.columns
    assert out.height == 2


@pytest.mark.write_disk
@pytest.mark.parametrize("compression", ["uncompressed", "zstd", "gzip"])
@pytest.mark.parametrize("infer_schema_length", [0, 1])
def test_scan_csv_progressive_infer_schema_multiline_header(
    plmonkeypatch: PlMonkeyPatch,
    tmp_path: Path,
    compression: CsvCompression,
    infer_schema_length: int,
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # The first downloaded prefix ends inside the quoted header, after its line break.
    df = pl.DataFrame({"foo\n" + "x" * 400_000: ["a", "b"], "bar": ["c", "d"]})
    df.lazy().sink_csv(file_path, compression=compression, check_extension=False)

    q = pl.scan_csv(file_path, infer_schema_length=infer_schema_length)
    assert q.collect_schema() == df.schema
    assert_frame_equal(q.collect(), df)


@pytest.mark.write_disk
@pytest.mark.parametrize("compression", ["uncompressed", "zstd", "gzip"])
@pytest.mark.parametrize("infer_schema_length", [0, 1])
def test_scan_csv_progressive_infer_schema_bom_comment_multiline_header(
    plmonkeypatch: PlMonkeyPatch,
    tmp_path: Path,
    compression: CsvCompression,
    infer_schema_length: int,
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # A UTF-8 BOM, then a comment line with an unmatched quote. The first downloaded
    # prefix ends inside the quoted header, after its line break.
    name = "foo\n" + "x" * 400_000
    data = b'\xef\xbb\xbf#"\n"' + name.encode() + b'",bar\na,c\nb,d\n'
    if compression == "zstd":
        data = zstandard.compress(data)
    elif compression == "gzip":
        data = gzip.compress(data)
    file_path.write_bytes(data)

    df = pl.DataFrame({name: ["a", "b"], "bar": ["c", "d"]})
    q = pl.scan_csv(
        file_path, infer_schema_length=infer_schema_length, comment_prefix="#"
    )
    assert q.collect_schema() == df.schema
    assert_frame_equal(q.collect(), df)


@pytest.mark.write_disk
@pytest.mark.parametrize("compression", ["uncompressed", "zstd", "gzip"])
def test_scan_csv_progressive_infer_schema_header_only_positional_overrides(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, compression: CsvCompression
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # The first downloaded prefix ends inside the header.
    df = pl.DataFrame({"a": [1, 2], "x" * 400_000: [3, 4]})
    df.lazy().sink_csv(file_path, compression=compression, check_extension=False)

    q = pl.scan_csv(
        file_path, infer_schema_length=0, schema_overrides=[pl.Int64, pl.Int64]
    )
    assert q.collect_schema() == df.schema
    assert_frame_equal(q.collect(), df)


@pytest.mark.write_disk
@pytest.mark.parametrize("with_data", [True, False])
def test_scan_csv_progressive_infer_schema_header_only_row_estimate(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, with_data: bool
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # The header fits in the first downloaded prefix, the first data row does not.
    names = [f"c{i:03}_" + "n" * 95 for i in range(600)]
    data = "y" * 10_000 + "," * (len(names) - 1) + "\n" if with_data else ""
    file_path.write_text(",".join(names) + "\n" + data)

    q = pl.scan_csv(file_path, infer_schema_length=0)
    # Without a data row, the estimate comes from the header length if only the header
    # was read, and is 0 if the whole file was (it used to be u64::MAX).
    assert f"ESTIMATED ROWS: {int(with_data)}" in q.explain()
    assert q.collect().shape == (int(with_data), len(names))


@pytest.mark.write_disk
@pytest.mark.parametrize("force_async", ["0", "1"])
def test_scan_csv_row_estimate_with_header_only_file(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, force_async: str
) -> None:
    tmp_path.mkdir(exist_ok=True)

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", force_async)

    (tmp_path / "a.csv").write_text("a,b\n")
    (tmp_path / "b.csv").write_text("a,b\n1,2\n3,4\n5,6\n")

    # The header-only file adds 0 rows to the estimate of the other one.
    q = pl.scan_csv([tmp_path / "a.csv", tmp_path / "b.csv"], infer_schema_files=2)
    assert "ESTIMATED ROWS: 4" in q.explain()
    assert q.collect().height == 3


@pytest.mark.write_disk
@pytest.mark.parametrize("compression", ["zstd", "gzip"])
def test_scan_csv_progressive_infer_schema_cut_off_compressed_file(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, compression: CsvCompression
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # Cut off halfway, the file decompresses to less than inference first asks for. It
    # used to keep asking for more data forever.
    df = pl.DataFrame({"a": [1] * 50_000, "b": [2] * 50_000})
    df.lazy().sink_csv(file_path, compression=compression, check_extension=False)
    data = file_path.read_bytes()
    file_path.write_bytes(data[: len(data) // 2])

    with pytest.raises(OSError):
        pl.scan_csv(file_path).collect_schema()


@pytest.mark.write_disk
@pytest.mark.parametrize("compression", ["zstd", "gzip"])
@pytest.mark.parametrize("infer_schema_length", [0, 1, 100])
def test_scan_csv_progressive_infer_schema_magic_bytes_text(
    plmonkeypatch: PlMonkeyPatch,
    tmp_path: Path,
    compression: CsvCompression,
    infer_schema_length: int,
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # The decompressed text starts with zlib magic bytes ('x^').
    df = pl.DataFrame({"x^2": [1, 2, 3], "y": [-1.5, 2.5, 3.5]})
    df.lazy().sink_csv(file_path, compression=compression, check_extension=False)

    out = pl.scan_csv(file_path, infer_schema_length=infer_schema_length).collect()
    assert_frame_equal(out, df if infer_schema_length else df.cast(pl.String))


@pytest.mark.write_disk
@pytest.mark.parametrize(("skip_rows", "skip_lines"), [(2, 0), (0, 2)])
def test_scan_csv_progressive_infer_schema_long_skipped_rows(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, skip_rows: int, skip_lines: int
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # The first downloaded prefix holds fewer complete lines than are skipped.
    junk = ("x" * 50_000 + "\n") * 2
    file_path.write_text(junk + "a,b\n1,-1.5\n2,-2.5\n")

    out = pl.scan_csv(
        file_path, infer_schema_length=10, skip_rows=skip_rows, skip_lines=skip_lines
    ).collect()
    assert_frame_equal(out, pl.DataFrame({"a": [1, 2], "b": [-1.5, -2.5]}))


@pytest.mark.write_disk
def test_scan_csv_count_rows_async_with_schema(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "test.csv"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    df = pl.DataFrame({"a": range(10)})
    df.write_csv(file_path)

    schema = pl.Schema({"a": pl.Int64})
    out = pl.scan_csv(file_path, schema=schema).select(pl.len()).collect()
    assert out.item() == 10


def test_scan_csv_new_columns_resolves_at_ir_22334() -> None:
    q = pl.scan_csv("/non-existent", new_columns=["a", "b"])

    with pytest.raises(FileNotFoundError):
        q.collect()


def test_scan_csv_new_columns_28343() -> None:
    assert_frame_equal(
        pl.scan_csv(
            b"""\
0,0
1,2,3,4
""",
            has_header=False,
            new_columns=["x", "y", "z", "t"],
        ).collect(),
        pl.DataFrame({"x": [0, 1], "y": [0, 2], "z": [None, 3], "t": [None, 4]}),
    )


@pytest.mark.parametrize("lazy", [True, False])
def test_csv_new_columns_duplicate_names(lazy: bool) -> None:
    data = b"a,b\n1,2\n"

    def read() -> object:
        if lazy:
            return pl.scan_csv(data, new_columns=["x", "x"]).collect_schema()
        return pl.read_csv(data, new_columns=["x", "x"])

    with pytest.raises(pl.exceptions.DuplicateError, match="'x'"):
        read()


def test_scan_csv_with_column_names_duplicate_names() -> None:
    with pytest.raises(pl.exceptions.DuplicateError, match="'a'"):
        pl.scan_csv(
            b"A,a\n1,2\n", with_column_names=lambda cols: [c.lower() for c in cols]
        )


@pytest.mark.parametrize("lazy", [True, False])
def test_scan_csv_infer_schema_files(lazy: bool) -> None:
    def read(*a: Any, **kw: Any) -> pl.DataFrame:
        return pl.scan_csv(*a, **kw).collect() if lazy else pl.read_csv(*a, **kw)

    data = [b"a\n1", b"a\nA"]
    expect_df = pl.DataFrame({"a": ["1", "A"]})

    assert_frame_equal(read(data), expect_df)
    assert_frame_equal(read(data, infer_schema_files=2), expect_df)

    with pytest.raises(ComputeError, match="could not parse `A` as dtype `i64`"):
        read(data, infer_schema_files=1)

    with pytest.raises(ValueError, match="invalid zero value"):
        read("non-existent", infer_schema_files=0)

    # Check the default configuration
    assert_frame_equal(
        read(9 * [b"a\n1"] + [b"a\nA"]),
        pl.DataFrame(
            {"a": ["1", "1", "1", "1", "1", "1", "1", "1", "1", "A"]},
            height=10,
        ),
    )

    with pytest.raises(ComputeError, match="could not parse `A` as dtype `i64`"):
        read(10 * [b"a\n1"] + [b"a\nA"])


def test_scan_csv_with_schema_respects_schema_column_order_11723() -> None:
    buf = b"""\
a,b
A,B
"""

    assert_frame_equal(
        pl.scan_csv(
            buf,
            schema={"b": pl.String, "a": pl.String},
        ).collect(),
        pl.DataFrame({"b": "B", "a": "A"}),
    )

    with pytest.raises(
        SchemaError,
        match=r"Specify.*or pass `extra_columns='ignore'`",
    ):
        pl.scan_csv(buf, schema={"b": pl.String}).collect()

    with pytest.raises(SchemaError):
        pl.scan_csv(buf, schema={"x": pl.String, "y": pl.String}).collect()

    assert_frame_equal(
        pl.scan_csv(
            buf,
            schema={"b": pl.String},
            extra_columns="ignore",
        ).collect(),
        pl.DataFrame({"b": "B"}),
    )

    with pytest.raises(
        SchemaError,
        match=r"Remove.*or pass `missing_columns='insert'`",
    ):
        pl.scan_csv(
            buf,
            schema={
                "a": pl.String,
                "b": pl.String,
                "c": pl.Int64,
            },
        ).collect()

    assert_frame_equal(
        pl.scan_csv(
            buf,
            schema={
                "a": pl.String,
                "b": pl.String,
                "c": pl.Int64,
            },
            missing_columns="insert",
        ).collect(),
        pl.DataFrame({"a": "A", "b": "B", "c": pl.Series([None], dtype=pl.Int64)}),
    )

    schema = {"x": pl.String, "y": pl.String}
    assert_frame_equal(
        pl.scan_csv(buf, schema=schema, new_columns=[*schema]).collect(),
        pl.DataFrame({"x": "A", "y": "B"}),
    )

    assert_frame_equal(
        pl.scan_csv(buf, schema=schema, has_header=False, skip_rows=1).collect(),
        pl.DataFrame({"x": "A", "y": "B"}),
    )


def test_scan_csv_extra_columns_truncate_ragged_lines() -> None:
    with pytest.raises(ValueError):
        pl.scan_csv(b"", extra_columns="ignore", truncate_ragged_lines=False)


@pytest.mark.slow
@pytest.mark.parametrize("comment_prefix", [None, "#"])
def test_scan_csv_wide_rows_30114(comment_prefix: str | None) -> None:
    n_rows, n_cols = 50, 3000
    df = pl.DataFrame(
        {f"c{i}": pl.int_range(n_rows, eager=True) % 10 for i in range(n_cols)}
    )
    lf = pl.scan_csv(df.write_csv().encode(), comment_prefix=comment_prefix)

    assert_frame_equal(lf.collect(), df)
    assert_frame_equal(lf.select("c1", "c2999").collect(), df.select("c1", "c2999"))
    assert_frame_equal(lf.head(3).collect(), df.head(3))


@pytest.mark.slow
@pytest.mark.write_disk
def test_scan_csv_wide_rows_schema_inference_memory_30114(tmp_path: Path) -> None:
    # Schema inference used to take memory quadratic in the number of reads (~0.8 GB).
    path = tmp_path / "wide.csv"
    pl.DataFrame({"a": ["x" * 300_000] * 100}).write_csv(path)

    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            """\
import sys

import polars as pl

(_, path) = sys.argv

assert pl.read_csv(path).shape == (100, 1)
print("OK", end="")
""",
            str(path),
        ],
        env={**os.environ, "POLARS_OOMKILL_THRESHOLD_MB": "400"},
    )

    assert out == b"OK"


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("scan_kwargs", "query", "strategy"),
    [
        ({}, lambda lf: lf.head(5), "Progressive"),
        ({}, lambda lf: lf.with_row_index().head(5), "Progressive"),
        # Applied after the reader, which gets no slice.
        ({"comment_prefix": "#"}, lambda lf: lf.head(5), "Progressive"),
        # After the row count, ending before the end of the file.
        ({}, lambda lf: lf.slice(-150, 5), "Progressive"),
        # After the row count, reaching the end of the file.
        ({}, lambda lf: lf.tail(5), "Eager"),
        ({}, lambda lf: lf.slice(5), "Eager"),
        ({}, lambda lf: lf, "Eager"),
    ],
)
def test_scan_csv_fetch_strategy(
    scan_kwargs: dict[str, Any],
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    strategy: str,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    path = tmp_path / "a.csv"
    df = pl.DataFrame({"a": range(200)})
    df.write_csv(path)
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    capfd.readouterr()
    out = query(pl.scan_csv(path, **scan_kwargs)).collect()
    capture = capfd.readouterr().err

    assert_frame_equal(out, query(df.lazy()).collect())
    assert re.findall(r"fetch_strategy: (\w+)", capture) == [strategy]


def _bytes_requested(capture: str) -> int:
    return sum(
        int(m)
        for m in re.findall(r"^multi-scan.*total_bytes_requested=(\d+)", capture, re.M)
    )


@pytest.mark.write_disk
def test_scan_csv_head_reads_ahead_progressively_30352(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    chunk_size, prefetch_limit = 64 * 1024, 64
    read_ahead_window = chunk_size * prefetch_limit
    path = tmp_path / "a.csv"
    df = pl.select(a=pl.int_range(150_000), b=pl.lit("x" * 50))
    df.write_csv(path)
    assert path.stat().st_size > 2 * read_ahead_window
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")
    plmonkeypatch.setenv("POLARS_LOG_METRICS", "1")
    plmonkeypatch.setenv("POLARS_CSV_CHUNK_SIZE", str(chunk_size))
    plmonkeypatch.setenv("POLARS_CSV_CHUNK_PREFETCH_LIMIT", str(prefetch_limit))
    plmonkeypatch.setenv("POLARS_LOCAL_CHUNK_PREFETCH_LIMIT", str(prefetch_limit))

    capfd.readouterr()
    assert_frame_equal(pl.scan_csv(path).head(5).collect(), df.head(5))
    capture = capfd.readouterr().err

    # Main fetches about the whole window for 5 rows.
    assert _bytes_requested(capture) <= read_ahead_window // 2


@pytest.mark.write_disk
def test_scan_csv_lines_progressive_slices(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> None:
    # Chunks above the first read size. Size not a multiple of the chunk or of a KiB.
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")
    plmonkeypatch.setenv("POLARS_CSV_CHUNK_SIZE", str(1024 * 1024))
    plmonkeypatch.setenv("POLARS_NDJSON_CHUNK_SIZE", str(1024 * 1024))
    n = 150_001
    df = pl.select(a=pl.int_range(n), b=pl.int_range(n).cast(pl.String) + "_value")
    paths = [tmp_path / "1.csv", tmp_path / "2.csv"]
    for path in paths:
        df.write_csv(path)
    assert paths[0].stat().st_size > 2 * 1024 * 1024

    both = pl.concat([df, df])
    lines = paths[0].read_text().splitlines()
    for offset, length in [(0, 5), (0, 60_000), (100_000, 100_000), (2 * n - 7, 50)]:
        assert_frame_equal(
            pl.scan_csv(paths).slice(offset, length).collect(),
            both.slice(offset, length),
        )
        assert (
            pl.scan_lines(paths[0]).slice(offset, length).collect()["line"].to_list()
            == lines[offset : offset + length]
        )


# Debug only: release builds parse far more chunks before an early stop.
@pytest.mark.debug
@pytest.mark.write_disk
def test_scan_csv_local_read_ahead_cap(
    plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    chunk_size, n, scan_limit = 4 * 1024, 5_300, 64
    path = tmp_path / "a.csv"
    df = pl.select(a=pl.int_range(4 * n), b=pl.lit("x" * 50))
    df.write_csv(path)
    # 32 threads: a scan limit of 64 chunks, above the one per local file.
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")
    plmonkeypatch.setenv("POLARS_MAX_THREADS", "32")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    plmonkeypatch.setenv("POLARS_LOG_METRICS", "1")
    plmonkeypatch.setenv("POLARS_CSV_CHUNK_SIZE", str(chunk_size))
    scan_var, local_var = (
        "POLARS_CSV_CHUNK_PREFETCH_LIMIT",
        "POLARS_LOCAL_CHUNK_PREFETCH_LIMIT",
    )

    queries: dict[str, tuple[Callable[[pl.LazyFrame], pl.LazyFrame], pl.DataFrame]] = {
        # Past the cap, so the Progressive window reaches it.
        "progressive": (lambda lf: lf.head(n), df.head(n)),
        # Not pushed into the reader: Eager with an early stop.
        "eager": (lambda lf: lf.filter(pl.col("a") >= 0).head(5), df.head(5)),
    }
    requested: dict[tuple[str, str], int] = {}
    limits: dict[str, tuple[int, int]] = {}
    # The scan's limit does not lift the local one; the local variable does.
    for given, var in [("default", None), ("scan", scan_var), ("local", local_var)]:
        for v in [scan_var, local_var]:
            plmonkeypatch.delenv(v, raising=False)
        if var is not None:
            plmonkeypatch.setenv(var, str(scan_limit))
        for name, (query, expected) in queries.items():
            capfd.readouterr()
            out = query(pl.scan_csv(path)).collect(engine="streaming")
            capture = capfd.readouterr().err
            assert_frame_equal(out, expected)
            [(scan, local)] = re.findall(
                r"prefetch_limit: (\d+), local_prefetch_limit: (\d+)", capture
            )
            limits[given] = (int(scan), int(local))
            requested[given, name] = _bytes_requested(capture)

    local_limit = limits["default"][1]
    assert limits == {
        "default": (scan_limit, local_limit),
        "scan": (scan_limit, local_limit),
        "local": (scan_limit, scan_limit),
    }
    assert local_limit < scan_limit
    for name in queries:
        extra = requested["local", name] - requested["default", name]
        assert extra >= (scan_limit - local_limit) // 2 * chunk_size, name


@pytest.mark.write_disk
@pytest.mark.parametrize(
    ("threads", "compress", "limit"),
    [("32", False, None), ("16", True, None), ("16", False, "4")],
)
def test_scan_csv_multi_file_read_ahead(
    threads: str,
    compress: bool,
    limit: str | None,
    plmonkeypatch: PlMonkeyPatch,
    tmp_path: Path,
) -> None:
    # 32 files: every 4th of ~25-50 chunks, the others one chunk. At 32 threads all
    # readers start; at 16 they rotate over the files. A small scan byte limit makes
    # plain files wait for admission.
    dfs: list[pl.DataFrame] = []
    paths: list[Path] = []
    for i in range(32):
        n = 8_000 if i % 4 == 0 else 100
        start = 100_000 * i
        df = pl.select(a=pl.int_range(start, start + n), b=pl.int_range(n).hash(i))
        path = tmp_path / f"{i:02}.csv{'.gz' if compress else ''}"
        data = df.write_csv().encode()
        path.write_bytes(gzip.compress(data) if compress else data)
        dfs.append(df)
        paths.append(path)
    expected = pl.concat(dfs)
    chunk_size = 4 * 1024
    assert paths[0].stat().st_size > 16 * chunk_size
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")
    plmonkeypatch.setenv("POLARS_MAX_THREADS", threads)
    plmonkeypatch.setenv("POLARS_CSV_CHUNK_SIZE", str(chunk_size))
    plmonkeypatch.setenv("POLARS_MAX_CONCURRENT_SCAN_BYTES", str(512 * 1024))
    if limit is None:
        plmonkeypatch.delenv("POLARS_CSV_CHUNK_PREFETCH_LIMIT", raising=False)
    else:
        plmonkeypatch.setenv("POLARS_CSV_CHUNK_PREFETCH_LIMIT", limit)

    lf = pl.scan_csv(paths, schema=expected.schema)
    assert_frame_equal(lf.head(5).collect(), expected.head(5))
    assert_frame_equal(lf.collect(), expected)
    queries: list[Callable[[pl.LazyFrame], pl.LazyFrame]] = [
        lambda lf: lf.slice(7_950, 200),
        lambda lf: lf.tail(5),
        lambda lf: lf.with_row_index().filter(pl.col("a") % 997 == 0),
    ]
    for q in queries:
        assert_frame_equal(q(lf).collect(), q(expected.lazy()).collect())
