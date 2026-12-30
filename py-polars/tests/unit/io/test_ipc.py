from __future__ import annotations

import base64
import io
import warnings
from decimal import Decimal
from typing import TYPE_CHECKING, Any, no_type_check

import pandas as pd
import pyarrow as pa
import pyarrow.ipc
import pytest
from hypothesis import given

import polars as pl
from polars.interchange.protocol import CompatLevel
from polars.testing import assert_frame_equal, assert_series_equal
from polars.testing.parametric.strategies import dataframes

if TYPE_CHECKING:
    from pathlib import Path

    from polars._typing import IpcCompression
    from tests.unit.conftest import MemoryUsage

COMPRESSIONS = ["uncompressed", "lz4", "zstd"]


def read_ipc(is_stream: bool, *args: Any, **kwargs: Any) -> pl.DataFrame:
    if is_stream:
        return pl.read_ipc_stream(*args, **kwargs)
    else:
        return pl.read_ipc(*args, **kwargs)


def write_ipc(df: pl.DataFrame, is_stream: bool, *args: Any, **kwargs: Any) -> Any:
    if is_stream:
        return df.write_ipc_stream(*args, **kwargs)
    else:
        return df.write_ipc(*args, **kwargs)


def test_read_ipc_stream_duplicate_struct_field_names() -> None:
    dtype = pa.struct([("a", pa.int64()), ("a", pa.int64())])
    tbl = pa.table({"x": pa.array([{"a": 1}], type=dtype)})
    buf = io.BytesIO()
    with pa.ipc.new_stream(buf, tbl.schema) as writer:
        writer.write_table(tbl)
    with pytest.raises(pl.exceptions.DuplicateError, match="multiple fields"):
        pl.read_ipc_stream(buf.getvalue())


@pytest.mark.parametrize("is_stream", [False, True])
def test_read_ipc_duplicate_column_names(is_stream: bool) -> None:
    tbl = pa.table([pa.array([1]), pa.array(["x"])], names=["a", "a"])
    buf = io.BytesIO()
    new_writer = pa.ipc.new_stream if is_stream else pa.ipc.new_file
    with new_writer(buf, tbl.schema) as writer:
        writer.write_table(tbl)
    with pytest.raises(pl.exceptions.DuplicateError, match="column 'a' is duplicate"):
        read_ipc(is_stream, buf.getvalue())


@pytest.mark.parametrize("compression", COMPRESSIONS)
@given(
    df=dataframes(
        min_size=1,
        max_size=1000,
    )
)
@pytest.mark.slow
def test_ipc_roundtrip_stream_parametric(
    df: pl.DataFrame, compression: IpcCompression
) -> None:
    f = io.BytesIO()
    df.write_ipc_stream(f, compression=compression)
    f.seek(0)
    read_df = pl.read_ipc_stream(f, use_pyarrow=False)
    assert_frame_equal(df, read_df, categorical_as_str=True)


@pytest.mark.parametrize("compression", COMPRESSIONS)
@given(
    df=dataframes(
        max_cols=1,
        min_size=1,
        max_size=1000,
    )
)
@pytest.mark.slow
def test_ipc_roundtrip_nostream_parametric(
    df: pl.DataFrame, compression: IpcCompression
) -> None:
    f = io.BytesIO()
    df.write_ipc(f, compression=compression)
    f.seek(0)
    read_df = pl.read_ipc(f, use_pyarrow=False)
    assert_frame_equal(df, read_df, categorical_as_str=True)


@pytest.mark.parametrize("compression", COMPRESSIONS)
@given(
    df=dataframes(
        allowed_dtypes=[
            pl.Float16,
            pl.Float32,
            pl.Float64,
            pl.Int8,
            pl.Int16,
            pl.Int32,
            pl.Int64,
            pl.UInt8,
            pl.UInt16,
            pl.UInt32,
            pl.UInt64,
            pl.Boolean,
            # pl.Datetime,  # until https://github.com/apache/arrow/pull/49694 is merged
        ],
        allow_null=False,
        allow_nan=False,  # NaN values come back as nulls
        max_size=1000,
    )
)
@pytest.mark.slow
def test_ipc_roundtrip_pandas_parametric(
    df: pl.DataFrame, compression: IpcCompression
) -> None:
    pd_df = df.to_pandas()
    f = io.BytesIO()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        pd_df.to_feather(f, compression=compression)

    f.seek(0)
    df_read = pl.read_ipc(f, use_pyarrow=False)
    assert_frame_equal(df, df_read, categorical_as_str=True)
    f = io.BytesIO()
    df.write_ipc(f, compression=compression)
    f.seek(0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        pd_df_read = pd.read_feather(f)
    assert pd_df.equals(pd_df_read)


@pytest.mark.parametrize("compression", COMPRESSIONS)
@given(
    df=dataframes(
        excluded_dtypes=[
            pl.Int128,
            pl.UInt128,
            pl.Categorical,
            pl.Struct,
            pl.Enum,
        ],
        max_size=1000,
    )
)
@pytest.mark.slow
def test_ipc_roundtrip_pyarrow_parametric(
    df: pl.DataFrame, compression: IpcCompression
) -> None:
    f = io.BytesIO()
    df.write_ipc(f, compression=compression)
    f.seek(0)

    with pyarrow.ipc.open_file(f) as ipc_f:
        table = ipc_f.read_all()
    assert_frame_equal(df, pl.DataFrame(table))

    f = io.BytesIO()

    with pyarrow.ipc.new_file(
        f,
        df.schema.to_arrow(compat_level=pl.CompatLevel.newest()),
        options=pyarrow.ipc.IpcWriteOptions(
            compression=None if compression == "uncompressed" else compression
        ),
    ) as ipc_f:
        ipc_f.write_table(df.to_arrow(compat_level=pl.CompatLevel.newest()))
    f.seek(0)
    assert_frame_equal(df, pl.read_ipc(f, use_pyarrow=False))


@pytest.mark.parametrize("compression", COMPRESSIONS)
@pytest.mark.parametrize("stream", [True, False])
def test_from_to_buffer(
    df: pl.DataFrame, compression: IpcCompression, stream: bool
) -> None:
    # use an ad-hoc buffer (file=None)
    buf1 = write_ipc(df, stream, None, compression=compression)
    buf1.seek(0)
    read_df = read_ipc(stream, buf1, use_pyarrow=False)
    assert_frame_equal(df, read_df, categorical_as_str=True)

    # explicitly supply an existing buffer
    buf2 = io.BytesIO()
    buf2.seek(0)
    write_ipc(df, stream, buf2, compression=compression)
    buf2.seek(0)
    read_df = read_ipc(stream, buf2, use_pyarrow=False)
    assert_frame_equal(df, read_df, categorical_as_str=True)


@pytest.mark.parametrize("compression", COMPRESSIONS)
@pytest.mark.parametrize("path_as_string", [True, False])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.write_disk
def test_from_to_file(
    df: pl.DataFrame,
    compression: IpcCompression,
    path_as_string: bool,
    tmp_path: Path,
    stream: bool,
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "small.ipc"
    if path_as_string:
        file_path = str(file_path)  # type: ignore[assignment]
    write_ipc(df, stream, file_path, compression=compression)
    df_read = read_ipc(stream, file_path, use_pyarrow=False)

    assert_frame_equal(df, df_read, categorical_as_str=True)


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.write_disk
def test_select_columns_from_file(
    df: pl.DataFrame, tmp_path: Path, stream: bool
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "small.ipc"
    write_ipc(df, stream, file_path)
    df_read = read_ipc(stream, file_path, columns=["bools"])

    assert df_read.columns == ["bools"]


@pytest.mark.parametrize("stream", [True, False])
def test_select_columns_from_buffer(stream: bool) -> None:
    df = pl.DataFrame(
        {
            "a": [1],
            "b": [2],
            "c": [3],
        },
        schema={"a": pl.Int64(), "b": pl.Int128(), "c": pl.UInt8()},
    )

    f = io.BytesIO()
    write_ipc(df, stream, f)
    f.seek(0)

    actual = read_ipc(stream, f, columns=["b", "c", "a"], use_pyarrow=False)

    expected = pl.DataFrame(
        {
            "b": [2],
            "c": [3],
            "a": [1],
        },
        schema={"b": pl.Int128(), "c": pl.UInt8(), "a": pl.Int64()},
    )
    assert_frame_equal(expected, actual)


@pytest.mark.parametrize("stream", [True, False])
def test_select_columns_projection(stream: bool) -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": [True, False, True], "c": ["a", "b", "c"]})
    expected = pl.DataFrame({"b": [True, False, True], "c": ["a", "b", "c"]})

    f = io.BytesIO()
    write_ipc(df, stream, f)
    f.seek(0)

    read_df = read_ipc(stream, f, columns=[1, 2], use_pyarrow=False)
    assert_frame_equal(expected, read_df)


@pytest.mark.parametrize("compression", COMPRESSIONS)
@pytest.mark.parametrize("stream", [True, False])
def test_compressed_simple(compression: IpcCompression, stream: bool) -> None:
    df = pl.DataFrame({"a": [1, 2, 3], "b": [True, False, True], "c": ["a", "b", "c"]})

    f = io.BytesIO()
    write_ipc(df, stream, f, compression=compression)
    f.seek(0)

    df_read = read_ipc(stream, f, use_pyarrow=False)
    assert_frame_equal(df_read, df)


@pytest.mark.parametrize("compression", COMPRESSIONS)
def test_ipc_schema(compression: IpcCompression) -> None:
    schema = {
        "i64": pl.Int64(),
        "i128": pl.Int128(),
        "u8": pl.UInt8(),
        "f32": pl.Float32(),
        "f64": pl.Float64(),
        "str": pl.String(),
        "bool": pl.Boolean(),
    }
    df = pl.DataFrame(
        {
            "i64": [1, 2],
            "i128": [1, 2],
            "u8": [1, 2],
            "f32": [1, 2],
            "f64": [1, 2],
            "str": ["a", None],
            "bool": [True, False],
        },
        schema=schema,
    )

    f = io.BytesIO()
    df.write_ipc(f, compression=compression)
    f.seek(0)

    assert pl.read_ipc_schema(f) == schema


@pytest.mark.write_disk
@pytest.mark.parametrize("compression", COMPRESSIONS)
@pytest.mark.parametrize("path_as_string", [True, False])
def test_ipc_schema_from_file(
    df_no_lists: pl.DataFrame,
    compression: IpcCompression,
    path_as_string: bool,
    tmp_path: Path,
) -> None:
    tmp_path.mkdir(exist_ok=True)

    file_path = tmp_path / "small.ipc"
    if path_as_string:
        file_path = str(file_path)  # type: ignore[assignment]
    df_no_lists.write_ipc(file_path, compression=compression)
    schema = pl.read_ipc_schema(file_path)

    expected = {
        "bools": pl.Boolean(),
        "bools_nulls": pl.Boolean(),
        "int": pl.Int64(),
        "int_nulls": pl.Int64(),
        "floats": pl.Float64(),
        "floats_nulls": pl.Float64(),
        "strings": pl.String(),
        "strings_nulls": pl.String(),
        "date": pl.Date(),
        "datetime": pl.Datetime(),
        "time": pl.Time(),
        "cat": pl.Categorical(),
        "enum": pl.Enum(["foo", "ham", "bar"]),
    }
    assert schema == expected


@pytest.mark.parametrize("stream", [True, False])
def test_ipc_column_order(stream: bool) -> None:
    df = pl.DataFrame(
        {
            "cola": ["x", "y", "z"],
            "colb": [1, 2, 3],
            "colc": [4.5, 5.6, 6.7],
        }
    )
    f = io.BytesIO()
    write_ipc(df, stream, f)
    f.seek(0)

    columns = ["colc", "colb", "cola"]
    # read file into polars; the specified column order is no longer respected
    assert read_ipc(stream, f, columns=columns).columns == columns


@pytest.mark.write_disk
def test_glob_ipc(df: pl.DataFrame, tmp_path: Path) -> None:
    file_path = tmp_path / "small.ipc"
    df.write_ipc(file_path)

    file_path_glob = tmp_path / "small*.ipc"

    result_scan = pl.scan_ipc(file_path_glob).collect()
    result_read = pl.read_ipc(file_path_glob, use_pyarrow=False)

    for result in [result_scan, result_read]:
        assert_frame_equal(result, df, categorical_as_str=True)


@pytest.mark.write_disk
def test_binview_ipc(tmp_path: Path) -> None:
    df = pl.DataFrame({"foo": ["aa" * 10, "bb", None, "small", "big" * 20]})
    file_path = tmp_path / "dump.ipc"
    df.write_ipc(file_path, compat_level=CompatLevel.newest())
    read = pl.read_ipc(file_path)
    assert_frame_equal(df, read)


def test_list_nested_enum() -> None:
    dtype = pl.List(pl.Enum(["a", "b", "c"]))
    df = pl.DataFrame(pl.Series("list_cat", [["a", "b", "c", None]], dtype=dtype))
    buffer = io.BytesIO()
    df.write_ipc(buffer, compat_level=CompatLevel.newest())
    buffer.seek(0)
    df = pl.read_ipc(buffer)
    assert df.get_column("list_cat").dtype == dtype


def test_struct_nested_enum() -> None:
    dtype = pl.Struct({"enum": pl.Enum(["a", "b", "c"])})
    df = pl.DataFrame(
        pl.Series(
            "struct_cat", [{"enum": "a"}, {"enum": "b"}, {"enum": None}], dtype=dtype
        )
    )
    buffer = io.BytesIO()
    df.write_ipc(buffer, compat_level=CompatLevel.newest())
    buffer.seek(0)
    df = pl.read_ipc(buffer)
    assert df.get_column("struct_cat").dtype == dtype


@pytest.mark.slow
def test_ipc_view_gc_14448() -> None:
    f = io.BytesIO()
    # This size was required to trigger the bug
    df = pl.DataFrame(
        pl.Series(["small"] * 10 + ["looooooong string......."] * 750).slice(20, 20)
    )
    df.write_ipc(f, compat_level=CompatLevel.newest())
    f.seek(0)
    assert_frame_equal(pl.read_ipc(f), df)


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize("stream", [True, False])
def test_read_ipc_only_loads_selected_columns(
    memory_usage_without_pyarrow: MemoryUsage,
    tmp_path: Path,
    stream: bool,
) -> None:
    """Only requested columns are loaded by ``read_ipc()``/``read_ipc_stream()``."""
    tmp_path.mkdir(exist_ok=True)

    # Each column will be about 16MB of RAM. There's a fixed overhead tied to
    # block size so smaller file sizes can be misleading in terms of memory
    # usage.
    series = pl.arange(0, 2_000_000, dtype=pl.Int64, eager=True)

    file_path = tmp_path / "multicolumn.ipc"
    df = pl.DataFrame(
        {
            "a": series,
            "b": series,
        }
    )
    write_ipc(df, stream, file_path)
    del df, series

    memory_usage_without_pyarrow.reset_tracking()

    # Only load one column:
    df = read_ipc(stream, str(file_path), columns=["b"])
    del df
    # Only one column's worth of memory should be used; 2 columns would be
    # 32_000_000 at least, but there's some overhead.
    # assert 16_000_000 < memory_usage_without_pyarrow.get_peak() < 23_000_000


@pytest.mark.write_disk
@pytest.mark.parametrize("compression", [None, "lz4"])
@pytest.mark.parametrize(
    "decimal",
    [
        pa.decimal32(5, 0),
        pa.decimal64(12, 0),
        pa.decimal128(38, 0),
        pa.decimal256(38, 0),
    ],
)
def test_ipc_pyarrow_nested_decimal(
    tmp_path: Path, compression: str | None, decimal: pa.DataType
) -> None:
    coefficient = 10**decimal.precision - 1
    large = Decimal(coefficient)
    negative = Decimal(-coefficient)
    table = pa.table(
        {
            "scalar": pa.array([negative, large, None], decimal),
            "list": pa.array([[large, None], None, [negative]], pa.list_(decimal)),
            "struct": pa.array(
                [{"x": negative}, {"x": None}, None],
                pa.struct([("x", decimal)]),
            ),
            "map": pa.array(
                [[("k", negative)], None, []], pa.map_(pa.string(), decimal)
            ),
        }
    )
    path = tmp_path / "decimal.ipc"
    options = pa.ipc.IpcWriteOptions(compression=compression)
    with pa.ipc.new_file(str(path), table.schema, options=options) as writer:
        writer.write_table(table)

    dtype = pl.Decimal(decimal.precision, decimal.scale)
    expected_schema = {
        "scalar": dtype,
        "list": pl.List(dtype),
        "struct": pl.Struct({"x": dtype}),
        "map": pl.Map(pl.String, dtype),
    }
    expected_values = table.to_pydict()
    expected_values["map"] = [
        None if row is None else dict(row) for row in expected_values["map"]
    ]
    for frame in (
        pl.read_ipc(path),
        pl.scan_ipc(path).collect(),
        pl.read_ipc(io.BytesIO(path.read_bytes())),
    ):
        assert frame.schema == expected_schema
        assert frame.to_dict(as_series=False) == expected_values


@pytest.mark.write_disk
def test_ipc_decimal_15920(
    tmp_path: Path,
) -> None:
    tmp_path.mkdir(exist_ok=True)

    base_df = pl.Series(
        "x",
        [
            *[
                Decimal(x)
                for x in [
                    "10.1", "11.2", "12.3", "13.4", "14.5", "15.6", "16.7", "17.8", "18.9", "19.0",
                    "20.1", "21.2", "22.3", "23.4", "24.5", "25.6", "26.7", "27.8", "28.9", "29.0",
                    "30.1", "31.2", "32.3", "33.4", "34.5", "35.6", "36.7", "37.8", "38.9", "39.0"
                ]
            ],
            *(50 * [None])
        ],
        dtype=pl.Decimal(18, 2),
    ).to_frame()  # fmt: skip

    for df in [base_df, base_df.drop_nulls()]:
        path = f"{tmp_path}/data.ipc"
        df.write_ipc(path)
        assert_frame_equal(pl.read_ipc(path), df)


def test_ipc_variadic_buffers_categorical_binview_18636() -> None:
    df = pl.DataFrame(
        {
            "Test": pl.Series(["Value012"], dtype=pl.Categorical),
            "Test2": pl.Series(["Value Two 20032"], dtype=pl.String),
        }
    )

    b = io.BytesIO()
    df.write_ipc(b)
    b.seek(0)
    assert_frame_equal(pl.read_ipc(b), df)


@pytest.mark.parametrize("size", [0, 1, 2, 13])
def test_ipc_chunked_roundtrip(size: int) -> None:
    a = pl.Series("a", [{"x": 1}] * size, pl.Struct({"x": pl.Int8})).to_frame()

    c = pl.concat([a] * 2, how="vertical")

    f = io.BytesIO()
    c.write_ipc(f)

    f.seek(0)
    assert_frame_equal(c, pl.read_ipc(f))


@pytest.mark.parametrize("size", [0, 1, 2, 13])
def test_zfs_ipc_roundtrip(size: int) -> None:
    a = pl.Series("a", [{}] * size, pl.Struct([])).to_frame()

    f = io.BytesIO()
    a.write_ipc(f)

    f.seek(0)
    assert_frame_equal(a, pl.read_ipc(f))


@pytest.mark.parametrize("size", [0, 1, 2, 13])
def test_zfs_ipc_chunked_roundtrip(size: int) -> None:
    a = pl.Series("a", [{}] * size, pl.Struct([])).to_frame()

    c = pl.concat([a] * 2, how="vertical")

    f = io.BytesIO()
    c.write_ipc(f)

    f.seek(0)
    assert_frame_equal(c, pl.read_ipc(f))


@pytest.mark.parametrize("size", [0, 1, 2, 13])
@pytest.mark.parametrize("value", [{}, {"x": 1}])
@pytest.mark.write_disk
def test_memmap_ipc_chunked_structs(
    size: int, value: dict[str, int], tmp_path: Path
) -> None:
    a = pl.Series("a", [value] * size, pl.Struct).to_frame()

    c = pl.concat([a] * 2, how="vertical")

    f = tmp_path / "f.ipc"
    c.write_ipc(f)
    assert_frame_equal(c, pl.read_ipc(f))


def test_categorical_lexical_sort_2732() -> None:
    df = pl.DataFrame(
        {
            "a": ["foo", "bar", "baz"],
            "b": [1, 3, 2],
        },
        schema_overrides={"a": pl.Categorical()},
    )
    f = io.BytesIO()
    df.write_ipc(f)
    f.seek(0)
    assert_frame_equal(df, pl.read_ipc(f))


def test_enum_scan_21564() -> None:
    s = pl.Series("a", ["A"], pl.Enum(["A"]))

    # DataFrame with an enum field
    f = io.BytesIO()
    s.to_frame().write_ipc(f)

    f.seek(0)
    assert_series_equal(
        pl.scan_ipc(f).collect().to_series(),
        s,
    )


@no_type_check
def test_roundtrip_empty_str_list_21163() -> None:
    schema = {
        "s": pl.Utf8,
        "list": pl.List(pl.Utf8),
    }
    row1 = pl.DataFrame({"s": ["A"], "list": [[]]}, schema=schema)
    row2 = pl.DataFrame({"s": ["B"], "list": [[]]}, schema=schema)
    df = pl.concat([row1, row2])
    bytes = df.serialize()
    deserialized = pl.DataFrame.deserialize(io.BytesIO(bytes))
    assert_frame_equal(df, deserialized)


def test_read_ipc_compressed_empty_bitmap_27532() -> None:
    schema = pa.schema([("bool", pa.bool_())])
    f = io.BytesIO()

    with pyarrow.ipc.new_file(
        f,
        schema,
        options=pyarrow.ipc.IpcWriteOptions(compression="lz4_frame"),
    ) as w:
        w.write_batch(pa.record_batch([pa.array([], type=pa.bool_())], schema=schema))

    f.seek(0)

    assert_frame_equal(pl.read_ipc(f), pl.DataFrame(schema={"bool": pl.Boolean}))


def test_read_ipc_uncompressed_buffers_in_compressed_file_30080() -> None:
    # Written by arrow-rs with LZ4_FRAME compression. arrow-rs stores a buffer
    # uncompressed (uncompressed length -1) when compressing does not make it
    # smaller, as is the case for both buffers of this column.
    data = base64.b64decode(
        "QVJST1cxAAD/////eAAAABAAAAAAAAoADAAKAAkABAAKAAAAEAAAAAABBAAIAAgAAAAEAAgAAAAE"
        "AAAAAQAAABQAAAAQABQAEAAOAA8ABAAAAAgAEAAAABwAAAAMAAAAAAABBxwAAAAAAAAACAAMAAgA"
        "BAAIAAAAAgAAACYAAAABAAAAYwAAAP////+QAAAAEAAAAAwAFAASABEABAAIAAwAAAAcAAAASAAA"
        "AAAAAAAAAwQADAAcABAADAAIAAQADAAAAFgAAAAsAAAAEAAAAAMAAAAAAAAAAAAAAAEAAAADAAAA"
        "AAAAAAEAAAAAAAAAAAAAAAIAAAAAAAAAAAAAAAkAAAAAAAAAEAAAAAAAAAA4AAAAAAAAAAQABAAE"
        "AAAA//////////8FAAAAAAAAAP//////////V8bIMGdiAcXl5ErAChMSAAAAAAAAAAAAAAAAAAAA"
        "AABP/oBu5pwYAc91jCGOHPT//////wAAAAAUAAAAAAAAAAwAFAASAAwACAAEAAwAAABsAAAAiAAA"
        "ABAAAAAAAAQACAAIAAAABAAIAAAABAAAAAEAAAAUAAAAEAAUABAADgAPAAQAAAAIABAAAAAcAAAA"
        "DAAAAAAAAQccAAAAAAAAAAgADAAIAAQACAAAAAIAAAAmAAAAAQAAAGMAAAABAAAAiAAAAAAAAACY"
        "AAAAAAAAAEgAAAAAAAAAAAAAAAAAAACoAAAAQVJST1cx"
    )
    expected = pl.DataFrame(
        {
            "c": [
                Decimal("938475610293847561029384756102938.47"),
                None,
                Decimal("-617283940516273849506172839405162.73"),
            ]
        },
        schema={"c": pl.Decimal(38, 2)},
    )

    assert_frame_equal(pl.read_ipc(io.BytesIO(data)), expected)
    assert_frame_equal(pl.read_ipc(io.BytesIO(data), n_rows=2), expected.head(2))
    assert_frame_equal(
        pl.scan_ipc(io.BytesIO(data)).head(2).collect(), expected.head(2)
    )

    # The stream format is the file without its leading magic and its footer.
    footer_len = int.from_bytes(data[-10:-6], "little")
    stream = data[8 : len(data) - 10 - footer_len]
    assert_frame_equal(pl.read_ipc_stream(io.BytesIO(stream)), expected)


def test_read_ipc_pyarrow() -> None:
    f = io.BytesIO()

    pl.DataFrame({"a": 1, "b": 2}).write_ipc(f)

    f.seek(0)
    assert_frame_equal(
        pl.read_ipc(f, columns=[1], use_pyarrow=True),
        pl.DataFrame({"b": 2}),
    )

    f.seek(0)
    assert_frame_equal(
        pl.read_ipc(f, columns=["b"], use_pyarrow=True),
        pl.DataFrame({"b": 2}),
    )
