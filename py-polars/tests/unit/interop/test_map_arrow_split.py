"""Exporting Map columns whose entries overflow the i32 offsets of an Arrow MAP."""

from __future__ import annotations

import ctypes
import io
from itertools import accumulate
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.compute as pc
import pytest

import polars as pl
from polars.exceptions import InvalidOperationError

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

# One xdist worker, so that only one copy of the ~1 GB `df` fixture is alive.
pytestmark = [pytest.mark.slow, pytest.mark.xdist_group("map_arrow_split")]

MAX_ENTRIES = 2**31 - 1
ROW = 1 << 29


def zeroed_bools(n: int) -> pa.Array:
    return pa.Array.from_buffers(
        pa.bool_(), n, [None, pa.py_buffer(bytearray((n + 7) // 8))]
    )


def map_chunk(row_lens: Sequence[int], keys: pa.Array | None = None) -> pa.MapArray:
    # Arrow import keeps duplicate keys, so all-false keys are a cheap stand-in for
    # real ones.
    offsets = [0, *accumulate(row_lens)]
    n = offsets[-1]
    keys = zeroed_bools(n) if keys is None else keys
    return pa.MapArray.from_arrays(pa.array(offsets, pa.int32()), keys, pa.nulls(n))


def batch_rows(table: pa.Table) -> list[int]:
    return [batch.num_rows for batch in table.to_batches()]


def map_entries(table: pa.Table, name: str) -> list[int]:
    return [len(batch.column(name).keys) for batch in table.to_batches()]


@pytest.fixture(scope="module")
def df() -> pl.DataFrame:
    """Six rows of 2^29 entries: 3 * 2^30 in total, but every 3 rows fit."""
    chunk = map_chunk([ROW, ROW])
    table = pa.table(
        {
            "m": pa.chunked_array([chunk, chunk, chunk]),
            "i": pa.chunked_array([[0, 1], [2, 3], [4, 5]]),
        }
    )
    out = pl.from_arrow(table)
    assert isinstance(out, pl.DataFrame)
    return out.rechunk()


def test_to_arrow_splits_an_oversized_map_chunk(df: pl.DataFrame) -> None:
    assert df.n_chunks("all") == [1, 1]

    table = df.to_arrow()

    assert batch_rows(table) == [3, 3]
    assert map_entries(table, "m") == [3 * ROW, 3 * ROW]
    assert table.column("i").to_pylist() == [0, 1, 2, 3, 4, 5]


def test_to_arrow_splits_a_slice_by_its_own_entries(df: pl.DataFrame) -> None:
    table = df.slice(1, 4).to_arrow()

    assert batch_rows(table) == [3, 1]
    assert table.column("i").to_pylist() == [1, 2, 3, 4]


def test_arrow_c_streams_split_an_oversized_map_chunk(df: pl.DataFrame) -> None:
    assert batch_rows(pa.table(df)) == [3, 3]

    reader = pa.RecordBatchReader.from_stream(df.lazy().collect_batches())
    assert [batch.num_rows for batch in reader] == [3, 3]


@pytest.mark.skipif(
    int(pa.__version__.split(".")[0]) < 16,
    reason="pa.chunked_array reads the Arrow C stream from pyarrow 16",
)
def test_series_arrow_c_stream_splits_an_oversized_map_chunk(
    df: pl.DataFrame,
) -> None:
    arr = pa.chunked_array(df["m"])

    assert [len(chunk) for chunk in arr.chunks] == [3, 3]


class ArrowArray(ctypes.Structure):
    """The C data interface's `ArrowArray`."""


ArrowArray._fields_ = [
    *((name, ctypes.c_int64) for name in ["length", "null_count", "offset"]),
    *((name, ctypes.c_int64) for name in ["n_buffers", "n_children"]),
    *((name, ctypes.c_void_p) for name in ["buffers", "children", "dictionary"]),
    ("release", ctypes.CFUNCTYPE(None, ctypes.POINTER(ArrowArray))),
    ("private_data", ctypes.c_void_p),
]


class ArrowArrayStream(ctypes.Structure):
    """The C stream interface's `ArrowArrayStream`."""


ArrowArrayStream._fields_ = [
    ("get_schema", ctypes.c_void_p),
    (
        "get_next",
        ctypes.CFUNCTYPE(
            ctypes.c_int,
            ctypes.POINTER(ArrowArrayStream),
            ctypes.POINTER(ArrowArray),
        ),
    ),
    (
        "get_last_error",
        ctypes.CFUNCTYPE(ctypes.c_char_p, ctypes.POINTER(ArrowArrayStream)),
    ),
    ("release", ctypes.c_void_p),
    ("private_data", ctypes.c_void_p),
]


def test_series_arrow_c_stream_yields_the_pieces_before_a_failing_one(
    df: pl.DataFrame,
) -> None:
    # Rows of 1 and 5 maps: the first fits, the second overflows on its own.
    m = df["m"]
    s = pl.concat([m.head(1).implode(), m.tail(5).implode()], rechunk=True)
    assert s.n_chunks() == 1

    # pyarrow reads a stream of non-struct arrays only as a whole.
    capsule = s.__arrow_c_stream__()
    get_pointer = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(
        ("PyCapsule_GetPointer", ctypes.pythonapi)
    )
    stream = ctypes.cast(
        get_pointer(capsule, b"arrow_array_stream"), ctypes.POINTER(ArrowArrayStream)
    )
    array = ArrowArray()

    assert stream.contents.get_next(stream, ctypes.byref(array)) == 0
    assert array.length == 1
    array.release(ctypes.byref(array))

    assert stream.contents.get_next(stream, ctypes.byref(array)) != 0
    error = stream.contents.get_last_error(stream)
    assert b"2684354560 map entries overflow" in error


def test_series_to_arrow_raises_for_an_oversized_map(df: pl.DataFrame) -> None:
    # `Series.to_arrow` returns a single array, see #30780.
    with pytest.raises(InvalidOperationError, match="overflow the i32 offsets"):
        df["m"].to_arrow()


@pytest.mark.parametrize(
    "expr",
    [
        pl.struct("m"),
        pl.concat_list("m"),
        pl.col("m").reshape((-1, 1)),
    ],
)
def test_nested_maps_are_split_on_their_entries(
    df: pl.DataFrame, expr: pl.Expr
) -> None:
    table = df.select(expr.alias("n"), "i").to_arrow()

    assert batch_rows(table) == [3, 3]
    assert table.column("i").to_pylist() == [0, 1, 2, 3, 4, 5]


def test_a_map_of_maps_is_split_on_the_inner_entries(df: pl.DataFrame) -> None:
    inner = df["m"].to_frame().slice(0, 2).to_arrow().column("m").chunk(0)
    outer = pa.MapArray.from_arrays(
        pa.array([0, 1, 2], pa.int32()), zeroed_bools(2), inner
    )
    nested = pl.from_arrow(pa.chunked_array([outer, outer, outer])).rechunk()
    assert isinstance(nested, pl.Series)

    assert batch_rows(nested.to_frame().to_arrow()) == [3, 3]


def test_two_map_columns_are_cut_at_the_same_rows(df: pl.DataFrame) -> None:
    # Alone, `m` cuts after row 3 and `b` after row 2; together they need [2, 3, 1].
    b = pl.from_arrow(
        pa.chunked_array([map_chunk([MAX_ENTRIES // 2] * 2), map_chunk([2] * 4)])
    )
    assert isinstance(b, pl.Series)
    two = df.with_columns(b=b.rechunk())

    table = two.to_arrow()

    assert batch_rows(table) == [2, 3, 1]
    assert all(n <= MAX_ENTRIES for n in map_entries(table, "m"))
    assert all(n <= MAX_ENTRIES for n in map_entries(table, "b"))


def test_a_single_row_with_too_many_map_entries_raises(df: pl.DataFrame) -> None:
    with pytest.raises(InvalidOperationError, match="3221225472 map entries overflow"):
        df.select(pl.col("m").implode()).to_arrow()


def test_write_ipc_stream_splits_an_oversized_map_chunk(df: pl.DataFrame) -> None:
    f = io.BytesIO()
    df.write_ipc_stream(f)
    f.seek(0)
    table = pa.ipc.open_stream(f).read_all()

    assert batch_rows(table) == [3, 3]
    assert table.column("i").to_pylist() == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    "write",
    [
        lambda df, f: df.write_ipc(f, compression="zstd"),
        lambda df, f: df.lazy().sink_ipc(f, compression="zstd"),
    ],
    ids=["write_ipc", "sink_ipc"],
)
def test_ipc_file_writers_split_an_oversized_map_chunk(
    df: pl.DataFrame, write: Callable[[pl.DataFrame, io.BytesIO], object]
) -> None:
    f = io.BytesIO()
    write(df, f)
    f.seek(0)
    table = pa.ipc.open_file(f).read_all()

    assert batch_rows(table) == [3, 3]
    assert table.column("i").to_pylist() == [0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    "write",
    [
        lambda df, f: df.write_ipc(f),
        lambda df, f: df.lazy().sink_ipc(f),
    ],
    ids=["write_ipc", "sink_ipc"],
)
def test_ipc_file_writers_split_a_struct_of_a_map_and_a_categorical(
    df: pl.DataFrame, write: Callable[[pl.DataFrame, io.BytesIO], object]
) -> None:
    c = pl.Series(["x"] * 3 + ["y"] * 3, dtype=pl.Categorical)
    out = df.select(n=pl.struct("m", c=c))

    f = io.BytesIO()
    write(out, f)
    f.seek(0)
    table = pa.ipc.open_file(f).read_all()

    assert batch_rows(table) == [3, 3]
    n_c = [batch["n"].field("c").to_pylist() for batch in table.to_batches()]
    assert n_c == [["x"] * 3, ["y"] * 3]


def test_sink_ipc_exports_a_one_row_piece(df: pl.DataFrame) -> None:
    # Reading the last row of `l` as a value would build a Series of 2^32 nulls,
    # which overflows the index type of the 32-bit runtime.
    n = 2**32
    offsets = pa.array([0, 0, 0, 0, n], pa.int64())
    lists = pl.Series(pa.LargeListArray.from_arrays(offsets, pa.nulls(n)))
    four = df.slice(1, 4).with_columns(l=lists)

    f = io.BytesIO()
    four.lazy().sink_ipc(f)
    f.seek(0)
    table = pa.ipc.open_file(f).read_all()

    assert batch_rows(table) == [3, 1]
    assert pc.list_value_length(table.column("l")).to_pylist() == [0, 0, 0, n]


def test_sink_ipc_exports_a_normalized_one_row_piece() -> None:
    # Two rows of 2^30 map entries under the first, null Array row: that row is cut
    # off on its own and has its nulls pushed down. Reading it as a value would
    # also build a Series of the 2^32 nulls in `l`, which overflows the index type
    # of the 32-bit runtime.
    half = 1 << 30
    chunks = [map_chunk([half]), map_chunk([half]), map_chunk([1]), map_chunk([1])]
    maps = pl.Series("m", pa.chunked_array(chunks)).rechunk().reshape((2, 2))
    a = pl.select(pl.when(pl.Series([False, True])).then(maps)).to_series()
    n = 2**32
    offsets = pa.array([0, n, n], pa.int64())
    lists = pl.Series("l", pa.LargeListArray.from_arrays(offsets, pa.nulls(n)))
    df = pl.DataFrame({"a": a, "l": lists}).select(s=pl.struct("a", "l"))

    f = io.BytesIO()
    df.lazy().sink_ipc(f)
    f.seek(0)
    table = pa.ipc.open_file(f).read_all()

    assert batch_rows(table) == [1, 1]
    s = table.column("s")
    assert s.combine_chunks().field("a").is_null().to_pylist() == [True, False]
    lengths = pc.list_value_length(s.combine_chunks().field("l"))
    assert lengths.to_pylist() == [n, 0]


def test_sink_ipc_splits_a_map_column_with_several_chunks() -> None:
    chunk = map_chunk([ROW, ROW])
    table = pa.table({"m": pa.chunked_array([chunk, chunk, chunk])})
    df = pl.from_arrow(table)
    assert isinstance(df, pl.DataFrame)
    assert df.n_chunks() == 3

    f = io.BytesIO()
    df.lazy().sink_ipc(f)
    f.seek(0)

    entries = map_entries(pa.ipc.open_file(f).read_all(), "m")
    assert sum(entries) == 6 * ROW
    assert all(n <= MAX_ENTRIES for n in entries)


def test_serialize_splits_an_oversized_map_chunk(df: pl.DataFrame) -> None:
    out = pl.DataFrame.deserialize(io.BytesIO(df.serialize()))

    assert out.shape == (6, 2)
    assert out["i"].to_list() == [0, 1, 2, 3, 4, 5]


def test_to_arrow_splits_a_later_chunk_beside_a_scalar(df: pl.DataFrame) -> None:
    out = pl.concat([df.head(1), df], rechunk=False).with_columns(c=pl.lit(7))

    table = out.to_arrow()

    assert batch_rows(table) == [1, 3, 3]
    assert table.column("i").to_pylist() == [0, 0, 1, 2, 3, 4, 5]
    assert table.column("c").to_pylist() == [7] * 7


def test_entries_under_null_map_rows_export() -> None:
    def outer(inner_lens: list[int], *, valid: bool) -> pa.MapArray:
        offsets = pa.array([0, len(inner_lens)], pa.int32())
        keys = zeroed_bools(len(inner_lens))
        mask = pa.array([not valid])
        return pa.MapArray.from_arrays(offsets, keys, map_chunk(inner_lens), mask=mask)

    # The null rows own 3 * 2^30 inner entries, which export drops. Their spans
    # still count toward the cuts, which may then cut more than needed.
    chunks = [outer([ROW], valid=True)] + [outer([ROW, ROW], valid=False)] * 3
    s = pl.from_arrow(pa.chunked_array(chunks))
    assert isinstance(s, pl.Series)

    table = s.rechunk().to_frame().to_arrow()

    assert table.num_rows == 4
    assert table.column(0).null_count == 3
    assert len(table.column(0).chunk(0).keys) == 1


def test_plugin_export_splits_an_oversized_map_chunk(df: pl.DataFrame) -> None:
    s = df["m"]
    assert s.n_chunks() == 1
    # `SeriesExport`: five pointer-sized fields.
    export = ctypes.create_string_buffer(5 * ctypes.sizeof(ctypes.c_void_p))

    s._s._export(ctypes.addressof(export))
    out = pl.Series._import(ctypes.addressof(export))

    assert out.n_chunks() == 2
    assert out.len() == 6
    assert out.dtype == s.dtype


def test_export_arrow_to_c_raises_for_an_oversized_map(df: pl.DataFrame) -> None:
    # `ArrowArray` and `ArrowSchema` are 80 and 72 bytes on 64-bit platforms.
    array = ctypes.create_string_buffer(80)
    schema = ctypes.create_string_buffer(72)

    with pytest.raises(InvalidOperationError, match="overflow"):
        df["m"]._export_arrow_to_c(ctypes.addressof(array), ctypes.addressof(schema))


def test_to_pandas_batches_share_one_schema(df: pl.DataFrame) -> None:
    # Pandas conversion of the map itself would materialize 3 * 2^30 Python objects.
    with_cat = df.with_columns(c=pl.lit("x", pl.Categorical))

    batches = with_cat._df.to_pandas()

    assert len(batches) == 2
    assert batches[0].schema == batches[1].schema
    assert pa.Table.from_batches(batches).num_rows == 6


def test_split_batches_share_the_dictionary_of_a_categorical_column(
    df: pl.DataFrame,
) -> None:
    out = df.with_columns(
        c=pl.Series(["a"] * 3 + ["b"] * 3, dtype=pl.Categorical),
        n=pl.struct("m", c=pl.Series(["x"] * 3 + ["y"] * 3, dtype=pl.Categorical)),
    )

    table = out.to_arrow()

    assert batch_rows(table) == [3, 3]
    batches = table.to_batches()
    # `c` is converted once for the chunk and sliced, so its pieces share one
    # dictionary.
    assert batches[0]["c"].dictionary == batches[1]["c"].dictionary
    assert table.column("c").to_pylist() == ["a"] * 3 + ["b"] * 3
    # The Categorical beside the Map in `n` is converted per piece, with a
    # dictionary each.
    table.validate()
    n_c = [batch["n"].field("c").to_pylist() for batch in batches]
    assert n_c == [["x"] * 3, ["y"] * 3]


@pytest.mark.parametrize("height", [0, 3])
def test_a_scalar_map_column_exports(height: int) -> None:
    dtype = pl.Map(pl.String, pl.Int64)
    df = pl.DataFrame({"i": range(height)}).with_columns(
        m=pl.lit({"a": 1}, dtype=dtype)
    )

    table = df.to_arrow()

    assert table.num_rows == height
    assert table.column("m").to_pylist() == [[("a", 1)]] * height
