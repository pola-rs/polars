from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import IO

    from polars._typing import NdjsonCompression, PolarsDataType
    from tests.conftest import PlMonkeyPatch


@pytest.fixture
def foods_ndjson_path(io_files_path: Path) -> Path:
    return io_files_path / "foods1.ndjson"


def test_scan_ndjson(foods_ndjson_path: Path) -> None:
    df = pl.scan_ndjson(foods_ndjson_path, row_index_name="row_index").collect()
    assert df["row_index"].to_list() == list(range(27))

    df = (
        pl.scan_ndjson(foods_ndjson_path, row_index_name="row_index")
        .filter(pl.col("category") == pl.lit("vegetables"))
        .collect()
    )

    assert df["row_index"].to_list() == [0, 6, 11, 13, 14, 20, 25]

    df = (
        pl.scan_ndjson(foods_ndjson_path, row_index_name="row_index")
        .with_row_index("foo", 10)
        .filter(pl.col("category") == pl.lit("vegetables"))
        .collect()
    )

    assert df["foo"].to_list() == [10, 16, 21, 23, 24, 30, 35]


def test_scan_ndjson_with_schema(foods_ndjson_path: Path) -> None:
    schema: dict[str, PolarsDataType] = {
        "category": pl.Categorical,
        "calories": pl.Int64,
        "fats_g": pl.Float64,
        "sugars_g": pl.Int64,
    }
    df = pl.scan_ndjson(foods_ndjson_path, schema=schema).collect()
    assert df["category"].dtype == pl.Categorical
    assert df["calories"].dtype == pl.Int64
    assert df["fats_g"].dtype == pl.Float64
    assert df["sugars_g"].dtype == pl.Int64

    schema["sugars_g"] = pl.Float64
    df = pl.scan_ndjson(foods_ndjson_path, schema=schema).collect()
    assert df["sugars_g"].dtype == pl.Float64


def test_scan_ndjson_infer_0(foods_ndjson_path: Path) -> None:
    with pytest.raises(ValueError):
        pl.scan_ndjson(foods_ndjson_path, infer_schema_length=0)


def test_scan_ndjson_batch_size_zero() -> None:
    with pytest.raises(ValueError, match="invalid zero value"):
        pl.scan_ndjson("test.ndjson", batch_size=0)


@pytest.mark.write_disk
def test_scan_with_projection(tmp_path: Path) -> None:
    tmp_path.mkdir(exist_ok=True)

    json = r"""
{"text": "\"hello", "id": 1}
{"text": "\n{\n\t\t\"inner\": \"json\n}\n", "id": 10}
{"id": 0, "text":"\"","date":"2013-08-03 15:17:23"}
{"id": 1, "text":"\"123\"","date":"2009-05-19 21:07:53"}
{"id": 2, "text":"/....","date":"2009-05-19 21:07:53"}
{"id": 3, "text":"\n\n..","date":"2"}
{"id": 4, "text":"\"'/\n...","date":"2009-05-19 21:07:53"}
{"id": 5, "text":".h\"h1hh\\21hi1e2emm...","date":"2009-05-19 21:07:53"}
{"id": 6, "text":"xxxx....","date":"2009-05-19 21:07:53"}
{"id": 7, "text":".\"quoted text\".","date":"2009-05-19 21:07:53"}
"""
    json_bytes = bytes(json, "utf-8")

    file_path = tmp_path / "escape_chars.json"
    file_path.write_bytes(json_bytes)

    actual = pl.scan_ndjson(file_path).select(["id", "text"]).collect()

    expected = pl.DataFrame(
        {
            "id": [1, 10, 0, 1, 2, 3, 4, 5, 6, 7],
            "text": [
                '"hello',
                '\n{\n\t\t"inner": "json\n}\n',
                '"',
                '"123"',
                "/....",
                "\n\n..",
                "\"'/\n...",
                '.h"h1hh\\21hi1e2emm...',
                "xxxx....",
                '."quoted text".',
            ],
        }
    )
    assert_frame_equal(actual, expected)


def test_projection_pushdown_ndjson(io_files_path: Path) -> None:
    file_path = io_files_path / "foods1.ndjson"
    df = pl.scan_ndjson(file_path).select(pl.col.calories)

    explain = df.explain()

    assert "simple π" not in explain
    assert "PROJECT 1/4 COLUMNS" in explain

    assert_frame_equal(df.collect(optimizations=pl.QueryOptFlags.none()), df.collect())


def test_predicate_pushdown_ndjson(io_files_path: Path) -> None:
    file_path = io_files_path / "foods1.ndjson"
    df = pl.scan_ndjson(file_path).filter(pl.col.calories > 80)

    explain = df.explain()

    assert "FILTER" not in explain
    assert """SELECTION: col("calories") > 80""" in explain

    assert_frame_equal(df.collect(optimizations=pl.QueryOptFlags.none()), df.collect())


def test_glob_n_rows(io_files_path: Path) -> None:
    file_path = io_files_path / "foods*.ndjson"
    df = pl.scan_ndjson(file_path, n_rows=40).collect()

    # 27 rows from foods1.ndjson and 13 from foods2.ndjson
    assert df.shape == (40, 4)

    # take first and last rows
    assert df[[0, 39]].to_dict(as_series=False) == {
        "category": ["vegetables", "seafood"],
        "calories": [45, 146],
        "fats_g": [0.5, 6.0],
        "sugars_g": [2, 2],
    }


# See #10661.
def test_json_no_unicode_truncate() -> None:
    assert pl.read_ndjson(rb'{"field": "\ufffd1234"}')[0, 0] == "\ufffd1234"


def test_ndjson_list_arg(io_files_path: Path) -> None:
    first = io_files_path / "foods1.ndjson"
    second = io_files_path / "foods2.ndjson"

    df = pl.scan_ndjson(source=[first, second]).collect()
    assert df.shape == (54, 4)
    assert df.row(-1) == ("seafood", 194, 12.0, 1)
    assert df.row(0) == ("vegetables", 45, 0.5, 2)


def test_glob_single_scan(io_files_path: Path) -> None:
    file_path = io_files_path / "foods*.ndjson"
    df = pl.scan_ndjson(file_path, n_rows=40)

    explain = df.explain()

    assert explain.count("SCAN") == 1
    assert "UNION" not in explain


def test_scan_ndjson_empty_lines_in_middle() -> None:
    assert_frame_equal(
        pl.scan_ndjson(
            f"""\
{{"a": 1}}
{"              "}
{{"a": 2}}{"              "}
{"              "}
{{"a": 3}}
""".encode()
        ).collect(),
        pl.DataFrame({"a": [1, 2, 3]}),
    )


@pytest.mark.parametrize("row_index_offset", [None, 0, 20])
def test_scan_ndjson_slicing(
    foods_ndjson_path: Path, row_index_offset: int | None
) -> None:
    lf = pl.scan_ndjson(foods_ndjson_path)

    if row_index_offset is not None:
        lf = lf.with_row_index(offset=row_index_offset)

    for q in [
        lf.head(5),
        lf.tail(5),
        lf.head(0),
        lf.tail(0),
        lf.slice(-999, 3),
        lf.slice(999, 3),
        lf.slice(-999, 0),
        lf.slice(999, 0),
        lf.slice(-999),
        lf.slice(-3, 999),
    ]:
        assert_frame_equal(
            q.collect(), q.collect(optimizations=pl.QueryOptFlags.none())
        )


def test_scan_ndjson_slice_counts_skipped_rows() -> None:
    # Blank lines aren't rows; a last line without a newline is one.
    sources: list[IO[bytes]] = [
        io.BytesIO(b'{"a": 0}\n{"a": 1}\n{"a": 2}'),
        io.BytesIO(b'{"a": 3}\n{"a": 4}\n'),
    ]
    assert pl.scan_ndjson(sources).slice(3, 1).collect()["a"].to_list() == [3]
    lf = pl.scan_ndjson(b'{"a": 0}\n\n{"a": 1}\n{"a": 2}\n\n\n')
    assert lf.slice(2, 1).collect()["a"].to_list() == [2]
    assert lf.slice(-2, 1).collect()["a"].to_list() == [1]


@pytest.mark.parametrize(
    "dtype",
    [
        pl.Boolean,
        pl.Int32,
        pl.Int64,
        pl.UInt64,
        pl.UInt32,
        pl.Float32,
        pl.Float64,
        pl.Datetime,
        pl.Date,
        pl.Null,
    ],
)
def test_scan_ndjson_raises_on_parse_error(dtype: pl.DataType) -> None:
    buf = b"""\
{"a": "AAAA"}
"""

    cx = (
        pytest.raises(
            pl.exceptions.ComputeError,
            match="got non-null value for NULL-typed column: AAAA",
        )
        if str(dtype) == "Null"
        else pytest.raises(
            pl.exceptions.ComputeError,
            match=re.escape("cannot parse 'AAAA' (string) as "),
        )
    )

    with cx:
        pl.scan_ndjson(
            buf,
            schema={"a": dtype},
        ).collect()

    assert_frame_equal(
        pl.scan_ndjson(buf, schema={"a": dtype}, ignore_errors=True).collect(),
        pl.DataFrame({"a": [None]}, schema={"a": dtype}),
    )


def test_scan_ndjson_parse_string() -> None:
    assert_frame_equal(
        pl.scan_ndjson(
            b"""\
{"a": "123"}
""",
            schema={"a": pl.String},
        ).collect(),
        pl.DataFrame({"a": "123"}),
    )


def test_scan_ndjson_raises_on_parse_error_nested() -> None:
    buf = b"""\
{"a": {"b": "AAAA"}}
"""
    q = pl.scan_ndjson(
        buf,
        schema={"a": pl.Struct({"b": pl.Int64})},
    )

    with pytest.raises(pl.exceptions.ComputeError):
        q.collect()

    q = pl.scan_ndjson(
        buf, schema={"a": pl.Struct({"b": pl.Int64})}, ignore_errors=True
    )

    assert_frame_equal(
        q.collect(),
        pl.DataFrame({"a": [{"b": None}]}, schema={"a": pl.Struct({"b": pl.Int64})}),
    )


def test_scan_ndjson_nested_as_string() -> None:
    buf = b"""\
{"a": {"x": 1}, "b": [1,2,3], "c": {"y": null}, "d": [{"k": "abc"}, {"j": "123"}, {"l": 7, "m": 8}]}
"""

    df = pl.scan_ndjson(
        buf,
        schema={"a": pl.String, "b": pl.String, "c": pl.String, "d": pl.String},
    ).collect()

    assert_frame_equal(
        df,
        pl.DataFrame(
            {
                "a": '{"x": 1}',
                "b": "[1, 2, 3]",
                "c": '{"y": null}',
                "d": '[{"k": "abc"}, {"j": "123"}, {"l": 7, "m": 8}]',
            }
        ),
    )


def test_scan_ndjson_nested_as_string_escape_chars() -> None:
    buf = b"""\
{"a": {"x": "\\"\\r\\n"}}
"""

    df = pl.scan_ndjson(
        buf,
        schema={"a": pl.String},
    ).collect()

    assert_frame_equal(
        df,
        pl.DataFrame(
            {
                "a": '{"x": "\\"\\r\\n"}',
            }
        ),
    )

    assert_frame_equal(
        pl.scan_ndjson(
            buf,
            schema={"a": pl.String},
        )
        .collect()
        .with_columns(pl.col("a").str.json_decode(pl.Struct({"x": pl.String}))),
        pl.scan_ndjson(buf, schema={"a": pl.Struct({"x": pl.String})}).collect(),
    )


def test_scan_ndjson_schema_overwrite_22514() -> None:
    buf = b"""\
{"a": 1}
"""

    q = pl.scan_ndjson(buf)

    # Baseline: Infers as Int64
    assert q.collect_schema() == {"a": pl.Int64}
    assert_frame_equal(q.collect(), pl.DataFrame({"a": 1}))

    q = pl.scan_ndjson(buf, schema_overrides={"a": pl.String})
    assert q.collect_schema() == {"a": pl.String}
    assert_frame_equal(q.collect(), pl.DataFrame({"a": "1"}))


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize("compression", ["uncompressed", "zstd", "gzip"])
def test_scan_ndjson_progressive_infer_schema_length(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, compression: NdjsonCompression
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.ndjson"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    n_rows = 60_000
    df = (
        pl.DataFrame(height=n_rows)
        .with_columns(pl.int_range(n_rows).alias("a"))
        .with_columns(pl.col.a.cast(pl.String).alias("b"))
    )

    df.lazy().sink_ndjson(file_path, compression=compression, check_extension=False)

    for infer_len in [1, 2, 100, n_rows - 1, n_rows, n_rows + 1, None]:
        out = pl.scan_ndjson(file_path, infer_schema_length=infer_len).collect()
        assert df.schema == out.schema


@pytest.mark.write_disk
@pytest.mark.parametrize("compression", ["uncompressed", "zstd", "gzip"])
def test_scan_ndjson_progressive_infer_schema_truncated_row_29950(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, compression: NdjsonCompression
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.ndjson"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # The first downloaded (and decompressed) prefix ends inside the second row, which
    # must not be counted as one of the `infer_schema_length` rows.
    df = pl.DataFrame({"a": [0, 1, 2], "b": ["x", "x" * 400_000, "x"]})
    df.lazy().sink_ndjson(file_path, compression=compression, check_extension=False)

    out = pl.scan_ndjson(file_path, infer_schema_length=2).collect()
    assert_frame_equal(out, df)


@pytest.mark.write_disk
@pytest.mark.parametrize("compression", ["zstd", "gzip"])
def test_scan_ndjson_progressive_infer_schema_cut_off_compressed_file(
    plmonkeypatch: PlMonkeyPatch, tmp_path: Path, compression: NdjsonCompression
) -> None:
    tmp_path.mkdir(exist_ok=True)
    file_path = tmp_path / "tt.ndjson"

    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "1")

    # Cut off halfway, the file decompresses to less than inference first asks for. It
    # used to keep asking for more data forever.
    df = pl.DataFrame({"a": [1] * 25_000})
    df.lazy().sink_ndjson(file_path, compression=compression, check_extension=False)
    data = file_path.read_bytes()
    file_path.write_bytes(data[: len(data) // 2])

    with pytest.raises(OSError):
        pl.scan_ndjson(file_path).collect_schema()


@pytest.mark.write_disk
@pytest.mark.parametrize("reader", ["ndjson", "lines"])
@pytest.mark.parametrize(
    ("chunk_size", "one_chunk_in_flight"), [(16, False), (3000, False), (16, True)]
)
@pytest.mark.parametrize("read_size", [1, None])
@pytest.mark.parametrize(("eol", "trailing_eol"), [("\n", True), ("\r\n", False)])
def test_scan_ndjson_lines_chunk_boundaries(
    reader: str,
    chunk_size: int,
    read_size: int | None,
    eol: str,
    trailing_eol: bool,
    one_chunk_in_flight: bool,
    plmonkeypatch: PlMonkeyPatch,
    tmp_path: Path,
) -> None:
    # Rows across chunks, a row longer than two chunks, blank and whitespace lines.
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")
    plmonkeypatch.setenv("POLARS_NDJSON_CHUNK_SIZE", str(chunk_size))
    if read_size is not None:
        plmonkeypatch.setenv("POLARS_FORCE_NDJSON_READ_SIZE", str(read_size))
    if one_chunk_in_flight:
        for var in [
            "POLARS_NDJSON_CHUNK_PREFETCH_LIMIT",
            "POLARS_LINES_CHUNK_PREFETCH_LIMIT",
            "POLARS_LOCAL_CHUNK_PREFETCH_LIMIT",
        ]:
            plmonkeypatch.setenv(var, "1")

    rows = [json.dumps({"a": i, "s": "x" * (i * 7 % 40)}) for i in range(60)]
    # A read of a local file is a whole number of KiB.
    rows[30] = json.dumps({"a": 30, "s": "y" * (2 * max(chunk_size, 1024) + 500)})
    lines = [*rows[:10], "", "   ", *rows[10:]]
    data = (eol.join(lines) + (eol if trailing_eol else "")).encode()
    path = tmp_path / "a.ndjson"
    path.write_bytes(data)

    scan: Callable[[Path | bytes], pl.LazyFrame]
    if reader == "ndjson":
        scan = pl.scan_ndjson
        expected = pl.DataFrame([json.loads(row) for row in rows])
    else:
        scan = pl.scan_lines
        expected = pl.DataFrame({"line": lines})

    sources: list[Path | bytes] = [path, data]
    for source in sources:
        lf = scan(source)
        assert_frame_equal(lf.collect(), expected)
        assert_frame_equal(lf.slice(25, 10).collect(), expected.slice(25, 10))
        assert_frame_equal(lf.tail(7).collect(), expected.tail(7))
        assert_frame_equal(
            lf.with_row_index().tail(7).collect(), expected.with_row_index().tail(7)
        )
        assert lf.select(pl.len()).collect().item() == expected.height


@pytest.mark.slow
@pytest.mark.write_disk
@pytest.mark.parametrize("reader", ["ndjson", "lines"])
@pytest.mark.parametrize("row_index", [False, True])
def test_scan_ndjson_tail_does_not_hold_file(
    reader: str, row_index: bool, tmp_path: Path
) -> None:
    # A tail used to copy the whole file into memory.
    path = tmp_path / "a.ndjson"
    pl.select(a=pl.int_range(300_000), s=pl.lit("x" * 80)).write_ndjson(path)
    threshold_mb = path.stat().st_size // 2**21

    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            """\
import sys

import polars as pl

(_, path, reader, row_index) = sys.argv

lf = pl.scan_ndjson(path) if reader == "ndjson" else pl.scan_lines(path)
if row_index == "True":
    lf = lf.with_row_index()
assert lf.tail(5).collect().height == 5
print("OK", end="")
""",
            str(path),
            reader,
            str(row_index),
        ],
        env={
            **os.environ,
            "POLARS_FORCE_ASYNC": "0",
            # The memory held grows with the threads.
            "POLARS_MAX_THREADS": "4",
            "POLARS_OOMKILL_THRESHOLD_MB": str(threshold_mb),
            "POLARS_NDJSON_CHUNK_SIZE": str(256 * 1024),
            "POLARS_FORCE_NDJSON_READ_SIZE": str(4 * 1024),
        },
    )

    assert out == b"OK"


@pytest.mark.write_disk
@pytest.mark.parametrize("reader", ["ndjson", "lines"])
@pytest.mark.parametrize(
    ("query", "strategy"),
    [
        (lambda lf: lf.head(5), "ProgressiveKnown"),
        # Read from the end of the file.
        (lambda lf: lf.tail(5), "ProgressiveKnown"),
        (lambda lf: lf.slice(-1000, 5), "ProgressiveKnown"),
        # Counts all rows.
        (lambda lf: lf.with_row_index().tail(5), "Eager"),
        # Read to the end by its consumer.
        (lambda lf: lf, "Eager"),
        (lambda lf: lf.select(pl.len()), "Eager"),
    ],
)
def test_scan_ndjson_lines_slice_bytes_requested(
    reader: str,
    query: Callable[[pl.LazyFrame], pl.LazyFrame],
    strategy: str,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    chunk_size, prefetch_limit = 64 * 1024, 64
    read_ahead_window = chunk_size * prefetch_limit
    path = tmp_path / "a.ndjson"
    df = pl.select(a=pl.int_range(150_000), s=pl.lit("x" * 50))
    df.write_ndjson(path)
    assert path.stat().st_size > 2 * read_ahead_window
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")
    # The read beyond the slice grows with the threads.
    plmonkeypatch.setenv("POLARS_MAX_THREADS", "4")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    plmonkeypatch.setenv("POLARS_LOG_METRICS", "1")
    plmonkeypatch.setenv("POLARS_NDJSON_CHUNK_SIZE", str(chunk_size))
    plmonkeypatch.setenv("POLARS_NDJSON_CHUNK_PREFETCH_LIMIT", str(prefetch_limit))
    plmonkeypatch.setenv("POLARS_LINES_CHUNK_PREFETCH_LIMIT", str(prefetch_limit))
    plmonkeypatch.setenv("POLARS_LOCAL_CHUNK_PREFETCH_LIMIT", str(prefetch_limit))

    if reader == "ndjson":
        lf, expected = pl.scan_ndjson(path), df
    else:
        lf = pl.scan_lines(path)
        expected = pl.DataFrame({"line": path.read_text().splitlines()})

    capfd.readouterr()
    out = query(lf).collect()
    capture = capfd.readouterr().err

    assert_frame_equal(out, query(expected.lazy()).collect())
    assert re.findall(r"fetch_strategy: (\w+)", capture) == [strategy]
    requested = sum(
        int(m)
        for m in re.findall(r"^multi-scan.*total_bytes_requested=(\d+)", capture, re.M)
    )
    if strategy == "ProgressiveKnown":
        # At most half a read-ahead window, of a file larger than two windows.
        assert 0 < requested <= read_ahead_window // 2
    else:
        # Once, besides the compression check.
        assert path.stat().st_size <= requested < path.stat().st_size + 1024


@pytest.mark.write_disk
def test_scan_ndjson_reads_ramp_up(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # A full scan starts with small reads.
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")
    # The rows parsed before the stop grow with the threads.
    plmonkeypatch.setenv("POLARS_MAX_THREADS", "4")
    plmonkeypatch.setenv("POLARS_LOG_METRICS", "1")
    plmonkeypatch.delenv("POLARS_NDJSON_CHUNK_SIZE", raising=False)
    path = tmp_path / "a.ndjson"
    df = pl.select(a=pl.int_range(150_000), s=pl.lit("x" * 50))
    df.write_ndjson(path)

    # Rows that span reads of different sizes.
    assert_frame_equal(pl.scan_ndjson(path).collect(), df)

    # A scan with no slice that stops early has requested less than half its window.
    chunk_size, prefetch_limit = 256 * 1024, 32
    read_ahead_window = chunk_size * prefetch_limit
    assert path.stat().st_size > read_ahead_window
    plmonkeypatch.setenv("POLARS_NDJSON_CHUNK_SIZE", str(chunk_size))
    plmonkeypatch.setenv("POLARS_NDJSON_CHUNK_PREFETCH_LIMIT", str(prefetch_limit))
    plmonkeypatch.setenv("POLARS_LOCAL_CHUNK_PREFETCH_LIMIT", str(prefetch_limit))
    plmonkeypatch.setenv("POLARS_FORCE_NDJSON_READ_SIZE", "1024")

    def requested(lf: pl.LazyFrame, expected: pl.DataFrame) -> int:
        capfd.readouterr()
        # The in-memory engine reads the scan to its end: its slice is not pushed down.
        out = lf.collect(engine="streaming")
        capture = capfd.readouterr().err
        assert_frame_equal(out, expected)
        pattern = r"^multi-scan.*total_bytes_requested=(\d+)"
        return sum(int(m) for m in re.findall(pattern, capture, re.M))

    # The filter is not pushed into the reader.
    lf = pl.scan_ndjson(path).filter(pl.col("a") >= 0).head(5)
    assert 0 < requested(lf, df.head(5)) <= read_ahead_window // 2

    # The row count of a negative slice does not widen the read-ahead of its rows.
    plmonkeypatch.delenv("POLARS_FORCE_NDJSON_READ_SIZE")
    lf = pl.scan_ndjson([path, path]).slice(-2 * df.height + 10, 5)
    counted = 2 * path.stat().st_size
    excess = requested(lf, df.slice(10, 5)) - counted
    assert 0 < excess <= read_ahead_window // 2


@pytest.mark.write_disk
def test_scan_lines_slice_ramp_spans_files(
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    # A large slice grows its batches over the scan's files, not again in each file.
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")
    plmonkeypatch.setenv("POLARS_MAX_THREADS", "4")
    plmonkeypatch.setenv("POLARS_LOG_METRICS", "1")
    paths = [tmp_path / f"{i}.ndjson" for i in range(8)]
    for i, path in enumerate(paths):
        rows = pl.int_range(i * 10_000, (i + 1) * 10_000)
        pl.select(a=rows, s=pl.lit("x" * 90)).write_ndjson(path)

    def morsels(lf: pl.LazyFrame) -> int:
        capfd.readouterr()
        lf.collect()
        err = capfd.readouterr().err
        m = re.search(r"^multi-scan.*sent\(.*morsel=(\d+)", err, re.M)
        assert m is not None
        return int(m.group(1))

    lf = pl.scan_lines(paths)
    assert morsels(lf.head(10**9)) < 2 * morsels(lf)


@pytest.mark.write_disk
@pytest.mark.parametrize("reader", ["ndjson", "lines"])
def test_scan_ndjson_lines_direct_io(
    reader: str, plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> None:
    # Unaligned ranges from either end. A file handle stays buffered.
    plmonkeypatch.setenv("POLARS_FORCE_ASYNC", "0")
    plmonkeypatch.setenv("POLARS_NDJSON_CHUNK_SIZE", "10000")
    plmonkeypatch.setenv("POLARS_DIRECT_IO", "1")
    path = tmp_path / "a.ndjson"
    df = pl.select(a=pl.int_range(20_011), s=pl.lit("x" * 13))
    df.write_ndjson(path)

    scan: Callable[[Path | IO[bytes]], pl.LazyFrame]
    if reader == "ndjson":
        scan, expected = pl.scan_ndjson, df
    else:
        scan = pl.scan_lines
        expected = pl.DataFrame({"line": path.read_text().splitlines()})

    queries: list[Callable[[pl.LazyFrame], pl.LazyFrame]] = [
        lambda lf: lf,
        lambda lf: lf.head(7),
        lambda lf: lf.tail(7),
        lambda lf: lf.slice(-5_000, 7),
        lambda lf: lf.with_row_index().tail(7),
    ]
    for q in queries:
        assert_frame_equal(q(scan(path)).collect(), q(expected.lazy()).collect())
        with path.open("rb") as f:
            assert_frame_equal(q(scan(f)).collect(), q(expected.lazy()).collect())


@pytest.mark.skipif(sys.platform != "linux", reason="named pipe")
def test_scan_ndjson_named_pipe_raises(tmp_path: Path) -> None:
    # A pipe has no size: it is not read as empty, and not opened again.
    path = tmp_path / "pipe"
    os.mkfifo(path)
    script = f"""\
import threading
import polars as pl

def write():
    with open({str(path)!r}, "w") as f:
        f.write('{{"a": 1}}\\n')

threading.Thread(target=write, daemon=True).start()
try:
    pl.scan_ndjson({str(path)!r}, schema={{"a": pl.Int64}}).collect()
except OSError:
    print("OK", end="")
"""
    out = subprocess.check_output(
        [sys.executable, "-c", script],
        env={**os.environ, "POLARS_FORCE_ASYNC": "0"},
        timeout=10,
    )
    assert out == b"OK"
