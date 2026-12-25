"""Sinks cut a morsel into pieces whose Arrow MAPs stay within an entry limit.

The limit is `i32::MAX` entries, the most an Arrow MAP's offsets hold. Tests lower it
with `POLARS_SINK_MAX_ARROW_MAP_ENTRIES` to cut frames of a few rows.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from pathlib import Path

    from tests.conftest import PlMonkeyPatch

MAP = pl.Map(pl.String, pl.Int64)


@pytest.fixture
def df() -> pl.DataFrame:
    """Six rows of one map entry each."""
    return pl.DataFrame(
        {
            "m": pl.Series([{"k": i} for i in range(6)], dtype=MAP),
            "i": range(6),
        }
    )


def row_group_rows(f: io.BytesIO) -> list[int]:
    f.seek(0)
    metadata = pq.ParquetFile(f).metadata
    return [metadata.row_group(i).num_rows for i in range(metadata.num_row_groups)]


def ipc_batch_rows(source: Path | io.BytesIO) -> list[int]:
    if isinstance(source, io.BytesIO):
        source.seek(0)
    with pa.ipc.open_file(source) as reader:
        return [reader.get_batch(i).num_rows for i in range(reader.num_record_batches)]


def test_sink_parquet_cuts_row_groups_at_the_map_entry_limit(
    df: pl.DataFrame, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_SINK_MAX_ARROW_MAP_ENTRIES", "2")

    f = io.BytesIO()
    df.lazy().sink_parquet(f)

    assert row_group_rows(f) == [2, 2, 2]
    f.seek(0)
    assert_frame_equal(pl.read_parquet(f), df)


def test_sink_parquet_cuts_a_list_column_written_as_an_arrow_map(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_SINK_MAX_ARROW_MAP_ENTRIES", "2")
    df = pl.DataFrame({"m": [[{"key": "k", "value": i}] for i in range(6)]})
    schema = pa.schema([pa.field("m", pa.map_(pa.large_string(), pa.int64()))])

    f = io.BytesIO()
    df.lazy().sink_parquet(f, arrow_schema=schema)

    assert row_group_rows(f) == [2, 2, 2]
    f.seek(0)
    assert pl.read_parquet(f)["m"].to_list() == [{"k": i} for i in range(6)]


def test_sink_ndjson_writes_each_piece_on_its_own(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    plmonkeypatch.setenv("POLARS_SINK_MAX_ARROW_MAP_ENTRIES", "2")
    # Each piece serializes to more than the 8 KiB a write buffer holds, so it is
    # passed on as one write.
    value = "x" * 6000
    df = pl.DataFrame(
        {"m": pl.Series([{value: i} for i in range(6)], dtype=MAP), "i": range(6)}
    )

    class RecordingWriter(io.BytesIO):
        def __init__(self) -> None:
            super().__init__()
            self.writes: list[int] = []

        def write(self, b: bytes) -> int:  # type: ignore[override]
            self.writes.append(len(b))
            return super().write(b)

    f = RecordingWriter()
    df.lazy().sink_ndjson(f)

    assert len(f.writes) == 3
    f.seek(0)
    assert_frame_equal(pl.read_ndjson(f, schema=df.schema), df)


@pytest.mark.write_disk
def test_partitioned_sink_ipc_sizes_files_before_cutting_maps(
    df: pl.DataFrame, plmonkeypatch: PlMonkeyPatch, tmp_path: Path
) -> None:
    plmonkeypatch.setenv("POLARS_SINK_MAX_ARROW_MAP_ENTRIES", "3")

    df.lazy().sink_ipc(pl.PartitionBy(tmp_path, max_rows_per_file=4))

    paths = sorted(tmp_path.glob("**/*.ipc"))
    batch_rows = [ipc_batch_rows(p) for p in paths]
    assert [sum(rows) for rows in batch_rows] == [4, 2]
    # A morsel is also cut at the chunk boundaries of its map column, so the
    # number of batches depends on how the rows arrive.
    assert len(batch_rows[0]) > 1
    assert all(n <= 3 for rows in batch_rows for n in rows)
    out = pl.concat([pl.read_ipc(p) for p in paths])
    assert_frame_equal(out, df)


@pytest.mark.write_disk
@pytest.mark.parametrize("partitioned", [False, True])
def test_sink_ipc_cuts_maps_with_a_single_inflight_morsel(
    df: pl.DataFrame, plmonkeypatch: PlMonkeyPatch, tmp_path: Path, partitioned: bool
) -> None:
    plmonkeypatch.setenv("POLARS_SINK_MAX_ARROW_MAP_ENTRIES", "2")
    plmonkeypatch.setenv("POLARS_INFLIGHT_SINK_MORSEL_LIMIT", "1")

    if partitioned:
        df.lazy().sink_ipc(pl.PartitionBy(tmp_path, max_rows_per_file=6))
        (path,) = tmp_path.glob("**/*.ipc")
    else:
        path = tmp_path / "out.ipc"
        df.lazy().sink_ipc(path)

    rows = ipc_batch_rows(path)
    assert sum(rows) == 6
    assert all(n <= 2 for n in rows)
    assert_frame_equal(pl.read_ipc(path), df)
