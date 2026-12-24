"""Merge-on-read writes of Iceberg v2 tables (`write.*.mode=merge-on-read`)."""

from __future__ import annotations

import io
import struct
import time
from collections import Counter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pyiceberg.exceptions import (
    CommitFailedException,
    CommitStateUnknownException,
    ValidationException,
)
from pyiceberg.io.pyarrow import schema_to_pyarrow
from pyiceberg.manifest import DataFileContent, ManifestContent, ManifestEntryStatus
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema as IcebergSchema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import LongType, NestedField, StringType

import polars as pl
import polars.selectors as cs
from polars.exceptions import InvalidOperationError
from polars.testing import assert_frame_equal
from tests.unit.io.test_iceberg import (  # noqa: F401
    _add_equality_deletes,
    _add_position_deletes,
    new_iceberg_table,
    sqlcatalog_uses_null_pool_connections,
)
from tests.unit.io.test_iceberg_delete import DATA, SCHEMA, new_table, read

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    import pyiceberg.table
    from pyiceberg.manifest import DataFile, ManifestEntry

    from tests.conftest import PlMonkeyPatch

pytestmark = pytest.mark.write_disk

FILE_PATH_ID = 2147483546
POS_ID = 2147483545


@pytest.fixture(autouse=True)
def _pyiceberg_planner(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "pyiceberg")


def set_properties(table: pyiceberg.table.Table, properties: dict[str, str]) -> None:
    with table.transaction() as tx:
        tx.set_properties(properties)


def set_mode(table: pyiceberg.table.Table, mode: str) -> pyiceberg.table.Table:
    set_properties(table, {"write.delete.mode": mode})
    return table


def merge_on_read(table: pyiceberg.table.Table) -> pyiceberg.table.Table:
    return set_mode(table, "merge-on-read")


def subdir(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.mkdir()
    return path


def delete_entries(table: pyiceberg.table.Table) -> list[ManifestEntry]:
    """The live delete files of the current snapshot."""
    snapshot = table.current_snapshot()
    assert snapshot is not None
    return [
        entry
        for manifest in snapshot.manifests(table.io)
        if manifest.content == ManifestContent.DELETES
        for entry in manifest.fetch_manifest_entry(table.io, discard_deleted=True)
    ]


def orphans(tmp_path: Path, table: pyiceberg.table.Table) -> set[str]:
    """Parquet files on disk that no snapshot of `table` references."""
    table = table.catalog.load_table(table.name())
    referenced = {
        entry.data_file.file_path.removeprefix("file://")
        for snapshot in table.snapshots()
        for manifest in snapshot.manifests(table.io)
        for entry in manifest.fetch_manifest_entry(table.io, discard_deleted=False)
    }
    on_disk = {p.as_posix() for p in tmp_path.rglob("*.parquet")}
    return on_disk - referenced


def metadata_orphans(tmp_path: Path, table: pyiceberg.table.Table) -> set[str]:
    """Manifests and manifest lists on disk that no snapshot of `table` references."""
    table = table.catalog.load_table(table.name())
    referenced = set()
    for snapshot in table.snapshots():
        referenced.add(snapshot.manifest_list)
        referenced.update(m.manifest_path for m in snapshot.manifests(table.io))
    referenced = {path.removeprefix("file://") for path in referenced}
    on_disk = {p.as_posix() for p in tmp_path.rglob("*.avro")}
    return on_disk - referenced


def data_files(table: pyiceberg.table.Table) -> list[DataFile]:
    return [task.file for task in table.scan().plan_files()]


def data_manifest_paths(table: pyiceberg.table.Table, snapshot: Any) -> list[str]:
    return sorted(
        m.manifest_path
        for m in snapshot.manifests(table.io)
        if m.content == ManifestContent.DATA
    )


def summary(table: pyiceberg.table.Table) -> dict[str, Any]:
    snapshot = table.current_snapshot()
    assert snapshot is not None
    assert snapshot.summary is not None
    return {
        "operation": snapshot.summary.operation.value,
        **snapshot.summary.additional_properties,
    }


def read_all_ways(table: pyiceberg.table.Table) -> list[pl.DataFrame]:
    """The table read natively, with Polars' PyIceberg reader and by PyIceberg."""
    return [
        pl.scan_iceberg(table).sort("id").collect(),
        pl.scan_iceberg(table, reader_override="pyiceberg").sort("id").collect(),
        pl.DataFrame(table.scan().to_arrow()).sort("id"),
    ]


def test_merge_on_read_delete(tmp_path: Path) -> None:
    table = merge_on_read(new_table(tmp_path))
    parent = table.current_snapshot()
    (data_file,) = data_files(table)

    pl.delete_iceberg(table, pl.col("id").is_in([3, 1]))

    expected = DATA.remove(pl.col("id").is_in([1, 3]))
    for df in read_all_ways(table):
        assert_frame_equal(df, expected, check_dtypes=False)
    assert pl.scan_iceberg(table).select(pl.len()).collect().item() == 4
    s = summary(table)
    assert s["operation"] == "delete"
    assert s["added-delete-files"] == "1"
    assert s["added-position-delete-files"] == "1"
    assert s["added-position-deletes"] == "2"
    assert s["total-position-deletes"] == "2"
    assert s["total-data-files"] == "1"
    # the data files stay: their manifests are the parent's
    snapshot = table.current_snapshot()
    assert data_manifest_paths(table, snapshot) == data_manifest_paths(table, parent)

    (entry,) = delete_entries(table)
    assert entry.status == ManifestEntryStatus.ADDED
    assert snapshot is not None
    assert entry.sequence_number == snapshot.sequence_number
    delete_file = entry.data_file
    assert delete_file.content == DataFileContent.POSITION_DELETES
    assert delete_file.spec_id == data_file.spec_id
    assert delete_file.record_count == 2
    path = data_file.file_path.encode()
    assert delete_file.lower_bounds[FILE_PATH_ID] == path
    assert delete_file.upper_bounds[FILE_PATH_ID] == path

    # the manifest says it holds delete files, as some readers check
    (manifest,) = [
        m for m in snapshot.manifests(table.io) if m.content == ManifestContent.DELETES
    ]
    with table.io.new_input(manifest.manifest_path).open() as f:
        header = f.read(4096)
    assert b"content\x0edeletes" in header
    assert not metadata_orphans(tmp_path, table)

    # read by field id by other engines: reserved ids, required, sorted
    with table.io.new_input(delete_file.file_path).open() as f:
        content = f.read()
    assert delete_file.file_size_in_bytes == len(content)
    rows = pq.read_table(io.BytesIO(content))
    fields = {f.name: f for f in rows.schema}
    assert list(fields) == ["file_path", "pos"]
    assert pa.types.is_large_string(fields["file_path"].type)
    assert fields["pos"].type == pa.int64()
    for name, field_id in [("file_path", FILE_PATH_ID), ("pos", POS_ID)]:
        assert not fields[name].nullable
        assert fields[name].metadata[b"PARQUET:field_id"] == str(field_id).encode()
    assert rows.to_pylist() == [
        {"file_path": data_file.file_path, "pos": 1},
        {"file_path": data_file.file_path, "pos": 3},
    ]


def test_merge_on_read_delete_after_earlier_deletes(tmp_path: Path) -> None:
    table, _ = new_iceberg_table(tmp_path, schema=SCHEMA)
    for part in DATA.iter_slices(2):
        table.append(part.to_arrow().cast(schema_to_pyarrow(SCHEMA)))
    paths = {
        int.from_bytes(f.lower_bounds[1], "little"): f.file_path
        for f in data_files(table)
    }
    # id 1 by a file-scoped delete file, ids 2 and 4 by one shared delete file
    table = _add_position_deletes(table, {paths[0]: [1]})
    table = _add_position_deletes(
        table, {paths[2]: [0], paths[4]: [0]}, single_delete_file=True
    )
    merge_on_read(table)

    # matches deleted rows too, which must not come back or count twice
    pl.delete_iceberg(table, pl.col("id") >= 1)

    assert_frame_equal(read(table), DATA.filter(pl.col("id") == 0))
    assert (
        pl.scan_iceberg(table, fast_deletion_count=True)
        .select(pl.len())
        .collect()
        .item()
        == 1
    )
    added = [
        e
        for e in delete_entries(table)
        if e.snapshot_id == table.current_snapshot().snapshot_id
    ]  # type: ignore[union-attr]
    # one delete file per data file with a live match: ids 3 and 5
    assert sorted(e.data_file.record_count for e in added) == [1, 1]


def test_merge_on_read_delete_files_and_specs(tmp_path: Path) -> None:
    # a long location: file statistics would truncate the path bounds
    location = tmp_path / ("long_directory_name_" * 4)
    location.mkdir()
    table, _ = new_iceberg_table(
        location,
        schema=SCHEMA,
        properties={"write.metadata.metrics.default": "none"},
    )
    table.append(DATA[:2].to_arrow().cast(schema_to_pyarrow(SCHEMA)))
    table.append(DATA[2:4].to_arrow().cast(schema_to_pyarrow(SCHEMA)))
    with table.update_spec() as update:
        update.add_identity("b")
    table.append(DATA[4:].to_arrow().cast(schema_to_pyarrow(SCHEMA)))
    merge_on_read(table)
    by_path = {f.file_path: f for f in data_files(table)}

    pl.delete_iceberg(table, pl.col("id").is_in([3, 4, 5]))

    for df in read_all_ways(table):
        assert_frame_equal(df, DATA.filter(pl.col("id") <= 2), check_dtypes=False)
    from polars.io.iceberg._dataset import _referenced_data_file

    entries = delete_entries(table)
    assert len(entries) == 3
    for entry in entries:
        delete_file = entry.data_file
        target = _referenced_data_file(delete_file)
        assert target in by_path
        assert delete_file.spec_id == by_path[target].spec_id
        assert delete_file.partition == by_path[target].partition
        with table.io.new_input(delete_file.file_path).open() as f:
            rows = pq.read_table(io.BytesIO(f.read()))
        assert set(rows["file_path"].to_pylist()) == {target}
    assert sorted(e.data_file.spec_id for e in entries) == [0, 1, 1]


@pytest.mark.parametrize(
    ("properties", "expected"),
    [
        ({}, "overwrite"),
        ({"write.delete.mode": "copy-on-write"}, "overwrite"),
        ({"write.update.mode": "merge-on-read"}, "overwrite"),
        ({"write.delete.mode": "Merge-On-Read"}, "delete"),
        # v1 tables have no delete files
        ({"format-version": "1", "write.delete.mode": "merge-on-read"}, "overwrite"),
        ({"write.delete.mode": "merge-on-write"}, "write.delete.mode"),
        # case-sensitive, as PyIceberg reads it
        (
            {
                "write.delete.mode": "merge-on-read",
                "write.delete.isolation-level": "SERIALIZABLE",
            },
            "write.delete.isolation-level",
        ),
    ],
)
def test_merge_on_read_delete_mode(
    tmp_path: Path, properties: dict[str, str], expected: str
) -> None:
    table, _ = new_iceberg_table(tmp_path, schema=SCHEMA, properties=properties)
    table.append(DATA.to_arrow().cast(schema_to_pyarrow(SCHEMA)))
    snapshot_id = table.metadata.current_snapshot_id

    if expected.startswith("write."):
        with pytest.raises(ValueError, match=f"unknown value .* '{expected}'"):
            pl.delete_iceberg(table, pl.col("id") == 1)
        table.refresh()
        assert table.metadata.current_snapshot_id == snapshot_id
        return
    pl.delete_iceberg(table, pl.col("id") == 1)
    assert_frame_equal(read(table), DATA.remove(pl.col("id") == 1))
    assert summary(table)["operation"] == expected
    assert bool(delete_entries(table)) == (expected == "delete")


def test_merge_on_read_delete_whole_files(tmp_path: Path) -> None:
    spec = PartitionSpec(
        PartitionField(
            source_id=6, field_id=1000, transform=IdentityTransform(), name="b"
        )
    )
    table = merge_on_read(new_table(tmp_path, spec))
    parent = table.current_snapshot()

    # metadata only: whole files go, no delete file
    pl.delete_iceberg(table, pl.col("b"))
    assert_frame_equal(read(table), DATA.remove(pl.col("b")))
    assert summary(table)["operation"] == "delete"
    assert not delete_entries(table)
    assert summary(table)["total-data-files"] == "2"

    # a whole file and a part of another: both get delete files, the files stay
    table = merge_on_read(new_table(subdir(tmp_path, "mixed"), spec))
    parent = table.current_snapshot()
    predicate = pl.col("b").is_null() | (pl.col("id") == 1)
    pl.delete_iceberg(table, predicate)
    assert_frame_equal(read(table), DATA.remove(predicate))
    snapshot = table.current_snapshot()
    assert data_manifest_paths(table, snapshot) == data_manifest_paths(table, parent)
    assert sorted(e.data_file.record_count for e in delete_entries(table)) == [1, 2]

    # every row: every file goes
    pl.delete_iceberg(table, pl.lit(True))
    assert read(table).is_empty()
    assert summary(table)["total-data-files"] == "0"


def test_merge_on_read_delete_no_match_and_time_travel(tmp_path: Path) -> None:
    table = merge_on_read(new_table(tmp_path))
    snapshot_id = table.metadata.current_snapshot_id

    pl.delete_iceberg(table, pl.col("id") == 99)
    table.refresh()
    assert table.metadata.current_snapshot_id == snapshot_id

    pl.delete_iceberg(table, pl.col("id") == 1)
    assert_frame_equal(read(table), DATA.remove(pl.col("id") == 1))
    before = pl.scan_iceberg(table, snapshot_id=snapshot_id).sort("id").collect()
    assert_frame_equal(before, DATA)


def test_merge_on_read_delete_then_copy_on_write(tmp_path: Path) -> None:
    from polars.io.iceberg._maintenance import rewrite_data_files

    table = merge_on_read(new_table(tmp_path))
    pl.delete_iceberg(table, pl.col("id") == 1)

    set_mode(table, "copy-on-write")
    pl.delete_iceberg(table, pl.col("id") == 2)
    assert_frame_equal(read(table), DATA.remove(pl.col("id").is_in([1, 2])))

    merge_on_read(table)
    pl.delete_iceberg(table, pl.col("id") == 3)
    rewrite_data_files(
        table,
        options={"rewrite-all": "true"},
        row_filter=None,
        storage_options=None,
    )
    table.refresh()
    assert_frame_equal(read(table), DATA.remove(pl.col("id").is_in([1, 2, 3])))
    assert pl.scan_iceberg(table).select(pl.len()).collect().item() == 3


def stale(table: pyiceberg.table.Table) -> pyiceberg.table.Table:
    """Another load of `table`, which another writer then commits ahead of."""
    return table.catalog.load_table(table.name())


def two_file_table(tmp_path: Path) -> tuple[pyiceberg.table.Table, list[str]]:
    table, _ = new_iceberg_table(tmp_path, schema=SCHEMA)
    for part in [DATA[:3], DATA[3:]]:
        table.append(part.to_arrow().cast(schema_to_pyarrow(SCHEMA)))
    merge_on_read(table)
    paths = sorted(
        data_files(table), key=lambda f: int.from_bytes(f.lower_bounds[1], "little")
    )
    return table, [f.file_path for f in paths]


def test_merge_on_read_delete_conflicts(tmp_path: Path) -> None:
    # a concurrent merge-on-read delete from the same file is refused
    root = subdir(tmp_path, "same")
    table, _ = two_file_table(root)
    other = stale(table)
    pl.delete_iceberg(table, pl.col("id") == 0)
    with pytest.raises(ValidationException, match="deleted rows of the files"):
        pl.delete_iceberg(other, pl.col("id") == 1)
    table.refresh()
    assert_frame_equal(read(table), DATA.remove(pl.col("id") == 0))
    assert not orphans(root, table)

    # from another file it commits, on a retry onto the newer snapshot
    root = subdir(tmp_path, "other")
    table, _ = two_file_table(root)
    other = stale(table)
    pl.delete_iceberg(table, pl.col("id") == 0)
    first = table.current_snapshot()
    pl.delete_iceberg(other, pl.col("id") == 4)
    table.refresh()
    assert_frame_equal(read(table), DATA.remove(pl.col("id").is_in([0, 4])))
    snapshot = table.current_snapshot()
    assert first is not None
    assert snapshot is not None
    assert snapshot.parent_snapshot_id == first.snapshot_id
    assert first.sequence_number is not None
    assert snapshot.sequence_number == first.sequence_number + 1
    assert summary(table)["total-position-deletes"] == "2"
    assert other.metadata_location == table.metadata_location
    # the retried delete manifest gets the sequence number of the snapshot that landed
    newest = [e for e in delete_entries(table) if e.snapshot_id == snapshot.snapshot_id]
    assert [e.sequence_number for e in newest] == [snapshot.sequence_number]
    (manifest,) = [
        m
        for m in snapshot.manifests(table.io)
        if m.content == ManifestContent.DELETES
        and m.added_snapshot_id == snapshot.snapshot_id
    ]
    assert manifest.sequence_number == snapshot.sequence_number
    # the refused attempt's manifest list is gone
    assert not metadata_orphans(root, table)

    # a concurrent rewrite of the file is refused
    root = subdir(tmp_path, "rewrite")
    table, _ = two_file_table(root)
    other = stale(table)
    set_mode(table, "copy-on-write")
    pl.delete_iceberg(table, pl.col("id") == 0)
    with pytest.raises(ValidationException, match="removed data files"):
        pl.delete_iceberg(other, pl.col("id") == 1)
    table.refresh()
    assert_frame_equal(read(table), DATA.remove(pl.col("id") == 0))
    assert not orphans(root, table)


@pytest.mark.parametrize("isolation", ["serializable", "snapshot"])
def test_merge_on_read_delete_concurrent_append(tmp_path: Path, isolation: str) -> None:
    table, _ = two_file_table(tmp_path)
    set_properties(
        table,
        {
            "write.delete.isolation-level": isolation,
            # the append also rewrites the manifests of the other files
            "commit.manifest-merge.enabled": "true",
            "commit.manifest.min-count-to-merge": "2",
        },
    )
    other = stale(table)
    # a row the delete would have matched
    table.append(DATA[1:2].to_arrow().cast(schema_to_pyarrow(SCHEMA)))

    if isolation == "serializable":
        with pytest.raises(ValidationException):
            pl.delete_iceberg(other, pl.col("id") == 1)
        table.refresh()
        assert read(table)["id"].to_list() == [0, 1, 1, 2, 3, 4, 5]
    else:
        pl.delete_iceberg(other, pl.col("id") == 1)
        table.refresh()
        # the appended row was not seen by the delete
        assert read(table)["id"].to_list() == [0, 1, 2, 3, 4, 5]


def test_merge_on_read_delete_serializable_with_equality_deletes(
    tmp_path: Path,
) -> None:
    # an equality delete from before the read does not stop the conflict check
    table, _ = two_file_table(tmp_path)
    _add_equality_deletes(table, pa.table({"id": pa.array([5], pa.int64())}), [1])
    other = stale(table)
    # a row the delete does not match
    table.append(DATA[0:1].to_arrow().cast(schema_to_pyarrow(SCHEMA)))

    pl.delete_iceberg(other, pl.col("id") == 1)

    table.refresh()
    assert read(table)["id"].to_list() == [0, 0, 2, 3, 4]


@pytest.mark.parametrize(
    "predicate",
    [
        pl.last() < 2.0,
        pl.nth(-1) < 2.0,
        ~pl.all_horizontal(cs.integer() >= 1),
        (pl.col("id") >= 0) & (pl.last() < 2.0),
    ],
)
def test_merge_on_read_delete_columns_by_position(
    tmp_path: Path, predicate: pl.Expr
) -> None:
    # the scan has position columns too, which these would select
    table = merge_on_read(new_table(tmp_path))
    snapshot_id = table.metadata.current_snapshot_id

    with pytest.raises(InvalidOperationError, match="selects columns by name"):
        pl.delete_iceberg(table, predicate)

    table.refresh()
    assert table.metadata.current_snapshot_id == snapshot_id
    assert not orphans(tmp_path, table)


def test_merge_on_read_delete_columns_by_name(tmp_path: Path) -> None:
    # a position before the position columns selects the same column
    table = merge_on_read(new_table(subdir(tmp_path, "nth")))
    pl.delete_iceberg(table, pl.nth(0).is_in([1, 3]) & pl.col("x").is_not_null())
    assert_frame_equal(read(table), DATA.remove(pl.col("id").is_in([1, 3])))

    # columns with the names of the position columns: those get other names
    schema = IcebergSchema(
        NestedField(1, "id", LongType(), required=True),
        NestedField(2, "__polars_delete_file", LongType()),
        NestedField(3, "__polars_delete_pos", LongType()),
    )
    table, _ = new_iceberg_table(
        subdir(tmp_path, "names"),
        schema=schema,
        properties={"write.delete.mode": "merge-on-read"},
    )
    df = pl.DataFrame(
        {
            "id": [0, 1, 2],
            "__polars_delete_file": [7, 8, 9],
            "__polars_delete_pos": [5, 4, 3],
        }
    )
    table.append(df.to_arrow().cast(schema_to_pyarrow(schema)))

    pl.delete_iceberg(table, pl.col("__polars_delete_pos") == 4)

    assert_frame_equal(read(table), df.remove(pl.col("id") == 1))
    assert len(delete_entries(table)) == 1


def test_merge_on_read_delete_write_failure(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    from pyiceberg.manifest import DataFile

    table, _ = two_file_table(tmp_path)
    snapshot_id = table.metadata.current_snapshot_id
    from_args = DataFile.from_args
    calls = []

    def second_fails(**kwargs: Any) -> DataFile:
        calls.append(kwargs["file_path"])
        if len(calls) == 2:
            msg = "write failed"
            raise RuntimeError(msg)
        return from_args(**kwargs)

    plmonkeypatch.setattr(DataFile, "from_args", second_fails)

    with pytest.raises(RuntimeError, match="write failed") as exc:
        pl.delete_iceberg(table, pl.col("id").is_in([1, 4]))

    assert any("were deleted" in note for note in exc.value.__notes__)
    table.refresh()
    assert table.metadata.current_snapshot_id == snapshot_id
    assert len(calls) == 2
    assert not orphans(tmp_path, table)


def row_groups_table(tmp_path: Path) -> pyiceberg.table.Table:
    """3 files of 1000 rows in row groups of 100, with `x` = `id` % 3."""
    schema = IcebergSchema(
        NestedField(1, "id", LongType()), NestedField(2, "x", LongType())
    )
    table, _ = new_iceberg_table(
        tmp_path, schema=schema, properties={"write.parquet.row-group-limit": "100"}
    )
    df = pl.select(id=pl.int_range(3000)).with_columns(x=pl.col("id") % 3)
    for part in df.iter_slices(1000):
        table.append(part.to_arrow())
    return merge_on_read(table)


def test_merge_on_read_delete_positions(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # several row groups per delete file too
    plmonkeypatch.setenv("POLARS_IDEAL_SINK_MORSEL_SIZE_ROWS", "50")
    table = row_groups_table(tmp_path)
    paths = {
        f.file_path: int.from_bytes(f.lower_bounds[1], "little")
        for f in data_files(table)
    }

    pl.delete_iceberg(table, pl.col("x") == 1)

    entries = delete_entries(table)
    assert len(entries) == 3
    for delete_file in (e.data_file for e in entries):
        with table.io.new_input(delete_file.file_path).open() as f:
            file = pq.ParquetFile(io.BytesIO(f.read()))
        assert file.num_row_groups > 1
        rows = file.read()
        (path,) = set(rows["file_path"].to_pylist())
        first_id = paths.pop(path)
        expected = [i for i in range(1000) if (first_id + i) % 3 == 1]
        assert rows["pos"].to_pylist() == expected
        assert delete_file.record_count == len(expected)
        assert delete_file.lower_bounds[POS_ID] == struct.pack("<q", expected[0])
        assert delete_file.upper_bounds[POS_ID] == struct.pack("<q", expected[-1])
    assert_frame_equal(
        pl.scan_iceberg(table).select(pl.len(), pl.col("x").unique_counts()).collect(),
        pl.DataFrame({"len": [2000, 2000], "x": [1000, 1000]}),
        check_dtypes=False,
    )


def test_merge_on_read_delete_no_match_leaves_nothing(tmp_path: Path) -> None:
    table = row_groups_table(tmp_path)
    before = set(tmp_path.rglob("*"))

    # every file may match by its statistics
    predicate = (pl.col("x") == 1) & (pl.col("x") != 1)
    pl.delete_iceberg(table, predicate)
    assert set(tmp_path.rglob("*")) == before

    # nor if delete files can't be written
    provider = "pyiceberg.table.locations.SimpleLocationProvider"
    with table.transaction() as tx:
        tx.set_properties({"write.py-location-provider.impl": provider})
    pl.delete_iceberg(table, predicate)
    with pytest.raises(NotImplementedError, match="custom location provider"):
        pl.delete_iceberg(table, pl.col("x") == 1)


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        ("rows in order", RuntimeError),
        ("write failed", RuntimeError),
        (None, KeyboardInterrupt),
    ],
)
def test_merge_on_read_delete_fails_during_write(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    failure: str | None,
    error: type[BaseException],
) -> None:
    import polars.io.iceberg.functions as functions
    from polars.io.iceberg import _sink

    table = row_groups_table(tmp_path)
    snapshot_id = table.metadata.current_snapshot_id
    scan = functions._scan_iceberg_files
    delete_dir = _sink._delete_dir
    raised: list[type[BaseException]] = []

    def twice(*args: Any, **kwargs: Any) -> pl.LazyFrame:
        # starts again at the first file
        return pl.concat([scan(*args, **kwargs)] * 2)

    def unreachable(*args: Any) -> None:
        msg = "the cleanup needs no catalog"
        raise ConnectionError(msg)

    def hand_back(state: Any, files: list[Any]) -> None:
        assert len(files) == len(orphans(tmp_path, table)) == 3
        plmonkeypatch.setattr(type(table.catalog), "load_table", unreachable)
        raise error(failure)

    def delete_interrupted(*args: Any) -> None:
        # Python raises the Ctrl+C that stopped the sink again
        if error is KeyboardInterrupt and not raised:
            raised.append(error)
            raise error
        delete_dir(*args)

    if failure == "rows in order":
        plmonkeypatch.setattr(functions, "_scan_iceberg_files", twice)
    else:
        plmonkeypatch.setattr(_sink.IcebergSinkState, "commit", hand_back)
    plmonkeypatch.setattr(_sink, "_delete_dir", delete_interrupted)

    with pytest.raises(error, match=failure) as exc:
        pl.delete_iceberg(table, pl.col("x") == 1)

    plmonkeypatch.undo()
    (note,) = exc.value.__notes__
    assert "were deleted" in note
    table.refresh()
    assert table.metadata.current_snapshot_id == snapshot_id
    assert not orphans(tmp_path, table)


@pytest.mark.parametrize("suffix", ["#x", "?x", "[x]"])
def test_merge_on_read_delete_location_fragment(tmp_path: Path, suffix: str) -> None:
    table, _ = two_file_table(tmp_path)
    # FileIOs drop a fragment or query, fsspec expands globs: removing the delete
    # files could hit the file `deletes`
    target = tmp_path / "deletes"
    target.write_bytes(b"not ours")
    set_properties(table, {"write.data.path": f"file://{target}{suffix}"})
    snapshot_id = table.metadata.current_snapshot_id

    with pytest.raises(ValueError, match="one of the characters"):
        pl.delete_iceberg(table, pl.col("id").is_in([1, 4]))

    table.refresh()
    assert table.metadata.current_snapshot_id == snapshot_id
    assert target.read_bytes() == b"not ours"


@pytest.mark.parametrize("suffix", ["#x", "?x"])
def test_merge_on_read_delete_metadata_fragment(tmp_path: Path, suffix: str) -> None:
    # one manifest for both files: PyIceberg rewrites it to remove the first
    properties = {
        "commit.manifest-merge.enabled": "true",
        "commit.manifest.min-count-to-merge": "2",
    }
    table, _ = new_iceberg_table(tmp_path, schema=SCHEMA, properties=properties)
    for part in [DATA[:3], DATA[3:]]:
        table.append(part.to_arrow().cast(schema_to_pyarrow(SCHEMA)))
    merge_on_read(table)
    # PyArrowFileIO drops the suffix: all metadata files would be `meta`, where the
    # catalog wrote the table metadata
    target = tmp_path / "meta"
    set_properties(table, {"write.metadata.path": f"file://{target}{suffix}"})
    metadata = target.read_bytes()

    # the first file matches completely, the second not or partly
    for last in [2, 3]:
        with pytest.raises(ValueError, match="cannot write Iceberg metadata"):
            pl.delete_iceberg(table, pl.col("id") <= last)

    assert target.read_bytes() == metadata
    assert_frame_equal(read(table.catalog.load_table(table.name())), DATA)
    assert not orphans(tmp_path, table)


def test_merge_on_read_delete_unsupported_scheme(tmp_path: Path) -> None:
    table, _ = two_file_table(tmp_path)
    # Polars would take the unknown scheme as part of a local path
    set_properties(table, {"write.data.path": "oss://bucket/deletes"})

    with pytest.raises(NotImplementedError, match="unsupported scheme"):
        pl.delete_iceberg(table, pl.col("id").is_in([1, 4]))
    assert not orphans(tmp_path, table)


@pytest.mark.parametrize(
    ("properties", "codec"),
    [
        ({}, "ZSTD"),
        ({"write.parquet.compression-codec": "gzip"}, "GZIP"),
        # The delete files' own codec comes first, as in Iceberg Java.
        # `lz4_raw` and `none` are PyArrow's names.
        (
            {
                "write.parquet.compression-codec": "gzip",
                "write.delete.parquet.compression-codec": "lz4_raw",
            },
            "LZ4",
        ),
        ({"write.delete.parquet.compression-codec": "none"}, "UNCOMPRESSED"),
    ],
)
def test_merge_on_read_delete_codec(
    tmp_path: Path, properties: dict[str, str], codec: str
) -> None:
    table = merge_on_read(new_table(tmp_path))
    set_properties(table, properties)

    pl.delete_iceberg(table, pl.col("id") == 1)

    (entry,) = delete_entries(table)
    with table.io.new_input(entry.data_file.file_path).open() as f:
        metadata = pq.read_metadata(io.BytesIO(f.read()))
    assert metadata.row_group(0).column(1).compression == codec


def test_position_delete_files_split() -> None:
    from pyiceberg.manifest import DataFile, FileFormat

    from polars.io.iceberg._delete import _position_delete_files

    data_file = DataFile.from_args(
        content=DataFileContent.DATA,
        file_path="s3://b/data/a.parquet",
        file_format=FileFormat.PARQUET,
        partition={},
        record_count=10,
        file_size_in_bytes=100,
    )
    data_file.spec_id = 0

    def written(name: str, key: int, pos: list[int]) -> Any:
        out = io.BytesIO()
        paths = pa.array([data_file.file_path] * len(pos))
        pq.write_table(pa.table({"file_path": paths, "pos": pos}), out)
        keys = pl.DataFrame({"k": [key]})
        return f"s3://b/d/{name}.parquet", len(pos), 50, out.getvalue(), keys

    # the sink closed and reopened the file of one data file
    a, b = written("1", 0, [2, 3, 5]), written("2", 0, [7, 9])
    tasks: list[Any] = [SimpleNamespace(file=data_file)] * 2

    out = _position_delete_files([a, b], "k", tasks, Counter({0: 5}))

    assert [f.file_path for f in out] == [a[0], b[0]]
    assert [f.record_count for f in out] == [3, 2]
    # each with the bounds of its own positions
    for f, (first, last) in zip(out, [(2, 5), (7, 9)], strict=True):
        assert f.lower_bounds[POS_ID] == struct.pack("<q", first)
        assert f.upper_bounds[POS_ID] == struct.pack("<q", last)
        assert f.lower_bounds[FILE_PATH_ID] == b"s3://b/data/a.parquet"

    # a file missing, one twice, and the rows of another data file
    for files, matched in [([a], {0: 5}), ([a, a], {0: 6}), ([a, b], {0: 3, 1: 2})]:
        with pytest.raises(RuntimeError, match="do not have the matched positions"):
            _position_delete_files(files, "k", tasks, Counter(matched))


@pytest.mark.parametrize("rename", [False, True])
def test_merge_on_read_delete_fails_after_commit(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, rename: bool
) -> None:
    from polars.io.iceberg._sink import IcebergSinkState, _PositionDeletes

    table = merge_on_read(new_table(tmp_path))
    name = table.name()
    new_name = (name[0], "renamed")

    def fails(self: IcebergSinkState) -> None:
        if isinstance(self.replace_files, _PositionDeletes):
            return  # the sink that writes the delete files
        if rename:
            # by its old name, the table is not found
            table.catalog.rename_table(name, new_name)
        msg = "after the commit"
        raise RuntimeError(msg)

    plmonkeypatch.setattr(IcebergSinkState, "_keep_written_files", fails)

    with pytest.raises(RuntimeError, match="after the commit") as exc:
        pl.delete_iceberg(table, pl.col("id") == 1)

    assert any("may have been committed" in note for note in exc.value.__notes__)
    # the committed delete file is kept, so the table stays readable
    table = table.catalog.load_table(new_name if rename else name)
    assert_frame_equal(read(table), DATA.remove(pl.col("id") == 1))


@pytest.mark.parametrize(
    ("statement", "rows"),
    [
        ("DELETE FROM t WHERE k = 1", [(2, "a")]),
        ("UPDATE t SET v = 'x' WHERE k = 1", [(1, "x"), (2, "a")]),
    ],
)
def test_merge_on_read_lost_response(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, statement: str, rows: list[Any]
) -> None:
    table = kv_table(tmp_path, {1: "a", 2: "a"})
    catalog_class = type(table.catalog)
    commit_table = catalog_class.commit_table

    def lands_then_fails(self: Any, *args: Any, **kwargs: Any) -> Any:
        commit_table(self, *args, **kwargs)
        plmonkeypatch.setattr(catalog_class, "commit_table", commit_table)
        msg = "connection reset"
        raise OSError(msg)

    plmonkeypatch.setattr(catalog_class, "commit_table", lands_then_fails)

    # the sink finds its commit landed
    execute(table, statement)

    assert kv_rows(table) == rows
    assert len(delete_entries(table)) == 1
    assert not orphans(tmp_path, table)
    assert not metadata_orphans(tmp_path, table)


def test_merge_on_read_delete_retries_used_up(tmp_path: Path) -> None:
    table, _ = two_file_table(tmp_path)
    set_properties(table, {"commit.retry.num-retries": "0"})
    other = stale(table)
    pl.delete_iceberg(table, pl.col("id") == 0)

    with pytest.raises(CommitFailedException):
        pl.delete_iceberg(other, pl.col("id") == 4)

    # refused: none of its files stay
    assert not orphans(tmp_path, table)
    assert not metadata_orphans(tmp_path, table)


@pytest.mark.parametrize("during", ["request", "backoff"])
def test_merge_on_read_delete_interrupted(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, during: str
) -> None:
    table, _ = two_file_table(tmp_path)
    set_properties(
        table,
        {
            "commit.retry.min-wait-ms": "600000",
            "commit.retry.max-wait-ms": "600000",
            "commit.retry.total-timeout-ms": "60000",
        },
    )
    other = stale(table)
    pl.delete_iceberg(table, pl.col("id") == 0)

    def interrupt(*args: Any, **kwargs: Any) -> None:
        if during == "backoff":
            # no longer than the time left for retries
            assert args[0] <= 60
        raise KeyboardInterrupt

    if during == "backoff":
        clock = SimpleNamespace(monotonic=time.monotonic, sleep=interrupt)
        plmonkeypatch.setattr("polars.io.iceberg._row_delta.time", clock)
    else:
        plmonkeypatch.setattr(type(table.catalog), "commit_table", interrupt)

    with pytest.raises(KeyboardInterrupt):
        pl.delete_iceberg(other, pl.col("id") == 4)

    # an interrupted request may still land: its files stay
    kept = during == "request"
    assert len(orphans(tmp_path, table)) == (1 if kept else 0)
    assert len(metadata_orphans(tmp_path, table)) == (2 if kept else 0)


def test_merge_on_read_delete_concurrent_new_branch(tmp_path: Path) -> None:
    table, _ = two_file_table(tmp_path)
    other = stale(table)
    # a commit that moves no ref the delete read, but takes its sequence number
    table.append(DATA[0:1].to_arrow().cast(schema_to_pyarrow(SCHEMA)), branch="b")

    pl.delete_iceberg(other, pl.col("id") == 1)

    table.refresh()
    assert_frame_equal(read(table), DATA.remove(pl.col("id") == 1))
    assert not metadata_orphans(tmp_path, table)


def test_merge_on_read_delete_fails_after_landing(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    import polars.io.iceberg._row_delta as row_delta

    table = merge_on_read(new_table(tmp_path))

    def fails(*args: Any, **kwargs: Any) -> None:
        msg = "after landing"
        raise RuntimeError(msg)

    plmonkeypatch.setattr(row_delta, "_install", fails)

    with pytest.raises(RuntimeError, match="after landing"):
        pl.delete_iceberg(table, pl.col("id") == 1)

    # the commit landed: its files stay and the table reads
    table = table.catalog.load_table(table.name())
    assert_frame_equal(read(table), DATA.remove(pl.col("id") == 1))
    assert not orphans(tmp_path, table)
    assert not metadata_orphans(tmp_path, table)


def test_merge_on_read_delete_old_metadata_removed(tmp_path: Path) -> None:
    table = merge_on_read(new_table(tmp_path))
    set_properties(
        table,
        {
            "write.metadata.delete-after-commit.enabled": "true",
            "write.metadata.previous-versions-max": "1",
        },
    )

    pl.delete_iceberg(table, pl.col("id") == 1)

    table.refresh()
    on_disk = {p.as_posix() for p in tmp_path.rglob("*.metadata.json")}
    logged = {
        log.metadata_file.removeprefix("file://") for log in table.metadata.metadata_log
    }
    assert on_disk == logged | {table.metadata_location.removeprefix("file://")}


def test_merge_on_read_delete_catalog_unknown_state(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    table = merge_on_read(new_table(tmp_path))
    catalog_class = type(table.catalog)

    def unknown(self: Any, *args: Any, **kwargs: Any) -> Any:
        msg = "gateway timeout"
        raise CommitStateUnknownException(msg)

    plmonkeypatch.setattr(catalog_class, "commit_table", unknown)

    with pytest.raises(CommitStateUnknownException):
        pl.delete_iceberg(table, pl.col("id") == 1)

    # the commit may have landed: its delete file, manifest and manifest list stay
    assert len(orphans(tmp_path, table)) == 1
    assert len(metadata_orphans(tmp_path, table)) == 2


def test_merge_on_read_delete_unknown_commit_state(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    from polars.io.iceberg._sink import IcebergSinkState, _PositionDeletes

    _commit = IcebergSinkState._commit

    def unknown(self: IcebergSinkState, *args: Any, **kwargs: Any) -> None:
        if isinstance(self.replace_files, _PositionDeletes):
            return _commit(self, *args, **kwargs)  # the sink that writes them
        msg = "lost"
        raise CommitStateUnknownException(msg)

    table = merge_on_read(new_table(tmp_path))
    plmonkeypatch.setattr(IcebergSinkState, "_commit", unknown)

    with pytest.raises(CommitStateUnknownException):
        pl.delete_iceberg(table, pl.col("id") == 1)

    # the commit may have landed: its delete file is kept
    assert len(orphans(tmp_path, table)) == 1


@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("change", ["append", "schema", "shared", "equality"])
def test_merge_on_read_delete_concurrent_change(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, change: str, refresh: bool
) -> None:
    from polars.io.iceberg._sink import IcebergSinkState, _PositionDeletes

    table, paths = two_file_table(tmp_path)
    writer = stale(table)

    def concurrent_change() -> None:
        # after the delete files are written, before the commit
        if change == "append":
            writer.append(DATA[1:2].to_arrow().cast(schema_to_pyarrow(SCHEMA)))
        elif change == "schema":
            with writer.update_schema() as update:
                update.add_column("z", LongType())
        elif change == "shared":
            # of the other file, but not file-scoped
            _add_position_deletes(writer, {paths[1]: [0]}, path_bounds=False)
        else:
            _add_equality_deletes(
                writer, pa.table({"id": pa.array([4], pa.int64())}), [1]
            )
        if refresh:
            # the commit then stages on the newer snapshot at once
            table.refresh()

    commit = IcebergSinkState.commit

    def commit_after_change(self: IcebergSinkState, files: Any) -> Any:
        if not isinstance(self.replace_files, _PositionDeletes):
            concurrent_change()
        return commit(self, files)

    plmonkeypatch.setattr(IcebergSinkState, "commit", commit_after_change)
    # a changed schema fails the catalog's requirement when staged on it at once
    with pytest.raises((ValidationException, CommitFailedException)):
        pl.delete_iceberg(table, pl.col("id") == 1)

    assert not orphans(tmp_path, table)
    table = table.catalog.load_table(table.name())
    assert read(table)["id"].to_list().count(1) == (2 if change == "append" else 1)


KV_SCHEMA = IcebergSchema(
    NestedField(1, "k", LongType()), NestedField(2, "v", StringType())
)


def kv_table(
    tmp_path: Path, *files: dict[int, str], properties: dict[str, str] | None = None
) -> pyiceberg.table.Table:
    """Table `t`, merge-on-read for every statement, with a data file per dict."""
    modes = {f"write.{s}.mode": "merge-on-read" for s in ("delete", "update", "merge")}
    table, _ = new_iceberg_table(
        tmp_path, schema=KV_SCHEMA, name="t", properties={**modes, **(properties or {})}
    )
    for rows in files:
        append_kv(table, rows)
    return table


def append_kv(table: pyiceberg.table.Table, rows: dict[int, str]) -> None:
    df = pl.DataFrame({"k": list(rows), "v": list(rows.values())})
    table.append(df.to_arrow().cast(schema_to_pyarrow(KV_SCHEMA)))


def execute(table: pyiceberg.table.Table, query: str) -> None:
    ctx = pl.SQLContext().register_catalog(
        "lake", table.catalog, default_namespace=table.name()[0], default=True
    )
    ctx.execute(query)
    table.refresh()


def kv_rows(table: pyiceberg.table.Table) -> list[tuple[int, str]]:
    """The rows as read natively and by PyIceberg."""
    table = stale(table)
    rows = sorted(pl.scan_iceberg(table).collect().rows())
    assert sorted(pl.DataFrame(table.scan().to_arrow()).rows()) == rows
    return rows


def deleted_positions(table: pyiceberg.table.Table) -> dict[str, list[int]]:
    """The positions that the last commit's delete files hold, by data file."""
    snapshot = table.current_snapshot()
    assert snapshot is not None
    out: dict[str, list[int]] = {}
    for entry in delete_entries(table):
        if entry.snapshot_id == snapshot.snapshot_id:
            with table.io.new_input(entry.data_file.file_path).open() as f:
                rows = pq.read_table(io.BytesIO(f.read()))
            (path,) = set(rows["file_path"].to_pylist())
            assert entry.data_file.lower_bounds[FILE_PATH_ID] == path.encode()
            out[path] = rows["pos"].to_pylist()
    return out


def before_commit(plmonkeypatch: PlMonkeyPatch, change: Callable[[], None]) -> None:
    """Have another writer make `change` once a statement has written its files."""
    from polars.io.iceberg._sink import IcebergSinkState, _HandBack

    commit = IcebergSinkState.commit

    def commit_after_change(self: IcebergSinkState, files: Any) -> Any:
        if not isinstance(self.replace_files, _HandBack):
            plmonkeypatch.setattr(IcebergSinkState, "commit", commit)
            change()
        return commit(self, files)

    plmonkeypatch.setattr(IcebergSinkState, "commit", commit_after_change)


def test_merge_on_read_merge(tmp_path: Path) -> None:
    table = kv_table(tmp_path, {5: "c", 1: "c", 3: "c"}, {1: "b"}, {1: "a", 2: "a"})
    files = [f.file_path for f in data_files(table)]
    # scanned last
    path = max(data_files(table), key=lambda f: f.record_count).file_path
    assert files[-1] == path

    # only that file changes; keys 2 and 3 match, so they are not inserted
    execute(
        table,
        "MERGE INTO t USING (VALUES (1, 'x'), (2, 'y'), (3, 'y'), (4, 'z')) AS s(k, v) "
        "ON t.k = s.k WHEN MATCHED AND t.v = 'c' AND s.k = 1 THEN UPDATE SET v = s.v "
        "WHEN MATCHED AND s.k = 3 THEN DO NOTHING "
        "WHEN NOT MATCHED THEN INSERT VALUES (s.k, s.v)",
    )
    rows = [(1, "a"), (1, "b"), (1, "x"), (2, "a"), (3, "c"), (4, "z"), (5, "c")]
    assert kv_rows(table) == rows
    assert set(files) < {f.file_path for f in data_files(table)}
    assert deleted_positions(table) == {path: [1]}
    s = summary(table)
    assert s["operation"] == "overwrite"
    assert (s["added-records"], s["added-position-deletes"]) == ("2", "1")

    # one source row changes a row in each of three files
    execute(
        table,
        "MERGE INTO t USING (VALUES (1, 'all')) AS s(k, v) ON t.k = s.k "
        "WHEN MATCHED AND t.v = 'b' THEN DELETE "
        "WHEN MATCHED THEN UPDATE SET v = s.v || t.v",
    )
    rows = [(1, "alla"), (1, "allx"), (2, "a"), (3, "c"), (4, "z"), (5, "c")]
    assert kv_rows(table) == rows

    # inserts only
    execute(
        table,
        "MERGE INTO t USING (VALUES (1, 'n'), (6, 'n')) AS s(k, v) ON t.k = s.k "
        "WHEN NOT MATCHED THEN INSERT VALUES (s.k, s.v)",
    )
    assert kv_rows(table) == [*rows, (6, "n")]
    assert summary(table)["operation"] == "append"
    assert not orphans(tmp_path, table)
    assert not metadata_orphans(tmp_path, table)


def test_merge_on_read_merge_across_files(tmp_path: Path) -> None:
    files = [dict.fromkeys(range(i, 400, 4), "a") for i in range(4)]
    table = kv_table(tmp_path, *files)
    first_key = {
        f.file_path: int.from_bytes(f.lower_bounds[1], "little")
        for f in data_files(table)
    }

    # the changed rows of the files alternate in the order of the source
    execute(
        table,
        "MERGE INTO t USING (SELECT k + 1 AS k, 'x' AS v FROM t WHERE k < 299) AS s "
        "ON t.k = s.k WHEN MATCHED AND s.k <= 150 THEN DELETE "
        "WHEN MATCHED THEN UPDATE SET v = s.v",
    )

    rows = [(0, "a"), *((k, "x" if k < 300 else "a") for k in range(151, 400))]
    assert kv_rows(table) == rows
    expected = {
        path: [pos for pos in range(100) if 0 < first + 4 * pos < 300]
        for path, first in first_key.items()
    }
    assert deleted_positions(table) == expected


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE t SET v = 'q' WHERE k IN (1, 2, 4)",
        "MERGE INTO t USING (VALUES (1), (2), (4)) AS s(k) ON t.k = s.k "
        "WHEN MATCHED THEN UPDATE SET v = 'q'",
    ],
)
def test_merge_on_read_update_partition_specs(tmp_path: Path, statement: str) -> None:
    table = kv_table(tmp_path, {1: "p", 2: "q", 3: "p"})
    pl.delete_iceberg(table, pl.col("k") == 2)
    with table.update_spec() as update:
        update.add_identity("v")
    append_kv(table, {4: "p", 5: "q"})
    by_path = {f.file_path: f for f in data_files(table)}

    execute(table, statement)

    # key 2 stays deleted, keys 1 and 4 move to partition q
    assert kv_rows(table) == [(1, "q"), (3, "p"), (4, "q"), (5, "q")]
    (added,) = [f for f in data_files(table) if f.file_path not in by_path]
    assert (added.spec_id, added.partition[0], added.record_count) == (1, "q", 2)
    snapshot = table.current_snapshot()
    assert snapshot is not None
    new = [e for e in delete_entries(table) if e.snapshot_id == snapshot.snapshot_id]
    assert sorted(e.data_file.spec_id for e in new) == [0, 1]
    for delete_file in (e.data_file for e in new):
        data_file = by_path[delete_file.lower_bounds[FILE_PATH_ID].decode()]
        assert delete_file.spec_id == data_file.spec_id
        assert delete_file.partition == data_file.partition


@pytest.mark.parametrize("isolation", ["serializable", "snapshot"])
@pytest.mark.parametrize("mode", ["merge-on-read", "copy-on-write"])
def test_merge_on_read_merge_concurrent_delete_of_match(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, isolation: str, mode: str
) -> None:
    properties = {
        "write.merge.isolation-level": isolation,
        "write.delete.mode": mode,
    }
    table = kv_table(tmp_path, {1: "a", 2: "a"}, {3: "a"}, properties=properties)
    other = stale(table)
    before_commit(plmonkeypatch, lambda: pl.delete_iceberg(other, pl.col("k") == 1))

    # key 1 matches and does not change: once deleted, it should have been inserted
    with pytest.raises(ValidationException, match="with matched rows") as exc:
        execute(
            table,
            "MERGE INTO t USING (VALUES (1, 'b'), (3, 'b'), (4, 'b')) AS s(k, v) "
            "ON t.k = s.k WHEN MATCHED AND s.k = 3 THEN DELETE "
            "WHEN NOT MATCHED THEN INSERT VALUES (s.k, s.v)",
        )

    assert any("no rows of table 't' were merged" in n for n in exc.value.__notes__)
    assert kv_rows(table) == [(2, "a"), (3, "a")]
    assert not orphans(tmp_path, table)
    assert not metadata_orphans(tmp_path, table)


@pytest.mark.parametrize("isolation", ["serializable", "snapshot"])
@pytest.mark.parametrize("source", ["t", "registered", "t$files", "collected"])
def test_merge_on_read_merge_reads_target(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, isolation: str, source: str
) -> None:
    properties = {"write.merge.isolation-level": isolation}
    table = kv_table(tmp_path, {1: "a", 3: "a"}, properties=properties)
    other = stale(table)
    ctx = pl.SQLContext(registered=pl.scan_iceberg(stale(table))).register_catalog(
        "lake", table.catalog, default_namespace=table.name()[0], default=True
    )
    column = "record_count * 10" if source == "t$files" else "k"
    # a metadata table that was read before
    collected = ctx.execute('SELECT record_count * 10 AS k FROM "t$files"', eager=False)
    collected.collect()
    ctx.register("collected", collected)
    merge = (
        f'MERGE INTO t USING (SELECT {column} AS k FROM "{source}") AS s '
        "ON t.k = s.k + 1 WHEN NOT MATCHED THEN INSERT VALUES (s.k + 1, 'b')"
    )
    before_commit(plmonkeypatch, lambda: pl.delete_iceberg(other, pl.col("k") == 1))

    if isolation == "serializable":
        # the source read the row that is deleted
        with pytest.raises(ValidationException, match="source of the MERGE reads"):
            ctx.execute(merge)
        assert kv_rows(table) == [(3, "a")]
    else:
        ctx.execute(merge)
        assert len(kv_rows(table)) > 1
    assert not orphans(tmp_path, table)


def test_merge_on_read_isolation_of_shared_table(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    from polars.io.iceberg import _delete

    table = kv_table(tmp_path, {1: "a", 2: "a"})
    other = stale(table)
    candidate_tasks = _delete._candidate_tasks

    def refreshed(*args: Any) -> Any:
        tasks = candidate_tasks(*args)
        append_kv(other, {1: "b"})
        set_properties(other, {"write.delete.isolation-level": "snapshot"})
        # the caller's table, which the statement writes to
        table.refresh()
        return tasks

    plmonkeypatch.setattr(_delete, "_candidate_tasks", refreshed)
    with pytest.raises(ValidationException, match="added data files"):
        pl.delete_iceberg(table, pl.col("k") == 1)

    assert kv_rows(table) == [(1, "a"), (1, "b"), (2, "a")]


def test_merge_on_read_merge_empty_table(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    table = kv_table(tmp_path)
    other = stale(table)
    insert = (
        "MERGE INTO t USING (VALUES (1, '{}')) AS s(k, v) ON t.k = s.k "
        "WHEN NOT MATCHED THEN INSERT VALUES (s.k, s.v)"
    )

    def insert_and_expire() -> None:
        execute(other, insert.format("other"))
        snapshot = other.current_snapshot()
        assert snapshot is not None
        append_kv(other, {9: "other"})
        other.maintenance.expire_snapshots().by_id(snapshot.snapshot_id).commit()

    before_commit(plmonkeypatch, insert_and_expire)
    with pytest.raises(ValidationException, match="added data files"):
        execute(table, insert.format("mine"))

    assert kv_rows(table) == [(1, "other"), (9, "other")]


@pytest.mark.parametrize("object_storage", ["false", "true"])
def test_merge_on_read_merge_twice_at_once(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, object_storage: str
) -> None:
    properties = {"write.object-storage.enabled": object_storage}
    table = kv_table(tmp_path, {1: "a"}, properties=properties)
    other = stale(table)
    upsert = (
        "MERGE INTO t USING (VALUES (1, '{0}'), (2, '{0}')) AS s(k, v) ON t.k = s.k "
        "WHEN MATCHED AND s.v = 'update' THEN UPDATE SET v = s.v "
        "WHEN NOT MATCHED THEN INSERT VALUES (s.k, s.v)"
    )

    def insert() -> None:
        execute(other, upsert.format("insert"))
        # the statement keeps the isolation level it was planned with
        set_properties(other, {"write.merge.isolation-level": "snapshot"})

    before_commit(plmonkeypatch, insert)

    with pytest.raises(ValidationException, match="added data files"):
        execute(table, upsert.format("update"))

    assert kv_rows(table) == [(1, "a"), (2, "insert")]
    assert not orphans(tmp_path, table)
    assert not metadata_orphans(tmp_path, table)


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE t SET v = 'x' WHERE k = 1",
        "MERGE INTO t USING (VALUES (1, 'x')) AS s(k, v) ON t.k = s.k "
        "WHEN MATCHED THEN UPDATE SET v = s.v",
    ],
)
def test_merge_on_read_update_retry(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, statement: str
) -> None:
    table = kv_table(tmp_path, {1: "a", 2: "a"}, {8: "a", 9: "a"})
    other = stale(table)

    def unrelated_changes() -> None:
        append_kv(other, {7: "b"})
        pl.delete_iceberg(other, pl.col("k") == 9)

    before_commit(plmonkeypatch, unrelated_changes)
    execute(table, statement)

    assert kv_rows(table) == [(1, "x"), (2, "a"), (7, "b"), (8, "a")]
    # both new manifests have the sequence number of the snapshot that landed
    snapshot = table.current_snapshot()
    assert snapshot is not None
    new = [
        m
        for m in snapshot.manifests(table.io)
        if m.added_snapshot_id == snapshot.snapshot_id
    ]
    assert {m.content for m in new} == {ManifestContent.DATA, ManifestContent.DELETES}
    assert {m.sequence_number for m in new} == {snapshot.sequence_number}
    assert not orphans(tmp_path, table)
    assert not metadata_orphans(tmp_path, table)


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_merge_on_read_update_second_sink_fails(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, error: type[BaseException]
) -> None:
    from polars.io.iceberg._sink import IcebergSinkState, _HandBack

    table = kv_table(tmp_path, {1: "a", 2: "a"})
    commit = IcebergSinkState.commit

    def fails(self: IcebergSinkState, files: Any) -> Any:
        if type(self.replace_files) is _HandBack:
            # the delete file and the data file are written
            assert len(orphans(tmp_path, table)) == 2
            raise error
        return commit(self, files)

    plmonkeypatch.setattr(IcebergSinkState, "commit", fails)
    with pytest.raises(error) as exc:
        execute(table, "UPDATE t SET v = 'x' WHERE k = 1")

    (note,) = exc.value.__notes__
    assert "no rows of table 't' were updated" in note
    assert kv_rows(table) == [(1, "a"), (2, "a")]
    assert not orphans(tmp_path, table)


@pytest.mark.parametrize(
    ("storage_options", "kept"),
    [
        # no credentials: the vended ones stay
        ({"s3.endpoint": "http://localhost:9000"}, True),
        # credentials the FileIO cannot use (no FileIO property): the vended ones stay
        ({"aws_profile": "dev"}, True),
        # the user's credentials replace the vended ones as a whole
        ({"s3.access-key-id": "user", "s3.secret-access-key": "secret"}, False),
        ({"aws_access_key_id": "user", "aws_secret_access_key": "secret"}, False),
        ({"client.access-key-id": "user"}, False),
        ({"s3.role-arn": "arn:aws:iam::1:role/r"}, False),
        ({"adls.sas-token.acc.dfs.core.windows.net": "sas"}, False),
        # PyIceberg cannot read a duration with a unit
        ({"connect_timeout": "500ms", "timeout": "30s"}, True),
    ],
)
def test_file_io_properties_credentials(
    storage_options: dict[str, str], kept: bool
) -> None:
    from polars.io.iceberg._sink import _file_io_properties, _file_io_user_properties

    vended = {
        "s3.access-key-id": "vended",
        "s3.secret-access-key": "vended-secret",
        "s3.session-token": "session",
        "s3.session-token-expires-at-ms": "1",
        "s3.anonymous": "false",
        "s3.region": "local-01",
        # a catalog property, not a credential of the FileIO
        "token": "catalog-token",
    }
    user = _file_io_user_properties(storage_options)
    properties = {**_file_io_properties(vended, user), **user}
    if kept:
        assert properties == {**vended, **user}
    else:
        # expiries stay: PyArrow needs one with a GCS token
        assert properties == {
            "s3.session-token-expires-at-ms": "1",
            "s3.region": "local-01",
            "token": "catalog-token",
            **user,
        }
    assert "s3.connect-timeout" not in properties
    assert "s3.request-timeout" not in properties
    # object store keys reach the FileIO under its own names
    if "aws_access_key_id" in storage_options:
        assert properties["s3.access-key-id"] == "user"
        assert properties["s3.secret-access-key"] == "secret"
