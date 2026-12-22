"""
Tests for `scan_iceberg` on a metadata file, loaded by the `polars_iceberg` plugin.

Iceberg semantics are covered by `test_iceberg.py` and `test_iceberg_plugin.py`.
"""

from __future__ import annotations

import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable

    from tests.conftest import PlMonkeyPatch
    from tests.unit.io.cloud.conftest import CountingS3

pytest.importorskip("polars_iceberg")
pytest.importorskip("pyiceberg")

import polars_iceberg
import pyarrow as pa
import pyarrow.parquet as pq
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema as IcebergSchema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.types import (
    DecimalType,
    DoubleType,
    FloatType,
    LongType,
    NestedField,
    StringType,
)

import polars.io.iceberg._cache as iceberg_cache
import polars.io.iceberg._dataset as iceberg_dataset
from tests.unit.io.cloud.conftest import REGION, SECRET_KEY, s3  # noqa: F401
from tests.unit.io.test_iceberg import (
    _add_position_deletes,
    _TableDataAllTypes,
    format_file_uri_iceberg,
    new_iceberg_table,
    sqlcatalog_uses_null_pool_connections,  # noqa: F401
)

pytestmark = [
    pytest.mark.write_disk,
    pytest.mark.skipif(
        "polars.io_plugin.iceberg.v2" not in polars_iceberg._polars_io_plugin_ids,
        reason="polars_iceberg without iceberg.v2",
    ),
]

PLANNER = "POLARS_ICEBERG_PLANNER"
# What a query on a metadata path does, by who loads and plans.
RUST = ["rust load", "rust plan"]
PYICEBERG_LOAD = ["pyiceberg load", "plugin plan"]
PYICEBERG = ["pyiceberg load"]


@pytest.fixture(autouse=True)
def steps(plmonkeypatch: PlMonkeyPatch) -> list[str]:
    """Records which loader and planner a query uses."""
    steps: list[str] = []

    def record(target: Any, name: str, step: str) -> None:
        function = getattr(target, name)

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            steps.append(step)
            return function(*args, **kwargs)

        plmonkeypatch.setattr(target, name, wrapper)

    record(iceberg_dataset, "open_table", "rust load")
    record(iceberg_dataset, "load_static_table", "pyiceberg load")
    record(iceberg_dataset, "plugin_scan", "plugin plan")
    record(iceberg_dataset, "table_storage", "rust plan")
    plmonkeypatch.delenv(PLANNER, raising=False)
    return steps


def _local(location: str) -> Path:
    return Path(location.removeprefix("file://"))


def _edited(tbl: Any, edit: Callable[[dict[str, Any]], None]) -> str:
    """Write an edited copy of the table metadata and return its path."""
    path = _local(tbl.metadata_location)
    metadata = json.loads(path.read_text())
    edit(metadata)
    # A new path: metadata files are cached.
    path = path.with_name(f"{uuid.uuid4()}.metadata.json")
    path.write_text(json.dumps(metadata))
    return str(path)


def _copy(tbl: Any) -> str:
    return _edited(tbl, lambda _: None)


def _table(tmp_path: Path, n: int = 1, **kwargs: Any) -> Any:
    """A table with the rows `0..n` of `a`, each in its own manifest."""
    tmp_path.mkdir(exist_ok=True)
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType())), **kwargs
    )
    for i in range(n):
        tbl.append(pa.table({"a": [i]}))
    return tbl


def test_rust_load_types(tmp_path: Path, steps: list[str]) -> None:
    data = _TableDataAllTypes.new()
    tbl, _ = new_iceberg_table(tmp_path, schema=data.iceberg_schema)
    tbl.append(data.arrow_table)
    lf = pl.scan_iceberg(_copy(tbl))
    assert lf.collect_schema() == data.polars_df.schema
    assert_frame_equal(lf.collect(), data.polars_df)
    assert steps == RUST


@pytest.mark.parametrize(
    ("planner", "plugin", "reader", "expect"),
    [
        (None, "v2", None, "load: plugin, plan: plugin, read: native"),
        ("plugin", "v2", None, "load: plugin, plan: plugin, read: native"),
        ("pyiceberg-load", "v2", None, "load: pyiceberg, plan: plugin, read: native"),
        ("pyiceberg", "v2", None, "load: pyiceberg, plan: pyiceberg, read: native"),
        (None, "v1", None, "load: pyiceberg, plan: plugin, read: native"),
        (None, None, None, "load: pyiceberg, plan: pyiceberg, read: native"),
        (
            None,
            "v2",
            "pyiceberg",
            "load: pyiceberg, plan: pyiceberg, read: pyiceberg",
        ),
    ],
)
def test_rust_load_setting(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    planner: str | None,
    plugin: str | None,
    reader: Any,
    expect: str,
) -> None:
    # Planned here, as another process may have another plugin.
    path = _copy(_table(tmp_path))
    plan = pickle.dumps(pl.scan_iceberg(path, reader_override=reader))
    if planner is not None:
        plmonkeypatch.setenv(PLANNER, planner)
    if plugin == "v1":
        ids = ("polars.io_plugin.iceberg.v1",)
        plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", ids)
    elif plugin is None:
        plmonkeypatch.setitem(sys.modules, "polars_iceberg", None)
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()

    lf = pickle.loads(plan)
    if plugin is None:
        with pytest.warns(pl.exceptions.PerformanceWarning, match="install it with"):
            out = lf.collect()
    else:
        out = lf.collect()
    assert out.rows() == [(0,)]
    err = capfd.readouterr().err
    assert [line for line in err.splitlines() if "load: " in line] == [
        f"IcebergScanResolver: to_dataset_scan(): {expect}"
    ]


def test_rust_load_scope(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, steps: list[str]
) -> None:
    tbl = _table(tmp_path, 2)
    path = _copy(tbl)
    first = tbl.snapshots()[0].snapshot_id
    both = [(0,), (1,)]
    options: list[tuple[dict[str, Any], list[tuple[int]], bool]] = [
        ({}, both, True),
        ({"snapshot_id": first}, [(0,)], True),
        ({"reader_override": "native"}, both, True),
        ({"storage_options": {"max_retries": 1}}, both, True),
        ({"from_snapshot_id_exclusive": first}, [(1,)], True),
        ({"to_snapshot_id_inclusive": first}, [(0,)], True),
        ({"use_metadata_statistics": False}, both, True),
        ({"use_pyiceberg_filter": False}, both, True),
        ({"fast_deletion_count": True}, both, True),
        ({"reader_override": "pyiceberg"}, both, False),
        (
            {"storage_options": {"py-io-impl": "pyiceberg.io.pyarrow.PyArrowFileIO"}},
            both,
            False,
        ),
    ]
    for kwargs, rows, rust in options:
        steps.clear()
        assert sorted(pl.scan_iceberg(path, **kwargs).collect().rows()) == rows
        assert steps == RUST if rust else "rust load" not in steps, kwargs

    plain = _local(path)
    (plain.parent / "sub").mkdir()
    for other, rust in [(tbl, False), (f"{plain.parent}/sub/../{plain.name}", True)]:
        steps.clear()
        assert pl.scan_iceberg(other).collect().height == 2
        assert steps == RUST if rust else "rust load" not in steps

    plmonkeypatch.setenv("POLARS_ICEBERG_READER_OVERRIDE", "pyiceberg")
    steps.clear()
    assert pl.scan_iceberg(path).collect().height == 2
    assert "rust load" not in steps


def test_rust_load_options(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, steps: list[str]
) -> None:
    spec = PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "p"))
    tbl = _table(tmp_path, 3, partition_spec=spec)
    path = _copy(tbl)

    def rows(**kwargs: Any) -> list[tuple[int]]:
        return pl.scan_iceberg(path, **kwargs).filter(pl.col("a") == 1).collect().rows()

    # A query fails if it opens a file that is not there.
    plmonkeypatch.setenv("POLARS_ICEBERG_METADATA_FILE_CACHE_MB", "0")
    snapshot = tbl.current_snapshot()
    assert snapshot is not None
    manifest = min(snapshot.manifests(tbl.io), key=lambda m: m.sequence_number)
    data = next(iter(tbl.scan(row_filter="a == 0").plan_files())).file.file_path
    # Without the filter, the engine still skips the data file by its statistics.
    no_filter: dict[str, Any] = {"use_pyiceberg_filter": False}
    for removed, skips_it, reads_it in [
        (manifest.manifest_path, {"fast_deletion_count": True}, no_filter),
        (data, no_filter, {"use_metadata_statistics": False}),
    ]:
        file = _local(removed)
        content = file.read_bytes()
        file.unlink()
        assert rows() == rows(**skips_it) == [(1,)]
        with pytest.raises(FileNotFoundError):
            rows(**reads_it)
        file.write_bytes(content)

    # A count from metadata does not open the position delete file.
    deleted = _table(tmp_path / "deletes", 2)
    (task, _) = deleted.scan().plan_files()
    deleted = _add_position_deletes(deleted, {task.file.file_path: [0]})
    (delete_file,) = {
        d.file_path for t in deleted.scan().plan_files() for d in t.delete_files
    }
    _local(delete_file).unlink()
    count = pl.scan_iceberg(_copy(deleted), fast_deletion_count=True).select(pl.len())
    assert count.collect().item() == 1
    with pytest.raises(FileNotFoundError):
        pl.scan_iceberg(_copy(deleted)).select(pl.len()).collect()

    with pytest.raises(ValueError, match="not a parent ancestor"):
        pl.scan_iceberg(path, from_snapshot_id_exclusive=1).collect()
    with pytest.raises(ValueError, match="requires an Iceberg v3"):
        pl.scan_iceberg(path, row_lineage=True).collect_schema()
    assert "pyiceberg load" not in steps


def _history(tmp_path: Path, **kwargs: Any) -> tuple[Any, list[int], list[datetime]]:
    """
    Snapshots 0, 1 and 2 of `a`, tag `t0`, branch `b1`; `a` is then renamed to `b`.

    Returns the table, the snapshot IDs and the time of each commit.
    """
    tbl = _table(tmp_path, 0, **kwargs)
    times = []
    for i in range(3):
        time.sleep(0.002)
        tbl.append(pa.table({"a": [i]}))
        # The commit time, not the clock's: the clock can step back.
        ms = tbl.metadata.last_updated_ms
        times.append(datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=ms))
    ids = [s.snapshot_id for s in tbl.snapshots()]
    tbl.manage_snapshots().create_tag(ids[0], "t0").create_branch(ids[1], "b1").commit()
    with tbl.update_schema() as update:
        update.rename_column("a", "b")
    return tbl, ids, times


def test_rust_load_versions(
    tmp_path: Path,
    s3: CountingS3,  # noqa: F811
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    steps: list[str],
) -> None:
    from pyiceberg.table import StaticTable

    tbl, ids, times = _history(tmp_path)
    # The second snapshot is current again, then the third expires.
    tbl.manage_snapshots().rollback_to_snapshot(ids[1]).commit()
    tbl.maintenance.expire_snapshots().by_id(ids[2]).commit()
    path = tbl.metadata_location
    before = times[0] - timedelta(days=1)

    def result(source: Any, **kwargs: Any) -> Any:
        try:
            lf = pl.scan_iceberg(source, **kwargs)
            return lf.collect_schema(), sorted(lf.collect().rows())
        except ValueError as e:
            return str(e).split("\n")[0]

    versions: list[dict[str, Any]] = [
        {"ref": "t0"},
        {"ref": "b1"},
        {"ref": "main"},
        {"ref": "x"},
        {"as_of": times[0]},
        {"as_of": times[1]},
        {"as_of": times[2]},
        {"as_of": times[2].replace(tzinfo=None) + timedelta(days=1)},
        {"as_of": before.date()},
        {"as_of": times[0], "ref": "main"},
    ]
    for kwargs in versions:
        expected = result(StaticTable.from_metadata(path), **kwargs)
        steps.clear()
        assert result(path, **kwargs) == expected, kwargs
        assert steps == (RUST if isinstance(expected, tuple) else ["rust load"])
    assert result(path, as_of=times[2]) == (
        f"iceberg table history at {times[2]} is not available: "
        f"snapshot {ids[2]}, current then, has expired"
    )

    # A ref reads no other metadata file, a time the one current then.
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    pl.scan_iceberg(path, ref="t0").collect()
    pl.scan_iceberg(path, as_of=times[0]).collect()
    reads = [line for line in capfd.readouterr().err.splitlines() if "older" in line]
    assert len(reads) == 1
    assert reads[0].endswith(tbl.metadata.metadata_log[1].metadata_file)
    created = tbl.metadata.metadata_log[0]
    _local(created.metadata_file).unlink()
    created_at = datetime.fromtimestamp(created.timestamp_ms / 1000, UTC)
    with pytest.raises(ValueError, match=r"metadata file .* could not be read"):
        pl.scan_iceberg(path, as_of=created_at).collect()

    # The signature of a URL is not shown.
    url = f"{s3.endpoint}/old.json"
    signed = f"{url}?sig=s3cr3t"
    path = _edited(
        tbl, lambda m: m["metadata-log"][0].update({"metadata-file": signed})
    )
    sources: list[Any] = [path, StaticTable.from_metadata(path)]
    for source in sources:
        capfd.readouterr()
        with pytest.raises(ValueError, match=rf"{url} could not be read") as e:
            pl.scan_iceberg(source, as_of=created_at).collect()
        lines = traceback.format_exception(e.value)
        assert not any(signed in line for line in lines)
        log = capfd.readouterr().err.splitlines()
        assert not any(signed in s for s in log if s.startswith("iceberg:"))


@pytest.mark.parametrize("codec", ["deflate", "bzip2"])
def test_rust_load_branch_schema(tmp_path: Path, codec: str, steps: list[str]) -> None:
    tbl, _, _ = _history(tmp_path, properties={"write.avro.compression-codec": codec})
    with tbl.update_schema() as update:
        update.add_column("c", LongType())
    path = tbl.metadata_location
    expected = pl.DataFrame(
        {"b": [0, 1], "c": [None, None]}, schema={"b": pl.Int64, "c": pl.Int64}
    )
    lf = pl.scan_iceberg(path, ref="b1")
    # The plugin plans no bzip2 manifests: PyIceberg plans with the branch's schema.
    assert_frame_equal(lf.collect(), expected, check_row_order=False)
    assert steps == ([*RUST, *PYICEBERG] if codec == "bzip2" else RUST)
    # A scan of a `Table` pickles as its metadata file, with the snapshot and schema.
    lf = pl.scan_iceberg(tbl, ref="b1")
    lf.collect_schema()
    steps.clear()
    out = pickle.loads(pickle.dumps(lf)).collect()
    assert_frame_equal(out, expected, check_row_order=False)
    assert steps[:2] == RUST


def test_rust_load_pickled_table_keeps_its_schema_check(
    tmp_path: Path, steps: list[str]
) -> None:
    # A `Table` is pickled as the path of its metadata file.
    tbl = _table(tmp_path)
    lf = pl.scan_iceberg(tbl)
    lf.collect_schema()
    assert pickle.loads(pickle.dumps(lf)).collect().rows() == [(0,)]
    with tbl.update_schema() as update:
        update.rename_column("a", "b")
    with pytest.raises(pl.exceptions.ComputeError, match="schema"):
        pickle.loads(pickle.dumps(lf)).collect()
    assert "rust load" not in steps


def test_rust_load_paths(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, steps: list[str]
) -> None:
    name = "v1.metadata.json"
    for i in range(2):
        (tmp_path / f"t{i}").mkdir()
        tbl = _table(tmp_path / f"t{i}", i + 1)
        for directory in [f"cwd{i}/metadata", f"{i}/a%20b"]:
            (tmp_path / directory).mkdir(parents=True)
            metadata = _local(tbl.metadata_location).read_bytes()
            (tmp_path / directory / name).write_bytes(metadata)

    # A relative path is resolved when the table is loaded.
    plmonkeypatch.chdir(tmp_path / "cwd0")
    lf = pl.scan_iceberg(f"metadata/{name}")
    plmonkeypatch.chdir(tmp_path / "cwd1")
    assert lf.collect().height == 2

    for i in range(2):
        path = tmp_path / f"{i}" / "a%20b" / name
        for location in [str(path), format_file_uri_iceberg(path)]:
            assert pl.scan_iceberg(location).collect().height == i + 1
    assert steps == RUST * 5


def test_rust_load_refused_plan(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, steps: list[str]
) -> None:
    codec = {"write.avro.compression-codec": "bzip2"}
    tbl = _table(tmp_path, 2, properties=codec)
    path = _copy(tbl)
    lf = pl.scan_iceberg(path)
    lf.collect_schema()
    # PyIceberg gets the metadata that the plugin has read.
    Path(path).unlink()
    assert lf.collect().height == 2
    assert steps == [*RUST, *PYICEBERG]
    # Planned as before: the plugin isn't asked again.
    assert lf.collect().height == 2
    assert steps == [*RUST, *PYICEBERG]
    # Another request.
    assert lf.filter(pl.col("a") == 1).collect().height == 1
    assert steps == [*RUST, *PYICEBERG, "rust plan"]

    plmonkeypatch.setenv(PLANNER, "plugin")
    with pytest.raises(NotImplementedError, match="Avro codec 'bzip2'"):
        pl.scan_iceberg(_copy(tbl)).collect()


def test_rust_load_refused_load(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, steps: list[str]
) -> None:
    tbl = _table(tmp_path)
    for properties, reason in [
        (
            {"py-io-impl": "pyiceberg.io.pyarrow.PyArrowFileIO"},
            "storage settings in the table properties",
        ),
        ({"schema.name-mapping.default": "{"}, "schema.name-mapping.default"),
    ]:
        path = _edited(tbl, lambda m, p=properties: m["properties"].update(p))  # type: ignore[misc]
        steps.clear()
        lf = pl.scan_iceberg(path)
        assert lf.collect_schema() == {"a": pl.Int64}
        assert lf.collect().rows() == [(0,)]
        assert steps == ["rust load", *PYICEBERG_LOAD]

        with plmonkeypatch.context() as mp:
            mp.setenv(PLANNER, "plugin")
            for scan in [lf, pl.scan_iceberg(path)]:
                with pytest.raises(NotImplementedError, match="pyiceberg-load") as e:
                    scan.collect()
                assert reason in str(e.value)

    # A setting of another storage.
    path = _edited(tbl, lambda m: m["properties"].update({"s3.region": "eu-west-1"}))
    steps.clear()
    assert pl.scan_iceberg(path).collect().rows() == [(0,)]
    assert steps == RUST


def test_rust_load_refused_load_keeps_the_pin(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, steps: list[str]
) -> None:
    plmonkeypatch.setenv("POLARS_ICEBERG_METADATA_FILE_CACHE_MB", "0")
    io_impl = {"py-io-impl": "pyiceberg.io.pyarrow.PyArrowFileIO"}
    tbl = _table(tmp_path, 2, properties=io_impl)
    # A schema newer than the head snapshot's.
    with tbl.update_schema() as update:
        update.add_column("b", LongType())
    path = _copy(tbl)
    lf = pl.scan_iceberg(path, ref="main")
    assert lf.collect_schema() == {"a": pl.Int64, "b": pl.Int64}
    # The file now holds a later snapshot and schema.
    with tbl.update_schema() as update:
        update.add_column("c", LongType())
    tbl.append(pa.table({"a": [2], "b": pa.array([None], pa.int64()), "c": [2]}))
    Path(path).write_bytes(_local(tbl.metadata_location).read_bytes())
    for scan in [lf, pickle.loads(pickle.dumps(lf))]:
        assert sorted(scan.collect().rows()) == [(0, None), (1, None)]
    assert steps[:2] == ["rust load", "pyiceberg load"]


def test_rust_load_filters_one_scan(tmp_path: Path, steps: list[str]) -> None:
    # PyArrow's text can't hold the name.
    schema = IcebergSchema(
        NestedField(1, "a!", LongType()), NestedField(2, "b", StringType())
    )
    tbl, _ = new_iceberg_table(tmp_path, schema=schema)
    for i in range(3):
        tbl.append(pa.table({"a!": [i], "b": [str(i)]}))
    lf = pl.scan_iceberg(_copy(tbl))
    a = pl.col("a!")
    for i in range(3):
        assert lf.filter(a == i).collect().rows() == [(i, str(i))]
    joined = lf.filter(a == 0).join(lf.filter(a == 2), how="cross").collect()
    assert joined.rows() == [(0, "0", 2, "2")]
    # The part on `b` has no Iceberg expression.
    out = lf.filter(a > 0, pl.col("b").str.contains("2")).collect()
    assert out.rows() == [(2, "2")]
    assert steps.count("rust load") == 1
    assert "pyiceberg load" not in steps

    steps.clear()
    lf = pl.scan_iceberg(_copy(tbl))

    def query(i: int) -> bool:
        return lf.filter(a == i % 3).collect().rows() == [(i % 3, str(i % 3))]

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(query, range(24)))
    assert steps.count("rust load") == 1


@pytest.mark.parametrize("field_ids", [True, False])
def test_rust_load_files_opened(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    steps: list[str],
    field_ids: bool,
) -> None:
    schema = IcebergSchema(
        NestedField(1, "a", LongType()),
        NestedField(2, "x", DoubleType()),
        NestedField(3, "f", FloatType()),
    )
    spec = PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "p"))
    kwargs: dict[str, Any] = {"partition_spec": spec} if field_ids else {}
    tbl, catalog = new_iceberg_table(tmp_path, schema=schema, **kwargs)
    for i in range(3):
        path = tmp_path / f"{i}.parquet"
        df = pa.table({"a": [i], "x": [i / 2], "f": pa.array([i / 10], pa.float32())})
        pq.write_table(df, path)
        if field_ids:
            tbl.append(df)
        else:
            tbl.add_files([format_file_uri_iceberg(path)])
    with tbl.update_schema() as update:
        update.rename_column("a", "b")
    tbl = catalog.load_table(tbl.name())
    path_ = _copy(tbl)
    b, x, f = pl.col("b"), pl.col("x"), pl.col("f")

    # A query fails if it opens a file that is not there.
    plmonkeypatch.setenv("POLARS_ICEBERG_METADATA_FILE_CACHE_MB", "0")
    files = [_local(t.file.file_path) for t in tbl.scan().plan_files()]
    files.sort(key=lambda path: pq.read_table(path).column(0)[0].as_py())
    snapshot = tbl.current_snapshot()
    assert snapshot is not None
    manifests = snapshot.manifests(tbl.io) if field_ids else []
    manifests.sort(key=lambda m: m.sequence_number)
    files += [_local(m.manifest_path) for m in manifests]
    contents = [path.read_bytes() for path in files]
    for predicate, read, read_manifests in [
        (b == 1, [1], [1]),
        (b > 1, [2], [2]),
        (b.is_in([0, 2]), [0, 2], [0, 2]),
        (b.is_in([1, None]), [1], [1]),
        (b.is_in([1], nulls_equal=True), [1], [1]),
        (b.eq_missing(1), [1], [1]),
        ((b < 1) | (b == 2), [0, 2], [0, 2]),
        ((b >= 1) & (x.sin() < 2), [1, 2], [1, 2]),
        (~(b == 1), [0, 2], [0, 1, 2]),
        (b == 7, [], []),
        ((b < 2) & (f == pl.lit(0.1, pl.Float32)), [1], [0, 1]),
        ((b < 2) & (f < 0.1), [0], [0, 1]),
    ]:
        for i, path in enumerate(files):
            path.unlink(missing_ok=True)
            if i in read or i - 3 in read_manifests:
                path.write_bytes(contents[i])
        out = pl.scan_iceberg(path_).filter(predicate).collect()
        assert out["b"].sort().to_list() == read, str(predicate)
    assert "pyiceberg load" not in steps


def test_rust_load_reused_name(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    steps: list[str],
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "k", LongType())
        ),
    )
    for i in range(2):
        file = tmp_path / f"{i}.parquet"
        pq.write_table(pa.table({"a": [i], "k": [10 * i]}), file)
        tbl.add_files([format_file_uri_iceberg(file)])
    with tbl.update_schema() as update:
        update.rename_column("a", "b")
    with tbl.update_schema() as update:
        update.add_column("a", LongType())
    path, b, k = _copy(tbl), pl.col("b"), pl.col("k")
    message = "not using the file statistics"
    # The statistics of `b` are those of the files' `a`, now another column.
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    assert pl.scan_iceberg(path).filter(b.is_null()).collect().height == 2
    assert pl.scan_iceberg(path).select(b.null_count()).collect().item() == 2
    assert message in capfd.readouterr().err

    # Without the renamed field, no statistics are those of another column.
    with tbl.update_schema(allow_incompatible_changes=True) as update:
        update.delete_column("b")
    without = _copy(tbl)
    assert pl.scan_iceberg(without).filter(pl.col("a") == 1).collect().height == 1
    assert message not in capfd.readouterr().err

    # Those of `k` are used: a query fails if it opens a file that is not there.
    (tmp_path / "0.parquet").unlink()
    for predicate in [k == 10, (k == 10) & b.is_null(), (k > 5) & (pl.col("a") == 1)]:
        assert pl.scan_iceberg(path).filter(predicate).collect()["k"].to_list() == [10]
    assert "pyiceberg load" not in steps


@pytest.mark.parametrize("planner", ["", "pyiceberg-load", "pyiceberg"])
def test_rust_load_pickled_scan_checks_the_schema(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, steps: list[str], planner: str
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "b", LongType())
        ),
    )
    tbl.append(pa.table({"a": [1], "b": [2]}))
    path = _copy(tbl)
    lf = pl.scan_iceberg(path)
    assert lf.collect_schema().names() == ["a", "b"]
    pickled = pickle.dumps(lf)
    assert "pyiceberg load" not in steps
    plmonkeypatch.setenv(PLANNER, planner)
    assert pickle.loads(pickled).select("a").collect().item() == 1

    # Another table state in the same file, with the names swapped.
    for old, new in [("a", "x"), ("b", "a"), ("x", "b")]:
        with tbl.update_schema() as update:
            update.rename_column(old, new)
    shutil.copy(_copy(tbl), path)
    # As in another process, which has not cached the file.
    plmonkeypatch.setattr(iceberg_cache, "_global_metadata_file_cache", None)
    with pytest.raises(pl.exceptions.ComputeError, match="schema changed"):
        pickle.loads(pickled).select("a").collect()


def test_rust_load_schema_reads_the_metadata_file(
    tmp_path: Path, steps: list[str]
) -> None:
    tbl = _table(tmp_path)
    _local(tbl.current_snapshot().manifest_list).unlink()
    path = _copy(tbl)
    lf = pl.scan_iceberg(path)
    assert lf.collect_schema() == {"a": pl.Int64}
    assert steps == ["rust load"]
    with pytest.raises(FileNotFoundError):
        lf.collect()
    # No fallback.
    assert steps == RUST


def test_rust_load_errors(tmp_path: Path, steps: list[str]) -> None:
    path = _copy(_table(tmp_path))
    missing = path.replace(".metadata.json", "-missing.metadata.json")
    denied = _copy(_table(tmp_path / "d", name="d")) if os.name == "posix" else None
    corrupt = path.replace(".metadata.json", "-corrupt.metadata.json")
    Path(corrupt).write_text("{")

    for snapshot_id in [1, 2**63]:
        with pytest.raises(ValueError, match="snapshot"):
            pl.scan_iceberg(path, snapshot_id=snapshot_id).collect()
    with pytest.raises(FileNotFoundError):
        pl.scan_iceberg(missing).collect()
    if denied is not None and os.geteuid() != 0:
        Path(denied).chmod(0)
        with pytest.raises(PermissionError):
            pl.scan_iceberg(denied).collect()
    with pytest.raises(Exception, match=r"(?i)json|eof"):
        pl.scan_iceberg(corrupt).collect()
    # No fallback.
    assert "pyiceberg load" not in steps


def test_rust_load_s3(
    s3: CountingS3,  # noqa: F811
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    steps: list[str],
) -> None:
    # Credentials come from the default provider only.
    for var in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_REGION"):
        plmonkeypatch.delenv(var, raising=False)
    plmonkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "absent"))
    plmonkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "absent"))

    def provider(key: str) -> pl.Config:
        keys = {"aws_access_key_id": key, "aws_secret_access_key": SECRET_KEY}
        return pl.Config(default_credential_provider=lambda: (keys, None))

    signers = []

    def record(environ: dict[str, Any]) -> None:
        credential = environ["HTTP_AUTHORIZATION"].partition("Credential=")[2]
        signers.append(credential.partition("/")[0])

    tbl = _table(tmp_path)
    _local(tbl.metadata_location).unlink()
    metadata = tbl.metadata.model_dump(mode="json", by_alias=True, exclude_none=True)
    # Without a UUID it isn't cached.
    (snapshot,) = metadata["snapshots"]
    manifest_list = _local(snapshot["manifest-list"]).read_bytes()
    s3.client.put_object(Bucket="bucket", Key="snap.avro", Body=manifest_list)
    snapshot["manifest-list"] = "s3://bucket/snap.avro"
    locations = []
    for properties in [{}, {"s3.region": REGION}]:
        key = f"{uuid.uuid4()}.metadata.json"
        body = json.dumps(metadata | {"properties": properties})
        s3.client.put_object(Bucket="bucket", Key=key, Body=body)
        locations.append(f"s3://bucket/{key}")
    s3.on_request = record

    options = {"aws_endpoint_url": s3.endpoint, "aws_region": "eu-west-1"}
    lf = pl.scan_iceberg(locations[0], storage_options=options)
    with provider("first"):
        assert lf.collect().rows() == [(0,)]
    assert set(signers) == {"first"}
    signers.clear()
    # Planned with the provider of now.
    with provider("second"):
        assert lf.filter(pl.col("a") == 0).collect().rows() == [(0,)]
    assert set(signers) == {"second"}
    assert steps == [*RUST, "rust plan"]

    # PyIceberg also uses the region of the table.
    plmonkeypatch.setenv(PLANNER, "plugin")
    options.pop("aws_region")
    with (
        provider("first"),
        pytest.raises(NotImplementedError, match="storage settings in the table"),
    ):
        pl.scan_iceberg(locations[1], storage_options=options).collect()
    # The user's region replaces it.
    options["aws_region"] = "eu-west-1"
    steps.clear()
    lf = pl.scan_iceberg(locations[1], storage_options=options)
    with provider("first"):
        assert lf.collect().rows() == [(0,)]
    assert steps == RUST


def test_rust_load_without_pyiceberg(tmp_path: Path) -> None:
    path = _copy(_table(tmp_path, 2))
    refused = _copy(
        _table(tmp_path / "r", properties={"write.avro.compression-codec": "bzip2"})
    )
    code = f"""
import sys

class Block:
    def find_spec(self, name, path=None, target=None):
        if name.partition(".")[0] in ("pyiceberg", "pyarrow"):
            raise ModuleNotFoundError(f"No module named {{name!r}}", name=name)

sys.meta_path.insert(0, Block())
import polars as pl

lf = pl.scan_iceberg({path!r})
assert lf.collect_schema() == {{"a": pl.Int64}}
assert lf.filter(pl.col("a") == 1).collect().rows() == [(1,)]
assert lf.select(pl.len(), pl.col("a").max()).collect().rows() == [(2, 1)]
try:
    pl.scan_iceberg({refused!r}).collect()
except ModuleNotFoundError as e:
    assert "bzip2" in str(e) and "pip install pyiceberg" in str(e), e
else:
    raise AssertionError
"""
    subprocess.run([sys.executable, "-c", code], check=True, timeout=120)


def test_rust_load_float_filters(tmp_path: Path, steps: list[str]) -> None:
    # Planned or not by the filter, the rows are the same.
    schema = IcebergSchema(
        NestedField(1, "f", FloatType()),
        NestedField(2, "g", DoubleType()),
        NestedField(3, "d", DecimalType(9, 2)),
    )
    tbl, _ = new_iceberg_table(tmp_path, schema=schema)
    values = [0.1, math.nan, -0.0, None, 1e30]
    for v in values:
        tbl.append(
            pa.table(
                {"f": pa.array([v], pa.float32()), "g": pa.array([v], pa.float64())}
            )
        )
    lf = pl.scan_iceberg(_copy(tbl))
    df = lf.collect()
    for c in [pl.col("f"), pl.col("g")]:
        for predicate in [c == 0.1, c > 0.5, c.is_nan(), c == 0.0, c.ne_missing(0.1)]:
            out = lf.filter(predicate).collect()
            assert_frame_equal(out, df.filter(predicate), check_row_order=False)
    # Not answered by skipping all files.
    with pytest.raises(pl.exceptions.InvalidOperationError, match="is_nan"):
        lf.filter(pl.col("d").is_nan()).collect()
    assert "pyiceberg load" not in steps
