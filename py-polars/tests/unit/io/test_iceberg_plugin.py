"""
Tests for Iceberg scan planning with the `polars_iceberg` plugin.

These cover the plumbing (plugin ID handshake and refusal, host storage, errors) and
behaviour specific to the plugin planner. Iceberg semantics are covered by re-running
the main Iceberg test suite with the plugin planner (`test_iceberg_plugin_suite.py`).
"""

from __future__ import annotations

import functools
import importlib.metadata
import io
import json
import math
import operator
import os
import pickle
import re
import struct
import subprocess
import sys
import uuid
import warnings
from collections import Counter
from datetime import timedelta
from decimal import Decimal
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

import polars as pl
import polars._plr as plr
from polars._utils.various import parse_version
from polars._utils.wrap import wrap_df
from polars.exceptions import ComputeError
from polars.io.iceberg._utils import _normalize_windows_iceberg_file_uri
from polars.testing import assert_frame_equal

if TYPE_CHECKING:
    from collections.abc import Callable

    from polars._typing import EngineType
    from tests.conftest import PlMonkeyPatch

pytest.importorskip("polars_iceberg")
pytest.importorskip("pyiceberg")

import polars_iceberg
import pyarrow as pa
from pyiceberg.manifest import FileFormat
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema as IcebergSchema
from pyiceberg.transforms import IdentityTransform
from pyiceberg.typedef import Record
from pyiceberg.types import (
    DecimalType,
    DoubleType,
    FixedType,
    IntegerType,
    LongType,
    NestedField,
    StringType,
    TimestampType,
    TimestamptzType,
)

from tests.unit.io.test_iceberg import (
    EQUALITY_FIXTURES,
    _add_equality_deletes,
    _add_position_deletes,
    _append_hand_built_data_file,
    _deletion_vector_blob,
    _keys,
    _lineage_table,
    format_file_uri_iceberg,
    new_iceberg_scan_resolver,
    new_iceberg_table,
    sqlcatalog_uses_null_pool_connections,  # noqa: F401
)

pytestmark = pytest.mark.write_disk

# Pip requirements as they appear in error messages.
POLARS = f"polars=={importlib.metadata.version('polars')}"
PLUGIN = f"polars_iceberg=={importlib.metadata.version('polars_iceberg')}"

ID_V1 = "polars.io_plugin.iceberg.v1"
ID_V2 = "polars.io_plugin.iceberg.v2"

# Released plugins without `iceberg.v2` refuse equality deletes (CI also tests 0.1.1).
requires_plugin_v2 = pytest.mark.skipif(
    ID_V2 not in polars_iceberg._polars_io_plugin_ids,
    reason="polars_iceberg without iceberg.v2",
)

# Released plugins before 0.2.0 lack the #31495 pruning fix.
requires_plugin_0_2 = pytest.mark.skipif(
    parse_version(importlib.metadata.version("polars_iceberg")) < (0, 2),
    reason="polars_iceberg before 0.2.0",
)


@pytest.fixture(autouse=True)
def _plugin_planner(plmonkeypatch: PlMonkeyPatch) -> None:
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "plugin")


TEST_DF = pl.DataFrame(
    {
        "a": pl.Series([1, 2, 3, 4, 5], dtype=pl.Int64),
        "b": pl.Series(["x", "y", "z", None, "w"], dtype=pl.String),
    }
)


def _new_table(tmp_path: Path, name: str = "table") -> Any:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "b", StringType()),
        ),
        name=name,
    )
    tbl.append(TEST_DF.to_arrow())
    return tbl


@pytest.fixture
def table(tmp_path: Path) -> Any:
    return _new_table(tmp_path)


@pytest.fixture
def metadata_path(table: Any) -> str:
    """Metadata location of a table holding `TEST_DF`."""
    return str(table.metadata_location)


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_iceberg_plugin_collect(metadata_path: str, engine: str) -> None:
    lf = pl.scan_iceberg(metadata_path)
    assert_frame_equal(lf.collect(engine=engine), TEST_DF)  # type: ignore[call-overload]


def test_iceberg_plugin_one_blocking_thread(metadata_path: str) -> None:
    # Planning holds the only blocking thread while the plugin reads.
    out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import sys, polars as pl; print(pl.scan_iceberg(sys.argv[1]).collect().height)",
            metadata_path,
        ],
        env={**os.environ, "POLARS_MAX_BLOCKING_THREAD_COUNT": "1"},
        timeout=60,
    )
    assert out.strip() == b"5"


def test_iceberg_plugin_collect_schema(metadata_path: str) -> None:
    lf = pl.scan_iceberg(metadata_path)
    assert lf.collect_schema() == pl.Schema({"a": pl.Int64, "b": pl.String})


@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_iceberg_plugin_operations_on_top(metadata_path: str, engine: str) -> None:
    lf = pl.scan_iceberg(metadata_path)

    def check(q: pl.LazyFrame, expected: pl.DataFrame) -> None:
        assert_frame_equal(q.collect(engine=engine), expected)  # type: ignore[call-overload]

    check(lf.select("b"), TEST_DF.select("b"))
    check(lf.filter(pl.col("a") > 2), TEST_DF.filter(pl.col("a") > 2))
    check(
        lf.filter(pl.col("b").is_null()).select("a"),
        TEST_DF.filter(pl.col("b").is_null()).select("a"),
    )
    check(lf.head(2), TEST_DF.head(2))
    check(lf.slice(1, 3), TEST_DF.slice(1, 3))
    check(lf.select(pl.len()), TEST_DF.select(pl.len()))
    check(
        lf.with_columns(c=pl.col("a") * 2).sort("a", descending=True),
        TEST_DF.with_columns(c=pl.col("a") * 2).sort("a", descending=True),
    )


def test_iceberg_plugin_multiple_scans(tmp_path: Path) -> None:
    lf1 = pl.scan_iceberg(_new_table(tmp_path, "t1").metadata_location)
    lf2 = pl.scan_iceberg(_new_table(tmp_path, "t2"))

    assert_frame_equal(
        pl.concat([lf1, lf2]).collect(),
        pl.concat([TEST_DF, TEST_DF]),
    )

    assert_frame_equal(
        lf1.join(lf2.select("a", c="b"), on="a", maintain_order="left").collect(),
        TEST_DF.join(TEST_DF.select("a", c="b"), on="a", maintain_order="left"),
    )


def test_iceberg_plugin_serialize_roundtrip(metadata_path: str) -> None:
    lf = pl.scan_iceberg(metadata_path).filter(pl.col("a") > 1)
    expected = TEST_DF.filter(pl.col("a") > 1)

    serialized = lf.serialize()
    assert_frame_equal(
        pl.LazyFrame.deserialize(io.BytesIO(serialized)).collect(), expected
    )

    assert_frame_equal(pickle.loads(pickle.dumps(lf)).collect(), expected)


def test_iceberg_plugin_table_object_pickles_as_metadata_location(table: Any) -> None:
    lf = pl.scan_iceberg(table)
    assert_frame_equal(pickle.loads(pickle.dumps(lf)).collect(), TEST_DF)


def test_iceberg_plugin_snapshot_id(table: Any) -> None:
    first = table.current_snapshot().snapshot_id
    table.append(TEST_DF.head(1).to_arrow())

    assert pl.scan_iceberg(table).collect().height == TEST_DF.height + 1
    assert_frame_equal(pl.scan_iceberg(table, snapshot_id=first).collect(), TEST_DF)
    assert_frame_equal(
        pl.scan_iceberg(table, from_snapshot_id_exclusive=first).collect(),
        TEST_DF.head(1),
    )


def test_iceberg_plugin_snapshot_id_not_found(metadata_path: str) -> None:
    with pytest.raises(ValueError, match="snapshot ID not found: 1234"):
        pl.scan_iceberg(metadata_path, snapshot_id=1234).collect()


def test_iceberg_plugin_ids() -> None:
    assert ID_V1 in plr._IO_PLUGIN_IDS
    assert ID_V2 in plr._IO_PLUGIN_IDS
    assert ID_V1 in polars_iceberg._polars_io_plugin_ids


def test_iceberg_plugin_is_used(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    assert_frame_equal(pl.scan_iceberg(metadata_path).collect(), TEST_DF)

    stderr = capfd.readouterr().err
    assert "plan with the polars_iceberg plugin" in stderr
    assert "polars-iceberg: resolve():" in stderr
    assert "begin path expansion" not in stderr


def test_iceberg_plugin_not_used_with_reader_override_pyiceberg(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    lf = pl.scan_iceberg(metadata_path, reader_override="pyiceberg")
    assert_frame_equal(lf.collect(), TEST_DF)
    assert "polars_iceberg plugin" not in capfd.readouterr().err


def test_iceberg_plugin_planner_env_var_invalid(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "other")
    with pytest.raises(ValueError, match="unknown value for POLARS_ICEBERG_PLANNER"):
        pl.scan_iceberg(metadata_path).collect()


def test_iceberg_plugin_repeat_collect_unchanged(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    lf = pl.scan_iceberg(metadata_path)

    assert_frame_equal(lf.collect(), TEST_DF)
    capfd.readouterr()

    assert_frame_equal(lf.collect(), TEST_DF)
    stderr = capfd.readouterr().err
    assert "to_dataset_scan(): early return" in stderr
    assert "polars-iceberg: resolve():" not in stderr


def test_iceberg_plugin_io_error(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_ICEBERG_PLUGIN_TESTING_FAIL", "io")
    with pytest.raises(FileNotFoundError, match=r"polars-iceberg-testing-missing"):
        pl.scan_iceberg(metadata_path).collect()


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="file permissions",
)
def test_iceberg_plugin_permission_error(table: Any) -> None:
    manifest_list = Path(table.current_snapshot().manifest_list.removeprefix("file://"))
    manifest_list.chmod(0)
    try:
        # As with the PyIceberg planner.
        with pytest.raises(PermissionError):
            pl.scan_iceberg(table).collect()
    finally:
        manifest_list.chmod(0o644)


@pytest.mark.parametrize("planner", [None, "plugin"])
def test_iceberg_plugin_no_metadata_location(
    table: Any, planner: str | None, plmonkeypatch: PlMonkeyPatch
) -> None:
    from pyiceberg.table import Table

    if planner is None:
        plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")

    tbl = Table(
        table.name(),
        metadata=table.metadata,
        # Optional in REST catalog responses, despite the annotation.
        metadata_location=None,  # type: ignore[arg-type]
        io=table.io,
        catalog=table.catalog,
    )
    if planner == "plugin":
        with pytest.raises(NotImplementedError, match="metadata location"):
            pl.scan_iceberg(tbl).collect()
    else:
        assert_frame_equal(pl.scan_iceberg(tbl).collect(), TEST_DF)


def test_iceberg_plugin_panic_is_error(
    metadata_path: str,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    plmonkeypatch.setenv("POLARS_ICEBERG_PLUGIN_TESTING_FAIL", "panic")
    with pytest.raises(
        pl.exceptions.ComputeError,
        match=r"polars_iceberg panicked: testing panic requested",
    ):
        pl.scan_iceberg(metadata_path).collect()

    capfd.readouterr()


@pytest.mark.parametrize(
    ("plugin_ids", "expect"),
    [
        # This Polars does not know v3.
        ((ID_V1, ID_V2, "polars.io_plugin.iceberg.v3"), ID_V2),
        ((ID_V1,), ID_V1),
    ],
)
def test_iceberg_plugin_selects_newest_shared_id(
    metadata_path: str,
    plmonkeypatch: PlMonkeyPatch,
    plugin_ids: tuple[str, ...],
    expect: str,
) -> None:
    if expect not in polars_iceberg._polars_io_plugin_ids:
        pytest.skip(f"polars_iceberg without {expect}")
    requested = []
    capsule = polars_iceberg._capsule

    def _capsule(id: str) -> Any:
        requested.append(id)
        return capsule(id)

    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", plugin_ids)
    plmonkeypatch.setattr(polars_iceberg, "_capsule", _capsule)
    assert_frame_equal(pl.scan_iceberg(metadata_path).collect(), TEST_DF)
    assert requested == [expect]


@pytest.mark.parametrize(
    ("plugin_ids", "hint"),
    [
        (("polars.io_plugin.iceberg.v99",), "upgrade polars, or install an older"),
        (
            ("polars.io_plugin.iceberg.v0",),
            "upgrade polars_iceberg with `pip install --upgrade 'polars_iceberg>=0.1.0'`",
        ),
        ((), "upgrade polars_iceberg with"),
    ],
)
def test_iceberg_plugin_no_shared_id(
    metadata_path: str,
    plmonkeypatch: PlMonkeyPatch,
    plugin_ids: tuple[str, ...],
    hint: str,
) -> None:
    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", plugin_ids)
    with pytest.raises(pl.exceptions.ComputeError) as exc:
        pl.scan_iceberg(metadata_path).collect()

    msg = str(exc.value)
    assert msg.startswith(f"{PLUGIN} is incompatible with {POLARS}: "), msg
    assert f"provides plugin IDs {list(plugin_ids)}" in msg
    assert f"Polars supports {plr._IO_PLUGIN_IDS}" in msg
    assert hint in msg


def test_iceberg_plugin_unknown_capsule_name_refused(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    import ctypes

    # Polars dispatches by the capsule name only: the `iceberg.v1` entry point under
    # another name is refused.
    other = "polars.io_plugin.iceberg.v999"
    assert other not in plr._IO_PLUGIN_IDS
    get_pointer = ctypes.PYFUNCTYPE(ctypes.c_void_p, ctypes.py_object, ctypes.c_char_p)(
        ("PyCapsule_GetPointer", ctypes.pythonapi)
    )
    new_capsule = ctypes.PYFUNCTYPE(
        ctypes.py_object, ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p
    )(("PyCapsule_New", ctypes.pythonapi))
    pointer = get_pointer(polars_iceberg._capsule(ID_V1), ID_V1.encode())
    # The capsule points to `name`, which lives until the end of the test.
    name = ctypes.create_string_buffer(other.encode())
    capsule = new_capsule(pointer, name, None)
    plmonkeypatch.setattr(polars_iceberg, "_capsule", lambda _: capsule)
    with pytest.raises(
        pl.exceptions.ComputeError,
        match=rf"unsupported polars_iceberg plugin ID \"{re.escape(other)}\"",
    ):
        pl.scan_iceberg(metadata_path).collect()


def test_iceberg_plugin_non_capsule_refused(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setattr(polars_iceberg, "_capsule", lambda _: object())
    with pytest.raises(TypeError, match="expected a PyCapsule, got object"):
        pl.scan_iceberg(metadata_path).collect()


def test_iceberg_plugin_not_installed(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setitem(sys.modules, "polars_iceberg", None)
    with pytest.raises(
        ModuleNotFoundError,
        match=re.escape(
            "Iceberg scan planning with the polars_iceberg plugin requires the "
            "polars_iceberg package; install it with "
            "`pip install --upgrade 'polars_iceberg>=0.1.0'`"
        ),
    ):
        pl.scan_iceberg(metadata_path).collect()


def test_iceberg_plugin_default_planner_uses_plugin(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    assert_frame_equal(pl.scan_iceberg(metadata_path).collect(), TEST_DF)
    assert "plan with the polars_iceberg plugin" in capfd.readouterr().err


def test_iceberg_plugin_not_installed_default_planner_warns(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    plmonkeypatch.setitem(sys.modules, "polars_iceberg", None)
    with pytest.warns(
        pl.exceptions.PerformanceWarning,
        match=re.escape(
            "install it with `pip install --upgrade 'polars_iceberg>=0.1.0'`. "
            "Planning the Iceberg scan with PyIceberg instead"
        ),
    ):
        assert_frame_equal(pl.scan_iceberg(metadata_path).collect(), TEST_DF)
    assert "polars_iceberg plugin" not in capfd.readouterr().err


def test_iceberg_plugin_incompatible_default_planner_warns(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    plmonkeypatch.setattr(
        polars_iceberg, "_polars_io_plugin_ids", ("polars.io_plugin.iceberg.v999",)
    )
    with pytest.warns(pl.exceptions.PerformanceWarning, match="is incompatible with"):
        assert_frame_equal(pl.scan_iceberg(metadata_path).collect(), TEST_DF)


def test_iceberg_plugin_broken_default_planner_warns(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")

    def broken_capsule(*args: Any) -> Any:
        msg = "undefined symbol: foo"
        raise ImportError(msg)

    plmonkeypatch.setattr(polars_iceberg, "_capsule", broken_capsule)
    with pytest.warns(pl.exceptions.PerformanceWarning, match="undefined symbol"):
        assert_frame_equal(pl.scan_iceberg(metadata_path).collect(), TEST_DF)


def test_iceberg_plugin_not_installed_pyiceberg_planner_no_warning(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "pyiceberg")
    plmonkeypatch.setitem(sys.modules, "polars_iceberg", None)
    # Warnings are errors in the test suite.
    assert_frame_equal(pl.scan_iceberg(metadata_path).collect(), TEST_DF)


def _plugin_scan_unsupported(*args: Any, **kwargs: Any) -> Any:
    msg = "polars_iceberg: iceberg: unsupported: equality delete files (x.parquet)"
    raise NotImplementedError(msg)


def test_iceberg_plugin_unsupported_default_planner_falls_back(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    plmonkeypatch.setattr(plr, "_iceberg_plugin_scan", _plugin_scan_unsupported)
    # Warnings are errors in the test suite.
    assert_frame_equal(pl.scan_iceberg(metadata_path).collect(), TEST_DF)
    assert (
        "plugin planner unsupported, plan with PyIceberg: polars_iceberg: iceberg: "
        "unsupported: equality delete files" in capfd.readouterr().err
    )


def test_iceberg_plugin_unsupported_plugin_planner_raises(
    metadata_path: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setattr(plr, "_iceberg_plugin_scan", _plugin_scan_unsupported)
    with pytest.raises(NotImplementedError, match="equality delete files"):
        pl.scan_iceberg(metadata_path).collect()


def test_iceberg_plugin_row_index(metadata_path: str) -> None:
    lf = pl.scan_iceberg(metadata_path).with_row_index()
    expected = TEST_DF.with_row_index()
    assert_frame_equal(lf.collect(), expected)
    assert_frame_equal(
        lf.filter(pl.col("a") > 2).collect(), expected.filter(pl.col("a") > 2)
    )
    assert lf.select(pl.len()).collect().item() == TEST_DF.height


def _data_file_paths(tbl: Any) -> list[str]:
    return [task.file.file_path for task in tbl.scan().plan_files()]


@pytest.mark.parametrize("planner", ["plugin", "pyiceberg"])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_iceberg_plugin_fast_deletion_count_duplicate_deletes(
    tmp_path: Path, planner: str, engine: EngineType, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Two commits deleting the same rows (e.g. concurrent merge-on-read deletes). The
    # summed deleted row count exceeds the rows of the data file.
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)

    tbl = _new_table(tmp_path)
    paths = _data_file_paths(tbl)
    assert len(paths) == 1

    all_rows = list(range(TEST_DF.height))
    tbl = _add_position_deletes(tbl, {paths[0]: all_rows})
    tbl = _add_position_deletes(tbl, {paths[0]: all_rows})

    lf = pl.scan_iceberg(tbl, fast_deletion_count=True)
    assert lf.collect(engine=engine).height == 0
    # The count is not exact with duplicate deletes, but does not fail.
    assert lf.select(pl.len()).collect(engine=engine).item() == 0


@requires_plugin_0_2
@pytest.mark.parametrize("planner", ["plugin", "pyiceberg"])
@pytest.mark.parametrize("tz", [None, "UTC"])
def test_iceberg_plugin_truncated_timestamp_upper_bound(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, planner: str, tz: str | None
) -> None:
    # OneLake truncates the upper bounds of timestamps to milliseconds.
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "ts", TimestampType() if tz is None else TimestamptzType())
        ),
    )
    field = pa.field("ts", pa.timestamp("us", tz), metadata={b"PARQUET:field_id": b"1"})
    ms = 1_700_000_000_123_000
    # The second file has a valid bound.
    for lower, upper, bound in [
        (ms, ms + 900, ms),
        (ms - 900, ms + 1, ms + 1),
    ]:
        data = pa.table({"ts": pa.array([lower, upper], field.type)})
        tbl = _append_hand_built_data_file(
            tbl,
            data.cast(pa.schema([field])),
            lower_bounds={1: struct.pack("<q", lower)},
            upper_bounds={1: struct.pack("<q", bound)},
        )

    ts = pl.col("ts")
    value = pl.Series([ms + 900]).cast(pl.Datetime("us", tz)).item()
    below = value - timedelta(microseconds=400)
    predicates = [
        ts > below,
        ts >= value,
        ts == value,
        ts.is_in([value, value + timedelta(days=1)]),
        ts.is_between(below, value),
    ]
    lf = pl.scan_iceberg(tbl)
    appended = pl.scan_iceberg(
        tbl, to_snapshot_id_inclusive=tbl.metadata.current_snapshot_id
    )
    for predicate in predicates:
        assert lf.filter(predicate).collect().height == 1
        assert appended.filter(predicate).collect().height == 1

    # It is still skipped.
    exact = next(
        f.file_path
        for f in _plugin_data_files(tbl)
        if struct.unpack("<q", f.upper_bounds[1])[0] == ms + 1
    )
    Path(_local_path(exact)).unlink()
    assert lf.filter(ts >= value).collect().height == 1


@pytest.mark.parametrize("fast_deletion_count", [False, True])
def test_iceberg_plugin_position_deletes(
    tmp_path: Path, fast_deletion_count: bool
) -> None:
    tbl = _new_table(tmp_path)
    tbl.append(TEST_DF.to_arrow())
    paths = _data_file_paths(tbl)
    assert len(paths) == 2

    tbl = _add_position_deletes(tbl, {paths[0]: [0, 2], paths[1]: [4]})

    expected = pl.DataFrame(tbl.scan().to_arrow())
    assert expected.height == 2 * TEST_DF.height - 3

    lf = pl.scan_iceberg(tbl, fast_deletion_count=fast_deletion_count)
    assert_frame_equal(lf.collect(), expected, check_row_order=False)
    assert lf.select(pl.len()).collect().item() == expected.height
    assert_frame_equal(
        lf.filter(pl.col("a") > 2).collect(),
        expected.filter(pl.col("a") > 2),
        check_row_order=False,
    )

    # Deletes from a later snapshot do not apply to an earlier one.
    first = tbl.snapshots()[0].snapshot_id
    assert_frame_equal(pl.scan_iceberg(tbl, snapshot_id=first).collect(), TEST_DF)


@pytest.mark.parametrize("deletion_vectors", [False, True])
@pytest.mark.parametrize("engine", ["in-memory", "streaming"])
def test_iceberg_plugin_empty_position_deletes(
    tmp_path: Path, deletion_vectors: bool, engine: EngineType
) -> None:
    tbl = _new_table(tmp_path)
    tbl.append(TEST_DF.to_arrow())
    paths = _data_file_paths(tbl)

    tbl = _add_position_deletes(
        tbl, {paths[0]: [], paths[1]: [1]}, deletion_vectors=deletion_vectors
    )

    expected = pl.DataFrame(tbl.scan().to_arrow())
    assert expected.height == 2 * TEST_DF.height - 1

    assert_frame_equal(
        pl.scan_iceberg(tbl).collect(engine=engine), expected, check_row_order=False
    )


@pytest.mark.parametrize("planner", ["plugin", "pyiceberg"])
def test_iceberg_plugin_deletion_vector_scoped_to_partition(
    tmp_path: Path, planner: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    # PyIceberg associates a deletion vector without `file_path` bounds with every
    # data file of its partition, not only with its `referenced_data_file`.
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)

    tbl = _new_table(tmp_path)
    tbl.append(TEST_DF.to_arrow())
    paths = _data_file_paths(tbl)
    assert len(paths) == 2

    tbl = _add_position_deletes(tbl, {paths[0]: [0, 2]}, deletion_vectors=True)
    assert len(next(iter(tbl.scan().plan_files())).delete_files) == 1

    expected = pl.DataFrame(tbl.scan().to_arrow())
    assert expected.height == 2 * TEST_DF.height - 2

    for fast_deletion_count in [False, True]:
        lf = pl.scan_iceberg(tbl, fast_deletion_count=fast_deletion_count)
        assert_frame_equal(lf.collect(), expected, check_row_order=False)
        assert lf.select(pl.len()).collect().item() == expected.height


@pytest.mark.parametrize("stale_first", [False, True])
def test_iceberg_plugin_deletion_vector_selected_by_offset(
    tmp_path: Path, stale_first: bool
) -> None:
    # A Puffin file holding a replaced and a live deletion vector of one data file:
    # the delete file entry's `content_offset` selects the live one.
    tbl = _new_table(tmp_path)
    (path,) = _data_file_paths(tbl)
    live, stale = ([0, 2], [1, 3, 4]) if stale_first else ([1, 3, 4], [0, 2])
    tbl = _add_position_deletes(
        tbl,
        {path: live},
        deletion_vectors=True,
        stale_deletion_vectors={path: stale},
    )
    expected = TEST_DF.filter(~pl.int_range(pl.len()).is_in(live))

    lf = pl.scan_iceberg(tbl)
    assert_frame_equal(lf.collect(), expected)
    assert lf.select(pl.len()).collect().item() == expected.height


def test_iceberg_plugin_deletion_vector_decoded_when_referenced(tmp_path: Path) -> None:
    # A corrupt replaced vector is not read; a corrupt live one raises.
    tbl = _new_table(tmp_path)
    (path,) = _data_file_paths(tbl)
    tbl = _add_position_deletes(
        tbl, {path: [1]}, deletion_vectors=True, stale_deletion_vectors={path: [0]}
    )
    (puffin,) = tmp_path.rglob("*.puffin")
    stale_end = 4 + len(_deletion_vector_blob([0]))
    live_end = stale_end + len(_deletion_vector_blob([1]))

    # The last byte of a vector is its CRC.
    data = bytearray(puffin.read_bytes())
    data[stale_end - 1] ^= 1
    puffin.write_bytes(data)
    assert_frame_equal(pl.scan_iceberg(tbl).collect(), TEST_DF.filter(pl.col("a") != 2))

    data[live_end - 1] ^= 1
    puffin.write_bytes(data)
    with pytest.raises(
        pl.exceptions.ComputeError, match=r"deletion vector file .*: .*CRC mismatch"
    ):
        pl.scan_iceberg(tbl).collect()


def test_iceberg_plugin_deletion_vector_run_container(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    tbl.append(pl.DataFrame({"a": range(100)}).to_arrow())
    (path,) = _data_file_paths(tbl)
    deleted = [*range(10, 90), 95]
    # The run cookie, after the length, magic, bucket count and key.
    assert _deletion_vector_blob(deleted)[20:22] == (12347).to_bytes(2, "little")

    tbl = _add_position_deletes(tbl, {path: deleted}, deletion_vectors=True)
    expected = pl.DataFrame({"a": [*range(10), *range(90, 95), *range(96, 100)]})
    lf = pl.scan_iceberg(tbl)
    assert_frame_equal(lf.collect(), expected)
    assert lf.select(pl.len()).collect().item() == expected.height


def test_iceberg_pyiceberg_planner_rejects_ambiguous_deletion_vectors(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # PyIceberg does not read `content_offset`, so it cannot tell them apart.
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "pyiceberg")
    tbl = _new_table(tmp_path)
    (path,) = _data_file_paths(tbl)
    tbl = _add_position_deletes(
        tbl, {path: [0]}, deletion_vectors=True, stale_deletion_vectors={path: [1]}
    )

    with pytest.raises(pl.exceptions.ComputeError, match="several deletion vectors"):
        pl.scan_iceberg(tbl).collect()


def test_iceberg_plugin_verbose_filter_log_is_redacted(
    table: Any, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    capfd.readouterr()
    pl.scan_iceberg(table).filter(pl.col("b") == "secret-value-123").collect()
    err = capfd.readouterr().err
    assert "bound row filter" in err
    assert "secret-value-123" not in err


def test_iceberg_referenced_data_file() -> None:
    from types import SimpleNamespace

    from polars.io.iceberg._dataset import (
        _DELETE_FILE_PATH_FIELD_ID,
        _referenced_data_file,
    )

    def delete_file(**kw: Any) -> Any:
        return SimpleNamespace(**{"lower_bounds": {}, "upper_bounds": {}, **kw})

    f = _DELETE_FILE_PATH_FIELD_ID
    assert _referenced_data_file(delete_file(referenced_data_file="a")) == "a"
    assert (
        _referenced_data_file(
            delete_file(lower_bounds={f: b"a"}, upper_bounds={f: b"a"})
        )
        == "a"
    )
    assert (
        _referenced_data_file(
            delete_file(lower_bounds={f: b"a"}, upper_bounds={f: b"b"})
        )
        is None
    )
    assert _referenced_data_file(delete_file()) is None


@pytest.mark.parametrize(
    ("flags", "properties"),
    [
        (b"\x01\x00\x00\x00", {"referenced-data-file": "a", "cardinality": "1"}),
        (bytes(4), {"referenced-data-file": "a"}),
        (bytes(4), {"cardinality": "1"}),
    ],
)
def test_iceberg_unsupported_puffin_footer(
    flags: bytes, properties: dict[str, str]
) -> None:
    # The PyIceberg planner falls back to the PyIceberg reader on these.
    from types import SimpleNamespace

    from polars.io.iceberg._dataset import _read_puffin_deletion_vector_counts

    footer = json.dumps(
        {"blobs": [{"type": "deletion-vector-v1", "properties": properties}]}
    ).encode()
    puffin = b"PFA1" + footer + len(footer).to_bytes(4, "little") + flags + b"PFA1"
    file_io = SimpleNamespace(
        new_input=lambda _: SimpleNamespace(open=lambda: io.BytesIO(puffin))
    )
    assert _read_puffin_deletion_vector_counts(file_io, "p", len(puffin)) is None


@pytest.mark.parametrize("planner", [None, "pyiceberg"])
@pytest.mark.parametrize("remove_data_file", [False, True])
def test_iceberg_plugin_partition_scoped_position_deletes(
    tmp_path: Path,
    planner: str | None,
    remove_data_file: bool,
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    # Delete files referencing several data files: an `iceberg.v2` plugin plans them
    # (`position_shared`); an `iceberg.v1` plugin raises `NotImplementedError` and the
    # PyIceberg planner takes over.
    if planner is None:
        plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    else:
        plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)

    tbl = _new_table(tmp_path)
    tbl.append(TEST_DF.with_columns(pl.col("a") + 10).to_arrow())
    paths = _data_file_paths(tbl)
    assert len(paths) == 2

    # One delete file applying to both data files.
    tbl = _add_position_deletes(
        tbl, {paths[0]: [0, 2], paths[1]: [4]}, single_delete_file=True
    )
    if remove_data_file:
        # The delete file stays live, with deletes of a data file that is not.
        tbl.delete("a < 10")
        assert len(_data_file_paths(tbl)) == 1

    expected = pl.DataFrame(tbl.scan().to_arrow())
    if remove_data_file:
        assert expected.height < TEST_DF.height
    else:
        assert expected.height == 2 * TEST_DF.height - 3

    for fast_deletion_count in [False, True]:
        lf = pl.scan_iceberg(
            tbl, reader_override="native", fast_deletion_count=fast_deletion_count
        )
        assert_frame_equal(lf.collect(), expected, check_row_order=False)
        assert lf.select(pl.len()).collect().item() == expected.height


def test_iceberg_plugin_partition_scoped_position_deletes_v1_plugin_planner_raises(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    tbl = _new_table(tmp_path)
    tbl.append(TEST_DF.to_arrow())
    paths = _data_file_paths(tbl)
    tbl = _add_position_deletes(tbl, {paths[0]: [0]}, path_bounds=False)

    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", (ID_V1,))
    with pytest.raises(
        NotImplementedError,
        match="position delete file not limited to one data file",
    ):
        pl.scan_iceberg(tbl).collect()


@pytest.mark.parametrize("planner", ["plugin", "pyiceberg"])
def test_iceberg_plugin_decimal_partition_deletes_after_precision_widening(
    tmp_path: Path, planner: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    from decimal import Decimal

    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import IdentityTransform
    from pyiceberg.typedef import Record
    from pyiceberg.types import DecimalType

    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "d", DecimalType(9, 2)),
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "d")),
    )
    df = pl.DataFrame(
        {"a": [1, 2, 3], "d": pl.Series([Decimal("1.00")] * 3, dtype=pl.Decimal(9, 2))}
    )
    tbl.append(df.to_arrow())
    [path] = _data_file_paths(tbl)

    # The partition value of the data file is 4 bytes, the one of the delete file 5.
    with tbl.update_schema() as update:
        update.update_column("d", DecimalType(10, 2))
    tbl = tbl.catalog.load_table(tbl.name())

    # Matched to the data file by partition only.
    tbl = _add_position_deletes(
        tbl, {path: [1]}, partition=Record(Decimal("1.00")), path_bounds=False
    )

    expected = pl.DataFrame(tbl.scan().to_arrow())
    assert expected.height == 2

    if planner == "plugin" and ID_V2 not in polars_iceberg._polars_io_plugin_ids:
        # A v1-only plugin matches the delete file and refuses it.
        with pytest.raises(NotImplementedError, match="not limited to one data file"):
            pl.scan_iceberg(tbl).collect()
    else:
        assert_frame_equal(
            pl.scan_iceberg(tbl).collect(), expected, check_row_order=False
        )

    plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    lf = pl.scan_iceberg(tbl)
    assert_frame_equal(lf.collect(), expected, check_row_order=False)
    assert lf.select(pl.len()).collect().item() == 2


def test_iceberg_plugin_absent_partition_summary_bounds(tmp_path: Path) -> None:
    from pyiceberg.manifest import write_manifest_list
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import IdentityTransform

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "x", LongType())),
        partition_spec=PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "x")),
    )
    df = pl.DataFrame({"x": [1, 2, 3]})
    tbl.append(df.to_arrow())

    # Partition summary bounds are optional: rewrite the manifest list without them.
    snapshot = tbl.current_snapshot()
    assert snapshot is not None
    manifests = snapshot.manifests(tbl.io)
    for manifest in manifests:
        for summary in manifest.partitions or ():
            # `lower_bound` and `upper_bound`.
            summary[2] = None
            summary[3] = None
    Path(snapshot.manifest_list.removeprefix("file://")).unlink()
    with write_manifest_list(
        format_version=tbl.format_version,
        output_file=tbl.io.new_output(snapshot.manifest_list),
        snapshot_id=snapshot.snapshot_id,
        parent_snapshot_id=snapshot.parent_snapshot_id,
        sequence_number=snapshot.sequence_number,
        avro_compression="deflate",
    ) as writer:
        writer.add_manifests(manifests)

    for predicate in [
        pl.col("x") == 2,
        pl.col("x") > 1,
        pl.col("x").is_in([3]),
        pl.col("x").is_not_null(),
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect(),
            df.filter(predicate),
            check_row_order=False,
        )


def test_iceberg_plugin_deeply_nested_schema(tmp_path: Path) -> None:
    from pyiceberg.types import StructType

    # Deeper than serde_json's default recursion limit (three JSON levels per struct).
    depth = 45
    iceberg_type: Any = LongType()
    value: Any = 1
    for i in range(depth):
        iceberg_type = StructType(NestedField(1000 + i, "f", iceberg_type))
        value = {"f": value}

    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "s", iceberg_type))
    )
    df = pl.DataFrame({"s": [value]})
    tbl.append(df.to_arrow())

    assert_frame_equal(pl.scan_iceberg(tbl).collect(), df)
    assert pl.scan_iceberg(tbl).select(pl.len()).collect().item() == 1


@pytest.mark.slow
def test_iceberg_plugin_deeply_nested_row_filter(metadata_path: str) -> None:
    # An `and` chain deeper than serde_json's default recursion limit.
    predicate = functools.reduce(
        operator.and_, [pl.col("a") != i for i in range(100, 400)]
    )
    assert_frame_equal(
        pl.scan_iceberg(metadata_path).filter(predicate).collect(),
        TEST_DF.filter(predicate),
    )


def test_iceberg_plugin_gzip_metadata(metadata_path: str) -> None:
    import gzip

    # As written with `write.metadata.compression-codec=gzip`.
    local_path = Path(metadata_path.removeprefix("file://"))
    gz_path = local_path.with_name(
        local_path.name.removesuffix(".metadata.json") + ".gz.metadata.json"
    )
    gz_path.write_bytes(gzip.compress(local_path.read_bytes()))

    assert_frame_equal(pl.scan_iceberg(str(gz_path)).collect(), TEST_DF)


def _edited_metadata(tbl: Any, edit: Callable[[dict[str, Any]], None]) -> str:
    """Write an edited copy of the table metadata and return its path."""
    location = Path(_local_path(tbl.metadata_location))
    metadata = json.loads(location.read_text())
    edit(metadata)
    # A new path: metadata files are cached.
    other = location.with_name(f"{uuid.uuid4()}.metadata.json")
    other.write_text(json.dumps(metadata))
    return str(other)


@pytest.mark.parametrize("format_version", [2, 3])
def test_iceberg_plugin_upgraded_v1_table(tmp_path: Path, format_version: int) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "b", StringType())
        ),
        properties={"format-version": "1"},
    )
    tbl.append(TEST_DF.to_arrow())

    def upgrade(metadata: dict[str, Any]) -> None:
        """Upgrade as Iceberg Java does: the snapshots stay unchanged."""
        metadata["format-version"] = format_version
        del metadata["schema"], metadata["partition-spec"]
        metadata["last-sequence-number"] = 0
        metadata["snapshots"][0].pop("sequence-number", None)
        if format_version > 2:
            metadata["next-row-id"] = 0

    path = _edited_metadata(tbl, upgrade)
    assert_frame_equal(pl.scan_iceberg(path).collect(), TEST_DF)


@requires_plugin_0_2
def test_iceberg_plugin_invalid_metadata_does_not_fall_back(
    table: Any, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    path = _edited_metadata(table, lambda m: m.pop("last-updated-ms"))
    # PyIceberg accepts this metadata.
    with pytest.raises(ComputeError, match="last-updated-ms"):
        pl.scan_iceberg(path).collect()


def test_iceberg_plugin_metadata_path_with_dot_segments(metadata_path: str) -> None:
    local_path = Path(metadata_path.removeprefix("file://"))
    for path in [
        f"{local_path.parent}/./{local_path.name}",
        f"{local_path.parent}/../{local_path.parent.name}/{local_path.name}",
        f"{local_path.parent}//{local_path.name}",
    ]:
        assert_frame_equal(pl.scan_iceberg(path).collect(), TEST_DF)


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks")
def test_iceberg_plugin_metadata_path_through_symlink_parent(tmp_path: Path) -> None:
    # `link/..` is the parent of the symlink's target, not the directory holding
    # `link`.
    (tmp_path / "t").mkdir()
    (tmp_path / "other").mkdir()
    tbl = _new_table(tmp_path / "t")
    other = _new_table(tmp_path / "other")
    other.append(TEST_DF.head(1).to_arrow())

    metadata = Path(tbl.metadata_location.removeprefix("file://"))
    (metadata.parent / "sub").mkdir()
    wrong_dir = tmp_path / "wrong"
    wrong_dir.mkdir()
    (wrong_dir / "link").symlink_to(metadata.parent / "sub")
    # Where removing `link/..` without the filesystem would lead to.
    (wrong_dir / metadata.name).write_bytes(
        Path(other.metadata_location.removeprefix("file://")).read_bytes()
    )

    path = f"{wrong_dir}/link/../{metadata.name}"
    assert_frame_equal(pl.scan_iceberg(path).collect(), TEST_DF)


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks")
def test_iceberg_plugin_missing_metadata_path_through_symlink_parent(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    from pyiceberg.table import StaticTable

    plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")

    (tmp_path / "t").mkdir()
    (tmp_path / "other").mkdir()
    tbl = _new_table(tmp_path / "t")
    other = _new_table(tmp_path / "other")
    other.append(TEST_DF.head(1).to_arrow())

    metadata = Path(tbl.metadata_location.removeprefix("file://"))
    (metadata.parent / "sub").mkdir()
    wrong_dir = tmp_path / "wrong"
    wrong_dir.mkdir()
    (wrong_dir / "link").symlink_to(metadata.parent / "sub")
    (wrong_dir / metadata.name).write_bytes(
        Path(other.metadata_location.removeprefix("file://")).read_bytes()
    )

    tbl = StaticTable.from_metadata(f"file://{wrong_dir}/link/../{metadata.name}")
    metadata.unlink()

    # Not the file where removing `link/..` without the filesystem would lead to:
    # planned with PyIceberg from the loaded metadata.
    assert_frame_equal(pl.scan_iceberg(tbl).collect(), TEST_DF)


@pytest.mark.parametrize("planner", [None, "plugin"])
def test_iceberg_plugin_unsupported_avro_codec(
    tmp_path: Path, planner: str | None, plmonkeypatch: PlMonkeyPatch
) -> None:
    if planner is None:
        plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        properties={"write.avro.compression-codec": "bzip2"},
    )
    tbl.append(TEST_DF.select("a").to_arrow())

    if planner == "plugin":
        with pytest.raises(NotImplementedError, match="Avro codec 'bzip2'"):
            pl.scan_iceberg(tbl).collect()
    else:
        # Planned with PyIceberg.
        assert_frame_equal(pl.scan_iceberg(tbl).collect(), TEST_DF.select("a"))


@pytest.mark.parametrize("planner", [None, "plugin"])
def test_iceberg_plugin_custom_file_io(
    tmp_path: Path, planner: str | None, plmonkeypatch: PlMonkeyPatch
) -> None:
    from pyiceberg.io.pyarrow import PyArrowFileIO
    from pyiceberg.table import Table

    if planner is None:
        plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")

    class CustomFileIO(PyArrowFileIO):  # type: ignore[misc]
        pass

    tbl = _new_table(tmp_path)
    tbl = Table(
        identifier=tbl.name(),
        metadata=tbl.metadata,
        metadata_location=tbl.metadata_location,
        io=CustomFileIO(tbl.io.properties),
        catalog=tbl.catalog,
    )

    if planner == "plugin":
        with pytest.raises(NotImplementedError, match="custom PyIceberg FileIO"):
            pl.scan_iceberg(tbl).collect()
    else:
        # Planned with PyIceberg, through the table's FileIO.
        assert_frame_equal(pl.scan_iceberg(tbl).collect(), TEST_DF)


def test_iceberg_plugin_decimal_initial_default_exponent(tmp_path: Path) -> None:
    from decimal import Decimal

    from pyiceberg.types import DecimalType

    tbl = _new_table(tmp_path)
    with tbl.update_schema() as update:
        update.add_column("x", DecimalType(8, 7), default_value=Decimal("1E-7"))
        update.add_column("z", DecimalType(8, 7), default_value=Decimal("0E-7"))
    tbl = tbl.catalog.load_table(tbl.name())

    expected = pl.DataFrame(tbl.scan().to_arrow())
    assert expected["x"].to_list() == [Decimal("0.0000001")] * TEST_DF.height
    assert_frame_equal(pl.scan_iceberg(tbl).collect(), expected)


def test_iceberg_plugin_prunes_buckets(tmp_path: Path) -> None:
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import BucketTransform

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()), NestedField(2, "b", StringType())
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, BucketTransform(16), "a_bucket"),
            PartitionField(2, 1001, BucketTransform(4), "b_bucket"),
        ),
    )
    df = pl.DataFrame({"a": range(100), "b": [str(i % 7) for i in range(100)]})
    tbl.append(df.to_arrow())
    n_files = len(_data_file_paths(tbl))

    def check(predicate: pl.Expr, iceberg_filter: str) -> None:
        lf = pl.scan_iceberg(tbl).filter(predicate)
        assert_frame_equal(lf.collect(), df.filter(predicate), check_row_order=False)
        # Same candidate files as PyIceberg.
        expected = len(list(tbl.scan(row_filter=iceberg_filter).plan_files()))
        assert _num_sources(lf) == expected < n_files

    check(pl.col("a") == 50, "a = 50")
    check(pl.col("a").is_in([1, 2, 50]), "a in (1, 2, 50)")
    check(pl.col("b") == "3", "b = '3'")
    check((pl.col("a") == 50) & (pl.col("b") == "1"), "a = 50 and b = '1'")


def _num_sources(lf: pl.LazyFrame) -> int:
    plan = lf.explain()
    if m := re.search(r"\.\.\. (\d+) other sources", plan):
        return 1 + int(m.group(1))
    return plan.count(".parquet")


def test_iceberg_plugin_time_travel_filter_uses_snapshot_schema(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "x", LongType()),
            NestedField(2, "y", LongType()),
        ),
    )
    df = pl.DataFrame({"x": [1, 2, 3], "y": [100, 200, 300]})
    tbl.append(df.to_arrow())
    snapshot = tbl.current_snapshot()
    assert snapshot is not None
    first = snapshot.snapshot_id

    # Swap the names: in the current schema, `x` is field 2.
    with tbl.update_schema() as update:
        update.rename_column("x", "tmp")
    with tbl.update_schema() as update:
        update.rename_column("y", "x")
    with tbl.update_schema() as update:
        update.rename_column("tmp", "y")
    tbl.append(pl.DataFrame({"y": [4], "x": [400]}).to_arrow())

    # `x` refers to field 1 in the snapshot's schema; binding it to the current schema
    # (field 2, with bounds [100, 300]) would prune the only file.
    predicate = pl.col("x") == 2
    assert_frame_equal(
        pl.scan_iceberg(tbl, snapshot_id=first).filter(predicate).collect(),
        df.filter(predicate),
    )


def test_iceberg_plugin_prunes_partitions(tmp_path: Path) -> None:
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import DayTransform, IdentityTransform
    from pyiceberg.types import TimestampType

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "b", StringType()),
            NestedField(3, "ts", TimestampType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(2, 1000, IdentityTransform(), "b"),
            PartitionField(3, 1001, DayTransform(), "ts_day"),
        ),
    )
    df = pl.DataFrame(
        {
            "a": [1, 2, 3, 4],
            "b": ["x", "y", "x", "z"],
            "ts": pl.Series(
                ["2025-01-01 10:00", "2025-01-02 10:00", "2025-01-03 10:00", None]
            ).str.to_datetime(time_unit="us"),
        }
    )
    tbl.append(df.to_arrow())
    assert len(_data_file_paths(tbl)) == 4

    def check(predicate: pl.Expr, n_files: int) -> None:
        lf = pl.scan_iceberg(tbl).filter(predicate)
        assert_frame_equal(lf.collect(), df.filter(predicate), check_row_order=False)
        plan = lf.explain()
        assert plan.count(".parquet") == n_files, plan

    check(pl.col("b") == "x", 2)
    check(pl.col("b").is_in(["y", "z"]), 2)
    check(pl.col("b") != "x", 2)
    check(pl.col("ts") >= pl.datetime(2025, 1, 2, 12), 1)
    check(pl.col("ts").is_null(), 1)
    check((pl.col("b") == "x") & (pl.col("ts") < pl.datetime(2025, 1, 2)), 1)


@requires_plugin_0_2
def test_iceberg_plugin_prunes_strict_bounds_through_transforms_31495(
    tmp_path: Path,
) -> None:
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import DayTransform, TruncateTransform
    from pyiceberg.types import TimestampType

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "ts", TimestampType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(1, 1000, TruncateTransform(10), "a_trunc"),
            PartitionField(2, 1001, DayTransform(), "ts_day"),
        ),
        # Without column statistics, only partition values can prune.
        properties={"write.metadata.metrics.default": "none"},
    )
    df = pl.DataFrame(
        {
            "a": [5, 15, 25],
            "ts": pl.Series(
                ["2025-01-01 10:00", "2025-01-02 10:00", "2025-01-03 10:00"]
            ).str.to_datetime(time_unit="us"),
        }
    )
    tbl.append(df.to_arrow())
    assert len(_data_file_paths(tbl)) == 3

    def check(predicate: pl.Expr, n_files: int) -> None:
        lf = pl.scan_iceberg(tbl).filter(predicate)
        assert_frame_equal(lf.collect(), df.filter(predicate), check_row_order=False)
        assert _num_sources(lf) == n_files

    # A strict bound on a partition boundary excludes the partition it starts.
    check(pl.col("ts") < pl.datetime(2025, 1, 2), 1)
    check(pl.col("ts") > pl.datetime(2025, 1, 2, 23, 59, 59, 999999), 1)
    check(pl.col("a") < 20, 2)
    check(pl.col("a") > 9, 2)


def test_iceberg_plugin_negated_predicates_keep_nulls(tmp_path: Path) -> None:
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import IdentityTransform

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "p", LongType(), required=False),
            NestedField(2, "a", LongType(), required=False),
        ),
        partition_spec=PartitionSpec(PartitionField(1, 1000, IdentityTransform(), "p")),
    )
    # A null partition value, and a file whose `a` is only null.
    tbl.append(pl.DataFrame({"p": [None, 1], "a": [5, 6]}).to_arrow())
    tbl.append(
        pl.DataFrame(
            {"p": [7], "a": [None]}, schema={"p": pl.Int64, "a": pl.Int64}
        ).to_arrow()
    )

    df = pl.DataFrame({"p": [None, 1, 7], "a": [5, 6, None]})
    for predicate in [
        # Null rows are kept: `is_in` is false for them.
        ~pl.col("p").is_in([1, 2], nulls_equal=True),
        ~pl.col("a").is_in([1, 2], nulls_equal=True),
        (~pl.col("p").is_in([1], nulls_equal=True)) | (pl.col("a") > 100),
        pl.col("p") != 1,
        pl.col("a") != 6,
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect(),
            df.filter(predicate),
            check_row_order=False,
        )


def test_iceberg_plugin_nan_is_not_pruned(tmp_path: Path) -> None:

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "v", DoubleType())),
    )
    # One file with only NaN, one with regular values.
    tbl.append(pl.DataFrame({"v": [float("nan")]}).to_arrow())
    tbl.append(pl.DataFrame({"v": [0.0, 1.0]}).to_arrow())

    df = pl.DataFrame({"v": [float("nan"), 0.0, 1.0]})
    for predicate in [
        pl.col("v") > 5.0,
        pl.col("v") >= 1.0,
        pl.col("v") < 0.5,
        pl.col("v").is_nan(),
        pl.col("v").is_not_nan(),
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect(),
            df.filter(predicate),
            check_row_order=False,
        )


@pytest.mark.parametrize("planner", ["plugin", "pyiceberg"])
def test_iceberg_plugin_float_literals_are_exact(
    tmp_path: Path, planner: str, plmonkeypatch: PlMonkeyPatch
) -> None:
    from decimal import Decimal

    from pyiceberg.types import DecimalType, FloatType

    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "d", DoubleType()),
            NestedField(2, "f", FloatType()),
            NestedField(3, "dec", DecimalType(20, 6)),
        ),
    )
    df = pl.DataFrame(
        {
            # Values that lose precision when rounded to a few significant digits,
            # or when parsed slightly inexactly.
            "d": [0.123456789012345, 123456789.98765433, 1.0],
            "f": pl.Series([0.1, 3.4e38, float("inf")], dtype=pl.Float32),
            "dec": pl.Series(
                [Decimal("12345678901234.123456"), Decimal("1"), Decimal("2")],
                dtype=pl.Decimal(20, 6),
            ),
        }
    )
    # One file per row, so that each row is subject to pruning on its own.
    for i in range(df.height):
        tbl.append(df.slice(i, 1).to_arrow().cast(tbl.schema().as_arrow()))

    for predicate in [
        pl.col("d").is_in([0.123456789012345]),
        pl.col("d").is_in([123456789.98765433]),
        pl.col("d") == 123456789.98765433,
        pl.col("f").is_in(pl.Series([0.1], dtype=pl.Float32).implode()),
        pl.col("f").is_in(pl.Series([3.4e38], dtype=pl.Float32).implode()),
        pl.col("f") == float("inf"),
        pl.col("f").is_in(pl.Series([float("inf")], dtype=pl.Float32).implode()),
        pl.col("dec").is_in(
            pl.Series(
                [Decimal("12345678901234.123456")], dtype=pl.Decimal(20, 6)
            ).implode()
        ),
    ]:
        assert_frame_equal(
            pl.scan_iceberg(tbl).filter(predicate).collect(),
            df.filter(predicate),
            check_row_order=False,
        )


_CACHE_STATS = re.compile(
    r"metadata file cache: hits: (\d+), misses: (\d+), cached bytes: (\d+)"
)


@pytest.fixture
def _fresh_metadata_file_cache() -> Any:
    from polars.io.iceberg._cache import reset_metadata_file_cache

    reset_metadata_file_cache()
    yield
    reset_metadata_file_cache()


def _scan_cache_stats(
    capfd: pytest.CaptureFixture[str], lf: pl.LazyFrame, expected: pl.DataFrame
) -> tuple[int, int, int] | None:
    """Collect `lf` and return its metadata file cache (hits, misses, cached bytes)."""
    capfd.readouterr()
    assert_frame_equal(lf.collect(), expected, check_row_order=False)
    m = _CACHE_STATS.findall(capfd.readouterr().err)
    assert len(m) <= 1
    return tuple(map(int, m[0])) if m else None  # type: ignore[return-value]


@pytest.mark.usefixtures("_fresh_metadata_file_cache")
def test_iceberg_plugin_metadata_file_cache(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    from polars.io.iceberg._cache import get_metadata_file_cache

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    for i in range(3):
        tbl.append(pl.DataFrame({"a": [i]}).to_arrow())

    expected = pl.DataFrame({"a": [0, 1, 2]})

    # Table metadata, manifest list and 3 manifests.
    stats = _scan_cache_stats(capfd, pl.scan_iceberg(tbl), expected)
    assert stats is not None
    hits, misses, cached_bytes = stats
    assert (hits, misses) == (0, 5)
    assert cached_bytes > 0
    assert cached_bytes == get_metadata_file_cache().plugin_cache().total_bytes
    assert len(get_metadata_file_cache().plugin_cache()) == 5

    stats = _scan_cache_stats(capfd, pl.scan_iceberg(tbl), expected)
    assert stats == (5, 0, cached_bytes)

    # After a commit, only the new files are fetched.
    tbl.append(pl.DataFrame({"a": [3]}).to_arrow())
    stats = _scan_cache_stats(
        capfd, pl.scan_iceberg(tbl), pl.DataFrame({"a": [0, 1, 2, 3]})
    )
    assert stats is not None
    assert stats[:2] == (3, 3)

    # Dropped with the PyIceberg planner's cache.
    from polars.io.iceberg._cache import reset_metadata_file_cache

    reset_metadata_file_cache()
    stats = _scan_cache_stats(
        capfd, pl.scan_iceberg(tbl), pl.DataFrame({"a": [0, 1, 2, 3]})
    )
    assert stats is not None
    assert stats[:2] == (0, 6)


@pytest.mark.usefixtures("_fresh_metadata_file_cache")
@pytest.mark.usefixtures("_fresh_metadata_file_cache")
def test_iceberg_plugin_metadata_file_cache_relative_paths(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # The same relative metadata path in different working directories.
    name = f"00001-{uuid.uuid4()}.metadata.json"
    for i in range(2):
        (tmp_path / f"t{i}").mkdir()
        tbl = _new_table(tmp_path / f"t{i}")
        tbl.overwrite(pl.DataFrame({"a": [i], "b": [str(i)]}).to_arrow())
        metadata = Path(tbl.metadata_location.removeprefix("file://"))
        (tmp_path / f"cwd{i}" / "metadata").mkdir(parents=True)
        (tmp_path / f"cwd{i}" / "metadata" / name).write_bytes(metadata.read_bytes())

    for i in range(2):
        plmonkeypatch.chdir(tmp_path / f"cwd{i}")
        assert pl.scan_iceberg(f"metadata/{name}").collect()["a"].to_list() == [i]


def test_iceberg_plugin_metadata_file_cache_incremental(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")

    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "a", LongType()))
    )
    for i in range(3):
        tbl.append(pl.DataFrame({"a": [i]}).to_arrow())

    snapshots = tbl.snapshots()

    def scan() -> pl.LazyFrame:
        return pl.scan_iceberg(
            tbl,
            from_snapshot_id_exclusive=snapshots[0].snapshot_id,
            to_snapshot_id_inclusive=snapshots[-1].snapshot_id,
        )

    expected = pl.DataFrame({"a": [1, 2]})
    first = _scan_cache_stats(capfd, scan(), expected)
    assert first is not None
    assert first[1] > 0

    second = _scan_cache_stats(capfd, scan(), expected)
    assert second is not None
    assert second[:2] == (first[0] + first[1], 0)


@pytest.mark.usefixtures("_fresh_metadata_file_cache")
def test_iceberg_plugin_metadata_file_cache_disabled(
    table: Any, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    from polars.io.iceberg._cache import reset_metadata_file_cache

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    plmonkeypatch.setenv("POLARS_ICEBERG_METADATA_FILE_CACHE_MB", "0")
    reset_metadata_file_cache()

    for _ in range(2):
        assert _scan_cache_stats(capfd, pl.scan_iceberg(table), TEST_DF) is None


@pytest.mark.usefixtures("_fresh_metadata_file_cache")
def test_iceberg_plugin_metadata_file_cache_scoped_to_storage_options(
    table: Any, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    metadata_path = table.metadata_location

    stats = _scan_cache_stats(capfd, pl.scan_iceberg(metadata_path), TEST_DF)
    assert stats is not None
    assert stats[:2] == (0, 3)

    # Other storage options: not shared.
    storage_options = {"max_retries": 3}
    stats = _scan_cache_stats(
        capfd,
        pl.scan_iceberg(metadata_path, storage_options=storage_options),
        TEST_DF,
    )
    assert stats is not None
    assert stats[:2] == (0, 3)

    stats = _scan_cache_stats(
        capfd,
        pl.scan_iceberg(metadata_path, storage_options=storage_options),
        TEST_DF,
    )
    assert stats is not None
    assert stats[:2] == (3, 0)


def test_iceberg_plugin_storage_scope() -> None:
    from pyiceberg.io.pyarrow import PyArrowFileIO

    from polars.io.iceberg._cache import plugin_storage_scope

    io = PyArrowFileIO({"s3.region": "us-east-1"})
    scope = plugin_storage_scope(io, None)
    assert scope is not None
    assert plugin_storage_scope(io, {}) == scope
    assert (
        plugin_storage_scope(PyArrowFileIO({"s3.region": "us-east-1"}), None) == scope
    )
    assert (
        plugin_storage_scope(PyArrowFileIO({"s3.region": "eu-west-1"}), None) != scope
    )

    with_options = plugin_storage_scope(io, {"s3.region": "eu-west-1"})
    assert with_options is not None
    assert with_options != scope

    # Options that cannot be fingerprinted are not cached.
    assert plugin_storage_scope(io, {"key": object()}) is None


def test_iceberg_plugin_storage_scope_credential_sources(
    plmonkeypatch: PlMonkeyPatch,
) -> None:
    from pyiceberg.io.pyarrow import PyArrowFileIO

    from polars.io.iceberg._cache import plugin_storage_scope

    io = PyArrowFileIO({"s3.region": "us-east-1"})
    scope = plugin_storage_scope(io, None)

    # Credentials taken from the environment.
    plmonkeypatch.setenv("AWS_PROFILE", "other")
    env_scope = plugin_storage_scope(io, None)
    assert env_scope != scope
    plmonkeypatch.delenv("AWS_PROFILE")
    assert plugin_storage_scope(io, None) == scope

    # Polars' default credential provider.
    def provider() -> Any:
        return {}, None

    def other_provider() -> Any:
        return {}, None

    with pl.Config(default_credential_provider=provider):
        provider_scope = plugin_storage_scope(io, None)
        assert provider_scope is not None
        assert provider_scope != scope
        assert plugin_storage_scope(io, None) == provider_scope
    with pl.Config(default_credential_provider=other_provider):
        assert plugin_storage_scope(io, None) not in (scope, provider_scope)
    assert plugin_storage_scope(io, None) == scope
    assert plugin_storage_scope(PyArrowFileIO({"key": object()}), None) is None  # type: ignore[dict-item]


class _ScanArgs(Exception):
    pass


def _capture_plugin_scan_storage_options(
    table: Any, plmonkeypatch: PlMonkeyPatch, storage_options: dict[str, Any] | None
) -> dict[str, Any] | None:
    def capture(*args: Any, **kwargs: Any) -> Any:
        raise _ScanArgs(kwargs["storage_options"])

    plmonkeypatch.setattr(plr, "_iceberg_plugin_scan", capture)
    with pytest.raises(_ScanArgs) as e:
        pl.scan_iceberg(table, storage_options=storage_options).collect()
    return e.value.args[0]  # type: ignore[no-any-return]


def test_iceberg_plugin_catalog_storage_options(
    table: Any, plmonkeypatch: PlMonkeyPatch
) -> None:
    # S3 properties apply to a table on S3.
    plmonkeypatch.setattr(
        table, "metadata_location", "s3://bucket/t/metadata/v1.metadata.json"
    )
    plmonkeypatch.setattr(
        table.io,
        "properties",
        {
            "s3.region": "eu-west-1",
            "s3.access-key-id": "vended-key",
            "s3.secret-access-key": "vended-secret",
            # PyIceberg timeouts are in seconds.
            "s3.connect-timeout": "60",
            "s3.request-timeout": "1.5",
        },
    )

    assert _capture_plugin_scan_storage_options(table, plmonkeypatch, None) == {
        "aws_region": "eu-west-1",
        "aws_access_key_id": "vended-key",
        "aws_secret_access_key": "vended-secret",
        "connect_timeout": "60000ms",
        "timeout": "1500ms",
    }

    # The user's credentials replace the catalog's.
    assert _capture_plugin_scan_storage_options(
        table, plmonkeypatch, {"aws_profile": "p"}
    ) == {
        "aws_region": "eu-west-1",
        "connect_timeout": "60000ms",
        "timeout": "1500ms",
        "aws_profile": "p",
    }

    # Other options keep them.
    assert _capture_plugin_scan_storage_options(
        table,
        plmonkeypatch,
        {
            "aws_region": "us-east-1",
            "max_retries": "3",
            "aws_server_side_encryption": "aws:kms",
            "aws_unsigned_payload": "true",
        },
    ) == {
        "aws_region": "us-east-1",
        "aws_access_key_id": "vended-key",
        "aws_secret_access_key": "vended-secret",
        "connect_timeout": "60000ms",
        "timeout": "1500ms",
        "max_retries": "3",
        "aws_server_side_encryption": "aws:kms",
        "aws_unsigned_payload": "true",
    }


def test_iceberg_plugin_renews_vended_credentials(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    from datetime import datetime

    expires_at = int(datetime.now().timestamp()) + 3600
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "a", LongType())),
        catalog_properties={
            "gcs.oauth2.token": "vended-token",
            "gcs.oauth2.token-expires-at": str(expires_at * 1000),
        },
    )
    tbl.metadata_location = "gs://bucket/t/metadata/v1.metadata.json"
    tbl.metadata = tbl.metadata.model_copy(update={"location": "gs://bucket/t"})

    def capture(*args: Any, **kwargs: Any) -> Any:
        raise _ScanArgs(kwargs)

    plmonkeypatch.setattr(plr, "_iceberg_plugin_scan", capture)
    with pytest.raises(_ScanArgs) as e:
        pl.scan_iceberg(tbl).collect()
    kwargs = e.value.args[0]

    # Passed by a provider renewing it, not as a fixed value.
    assert kwargs["storage_options"] is None
    provider = kwargs["credential_provider"].build_credential_provider()
    assert provider() == ({"bearer_token": "vended-token"}, expires_at - 60)
    # For the table's location, which the metadata and the data files are under.
    assert provider._location == "gs://bucket/t/"

    # A scan by catalog name carries only the name.
    import pickle

    from polars.io.iceberg import _catalog_resolver

    plmonkeypatch.setattr(catalog, "load_table", lambda identifier: tbl)
    plmonkeypatch.setattr(
        _catalog_resolver, "ICEBERG_CATALOG_RESOLVER", lambda name: catalog
    )
    with pytest.raises(_ScanArgs) as e:
        pl.scan_iceberg("ns.t", catalog="sales").collect()
    pickled = pickle.dumps(e.value.args[0]["credential_provider"])
    assert b"sales" in pickled
    assert b"SqlCatalog" not in pickled


def test_iceberg_plugin_catalog_storage_options_by_scheme() -> None:
    from polars.io.iceberg._plugin import _catalog_storage_options

    properties = {
        "client.access-key-id": "client-key",
        "client.region": "eu-west-1",
        "s3.region": "us-east-1",
        "s3.anonymous": "true",
    }
    # PyIceberg's `client.*` fallbacks, where the `s3.*` property is not set.
    assert _catalog_storage_options(properties, "s3://bucket/t.metadata.json") == {
        "aws_access_key_id": "client-key",
        "aws_region": "us-east-1",
        "aws_skip_signature": "true",
    }
    # Only for S3: other backends' properties don't apply.
    assert _catalog_storage_options(properties, "gs://bucket/t.metadata.json") == {}

    # As PyIceberg: empty values are unset, booleans as `strtobool`; a signer URI
    # alone does not enable remote signing.
    assert _catalog_storage_options(
        {
            "s3.region": "",
            "client.region": "eu-west-1",
            "s3.anonymous": "yes",
            "s3.role-arn": "",
            "s3.signer.uri": "https://signer",
        },
        "s3://bucket/t.metadata.json",
    ) == {"aws_region": "eu-west-1", "aws_skip_signature": "true"}


@pytest.mark.parametrize(
    ("key", "is_credential"),
    [
        ("aws_access_key_id", True),
        ("AWS_SESSION_TOKEN", True),
        ("aws_token", True),
        ("aws_profile", True),
        ("azure_storage_sas_token", True),
        ("azure_identity_endpoint", True),
        ("azure_storage_use_emulator", True),
        ("google_service_account_key", True),
        ("aws_region", False),
        ("aws_endpoint_url", False),
        ("aws_server_side_encryption", False),
        ("aws_unsigned_payload", False),
        ("max_retries", False),
        ("py-io-impl", False),
    ],
)
def test_iceberg_plugin_is_credential_key(key: str, is_credential: bool) -> None:
    from polars.io.iceberg._plugin import _is_credential_key

    assert _is_credential_key(key) == is_credential


@pytest.mark.parametrize(
    ("properties", "location"),
    [
        ({"s3.signer": "S3V4RestSigner"}, "s3://b/t.metadata.json"),
        ({"s3.remote-signing-enabled": "1"}, "s3://b/t.metadata.json"),
        ({"client.role-arn": "arn:aws:iam::1:role/r"}, "s3a://b/t.metadata.json"),
        ({"s3.profile-name": "p"}, "s3://b/t.metadata.json"),
        ({"adls.connection-string": "..."}, "abfss://c@a/t.metadata.json"),
        ({"gcs.service.host": "http://localhost"}, "gs://b/t.metadata.json"),
    ],
)
def test_iceberg_plugin_unsupported_io_properties(
    properties: dict[str, str], location: str
) -> None:
    from polars.io.iceberg._plugin import _catalog_storage_options

    with pytest.raises(NotImplementedError, match="unsupported"):
        _catalog_storage_options(properties, location)
    # Properties of other storage are ignored.
    _catalog_storage_options(properties, "file:///t.metadata.json")


@pytest.mark.parametrize("deletion_vectors", [False, True])
def test_iceberg_plugin_top_k_with_deletes(
    tmp_path: Path, deletion_vectors: bool
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "id", LongType())),
        properties={"write.parquet.row-group-limit": "10"},
    )
    tbl.append(pl.DataFrame({"id": range(22)}).to_arrow())
    tbl.append(pl.DataFrame({"id": range(22, 29)}).to_arrow())
    small = next(
        p
        for p in _data_file_paths(tbl)
        if pl.scan_parquet(p.removeprefix("file://")).select(pl.len()).collect().item()
        == 7
    )
    tbl = _add_position_deletes(tbl, {small: [3, 6]}, deletion_vectors=deletion_vectors)
    df = pl.DataFrame(tbl.scan().to_arrow())

    for _ in range(5):
        assert_frame_equal(
            pl.scan_iceberg(tbl).bottom_k(3, by="id").collect(engine="streaming"),
            df.bottom_k(3, by="id"),
        )


def _scan_plan(
    tbl: Any,
    planner: str,
    plmonkeypatch: PlMonkeyPatch,
    *,
    snapshot_id: int | None = None,
    fast_deletion_count: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """The serialized parquet scan of `tbl` as planned by `planner`."""
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)
    resolver = new_iceberg_scan_resolver(tbl)
    resolver.snapshot_id = snapshot_id
    resolver.fast_deletion_count = fast_deletion_count
    resolved = resolver.to_dataset_scan(**kwargs)
    assert resolved is not None
    lf, _ = resolved
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="'json' serialization format")
        scan: dict[str, Any] = json.loads(lf.serialize(format="json"))["Scan"]
    return scan


def _plan_parts(scan: dict[str, Any]) -> dict[str, Any]:
    """
    What a planner decides, comparable across planners.

    Known differences, removed here:
    - the equality groups, the files of a group and the position delete files of a data
      file are in any order (groups are ordered by content, references by the groups
      they name)
    - only the plugin sends the offset and the data file path of a deletion vector
    - Series names
    - the PyIceberg planner leaves out the identity values of trailing files that lack
      the field and have no `initial-default` (null either way)
    """
    args = scan["unified_scan_args"]
    n = len(scan["sources"]["Paths"])
    deletes = args["deletion_files"]
    if deletes is not None:
        groups = deletes["Iceberg"]["equality_groups"]
        for group in groups:
            group["files"].sort(key=lambda f: json.dumps(f, sort_keys=True))
        content = [json.dumps(g, sort_keys=True) for g in groups]
        order = sorted(range(len(groups)), key=content.__getitem__)
        rank = {old: new for new, old in enumerate(order)}
        deletes["Iceberg"]["equality_groups"] = [groups[i] for i in order]
        for d in deletes["Iceberg"]["by_source"].values():
            if d["equality"] is not None:
                d["equality"]["groups"] = sorted(
                    rank[g] for g in d["equality"]["groups"]
                )
        for d in deletes["Iceberg"]["by_source"].values():
            if d["position"] is not None and "DeletionVector" in d["position"]:
                d["position"]["DeletionVector"]["content_offset"] = None
                d["position"]["DeletionVector"]["data_file_path"] = None
            if d["position"] is not None and "PositionDeletes" in d["position"]:
                d["position"]["PositionDeletes"]["delete_files"].sort(
                    key=lambda f: f["path"]["inner"]
                )
    defaults = _decode_series(args["default_values"])
    if defaults is not None:
        iceberg = defaults["Iceberg"]
        for id, values in iceberg["identity_transformed_partition_fields"].items():
            if "Ok" in values and id not in iceberg["initial_defaults"]:
                values["Ok"] += [None] * (n - len(values["Ok"]))
    statistics = args["table_statistics"]
    return {
        "sources": scan["sources"],
        "source_sizes": args["source_sizes"],
        "row_count": args["row_count"],
        "deletion_files": deletes,
        "default_values": defaults,
        "column_mapping": args["column_mapping"],
        "table_statistics": (
            None
            if statistics is None
            else (
                pl.read_ipc_stream(bytes(statistics[0])).to_dict(as_series=False),
                statistics[1],
            )
        ),
    }


def _decode_series(value: Any) -> Any:
    """`value` with each serialized Series or scalar column as its values."""
    if isinstance(value, dict):
        if set(value) == {"Series"}:
            frame = pl.read_ipc_stream(io.BytesIO(bytes(value["Series"]["inner"])))
            return frame.to_series().to_list()
        if set(value) == {"Scalar"}:
            scalar = value["Scalar"]
            frame = pl.read_ipc_stream(io.BytesIO(bytes(scalar["unit_series"])))
            return frame.to_series().to_list() * scalar["length"]
        return {k: _decode_series(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_decode_series(v) for v in value]
    return value


def _plan_queries(tbl: Any) -> dict[str, dict[str, Any]]:
    first = tbl.schema().fields[0].name
    parent = tbl.current_snapshot().parent_snapshot_id
    return {
        "unfiltered": {},
        "filtered": {
            "filter_columns": [first],
            "pyarrow_predicate": f"pa.compute.field('{first}') >= 2",
        },
        "previous_snapshot": {"snapshot_id": parent},
    }


@requires_plugin_v2
@pytest.mark.parametrize("query", ["unfiltered", "filtered", "previous_snapshot"])
@pytest.mark.parametrize("name", sorted(EQUALITY_FIXTURES))
def test_iceberg_plugin_equality_plan_matches_pyiceberg(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, name: str, query: str
) -> None:
    tbl, _ = EQUALITY_FIXTURES[name](tmp_path)
    kwargs = _plan_queries(tbl)[query]

    plans = {
        planner: _plan_parts(_scan_plan(tbl, planner, plmonkeypatch, **kwargs))
        for planner in ("pyiceberg", "plugin")
    }
    for part in plans["pyiceberg"]:
        assert plans["plugin"][part] == plans["pyiceberg"][part], part


def _scope_value(value: Any) -> Any:
    """A partition value as the equality scope compares it (`iceberg.v2` rule 3)."""
    if isinstance(value, float):
        return ("float", "NaN" if math.isnan(value) else struct.pack(">d", value))
    if isinstance(value, uuid.UUID):
        return value.bytes
    return value


def _opened(path: str) -> str:
    """The path a scan opens for a manifest path (`iceberg.v2` rule 12)."""
    rest = path.removeprefix("file://")
    if (
        rest != path
        and rest[:1].isascii()
        and rest[:1].isalpha()
        and rest[1:2] == ":"
        and rest[2:3] in ("/", "\\")
    ):
        return f"file:///{rest}"
    return path


def _effective_pairs(scan: dict[str, Any]) -> set[tuple[str, str]]:
    """(data file, equality delete file) pairs that the plan applies."""
    sources = [p["inner"] for p in scan["sources"]["Paths"]]
    deletes = scan["unified_scan_args"]["deletion_files"]
    if deletes is None:
        return set()
    groups = deletes["Iceberg"]["equality_groups"]
    pairs = set()
    for source, file_deletes in deletes["Iceberg"]["by_source"].items():
        refs = file_deletes["equality"]
        if refs is None:
            continue
        for group in refs["groups"]:
            for f in groups[group]["files"]:
                if f["data_sequence_number"] > refs["data_sequence_number"]:
                    pairs.add((sources[int(source)], f["path"]["inner"]))
    return pairs


def _live_entries(tbl: Any, snapshot_id: int | None = None) -> list[Any]:
    """Live manifest entries, in manifest-list and manifest order."""
    snapshot = (
        tbl.current_snapshot()
        if snapshot_id is None
        else tbl.snapshot_by_id(snapshot_id)
    )
    return [
        e
        for m in snapshot.manifests(tbl.io)
        for e in m.fetch_manifest_entry(tbl.io, discard_deleted=True)
    ]


def _check_conformance(
    tbl: Any,
    scan: dict[str, Any],
    *,
    snapshot_id: int | None = None,
    partitions: dict[str, tuple[Any, ...]] | None = None,
    complete: bool = True,
) -> None:
    """
    Check a plan against the manifest entries (`iceberg.v2` rules 3-8).

    Independent of both planners. `partitions` replaces the partition tuples of the
    named files (PyIceberg decodes doubles as float32). Unless the plan is `complete`
    (filtered scans), only the planned data files are checked.
    """
    from pyiceberg.transforms import VoidTransform

    entries = [
        e for e in _live_entries(tbl, snapshot_id) if e.data_file.record_count != 0
    ]
    specs = tbl.specs()

    def partition(file: Any) -> tuple[Any, ...]:
        if partitions is not None and file.file_path in partitions:
            return partitions[file.file_path]
        return tuple(_scope_value(v) for v in file.partition)

    # Scans list the paths they open.
    data = {
        _opened(e.data_file.file_path): e for e in entries if e.data_file.content == 0
    }
    eq = [e for e in entries if e.data_file.content == 2]

    sources = [p["inner"] for p in scan["sources"]["Paths"]]
    # Sources in manifest order, without files of no records.
    if complete:
        assert sources == list(data)
    else:
        assert sources == [p for p in data if p in set(sources)]

    expect = set()
    for path in sources:
        d = data[path]
        for e in eq:
            spec = specs[e.data_file.spec_id]
            same_scope = all(
                isinstance(f.transform, VoidTransform) for f in spec.fields
            ) or (
                e.data_file.spec_id == d.data_file.spec_id
                and partition(e.data_file) == partition(d.data_file)
            )
            if same_scope and e.sequence_number > d.sequence_number:
                expect.add((path, _opened(e.data_file.file_path)))
    # Sound and complete: neither planner omits a delete by proof (rule 7).
    assert _effective_pairs(scan) == expect

    args = scan["unified_scan_args"]
    deletes = args["deletion_files"]
    if deletes is not None:
        groups = deletes["Iceberg"]["equality_groups"]
        referenced = set()
        for source, file_deletes in deletes["Iceberg"]["by_source"].items():
            refs = file_deletes["equality"]
            if refs is None:
                continue
            path = sources[int(source)]
            assert refs["data_sequence_number"] == data[path].sequence_number
            assert len(refs["groups"]) == len(set(refs["groups"]))
            referenced.update(refs["groups"])
        assert referenced == set(range(len(groups)))
        # Delete files as opened, at most as often as in the manifest.
        manifest_files = Counter(
            (_opened(p), seq)
            for p, seq in {e.data_file.file_path: e.sequence_number for e in eq}.items()
        )
        for group in groups:
            files = Counter(
                (f["path"]["inner"], f["data_sequence_number"]) for f in group["files"]
            )
            assert all(n <= manifest_files[f] for f, n in files.items())
        if referenced:
            assert args["row_count"] is None


@requires_plugin_v2
@pytest.mark.parametrize("planner", ["pyiceberg", "plugin"])
@pytest.mark.parametrize("name", sorted(EQUALITY_FIXTURES))
def test_iceberg_plugin_equality_plan_conforms(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, name: str, planner: str
) -> None:
    tbl, _ = EQUALITY_FIXTURES[name](tmp_path)
    for kwargs in _plan_queries(tbl).values():
        scan = _scan_plan(tbl, planner, plmonkeypatch, **kwargs)
        _check_conformance(
            tbl,
            scan,
            snapshot_id=kwargs.get("snapshot_id"),
            complete="filter_columns" not in kwargs,
        )
    if planner == "plugin":
        for snapshot in tbl.snapshots()[-2:]:
            _check_position_deletes(tbl, snapshot.snapshot_id)


def _added_files(tbl: Any) -> list[str]:
    """The files the current snapshot added."""
    current = tbl.current_snapshot().snapshot_id
    return [
        e.data_file.file_path
        for e in _live_entries(tbl)
        if e.status == 1 and e.snapshot_id == current
    ]


@requires_plugin_v2
def test_iceberg_plugin_equality_deletes_double_partitions(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    import pyarrow as pa
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import IdentityTransform
    from pyiceberg.typedef import Record
    from pyiceberg.types import FloatType

    # The plugin compares double partition values exactly (`iceberg.v2` rule 3); the
    # PyIceberg planner refuses them, as PyIceberg 0.12 reads them as float32.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", FloatType())
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p")),
    )
    # A float partition value, compared as a double after the promotion.
    tbl.append(pa.table({"k": [1, 2], "p": pa.array([0.5, 0.5], pa.float32())}))
    partitions = dict.fromkeys(_added_files(tbl), (_scope_value(0.5),))
    with tbl.update_schema() as update:
        update.update_column("p", DoubleType())
    tbl.refresh()

    # 0.1 and its neighbour are one float32; -0.0 and 0.0 are two partitions.
    values = [0.1, math.nextafter(0.1, 1.0), float("nan"), -0.0, 0.0]
    rows = [(1, 0.5), (2, 0.5)]
    for i, p in enumerate(values):
        data = pa.table({"k": [10 + i, 20 + i], "p": [p, p]})
        tbl = _add_equality_deletes(tbl, _keys(), [1], partition=Record(p), data=data)
        partitions.update(dict.fromkeys(_added_files(tbl), (_scope_value(p),)))
        rows += [(10 + i, p), (20 + i, p)]
    # Deletes of the same keys in four partitions; the NaN differs in its bits.
    nan = struct.unpack(">d", struct.pack(">Q", 0x7FF8000000000001))[0]
    for p in [0.1, nan, -0.0, 0.5]:
        tbl = _add_equality_deletes(
            tbl, _keys(1, 10, 11, 12, 13, 14), [1], partition=Record(p)
        )
        partitions.update(dict.fromkeys(_added_files(tbl), (_scope_value(p),)))

    deleted = {"(10, 0.1)", "(12, nan)", "(13, -0.0)", "(1, 0.5)"}
    expect = sorted(repr(r) for r in rows if repr(r) not in deleted)
    assert len(expect) == len(rows) - len(deleted)
    out = pl.scan_iceberg(tbl).collect()
    assert sorted(repr(r) for r in out.rows()) == expect
    _check_conformance(
        tbl, _scan_plan(tbl, "plugin", plmonkeypatch), partitions=partitions
    )

    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "pyiceberg")
    with pytest.raises(NotImplementedError, match="floating-point value"):
        pl.scan_iceberg(tbl).collect()


@requires_plugin_v2
def test_iceberg_plugin_equality_output_in_batches(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Group references count over the whole `equality_groups` stream.
    tbl, expect = EQUALITY_FIXTURES["scopes"](tmp_path)
    whole = _plan_parts(_scan_plan(tbl, "plugin", plmonkeypatch))
    plmonkeypatch.setenv("POLARS_ICEBERG_PLUGIN_TESTING_FAIL", "split_batches")
    assert _plan_parts(_scan_plan(tbl, "plugin", plmonkeypatch)) == whole
    assert sorted(pl.scan_iceberg(tbl).collect().rows()) == sorted(expect)


# The output checks of the host, by testing case of the plugin.
_MALFORMED_OUTPUTS = {
    "null_deletes_list": "deletes: null list of file 0",
    "null_delete": "deletes: null delete of file 0",
    "null_equality_groups_list": "files.equality_groups: null list",
    "null_group_ref": "files.equality_groups: null element",
    "null_group": "equality_groups: null row",
    "null_equality_ids": "equality_groups.equality_ids: null list",
    "null_equality_id": "equality_groups.equality_ids: null element",
    "null_group_files": "equality_groups.files: null list",
    "null_group_file": "equality_groups.files: null file",
    "null_group_file_path": "null path, sequence number or size",
    "null_group_file_sequence_number": "null path, sequence number or size",
    "null_group_file_size": "null path, sequence number or size",
    "group_ref_out_of_range": "reference unknown group",
    "group_ref_repeated": "reference group 0 twice",
    "missing_sequence_number": "has equality groups and no data sequence number",
    "empty_group": "group 0 has no files",
    "empty_equality_ids": "expected ascending distinct IDs",
    "ids_not_ascending": "expected ascending distinct IDs",
    "id_not_in_keys": "is not in equality_keys",
    "path_twice_in_group": "twice",
    "unreferenced_group": "is not referenced",
    "vector_beside_position": "has a deletion vector and position delete files",
    "row_count_with_equality": "row count with equality deletes",
    "row_count_with_shared": "row count with shared position delete files",
    "constants_present_without_constants": "without constants",
    "two_vectors": "has two deletion vectors",
    # The list of kinds is closed.
    "unknown_kind": 'deletes: unknown kind "unknown"',
    "float_key": "has type f64",
    "unused_key": "equality_keys: key 2147483647 is in no equality group",
    "key_field_id_differs": "equality_keys: field",
    "table_values_two_rows": "table_values: 2 rows, expected at most 1",
    # Types are checked before values are converted.
    "float_group_ref": "files: 'equality_groups' has type",
    "float_sequence_number": "files: 'data_sequence_number' has type",
    "float_equality_id": "equality_groups: 'equality_ids' has type",
    "missing_deletes": "files: missing column 'deletes'",
    "null_delete_size": "deletes: null size",
}


@requires_plugin_v2
@pytest.mark.parametrize("case", sorted(_MALFORMED_OUTPUTS))
def test_iceberg_plugin_equality_malformed_output_refused(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, case: str
) -> None:
    tbl, _ = EQUALITY_FIXTURES["scopes"](tmp_path)
    plmonkeypatch.setenv("POLARS_ICEBERG_PLUGIN_TESTING_FAIL", f"malformed:{case}")
    with pytest.raises(
        pl.exceptions.ComputeError, match=re.escape(_MALFORMED_OUTPUTS[case])
    ):
        pl.scan_iceberg(tbl).collect()


@requires_plugin_v2
def test_iceberg_plugin_unused_equality_key_without_groups_refused(
    table: Any, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_ICEBERG_PLUGIN_TESTING_FAIL", "malformed:unused_key")
    with pytest.raises(
        pl.exceptions.ComputeError, match="key 2147483647 is in no equality group"
    ):
        pl.scan_iceberg(table).collect()


@requires_plugin_v2
@pytest.mark.parametrize("planner", ["plugin", None])
@pytest.mark.parametrize(
    ("case", "error", "match"),
    [
        # A struct field with a child of type `ICEBERG:type` "variant", which this
        # host cannot read: the default planner plans the table with PyIceberg.
        ("foreign_type", NotImplementedError, 'type "variant" of field "foreign.v"'),
        # An extension type `iceberg.v2` does not use, without `ICEBERG:type`:
        # malformed output, also with the default planner.
        ("unlisted_type", pl.exceptions.ComputeError, 'field "ext" has type'),
    ],
)
def test_iceberg_plugin_types_outside_the_list_refused(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    case: str,
    error: type[Exception],
    match: str,
    planner: str | None,
) -> None:
    tbl, expect = EQUALITY_FIXTURES["scopes"](tmp_path)
    plmonkeypatch.setenv("POLARS_ICEBERG_PLUGIN_TESTING_FAIL", f"malformed:{case}")
    if planner is None:
        plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    if planner is None and error is NotImplementedError:
        rows = pl.scan_iceberg(tbl).collect().rows()
        assert sorted(rows, key=repr) == sorted(expect, key=repr)
    else:
        with pytest.raises(error, match=re.escape(match)):
            pl.scan_iceberg(tbl).collect()


def test_iceberg_plugin_v1_only_shared_position_deletes(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # A position delete file of a partition: `iceberg.v2` plans it.
    tbl = _new_table(tmp_path)
    path = _data_file_paths(tbl)[0]
    tbl = _add_position_deletes(tbl, {path: [0]}, path_bounds=False)
    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", (ID_V1,))
    with pytest.raises(
        NotImplementedError,
        match=re.escape(
            f"provides {ID_V1}; `pip install --upgrade 'polars_iceberg>=0.2.0'` "
            f"provides {ID_V2}"
        ),
    ) as e:
        pl.scan_iceberg(tbl).collect()
    assert "not limited to one data file" in str(e.value)


def test_iceberg_plugin_v1_only_other_refusal(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    # Plugin 0.2.0 refuses this table too: no upgrade hint.
    import pyarrow as pa
    from pyiceberg.manifest import FileFormat

    tbl = _new_table(tmp_path)
    tbl = _append_hand_built_data_file(
        tbl,
        pa.table({"a": pa.array([1], pa.int64()), "b": ["x"]}),
        file_format=FileFormat.ORC,
    )
    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", (ID_V1,))
    with pytest.raises(NotImplementedError, match="non-parquet data file format") as e:
        pl.scan_iceberg(tbl).collect()
    assert "pip install" not in str(e.value)


@pytest.mark.parametrize("planner", [None, "plugin"])
def test_iceberg_plugin_v1_only_equality_deletes(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, planner: str | None
) -> None:
    # A plugin that provides only `iceberg.v1` refuses equality deletes: PyIceberg
    # plans the scan, or the error names the upgrade.
    tbl, expect = EQUALITY_FIXTURES["basic"](tmp_path)
    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", (ID_V1,))
    if planner is None:
        plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
        assert sorted(pl.scan_iceberg(tbl).collect().rows()) == sorted(expect)
    else:
        with pytest.raises(
            NotImplementedError,
            match=re.escape(
                f"provides {ID_V1}; `pip install --upgrade 'polars_iceberg>=0.2.0'` "
                f"provides {ID_V2}"
            ),
        ):
            pl.scan_iceberg(tbl).collect()


@requires_plugin_v2
def test_iceberg_plugin_equality_deletes_verbose(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    tbl, _ = EQUALITY_FIXTURES["scopes"](tmp_path)
    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    pl.scan_iceberg(tbl).collect()
    stderr = capfd.readouterr().err
    assert f"plugin ID: {ID_V2}" in stderr
    assert "num_equality_delete_groups: 3, num_equality_delete_files: 3" in stderr
    assert "plan with PyIceberg" not in stderr


def _check_shared_rows(
    tbl: Any, plmonkeypatch: PlMonkeyPatch, snapshot_id: int | None = None
) -> None:
    """
    Check the rows of the plugin's plan against the PyIceberg reader.

    Read natively, with `position_shared` files; no row count from metadata when one is
    listed (rule 8), also with `fast_deletion_count`.
    """
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "plugin")
    expect = pl.scan_iceberg(
        tbl, snapshot_id=snapshot_id, reader_override="pyiceberg"
    ).collect()
    for fast_deletion_count in (False, True):
        lf = pl.scan_iceberg(
            tbl, snapshot_id=snapshot_id, fast_deletion_count=fast_deletion_count
        )
        assert_frame_equal(lf.collect(), expect, check_row_order=False)
        assert lf.select(pl.len()).collect().item() == expect.height
    scan = _scan_plan(
        tbl, "plugin", plmonkeypatch, snapshot_id=snapshot_id, fast_deletion_count=True
    )
    deletes = scan["unified_scan_args"]["deletion_files"]
    shared = [
        f
        for d in ([] if deletes is None else deletes["Iceberg"]["by_source"].values())
        if d["position"] is not None and "PositionDeletes" in d["position"]
        for f in d["position"]["PositionDeletes"]["delete_files"]
        if f["shared"]
    ]
    if shared:
        assert scan["unified_scan_args"]["row_count"] is None


def _plugin_deletes(tbl: Any, snapshot_id: int | None = None) -> dict[str, list[Any]]:
    """
    The deletes the plugin lists per data file, as tuples.

    `(kind, path, content_offset, size, record_count, content_size_in_bytes)`.
    """
    files = wrap_df(
        plr._iceberg_plugin_files_for_testing(
            polars_iceberg._capsule(ID_V2),
            metadata_location=tbl.metadata_location,
            snapshot_id=snapshot_id,
            row_filter=None,
            filter_columns=None,
        )
    )
    fields = (
        "kind",
        "path",
        "content_offset",
        "size",
        "record_count",
        "content_size_in_bytes",
    )
    return {
        row["path"]: [tuple(d[f] for f in fields) for d in row["deletes"]]
        for row in files.select("path", "deletes").iter_rows(named=True)
    }


def _plugin_files(
    tbl: Any, snapshot_id: int | None = None
) -> dict[str, list[tuple[str, str]]]:
    """The deletes the plugin lists per data file, as `(kind, path)`."""
    return {
        path: [(d[0], d[1]) for d in deletes]
        for path, deletes in _plugin_deletes(tbl, snapshot_id).items()
    }


def _local_path(path: str) -> str:
    """The local path of a `file` URI (also `file://C:/`), or a path."""
    return re.sub(r"^file:(//)?(/(?=[A-Za-z]:/))?", "", path)


def _avro_file(path: str) -> tuple[dict[str, str], list[Any]]:
    """
    The metadata and records of an Avro object container file.

    Decoded with the file's own schema, not PyIceberg's read schemas. Records are dicts
    by field name; arrays of logical type `map` (Iceberg's maps with non-string keys)
    are dicts; decimals are unscaled ints, uuids `uuid.UUID`.
    """
    import zlib

    buf = io.BytesIO(Path(_local_path(path)).read_bytes())

    def long() -> int:
        shift = n = 0
        while True:
            b = buf.read(1)[0]
            n |= (b & 0x7F) << shift
            shift += 7
            if not b & 0x80:
                return (n >> 1) ^ -(n & 1)

    def raw() -> bytes:
        return buf.read(long())

    names: dict[str, Any] = {}

    def register(schema: Any) -> None:
        if isinstance(schema, list):
            for s in schema:
                register(s)
        elif isinstance(schema, dict):
            if "name" in schema and schema.get("type") in ("record", "fixed", "enum"):
                names[schema["name"]] = schema
            for f in schema.get("fields", []):
                register(f["type"])
            for key in ("items", "values"):
                if key in schema:
                    register(schema[key])
            if isinstance(schema.get("type"), (dict, list)):
                register(schema["type"])

    def logical(schema: dict[str, Any], value: Any) -> Any:
        match schema.get("logicalType"):
            case "decimal":
                return int.from_bytes(value, "big", signed=True)
            case "uuid":
                if isinstance(value, bytes):
                    return uuid.UUID(bytes=value)
                return uuid.UUID(value)
        return value

    def read(schema: Any) -> Any:
        if isinstance(schema, list):
            return read(schema[long()])
        if isinstance(schema, str):
            schema = names.get(schema, {"type": schema})
        kind = schema["type"]
        if isinstance(kind, (dict, list)):
            return read(kind)
        if kind in names:
            return read(names[kind])
        match kind:
            case "null":
                return None
            case "boolean":
                return buf.read(1) != b"\x00"
            case "int" | "long":
                return long()
            case "float":
                return struct.unpack("<f", buf.read(4))[0]
            case "double":
                return struct.unpack("<d", buf.read(8))[0]
            case "bytes":
                return logical(schema, raw())
            case "string":
                return logical(schema, raw().decode())
            case "fixed":
                return logical(schema, buf.read(schema["size"]))
            case "enum":
                return schema["symbols"][long()]
            case "array" | "map":
                items: list[Any] = []
                while count := long():
                    if count < 0:
                        count = -count
                        long()
                    for _ in range(count):
                        if kind == "map":
                            items.append((raw().decode(), read(schema["values"])))
                        else:
                            items.append(read(schema["items"]))
                if kind == "map":
                    return dict(items)
                if schema.get("logicalType") == "map":
                    return {i["key"]: i["value"] for i in items}
                return items
            case "record":
                return {f["name"]: read(f["type"]) for f in schema["fields"]}
        msg = f"Avro type {kind}"
        raise NotImplementedError(msg)

    container = buf
    assert buf.read(4) == b"Obj\x01"
    meta = {k: v.decode() for k, v in read({"type": "map", "values": "bytes"}).items()}
    sync = buf.read(16)
    schema = json.loads(meta["avro.schema"])
    register(schema)
    codec = meta.get("avro.codec", "null")
    assert codec in ("null", "deflate"), codec
    records: list[Any] = []
    while container.tell() < len(container.getbuffer()):
        buf = container
        count = long()
        block = raw()
        assert buf.read(16) == sync
        buf = io.BytesIO(block if codec == "null" else zlib.decompress(block, -15))
        records.extend(read(schema) for _ in range(count))
    return meta, records


def _manifest_entries(tbl: Any, snapshot_id: int | None = None) -> list[Any]:
    """
    The live entries of a snapshot's manifests, decoded by `_avro_file`.

    Data file fields, with the manifest's `spec_id` and the inherited `sequence_number`.
    """
    snapshot = (
        tbl.current_snapshot()
        if snapshot_id is None
        else tbl.snapshot_by_id(snapshot_id)
    )
    entries = []
    for manifest in _avro_file(snapshot.manifest_list)[1]:
        for entry in _avro_file(manifest["manifest_path"])[1]:
            if entry["status"] == 2:
                continue
            sequence_number = entry.get("sequence_number")
            if sequence_number is None and entry["status"] == 1:
                sequence_number = manifest.get("sequence_number")
            entries.append(
                {
                    **entry["data_file"],
                    "spec_id": manifest.get("partition_spec_id", 0),
                    "sequence_number": sequence_number or 0,
                }
            )
    return entries


def _check_position_deletes(tbl: Any, snapshot_id: int | None = None) -> None:
    """
    Check the position deletes and vectors of a plan against the manifests.

    The plan is `_plugin_deletes`; the manifests are decoded by `_avro_file`. As
    `iceberg.v2` rules 9 and 12: same spec and partition, sequence number `>=`, a
    referenced data file or `file_path` bounds that can match the data file's path as
    written; a vector supersedes position delete files. `position` for a file whose
    metadata names one data file. A vector's offset and length select a blob of the
    data file. Rule 11: no plan if a file that names a data file has another spec or
    partition and is not older than it, or is an older vector.
    """
    entries = [e for e in _manifest_entries(tbl, snapshot_id) if e["record_count"] != 0]

    def scope(file: Any) -> tuple[Any, ...]:
        values = file["partition"].values()
        return (file["spec_id"], *(_scope_value(v) for v in values))

    def bound(file: Any, key: str) -> bytes | None:
        return (file.get(key) or {}).get(2147483546)

    def referenced(file: Any) -> str | None:
        lower, upper = bound(file, "lower_bounds"), bound(file, "upper_bounds")
        path: str | None = file.get("referenced_data_file")
        if path is None and lower is not None and lower == upper:
            path = lower.decode()
        return path

    data = {e["file_path"]: e for e in entries if e.get("content", 0) == 0}
    deletes = [e for e in entries if e.get("content", 0) == 1]
    refused = [
        (f["file_path"], path)
        for f in deletes
        if (path := referenced(f)) in data
        and (
            (
                f["file_format"] == "PUFFIN"
                and f["sequence_number"] < data[path]["sequence_number"]
            )
            or (
                scope(f) != scope(data[path])
                and f["sequence_number"] >= data[path]["sequence_number"]
            )
        )
    ]
    if refused:
        with pytest.raises(
            NotImplementedError,
            match=r"of another partition spec or partition|older than its data file",
        ):
            _plugin_deletes(tbl, snapshot_id)
        return
    listed = _plugin_deletes(tbl, snapshot_id)

    assert sorted(listed) == sorted(data)
    for path, listed_deletes in listed.items():
        d = data[path]
        position, vectors = set(), set()
        for f in deletes:
            if scope(f) != scope(d) or f["sequence_number"] < d["sequence_number"]:
                continue
            lower, upper = bound(f, "lower_bounds"), bound(f, "upper_bounds")
            target = referenced(f)
            if target is not None and target != path:
                continue
            if target is None and lower is not None and upper is not None:
                if not (lower <= path.encode() <= upper):
                    continue
            record_count = f["record_count"] if f["record_count"] >= 0 else None
            if f["file_format"] == "PUFFIN":
                assert target is not None
                vectors.add(
                    (
                        "deletion_vector",
                        f["file_path"],
                        f["content_offset"],
                        f["file_size_in_bytes"],
                        record_count,
                        f["content_size_in_bytes"],
                    )
                )
            else:
                position.add(
                    (
                        "position" if target is not None else "position_shared",
                        f["file_path"],
                        None,
                        f["file_size_in_bytes"],
                        record_count,
                        None,
                    )
                )
        expected = vectors or position
        assert Counter(listed_deletes) == Counter(expected), (path, expected)
        for kind, delete_path, offset, _, _, length in listed_deletes:
            if kind != "deletion_vector":
                continue
            blobs = _puffin_blobs(delete_path)
            if offset is not None:
                blobs = [
                    b for b in blobs if (b["offset"], b["length"]) == (offset, length)
                ]
                assert len(blobs) == 1, (path, delete_path, offset)
            targets = [
                b["properties"]["referenced-data-file"]
                for b in blobs
                if b["type"] == "deletion-vector-v1"
            ]
            assert targets.count(path) == 1, (path, delete_path, offset)


def _puffin_blobs(path: str) -> list[Any]:
    """The blobs of a Puffin file's footer."""
    data = Path(_local_path(path)).read_bytes()
    # Footer: magic, payload, payload size (4, LE), flags (4), magic.
    size = int.from_bytes(data[-12:-8], "little")
    blobs: list[Any] = json.loads(data[-12 - size : -12])["blobs"]
    return blobs


def _shared_position_table(tmp_path: Path, *, vector: bool) -> Any:
    """Position delete files of a partition: of two data files, and without bounds."""
    import pyarrow as pa
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import IdentityTransform
    from pyiceberg.typedef import Record

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", StringType())
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p")),
    )
    for ks, ps in [([1, 2, 3], ["a"] * 3), ([4, 5, 6], ["a"] * 3), ([7, 8], ["b"] * 2)]:
        tbl.append(pa.table({"k": pa.array(ks, pa.int64()), "p": ps}))
    # Data files by their first key.
    by_key = {
        pl.read_parquet(f.file_path.removeprefix("file://"))["k"][0]: f.file_path
        for f in _plugin_data_files(tbl)
    }
    a1, a2, b1 = by_key[1], by_key[4], by_key[7]
    tbl = _add_position_deletes(
        tbl, {a1: [0], a2: [1]}, single_delete_file=True, partition=Record("a")
    )
    tbl = _add_position_deletes(tbl, {b1: [0]}, partition=Record("b"))
    tbl = _add_position_deletes(
        tbl, {a1: [1]}, path_bounds=False, partition=Record("a")
    )
    if vector:
        # Supersedes the shared files for this data file only.
        tbl = _add_position_deletes(
            tbl, {a2: [2]}, deletion_vectors=True, partition=Record("a")
        )
        tbl = _add_equality_deletes(tbl, _keys(8), [1], partition=Record("b"))
    # Newer than every delete.
    tbl.append(pa.table({"k": pa.array([9], pa.int64()), "p": ["a"]}))
    return tbl


def _plugin_data_files(tbl: Any) -> list[Any]:
    return [e.data_file for e in _live_entries(tbl) if e.data_file.content == 0]


@requires_plugin_v2
@pytest.mark.parametrize("vector", [False, True])
def test_iceberg_plugin_shared_position_deletes_listed_and_read(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, vector: bool
) -> None:
    tbl = _shared_position_table(tmp_path, vector=vector)
    for snapshot in tbl.snapshots():
        _check_position_deletes(tbl, snapshot.snapshot_id)
    kinds = sorted(k for listed in _plugin_files(tbl).values() for k, _ in listed)
    expect = (
        ["deletion_vector", "position", "position_shared", "position_shared"]
        if vector
        else ["position", *["position_shared"] * 4]
    )
    assert kinds == expect

    # Each data file keeps the rows of a shared file that name it (rule 9); the vector
    # supersedes the shared files of its data file only.
    rows = (
        [(3, "a"), (4, "a"), (5, "a"), (9, "a")]
        if vector
        else [(3, "a"), (4, "a"), (6, "a"), (8, "b"), (9, "a")]
    )
    if not vector:
        # The PyIceberg reader cannot apply the equality delete of the other table.
        _check_shared_rows(tbl, plmonkeypatch)
    for planner in ("plugin", "pyiceberg"):
        plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)
        for fast_deletion_count in (False, True):
            lf = pl.scan_iceberg(tbl, fast_deletion_count=fast_deletion_count)
            assert sorted(lf.collect().rows()) == rows
            assert lf.select(pl.len()).collect().item() == len(rows)
    scan = _scan_plan(tbl, "plugin", plmonkeypatch, fast_deletion_count=True)
    assert scan["unified_scan_args"]["row_count"] is None


@requires_plugin_v2
@pytest.mark.parametrize(
    ("data_dir", "other_dir"),
    [
        ("file://C:/w", "file:///C:/w"),
        ("file:///C:/w", "file://C:/w"),
        # A host with a port: opened unchanged (rule 12).
        ("file://h:8020/w", "file:///h:8020/w"),
    ],
)
def test_iceberg_plugin_paths_compared_as_written(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, data_dir: str, other_dir: str
) -> None:
    import pyarrow as pa

    tbl = _new_table(tmp_path)
    for name in "abc":
        tbl = _append_hand_built_data_file(
            tbl,
            pa.table({"a": pa.array([1], pa.int64()), "b": ["x"]}),
            file_path=f"{data_dir}/{name}.parquet",
        )
    # Deletes name data files by their manifest path, as written (rule 12): those in
    # the other spelling match none.
    for d in (data_dir, other_dir):
        a, b, c = (f"{d}/{name}.parquet" for name in "abc")
        tbl = _add_position_deletes(
            tbl, {a: [0]}, referenced_data_file=True, path_bounds=False
        )
        tbl = _add_position_deletes(tbl, {a if d == data_dir else b: [0]})
        # Bounds a..c: also b.
        tbl = _add_position_deletes(tbl, {a: [0], c: [0]}, single_delete_file=True)
        tbl = _add_position_deletes(
            tbl, {c if d == data_dir else b: [0]}, deletion_vectors=True
        )

    kinds = {
        path: sorted(kind for kind, _ in deletes)
        for path, deletes in _plugin_files(tbl).items()
        if path.startswith(data_dir + "/")
    }
    assert kinds == {
        f"{data_dir}/a.parquet": ["position", "position", "position_shared"],
        f"{data_dir}/b.parquet": ["position_shared"],
        f"{data_dir}/c.parquet": ["deletion_vector"],
    }
    _check_position_deletes(tbl)

    # Two files of a group, `file://C:/x.parquet` and `file:///C:/x.parquet` (rule 12):
    # distinct files, each opened as `file:///C:/x.parquet`.
    tbl = _add_equality_deletes(tbl, pa.table({"a": pa.array([1], pa.int64())}), [1])
    plmonkeypatch.setenv(
        "POLARS_ICEBERG_PLUGIN_TESTING_FAIL", "malformed:group_paths_in_two_spellings"
    )
    scan = json.dumps(_scan_plan(tbl, "plugin", plmonkeypatch))
    assert scan.count('"file:///C:/x.parquet"') == 2
    assert "file://C:/x.parquet" not in scan


@requires_plugin_v2
@pytest.mark.parametrize("contract", [ID_V1, ID_V2])
@pytest.mark.parametrize("case", ["partition", "spec", "older_vector"])
def test_iceberg_plugin_single_target_deletes_refused_as_java_does(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, contract: str, case: str
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.transforms import IdentityTransform
    from pyiceberg.typedef import Record

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", StringType())
        ),
        partition_spec=(
            PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p"))
            if case == "partition"
            else None
        ),
    )
    rows = pa.table({"k": pa.array([1, 2, 3], pa.int64()), "p": ["a"] * 3})
    tbl.append(rows)
    [path] = [f.file_path for f in _plugin_data_files(tbl)]
    tbl = _add_position_deletes(
        tbl, {path: [0]}, partition=Record("a") if case == "partition" else None
    )
    if case == "older_vector":
        # A vector of a data file added after it.
        later = tmp_path / "later.parquet"
        pq.write_table(rows, later)
        tbl = _add_position_deletes(
            tbl, {format_file_uri_iceberg(later): [2]}, deletion_vectors=True
        )
        tbl.add_files([format_file_uri_iceberg(later)])
        tbl = tbl.catalog.load_table(tbl.name())
        match = "older than its data file"
    else:
        if case == "spec":
            with tbl.update_spec() as update:
                update.add_identity("p")
            tbl = tbl.catalog.load_table(tbl.name())
        # The data file's path, of another partition or spec.
        wrong = Record("b") if case == "partition" else Record("a")
        tbl = _add_position_deletes(tbl, {path: [1]}, partition=wrong)
        tbl = _add_position_deletes(
            tbl, {path: [2]}, deletion_vectors=True, partition=wrong
        )
        match = "of another partition spec or partition"

    def scan(filtered: bool = False) -> pl.DataFrame:
        lf = pl.scan_iceberg(tbl)
        return (lf.filter(pl.col("p") == "a") if filtered else lf).collect()

    _check_position_deletes(tbl)
    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", (contract,))
    with pytest.raises(NotImplementedError, match=match):
        scan()
    # Partition pruning skips the delete manifest of `b`, which is then not
    # inspected (rule 11), as the PyIceberg planner skips it.
    filtered = scan(filtered=True) if case == "partition" else None
    # The default planner plans the table with PyIceberg.
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "pyiceberg")
    expect = scan()
    if filtered is not None:
        assert sorted(filtered["k"]) == [2, 3]
        assert_frame_equal(filtered, scan(filtered=True), check_row_order=False)
    plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    assert_frame_equal(scan(), expect, check_row_order=False)


@pytest.mark.parametrize(
    "path",
    [
        "file://C:/w/a.parquet",
        "file://C:\\w\\a.parquet",
        "file:///C:/w/a.parquet",
        "file://h:8020/w/a.parquet",
        "file://C:",
        "file://C:w",
        "file://é:/w/a.parquet",
        "s3://b/C:/w/a.parquet",
    ],
)
def test_iceberg_pyiceberg_planner_opens_paths_as_the_plugin_host(path: str) -> None:
    assert _normalize_windows_iceberg_file_uri(path) == _opened(path)


@requires_plugin_v2
@pytest.mark.parametrize("file_format", ["AVRO", "ORC"])
def test_iceberg_plugin_vector_supersedes_position_deletes_of_any_format(
    tmp_path: Path, file_format: str
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "v", StringType())
        ),
    )
    tbl.append(pa.table({"k": pa.array([1, 2, 3], pa.int64()), "v": ["a", "b", "c"]}))
    tbl.append(pa.table({"k": pa.array([4, 5, 6], pa.int64()), "v": ["d", "e", "f"]}))
    first, second = sorted(
        (f.file_path for f in _plugin_data_files(tbl)),
        key=lambda path: pl.read_parquet(_local_path(path))["k"][0],
    )
    # A position delete file of both data files, labelled `file_format`, and a vector
    # of the first.
    tbl = _add_position_deletes(
        tbl,
        {first: [0], second: [0]},
        single_delete_file=True,
        file_format=FileFormat(file_format),
    )
    tbl = _add_position_deletes(tbl, {first: [0, 1]}, deletion_vectors=True)

    # Only the first data file: the vector supersedes the delete file (rule 9).
    lf = pl.scan_iceberg(tbl).filter(pl.col("k") <= 3)
    assert lf.collect().rows() == [(3, "c")]
    # The second data file needs the delete file.
    with pytest.raises(NotImplementedError, match=f"format {file_format}"):
        pl.scan_iceberg(tbl).collect()


@requires_plugin_v2
@pytest.mark.parametrize(
    ("contract", "value", "delete"),
    [
        (ID_V1, None, "position"),
        (ID_V2, None, "position"),
        (ID_V1, "a", "position"),
        (ID_V2, "a", "position"),
        (ID_V2, None, "position_shared"),
        (ID_V2, None, "equality"),
    ],
)
def test_iceberg_plugin_unknown_transform_deletes(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    contract: str,
    value: str | None,
    delete: str,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", StringType())
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p")),
    )
    schema = pa.schema(
        [
            pa.field("k", pa.int64(), metadata={b"PARQUET:field_id": b"1"}),
            pa.field("p", pa.string(), metadata={b"PARQUET:field_id": b"2"}),
        ]
    )
    tbl = _append_hand_built_data_file(
        tbl,
        pa.table({"k": [1, 2], "p": [value] * 2}, schema=schema),
        partition=Record(value),
    )
    if delete == "equality":
        tbl = _add_equality_deletes(tbl, _keys(1), [1], partition=Record(value))
    else:
        # A position delete file that names its data file, or one of its partition.
        [path] = [f.file_path for f in _plugin_data_files(tbl)]
        tbl = _add_position_deletes(
            tbl,
            {path: [0]},
            partition=Record(value),
            path_bounds=delete == "position",
        )
    # The same table, with a partition transform no planner knows.
    location = Path(_local_path(tbl.metadata_location))
    metadata = json.loads(location.read_text())
    for spec in metadata["partition-specs"]:
        for field in spec["fields"]:
            field["transform"] = "zorder"
    other = location.with_name("99999-unknown-transform.metadata.json")
    other.write_text(json.dumps(metadata))

    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", (contract,))
    # Identical stored values are equal under any transform, null too.
    assert pl.scan_iceberg(str(other)).collect().rows() == [(2, value)]


@requires_plugin_v2
@pytest.mark.parametrize("contract", [ID_V1, ID_V2])
@pytest.mark.parametrize(
    ("case", "expect"),
    [
        # A delete file without `file_path` bounds of another partition.
        ("other_partition", [1, 2, 4, 5]),
        ("null_partition", [1, 2, 4, 5]),
        # Only data files of another partition are selected.
        ("filtered", [4, 5]),
        # A delete file that names its data file, `p` stored as long and as int.
        ("promoted", [2, 4, 5]),
        # `d` stored as 0.0 and NaN, and as NaN with the same bits.
        ("zero_and_nan", [1, 2, 4, 5]),
        ("nan_same_bits", [2, 4, 5]),
        # Refused: `p` stored as long and as int, -0.0 and 0.0, NaNs of different bits.
        ("promoted_unknown", "cannot be compared"),
        ("zero", "cannot be compared"),
        ("nan_other_bits", "cannot be compared"),
    ],
)
def test_iceberg_plugin_unknown_transform_partitions(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    contract: str,
    case: str,
    expect: list[int] | str,
) -> None:
    # `q`, and `p` or `d` in the refused cases, get a transform no planner knows.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()),
            NestedField(2, "q", StringType()),
            NestedField(3, "p", IntegerType()),
            NestedField(4, "d", DoubleType()),
        ),
        partition_spec=PartitionSpec(
            PartitionField(2, 1000, IdentityTransform(), "q"),
            PartitionField(3, 1001, IdentityTransform(), "p"),
            PartitionField(4, 1002, IdentityTransform(), "d"),
        ),
    )
    schema = pa.schema(
        [
            pa.field(name, dtype, metadata={b"PARQUET:field_id": str(i).encode()})
            for i, (name, dtype) in enumerate(
                [("k", pa.int64()), ("q", pa.string()), ("p", pa.int32())]
                + [("d", pa.float64())],
                start=1,
            )
        ]
    )
    data_d = math.nan if case.startswith("nan") else 0.0
    for keys, q in [([1, 2], "a"), ([4, 5], "b")]:
        rows = {"k": keys, "q": [q] * 2, "p": [7] * 2, "d": [data_d] * 2}
        # With bounds of `k`, for the filter to prune.
        tbl = _append_hand_built_data_file(
            tbl,
            pa.table(rows, schema=schema),
            partition=Record(q, 7, data_d),
            lower_bounds={1: struct.pack("<q", keys[0])},
            upper_bounds={1: struct.pack("<q", keys[-1])},
        )
    if case.startswith("promoted"):
        with tbl.update_schema() as update:
            update.update_column("p", LongType())
    first = min(
        (f.file_path for f in _plugin_data_files(tbl)),
        key=lambda path: pl.read_parquet(_local_path(path))["k"][0],
    )
    delete_q = {"other_partition": "c", "null_partition": None}.get(case, "a")
    tbl = _add_position_deletes(
        tbl,
        {first: [0]},
        partition=Record(
            delete_q,
            7,
            {
                "zero": -0.0,
                "zero_and_nan": math.nan,
                "nan_same_bits": math.nan,
                "nan_other_bits": struct.unpack(
                    "<d", struct.pack("<Q", 0x7FF8000000000001)
                )[0],
            }.get(case, 0.0),
        ),
        path_bounds=case == "promoted",
    )
    unknown = {"q"} | {
        "promoted_unknown": {"p"},
        "zero": {"d"},
        "zero_and_nan": {"d"},
        "nan_same_bits": {"d"},
        "nan_other_bits": {"d"},
    }.get(case, set())
    location = Path(_local_path(tbl.metadata_location))
    metadata = json.loads(location.read_text())
    for spec in metadata["partition-specs"]:
        for field in spec["fields"]:
            if field["name"] in unknown:
                field["transform"] = "zorder"
    other = location.with_name("99999-unknown-transform.metadata.json")
    other.write_text(json.dumps(metadata))

    if case == "nan_same_bits" and contract == ID_V1:
        # The delete applies, and `iceberg.v1` refuses one shared by data files.
        expect = "not limited to one data file"
    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", (contract,))
    lf = pl.scan_iceberg(str(other)).select("k")
    if case == "filtered":
        lf = lf.filter(pl.col("k") >= 4)
    if isinstance(expect, str):
        with pytest.raises(NotImplementedError, match=expect):
            lf.collect()
    else:
        assert sorted(lf.collect()["k"]) == expect


def _with_unknown_transform(tbl: Any) -> str:
    """A copy of the metadata of `tbl` with a partition transform no planner knows."""
    location = Path(_local_path(tbl.metadata_location))
    metadata = json.loads(location.read_text())
    for spec in metadata["partition-specs"]:
        for field in spec["fields"]:
            field["transform"] = "zorder"
    other = location.with_name("99999-unknown-transform.metadata.json")
    other.write_text(json.dumps(metadata))
    return str(other)


@requires_plugin_v2
@pytest.mark.parametrize("unknown", [False, True])
@pytest.mark.parametrize("stored", ["decimal_widths", "bytes_and_fixed"])
def test_iceberg_plugin_unknown_transform_binary_partitions(
    tmp_path: Path, stored: str, unknown: bool
) -> None:
    # One partition value stored in two Avro types: `fixed(4)` and `fixed(5)` (a decimal
    # widened from precision 9 to 10), or `fixed(2)` and `bytes`.
    if stored == "decimal_widths":
        value: Any = Decimal("1.00")
        ty: Any = DecimalType(9, 2)
        arrow_ty = pa.decimal128(9, 2)
    else:
        value, ty, arrow_ty = b"\x01\x02", FixedType(2), pa.binary(2)
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(NestedField(1, "k", LongType()), NestedField(2, "p", ty)),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p")),
    )
    schema = pa.schema(
        [
            pa.field("k", pa.int64(), metadata={b"PARQUET:field_id": b"1"}),
            pa.field("p", arrow_ty, metadata={b"PARQUET:field_id": b"2"}),
        ]
    )
    tbl = _append_hand_built_data_file(
        tbl,
        pa.table({"k": [1, 2], "p": [value] * 2}, schema=schema),
        partition=Record(value),
    )
    if stored == "decimal_widths":
        with tbl.update_schema() as update:
            update.update_column("p", DecimalType(10, 2))
    else:
        # `fixed[2]` to `binary` is no allowed promotion: the metadata is edited.
        location = Path(_local_path(tbl.metadata_location))
        metadata = json.loads(location.read_text())
        for s in metadata["schemas"]:
            s["fields"][1]["type"] = "binary"
        location.write_text(json.dumps(metadata))
        tbl = catalog.load_table(tbl.name())
    tbl = _add_equality_deletes(tbl, _keys(1), [1], partition=Record(value))

    lf = pl.scan_iceberg(_with_unknown_transform(tbl) if unknown else tbl).select("k")
    if unknown:
        with pytest.raises(NotImplementedError, match="cannot be compared"):
            lf.collect()
    else:
        assert lf.collect()["k"].to_list() == [2]


@requires_plugin_v2
@pytest.mark.parametrize(
    ("case", "contract", "expect"),
    [
        # Not newer than the data file.
        ("equality_same_sequence", ID_V2, [1, 2]),
        ("equality_newer", ID_V2, "cannot be compared"),
        ("position_older", ID_V1, [1, 2, 8, 9]),
        ("position_older", ID_V2, [1, 2, 8, 9]),
        # `file_path` bounds that exclude the data file.
        ("position_bounds", ID_V1, [1, 2]),
        ("position_bounds", ID_V2, [1, 2]),
    ],
)
def test_iceberg_plugin_uncertain_partition_of_a_delete_that_cannot_apply(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    case: str,
    contract: str,
    expect: list[int] | str,
) -> None:
    # `d` stored as 0.0 in the data file and as -0.0 in the delete file.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "d", DoubleType())
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "d")),
    )
    rows = pa.table({"k": pa.array([1, 2], pa.int64()), "d": [0.0, 0.0]})
    if case == "equality_same_sequence":
        tbl = _add_equality_deletes(
            tbl,
            _keys(1),
            [1],
            partition=Record(-0.0),
            data=rows,
            data_partition=Record(0.0),
        )
    elif case == "position_older":
        # An older data file in another partition, so the delete manifest is read.
        tbl.append(pa.table({"k": pa.array([8, 9], pa.int64()), "d": [5.0, 5.0]}))
        tbl = _add_position_deletes(
            tbl,
            {"file:///nowhere/x.parquet": [0]},
            partition=Record(-0.0),
            path_bounds=False,
        )
        tbl.append(rows)
    else:
        tbl.append(rows)
        if case == "equality_newer":
            tbl = _add_equality_deletes(tbl, _keys(1), [1], partition=Record(-0.0))
        else:
            [path] = [f.file_path for f in _plugin_data_files(tbl)]
            tbl = _add_position_deletes(
                tbl,
                {path: [0]},
                partition=Record(-0.0),
                path_bounds=False,
                row_bounds={2147483546: (b"file:///a", b"file:///b")},
            )

    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", (contract,))
    lf = pl.scan_iceberg(_with_unknown_transform(tbl)).select("k")
    if isinstance(expect, str):
        with pytest.raises(NotImplementedError, match=expect):
            lf.collect()
    else:
        assert sorted(lf.collect()["k"]) == expect


@requires_plugin_v2
def test_iceberg_plugin_vector_names_its_data_file_by_manifest_path(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "k", LongType()))
    )
    tbl.append(pa.table({"k": pa.array([1, 2], pa.int64())}))
    [path] = [f.file_path for f in _plugin_data_files(tbl)]
    tbl = _add_position_deletes(tbl, {path: [0]}, deletion_vectors=True)

    def data_file_path(planner: str) -> Any:
        scan = _scan_plan(tbl, planner, plmonkeypatch)
        [deletes] = scan["unified_scan_args"]["deletion_files"]["Iceberg"][
            "by_source"
        ].values()
        return deletes["position"]["DeletionVector"]["data_file_path"]

    # `iceberg.v2` sends the manifest path (rule 12), `iceberg.v1` and PyIceberg none.
    assert data_file_path("plugin") == path
    assert data_file_path("pyiceberg") is None
    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", (ID_V1,))
    assert data_file_path("plugin") is None


@requires_plugin_v2
@pytest.mark.parametrize(
    ("layout", "delete_partition", "refused"),
    [
        ("partitioned", "b", False),
        ("partitioned", "a", True),
        # The data file of an older, unpartitioned spec.
        ("evolved", "a", False),
        # A global delete.
        ("unpartitioned", None, True),
    ],
)
def test_iceberg_plugin_data_file_without_sequence_number(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    layout: str,
    delete_partition: str | None,
    refused: bool,
) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", StringType())
        ),
        partition_spec=(
            PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p"))
            if layout == "partitioned"
            else None
        ),
    )
    if layout == "evolved":
        with tbl.update_spec() as update:
            update.add_identity("p")
    rows = pa.table({"k": pa.array([1, 2], pa.int64()), "p": ["a", "a"]})
    # An existing data entry without sequence number.
    tbl = _add_equality_deletes(
        tbl,
        _keys(1),
        [1],
        partition=None if delete_partition is None else Record(delete_partition),
        data=rows,
        data_partition={"partitioned": Record("a"), "evolved": Record()}.get(layout),
        data_without_sequence_number=True,
        data_spec_id=0,
    )

    lf = pl.scan_iceberg(tbl)
    if refused:
        # The delete's scope is the data file's (rule 11).
        with pytest.raises(NotImplementedError, match="has no data sequence number"):
            lf.collect()
    else:
        # A delete of another spec or partition: no sequence number is needed.
        assert sorted(lf.collect().rows()) == [(1, "a"), (2, "a")]
        files = wrap_df(
            plr._iceberg_plugin_files_for_testing(
                polars_iceberg._capsule(ID_V2),
                metadata_location=tbl.metadata_location,
                snapshot_id=None,
                row_filter=None,
                filter_columns=None,
            )
        )
        assert files.select("data_sequence_number", "equality_groups").rows() == [
            (None, [])
        ]
        deletes = _scan_plan(tbl, "plugin", plmonkeypatch)["unified_scan_args"][
            "deletion_files"
        ]
        assert deletes is None or not any(
            d["equality"] for d in deletes["Iceberg"]["by_source"].values()
        )


@requires_plugin_v2
@pytest.mark.parametrize(
    ("name", "column", "value"),
    [
        ("scopes", "p", "a"),
        ("scopes", "p", "b"),
        ("void_spec", "p", "a"),
        ("two_specs", "p", "a"),
        ("two_specs", "q", "a"),
        ("transforms", "v", "a3"),
    ],
)
def test_iceberg_plugin_equality_deletes_partition_filter(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, name: str, column: str, value: str
) -> None:
    # Delete manifests are pruned by partition too: no delete of a kept file is lost.
    tbl, expect = EQUALITY_FIXTURES[name](tmp_path)
    i = [f.name for f in tbl.schema().fields].index(column)
    want = sorted((r for r in expect if r[i] == value), key=repr)
    for planner in ("plugin", "pyiceberg"):
        plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)
        out = pl.scan_iceberg(tbl).filter(pl.col(column) == value).collect()
        assert sorted(out.rows(), key=repr) == want, planner
    scan = _scan_plan(
        tbl,
        "plugin",
        plmonkeypatch,
        filter_columns=[column],
        pyarrow_predicate=f"pa.compute.field('{column}') == '{value}'",
    )
    _check_conformance(tbl, scan, complete=False)


@requires_plugin_v2
@pytest.mark.parametrize("summaries", [True, False])
def test_iceberg_plugin_delete_manifests_pruned(
    tmp_path: Path,
    plmonkeypatch: PlMonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    summaries: bool,
) -> None:
    import pyarrow as pa
    from pyiceberg.manifest import write_manifest_list
    from pyiceberg.typedef import Record

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", StringType())
        ),
    )
    tbl.append(pa.table({"k": pa.array([1, 2], pa.int64()), "p": ["a", "b"]}))
    with tbl.update_spec() as update:
        update.add_identity("p")
    tbl.append(pa.table({"k": pa.array([3, 4, 5, 6], pa.int64()), "p": list("aabb")}))
    # Deletes of partition `a`, of `b`, and of every partition (spec 0).
    tbl = _add_equality_deletes(tbl, _keys(3), [1], spec_id=1, partition=Record("a"))
    tbl = _add_equality_deletes(tbl, _keys(5), [1], spec_id=1, partition=Record("b"))
    tbl = _add_equality_deletes(tbl, _keys(1, 6), [1], spec_id=0)
    b = next(f.file_path for f in _plugin_data_files(tbl) if "p=b" in f.file_path)
    tbl = _add_position_deletes(tbl, {b: [1]}, partition=Record("b"))
    if not summaries:
        # Optional in the manifest list: nothing can be pruned.
        snapshot = tbl.current_snapshot()
        manifests = snapshot.manifests(tbl.io)
        for manifest in manifests:
            # `partitions`.
            manifest[13] = None
            assert manifest.partitions is None
        Path(snapshot.manifest_list.removeprefix("file://")).unlink()
        with write_manifest_list(
            format_version=tbl.format_version,
            output_file=tbl.io.new_output(snapshot.manifest_list),
            snapshot_id=snapshot.snapshot_id,
            parent_snapshot_id=snapshot.parent_snapshot_id,
            sequence_number=snapshot.sequence_number,
            avro_compression="deflate",
        ) as writer:
            writer.add_manifests(manifests)

    plmonkeypatch.setenv("POLARS_VERBOSE", "1")
    q = pl.scan_iceberg(tbl)
    assert q.filter(pl.col("p") == "a").collect().rows() == [(4, "a")]
    assert q.filter(pl.col("p") == "b").collect().rows() == [(2, "b")]
    stderr = capfd.readouterr().err
    pruned = re.findall(r"manifests \((\d+) with deletes\)", stderr)
    assert pruned
    if summaries:
        # The deletes of the other partition (and its position deletes).
        assert pruned == ["2", "1"]
    else:
        assert set(pruned) == {"0"}


@requires_plugin_v2
def test_iceberg_plugin_equality_key_date_to_timestamp(tmp_path: Path) -> None:
    import datetime

    import pyarrow as pa
    from pyiceberg.table.update import AddSchemaUpdate, SetCurrentSchemaUpdate
    from pyiceberg.types import DateType, TimestampType

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "id", LongType()), NestedField(2, "k", DateType())
        ),
    )
    # Iceberg v3 promotes `date` to `timestamp`; PyIceberg's schema update cannot.
    timestamp_schema = IcebergSchema(
        NestedField(1, "id", LongType()),
        NestedField(2, "k", TimestampType()),
        schema_id=1,
    )
    tbl.catalog.commit_table(
        tbl,
        requirements=(),
        updates=(
            AddSchemaUpdate(schema=timestamp_schema),
            SetCurrentSchemaUpdate(),
        ),
    )
    tbl = tbl.catalog.load_table(tbl.name())
    k = pa.array([datetime.datetime(2025, 1, 1), datetime.datetime(2025, 1, 2)])
    tbl.append(pa.table({"id": pa.array([1, 2], pa.int64()), "k": k}))
    tbl = _add_equality_deletes(tbl, pa.table({"k": k[:1]}), [2])
    # The dropped key takes the widest type it had.
    with tbl.update_schema() as update:
        update.delete_column("k")

    assert pl.scan_iceberg(tbl).collect().rows() == [(2,)]


@requires_plugin_v2
def test_iceberg_plugin_partition_source_promoted_from_unknown(tmp_path: Path) -> None:
    import pyarrow as pa
    from pyiceberg.partitioning import PartitionField, PartitionSpec
    from pyiceberg.table.update import AddSchemaUpdate
    from pyiceberg.transforms import IdentityTransform
    from pyiceberg.typedef import Record
    from pyiceberg.types import UnknownType

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()), NestedField(2, "p", StringType())
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p")),
    )
    # A schema in which `p` has type `unknown` (always null), as before a promotion to
    # `string`.
    unknown_schema = IcebergSchema(
        NestedField(1, "k", LongType()), NestedField(2, "p", UnknownType()), schema_id=1
    )
    tbl.catalog.commit_table(
        tbl, requirements=(), updates=(AddSchemaUpdate(schema=unknown_schema),)
    )
    tbl = tbl.catalog.load_table(tbl.name())
    tbl.append(pa.table({"k": pa.array([1, 2], pa.int64()), "p": ["a", "a"]}))
    tbl = _add_equality_deletes(tbl, _keys(1), [1], partition=Record("a"))
    # `unknown` needs v3, which PyIceberg cannot write.
    path = _edited_metadata(
        tbl, lambda m: m.update({"format-version": 3, "next-row-id": 0})
    )

    assert pl.scan_iceberg(path).collect().rows() == [(2, "a")]


@requires_plugin_v2
def test_iceberg_plugin_branch_read_with_the_table_schema(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    import pyarrow as pa

    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()),
            NestedField(2, "gone", LongType()),
            NestedField(3, "s", StringType()),
            NestedField(4, "n", IntegerType()),
        ),
    )
    tbl.append(
        pa.table(
            {
                "k": pa.array([1, 2], pa.int64()),
                "gone": pa.array([10, 20], pa.int64()),
                "s": ["a", "b"],
                "n": pa.array([5, 6], pa.int32()),
            }
        )
    )
    head = tbl.current_snapshot()
    assert head is not None
    with tbl.manage_snapshots() as snapshots:
        snapshots.create_branch(head.snapshot_id, "b1")
    # A branch is read with the table's schema, newer than its head's.
    with tbl.update_schema() as update:
        update.add_column("note", StringType())
        update.rename_column("s", "s2")
        update.delete_column("gone")
        update.update_column("n", LongType())
    tbl = tbl.catalog.load_table(tbl.name())

    def scan(planner: str, **kwargs: Any) -> pl.LazyFrame:
        plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)
        resolver = new_iceberg_scan_resolver(tbl)
        resolver.version = ("branch", "b1")
        resolved = resolver.to_dataset_scan(**kwargs)
        assert resolved is not None
        return resolved[0]

    def plan(lf: pl.LazyFrame) -> dict[str, Any]:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="'json' serialization format")
            return _plan_parts(json.loads(lf.serialize(format="json"))["Scan"])

    filtered = {
        "filter_columns": ["s2"],
        "pyarrow_predicate": "pa.compute.field('s2') >= 'b'",
    }
    for kwargs in ({}, filtered):
        assert plan(scan("plugin", **kwargs)) == plan(scan("pyiceberg", **kwargs))
    # Rows of both planners through SQL: `test_catalog_time_travel_branch_schema`.
    assert scan("plugin").collect().rows() == [(1, "a", 5, None), (2, "b", 6, None)]


@requires_plugin_v2
@pytest.mark.parametrize("planner", ["plugin", None])
def test_iceberg_plugin_branch_head_without_schema_id(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch, planner: str | None
) -> None:
    from pyiceberg.table import StaticTable

    tbl = _new_table(tmp_path)
    head = tbl.current_snapshot()
    assert head is not None
    with tbl.manage_snapshots() as snapshots:
        snapshots.create_branch(head.snapshot_id, "b1")
    tbl.append(TEST_DF.head(1).to_arrow())
    # The head of `b1` without its optional `schema-id`.
    metadata = json.loads(Path(_local_path(tbl.metadata_location)).read_text())
    [snapshot] = [
        s for s in metadata["snapshots"] if s["snapshot-id"] == head.snapshot_id
    ]
    del snapshot["schema-id"]
    path = tmp_path / "head-without-schema-id.metadata.json"
    path.write_text(json.dumps(metadata))
    static = StaticTable.from_metadata(str(path))

    def rows(planner: str | None) -> list[tuple[Any, ...]]:
        if planner is None:
            plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER", raising=False)
        else:
            plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)
        resolver = new_iceberg_scan_resolver(static)
        resolver.version = ("branch", "b1")
        resolved = resolver.to_dataset_scan()
        assert resolved is not None
        return sorted(resolved[0].collect().rows())

    assert rows(planner) == rows("pyiceberg") == sorted(TEST_DF.rows())


def test_iceberg_plugin_row_lineage_refused_by_pyiceberg_planner(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    location = _lineage_table(
        tmp_path,
        {"a": [1]},
        {"m": (1, [("ADDED", "a", 1, None)])},
        [("append", [("m", 0)])],
    )
    q = pl.scan_iceberg(location, row_lineage=True)
    refused = "row lineage is not supported by the PyIceberg planner"
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "pyiceberg")
    with pytest.raises(NotImplementedError, match=refused):
        q.collect()
    # Automatic selection falls back to PyIceberg without `iceberg.v2` or the plugin.
    plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    plmonkeypatch.setattr(polars_iceberg, "_polars_io_plugin_ids", (ID_V1,))
    with pytest.raises(NotImplementedError, match=refused):
        q.collect()
    # Also when the query reads no lineage column.
    with pytest.raises(NotImplementedError, match=refused):
        q.select("v").collect()
    plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", "plugin")
    with pytest.raises(NotImplementedError, match=r"iceberg\.v2"):
        q.select("v").collect()
    plmonkeypatch.delenv("POLARS_ICEBERG_PLANNER")
    plmonkeypatch.setitem(sys.modules, "polars_iceberg", None)
    with (
        pytest.warns(pl.exceptions.PerformanceWarning),
        pytest.raises(NotImplementedError, match=refused),
    ):
        q.collect()
