"""Routing of `scan_delta` to the native planner (`polars_delta`), and its harness."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pytest
from deltalake import DeltaTable, write_deltalake

import polars as pl
import polars._plr as plr
from polars.exceptions import ComputeError
from polars.io.cloud._utils import NoPickleOption
from polars.io.delta._dataset import (
    DeltaDataset,
    _deltalake_scan_input,
)
from polars.testing import assert_frame_equal
from tests.unit.io.test_delta_deletion_vector import (
    create_dv_table,
    create_dv_table_multi,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from polars.io.delta._dataset import _DeltaScanInput

pytestmark = pytest.mark.skipif(
    not hasattr(plr, "_delta_plugin_plan"), reason="no plugin support in this build"
)
HAS_PLUGIN = importlib.util.find_spec("polars_delta") is not None
# On Windows the native route leaves local paths to deltalake (`_native_eligible`).
NATIVE_LOCAL = pytest.mark.skipif(
    sys.platform == "win32", reason="the native route does not take local paths here"
)


def _dataset(path: str | Path, **kwargs: Any) -> DeltaDataset:
    fields: dict[str, Any] = {
        "table_": NoPickleOption(None),
        "table_uri_": str(path),
        "version": None,
        "storage_options": None,
        "credential_provider_builder": None,
        "delta_table_options": None,
        "use_pyarrow": False,
        "pyarrow_options": None,
    }
    return DeltaDataset(**{**fields, **kwargs})


#
# Routing, with a fake plugin
#


def _install_fake_plugin(monkeypatch: pytest.MonkeyPatch, plan: Any) -> None:
    # The routing tests run in whichever planner mode the session is in.
    monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: object() if name == "polars_delta" else find_spec(name, *a),
    )
    monkeypatch.setattr(plr, "_delta_plugin_plan", plan, raising=False)


@pytest.fixture
def fake_plugin(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Pretend the plugin is installed; it cannot read any table. Returns its calls."""
    calls: list[dict[str, Any]] = []

    def plan(**kwargs: Any) -> Any:
        calls.append(kwargs)
        msg = "Kernel cannot read this table"
        raise NotImplementedError(msg)

    _install_fake_plugin(monkeypatch, plan)
    return calls


@pytest.fixture
def table(tmp_path: Path) -> Path:
    path = tmp_path / "t"
    write_deltalake(path, pa.table({"a": [1, 2, 3]}))
    write_deltalake(path, pa.table({"a": [4]}), mode="append")
    return path


@NATIVE_LOCAL
@pytest.mark.parametrize(
    ("kwargs", "native"),
    [
        ({}, True),
        ({"version": 0}, True),
        ({"version": datetime(2100, 1, 1, tzinfo=UTC)}, True),
        ({"use_pyarrow": True}, False),
        ({"delta_table_options": {"without_files": False}}, False),
        ({"storage_options": {"k": "v"}}, True),
    ],
)
def test_routing_falls_back_on_not_implemented(
    table: Path,
    fake_plugin: list[dict[str, Any]],
    kwargs: dict[str, Any],
    native: bool,
) -> None:
    ds = _dataset(table, **kwargs)
    assert ds._native_eligible() is native
    if not native:
        return
    # Kernel cannot read the table: deltalake's route answers, for this dataset only,
    # and the plugin was asked once (the first open decides).
    assert ds.schema() == pl.Schema({"a": pl.Int64})
    assert ds.schema() == pl.Schema({"a": pl.Int64})
    assert len(fake_plugin) == 1
    assert ds._route().table is None


def test_routing_supplied_table_and_env(
    table: Path, fake_plugin: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    ds = _dataset(None, table_=NoPickleOption(DeltaTable(table)), table_uri_=None)
    assert not ds._native_eligible()
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "deltalake")
    assert not _dataset(table)._native_eligible()
    monkeypatch.delenv("POLARS_DELTA_PLANNER")
    assert not _dataset(f"gcs://b/{table}")._native_eligible()
    assert _dataset(f"s3://b/{table}")._native_eligible()
    assert pl.scan_delta(table).collect().height == 4


@NATIVE_LOCAL
def test_fallback_hands_the_resolved_location_and_version(
    table: Path, fake_plugin: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(table.parent)
    ds = _dataset("t", version=0)
    assert ds.schema() == pl.Schema({"a": pl.Int64})
    # The plugin and the fallback got the one string the first open resolved, whatever
    # the working directory becomes.
    assert len(fake_plugin) == 1
    assert fake_plugin[0]["table_uri"] == table.resolve().as_uri()
    monkeypatch.chdir(table)
    lf, key = ds.to_dataset_scan() or (None, None)
    assert ds.table().table_uri.rstrip("/") == table.resolve().as_uri()
    assert ds.table().version() == 0
    assert key == "0"
    assert lf is not None
    assert lf.collect().height == 3


@NATIVE_LOCAL
def test_strict_planner_does_not_fall_back(
    table: Path,
    fake_plugin: list[dict[str, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    with pytest.raises(NotImplementedError, match="Kernel cannot"):
        _dataset(table).schema()
    with pytest.raises(ComputeError, match="cannot use the native planner"):
        _dataset(table, use_pyarrow=True).schema()


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_pickled_dataset_does_its_own_first_open(table: Path) -> None:
    import pickle

    ds = _dataset(table)
    assert ds.schema() == pl.Schema({"a": pl.Int64})
    assert ds._route().table is not None
    restored = pickle.loads(pickle.dumps(ds))
    # The arguments travel; the resolved table does not.
    assert restored.route_.get() is None
    assert restored._route().table is not None
    assert restored._route().table is not ds._route().table
    assert restored.schema() == pl.Schema({"a": pl.Int64})
    assert restored.to_dataset_scan() is not None


#
# Differential harness: both routes, for the tables of the delta tests
#


def _dv_table(path: Path) -> None:
    data = pa.table({"a": list(range(6)), "b": [f"b{i}" for i in range(6)]})
    create_dv_table_multi(path, [(data, [1, 3]), (data, []), (data, [0, 5])])


def _partitioned_table(path: Path) -> None:
    df = pl.DataFrame(
        {
            "p": ["x", "x", "y", "z"],
            "n": [1, 2, 3, None],
            "s": ["a", "b", None, "d"],
            "f": [1.5, float("nan"), 3.0, 4.0],
        }
    )
    df.write_delta(path, delta_write_options={"partition_by": ["p"]})
    df.write_delta(path, mode="append")


def _partition_order_table(path: Path) -> None:
    # `partitionColumns` order (b, a, c) differs from the schema's (a, x, b, c, d), with
    # two String columns swapped: a positional pairing is silently wrong.
    df = pl.DataFrame(
        {
            "a": ["a1", "a2", "a1", "a3"],
            "x": [1, 2, 3, 4],
            "b": ["b1", "b2", "b1", "b3"],
            "c": [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 1), None],
            "d": [1.5, 2.5, 3.5, 4.5],
        }
    )
    df.write_delta(path, delta_write_options={"partition_by": ["b", "a", "c"]})
    df.write_delta(path, mode="append")


def _plain_file_names(path: Path) -> None:
    """
    Rename the data files and their logged paths to plain names.

    The writer escapes partition values in file paths (`%`, spaces, ...), which the
    native route leaves to deltalake; the partition maps stay as they are, so the
    table keeps its values but can be planned natively.
    """
    import json
    import urllib.parse

    names: dict[str, str] = {}
    for f in sorted((path / "_delta_log").glob("*.json")):
        actions = [json.loads(line) for line in f.read_text().splitlines()]
        for a in actions:
            for kind in ("add", "remove"):
                if kind in a and "path" in a[kind]:
                    old = a[kind]["path"]
                    if old not in names:
                        new = f"plain-{len(names)}.parquet"
                        (path / urllib.parse.unquote(old)).rename(path / new)
                        names[old] = new
                    a[kind]["path"] = names[old]
        f.write_text("\n".join(json.dumps(a) for a in actions) + "\n")


def _partition_types_table(path: Path) -> None:
    # A partition column of each type the native route reads.
    utc = UTC
    long = "L" * 70
    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "i8": pl.Series([-128, 0, 127, None, 5], dtype=pl.Int8),
            "i16": pl.Series([-32768, 0, 32767, None, 5], dtype=pl.Int16),
            "i32": pl.Series([-1, 0, 1, None, 5], dtype=pl.Int32),
            "i64": pl.Series([-(2**62), 0, 2**62, None, 5], dtype=pl.Int64),
            "f32": pl.Series([1.5, -0.0, float("nan"), None, 5], dtype=pl.Float32),
            "f64": pl.Series(
                [float("inf"), -0.0, float("nan"), None, -float("inf")],
                dtype=pl.Float64,
            ),
            "s": [long, "a b/c%d=e", "é+日本", None, "plain"],
            "bin": [b"\x00\xff", b"ab", b"x y", None, b"/"],
            "bool": [True, False, None, True, False],
            "date": [
                date(1970, 1, 1),
                date(2024, 2, 29),
                None,
                date(1, 1, 1),
                date(9999, 12, 31),
            ],
            "ts": pl.Series(
                [datetime(2024, 1, 2, 3, 4, 5, 123456, utc), None]
                + [datetime(1970, 1, 1, tzinfo=utc)] * 3,
                dtype=pl.Datetime("us", "UTC"),
            ),
            "ntz": pl.Series(
                [datetime(2024, 1, 2, 3, 4, 5, 123456), None]
                + [datetime(1969, 12, 31, 23, 59, 59)] * 3,
                dtype=pl.Datetime("us"),
            ),
            "dec": pl.Series(
                [
                    Decimal("1.25"),
                    Decimal("-0.50"),
                    None,
                    Decimal("0.00"),
                    Decimal("9.99"),
                ],
                dtype=pl.Decimal(10, 2),
            ),
        }
    )
    partition_by = [c for c in df.columns if c != "id"]
    df.write_delta(path, delta_write_options={"partition_by": partition_by})
    _plain_file_names(path)


def _empty_partition_values_table(path: Path) -> None:
    import json

    df = pl.DataFrame(
        {
            "id": [1, 2, 3, 4, 5],
            "s": ["", "x", None, "", "y"],
            "bin": [b"", b"x", None, b"", b"y"],
            "n": [1, None, 3, None, 5],
        }
    )
    df.write_delta(path, delta_write_options={"partition_by": ["s", "bin", "n"]})
    _plain_file_names(path)
    # Empty partition values are null; a foreign writer may log them as `""`, which is
    # what the columns' null values become in every other file here.
    adds = 0
    for f in sorted((path / "_delta_log").glob("*.json")):
        actions = [json.loads(line) for line in f.read_text().splitlines()]
        for a in actions:
            if pv := a.get("add", {}).get("partitionValues"):
                adds += 1
                if adds % 2:
                    pv.update({k: "" for k, v in pv.items() if v is None})
        f.write_text("\n".join(json.dumps(a) for a in actions) + "\n")


def _stats_types_table(path: Path) -> None:
    # Statistics of each type the native route reads, in a column order that is not the
    # order the harness requests them in.
    utc = UTC
    df = pl.DataFrame(
        {
            "i8": pl.Series([-128, 127], dtype=pl.Int8),
            "i16": pl.Series([-32768, 32767], dtype=pl.Int16),
            "i": [-(2**62), 5],
            "f": [float("nan"), -0.0],
            "f2": [float("inf"), -float("inf")],
            "s": ["a" * 40 + "z", "é"],
            "ts": [
                datetime(2021, 1, 1, 0, 0, 0, 999999, utc),
                datetime(2022, 1, 1, tzinfo=utc),
            ],
            "ntz": [datetime(2021, 1, 1, 0, 0, 0, 999999), datetime(2022, 1, 1)],
            "d": [date(2021, 1, 1), date(2022, 1, 1)],
            "dec": pl.Series(
                [Decimal("1.25"), Decimal("-9.99")], dtype=pl.Decimal(10, 2)
            ),
            "n": pl.Series([None, None], dtype=pl.Int64),
            "st": [{"a": 1, "b": "x"}, {"a": 7, "b": None}],
        }
    )
    df.write_delta(path)
    df.head(1).write_delta(path, mode="append")


def _plain_table(path: Path) -> None:
    pl.DataFrame({"a": [1, 2, 3], "d": [datetime(2020, 1, 1)] * 3}).write_delta(path)


@pytest.fixture(
    params=[
        _dv_table,
        _partitioned_table,
        _partition_order_table,
        _partition_types_table,
        _empty_partition_values_table,
        _stats_types_table,
        _plain_table,
    ]
)
def harness_table(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    path = tmp_path / "t"
    request.param(path)
    return path


def _inputs(path: Path) -> tuple[_DeltaScanInput, _DeltaScanInput]:
    """The scan builder's input from deltalake and from the plugin, all statistics."""
    expected = _deltalake_scan_input(
        DeltaTable(path), table_uri=str(path), load_statistics=True, verbose=False
    )
    ds = _dataset(path)
    table = ds._route().table
    assert table is not None
    return expected, ds._native_scan_input(table)


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_harness_file_tables_equal(
    harness_table: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    # Strict mode: the native route must plan every harness table (none has a path it
    # leaves to deltalake).
    expected, actual = _inputs(harness_table)
    assert actual.schema == expected.schema
    assert actual.partition_columns == expected.partition_columns
    assert actual.version == expected.version
    assert actual.min_reader_version == expected.min_reader_version
    assert actual.reader_features == expected.reader_features

    cols = ["path", "size", "num_records", "min", "max", "null_count"]
    if expected.partition_columns:
        cols.insert(3, "partition")
    assert expected.files.columns == cols
    # The plugin's table also carries the deletion vector descriptors.
    assert [c for c in actual.files.columns if c != "deletion_vector"] == cols
    exp = expected.files.select(cols).sort("path")
    act = actual.files.select(cols).sort("path")
    assert_frame_equal(act, exp, check_exact=True)

    # Deletion vector masks per path.
    assert (expected.deletion_vector_callback is None) == (
        actual.deletion_vector_callback is None
    )
    if expected.deletion_vector_callback and actual.deletion_vector_callback:
        paths = exp.select("path")
        assert_frame_equal(
            actual.deletion_vector_callback(paths),
            expected.deletion_vector_callback(paths),
        )


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_harness_query_results_equal(
    harness_table: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = pl.scan_delta(harness_table).collect_schema().names()[0]

    def queries(lf: pl.LazyFrame) -> list[pl.DataFrame]:
        return [
            lf.sort(first).collect(),
            lf.select(first).sort(first).collect(),
            lf.filter(pl.col(first).is_not_null()).sort(first).collect(),
            lf.sort(first).head(2).collect(),
            lf.select(pl.len()).collect(),
        ]

    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    native = queries(pl.scan_delta(harness_table))
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "deltalake")
    reference = queries(pl.scan_delta(harness_table))
    for a, b in zip(native, reference, strict=True):
        assert_frame_equal(a, b)


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_harness_deletion_vector_without_num_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    path = tmp_path / "t"
    _dv_table(path)
    for f in (path / "_delta_log").glob("*.json"):
        actions = [json.loads(line) for line in f.read_text().splitlines()]
        for a in actions:
            a.get("add", {}).pop("stats", None)
        f.write_text("\n".join(json.dumps(a) for a in actions) + "\n")

    # deltalake's route fails; the native planner leaves the table to it.
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "deltalake")
    with pytest.raises(Exception, match="numRecords") as expected:
        pl.scan_delta(path).collect()
    monkeypatch.delenv("POLARS_DELTA_PLANNER")
    with pytest.raises(type(expected.value), match="numRecords"):
        pl.scan_delta(path).collect()


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_columns_without_statistics_are_read_natively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t"
    pl.DataFrame({"a": [1, 2, 3], "l": [[1], [1, 2], [1, 2, 3]]}).write_delta(path)
    # A List column has no statistics: only the statistics schema's leaves and the
    # partition columns are checked, so it does not send the table to deltalake.
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    out = pl.scan_delta(path).filter(pl.col("l").list.len() > 1).collect()
    assert out["a"].to_list() == [2, 3]


def test_unproven_statistics_leaf_type_is_refused() -> None:
    from polars.io.delta._dataset import _check_native_types

    files = pl.DataFrame(
        {"min": [{"t": 1}], "max": [{"t": 1}]},
        schema={"min": pl.Struct({"t": pl.Time}), "max": pl.Struct({"t": pl.Time})},
    )
    with pytest.raises(NotImplementedError, match=r"'t'.*not read natively"):
        _check_native_types(pl.Schema({"t": pl.Time}), [], files)
    with pytest.raises(NotImplementedError, match=r"'p'.*not read natively"):
        _check_native_types(
            pl.Schema({"p": pl.Time}), ["p"], files.select(pl.col("min").alias("x"))
        )


#
# Where main's route and the native route could disagree (default against deltalake's)
#


def _collect_by_route(
    monkeypatch: pytest.MonkeyPatch, route: str | None, scan: Callable[[], pl.DataFrame]
) -> pl.DataFrame:
    if route is None:
        monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    else:
        monkeypatch.setenv("POLARS_DELTA_PLANNER", route)
    return scan().sort(pl.all())


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_table_root_with_a_space_next_to_its_percent_spelling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    space, encoded = tmp_path / "has space", tmp_path / "has%20space"
    write_deltalake(space, pa.table({"a": [1, 2]}))
    write_deltalake(space, pa.table({"a": [3]}), mode="append")
    write_deltalake(encoded, pa.table({"b": ["x", "y", "z", "w"]}))

    def scan() -> pl.DataFrame:
        return pl.scan_delta(space).collect()

    expected = _collect_by_route(monkeypatch, "deltalake", scan)
    assert expected["a"].to_list() == [1, 2, 3]
    assert_frame_equal(_collect_by_route(monkeypatch, None, scan), expected)
    # Strict: the native route itself opens the folder with the space, not its sibling.
    assert_frame_equal(_collect_by_route(monkeypatch, "native", scan), expected)


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
@pytest.mark.parametrize(
    ("name", "reads"),
    [
        # Main reads these tables but ignores their deletion vectors (it url-encodes the
        # paths it matches them by); the native route applies them.
        ("has#hash", True),
        ("has%percent", True),
        ("has space", True),
        ("has?question", True),
        ("hasé", True),
        # Main cannot open these: it decodes the root's escapes, or splits at the `\`.
        ("has%20escape", False),
        ("has%23escape", False),
        ("has%41escape", False),
        ("back\\slash", False),
    ],
)
def test_deletion_vectors_under_escaped_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, reads: bool
) -> None:
    built = tmp_path / "built"
    create_dv_table(built, pa.table({"a": [0, 1, 2, 3, 4]}), deleted_rows=[1, 3])
    root = tmp_path / name
    built.rename(root)

    def scan() -> pl.DataFrame:
        return pl.scan_delta(str(root)).collect()

    if reads:
        for route in (None, "native"):
            assert _collect_by_route(monkeypatch, route, scan)["a"].to_list() == [
                0,
                2,
                4,
            ]
    else:
        with pytest.raises(Exception, match="File not found") as main:
            _collect_by_route(monkeypatch, "deltalake", scan)
        with pytest.raises(type(main.value), match="File not found"):
            _collect_by_route(monkeypatch, None, scan)
        with pytest.raises(FileNotFoundError, match="polars_delta"):
            _collect_by_route(monkeypatch, "native", scan)


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_local_add_path_with_a_percent_is_main_s_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    table = tmp_path / "t"
    write_deltalake(table, pa.table({"name": ["x"]}))
    log = table / "_delta_log/00000000000000000000.json"
    actions = [json.loads(line) for line in log.read_text().splitlines()]
    add = next(a["add"] for a in actions if "add" in a)
    (table / add["path"]).rename(table / "tab%09file.parquet")
    add["path"] = "tab%09file.parquet"
    log.write_text("".join(json.dumps(a) + "\n" for a in actions))
    # Both spellings on disk, with other rows in the decoded one.
    pl.DataFrame({"name": ["tab"]}).write_parquet(table / "tab\tfile.parquet")

    def scan() -> pl.DataFrame:
        return pl.scan_delta(table).collect()

    expected = _collect_by_route(monkeypatch, "deltalake", scan)
    assert expected["name"].to_list() == ["x"]
    assert_frame_equal(_collect_by_route(monkeypatch, None, scan), expected)


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
@pytest.mark.parametrize(
    ("add_path", "main_file"),
    [
        # A literal control character: main opens the file named by its `%09` spelling.
        ("tab\tfile.parquet", "tab%09file.parquet"),
        # A dot component: main opens the `%2E` folder.
        ("./plain.parquet", "%2E/plain.parquet"),
    ],
)
def test_add_path_main_normalizes_differently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, add_path: str, main_file: str
) -> None:
    import json

    table = tmp_path / "t"
    write_deltalake(table, pa.table({"name": ["x"]}))
    log = table / "_delta_log/00000000000000000000.json"
    actions = [json.loads(line) for line in log.read_text().splitlines()]
    add = next(a["add"] for a in actions if "add" in a)
    plain = table / add["path"]
    add["path"] = add_path
    log.write_text("".join(json.dumps(a) + "\n" for a in actions))
    # Both files are there: main's, and the one the add path names literally.
    (table / main_file).parent.mkdir(exist_ok=True)
    plain.rename(table / main_file)
    (table / add_path).parent.mkdir(exist_ok=True)
    pl.DataFrame({"name": ["other"]}).write_parquet(table / add_path)

    def scan() -> pl.DataFrame:
        return pl.scan_delta(table).collect()

    expected = _collect_by_route(monkeypatch, "deltalake", scan)
    assert expected["name"].to_list() == ["x"]
    assert_frame_equal(_collect_by_route(monkeypatch, None, scan), expected)


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_relative_table_path_is_resolved_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in "AB":
        (tmp_path / name).mkdir()
        pl.DataFrame({"flag": [True], "s": [name]}).write_delta(tmp_path / name / "t")
    (tmp_path / "empty").mkdir()
    monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    for destination in ("B", "empty"):
        monkeypatch.chdir(tmp_path / "A")
        lf = pl.scan_delta("t")
        lf.collect_schema()
        monkeypatch.chdir(tmp_path / destination)
        # A filter on a boolean column falls back to deltalake; both it and the native
        # plan use the folder `t` named when the version was pinned.
        assert lf.filter(pl.col("flag")).collect()["s"].to_list() == ["A"]
        assert lf.collect()["s"].to_list() == ["A"]


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_credential_provider_is_asked_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = tmp_path / "t"
    write_deltalake(table, pa.table({"a": [1, 2, 3, 4], "flag": [True] * 4}))
    monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    monkeypatch.setenv("POLARS_DISABLE_PYTHON_CREDENTIAL_CACHING", "1")
    calls = 0

    def provider() -> tuple[dict[str, str], None]:
        nonlocal calls
        calls += 1
        if calls > 1:
            msg = "provider unavailable"
            raise RuntimeError(msg)
        return {}, None

    lf = pl.scan_delta(table, credential_provider=provider)
    assert lf.collect().height == 4
    assert calls == 1
    # The fallback (a boolean filter) opens the table with the options resolved before.
    calls = 0
    lf = pl.scan_delta(table, credential_provider=provider)
    lf.collect_schema()
    assert lf.filter(pl.col("flag")).collect().height == 4
    assert calls == 1


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
@pytest.mark.parametrize("route", [None, "deltalake", "native"])
def test_null_counts_of_binary_columns_skip_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
    route: str | None,
) -> None:
    # A binary column has null counts but no bounds in the statistics (the writer leaves
    # them out here, so the log is given accurate counts).
    path = tmp_path / "t"
    n = 20
    for i in range(n):
        payload = None if i == 0 else b"x"
        pl.DataFrame(
            {"id": [i], "payload": [payload]},
            schema={"id": pl.Int64, "payload": pl.Binary},
        ).write_delta(path, mode="append")
    for f in (path / "_delta_log").glob("*.json"):
        actions = [json.loads(line) for line in f.read_text().splitlines()]
        for a in actions:
            if "add" in a:
                stats = json.loads(a["add"]["stats"])
                stats["nullCount"]["payload"] = int(stats["minValues"]["id"] == 0)
                a["add"]["stats"] = json.dumps(stats)
        f.write_text("\n".join(json.dumps(a) for a in actions) + "\n")

    if route is None:
        monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    else:
        monkeypatch.setenv("POLARS_DELTA_PLANNER", route)
    with pl.Config(verbose=True):
        out = pl.scan_delta(path).filter(pl.col("payload").is_null()).collect()
    assert out["id"].to_list() == [0]
    # Files skipped, as main's route does.
    assert f"allows skipping {n - 1} / {n} files" in capfd.readouterr().err


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
@pytest.mark.parametrize(
    ("route", "filtered"),
    [
        ("deltalake", False),
        ("deltalake", True),
        (None, False),
        ("native", False),
        (None, True),
    ],
)
def test_pinned_scan_after_log_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str | None, filtered: bool
) -> None:
    if route is None:
        monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    else:
        monkeypatch.setenv("POLARS_DELTA_PLANNER", route)
    path = tmp_path / "t"
    df = pl.DataFrame({"b": [True]})
    df.write_delta(path)
    lf = pl.scan_delta(path)
    lf.collect_schema()
    df.write_delta(path, mode="append")
    DeltaTable(str(path)).create_checkpoint()
    (path / "_delta_log" / f"{0:020}.json").unlink()
    if filtered:
        lf = lf.filter(pl.col("b"))
    # The scan stays at the version `collect_schema()` pinned, as on main.
    assert_frame_equal(lf.collect(), df)


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
@pytest.mark.parametrize("route", [None, "deltalake", "native"])
def test_raising_credential_provider_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str | None
) -> None:
    table = tmp_path / "t"
    write_deltalake(table, pa.table({"a": [1]}))
    if route is None:
        monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    else:
        monkeypatch.setenv("POLARS_DELTA_PLANNER", route)
    monkeypatch.setenv("POLARS_DISABLE_PYTHON_CREDENTIAL_CACHING", "1")
    calls = 0

    def provider() -> tuple[dict[str, str], None]:
        nonlocal calls
        calls += 1
        if calls == 1:
            msg = "first call fails"
            raise RuntimeError(msg)
        return {}, None

    lf = pl.scan_delta(table, credential_provider=provider)
    with pytest.raises(Exception, match="first call fails"):
        lf.collect_schema()
    assert calls == 1


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@pytest.mark.parametrize("route", [None, "deltalake", "native"])
def test_rejected_credentials_are_asked_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str | None
) -> None:
    import threading

    from tests.unit.io.cloud.conftest import CountingS3

    local = tmp_path / "t"
    write_deltalake(local, pa.table({"a": [1, 2, 3, 4]}))
    if route is None:
        monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    else:
        monkeypatch.setenv("POLARS_DELTA_PLANNER", route)
    monkeypatch.setenv("POLARS_DISABLE_PYTHON_CREDENTIAL_CACHING", "1")

    s3 = CountingS3()
    moto_app = s3.server.app

    def reject_stale_key(environ: Any, start_response: Any) -> Any:
        auth = environ.get("HTTP_AUTHORIZATION", "")
        if "Credential=stale-key/" in auth:
            body = b"<Error><Code>AccessDenied</Code><Message>stale</Message></Error>"
            start_response(
                "403 Forbidden",
                [
                    ("Content-Type", "application/xml"),
                    ("Content-Length", str(len(body))),
                ],
            )
            return [body]
        return moto_app(environ, start_response)

    s3.server.app = reject_stale_key
    worker = threading.Thread(target=s3.server.serve_forever, daemon=True)
    worker.start()
    try:
        s3.client.create_bucket(Bucket="credential-retry")
        for f in local.rglob("*"):
            if f.is_file():
                s3.client.put_object(
                    Bucket="credential-retry",
                    Key=f"t/{f.relative_to(local).as_posix()}",
                    Body=f.read_bytes(),
                )
        options = {
            k: v
            for k, v in s3.storage_options.items()
            if k not in ("aws_access_key_id", "aws_secret_access_key")
        }
        calls = 0

        def provider() -> tuple[dict[str, str], None]:
            nonlocal calls
            calls += 1
            return {
                "aws_access_key_id": "stale-key" if calls == 1 else "accesskey",
                "aws_secret_access_key": "secretkey",
            }, None

        lf = pl.scan_delta(
            "s3://credential-retry/t",
            storage_options=options,
            credential_provider=provider,
        )
        with pytest.raises(Exception, match=r"privileges|AccessDenied|403|Forbidden"):
            lf.collect()
        # A retry asks the provider again, as deltalake's route does.
        assert lf.collect().height == 4
        assert calls >= 2
    finally:
        s3.server.shutdown()
        s3.server.server_close()
        worker.join()


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@pytest.mark.parametrize("route", ["deltalake", "native"])
def test_failed_deletion_vector_read_is_not_retried_on_another_endpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    import threading
    from unittest.mock import patch
    from uuid import UUID

    from tests.unit.io.cloud.conftest import CountingS3

    monkeypatch.setenv("POLARS_DELTA_PLANNER", route)
    # Both servers share moto's backend: each serves its own physical bucket, under the
    # one name the table is opened by.
    servers = {"a": CountingS3(), "b": CountingS3()}
    dv_requests: list[str] = []
    fail_a = False

    def route_to(name: str, app: Any) -> Any:
        def handle(environ: Any, start_response: Any) -> Any:
            path = environ["PATH_INFO"]
            if path.startswith("/route-bucket"):
                environ["PATH_INFO"] = path = path.replace(
                    "/route-bucket", f"/physical-{name}", 1
                )
                if path.endswith(".bin"):
                    dv_requests.append(name)
                    if name == "a" and fail_a:
                        body = b"<Error><Code>BadRequest</Code></Error>"
                        start_response(
                            "400 Bad Request",
                            [
                                ("Content-Type", "application/xml"),
                                ("Content-Length", str(len(body))),
                            ],
                        )
                        return [body]
            return app(environ, start_response)

        return handle

    workers = []
    try:
        for name, server in servers.items():
            server.server.app = route_to(name, server.server.app)
            workers.append(threading.Thread(target=server.server.serve_forever))
            workers[-1].start()
            server.client.create_bucket(Bucket=f"physical-{name}")
            local = tmp_path / name
            # The same key on both, with different rows deleted.
            with patch("uuid.uuid4", return_value=UUID(int=1)):
                create_dv_table(
                    local / "t",
                    pa.table({"a": [0, 1, 2, 3, 4]}),
                    [1, 3] if name == "a" else [0, 4],
                )
            for f in local.rglob("*"):
                if f.is_file():
                    server.client.put_object(
                        Bucket=f"physical-{name}",
                        Key=f.relative_to(local).as_posix(),
                        Body=f.read_bytes(),
                    )
        options = {
            k: v
            for k, v in servers["a"].storage_options.items()
            if k != "aws_endpoint_url"
        }
        monkeypatch.setenv("AWS_ENDPOINT_URL", servers["a"].endpoint)
        lf = pl.scan_delta(
            "s3://route-bucket/t", storage_options=options, credential_provider=None
        )
        lf.collect_schema()
        # The environment now names the other endpoint; the first one fails the read.
        monkeypatch.setenv("AWS_ENDPOINT_URL", servers["b"].endpoint)
        fail_a = True
        with pytest.raises(Exception, match=r"400|BadRequest|Bad Request"):
            lf.collect()
        assert dv_requests == ["a"]
    finally:
        for server, worker in zip(servers.values(), workers, strict=False):
            server.server.shutdown()
            server.server.server_close()
            worker.join()


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
@pytest.mark.parametrize("route", [None, "deltalake"])
@pytest.mark.parametrize("populated_later", [False, True])
def test_relative_path_of_a_failed_open_is_resolved_again(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    route: str | None,
    populated_later: bool,
) -> None:
    if route is None:
        monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    else:
        monkeypatch.setenv("POLARS_DELTA_PLANNER", route)
    a, b = tmp_path / "A", tmp_path / "B"
    (a / "t").mkdir(parents=True)
    b.mkdir()
    pl.DataFrame({"s": ["B"]}).write_delta(b / "t")
    monkeypatch.chdir(a)
    lf = pl.scan_delta("t")
    with pytest.raises(Exception, match=r"(?i)not a delta table|no table|not found"):
        lf.collect_schema()
    if populated_later:
        pl.DataFrame({"s": ["A"]}).write_delta(a / "t", mode="overwrite")
    # As deltalake's route: the failed open left nothing, so the retry opens B's.
    monkeypatch.chdir(b)
    assert lf.collect()["s"].to_list() == ["B"]


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_failed_fallback_open_publishes_and_clears_nothing(
    table: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    import polars.io.delta._utils as utils

    monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    ds = _dataset(table)
    real_native_open = DeltaDataset._native_open
    native_calls = 0

    def native_open(self: DeltaDataset, location: str, options: Any) -> Any:
        nonlocal native_calls
        native_calls += 1
        if native_calls == 1:
            msg = "native refuses the first time"
            raise NotImplementedError(msg)
        return real_native_open(self, location, options)

    entered, release = threading.Event(), threading.Event()

    def failing_open(**_: Any) -> Any:
        entered.set()
        assert release.wait(timeout=30)
        msg = "deltalake open fails"
        raise OSError(msg)

    monkeypatch.setattr(DeltaDataset, "_native_open", native_open)
    monkeypatch.setattr(utils, "_get_delta_lake_table", failing_open)

    errors: list[BaseException] = []

    def first() -> None:
        try:
            ds.schema()
        except BaseException as e:
            errors.append(e)

    a = threading.Thread(target=first)
    a.start()
    assert entered.wait(timeout=30)
    # While the fallback open is running (and then fails), another caller opens: it
    # must decide afresh, and the failure must not clear what it published.
    result: list[Any] = []
    b = threading.Thread(target=lambda: result.append(ds.schema()))
    b.start()
    release.set()
    a.join(timeout=30)
    b.join(timeout=30)

    assert [str(e) for e in errors] == ["deltalake open fails"]
    assert result == [ds.schema()]
    route = ds.route_.get()
    assert route is not None
    assert route.table is not None
    assert ds.table_.get() is None
    assert native_calls == 2


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
@pytest.mark.parametrize(
    ("raw", "typed", "consistent"),
    [("7", 7, True), ("007", 7, True), ("7", 99, False)],
)
def test_checkpoint_typed_partition_values_must_match_the_maps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw: str,
    typed: int,
    consistent: bool,
) -> None:
    import json

    import pyarrow.parquet as pq

    path = tmp_path / "t"
    write_deltalake(
        path,
        pa.table({"id": [41], "p": pa.array([7], type=pa.int32())}),
        partition_by=["p"],
    )
    log = path / "_delta_log"
    commit = log / "00000000000000000000.json"
    actions = [json.loads(line) for line in commit.read_text().splitlines()]
    for a in actions:
        if "add" in a:
            a["add"]["partitionValues"]["p"] = raw
    commit.write_text("\n".join(json.dumps(a) for a in actions) + "\n")
    DeltaTable(path).create_checkpoint()
    # The typed column of the checkpoint (a writer may put anything there).
    checkpoint = next(log.glob("*.checkpoint.parquet"))
    t = pq.read_table(checkpoint)
    add = t["add"].combine_chunks()
    parsed = pa.field("partitionValues_parsed", pa.struct([pa.field("p", pa.int32())]))
    kept = [f for f in add.type if f.name != parsed.name]
    values = [None if row is None else {"p": typed} for row in add.to_pylist()]
    fixed = pa.StructArray.from_arrays(
        [add.field(f.name) for f in kept] + [pa.array(values, type=parsed.type)],
        fields=[*kept, parsed],
        mask=add.is_null(),
    )
    pq.write_table(
        t.set_column(t.schema.get_field_index("add"), "add", fixed), checkpoint
    )

    # The maps are the source of truth: deltalake's route reads them (p = 7).
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "deltalake")
    reference = pl.scan_delta(path).collect()
    assert reference["p"].to_list() == [7]

    monkeypatch.delenv("POLARS_DELTA_PLANNER")
    assert_frame_equal(pl.scan_delta(path).collect(), reference)
    ds = _dataset(path)
    assert (ds._route().table is not None) is consistent
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    if consistent:
        assert_frame_equal(pl.scan_delta(path).collect(), reference)
    else:
        with pytest.raises(NotImplementedError, match="do not match the log"):
            pl.scan_delta(path).collect()


def test_strict_mode_refuses_every_time(
    table: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    ds = _dataset(table, use_pyarrow=True)
    for _ in range(2):
        with pytest.raises(ComputeError, match="cannot use the native planner"):
            ds.schema()


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
@pytest.mark.parametrize(
    ("raw", "rounded"),
    [
        (
            "1969-12-31 23:59:59.123456789",
            datetime(1969, 12, 31, 23, 59, 59, 123457, tzinfo=UTC),
        ),
        (
            "2024-01-01 00:00:00.123456789",
            datetime(2024, 1, 1, 0, 0, 0, 123456, tzinfo=UTC),
        ),
    ],
)
def test_sub_microsecond_timestamp_partition_left_to_deltalake(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw: str,
    rounded: datetime,
) -> None:
    # Kernel floors a partition value's nanoseconds, deltalake truncates toward zero
    # (they differ before 1970): the native route leaves such a table to deltalake, so
    # the default route returns main's rows.
    table = tmp_path / "t"
    pl.DataFrame({"payload": [17], "p": [rounded]}).write_delta(
        table, delta_write_options={"partition_by": ["p"]}
    )
    log = table / "_delta_log/00000000000000000000.json"
    actions = [json.loads(line) for line in log.read_text().splitlines()]
    add = next(a["add"] for a in actions if "add" in a)
    (old_file,) = table.rglob("*.parquet")
    old_file.rename(table / "simple.parquet")
    add["path"] = "simple.parquet"
    add["partitionValues"]["p"] = raw
    log.write_text("".join(json.dumps(a) + "\n" for a in actions))

    def scan(route: str | None) -> pl.DataFrame:
        if route is None:
            monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
        else:
            monkeypatch.setenv("POLARS_DELTA_PLANNER", route)
        return pl.scan_delta(table, version=0).filter(pl.col("p") == rounded).collect()

    expected = scan("deltalake")
    assert expected.height == 1
    assert expected["p"].to_list() == [rounded]
    assert_frame_equal(scan(None), expected)
    with pytest.raises(NotImplementedError, match="left to deltalake"):
        scan("native")


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
@pytest.mark.parametrize(
    ("value", "raw"),
    [
        (date(2024, 1, 1), "2024-01-01 00:00:00"),
        (datetime(2024, 1, 1, tzinfo=UTC), "2024-01-01"),
        (datetime(2024, 1, 1), "2024-01-01T00:00:00"),
        (datetime(2024, 1, 1), "2024-01-01 00:00:00+01:00"),
    ],
)
def test_unparsable_date_partition_left_to_deltalake(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    value: date | datetime,
    raw: str,
) -> None:
    # Kernel's parsed partition values read these; deltalake's route raises, and that
    # error stands on the default route.
    table = tmp_path / "t"
    pl.DataFrame({"payload": [17], "p": [value]}).write_delta(
        table, delta_write_options={"partition_by": ["p"]}
    )
    log = table / "_delta_log/00000000000000000000.json"
    actions = [json.loads(line) for line in log.read_text().splitlines()]
    add = next(a["add"] for a in actions if "add" in a)
    (old_file,) = table.rglob("*.parquet")
    old_file.rename(table / "simple.parquet")
    add["path"] = "simple.parquet"
    add["partitionValues"]["p"] = raw
    log.write_text("".join(json.dumps(a) + "\n" for a in actions))

    def scan(route: str | None) -> pl.DataFrame:
        if route is None:
            monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
        else:
            monkeypatch.setenv("POLARS_DELTA_PLANNER", route)
        return pl.scan_delta(table, version=0).collect()

    with pytest.raises(Exception, match="Failed to parse value") as expected:
        scan("deltalake")
    with pytest.raises(type(expected.value), match="Failed to parse value"):
        scan(None)
    with pytest.raises(NotImplementedError, match="left to deltalake"):
        scan("native")


@NATIVE_LOCAL
@pytest.mark.skipif(not HAS_PLUGIN, reason="needs the plugin")
def test_local_planning_with_a_small_blocking_pool(table: Path) -> None:
    # The plan call of a query that itself runs on the bounded blocking pool must not
    # wait for a local read queued to that pool.
    code = (
        "import asyncio, sys, polars as pl\n"
        "async def main():\n"
        "    return await pl.scan_delta(sys.argv[1]).collect_async()\n"
        "frame = asyncio.run(main())\n"
        "assert frame.shape == (4, 1), frame.shape\n"
    )
    env = {**os.environ, "POLARS_MAX_BLOCKING_THREAD_COUNT": "2"}
    env.pop("POLARS_DELTA_PLANNER", None)
    done = subprocess.run(
        [sys.executable, "-c", code, str(table)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 0, done.stderr


#
# Decide once: the first open settles the route and the table
#


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_native_dataset_never_opens_a_deltalake_table(
    table: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    ds = _dataset(table)
    assert ds.schema() == pl.Schema({"a": pl.Int64})

    def boom(*_: Any, **__: Any) -> None:
        msg = "a deltalake table was opened after the first open"
        raise AssertionError(msg)

    monkeypatch.setattr(DeltaTable, "__init__", boom)
    monkeypatch.setattr(plr, "_delta_plugin_plan", boom)
    # Neither the schema, nor a scan, nor a statistics request plans or reopens.
    assert ds.schema() == pl.Schema({"a": pl.Int64})
    scan = ds.to_dataset_scan(filter_columns=["a"])
    assert scan is not None
    assert scan[0].filter(pl.col("a") > 1).collect().height == 3
    scan = ds.to_dataset_scan(statistics_columns=["a"])
    assert scan is not None
    assert scan[1] == "1"


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_boolean_struct_field_filter_plans_natively(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t"
    df = pl.DataFrame(
        {
            "s": [{"flag": True, "x": 1}, {"flag": False, "x": 2}, None],
            "b": [True, False, None],
        }
    )
    df.write_delta(path)
    pred = pl.col("s").struct.field("flag") & (pl.col("s").struct.field("x") > 0)
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")  # strict: no reroute
    ds = _dataset(path)
    ds.schema()
    monkeypatch.setattr(
        DeltaTable, "__init__", lambda *_a, **_k: pytest.fail("reopened")
    )
    native = pl.scan_delta(path).filter(pred).collect()
    monkeypatch.undo()
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "deltalake")
    expected = pl.scan_delta(path).filter(pred).collect()
    assert_frame_equal(native, expected)
    assert native.height == 1


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_deletion_vectors_are_decoded_through_the_plugin_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t"
    create_dv_table(path, pa.table({"a": [1, 2, 3, 4]}), [1, 2])
    monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    calls: list[int] = []
    real = plr._delta_plugin_dv_masks

    def spy(snapshot: Any, descriptors: Any) -> Any:
        calls.append(descriptors.height())
        return real(snapshot, descriptors)

    monkeypatch.setattr(plr, "_delta_plugin_dv_masks", spy)
    out = pl.scan_delta(path).collect()
    assert out["a"].to_list() == [1, 4]
    assert calls == [1]


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_version_time_before_the_first_commit_falls_back(table: Path) -> None:
    ds = _dataset(table, version=datetime(1999, 1, 1, tzinfo=UTC))
    ds.schema()
    assert ds._route().table is None
    in_range = _dataset(table, version=datetime(2100, 1, 1, tzinfo=UTC))
    in_range.schema()
    route = in_range._route().table
    assert route is not None
    assert route.version == 1
    naive = _dataset(table, version=datetime(2100, 1, 1))
    assert naive._route().table is not None


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_version_time_floors_a_fraction_of_a_millisecond_before_the_epoch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t"
    for v in range(3):
        write_deltalake(path, pa.table({"a": [v]}), mode="append")
    for v, ms in enumerate([-1000, 0, 1000]):
        os.utime(
            path / "_delta_log" / f"{v:020}.json", ns=(ms * 1_000_000, ms * 1_000_000)
        )
    epoch = datetime(1970, 1, 1, tzinfo=UTC)
    micro = timedelta(microseconds=1)
    # One microsecond before a commit selects the version before it, also at -1 ms.
    for when, rows in [
        (epoch - micro, [0]),
        (epoch, [0, 1]),
        (epoch + timedelta(seconds=1) - micro, [0, 1]),
        (epoch + timedelta(seconds=1), [0, 1, 2]),
    ]:
        out = {}
        for planner in ("deltalake", "native"):
            monkeypatch.setenv("POLARS_DELTA_PLANNER", planner)
            out[planner] = sorted(
                pl.scan_delta(path, version=when).collect()["a"].to_list()
            )
        assert out == {"deltalake": rows, "native": rows}, when


@pytest.mark.skipif(not HAS_PLUGIN, reason="polars_delta is not installed")
@NATIVE_LOCAL
def test_deletion_vectors_are_read_for_the_requested_files_at_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t"
    create_dv_table_multi(
        path,
        [
            (pa.table({"a": [1, 2, 3]}), []),
            (pa.table({"a": [10, 11, 12]}), [0]),
        ],
    )
    monkeypatch.delenv("POLARS_DELTA_PLANNER", raising=False)
    requested: list[int] = []
    real = plr._delta_plugin_dv_masks

    def spy(snapshot: Any, descriptors: Any) -> Any:
        requested.append(descriptors.height())
        return real(snapshot, descriptors)

    monkeypatch.setattr(plr, "_delta_plugin_dv_masks", spy)
    lf = pl.scan_delta(path)
    # Planning reads no deletion vector.
    lf.explain()
    lf.collect_schema()
    assert requested == []

    # The only file with a deletion vector is pruned by its statistics: its (here
    # missing) deletion vector file is never read.
    dv_files = [f for f in path.iterdir() if f.name.startswith("deletion_vector")]
    assert len(dv_files) == 1
    dv_files[0].unlink()
    assert pl.scan_delta(path).filter(pl.col("a") < 5).collect()["a"].to_list() == [
        1,
        2,
        3,
    ]
    assert requested == []
    with pytest.raises(Exception, match=r"(?i)deletion|No such file|not found"):
        pl.scan_delta(path).collect()
    assert requested
    assert set(requested) == {1}


#
# Malformed deletion vectors are errors, not aborted processes
#

_Z85 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.-:+=^!/*?&<>()[]{}@%$#"


def _inline_dv(row: int) -> str:
    """An inline deletion vector deleting the one row `row`, as the log writes it."""
    import struct

    payload = struct.pack("<IQI", 1681511377, 1, row >> 32)  # magic, one bucket, key
    payload += struct.pack(
        "<IIHHIH", 12346, 1, (row & 0xFFFFFFFF) >> 16, 0, 16, row & 0xFFFF
    )
    payload += b"\0\0"
    out = ""
    for (word,) in struct.iter_unpack(">I", payload):
        chars = []
        for _ in range(5):
            word, rest = divmod(word, 85)
            chars.append(_Z85[rest])
        out += "".join(reversed(chars))
    return out


def _malformed_dv_table(path: Path, row: int, num_records: int) -> Path:
    """
    A table with an inline deletion vector for `row`.

    The log says the file has `num_records` rows (it has 6).
    """
    create_dv_table(path, pa.table({"x": list(range(6))}), [1])
    log = path / "_delta_log" / "00000000000000000001.json"
    actions = [json.loads(line) for line in log.read_text().splitlines()]
    for action in actions:
        add = action.get("add")
        if add is not None and "deletionVector" in add:
            add["deletionVector"] = {
                "storageType": "i",
                "pathOrInlineDv": _inline_dv(row),
                "sizeInBytes": 36,
                "cardinality": 1,
            }
            stats = json.loads(add["stats"])
            stats["numRecords"] = num_records
            add["stats"] = json.dumps(stats)
    log.write_text("\n".join(json.dumps(a) for a in actions) + "\n")
    return path


def _scan_in_a_limited_process(
    table: Path, planner: str | None
) -> subprocess.CompletedProcess[str]:
    """
    Run `scan_delta(table).collect()` in a process with 8 GB of address space.

    A plain run peaks at about 4.6 GB of address space (thread stacks, arenas). The
    1 TB the malformed tables ask for cannot be allocated: an abort of the process
    shows as a negative return code, and the limit keeps a regression from taking the
    machine down with it.
    """
    code = (
        "import sys, polars as pl\n"
        "try:\n"
        "    pl.scan_delta(sys.argv[1]).collect()\n"
        "except BaseException as e:\n"
        "    print(type(e).__name__, str(e).replace(chr(10), ' '))\n"
        "else:\n"
        "    print('no error')\n"
    )

    def limit() -> None:
        import resource

        resource.setrlimit(resource.RLIMIT_AS, (8 << 30, 8 << 30))

    env = {k: v for k, v in os.environ.items() if k != "POLARS_DELTA_PLANNER"}
    if planner is not None:
        env["POLARS_DELTA_PLANNER"] = planner
    return subprocess.run(
        [sys.executable, "-c", code, str(table)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        preexec_fn=limit,
    )


@pytest.mark.skipif(not HAS_PLUGIN, reason="needs the plugin")
@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS")
@NATIVE_LOCAL
def test_deletion_vector_row_past_num_records_is_an_error(tmp_path: Path) -> None:
    # Kernel sizes the mask by the largest deleted row: 2^40 would abort on allocation.
    table = _malformed_dv_table(tmp_path / "t", row=1 << 40, num_records=6)
    done = _scan_in_a_limited_process(table, planner=None)
    assert done.returncode == 0, (done.returncode, done.stderr[-500:])
    assert done.stdout.startswith("ComputeError"), done.stdout
    assert f"row {1 << 40}" in done.stdout, done.stdout


@pytest.mark.skipif(not HAS_PLUGIN, reason="needs the plugin")
@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS")
@NATIVE_LOCAL
def test_deletion_vector_with_a_huge_num_records_is_not_read_natively(
    tmp_path: Path,
) -> None:
    # The mask is as long as numRecords. Strict native refuses the table; the default
    # route would hand it to deltalake, which is not run here.
    table = _malformed_dv_table(tmp_path / "t", row=1, num_records=1 << 40)
    done = _scan_in_a_limited_process(table, planner="native")
    assert done.returncode == 0, (done.returncode, done.stderr[-500:])
    assert done.stdout.startswith("NotImplementedError"), done.stdout
    assert "numRecords" in done.stdout, done.stdout


@pytest.mark.skipif(not HAS_PLUGIN, reason="needs the plugin")
@pytest.mark.skipif(
    sys.platform == "win32" or (hasattr(os, "geteuid") and os.geteuid() == 0),
    reason="needs permissions that can be denied",
)
@NATIVE_LOCAL
def test_unreadable_deletion_vector_file_is_a_permission_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    table = tmp_path / "t"
    create_dv_table(table, pa.table({"x": list(range(6))}), [1])
    monkeypatch.setenv("POLARS_DELTA_PLANNER", "native")
    dv_file = next(table.glob("deletion_vector_*.bin"))
    dv_file.chmod(0)
    try:
        with pytest.raises(PermissionError):
            pl.scan_delta(table).collect()
    finally:
        dv_file.chmod(0o644)
