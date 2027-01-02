"""
Tests for `read_iceberg` in the Python-free `polars` command (`crates/polars-cli`).

Its output is compared with rows stated here and with both Python planners. Set
`POLARS_TEST_CLI` to the command, e.g. `target/debug/polars` as built by
`cargo build -p polars-cli`. It is split as a shell does, so that it can be one that
runs `polars` in a container.
"""

from __future__ import annotations

import gzip
import json
import os
import shlex
import shutil
import subprocess
import uuid
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from time import sleep
from typing import TYPE_CHECKING, Any, NamedTuple

import pytest

import polars as pl
from polars.testing import assert_frame_equal

pytest.importorskip("polars_iceberg")
pytest.importorskip("pyiceberg")

import pyarrow as pa
import pyarrow.parquet as pq
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.manifest import FileFormat
from pyiceberg.partitioning import PartitionField, PartitionSpec
from pyiceberg.schema import Schema as IcebergSchema
from pyiceberg.transforms import (
    BucketTransform,
    DayTransform,
    IdentityTransform,
    TruncateTransform,
)
from pyiceberg.typedef import Record
from pyiceberg.types import (
    BooleanType,
    DateType,
    DecimalType,
    DoubleType,
    FloatType,
    IntegerType,
    LongType,
    NestedField,
    StringType,
    StructType,
    TimestampType,
    TimestamptzType,
    TimeType,
)

from tests.unit.io.cloud.conftest import (  # noqa: F401
    ACCESS_KEY,
    REGION,
    SECRET_KEY,
    s3,
)
from tests.unit.io.iceberg_rest import SECRET, attach_sql, error, rest_server
from tests.unit.io.test_iceberg import (
    EQUALITY_FIXTURES,
    _add_equality_deletes,
    _add_position_deletes,
    _append_hand_built_data_file,
    format_file_uri_iceberg,
    new_iceberg_table,
    sqlcatalog_uses_null_pool_connections,  # noqa: F401
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyiceberg.transforms import Transform

    from tests.conftest import PlMonkeyPatch
    from tests.unit.io.cloud.conftest import CountingS3

CLI = shlex.split(os.environ.get("POLARS_TEST_CLI", ""))

pytestmark = [
    pytest.mark.write_disk,
    pytest.mark.skipif(not CLI, reason="POLARS_TEST_CLI is not set"),
]


def run_cli(sql: str) -> subprocess.CompletedProcess[bytes]:
    command = [*CLI, "--format", "arrow-stream", "-c", sql]
    return subprocess.run(command, capture_output=True, check=False, timeout=60)


def query(sql: str) -> pl.DataFrame:
    result = run_cli(sql)
    assert result.returncode == 0, result.stderr.decode()
    return pl.read_ipc_stream(result.stdout)


def path_of(uri: str) -> Path:
    # Windows: `file://C:/...`.
    return Path(uri.removeprefix("file://"))


def edit_metadata(
    tbl: Any, edit: Callable[[Any], None], *, compress: bool = False
) -> str:
    """Write an edited copy of the metadata file of `tbl`; returns its location."""
    path = path_of(tbl.metadata_location)
    metadata = json.loads(path.read_text())
    edit(metadata)
    data = json.dumps(metadata).encode()
    suffix = ".gz.metadata.json" if compress else ".metadata.json"
    path = path.with_name(f"00099-{uuid.uuid4()}{suffix}")
    path.write_bytes(gzip.compress(data) if compress else data)
    return format_file_uri_iceberg(path)


class Case(NamedTuple):
    """A table, with what it holds."""

    metadata_location: str
    expect: pl.DataFrame
    # `WHERE` conditions, with the rows of `expect` that they keep.
    filters: dict[str, list[int]]


def position_deletes(tmp_path: Path, *, deletion_vectors: bool = False) -> Case:
    schema = IcebergSchema(
        NestedField(1, "k", LongType()), NestedField(2, "v", StringType())
    )
    tbl, _ = new_iceberg_table(tmp_path, schema=schema)
    tbl.append(pa.table({"k": [1, 2, 3, 4], "v": ["a", "b", None, "d"]}))
    (task,) = tbl.scan().plan_files()
    tbl = _add_position_deletes(
        tbl, {task.file.file_path: [0, 3]}, deletion_vectors=deletion_vectors
    )
    tbl.append(pa.table({"k": [5], "v": ["e"]}))
    return Case(
        tbl.metadata_location,
        pl.DataFrame({"k": [2, 3, 5], "v": ["b", None, "e"]}),
        {"k <= 3": [0, 1], "v IS NULL": [1], "v = 'a'": []},
    )


def deletion_vectors(tmp_path: Path) -> Case:
    return position_deletes(tmp_path, deletion_vectors=True)


def partitions(tmp_path: Path) -> Case:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "k", LongType()),
            NestedField(2, "p", StringType()),
            NestedField(3, "d", DateType()),
        ),
        partition_spec=PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p")),
    )
    days = [date(2026, 1, 1), date(2026, 1, 2)]
    tbl.append(pa.table({"k": [1, 2], "p": ["a", "b"], "d": days}))
    # A file without its partition column, as Hive writes them.
    tbl = _append_hand_built_data_file(
        tbl,
        pa.table(
            {"k": [3]},
            schema=pa.schema(
                [pa.field("k", pa.int64(), metadata={"PARQUET:field_id": "1"})]
            ),
        ),
        partition=Record("c"),
    )
    with tbl.update_spec() as update:
        update.remove_field("p")
        update.add_identity("d")
    tbl = catalog.load_table(tbl.name())
    tbl.append(pa.table({"k": [4, 5], "p": ["a", None], "d": days}))
    return Case(
        tbl.metadata_location,
        pl.DataFrame(
            {
                "k": [1, 2, 3, 4, 5],
                "p": ["a", "b", "c", "a", None],
                "d": [*days, None, *days],
            }
        ),
        {
            "p = 'a'": [0, 3],
            "p = 'c'": [2],
            "d = DATE '2026-01-02'": [1, 4],
            "k > 3 AND p IS NULL": [4],
        },
    )


def schema_evolution(tmp_path: Path) -> Case:
    tbl, catalog = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", IntegerType()),
            NestedField(2, "x", FloatType()),
            NestedField(3, "old", StringType()),
            NestedField(4, "s", StructType(NestedField(5, "i", IntegerType()))),
        ),
    )
    tbl.append(
        pl.DataFrame(
            {"a": [1, 2], "x": [0.5, 1.5], "old": ["p", "q"], "s": [{"i": 1}, None]},
            schema_overrides={
                "a": pl.Int32,
                "x": pl.Float32,
                "s": pl.Struct({"i": pl.Int32}),
            },
        ).to_arrow()
    )
    with tbl.update_schema() as update:
        update.update_column("a", LongType())
        update.update_column("x", DoubleType())
        update.update_column(("s", "i"), LongType())
        update.delete_column("old")
    with tbl.update_schema() as update:
        update.rename_column("a", "id")
        update.rename_column(("s", "i"), "j")
        # The name of the dropped column.
        update.add_column("old", LongType())
    tbl = catalog.load_table(tbl.name())
    rows = {"id": [2**40], "x": [0.1], "s": [{"j": 2**40}], "old": [7]}
    tbl.append(pl.DataFrame(rows).to_arrow())
    # Files of other writers, with other units and another zone.
    with tbl.update_schema() as update:
        update.add_column("t", TimestamptzType())
    noon = datetime(2026, 7, 1, 12, tzinfo=UTC)
    for unit, zone in [("ms", "UTC"), ("ns", "UTC"), ("us", "Europe/Amsterdam")]:
        field_id = str(tbl.schema().find_field("t").field_id)
        field = pa.field(
            "t", pa.timestamp(unit, zone), metadata={"PARQUET:field_id": field_id}
        )
        tbl = _append_hand_built_data_file(
            tbl, pa.table({"t": [noon]}, schema=pa.schema([field]))
        )
    # After the last snapshot.
    with tbl.update_schema() as update:
        update.add_column("new", StringType())
    return Case(
        tbl.metadata_location,
        pl.DataFrame(
            {
                "id": [1, 2, 2**40, None, None, None],
                "x": [0.5, 1.5, 0.1, None, None, None],
                "s": [{"j": 1}, None, {"j": 2**40}, None, None, None],
                "old": [None, None, 7, None, None, None],
                "t": [None, None, None, noon, noon, noon],
                "new": pl.Series([None] * 6, dtype=pl.String),
            }
        ),
        {"id > 1": [1, 2], "id < 3 AND old IS NULL": [0, 1], "x < 1": [0, 2]},
    )


def name_mapping(tmp_path: Path) -> Case:
    # A file without field IDs, an equality delete on its first column, and
    # gzip-compressed metadata with a spelling of `field-id` that PyIceberg reads too.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", LongType()),
            NestedField(2, "s", StructType(NestedField(3, "x", StringType()))),
        ),
    )
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(pa.table({"a": [1, 2, 3], "s": [{"x": v} for v in "pqr"]}), path)
    tbl.add_files([format_file_uri_iceberg(path)])
    tbl = _add_equality_deletes(tbl, pa.table({"a": [3]}), [1])
    with tbl.update_schema() as update:
        update.rename_column("a", "b")
        update.rename_column(("s", "x"), "y")

    def edit(metadata: Any) -> None:
        key = "schema.name-mapping.default"
        mapping = metadata["properties"][key]
        assert '"field-id"' in mapping
        metadata["properties"][key] = mapping.replace('"field-id"', '"field_id"')

    return Case(
        edit_metadata(tbl, edit, compress=True),
        pl.DataFrame({"b": [1, 2], "s": [{"y": "p"}, {"y": "q"}]}),
        {"b = 2": [1]},
    )


def initial_defaults(tmp_path: Path) -> Case:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "k", LongType()))
    )
    tbl.append(pa.table({"k": [1, 2]}))

    def edit(metadata: Any) -> None:
        metadata["format-version"] = 3
        metadata["next-row-id"] = 2
        metadata["last-column-id"] = 3
        metadata["schemas"][-1]["fields"] += [
            {"id": 2, "name": "s", "required": False, "type": "string"}
            | {"initial-default": "new"},
            {"id": 3, "name": "d", "required": False, "type": "date"}
            | {"initial-default": "2026-01-01"},
        ]

    return Case(
        edit_metadata(tbl, edit),
        pl.DataFrame({"k": [1, 2], "s": ["new"] * 2, "d": [date(2026, 1, 1)] * 2}),
        {"s = 'new'": [0, 1], "d > DATE '2026-01-01'": []},
    )


def empty(tmp_path: Path) -> Case:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "k", LongType()))
    )
    return Case(
        tbl.metadata_location, pl.DataFrame(schema={"k": pl.Int64}), {"k > 1": []}
    )


def equality_deletes(tmp_path: Path) -> Case:
    # Scoped to a partition and global, on one key and on two.
    tbl, rows = EQUALITY_FIXTURES["scopes"](tmp_path)
    expect = pl.DataFrame(rows, schema={"k": pl.Int64, "p": pl.String}, orient="row")
    return Case(tbl.metadata_location, expect, {"p = 'a'": [0, 1], "k = 1": [0, 2]})


def equality_deletes_dropped_key(tmp_path: Path) -> Case:
    tbl, rows = EQUALITY_FIXTURES["dropped_key"](tmp_path)
    expect = pl.DataFrame(rows, schema={"id": pl.Int64, "kk": pl.String}, orient="row")
    return Case(tbl.metadata_location, expect, {"kk = 'x'": [1]})


@pytest.mark.parametrize(
    "build",
    [
        position_deletes,
        deletion_vectors,
        equality_deletes,
        equality_deletes_dropped_key,
        partitions,
        schema_evolution,
        name_mapping,
        initial_defaults,
        empty,
    ],
)
def test_cli_read_iceberg(
    build: Callable[[Path], Case], tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    location, expect, filters = build(tmp_path)
    scan = f"read_iceberg('{location}')"

    # Without the other columns, such as the keys of equality deletes.
    last = expect.columns[-1]
    queries = {(where, "*"): rows for where, rows in filters.items()}
    everything = list(range(expect.height))
    queries |= {("true", "*"): everything, ("true", last): everything}
    assert query(f"SELECT count(*) FROM {scan}").item() == expect.height

    cli = {}
    for (where, columns), rows in queries.items():
        out = query(f"SELECT {columns} FROM {scan} WHERE {where}")
        assert_frame_equal(out, expect[rows].select(columns), check_row_order=False)
        cli[where, columns] = out

    for planner in ("plugin", "pyiceberg"):
        plmonkeypatch.setenv("POLARS_ICEBERG_PLANNER", planner)
        lf = pl.scan_iceberg(location)
        for (where, columns), out in cli.items():
            python = lf.filter(pl.sql_expr(where)).select(columns).collect()
            assert_frame_equal(out, python, check_row_order=False)


def test_cli_read_iceberg_self_join(tmp_path: Path) -> None:
    scan = f"read_iceberg('{partitions(tmp_path).metadata_location}')"
    out = query(
        f"SELECT a.k, b.k AS bk FROM {scan} AS a JOIN {scan} AS b ON a.p = b.p "
        "WHERE a.k < b.k"
    )
    assert out.rows() == [(1, 4)]


def test_cli_read_iceberg_one_blocking_thread(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Planning holds the only blocking thread while the plugin reads.
    monkeypatch.setenv("POLARS_MAX_BLOCKING_THREAD_COUNT", "1")
    case = partitions(tmp_path)
    for option in ("", ", ref => 'main'"):
        scan = f"read_iceberg('{case.metadata_location}'{option})"
        out = query(f"SELECT count(*) AS n FROM {scan}")
        assert out.item() == case.expect.height


def test_cli_read_iceberg_versions(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "k", LongType()))
    )
    tbl.append(pa.table({"k": [0]}))
    # The commit time, not the clock's: the clock can step back.
    then = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(
        milliseconds=tbl.metadata.last_updated_ms
    )
    # The next commit is in a later millisecond.
    sleep(0.002)
    tbl.append(pa.table({"k": [1]}))
    first = tbl.snapshots()[0].snapshot_id
    tbl.manage_snapshots().create_tag(first, "t0").commit()
    location = tbl.metadata_location
    scan = f"read_iceberg('{location}'"
    stamp = then.strftime("%Y-%m-%d %H:%M:%S.%f")
    cases: list[tuple[str, dict[str, Any]]] = [
        (f"snapshot_id => {first}", {"snapshot_id": first}),
        ("ref => 't0'", {"ref": "t0"}),
        ("ref => 'main'", {"ref": "main"}),
        (f"as_of => TIMESTAMP '{stamp}'", {"as_of": then}),
        (f"as_of => '{then.isoformat()}', ref => 'main'", {"as_of": then}),
    ]
    for option, kwargs in cases:
        out = query(f"SELECT * FROM {scan}, {option})")
        expect = pl.scan_iceberg(location, **kwargs).collect()
        assert_frame_equal(out, expect, check_row_order=False)
        assert out.height == (2 if option == "ref => 'main'" else 1)

    # Two versions of one table in a statement.
    out = query(
        f"SELECT now.k, old.k AS old FROM {scan}) AS now "
        f"LEFT JOIN {scan}, ref => 't0') AS old ON now.k = old.k"
    )
    assert sorted(out.rows()) == [(0, 0), (1, None)]


def test_cli_read_iceberg_file_uri_escapes(tmp_path: Path) -> None:
    # Both directories exist: the escape must not be taken literally.
    for k, name in enumerate(["a b", "a%20b"]):
        (tmp_path / name).mkdir()
        tbl, _ = new_iceberg_table(
            tmp_path / name, schema=IcebergSchema(NestedField(1, "k", LongType()))
        )
        pl.DataFrame({"k": [k]}).write_iceberg(tbl, mode="append")
        shutil.copy(
            path_of(tbl.metadata_location), tmp_path / name / "v1.metadata.json"
        )

    for k, name in enumerate(["a b", "a%20b"]):
        uri = (tmp_path / name / "v1.metadata.json").as_uri()
        assert query(f"SELECT k FROM read_iceberg('{uri}')").rows() == [(k,)]


def append_each(tbl: Any, tables: list[pa.Table]) -> list[Path]:
    """Append each table, and return its data file."""
    paths: list[Path] = []
    for table in tables:
        tbl.append(table)
        added = {path_of(task.file.file_path) for task in tbl.scan().plan_files()}
        (path,) = added.difference(paths)
        paths.append(path)
    return paths


def test_cli_read_iceberg_skips_files(tmp_path: Path) -> None:
    # A query fails if it opens a file that is not there.
    schema = IcebergSchema(
        NestedField(1, "k", LongType()),
        NestedField(2, "p", IntegerType()),
        NestedField(3, "x", DoubleType()),
    )
    spec = PartitionSpec(PartitionField(2, 1000, IdentityTransform(), "p"))
    tbl, catalog = new_iceberg_table(tmp_path, schema=schema, partition_spec=spec)
    low, high = -(2**63), 2**63 - 1
    rows = [
        {"k": [low, 1], "p": 1, "x": [0.0, float("nan")]},
        {"k": [2, None], "p": 2, "x": [None, None]},
        {"k": [3, high], "p": 3, "x": [1.0, -0.0]},
    ]
    frames = [
        pl.DataFrame(row, schema={"k": pl.Int64, "p": pl.Int32, "x": pl.Float64})
        for row in rows
    ]
    paths = append_each(tbl, [df.to_arrow() for df in frames])
    with tbl.update_schema() as update:
        update.update_column("p", LongType())
    tbl = catalog.load_table(tbl.name())
    scan = f"read_iceberg('{tbl.metadata_location}')"
    contents = [path.read_bytes() for path in paths]
    expect = pl.concat(frames).cast({"p": pl.Int64})

    for where, read, kept in [
        # By the statistics of a column, then by the partition.
        ("k = 2", [1], [2]),
        ("k > 2", [2], [4, 5]),
        (f"k = {high}", [2], [5]),
        (f"k <= {low}", [0], [0]),
        ("k IS NULL", [1], [3]),
        ("k = 100", [2], []),
        ("p = 3", [2], [4, 5]),
        ("p IN (1, 2) AND k > 1", [1], [2]),
        # Bounds do not tell where NaN is.
        ("x > 5", [0, 1, 2], [1]),
        ("x IS NULL", [1], [2, 3]),
        ("x < 0.5", [0, 2], [0, 5]),
        ("p NOT IN (2)", [0, 2], [0, 1, 4, 5]),
    ]:
        for i, path in enumerate(paths):
            path.unlink(missing_ok=True)
            if i in read:
                path.write_bytes(contents[i])
        out = query(f"SELECT * FROM {scan} WHERE {where}")
        assert_frame_equal(out, expect[kept], check_row_order=False)

    # Two scans of one table, each with its own filter.
    for path, data in zip(paths, contents, strict=True):
        path.write_bytes(data)
    # A filter after a limit does not choose the files of the limit.
    limited = [
        query(f"SELECT * FROM (SELECT * FROM {scan} LIMIT 1) WHERE k = {k}").height
        for k in [low, 2, 3]
    ]
    assert sum(limited) == 1
    paths[0].unlink()
    out = query(
        f"SELECT a.k, b.k AS bk FROM {scan} a JOIN {scan} b ON a.k + 1 = b.k "
        "WHERE a.p = 2 AND b.p = 3"
    )
    assert out.rows() == [(2, 3)]
    out = query(
        f"WITH t AS (SELECT * FROM {scan}) SELECT a.k, b.k AS bk "
        "FROM t a JOIN t b ON a.k + 1 = b.k WHERE a.x IS NULL AND b.p = 3"
    )
    assert out.rows() == [(2, 3)]

    # Answered from metadata.
    for path in paths:
        path.unlink(missing_ok=True)
    out = query(f"SELECT count(*), count(k), min(k), max(k) FROM {scan}")
    assert out.rows() == [(6, 5, low, high)]
    assert query(f"SELECT count(*) FROM {scan}").item() == 6
    assert query(f"SELECT k FROM {scan} LIMIT 0").schema == {"k": pl.Int64}
    assert query(f"SELECT k FROM {scan} WHERE p = 4").height == 0


@pytest.mark.parametrize(
    ("transform", "filters"),
    [
        # `WHERE` conditions, with the rows that they keep. Each row is in a manifest.
        (
            IdentityTransform(),
            {
                "k = 20": [1],
                "k IN (10, 20) AND s <> 'x'": [0, 1],
                "k = 10 OR k = 30": [0, 2],
                "k BETWEEN 15 AND 25": [1],
            },
        ),
        (TruncateTransform(1), {"s = 'bb'": [1], "s LIKE 'c%'": [2]}),
        (
            DayTransform(),
            {
                "ts = '2026-01-02 12:00:00'": [1],
                "ts >= DATE '2026-01-03' OR ts < DATE '2026-01-02'": [0, 2],
            },
        ),
    ],
)
def test_cli_read_iceberg_skips_manifests(
    tmp_path: Path, transform: Transform[Any, Any], filters: dict[str, list[int]]
) -> None:
    # A query fails if it opens a manifest that is not there.
    schema = IcebergSchema(
        NestedField(1, "k", LongType()),
        NestedField(2, "s", StringType()),
        NestedField(3, "ts", TimestampType()),
    )
    column = next(iter(filters)).split()[0]
    source_id = schema.find_field(column).field_id
    spec = PartitionSpec(PartitionField(source_id, 1000, transform, "p"))
    tbl, _ = new_iceberg_table(tmp_path, schema=schema, partition_spec=spec)
    rows = [
        (10 * i, s, datetime(2026, 1, i, 12))
        for i, s in enumerate(["aa", "bb", "cc"], 1)
    ]
    manifests: list[Path] = []
    for row in rows:
        tbl.append(
            pl.DataFrame([row], schema=["k", "s", "ts"], orient="row").to_arrow()
        )
        snapshot = tbl.current_snapshot()
        assert snapshot is not None
        listed = {path_of(m.manifest_path) for m in snapshot.manifests(tbl.io)}
        (path,) = listed.difference(manifests)
        manifests.append(path)
    contents = [path.read_bytes() for path in manifests]

    for where, kept in filters.items():
        for i, path in enumerate(manifests):
            path.unlink(missing_ok=True)
            if i in kept:
                path.write_bytes(contents[i])
        out = query(
            f"SELECT * FROM read_iceberg('{tbl.metadata_location}') WHERE {where}"
        )
        assert sorted(out.rows()) == [rows[i] for i in kept], where


def test_cli_read_iceberg_filter_with_name_mapping(tmp_path: Path) -> None:
    # A file without field IDs, whose names now belong to other columns: its statistics
    # are not used.
    tbl, _ = new_iceberg_table(
        tmp_path,
        schema=IcebergSchema(
            NestedField(1, "a", DoubleType()), NestedField(2, "b", DoubleType())
        ),
    )
    path = tmp_path / "no-field-ids.parquet"
    pq.write_table(pa.table({"a": [11.0], "b": [22.0]}), path)
    tbl.add_files([format_file_uri_iceberg(path)])
    with tbl.update_schema() as update:
        update.rename_column("a", "tmp")
    with tbl.update_schema() as update:
        update.rename_column("b", "a")
    with tbl.update_schema() as update:
        update.rename_column("tmp", "b")
    scan = f"read_iceberg('{tbl.metadata_location}')"
    expect = query(f"SELECT * FROM {scan}").filter(pl.col("a") == 11)
    assert expect.height == 1
    assert_frame_equal(query(f"SELECT * FROM {scan} WHERE a = 11"), expect)


def test_cli_read_iceberg_filters_keep_rows(tmp_path: Path) -> None:
    """Skipping files by a filter never changes the rows."""
    schema = IcebergSchema(
        NestedField(1, "n", IntegerType()),
        NestedField(2, "i", IntegerType()),
        NestedField(3, "f", FloatType()),
        NestedField(4, "g", DoubleType()),
        NestedField(5, "dec", DecimalType(9, 2)),
        NestedField(6, "old", StringType()),
        NestedField(7, "b", BooleanType()),
        NestedField(8, "d", DateType()),
        NestedField(9, "t", TimeType()),
        NestedField(10, "ts", TimestampType()),
        NestedField(11, "tz", TimestamptzType()),
        NestedField(12, "st", StructType(NestedField(13, "x", LongType()))),
    )
    spec = PartitionSpec(
        PartitionField(2, 1000, TruncateTransform(10), "i10"),
        PartitionField(6, 1001, BucketTransform(4), "s4"),
        PartitionField(10, 1002, DayTransform(), "day"),
    )
    tbl, catalog = new_iceberg_table(tmp_path, schema=schema, partition_spec=spec)
    nan = float("nan")
    low, high = -(2**31), 2**31 - 1
    before, after = datetime(1969, 12, 31, 23, 59, 59, 999999), datetime(2026, 1, 2)
    # fmt: off
    rows: list[tuple[Any, ...]] = [
        (low, 0.1, 0.1, Decimal("-0.05"), "", True, date(1969, 12, 31), time(0), before, {"x": 1}),
        (high, nan, nan, Decimal("1.23"), "ab", False, date(1970, 1, 1), time(1, 2, 3, 4), after, {"x": None}),
        (9, -0.0, -0.0, Decimal("50.00"), "b\u00e9", None, date(2026, 1, 1), time(23, 59), datetime(1970, 1, 1), None),
        (10, 1.5, 1e300, Decimal("9999999.99"), "\U0001f600", True, None, None, None, {"x": 7}),
        (None,) * 10,
        (11, 0.0, 0.0, Decimal("0.00"), "abc", False, date(2026, 1, 2), time(1, 2, 3), datetime(2026, 1, 1, 12), {"x": -1}),
    ]
    # fmt: on
    names = [field.name for field in schema.fields]
    for n, (*values, ts, st) in enumerate(rows):
        if n == 3:
            with tbl.update_schema() as update:
                update.update_column("i", LongType())
                update.update_column("f", DoubleType())
                update.rename_column("old", "s")
            tbl = catalog.load_table(tbl.name())
            names[5] = "s"
        tz = ts and ts.replace(tzinfo=UTC)
        row = dict(zip(names, [n, *values, ts, tz, st], strict=True))
        tbl.append(pa.Table.from_pylist([row], schema=tbl.schema().as_arrow()))
    scan = f"read_iceberg('{tbl.metadata_location}')"
    everything = query(f"SELECT * FROM {scan}").sort("n")
    assert everything.height == len(rows)

    for where in [
        "i = 9", f"i = {low}", f"i >= {high}", "i <> 10", "9 < i", "i BETWEEN 9 AND 10",
        "i IN (9, 11)", "i NOT IN (9, 10)", "i IN (9, NULL)", "i = 9 OR i + 1 = 11",
        "NOT (i = 9 OR i = 10)", "NOT (i = 9 AND s = 'x')", "i IS NULL",
        "i IS DISTINCT FROM 9", "i IS NOT DISTINCT FROM NULL", "i > 9 AND i % 2 = 1",
        "f = CAST(0.1 AS REAL)", "f > 1", "f <> 1.5", "f = 0", "g = 0.1", "g > 1",
        "g >= CAST('NaN' AS DOUBLE)", "g = CAST('NaN' AS DOUBLE)", "g NOT IN (0, 0.1)",
        "dec = -0.05", "dec >= 1.23", "dec > 1.225", "dec < 50", "dec IN (0, 50)",
        "s = ''", "s = 'ab'", "s LIKE 'ab%'", "s NOT LIKE 'ab%'", "s >= 'b'",
        "s LIKE '\U0001f600%'", "s IN ('ab', 'abc')", "b", "NOT b", "b IS NOT NULL",
        "d = DATE '1969-12-31'", "d < DATE '2026-01-01'", "t = TIME '01:02:03.000004'",
        "t <= TIME '01:02:03'", "ts < TIMESTAMP '1970-01-01'", "ts::date = DATE '2026-01-01'",
        "ts >= TIMESTAMP '2026-01-02'", "tz = TIMESTAMPTZ '2026-01-02 01:00:00+01:00'",
        "st.x = 7", "st.x < 1 OR i = 10", "st.x IS NULL", "st IS NULL",
    ]:  # fmt: skip
        out = query(f"SELECT * FROM {scan} WHERE {where}")
        expect = pl.SQLContext(t=everything).execute(f"SELECT * FROM t WHERE {where}")
        assert_frame_equal(out, expect.collect(), check_row_order=False)


def test_cli_read_iceberg_join_runtime_filter(
    tmp_path: Path, plmonkeypatch: PlMonkeyPatch
) -> None:
    plmonkeypatch.setenv("POLARS_JOIN_RUNTIME_FILTER_MIN_PROBE_ROWS", "0")
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "k", LongType()))
    )
    for start in (0, 100, 200):
        tbl.append(pa.table({"k": range(start, start + 100)}))
    scan = f"read_iceberg('{tbl.metadata_location}')"
    sql = f"SELECT a.k FROM {scan} a JOIN {scan} b ON a.k = b.k + 1 WHERE b.k = 150"
    assert query(sql).rows() == [(151,)]
    plan = "\n".join(query(f"EXPLAIN {sql}").to_series())
    assert "dynamic_predicate()" in plan


def test_cli_read_iceberg_errors(tmp_path: Path) -> None:
    tbl, _ = new_iceberg_table(
        tmp_path, schema=IcebergSchema(NestedField(1, "k", LongType()))
    )
    location = tbl.metadata_location
    missing = location.replace(".metadata.json", "-missing.metadata.json")

    def set_invalid_mapping(metadata: Any) -> None:
        metadata["properties"]["schema.name-mapping.default"] = "{"

    def make_view(metadata: Any) -> None:
        schemas = [metadata["schemas"][0] | {"schema-id": 1}]
        metadata.clear()
        metadata |= {"view-uuid": str(uuid.uuid4()), "format-version": 1}
        metadata |= {"location": tbl.location(), "schemas": schemas, "properties": {}}
        metadata |= {"current-version-id": 1, "versions": [], "version-log": []}

    invalid_mapping = edit_metadata(tbl, set_invalid_mapping)
    view = edit_metadata(tbl, make_view)
    orc = _append_hand_built_data_file(
        tbl, pa.table({"k": [1]}), file_format=FileFormat.ORC
    )

    for args, messages in {
        f"'{missing}'": ["IOError", "not found", path_of(missing).name],
        f"'{tbl.location()}'": ["IOError", "hint: give the path of a table metadata"],
        f"'{location}', snapshot_id => 1": ["snapshot ID not found: 1"],
        f"'{location}', to_snapshot_id_inclusive => 1": [
            "'to_snapshot_id_inclusive' is not supported in SQL"
        ],
        f"'{orc.metadata_location}'": ["InvalidOperationError", "ORC"],
        f"'{invalid_mapping}'": ["schema.name-mapping.default"],
        f"'{view}'": ["InvalidOperationError", "an Iceberg view, not of a table"],
    }.items():
        result = run_cli(f"SELECT * FROM read_iceberg({args})")
        assert (result.returncode, result.stdout) == (1, b"")
        for message in messages:
            assert message in result.stderr.decode()


def test_cli_read_iceberg_s3(
    s3: CountingS3,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Moto does not decode the checksums that PyArrow adds to uploads.
    monkeypatch.setenv("AWS_REQUEST_CHECKSUM_CALCULATION", "when_required")
    catalog = SqlCatalog(
        "default",
        uri=f"sqlite:///{tmp_path / 'catalog.sqlite'}",
        warehouse="s3://bucket/warehouse",
        **{
            "s3.endpoint": s3.endpoint,
            "s3.access-key-id": ACCESS_KEY,
            "s3.secret-access-key": SECRET_KEY,
            "s3.region": REGION,
        },
    )
    catalog.create_namespace("ns")
    tbl = catalog.create_table("ns.t", IcebergSchema(NestedField(1, "k", LongType())))
    tbl.append(pa.table({"k": [1, 2]}))
    assert tbl.metadata_location.startswith("s3://bucket/")
    monkeypatch.setenv("AWS_ENDPOINT_URL", s3.endpoint)
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", ACCESS_KEY)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", SECRET_KEY)
    monkeypatch.setenv("AWS_REGION", REGION)
    # A name without a UUID: the file is not cached.
    key = tbl.metadata_location.removeprefix("s3://bucket/")
    s3.client.copy_object(
        Bucket="bucket", Key="v1.metadata.json", CopySource=f"bucket/{key}"
    )
    s3.log.clear()
    out = query("SELECT * FROM read_iceberg('s3://bucket/v1.metadata.json')")
    assert out.rows() == [(1,), (2,)]
    gets = [path for method, path, _ in s3.log if method == "GET"]
    assert gets.count("bucket/v1.metadata.json") == 1


def test_cli_attach(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("POLARS_CLOUD_RETRY_INIT_BACKOFF_MS", "1")
    with rest_server(tmp_path / "rest") as server:
        server.create(["ns", "t"], pa.table({"k": [1, 2]}))
        # The first two calls of a run fail once.
        server.on_request = lambda uri: (
            error(503, "Busy") if server.log.count(uri) == 1 else None
        )
        attach = attach_sql(server.uri)
        out = query(
            f"{attach}; USE c.ns; SELECT count(*) FROM t JOIN c.ns.t AS b USING (k)"
        )
        assert out.item() == 2
        config, t = "config?warehouse=w", "namespaces/ns/tables/t"
        assert server.take_log() == [config, config, t, t]
        sql = f"{attach}; COPY (SELECT k FROM c.ns.t) TO STDOUT (FORMAT csv)"
        result = subprocess.run([*CLI, "-c", sql], capture_output=True, check=True)
        assert result.stdout.split() == [b"k", b"1", b"2"]
        # Without a retry that helps, the last answer is the error.
        server.on_request = lambda uri: error(500, "Broken")
        server.take_log()
        result = run_cli(f"{attach}; SELECT * FROM c.ns.t")
        assert b"(status 500 Broken of " in result.stderr
        assert server.take_log() == [config] * 6
        monkeypatch.setenv("POLARS_CLOUD_RETRY_BASE_MULTIPLIER", "-1")
        monkeypatch.setenv("POLARS_CLOUD_RETRY_MAX_BACKOFF_MS", "1")
        # The body is cut off.
        server.on_request = lambda uri: (500, {"Content-Length": "9"}, "")
        result = run_cli(f"{attach}; SELECT * FROM c.ns.t")
        assert b"(status 500 of " in result.stderr
        assert server.take_log() == [config] * 6
        # The wait before a retry is part of the time for all of them.
        monkeypatch.setenv("POLARS_CLOUD_RETRY_INIT_BACKOFF_MS", "2000")
        monkeypatch.setenv("POLARS_CLOUD_RETRY_TIMEOUT_MS", "1000")
        run_cli(f"{attach}; SELECT * FROM c.ns.t")
        assert server.take_log() == [config]


@pytest.mark.parametrize(
    "args",
    [
        ["-c", "ATTACH 'w' AS c (TYPE iceberg, URI 'http://h', TOKEN 's3cr3t')"],
        ["-c", "SELECT nope; ATTACH 'w' AS c (TYPE iceberg, TOKEN 's3cr3t')"],
        ["-c", "SELECT nope; ATTACH 'w' AS c (TYPE iceberg, URI 'https://u:s3cr3t@h')"],
        ["-c", "ATTACHX 'w' AS c (TYPE iceberg, TOKEN 's3cr3t')"],
        ["-c", "ATTACH 'w' AS c (TYPE iceberg, TOKEN 's3cr3t)"],
        ["-c", "ATTACH 'w' AS c (TYPE iceberg, TOKEN\n's3cr3t' oops)"],
        ["ATTACH 'w' AS c (TYPE iceberg, TOKEN 's3cr3t')"],
        ["-f", "ATTACH 'w' AS c (TYPE iceberg, TOKEN 's3cr3t')"],
    ],
)
def test_cli_shows_no_secrets(args: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("POLARS_ICEBERG_REST_ALLOW_HTTP", raising=False)
    result = subprocess.run([*CLI, *args], capture_output=True, check=False)
    assert result.returncode != 0
    assert SECRET.encode() not in result.stdout + result.stderr


@pytest.fixture(autouse=True)
def catalogs_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # Not the file and the variables of this user.
    for name in list(os.environ):
        if name.startswith("POLARS_ICEBERG_REST_"):
            monkeypatch.delenv(name)
    path = tmp_path / "catalogs.toml"
    monkeypatch.setenv("POLARS_CATALOGS_FILE", str(path))
    return path


def test_cli_attach_of_catalogs_file(
    tmp_path: Path, catalogs_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with rest_server(tmp_path / "rest") as server:
        server.create(["ns", "t"], pa.table({"k": [1]}))
        monkeypatch.setenv("POLARS_TEST_TOKEN", SECRET)
        entry = (
            f'[prod]\nuri = "{server.uri}"\ntoken = {{ env = "POLARS_TEST_TOKEN" }}\n'
        )
        catalogs_file.write_text(entry)
        sql = "ATTACH 'w' AS c (TYPE iceberg, CATALOG 'prod'); SELECT * FROM c.ns.t"
        assert query(sql).item() == 1
        assert server.logins == [f"Bearer {SECRET}"] * 2
        catalogs_file.write_text(f'{entry}x = "{SECRET}')
        result = run_cli(sql)
        assert b"is not valid TOML (line 4" in result.stderr
        assert SECRET.encode() not in result.stdout + result.stderr


def test_cli_attach_with_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with rest_server(tmp_path / "rest") as server:
        server.create(["ns", "t"], pa.table({"k": [1]}))
        monkeypatch.setenv("POLARS_ICEBERG_REST_URI", server.uri)
        monkeypatch.setenv("POLARS_ICEBERG_REST_TOKEN", SECRET)
        monkeypatch.setenv("POLARS_VERBOSE_SENSITIVE", "1")
        sql = "ATTACH 'w' AS c (TYPE iceberg, CATALOG 'default'); SELECT * FROM c.ns.t"
        assert query(sql).item() == 1
        assert server.logins == [f"Bearer {SECRET}"] * 2
        # The message of the server quotes the token.
        server.on_request = lambda _: error(401, "Expired")
        result = run_cli(sql)
        assert b"see https://h/?sig=<token>" in result.stderr
        assert SECRET.encode() not in result.stdout + result.stderr


def test_cli_shows_a_column_called_token() -> None:
    result = run_cli("SELECT token FROM (SELECT 1 AS a) AS t WHERE token = 'a'")
    assert b"WHERE token = 'a'" in result.stderr


def test_cli_attached_tables_on_s3(
    s3: CountingS3,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import polars_iceberg

    # Attached catalogs have no fallback.
    assert "polars.io_plugin.iceberg.v2" in polars_iceberg._polars_io_plugin_ids
    # Moto does not decode the checksums that PyArrow adds to uploads.
    monkeypatch.setenv("AWS_REQUEST_CHECKSUM_CALCULATION", "when_required")
    for name, value in [
        ("AWS_ENDPOINT_URL", s3.endpoint),
        ("AWS_ACCESS_KEY_ID", ACCESS_KEY),
        ("AWS_SECRET_ACCESS_KEY", SECRET_KEY),
        ("AWS_REGION", REGION),
    ]:
        monkeypatch.setenv(name, value)
    storage = {
        "s3.endpoint": s3.endpoint,
        "s3.access-key-id": ACCESS_KEY,
        "s3.secret-access-key": SECRET_KEY,
        "s3.region": REGION,
    }
    keys = pa.table({"k": pa.array([1, 2, 3, 4], pa.int64())})
    with rest_server(tmp_path / "rest", "s3://bucket/rest", storage) as server:
        tables = {}
        for name in ["positions", "vectors", "equality"]:
            tbl = server.create(["ns", name], keys)
            before = tbl.current_snapshot()
            assert tbl.metadata_location.startswith("s3://bucket/")
            if name == "equality":
                deleted = pa.table({"k": pa.array([1, 4], pa.int64())})
                tbl = _add_equality_deletes(tbl, deleted, [1])
            else:
                (task,) = tbl.scan().plan_files()
                tbl = _add_position_deletes(
                    tbl,
                    {task.file.file_path: [0, 3]},
                    deletion_vectors=name == "vectors",
                )
            tables[name] = (tbl, before)

        attach = attach_sql(server.uri)
        ctx = pl.SQLContext()
        ctx.execute(attach)
        then = datetime.fromtimestamp(
            tables["positions"][1].timestamp_ms / 1000, tz=UTC
        ).isoformat()
        queries = {f"SELECT k FROM c.ns.{name}": [2, 3] for name in tables} | {
            f"SELECT k FROM c.ns.{name} FOR VERSION AS OF {before.snapshot_id}": [
                1,
                2,
                3,
                4,
            ]
            for name, (_, before) in tables.items()
        }
        queries[f"SELECT k FROM c.ns.positions FOR TIMESTAMP AS OF '{then}'"] = [
            1,
            2,
            3,
            4,
        ]
        for sql, expect in queries.items():
            out = query(f"{attach}; {sql}")
            assert sorted(out["k"].to_list()) == expect, sql
            python = ctx.execute(sql, eager=True)
            assert_frame_equal(out, python, check_row_order=False)
        for name in ["snapshots", "history", "refs", "metadata_log_entries"]:
            sql = f'SELECT * FROM c.ns."vectors${name}"'
            out = query(f"{attach}; {sql}")
            assert out.height > 0
            assert_frame_equal(out, ctx.execute(sql, eager=True))
