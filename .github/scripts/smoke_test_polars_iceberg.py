"""
Smoke test of the installed `polars_iceberg` plugin with the installed Polars.

Run with released Polars versions against a plugin wheel before it is published: the
plugin ID they share must be negotiated, and scans must return PyIceberg's rows. Tables
with equality deletes or position delete files of several data files are planned by the
plugin only with `iceberg.v2`.
"""

from __future__ import annotations

import os
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any

import polars_iceberg
import pyarrow as pa
import pyarrow.parquet as pq
from pyiceberg.catalog.sql import SqlCatalog
from pyiceberg.io.pyarrow import schema_to_pyarrow
from pyiceberg.manifest import (
    DataFile,
    DataFileContent,
    FileFormat,
    ManifestContent,
    ManifestEntry,
    ManifestEntryStatus,
    ManifestWriterV2,
    write_manifest_list,
)
from pyiceberg.schema import Schema
from pyiceberg.table.refs import SnapshotRefType
from pyiceberg.table.snapshots import Operation, Snapshot, Summary
from pyiceberg.table.update import AddSnapshotUpdate, SetSnapshotRefUpdate
from pyiceberg.typedef import Record
from pyiceberg.types import LongType, NestedField, StringType

import polars as pl
import polars._plr as plr

ID_PREFIX = "polars.io_plugin.iceberg.v"
FILE_PATH_FIELD_ID = 2147483546
POS_FIELD_ID = 2147483545
# The plugin IDs of each plugin release from the given version on, newest first.
PROMISED_IDS = [
    ((0, 2), {f"{ID_PREFIX}1", f"{ID_PREFIX}2"}),
    ((0, 1), {f"{ID_PREFIX}1"}),
]


class _DeleteManifestWriter(ManifestWriterV2):  # type: ignore[misc]
    def content(self) -> ManifestContent:
        return ManifestContent.DELETES

    @property
    def _meta(self) -> dict[str, str]:
        return {**super()._meta, "content": "deletes"}


def _add_delete_file(tbl: Any, content: DataFileContent, rows: pa.Table) -> Any:
    """Commit a snapshot adding one position or equality delete file."""
    snapshot_id = uuid.uuid4().int >> 65
    parent = tbl.current_snapshot()
    sequence_number = tbl.metadata.last_sequence_number + 1
    path = f"{tbl.location()}/data/delete-{uuid.uuid4()}.parquet"
    pq.write_table(rows, path.removeprefix("file://"))
    extra: dict[str, Any] = {}
    if content == DataFileContent.EQUALITY_DELETES:
        extra["equality_ids"] = [1]
    else:
        paths = sorted(rows["file_path"].to_pylist())
        extra["lower_bounds"] = {FILE_PATH_FIELD_ID: paths[0].encode()}
        extra["upper_bounds"] = {FILE_PATH_FIELD_ID: paths[-1].encode()}
    delete_file = DataFile.from_args(
        content=content,
        file_path=path,
        file_format=FileFormat.PARQUET,
        partition=Record(),
        record_count=rows.num_rows,
        file_size_in_bytes=Path(path.removeprefix("file://")).stat().st_size,
        **extra,
    )
    delete_file.spec_id = tbl.spec().spec_id
    manifest_path = f"{tbl.location()}/metadata/{uuid.uuid4()}-m.avro"
    with _DeleteManifestWriter(
        spec=tbl.spec(),
        schema=tbl.schema(),
        output_file=tbl.io.new_output(manifest_path),
        snapshot_id=snapshot_id,
        avro_compression="deflate",
    ) as writer:
        writer.add_entry(
            ManifestEntry.from_args(
                status=ManifestEntryStatus.ADDED,
                snapshot_id=snapshot_id,
                data_file=delete_file,
            )
        )
    list_path = f"{tbl.location()}/metadata/snap-{snapshot_id}-{uuid.uuid4()}.avro"
    with write_manifest_list(
        format_version=2,
        output_file=tbl.io.new_output(list_path),
        snapshot_id=snapshot_id,
        parent_snapshot_id=parent.snapshot_id,
        sequence_number=sequence_number,
        avro_compression="deflate",
    ) as list_writer:
        list_writer.add_manifests(
            [writer.to_manifest_file(), *parent.manifests(tbl.io)]
        )
    snapshot = Snapshot.model_validate(
        {
            "snapshot-id": snapshot_id,
            "parent-snapshot-id": parent.snapshot_id,
            "sequence-number": sequence_number,
            "manifest-list": list_path,
            "summary": Summary(Operation.DELETE),
            "schema-id": tbl.schema().schema_id,
        }
    )
    ref = SetSnapshotRefUpdate.model_validate(
        {"ref-name": "main", "type": SnapshotRefType.BRANCH, "snapshot-id": snapshot_id}
    )
    tbl.catalog.commit_table(
        tbl, requirements=(), updates=(AddSnapshotUpdate(snapshot=snapshot), ref)
    )
    return tbl.catalog.load_table(tbl.name())


def _rows(df: pl.DataFrame) -> list[tuple[Any, ...]]:
    return sorted(df.rows(), key=repr)


def _refusal(tbl: Any) -> str:
    try:
        pl.scan_iceberg(tbl).collect()
    except NotImplementedError as e:
        return str(e)
    return ""


def _promised_ids(version: str) -> set[str]:
    """The plugin IDs that plugin release `version` provides."""
    major, minor = (int(part) for part in version.split(".")[:2])
    return next(ids for v, ids in PROMISED_IDS if (major, minor) >= v)


def main() -> None:
    """Check scans of tables without deletes, with position and equality deletes."""
    promised = _promised_ids(polars_iceberg.__version__)
    missing = promised - set(polars_iceberg._polars_io_plugin_ids)
    assert not missing, f"polars_iceberg {polars_iceberg.__version__} lacks {missing}"
    ids = [i for i in plr._IO_PLUGIN_IDS if i in polars_iceberg._polars_io_plugin_ids]
    negotiated = max(ids, key=lambda i: int(i.removeprefix(ID_PREFIX)))
    if pl.__version__ == "2.1.0":
        # The first release with the plugin.
        v1_only = [f"{ID_PREFIX}1"]
        assert v1_only == plr._IO_PLUGIN_IDS, plr._IO_PLUGIN_IDS
    # The IDs Polars asks the plugin for.
    requested = []
    capsule = polars_iceberg._capsule

    def _capsule(id: str) -> Any:
        requested.append(id)
        return capsule(id)

    polars_iceberg._capsule = _capsule
    print(
        f"polars {pl.__version__} ({plr._IO_PLUGIN_IDS}), polars_iceberg "
        f"{polars_iceberg.__version__} ({polars_iceberg._polars_io_plugin_ids}): "
        f"{negotiated}"
    )
    os.environ["POLARS_ICEBERG_PLANNER"] = "plugin"

    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp,
        SqlCatalog(
            "default",
            uri=f"sqlite:///{Path(tmp, 'catalog.db')}",
            warehouse=f"file://{tmp}",
        ) as catalog,
    ):
        catalog.create_namespace("ns")
        schema = Schema(
            NestedField(1, "k", LongType()), NestedField(2, "v", StringType())
        )
        arrow_schema = schema_to_pyarrow(schema)

        def new_table(name: str) -> Any:
            tbl = catalog.create_table(("ns", name), schema)
            rows = pa.table({"k": [1, 2, 3], "v": ["a", "b", "c"]})
            tbl.append(rows.cast(arrow_schema))
            return tbl

        plain = new_table("plain")
        assert _rows(pl.scan_iceberg(plain).collect()) == _rows(
            pl.DataFrame(plain.scan().to_arrow())
        )
        assert set(requested) == {negotiated}, requested

        position = new_table("position")
        data_file = next(iter(position.scan().plan_files())).file.file_path
        position_schema = pa.schema(
            [
                pa.field(
                    "file_path",
                    pa.string(),
                    nullable=False,
                    metadata={"PARQUET:field_id": str(FILE_PATH_FIELD_ID)},
                ),
                pa.field(
                    "pos",
                    pa.int64(),
                    nullable=False,
                    metadata={"PARQUET:field_id": str(POS_FIELD_ID)},
                ),
            ]
        )
        position = _add_delete_file(
            position,
            DataFileContent.POSITION_DELETES,
            pa.table({"file_path": [data_file], "pos": [1]}, schema=position_schema),
        )
        expect = _rows(pl.DataFrame(position.scan().to_arrow()))
        assert expect == [(1, "a"), (3, "c")], expect
        assert _rows(pl.scan_iceberg(position).collect()) == expect

        v2 = int(negotiated.removeprefix(ID_PREFIX)) >= 2

        # One position delete file of two data files.
        shared = new_table("shared")
        shared.append(pa.table({"k": [4, 5], "v": ["d", "e"]}).cast(arrow_schema))
        data_files = sorted(t.file.file_path for t in shared.scan().plan_files())
        shared = _add_delete_file(
            shared,
            DataFileContent.POSITION_DELETES,
            pa.table({"file_path": data_files, "pos": [0, 0]}, schema=position_schema),
        )
        expect = _rows(pl.DataFrame(shared.scan().to_arrow()))
        assert expect == [(2, "b"), (3, "c"), (5, "e")], expect
        if v2:
            assert _rows(pl.scan_iceberg(shared).collect()) == expect
        else:
            refused = _refusal(shared)
            assert "not limited to one data file" in refused, (
                f"{negotiated}: {refused!r}"
            )

        equality = new_table("equality")
        keys = pa.table({"k": [2]}).cast(schema_to_pyarrow(schema.select("k")))
        equality = _add_delete_file(equality, DataFileContent.EQUALITY_DELETES, keys)
        if v2:
            assert _rows(pl.scan_iceberg(equality).collect()) == [(1, "a"), (3, "c")]
        else:
            refused = _refusal(equality)
            assert "equality delete" in refused, f"{negotiated}: {refused!r}"
    print("ok")


if __name__ == "__main__":
    sys.exit(main())
