"""Merge-on-read writes of Iceberg v2 tables: position delete files (`write.*.mode`)."""

from __future__ import annotations

import functools
import importlib
import struct
from collections import defaultdict
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from collections.abc import Collection

    import pyiceberg.table
    from pyiceberg.expressions import BooleanExpression
    from pyiceberg.manifest import DataFile, ManifestFile
    from pyiceberg.table import Transaction

    from polars.io.iceberg._sink import _ReplaceFiles

Statement = Literal["delete", "update", "merge"]

# Reserved field ids of a position delete file's columns (Iceberg spec).
_FILE_PATH_FIELD_ID = 2147483546
_POS_FIELD_ID = 2147483545

_MODE_PROPERTY = {
    "delete": "write.delete.mode",
    "update": "write.update.mode",
    "merge": "write.merge.mode",
}
_ISOLATION_PROPERTY = {
    "delete": "write.delete.isolation-level",
    "update": "write.update.isolation-level",
    "merge": "write.merge.isolation-level",
}

# The PyIceberg releases the private producer below is tested with.
_TESTED_PYICEBERG = "0.12."


def merge_on_read(table: pyiceberg.table.Table, statement: Statement) -> bool:
    """Whether `statement` writes position delete files to `table`.

    Read from the table's mode property. v1 tables have no delete files. Raises if the
    property holds an unknown mode, or asks for merge-on-read and PyIceberg can't commit
    it.
    """
    prop = _MODE_PROPERTY[statement]
    properties = table.metadata.properties
    mode = properties.get(prop, "copy-on-write").lower()
    _check_value(table, prop, mode, ("copy-on-write", "merge-on-read"))
    if mode == "copy-on-write" or table.format_version < 2:
        return False
    # case-sensitive, as PyIceberg reads it for the commits of whole files
    isolation = _ISOLATION_PROPERTY[statement]
    level = properties.get(isolation, "serializable")
    _check_value(table, isolation, level, ("serializable", "snapshot"))
    _check_pyiceberg(table, prop)
    return True


def _check_value(
    table: pyiceberg.table.Table, prop: str, value: str, valid: tuple[str, ...]
) -> None:
    if value not in valid:
        expected = " or ".join(f"'{v}'" for v in valid)
        msg = (
            f"unknown value '{value}' of table property '{prop}' of Iceberg table "
            f"'{'.'.join(table.name())}': expected {expected}"
        )
        raise ValueError(msg)


def _check_pyiceberg(table: pyiceberg.table.Table, prop: str) -> None:
    """Raise unless this PyIceberg has the private API the commit is written for."""
    import pyiceberg

    version = pyiceberg.__version__
    tested = version.startswith(_TESTED_PYICEBERG)
    missing = _missing_pyiceberg_names() if tested else ()
    if tested and not missing:
        return
    found = f"PyIceberg {version}" + (
        f" (missing {', '.join(missing)})" if missing else ""
    )
    msg = (
        f"'{prop}=merge-on-read' of Iceberg table '{'.'.join(table.name())}' is not "
        f"supported with {found}: Polars writes position deletes with PyIceberg "
        f"{_TESTED_PYICEBERG}x. Set '{prop}' to 'copy-on-write' to rewrite data files "
        "instead."
    )
    raise NotImplementedError(msg)


@functools.cache
def _missing_pyiceberg_names() -> tuple[str, ...]:
    """The private PyIceberg names `_row_delta_class` relies on that are missing."""
    modules = {}
    for name in ["manifest", "table.update.snapshot", "table.update.validate"]:
        try:
            modules[name] = importlib.import_module(f"pyiceberg.{name}")
        except ImportError:
            return (f"pyiceberg.{name}",)
    manifest = modules["manifest"]
    snapshot = modules["table.update.snapshot"]
    probes = [
        (snapshot, "_OverwriteFiles"),
        (snapshot, "CommitWindow"),
        (manifest, "ManifestWriterV2"),
        (manifest, "DataFile"),
        (modules["table.update.validate"], "_validate_added_data_files"),
    ]
    missing = [name for module, name in probes if not hasattr(module, name)]
    if missing:
        return tuple(missing)
    producer = snapshot._OverwriteFiles
    writer = manifest.ManifestWriterV2
    members = [
        (producer, "_manifests"),
        (producer, "_summary"),
        (producer, "_validate_concurrency"),
        (producer, "new_manifest_output"),
        (writer, "_meta"),
        (writer, "content"),
        (manifest.DataFile, "from_args"),
        (snapshot.CommitWindow, "resolve"),
    ]
    return tuple(
        f"{cls.__name__}.{name}" for cls, name in members if not hasattr(cls, name)
    )


def check_specs(
    table: pyiceberg.table.Table, spec_ids: Collection[int], operation: str
) -> None:
    """Raise if delete manifests of these specs would not hold the right partitions."""
    from polars.io.iceberg._maintenance import _rounded_doubles_error, _source_type

    name = ".".join(table.name())
    if rounded := _rounded_doubles_error(table.metadata, name, operation, spec_ids):
        raise NotImplementedError(rounded)
    schema, specs = table.schema(), table.specs()
    for spec_id in spec_ids:
        for field in specs[spec_id].fields:
            # PyIceberg writes manifests with the current schema
            if _source_type(schema, field.source_id) is None:
                msg = (
                    f"{operation} of Iceberg table '{name}' is not supported: the "
                    f"source column of partition field '{field.name}' of spec "
                    f"{spec_id} was dropped"
                )
                raise NotImplementedError(msg)


def position_delete_file(
    data_file: DataFile, location: str, count: int, first: int, last: int, size: int
) -> DataFile:
    """The entry of the delete file at `location`, of `count` positions of `data_file`.

    `first` and `last` are its smallest and largest position. The file applies to
    `data_file` only: its `file_path` bounds are both its path.
    """
    from pyiceberg.manifest import DataFile, DataFileContent, FileFormat

    path = data_file.file_path.encode()
    # Set here: the table's metrics settings may truncate the path.
    delete_file = DataFile.from_args(
        content=DataFileContent.POSITION_DELETES,
        file_path=location,
        file_format=FileFormat.PARQUET,
        partition=data_file.partition,
        record_count=count,
        file_size_in_bytes=size,
        value_counts={_FILE_PATH_FIELD_ID: count, _POS_FIELD_ID: count},
        null_value_counts={_FILE_PATH_FIELD_ID: 0, _POS_FIELD_ID: 0},
        lower_bounds={
            _FILE_PATH_FIELD_ID: path,
            _POS_FIELD_ID: struct.pack("<q", first),
        },
        upper_bounds={
            _FILE_PATH_FIELD_ID: path,
            _POS_FIELD_ID: struct.pack("<q", last),
        },
        sort_order_id=None,
        equality_ids=None,
        key_metadata=None,
    )
    # `from_args` drops `spec_id`, which is not a field of the struct
    delete_file.spec_id = data_file.spec_id
    return delete_file


def stage_row_delta(
    tx: Transaction,
    replace: _ReplaceFiles,
    snapshot_properties: dict[str, str],
    branch: str,
) -> None:
    """Stage a snapshot on `branch` adding `replace`'s delete files."""
    from pyiceberg.table.snapshots import Operation

    from polars.io.iceberg._sink import _validate_from

    assert not replace.data_files
    producer = _row_delta_class()(
        # as Iceberg Java's row delta that adds no data files
        operation=Operation.DELETE,
        transaction=tx,
        io=tx._table.io,
        branch=branch,
        snapshot_properties=snapshot_properties,
    )
    producer._delete_files = list(replace.delete_files)
    producer._conflict_filter = replace.conflict_filter
    producer._isolation_property = _ISOLATION_PROPERTY[replace.isolation]
    with producer:
        _validate_from(producer, tx.table_metadata, replace.snapshot_id, branch)


@functools.cache
def _row_delta_class() -> type:
    from pyiceberg.manifest import (
        ManifestContent,
        ManifestEntry,
        ManifestEntryStatus,
        ManifestWriterV2,
    )
    from pyiceberg.table import TableProperties
    from pyiceberg.table.snapshots import (
        IsolationLevel,
        SnapshotSummaryCollector,
        Summary,
        update_snapshot_summaries,
    )
    from pyiceberg.table.update.snapshot import _OverwriteFiles
    from pyiceberg.table.update.validate import _validate_added_data_files
    from pyiceberg.typedef import EMPTY_DICT

    # private in PyIceberg 0.12, which writes data manifests only
    class _DeleteManifestWriter(ManifestWriterV2):  # type: ignore[misc]
        def content(self) -> ManifestContent:
            return ManifestContent.DELETES

        @property
        def _meta(self) -> dict[str, str]:
            return {**super()._meta, "content": "deletes"}

    # Removes no data file, so every manifest of the parent is kept as it is.
    class _RowDelta(_OverwriteFiles):  # type: ignore[misc]
        _delete_files: list[DataFile]
        _conflict_filter: BooleanExpression
        _isolation_property: str

        def _existing_manifests(self) -> list[ManifestFile]:
            # Nothing is removed. Keep the branch's manifests without reading them,
            # as PyIceberg's fast append does.
            snapshot = self._transaction.table_metadata.snapshot_by_name(
                name=self._target_branch
            )
            return [] if snapshot is None else snapshot.manifests(io=self._io)

        def _deleted_entries(self) -> list[ManifestEntry]:
            return []

        def _manifests(self) -> list[ManifestFile]:
            assert not self._deleted_data_files
            manifests: list[ManifestFile] = super()._manifests()
            by_spec: dict[int, list[DataFile]] = defaultdict(list)
            for delete_file in self._delete_files:
                by_spec[delete_file.spec_id].append(delete_file)
            for spec_id, files in sorted(by_spec.items()):
                with _DeleteManifestWriter(
                    self.spec(spec_id),
                    self.schema(),
                    self.new_manifest_output(),
                    self._snapshot_id,
                    self._compression,
                ) as writer:
                    for delete_file in files:
                        writer.add(
                            ManifestEntry.from_args(
                                status=ManifestEntryStatus.ADDED,
                                snapshot_id=self._snapshot_id,
                                sequence_number=None,
                                file_sequence_number=None,
                                data_file=delete_file,
                            )
                        )
                manifests.append(writer.to_manifest_file())
            return manifests

        def _summary(self, snapshot_properties: dict[str, str] = EMPTY_DICT) -> Summary:
            # As PyIceberg's summary, with each delete file under its own spec.
            assert not self._added_data_files
            metadata = self._transaction.table_metadata
            schema, specs = metadata.schema(), metadata.specs()
            limit = int(
                metadata.properties.get(
                    TableProperties.WRITE_PARTITION_SUMMARY_LIMIT,
                    TableProperties.WRITE_PARTITION_SUMMARY_LIMIT_DEFAULT,
                )
            )
            collector = SnapshotSummaryCollector(partition_summary_limit=limit)
            for delete_file in self._delete_files:
                collector.add_file(delete_file, schema, specs[delete_file.spec_id])
            parent = (
                None
                if self._parent_snapshot_id is None
                else metadata.snapshot_by_id(self._parent_snapshot_id)
            )
            return update_snapshot_summaries(
                summary=Summary(
                    operation=self._operation,
                    **collector.build(),
                    **snapshot_properties,
                ),
                previous_summary=None if parent is None else parent.summary,
            )

        def _validate_concurrency(self) -> None:
            # `_check_replace_base` checks the referenced files and their deletes.
            # This adds the check of serializable isolation.
            window = self._commit_window
            if window is None or window.is_empty() or window.head is None:
                return
            table = self._transaction._table
            level = table.metadata.properties.get(
                self._isolation_property, TableProperties.WRITE_ISOLATION_LEVEL_DEFAULT
            )
            if IsolationLevel(level.lower()) == IsolationLevel.SERIALIZABLE:
                # Same arguments as PyIceberg's own call.
                _validate_added_data_files(
                    table, window.head, self._conflict_filter, window.base
                )

    return _RowDelta
