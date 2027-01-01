"""Merge-on-read commits of Iceberg v2 tables (`write.*.mode`)."""

from __future__ import annotations

import contextlib
import copy
import functools
import itertools
import random
import struct
import time
import uuid
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Literal

from polars._utils.logging import eprint

if TYPE_CHECKING:
    from collections.abc import Callable, Collection

    import pyiceberg.table
    from pyiceberg.manifest import DataFile, ManifestFile
    from pyiceberg.table import CommitTableResponse
    from pyiceberg.table.metadata import TableMetadata
    from pyiceberg.table.snapshots import Snapshot, Summary
    from pyiceberg.table.update import TableRequirement, TableUpdate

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


def merge_on_read(table: pyiceberg.table.Table, statement: Statement) -> bool:
    """Whether `statement` writes position delete files to `table`.

    The table's mode property decides. v1 tables have no delete files, so the answer is
    always no. It is an error if the mode is unknown. Merge-on-read is also an error for
    v3 tables, and for tables with a `?` or `#` in the path of their metadata files.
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
    if table.format_version > 2:
        msg = (
            f"'{prop}=merge-on-read' of Iceberg v{table.format_version} table "
            f"'{'.'.join(table.name())}' is not supported: it needs deletion vectors"
        )
        raise NotImplementedError(msg)
    _check_metadata_path(table)
    return True


def serializable(metadata: TableMetadata, statement: Statement) -> bool:
    """Whether the table asks for serializable isolation of `statement`, the default."""
    return metadata.properties.get(_ISOLATION_PROPERTY[statement]) != "snapshot"


def _check_metadata_path(table: pyiceberg.table.Table) -> None:
    location = table.location_provider().new_metadata_location("")
    if "?" in location or "#" in location:
        # PyArrowFileIO drops a query or fragment: all names would be one file
        msg = f"cannot write Iceberg metadata under '{location}': it has a ? or #"
        raise ValueError(msg)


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


def commit_row_delta(
    table: pyiceberg.table.Table,
    replace: _ReplaceFiles,
    snapshot_properties: dict[str, str],
    branch: str,
    sink_uuid: str,
    *,
    check: Callable[[TableMetadata], None],
    on_landed: Callable[[], None],
    verbose: bool,
) -> None:
    """Commit a snapshot on `branch` that adds `replace`'s delete and data files.

    Uses only the catalog's `commit_table`, and retries as PyIceberg's transactions
    do. `table` gets the committed state. Metadata files of attempts that did not
    land are removed once that is certain. `on_landed` is called as soon as the
    commit is known to have landed.
    """
    from pyiceberg.exceptions import (
        CommitFailedException,
        CommitStateUnknownException,
    )

    from polars.io.iceberg._sink import _AlreadyCommitted, _rejected, _SinkCatalog

    assert not replace.data_files
    snapshot_id = table.metadata.new_snapshot_id()
    commit_uuid = uuid.uuid4()
    manifests: list[ManifestFile] | None = None
    manifest_paths: list[str] = []
    list_paths: list[str] = []
    landed = False
    try:
        sink_catalog = _SinkCatalog(table.catalog, sink_uuid, verbose=verbose)
        retry = _Retry(table.metadata.properties)
        for attempt in itertools.count():
            # One view of the table for the checks and the snapshot.
            view = _view(table)
            if _check_attempt(view, replace, branch, sink_uuid, snapshot_id, check):
                landed = True
                on_landed()
                _keep_landed(table, snapshot_id, list_paths)
                return
            if manifests is None:
                manifests = _write_manifests(
                    view,
                    [*replace.mor_added_files, *replace.mor_delete_files],
                    snapshot_id,
                    commit_uuid,
                    manifest_paths,
                )
            sequence_number = view.metadata.next_sequence_number()
            list_name = f"snap-{snapshot_id}-{attempt}-{commit_uuid}.avro"
            updates, requirements = _snapshot_updates(
                view,
                replace,
                # The list writer sets their sequence numbers in place.
                copy.deepcopy(manifests),
                snapshot_id,
                list_name,
                snapshot_properties,
                branch,
                list_paths,
            )
            replace.mor_pending = True
            try:
                response = sink_catalog.commit_table(view, requirements, updates)
            except CommitFailedException:
                replace.mor_pending = False
                if not retry.wait(attempt):
                    raise
                _reload(table)
                continue
            except CommitStateUnknownException as error:
                outcome = _value_error_outcome(
                    error, table, snapshot_id, sequence_number
                )
                if outcome is None:
                    raise
                if outcome == "landed":
                    landed = True
                    on_landed()
                    _keep_landed(table, snapshot_id, list_paths)
                    return
                replace.mor_pending = False
                if not retry.wait(attempt):
                    msg = "another writer committed during the write"
                    raise CommitFailedException(msg) from error
                continue
            landed = True
            on_landed()
            _install(table, view.metadata, response, verbose=verbose)
            _keep_landed(table, snapshot_id, list_paths)
            return
    except _AlreadyCommitted as error:
        # A twin with this sink's uuid committed. None of these files landed.
        _remove_quietly(table, [*manifest_paths, *list_paths])
        _copy_table_state(error.table, table)
    except BaseException as error:
        if isinstance(error, Exception) and _rejected(error):
            replace.mor_pending = False
        if not landed and not replace.mor_pending:
            _remove_quietly(table, [*manifest_paths, *list_paths])
        raise


def _value_error_outcome(
    error: Exception,
    table: pyiceberg.table.Table,
    snapshot_id: int,
    sequence_number: int,
) -> Literal["landed", "retry"] | None:
    """The outcome of a commit a catalog failed with `ValueError`, if it is certain.

    A catalog that applies the updates itself raises `ValueError` before writing,
    e.g. when another writer took the sequence number without moving a ref. Then
    "retry", and `table` gets its current state. None if not certain.
    """
    from pyiceberg.exceptions import ValidationException

    if not isinstance(error.__cause__, ValueError):
        return None
    try:
        current = table.catalog.load_table(table.name())
    except Exception:
        return None
    metadata = current.metadata
    if metadata.snapshot_by_id(snapshot_id) is not None:
        _copy_table_state(current, table)
        return "landed"
    if metadata.format_version > 2:
        msg = "the table was upgraded to format v3 during the write"
        raise ValidationException(msg) from error
    taken = any(
        s.sequence_number == sequence_number and s.snapshot_id != snapshot_id
        for s in metadata.snapshots
    )
    if not taken:
        return None
    _copy_table_state(current, table)
    return "retry"


def _view(table: pyiceberg.table.Table) -> pyiceberg.table.Table:
    """A table object with `table`'s current state, which a refresh does not change."""
    from pyiceberg.table import Table

    return Table(
        table.name(),
        table.metadata,
        table.metadata_location,
        table.io,
        table.catalog,
        table.config,
    )


def _keep_landed(
    table: pyiceberg.table.Table, snapshot_id: int, list_paths: list[str]
) -> None:
    """Remove the manifest lists of attempts other than the one that landed."""
    snapshot = table.metadata.snapshot_by_id(snapshot_id)
    assert snapshot is not None
    _remove_quietly(table, [p for p in list_paths if p != snapshot.manifest_list])


class _Retry:
    """The retries of a refused commit, as set by the table's `commit.retry.*`."""

    def __init__(self, properties: dict[str, str]) -> None:
        from pyiceberg.table import TableProperties

        def setting(name: str, default: int) -> int:
            return max(0, int(properties.get(name, default)))

        self.retries = setting(
            TableProperties.COMMIT_NUM_RETRIES,
            TableProperties.COMMIT_NUM_RETRIES_DEFAULT,
        )
        self.min_wait_ms = setting(
            TableProperties.COMMIT_MIN_RETRY_WAIT_MS,
            TableProperties.COMMIT_MIN_RETRY_WAIT_MS_DEFAULT,
        )
        self.max_wait_ms = setting(
            TableProperties.COMMIT_MAX_RETRY_WAIT_MS,
            TableProperties.COMMIT_MAX_RETRY_WAIT_MS_DEFAULT,
        )
        self.timeout_ms = setting(
            TableProperties.COMMIT_TOTAL_RETRY_TIME_MS,
            TableProperties.COMMIT_TOTAL_RETRY_TIME_MS_DEFAULT,
        )
        self.start = time.monotonic()

    def wait(self, attempt: int) -> bool:
        """Wait before another attempt. False when none is left."""
        left_ms = self.timeout_ms - (time.monotonic() - self.start) * 1000
        if attempt >= self.retries or left_ms <= 0:
            return False
        wait = min(self.min_wait_ms * 2**attempt, self.max_wait_ms)
        time.sleep(min(wait + random.uniform(0, 0.1 * wait), left_ms) / 1000)
        return True


def _check_attempt(
    table: pyiceberg.table.Table,
    replace: _ReplaceFiles,
    branch: str,
    sink_uuid: str,
    snapshot_id: int,
    check: Callable[[TableMetadata], None],
) -> bool:
    """Raise if the commit can't go onto `table` as it is now.

    True if it already landed.
    """
    from pyiceberg.exceptions import ValidationException

    from polars.io.iceberg._sink import (
        _already_committed,
        _AlreadyCommitted,
        _check_replace_base,
    )

    metadata = table.metadata
    if metadata.snapshot_by_id(snapshot_id) is not None:
        return True
    if _already_committed(metadata, sink_uuid):
        raise _AlreadyCommitted(table)
    check(metadata)
    _check_metadata_path(table)
    if metadata.format_version > 2:
        msg = "the table was upgraded to format v3 during the write"
        raise ValidationException(msg)
    if (
        metadata.current_schema_id != replace.schema_id
        or metadata.default_spec_id != replace.spec_id
    ):
        msg = "the table schema or partition spec changed during the write"
        raise ValidationException(msg)
    _check_replace_base(table, replace, branch)
    head = metadata.snapshot_by_name(branch)
    if (
        not replace.mor_serializable
        or head is None
        or head.snapshot_id == replace.snapshot_id
    ):
        return False
    if replace.mor_reads_table:
        msg = "another writer changed the table, which the source of the MERGE reads"
        raise ValidationException(msg)
    if added := _added_matching_files(table, replace, head):
        msg = (
            "another writer added data files with rows this commit may match: "
            f"{', '.join(added)}"
        )
        raise ValidationException(msg)
    return False


def _data_manifests_since(
    table: pyiceberg.table.Table, snapshot_id: int | None, head: Snapshot
) -> list[ManifestFile]:
    """The data manifests added after `snapshot_id` up to `head`, or all of `head`."""
    from pyiceberg.exceptions import ValidationException
    from pyiceberg.manifest import ManifestContent
    from pyiceberg.table.snapshots import Operation, ancestors_of

    if snapshot_id is None:
        manifests = head.manifests(table.io)
        return [m for m in manifests if m.content == ManifestContent.DATA]
    added: list[ManifestFile] = []
    for snapshot in ancestors_of(head, table.metadata):
        if snapshot.snapshot_id == snapshot_id:
            break
        if snapshot.summary is None:
            msg = f"snapshot {snapshot.snapshot_id} has no summary"
            raise ValidationException(msg)
        if snapshot.summary.operation not in (Operation.APPEND, Operation.OVERWRITE):
            continue
        added.extend(
            manifest
            for manifest in snapshot.manifests(table.io)
            if manifest.content == ManifestContent.DATA
            and manifest.added_snapshot_id == snapshot.snapshot_id
        )
    return added


def _added_matching_files(
    table: pyiceberg.table.Table, replace: _ReplaceFiles, head: Snapshot
) -> list[str]:
    """Data files added from `replace`'s snapshot to `head` that may hold matching rows.

    Each file is judged by its statistics in the snapshot that added it, so a later
    compaction does not hide it.
    """
    from pyiceberg.expressions import AlwaysTrue
    from pyiceberg.manifest import ManifestEntryStatus
    from pyiceberg.table import ManifestGroupPlanner

    from polars.io.iceberg._delete import _pruning_filter
    from polars.io.iceberg._maintenance import (
        _double_partition_fields,
        _pyiceberg_rounds_doubles,
    )

    metadata = table.metadata
    added = _data_manifests_since(table, replace.snapshot_id, head)
    # PyIceberg misreads double partition values, so it could prune a match away.
    row_filter = _pruning_filter(table, replace.conflict_filter)
    specs = {m.partition_spec_id for m in added}
    if _pyiceberg_rounds_doubles() and _double_partition_fields(metadata, specs):
        row_filter = AlwaysTrue()
    planner = ManifestGroupPlanner(metadata, table.io, row_filter)
    return sorted(
        entry.data_file.file_path
        for entries in planner.plan_manifest_entries(added)
        for entry in entries
        if entry.status == ManifestEntryStatus.ADDED or replace.snapshot_id is None
    )


def _write_manifests(
    table: pyiceberg.table.Table,
    added: list[DataFile],
    snapshot_id: int,
    commit_uuid: uuid.UUID,
    written: list[str],
) -> list[ManifestFile]:
    """Write a manifest per kind (data or deletes) and partition spec of `added`."""
    from pyiceberg.manifest import (
        DataFileContent,
        ManifestEntry,
        ManifestEntryStatus,
        ManifestWriterV2,
    )

    metadata = table.metadata
    groups: dict[tuple[bool, int], list[DataFile]] = defaultdict(list)
    for file in added:
        groups[file.content != DataFileContent.DATA, file.spec_id].append(file)
    manifests = []
    for num, ((deletes, spec_id), files) in enumerate(sorted(groups.items())):
        writer_class = _delete_manifest_writer() if deletes else ManifestWriterV2
        path = table.location_provider().new_metadata_location(
            f"{commit_uuid}-m{num}.avro"
        )
        written.append(path)
        with writer_class(
            metadata.specs()[spec_id],
            metadata.schema(),
            table.io.new_output(path),
            snapshot_id,
            _avro_compression(metadata),
        ) as writer:
            for file in files:
                writer.add(
                    ManifestEntry.from_args(
                        status=ManifestEntryStatus.ADDED,
                        snapshot_id=snapshot_id,
                        sequence_number=None,
                        file_sequence_number=None,
                        data_file=file,
                    )
                )
        manifests.append(writer.to_manifest_file())
    return manifests


@functools.cache
def _delete_manifest_writer() -> type:
    from pyiceberg.manifest import ManifestContent, ManifestWriterV2

    # PyIceberg writes data manifests only.
    class _DeleteManifestWriter(ManifestWriterV2):  # type: ignore[misc]
        def content(self) -> ManifestContent:
            return ManifestContent.DELETES

        def new_writer(self) -> Any:
            writer = super().new_writer()
            writer.metadata = {**writer.metadata, "content": "deletes"}
            return writer

    return _DeleteManifestWriter


def _avro_compression(metadata: TableMetadata) -> Any:
    from pyiceberg.table import TableProperties

    return metadata.properties.get(
        TableProperties.WRITE_AVRO_COMPRESSION,
        TableProperties.WRITE_AVRO_COMPRESSION_DEFAULT,
    )


def _snapshot_updates(
    table: pyiceberg.table.Table,
    replace: _ReplaceFiles,
    manifests: list[ManifestFile],
    snapshot_id: int,
    list_name: str,
    snapshot_properties: dict[str, str],
    branch: str,
    written: list[str],
) -> tuple[tuple[TableUpdate, ...], tuple[TableRequirement, ...]]:
    """The updates and requirements of the snapshot on `branch`'s current head."""
    from pyiceberg.manifest import write_manifest_list
    from pyiceberg.table.refs import SnapshotRefType
    from pyiceberg.table.snapshots import Snapshot
    from pyiceberg.table.update import (
        AddSnapshotUpdate,
        AssertCurrentSchemaId,
        AssertDefaultSpecId,
        AssertTableUUID,
        SetSnapshotRefUpdate,
    )

    from polars.io.iceberg._sink import _ref_requirements

    metadata = table.metadata
    parent = metadata.snapshot_by_name(branch)
    parent_id = None if parent is None else parent.snapshot_id
    sequence_number = metadata.next_sequence_number()
    path = table.location_provider().new_metadata_location(list_name)
    written.append(path)
    with write_manifest_list(
        format_version=metadata.format_version,
        output_file=table.io.new_output(path),
        snapshot_id=snapshot_id,
        parent_snapshot_id=parent_id,
        sequence_number=sequence_number,
        avro_compression=_avro_compression(metadata),
    ) as writer:
        # Nothing is removed. Keep the parent's manifests without reading them.
        kept = [] if parent is None else parent.manifests(table.io)
        writer.add_manifests([*kept, *manifests])
    snapshot = Snapshot(  # type: ignore[call-arg]
        snapshot_id=snapshot_id,
        parent_snapshot_id=parent_id,
        manifest_list=path,
        sequence_number=sequence_number,
        summary=_summary(metadata, replace, parent, snapshot_properties),
        schema_id=metadata.current_schema_id,
    )
    # Moving the branch keeps its retention.
    ref = metadata.refs.get(branch)
    updates = (
        AddSnapshotUpdate(snapshot=snapshot),  # type: ignore[call-arg]
        SetSnapshotRefUpdate(  # type: ignore[call-arg]
            snapshot_id=snapshot_id,
            ref_name=branch,
            type=SnapshotRefType.BRANCH,
            max_ref_age_ms=None if ref is None else ref.max_ref_age_ms,
            max_snapshot_age_ms=None if ref is None else ref.max_snapshot_age_ms,
            min_snapshots_to_keep=None if ref is None else ref.min_snapshots_to_keep,
        ),
    )
    requirements = (
        AssertTableUUID(uuid=metadata.table_uuid),  # type: ignore[call-arg]
        AssertCurrentSchemaId(current_schema_id=replace.schema_id),  # type: ignore[call-arg]
        AssertDefaultSpecId(default_spec_id=replace.spec_id),  # type: ignore[call-arg]
        *_ref_requirements(metadata),
    )
    return updates, requirements


def _summary(
    metadata: TableMetadata,
    replace: _ReplaceFiles,
    parent: Snapshot | None,
    snapshot_properties: dict[str, str],
) -> Summary:
    """The summary of a snapshot adding `replace`'s files, each under its own spec."""
    from pyiceberg.table import TableProperties
    from pyiceberg.table.snapshots import (
        Operation,
        SnapshotSummaryCollector,
        Summary,
        update_snapshot_summaries,
    )

    schema, specs = metadata.schema(), metadata.specs()
    limit = int(
        metadata.properties.get(
            TableProperties.WRITE_PARTITION_SUMMARY_LIMIT,
            TableProperties.WRITE_PARTITION_SUMMARY_LIMIT_DEFAULT,
        )
    )
    collector = SnapshotSummaryCollector(partition_summary_limit=limit)
    for file in [*replace.mor_added_files, *replace.mor_delete_files]:
        collector.add_file(file, schema, specs[file.spec_id])
    # As Iceberg Java labels a row delta.
    if not replace.mor_added_files:
        operation = Operation.DELETE
    elif replace.mor_delete_files:
        operation = Operation.OVERWRITE
    else:
        operation = Operation.APPEND
    return update_snapshot_summaries(
        summary=Summary(
            operation=operation, **collector.build(), **snapshot_properties
        ),
        previous_summary=None if parent is None else parent.summary,
    )


def _reload(table: pyiceberg.table.Table) -> None:
    """Give `table` its current state, as a retry needs."""
    _copy_table_state(table.catalog.load_table(table.name()), table)


def _install(
    table: pyiceberg.table.Table,
    old: TableMetadata,
    response: CommitTableResponse,
    *,
    verbose: bool,
) -> None:
    """Give `table` the committed metadata, and drop old metadata files if asked.

    `old` is the metadata the commit was made on.
    """
    from pyiceberg.table import TableProperties
    from pyiceberg.utils.properties import property_as_bool

    if response.metadata.table_uuid != old.table_uuid:
        msg = (
            "Table UUID does not match: "
            f"current={old.table_uuid} != committed={response.metadata.table_uuid}"
        )
        raise ValueError(msg)
    table.metadata = response.metadata
    table.metadata_location = response.metadata_location
    # A failure here leaves extra files only: the commit landed.
    try:
        if property_as_bool(
            response.metadata.properties,
            TableProperties.METADATA_DELETE_AFTER_COMMIT_ENABLED,
            TableProperties.METADATA_DELETE_AFTER_COMMIT_ENABLED_DEFAULT,
        ):
            kept = {log.metadata_file for log in response.metadata.metadata_log}
            removed = [
                log.metadata_file
                for log in old.metadata_log
                if log.metadata_file not in kept
            ]
            _remove_quietly(table, removed)
    except Exception as e:
        if verbose:
            eprint(f"IcebergSinkState[commit]: old metadata kept: {e}")


def _remove_quietly(table: pyiceberg.table.Table, paths: list[str]) -> None:
    for path in paths:
        with contextlib.suppress(Exception):
            table.io.delete(path)


def _copy_table_state(src: pyiceberg.table.Table, dst: pyiceberg.table.Table) -> None:
    from polars.io.iceberg._sink import _copy_table_state

    _copy_table_state(src, dst)
