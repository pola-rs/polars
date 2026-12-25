"""Scan planning with equality delete files, which PyIceberg's plan_files() refuses."""

from __future__ import annotations

import bisect
import functools
import math
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Sequence

    import pyiceberg.table
    from pyiceberg.manifest import DataFile, ManifestFile
    from pyiceberg.partitioning import PartitionSpec
    from pyiceberg.table import FileScanTask


@dataclass(frozen=True)
class EqualityDelete:
    """An equality delete file with its data sequence number and scope."""

    file: DataFile
    data_sequence_number: int
    # `None` for a delete of every partition, else `(spec ID, partition key)`.
    scope: Any


class _EqualityIndex:
    """The equality delete files of a scan, per scope by data sequence number."""

    def __init__(self, by_scope: dict[Any, dict[str, EqualityDelete]]) -> None:
        self.deletes = {
            scope: sorted(deletes.values(), key=lambda d: d.data_sequence_number)
            for scope, deletes in by_scope.items()
        }
        self.sequence_numbers = {
            scope: [d.data_sequence_number for d in deletes]
            for scope, deletes in self.deletes.items()
        }

    def start(self, scope: Any, sequence_number: int) -> int | None:
        """The first delete of `scope` newer than `sequence_number`, if any."""
        if scope not in self.deletes:
            return None
        start = bisect.bisect_right(self.sequence_numbers[scope], sequence_number)
        return start if start < len(self.deletes[scope]) else None


@dataclass(frozen=True)
class _TaskEqualityDeletes:
    data_sequence_number: int
    index: _EqualityIndex
    # `(scope, start)`: the deletes of `scope` from `start` apply.
    starts: tuple[tuple[Any, int], ...]


_EQUALITY_DELETES_ATTR = "_polars_equality_deletes"


def equality_delete_count(task: FileScanTask) -> int:
    """The number of equality delete files that apply to the task's data file."""
    refs: _TaskEqualityDeletes | None = getattr(task, _EQUALITY_DELETES_ATTR, None)
    if refs is None:
        return 0
    return sum(len(refs.index.deletes[scope]) - start for scope, start in refs.starts)


@dataclass
class EqualityGroup:
    """Equality delete files with the same equality field IDs and scope."""

    equality_ids: tuple[int, ...]
    # Delete file path (normalized) -> data sequence number.
    files: dict[str, int]


def group_equality_deletes(
    tasks: Sequence[FileScanTask],
) -> tuple[list[EqualityGroup], dict[int, tuple[int, list[int]]]]:
    """
    The equality delete groups of `tasks`, and per task its sequence number and groups.

    Only deletes that apply to a task are checked and grouped, each once.
    """
    from pyiceberg.manifest import FileFormat

    from polars.io.iceberg._utils import _normalize_windows_iceberg_file_uri

    planned = [
        (i, refs)
        for i, task in enumerate(tasks)
        if (refs := getattr(task, _EQUALITY_DELETES_ATTR, None)) is not None
    ]
    indexes = {id(refs.index): refs.index for _, refs in planned}
    # (index, scope) -> the start offsets that tasks use.
    starts: dict[tuple[int, Any], set[int]] = {}
    for _, refs in planned:
        for scope, start in refs.starts:
            starts.setdefault((id(refs.index), scope), set()).add(start)

    groups: list[EqualityGroup] = []
    # Groups of different plans are not merged: their deletes may differ.
    group_index: dict[tuple[int, tuple[int, ...], Any], int] = {}

    def group_of(index_id: int, delete: EqualityDelete) -> int:
        file = delete.file
        if file.file_format != FileFormat.PARQUET:
            msg = (
                "iceberg: equality delete file format "
                f"{getattr(file.file_format, 'value', file.file_format)} is not "
                f"supported ({file.file_path})"
            )
            raise NotImplementedError(msg)
        if not file.equality_ids:
            msg = (
                "iceberg: equality delete file without equality field IDs "
                f"({file.file_path})"
            )
            raise ValueError(msg)
        ids = tuple(sorted(set(file.equality_ids)))
        group = group_index.setdefault((index_id, ids, delete.scope), len(groups))
        if group == len(groups):
            groups.append(EqualityGroup(ids, {}))
        groups[group].files[_normalize_windows_iceberg_file_uri(file.file_path)] = (
            delete.data_sequence_number
        )
        return group

    # (index, scope, start) -> the groups of the deletes from `start` on.
    groups_from: dict[tuple[int, Any, int], frozenset[int]] = {}
    for (index_id, scope), scope_starts in starts.items():
        deletes = indexes[index_id].deletes[scope]
        wanted = sorted(scope_starts)
        seen: set[int] = set()
        for position in range(len(deletes) - 1, wanted[0] - 1, -1):
            seen.add(group_of(index_id, deletes[position]))
            if position == wanted[-1]:
                groups_from[(index_id, scope, position)] = frozenset(seen)
                wanted.pop()

    per_task: dict[int, tuple[int, list[int]]] = {}
    for i, refs in planned:
        task_groups: set[int] = set()
        for scope, start in refs.starts:
            task_groups |= groups_from[(id(refs.index), scope, start)]
        per_task[i] = (refs.data_sequence_number, sorted(task_groups))
    return groups, per_task


def plan_files(
    scan: pyiceberg.table.TableScan,
    load_manifests: Callable[[], list[ManifestFile]] | None = None,
) -> list[FileScanTask]:
    """`scan.plan_files()`, with the equality delete files of each data file attached.

    An equality delete applies to the data files with a smaller data sequence number in
    its partition, or in every partition if its partition spec has no non-void field.
    `load_manifests` gives the manifests of the scan's snapshot (see `manifest_loader`).
    """
    from pyiceberg.manifest import DataFileContent, ManifestContent
    from pyiceberg.table import DataScan

    if not isinstance(scan, DataScan):
        return list(scan.plan_files())  # type: ignore[arg-type]

    if _server_side_planning(scan):
        # The server assigns the deletes. PyIceberg refuses equality deletes there.
        try:
            return list(scan.plan_files())  # type: ignore[arg-type]
        except NotImplementedError as e:
            try:
                equality = has_equality_deletes(
                    scan.table_metadata, scan.io, scan.snapshot_id
                )
            except Exception:
                raise e from None
            if equality:
                msg = (
                    "iceberg: equality deletes are not supported with server-side scan "
                    "planning"
                )
                raise NotImplementedError(msg) from e
            raise

    snapshot = scan.snapshot()
    if snapshot is None:
        return []
    manifests = (
        snapshot.manifests(scan.io) if load_manifests is None else load_manifests()
    )
    if all(m.content != ManifestContent.DELETES for m in manifests):
        from pyiceberg.table import ManifestGroupPlanner

        # As `scan.plan_files()`, without reading the manifest list again.
        return list(
            ManifestGroupPlanner(
                table_metadata=scan.table_metadata,
                io=scan.io,
                row_filter=scan.row_filter,
                case_sensitive=scan.case_sensitive,
                options=scan.options,
            ).plan_files(manifests)
        )

    from pyiceberg.table import FileScanTask
    from pyiceberg.table.delete_file_index import DeleteFileIndex

    planner = _planner(scan)
    entries = list(chain.from_iterable(planner.plan_manifest_entries(manifests)))
    if not planner.metrics_evaluator_built:
        # A PyIceberg version that does not call the override.
        if has_equality_deletes(scan.table_metadata, scan.io, scan.snapshot_id):
            msg = (
                "iceberg: equality deletes are not supported with this PyIceberg "
                "version"
            )
            raise NotImplementedError(msg)
        return list(scan.plan_files())  # type: ignore[arg-type]

    specs = scan.table_metadata.specs()
    data_entries = []
    position_index = DeleteFileIndex()
    by_scope: dict[Any, dict[str, EqualityDelete]] = {}

    for entry in entries:
        file = entry.data_file
        if file.content == DataFileContent.DATA:
            data_entries.append(entry)
        elif file.content == DataFileContent.POSITION_DELETES:
            position_index.add_delete_file(entry, partition_key=file.partition)
        elif file.content == DataFileContent.EQUALITY_DELETES:
            if file.record_count == 0:
                continue
            if entry.sequence_number is None:
                msg = (
                    f"iceberg: equality delete file '{file.file_path}' has no data "
                    "sequence number"
                )
                raise NotImplementedError(msg)
            scope = _scope(specs[file.spec_id], file)
            # A delete file listed in several manifests applies once.
            by_scope.setdefault(scope, {})[file.file_path] = EqualityDelete(
                file, entry.sequence_number, scope
            )
        else:
            msg = (
                f"iceberg: unknown data file content {file.content} ({file.file_path})"
            )
            raise ValueError(msg)

    index = _EqualityIndex(by_scope)
    tasks = []
    for entry in data_entries:
        file = entry.data_file
        sequence_number = entry.sequence_number
        task = FileScanTask(
            file,
            delete_files=position_index.for_data_file(
                sequence_number if sequence_number is not None else 0,
                file,
                partition_key=file.partition,
            ),
        )

        if by_scope:
            if sequence_number is None:
                msg = (
                    f"iceberg: data file '{file.file_path}' has no data sequence number"
                )
                raise NotImplementedError(msg)
            starts = tuple(
                (scope, start)
                for scope in (None, (file.spec_id, _partition_key(file.partition)))
                if (start := index.start(scope, sequence_number)) is not None
            )
            # PyIceberg 0.12 decodes double partition values as float32.
            partition: Any = file.partition
            if any(scope is not None for scope, _ in starts) and any(
                isinstance(v, float) for v in partition
            ):
                msg = (
                    "iceberg: equality deletes of a partition with a floating-point "
                    f"value are not supported ({file.file_path})"
                )
                raise NotImplementedError(msg)
            if starts:
                setattr(
                    task,
                    _EQUALITY_DELETES_ATTR,
                    _TaskEqualityDeletes(sequence_number, index, starts),
                )

        tasks.append(task)

    return tasks


def _planner(scan: pyiceberg.table.DataScan) -> Any:
    """A `ManifestGroupPlanner` of `scan` that keeps equality deletes."""
    from pyiceberg.manifest import DataFileContent
    from pyiceberg.table import ManifestGroupPlanner

    class Planner(ManifestGroupPlanner):  # type: ignore[misc]
        metrics_evaluator_built = False

        # Keeps equality deletes: their statistics do not bound the rows they delete.
        def _build_metrics_evaluator(self) -> Callable[[DataFile], bool]:
            self.metrics_evaluator_built = True
            evaluator = super()._build_metrics_evaluator()
            return lambda file: (
                file.content == DataFileContent.EQUALITY_DELETES or evaluator(file)
            )

    return Planner(
        table_metadata=scan.table_metadata,
        io=scan.io,
        row_filter=scan.row_filter,
        case_sensitive=scan.case_sensitive,
        options=scan.options,
    )


def _scope(spec: PartitionSpec, file: DataFile) -> Any:
    from pyiceberg.transforms import VoidTransform

    if all(isinstance(f.transform, VoidTransform) for f in spec.fields):
        return None
    return (spec.spec_id, _partition_key(file.partition))


def _partition_key(partition: Any) -> Hashable:
    # NaN equals NaN, so deletes of a NaN partition find its files.
    return tuple(
        ("NaN",) if isinstance(v, float) and math.isnan(v) else v for v in partition
    )


def applies_equality_deletes(scan: pyiceberg.table.TableScan) -> bool:
    """Whether an equality delete applies to a file of `scan`.

    Server-side planned scans are not checked: PyIceberg refuses equality deletes there.
    """
    from pyiceberg.manifest import DataFileContent, ManifestContent
    from pyiceberg.table import DataScan

    if not isinstance(scan, DataScan):
        return False
    if _server_side_planning(scan):
        return False
    snapshot = scan.snapshot()
    if snapshot is None:
        return False
    deletes = [
        m for m in snapshot.manifests(scan.io) if m.content == ManifestContent.DELETES
    ]
    if not deletes:
        return False
    # The scan is planned only if a delete manifest kept by partition pruning has an
    # equality delete.
    planner = _planner(scan)
    entries = chain.from_iterable(planner.plan_manifest_entries(deletes))
    if planner.metrics_evaluator_built and all(
        e.data_file.content != DataFileContent.EQUALITY_DELETES for e in entries
    ):
        return False
    return any(equality_delete_count(task) > 0 for task in plan_files(scan))


def _server_side_planning(scan: Any) -> bool:
    """Whether the catalog plans `scan` on the server."""
    catalog = getattr(scan, "catalog", None)
    if catalog is None:
        return False
    # As PyIceberg: after 0.12 it passes the table's config.
    if hasattr(scan, "table_config"):
        return bool(catalog.supports_server_side_planning(scan.table_config))
    return bool(catalog.supports_server_side_planning())


def refuse_double_partition_values(
    scan: pyiceberg.table.TableScan,
    scan_schema: pyiceberg.schema.Schema,
    columns: Sequence[str],
    load_manifests: Callable[[], list[ManifestFile]] | None = None,
) -> None:
    """
    Refuse equality deletes when filters or statistics use a double identity partition.

    PyIceberg 0.12 reads double partition values as float32: PyIceberg's pruning
    and Polars' file skipping compare these values.
    """
    from pyiceberg.table import DataScan
    from pyiceberg.transforms import IdentityTransform
    from pyiceberg.types import DoubleType

    from polars.io.iceberg import _maintenance

    if not isinstance(scan, DataScan) or _server_side_planning(scan):
        return
    top_level = {f.name for f in scan_schema.fields}
    selected = [c for c in columns if c in top_level]
    if not selected:
        return
    field_ids = scan_schema.select(*selected).field_ids
    column = next(
        (
            scan_schema.find_column_name(f.source_id)
            for spec in scan.table_metadata.partition_specs
            for f in spec.fields
            if isinstance(f.transform, IdentityTransform)
            and f.source_id in field_ids
            and isinstance(scan_schema.find_field(f.source_id).field_type, DoubleType)
        ),
        None,
    )
    # The probe decodes a manifest, so it runs last.
    if (
        column is not None
        and _maintenance._pyiceberg_rounds_doubles()
        and has_equality_deletes(
            scan.table_metadata, scan.io, scan.snapshot_id, load_manifests
        )
    ):
        msg = (
            "iceberg: equality deletes are not supported with this PyIceberg version "
            "when a filter or statistics use the double identity partition column "
            f"'{column}': it reads double partition values as float32. A PyIceberg "
            "release with apache/iceberg-python#3808 fixes this"
        )
        raise NotImplementedError(msg)


def key_fields(
    table: pyiceberg.table.Table,
    scan_schema: pyiceberg.schema.Schema,
    equality_ids: Sequence[int],
) -> list[Any]:
    """The key fields of equality deletes on `equality_ids`, in field ID order.

    A key dropped from the scanned schema takes the widest type it had.
    """
    from pyiceberg.types import DoubleType, FloatType, NestedField

    schemas = list(table.schemas().values())
    out = []
    for field_id in sorted(set(equality_ids)):
        field = next((f for f in scan_schema.fields if f.field_id == field_id), None)
        if field is None:
            fields = [f for s in schemas for f in s.fields if f.field_id == field_id]
            if not fields:
                msg = (
                    f"iceberg: equality delete key field {field_id} is not a top-level "
                    "column of the table"
                )
                raise NotImplementedError(msg)
            field = fields[-1]
            field_type = _widest_type(field_id, [f.field_type for f in fields])
        else:
            field_type = field.field_type

        if not field_type.is_primitive or isinstance(
            field_type, (FloatType, DoubleType)
        ):
            msg = (
                f"iceberg: equality delete key '{field.name}' of type {field_type} is "
                "not supported"
            )
            raise NotImplementedError(msg)

        out.append(
            NestedField(
                field_id=field_id,
                name=field.name,
                field_type=field_type,
                required=False,
                initial_default=field.initial_default,
            )
        )
    return out


def _widest_type(field_id: int, types: list[Any]) -> Any:
    from pyiceberg.types import (
        DateType,
        DecimalType,
        IntegerType,
        LongType,
        TimestampNanoType,
        TimestampType,
        UnknownType,
    )

    # `unknown` is promoted to any primitive type.
    known = [t for t in types if not isinstance(t, UnknownType)] or types
    if all(t == known[0] for t in known):
        return known[0]
    if all(isinstance(t, (IntegerType, LongType)) for t in known):
        return LongType()
    if (
        all(isinstance(t, DecimalType) for t in known)
        and len({t.scale for t in known}) == 1
    ):
        return max(known, key=lambda t: t.precision)
    # v3: `date` is promoted to `timestamp` and `timestamp_ns`.
    for timestamp in (TimestampType, TimestampNanoType):
        if all(isinstance(t, (DateType, timestamp)) for t in known):
            return timestamp()
    msg = (
        f"iceberg: equality delete key field {field_id} has types "
        f"{', '.join(map(str, types))}"
    )
    raise NotImplementedError(msg)


def manifest_loader(
    scan: pyiceberg.table.TableScan,
) -> Callable[[], list[ManifestFile]]:
    """The manifests of the scan's snapshot, read on the first call only."""

    @functools.cache
    def load() -> list[ManifestFile]:
        snapshot = scan.snapshot()
        return [] if snapshot is None else snapshot.manifests(scan.io)

    return load


def has_equality_deletes(
    table: pyiceberg.table.Table | pyiceberg.table.metadata.TableMetadata,
    io: Any = None,
    snapshot_id: int | None = None,
    load_manifests: Callable[[], list[ManifestFile]] | None = None,
) -> bool:
    """Whether the snapshot (default: current) has a live equality delete file."""
    from pyiceberg.manifest import DataFileContent, ManifestContent
    from pyiceberg.table import Table

    if isinstance(table, Table):
        metadata, io = table.metadata, table.io
    else:
        metadata = table

    snapshot = (
        metadata.current_snapshot()
        if snapshot_id is None
        else metadata.snapshot_by_id(snapshot_id)
    )
    if snapshot is None:
        return False
    manifests = snapshot.manifests(io) if load_manifests is None else load_manifests()
    return any(
        entry.data_file.content == DataFileContent.EQUALITY_DELETES
        for manifest in manifests
        if manifest.content == ManifestContent.DELETES
        for entry in manifest.fetch_manifest_entry(io, discard_deleted=True)
    )
