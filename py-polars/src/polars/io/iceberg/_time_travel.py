"""Resolve a SQL time travel clause to the snapshot it reads."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pyiceberg.table

# A snapshot id, a ref name, microseconds since the epoch, or a ref of a kind.
TableVersion = tuple[str, int | str]

# A catalog may send only the snapshots of branches and tags (REST `snapshots=refs`).
_NOT_SENT = (
    "or the catalog did not send it: attach the catalog with the property "
    "`snapshot-loading-mode` = `all`"
)


def resolve_version(table: pyiceberg.table.Table, version: TableVersion) -> int:
    """The id of the snapshot that `version` reads on `table`."""
    kind, value = version
    if kind == "snapshot":
        assert isinstance(value, int)
        snapshot_id = value
    elif kind in ("ref", "branch", "tag"):
        ref = table.metadata.refs.get(str(value))
        if ref is None:
            what = "branch or tag" if kind == "ref" else kind
            msg = f"iceberg {what} not found: {value!r}"
            raise ValueError(msg)
        if kind != "ref" and ref.snapshot_ref_type.value != kind:
            msg = f"iceberg {ref.snapshot_ref_type.value} {value!r} is not a {kind}"
            raise ValueError(msg)
        return ref.snapshot_id
    else:
        assert kind == "timestamp"
        assert isinstance(value, int)
        snapshot_id = _snapshot_as_of(table, value)
    if table.snapshot_by_id(snapshot_id) is None:
        msg = f"iceberg snapshot ID not found: {snapshot_id}"
        # a snapshot the table had: gone, or not sent
        if any(e.snapshot_id == snapshot_id for e in table.metadata.snapshot_log):
            msg += f" (it expired{_not_sent(table)})"
        raise ValueError(msg)
    return snapshot_id


def version_schema_id(
    table: pyiceberg.table.Table, version: TableVersion
) -> int | None:
    """
    The ID of the schema `version` reads with, or None for its snapshot's schema.

    A branch is read with the table's current schema, the one writes to it use. A tag,
    a snapshot id or a time is read with the schema of its snapshot.
    """
    from pyiceberg.table.refs import SnapshotRefType

    kind, value = version
    if kind in ("ref", "branch"):
        ref = table.metadata.refs.get(str(value))
        if ref is not None and ref.snapshot_ref_type == SnapshotRefType.BRANCH:
            return table.metadata.current_schema_id
    return None


def _snapshot_as_of(table: pyiceberg.table.Table, micros: int) -> int:
    """
    The snapshot current on the main branch at `micros`.

    It is that of the last entry of the snapshot log at or before then. `as_of` in
    `polars-iceberg-host` does the same.
    """
    if not table.metadata.snapshots:
        msg = "iceberg table has no snapshots"
        raise ValueError(msg)
    unavailable = f"iceberg table history at {_at(micros)} is not available"
    log = table.metadata.snapshot_log
    if not log:
        msg = f"{unavailable}: the table has no snapshot log"
        raise ValueError(msg)
    snapshot_id = next(
        (e.snapshot_id for e in reversed(log) if e.timestamp_ms * 1000 <= micros), None
    )
    if snapshot_id is None:
        msg = (
            f"iceberg table has no snapshot at or before {_at(micros)} "
            "in its snapshot log"
        )
        raise ValueError(msg)
    if table.snapshot_by_id(snapshot_id) is None:
        msg = (
            f"{unavailable}: snapshot {snapshot_id}, current then, has expired"
            f"{_not_sent(table)}"
        )
        raise ValueError(msg)
    return snapshot_id


def _not_sent(table: pyiceberg.table.Table) -> str:
    """The hint for a snapshot that a catalog may not have sent."""
    from pyiceberg.table import StaticTable

    return "" if isinstance(table, StaticTable) else f", {_NOT_SENT}"


def _at(micros: int) -> datetime | str:
    try:
        return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=micros)
    except OverflowError:
        return f"{micros} microseconds since the epoch"
