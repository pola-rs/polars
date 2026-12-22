"""Resolve a SQL time travel clause to the snapshot it reads."""

from __future__ import annotations

import gzip
import re
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import pyiceberg.table
    from pyiceberg.table.metadata import TableMetadata
    from pyiceberg.table.snapshots import Snapshot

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
    The snapshot current on the main branch at `micros`, by the snapshot log.

    Where entries may be missing, the log of the metadata file current at that time is
    compared. `as_of` in `polars-iceberg-host` does the same.
    """
    metadata = table.metadata
    snapshots: dict[int | None, Snapshot] = {
        s.snapshot_id: s for s in metadata.snapshots
    }
    if not snapshots:
        msg = "iceberg table has no snapshots"
        raise ValueError(msg)
    unavailable = f"iceberg table history at {_at(micros)} is not available"
    log = metadata.snapshot_log
    if not log:
        msg = f"{unavailable}: the table has no snapshot log"
        raise ValueError(msg)
    i = _last_at([e.timestamp_ms for e in log], micros)
    if i is None:
        msg = (
            f"iceberg table has no snapshot at or before {_at(micros)} "
            "in its snapshot log"
        )
        raise ValueError(msg)
    found = log[i]
    if found.snapshot_id not in snapshots:
        raise _expired(table, found.snapshot_id, unavailable)
    if i + 1 == len(log):
        if metadata.current_snapshot_id != found.snapshot_id:
            msg = (
                f"{unavailable}: the last entry of its snapshot log is not the "
                "current snapshot"
            )
            raise ValueError(msg)
        return found.snapshot_id
    # An expiry can leave a gap in the log (apache/iceberg-python#4185). There is none
    # if the next snapshot was made current when it was made, on top of `found`.
    ancestor = snapshots.get(log[i + 1].snapshot_id)
    if ancestor is not None and ancestor.timestamp_ms == log[i + 1].timestamp_ms:
        for _ in snapshots:
            ancestor = snapshots.get(ancestor.parent_snapshot_id)
            if ancestor is None:
                break
            if ancestor.snapshot_id == found.snapshot_id:
                return found.snapshot_id

    then = _metadata_at(table, micros, unavailable)
    # The file is older than `found`: a server can stamp files later than snapshots.
    if found not in then.snapshot_log:
        return found.snapshot_id
    last = _last_at([e.timestamp_ms for e in then.snapshot_log], micros)
    assert last is not None
    if then.snapshot_log[last] != found:
        raise _expired(table, then.snapshot_log[last].snapshot_id, unavailable)
    if then.current_snapshot_id is None:
        msg = f"{unavailable}: the table was empty then"
        raise ValueError(msg)
    return found.snapshot_id


def _expired(
    table: pyiceberg.table.Table, snapshot_id: int, unavailable: str
) -> ValueError:
    return ValueError(
        f"{unavailable}: snapshot {snapshot_id}, current then, has expired"
        f"{_not_sent(table)}"
    )


def _metadata_at(
    table: pyiceberg.table.Table, micros: int, unavailable: str
) -> TableMetadata:
    """The metadata file current at `micros`, by the metadata log."""
    metadata = table.metadata
    files = [(e.metadata_file, e.timestamp_ms) for e in metadata.metadata_log]
    files.append((table.metadata_location, metadata.last_updated_ms))
    i = _last_at([stamp for _, stamp in files], micros)
    if i is None:
        msg = (
            f"{unavailable}: its oldest recorded metadata file is from "
            f"{_at(files[0][1] * 1000)} (see the table property "
            "`write.metadata.previous-versions-max`)"
        )
        raise ValueError(msg)
    if any(stamp * 1000 > micros for _, stamp in files[:i]):
        msg = f"{unavailable}: the commit times in its metadata log are out of order"
        raise ValueError(msg)
    if i + 1 == len(files):
        return metadata

    location, stamp = files[i]
    then = _read_metadata(table, location, unavailable)
    if (
        then.table_uuid != metadata.table_uuid
        or then.last_updated_ms != stamp
        # It names one of its snapshots.
        or (
            then.current_snapshot_id is not None
            and then.snapshot_by_id(then.current_snapshot_id) is None
        )
    ):
        shown = _without_query(location)
        msg = f"{unavailable}: metadata file {shown} does not match its log entry"
        raise ValueError(msg)
    return then


def _last_at(stamps: list[int], micros: int) -> int | None:
    """The index of the last of `stamps`, in ms, at or before `micros`."""
    return next(
        (i for i in reversed(range(len(stamps))) if stamps[i] * 1000 <= micros), None
    )


def _not_sent(table: pyiceberg.table.Table) -> str:
    """The hint for a snapshot that a catalog may not have sent."""
    from pyiceberg.table import StaticTable

    return "" if isinstance(table, StaticTable) else f", {_NOT_SENT}"


def _read_metadata(
    table: pyiceberg.table.Table, location: str, unavailable: str
) -> TableMetadata:
    """A logged metadata file, gzipped or not, whatever its name."""
    from pyiceberg.table.metadata import TableMetadataUtil

    try:
        with table.io.new_input(location).open() as stream:
            data = stream.read()
        if data[:2] == b"\x1f\x8b":
            data = gzip.decompress(data)
        return TableMetadataUtil.parse_raw(data.decode())
    except Exception as e:
        shown = _without_query(location)
        msg = f"{unavailable}: metadata file {shown} could not be read ({type(e).__name__})"
        # The error of the storage can have the whole URL.
        raise ValueError(msg) from (e if shown == location else None)


def _without_query(location: str) -> str:
    """An HTTP(S) URL without its query and fragment, which may hold a signature."""
    if location.lower().startswith(("http://", "https://")):
        return re.split(r"[?#]", location, maxsplit=1)[0]
    return location


def _at(micros: int) -> datetime | str:
    try:
        return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=micros)
    except OverflowError:
        return f"{micros} microseconds since the epoch"
