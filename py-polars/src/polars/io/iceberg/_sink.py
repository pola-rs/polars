from __future__ import annotations

import contextlib
import dataclasses
import importlib
import importlib.util
import sys
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NoReturn, TypeAlias
from urllib.parse import urlparse

from polars._utils.logging import eprint
from polars._utils.wrap import wrap_ldf
from polars.exceptions import ComputeError
from polars.io.cloud._utils import NoPickleOption
from polars.io.iceberg._cache import (
    commit_file_io,
    release_commit_file_io,
    uncached_file_io,
)
from polars.io.iceberg._catalog_resolver import check_catalog_name, resolve_catalog
from polars.io.iceberg._dataset import (
    IcebergCatalogConfig,
    _reusable_catalog,
)
from polars.io.iceberg._utils import (
    _cast_columns,
    _exact_col,
    _exact_field,
    _normalize_windows_iceberg_file_uri,
    predicate_to_pyiceberg_delete_filter,
)
from polars.io.partition import _InternalPlPathProviderConfig

with contextlib.suppress(ImportError):  # Module not available when building docs
    from polars._plr import gen_uuid_v7

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Iterator

    import pyarrow as pa
    import pyiceberg.catalog
    import pyiceberg.table
    from pyiceberg.expressions import BooleanExpression
    from pyiceberg.io import FileIO
    from pyiceberg.io.pyarrow import StatisticsCollector
    from pyiceberg.manifest import DataFile
    from pyiceberg.partitioning import PartitionSpec
    from pyiceberg.schema import Schema
    from pyiceberg.table import (
        CommitTableResponse,
        CreateTableTransaction,
        StagedTable,
        Transaction,
    )
    from pyiceberg.table.metadata import TableMetadata
    from pyiceberg.table.snapshots import Snapshot
    from pyiceberg.table.sorting import SortOrder
    from pyiceberg.table.update import TableRequirement, TableUpdate
    from pyiceberg.transforms import TimeTransform, Transform
    from pyiceberg.typedef import Record
    from pyiceberg.types import IcebergType

    import polars as pl
    from polars._plr import PyLazyFrame
    from polars._typing import (
        ParquetCompression,
        PolarsDataType,
        StorageOptionsDict,
    )


# `(path, num_rows, num_bytes, parquet_metadata, partition_keys)`
_IcebergSinkedFile = tuple[str, int, int, bytes, "pl.DataFrame | None"]

_SINK_UUID_PROPERTY = "polars.sink-uuid"

# The year or month partition key of a date that Polars has no year for.
_NO_YEAR = -(2**31)


class _StagedTableOption(NoPickleOption["pyiceberg.table.Table"]):
    """A staged table, which cannot be loaded by name after unpickling."""

    def __getstate__(self) -> tuple[()]:
        msg = "a staged Iceberg create cannot be serialized"
        raise TypeError(msg)


class _AlreadyCommitted(Exception):
    """A snapshot tagged with this sink's uuid already landed.

    Deliberately not a `CommitFailedException` or `ValidationException`, so pyiceberg
    does not clean up this transaction's manifests when it propagates.
    """

    def __init__(self, table: pyiceberg.table.Table) -> None:
        self.table = table


class _WriteDirs:
    """The directories the executions of one attach of a sink write into.

    Its cleanup may remove them. Serializing gives that up: the commit may then happen
    elsewhere. A copy starts with none.
    """

    def __init__(self) -> None:
        self.dirs: list[str] = []

    def __getstate__(self) -> tuple[()]:
        self.dirs.clear()
        return ()

    def __setstate__(self, _state: tuple[()]) -> None:
        self.dirs = []


@dataclass(kw_only=True)
class _ReplaceFiles:
    """Data files a sink's commit replaces by the files it wrote (`UPDATE`, `DELETE`).

    A commit is refused once the table's schema or partition spec is no longer the one
    the files were read with.
    """

    data_files: list[DataFile]
    # Rows that concurrent writers must not add or delete for a retry to rebase.
    conflict_filter: BooleanExpression
    # The branch head the files were read from.
    snapshot_id: int | None
    schema_id: int
    spec_id: int
    # The statement whose table property sets the isolation level.
    isolation: Literal["delete", "update", "merge"] = "update"
    # Merge-on-read, with no `data_files`. The files to add:
    mor_delete_files: list[DataFile] = dataclasses.field(default_factory=list)
    mor_added_files: list[DataFile] = dataclasses.field(default_factory=list)
    # The data files with a matching row, changed or not.
    mor_referenced_paths: list[str] = dataclasses.field(default_factory=list)
    mor_serializable: bool = True
    # The source of a `MERGE` reads the table itself.
    mor_reads_table: bool = False
    # A commit request was sent and is not known to be refused.
    mor_pending: bool = False


class _HandBack:
    """In place of `replace_files`: the sink writes, and hands its files back here.

    For files an outer commit adds (an overwrite's rewritten rows).
    """

    files: list[_IcebergSinkedFile] | None = None
    sort_order_id: int | None = None

    def __init__(self, max_rows_per_file: int | None = None) -> None:
        # files sized by rows instead of estimated bytes (compaction)
        self.max_rows_per_file = max_rows_per_file
        # directories that only this sink writes to, one per resolve
        self.locations: list[str] = []
        # directory shared with other writers (object-storage layout)
        self.shared_location: str | None = None

    def __getstate__(self) -> tuple[()]:
        msg = "a sink that hands back its files cannot be serialized"
        raise TypeError(msg)


@dataclass(kw_only=True)
class _CompactFiles:
    """In place of `replace_files`: the sink writes one group of a compaction.

    The groups of a compaction are committed together, by
    `commit_data_files_rewrite`. A sink never commits its own. Without data files to
    replace there is nothing to compact, and the sink writes no files.
    """

    # the table for the commit, also with dots in a part of its name
    identifier: tuple[str, ...]
    replace: _ReplaceFiles
    # files sized by rows instead of estimated bytes
    max_rows_per_file: int


@dataclass(kw_only=True)
class _RewriteManifests:
    """In place of `replace_files`: the commit rewrites the table's manifests.

    The sink gets no rows, and writes no files.
    """

    # the table for the commit, also with dots in a part of its name
    identifier: tuple[str, ...]
    spec_id: int | None


@dataclass(kw_only=True)
class _ExpireSnapshots:
    """In place of `replace_files`: the commit expires snapshots of the table.

    The sink gets no rows, and writes no files. The commit tags no snapshot: sent
    again, it expires what is left to expire, which after a first commit is nothing.
    """

    # the table for the commit, also with dots in a part of its name
    identifier: tuple[str, ...]
    older_than_ms: int | None
    retain_last: int | None
    snapshot_ids: list[int]


@dataclass(kw_only=True)
class _RemoveOrphanFiles:
    """In place of `replace_files`: the commit removes the table's orphan files.

    The sink gets no rows, and writes no files. The table itself is not committed to.
    """

    # the table for the commit, also with dots in a part of its name
    identifier: tuple[str, ...]
    older_than_ms: int | None
    location: str | None
    equal_schemes: dict[str, str]
    equal_authorities: dict[str, str]
    prefix_mismatch_mode: str


# In place of `replace_files`: a table procedure, which is all its sink's commit does.
_Procedure: TypeAlias = _RewriteManifests | _ExpireSnapshots | _RemoveOrphanFiles


class _PositionDeletes(_HandBack):
    """In place of `replace_files`: the sink writes position delete files.

    One file per value of the `key` column, which is not written. The other columns
    are the delete file's `file_path` and `pos`. The files are handed back.
    """

    def __init__(self, key: str) -> None:
        super().__init__()
        self.key = key


def _check_delete_location(location: str) -> None:
    """Raise if delete files can't be written under `location`, or removed by name.

    FileIOs drop a query or fragment and fsspec expands globs: removing the files could
    hit others. Polars takes an unknown scheme as part of a local path.
    """
    from polars._plr import _has_writable_scheme

    if any(c in location for c in "?#*["):
        msg = (
            f"cannot write delete files under '{location}':"
            " it has one of the characters ?#*["
        )
        raise ValueError(msg)
    if "://" in location and not _has_writable_scheme(location):
        msg = f"cannot write delete files under '{location}': unsupported scheme"
        raise NotImplementedError(msg)


class _ReplaceTable:
    """In place of `replace_files`: the commit replaces the table with the new one.

    `table` is the table as loaded. `updates` and `requirements` replace its schema,
    partitioning, sort order and properties in the commit that adds the written files
    (`CREATE OR REPLACE TABLE`). The sink writes for the table with `updates` applied.
    """

    def __init__(
        self,
        table: pyiceberg.table.Table,
        updates: tuple[TableUpdate, ...],
        requirements: tuple[TableRequirement, ...],
    ) -> None:
        self.table = table
        self.updates = updates
        self.requirements = requirements

    def __getstate__(self) -> tuple[()]:
        # a reload would write for the table as it is, not as replaced
        msg = "a sink that replaces a table cannot be serialized"
        raise TypeError(msg)


# What a sink's `replace_files` can be.
_SinkReplaceFiles: TypeAlias = (
    _ReplaceFiles | _HandBack | _CompactFiles | _Procedure | _ReplaceTable
)


def _create_namespace_if_not_exists(
    catalog: pyiceberg.catalog.Catalog,
    namespace: tuple[str, ...],
    *,
    create_parents: bool = True,
) -> None:
    """Create `namespace`, and any missing parent namespaces."""
    try:
        # Tolerates a concurrent create of the same namespace.
        catalog.create_namespace_if_not_exists(namespace)
    except Exception:
        # The create may have landed with its response lost.
        with contextlib.suppress(Exception):
            if catalog.namespace_exists(namespace):
                return

        # The parent namespace may be missing. Catalogs report this differently
        # (e.g. REST raises a `RESTError` rather than `NoSuchNamespaceError`), so
        # check for it directly.
        parent_missing = False
        if create_parents and len(namespace) > 1:
            with contextlib.suppress(Exception):
                parent_missing = not catalog.namespace_exists(namespace[:-1])

        if not parent_missing:
            raise
    else:
        return

    _create_namespace_if_not_exists(catalog, namespace[:-1])
    _create_namespace_if_not_exists(catalog, namespace, create_parents=False)


def _copy_table_state(src: pyiceberg.table.Table, dst: pyiceberg.table.Table) -> None:
    # Same check as `Table.refresh`: a dropped and recreated table must not take
    # over the caller's table.
    if src.metadata.table_uuid != dst.metadata.table_uuid:
        msg = (
            "Table UUID does not match: "
            f"current={dst.metadata.table_uuid} != refreshed={src.metadata.table_uuid}"
        )
        raise ValueError(msg)
    dst.metadata = src.metadata
    dst.metadata_location = src.metadata_location
    # A commit's read cache stays with the commit.
    dst.io = uncached_file_io(src.io)
    dst.config = src.config


def _already_committed(metadata: TableMetadata, sink_uuid: str) -> bool:
    return _committed_snapshot_id(metadata, sink_uuid) is not None


def _committed_snapshot_id(metadata: TableMetadata, sink_uuid: str) -> int | None:
    """The id of the newest snapshot the sink committed, or None if it has none."""
    return next(
        (
            s.snapshot_id
            for s in reversed(metadata.snapshots)
            if s.summary is not None and s.summary.get(_SINK_UUID_PROPERTY) == sink_uuid
        ),
        None,
    )


def _landed(
    current: pyiceberg.table.Table, table: pyiceberg.table.Table, sink_uuid: str
) -> bool:
    """Whether the sink's commit to `table` landed in `current`, as loaded now."""
    from pyiceberg.table import StagedTable

    # a staged create's snapshot can be expired, but its uuid stays
    return _already_committed(current.metadata, sink_uuid) or (
        isinstance(table, StagedTable)
        and current.metadata.table_uuid == table.metadata.table_uuid
    )


def _rejected(error: Exception) -> bool:
    """Whether a failed catalog commit is certain not to land."""
    from pyiceberg.exceptions import (
        AuthorizationExpiredError,
        BadRequestError,
        CommitFailedException,
        ForbiddenError,
        NoSuchNamespaceError,
        NoSuchTableError,
        OAuthError,
        RESTError,
        TableAlreadyExistsError,
        TooManyRequestsError,
        UnauthorizedError,
        ValidationException,
    )

    # a plain RESTError is an unmapped 4xx response
    return type(error) is RESTError or isinstance(
        error,
        (
            AuthorizationExpiredError,
            BadRequestError,
            CommitFailedException,
            ForbiddenError,
            NoSuchNamespaceError,
            NoSuchTableError,
            NotImplementedError,
            OAuthError,
            TableAlreadyExistsError,
            TooManyRequestsError,
            UnauthorizedError,
            ValidationException,
        ),
    )


class _SinkCatalog:
    """Delegates to `catalog`, but recovers the outcome of a failed `commit_table`.

    pyiceberg deletes a transaction's manifests when a commit fails, and does not
    always check first whether the commit landed (empty overwrite producers, zero
    retries, the final attempt). Resolving the outcome here, before pyiceberg sees
    the failure, keeps a landed snapshot's manifests. A failure that is not a
    rejection is raised as `CommitStateUnknownException`: the commit may still land.
    """

    def __init__(
        self, catalog: pyiceberg.catalog.Catalog, sink_uuid: str, *, verbose: bool
    ) -> None:
        self._catalog = catalog
        self._sink_uuid = sink_uuid
        self._verbose = verbose
        self._snapshot_ids: set[int] = set()
        # what the last commit request raised, its outcome already resolved
        self._raised: Exception | None = None

    def __getattr__(self, name: str) -> Any:
        return getattr(self._catalog, name)

    def commit_table(
        self,
        table: pyiceberg.table.Table,
        requirements: tuple[TableRequirement, ...],
        updates: tuple[TableUpdate, ...],
    ) -> CommitTableResponse:
        try:
            return self._commit_table(table, requirements, updates)
        except Exception as e:
            self._raised = e
            raise

    def landed_after(
        self, table: pyiceberg.table.Table, error: Exception
    ) -> pyiceberg.table.Table:
        """The table as it is now, if a commit that failed after its request landed.

        For `error` raised after a commit request but not by it (eg: the refresh for a
        retry, which PyIceberg after 0.12 raises as `CommitStateUnknownException`).
        Re-raises `error` if no request was sent or it is the request's own, and raises
        `CommitStateUnknownException` if the commit may still land.
        """
        from pyiceberg.exceptions import CommitStateUnknownException

        if not self._snapshot_ids or error is self._raised:
            raise error
        try:
            current = self._catalog.load_table(table.name())
        except Exception:
            current = None
        if (
            current is None
            or current.metadata.table_uuid != table.metadata.table_uuid
            or not _already_committed(current.metadata, self._sink_uuid)
        ):
            msg = "a failed Iceberg commit may still land"
            raise CommitStateUnknownException(msg) from error
        return current

    def _commit_table(
        self,
        table: pyiceberg.table.Table,
        requirements: tuple[TableRequirement, ...],
        updates: tuple[TableUpdate, ...],
    ) -> CommitTableResponse:
        from pyiceberg.exceptions import (
            CommitStateUnknownException,
            ValidationException,
        )
        from pyiceberg.table import CommitTableResponse
        from pyiceberg.table.update import AddSnapshotUpdate

        self._snapshot_ids.update(
            u.snapshot.snapshot_id for u in updates if isinstance(u, AddSnapshotUpdate)
        )

        try:
            return self._catalog.commit_table(table, requirements, updates)
        except Exception as e:
            try:
                current = self._catalog.load_table(table.name())
            except Exception:
                msg = "could not verify the outcome of a failed Iceberg commit"
                raise CommitStateUnknownException(msg) from e

            metadata = current.metadata
            if any(s.snapshot_id in self._snapshot_ids for s in metadata.snapshots):
                if self._verbose:
                    eprint("IcebergSinkState[commit]: recovered lost commit response")
                return CommitTableResponse(
                    metadata=metadata,
                    metadata_location=current.metadata_location,  # type: ignore[call-arg]
                )

            # a rejected request (it asserts the uuid) was for the dropped table
            if metadata.table_uuid != table.metadata.table_uuid and _rejected(e):
                raise ValidationException(_TABLE_RECREATED) from e

            if _already_committed(metadata, self._sink_uuid):
                raise _AlreadyCommitted(current) from e

            if _rejected(e) or isinstance(e, CommitStateUnknownException):
                raise
            msg = "a failed Iceberg commit may still land"
            raise CommitStateUnknownException(msg) from e


_SPEC_CHANGED = "the partition spec changed during the write"
_SCHEMA_CHANGED = "the table schema changed during the write"
_SCHEMA_OR_SPEC_CHANGED = "the table schema or partition spec changed during the write"
_TABLE_RECREATED = "the table was dropped and created again during the write"


def _raise_if_base_changed(
    table: pyiceberg.table.Table,
    spec_id: int | None,
    error: Exception,
    *,
    check: Callable[[TableMetadata], None] | None = None,
) -> None:
    """
    After a rejected commit, raise if `spec_id` is no longer the default spec.

    Or if `check` raises for the table as it is now. The caller's `table` then gets
    that state, so a rerun with it writes for the current table.
    """
    from pyiceberg.exceptions import ValidationException

    if spec_id is None and check is None:
        return
    try:
        current = table.catalog.load_table(table.name())
    except Exception:
        return
    refusal = None
    if spec_id is not None and current.metadata.default_spec_id != spec_id:
        refusal = ValidationException(_SPEC_CHANGED)
    elif check is not None:
        try:
            check(current.metadata)
        except ValidationException as e:
            refusal = e
    if refusal is None:
        return
    if current.metadata.table_uuid == table.metadata.table_uuid:
        _copy_table_state(current, table)
    raise refusal from error


def _keep_ref_retention(
    updates: tuple[TableUpdate, ...], tx: Transaction
) -> tuple[TableUpdate, ...]:
    """`updates`, with the retention of each ref that a new snapshot moves."""
    from pyiceberg.table.update import AddSnapshotUpdate, SetSnapshotRefUpdate

    added = {
        u.snapshot.snapshot_id for u in updates if isinstance(u, AddSnapshotUpdate)
    }
    if not added:
        return updates
    metadata = tx.table_metadata

    def kept(update: TableUpdate) -> TableUpdate:
        if (
            not isinstance(update, SetSnapshotRefUpdate)
            or update.snapshot_id not in added
            or update.max_ref_age_ms is not None
            or update.max_snapshot_age_ms is not None
            or update.min_snapshots_to_keep is not None
        ):
            return update
        ref = metadata.refs.get(update.ref_name)
        if ref is None or ref.snapshot_ref_type != update.type:
            return update
        return update.model_copy(
            update={
                "max_ref_age_ms": ref.max_ref_age_ms,
                "max_snapshot_age_ms": ref.max_snapshot_age_ms,
                "min_snapshots_to_keep": ref.min_snapshots_to_keep,
            }
        )

    return tuple(kept(u) for u in updates)


def _sink_transaction(
    table: pyiceberg.table.Table,
    sink_uuid: str | None,
    spec_id: int | None,
    *,
    schema_id: int | None = None,
    check: Callable[[TableMetadata], None] | None = None,
) -> Transaction:
    """
    A transaction that commits only while `spec_id` (written for) is the default.

    With `schema_id`, also only while that schema is the current one. `check` is
    called with the table's metadata before each retry, and may raise.
    """
    from pyiceberg.exceptions import ValidationException
    from pyiceberg.table import Transaction
    from pyiceberg.table.update import AssertCurrentSchemaId, AssertDefaultSpecId

    class _SinkTransaction(Transaction):  # type: ignore[misc]
        def _stage(
            self,
            updates: tuple[TableUpdate, ...],
            requirements: tuple[TableRequirement, ...] = (),
        ) -> Transaction:
            updates = _keep_ref_retention(updates, self)
            return super()._stage(updates, requirements)

        # pyiceberg calls this after refreshing the table for a retry, before it
        # writes new manifests. A twin that lands after this check moves the branch
        # ref, so the next commit fails and `_SinkCatalog` finds the twin.
        def _rebuild_snapshot_updates(self) -> None:
            if sink_uuid is not None and _already_committed(
                self._table.metadata, sink_uuid
            ):
                raise _AlreadyCommitted(self._table)
            # pyiceberg would write the files' partition values under the new spec
            if spec_id is not None and self._table.metadata.default_spec_id != spec_id:
                raise ValidationException(_SPEC_CHANGED)
            # and add the files with the field ids they were written with
            if (
                schema_id is not None
                and self._table.metadata.current_schema_id != schema_id
            ):
                raise ValidationException(_SCHEMA_CHANGED)
            if check is not None:
                check(self._table.metadata)
            super()._rebuild_snapshot_updates()
            _restage_ref_requirements(self)

    metadata = table.metadata
    if spec_id is not None and metadata.default_spec_id != spec_id:
        raise ValidationException(_SPEC_CHANGED)
    if schema_id is not None and metadata.current_schema_id != schema_id:
        raise ValidationException(_SCHEMA_CHANGED)
    tx = _SinkTransaction(table)
    # a change without a new snapshot is not retried, but rejected by these
    requirements: list[TableRequirement] = []
    if spec_id is not None:
        requirements.append(AssertDefaultSpecId(default_spec_id=spec_id))  # type: ignore[call-arg]
    if schema_id is not None:
        requirements.append(AssertCurrentSchemaId(current_schema_id=schema_id))  # type: ignore[call-arg]
    requirements.extend(_ref_requirements(metadata))
    tx._stage((), tuple(requirements))
    return tx


def _ref_requirements(metadata: TableMetadata) -> tuple[TableRequirement, ...]:
    """Every ref at its snapshot, so a commit to any ref meanwhile is a retry."""
    from pyiceberg.table.refs import MAIN_BRANCH
    from pyiceberg.table.update import AssertRefSnapshotId

    requirements = [
        AssertRefSnapshotId(ref=name, snapshot_id=ref.snapshot_id)  # type: ignore[call-arg]
        for name, ref in metadata.refs.items()
    ]
    if MAIN_BRANCH not in metadata.refs:
        requirements.append(AssertRefSnapshotId(ref=MAIN_BRANCH, snapshot_id=None))  # type: ignore[call-arg]
    return tuple(requirements)


def _check_branch(metadata: TableMetadata, branch: str) -> None:
    """Raise if `branch`, written to, is gone or is no longer a branch."""
    from pyiceberg.exceptions import ValidationException
    from pyiceberg.table.refs import MAIN_BRANCH, SnapshotRefType

    if branch == MAIN_BRANCH:
        return
    ref = metadata.refs.get(branch)
    if ref is None or ref.snapshot_ref_type != SnapshotRefType.BRANCH:
        msg = f"branch '{branch}' was dropped or is no longer a branch"
        raise ValidationException(msg)


def _restage_ref_requirements(tx: Transaction) -> None:
    """Require every ref of the refreshed table, after PyIceberg's retry rebuild."""
    from pyiceberg.table.update import AssertRefSnapshotId

    # PyIceberg keeps one requirement per kind and stages its own on a retry.
    kept = tuple(r for r in tx._requirements if not isinstance(r, AssertRefSnapshotId))
    tx._requirements = kept + _ref_requirements(tx._table.metadata)


@contextlib.contextmanager
def _write_transaction(table: pyiceberg.table.Table) -> Iterator[Transaction]:
    """
    A transaction of `table` that commits only onto its schema and partition spec.

    For data shaped and partitioned with them: PyIceberg would retry the commit
    under a newer schema or spec. On a refusal, `table` gets the current state.
    """
    from pyiceberg.exceptions import CommitFailedException, ValidationException

    spec_id = table.metadata.default_spec_id
    schema_id = table.metadata.current_schema_id

    def same_schema(metadata: TableMetadata) -> None:
        if metadata.current_schema_id != schema_id:
            raise ValidationException(_SCHEMA_CHANGED)

    try:
        with _sink_transaction(table, None, spec_id, schema_id=schema_id) as tx:
            yield tx
    # no retry refreshed the table (retries disabled or used up)
    except CommitFailedException as error:
        _raise_if_base_changed(table, spec_id, error, check=same_schema)
        raise


_TABLE_CHANGED = (
    "the table changed while it was being replaced; run the statement again"
)


def _replace_table_transaction(
    table: pyiceberg.table.Table,
    replace: _ReplaceTable,
    last_error: Callable[[], Exception | None] = lambda: None,
) -> Transaction:
    """
    A transaction of `table` with `replace` staged, which is not retried.

    `last_error` gives the catalog's last refusal of the commit, raised again when
    the table did not change: the catalog refused the replace itself.
    """
    from pyiceberg.exceptions import CommitFailedException, ValidationException
    from pyiceberg.table import Transaction

    base = replace.table.metadata

    class _NoRetryTransaction(Transaction):  # type: ignore[misc]
        # a retry would replace a table the statement did not read
        def _rebuild_snapshot_updates(self) -> None:
            error = last_error()
            if isinstance(error, CommitFailedException) and not _replace_base_changed(
                base, self._table.metadata
            ):
                raise error
            raise ValidationException(_TABLE_CHANGED)

    tx = _NoRetryTransaction(table)
    tx._stage(replace.updates, replace.requirements)
    return tx


def _replace_base_changed(old: TableMetadata, new: TableMetadata) -> bool:
    """Whether `new` fails the requirements of a replace of the table as `old`."""

    def state(metadata: TableMetadata) -> tuple[Any, ...]:
        main = metadata.refs.get("main")
        return (
            metadata.table_uuid,
            None if main is None else main.snapshot_id,
            metadata.current_schema_id,
            metadata.default_spec_id,
            metadata.default_sort_order_id,
            metadata.last_column_id,
            metadata.last_partition_id,
        )

    return state(old) != state(new)


def raise_replace_refused(table: pyiceberg.table.Table, error: Exception) -> NoReturn:
    """
    Raise for a refused replace of `table` (as loaded for it).

    "Changed meanwhile" if the table changed since, else the catalog's own `error`.
    """
    from pyiceberg.exceptions import ValidationException

    try:
        current = table.catalog.load_table(table.name())
    except Exception:
        raise error from None
    if _replace_base_changed(table.metadata, current.metadata):
        raise ValidationException(_TABLE_CHANGED) from error
    raise error


def _replace_transaction(
    table: pyiceberg.table.Table,
    sink_uuid: str,
    replace: _ReplaceFiles,
    branch: str,
    *,
    check: Callable[[TableMetadata], None] | None = None,
) -> Transaction:
    from pyiceberg.exceptions import ValidationException
    from pyiceberg.table import Transaction

    class _ReplaceTransaction(Transaction):  # type: ignore[misc]
        def _stage(
            self,
            updates: tuple[TableUpdate, ...],
            requirements: tuple[TableRequirement, ...] = (),
        ) -> Transaction:
            updates = _keep_ref_retention(updates, self)
            return super()._stage(updates, requirements)

        def _rebuild_snapshot_updates(self) -> None:
            metadata = self._table.metadata
            if _already_committed(metadata, sink_uuid):
                raise _AlreadyCommitted(self._table)
            if (
                metadata.current_schema_id != replace.schema_id
                or metadata.default_spec_id != replace.spec_id
            ):
                raise ValidationException(_SCHEMA_OR_SPEC_CHANGED)
            if check is not None:
                check(metadata)
            _check_replace_base(self._table, replace, branch)
            super()._rebuild_snapshot_updates()
            _restage_ref_requirements(self)

    # The table can be newer than the one the files were read from.
    _check_replace_base(table, replace, branch)
    tx = _ReplaceTransaction(table)
    tx._stage((), _ref_requirements(table.metadata))
    return tx


def _check_replace_base(
    table: pyiceberg.table.Table, replace: _ReplaceFiles, branch: str
) -> None:
    """Raise if `branch` no longer extends `replace`'s snapshot, or deleted its rows."""
    from pyiceberg.exceptions import ValidationException
    from pyiceberg.table.snapshots import ancestors_of

    metadata = table.metadata
    head = metadata.snapshot_by_name(branch)
    if replace.snapshot_id is not None and all(
        s.snapshot_id != replace.snapshot_id for s in ancestors_of(head, metadata)
    ):
        msg = (
            f"branch '{branch}' no longer extends the snapshot the rows were read from"
        )
        raise ValidationException(msg)
    # a delete committed meanwhile would not apply to the newer file
    if _added_conflicting_deletes(table, replace, branch):
        if replace.mor_referenced_paths:
            # NOTE: stricter than some other engines, which allow this.
            msg = "another writer deleted rows of the files with matched rows"
        else:
            msg = "another writer deleted rows of the rewritten files"
        raise ValidationException(msg)
    if missing := _missing_referenced_files(table, replace, branch):
        msg = (
            f"another writer removed data files with matched rows: {', '.join(missing)}"
        )
        raise ValidationException(msg)


def _missing_referenced_files(
    table: pyiceberg.table.Table, replace: _ReplaceFiles, branch: str
) -> list[str]:
    """`replace`'s referenced data files that are not live at `branch`'s head."""
    from pyiceberg.manifest import ManifestContent

    head = table.metadata.snapshot_by_name(branch)
    if not replace.mor_referenced_paths or head is None:
        return sorted(replace.mor_referenced_paths)
    if head.snapshot_id == replace.snapshot_id:
        return []
    assert replace.snapshot_id is not None
    base = table.metadata.snapshot_by_id(replace.snapshot_id)
    assert base is not None

    def live_files(snapshot: Snapshot, other: Snapshot) -> set[str]:
        # those in the data manifests that only `snapshot` has
        shared = {manifest.manifest_path for manifest in other.manifests(table.io)}
        return {
            entry.data_file.file_path
            for manifest in snapshot.manifests(table.io)
            if manifest.content == ManifestContent.DATA
            and manifest.manifest_path not in shared
            for entry in manifest.fetch_manifest_entry(table.io, discard_deleted=True)
        }

    # Files in a manifest that both snapshots have are still live.
    missing = live_files(base, head).intersection(replace.mor_referenced_paths)
    if missing:
        missing -= live_files(head, base)
    return sorted(missing)


def _added_conflicting_deletes(
    table: pyiceberg.table.Table, replace: _ReplaceFiles, branch: str
) -> bool:
    """Whether `branch`'s snapshots after `replace`'s may delete replaced files' rows.

    Whatever the delete files' statistics. `True` if `replace`'s snapshot is not an
    ancestor of the branch head.
    """
    from pyiceberg.manifest import DataFileContent, ManifestContent, ManifestEntryStatus
    from pyiceberg.table.snapshots import ancestors_of

    from polars.io.iceberg._dataset import _referenced_data_file

    replaced = {data_file.file_path for data_file in replace.data_files}
    replaced.update(replace.mor_referenced_paths)
    metadata = table.metadata
    base_snapshot_id = replace.snapshot_id
    for snapshot in ancestors_of(metadata.snapshot_by_name(branch), metadata):
        if snapshot.snapshot_id == base_snapshot_id:
            return False
        for manifest in snapshot.manifests(table.io):
            if (
                manifest.added_snapshot_id != snapshot.snapshot_id
                or manifest.content != ManifestContent.DELETES
            ):
                continue
            for entry in manifest.fetch_manifest_entry(table.io, discard_deleted=True):
                # a rewritten manifest also lists delete files committed before
                if entry.status != ManifestEntryStatus.ADDED:
                    continue
                delete = entry.data_file
                if delete.content == DataFileContent.EQUALITY_DELETES:
                    return True
                referenced = _referenced_data_file(delete)
                if referenced is None or referenced in replaced:
                    return True
    return base_snapshot_id is not None


def _assert_replace_base(tx: Transaction, replace: _ReplaceFiles) -> None:
    """Stage the requirements of `replace`, before any schema update."""
    from pyiceberg.table.update import AssertCurrentSchemaId, AssertDefaultSpecId

    tx._stage(
        (),
        (
            AssertCurrentSchemaId(current_schema_id=replace.schema_id),  # type: ignore[call-arg]
            AssertDefaultSpecId(default_spec_id=replace.spec_id),  # type: ignore[call-arg]
        ),
    )


def _stage_replace(
    tx: Transaction,
    replace: _ReplaceFiles,
    data_files: list[DataFile],
    snapshot_properties: dict[str, str],
    branch: str,
) -> None:
    """Stage a snapshot on `branch` replacing the files of `replace` by `data_files`."""
    from pyiceberg.table.snapshots import Operation

    update = tx.update_snapshot(snapshot_properties=snapshot_properties, branch=branch)
    with update.overwrite() as ow:
        _set_isolation_operation(
            ow,
            Operation.DELETE if replace.isolation == "delete" else Operation.OVERWRITE,
        )
        # labelled as Iceberg Java: a commit that only removes files is a delete
        only_removes = replace.data_files and not data_files
        if only_removes and ow._operation == Operation.OVERWRITE:
            ow._operation = Operation.DELETE
        ow.delete_by_predicate(replace.conflict_filter)
        for data_file in replace.data_files:
            ow.delete_data_file(data_file)
        for data_file in data_files:
            ow.append_data_file(data_file)
        _validate_from(ow, tx.table_metadata, replace.snapshot_id, branch)


def _validate_from(
    producer: Any, metadata: TableMetadata, snapshot_id: int | None, branch: str
) -> None:
    """Have `producer` validate the commits since `snapshot_id`, also on a first try."""
    from pyiceberg.table.update.snapshot import CommitWindow

    # private in pyiceberg 0.12: its retries validate from `_starting_snapshot_id`
    if not hasattr(producer, "_starting_snapshot_id"):
        msg = "this PyIceberg version does not support validating concurrent commits"
        raise NotImplementedError(msg)
    producer._starting_snapshot_id = snapshot_id
    if producer._parent_snapshot_id != snapshot_id:
        producer._commit_window = CommitWindow.resolve(metadata, snapshot_id, branch)
        producer._validate_concurrency()


def _check_overwrite_version(table: pyiceberg.table.Table) -> None:
    if table.format_version > 2:
        msg = (
            f"overwrite of an Iceberg v{table.format_version} table is not supported "
            f"yet: table '{'.'.join(table.name())}'"
        )
        raise NotImplementedError(msg)


# FileIO properties that choose how to authenticate, without an object store equivalent
_FILE_IO_AUTH_PROPERTIES = frozenset(
    [
        "s3.anonymous",
        "s3.role-arn",
        "s3.role-session-name",
        "s3.profile-name",
        "client.role-arn",
        "client.role-session-name",
        "client.profile-name",
        "adls.anon",
        "adls.connection-string",
        "adls.credential",
    ]
)


def _file_io_user_properties(storage_options: dict[str, Any]) -> dict[str, Any]:
    """The user's storage options as FileIO properties: object store keys translated."""
    from polars.io.iceberg._dataset import ICEBERG_TO_OBJECT_STORE_CONFIG_KEY_MAP

    # PyIceberg takes timeouts in seconds, object store as a duration with a unit.
    to_iceberg = {
        v: k
        for k, v in ICEBERG_TO_OBJECT_STORE_CONFIG_KEY_MAP.items()
        if v not in ("connect_timeout", "timeout")
    }
    # Empty values are unset, as for the write.
    return {
        to_iceberg.get(k.lower(), k) if "." not in k else k: v
        for k, v in storage_options.items()
        if v not in ("", None)
    }


def _file_io_properties(
    properties: dict[str, Any], user: dict[str, Any]
) -> dict[str, Any]:
    """A table's FileIO `properties`, without its credentials if `user` has any.

    The user's credentials replace the catalog's as a whole, as for scans: vended keys
    with another session token are refused.
    """
    from polars.io.iceberg._dataset import ICEBERG_TO_OBJECT_STORE_CONFIG_KEY_MAP
    from polars.io.iceberg._plugin import (
        _CATALOG_CREDENTIAL_KEYS,
        _S3_CLIENT_PROPERTIES,
        _is_credential_key,
    )

    def object_store_key(key: str) -> str:
        key = _S3_CLIENT_PROPERTIES.get(key, key)
        return ICEBERG_TO_OBJECT_STORE_CONFIG_KEY_MAP.get(key, key)

    # Only FileIO properties count: the FileIO cannot use other credentials.
    if not any(
        "." in k
        and (
            k in _FILE_IO_AUTH_PROPERTIES
            or k.startswith("adls.sas-token")
            or _is_credential_key(object_store_key(k))
        )
        for k in user
    ):
        return properties
    # Dotted keys only: catalog properties such as `token` are kept.
    return {
        k: v
        for k, v in properties.items()
        if "." not in k
        or not (
            object_store_key(k) in _CATALOG_CREDENTIAL_KEYS
            or k in _FILE_IO_AUTH_PROPERTIES
            or k.startswith("adls.sas-token")
        )
    }


def _remove_files(io: FileIO, paths: list[str]) -> list[str]:
    """Remove files this sink wrote and will not commit; returns those that remain."""
    remaining = []
    for path in paths:
        try:
            io.delete(path)
        except FileNotFoundError:
            pass
        except Exception:
            remaining.append(path)
    return remaining


def _set_isolation_operation(producer: Any, operation: Any) -> None:
    """Have `producer` validate with the isolation level of `operation`'s property."""
    # private in pyiceberg 0.12: `_validate_concurrency` reads it
    if not hasattr(producer, "_isolation_operation"):
        msg = "this PyIceberg version does not support choosing the isolation level"
        raise NotImplementedError(msg)
    producer._isolation_operation = operation


def _iceberg_source_expr(schema: Schema, source_id: int) -> pl.Expr:
    from pyiceberg.types import StructType

    accessor = schema.accessor_for_field(source_id)
    source_field = schema.fields[accessor.position]
    expr = _exact_col(source_field.name)

    while accessor.inner is not None:
        accessor = accessor.inner
        source_type = source_field.field_type
        if not isinstance(source_type, StructType):
            msg = f"Iceberg source field {source_id} has non-struct parent"
            raise TypeError(msg)
        source_field = source_type.fields[accessor.position]
        expr = _exact_field(expr, source_field.name)

    return expr


def _partition_record(
    partition_keys: pl.DataFrame | None, spec: PartitionSpec, schema: Schema
) -> Record:
    """
    The partition of a sinked file, from its partition keys (`_partition_key_exprs`).

    Parquet statistics cannot give it: they are truncated for long values, absent for
    NaN, and do not distinguish signed zeros.
    """
    import struct

    from pyiceberg.partitioning import partition_record_value
    from pyiceberg.transforms import IdentityTransform, MonthTransform, YearTransform
    from pyiceberg.typedef import Record
    from pyiceberg.types import DoubleType, FloatType

    if not spec.fields:
        return Record()

    if partition_keys is None or partition_keys.shape != (1, len(spec.fields)):
        msg = (
            "Iceberg sink: partition keys of a file do not match the partition spec: "
            f"{None if partition_keys is None else partition_keys.schema}"
        )
        raise ComputeError(msg)

    partition_values: list[Any] = []
    for field, value in zip(spec.fields, partition_keys.row(0), strict=True):
        source_type = schema.find_field(field.source_id).field_type
        if value == _NO_YEAR and isinstance(
            field.transform, (YearTransform, MonthTransform)
        ):
            msg = f"Iceberg sink: a date is out of range for partition '{field.name}'"
            raise ComputeError(msg)
        if value is None or not isinstance(field.transform, IdentityTransform):
            # Transforms give partition values.
            pass
        elif isinstance(source_type, (FloatType, DoubleType)):
            # The key holds the bits, to keep signed zeros apart.
            value = struct.unpack("<d", struct.pack("<q", value))[0]
        elif not isinstance(value, int):
            # Temporal keys are already in the partition representation.
            value = partition_record_value(field, value, schema)
        partition_values.append(value)

    return Record(*partition_values)


def _temporal_transform_expr(
    expr: pl.Expr, source_type: IcebergType, transform: Transform[Any, Any]
) -> pl.Expr:
    from pyiceberg.transforms import DayTransform, MonthTransform, YearTransform

    import polars as pl

    if type(source_type).__name__ in {"TimestamptzType", "TimestamptzNanoType"}:
        expr = expr.dt.convert_time_zone("UTC")

    if isinstance(transform, YearTransform):
        return expr.dt.year() - 1970
    if isinstance(transform, MonthTransform):
        return (expr.dt.year() - 1970) * 12 + expr.dt.month() - 1
    if isinstance(transform, DayTransform):
        return expr.cast(pl.Date).cast(pl.Int32)
    return expr.dt.epoch("us") // 3_600_000_000


def _bucket_transform_expr(
    expr: pl.Expr, source_type: IcebergType, num_buckets: int
) -> pl.Expr | None:
    """Iceberg `bucket[num_buckets]` transform, or None for an unsupported type."""
    from pyiceberg.types import (
        BinaryType,
        DateType,
        DecimalType,
        FixedType,
        IntegerType,
        LongType,
        StringType,
        TimeType,
        UUIDType,
    )

    import polars as pl

    # The hash depends on the representation, so first cast to the source type.
    if isinstance(source_type, (IntegerType, LongType)):
        expr = expr.cast(pl.Int64)
    elif isinstance(source_type, DateType):
        expr = expr.cast(pl.Date)
    elif isinstance(source_type, TimeType):
        expr = expr.cast(pl.Time)
    elif isinstance(source_type, DecimalType):
        expr = expr.cast(pl.Decimal(source_type.precision, source_type.scale))
    elif isinstance(source_type, StringType):
        expr = expr.cast(pl.String)
    elif isinstance(source_type, (BinaryType, FixedType, UUIDType)):
        expr = expr.cast(pl.Binary)
    elif type(source_type).__name__ not in {
        "TimestampType",
        "TimestamptzType",
        "TimestampNanoType",
        "TimestamptzNanoType",
    }:
        # Timestamps of any time unit are hashed as microseconds since the epoch.
        return None

    return (expr._mm3_hash() & 0x7FFFFFFF) % num_buckets


def _data_files_from_sink_metadata(
    table_metadata: TableMetadata,
    sinked_files: list[_IcebergSinkedFile],
    sort_order_id: int | None,
) -> Iterable[DataFile]:
    from pyiceberg.io.pyarrow import (
        compute_statistics_plan,
        parquet_path_to_id_mapping,
    )
    from pyiceberg.utils.concurrent import ExecutorFactory

    schema = table_metadata.schema()
    statistics_plan = compute_statistics_plan(schema, table_metadata.properties)
    parquet_column_mapping = parquet_path_to_id_mapping(schema)

    executor = ExecutorFactory.get_or_create()
    futures = [
        executor.submit(
            _data_file_from_sink_metadata,
            table_metadata,
            sinked_file,
            statistics_plan,
            parquet_column_mapping,
            sort_order_id,
        )
        for sinked_file in sinked_files
    ]
    return [future.result() for future in futures]


def _data_file_from_sink_metadata(
    table_metadata: TableMetadata,
    sinked_file: _IcebergSinkedFile,
    statistics_plan: dict[int, StatisticsCollector],
    parquet_column_mapping: dict[str, int],
    sort_order_id: int | None,
) -> DataFile:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from pyiceberg.io.pyarrow import (
        _check_pyarrow_schema_compatible,
        data_file_statistics_from_parquet_metadata,
    )
    from pyiceberg.manifest import DataFile, DataFileContent, FileFormat

    schema = table_metadata.schema()
    file_path, num_rows, num_bytes, parquet_metadata_bytes, partition_keys = sinked_file
    parquet_metadata = pq.read_metadata(pa.BufferReader(parquet_metadata_bytes))

    if parquet_metadata.num_rows != num_rows:
        msg = (
            f"native sink row count {num_rows} does not match Parquet metadata "
            f"row count {parquet_metadata.num_rows} for '{file_path}'"
        )
        raise ValueError(msg)

    _check_pyarrow_schema_compatible(schema, parquet_metadata.schema.to_arrow_schema())
    statistics = data_file_statistics_from_parquet_metadata(
        parquet_metadata=parquet_metadata,
        stats_columns=statistics_plan,
        parquet_column_mapping=parquet_column_mapping,
    )
    partition = _partition_record(partition_keys, table_metadata.spec(), schema)
    serialized_statistics = statistics.to_serialized_dict()

    data_file_args = {
        "content": DataFileContent.DATA,
        "file_path": file_path,
        "file_format": FileFormat.PARQUET,
        "partition": partition,
        "file_size_in_bytes": num_bytes,
        "sort_order_id": sort_order_id,
        "equality_ids": None,
        "key_metadata": None,
        **serialized_statistics,
    }
    factory = getattr(DataFile, "from_args", DataFile)
    data_file = factory(**data_file_args)
    # not a field of the struct
    data_file.spec_id = table_metadata.default_spec_id
    return data_file


def _sinked_files_for_commit(
    sinked_files: list[_IcebergSinkedFile],
) -> list[_IcebergSinkedFile]:
    """The files as the engine handed them over, with their paths as committed."""
    if sys.platform != "win32":
        return sinked_files
    return [
        (f"file://{path[8:]}" if path.startswith("file:///") else path, *rest)  # type: ignore[misc]
        for path, *rest in sinked_files
    ]


def _data_files_for_commit(
    transaction: Transaction,
    sinked_files: list[_IcebergSinkedFile],
    sort_order_id: int | None,
) -> list[DataFile]:
    return list(
        _data_files_from_sink_metadata(
            transaction.table_metadata,
            sinked_files,
            sort_order_id,
        )
    )


def _written_partitions(
    table_metadata: TableMetadata, sinked_files: list[_IcebergSinkedFile]
) -> set[Record]:
    """The partitions of the default spec that the rows of `sinked_files` are in."""
    spec = table_metadata.spec()
    schema = table_metadata.schema()
    _check_dynamic_overwrite_spec(spec, schema)
    return {
        _partition_record(keys, spec, schema)
        for _, rows, *_, keys in sinked_files
        if rows > 0
    }


def _dynamic_overwrite_filter(
    table_metadata: TableMetadata, partitions: set[Record]
) -> BooleanExpression:
    """Match the rows of `partitions` (of the default spec), or more with a bucket."""
    from pyiceberg.expressions import AlwaysFalse, AlwaysTrue, Or

    spec = table_metadata.spec()
    if not spec.fields:
        # An unpartitioned table is one partition.
        return AlwaysTrue() if partitions else AlwaysFalse()
    partitions = {_without_buckets(spec, partition) for partition in partitions}
    filters = list(_partition_filters(table_metadata, partitions).values())
    if not filters:
        return AlwaysFalse()
    if len(filters) == 1:
        return filters[0]
    return Or(*filters)


def _without_buckets(spec: PartitionSpec, partition: Record) -> Record:
    """The same for partitions that differ only in their non-null buckets."""
    from pyiceberg.transforms import BucketTransform
    from pyiceberg.typedef import Record

    return Record(
        *(
            0
            if partition[i] is not None and isinstance(field.transform, BucketTransform)
            else partition[i]
            for i, field in enumerate(spec.fields)
        )
    )


def _dynamic_overwrite_predicate(
    table_metadata: TableMetadata, partitions: set[Record]
) -> pl.Expr | None:
    """
    The rows of `partitions` (of the default spec), or None if the filter is exact.

    Iceberg filters cannot express a bucket: the predicate adds its hash.
    """
    from pyiceberg.transforms import BucketTransform

    import polars as pl
    from polars.io.iceberg._delete import _exact_filter, _filter_predicate

    spec = table_metadata.spec()
    schema = table_metadata.schema()
    buckets = [
        (i, field)
        for i, field in enumerate(spec.fields)
        if isinstance(field.transform, BucketTransform)
    ]
    if not any(p[i] is not None for p in partitions for i, _ in buckets):
        return None

    values_of: dict[Record, set[tuple[Any, ...]]] = {}
    for partition in partitions:
        values = tuple(partition[i] for i, _ in buckets)
        values_of.setdefault(_without_buckets(spec, partition), set()).add(values)
    # Filters do not share subexpressions: hash per set of bucket values, or per value
    # if there are fewer of those.
    by_set: dict[frozenset[tuple[Any, ...]], list[BooleanExpression]] = {}
    by_value: dict[frozenset[tuple[Any, ...]], list[BooleanExpression]] = {}
    filters = _partition_filters(table_metadata, set(values_of))
    for partition, row_filter in filters.items():
        by_set.setdefault(frozenset(values_of[partition]), []).append(row_filter)
        for values in values_of[partition]:
            by_value.setdefault(frozenset([values]), []).append(row_filter)
    by_values = by_set if len(by_set) <= len(by_value) else by_value

    predicates = []
    for bucket_values, row_filters in by_values.items():
        condition = pl.any_horizontal(
            _filter_predicate(schema, _exact_filter(schema, f)) for f in row_filters
        )
        # The row filter has the null buckets, which are the same for all values.
        first = next(iter(bucket_values))
        hashed = [i for i, value in enumerate(first) if value is not None]
        hashes = []
        for i in hashed:
            field = buckets[i][1]
            bucket = _bucket_transform_expr(
                _iceberg_source_expr(schema, field.source_id),
                schema.find_field(field.source_id).field_type,
                field.transform.num_buckets,  # type: ignore[attr-defined]
            )
            assert bucket is not None
            hashes.append(bucket.cast(pl.Int64).alias(str(i)))
        if len(hashes) == 1:
            condition &= hashes[0].is_in(
                [values[hashed[0]] for values in bucket_values]
            )
        elif hashes:
            written = pl.Series(
                [{str(i): values[i] for i in hashed} for values in bucket_values],
                dtype=pl.Struct({str(i): pl.Int64 for i in hashed}),
            )
            condition &= pl.struct(hashes).is_in(written.implode())
        predicates.append(condition)
    return pl.any_horizontal(predicates)


def _partition_filters(
    table_metadata: TableMetadata, partitions: set[Record]
) -> dict[Record, BooleanExpression]:
    """Per partition, a filter on its source columns: wider for a non-null bucket."""
    from pyiceberg.expressions import (
        AlwaysTrue,
        And,
        EqualTo,
        GreaterThanOrEqual,
        IsNull,
        LessThanOrEqual,
        Reference,
    )
    from pyiceberg.transforms import BucketTransform, TimeTransform, TruncateTransform

    spec = table_metadata.spec()
    schema = table_metadata.schema()
    sources = [
        (
            schema.find_column_name(field.source_id),
            schema.find_field(field.source_id).field_type,
            field.transform,
        )
        for field in spec.fields
    ]

    filters: dict[Record, BooleanExpression] = {}
    for partition in partitions:
        predicates: list[BooleanExpression] = []
        for i, (name, source_type, transform) in enumerate(sources):
            assert name is not None
            value = partition[i]
            if value is None:
                predicates.append(IsNull(Reference(name)))  # type: ignore[call-arg]
            elif isinstance(transform, BucketTransform):
                # The predicate of `_dynamic_overwrite_predicate` has the hash.
                pass
            elif isinstance(transform, TimeTransform):
                first, last = _time_partition_range(transform, source_type, value)
                predicates += [
                    GreaterThanOrEqual(Reference(name), first),  # type: ignore[arg-type, call-arg]
                    LessThanOrEqual(Reference(name), last),  # type: ignore[arg-type, call-arg]
                ]
            elif isinstance(transform, TruncateTransform):
                predicates += _truncate_partition_filter(
                    name, source_type, transform.width, value
                )
            else:
                predicates.append(EqualTo(Reference(name), value))  # type: ignore[call-arg]
        filters[partition] = (
            AlwaysTrue()
            if not predicates
            else And(*predicates)
            if len(predicates) > 1
            else predicates[0]
        )
    return filters


def _truncate_partition_filter(
    name: str, source_type: IcebergType, width: int, value: Any
) -> list[BooleanExpression]:
    """The source values of a truncate partition."""
    from pyiceberg.expressions import (
        EqualTo,
        GreaterThanOrEqual,
        LessThanOrEqual,
        Reference,
        StartsWith,
    )
    from pyiceberg.types import IntegerType, LongType

    if isinstance(source_type, (IntegerType, LongType)):
        bits = 32 if isinstance(source_type, IntegerType) else 64
        # Writers wrap the values just above the minimum into a key that is no
        # multiple of the width.
        first = value if value % width == 0 else value - 2**bits
        return [
            GreaterThanOrEqual(Reference(name), max(first, -(2 ** (bits - 1)))),  # type: ignore[arg-type, call-arg]
            LessThanOrEqual(
                Reference(name), min(first + width - 1, 2 ** (bits - 1) - 1)
            ),  # type: ignore[arg-type, call-arg]
        ]
    # A string or binary value shorter than the width is its own partition.
    if len(value) < width:
        return [EqualTo(Reference(name), value)]  # type: ignore[call-arg]
    return [StartsWith(Reference(name), value)]  # type: ignore[call-arg]


def _may_hold_partitions(
    table_metadata: TableMetadata, partitions: set[Record]
) -> Callable[[DataFile], bool]:
    """Whether a data file may hold rows of `partitions`, from its partition value.

    A file of the default spec is in its partition, unless a truncate key wrapped at the
    minimum (its width can change with type promotion). Such a file, and a file of an
    older spec with the same bucket fields, is in their buckets.
    """
    from uuid import UUID

    from pyiceberg.transforms import BucketTransform, TruncateTransform
    from pyiceberg.types import IntegerType, LongType

    spec = table_metadata.spec()
    schema = table_metadata.schema()

    def plain(value: Any) -> Any:
        # Manifests give UUID values, the sink bytes.
        return value.bytes if isinstance(value, UUID) else value

    def key_of(record: Record) -> tuple[Any, ...]:
        return tuple(plain(record[i]) for i in range(len(record)))

    written = {key_of(p) for p in partitions}
    widths = [
        field.transform.width
        if isinstance(field.transform, TruncateTransform)
        and isinstance(schema.find_type(field.source_id), (IntegerType, LongType))
        else None
        for field in spec.fields
    ]
    buckets = [
        (i, field.source_id, field.transform.num_buckets)  # type: ignore[attr-defined]
        for i, field in enumerate(spec.fields)
        if isinstance(field.transform, BucketTransform)
    ]
    # Spec id -> positions of the same bucket fields, and their written values.
    known: dict[int, tuple[list[int], set[tuple[Any, ...]]]] = {}

    def may_hold(data_file: DataFile) -> bool:
        spec_id = data_file.spec_id
        if spec_id == table_metadata.default_spec_id:
            key = key_of(data_file.partition)
            wrapped = any(
                w is not None and v is not None and v % w != 0
                for v, w in zip(key, widths, strict=True)
            )
            if not wrapped:
                return key in written
        if spec_id not in known:
            fields = table_metadata.specs()[spec_id].fields
            pairs = [
                (i, j)
                for j, field in enumerate(fields)
                for i, source_id, n in buckets
                if isinstance(field.transform, BucketTransform)
                and field.source_id == source_id
                and field.transform.num_buckets == n
            ]
            values = {tuple(p[i] for i, _ in pairs) for p in partitions}
            known[spec_id] = ([j for _, j in pairs], values)
        positions, values = known[spec_id]
        return not positions or (
            tuple(data_file.partition[j] for j in positions) in values
        )

    return may_hold


def _time_partition_range(
    transform: TimeTransform[Any], source_type: IcebergType, value: int
) -> tuple[int, int]:
    """The first and last source value of a time partition, in days or microseconds."""
    from calendar import monthrange
    from datetime import date

    from pyiceberg.transforms import HourTransform, MonthTransform, YearTransform
    from pyiceberg.types import DateType
    from pyiceberg.utils.datetime import date_to_days, days_to_date

    try:
        if isinstance(transform, YearTransform):
            first = date(1970 + value, 1, 1)
            last = date(1970 + value, 12, 31)
        elif isinstance(transform, MonthTransform):
            year, month = 1970 + value // 12, value % 12 + 1
            first = date(year, month, 1)
            last = date(year, month, monthrange(year, month)[1])
        else:
            is_hour = isinstance(transform, HourTransform)
            first = last = days_to_date(value // 24 if is_hour else value)
    except (ValueError, OverflowError):
        msg = (
            "partition_overwrite='dynamic' only supports dates in the years 1 to 9999, "
            f"got {transform} partition {value}"
        )
        raise NotImplementedError(msg) from None

    if isinstance(transform, HourTransform):
        hour = 3_600_000_000
        return value * hour, (value + 1) * hour - 1
    if isinstance(source_type, DateType):
        return date_to_days(first), date_to_days(last)
    day = 86_400_000_000
    return date_to_days(first) * day, (date_to_days(last) + 1) * day - 1


def _check_dynamic_overwrite_spec(spec: PartitionSpec, schema: Schema) -> None:
    from pyiceberg.transforms import (
        BucketTransform,
        IdentityTransform,
        TimeTransform,
        TruncateTransform,
    )
    from pyiceberg.types import DoubleType, FloatType, UUIDType

    from polars.io.iceberg._delete import _under_optional_struct

    # The sink refuses the transforms and source types it cannot write.
    supported = (IdentityTransform, TimeTransform, BucketTransform, TruncateTransform)
    for field in spec.fields:
        source_type = schema.find_field(field.source_id).field_type
        if not isinstance(field.transform, supported):
            msg = (
                "partition_overwrite='dynamic' does not support the partition "
                f"transform {field.transform} (partition field '{field.name}')"
            )
            raise NotImplementedError(msg)
        # NaN partition values cannot be matched with `EqualTo`.
        if isinstance(source_type, (FloatType, DoubleType)):
            msg = (
                "partition_overwrite='dynamic' does not support floating-point "
                f"partition source columns (partition field '{field.name}')"
            )
            raise NotImplementedError(msg)
        # PyIceberg 0.12 never matches uuid partition values (#31695), but a bucket is
        # an integer.
        if isinstance(source_type, UUIDType) and not isinstance(
            field.transform, BucketTransform
        ):
            msg = (
                "partition_overwrite='dynamic' does not support uuid partition "
                f"source columns (partition field '{field.name}')"
            )
            raise NotImplementedError(msg)
        # PyIceberg has no nanosecond literals.
        if type(source_type).__name__ in {"TimestampNanoType", "TimestamptzNanoType"}:
            msg = (
                "partition_overwrite='dynamic' does not support nanosecond "
                f"timestamp partition source columns (partition field '{field.name}')"
            )
            raise NotImplementedError(msg)
        # A null optional ancestor makes the source column null, which
        # `IsNull` does not match.
        if _under_optional_struct(schema, field.source_id):
            msg = (
                "partition_overwrite='dynamic' does not support partition source "
                f"columns nested within an optional struct (partition field "
                f"'{field.name}')"
            )
            raise NotImplementedError(msg)


def _add_files(
    transaction: Transaction,
    data_files: list[DataFile],
    snapshot_properties: dict[str, str],
    branch: str = "main",
) -> None:
    with transaction.update_snapshot(
        snapshot_properties=snapshot_properties, branch=branch
    ).fast_append() as append_files:
        for data_file in data_files:
            append_files.append_data_file(data_file)


def _delete_dir(io: FileIO, location: str) -> None:
    """Delete the directory `location` and everything under it, if it exists."""
    from pyiceberg.io.pyarrow import PyArrowFileIO

    uri = urlparse(location)
    # FileIOs drop a query or fragment, and fsspec expands globs: both widen the delete
    if any(c in location for c in "?#*["):
        msg = f"not deleting '{location}': it has one of the characters ?#*["
        raise ValueError(msg)

    if isinstance(io, PyArrowFileIO):
        from pyarrow.fs import FileType

        scheme, netloc, path = io.parse_location(location)
        path = path.rstrip("/")
        fs = io.fs_by_scheme(scheme, netloc)
        if fs.get_file_info(path).type != FileType.NotFound:
            fs.delete_dir(path)
        return

    from pyiceberg.io.fsspec import FsspecFileIO

    if isinstance(io, FsspecFileIO):
        fs = io.get_fs(uri.scheme or "file", uri.hostname)
        with contextlib.suppress(FileNotFoundError):
            fs.rm(location, recursive=True)
        return

    msg = f"deleting a directory with {type(io).__name__}"
    raise NotImplementedError(msg)


def _partition_key_exprs(
    spec: PartitionSpec, schema: Schema, source_schema: pa.Schema | None = None
) -> list[pl.Expr] | None:
    """Partition keys of the data, written with `schema`."""
    if not spec.fields:
        return None

    from pyiceberg.transforms import (
        BucketTransform,
        DayTransform,
        HourTransform,
        IdentityTransform,
        MonthTransform,
        TruncateTransform,
        YearTransform,
    )
    from pyiceberg.types import (
        BinaryType,
        DateType,
        DoubleType,
        FloatType,
        IntegerType,
        LongType,
        StringType,
        TimeType,
    )

    import polars as pl

    reserved_names = {field.name for field in schema.fields}
    if source_schema is not None:
        reserved_names.update(source_schema.names)
    exprs: list[pl.Expr] = []

    for field in spec.fields:
        source_field = schema.find_field(field.source_id)
        source_type = source_field.field_type
        transform = field.transform
        expr = _iceberg_source_expr(schema, field.source_id)

        # The keys are the partition values (see `_partition_record`).
        if isinstance(transform, IdentityTransform):
            if isinstance(source_type, (FloatType, DoubleType)):
                # Iceberg keeps signed zeros apart, Polars' grouping does not. NaNs
                # are one partition.
                value = expr.cast(pl.Float64)
                expr = (
                    pl.when(value.is_nan())
                    .then(pl.lit(0x7FF8000000000000, pl.Int64))
                    .otherwise(value.reinterpret(dtype=pl.Int64))
                )
            elif isinstance(source_type, DateType):
                expr = expr.cast(pl.Date).to_physical()
            elif isinstance(source_type, TimeType):
                expr = expr.cast(pl.Time).to_physical() // 1000
            elif type(source_type).__name__ in {
                "TimestampType",
                "TimestamptzType",
            }:
                expr = expr.dt.cast_time_unit("us").to_physical()
            elif type(source_type).__name__ in {
                "TimestampNanoType",
                "TimestamptzNanoType",
            }:
                expr = expr.dt.cast_time_unit("ns").to_physical()
        elif isinstance(transform, (YearTransform, MonthTransform)):
            key = _temporal_transform_expr(expr, source_type, transform)
            # A date that Polars has no year for is not in the null partition.
            expr = pl.when(expr.is_not_null()).then(key.fill_null(_NO_YEAR))
        elif isinstance(transform, (DayTransform, HourTransform)):
            expr = _temporal_transform_expr(expr, source_type, transform)
        elif isinstance(transform, TruncateTransform):
            if isinstance(source_type, (IntegerType, LongType)):
                # The key wraps at the width of the source type.
                expr = expr.cast(
                    pl.Int64 if isinstance(source_type, LongType) else pl.Int32
                )
                expr = expr - expr % transform.width
            elif isinstance(source_type, StringType):
                expr = expr.str.slice(0, transform.width)
            elif isinstance(source_type, BinaryType):
                expr = expr.bin.slice(0, transform.width)
            else:
                msg = (
                    "sink to Iceberg table with "
                    f"'{transform}' partition transform on '{source_type}'"
                )
                raise NotImplementedError(msg)
        elif isinstance(transform, BucketTransform):
            bucket = _bucket_transform_expr(expr, source_type, transform.num_buckets)
            if bucket is None:
                msg = (
                    "sink to Iceberg table with "
                    f"'{transform}' partition transform on '{source_type}'"
                )
                raise NotImplementedError(msg)
            expr = bucket
        else:
            msg = f"sink to Iceberg table with '{transform}' partition transform"
            raise NotImplementedError(msg)

        key_name = f"__POLARS_ICEBERG_PARTITION_{field.field_id}"
        while key_name in reserved_names:
            key_name += "_"
        reserved_names.add(key_name)
        exprs.append(expr.alias(key_name))

    return exprs


def _create_table_schema(
    schema: pl.Schema,
    *,
    required: Collection[str] = (),
    context: str = "create_if_not_exists",
    with_data: bool = True,
) -> tuple[Schema, dict[str, pl.DataType]]:
    """Iceberg schema of a table created from `schema`.

    Also returns the casts that make the data match the table schema, all of which
    are lossless. Raises if a column has no lossless Iceberg equivalent. The
    top-level columns in `required` become required fields; `context` starts the
    error message. Without data (`with_data=False`), map keys may widen too.
    """
    from itertools import count

    from pyiceberg.schema import Schema
    from pyiceberg.types import (
        BinaryType,
        BooleanType,
        DateType,
        DecimalType,
        DoubleType,
        FloatType,
        IntegerType,
        ListType,
        LongType,
        MapType,
        NestedField,
        StringType,
        StructType,
        TimestampType,
        TimestamptzType,
        TimeType,
    )

    import polars as pl

    field_ids = count(1)
    unsupported: list[str] = []

    def contains_time(dtype: PolarsDataType) -> bool:
        if dtype == pl.Time:
            return True
        if isinstance(dtype, (pl.List, pl.Array)):
            return contains_time(dtype.inner)
        if isinstance(dtype, pl.Struct):
            return any(contains_time(field.dtype) for field in dtype.fields)
        if isinstance(dtype, pl.Map):
            return contains_time(dtype.key) or contains_time(dtype.value)
        return False

    def convert(
        dtype: PolarsDataType, path: str
    ) -> tuple[IcebergType, pl.DataType] | None:
        if dtype == pl.Boolean:
            return BooleanType(), pl.Boolean()
        if dtype in (pl.Int8, pl.Int16, pl.Int32, pl.UInt8, pl.UInt16):
            return IntegerType(), pl.Int32()
        if dtype in (pl.Int64, pl.UInt32):
            return LongType(), pl.Int64()
        if dtype in (pl.Float16, pl.Float32):
            return FloatType(), pl.Float32()
        if dtype == pl.Float64:
            return DoubleType(), pl.Float64()
        if isinstance(dtype, pl.Decimal):
            if not 0 <= dtype.scale <= dtype.precision <= 38:
                unsupported.append(
                    f"'{path}' ({dtype}): an Iceberg decimal has a precision of at "
                    "most 38 and a scale of at most its precision"
                )
                return None
            return DecimalType(dtype.precision, dtype.scale), dtype
        if dtype in (pl.String, pl.Categorical, pl.Enum):
            return StringType(), pl.String()
        if dtype == pl.Binary:
            return BinaryType(), pl.Binary()
        if dtype == pl.Date:
            return DateType(), pl.Date()
        if dtype == pl.Time:
            # Microsecond precision, like any Iceberg time column.
            return TimeType(), pl.Time()
        if isinstance(dtype, pl.Datetime):
            if dtype.time_unit == "ns":
                unsupported.append(
                    f"'{path}' ({dtype}): Iceberg timestamps have microsecond "
                    "precision, cast to Datetime('us')"
                )
                return None
            # A time zone is only a display setting: the instants are preserved.
            if dtype.time_zone is None:
                return TimestampType(), pl.Datetime("us")
            return TimestamptzType(), pl.Datetime("us", "UTC")
        if isinstance(dtype, (pl.List, pl.Array)):
            element_id = next(field_ids)
            if (inner := convert(dtype.inner, f"{path}[]")) is None:
                return None
            element_type, element_dtype = inner
            return (
                ListType(element_id, element_type, element_required=False),
                pl.List(element_dtype),
            )
        if isinstance(dtype, pl.Map):
            key_id, value_id = next(field_ids), next(field_ids)
            key = convert(dtype.key, f"{path}.key")
            value = convert(dtype.value, f"{path}.value")
            if key is None or value is None:
                return None
            if with_data and key[1] != dtype.key:
                unsupported.append(
                    f"'{path}' ({dtype}): Polars cannot cast map keys to {key[1]}; "
                    "convert them with `map.entries()`, a cast and `list.to_map()`"
                )
                return None
            if with_data and contains_time(dtype.key):
                # Iceberg stores times in microseconds: keys could merge
                unsupported.append(
                    f"'{path}' ({dtype}): the keys hold nanosecond times, which "
                    "Iceberg stores in microseconds, so distinct keys could merge"
                )
                return None
            return (
                MapType(key_id, key[0], value_id, value[0], value_required=False),
                pl.Map(key[1], value[1]),
            )
        if isinstance(dtype, pl.Struct):
            fields, struct_fields = [], []
            for field in dtype.fields:
                field_id = next(field_ids)
                if (inner := convert(field.dtype, f"{path}.{field.name}")) is None:
                    continue
                fields.append(NestedField(field_id, field.name, inner[0]))
                struct_fields.append(pl.Field(field.name, inner[1]))
            if len(struct_fields) < len(dtype.fields):
                return None
            return StructType(*fields), pl.Struct(struct_fields)

        unsupported.append(f"'{path}' ({dtype})")
        return None

    fields, casts = [], {}
    for name, dtype in schema.items():
        field_id = next(field_ids)
        if (converted := convert(dtype, name)) is None:
            continue
        iceberg_type, cast_dtype = converted
        fields.append(
            NestedField(field_id, name, iceberg_type, required=name in required)
        )
        if cast_dtype != dtype:
            casts[name] = cast_dtype

    if unsupported:
        columns = ", ".join(unsupported)
        msg = f"{context}: columns without a lossless Iceberg type: {columns}"
        raise TypeError(msg)

    return Schema(*fields), casts


def _sort_key_exprs(
    schema: Schema, sort_order: SortOrder, input_schema: pl.Schema
) -> tuple[list[pl.Expr], list[bool], list[bool]]:
    from pyiceberg.table.sorting import NullOrder, SortDirection
    from pyiceberg.transforms import (
        BucketTransform,
        DayTransform,
        HourTransform,
        IdentityTransform,
        MonthTransform,
        TruncateTransform,
        VoidTransform,
        YearTransform,
    )
    from pyiceberg.types import (
        BinaryType,
        DecimalType,
        DoubleType,
        FloatType,
        IntegerType,
        LongType,
        StringType,
        StructType,
    )

    import polars as pl

    exprs: list[pl.Expr] = []
    descending: list[bool] = []
    nulls_last: list[bool] = []
    sort_order.check_compatible(schema)

    for field in sort_order.fields:
        accessor = schema.accessor_for_field(field.source_id)
        source_field = schema.fields[accessor.position]
        input_type = input_schema.get(source_field.name)
        while input_type is not None and accessor.inner is not None:
            accessor = accessor.inner
            source_struct = source_field.field_type
            assert isinstance(source_struct, StructType)
            source_field = source_struct.fields[accessor.position]
            input_type = (
                pl.Schema(dict(input_type)).get(source_field.name)
                if isinstance(input_type, pl.Struct)
                else None
            )
        if input_type is None or input_type == pl.Null:
            continue

        source_type = schema.find_field(field.source_id).field_type
        transform = field.transform
        expr = _iceberg_source_expr(schema, field.source_id)

        if isinstance(transform, IdentityTransform):
            if isinstance(source_type, (FloatType, DoubleType)):
                value = expr.cast(pl.Float64)
                bits = value.reinterpret(dtype=pl.Int64)
                # Iceberg distinguishes signed zero and places negative NaNs first.
                bits = (
                    pl.when(value.is_nan())
                    .then(
                        pl.when(bits < 0).then(-(1 << 51)).otherwise(0x7FF8000000000000)
                    )
                    .otherwise(bits)
                )
                expr = bits ^ pl.when(bits < 0).then((1 << 63) - 1).otherwise(0)
        elif isinstance(
            transform, (YearTransform, MonthTransform, DayTransform, HourTransform)
        ):
            expr = _temporal_transform_expr(expr, source_type, transform)
        elif isinstance(transform, TruncateTransform):
            if isinstance(source_type, (IntegerType, LongType, DecimalType)):
                # The quotient preserves ordering and ties without truncation overflow.
                expr = expr.to_physical() // transform.width
            elif isinstance(source_type, StringType):
                expr = expr.str.slice(0, transform.width)
            elif isinstance(source_type, BinaryType):
                expr = expr.bin.slice(0, transform.width)
            else:
                msg = f"Iceberg sort transform '{transform}' on '{source_type}'"
                raise NotImplementedError(msg)
        elif isinstance(transform, BucketTransform):
            bucket = _bucket_transform_expr(expr, source_type, transform.num_buckets)
            if bucket is None:
                msg = f"Iceberg sort transform '{transform}' on '{source_type}'"
                raise NotImplementedError(msg)
            expr = bucket
        elif isinstance(transform, VoidTransform):
            continue
        else:
            msg = f"Iceberg sort transform '{transform}'"
            raise NotImplementedError(msg)

        exprs.append(expr)
        descending.append(field.direction is SortDirection.DESC)
        nulls_last.append(field.null_order is NullOrder.NULLS_LAST)

    return exprs, descending, nulls_last


def _check_snapshot_properties(snapshot_properties: Any) -> None:
    # Snapshot summary values are strings in the Iceberg spec.
    if snapshot_properties is None:
        return
    if not isinstance(snapshot_properties, dict):
        msg = (
            "snapshot_properties must be a dict, "
            f"got {type(snapshot_properties).__name__}"
        )
        raise TypeError(msg)
    for key, value in snapshot_properties.items():
        if not isinstance(key, str) or not isinstance(value, str):
            msg = (
                f"snapshot_properties[{key!r}] must be a str mapped to a str, "
                f"got {type(key).__name__}: {type(value).__name__}"
            )
            raise TypeError(msg)


# A sink state's catalog class module and qualname, catalog name and properties, and
# the caller's catalog, if any.
_SinkCatalogFields: TypeAlias = tuple[
    str | None, str | None, str, dict[str, Any], "pyiceberg.catalog.Catalog | None"
]


def _sink_catalog_fields(
    target: str | pyiceberg.table.Table,
    catalog: pyiceberg.catalog.Catalog | IcebergCatalogConfig | None,
) -> _SinkCatalogFields:
    """The catalog fields of a sink to `target` through `catalog`, or its catalog."""
    catalog_instance: pyiceberg.catalog.Catalog | None
    if isinstance(target, str):
        catalog_config, catalog_instance = (
            IcebergCatalogConfig._from_api_parameter_or_environment_default(
                catalog,
                fn_name="sink_iceberg",
            )
        )
    else:
        catalog_config = IcebergCatalogConfig.from_catalog(target.catalog)
        catalog_instance = target.catalog

    from pyiceberg.catalog.noop import NoopCatalog

    if catalog_config.class_ is NoopCatalog:
        msg = (
            "cannot sink to static Iceberg table: "
            f"{type(target) = }, {getattr(target, 'catalog', None) = }"
        )
        raise TypeError(msg)

    return (
        catalog_config.class_.__module__,
        catalog_config.class_.__qualname__,
        catalog_config.name,
        dict(catalog_config.properties),
        catalog_instance,
    )


@dataclass(kw_only=True)
class IcebergSinkState:
    # `None` means these will be lazily resolved using the catalog_name
    py_catalog_class_module: str | None
    py_catalog_class_qualname: str | None

    catalog_name: str
    catalog_properties: dict[str, Any]

    table_name: str
    mode: Literal["append", "overwrite"]
    schema_mode: Literal["merge", "overwrite"] | None
    # Rows deleted by `mode="overwrite"`. None deletes all rows.
    # A `pl.Expr` is converted when the sink is resolved.
    overwrite_filter: BooleanExpression | pl.Expr | None
    dynamic_partition_overwrite: bool
    create_if_not_exists: bool
    create_namespace_if_not_exists: bool
    snapshot_properties: dict[str, str]
    iceberg_storage_properties: StorageOptionsDict
    compression: ParquetCompression
    compression_level: int | None
    row_group_size: int | None
    maintain_order: bool

    sink_uuid_str: str

    # A `StagedTable` is created by the commit, with the written data.
    table_: NoPickleOption[pyiceberg.table.Table]
    # The caller's catalog, used before rebuilding one from the properties.
    catalog_: NoPickleOption[pyiceberg.catalog.Catalog]
    source_schema: pa.Schema | None
    sort_order_id: int | None
    # The partition spec of the partition keys.
    partition_spec_id: int | None
    # The table and schema the files were written for: a commit onto others refuses.
    table_uuid: str | None
    schema_id: int | None
    # Pinned under schema evolution, whose new field ids follow it.
    last_column_id: int | None
    # Commit only while the table has no snapshot (filling a table just created).
    require_empty_table: bool
    # The branch the commit extends.
    branch: str
    commit_result_df: NoPickleOption[pl.DataFrame]
    # The directories of the executions of the state's one attach, one per resolve,
    # until a commit lands. Shared with the engine's copy, as `commit_result_df`.
    write_dirs: _WriteDirs | None
    # Data files the commit replaces, instead of appending or overwriting.
    replace_files: _SinkReplaceFiles | None = None
    # The sink's files are committed with those of the other sinks that have the same
    # `sink_uuid_str`, not by `commit()`. For engines, which can't read `replace_files`.
    grouped_commit: bool = False
    # Set once `commit()` knows its commit landed (or was already committed).
    committed: bool = False

    @staticmethod
    def new(
        target: str | pyiceberg.table.Table,
        *,
        mode: Literal["append", "overwrite"] = "append",
        schema_mode: Literal["merge", "overwrite"] | None = None,
        overwrite_filter: pl.Expr | BooleanExpression | str | None = None,
        partition_overwrite: Literal["dynamic"] | None = None,
        create_if_not_exists: bool = False,
        create_namespace_if_not_exists: bool = False,
        snapshot_properties: dict[str, str] | None = None,
        catalog: pyiceberg.catalog.Catalog | IcebergCatalogConfig | str | None = None,
        storage_options: StorageOptionsDict | None = None,
        compression: ParquetCompression = "zstd",
        compression_level: int | None = None,
        row_group_size: int | None = None,
        maintain_order: bool = True,
        replace_files: _SinkReplaceFiles | None = None,
        branch: str = "main",
    ) -> IcebergSinkState:
        if branch != "main" and (schema_mode is not None or create_if_not_exists):
            msg = "only a branch of an existing table can be written, with its schema"
            raise NotImplementedError(msg)

        if schema_mode == "overwrite" and mode != "overwrite":
            msg = "schema_mode='overwrite' requires mode='overwrite'"
            raise ValueError(msg)

        if partition_overwrite not in (None, "dynamic"):
            msg = f"invalid partition_overwrite: {partition_overwrite!r}"
            raise ValueError(msg)

        if overwrite_filter is not None or partition_overwrite is not None:
            if mode != "overwrite":
                msg = (
                    "overwrite_filter and partition_overwrite require mode='overwrite'"
                )
                raise ValueError(msg)
            if overwrite_filter is not None and partition_overwrite is not None:
                msg = "overwrite_filter and partition_overwrite are mutually exclusive"
                raise ValueError(msg)
            if schema_mode == "overwrite":
                msg = (
                    "schema_mode='overwrite' cannot be combined with overwrite_filter "
                    "or partition_overwrite"
                )
                raise ValueError(msg)

        if isinstance(overwrite_filter, str):
            from pyiceberg.expressions.parser import parse

            overwrite_filter = parse(overwrite_filter)

        import polars as pl

        if isinstance(overwrite_filter, pl.Expr) and not isinstance(target, str):
            # Fail early when the table is available.
            overwrite_filter = predicate_to_pyiceberg_delete_filter(
                overwrite_filter, target
            )

        if create_if_not_exists and not isinstance(target, str):
            msg = "create_if_not_exists=True requires a table identifier as `target`"
            raise TypeError(msg)

        if create_namespace_if_not_exists and not create_if_not_exists:
            msg = (
                "create_namespace_if_not_exists=True requires create_if_not_exists=True"
            )
            raise ValueError(msg)

        _check_snapshot_properties(snapshot_properties)

        if isinstance(catalog, str):
            if not isinstance(target, str):
                msg = "a catalog name requires a table identifier as `target`"
                raise TypeError(msg)
            # Only the name is kept: each process that loads the table, including
            # one that only commits, resolves it with its own resolver.
            catalog_fields: _SinkCatalogFields = (
                None,
                None,
                check_catalog_name(catalog),
                {},
                None,
            )
        else:
            catalog_fields = _sink_catalog_fields(target, catalog)
        (
            catalog_class_module,
            catalog_class_qualname,
            catalog_name,
            catalog_properties,
            catalog_instance,
        ) = catalog_fields

        return IcebergSinkState(
            py_catalog_class_module=catalog_class_module,
            py_catalog_class_qualname=catalog_class_qualname,
            catalog_name=catalog_name,
            catalog_properties=catalog_properties,
            table_name=target if isinstance(target, str) else ".".join(target.name()),
            mode=mode,
            schema_mode=schema_mode,
            overwrite_filter=overwrite_filter,
            dynamic_partition_overwrite=partition_overwrite == "dynamic",
            create_if_not_exists=create_if_not_exists,
            create_namespace_if_not_exists=create_namespace_if_not_exists,
            snapshot_properties=dict(snapshot_properties or {}),
            iceberg_storage_properties=dict(storage_options or {}),
            compression=compression,
            compression_level=compression_level,
            row_group_size=row_group_size,
            maintain_order=maintain_order,
            sink_uuid_str=gen_uuid_v7().hex(),
            table_=NoPickleOption(target if not isinstance(target, str) else None),
            catalog_=NoPickleOption(_reusable_catalog(catalog_instance)),
            source_schema=None,
            sort_order_id=None,
            partition_spec_id=None,
            table_uuid=None,
            schema_id=None,
            last_column_id=None,
            require_empty_table=False,
            branch=branch,
            commit_result_df=NoPickleOption(),
            write_dirs=None,
            replace_files=replace_files,
            grouped_commit=isinstance(replace_files, _CompactFiles),
        )

    @staticmethod
    def new_create(
        transaction: CreateTableTransaction,
        *,
        storage_options: StorageOptionsDict | None = None,
    ) -> IcebergSinkState:
        """A sink that creates the staged table of `transaction` with the data.

        The create commits the data as the table's first snapshot, so a failed write
        leaves no table, and the data is never added to a table created meanwhile.
        """
        state = IcebergSinkState.new(
            transaction._table, mode="append", storage_options=storage_options
        )
        state.table_ = _StagedTableOption(transaction._table)
        return state

    @staticmethod
    def new_replace(
        replace: _ReplaceTable,
        *,
        storage_options: StorageOptionsDict | None = None,
    ) -> IcebergSinkState:
        """A sink that writes for the table `replace` makes, and commits `replace`.

        The data is the new table's: one commit replaces the table and adds it.
        """
        from pyiceberg.table import Table

        table = replace.table
        replaced = _replace_table_transaction(table, replace).table_metadata
        view = Table(
            table.name(),
            replaced,
            table.metadata_location,
            table.io,
            table.catalog,
            table.config,
        )
        return IcebergSinkState.new(
            view,
            mode="append",
            storage_options=storage_options,
            replace_files=replace,
        )

    def table(self) -> pyiceberg.table.Table:
        if self.table_.get() is None:
            catalog = self.catalog_.get()
            if catalog is None:
                class_module = self.py_catalog_class_module
                class_qualname = self.py_catalog_class_qualname

                if class_module is None and class_qualname is None:
                    # Only the catalog's name was kept: resolve it in this process.
                    catalog = resolve_catalog(self.catalog_name)
                elif class_module is None or class_qualname is None:
                    msg = (
                        "invalid Iceberg sink state: the catalog class module and "
                        "qualname must both be set, or both be None to resolve the "
                        f"catalog by name; found {class_module = }, {class_qualname = }"
                    )
                    raise ValueError(msg)
                else:
                    # The state was serialized: rebuild with the captured class.
                    module = importlib.import_module(class_module)
                    qualname_split = class_qualname.split(".")

                    catalog_class: type[pyiceberg.catalog.Catalog] = getattr(
                        module, qualname_split[0]
                    )

                    for part in qualname_split[1:]:
                        catalog_class = getattr(catalog_class, part)

                    catalog = catalog_class(
                        self.catalog_name, **self.catalog_properties
                    )
            self.table_.set(self._load_or_create_table(catalog))

        return self.table_.get()  # type: ignore[return-value]

    def _table_identifier(self) -> str | tuple[str, ...]:
        """The table in its catalog: maintenance keeps the parts of its name."""
        if isinstance(self.replace_files, _CompactFiles | _Procedure):
            # `table_name` would be split at the dots in a part
            return self.replace_files.identifier
        return self.table_name

    def _load_or_create_table(
        self, catalog: pyiceberg.catalog.Catalog
    ) -> pyiceberg.table.Table:
        from pyiceberg.exceptions import NoSuchTableError

        # Load first: this also runs at commit time, possibly in another process,
        # where the table normally exists already.
        try:
            return catalog.load_table(self._table_identifier())
        except NoSuchTableError:
            # the files were written for a table that is gone
            if not self.create_if_not_exists or self.table_uuid is not None:
                raise

        try:
            return self._create_table(catalog)
        except Exception:
            # The create may have landed with its response lost.
            try:
                return catalog.load_table(self.table_name)
            except NoSuchTableError:
                pass
            raise

    def _create_table(
        self, catalog: pyiceberg.catalog.Catalog
    ) -> pyiceberg.table.Table:
        from pyiceberg.exceptions import NoSuchNamespaceError

        # Tolerates a concurrent create of the same table.
        try:
            return catalog.create_table_if_not_exists(
                self.table_name, schema=self._get_source_schema()
            )
        except NoSuchNamespaceError:
            if not self.create_namespace_if_not_exists:
                raise

        _create_namespace_if_not_exists(
            catalog, catalog.namespace_from(self.table_name)
        )

        return catalog.create_table_if_not_exists(
            self.table_name, schema=self._get_source_schema()
        )

    def _get_converted_storage_options(self) -> dict[str, Any]:
        from polars.io.iceberg._plugin import _native_storage_options

        # The table's FileIO properties (e.g. catalog credentials), as for scans
        return (
            _native_storage_options(self.table(), self.iceberg_storage_properties) or {}
        )

    def attach_sink(self, lf: pl.LazyFrame) -> pl.LazyFrame:
        # one attach per state, recorded before anything can fail: cleanup owns only the
        # files of this attach's executions
        if self.write_dirs is not None:
            msg = "an Iceberg sink state can be attached only once"
            raise RuntimeError(msg)
        self.write_dirs = _WriteDirs()
        if self.create_if_not_exists:
            from pyiceberg.io.pyarrow import schema_to_pyarrow

            # Cast the data to match a table created from it, which can only have
            # Iceberg types.
            table_schema, casts = _create_table_schema(lf.collect_schema())
            if casts:
                lf = _cast_columns(lf, casts)
            self.source_schema = schema_to_pyarrow(
                table_schema, include_field_ids=False
            )
        elif self.schema_mode is not None:
            self.source_schema = lf.collect_schema().to_arrow()
        return wrap_ldf(lf._ldf.sink_iceberg(self))

    def _get_source_schema(self) -> pa.Schema:
        assert self.source_schema is not None
        return self.source_schema

    def _update_schema(self, transaction: Transaction) -> None:
        if self.schema_mode == "merge":
            with transaction.update_schema() as update:
                update.union_by_name(self._get_source_schema())
        elif self.schema_mode == "overwrite":
            with transaction.update_schema(allow_incompatible_changes=True) as update:
                update.set_identifier_fields()
                for field in transaction.table_metadata.schema().fields:
                    update.delete_column(field.name)

            with transaction.update_schema(allow_incompatible_changes=True) as update:
                update.union_by_name(self._get_source_schema())

    def _schemas_for_write(
        self, table: pyiceberg.table.Table
    ) -> tuple[Schema, pa.Schema]:
        from pyiceberg.io.pyarrow import pyarrow_to_schema, schema_to_pyarrow

        if self.schema_mode is None:
            return table.schema(), schema_to_pyarrow(table.schema())

        transaction = table.transaction()
        self._update_schema(transaction)
        evolved_schema = transaction.table_metadata.schema()
        source_schema = pyarrow_to_schema(
            self._get_source_schema(), name_mapping=evolved_schema.name_mapping
        )
        return evolved_schema, schema_to_pyarrow(source_schema)

    def _attach_resolved_sink(self, plf: PyLazyFrame) -> PyLazyFrame:
        from pyiceberg.table import TableProperties
        from pyiceberg.utils.properties import property_as_bool, property_as_int

        import polars as pl

        # this execution's own directory; a copy of the state (as on another worker) has
        # no list to record it in, and its cleanup deletes nothing
        write_dir = gen_uuid_v7().hex()
        if self.write_dirs is not None:
            self.write_dirs.dirs.append(write_dir)
        table = self.table()
        table_metadata = table.metadata
        table_properties = table_metadata.properties

        if isinstance(self.replace_files, _PositionDeletes):
            return self._attach_position_deletes(plf, table, write_dir)
        if isinstance(self.replace_files, _Procedure) or (
            isinstance(self.replace_files, _CompactFiles)
            and not self.replace_files.replace.data_files
        ):
            return self._attach_no_files(plf, write_dir)

        if self.schema_mode == "overwrite" and table.spec().fields:
            msg = "schema_mode='overwrite' is not supported for partitioned Iceberg tables"
            raise NotImplementedError(msg)

        sort_order = table.sort_order()
        if sort_order.fields and self.schema_mode == "overwrite":
            msg = "schema_mode='overwrite' is not supported for Iceberg tables with a sort order"
            raise NotImplementedError(msg)

        # Under schema evolution, the keys are of the data as written.
        schema, arrow_schema = self._schemas_for_write(table)
        partition_key_exprs = _partition_key_exprs(
            table.spec(), schema, self.source_schema
        )
        self.partition_spec_id = table.spec().spec_id
        self.table_uuid = str(table_metadata.table_uuid)
        self.schema_id = table_metadata.current_schema_id
        self.last_column_id = (
            table_metadata.last_column_id if self.schema_mode is not None else None
        )
        _check_branch(table_metadata, self.branch)

        if location_provider_impl := table_properties.get(
            TableProperties.WRITE_PY_LOCATION_PROVIDER_IMPL
        ):
            msg = (
                "sink to Iceberg table with custom location provider"
                f" '{location_provider_impl}'"
            )
            raise NotImplementedError(msg)

        object_storage_enabled = property_as_bool(
            table_properties,
            TableProperties.OBJECT_STORE_ENABLED,
            TableProperties.OBJECT_STORE_ENABLED_DEFAULT,
        )
        object_storage_partitioned_paths = (
            property_as_bool(
                table_properties,
                TableProperties.WRITE_OBJECT_STORE_PARTITIONED_PATHS,
                TableProperties.WRITE_OBJECT_STORE_PARTITIONED_PATHS_DEFAULT,
            )
            if object_storage_enabled
            else None
        )

        # Fail before writing any data.
        if self.mode == "overwrite" and self.replace_files is None:
            _check_overwrite_version(table)
        if self.dynamic_partition_overwrite:
            _check_dynamic_overwrite_spec(table.spec(), schema)
        if isinstance(self.overwrite_filter, pl.Expr):
            self.overwrite_filter = predicate_to_pyiceberg_delete_filter(
                self.overwrite_filter, table
            )
        elif self.overwrite_filter is not None:
            from pyiceberg.expressions.visitors import bind

            bind(schema, self.overwrite_filter, case_sensitive=True)
        if self.overwrite_filter is not None:
            from polars.io.iceberg._delete import _exact_filter, _filter_predicate

            _filter_predicate(
                table.schema(), _exact_filter(table.schema(), self.overwrite_filter)
            )

        lf = wrap_ldf(plf)
        self.sort_order_id = None
        if sort_order.fields:
            exprs, descending, nulls_last = _sort_key_exprs(
                schema, sort_order, lf.collect_schema()
            )
            if exprs:
                lf = lf.sort(
                    exprs,
                    descending=descending,
                    nulls_last=nulls_last,
                    maintain_order=self.maintain_order,
                )
            self.sort_order_id = sort_order.order_id

        approximate_bytes_per_file = 2 * 1024 * 1024 * 1024
        max_rows_per_file = (
            self.replace_files.max_rows_per_file
            if isinstance(self.replace_files, (_HandBack, _CompactFiles))
            else None
        )

        if v := property_as_int(
            properties=table_metadata.properties,
            property_name=TableProperties.WRITE_TARGET_FILE_SIZE_BYTES,
        ):
            estimated_compression_ratio = 4
            approximate_bytes_per_file = min(
                estimated_compression_ratio * v, (1 << 64) - 1
            )

        from polars.io.iceberg._credentials import renewing_credential_provider
        from polars.io.iceberg._plugin import _data_location

        storage_options, credential_provider = renewing_credential_provider(
            table,
            self._get_converted_storage_options(),
            self.iceberg_storage_properties,
            _data_location(table),
            # Only the name was kept: renewals resolve it too.
            catalog_name=(
                self.catalog_name if self.py_catalog_class_module is None else None
            ),
        )

        location = self.sink_base_path(
            object_storage_enabled=object_storage_enabled, write_dir=write_dir
        )
        if isinstance(self.replace_files, _HandBack):
            if object_storage_enabled:
                self.replace_files.shared_location = location
            else:
                self.replace_files.locations.append(location)

        # The provider is taken as `scan_parquet` does, untyped.
        return lf.sink_parquet(  # type: ignore[call-overload]
            pl.PartitionBy(
                _normalize_windows_iceberg_file_uri(location),
                file_path_provider=PlIcebergPathProviderConfig(
                    object_storage_partitioned_paths=object_storage_partitioned_paths
                ),
                key=partition_key_exprs,
                include_key=False if partition_key_exprs is not None else None,
                max_rows_per_file=max_rows_per_file,
                approximate_bytes_per_file=(
                    approximate_bytes_per_file if max_rows_per_file is None else None
                ),
            ),
            arrow_schema=arrow_schema,
            compression=self.compression,
            compression_level=self.compression_level,
            row_group_size=self.row_group_size,
            maintain_order=True if sort_order.fields else self.maintain_order,
            storage_options=storage_options,
            credential_provider=credential_provider,
            lazy=True,
        )._ldf

    def _attach_no_files(self, plf: PyLazyFrame, write_dir: str) -> PyLazyFrame:
        """Sink zero rows, for a state that only commits."""
        import polars as pl

        base_path = self.sink_base_path(
            object_storage_enabled=False, write_dir=write_dir
        )
        return (
            wrap_ldf(plf)
            .sink_parquet(
                pl.PartitionBy(
                    _normalize_windows_iceberg_file_uri(base_path),
                    # without a key, the sink would write a file without rows
                    key=pl.lit(0).alias("key"),
                ),
                lazy=True,
            )
            ._ldf
        )

    def _attach_position_deletes(
        self, plf: PyLazyFrame, table: pyiceberg.table.Table, write_dir: str
    ) -> PyLazyFrame:
        """Sink position delete files, one per value of the key column."""
        import pyarrow as pa
        from pyiceberg.table import TableProperties

        import polars as pl
        from polars.io.iceberg._credentials import renewing_credential_provider
        from polars.io.iceberg._plugin import _data_location
        from polars.io.iceberg._row_delta import _FILE_PATH_FIELD_ID, _POS_FIELD_ID

        assert isinstance(self.replace_files, _PositionDeletes)
        properties = table.metadata.properties
        if location_provider_impl := properties.get(
            TableProperties.WRITE_PY_LOCATION_PROVIDER_IMPL
        ):
            msg = (
                "position delete files for Iceberg table with custom location provider"
                f" '{location_provider_impl}'"
            )
            raise NotImplementedError(msg)
        # As in Iceberg Java: the delete codec first, then the data codec.
        codec = (
            properties.get("write.delete.parquet.compression-codec")
            or properties.get("write.parquet.compression-codec")
            or "zstd"
        ).lower()
        codec = {"lz4_raw": "lz4", "none": "uncompressed"}.get(codec, codec)
        if codec not in ("zstd", "gzip", "snappy", "lz4", "brotli", "uncompressed"):
            msg = f"unsupported Parquet compression codec '{codec}'"
            raise ValueError(msg)
        level = properties.get(
            "write.delete.parquet.compression-level",
            properties.get("write.parquet.compression-level"),
        )
        try:
            compression_level = None if level is None else int(level)
        except ValueError:
            msg = f"invalid Parquet compression level '{level}'"
            raise ValueError(msg) from None
        # Check again: the table may have been refreshed since.
        location = self.sink_base_path(
            object_storage_enabled=False, write_dir=write_dir
        )
        base = _normalize_windows_iceberg_file_uri(location)
        _check_delete_location(base)
        self.partition_spec_id = table.spec().spec_id
        self.table_uuid = str(table.metadata.table_uuid)
        self.schema_id = table.metadata.current_schema_id
        _check_branch(table.metadata, self.branch)
        arrow_schema = pa.schema(
            [
                pa.field(
                    "file_path",
                    pa.large_string(),
                    nullable=False,
                    metadata={"PARQUET:field_id": str(_FILE_PATH_FIELD_ID)},
                ),
                pa.field(
                    "pos",
                    pa.int64(),
                    nullable=False,
                    metadata={"PARQUET:field_id": str(_POS_FIELD_ID)},
                ),
            ]
        )
        storage_options, credential_provider = renewing_credential_provider(
            table,
            self._get_converted_storage_options(),
            self.iceberg_storage_properties,
            _data_location(table),
            catalog_name=(
                self.catalog_name if self.py_catalog_class_module is None else None
            ),
        )
        # not `base`: the FileIO that removes the files can't read it on Windows
        self.replace_files.locations.append(location)
        return (
            wrap_ldf(plf)
            .sink_parquet(  # type: ignore[call-overload]
                pl.PartitionBy(
                    base,
                    file_path_provider=PlIcebergPathProviderConfig(),
                    key=self.replace_files.key,
                    include_key=False,
                    approximate_bytes_per_file=None,
                ),
                arrow_schema=arrow_schema,
                compression=codec,
                compression_level=compression_level,
                row_group_size=self.row_group_size,
                maintain_order=True,
                storage_options=storage_options,
                credential_provider=credential_provider,
                lazy=True,
            )
            ._ldf
        )

    def committed_snapshot_id(self) -> int | None:
        """The id of the newest snapshot this sink committed, after `commit()`.

        None when the commit created no snapshot, or when that snapshot has expired.
        """
        return _committed_snapshot_id(self.table().metadata, self.sink_uuid_str)

    def commit(self, sinked_files: list[_IcebergSinkedFile]) -> pl.DataFrame:
        """Commit the sinked files to the table.

        A re-execution of the same sink invocation (same `sink_uuid_str`) is skipped
        while the snapshot it tagged is retained. It commits again once that snapshot
        has expired, or if the table is rolled back while the re-execution is in
        flight: no catalog requirement can detect the latter.
        """
        from pyiceberg.exceptions import CommitStateUnknownException

        import polars as pl
        import polars._utils.logging

        function_start_instant = perf_counter()
        verbose = polars._utils.logging.verbose()

        if verbose:
            eprint(f"IcebergSinkState[commit]: mode: '{self.mode}'")

        from polars.io.iceberg._credentials import renew_file_io

        table = self.table()
        # The manifests are written with the table's FileIO, whose vended credentials
        # may have expired while the data was written.
        renew_file_io(table)

        try:
            self._commit(table, sinked_files, verbose=verbose)
        except CommitStateUnknownException:
            self._keep_written_files()
            raise
        self.committed = True
        self._keep_written_files()

        self.commit_result_df.set(
            pl.DataFrame(
                {"metadata_path": table.metadata_location},
                schema={"metadata_path": pl.String},
                height=1,
            )
        )

        if verbose:
            total_elapsed = perf_counter() - function_start_instant
            eprint(
                f"IcebergSinkState[commit]: finished, total elapsed time: {total_elapsed:.3f}s"
            )

        return self.commit_result_df.get()  # type: ignore[return-value]

    def _commit(
        self,
        table: pyiceberg.table.Table,
        sinked_files: list[_IcebergSinkedFile],
        *,
        verbose: bool,
    ) -> None:
        from pyiceberg.exceptions import (
            CommitFailedException,
            ValidationException,
        )
        from pyiceberg.table import StagedTable, Table

        sinked_files = _sinked_files_for_commit(sinked_files)

        if isinstance(self.replace_files, _HandBack):
            # the engine resolved a copy of this state, which has the sort order
            self.replace_files.files = sinked_files
            self.replace_files.sort_order_id = self.sort_order_id
            return

        if isinstance(self.replace_files, _CompactFiles):
            msg = (
                "the groups of a compaction are committed together, not by their sinks"
            )
            raise RuntimeError(msg)  # noqa: TRY004

        if _already_committed(table.metadata, self.sink_uuid_str):
            if verbose:
                eprint("IcebergSinkState[commit]: already committed, skipping")
            return

        if isinstance(self.replace_files, _RewriteManifests):
            from polars.io.iceberg._maintenance import rewrite_manifests

            rewritten, _ = rewrite_manifests(
                table,
                spec_id=self.replace_files.spec_id,
                commit_uuid=self.sink_uuid_str,
            )
            if rewritten:
                table.refresh()
            return

        if isinstance(self.replace_files, _ExpireSnapshots):
            from polars.io.iceberg._maintenance import expire_snapshots

            # no one gets the counts or a warning from here: files that stay fail it
            deleted = expire_snapshots(
                table,
                older_than_ms=self.replace_files.older_than_ms,
                retain_last=self.replace_files.retain_last,
                snapshot_ids=self.replace_files.snapshot_ids,
                name=".".join(self.replace_files.identifier),
                strict=True,
            )
            if verbose:
                eprint(f"IcebergSinkState[commit]: expired snapshots: {deleted}")
            return

        if isinstance(self.replace_files, _RemoveOrphanFiles):
            from polars.io.iceberg._maintenance import remove_orphan_files

            orphans = remove_orphan_files(
                table,
                older_than_ms=self.replace_files.older_than_ms,
                location=self.replace_files.location,
                dry_run=False,
                equal_schemes=self.replace_files.equal_schemes,
                equal_authorities=self.replace_files.equal_authorities,
                prefix_mismatch_mode=self.replace_files.prefix_mismatch_mode,
                name=".".join(self.replace_files.identifier),
                strict=True,
            )
            if verbose:
                eprint(f"IcebergSinkState[commit]: removed {len(orphans)} orphan files")
            return

        original_metadata_location = table.metadata_location
        snapshot_properties = self.snapshot_properties | {
            _SINK_UUID_PROPERTY: self.sink_uuid_str
        }

        if isinstance(table, StagedTable):
            self._commit_create(
                table, sinked_files, snapshot_properties, verbose=verbose
            )
            return

        if isinstance(self.replace_files, _ReplaceTable):
            self._commit_replace(
                self.replace_files, sinked_files, snapshot_properties, verbose=verbose
            )
            return

        # the table loaded for the commit can be another than the one written for
        self._check_base(table.metadata)

        if isinstance(self.replace_files, _ReplaceFiles) and (
            self.replace_files.mor_delete_files or self.replace_files.mor_added_files
        ):
            from polars.io.iceberg._row_delta import commit_row_delta

            commit_row_delta(
                table,
                self.replace_files,
                snapshot_properties,
                self.branch,
                self.sink_uuid_str,
                check=self._check_base,
                on_landed=self._landed,
                verbose=verbose,
            )
            return

        if self.mode == "overwrite" and self.replace_files is None:
            self._commit_overwrite(
                table, sinked_files, snapshot_properties, verbose=verbose
            )
            return

        replace = self.replace_files
        # An append reads no manifest twice.
        commit_io = table.io if replace is None else commit_file_io(table.io)
        sink_catalog = _SinkCatalog(table.catalog, self.sink_uuid_str, verbose=verbose)
        wrapped = Table(
            table.name(),
            table.metadata,
            table.metadata_location,
            commit_io,
            sink_catalog,  # type: ignore[arg-type]
            table.config,
        )
        transaction = (
            _sink_transaction(
                wrapped,
                self.sink_uuid_str,
                self.partition_spec_id,
                schema_id=self.schema_id,
                check=self._check_base,
            )
            if replace is None
            else _replace_transaction(
                wrapped,
                self.sink_uuid_str,
                replace,
                self.branch,
                check=self._check_base,
            )
        )

        try:
            with transaction as tx:
                if replace is None:
                    start_instant = self._stage_write(
                        tx, sinked_files, snapshot_properties, verbose=verbose
                    )
                else:
                    start_instant = perf_counter()
                    # a rewritten file whose rows were all removed leaves no file
                    empty = [path for path, rows, *_ in sinked_files if rows == 0]
                    if empty:
                        _remove_files(self.storage_file_io(), empty)
                    _assert_replace_base(tx, replace)
                    data_files = _data_files_for_commit(
                        tx, [f for f in sinked_files if f[1] > 0], self.sort_order_id
                    )
                    _stage_replace(
                        tx, replace, data_files, snapshot_properties, self.branch
                    )

                if verbose:
                    elapsed = perf_counter() - start_instant
                    eprint(
                        f"IcebergSinkState[commit]: finish add_files ({elapsed:.3f}s)"
                    )
                    eprint("IcebergSinkState[commit]: begin transaction commit")

                start_instant = perf_counter()
        except _AlreadyCommitted as e:
            if verbose:
                eprint("IcebergSinkState[commit]: already committed, skipping")
            _copy_table_state(e.table, table)
            return
        except ValidationException:
            # refreshed by a retry: a rerun with the caller's table writes for it
            _copy_table_state(wrapped, table)
            raise
        except Exception as e:
            if isinstance(e, CommitFailedException):
                spec_id = self.partition_spec_id if replace is None else replace.spec_id
                _raise_if_base_changed(table, spec_id, e, check=self._check_base)
            _copy_table_state(sink_catalog.landed_after(table, e), table)
            return
        finally:
            release_commit_file_io(commit_io)

        if verbose:
            elapsed = perf_counter() - start_instant
            eprint(
                f"IcebergSinkState[commit]: finish transaction commit ({elapsed:.3f}s)"
            )

        _copy_table_state(wrapped, table)

        assert table.metadata_location != original_metadata_location

    def _stage_write(
        self,
        tx: Transaction,
        sinked_files: list[_IcebergSinkedFile],
        snapshot_properties: dict[str, str],
        *,
        verbose: bool,
    ) -> float:
        """Stage an append of the sinked files, returning when it began."""
        self._check_layout(tx.table_metadata)
        self._assert_last_column_id(tx)
        self._update_schema(tx)

        data_files = _data_files_for_commit(tx, sinked_files, self.sort_order_id)

        if verbose:
            eprint("IcebergSinkState[commit]: begin add_files")

        start_instant = perf_counter()

        _add_files(tx, data_files, snapshot_properties, self.branch)

        return start_instant

    def _commit_overwrite(
        self,
        table: pyiceberg.table.Table,
        sinked_files: list[_IcebergSinkedFile],
        snapshot_properties: dict[str, str],
        *,
        verbose: bool,
    ) -> None:
        """Commit an overwrite as one snapshot: the files with deleted rows replaced.

        Data files whose rows all match are dropped. The other rows of partly matching
        files are written again (copy-on-write), into this sink's directory.
        """
        from pyiceberg.exceptions import (
            CommitFailedException,
            CommitStateUnknownException,
            ValidationException,
        )
        from pyiceberg.expressions import AlwaysFalse, AlwaysTrue
        from pyiceberg.table import Table

        from polars.io.iceberg._delete import (
            _candidate_tasks,
            _classify_files,
            _exact_filter,
            _filter_predicate,
            _live_data_files,
            _matching_files,
            _WriteBase,
        )

        _check_overwrite_version(table)
        if (
            self.partition_spec_id is not None
            and table.metadata.default_spec_id != self.partition_spec_id
        ):
            raise ValidationException(_SPEC_CHANGED)
        partitions: set[Record] = set()
        exact: pl.Expr | None = None
        may_hold = None
        if self.dynamic_partition_overwrite:
            partitions = _written_partitions(table.metadata, sinked_files)
            delete_filter = _dynamic_overwrite_filter(table.metadata, partitions)
            exact = _dynamic_overwrite_predicate(table.metadata, partitions)
            may_hold = _may_hold_partitions(table.metadata, partitions)
        elif self.overwrite_filter is not None:
            # Converted from a `pl.Expr` when the sink was resolved.
            delete_filter = self.overwrite_filter  # type: ignore[assignment]
        else:
            delete_filter = AlwaysTrue()
        if verbose:
            kind = (
                "dynamic partitions"
                if self.dynamic_partition_overwrite
                else "filter"
                if self.overwrite_filter is not None
                else "all rows"
            )
            eprint(f"IcebergSinkState[commit]: overwrite: {kind}")

        # An overwrite replaces the branch as it is at the commit.
        base = _WriteBase.of(table, self.branch)
        removed: list[DataFile] = []
        rewritten: list[_IcebergSinkedFile] = []
        rewritten_sort_order_id = None
        if delete_filter == AlwaysTrue() and exact is None:
            removed = _live_data_files(base)
        elif delete_filter != AlwaysFalse():
            schema = table.schema()
            delete_filter = _exact_filter(schema, delete_filter)
            predicate = (
                _filter_predicate(schema, delete_filter) if exact is None else exact
            )
            # files proven whole from metadata are not read
            removed, may_match = _classify_files(
                base,
                delete_filter,
                whole_partitions=partitions,
                may_hold=may_hold,
                # A filter wider than the partitions proves nothing whole.
                prove_whole=exact is None,
            )
            try:
                candidates = _candidate_tasks(base, delete_filter) if may_match else []
            except OverflowError:
                # PyIceberg's planning steps past the years 1 and 9999.
                candidates = _candidate_tasks(base, AlwaysTrue())
            tasks = (
                [t for t in candidates if t.file.file_path in may_match]
                if may_match
                else []
            )
            whole, partial = _matching_files(
                table, tasks, predicate, self.iceberg_storage_properties
            )
            removed += [t.file for t in whole + partial]
            if partial:
                rewritten, rewritten_sort_order_id = self._write_survivors(
                    table, partial, predicate
                )

        # a written file without rows is not added
        written = [f for f in sinked_files if f[1] > 0]
        rewritten = [f for f in rewritten if f[1] > 0]
        rewritten_paths = [path for path, *_ in rewritten]
        empty = [path for path, rows, *_ in sinked_files if rows == 0]
        if empty:
            _remove_files(self.storage_file_io(), empty)
        # an overwrite that changes nothing commits nothing, as Iceberg Java
        if delete_filter == AlwaysFalse() and not written and self.schema_mode is None:
            if verbose:
                eprint("IcebergSinkState[commit]: nothing to commit")
            return

        replace = _ReplaceFiles(
            data_files=removed,
            conflict_filter=delete_filter,
            snapshot_id=base.snapshot_id,
            schema_id=table.metadata.current_schema_id,
            spec_id=table.metadata.default_spec_id,
            isolation="delete",
        )
        commit_io = commit_file_io(table.io)
        sink_catalog = _SinkCatalog(table.catalog, self.sink_uuid_str, verbose=verbose)
        wrapped = Table(
            table.name(),
            table.metadata,
            table.metadata_location,
            commit_io,
            sink_catalog,  # type: ignore[arg-type]
            table.config,
        )
        try:
            try:
                with _replace_transaction(
                    wrapped,
                    self.sink_uuid_str,
                    replace,
                    self.branch,
                    check=self._check_base,
                ) as tx:
                    _assert_replace_base(tx, replace)
                    self._check_layout(tx.table_metadata)
                    self._assert_last_column_id(tx)
                    self._update_schema(tx)
                    data_files = _data_files_for_commit(
                        tx, written, self.sort_order_id
                    ) + _data_files_for_commit(tx, rewritten, rewritten_sort_order_id)
                    _stage_replace(
                        tx, replace, data_files, snapshot_properties, self.branch
                    )
                    if verbose:
                        eprint("IcebergSinkState[commit]: begin transaction commit")
            except _AlreadyCommitted:
                raise
            except ValidationException:
                _copy_table_state(wrapped, table)
                raise
            except Exception as e:
                if isinstance(e, CommitFailedException):
                    _raise_if_base_changed(
                        table, replace.spec_id, e, check=self._check_base
                    )
                _copy_table_state(sink_catalog.landed_after(table, e), table)
                return
        except _AlreadyCommitted as e:
            # an earlier run of this sink landed, without these rewritten files
            _remove_files(self.storage_file_io(), rewritten_paths)
            if verbose:
                eprint("IcebergSinkState[commit]: already committed, skipping")
            _copy_table_state(e.table, table)
            return
        except CommitStateUnknownException:
            raise
        except Exception:
            # not committed: these files are of this commit only
            _remove_files(self.storage_file_io(), rewritten_paths)
            raise
        finally:
            release_commit_file_io(commit_io)

        _copy_table_state(wrapped, table)

    def _write_survivors(
        self,
        table: pyiceberg.table.Table,
        tasks: list[pyiceberg.table.FileScanTask],
        predicate: pl.Expr,
    ) -> tuple[list[_IcebergSinkedFile], int | None]:
        """Write the rows of the files of `tasks` that `predicate` keeps, uncommitted.

        Returns the written files and their sort order. They go into this sink's
        directory, under its uuid, as the files of the overwrite.
        """
        from polars.io.iceberg.functions import _scan_iceberg_files

        hand_back = _HandBack()
        state = IcebergSinkState.new(
            table,
            mode="append",
            storage_options=self.iceberg_storage_properties,
            compression=self.compression,
            compression_level=self.compression_level,
            row_group_size=self.row_group_size,
            maintain_order=self.maintain_order,
            replace_files=hand_back,
        )
        state.sink_uuid_str = self.sink_uuid_str
        rows = _scan_iceberg_files(table, tasks, self.iceberg_storage_properties)
        try:
            state.attach_sink(rows.remove(predicate)).collect()
        except Exception as error:
            # its files are in its own directory, which the caller does not know
            if (remaining := state.remove_written_files()) is not None:
                error.add_note(f"data files may remain under '{remaining}'")
            raise
        assert hand_back.files is not None
        return hand_back.files, hand_back.sort_order_id

    def _landed(self) -> None:
        """Mark the commit landed, so its written files are never removed."""
        self.committed = True

    def _check_base(self, metadata: TableMetadata) -> None:
        """Raise if the table is not the one the files were written for."""
        from pyiceberg.exceptions import ValidationException

        if self.table_uuid is not None and str(metadata.table_uuid) != self.table_uuid:
            raise ValidationException(_TABLE_RECREATED)
        if (
            self.schema_id is not None and metadata.current_schema_id != self.schema_id
        ) or (
            self.last_column_id is not None
            and metadata.last_column_id != self.last_column_id
        ):
            raise ValidationException(_SCHEMA_CHANGED)
        if self.require_empty_table and metadata.current_snapshot_id is not None:
            msg = "another writer committed to the table while it was being filled"
            raise ValidationException(msg)
        _check_branch(metadata, self.branch)

    def _assert_last_column_id(self, tx: Transaction) -> None:
        """Stage the pinned last column id, before a schema update assigns new ids."""
        from pyiceberg.table.update import AssertLastAssignedFieldId

        if self.last_column_id is not None:
            pinned = AssertLastAssignedFieldId(
                last_assigned_field_id=self.last_column_id  # type: ignore[call-arg]
            )
            tx._stage((), (pinned,))

    def _check_layout(self, metadata: TableMetadata) -> None:
        """Raise if the sort order written for is gone."""
        if (
            self.sort_order_id is not None
            and metadata.sort_order_by_id(self.sort_order_id) is None
        ):
            msg = f"Iceberg sort order {self.sort_order_id} is no longer available"
            raise ValueError(msg)

    def _commit_replace(
        self,
        replace: _ReplaceTable,
        sinked_files: list[_IcebergSinkedFile],
        snapshot_properties: dict[str, str],
        *,
        verbose: bool,
    ) -> None:
        """Replace the table, with the sinked files as its data, in one commit."""
        from pyiceberg.exceptions import (
            CommitFailedException,
            ValidationException,
        )
        from pyiceberg.table import Table

        table = replace.table
        empty = [path for path, rows, *_ in sinked_files if rows == 0]
        if empty:
            _remove_files(self.storage_file_io(), empty)
        written = [f for f in sinked_files if f[1] > 0]
        sink_catalog = _SinkCatalog(table.catalog, self.sink_uuid_str, verbose=verbose)
        wrapped = Table(
            table.name(),
            table.metadata,
            table.metadata_location,
            # renewed by `commit` if expiring
            self.table().io,
            sink_catalog,  # type: ignore[arg-type]
            table.config,
        )
        if verbose:
            eprint("IcebergSinkState[commit]: begin replace table")
        try:
            with _replace_table_transaction(
                wrapped, replace, lambda: sink_catalog._raised
            ) as tx:
                data_files = _data_files_for_commit(tx, written, self.sort_order_id)
                _add_files(tx, data_files, snapshot_properties)
        except _AlreadyCommitted as e:
            _copy_table_state(e.table, table)
            return
        except ValidationException:
            raise
        except CommitFailedException as e:
            raise_replace_refused(table, e)
        except Exception as e:
            _copy_table_state(sink_catalog.landed_after(table, e), table)
            return
        _copy_table_state(wrapped, table)

    def _commit_create(
        self,
        table: StagedTable,
        sinked_files: list[_IcebergSinkedFile],
        snapshot_properties: dict[str, str],
        *,
        verbose: bool,
    ) -> None:
        """Create the staged table, with the sinked files as its first snapshot.

        Raises `CommitStateUnknownException` when the create may have landed: its
        data files must then be kept.
        """
        from pyiceberg.exceptions import (
            CommitStateUnknownException,
            NoSuchTableError,
        )
        from pyiceberg.table import CreateTableTransaction

        # Same initial changes as the transaction that staged the table.
        transaction = CreateTableTransaction(table)
        data_files = _data_files_for_commit(
            transaction, sinked_files, self.sort_order_id
        )
        _add_files(transaction, data_files, snapshot_properties)

        if verbose:
            eprint("IcebergSinkState[commit]: begin create table")

        start_instant = perf_counter()
        try:
            transaction.commit_transaction()
        except Exception as error:
            verified = True
            try:
                current = table.catalog.load_table(table.name())
            except NoSuchTableError:
                current = None
            except Exception:
                current, verified = None, False
            if current is not None and _landed(current, table, self.sink_uuid_str):
                if verbose:
                    eprint("IcebergSinkState[commit]: recovered lost commit response")
                _copy_table_state(current, table)
                return
            # another writer's table under the name is no proof: ours may be renamed
            if not _rejected(error):
                if not verified:
                    msg = "could not verify the outcome of a failed Iceberg create"
                    raise CommitStateUnknownException(msg) from error
                if isinstance(error, CommitStateUnknownException):
                    raise
                msg = "a failed Iceberg create may still land"
                raise CommitStateUnknownException(msg) from error
            # an unverified rejection keeps its manifests
            if verified:
                for producer in transaction._snapshot_producers:
                    producer._clean_all_uncommitted()
            raise

        if verbose:
            elapsed = perf_counter() - start_instant
            eprint(f"IcebergSinkState[commit]: finish create table ({elapsed:.3f}s)")

    def _keep_written_files(self) -> None:
        """After a commit that landed or may have: no cleanup may remove its files."""
        if self.write_dirs is not None and not isinstance(
            self.replace_files, _HandBack
        ):
            self.write_dirs.dirs.clear()

    def written_files_dir(self) -> tuple[str, bool]:
        """The directory of this execution's data files, and whether it is its own.

        The object-storage layout puts them next to other writers' files. Without
        exactly one execution of this attach (none resolved here, or several), the
        directory is not its own.
        """
        from pyiceberg.table import TableProperties
        from pyiceberg.utils.properties import property_as_bool

        # delete files are always written in a directory of their own
        object_storage_enabled = not isinstance(
            self.replace_files, _PositionDeletes
        ) and property_as_bool(
            self.table().metadata.properties,
            TableProperties.OBJECT_STORE_ENABLED,
            TableProperties.OBJECT_STORE_ENABLED_DEFAULT,
        )
        # one execution: its own directory; none or several: the sink's
        write_dirs = [] if self.write_dirs is None else self.write_dirs.dirs
        write_dir = write_dirs[0] if len(write_dirs) == 1 else None
        location = self.sink_base_path(
            object_storage_enabled=object_storage_enabled, write_dir=write_dir
        )
        return location, not object_storage_enabled and write_dir is not None

    def remove_written_files(self) -> str | None:
        """Delete the data files of a sink whose commit did not land, best effort.

        Returns the directory where data files may remain: files outside a directory
        of the sink's own, or that a landed commit references, are left in place.
        """
        location, own = self.written_files_dir()
        if not own or self._may_have_landed():
            return location
        try:
            _delete_dir(self.storage_file_io(), location)
        except Exception:
            return location
        return None

    def remove_unless_landed(self, paths: list[str]) -> list[str] | None:
        """Delete files of a commit that did not land; returns those that remain.

        Returns None and keeps them when the commit landed or that is not known. A
        table no longer found by its name may have been renamed after the commit.
        """
        if self.committed or self._may_have_landed(missing_table=True):
            return None
        return _remove_files(self.storage_file_io(), paths)

    def _may_have_landed(self, *, missing_table: bool = False) -> bool:
        """Whether the commit landed, or that is not known.

        A table not found counts as `missing_table`. Otherwise the table's FileIO is
        renewed, to delete files with it.
        """
        from pyiceberg.exceptions import NoSuchTableError

        from polars.io.iceberg._credentials import renew_file_io

        table = self.table()
        try:
            current = table.catalog.load_table(table.name())
            if _landed(current, table, self.sink_uuid_str):
                return True
            renew_file_io(table, current)
        except NoSuchTableError:
            return missing_table
        except Exception:
            return True
        return False

    def storage_file_io(self) -> FileIO:
        """The table's FileIO, with the storage options the data was written with."""
        from pyiceberg.io import load_file_io

        table = self.table()
        if not self.iceberg_storage_properties:
            return table.io
        user = _file_io_user_properties(self.iceberg_storage_properties)
        return load_file_io(
            {**_file_io_properties(table.io.properties, user), **user},
            location=table.location(),
        )

    def sink_base_path(
        self, *, object_storage_enabled: bool, write_dir: str | None = None
    ) -> str:
        from polars.io.iceberg._plugin import _data_location

        sink_base_path = _data_location(self.table())

        if object_storage_enabled:
            return sink_base_path

        sink_dir = f"{sink_base_path}{self.sink_uuid_str}/"
        # each execution writes into a directory that only its own cleanup removes
        return sink_dir if write_dir is None else f"{sink_dir}{write_dir}/"


@dataclass(frozen=True, kw_only=True)
class PlIcebergPathProviderConfig(_InternalPlPathProviderConfig):
    pl_path_provider_id: ClassVar[str] = "iceberg"
    extension: ClassVar[Literal["parquet"]] = "parquet"
    object_storage_partitioned_paths: bool | None = None
