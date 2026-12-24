"""Deletes of Iceberg rows (`DELETE`, `delete_iceberg`, overwrites)."""

from __future__ import annotations

import contextlib
import time
from collections import Counter
from dataclasses import dataclass
from functools import partial
from operator import itemgetter
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence

    import pyiceberg.expressions
    import pyiceberg.table
    from pyiceberg.manifest import DataFile, ManifestFile
    from pyiceberg.schema import Schema
    from pyiceberg.table import FileScanTask
    from pyiceberg.table.metadata import TableMetadata

    from polars._typing import PolarsDataType, StorageOptionsDict
    from polars.expr import Expr
    from polars.io.iceberg._sink import (
        IcebergSinkState,
        _HandBack,
        _IcebergSinkedFile,
        _ReplaceFiles,
    )
    from polars.lazyframe import LazyFrame
    from polars.series import Series


@dataclass(frozen=True)
class _WriteBase:
    """What a write reads and commits onto: branch `branch` of `table`."""

    table: pyiceberg.table.Table
    branch: str
    # The branch head the rows are read from; None for an empty table's main.
    snapshot_id: int | None
    # of that snapshot, `table` can be refreshed
    metadata: TableMetadata

    @classmethod
    def of(cls, table: pyiceberg.table.Table, branch: str) -> _WriteBase:
        """The base at the head of `branch` in `table`'s loaded metadata."""
        metadata = table.metadata
        snapshot = metadata.snapshot_by_name(branch)
        snapshot_id = None if snapshot is None else snapshot.snapshot_id
        return cls(table, branch, snapshot_id, metadata)


def _delete_whole_files(
    base: _WriteBase,
    delete_filter: pyiceberg.expressions.BooleanExpression,
    *,
    refused: str,
    unknown: str,
) -> bool:
    """
    Delete the rows of `table` matching `delete_filter` by dropping data files.

    One commit, from metadata only, if every file with a matching row matches whole.
    Returns False, committing nothing, if a file needs a rewrite. On failure, the note
    `refused` if nothing was committed, else `unknown`.
    """
    import uuid

    from pyiceberg.exceptions import (
        CommitFailedException,
        CommitStateUnknownException,
        ValidationException,
    )
    from pyiceberg.table import Table

    from polars.io.iceberg._sink import (
        _SINK_UUID_PROPERTY,
        _already_committed,
        _AlreadyCommitted,
        _check_branch,
        _copy_table_state,
        _raise_if_base_changed,
        _sink_transaction,
        _SinkCatalog,
    )

    # as a sink's commit: a failed commit is checked for having landed before
    # PyIceberg retries it or deletes its manifests
    commit_uuid = str(uuid.uuid4())
    properties = {_SINK_UUID_PROPERTY: commit_uuid}

    table = base.table
    check = partial(_check_branch, branch=base.branch)
    catalog = _SinkCatalog(table.catalog, commit_uuid, verbose=False)
    wrapped = Table(
        table.name(),
        table.metadata,
        table.metadata_location,
        table.io,
        catalog,  # type: ignore[arg-type]
        table.config,
    )
    spec_id = table.metadata.default_spec_id
    try:
        try:
            with _sink_transaction(
                wrapped,
                commit_uuid,
                spec_id,
                check=check,
            ) as tx:
                # files whose rows all match, from column statistics; not a `with`:
                # committed only if no file needs a rewrite
                delete = tx.update_snapshot(
                    snapshot_properties=properties, branch=base.branch
                ).delete()
                delete.delete_by_predicate(delete_filter)
                try:
                    rewrite = delete.rewrites_needed
                except Exception:
                    with contextlib.suppress(Exception):
                        delete._clean_all_uncommitted()
                    raise
                if rewrite:
                    # computing that wrote manifests the commit will not use
                    delete._clean_all_uncommitted()
                    return False
                delete.commit()
            # With nothing to commit, PyIceberg only refreshed the table.
            if not _already_committed(wrapped.metadata, commit_uuid):
                check(wrapped.metadata)
        except _AlreadyCommitted:
            raise
        except ValidationException:
            # refreshed by a retry: a rerun with the caller's table deletes from it
            _copy_table_state(wrapped, table)
            raise
        except Exception as error:
            if isinstance(error, CommitFailedException):
                _raise_if_base_changed(table, spec_id, error, check=check)
            # a failure after a commit request, not of it: did the commit land?
            _copy_table_state(catalog.landed_after(table, error), table)
            return True
    except _AlreadyCommitted as error:
        _copy_table_state(error.table, table)
        return True
    except CommitStateUnknownException as error:
        error.add_note(unknown)
        raise
    except Exception as error:
        error.add_note(refused)
        raise
    _copy_table_state(wrapped, table)
    return True


def _delete_rows(
    base: _WriteBase,
    delete_filter: pyiceberg.expressions.BooleanExpression,
    predicate: Expr,
    storage_options: StorageOptionsDict | None,
    *,
    refused: str,
    unknown: str,
    merge_on_read: bool = False,
) -> None:
    """
    Delete the rows of `table` matching `delete_filter` (`predicate`) in one commit.

    Data files whose rows all match are dropped. If a file matches only partly, the
    candidate files are read and those with a match replaced by files with the other
    rows (copy-on-write, as `UPDATE`). With `merge_on_read`, every file with a match
    gets a position delete file instead. On failure, the note `refused` if nothing was
    committed, else `unknown`.
    """
    from pyiceberg.exceptions import CommitStateUnknownException
    from pyiceberg.expressions import AlwaysTrue

    from polars.io.iceberg._sink import _ReplaceFiles
    from polars.io.iceberg.functions import _scan_iceberg_files

    if _delete_whole_files(base, delete_filter, refused=refused, unknown=unknown):
        return
    # deleting every row still removes every file
    if merge_on_read and delete_filter != AlwaysTrue():
        _delete_positions(
            base, delete_filter, predicate, storage_options, refused, unknown
        )
        return

    partial: list[FileScanTask] = []
    try:
        if delete_filter == AlwaysTrue():
            # every file goes, also one whose row count was not recorded
            removed = _live_data_files(base)
        else:
            whole, partial = _matching_files(
                base.table,
                _candidate_tasks(base, delete_filter),
                predicate,
                storage_options,
            )
            removed = [t.file for t in whole + partial]
    except Exception as error:
        error.add_note(refused)
        raise
    if not removed:
        return
    replace = _ReplaceFiles(
        data_files=removed,
        conflict_filter=delete_filter,
        snapshot_id=base.snapshot_id,
        schema_id=base.table.metadata.current_schema_id,
        spec_id=base.table.metadata.default_spec_id,
        isolation="delete",
    )
    rows = (
        _scan_iceberg_files(base.table, partial, storage_options).remove(predicate)
        if partial
        else None
    )
    try:
        _write_rows(base, rows, "append", storage_options, replace=replace)
    except CommitStateUnknownException as error:
        error.add_note(unknown)
        raise
    except Exception as error:
        error.add_note(refused)
        raise


def _delete_positions(
    base: _WriteBase,
    row_filter: pyiceberg.expressions.BooleanExpression,
    predicate: Expr,
    storage_options: StorageOptionsDict | None,
    refused: str,
    unknown: str,
    *,
    updated_rows: Callable[[LazyFrame], LazyFrame] | None = None,
) -> None:
    """
    Delete the rows matching `predicate` by position delete files, in one commit.

    An `UPDATE` also adds what `updated_rows` makes of these rows.
    """
    from polars.io.iceberg.functions import _scan_iceberg_files

    table = base.table
    isolation: Literal["delete", "update"] = "update" if updated_rows else "delete"
    try:
        file_id, pos = _position_columns(table, predicate, isolation.upper())
        predicate = predicate.fill_null(False)
        tasks = _candidate_tasks(base, row_filter)
        if not tasks:
            return
        # live rows, with their physical positions
        matched = (
            _scan_iceberg_files(table, tasks, storage_options, positions=(file_id, pos))
            .filter(predicate)
            .select(file_id, pos)
        )
    except Exception as error:
        error.add_note(refused)
        raise

    def new_rows(counts: Counter[int]) -> tuple[LazyFrame, int] | None:
        if updated_rows is None or not counts:
            return None
        files = [tasks[key] for key in sorted(counts)]
        rows = _scan_iceberg_files(table, files, storage_options).filter(predicate)
        return updated_rows(rows), counts.total()

    _write_row_delta(
        base,
        _replace_none(base, row_filter, isolation),
        tasks,
        matched,
        new_rows,
        storage_options,
        refused=refused,
        unknown=unknown,
    )


def _replace_none(
    base: _WriteBase,
    conflict_filter: pyiceberg.expressions.BooleanExpression,
    isolation: Literal["delete", "update", "merge"],
) -> _ReplaceFiles:
    """What a merge-on-read commit onto `base` validates."""
    from polars.io.iceberg._row_delta import serializable
    from polars.io.iceberg._sink import _ReplaceFiles

    return _ReplaceFiles(
        data_files=[],
        conflict_filter=conflict_filter,
        snapshot_id=base.snapshot_id,
        schema_id=base.metadata.current_schema_id,
        spec_id=base.metadata.default_spec_id,
        isolation=isolation,
        mor_serializable=serializable(base.metadata, isolation),
    )


def _write_row_delta(
    base: _WriteBase,
    replace: _ReplaceFiles,
    tasks: list[FileScanTask],
    matched: LazyFrame | None,
    new_rows: Callable[[Counter[int]], tuple[LazyFrame, int] | None],
    storage_options: StorageOptionsDict | None,
    *,
    refused: str,
    unknown: str,
) -> None:
    """
    Delete the `matched` rows of `tasks` and add new rows, in one commit.

    `matched` has a file id (an index of `tasks`) and a position, in order. `new_rows`
    gets the number of matched rows per file id, and gives the rows to add and their
    number. On failure, the note `refused` if nothing was committed, else `unknown`.
    """
    from pyiceberg.exceptions import CommitStateUnknownException

    from polars.io.iceberg._plugin import _data_location
    from polars.io.iceberg._sink import IcebergSinkState, _check_delete_location

    state = None
    try:
        _check_index_width(tasks)
        # Fails fast. The sink checks the location it resolves again.
        _check_delete_location(_data_location(base.table))
        state = IcebergSinkState.new(
            base.table,
            mode="append",
            storage_options=storage_options,
            replace_files=replace,
            branch=base.branch,
        )
        _write_uncommitted(state, replace, tasks, matched, new_rows, storage_options)
        if replace.mor_delete_files or replace.mor_added_files:
            state.commit([])
    except CommitStateUnknownException as error:
        error.add_note(unknown)
        raise
    except BaseException as error:
        paths = [
            f.file_path for f in [*replace.mor_delete_files, *replace.mor_added_files]
        ]
        if (
            isinstance(error, Exception)
            and not paths
            and matched is not None
            and _is_empty(matched)
        ):
            # The files can't be written, and none are needed.
            return
        remaining: list[str] | None = []
        if state is not None and paths:
            # an interrupted request may still land
            remaining = (
                None if replace.mor_pending else state.remove_unless_landed(paths)
            )
        if remaining is None:
            error.add_note(
                f"the {replace.isolation} may have been committed, so its files are kept"
            )
            raise
        if remaining:
            error.add_note(f"uncommitted files may remain: {', '.join(remaining)}")
        error.add_note(refused)
        raise


def _is_empty(lf: LazyFrame) -> bool:
    """Whether `lf` has no rows. False if it can't be read."""
    try:
        return lf.limit(1).collect().is_empty()
    except Exception:
        return False


def _write_uncommitted(
    state: IcebergSinkState,
    replace: _ReplaceFiles,
    tasks: list[FileScanTask],
    matched: LazyFrame | None,
    new_rows: Callable[[Counter[int]], tuple[LazyFrame, int] | None],
    storage_options: StorageOptionsDict | None,
) -> None:
    """Write the files of a `_write_row_delta` and list them in `replace`.

    On failure, the files written are removed.
    """
    from polars.io.iceberg._row_delta import check_specs
    from polars.io.iceberg._sink import IcebergSinkState, _HandBack, _PositionDeletes

    table = state.table()
    sinks: list[tuple[IcebergSinkState, _HandBack]] = []

    def write(rows: LazyFrame, written: _HandBack) -> list[_IcebergSinkedFile]:
        sink = IcebergSinkState.new(
            table, storage_options=storage_options, replace_files=written
        )
        sink.sink_uuid_str = state.sink_uuid_str
        sinks.append((sink, written))
        sink.attach_sink(rows).collect()
        assert written.files is not None
        return written.files

    try:
        counts: Counter[int] = Counter()
        delete_files: list[DataFile] = []
        added_files: list[DataFile] = []
        if matched is not None:
            file_id, _ = matched.collect_schema().names()
            in_order = _OrderCheck([task.file.file_path for task in tasks])
            rows = _position_delete_rows(matched, in_order)
            files = write(rows, _PositionDeletes(key=file_id))
            counts = in_order.counts()
            delete_files = _position_delete_files(files, file_id, tasks, counts)
        referenced = [tasks[key].file for key in counts]
        operation = f"merge-on-read {replace.isolation.upper()}"
        check_specs(table, {f.spec_id for f in referenced}, operation)
        if not replace.mor_referenced_paths:
            replace.mor_referenced_paths = [f.file_path for f in referenced]
        if (new := new_rows(counts)) is not None:
            rows, expected = new
            written = _HandBack()
            files = write(rows, written)
            added_files = _added_data_files(table, files, written, expected=expected)
        replace.mor_delete_files, replace.mor_added_files = delete_files, added_files
    except BaseException as error:
        try:
            remaining = _remove_written(sinks)
        except KeyboardInterrupt:
            # Python raises a Ctrl+C here that Polars has raised already.
            remaining = _remove_written(sinks)
        for location in remaining:
            error.add_note(f"uncommitted files may remain under '{location}'")
        raise


def _position_delete_rows(matched: LazyFrame, in_order: _OrderCheck) -> LazyFrame:
    """The rows of the delete files of `matched`, with their file id."""
    import polars as pl

    file_id, pos = matched.collect_schema().names()
    index = f"_{pos}"
    rows = pl.map_batches(
        [file_id, pos, index],
        in_order,
        return_dtype=pl.Struct({"file_path": pl.String, "pos": pl.Int64}),
        is_elementwise=True,
    )
    return matched.with_row_index(index).select(file_id, rows=rows).unnest("rows")


def _added_data_files(
    table: pyiceberg.table.Table,
    files: list[_IcebergSinkedFile],
    written: _HandBack,
    *,
    expected: int,
) -> list[DataFile]:
    """The entries of the data files the sink wrote, which hold `expected` rows."""
    from polars.io.iceberg._sink import _data_files_from_sink_metadata

    if (n := sum(rows for _, rows, *_ in files)) != expected:
        msg = f"the data files have {n} rows instead of {expected}"
        raise RuntimeError(msg)
    return list(
        _data_files_from_sink_metadata(table.metadata, files, written.sort_order_id)
    )


_NOT_IN_ORDER = "the scan did not return the matched rows in order"


class _OrderCheck:
    """Checks that the matched rows come in file and position order, without gaps.

    Keeps state on purpose: batches are evaluated in parallel, so each is checked by
    itself, and `counts` checks that they follow each other. A `shift` would buffer rows
    without limit when the sink is slower than the scan.
    """

    def __init__(self, paths: list[str]) -> None:
        import polars as pl

        # the data files, by file id
        self.paths = pl.Series(paths, dtype=pl.String)
        # per batch: row index, first and last (file id, position), rows per file id
        self.batches: list[
            tuple[int, tuple[int, int], tuple[int, int], dict[int, int]]
        ] = []

    def __call__(self, columns: Sequence[Series]) -> Series:
        """The (path, position) of the rows of a batch of (file id, position, index)."""
        import polars as pl

        file, pos, index = columns
        if (n := len(file)) > 1:
            next_file = file.slice(1) > file.slice(0, n - 1)
            next_pos = pos.slice(1) > pos.slice(0, n - 1)
            if not (file.is_sorted() and (next_file | next_pos).all()):
                raise RuntimeError(_NOT_IN_ORDER)
        if n > 0:
            first, last = (file[0], pos[0]), (file[-1], pos[-1])
            if file[0] == file[-1]:
                counts = {file[0]: n}
            else:
                counts = dict(file.value_counts().iter_rows())
            self.batches.append((index[0], first, last, counts))
        out = {"file_path": self.paths.gather(file), "pos": pos.cast(pl.Int64)}
        return pl.DataFrame(out).to_struct()

    def counts(self) -> Counter[int]:
        """The number of rows per file id, once all batches are in."""
        out: Counter[int] = Counter()
        total, previous = 0, (-1, -1)
        for index, first, last, counts in sorted(self.batches, key=itemgetter(0)):
            if index != total or first <= previous:
                raise RuntimeError(_NOT_IN_ORDER)
            out.update(counts)
            total += sum(counts.values())
            previous = last
        return out


def _remove_written(sinks: list[tuple[IcebergSinkState, _HandBack]]) -> list[str]:
    """Remove the uncommitted files `sinks` wrote, best effort.

    Returns the directories where files may remain.
    """
    from polars.io.iceberg._sink import _delete_dir, _remove_files

    out = []
    for sink, written in sinks:
        remaining: list[str] = []
        # A sink that failed or was interrupted can still finish files it was writing.
        waits = (0, 0.2, 1) if written.locations and written.files is None else (0,)
        for wait in waits:
            time.sleep(wait)
            remaining = []
            for location in written.locations:
                try:
                    _delete_dir(sink.storage_file_io(), location)
                except Exception:
                    remaining.append(location)
        if written.shared_location is not None:
            remaining.append(written.shared_location)
        if remaining and written.files is not None:
            # Not every FileIO can delete a directory.
            own = tuple(f"{location.rstrip('/')}/" for location in remaining)
            paths = [f[0] for f in written.files if f[0].startswith(own)]
            with contextlib.suppress(Exception):
                kept = _remove_files(sink.storage_file_io(), paths)
                if not kept and len(paths) == len(written.files):
                    continue
        out += remaining
    return out


def _position_delete_files(
    files: list[_IcebergSinkedFile],
    file_id: str,
    tasks: list[FileScanTask],
    matched: Counter[int],
) -> list[DataFile]:
    """The entries of the delete files the sink wrote, from their footers.

    `matched` has the number of positions per file id, an index of `tasks`. They may be
    split over files: the sink can close and reopen one.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    from polars.io.iceberg._row_delta import position_delete_file

    counts: Counter[int] = Counter()
    out = {}
    for path, _, size, footer, keys in files:
        assert keys is not None
        key = keys[file_id].item()
        metadata = pq.read_metadata(pa.BufferReader(footer))
        groups = (metadata.row_group(i) for i in range(metadata.num_row_groups))
        stats = [group.column(1).statistics for group in groups]
        bounds = [bound for s in stats for bound in (s.min, s.max)]
        if bounds != sorted(bounds):
            msg = "the positions in a delete file are not in order"
            raise RuntimeError(msg)
        n = metadata.num_rows
        counts[key] += n
        out[path] = position_delete_file(
            tasks[key].file, path, n, bounds[0], bounds[-1], size
        )
    if len(out) != len(files) or counts != matched:
        msg = "the delete files do not have the matched positions"
        raise RuntimeError(msg)
    return list(out.values())


def _position_columns(
    table: pyiceberg.table.Table, predicate: Expr, statement: str
) -> tuple[str, str]:
    """Names for the (file id, position) columns of the scan `predicate` filters.

    Raises if they would change which columns `predicate` refers to.
    """
    from pyiceberg.io.pyarrow import schema_to_pyarrow

    import polars as pl
    from polars.exceptions import InvalidOperationError
    from polars.meta.index_type import get_index_type

    schema = pl.Schema(schema_to_pyarrow(table.schema()))
    file_id, pos = "__polars_delete_file", "__polars_delete_pos"
    while file_id in schema or pos in schema:
        file_id, pos = f"_{file_id}", f"_{pos}"

    def expanded(schema: pl.Schema) -> str | None:
        # The plan without its source, which would list every column.
        try:
            lf = pl.LazyFrame(schema=schema).filter(predicate.fill_null(False))
            return lf.explain(optimized=False).rpartition("\nFROM\n")[0]
        except pl.exceptions.PolarsError:
            return None

    extended = pl.Schema({**schema, file_id: pl.UInt32, pos: get_index_type()})
    if expanded(schema) != expanded(extended):
        msg = (
            f"a merge-on-read {statement} needs a predicate that selects columns by "
            f"name, not by position or data type: {predicate}"
        )
        raise InvalidOperationError(msg)
    return file_id, pos


def _check_index_width(tasks: list[FileScanTask]) -> None:
    """Raise if a file has too many rows for this runtime's row positions."""
    from polars.datatypes import UInt32
    from polars.meta.index_type import get_index_type

    if get_index_type() != UInt32:
        return
    for task in tasks:
        # the Parquet reader needs fewer rows than the maximum index
        if task.file.record_count >= 2**32 - 1:
            msg = (
                f"data file '{task.file.file_path}' has {task.file.record_count} rows: "
                "merge-on-read needs the 64-bit runtime, `polars[rt64]`"
            )
            raise NotImplementedError(msg)


def _matching_files(
    table: pyiceberg.table.Table,
    tasks: list[FileScanTask],
    predicate: Expr,
    storage_options: StorageOptionsDict | None,
) -> tuple[list[FileScanTask], list[FileScanTask]]:
    """Of `tasks`, the files whose live rows all match `predicate`, and those with some.

    A NULL condition keeps a row.
    """
    from polars.functions import collect_all
    from polars.functions import len as count
    from polars.io.iceberg.functions import _scan_iceberg_files

    counts = collect_all(
        _scan_iceberg_files(table, [task], storage_options).select(
            matched=predicate.fill_null(False).sum(), total=count()
        )
        for task in tasks
    )
    whole, partial = [], []
    for task, n in zip(tasks, counts, strict=True):
        matched, total = n.row(0)
        if matched == total and matched > 0:
            whole.append(task)
        elif matched > 0:
            partial.append(task)
    return whole, partial


def _live_data_files(base: _WriteBase) -> list[DataFile]:
    """The data files of `base`'s snapshot, read from its manifests."""
    from pyiceberg.manifest import ManifestContent
    from pyiceberg.utils.concurrent import ExecutorFactory

    if base.snapshot_id is None:
        return []
    io = base.table.io
    snapshot = base.table.metadata.snapshot_by_id(base.snapshot_id)
    assert snapshot is not None

    def live(manifest: ManifestFile) -> list[DataFile]:
        return [
            e.data_file for e in manifest.fetch_manifest_entry(io, discard_deleted=True)
        ]

    manifests = [m for m in snapshot.manifests(io) if m.content == ManifestContent.DATA]
    files = ExecutorFactory.get_or_create().map(live, manifests)
    return [data_file for entries in files for data_file in entries]


def _pruning_filter(
    table: pyiceberg.table.Table, row_filter: pyiceberg.expressions.BooleanExpression
) -> pyiceberg.expressions.BooleanExpression:
    """`row_filter` without the predicates PyIceberg would prune files wrongly with."""
    from pyiceberg.expressions import AlwaysTrue

    from polars.io.iceberg._utils import (
        filter_for_required_is_null,
        filter_for_truncate_overflow,
    )

    out = filter_for_truncate_overflow(row_filter, table)
    if out is not None:
        out = filter_for_required_is_null(out, table.schema())
    return AlwaysTrue() if out is None else out


def _classify_files(
    base: _WriteBase,
    row_filter: pyiceberg.expressions.BooleanExpression,
    *,
    whole_partitions: Collection[Any] = (),
    may_hold: Callable[[DataFile], bool] | None = None,
    prove_whole: bool = True,
) -> tuple[list[DataFile], set[str]]:
    """
    Classify the live data files of `base` from metadata only.

    Returns the files whose rows all match `row_filter` (of `_exact_filter`), and the
    paths of the files that may hold a match. Files of the default spec whose partition
    is in `whole_partitions` match whole. Files that `may_hold` refuses hold no match.
    Without `prove_whole`, statistics prove no file whole.
    """
    from pyiceberg.expressions.visitors import (
        _InclusiveMetricsEvaluator,
        _StrictMetricsEvaluator,
        expression_evaluator,
        inclusive_projection,
    )
    from pyiceberg.schema import Schema

    table = base.table
    schema = table.schema()
    prune = _pruning_filter(table, row_filter)
    # private in PyIceberg 0.12, as its planning uses them
    strict = _StrictMetricsEvaluator(
        schema, _strict_filter(schema, row_filter), case_sensitive=True
    ).eval
    inclusive = _InclusiveMetricsEvaluator(schema, prune, case_sensitive=True).eval
    partition_evaluators: dict[int, Any] = {}

    def matches_whole(data_file: DataFile) -> bool:
        try:
            return strict(data_file)
        except ValueError:
            # PyIceberg cannot compare the bounds of struct fields: read the file.
            return False

    float_partitions = _float_identity_partitions(table)

    def partition_may_match(data_file: DataFile) -> bool:
        spec_id = data_file.spec_id
        if float_partitions:
            return True
        if spec_id not in partition_evaluators:
            try:
                spec = table.specs()[spec_id]
                partition_schema = Schema(*spec.partition_type(schema).fields)
                projected = inclusive_projection(schema, spec, case_sensitive=True)(
                    prune
                )
                partition_evaluators[spec_id] = expression_evaluator(
                    partition_schema, projected, case_sensitive=True
                )
            except Exception:
                # eg: a partition source column that was dropped
                partition_evaluators[spec_id] = None
        evaluator = partition_evaluators[spec_id]
        return evaluator is None or evaluator(data_file.partition)

    default_spec_id = table.metadata.default_spec_id
    whole, may_match = [], set()
    for data_file in _live_data_files(base):
        if data_file.spec_id == default_spec_id and data_file.partition in (
            whole_partitions
        ):
            whole.append(data_file)
        elif may_hold is not None and not may_hold(data_file):
            continue
        elif not partition_may_match(data_file) or not inclusive(data_file):
            continue
        elif prove_whole and matches_whole(data_file):
            whole.append(data_file)
        else:
            may_match.add(data_file.file_path)
    return whole, may_match


def _float_identity_partitions(table: pyiceberg.table.Table) -> bool:
    """Whether a spec has an identity partition on a float column.

    PyIceberg reads these partition values as float32: it would prune wrongly.
    """
    from pyiceberg.transforms import IdentityTransform
    from pyiceberg.types import DoubleType, FloatType

    schema = table.schema()
    for spec in table.metadata.partition_specs:
        for field in spec.fields:
            try:
                source = schema.find_field(field.source_id).field_type
            except ValueError:
                continue
            if isinstance(field.transform, IdentityTransform) and isinstance(
                source, (FloatType, DoubleType)
            ):
                return True
    return False


def _strict_filter(
    schema: Schema, row_filter: pyiceberg.expressions.BooleanExpression
) -> pyiceberg.expressions.BooleanExpression:
    """`row_filter` for proving files match whole, without `NotNull` of required fields.

    Binding makes those true, but files written before the field was added hold nulls.
    """
    from pyiceberg.expressions import AlwaysFalse, And, NotNull, Or

    def visit(e: Any) -> Any:
        if isinstance(e, (And, Or)):
            return type(e)(visit(e.left), visit(e.right))
        if isinstance(e, NotNull):
            try:
                field = schema.find_field(str(e.term.name), case_sensitive=True)  # type: ignore[attr-defined]
            except ValueError:
                return e
            if field.required:
                return AlwaysFalse()
        return e

    return visit(row_filter)


def _candidate_tasks(
    base: _WriteBase, row_filter: pyiceberg.expressions.BooleanExpression
) -> list[FileScanTask]:
    """The scan tasks of `base`'s files that may hold a row matching `row_filter`.

    Each with all its delete files: planning with a filter also drops the delete files
    whose rows can't match it, which a rewrite of the whole file needs.
    """
    from pyiceberg.manifest import ManifestContent

    from polars.io.iceberg._planning import plan_files

    tasks = _filtered_tasks(base, row_filter)
    if not tasks or base.snapshot_id is None:
        return tasks
    table = base.table
    snapshot = table.metadata.snapshot_by_id(base.snapshot_id)
    assert snapshot is not None
    # delete files are in delete manifests (spec), the summary's totals can be wrong
    manifests = snapshot.manifests(table.io)
    if all(m.content != ManifestContent.DELETES for m in manifests):
        return tasks
    scan = table.scan(snapshot_id=base.snapshot_id)
    complete = {t.file.file_path: t for t in plan_files(scan)}
    return [complete[t.file.file_path] for t in tasks]


def _filtered_tasks(
    base: _WriteBase, row_filter: pyiceberg.expressions.BooleanExpression
) -> list[FileScanTask]:
    """`base`'s scan tasks pruned by `row_filter`, where PyIceberg can do that."""
    from polars.io.iceberg._planning import plan_files

    table, snapshot_id = base.table, base.snapshot_id
    if snapshot_id is None:
        return []
    if _float_identity_partitions(table):
        return plan_files(table.scan(snapshot_id=snapshot_id))
    try:
        pruning = _pruning_filter(table, row_filter)
        return plan_files(table.scan(row_filter=pruning, snapshot_id=snapshot_id))
    except TypeError:
        # PyIceberg's residual evaluator compares null partition values (eg: under OR)
        return plan_files(table.scan(snapshot_id=snapshot_id))


def _write_rows(
    base: _WriteBase,
    lf: LazyFrame | None,
    mode: Literal["append", "overwrite"],
    storage_options: StorageOptionsDict | None,
    *,
    overwrite_filter: pyiceberg.expressions.BooleanExpression | None = None,
    partition_overwrite: Literal["dynamic"] | None = None,
    replace: _ReplaceFiles | None = None,
    require_empty_table: bool = False,
) -> None:
    """Write `lf`'s rows to `base`'s branch in one commit, leaving no files on failure.

    With `replace`, the commit replaces those data files with the written ones; with no
    `lf`, it only removes them. With `require_empty_table`, it refuses a table another
    writer committed to.
    """
    from pyiceberg.exceptions import CommitStateUnknownException

    from polars.io.iceberg._sink import IcebergSinkState

    state = None
    try:
        state = IcebergSinkState.new(
            base.table,
            mode=mode,
            overwrite_filter=overwrite_filter,
            partition_overwrite=partition_overwrite,
            storage_options=storage_options,
            replace_files=replace,
            branch=base.branch,
        )
        state.require_empty_table = require_empty_table
        if lf is None:
            state.commit([])
        else:
            state.attach_sink(lf).collect()
    except CommitStateUnknownException as error:
        assert state is not None
        if lf is not None:
            location, _ = state.written_files_dir()
            error.add_note(
                f"the rows may have landed; data files kept under '{location}'"
            )
        raise
    except Exception as error:
        # without rows, nothing was written
        if (
            state is not None
            and lf is not None
            and (remaining := state.remove_written_files())
        ):
            error.add_note(f"data files may remain under '{remaining}'")
        raise


def _exact_filter(
    schema: Schema, row_filter: pyiceberg.expressions.BooleanExpression
) -> pyiceberg.expressions.BooleanExpression:
    """
    `row_filter`, matching the rows for which it is true, under Iceberg's evaluation.

    Iceberg evaluates filters in two-valued logic, where a null value matches `!=` and
    `NOT IN`; here a NULL condition keeps a row, as in SQL. NaN orders above every
    number, as in Polars. So the metadata checks, PyIceberg's planning and
    `_filter_predicate` agree on the rows.
    """
    from pyiceberg.expressions import (
        AlwaysFalse,
        AlwaysTrue,
        And,
        EqualTo,
        GreaterThan,
        GreaterThanOrEqual,
        In,
        IsNaN,
        IsNull,
        LessThan,
        LessThanOrEqual,
        LiteralPredicate,
        NotNaN,
        NotNull,
        Or,
        Reference,
        SetPredicate,
        UnboundPredicate,
    )
    from pyiceberg.expressions.visitors import rewrite_not
    from pyiceberg.types import DoubleType, FloatType

    def exact(e: Any) -> Any:
        if isinstance(e, (And, Or)):
            return type(e)(exact(e.left), exact(e.right))
        if isinstance(e, (AlwaysTrue, AlwaysFalse)):
            return e
        if not isinstance(e, UnboundPredicate) or not isinstance(e.term, Reference):
            msg = f"unexpected Iceberg filter {e!r}"
            raise TypeError(msg)
        ref = e.term
        try:
            field = schema.find_field(ref.name, case_sensitive=True)
        except ValueError:
            # a column the write adds (`schema_mode="merge"`): null in every row
            return AlwaysTrue() if isinstance(e, IsNull) else AlwaysFalse()
        if _under_optional_struct(schema, field.field_id):
            msg = (
                "an Iceberg overwrite filter on a column nested within an optional "
                f"struct is not supported: '{ref.name}'"
            )
            raise NotImplementedError(msg)
        if isinstance(e, (IsNull, NotNull)):
            return e
        if isinstance(field.field_type, FloatType):
            # as the column's float32 values, which its statistics hold
            if isinstance(e, LiteralPredicate):
                e = type(e)(ref, _float32(e.literal))  # type: ignore[call-arg]
            elif isinstance(e, SetPredicate):
                e = type(e)(ref, {_float32(lit) for lit in e.literals})  # type: ignore[call-arg]
        # a required field binds `NotNull` to true, also where older files lack it
        guarded = e if field.required else And(e, NotNull(ref))  # type: ignore[call-arg]
        if isinstance(field.field_type, (FloatType, DoubleType)):
            if isinstance(e, (GreaterThan, GreaterThanOrEqual)):
                return Or(guarded, IsNaN(ref))  # type: ignore[call-arg]
            # statistics without NaN counts must not prove a NaN row matches
            if isinstance(e, (EqualTo, In, LessThan, LessThanOrEqual)):
                return And(guarded, NotNaN(ref))  # type: ignore[call-arg]
        return guarded

    return exact(rewrite_not(row_filter))


def _float32(literal: Any) -> Any:
    """A literal's value rounded to float32, or the literal if not finite there."""
    import math
    import struct

    value = float(literal.value)
    if not math.isfinite(value):
        return literal
    try:
        return struct.unpack("<f", struct.pack("<f", value))[0]
    except OverflowError:
        return literal


def _under_optional_struct(schema: Schema, field_id: int) -> bool:
    """Whether a struct the field is nested in is optional (null for the field)."""
    accessor = schema.accessor_for_field(field_id)
    field = schema.fields[accessor.position]
    while accessor.inner is not None:
        if not field.required:
            return True
        accessor = accessor.inner
        field = field.field_type.fields[accessor.position]  # type: ignore[attr-defined]
    return False


def _filter_predicate(
    schema: Schema, row_filter: pyiceberg.expressions.BooleanExpression
) -> Expr:
    """The rows matching `row_filter` (of `_exact_filter`), as a Polars predicate."""
    from functools import reduce
    from operator import or_

    from pyiceberg.expressions import (
        AlwaysFalse,
        AlwaysTrue,
        And,
        BoundEqualTo,
        BoundGreaterThan,
        BoundGreaterThanOrEqual,
        BoundIn,
        BoundIsNaN,
        BoundIsNull,
        BoundLessThan,
        BoundLessThanOrEqual,
        BoundNotEqualTo,
        BoundNotIn,
        BoundNotNaN,
        BoundNotNull,
        BoundNotStartsWith,
        BoundStartsWith,
        IsNull,
        NotNull,
        Or,
    )
    from pyiceberg.types import BinaryType, DoubleType, FixedType, FloatType

    import polars as pl
    from polars.io.iceberg._sink import _iceberg_source_expr

    def column(name: str) -> Expr:
        field = schema.find_field(name, case_sensitive=True)
        return _iceberg_source_expr(schema, field.field_id)

    def predicate(e: Any) -> Expr:
        if isinstance(e, And):
            return predicate(e.left) & predicate(e.right)
        if isinstance(e, Or):
            return predicate(e.left) | predicate(e.right)
        if isinstance(e, (AlwaysTrue, AlwaysFalse)):
            return pl.lit(isinstance(e, AlwaysTrue))
        # not bound: binding folds `IsNull` of a required field to false
        if isinstance(e, (IsNull, NotNull)):
            c = column(str(e.term.name))  # type: ignore[attr-defined]
            return c.is_null() if isinstance(e, IsNull) else c.is_not_null()
        bound = e.bind(schema, case_sensitive=True)
        if isinstance(bound, (AlwaysTrue, AlwaysFalse)):
            return pl.lit(isinstance(bound, AlwaysTrue))
        field = bound.term.ref().field
        c = _iceberg_source_expr(schema, field.field_id)
        if isinstance(bound, (BoundIsNull, BoundNotNull, BoundIsNaN, BoundNotNaN)):
            return {
                BoundIsNull: c.is_null,
                BoundNotNull: c.is_not_null,
                BoundIsNaN: c.is_nan,
                BoundNotNaN: c.is_not_nan,
            }[type(bound)]()
        if isinstance(bound, (BoundIn, BoundNotIn)):
            values = [_value(field.field_type, lit.value) for lit in bound.literals]
            dtype = values[0][1]
            if isinstance(field.field_type, (FloatType, DoubleType)):
                # `==` matches 0.0 and -0.0
                found = reduce(or_, (c == pl.lit(v) for v, _ in values))
            else:
                found = c.is_in(
                    pl.Series([v for v, _ in values], dtype=dtype).implode()
                )
            return found if isinstance(bound, BoundIn) else ~found
        v = pl.lit(*_value(field.field_type, bound.literal.value))
        if isinstance(bound, (BoundStartsWith, BoundNotStartsWith)):
            is_binary = isinstance(field.field_type, (BinaryType, FixedType))
            found = c.bin.starts_with(v) if is_binary else c.str.starts_with(v)
            return found if isinstance(bound, BoundStartsWith) else ~found
        compare = {
            BoundEqualTo: c.__eq__,
            BoundNotEqualTo: c.__ne__,
            BoundLessThan: c.__lt__,
            BoundLessThanOrEqual: c.__le__,
            BoundGreaterThan: c.__gt__,
            BoundGreaterThanOrEqual: c.__ge__,
        }.get(type(bound))
        if compare is None:
            msg = f"unsupported Iceberg filter {e!r}"
            raise NotImplementedError(msg)
        return compare(v)

    return predicate(row_filter)


def _value(field_type: Any, value: Any) -> tuple[Any, PolarsDataType | None]:
    """A bound Iceberg literal's value as a Python value, and its Polars type."""
    from pyiceberg.types import (
        DateType,
        DecimalType,
        TimestampType,
        TimestamptzType,
        TimeType,
    )
    from pyiceberg.utils.datetime import (
        days_to_date,
        micros_to_time,
        micros_to_timestamp,
        micros_to_timestamptz,
    )

    import polars as pl

    if isinstance(field_type, DateType):
        return days_to_date(value), pl.Date()
    if isinstance(field_type, TimeType):
        return micros_to_time(value), pl.Time()
    if isinstance(field_type, TimestamptzType):
        return micros_to_timestamptz(value), pl.Datetime("us", "UTC")
    if isinstance(field_type, TimestampType):
        return micros_to_timestamp(value), pl.Datetime("us")
    if isinstance(field_type, DecimalType):
        return value, pl.Decimal(field_type.precision, field_type.scale)
    return value, None
