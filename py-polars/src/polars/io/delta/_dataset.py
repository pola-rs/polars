from __future__ import annotations

import importlib.util
import os
import sys
import threading
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import polars as pl
from polars._utils.logging import eprint
from polars._utils.various import parse_version
from polars.exceptions import ComputeError
from polars.io.cloud._utils import (
    POLARS_STORAGE_CONFIG_KEYS,
    NoPickleOption,
    _get_path_scheme,
)
from polars.io.cloud.credential_provider._providers import (
    _get_credentials_from_provider_expiry_aware,
)
from polars.io.delta._utils import (
    _extract_table_statistics_from_delta_add_actions,
    _resolve_delta_lake_uri,
)
from polars.io.parquet.functions import scan_parquet
from polars.io.scan_options.cast_options import ScanCastOptions
from polars.schema import Schema

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from datetime import datetime

    from deltalake import DeltaTable

    from polars._typing import DeletionFiles, StorageOptionsDict
    from polars.io.cloud.credential_provider._builder import CredentialProviderBuilder
    from polars.lazyframe.frame import LazyFrame


# Not from `deltalake.table`: those describe deltalake's own readers.
_MAX_READER_VERSION = 3
# Reader version 2 tables may use column mapping (v3 lists it as a feature), which is
# not supported: data files then store columns under physical names.
_UNSUPPORTED_READER_VERSION = 2
_SUPPORTED_FEATURES = frozenset(
    {"deletionVectors", "timestampNtz", "variantType", "variantType-preview"}
)


def _check_reader_protocol(
    min_reader_version: int, reader_features: Sequence[str] | None
) -> None:
    """Raise if polars cannot read a table with this reader protocol."""
    from deltalake.exceptions import DeltaProtocolError

    if min_reader_version == _UNSUPPORTED_READER_VERSION:
        msg = f"delta table requires reader version {min_reader_version} (column mapping), which polars does not support"
        raise DeltaProtocolError(msg)
    if min_reader_version > _MAX_READER_VERSION:
        msg = f"delta table requires reader version {min_reader_version}, polars supports up to {_MAX_READER_VERSION}"
        raise DeltaProtocolError(msg)
    if min_reader_version >= 3 and reader_features is not None:
        missing_features = {*reader_features}.difference(_SUPPORTED_FEATURES)
        if len(missing_features) > 0:
            msg = f"delta table requires reader features {sorted(missing_features)}, which polars does not support"
            raise DeltaProtocolError(msg)


def _table_root(table_uri: str) -> str:
    """Return the table prefix used by native scan paths."""
    # Match file_uris() for local paths and our lakefs-to-s3 rewrite.
    root = table_uri.removeprefix("file://").replace("lakefs://", "s3://", 1)
    # Windows: "file:///C:/t" -> "/C:/t", but file_uris() gives "C:/t".
    if len(root) > 2 and root[0] == "/" and root[2] == ":" and root[1].isalpha():
        root = root[1:]
    return root if root.endswith("/") else root + "/"


def _source_sizes(
    paths: list[str], root: str, sizes: dict[str, int]
) -> list[int] | None:
    """Return sizes in scan order using exact table-relative paths.

    Return None if any path is outside the root or has no logged size.
    """
    out = []
    for path in paths:
        if not path.startswith(root):
            return None
        size = sizes.get(path[len(root) :])
        if size is None:
            return None
        out.append(size)
    return out


_STATISTICS_COLUMNS = ("num_records", "partition", "min", "max", "null_count")


@dataclass(kw_only=True)
class _DeltaScanInput:
    """What the scan builder needs, whichever planner produced it."""

    # One row per file in scan order: `path`, `size` (null if unknown), and when
    # loaded `num_records`, `partition`, `min`, `max`, `null_count` (those that exist).
    # deltalake's route does not build it unless asked (see `files`).
    file_table: pl.DataFrame | None = None
    schema: Schema
    partition_columns: set[str]
    version: int
    min_reader_version: int
    reader_features: Sequence[str] | None
    # Set if the table has deletion vectors: the `delta-deletion-vector` callback.
    deletion_vector_callback: Callable[[pl.DataFrame], pl.DataFrame] | None
    # What deltalake's route has instead of `file_table`: the `path` list, the `size`
    # list (None unless every size is known) and the add actions, if loaded. The
    # builder reads these directly: no conversion back and forth.
    path_lists: tuple[list[str], list[int] | None] | None = None
    add_actions: pl.DataFrame | None = None

    @property
    def files(self) -> pl.DataFrame:
        """The file table, built from the lists and add actions if need be."""
        if self.file_table is None:
            assert self.path_lists is not None
            paths, sizes = self.path_lists
            files = pl.DataFrame(
                {"path": paths, "size": sizes or [None] * len(paths)},
                schema={"path": pl.String, "size": pl.Int64},
            )
            if self.add_actions is not None:
                files = files.with_columns(
                    self.add_actions.select(
                        c for c in _STATISTICS_COLUMNS if c in self.add_actions.columns
                    )
                )
            self.file_table = files
        return self.file_table


def _check_deltalake_reads_deletion_vectors() -> None:
    import deltalake

    dv_min_version = (1, 4, 2)
    installed = parse_version(deltalake.__version__)
    if installed < dv_min_version:
        msg = (
            f"reading delta deletion vectors requires "
            f"deltalake >= {'.'.join(str(v) for v in dv_min_version)}, "
            f"found {installed}."
        )
        raise ImportError(msg)


def _deltalake_scan_input(
    table: DeltaTable, *, table_uri: str, load_statistics: bool, verbose: bool
) -> _DeltaScanInput:
    """Pair deltalake's file list, sizes and add actions into one file table."""
    partition_columns = set(table.metadata().partition_columns)
    schema = Schema(table.schema())

    start_time = perf_counter()

    if verbose:
        eprint("DeltaDataset: to_dataset_scan(): begin path expansion")

    paths = table.file_uris()

    if table_uri.startswith("lakefs://"):
        paths = [path.replace("lakefs://", "s3://") for path in paths]

    if verbose:
        elapsed = perf_counter() - start_time
        eprint(
            "DeltaDataset: to_dataset_scan(): "
            f"native scan_parquet(): "
            f"num_files: {len(paths)}, "
            f"path expansion time: {elapsed:.3f}s"
        )

    # Private delta-rs API: fetch sizes without materializing add-action statistics.
    source_sizes = _source_sizes(
        paths, _table_root(table.table_uri), table._table.get_add_file_sizes()
    )

    if source_sizes is None and verbose:
        eprint(
            "DeltaDataset: to_dataset_scan(): "
            "cannot pair add file sizes with file_uris(), skipping sizes"
        )

    # Partition values come from the log, as paths need not be hive-style, so
    # partitioned tables load the add actions even when statistics are not needed.
    add_actions = None
    if load_statistics or partition_columns:
        add_actions = pl.DataFrame(table.get_add_actions())
        if partition_columns:
            from urllib.parse import unquote

            if not all(
                path.endswith(unquote(add_path))
                for path, add_path in zip(paths, add_actions["path"], strict=True)
            ):
                msg = "delta add actions are not in file_uris() order"
                raise ComputeError(msg)

    protocol = table.protocol()
    reader_features = protocol.reader_features
    has_deletion_vectors = (
        reader_features is not None and "deletionVectors" in reader_features
    )

    deletion_vector_callback = None
    if has_deletion_vectors:
        _check_deltalake_reads_deletion_vectors()

        def deletion_vector_callback(requested_paths: pl.DataFrame) -> pl.DataFrame:
            delta_deletion_vectors = _fetch_deletion_vectors(table)
            if delta_deletion_vectors is None:
                return pl.DataFrame(
                    {"selection_vector": [None] * len(requested_paths)},
                    schema={"selection_vector": pl.List(pl.Boolean)},
                )
            return _extract_delta_deletion_vectors(
                requested_paths,
                delta_deletion_vectors,
                table_root=_table_root(table.table_uri),
            )

    return _DeltaScanInput(
        schema=schema,
        partition_columns=partition_columns,
        version=table.version(),
        min_reader_version=protocol.min_reader_version,
        reader_features=reader_features,
        deletion_vector_callback=deletion_vector_callback,
        path_lists=(paths, source_sizes),
        add_actions=add_actions,
    )


def _scan_delta_files(
    scan_input: _DeltaScanInput,
    *,
    storage_options: StorageOptionsDict | None,
    credential_provider_builder: CredentialProviderBuilder | None,
    filter_columns: list[str] | None,
    best_effort_statistics_columns: list[str],
    load_statistics: bool,
    verbose: bool,
) -> LazyFrame:
    """Build the `scan_parquet` of a file table, whichever planner produced it."""
    # The add actions where deltalake's route has them (as before the file table), else
    # the file table: the statistics and partition columns are the same.
    files = (
        scan_input.add_actions
        if scan_input.path_lists is not None
        else scan_input.files
    )
    schema = scan_input.schema
    partition_columns = scan_input.partition_columns
    hive_schema = Schema({k: v for k, v in schema.items() if k in partition_columns})

    table_statistics = (
        _extract_table_statistics_from_delta_add_actions(
            files,
            filter_columns=filter_columns or [],
            best_effort_columns=best_effort_statistics_columns,
            schema=schema,
            verbose=verbose,
        )
        if load_statistics and files is not None
        else None
    )
    hive_partitions = None
    if partition_columns and files is not None:
        hive_partitions = files.select(
            pl.col("partition").struct.field(*hive_schema)
        ).cast(hive_schema)

    if scan_input.path_lists is not None:
        paths, source_sizes = scan_input.path_lists
    else:
        sizes = scan_input.files["size"]
        paths = scan_input.files["path"].to_list()
        source_sizes = None if sizes.null_count() > 0 else sizes.to_list()

    deletion_files: DeletionFiles | None = None
    if scan_input.deletion_vector_callback is not None:
        deletion_files = ("delta-deletion-vector", scan_input.deletion_vector_callback)

    return scan_parquet(
        paths,
        hive_schema=hive_schema if len(partition_columns) > 0 else None,
        hive_partitioning=len(partition_columns) > 0,
        cast_options=ScanCastOptions._default_iceberg(),
        missing_columns="insert",
        extra_columns="ignore",
        storage_options=storage_options,
        credential_provider=credential_provider_builder,  # type: ignore[arg-type]
        _table_statistics=table_statistics,
        _hive_partitions=hive_partitions,
        _deletion_files=deletion_files,
        _source_sizes=source_sizes,
    )


def _statistics_request(
    filter_columns: list[str] | None, statistics_columns: list[str] | None
) -> tuple[list[str], bool]:
    """Return the best-effort statistics columns and whether to load statistics."""
    # Statistics of columns that are not filtered on are best effort.
    best_effort = [
        c for c in statistics_columns or [] if c not in (filter_columns or [])
    ]
    return best_effort, filter_columns is not None or bool(best_effort)


def _native_planner() -> str | None:
    """`POLARS_DELTA_PLANNER`: `deltalake` (never native) or `native` (strict)."""
    return os.environ.get("POLARS_DELTA_PLANNER")


# Column types whose partition values and statistics the native route is proven to read
# exactly as deltalake's (the harness in `test_delta_native.py` has a table of each).
_NATIVE_SCALAR_TYPES = frozenset(
    {
        pl.Int8,
        pl.Int16,
        pl.Int32,
        pl.Int64,
        pl.Float32,
        pl.Float64,
        pl.String,
        pl.Binary,
        pl.Date,
        pl.Boolean,
    }
)


def _native_type_proven(dtype: pl.DataType, *, nested: bool) -> bool:
    """Whether a partition or statistics column of this type may be read natively."""
    if dtype in _NATIVE_SCALAR_TYPES or isinstance(dtype, pl.Decimal):
        return True
    if isinstance(dtype, pl.Datetime):
        return dtype.time_unit == "us" and dtype.time_zone in (None, "UTC")
    # Statistics are Kernel's, per struct field; partition columns are never structs.
    if nested and isinstance(dtype, pl.Struct):
        return all(_native_type_proven(f.dtype, nested=True) for f in dtype.fields)
    return False


def _check_native_types(
    schema: Schema, partition_columns: list[str], files: pl.DataFrame
) -> None:
    """
    Raise `NotImplementedError` for a column of a type not read natively.

    Only the columns the native route reads values of: the partition columns, and the
    leaves of the statistics schema (the `min` and `max` fields of the file table).
    Other columns (a List or a Map) are read by the Parquet reader as on any route.
    """
    columns = [(c, schema[c], False) for c in partition_columns]
    for stat in ("min", "max"):
        if stat in files.columns:
            dtype = files.schema[stat]
            assert isinstance(dtype, pl.Struct)
            columns += [(f.name, f.dtype, True) for f in dtype.fields]
    for name, dtype, nested in columns:
        if not _native_type_proven(dtype, nested=nested):
            msg = f"column {name!r} of type {dtype} is not read natively"
            raise NotImplementedError(msg)


_NATIVE_SCHEMES = frozenset({None, "file", "s3", "gs", "az", "abfs", "abfss"})
_UNRESOLVED: Any = object()


def _version_timestamp_ms(version: datetime) -> int:
    """Milliseconds since the epoch of a version time: naive is UTC, floored to ms."""
    from datetime import UTC, datetime

    delta = (
        version.astimezone(UTC) if version.tzinfo is not None else version
    ) - datetime(1970, 1, 1, tzinfo=UTC if version.tzinfo is not None else None)
    microseconds = (
        delta.days * 86_400 + delta.seconds
    ) * 1_000_000 + delta.microseconds
    # Floored, as deltalake does: before the epoch, a fraction of a millisecond is in
    # the earlier millisecond.
    return microseconds // 1000


@dataclass(frozen=True)
class _NativeTable:
    """
    The table a dataset resolved natively at its first open (never changed afterwards).

    Its location, version and file list are the whole table: nothing reopens the table
    through another planner, and nothing reads the log again.
    """

    # The location main's code resolves (one string for every route) and the storage
    # options resolved with it, handed to the plugin.
    location: str
    storage_options: Any
    version: int
    schema: Schema
    partition_columns: list[str]
    min_reader_version: int
    reader_features: list[str] | None
    # One row per file, with the statistics of the table's indexed columns and the
    # deletion vector descriptors (`path`, `size`, `num_records`, `partition`, `min`,
    # `max`, `null_count`, `deletion_vector`).
    files: pl.DataFrame
    # The plugin snapshot, which decodes the deletion vectors; dropping it releases it.
    snapshot: Any


@dataclass
class _Route:
    """
    What a dataset decided at its first open, once.

    `table` is set if the native route took the dataset (then nothing else runs it).
    Otherwise deltalake's route runs it as main's `DeltaDataset` does; after a fallback
    `location` and `storage_options` are what the native attempt resolved, which main's
    code opens with (an unset `location`: the dataset's own arguments).
    """

    table: _NativeTable | None = None
    location: str | None = None
    storage_options: Any = _UNRESOLVED


@dataclass(kw_only=True)
class DeltaDataset:
    """Dataset interface for Delta."""

    table_: NoPickleOption[DeltaTable]
    table_uri_: str | None
    version: int | str | datetime | None

    storage_options: StorageOptionsDict | None
    credential_provider_builder: CredentialProviderBuilder | None
    delta_table_options: dict[str, Any] | None

    use_pyarrow: bool
    pyarrow_options: dict[str, Any] | None

    # The route decided at the first open, and the lock that makes the first open happen
    # once (not pickled: a pickled dataset does its own first open).
    route_: NoPickleOption[_Route] = field(default_factory=NoPickleOption)
    open_lock_: NoPickleOption[threading.Lock] = field(
        default_factory=lambda: NoPickleOption(threading.Lock())
    )

    #
    # PythonDatasetProvider interface functions
    #

    def schema(self) -> Schema:
        """Fetch the schema of the table."""
        route = self._route()
        if route.table is not None:
            return route.table.schema
        return Schema(self.table().schema())

    def to_dataset_scan(
        self,
        *,
        existing_resolved_version_key: str | None = None,
        limit: int | None = None,
        projection: list[str] | None = None,
        filter_columns: list[str] | None = None,
        statistics_columns: list[str] | None = None,
        pyarrow_predicate: str | None = None,
    ) -> tuple[LazyFrame, str] | None:
        """Construct a LazyFrame scan."""
        import polars._utils.logging

        verbose = polars._utils.logging.verbose()

        if verbose:
            eprint(
                "DeltaDataset: to_dataset_scan(): "
                f"version: {self.version}, "
                f"limit: {limit}, "
                f"projection: {projection}, "
                f"filter_columns: {filter_columns}, "
                f"statistics_columns: {statistics_columns}, "
                f"use_pyarrow: {self.use_pyarrow}"
            )

        route = self._route()
        if route.table is not None:
            return self._native_to_dataset_scan(
                route.table,
                existing_resolved_version_key=existing_resolved_version_key,
                filter_columns=filter_columns,
                statistics_columns=statistics_columns,
                verbose=verbose,
            )

        table = self.table()
        version = self.version if self.version is not None else table.version()
        version_key = str(version)

        if (
            existing_resolved_version_key is not None
            and existing_resolved_version_key == version_key
        ):
            if verbose:
                eprint(
                    f"DeltaDataset: to_dataset_scan(): early return ({version_key = })"
                )

            return None

        if self.use_pyarrow:
            import polars.io.pyarrow_dataset.anonymous_scan
            from polars.lazyframe.frame import LazyFrame

            dataset = table.to_pyarrow_dataset(**(self.pyarrow_options or {}))

            pa_predicate_expr = None
            if pyarrow_predicate is not None:
                import pyarrow as pa

                from polars._utils.convert import (
                    to_py_date,
                    to_py_datetime,
                    to_py_time,
                    to_py_timedelta,
                )
                from polars.datatypes import Date, Datetime, Duration

                pa_predicate_expr = eval(
                    pyarrow_predicate,
                    {
                        "pa": pa,
                        "Date": Date,
                        "Datetime": Datetime,
                        "Duration": Duration,
                        "to_py_date": to_py_date,
                        "to_py_datetime": to_py_datetime,
                        "to_py_time": to_py_time,
                        "to_py_timedelta": to_py_timedelta,
                    },
                )

            func = partial(
                polars.io.pyarrow_dataset.anonymous_scan._scan_pyarrow_dataset_impl,
                dataset,
                n_rows=limit,
                predicate=pa_predicate_expr,
                with_columns=projection,
            )

            return LazyFrame._scan_python_function(
                dataset.schema, func, pyarrow=True, is_pure=True
            ), version_key

        best_effort_statistics_columns, load_statistics = _statistics_request(
            filter_columns, statistics_columns
        )

        scan_input = _deltalake_scan_input(
            table,
            table_uri=self.table_uri(),
            load_statistics=load_statistics,
            verbose=verbose,
        )

        return _scan_delta_files(
            scan_input,
            storage_options=self.storage_options,
            credential_provider_builder=self.credential_provider_builder,
            filter_columns=filter_columns,
            best_effort_statistics_columns=best_effort_statistics_columns,
            load_statistics=load_statistics,
            verbose=verbose,
        ), version_key

    #
    # Accessors
    #

    def table_uri(self) -> str:
        """Fetch the table URI."""
        if self.table_uri_ is None:
            table = self.table_.get()
            assert table is not None
            # Not via table(): pickling must not run the protocol check.
            self.table_uri_ = table.table_uri

        return self.table_uri_

    def table(self) -> DeltaTable:
        """Fetch the DeltaTable object (deltalake's route only)."""
        if (table := self.table_.get()) is None:
            # The first open of a deltalake-route dataset opens its table too, under
            # the lock, so that this is set by then.
            route = self._route()
            # A dataset the native route took never opens a deltalake table.
            assert route.table is None, "this dataset reads its table natively"
            table = self.table_.get()
            assert table is not None

        # Also checks a user-supplied DeltaTable.
        protocol = table.protocol()
        _check_reader_protocol(protocol.min_reader_version, protocol.reader_features)
        return table

    def _resolve_storage_options(self) -> StorageOptionsDict | None:
        """The storage options with the credential provider's credentials in them."""
        credential_provider_creds = {}

        if self.credential_provider_builder and (
            provider := self.credential_provider_builder.build_credential_provider()
        ):
            credential_provider_creds = (
                _get_credentials_from_provider_expiry_aware(provider) or {}
            )

        if self.storage_options is None and self.credential_provider_builder is None:
            return None
        return {**(self.storage_options or {}), **credential_provider_creds}

    #
    # The first open: the route is decided once, here
    #

    def _route(self) -> _Route:
        """The route of this dataset, decided at the first call (under a lock)."""
        if (route := self.route_.get()) is not None:
            return route
        lock = self.open_lock_.get()
        assert lock is not None
        with lock:
            if (route := self.route_.get()) is None:
                route = self._first_open()
                if route.table is None and self.table_.get() is None:
                    # The deltalake route's table opens inside the lock, and the route
                    # is published only once it has: a failed open decides nothing (the
                    # next call opens afresh, location and credentials resolved again,
                    # as main's `DeltaDataset` does) and clears nothing.
                    self.table_.set(self._open_deltalake_table(route))
                self.route_.set(route)
        return route

    def _open_deltalake_table(self, route: _Route) -> DeltaTable:
        from polars.io.delta._utils import _get_delta_lake_table

        assert self.table_uri_ is not None
        return _get_delta_lake_table(
            table_path=(
                route.location if route.location is not None else self.table_uri_
            ),
            version=self.version,
            storage_options=(
                self._resolve_storage_options()
                if route.storage_options is _UNRESOLVED
                else route.storage_options
            ),
            delta_table_options=self.delta_table_options,
        )

    def _first_open(self) -> _Route:
        """
        Decide the route: native with its resolved table, or deltalake's.

        In order: the location (main's own resolution, once; the same string goes to the
        native attempt and to any fallback), the storage options (credentials asked of
        the provider once, as main does), the version, the snapshot and its file list
        (one replay of the log), then every eligibility check. A refusal falls back,
        here and nowhere later; strict mode (`POLARS_DELTA_PLANNER=native`) raises it.
        """
        strict = _native_planner() == "native"
        if not self._native_eligible():
            if strict:
                msg = "POLARS_DELTA_PLANNER=native: this scan cannot use the native planner"
                raise ComputeError(msg)
            return _Route()

        assert self.table_uri_ is not None
        # Errors of these two are the caller's, as on deltalake's route.
        location = _resolve_delta_lake_uri(self.table_uri_)
        options = self._resolve_storage_options()
        try:
            return _Route(table=self._native_open(location, options))
        except Exception as e:
            from deltalake.exceptions import DeltaProtocolError

            # Main's own error; strict mode shows native errors.
            if isinstance(e, DeltaProtocolError) or strict:
                raise
            import polars._utils.logging

            if polars._utils.logging.verbose():
                eprint(f"DeltaDataset: native planner failed, using deltalake: {e!r}")
            return _Route(location=location, storage_options=options)

    def _native_eligible(self) -> bool:
        """Whether the native route may take this scan; else deltalake's runs it."""
        # Not a user-supplied DeltaTable (`table_` is only set here by then).
        uri = self.table_uri_
        if (
            _native_planner() == "deltalake"
            or uri is None
            or self.table_.get() is not None
            or self.use_pyarrow
            or self.delta_table_options  # none is a no-op
            or isinstance(self.version, bool)
            or _get_path_scheme(uri) not in _NATIVE_SCHEMES
            or (_get_path_scheme(uri) is None and sys.platform == "win32")
            or not all(
                isinstance(v, str) for v in (self.storage_options or {}).values()
            )
            or importlib.util.find_spec("deltalake") is None
            or importlib.util.find_spec("polars_delta") is None
        ):
            return False

        import polars._plr as plr

        return hasattr(plr, "_delta_plugin_plan")

    def _native_open(self, location: str, options: Any) -> _NativeTable:
        """Open the table with the plugin and check that it may be read natively."""
        import polars._plr as plr
        import polars._utils.logging
        from polars.dataframe import DataFrame

        version = self.version
        timestamp_ms = None
        if isinstance(version, str):
            # deltalake's parser of version strings is stricter than `fromisoformat`.
            msg = "a version given as a string is resolved by deltalake"
            raise NotImplementedError(msg)
        if version is not None and not isinstance(version, int):
            timestamp_ms, version = _version_timestamp_ms(version), None

        uri = location
        if _get_path_scheme(uri) is None:
            # The plugin takes a URL (the resolved path is absolute).
            uri = Path(uri).as_uri()
        plugin_options = {
            k: v
            for k, v in (options or {}).items()
            if k not in POLARS_STORAGE_CONFIG_KEYS
        }
        t_plan = perf_counter()
        header, schema, files, snapshot = plr._delta_plugin_plan(
            table_uri=uri,
            version=version,
            timestamp_ms=timestamp_ms,
            storage_options=plugin_options or None,
            verbose=polars._utils.logging.verbose(),
        )
        if polars._utils.logging.verbose():
            eprint(f"DeltaDataset: _delta_plugin_plan() {perf_counter() - t_plan:.4f}s")
        _check_reader_protocol(header["min_reader_version"], header["reader_features"])

        schema = Schema(schema)
        partition_columns = list(header["partition_columns"])
        files = DataFrame._from_pydf(files)
        _check_native_types(schema, partition_columns, files)
        return _NativeTable(
            location=location,
            storage_options=options,
            version=header["version"],
            schema=schema,
            partition_columns=partition_columns,
            min_reader_version=header["min_reader_version"],
            reader_features=header["reader_features"],
            files=files,
            snapshot=snapshot,
        )

    #
    # Native planning, from the resolved table
    #

    def _native_scan_input(self, table: _NativeTable) -> _DeltaScanInput:
        import polars._utils.logging

        verbose = polars._utils.logging.verbose()
        files = table.files
        start_time = perf_counter()
        if verbose:
            eprint("DeltaDataset: to_dataset_scan(): begin path expansion")
        if verbose:
            # As on deltalake's route.
            eprint(
                "DeltaDataset: to_dataset_scan(): "
                f"native scan_parquet(): "
                f"num_files: {files.height}, "
                f"path expansion time: {perf_counter() - start_time:.3f}s"
            )
        t_prep = perf_counter()
        features = table.reader_features
        callback = None
        if features is not None and "deletionVectors" in features:
            _check_deltalake_reads_deletion_vectors()
            callback = self._native_deletion_vector_callback(table)

        if verbose:
            eprint(
                "DeltaDataset: native builder prep (deletion vectors) "
                f"{perf_counter() - t_prep:.4f}s"
            )
        return _DeltaScanInput(
            file_table=files,
            schema=table.schema,
            partition_columns=set(table.partition_columns),
            version=table.version,
            min_reader_version=table.min_reader_version,
            reader_features=features,
            deletion_vector_callback=callback,
        )

    @staticmethod
    def _native_deletion_vector_callback(
        table: _NativeTable,
    ) -> Callable[[pl.DataFrame], pl.DataFrame]:
        """
        The `delta-deletion-vector` callback: keep masks for the requested paths only.

        It keeps the plugin's snapshot and the descriptors (small), reads the deletion
        vectors of the files it is asked for when the scan runs, as deltalake's route
        does, and caches no mask across calls.
        """
        import polars._plr as plr
        from polars.dataframe import DataFrame

        snapshot = table.snapshot
        descriptors = (
            table.files.filter(pl.col("deletion_vector").is_not_null()).select(
                "path",
                pl.col("deletion_vector").struct.unnest(),
                "num_records",
            )
            if "deletion_vector" in table.files.columns
            else None
        )

        def callback(requested_paths: pl.DataFrame) -> pl.DataFrame:
            nulls = pl.DataFrame(
                {"selection_vector": [None] * len(requested_paths)},
                schema={"selection_vector": pl.List(pl.Boolean)},
            )
            if descriptors is None or descriptors.height == 0:
                return nulls
            # The paths come from the same table: no normalisation.
            wanted = (
                requested_paths.select("path")
                .with_row_index("i")
                .join(descriptors, on="path", how="inner")
            )
            if wanted.height == 0:
                return nulls
            masks = DataFrame._from_pydf(
                plr._delta_plugin_dv_masks(snapshot, wanted.drop("i", "path")._df)
            )
            by_row = wanted.select("i").hstack(masks)
            return (
                requested_paths.with_row_index("i")
                .join(by_row, on="i", how="left", maintain_order="left")
                .select("selection_vector")
            )

        return callback

    def _native_to_dataset_scan(
        self,
        table: _NativeTable,
        *,
        existing_resolved_version_key: str | None,
        filter_columns: list[str] | None,
        statistics_columns: list[str] | None,
        verbose: bool,
    ) -> tuple[LazyFrame, str] | None:
        """`to_dataset_scan()` from the table the first open resolved."""
        version_key = str(self.version if self.version is not None else table.version)
        if existing_resolved_version_key == version_key:
            if verbose:
                eprint(
                    f"DeltaDataset: to_dataset_scan(): early return ({version_key = })"
                )
            return None

        best_effort, load_statistics = _statistics_request(
            filter_columns, statistics_columns
        )
        scan_input = self._native_scan_input(table)

        t_scan = perf_counter()
        result = (
            _scan_delta_files(
                scan_input,
                storage_options=self.storage_options,
                credential_provider_builder=self.credential_provider_builder,
                filter_columns=filter_columns,
                best_effort_statistics_columns=best_effort,
                load_statistics=load_statistics,
                verbose=verbose,
            ),
            version_key,
        )
        if verbose:
            eprint(f"DeltaDataset: _scan_delta_files() {perf_counter() - t_scan:.4f}s")
        return result

    def __getstate__(self) -> dict[str, Any]:
        self.table_uri()
        return self.__dict__

    def __setstate__(self, state: dict[str, Any]) -> None:
        # The route is not pickled: the unpickled dataset does its own first open.
        self.__dict__ = {
            **state,
            "route_": NoPickleOption(),
            "open_lock_": NoPickleOption(threading.Lock()),
        }


# Characters delta-rs leaves unescaped in cloud file_uris(): printable ASCII except the
# URL path percent-encode set (space, `"`, `<`, `>`, backtick, `{` and `}`). Its URL
# join reads `#` and `?` as fragment and query delimiters, so these stay unescaped too.
_URL_PATH_SAFE = "!#$%&'()*+,-./:;=?@[\\]^_|~"


def _dv_path_key(path: str, table_root: str | None) -> str:
    """Return the deletion vector `path` as file_uris() gives it.

    Below the table root, file_uris() decodes local paths and gives cloud paths as a
    URL path, while deletion vector paths keep the log's percent-encoding.
    """
    from urllib.parse import quote, unquote

    root = table_root if table_root and path.startswith(table_root) else ""
    rel = unquote(path[len(root) :])
    if "://" in path:
        rel = quote(rel, safe=_URL_PATH_SAFE)
    return root + rel


def _extract_delta_deletion_vectors(
    requested_paths: pl.DataFrame,
    delta_deletion_vectors: pl.DataFrame,
    table_root: str | None = None,
) -> pl.DataFrame:
    """
    Extract the deletion_vectors for the provided requested_paths.

    Input requested_paths schema is "path": String.
    Output series schema is "selection_vector": List(Boolean), maintaining order.

    The selection_vector from deltalake is a keep-mask (True = keep).

    `table_root` is the table prefix of the requested paths (see `_table_root`).
    """
    assert requested_paths.schema == {"path": pl.String}

    delta_dv_schema = {"filepath": pl.String, "selection_vector": pl.List(pl.Boolean)}
    delta_deletion_vectors = delta_deletion_vectors.select(delta_dv_schema.keys())
    assert delta_deletion_vectors.schema == delta_dv_schema

    file_prefix = "file://" if sys.platform != "win32" else "file:///"
    delta_deletion_vectors = delta_deletion_vectors.with_columns(
        pl.col("filepath")
        .str.replace("^lakefs://", "s3://")
        .str.strip_prefix(file_prefix)
    )
    # Only paths with a percent-escape can differ from their file_uris() form.
    filepath = delta_deletion_vectors["filepath"]
    escaped = filepath.str.contains("%", literal=True).fill_null(False).arg_true()
    if len(escaped) > 0:
        keys = [_dv_path_key(p, table_root) for p in filepath.gather(escaped).to_list()]
        delta_deletion_vectors = delta_deletion_vectors.with_columns(
            filepath.clone().scatter(escaped, keys)
        )
    joined_df = (
        requested_paths.lazy()
        .with_columns(
            pl.col("path")
            .str.replace("^lakefs://", "s3://")
            .str.strip_prefix(file_prefix)
        )
        .join(
            delta_deletion_vectors.lazy(),
            left_on="path",
            right_on="filepath",
            how="left",
            maintain_order="left",
        )
        .select(["selection_vector"])
        ._collect_eager()
    )

    assert joined_df.height == len(requested_paths)

    return joined_df


def _fetch_deletion_vectors(table: DeltaTable) -> pl.DataFrame | None:
    """
    Fetch the deletion_vectors, mapping file_uri to "deletion_vector".

    Schema: {"filepath": pl.String, "selection_vector": pl.List(pl.Boolean)}

    The selection_vector from deltalake is a keep-mask (True = keep), so
    the more accurate term would be "selection_vector".

    Returns None if the table has no deletion vectors.
    """
    import polars._utils.logging

    verbose = polars._utils.logging.verbose()

    dv_table = pl.DataFrame(table.deletion_vectors())

    if verbose and dv_table.height > 0:
        eprint(f"DeltaDataset: has deletion_vectors, file_count: {len(dv_table)}")

    if len(dv_table) == 0:
        return None

    return dv_table
