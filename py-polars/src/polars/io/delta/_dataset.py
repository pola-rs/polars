from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from threading import Event, Lock
from time import perf_counter, time
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit

import polars as pl
from polars._utils.logging import eprint
from polars._utils.various import parse_version
from polars._utils.wrap import wrap_df
from polars.exceptions import ComputeError
from polars.io.cloud._utils import (
    POLARS_STORAGE_CONFIG_KEYS,
    _get_path_scheme,
)
from polars.io.cloud.credential_provider._builder import (
    CredentialProviderBuilder,
    InitializedCredentialProvider,
)
from polars.io.cloud.credential_provider._providers import (
    _resolve_credentials_from_provider,
)
from polars.io.delta._utils import (
    _extract_table_statistics_from_delta_add_actions,
)
from polars.io.parquet.functions import scan_parquet
from polars.io.scan_options.cast_options import ScanCastOptions
from polars.schema import Schema

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from deltalake import DeltaTable

    from polars._plr import _DeltaDeletionVectorReader
    from polars._typing import DeletionFiles, PolarsDataType, StorageOptionsDict
    from polars.io.cloud._utils import NoPickleOption
    from polars.io.cloud.credential_provider._builder import (
        CredentialProviderBuilderImpl,
    )
    from polars.io.cloud.credential_provider._providers import (
        CredentialProviderFunction,
        CredentialProviderFunctionReturn,
    )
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
    if min_reader_version == _UNSUPPORTED_READER_VERSION:
        msg = f"delta table requires reader version {min_reader_version} (column mapping), which polars does not support"
    elif min_reader_version > _MAX_READER_VERSION:
        msg = f"delta table requires reader version {min_reader_version}, polars supports up to {_MAX_READER_VERSION}"
    elif min_reader_version >= 3 and (
        missing_features := set(reader_features or ()).difference(_SUPPORTED_FEATURES)
    ):
        msg = f"delta table requires reader features {sorted(missing_features)}, which polars does not support"
    else:
        return

    from deltalake.exceptions import DeltaProtocolError

    raise DeltaProtocolError(msg)


def _table_root(table_uri: str) -> str:
    """Return the table prefix used by native scan paths."""
    # Match file_uris() for local paths and our lakefs-to-s3 rewrite.
    root = table_uri.removeprefix("file://").replace("lakefs://", "s3://", 1)
    # Windows: "file:///C:/t" -> "/C:/t", but file_uris() gives "C:/t". Elsewhere
    # "/C:/t" is a directory named `C:` below the root.
    if (
        sys.platform == "win32"
        and len(root) > 2
        and root[0] == "/"
        and root[2] == ":"
        and root[1].isalpha()
    ):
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


_ADD_SCHEME_AUTHORITY = r"^[A-Za-z][A-Za-z0-9+.\\-]*://[^/]*/?"


def _check_add_actions_order(paths: list[str], add_actions: pl.DataFrame) -> None:
    """Raise unless the add actions are in the order of `paths` (`file_uris()`)."""
    # The add path, without a `scheme://authority` (shallow clones, `s3://`, lakefs
    # hold absolute paths), is compared segment by segment with the end of its
    # `file_uris()` entry: the partition folders and the file name, so a swap of
    # same-named files in different partition folders is caught. The table root is
    # never compared: its rendering differs per backend and deltalake version (the
    # local root is encoded in `table_uri` but not in file paths, roots may hold spaces,
    # `#` or non-ASCII characters), and every such mismatch would reject a correct
    # table. Each segment pair matches in its raw or once-decoded form, as
    # `file_uris()` decodes once (local) or re-encodes some characters (S3, `Café=New
    # York` partitions); segments split on `/` and `\` (Windows UNC `file_uris()` use
    # backslashes), and an add path with an encoded `%2F` is also split after decoding.
    # Empty segments are dropped (deltalake builds `file_uris()` through object_store
    # paths, which drop a leading or trailing `/` and `//`). Whatever
    # `uri.endswith(unquote(add_path))` accepts is accepted here too. The raw-or-decoded
    # matching can also accept a swap that comparison rejects when a name holds a
    # literal `%XX` (local `x%41.parquet` against add `xA.parquet`), as can the `%20`
    # fast path.
    if "path" not in add_actions.columns or add_actions.height != len(paths):
        msg = "delta add actions are not in file_uris() order"
        raise ComputeError(msg)
    add = pl.col("add").str.replace(_ADD_SCHEME_AUTHORITY, "")
    uri = pl.col("uri")

    def ends_with(path: pl.Expr) -> pl.Expr:
        return uri.str.ends_with("/" + path) | (uri == path)

    # Vectorized: an add path that is the exact end of its URI at a segment boundary,
    # raw or with `%20` decoded (the usual difference for local URIs).
    differing = (
        pl.DataFrame(
            {
                "uri": pl.Series(paths, dtype=pl.String),
                "add": add_actions["path"].cast(pl.String),
            }
        )
        .with_row_index()
        .filter(
            pl.col("add").is_null()
            | ~(
                ~add.str.contains("\\", literal=True)
                & (
                    ends_with(add)
                    | ends_with(add.str.replace_all("%20", " ", literal=True))
                )
            )
        )
        .select("index", "uri", "add")
    )
    if differing.height == 0:
        return
    import re
    from urllib.parse import unquote

    def split(x: str) -> list[str]:
        return [segment for segment in re.split(r"[/\\]", x) if segment]

    def segments_match(u: str, a: str) -> bool:
        return bool({u, unquote(u)} & {a, unquote(a)})

    def matches(uri: str, add: str | None) -> bool:
        if add is None:
            return False
        uri_segments = split(uri)
        add = re.sub(_ADD_SCHEME_AUTHORITY, "", add)
        for add_segments in (split(add), split(unquote(add))):
            k = len(add_segments)
            if 0 < k <= len(uri_segments) and all(
                segments_match(u, a)
                for u, a in zip(uri_segments[-k:], add_segments, strict=True)
            ):
                return True
        return False

    for uri_, add_ in zip(differing["uri"], differing["add"], strict=True):
        if not matches(uri_, add_):
            msg = "delta add actions are not in file_uris() order"
            raise ComputeError(msg)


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
    # Everything below is read from one snapshot: the version is read first and checked
    # last, and a shared table refreshed in between raises (the schema, partition
    # columns or files may belong to another version).
    version = table.version()
    partition_columns = set(table.metadata().partition_columns)
    schema = Schema(table.schema())

    start_time = perf_counter()

    if verbose:
        eprint("DeltaDataset: to_dataset_scan(): begin path expansion")

    # file_uris(), the sizes and get_add_actions() are separate calls into delta-rs:
    # for one loaded snapshot they list the same active files in the same order (both
    # walk its materialized add batches), so a path and its add action pair by
    # position. The version guard catches a refresh in between, but not one away and
    # back, so the file names of the add actions are also checked against `paths`.
    paths = table.file_uris()

    if len(set(paths)) != len(paths):
        msg = "deltalake listed two files of the table under the same path"
        raise ComputeError(msg)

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

    add_actions = None
    if load_statistics or partition_columns:
        add_actions = pl.DataFrame(table.get_add_actions())

    protocol = table.protocol()
    reader_features = protocol.reader_features
    _check_reader_protocol(protocol.min_reader_version, reader_features)

    if source_sizes is None and verbose:
        eprint(
            "DeltaDataset: to_dataset_scan(): "
            "cannot pair add file sizes with file_uris(), skipping sizes"
        )

    has_deletion_vectors = (
        reader_features is not None and "deletionVectors" in reader_features
    )

    # The deletion vectors are read now, inside the guarded window, and the callback
    # closes over them: the shared table may be refreshed before the scan is collected.
    deletion_vectors = None
    if has_deletion_vectors:
        _check_deltalake_reads_deletion_vectors()
        deletion_vectors = _fetch_deletion_vectors(table)
        dv_table_root = _table_root(table.table_uri)

    if table.version() != version or (
        add_actions is not None and add_actions.height != len(paths)
    ):
        msg = "the delta table changed while its files were being listed"
        raise ComputeError(msg)

    if add_actions is not None:
        _check_add_actions_order(paths, add_actions)

    # Read the single-item metadata again: a refresh away and back around one of those
    # reads leaves the files of one version with the schema, partition columns or
    # protocol of another. A deliberate race from another thread (timed refreshes
    # around both reads of one item, or around the deletion vector read) cannot be
    # detected from repeated reads of a mutable DeltaTable: only an unshared table
    # guarantees one snapshot.
    protocol_again = table.protocol()
    if (
        set(table.metadata().partition_columns) != partition_columns
        or Schema(table.schema()) != schema
        or protocol_again.min_reader_version != protocol.min_reader_version
        or protocol_again.reader_features != reader_features
    ):
        msg = "the delta table changed while its files were being listed"
        raise ComputeError(msg)

    deletion_vector_callback = None
    if has_deletion_vectors:

        def deletion_vector_callback(requested_paths: pl.DataFrame) -> pl.DataFrame:
            if deletion_vectors is None:
                return pl.DataFrame(
                    {"selection_vector": [None] * len(requested_paths)},
                    schema={"selection_vector": pl.List(pl.Boolean)},
                )
            return _extract_delta_deletion_vectors(
                requested_paths, deletion_vectors, table_root=dv_table_root
            )

    return _DeltaScanInput(
        schema=schema,
        partition_columns=partition_columns,
        version=version,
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
    # The protocol is read from the table in the same step as its files, so it is
    # checked here: the table can be refreshed after `table()` checked it.
    _check_reader_protocol(scan_input.min_reader_version, scan_input.reader_features)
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
        glob=False,
        _expand_paths=False,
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


_NATIVE_SCHEMES = frozenset({None, "file", "s3", "gs", "az", "abfs", "abfss"})
_NATIVE_REQUIRED = (
    "POLARS_DELTA_PLANNER=native: this scan cannot use the native planner"
)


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


def _local_file_uri_path(uri: str) -> str | None:
    """Decode a supported local file URL before resolving its symlinks."""
    if any(c in uri for c in "#?\\") or any(ord(c) < 32 for c in uri):
        return None
    try:
        parts = urlsplit(uri)
        if parts.netloc.lower() not in ("", "localhost"):
            return None
        # Avoid interpreting an escaped separator or a malformed escape as a filename.
        if "%2f" in parts.path.lower() or re.search(r"%(?![0-9a-fA-F]{2})", parts.path):
            return None
        path = unquote(parts.path, errors="strict")
    except ValueError:
        return None
    if (
        not path.startswith("/")
        or path.startswith("//")
        or "\0" in path
        or any(part in (".", "..") for part in path.split("/"))
    ):
        return None
    return path


def _native_type_proven(dtype: PolarsDataType, *, nested: bool) -> bool:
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
    schema: Schema, partition_columns: tuple[str, ...], files: pl.DataFrame
) -> None:
    """Check the types of partition values and statistics read from the log."""
    columns: list[tuple[str, PolarsDataType, bool]] = [
        (c, schema[c], False) for c in partition_columns
    ]
    for stat in ("min", "max"):
        if stat in files.columns:
            stat_dtype = files.schema[stat]
            assert isinstance(stat_dtype, pl.Struct)
            columns += [(f.name, f.dtype, True) for f in stat_dtype.fields]
    for name, dtype, nested in columns:
        if not _native_type_proven(dtype, nested=nested):
            msg = f"column {name!r} of type {dtype} is not read natively"
            from polars._plr import _DeltaUnsupportedError

            raise _DeltaUnsupportedError(msg)


def _timestamp_ms(version: datetime) -> int:
    if version.tzinfo is None:
        version = version.replace(tzinfo=UTC)
    delta = version.astimezone(UTC) - datetime(1970, 1, 1, tzinfo=UTC)
    return (delta.days * 86_400 + delta.seconds) * 1_000 + delta.microseconds // 1_000


class _SeededCredentialProviderBuilder(CredentialProviderBuilder):
    def __init__(
        self,
        original: CredentialProviderBuilder,
        fetch: CredentialProviderFunction,
    ) -> None:
        super().__init__(InitializedCredentialProvider(fetch))
        self._original = original

    def __reduce__(
        self,
    ) -> tuple[type[CredentialProviderBuilder], tuple[CredentialProviderBuilderImpl]]:
        return CredentialProviderBuilder, (self._original.credential_provider_init,)

    def _serialization_auto_init_config_json(self) -> str | None:
        return self._original._auto_init_config_json()


def _seeded_credential_builder(
    original: CredentialProviderBuilder,
    provider: CredentialProviderFunction,
    credentials: dict[str, str],
    expiry: int | None,
    opened: Event,
) -> CredentialProviderBuilder:
    cached = (credentials.copy(), expiry)
    lock = Lock()

    # The builder keys this closure by identity. The host and the Parquet scan share
    # credentials within this open, even if each creates its own store.
    def fetch() -> CredentialProviderFunctionReturn:
        nonlocal cached
        with lock:
            if opened.is_set() and cached[1] is not None and cached[1] <= int(time()):
                cached = provider()
            return cached

    return _SeededCredentialProviderBuilder(original, fetch)


@dataclass(frozen=True)
class _NativePin:
    location: str
    table_id: str
    version: int
    schema: Schema
    partition_columns: tuple[str, ...]
    min_reader_version: int
    reader_features: frozenset[str] | None


@dataclass(frozen=True)
class _NativeScan:
    pin: _NativePin
    scan_input: _DeltaScanInput
    storage_options: StorageOptionsDict | None
    credential_provider_builder: CredentialProviderBuilder | None
    reader: _DeltaDeletionVectorReader | None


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

    _open_lock: Lock = field(default_factory=Lock, init=False, repr=False)
    _native_scan: _NativeScan | None = field(default=None, init=False, repr=False)
    _native_pin: _NativePin | None = field(default=None, init=False, repr=False)
    _supplied_table: bool = field(default=False, init=False, repr=False)

    #
    # PythonDatasetProvider interface functions
    #

    def schema(self) -> Schema:
        """Fetch the schema of the table."""
        opened = self._open()
        if isinstance(opened, _NativeScan):
            return Schema(opened.scan_input.schema)
        return Schema(opened.schema())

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

        opened = self._open()
        version: int | str | datetime
        if isinstance(opened, _NativeScan):
            version = opened.pin.version
        else:
            version = self.version if self.version is not None else opened.version()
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

        if isinstance(opened, _NativeScan):
            best_effort, load_statistics = _statistics_request(
                filter_columns, statistics_columns
            )
            scan_input = opened.scan_input
            if opened.reader is not None:
                scan_input = replace(
                    scan_input, deletion_vector_callback=self._native_masks
                )
            return _scan_delta_files(
                scan_input,
                storage_options=opened.storage_options,
                credential_provider_builder=opened.credential_provider_builder,
                filter_columns=filter_columns,
                best_effort_statistics_columns=best_effort,
                load_statistics=load_statistics,
                verbose=verbose,
            ), version_key

        table = opened
        if self.use_pyarrow:
            import polars.io.pyarrow_dataset.anonymous_scan
            from polars.lazyframe.frame import LazyFrame

            version_before = table.version()
            dataset = table.to_pyarrow_dataset(**(self.pyarrow_options or {}))
            if table.version() != version_before:
                msg = "the delta table changed while its dataset was being built"
                raise ComputeError(msg)
            if self.version is None:
                version_key = str(version_before)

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

        # The key is the version the scan input was read at, not the upfront read: the
        # shared table may have been refreshed in between.
        if self.version is not None:
            version_key = str(self.version)
        else:
            version_key = str(scan_input.version)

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
        if self.table_uri_ is not None:
            return self.table_uri_
        table = self.table_.get()
        assert table is not None
        return table.table_uri

    def _open(self) -> DeltaTable | _NativeScan:
        from polars._utils.logging import verbose
        from polars.io.delta._utils import (
            _get_delta_lake_table,
            _resolve_delta_lake_uri,
        )

        if (native := self._native_scan) is not None:
            return native
        if (table := self.table_.get()) is not None:
            if (
                self.table_uri_ is None
                and not self._supplied_table
                and os.environ.get("POLARS_DELTA_PLANNER") == "native"
            ):
                raise NotImplementedError(_NATIVE_REQUIRED)
            protocol = table.protocol()
            _check_reader_protocol(
                protocol.min_reader_version, protocol.reader_features
            )
            if self.table_uri_ is None:
                self._supplied_table = True
            return table

        with self._open_lock:
            if (native := self._native_scan) is not None:
                return native
            if (table := self.table_.get()) is not None:
                return table

            assert self.table_uri_ is not None
            planner = os.environ.get("POLARS_DELTA_PLANNER")
            pin = self._native_pin
            source = (
                self._native_source()
                if pin is None and planner != "deltalake"
                else None
            )
            native_requested = pin is not None or source is not None
            if planner == "native" and not native_requested:
                raise NotImplementedError(_NATIVE_REQUIRED)

            location = self.table_uri_
            if pin is not None:
                location = pin.location
            elif source is not None:
                if _get_path_scheme(self.table_uri_) == "file":
                    location = Path(source).resolve(strict=True).as_uri()
                else:
                    location = _resolve_delta_lake_uri(source)

            original_builder = self.credential_provider_builder
            provider = (
                original_builder.build_credential_provider()
                if original_builder is not None
                else None
            )
            resolved_credentials = (
                _resolve_credentials_from_provider(provider)
                if provider is not None
                else None
            )
            creds, expiry, updates = resolved_credentials or ({}, None, {})
            options = (
                {**(self.storage_options or {}), **creds, **updates}
                if self.storage_options is not None
                or self.credential_provider_builder is not None
                else None
            )

            if native_requested:
                import polars._plr as plr

                strict = pin is not None or planner == "native"
                if hasattr(plr, "_DeltaPluginUnavailableError"):
                    opened = Event()
                    builder = (
                        _seeded_credential_builder(
                            original_builder, provider, creds, expiry, opened
                        )
                        if original_builder is not None
                        and provider is not None
                        and creds
                        else None
                    )
                    native_options = (
                        {**(self.storage_options or {}), **updates}
                        if builder is not None
                        else options
                    )
                    if pin is not None:
                        native_options = (
                            {**updates, **(self.storage_options or {})}
                            if updates
                            else self.storage_options
                        )
                    if provider is None:
                        # Rust can use the configured AWS profile without boto3.
                        builder = original_builder
                    try:
                        native = self._open_native(location, native_options, builder)
                    except (
                        plr._DeltaPluginUnavailableError,
                        plr._DeltaUnsupportedError,
                    ) as error:
                        if strict:
                            raise
                        if verbose():
                            reason = (
                                "native Delta planner plugin unavailable"
                                if isinstance(error, plr._DeltaPluginUnavailableError)
                                else "native Delta planner does not support this scan"
                            )
                            eprint(f"DeltaDataset: using deltalake: {reason}")
                    else:
                        opened.set()
                        self._native_scan = native
                        return native
                else:
                    msg = "this Polars build does not support the native Delta planner"
                    if strict:
                        raise ImportError(msg)
                    if verbose():
                        eprint(f"DeltaDataset: using deltalake: {msg}")

            table = _get_delta_lake_table(
                table_path=location,
                version=self.version,
                storage_options=options,
                delta_table_options=self.delta_table_options,
                resolved=native_requested,
            )
            protocol = table.protocol()
            _check_reader_protocol(
                protocol.min_reader_version, protocol.reader_features
            )
            self.table_.set(table)
            return table

    def _native_source(self) -> str | None:
        assert self.table_uri_ is not None
        scheme = _get_path_scheme(self.table_uri_)
        if (
            self._supplied_table
            or self.use_pyarrow
            or self.delta_table_options
            or (
                self.version is not None
                and (
                    not isinstance(self.version, (int, datetime))
                    or isinstance(self.version, bool)
                )
            )
            or scheme not in _NATIVE_SCHEMES
            or (scheme in (None, "file") and sys.platform == "win32")
            or any(
                not isinstance(value, str) and key not in POLARS_STORAGE_CONFIG_KEYS
                for key, value in (self.storage_options or {}).items()
            )
        ):
            return None
        if scheme == "file":
            return _local_file_uri_path(self.table_uri_)
        return self.table_uri_

    def _open_native(
        self,
        location: str,
        options: StorageOptionsDict | None,
        builder: CredentialProviderBuilder | None,
    ) -> _NativeScan:
        from polars._plr import _delta_plugin_plan
        from polars._utils.logging import verbose

        expected = self._native_pin
        version = expected.version if expected is not None else self.version
        uri = (
            Path(location).as_uri() if _get_path_scheme(location) is None else location
        )
        header, raw_schema, raw_files, reader = _delta_plugin_plan(
            table_uri=uri,
            version=version if isinstance(version, int) else None,
            timestamp_ms=_timestamp_ms(version)
            if isinstance(version, datetime)
            else None,
            storage_options=options,
            credential_provider=builder,
            verbose=verbose(),
            restored_pin=expected is not None,
        )
        schema = Schema(raw_schema)
        partition_columns = tuple(header["partition_columns"])
        reader_features = header["reader_features"]
        pin = _NativePin(
            location=location,
            table_id=header["table_id"],
            version=header["version"],
            schema=schema,
            partition_columns=partition_columns,
            min_reader_version=header["min_reader_version"],
            reader_features=None
            if reader_features is None
            else frozenset(reader_features),
        )
        if expected is not None and pin != expected:
            msg = "the native Delta snapshot changed since serialization"
            raise ComputeError(msg)

        _check_reader_protocol(pin.min_reader_version, reader_features)
        files = wrap_df(raw_files)
        _check_native_types(schema, partition_columns, files)

        return _NativeScan(
            pin,
            _DeltaScanInput(
                file_table=files,
                schema=schema,
                partition_columns=set(partition_columns),
                version=pin.version,
                min_reader_version=pin.min_reader_version,
                reader_features=reader_features,
                deletion_vector_callback=None,
            ),
            options,
            builder,
            reader,
        )

    def _native_masks(self, requested_paths: pl.DataFrame) -> pl.DataFrame:
        opened = self._open()
        if not isinstance(opened, _NativeScan) or opened.reader is None:
            msg = "the pinned native Delta snapshot has no deletion vector reader"
            raise ComputeError(msg)
        return wrap_df(opened.reader.masks(requested_paths._df))

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        if self.table_uri_ is None:
            table = self.table_.get()
            assert table is not None
            state["table_uri_"] = table.table_uri
            state["_supplied_table"] = True
        state.pop("_open_lock")
        native = state.pop("_native_scan", None)
        if native is not None:
            state["_native_pin"] = native.pin
            # Keep the planned endpoint and region when credentials change.
            state["storage_options"] = native.storage_options
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__ = state
        self._open_lock = Lock()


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
