from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from functools import partial
from time import perf_counter
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import polars as pl
from polars._utils.logging import eprint
from polars._utils.various import parse_version
from polars.exceptions import ComputeError
from polars.io.cloud.credential_provider._providers import (
    _get_credentials_from_provider_expiry_aware,
)
from polars.io.delta._utils import _extract_table_statistics_from_delta_add_actions
from polars.io.parquet.functions import scan_parquet
from polars.io.scan_options.cast_options import ScanCastOptions
from polars.schema import Schema

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from deltalake import DeltaTable

    from polars._typing import DeletionFiles, StorageOptionsDict
    from polars.io.cloud._utils import NoPickleOption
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


def _check_reader_protocol(table: DeltaTable) -> None:
    """Raise if polars cannot read a table with this reader protocol."""
    from deltalake.exceptions import DeltaProtocolError

    table_protocol = table.protocol()
    min_reader_version = table_protocol.min_reader_version

    if min_reader_version == _UNSUPPORTED_READER_VERSION:
        msg = f"delta table requires reader version {min_reader_version} (column mapping), which polars does not support"
        raise DeltaProtocolError(msg)
    if min_reader_version > _MAX_READER_VERSION:
        msg = f"delta table requires reader version {min_reader_version}, polars supports up to {_MAX_READER_VERSION}"
        raise DeltaProtocolError(msg)
    if min_reader_version >= 3 and table_protocol.reader_features is not None:
        missing_features = {*table_protocol.reader_features}.difference(
            _SUPPORTED_FEATURES
        )
        if len(missing_features) > 0:
            msg = f"delta table requires reader features {sorted(missing_features)}, which polars does not support"
            raise DeltaProtocolError(msg)


def _table_root(table_uri: str) -> str:
    """Return the table prefix used by native scan paths."""
    from urllib.parse import unquote

    # Match file_uris() for local paths (which it decodes, unlike the table URI) and our
    # lakefs-to-s3 rewrite.
    root = table_uri.removeprefix("file://").replace("lakefs://", "s3://", 1)
    if table_uri.startswith("file://"):
        root = unquote(root)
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


# The resolver emits single-quoted field names with no escapes.
_PYARROW_FIELD = re.compile(r"pa\.compute\.field\('([^']*)'")


def _has_null_bound(bounds: pl.Series) -> bool:
    """Whether a bound, or any field of a struct bound, is null."""
    if bounds.has_nulls():
        return True
    if isinstance(bounds.dtype, pl.Struct):
        # `struct.field` reads names as regex or wildcard selectors: go by position.
        return any(_has_null_bound(c) for c in bounds.struct.unnest().get_columns())
    return False


def _add_actions_by_path(
    add_actions: pl.DataFrame, relative_paths: Sequence[str | None]
) -> tuple[pl.DataFrame, bool]:
    """
    Return the add actions of the files `relative_paths`, in that order.

    Data files are immutable, so an add action describes a file whenever its path
    equals the file's, whichever table version either was read at. Paths are the
    table-relative ones as the log writes them (percent-encoded once); deltalake
    returns the add action paths encoded once more. A file without an add action
    (or without a path of that form, `None`) gets a null row. The flag says whether
    every file has one.
    """
    from urllib.parse import unquote

    keys = add_actions.get_column("path").to_list()
    for i in add_actions.get_column("path").str.contains("%", literal=True).arg_true():
        keys[i] = unquote(keys[i])
    row_of = pl.DataFrame(
        {"path": keys, "row": range(len(keys))},
        schema={"path": pl.String, "row": pl.UInt32},
    )
    rows = (
        pl.DataFrame(
            {"path": list(relative_paths), "pos": range(len(relative_paths))},
            schema={"path": pl.String, "pos": pl.UInt32},
        )
        .join(row_of.unique("path", keep="none"), on="path", how="left")
        .sort("pos")
        .get_column("row")
    )
    return add_actions.select(pl.all().gather(rows)), rows.null_count() == 0


def _columns_with_incomplete_pyarrow_stats(
    add_actions: pl.DataFrame, columns: set[str]
) -> set[str]:
    """
    Find columns whose file statistics could cause PyArrow to drop matches.

    `add_actions` has the add action of each file of the dataset, null for one without.
    """
    # deltalake can turn missing bounds into comparisons against null.
    statistics: list[dict[str, pl.Series]] = []
    for key in ("null_count", "min", "max"):
        column = add_actions.get_column(key, default=None)
        if column is None:
            statistics.append({})
            continue
        fields = column.struct.unnest()
        statistics.append(
            {
                name: fields.get_column(name)
                for name in columns.intersection(fields.columns)
            }
        )
    null_counts, minima, maxima = statistics
    num_records = add_actions.get_column("num_records", default=None)
    incomplete = set()
    for name in null_counts.keys() | minima.keys() | maxima.keys():
        null_count = null_counts.get(name)
        if null_count is None or null_count.has_nulls():
            incomplete.add(name)
            continue
        if not null_count.dtype.is_integer():
            # A struct column whose fields are all null in a file has a null struct
            # bound, which PyArrow compares against, dropping that file's null
            # structs from `is_null`. Leave such columns to Polars.
            for values in (minima.get(name), maxima.get(name)):
                if values is None or _has_null_bound(values):
                    incomplete.add(name)
                    break
            continue

        for values in (minima.get(name), maxima.get(name)):
            if values is not None and not values.has_nulls():
                continue
            if num_records is None:
                incomplete.add(name)
                break
            # There is no non-null value to bound in an all-null file.
            has_values = (null_count != num_records).fill_null(True)
            missing = has_values if values is None else has_values & values.is_null()
            if missing.any():
                incomplete.add(name)
                break

    return incomplete


def _safe_pyarrow_predicate(
    add_actions: pl.DataFrame | None, predicate: str
) -> str | None:
    """
    Keep the conjuncts that PyArrow can use without dropping matching rows.

    `add_actions` has the add action of each file of the dataset (see
    `_add_actions_by_path`), or is None if one has none. The dataset carries the
    statistics of its own files, which are not known then: nothing is kept that
    reads a column.
    """
    columns = set(_PYARROW_FIELD.findall(predicate))
    if not columns:
        return predicate
    incomplete = (
        columns
        if add_actions is None
        else _columns_with_incomplete_pyarrow_stats(add_actions, columns)
    )
    if not incomplete:
        return predicate

    # The resolver emits one line. Bound parsing work for large predicates and
    # let Polars handle the whole filter if there are no safe conjuncts.
    if "&" not in predicate or len(predicate) > 16_384 or "\n" in predicate:
        return None

    import ast

    try:
        root = ast.parse(predicate, mode="eval").body
    except (SyntaxError, RecursionError):
        return None

    source = predicate.encode()
    pending = [root]
    safe = []
    while pending:
        term = pending.pop()
        if isinstance(term, ast.BinOp) and isinstance(term.op, ast.BitAnd):
            pending.extend((term.right, term.left))
            continue

        assert term.end_col_offset is not None
        # The AST stores UTF-8 byte offsets.
        text = source[term.col_offset : term.end_col_offset].decode()
        if incomplete.isdisjoint(_PYARROW_FIELD.findall(text)):
            safe.append(f"({text})")

    return " & ".join(safe) if safe else None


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

    #
    # PythonDatasetProvider interface functions
    #

    def schema(self) -> Schema:
        """Fetch the schema of the table."""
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
        import polars as pl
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

        table = self.table()
        table_version = table.version()
        version = self.version if self.version is not None else table_version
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

            # A caller-supplied table can be refreshed while this runs. The key says the
            # version read above: a plan whose files were listed at another version must
            # not be reused for it.
            dataset = table.to_pyarrow_dataset(**(self.pyarrow_options or {}))
            stable = table.version() == table_version

            # deltalake 1.2.0 and 1.2.1 panic on get_add_actions() for an empty table.
            # Only a predicate needs the fragment paths: don't list them otherwise.
            fragment_paths = (
                [f.path for f in dataset.get_fragments()]
                if pyarrow_predicate is not None
                else []
            )
            if pyarrow_predicate is not None and fragment_paths:
                # The dataset prunes with the statistics it holds for its own files,
                # which the add actions of whatever version the table is at now
                # describe for the same file paths (files are immutable). A file they
                # do not know keeps the predicate in Polars; Polars still applies the
                # whole predicate to what is read.
                dataset_actions, all_found = _add_actions_by_path(
                    pl.DataFrame(table.get_add_actions()), fragment_paths
                )
                stable = stable and all_found
                pyarrow_predicate = _safe_pyarrow_predicate(
                    dataset_actions if all_found else None, pyarrow_predicate
                )
            if not stable:
                version_key = f"{version_key}:unstable:{uuid4().hex}"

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

        table_md = table.metadata()
        partition_columns = set(table_md.partition_columns)

        schema = self.schema()
        hive_schema = Schema(
            {k: v for k, v in schema.items() if k in partition_columns}
        )

        start_time = perf_counter()

        if verbose:
            eprint("DeltaDataset: to_dataset_scan(): begin path expansion")

        paths = table.file_uris()

        if self.table_uri().startswith("lakefs://"):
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

        # Statistics of columns that are not filtered on are best effort.
        best_effort_statistics_columns = [
            c for c in statistics_columns or [] if c not in (filter_columns or [])
        ]
        load_statistics = filter_columns is not None or bool(
            best_effort_statistics_columns
        )
        # Partition values come from the log, as paths need not be hive-style, so
        # partitioned tables load the add actions even when statistics are not needed.
        add_actions: pl.DataFrame | None = None
        if load_statistics or partition_columns:
            # The files and their add actions are two reads of a table that may be
            # refreshed in between: pair them by path, not by position. A file
            # without an add action has no statistics.
            root = _table_root(table.table_uri)
            add_actions, all_found = _add_actions_by_path(
                pl.DataFrame(table.get_add_actions()),
                [p[len(root) :] if p.startswith(root) else None for p in paths],
            )
            if partition_columns and not all_found:
                msg = "delta add actions do not match file_uris()"
                raise ComputeError(msg)
        table_statistics = (
            _extract_table_statistics_from_delta_add_actions(
                add_actions,
                filter_columns=filter_columns or [],
                best_effort_columns=best_effort_statistics_columns,
                schema=schema,
                verbose=verbose,
            )
            if add_actions is not None and load_statistics
            else None
        )
        hive_partitions = None
        if add_actions is not None and partition_columns:
            hive_partitions = add_actions.select(
                pl.col("partition").struct.field(*hive_schema)
            ).cast(hive_schema)

        reader_features = table.protocol().reader_features
        has_deletion_vectors = (
            reader_features is not None and "deletionVectors" in reader_features
        )

        deletion_files: DeletionFiles | None = None
        if has_deletion_vectors:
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

            def _deletion_vector_callback(
                requested_paths: pl.DataFrame,
            ) -> pl.DataFrame:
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

            deletion_files = (
                "delta-deletion-vector",
                _deletion_vector_callback,
            )
        else:
            deletion_files = None

        return scan_parquet(
            paths,
            hive_schema=hive_schema if len(partition_columns) > 0 else None,
            hive_partitioning=len(partition_columns) > 0,
            cast_options=ScanCastOptions._default_iceberg(),
            missing_columns="insert",
            extra_columns="ignore",
            storage_options=self.storage_options,
            credential_provider=self.credential_provider_builder,  # type: ignore[arg-type]
            _table_statistics=table_statistics,
            _hive_partitions=hive_partitions,
            _deletion_files=deletion_files,
            _source_sizes=source_sizes,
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
        """Fetch the DeltaTable object."""
        if (table := self.table_.get()) is None:
            from polars.io.delta._utils import _get_delta_lake_table

            assert self.table_uri_ is not None

            credential_provider_creds = {}

            if self.credential_provider_builder and (
                provider := self.credential_provider_builder.build_credential_provider()
            ):
                credential_provider_creds = (
                    _get_credentials_from_provider_expiry_aware(provider) or {}
                )

            table = _get_delta_lake_table(
                table_path=self.table_uri_,
                version=self.version,
                storage_options=(
                    {**(self.storage_options or {}), **credential_provider_creds}
                    if self.storage_options is not None
                    or self.credential_provider_builder is not None
                    else None
                ),
                delta_table_options=self.delta_table_options,
            )

            self.table_.set(table)

        # Also checks a user-supplied DeltaTable.
        _check_reader_protocol(table)
        return table

    def __getstate__(self) -> dict[str, Any]:
        self.table_uri()
        return self.__dict__

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__ = state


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
