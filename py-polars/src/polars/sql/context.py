from __future__ import annotations

import contextlib
import copy
import dataclasses
import importlib.util
import re
from collections.abc import Mapping
from typing import (
    TYPE_CHECKING,
    Generic,
    NoReturn,
    overload,
)

from polars._dependencies import _check_for_pandas, _check_for_pyarrow
from polars._dependencies import pandas as pd
from polars._dependencies import pyarrow as pa
from polars._typing import FrameType
from polars._utils.expired import RenamedParameter, removed_parameters
from polars._utils.pycapsule import is_pycapsule
from polars._utils.unstable import issue_unstable_warning
from polars._utils.various import _get_stack_locals, qualified_type_name
from polars._utils.wrap import wrap_expr, wrap_ldf
from polars.convert import from_pandas
from polars.dataframe import DataFrame
from polars.exceptions import SQLInterfaceError
from polars.lazyframe import LazyFrame
from polars.series import Series

with contextlib.suppress(ImportError):  # Module not available when building docs
    from polars._plr import PySQLContext

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Sequence
    from types import TracebackType
    from typing import Any, Final, Literal, Self, TypeAlias

    import pyiceberg.catalog
    import pyiceberg.expressions
    import pyiceberg.partitioning
    import pyiceberg.schema
    import pyiceberg.table
    from pyiceberg.expressions import BooleanExpression
    from pyiceberg.table import FileScanTask

    from polars._plr import PyLazyFrame
    from polars._typing import PolarsDataType, StorageOptionsDict
    from polars.expr import Expr
    from polars.io.iceberg import IcebergCatalogConfig
    from polars.io.iceberg._dataset import IcebergTableWrap
    from polars.io.iceberg._delete import _WriteBase
    from polars.io.iceberg._time_travel import TableVersion
    from polars.schema import Schema

    CompatibleFrameType: TypeAlias = (
        DataFrame
        | LazyFrame
        | Series
        | pd.DataFrame
        | pd.Series[Any]
        | pa.Table
        | pa.RecordBatch
    )

__all__ = ["SQLContext"]


def _compatible_frame(obj: Any) -> bool:
    """Check if the object can be converted to DataFrame."""
    return (
        is_pycapsule(obj)
        or isinstance(obj, LazyFrame)
        or (_check_for_pandas(obj) and isinstance(obj, (pd.DataFrame, pd.Series)))
        or (_check_for_pyarrow(obj) and isinstance(obj, (pa.Table, pa.RecordBatch)))
    )


def _ensure_lazyframe(obj: Any) -> LazyFrame:
    """Return LazyFrame from compatible input."""
    if isinstance(obj, (DataFrame, LazyFrame)):
        return obj.lazy()
    elif isinstance(obj, Series):
        return obj.to_frame().lazy()
    elif _check_for_pandas(obj) and isinstance(obj, (pd.DataFrame, pd.Series)):
        if isinstance(frame := from_pandas(obj), Series):
            frame = frame.to_frame()
        return frame.lazy()
    elif is_pycapsule(obj) or (
        _check_for_pyarrow(obj) and isinstance(obj, (pa.Table, pa.RecordBatch))
    ):
        return DataFrame(obj).lazy()  # type: ignore[union-attr]
    else:
        msg = f"unrecognised frame type: {qualified_type_name(obj)}"
        raise ValueError(msg)


def _get_frame_locals(
    *,
    all_compatible: bool,
    n_objects: int | None = None,
    named: str | Collection[str] | Callable[[str], bool] | None = None,
) -> dict[str, Any]:
    """Return compatible frame objects from the local stack."""
    of_type = _compatible_frame if all_compatible else (DataFrame, LazyFrame, Series)
    return _get_stack_locals(of_type=of_type, n_objects=n_objects, named=named)  # type: ignore[arg-type]


def _query_params(
    params: Sequence[Any] | Mapping[str, Any] | None,
) -> list[Any] | dict[str, Any] | None:
    """The values of the query parameters, as the engine takes them."""
    if params is None:
        return None
    from polars.expr import Expr

    values: list[Any] | dict[str, Any]
    if isinstance(params, Mapping):
        values = dict(params)
    elif isinstance(params, (str, bytes)):
        msg = f"`params` must be a sequence or a mapping, got {qualified_type_name(params)!r}"
        raise TypeError(msg)
    else:
        values = list(params)
    for value in values.values() if isinstance(values, dict) else values:
        if isinstance(value, (Expr, Series, DataFrame, LazyFrame)):
            msg = f"query parameter values must be scalars, got {qualified_type_name(value)!r}"
            raise TypeError(msg)
    return values


def _same_catalog(a: Any, b: Any) -> bool:
    """
    Whether two catalogs are one.

    A catalog is its registration, or the number of one attached with `ATTACH`.
    """
    # Registered again, it can be another catalog, also with the same config object.
    return a == b if isinstance(a, int) else a is b


class SQLContext(Generic[FrameType]):
    """
    Run SQL queries against DataFrame, LazyFrame, and Series data.

    .. warning::
        This functionality is considered **unstable**, although it is close to being
        considered stable. It may be changed at any point without it being considered
        a breaking change.
    """

    _ctxt: PySQLContext
    _eager_execution: Final[bool]
    _tables_scope_stack: list[set[str]]
    # On scope entry: `_all_catalogs`, the default catalog and the current namespace.
    _catalogs_scope_stack: list[
        tuple[dict[str, Any], tuple[str, list[str] | None] | None]
    ]
    # Attached catalogs by name: config (or the catalog name to resolve), instance
    # (if known) and storage options.
    _catalogs: dict[
        str,
        tuple[
            IcebergCatalogConfig | str,
            pyiceberg.catalog.Catalog | None,
            StorageOptionsDict | None,
        ],
    ]

    # note: the type-overloaded methods are required to support accurate typing
    # of the frame return from "execute" (which may be DataFrame or LazyFrame),
    # as that is influenced by both the "eager" flag at init-time AND the "eager"
    # flag at query-time (if anyone can find a lighter-weight set of annotations
    # that successfully resolves this, please go for it... ;)

    @overload
    def __init__(
        self: SQLContext[LazyFrame],
        frames: Mapping[str, CompatibleFrameType | None] | None = ...,
        *,
        register_globals: bool | int = ...,
        eager: Literal[False] = False,
        allow_file_reads: bool = ...,
        allow_file_writes: bool = ...,
        **named_frames: CompatibleFrameType | None,
    ) -> None: ...

    @overload
    def __init__(
        self: SQLContext[DataFrame],
        frames: Mapping[str, CompatibleFrameType | None] | None = ...,
        *,
        register_globals: bool | int = ...,
        eager: Literal[True],
        allow_file_reads: bool = ...,
        allow_file_writes: bool = ...,
        **named_frames: CompatibleFrameType | None,
    ) -> None: ...

    @overload
    def __init__(
        self: SQLContext[DataFrame],
        frames: Mapping[str, CompatibleFrameType | None] | None = ...,
        *,
        register_globals: bool | int = ...,
        eager: bool,
        allow_file_reads: bool = ...,
        allow_file_writes: bool = ...,
        **named_frames: CompatibleFrameType | None,
    ) -> None: ...

    @removed_parameters(
        RenamedParameter(
            name="eager_execution",
            new_name="eager",
            deprecated_in="0.20.31",
            removed_in="2.0",
        ),
    )
    def __init__(
        self,
        frames: Mapping[str, CompatibleFrameType | None] | None = None,
        *,
        register_globals: bool | int = False,
        eager: bool = False,
        allow_file_reads: bool = True,
        allow_file_writes: bool = True,
        **named_frames: CompatibleFrameType | None,
    ) -> None:
        """
        Initialize a new `SQLContext`.

        Parameters
        ----------
        frames
            A `{name:frame, ...}` mapping which can include Polars frames *and*
            pandas DataFrames, Series and pyarrow Table and RecordBatch objects.
        register_globals
            Register compatible objects (polars DataFrame, LazyFrame, and Series) found
            in the globals, automatically mapping their variable name to a table name.
            To register other objects (pandas/pyarrow data) pass them explicitly, or
            call the `execute_global` classmethod. If given an integer then only the
            most recent "n" objects found will be registered.
        eager
            If True, returns execution results as `DataFrame` instead of `LazyFrame`.
            (Note that the query itself is always executed in lazy-mode; this parameter
            impacts whether :meth:`execute` returns an eager or lazy result frame).
        allow_file_reads
            Whether SQL may read files and URLs, through table functions such as
            `read_parquet`, a quoted path in `FROM`, or `COPY ... FROM`. With False, SQL
            can only read the registered frames and catalogs.
        allow_file_writes
            Whether SQL may write files and URLs, through `COPY ... TO`. With False,
            `COPY ... TO` is an error.

            Set both to False to run untrusted SQL. This is not a full sandbox:
            statements on a registered catalog are not limited, so with a writable
            catalog, SQL can still create tables and choose where they are stored.
        **named_frames
            Named eager/lazy frames, provided as kwargs.

        Examples
        --------
        >>> lf = pl.LazyFrame({"a": [1, 2, 3], "b": ["x", None, "z"]})
        >>> res = pl.SQLContext(frame=lf).execute(
        ...     "SELECT b, a*2 AS two_a FROM frame WHERE b IS NOT NULL"
        ... )
        >>> res.collect()
        shape: (2, 2)
        ┌─────┬───────┐
        │ b   ┆ two_a │
        │ --- ┆ ---   │
        │ str ┆ i64   │
        ╞═════╪═══════╡
        │ x   ┆ 2     │
        │ z   ┆ 6     │
        └─────┴───────┘
        """
        issue_unstable_warning(
            "`SQLContext` is considered **unstable**, although it is close to being considered stable."
        )
        self._ctxt = PySQLContext.new(allow_file_reads, allow_file_writes)
        self._eager_execution = eager
        self._catalogs = {}

        frames = dict(frames or {})
        if register_globals:
            for name, obj in _get_frame_locals(
                all_compatible=False,
            ).items():
                if name not in frames and name not in named_frames:
                    named_frames[name] = obj

        if frames or named_frames:
            frames.update(named_frames)
            self.register_many(frames)

    @overload
    @classmethod
    def execute_global(
        cls,
        query: str,
        *,
        eager: Literal[False] = False,
        params: Sequence[Any] | Mapping[str, Any] | None = ...,
    ) -> LazyFrame: ...

    @overload
    @classmethod
    def execute_global(
        cls,
        query: str,
        *,
        eager: Literal[True],
        params: Sequence[Any] | Mapping[str, Any] | None = ...,
    ) -> DataFrame: ...

    @overload
    @classmethod
    def execute_global(
        cls,
        query: str,
        *,
        eager: bool,
        params: Sequence[Any] | Mapping[str, Any] | None = ...,
    ) -> DataFrame | LazyFrame: ...

    @classmethod
    def execute_global(
        cls,
        query: str,
        *,
        eager: bool = False,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
    ) -> DataFrame | LazyFrame:
        """
        Immediately execute a SQL query, automatically registering frame globals.

        Notes
        -----
        * This convenience method automatically registers all compatible objects in
          the local stack that are referenced in the query, mapping their variable name
          to a table name. Note that in addition to polars DataFrame, LazyFrame, and
          Series this method *also* registers pandas DataFrame, Series, and pyarrow
          Table and RecordBatch objects.
        * Instead of calling this classmethod you should consider using `pl.sql`,
          which will use this code internally.

        Parameters
        ----------
        query
            A valid SQL query string.
        eager
            If True, returns execution results as `DataFrame` instead of `LazyFrame`.
            (Note that the query itself is always executed in lazy-mode).
        params
            The values of the query parameters; see :meth:`execute`.

        Examples
        --------
        >>> import pandas as pd
        >>> df = pl.LazyFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
        >>> df_pandas = pd.DataFrame({"a": [2, 3, 4], "c": [7, 8, 9]})

        Join a polars LazyFrame with a pandas DataFrame (note use of the preferred
        `pl.sql` method, which is equivalent to `SQLContext.execute_global`):

        >>> pl.sql(
        ...     "SELECT df.*, c FROM df JOIN df_pandas USING(a) ORDER BY ALL"
        ... ).collect()
        shape: (2, 3)
        ┌─────┬─────┬─────┐
        │ a   ┆ b   ┆ c   │
        │ --- ┆ --- ┆ --- │
        │ i64 ┆ i64 ┆ i64 │
        ╞═════╪═════╪═════╡
        │ 2   ┆ 5   ┆ 7   │
        │ 3   ┆ 6   ┆ 8   │
        └─────┴─────┴─────┘
        """
        # extract table names from the query, checking against them so that
        # we don't register unnecessary objects found in the globals
        table_names = set(
            PySQLContext.table_identifiers(
                query,
                include_schema=False,
                unique=True,
            )
        )
        # get compatible objects from the globals, constraining by possible names
        named_frames = _get_frame_locals(all_compatible=True, named=table_names)
        with cls(frames=named_frames, register_globals=False) as ctx:
            ctx._ctxt.set_single_statement()
            return ctx.execute(query=query, eager=eager, params=params)

    def __enter__(self) -> SQLContext[FrameType]:
        """Track tables and catalogs on scope entry; supports nested scopes."""
        self._tables_scope_stack = getattr(self, "_tables_scope_stack", [])
        self._tables_scope_stack.append(set(self.tables()))
        self._catalogs_scope_stack = getattr(self, "_catalogs_scope_stack", [])
        self._catalogs_scope_stack.append(
            (self._all_catalogs(), self._ctxt.current_catalog())
        )
        return self

    def _all_catalogs(self) -> dict[str, Any]:
        """Registered catalogs, and those attached with `ATTACH` with their number."""
        return {**self._catalogs, **dict(self._ctxt.attached_catalogs())}

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """
        Unregister any tables and catalogs created within the given scope on exit.

        The default catalog and the current namespace on scope entry are restored. If
        that catalog was unregistered or registered again within the scope, there is no
        default catalog.

        See Also
        --------
        unregister
        unregister_catalog
        """
        self.unregister(
            names=(set(self.tables()) - self._tables_scope_stack.pop()),
        )
        attached, current = self._catalogs_scope_stack.pop()
        for name in set(self._all_catalogs()) - set(attached):
            if name in self._catalogs:
                self._ctxt.unregister_catalog(name)
                del self._catalogs[name]
            else:
                self._ctxt.detach_catalog(name)
        if current is not None and not _same_catalog(
            self._all_catalogs().get(current[0]), attached[current[0]]
        ):
            current = None
        self._ctxt.set_current_catalog(current)

    def __repr__(self) -> str:
        n_tables = len(self.tables())
        return f"<SQLContext [tables:{n_tables}] at 0x{id(self):x}>"

    # these overloads are necessary to cover the possible permutations
    # of the init-time "eager" param, and the local "eager" param.

    @overload
    def execute(
        self: SQLContext[DataFrame],
        query: str,
        *,
        eager: None = ...,
        params: Sequence[Any] | Mapping[str, Any] | None = ...,
    ) -> DataFrame: ...

    @overload
    def execute(
        self: SQLContext[DataFrame],
        query: str,
        *,
        eager: Literal[False],
        params: Sequence[Any] | Mapping[str, Any] | None = ...,
    ) -> LazyFrame: ...

    @overload
    def execute(
        self: SQLContext[DataFrame],
        query: str,
        *,
        eager: Literal[True],
        params: Sequence[Any] | Mapping[str, Any] | None = ...,
    ) -> DataFrame: ...

    @overload
    def execute(
        self: SQLContext[LazyFrame],
        query: str,
        *,
        eager: None = ...,
        params: Sequence[Any] | Mapping[str, Any] | None = ...,
    ) -> LazyFrame: ...

    @overload
    def execute(
        self: SQLContext[LazyFrame],
        query: str,
        *,
        eager: Literal[False],
        params: Sequence[Any] | Mapping[str, Any] | None = ...,
    ) -> LazyFrame: ...

    @overload
    def execute(
        self: SQLContext[LazyFrame],
        query: str,
        *,
        eager: Literal[True],
        params: Sequence[Any] | Mapping[str, Any] | None = ...,
    ) -> DataFrame: ...

    @overload
    def execute(
        self,
        query: str,
        *,
        eager: bool | None = ...,
        params: Sequence[Any] | Mapping[str, Any] | None = ...,
    ) -> LazyFrame | DataFrame: ...

    def execute(
        self,
        query: str,
        *,
        eager: bool | None = None,
        params: Sequence[Any] | Mapping[str, Any] | None = None,
    ) -> LazyFrame | DataFrame:
        """
        Parse the given SQL query and execute it against the registered frame data.

        Parameters
        ----------
        query
            A valid string SQL query.
        eager
            Execute the query immediately, returning a `DataFrame` instead of
            `LazyFrame`.
            If unset, the value of the init-time "eager" parameter will be used.
            Note that the query itself is always executed in lazy-mode; this
            parameter only impacts the type of the returned frame.
        params
            The values of the query parameters. A sequence gives the values of the
            positional parameters `?` (in order) or `$1`, `$2`, ...; a mapping gives
            the values of the named parameters `$name` or `:name`. A parameter acts as
            a literal of its value, so it can never inject SQL. Every parameter needs a
            value, and every value must be used.

        Examples
        --------
        Declare frame data and register with a SQLContext:

        >>> df = pl.DataFrame(
        ...     data=[
        ...         ("The Godfather", 1972, 6_000_000, 134_821_952, 9.2),
        ...         ("The Dark Knight", 2008, 185_000_000, 533_316_061, 9.0),
        ...         ("Schindler's List", 1993, 22_000_000, 96_067_179, 8.9),
        ...         ("Pulp Fiction", 1994, 8_000_000, 107_930_000, 8.9),
        ...         ("The Shawshank Redemption", 1994, 25_000_000, 28_341_469, 9.3),
        ...     ],
        ...     schema=["title", "release_year", "budget", "gross", "imdb_score"],
        ...     orient="row",
        ... )
        >>> ctx = pl.SQLContext(films=df)

        Execute a SQL query against the registered frame data:

        >>> ctx.execute(
        ...     '''
        ...     SELECT title, release_year, imdb_score
        ...     FROM films
        ...     WHERE release_year > 1990
        ...     ORDER BY imdb_score DESC
        ...     ''',
        ...     eager=True,
        ... )
        shape: (4, 3)
        ┌──────────────────────────┬──────────────┬────────────┐
        │ title                    ┆ release_year ┆ imdb_score │
        │ ---                      ┆ ---          ┆ ---        │
        │ str                      ┆ i64          ┆ f64        │
        ╞══════════════════════════╪══════════════╪════════════╡
        │ The Shawshank Redemption ┆ 1994         ┆ 9.3        │
        │ The Dark Knight          ┆ 2008         ┆ 9.0        │
        │ Schindler's List         ┆ 1993         ┆ 8.9        │
        │ Pulp Fiction             ┆ 1994         ┆ 8.9        │
        └──────────────────────────┴──────────────┴────────────┘

        Execute a GROUP BY query:

        >>> ctx.execute(
        ...     '''
        ...     SELECT
        ...         MAX(release_year // 10) * 10 AS decade,
        ...         SUM(gross) AS total_gross,
        ...         COUNT(title) AS n_films,
        ...     FROM films
        ...     GROUP BY (release_year // 10) -- decade
        ...     ORDER BY total_gross DESC
        ...     ''',
        ...     eager=True,
        ... )
        shape: (3, 3)
        ┌────────┬─────────────┬─────────┐
        │ decade ┆ total_gross ┆ n_films │
        │ ---    ┆ ---         ┆ ---     │
        │ i64    ┆ i64         ┆ i64     │
        ╞════════╪═════════════╪═════════╡
        │ 2000   ┆ 533316061   ┆ 1       │
        │ 1990   ┆ 232338648   ┆ 3       │
        │ 1970   ┆ 134821952   ┆ 1       │
        └────────┴─────────────┴─────────┘

        Execute a query with parameters:

        >>> ctx.execute(
        ...     '''
        ...     SELECT title FROM films
        ...     WHERE release_year > $year AND imdb_score >= $score
        ...     ''',
        ...     params={"year": 1990, "score": 9.0},
        ...     eager=True,
        ... )
        shape: (2, 1)
        ┌──────────────────────────┐
        │ title                    │
        │ ---                      │
        │ str                      │
        ╞══════════════════════════╡
        │ The Dark Knight          │
        │ The Shawshank Redemption │
        └──────────────────────────┘
        """
        from polars.io.cloud.credential_provider._builder import (
            _default_credential_provider,
        )

        values = _query_params(params)
        provider = _default_credential_provider()
        if self._catalogs:
            res = wrap_ldf(self._execute_with_catalogs(query, provider, values))
        else:
            res = wrap_ldf(self._ctxt.execute(query, provider, values))
        return res.collect() if eager or self._eager_execution else res

    def _execute_with_catalogs(
        self,
        query: str,
        provider: str | None,
        params: list[Any] | dict[str, Any] | None = None,
        probes: _RefProbes | None = None,
        target: tuple[list[str], pyiceberg.table.Table] | None = None,
    ) -> PyLazyFrame:
        """Execute `query` with its catalog tables scanned, `probes` per statement.

        Reads of `target`, the table a statement writes, scan its load.
        """
        probes = {} if probes is None else probes
        if (stmt := self._ctxt.catalog_statement(query)) is not None:
            if stmt["kind"] in ("show_tables", "show_schemas"):
                if params:
                    msg = "query parameters are not supported in a SHOW statement"
                    raise SQLInterfaceError(msg)
                return self._show_catalog(stmt, probes)._ldf
            if params is not None:
                msg = "query parameters are not supported in a statement that changes a catalog table"
                raise SQLInterfaceError(msg)
            # A `USE` in the code of a catalog applies from the next statement.
            pinned = copy.copy(self)
            pinned._ctxt = self._ctxt.with_own_catalogs()
            pinned._catalogs = dict(self._catalogs)
            return pinned._execute_catalog_statement(stmt, query, probes, provider)._ldf

        return self._ctxt.execute_with_catalog_tables(
            query, self._catalog_scans(query, probes, target), provider, params
        )

    def _plan_call(self, query: str) -> list[LazyFrame]:
        """
        Plan the `CALL` of `query`, for an engine that runs it in other processes.

        Returns the sinks to run, at least one. Nothing is written or committed yet. The
        procedure's catalog must be registered by its name only.
        """
        from polars.exceptions import InvalidOperationError
        from polars.io.cloud.credential_provider._builder import (
            _default_credential_provider,
        )
        from polars.io.iceberg._catalog_resolver import catalog_from
        from polars.io.iceberg._maintenance import (
            expire_snapshots_sink,
            plan_rewrite_data_files,
            remove_orphan_files_sink,
            rewrite_manifests_sink,
        )

        stmt = self._ctxt.catalog_statement(query)
        if stmt is None or stmt["kind"] != "call":
            msg = "expected a CALL of a catalog procedure"
            raise SQLInterfaceError(msg)
        _check_not_metadata_table(stmt)
        name = stmt["catalog"]
        config, _, storage_options = self._catalogs[name]
        if config != name:
            msg = (
                f"catalog '{name}' is not registered by its name, to resolve elsewhere"
            )
            raise InvalidOperationError(msg)
        catalog = catalog_from(config)
        # as the statement wrote it: a loaded table can lose the dots in a part
        identifier = tuple(stmt["identifier"])
        if stmt["procedure"] == "rewrite_manifests":
            spec_id = _rewrite_manifests_spec(stmt)
            table = _load_procedure_table(catalog, stmt)
            return [
                rewrite_manifests_sink(table, identifier, catalog=name, spec_id=spec_id)
            ]
        if stmt["procedure"] == "expire_snapshots":
            args = _expire_snapshots_args(stmt)
            table = _load_procedure_table(catalog, stmt)
            return [expire_snapshots_sink(table, identifier, catalog=name, **args)]
        if stmt["procedure"] == "remove_orphan_files":
            args = _remove_orphan_files_args(stmt)
            if stmt["args"].get("dry_run"):
                msg = (
                    "CALL remove_orphan_files: `dry_run => true` returns rows, which "
                    "can't be planned to run elsewhere"
                )
                raise NotImplementedError(msg)
            table = _load_procedure_table(catalog, stmt)
            return [remove_orphan_files_sink(table, identifier, catalog=name, **args)]
        if stmt["procedure"] != "rewrite_data_files":
            msg = f"CALL {stmt['procedure']} can't be planned to run elsewhere"
            raise NotImplementedError(msg)
        predicate_of = self._call_predicate_of(_default_credential_provider())
        table, options, row_filter = _rewrite_data_files_args(
            catalog, stmt, predicate_of, storage_options
        )
        rewrite = plan_rewrite_data_files(table, options=options, row_filter=row_filter)
        return rewrite.sinks(identifier, catalog=name, storage_options=storage_options)

    def _call_predicate_of(
        self, provider: str | None
    ) -> Callable[[str, LazyFrame], Expr]:
        """The expression of a `CALL`'s SQL condition, on the scan of its table."""
        return lambda condition, scan: wrap_expr(
            self._ctxt.catalog_call_predicate(condition, scan._ldf, provider)
        )

    def _catalog_ref(
        self,
        catalog_name: str,
        identifier: list[str],
        ref_suffix: tuple[str, str, list[str]] | None,
        probes: _RefProbes,
        *,
        strict: bool,
    ) -> _CatalogRef | None:
        """The ref a suffixed name means, or None; strict, a missing ref raises."""
        if ref_suffix is None:
            return None
        kind, name, parent = ref_suffix
        key = (catalog_name, tuple(identifier), kind, name, tuple(parent))
        if key not in probes:
            probes[key] = _probe_ref_suffix(
                self._catalog_of(catalog_name, probes),
                catalog_name,
                identifier,
                kind,
                name,
                parent,
            )
        return _ref_of_probe(catalog_name, identifier, probes[key], strict=strict)

    def _show_catalog(self, stmt: dict[str, Any], probes: _RefProbes) -> LazyFrame:
        """The listing of a `SHOW TABLES IN` or `SHOW SCHEMAS` of attached catalogs."""
        from polars.functions import col

        if stmt["kind"] == "show_tables":
            catalog = self._catalog_of(stmt["catalog"], probes)
            listing = _list_catalog_tables(catalog, stmt)
            column = "name"
        else:
            parents = [
                (name, self._catalog_of(name, probes), tuple(namespace))
                for name, namespace in stmt["parents"]
            ]
            listing = _list_catalog_schemas(parents, stmt["current"])
            column = "schema_name"
        if stmt["regex"] is not None:
            listing = listing.filter(col(column).str.contains(stmt["regex"]))
        return listing.lazy()

    def _catalog_of(
        self, catalog_name: str, probes: _RefProbes
    ) -> pyiceberg.catalog.Catalog:
        """The catalog of `catalog_name`, made once per statement."""
        from polars.io.iceberg._catalog_resolver import catalog_from

        config, instance, _ = self._catalogs[catalog_name]
        if instance is not None:
            return instance
        key = ("catalog", catalog_name)
        if key not in probes:
            probes[key] = catalog_from(config)
        return probes[key]  # type: ignore[no-any-return]

    def _catalog_scans(
        self,
        query: str,
        probes: _RefProbes,
        target: tuple[list[str], pyiceberg.table.Table] | None = None,
    ) -> list[tuple[list[str], PyLazyFrame]]:
        """
        Scans of the catalog tables `query` reads, by the key each goes back under.

        Reads of one table share its loaded metadata, so a statement sees one state of
        it within a process. `target` is the table a statement writes, as loaded for
        it: every read of it, of any ref, scans that load.
        """
        from polars.io.iceberg.functions import _scan_loaded_table

        tables: dict[tuple[str, ...], IcebergTableWrap] = {}
        scans = []
        for read in self._ctxt.catalog_tables(query):
            catalog_name, version = read.catalog, read.version
            identifier: list[str] = read.identifier
            # A read of the written table takes its name as is.
            exact = target is not None and [catalog_name, *identifier] == target[0]
            ref = (
                None
                if exact
                else self._catalog_ref(
                    catalog_name, identifier, read.ref_suffix, probes, strict=True
                )
            )
            if ref is not None:
                if read.ref_spellings_differ:
                    name = _display_name([catalog_name, *identifier])
                    msg = f"'{name}' is written as a table and as {ref}"
                    raise SQLInterfaceError(msg)
                if version is not None:
                    msg = (
                        f"{ref} cannot be read as of a version; use FOR VERSION AS OF "
                        "on the table"
                    )
                    raise SQLInterfaceError(msg)
                identifier, version = list(ref.parent), ref.version
            if target is not None and [catalog_name, *identifier] == target[0]:
                # every reference to the target reads the table loaded for it
                lf = _scan_loaded_table(
                    target[1], self._catalogs[catalog_name][2], version
                )
            else:
                lf = self._scan_catalog_relation(
                    catalog_name, identifier, version, tables
                )
            scans.append((read.key, lf._ldf))
        return scans

    def _scan_catalog_relation(
        self,
        catalog_name: str,
        identifier: list[str],
        version: TableVersion | None = None,
        tables: dict[tuple[str, ...], IcebergTableWrap] | None = None,
    ) -> LazyFrame:
        """
        Lazily scan a catalog table as of `version`, or a metadata table.

        Scans of one table share its entry in `tables`.
        """
        from polars.io.iceberg._metadata_tables import (
            metadata_table_of,
            scan_catalog_metadata_table,
        )
        from polars.io.iceberg.functions import _catalog_table_wrap, _scan_catalog_table

        config, instance, storage_options = self._catalogs[catalog_name]
        display_name = ".".join([catalog_name, *identifier])
        if (metadata := metadata_table_of(identifier)) is not None:
            if version is not None:
                msg = f"metadata table '{display_name}' cannot be read as of a version"
                raise SQLInterfaceError(msg)
            table, name = metadata
            return scan_catalog_metadata_table(
                table, name, config, instance, display_name=display_name
            )
        key = (catalog_name, *identifier)
        wrap = tables.get(key) if tables is not None else None
        if wrap is None:
            wrap = _catalog_table_wrap(
                tuple(identifier),
                config,
                instance,
                storage_options=storage_options,
                display_name=display_name,
            )
            if tables is not None:
                tables[key] = wrap
        return _scan_catalog_table(wrap, version)

    def _resolved_rows(
        self,
        query: str,
        probes: _RefProbes,
        target: tuple[list[str], pyiceberg.table.Table] | None,
        provider: str | None,
    ) -> LazyFrame:
        """
        The rows that `query`, a catalog `INSERT` or `CREATE TABLE ... AS`, writes.

        Reads of `target`, the table that the statement writes, scan its load.
        """
        kind, action = self._ctxt.resolve(
            query, self._catalog_scans(query, probes, target), provider
        )
        assert kind == "catalog"
        return wrap_ldf(action["rows"])

    def _execute_catalog_statement(
        self, stmt: dict[str, Any], query: str, probes: _RefProbes, provider: str | None
    ) -> LazyFrame:
        """Perform the statement of `query` that `catalog_statement` returned."""
        from pyiceberg.exceptions import NoSuchNamespaceError

        from polars.io.iceberg._catalog_resolver import catalog_from

        _check_not_metadata_table(stmt)
        config, instance, storage_options = self._catalogs[stmt["catalog"]]
        catalog = instance if instance is not None else catalog_from(config)
        # A write that names its branch takes the table name as is.
        ref = (
            None
            if stmt.get("branch") is not None
            else self._catalog_ref(
                stmt["catalog"],
                stmt.get("identifier", []),
                stmt.get("ref_suffix"),
                probes,
                # CREATE and IF EXISTS targets may be missing, a truncated branch not.
                strict=stmt["kind"] != "create_table"
                and (stmt["kind"] == "truncate" or not stmt.get("if_exists")),
            )
        )
        if ref is not None:
            _check_ref_statement(stmt, ref)
        if stmt["kind"] == "call":
            return _call_catalog_procedure(
                catalog, stmt, self._call_predicate_of(provider), storage_options
            ).lazy()
        if stmt["kind"] == "drop_table":
            response = _drop_catalog_table(catalog, stmt)
        elif stmt["kind"] == "create_table":
            full_name = [stmt["catalog"], *stmt["identifier"]]
            try:
                response = _create_catalog_table(
                    catalog,
                    stmt,
                    lambda table=None: self._resolved_rows(
                        query,
                        probes,
                        None if table is None else (full_name, table),
                        provider,
                    ),
                    storage_options,
                )
            except NoSuchNamespaceError as error:
                _add_ref_suffix_hint(error, stmt)
                raise
        elif stmt["kind"] == "create_schema":
            response = _create_catalog_namespace(catalog, stmt)
        elif stmt["kind"] == "drop_schema":
            response = _drop_catalog_namespace(catalog, stmt)
        elif stmt["kind"] == "alter_table":
            response = _alter_catalog_table(catalog, stmt)
        elif stmt["kind"] == "insert":
            response = _insert_catalog_table(
                catalog,
                stmt,
                lambda target: self._resolved_rows(query, probes, target, provider),
                storage_options,
                ref,
            )
        elif stmt["kind"] == "truncate":
            response = _truncate_catalog_table(catalog, stmt, storage_options, ref)
        elif stmt["kind"] == "update":
            full_name = [stmt["catalog"], *stmt["identifier"]]

            def update_plan(scan: LazyFrame) -> tuple[Expr, list[tuple[str, Expr]]]:
                predicate, values = self._ctxt.catalog_update_plan(
                    query, [(full_name, scan._ldf)], provider
                )
                return wrap_expr(predicate), [(c, wrap_expr(e)) for c, e in values]

            response = _update_catalog_table(
                catalog, stmt, update_plan, storage_options, ref
            )
        elif stmt["kind"] == "merge":
            response = self._merge_catalog_table(
                catalog, stmt, query, storage_options, probes, ref, provider
            )
        elif stmt["kind"] == "delete":
            full_name = [stmt["catalog"], *stmt["identifier"]]
            response = _delete_catalog_table(
                catalog,
                stmt,
                lambda scan: wrap_expr(
                    self._ctxt.catalog_delete_predicate(
                        query, [(full_name, scan._ldf)], provider
                    )
                ),
                storage_options,
                ref,
            )
        else:
            msg = f"unsupported catalog statement {stmt['kind']!r}"
            raise NotImplementedError(msg)
        return DataFrame({"Response": [response]}).lazy()

    def _merge_catalog_table(
        self,
        catalog: pyiceberg.catalog.Catalog,
        stmt: dict[str, Any],
        query: str,
        storage_options: StorageOptionsDict | None,
        probes: _RefProbes,
        ref: _CatalogRef | None,
        provider: str | None,
    ) -> str:
        """Perform the `MERGE` of `query` on its table, returning the response."""
        full_name = [stmt["catalog"], *stmt["identifier"]]

        def source_of(
            table: pyiceberg.table.Table, identifier: tuple[str, ...]
        ) -> tuple[LazyFrame, list[tuple[str, Expr]]]:
            target = ([stmt["catalog"], *identifier], table)
            tables = self._catalog_scans(query, probes, target=target)
            source, keys = self._ctxt.catalog_merge_source(query, tables, provider)
            return wrap_ldf(source), [(c, wrap_expr(e)) for c, e in keys]

        def plan_of(target: LazyFrame, source: LazyFrame) -> _MergePlan:
            pairs, inserts, matched, not_matched = self._ctxt.catalog_merge_plan(
                query, [(full_name, target._ldf)], source._ldf, provider
            )

            def clauses(
                planned: list[tuple[str, int, list[tuple[str, Any]]]],
            ) -> _MergeClauses:
                return [
                    (kind, number, [(c, wrap_expr(e)) for c, e in columns])
                    for kind, number, columns in planned
                ]

            return (
                wrap_ldf(pairs),
                wrap_ldf(inserts),
                clauses(matched),
                clauses(not_matched),
            )

        return _merge_catalog_table(
            catalog, stmt, source_of, plan_of, storage_options, ref
        )

    def register_catalog(
        self,
        name: str,
        catalog: pyiceberg.catalog.Catalog | IcebergCatalogConfig | str | None = None,
        *,
        default_namespace: str | Sequence[str] | None = None,
        default: bool = False,
        storage_options: StorageOptionsDict | None = None,
    ) -> Self:
        """
        Attach an Iceberg catalog, so that queries can read its tables by name.

        .. warning::
            This functionality is considered **unstable**. It may be changed
            at any point without it being considered a breaking change.

        A table name that starts with `name` refers to a table of this catalog
        (`name.namespace.table`). With `default=True`, so does a table name that
        starts with no attached catalog (`namespace.table`). A table name without a
        namespace gets `default_namespace`. Registered tables and CTEs take
        precedence over catalog tables, and an attached catalog takes precedence
        over a namespace of the same name in the default catalog.

        Catalog tables are scanned lazily, as with :func:`scan_iceberg`: a table is
        loaded when the query's schema is first needed, and a table that does not
        exist raises then. The rest of the table name is passed to the catalog as
        written; catalog identifiers are case-sensitive.

        Parameters
        ----------
        name
            The catalog's name in SQL. Registering the same name again replaces
            the catalog: `catalog`, `default_namespace` and `storage_options` take
            the new values, including their defaults when omitted, while the
            catalog stays the default if it was (see `default`). A name that
            differs from an attached catalog's only in case is an error.
        catalog
            A PyIceberg catalog, an `IcebergCatalogConfig`, or a catalog name.
            `None` means use the `name` parameter as a catalog name.
        default_namespace
            The namespace of table names without one: a string (split on ".") or a
            sequence of namespace parts.
        default
            Make this catalog the default: table names that start with no attached
            catalog refer to it. At most one catalog is the default; a later default
            replaces it. `False` never removes the default: re-registering the
            default catalog keeps it the default, and re-registering another
            catalog leaves it. Becoming or staying the default makes
            `default_namespace` the current namespace, also after a `USE`.
        storage_options
            Options for the storage of the catalog's tables, as for
            :func:`scan_iceberg`; `CREATE TABLE ... AS` also writes the rows with
            them. Pass the storage credentials here when a plan is
            serialized after its tables loaded: the serialized plan then reads the
            tables' metadata directly, with these options rather than the catalog's
            properties. `DROP TABLE ... PURGE` does not use them: the catalog
            deletes the files with its own properties.

        Notes
        -----
        Catalog tables can be created and dropped with SQL, at `execute()`. The
        table name resolves as in a query: with a default catalog,
        `CREATE TABLE tpch.t ...` creates `tpch.t` in it. `CREATE TEMP TABLE`
        creates a registered table instead.

        * `CREATE TABLE <name> (<column>, ...)` creates an empty table, and
          `CREATE TABLE <name> AS <query>` one holding the query's rows. The rows
          are committed together with the create, so a failed query creates no
          table; a catalog that cannot stage a create gets an empty table first,
          dropped again if filling it fails, unless another writer changed it. A
          registered table of that name is an error, as it would hide the new
          table. See :ref:`CREATE TABLE <create_table>` for the options.
        * `DROP TABLE [IF EXISTS] <name> [PURGE]` drops a registered table of that
          name, else the catalog table, permanently. `PURGE` also deletes the
          table's data files.
        * `CREATE SCHEMA [IF NOT EXISTS] <name> [WITH (...)]` creates a namespace,
          and `DROP SCHEMA [IF EXISTS] <name>` drops an empty one. A name starting
          with an attached catalog is a namespace of it, any other name one of the
          default catalog, not under `default_namespace`. See
          :ref:`CREATE SCHEMA <create_schema>`.
        * `ALTER TABLE [IF EXISTS] <name> <operation>` changes a catalog table's
          top-level columns or properties, one operation per statement: `ADD
          COLUMN`, `DROP COLUMN`, `RENAME COLUMN`, `ALTER COLUMN ... SET DATA TYPE`
          (as the catalog allows: int to long, float to double, a wider decimal),
          `ALTER COLUMN ... DROP NOT NULL` and `SET TBLPROPERTIES`. Column names
          are case-sensitive. It also changes the table's partitioning and sort
          order, and creates, replaces and drops its tags and branches. See
          :ref:`ALTER TABLE <alter_table>`.
        * `INSERT INTO <name> [(<column>, ...)] <query>` appends the rows of a
          `VALUES` list or a query in one commit, and `INSERT OVERWRITE` replaces
          all of the table's rows, or after `SET partition_overwrite = 'dynamic'`,
          those of the partitions written. Values convert to the column types as
          described in :ref:`INSERT <insert>`.
        * `TRUNCATE [TABLE] [IF EXISTS] <name>` deletes all of a catalog table's
          rows in one commit, without writing data files.
        * `DELETE FROM <name> [WHERE <condition>]` deletes the matching rows in one
          commit, keeping rows where the condition is NULL. The condition compares
          columns with constants. It returns the statement, not the remaining rows.
          See :ref:`DELETE FROM <delete_from_table>`.
        * `UPDATE <name> SET <column> = <value>, ... [WHERE <condition>]` changes the
          matching rows in one commit, with the condition limited as for `DELETE`.
          Values convert to the column types as for `INSERT`. See
          :ref:`UPDATE <update>`.

        A catalog table can be read as of a snapshot, a branch or tag, or a point
        in time: `FROM <name> FOR VERSION AS OF <id or 'ref'>`, `FOR TIMESTAMP AS OF
        <timestamp>`, or `AT (VERSION => ...)`. See :ref:`FROM <from>`.

        `SHOW TABLES IN <schema>` lists the tables of a catalog namespace, and
        `SHOW SCHEMAS` the namespaces of the attached catalogs. See
        :ref:`SHOW TABLES <show_tables>` and :ref:`SHOW SCHEMAS <show_schemas>`.

        Catalogs attached inside a `with SQLContext()` block are detached on exit,
        like the tables registered there. The default catalog and the current namespace
        on entry are restored. If that catalog was unregistered or registered again
        within the block, there is no default catalog.

        `USE <catalog>.<namespace>` sets the default catalog and the current namespace.
        See :ref:`USE <use>`.

        A serialized query plan over catalog tables can contain the catalog's
        properties and the storage options, which may include credentials: treat
        serialized plans as secret.

        `SQLContext` is not thread-safe: do not register catalogs or tables, or run
        `USE`, while another thread executes a query on the same context.

        Examples
        --------
        >>> from pyiceberg.catalog import load_catalog  # doctest: +SKIP
        >>> ctx = pl.SQLContext()  # doctest: +SKIP
        >>> ctx.register_catalog(
        ...     "lake", load_catalog("lake"), default_namespace="tpch", default=True
        ... )  # doctest: +SKIP
        >>> ctx.execute("SELECT COUNT(*) FROM lineitem")  # doctest: +SKIP

        Create a catalog table holding a query's rows, then drop it:

        >>> ctx.execute(
        ...     "CREATE TABLE big_orders AS SELECT * FROM orders WHERE amount > 1000"
        ... )  # doctest: +SKIP
        >>> ctx.execute("DROP TABLE big_orders")  # doctest: +SKIP
        """
        from polars.io.iceberg import IcebergCatalogConfig
        from polars.io.iceberg._catalog_resolver import check_catalog_name

        issue_unstable_warning("`SQLContext.register_catalog` is considered unstable.")
        if catalog is None:
            catalog = name

        config: IcebergCatalogConfig | str
        instance: pyiceberg.catalog.Catalog | None
        if isinstance(catalog, str):
            config, instance = check_catalog_name(catalog), None
        else:
            pyiceberg_catalog = _pyiceberg_catalog_class()
            if not isinstance(catalog, IcebergCatalogConfig) and not (
                pyiceberg_catalog is not None and isinstance(catalog, pyiceberg_catalog)
            ):
                msg = (
                    "`register_catalog` takes a PyIceberg catalog, an "
                    "`IcebergCatalogConfig` or a catalog name; found "
                    f"{qualified_type_name(catalog)!r}"
                )
                raise TypeError(msg)
            config, instance = (
                IcebergCatalogConfig._from_api_parameter_or_environment_default(
                    catalog, fn_name="register_catalog"
                )
            )
        self._ctxt.register_catalog(name, _namespace_parts(default_namespace), default)
        self._catalogs[name] = (config, instance, storage_options)
        return self

    def unregister_catalog(self, name: str) -> Self:
        """
        Detach a catalog attached with :meth:`register_catalog`.

        .. warning::
            This functionality is considered **unstable**. It may be changed
            at any point without it being considered a breaking change.

        Parameters
        ----------
        name
            The catalog's name (matched ignoring case if no name matches exactly).
        """
        issue_unstable_warning(
            "`SQLContext.unregister_catalog` is considered unstable."
        )
        if (removed := self._ctxt.unregister_catalog(name)) is not None:
            del self._catalogs[removed]
        return self

    def register(self, name: str, frame: CompatibleFrameType | None) -> Self:
        """
        Register a single frame as a table, using the given name.

        Parameters
        ----------
        name
            Name of the table.
        frame
            eager/lazy frame to associate with this table name.

        See Also
        --------
        register_globals
        register_many
        unregister

        Examples
        --------
        >>> df = pl.DataFrame({"hello": ["world"]})
        >>> ctx = pl.SQLContext()
        >>> ctx.register("frame_data", df).execute("SELECT * FROM frame_data").collect()
        shape: (1, 1)
        ┌───────┐
        │ hello │
        │ ---   │
        │ str   │
        ╞═══════╡
        │ world │
        └───────┘
        """
        frame = LazyFrame() if frame is None else _ensure_lazyframe(frame)
        self._ctxt.register(name, frame._ldf)
        return self

    def register_globals(
        self, n: int | None = None, *, all_compatible: bool = True
    ) -> Self:
        """
        Register all frames (lazy or eager) found in the current globals scope.

        Automatically maps variable names to table names.

        See Also
        --------
        register
        register_many
        unregister

        Parameters
        ----------
        n
            Register only the most recent "n" frames.
        all_compatible
            Control whether we *also* register pandas DataFrame, Series, and
            pyarrow Table and RecordBatch objects. If False, only Polars
            classes are registered with the SQL engine.

        Examples
        --------
        >>> df1 = pl.DataFrame({"a": [1, 2, 3], "b": ["x", None, "z"]})
        >>> df2 = pl.DataFrame({"a": [2, 3, 4], "c": ["t", "w", "v"]})

        Register frames directly from variables found in the current globals scope:

        >>> ctx = pl.SQLContext(register_globals=True)
        >>> ctx.tables()
        ['df1', 'df2']

        Query using the registered variable/frame names

        >>> ctx.execute(
        ...     "SELECT a, b, c FROM df1 LEFT JOIN df2 USING (a) ORDER BY a DESC"
        ... ).collect()
        shape: (3, 3)
        ┌─────┬──────┬──────┐
        │ a   ┆ b    ┆ c    │
        │ --- ┆ ---  ┆ ---  │
        │ i64 ┆ str  ┆ str  │
        ╞═════╪══════╪══════╡
        │ 3   ┆ z    ┆ w    │
        │ 2   ┆ null ┆ t    │
        │ 1   ┆ x    ┆ null │
        └─────┴──────┴──────┘
        """
        frames = _get_frame_locals(all_compatible=all_compatible, n_objects=n)
        return self.register_many(frames=frames)

    def register_many(
        self,
        frames: Mapping[str, CompatibleFrameType | None] | None = None,
        **named_frames: CompatibleFrameType | None,
    ) -> Self:
        """
        Register multiple eager/lazy frames as tables, using the associated names.

        Parameters
        ----------
        frames
            A `{name:frame, ...}` mapping.
        **named_frames
            Named eager/lazy frames, provided as kwargs.

        See Also
        --------
        register
        register_globals
        unregister

        Examples
        --------
        >>> lf1 = pl.LazyFrame({"a": [1, 2, 3], "b": ["m", "n", "o"]})
        >>> lf2 = pl.LazyFrame({"a": [2, 3, 4], "c": ["p", "q", "r"]})
        >>> lf3 = pl.LazyFrame({"a": [3, 4, 5], "b": ["s", "t", "u"]})
        >>> lf4 = pl.LazyFrame({"a": [4, 5, 6], "c": ["v", "w", "x"]})

        Register multiple frames at once, either by passing in as a dict...

        >>> ctx = pl.SQLContext().register_many({"tbl1": lf1, "tbl2": lf2})
        >>> ctx.tables()
        ['tbl1', 'tbl2']

        ...or using keyword args:

        >>> ctx.register_many(tbl3=lf3, tbl4=lf4).tables()
        ['tbl1', 'tbl2', 'tbl3', 'tbl4']
        """
        frames = dict(frames or {})
        frames.update(named_frames)
        for name, frame in frames.items():
            self.register(name, frame)
        return self

    def unregister(self, names: str | Collection[str]) -> Self:
        """
        Unregister one or more eager/lazy frames by name.

        Parameters
        ----------
        names
            Names of the tables to unregister.

        Notes
        -----
        You can also control table registration lifetime by using `SQLContext` as a
        context manager; this can often be more useful when such control is wanted:

        >>> df0 = pl.DataFrame({"colx": [0, 1, 2]})
        >>> df1 = pl.DataFrame({"colx": [1, 2, 3]})
        >>> df2 = pl.DataFrame({"colx": [2, 3, 4]})

        Frames registered in-scope are automatically unregistered on scope-exit. Note
        that frames registered on construction will persist through subsequent scopes.

        >>> # register one frame at construction time, and the other two in-scope
        >>> with pl.SQLContext(tbl0=df0) as ctx:
        ...     ctx.register_many(tbl1=df1, tbl2=df2).tables()
        ['tbl0', 'tbl1', 'tbl2']

        After scope exit, none of the tables registered in-scope remain:

        >>> ctx.tables()
        ['tbl0']

        See Also
        --------
        register
        register_globals
        register_many

        Examples
        --------
        >>> df0 = pl.DataFrame({"ints": [9, 8, 7, 6, 5]})
        >>> lf1 = pl.LazyFrame({"text": ["a", "b", "c"]})
        >>> lf2 = pl.LazyFrame({"misc": ["testing1234"]})

        Register with a SQLContext object:

        >>> ctx = pl.SQLContext(test1=df0, test2=lf1, test3=lf2)
        >>> ctx.tables()
        ['test1', 'test2', 'test3']

        Unregister one or more of the tables:

        >>> ctx.unregister(["test1", "test3"]).tables()
        ['test2']
        >>> ctx.unregister("test2").tables()
        []
        """
        if isinstance(names, str):
            names = [names]
        for nm in names:
            self._ctxt.unregister(nm)
        return self

    def tables(self) -> list[str]:
        """
        Return a list of the registered table and view names.

        Notes
        -----
        The :meth:`tables` method will return the same values as the
        "SHOW TABLES" SQL statement, but as a list instead of a frame.

        Executing as SQL:

        >>> frame_data = pl.DataFrame({"hello": ["world"]})
        >>> ctx = pl.SQLContext(hello_world=frame_data)
        >>> ctx.execute("SHOW TABLES", eager=True)
        shape: (1, 1)
        ┌─────────────┐
        │ name        │
        │ ---         │
        │ str         │
        ╞═════════════╡
        │ hello_world │
        └─────────────┘

        Calling the method:

        >>> ctx.tables()
        ['hello_world']

        Examples
        --------
        >>> df1 = pl.DataFrame({"hello": ["world"]})
        >>> df2 = pl.DataFrame({"foo": ["bar", "baz"]})
        >>> ctx = pl.SQLContext(hello_data=df1, foo_bar=df2)
        >>> ctx.tables()
        ['foo_bar', 'hello_data']
        """
        return sorted(self._ctxt.get_tables())


def _pyiceberg_catalog_class() -> type | None:
    """The PyIceberg catalog base class, if PyIceberg is installed."""
    if importlib.util.find_spec("pyiceberg") is None:
        return None
    import pyiceberg.catalog

    return pyiceberg.catalog.Catalog


def _drop_catalog_table(catalog: pyiceberg.catalog.Catalog, ddl: dict[str, Any]) -> str:
    """Drop the catalog table of a `DROP TABLE`, returning the response."""
    from pyiceberg.exceptions import (
        BadRequestError,
        NoSuchNamespaceError,
        NoSuchTableError,
    )

    identifier: tuple[str, ...] = tuple(ddl["identifier"])
    purge = ddl["purge"]
    full_name = _display_name([ddl["catalog"], *identifier])
    response = f"DROP TABLE {full_name}" + (" PURGE" if purge else "")
    missing = (
        f"table '{ddl['name']}' does not exist: catalog table "
        f"'{_display_name(identifier)}' could not be dropped"
    )
    # a catalog may refuse a purge before it looks for the table
    if purge and not _table_exists(catalog, identifier):
        if ddl["if_exists"]:
            return response
        msg = f"{missing}; catalog identifiers are case-sensitive"
        raise NoSuchTableError(msg)
    try:
        if purge:
            catalog.purge_table(identifier)
        else:
            catalog.drop_table(identifier)
    except (NoSuchTableError, NoSuchNamespaceError) as error:
        if ddl["if_exists"]:
            return response
        msg = f"{missing} ({error}); catalog identifiers are case-sensitive"
        raise NoSuchTableError(msg) from error
    except Exception as error:
        # a purge-only catalog may refuse a plain drop (400) before looking for it
        refused = not purge and isinstance(error, BadRequestError)
        if refused and not _table_exists(catalog, identifier):
            if ddl["if_exists"]:
                return response
            msg = f"{missing} ({error}); catalog identifiers are case-sensitive"
            raise NoSuchTableError(msg) from error
        # it may have dropped the table before failing (a purge deletes files last)
        error.add_note(
            f"dropping table '{ddl['name']}' failed: catalog table "
            f"'{_display_name(identifier)}' of catalog '{ddl['catalog']}'"
        )
        if refused:
            error.add_note(
                "some catalogs drop tables only with `PURGE`, which also deletes "
                "the data files"
            )
        raise
    return response


def _truncate_catalog_table(
    catalog: pyiceberg.catalog.Catalog,
    stmt: dict[str, Any],
    storage_options: StorageOptionsDict | None,
    ref: _CatalogRef | None,
) -> str:
    """Delete all rows of the table or branch of a `TRUNCATE`; returns the response."""
    from pyiceberg.exceptions import NoSuchTableError
    from pyiceberg.expressions import AlwaysTrue

    from polars.functions import lit
    from polars.io.iceberg._delete import _delete_rows

    name = stmt["name"]
    missing = (
        f"table '{name}' does not exist: catalog table "
        f"'{_display_name(stmt['identifier'])}' could not be truncated"
    )
    try:
        base, identifier = _write_base(catalog, stmt, ref, missing)
    except NoSuchTableError:
        if stmt["if_exists"]:
            return f"TRUNCATE TABLE {_display_name([stmt['catalog'], *stmt['identifier']])}"
        raise
    table = base.table
    full_name = _display_name([stmt["catalog"], *identifier])
    response = f"TRUNCATE TABLE {full_name}{_on_branch(base)}"
    if table.format_version > 2:
        msg = (
            f"TRUNCATE of an Iceberg v{table.format_version} table is not supported "
            f"yet: catalog table '{_display_name(identifier)}'"
        )
        raise NotImplementedError(msg)
    where = (
        f"catalog table '{_display_name(identifier)}' of catalog '{stmt['catalog']}'"
    )
    _delete_rows(
        base,
        AlwaysTrue(),
        lit(True),
        storage_options,
        refused=f"table '{name}' could not be truncated: {where}",
        unknown=f"table '{name}' may have been truncated (commit state unknown): {where}",
    )
    return response


def _call_catalog_procedure(
    catalog: pyiceberg.catalog.Catalog,
    stmt: dict[str, Any],
    predicate_of: Callable[[str, LazyFrame], Expr],
    storage_options: StorageOptionsDict | None,
) -> DataFrame:
    """Run the procedure of a `CALL`, returning its result row."""
    if stmt["procedure"] == "add_files":
        return _call_add_files(catalog, stmt)
    if stmt["procedure"] == "rewrite_manifests":
        return _call_rewrite_manifests(catalog, stmt)
    if stmt["procedure"] == "rewrite_data_files":
        return _call_rewrite_data_files(catalog, stmt, predicate_of, storage_options)
    if stmt["procedure"] == "expire_snapshots":
        return _call_expire_snapshots(catalog, stmt)
    if stmt["procedure"] == "remove_orphan_files":
        return _call_remove_orphan_files(catalog, stmt)
    msg = f"unsupported procedure {stmt['procedure']!r}"
    raise NotImplementedError(msg)


def _load_procedure_table(
    catalog: pyiceberg.catalog.Catalog, stmt: dict[str, Any]
) -> pyiceberg.table.Table:
    identifier: tuple[str, ...] = tuple(stmt["identifier"])
    missing = (
        f"table '{stmt['name']}' does not exist: catalog table "
        f"'{_display_name(identifier)}' could not be maintained"
    )
    return _load_catalog_table(catalog, identifier, missing)


# `parquet.`<path>``, the format optionally in backticks
_ADD_FILES_SOURCE = re.compile(r"^`?(?P<format>[A-Za-z]+)`?\.`(?P<path>[^`]+)`$")


def _call_add_files(
    catalog: pyiceberg.catalog.Catalog, stmt: dict[str, Any]
) -> DataFrame:
    from polars.datatypes import Int64
    from polars.io.iceberg._add_files import add_files

    args = stmt["args"]
    # checked before loading the table
    source = args.get("source_table")
    if not isinstance(source, str):
        msg = (
            "CALL add_files: `source_table` must be a string such as "
            f"'parquet.`s3://bucket/folder`', found {source!r}"
        )
        raise SQLInterfaceError(msg)
    if (match := _ADD_FILES_SOURCE.match(source)) is None:
        msg = (
            "CALL add_files: only a path source is supported, as "
            f"'parquet.`s3://bucket/folder`', found {source!r}"
        )
        raise NotImplementedError(msg)
    if match["format"].lower() != "parquet":
        msg = f"CALL add_files: only Parquet files can be added, found {match['format']!r}"
        raise NotImplementedError(msg)
    if "partition_filter" in args:
        msg = "CALL add_files: `partition_filter` is not supported yet"
        raise NotImplementedError(msg)
    check = args.get("check_duplicate_files", True)
    if not isinstance(check, bool):
        msg = f"CALL add_files: `check_duplicate_files` must be a boolean, found {check!r}"
        raise SQLInterfaceError(msg)
    parallelism = args.get("parallelism")
    if parallelism is not None and (
        not isinstance(parallelism, int)
        or isinstance(parallelism, bool)
        or parallelism < 1
    ):
        msg = f"CALL add_files: `parallelism` must be a positive integer, found {parallelism!r}"
        raise SQLInterfaceError(msg)
    table = _load_procedure_table(catalog, stmt)
    # `parallelism` tunes other engines' execution: no effect here
    added, changed = add_files(table, match["path"], check_duplicate_files=check)
    return DataFrame(
        {"added_files_count": [added], "changed_partition_count": [changed]},
        schema={"added_files_count": Int64, "changed_partition_count": Int64},
    )


def _call_expire_snapshots(
    catalog: pyiceberg.catalog.Catalog, stmt: dict[str, Any]
) -> DataFrame:
    from polars.datatypes import Int64
    from polars.io.iceberg._maintenance import expire_snapshots

    # Checked before loading the table.
    args = _expire_snapshots_args(stmt)
    table = _load_procedure_table(catalog, stmt)
    deleted = expire_snapshots(table, **args, name=stmt["name"])
    counts = dataclasses.asdict(deleted)
    return DataFrame(
        {c: [n] for c, n in counts.items()}, schema=dict.fromkeys(counts, Int64)
    )


def _expire_snapshots_args(stmt: dict[str, Any]) -> dict[str, Any]:
    """The arguments of `expire_snapshots` for a `CALL` of it, which are checked."""
    args = stmt["args"]
    retain_last = args.get("retain_last")
    if retain_last is not None and (
        not isinstance(retain_last, int)
        or isinstance(retain_last, bool)
        or retain_last < 1
    ):
        msg = (
            "CALL expire_snapshots: `retain_last` must be a positive integer, "
            f"found {retain_last!r}"
        )
        raise SQLInterfaceError(msg)
    snapshot_ids = args.get("snapshot_ids", [])
    if not isinstance(snapshot_ids, list) or not all(
        isinstance(i, int) and not isinstance(i, bool) for i in snapshot_ids
    ):
        msg = (
            "CALL expire_snapshots: `snapshot_ids` must be an array of integers such as "
            f"array(5781943012, 6093317745), found {snapshot_ids!r}"
        )
        raise SQLInterfaceError(msg)
    for arg, kind in (
        ("max_concurrent_deletes", int),
        ("stream_results", bool),
        ("clean_expired_metadata", bool),
    ):
        value = args.get(arg)
        if value is not None and (
            not isinstance(value, kind) or (kind is int and isinstance(value, bool))
        ):
            msg = f"CALL expire_snapshots: `{arg}` must be {kind.__name__}, found {value!r}"
            raise SQLInterfaceError(msg)
    if args.get("clean_expired_metadata"):
        msg = (
            "CALL expire_snapshots: `clean_expired_metadata => true` is not supported "
            "yet"
        )
        raise NotImplementedError(msg)
    # `older_than` arrives as microseconds (UTC); `max_concurrent_deletes` and
    # `stream_results` tune other engines' execution: no effect here.
    older_than_us = args.get("older_than")
    return {
        "older_than_ms": None if older_than_us is None else older_than_us // 1000,
        "retain_last": retain_last,
        "snapshot_ids": snapshot_ids,
    }


def _call_remove_orphan_files(
    catalog: pyiceberg.catalog.Catalog, stmt: dict[str, Any]
) -> DataFrame:
    from polars.datatypes import String
    from polars.io.iceberg._maintenance import remove_orphan_files

    # Checked before loading the table.
    args = _remove_orphan_files_args(stmt)
    table = _load_procedure_table(catalog, stmt)
    orphans = remove_orphan_files(
        table, **args, dry_run=stmt["args"].get("dry_run", False), name=stmt["name"]
    )
    return DataFrame(
        {"orphan_file_location": orphans}, schema={"orphan_file_location": String}
    )


def _remove_orphan_files_args(stmt: dict[str, Any]) -> dict[str, Any]:
    """
    The arguments of `remove_orphan_files` for a `CALL` of it, which are checked.

    Without `dry_run`, which a call that is planned to run elsewhere refuses.
    """
    args = stmt["args"]
    for arg, kind in (
        ("location", str),
        ("dry_run", bool),
        ("max_concurrent_deletes", int),
        ("equal_schemes", dict),
        ("equal_authorities", dict),
        ("prefix_mismatch_mode", str),
        ("prefix_listing", bool),
        ("stream_results", bool),
    ):
        value = args.get(arg)
        if value is not None and (
            not isinstance(value, kind) or (kind is int and isinstance(value, bool))
        ):
            msg = (
                f"CALL remove_orphan_files: `{arg}` must be {kind.__name__}, "
                f"found {value!r}"
            )
            raise SQLInterfaceError(msg)
    if (deletes := args.get("max_concurrent_deletes")) is not None and deletes < 1:
        msg = (
            "CALL remove_orphan_files: `max_concurrent_deletes` must be positive, "
            f"found {deletes}"
        )
        raise SQLInterfaceError(msg)
    if "file_list_view" in args:
        msg = "CALL remove_orphan_files: `file_list_view` is not supported"
        raise NotImplementedError(msg)
    mode = args.get("prefix_mismatch_mode", "ERROR").upper()
    if mode == "DELETE":
        msg = (
            "CALL remove_orphan_files: `prefix_mismatch_mode => 'DELETE'` is not "
            "supported (it may delete referenced files); use 'IGNORE' to keep them"
        )
        raise NotImplementedError(msg)
    if mode not in ("ERROR", "IGNORE"):
        msg = (
            "CALL remove_orphan_files: `prefix_mismatch_mode` must be 'ERROR' or "
            f"'IGNORE', found {args['prefix_mismatch_mode']!r}"
        )
        raise SQLInterfaceError(msg)
    # `older_than` arrives as microseconds (UTC). `max_concurrent_deletes`,
    # `prefix_listing` and `stream_results` tune other engines' execution: no effect
    # here.
    older_than_us = args.get("older_than")
    return {
        "older_than_ms": None if older_than_us is None else older_than_us // 1000,
        "location": args.get("location"),
        "equal_schemes": args.get("equal_schemes", {"s3a,s3n": "s3"}),
        "equal_authorities": args.get("equal_authorities", {}),
        "prefix_mismatch_mode": mode,
    }


def _rewrite_manifests_spec(stmt: dict[str, Any]) -> int | None:
    """The `spec_id` of a `CALL rewrite_manifests`, whose arguments are checked."""
    args = stmt["args"]
    # checked before loading the table
    if "sort_by" in args:
        msg = "CALL rewrite_manifests: `sort_by` is not supported yet"
        raise NotImplementedError(msg)
    for arg, kind in (("spec_id", int), ("use_caching", bool)):
        value = args.get(arg)
        if value is not None and (
            not isinstance(value, kind) or (kind is int and isinstance(value, bool))
        ):
            msg = f"CALL rewrite_manifests: `{arg}` must be {kind.__name__}, found {value!r}"
            raise SQLInterfaceError(msg)
    # `use_caching` tunes Spark's planning: no effect here
    return args.get("spec_id")


def _call_rewrite_manifests(
    catalog: pyiceberg.catalog.Catalog, stmt: dict[str, Any]
) -> DataFrame:
    from polars.datatypes import Int32
    from polars.io.iceberg._maintenance import rewrite_manifests

    spec_id = _rewrite_manifests_spec(stmt)
    table = _load_procedure_table(catalog, stmt)
    rewritten, added = rewrite_manifests(table, spec_id=spec_id)
    return DataFrame(
        {"rewritten_manifests_count": [rewritten], "added_manifests_count": [added]},
        schema={"rewritten_manifests_count": Int32, "added_manifests_count": Int32},
    )


def _rewrite_data_files_args(
    catalog: pyiceberg.catalog.Catalog,
    stmt: dict[str, Any],
    predicate_of: Callable[[str, LazyFrame], Expr],
    storage_options: StorageOptionsDict | None,
) -> tuple[pyiceberg.table.Table, dict[str, str], BooleanExpression | None]:
    """The table, options and row filter of a `CALL rewrite_data_files`, checked."""
    from polars.io.iceberg._utils import (
        UnconvertiblePredicateError,
        predicate_to_pyiceberg_delete_filter,
    )
    from polars.io.iceberg.functions import scan_iceberg

    args = stmt["args"]
    # checked before loading the table
    strategy = args.get("strategy", "binpack")
    if not isinstance(strategy, str) or strategy.lower() not in ("binpack", "sort"):
        msg = (
            "CALL rewrite_data_files: `strategy` must be 'binpack' or 'sort', "
            f"found {strategy!r}"
        )
        raise SQLInterfaceError(msg)
    if strategy.lower() == "sort" or "sort_order" in args:
        msg = "CALL rewrite_data_files: only `strategy => 'binpack'` is supported yet"
        raise NotImplementedError(msg)
    options = args.get("options", {})
    if not isinstance(options, dict):
        msg = (
            "CALL rewrite_data_files: `options` must be map('key', 'value', ...), "
            f"found {options!r}"
        )
        raise SQLInterfaceError(msg)
    where = args.get("where")
    if where is not None and not isinstance(where, str):
        msg = f"CALL rewrite_data_files: `where` must be a string, found {where!r}"
        raise SQLInterfaceError(msg)
    table = _load_procedure_table(catalog, stmt)
    row_filter = None
    if where is not None:
        # files that may hold a matching row are rewritten whole
        predicate = predicate_of(
            where, scan_iceberg(table, storage_options=storage_options)
        )
        try:
            row_filter = predicate_to_pyiceberg_delete_filter(predicate, table)
        except UnconvertiblePredicateError as error:
            full_name = _display_name([stmt["catalog"], *stmt["identifier"]])
            reason = error.reason or error.likely or "unsupported expression"
            raise _condition_error(
                full_name,
                where,
                reason,
                statement="CALL rewrite_data_files",
                hint=False,
            ) from error
    return table, options, row_filter


def _call_rewrite_data_files(
    catalog: pyiceberg.catalog.Catalog,
    stmt: dict[str, Any],
    predicate_of: Callable[[str, LazyFrame], Expr],
    storage_options: StorageOptionsDict | None,
) -> DataFrame:
    from polars.datatypes import Int32, Int64
    from polars.io.iceberg._maintenance import rewrite_data_files

    table, options, row_filter = _rewrite_data_files_args(
        catalog, stmt, predicate_of, storage_options
    )
    rewritten, added, size = rewrite_data_files(
        table, options=options, row_filter=row_filter, storage_options=storage_options
    )
    # Iceberg's columns; partial progress and removing delete files are not supported
    return DataFrame(
        {
            "rewritten_data_files_count": [rewritten],
            "added_data_files_count": [added],
            "rewritten_bytes_count": [size],
            "failed_data_files_count": [0],
            "removed_delete_files_count": [0],
        },
        schema={
            "rewritten_data_files_count": Int32,
            "added_data_files_count": Int32,
            "rewritten_bytes_count": Int64,
            "failed_data_files_count": Int32,
            "removed_delete_files_count": Int32,
        },
    )


def _load_catalog_table(
    catalog: pyiceberg.catalog.Catalog, identifier: tuple[str, ...], missing: str
) -> pyiceberg.table.Table:
    """Load the table a statement changes, raising `missing` if it does not exist."""
    from pyiceberg.exceptions import NoSuchNamespaceError, NoSuchTableError

    # checked first, as not every catalog reports a missing table as one on load
    if not _table_exists(catalog, identifier):
        msg = f"{missing}; catalog identifiers are case-sensitive"
        raise NoSuchTableError(msg)
    try:
        return catalog.load_table(identifier)
    except (NoSuchTableError, NoSuchNamespaceError) as error:
        msg = f"{missing} ({error}); catalog identifiers are case-sensitive"
        raise NoSuchTableError(msg) from error


def _write_base(
    catalog: pyiceberg.catalog.Catalog,
    stmt: dict[str, Any],
    ref: _CatalogRef | None,
    missing: str,
) -> tuple[_WriteBase, tuple[str, ...]]:
    """The base a statement writes onto (`ref`, its branch, else main) and its table."""
    from polars.exceptions import InvalidOperationError
    from polars.io.iceberg._delete import _WriteBase

    if ref is not None:
        return _WriteBase.of(ref.table, ref.name), ref.parent
    identifier = tuple(stmt["identifier"])
    branch = stmt.get("branch")
    try:
        table = _load_catalog_table(catalog, identifier, missing)
    except Exception as error:
        if branch is not None and (suffix := stmt.get("ref_suffix")) is not None:
            parent = _display_name([stmt["catalog"], *suffix[2]])
            error.add_note(
                f"with FOR VERSION AS OF, '{stmt['name']}' is a table name: for "
                f"branch '{branch}' of table '{parent}', write {parent} FOR VERSION "
                f"AS OF '{branch}'"
            )
        raise
    if branch is None or branch == "main":
        return _WriteBase.of(table, "main"), identifier
    found = table.metadata.refs.get(branch)
    name = _display_name([stmt["catalog"], *identifier])
    if found is None:
        msg = f"table '{name}' has no branch '{branch}'"
        raise ValueError(msg)
    if found.snapshot_ref_type.value != "branch":
        msg = f"tag '{branch}' of table '{name}' cannot be written: a tag names one snapshot"
        raise InvalidOperationError(msg)
    return _WriteBase.of(table, branch), identifier


def _on_branch(base: _WriteBase) -> str:
    """What a response adds for a branch other than main."""
    return "" if base.branch == "main" else f" (branch '{base.branch}')"


def _scan_base(
    base: _WriteBase, storage_options: StorageOptionsDict | None
) -> LazyFrame:
    """Lazily scan the head of `base`'s branch, with the table's schema."""
    from polars.io.iceberg.functions import _scan_loaded_table

    version = None if base.branch == "main" else ("branch", base.branch)
    return _scan_loaded_table(base.table, storage_options, version)


if TYPE_CHECKING:
    # What suffixed names mean in a statement, by name, and the catalogs it uses.
    _RefProbes: TypeAlias = dict[tuple[Any, ...], Any]


@dataclasses.dataclass(frozen=True)
class _RefProbe:
    """What a suffixed name can mean when no table has it: a ref of its parent."""

    kind: str
    name: str
    parent: tuple[str, ...]
    # The kind of the parent's ref of that name, if it has one.
    found: str | None
    # The parent, as loaded for the statement.
    table: pyiceberg.table.Table = dataclasses.field(compare=False, repr=False)


@dataclasses.dataclass(frozen=True)
class _CatalogRef:
    """A branch or tag of a catalog table, named with a suffix (`t.branch_dev`)."""

    catalog: str
    parent: tuple[str, ...]
    kind: str
    name: str
    # The parent, as loaded for the statement.
    table: pyiceberg.table.Table = dataclasses.field(compare=False, repr=False)

    def __str__(self) -> str:
        table = _display_name([self.catalog, *self.parent])
        return f"{self.kind} '{self.name}' of table '{table}'"

    @property
    def version(self) -> TableVersion | None:
        """The version a read of the ref is: None for main."""
        if self.kind == "branch" and self.name == "main":
            return None
        return (self.kind, self.name)


def _probe_ref_suffix(
    catalog: pyiceberg.catalog.Catalog,
    catalog_name: str,
    identifier: list[str],
    kind: str,
    name: str,
    parent: list[str],
) -> _RefProbe | None:
    """The parent's ref a suffixed name can mean, or None if a table has the name."""
    from polars.io.iceberg._metadata_tables import metadata_table_of

    # A metadata table belongs to its base table.
    metadata = metadata_table_of(identifier)
    table_name = identifier if metadata is None else list(metadata[0])
    try:
        exists = catalog.table_exists(tuple(table_name))
    except Exception as error:
        # E.g. a catalog that rejects a nested namespace rather than report no table.
        *namespace, base = parent
        error.add_note(
            f"to use {kind} '{name}' of table "
            f"'{_display_name([catalog_name, *parent])}', name it relative to the "
            f"current namespace ({base}.{kind}_{name}, after "
            f"`USE {_sql_name([catalog_name, *namespace])}`), or read it with "
            f"FOR VERSION AS OF '{name}'"
        )
        raise
    if exists or not catalog.table_exists(tuple(parent)):
        return None
    if metadata is not None:
        msg = f"metadata tables of a {kind} are not supported: '{name}'"
        raise SQLInterfaceError(msg)
    table = catalog.load_table(tuple(parent))
    ref = table.metadata.refs.get(name)
    found = None if ref is None else ref.snapshot_ref_type.value
    return _RefProbe(kind, name, tuple(parent), found, table)


def _ref_of_probe(
    catalog_name: str, identifier: list[str], probe: _RefProbe | None, *, strict: bool
) -> _CatalogRef | None:
    """The ref `probe` found, or None; strict, a missing or other kind of ref raises."""
    from pyiceberg.exceptions import NoSuchTableError

    from polars.exceptions import InvalidOperationError

    if probe is None:
        return None
    ref = _CatalogRef(catalog_name, probe.parent, probe.kind, probe.name, probe.table)
    if probe.found == probe.kind or (probe.kind == "branch" and probe.name == "main"):
        return ref
    if not strict:
        return None
    if probe.found is None:
        table = _display_name([catalog_name, *identifier])
        msg = f"table '{table}' does not exist, nor {ref}"
        raise NoSuchTableError(msg)
    table = _display_name([catalog_name, *probe.parent])
    msg = f"{probe.found} '{probe.name}' of table '{table}' is not a {probe.kind}"
    raise InvalidOperationError(msg)


def _add_ref_suffix_hint(error: Exception, stmt: dict[str, Any]) -> None:
    """Note on a failed CREATE of `<table>.branch_<name>` that it names no ref."""
    if (suffix := stmt.get("ref_suffix")) is None:
        return
    kind, name, parent = suffix
    table = _display_name([stmt["catalog"], *parent])
    error.add_note(
        f"to make {kind} '{name}' of table '{table}', use ALTER TABLE {table} "
        f"CREATE {kind.upper()} {name}"
    )


# Statements a ref suffix is refused in, by their kind.
_REF_STATEMENTS = {
    "create_table": "CREATE TABLE",
    "drop_table": "DROP TABLE",
    "alter_table": "ALTER TABLE",
    "call": "CALL",
}


# Statements that change the rows of a branch.
_BRANCH_WRITES = frozenset({"insert", "delete", "update", "merge", "truncate"})


def _check_ref_statement(stmt: dict[str, Any], ref: _CatalogRef) -> None:
    """Refuse a statement on `ref` other than one that writes rows of a branch."""
    from polars.exceptions import InvalidOperationError

    if stmt["kind"] in _BRANCH_WRITES:
        if ref.kind == "tag":
            msg = f"{ref} cannot be written: a tag names one snapshot"
            raise InvalidOperationError(msg)
        return
    if stmt["kind"] == "create_table":
        msg = f"table '{stmt['name']}' cannot be created: the name refers to {ref}"
    else:
        statement = _REF_STATEMENTS.get(stmt["kind"], stmt["kind"])
        msg = (
            f"{statement} is not supported on {ref}; a branch supports SELECT, INSERT, "
            "UPDATE, DELETE, MERGE and TRUNCATE"
        )
    raise InvalidOperationError(msg)


def _check_not_metadata_table(stmt: dict[str, Any]) -> None:
    """Refuse a statement whose target table names a metadata table (`t$snapshots`)."""
    from polars.exceptions import InvalidOperationError
    from polars.io.iceberg._metadata_tables import metadata_table_of

    if (identifier := stmt.get("identifier")) is None:
        return
    if (metadata := metadata_table_of(identifier)) is not None:
        table = _display_name([stmt["catalog"], *metadata[0]])
        msg = (
            f"table '{stmt['name']}' is a metadata table of '{table}', which can "
            "only be read"
        )
        raise InvalidOperationError(msg)


def _condition_error(
    full_name: str, condition: str, reason: str, *, statement: str, hint: bool
) -> SQLInterfaceError:
    if len(condition) > 200:
        condition = f"{condition[:200]}..."
    msg = f"{statement} on catalog table '{full_name}' cannot apply `{condition}`: {reason}"
    if hint:
        msg += (
            "\n\nHint: compare columns with constants, combined with AND, OR, NOT. "
            f"Or select the matching keys first, then {statement.lower()} with "
            "`WHERE id IN (...)`."
        )
    return SQLInterfaceError(msg)


def _exact_row_filter(
    predicate: Expr,
    table: pyiceberg.table.Table,
    stmt: dict[str, Any],
    statement: str,
    full_name: str,
) -> pyiceberg.expressions.BooleanExpression:
    """The PyIceberg filter of a `DELETE` or `UPDATE` matching exactly `predicate`."""
    from polars.io.iceberg._utils import (
        UnconvertiblePredicateError,
        predicate_to_pyiceberg_delete_filter,
    )

    try:
        return predicate_to_pyiceberg_delete_filter(predicate, table)
    except UnconvertiblePredicateError as error:
        if error.reason is not None:
            reason, hint = error.reason, False
        elif stmt["hint_unsupported_part"] is not None:
            reason, hint = stmt["hint_unsupported_part"], True
        elif error.likely is not None:
            reason, hint = error.likely, False
        else:
            reason, hint = "unsupported expression", True
        raise _condition_error(
            full_name, stmt["condition"], reason, statement=statement, hint=hint
        ) from error


def _delete_catalog_table(
    catalog: pyiceberg.catalog.Catalog,
    stmt: dict[str, Any],
    predicate_of: Callable[[LazyFrame], Expr],
    storage_options: StorageOptionsDict | None,
    ref: _CatalogRef | None,
) -> str:
    """Delete the rows of a `DELETE` from its catalog table, returning the response.

    Data files whose rows all match are dropped. If a file matches only partly, the
    candidate files are read and those with a match replaced, in one commit, by files
    with the other rows (copy-on-write, as `UPDATE`), or given position delete files
    (`write.delete.mode=merge-on-read`).
    """
    from pyiceberg.expressions import AlwaysFalse

    from polars.io.iceberg._delete import _delete_rows
    from polars.io.iceberg._row_delta import merge_on_read

    name = stmt["name"]
    full_name = _display_name([stmt["catalog"], *stmt["identifier"]])
    if stmt["subquery"]:
        raise _condition_error(
            full_name, stmt["condition"], "subquery", statement="DELETE", hint=True
        )
    missing = (
        f"table '{name}' does not exist: no rows of catalog table "
        f"'{_display_name(stmt['identifier'])}' could be deleted"
    )
    base, identifier = _write_base(catalog, stmt, ref, missing)
    table, table_name = base.table, _display_name(identifier)
    if table.format_version > 2:
        msg = (
            f"DELETE from an Iceberg v{table.format_version} table is not supported "
            f"yet: catalog table '{table_name}'"
        )
        raise NotImplementedError(msg)
    by_position = merge_on_read(table, "delete")
    response = (
        f"DELETE FROM {_display_name([stmt['catalog'], *identifier])}{_on_branch(base)}"
    )
    # planned against this load, so that the filter binds the same columns
    predicate = predicate_of(_scan_base(base, storage_options))
    delete_filter = _exact_row_filter(predicate, table, stmt, "DELETE", full_name)
    where = f"catalog table '{table_name}' of catalog '{stmt['catalog']}'"
    refused = f"no rows of table '{name}' were deleted: {where}"
    unknown = (
        f"rows of table '{name}' may have been deleted (commit state unknown): {where}"
    )
    if delete_filter != AlwaysFalse():
        _delete_rows(
            base,
            delete_filter,
            predicate,
            storage_options,
            refused=refused,
            unknown=unknown,
            merge_on_read=by_position,
        )
    return response


def _update_catalog_table(
    catalog: pyiceberg.catalog.Catalog,
    stmt: dict[str, Any],
    plan_of: Callable[[LazyFrame], tuple[Expr, list[tuple[str, Expr]]]],
    storage_options: StorageOptionsDict | None,
    ref: _CatalogRef | None,
) -> str:
    """Update the rows of an `UPDATE` in its catalog table, returning the response.

    The data files holding a matching row are read in full and replaced, in one commit,
    by files with the rows updated (copy-on-write). With
    `write.update.mode=merge-on-read` they stay: position delete files delete the
    matching rows, and new data files hold them updated.
    """
    from pyiceberg.exceptions import CommitStateUnknownException
    from pyiceberg.expressions import AlwaysFalse

    from polars.exceptions import ColumnNotFoundError
    from polars.functions import collect_all
    from polars.functions import len as count
    from polars.io.iceberg._delete import (
        _candidate_tasks,
        _delete_positions,
        _write_rows,
    )
    from polars.io.iceberg._row_delta import merge_on_read
    from polars.io.iceberg._sink import _ReplaceFiles
    from polars.io.iceberg.functions import _scan_iceberg_files

    name = stmt["name"]
    full_name = _display_name([stmt["catalog"], *stmt["identifier"]])
    if stmt["subquery"]:
        raise _condition_error(
            full_name, stmt["condition"], "subquery", statement="UPDATE", hint=True
        )
    missing = (
        f"table '{name}' does not exist: no rows of catalog table "
        f"'{_display_name(stmt['identifier'])}' could be updated"
    )
    base, identifier = _write_base(catalog, stmt, ref, missing)
    table, table_name = base.table, _display_name(identifier)
    response = (
        f"UPDATE {_display_name([stmt['catalog'], *identifier])}{_on_branch(base)}"
    )
    if table.format_version > 2:
        msg = (
            f"UPDATE of an Iceberg v{table.format_version} table is not supported yet: "
            f"catalog table '{table_name}'"
        )
        raise NotImplementedError(msg)
    by_position = merge_on_read(table, "update")
    # planned against this load: the rows read and the files replaced are its snapshot's
    scan = _scan_base(base, storage_options)
    target = scan.collect_schema()
    for column in stmt["columns"]:
        if column not in target:
            msg = f"column '{column}' not found in table '{name}'; column names are case-sensitive"
            raise ColumnNotFoundError(msg)
    predicate, values = plan_of(scan)
    row_filter = _exact_row_filter(predicate, table, stmt, "UPDATE", full_name)
    updated_rows = _updated_rows(table, target, predicate, values, name)

    where = f"catalog table '{table_name}' of catalog '{stmt['catalog']}'"
    refused = f"no rows of table '{name}' were updated: {where}"
    unknown = (
        f"rows of table '{name}' may have been updated (commit state unknown): {where}"
    )
    if row_filter == AlwaysFalse():
        return response
    if by_position:
        _delete_positions(
            base,
            row_filter,
            predicate,
            storage_options,
            refused,
            unknown,
            updated_rows=updated_rows,
        )
        return response
    tasks = _candidate_tasks(base, row_filter)
    try:
        # pass 1: the files with a matching row, from the condition's columns
        counts = collect_all(
            _scan_iceberg_files(table, [task], storage_options)
            .filter(predicate)
            .select(count())
            for task in tasks
        )
    except Exception as error:
        error.add_note(refused)
        raise
    replaced = [t for t, n in zip(tasks, counts, strict=True) if n.item() > 0]
    if not replaced:
        return response
    # pass 2: every row of those files, the matching ones updated
    rows = updated_rows(_scan_iceberg_files(table, replaced, storage_options))
    replace = _ReplaceFiles(
        data_files=[t.file for t in replaced],
        conflict_filter=row_filter,
        snapshot_id=base.snapshot_id,
        schema_id=table.metadata.current_schema_id,
        spec_id=table.metadata.default_spec_id,
    )
    try:
        _write_rows(base, rows, "append", storage_options, replace=replace)
    except CommitStateUnknownException as error:
        error.add_note(unknown)
        raise
    except Exception as error:
        error.add_note(refused)
        raise
    return response


# Columns of a `MERGE`'s frames; the Rust side uses the same names.
_MERGE_FILE: Final = "__polars_merge_file"
_MERGE_POS: Final = "__polars_merge_pos"
_MERGE_SOURCE_ROW: Final = "__polars_merge_s"
_MERGE_ACTION: Final = "__polars_merge_action"
# PyIceberg's `IN_PREDICATE_LIMIT`: above it, an IN prunes nothing
_MERGE_IN_LIMIT: Final = 200

if TYPE_CHECKING:
    # pairs, inserts, and per WHEN MATCHED / NOT MATCHED clause its kind and values
    _MergeClauses: TypeAlias = "list[tuple[str, int, list[tuple[str, Expr]]]]"
    _MergePlan: TypeAlias = "tuple[LazyFrame, LazyFrame, _MergeClauses, _MergeClauses]"


def _merge_catalog_table(
    catalog: pyiceberg.catalog.Catalog,
    stmt: dict[str, Any],
    source_of: Callable[
        [pyiceberg.table.Table, tuple[str, ...]],
        tuple[LazyFrame, list[tuple[str, Expr]]],
    ],
    plan_of: Callable[[LazyFrame, LazyFrame], _MergePlan],
    storage_options: StorageOptionsDict | None,
    ref: _CatalogRef | None,
) -> str:
    """Merge the source rows of a `MERGE` into its catalog table; returns the response.

    The source is read once. A first execution finds the data files with a row to update
    or delete and the source rows to insert. A second rewrites those files with the
    clauses applied (copy-on-write) and adds the inserted rows, in one commit. With
    `write.merge.mode=merge-on-read` see `_merge_positions`.
    """
    from pyiceberg.exceptions import CommitStateUnknownException
    from pyiceberg.expressions import AlwaysFalse

    from polars.functions import col, collect_all, concat
    from polars.functions import len as count
    from polars.io.iceberg._dataset import table_reads
    from polars.io.iceberg._delete import (
        _candidate_tasks,
        _write_rows,
    )
    from polars.io.iceberg._row_delta import merge_on_read
    from polars.io.iceberg._sink import _ReplaceFiles

    name = stmt["name"]
    missing = (
        f"table '{name}' does not exist: no rows of catalog table "
        f"'{_display_name(stmt['identifier'])}' could be merged"
    )
    base, identifier = _write_base(catalog, stmt, ref, missing)
    table, table_name = base.table, _display_name(identifier)
    response = (
        f"MERGE INTO {_display_name([stmt['catalog'], *identifier])}{_on_branch(base)}"
    )
    where = f"catalog table '{table_name}' of catalog '{stmt['catalog']}'"
    refused = f"no rows of table '{name}' were merged: {where}"
    unknown = (
        f"rows of table '{name}' may have been merged (commit state unknown): {where}"
    )
    if table.format_version > 2:
        msg = (
            f"MERGE into an Iceberg v{table.format_version} table is not yet supported: "
            f"catalog table '{table_name}'"
        )
        raise NotImplementedError(msg)
    by_position = merge_on_read(table, "merge")
    try:
        target = _scan_base(base, storage_options).collect_schema()
        with table_reads() as reads:
            source_plan, keys = source_of(table, identifier)
            # every clause binds and its values convert, before the source is read
            empty = LazyFrame(schema=source_plan.collect_schema())
            _merge_check(
                plan_of(
                    _merge_target(table, [], storage_options),
                    empty.with_row_index(_MERGE_SOURCE_ROW),
                ),
                table,
                target,
                name,
            )
            # read once, so that every step below sees the same source rows
            source = source_plan.collect().with_row_index(_MERGE_SOURCE_ROW)
        row_filter = _merge_key_filter(source, keys, table, target)
        tasks = (
            [] if row_filter == AlwaysFalse() else _candidate_tasks(base, row_filter)
        )
    except Exception as error:
        error.add_note(refused)
        raise
    if by_position:
        _merge_positions(
            base,
            row_filter,
            tasks,
            source,
            plan_of,
            target,
            storage_options,
            name,
            reads_table=table.metadata.table_uuid in reads,
            refused=refused,
            unknown=unknown,
        )
        return response
    try:
        # execution A: the files to rewrite and the rows to insert
        pairs, inserts, matched, not_matched = plan_of(
            _merge_target(table, tasks, storage_options), source.lazy()
        )
        modifying = [k for k, (kind, _, _) in enumerate(matched) if kind != "nothing"]
        changed = pairs.filter(col(_MERGE_ACTION).is_in(modifying))
        twice = (
            changed.group_by(_MERGE_FILE, _MERGE_POS)
            .agg(count().alias("n"))
            .filter(col("n") > 1)
            .select(count())
        )
        files = changed.select(col(_MERGE_FILE).unique())
        inserted = _merge_inserted_rows(
            inserts, pairs, not_matched, table, target, name
        )
        twice_df, files_df, inserted_df = collect_all([twice, files, inserted])
        _check_changed_once(twice_df.item(), name)
        _check_not_null(inserted_df, table, name)
        affected = set(files_df[_MERGE_FILE])
        replaced = [t for i, t in enumerate(tasks) if i in affected]
        if not replaced and inserted_df.is_empty():
            return response

        # execution B: rewrite the files, with the same source
        rows = [inserted_df.lazy()]
        if replaced:
            rows.insert(
                0,
                _merge_rewritten_rows(
                    _merge_target(table, replaced, storage_options),
                    plan_of,
                    source.lazy(),
                    table,
                    target,
                    name,
                ),
            )
        replace = _ReplaceFiles(
            data_files=[t.file for t in replaced],
            conflict_filter=row_filter,
            snapshot_id=base.snapshot_id,
            schema_id=table.metadata.current_schema_id,
            spec_id=table.metadata.default_spec_id,
        )
    except Exception as error:
        error.add_note(refused)
        raise
    try:
        _write_rows(base, concat(rows), "append", storage_options, replace=replace)
    except CommitStateUnknownException as error:
        error.add_note(unknown)
        raise
    except Exception as error:
        error.add_note(refused)
        raise
    return response


def _merge_positions(
    base: _WriteBase,
    row_filter: pyiceberg.expressions.BooleanExpression,
    tasks: list[FileScanTask],
    source: DataFrame,
    plan_of: Callable[[LazyFrame, LazyFrame], _MergePlan],
    target: Schema,
    storage_options: StorageOptionsDict | None,
    name: str,
    *,
    reads_table: bool,
    refused: str,
    unknown: str,
) -> None:
    """Apply a `MERGE` by position delete files and new data files, in one commit.

    A first scan decides on every pair of rows, a second reads the rows to update.
    """
    from polars.functions import col, concat
    from polars.io.iceberg._delete import _replace_none, _write_row_delta
    from polars.io.iceberg._row_delta import check_specs

    table = base.table
    replace = _replace_none(base, row_filter, "merge")
    replace.mor_reads_table = reads_table
    position = [_MERGE_FILE, _MERGE_POS]
    pair = [*position, _MERGE_SOURCE_ROW]
    try:
        plan, inserts, matched, not_matched = plan_of(
            _merge_target(table, tasks, storage_options), source.lazy()
        )
        # Decided once: the engine can evaluate a shared subplan twice.
        pairs = plan.select(*pair, _MERGE_ACTION).collect()
        modifying = [k for k, (kind, _, _) in enumerate(matched) if kind != "nothing"]
        updating = [k for k, (kind, _, _) in enumerate(matched) if kind == "update"]
        changed = pairs.filter(col(_MERGE_ACTION).is_in(modifying)).sort(position)
        updated = changed.filter(col(_MERGE_ACTION).is_in(updating))
        _check_changed_once(len(changed) - changed.n_unique(position), name)
        specs = {tasks[i].file.spec_id for i in changed[_MERGE_FILE].unique()}
        check_specs(table, specs, "merge-on-read MERGE")
        inserted = _merge_inserted_rows(
            inserts, pairs.lazy(), not_matched, table, target, name
        ).collect()
        _check_not_null(inserted, table, name)
    except Exception as error:
        error.add_note(refused)
        raise
    if changed.is_empty() and inserted.is_empty():
        return

    # also files where no row changes
    replace.mor_referenced_paths = [
        tasks[i].file.file_path for i in pairs[_MERGE_FILE].unique().sort()
    ]
    counts = dict(changed.group_by(_MERGE_FILE).len().iter_rows())

    def new_rows(written: dict[int, int]) -> tuple[LazyFrame, int] | None:
        if written != counts:
            msg = "the delete files do not have the positions of the changed rows"
            raise RuntimeError(msg)
        rows = [inserted.lazy()]
        if not updated.is_empty():
            files = updated[_MERGE_FILE].unique().sort()
            again = _merge_target(table, [tasks[i] for i in files], storage_options)
            rows += _merge_decided_rows(
                again, updated, plan_of, source.lazy(), table, target, name
            )
        n = len(updated) + len(inserted)
        return (concat(rows), n) if n > 0 else None

    _write_row_delta(
        base,
        replace,
        tasks,
        None if changed.is_empty() else changed.lazy().select(position),
        new_rows,
        storage_options,
        refused=refused,
        unknown=unknown,
    )


def _merge_decided_rows(
    files: LazyFrame,
    updated: DataFrame,
    plan_of: Callable[[LazyFrame, LazyFrame], _MergePlan],
    source: LazyFrame,
    table: pyiceberg.table.Table,
    target: Schema,
    name: str,
) -> list[LazyFrame]:
    """The new rows of the pairs `updated`, by the actions decided for them.

    `files` scans the files that `updated` has a row of, in the order of their ids.
    """
    from polars.functions import col

    position = [_MERGE_FILE, _MERGE_POS]
    # file ids are per scan
    number = col(_MERGE_FILE).rank("dense") - 1
    decided = updated.with_columns(number.cast(updated.schema[_MERGE_FILE])).lazy()
    rows = files.join(decided, on=position, how="semi", build_side="force_right")
    pairs, _, matched, _ = plan_of(rows, source)
    pairs = pairs.drop(_MERGE_ACTION).join(decided, on=[*position, _MERGE_SOURCE_ROW])
    return _merge_updated_rows(pairs, matched, table, target, name)


def _check_changed_once(count: int, name: str) -> None:
    """Refuse a `MERGE` that changes `count` > 0 target rows more than once."""
    if count > 0:
        msg = (
            f"MERGE into table '{name}': more than one source row would update or "
            "delete the same target row; make ON and the WHEN conditions select at "
            "most one changing source row per target row"
        )
        raise SQLInterfaceError(msg)


def _merge_target(
    table: pyiceberg.table.Table,
    tasks: list[FileScanTask],
    storage_options: StorageOptionsDict | None,
) -> LazyFrame:
    """The rows of the files of `tasks`, each with its task's index and its position."""
    from polars.io.iceberg.functions import _scan_iceberg_files

    positions = (_MERGE_FILE, _MERGE_POS)
    return _scan_iceberg_files(table, tasks, storage_options, positions=positions)


def _merge_key_filter(
    source: DataFrame,
    keys: list[tuple[str, Expr]],
    table: pyiceberg.table.Table,
    target: Schema,
) -> pyiceberg.expressions.BooleanExpression:
    """A filter of `table` covering every row that a source row can match on the keys.

    Only a key compared without loss narrows it: integers of the same signedness,
    strings, dates, or timestamps of the same time unit. Another, or one PyIceberg can't
    express, leaves it as is.
    """
    from pyiceberg.expressions import AlwaysFalse, AlwaysTrue, And

    from polars.functions import col, lit
    from polars.io.iceberg._utils import (
        UnconvertiblePredicateError,
        predicate_to_pyiceberg_delete_filter,
    )

    filters = []
    for column, key in keys:
        values = source.select(key.alias("key")).to_series()
        dtype = target[column]
        # a name that `col` reads as a pattern can't be filtered by
        if not _merge_key_prunes(values.dtype, dtype) or _is_pattern(column):
            continue
        values = values.drop_nulls().unique()
        if values.is_empty():
            # a NULL key matches no row
            return AlwaysFalse()
        if values.dtype != dtype:
            # a value out of the column's range equals none of its values
            values = values.cast(dtype, strict=False).drop_nulls()
            if values.is_empty():
                return AlwaysFalse()
        try:
            # PyIceberg prunes no file by an IN of more values: their range does
            predicate = (
                col(column).is_in(values.implode())
                if len(values) <= _MERGE_IN_LIMIT
                else col(column).is_between(lit(values.min()), lit(values.max()))
            )
            filters.append(predicate_to_pyiceberg_delete_filter(predicate, table))
        except (UnconvertiblePredicateError, ValueError, OverflowError):
            continue
    if not filters:
        return AlwaysTrue()
    return filters[0] if len(filters) == 1 else And(*filters)


def _merge_key_prunes(source: PolarsDataType, target: PolarsDataType) -> bool:
    """Whether a key of type `source` compares exactly with a `target` column."""
    from polars.datatypes import Date, Datetime, String

    if source.is_integer() and target.is_integer():
        return source.is_signed_integer() == target.is_signed_integer()
    if isinstance(source, Datetime) and isinstance(target, Datetime):
        # timestamps of different time zones compare by instant
        return source.time_unit == target.time_unit
    return source == target and isinstance(source, (String, Date))


def _is_pattern(name: str) -> bool:
    """Whether `col(name)` selects columns by a pattern rather than by name."""
    return name == "*" or (name.startswith("^") and name.endswith("$"))


def _merge_values(
    rows: LazyFrame,
    columns: list[tuple[str, Expr]],
    table: pyiceberg.table.Table,
    target: Schema,
    name: str,
    action: str,
    *,
    keep: bool,
) -> LazyFrame:
    """The rows of a `MERGE` action, with its values cast to the target as for `INSERT`.

    A column the action does not write keeps its value with `keep`, else is NULL.
    """
    from polars.datatypes import Null
    from polars.exceptions import InvalidOperationError, SchemaError
    from polars.functions import col, lit, nth

    required = {f.name for f in table.schema().fields if f.required}
    written = dict(columns)
    sources = rows.select(
        [e.alias(f"v{i}") for i, e in enumerate(written.values())]
    ).collect_schema()
    names = rows.collect_schema().names()
    rounded, casts = [], []
    for i, (column, dtype) in enumerate(target.items()):
        if column not in written:
            if keep:
                # by position: a column name such as "*" is a pattern to `col`
                rounded.append(nth(names.index(column)).alias(column))
            elif column in required:
                msg = (
                    f"column '{column}' of table '{name}' is NOT NULL and has no value "
                    f"in {action}"
                )
                raise InvalidOperationError(msg)
            else:
                rounded.append(lit(None, dtype=dtype).alias(column))
            casts.append(nth(i))
            continue
        source = sources[f"v{list(written).index(column)}"]
        if column in required and source == Null:
            msg = f"column '{column}' of table '{name}' is NOT NULL ({action})"
            raise InvalidOperationError(msg)
        if (expr := _rounded(written[column], source, dtype)) is None:
            msg = (
                f"column '{column}' of table '{name}' has type {dtype}, but {action} "
                f"gives {source}; convert it with CAST"
            )
            raise SchemaError(msg)
        rounded.append(expr.alias(column))
        # by position: a column name such as "*" is a pattern to `col`
        casts.append(nth(i).cast(dtype, strict=True))
    # keeps the height of `rows` when every value is a literal
    anchor = col(_MERGE_ACTION).alias(_unused_name("__polars_merge_rows", target))
    # cast in a step of its own, so that a value that does not fit is reported by column
    return rows.select([*rounded, anchor]).select(casts)


def _merge_inserted_rows(
    inserts: LazyFrame,
    pairs: LazyFrame,
    not_matched: _MergeClauses,
    table: pyiceberg.table.Table,
    target: Schema,
    name: str,
) -> LazyFrame:
    """The rows a `MERGE` inserts: per unmatched source row, its clause's values."""
    from polars.functions import col, concat

    unmatched = inserts.join(
        pairs.select(_MERGE_SOURCE_ROW).unique(), on=_MERGE_SOURCE_ROW, how="anti"
    )
    parts = []
    for k, (kind, number, columns) in enumerate(not_matched):
        if kind != "insert":
            continue
        rows = unmatched.filter(col(_MERGE_ACTION) == k)
        action = f"the INSERT of WHEN clause {number}"
        parts.append(
            _merge_values(rows, columns, table, target, name, action, keep=False)
        )
    if not parts:
        return LazyFrame(schema=target)
    return concat(parts)


def _merge_rewritten_rows(
    files: LazyFrame,
    plan_of: Callable[[LazyFrame, LazyFrame], _MergePlan],
    source: LazyFrame,
    table: pyiceberg.table.Table,
    target: Schema,
    name: str,
) -> LazyFrame:
    """Every row of `files`, with the `MERGE`'s updates and deletes applied."""
    from polars.functions import col, concat

    pairs, _, matched, _ = plan_of(files, source)
    position = [_MERGE_FILE, _MERGE_POS]
    modifying = [k for k, (kind, _, _) in enumerate(matched) if kind != "nothing"]
    changed = pairs.filter(col(_MERGE_ACTION).is_in(modifying)).select(position)
    # Build on the changed rows, a subset of the target.
    kept = files.join(changed, on=position, how="anti", build_side="force_right")
    parts = [kept.drop(position)]
    parts.extend(_merge_updated_rows(pairs, matched, table, target, name))
    return concat(parts)


def _merge_updated_rows(
    pairs: LazyFrame,
    matched: _MergeClauses,
    table: pyiceberg.table.Table,
    target: Schema,
    name: str,
) -> list[LazyFrame]:
    """Per `UPDATE` clause of a `MERGE`, the target rows it updates."""
    from polars.functions import col

    parts = []
    for k, (kind, number, columns) in enumerate(matched):
        if kind != "update":
            continue
        rows = pairs.filter(col(_MERGE_ACTION) == k)
        action = f"the UPDATE of WHEN clause {number}"
        parts.append(
            _merge_values(rows, columns, table, target, name, action, keep=True)
        )
    return parts


def _merge_check(
    plan: _MergePlan,
    table: pyiceberg.table.Table,
    target: Schema,
    name: str,
) -> None:
    """Check the values of every action of a `MERGE` planned on empty frames."""
    pairs, inserts, matched, not_matched = plan
    _merge_updated_rows(pairs, matched, table, target, name)
    _merge_inserted_rows(inserts, pairs, not_matched, table, target, name)


def _check_not_null(rows: DataFrame, table: pyiceberg.table.Table, name: str) -> None:
    """Refuse a NULL in a NOT NULL column of the rows a `MERGE` inserts."""
    from polars.exceptions import InvalidOperationError

    for field in table.schema().fields:
        if field.required and rows[field.name].null_count() > 0:
            msg = (
                f"column '{field.name}' of table '{name}' is NOT NULL, but the MERGE "
                "inserts a NULL into it"
            )
            raise InvalidOperationError(msg)


def _updated_rows(
    table: pyiceberg.table.Table,
    target: Schema,
    predicate: Expr,
    values: list[tuple[str, Expr]],
    name: str,
) -> Callable[[LazyFrame], LazyFrame]:
    """The rows of an `UPDATE` from those of the files it replaces.

    The `SET` values' types are checked here, before any file is read.
    """
    from polars.datatypes import Null
    from polars.exceptions import InvalidOperationError, SchemaError
    from polars.functions import col, nth, when

    required = {f.name for f in table.schema().fields if f.required}
    sources = (
        LazyFrame(schema=target)
        .select([value.alias(column) for column, value in values])
        .collect_schema()
    )
    position = {column: i for i, column in enumerate(target)}
    match = _unused_name("__polars_match", target)
    old = [_unused_name(f"__polars_old_{i}", target) for i in range(len(values))]
    new_values, casts, restores = [], [], []
    for (column, value), saved in zip(values, old, strict=True):
        dtype, source = target[column], sources[column]
        if column in required and source == Null:
            msg = f"column '{column}' of table '{name}' is NOT NULL"
            raise InvalidOperationError(msg)
        if (rounded := _rounded(value, source, dtype)) is None:
            msg = (
                f"column '{column}' of table '{name}' has type {dtype}, but the value "
                f"has type {source}; convert it with CAST"
            )
            raise SchemaError(msg)
        # by position: a column name such as "*" is a pattern to `col`
        i = position[column]
        new_values.append(when(col(match)).then(rounded).alias(column))
        casts.append(nth(i).cast(dtype, strict=True))
        restores.append(
            when(col(match)).then(nth(i)).otherwise(col(saved)).alias(column)
        )
    saves = [nth(position[c]).alias(o) for (c, _), o in zip(values, old, strict=True)]

    def rows(lf: LazyFrame) -> LazyFrame:
        # values of the original row; casts per column, of the updated rows only
        return (
            lf.with_columns(predicate.alias(match), *saves)
            .with_columns(new_values)
            .with_columns(casts)
            .with_columns(restores)
            .drop(match, *old)
        )

    return rows


def _unused_name(name: str, schema: Any) -> str:
    """`name`, prefixed with `_` until no column of `schema` has it."""
    while name in schema:
        name = f"_{name}"
    return name


def _create_catalog_namespace(
    catalog: pyiceberg.catalog.Catalog, ddl: dict[str, Any]
) -> str:
    """Create the catalog namespace of a `CREATE SCHEMA`, returning the response."""
    from pyiceberg.exceptions import NamespaceAlreadyExistsError

    namespace: tuple[str, ...] = tuple(ddl["namespace"])
    name, namespace_name = ddl["name"], _display_name(namespace)
    response = f"CREATE SCHEMA {_display_name([ddl['catalog'], *namespace])}"
    try:
        # checked first, as some catalogs may report other errors for an existing one;
        # a catalog that can't tell answers the create instead
        exists = ddl["if_not_exists"] and catalog.namespace_exists(namespace)
    except Exception:
        exists = False
    if exists:
        return response
    try:
        catalog.create_namespace(namespace, ddl["properties"])
    except NamespaceAlreadyExistsError as error:
        if ddl["if_not_exists"]:
            return response
        msg = (
            f"schema '{name}' already exists: namespace '{namespace_name}' of "
            f"catalog '{ddl['catalog']}' could not be created"
        )
        raise NamespaceAlreadyExistsError(msg) from error
    except Exception as error:
        error.add_note(
            f"schema '{name}' could not be created: namespace '{namespace_name}' of "
            f"catalog '{ddl['catalog']}'"
        )
        raise
    return response


def _list_catalog_tables(
    catalog: pyiceberg.catalog.Catalog, stmt: dict[str, Any]
) -> DataFrame:
    """The names of the tables in the namespace of a `SHOW TABLES IN`, sorted."""
    from polars.datatypes import String

    namespace: tuple[str, ...] = tuple(stmt["namespace"])
    identifiers = _list_namespace(
        catalog.list_tables,
        catalog,
        stmt["catalog"],
        stmt["name"],
        namespace,
        "SHOW TABLES",
    )
    names = _listed_children(identifiers, namespace, "table", stmt["catalog"])
    return DataFrame({"name": sorted(names)}, schema={"name": String})


def _list_catalog_schemas(
    parents: list[tuple[str, pyiceberg.catalog.Catalog, tuple[str, ...]]],
    current: tuple[str, list[str]] | None,
) -> DataFrame:
    """The child namespaces of `parents` for a `SHOW SCHEMAS`, sorted."""
    from polars.datatypes import Boolean, String

    rows = []
    for name, catalog, parent in parents:
        try:
            if parent:
                written = _display_name([name, *parent])
                children = _list_namespace(
                    catalog.list_namespaces,
                    catalog,
                    name,
                    written,
                    parent,
                    "SHOW SCHEMAS",
                )
            else:
                children = catalog.list_namespaces(parent)
            listed = _listed_children(children, parent, "schema", name)
        except Exception as error:
            if len(parents) > 1:
                error.add_note(
                    f"the schemas of catalog '{name}' could not be listed; "
                    "`SHOW SCHEMAS IN <catalog>` lists one catalog"
                )
            raise
        for child in listed:
            full = [*parent, child]
            is_current = current is not None and current == (name, full)
            rows.append((name, child, is_current))
    return DataFrame(
        sorted(rows),
        schema={"database_name": String, "schema_name": String, "current": Boolean},
        orient="row",
    )


def _list_namespace(
    list_children: Callable[[tuple[str, ...]], list[tuple[str, ...]]],
    catalog: pyiceberg.catalog.Catalog,
    catalog_name: str,
    name: str,
    namespace: tuple[str, ...],
    statement: str,
) -> list[tuple[str, ...]]:
    """The listing of `namespace`; an error if it does not exist."""
    # A failed listing never becomes a result: existence only picks the error.
    try:
        listed = list(list_children(namespace))
    except Exception as error:
        exists: bool | None
        try:
            exists = bool(catalog.namespace_exists(namespace))
        except Exception as probe_error:
            exists = None
            error.add_note(
                "whether the namespace exists could not be checked either: "
                f"{type(probe_error).__name__}: {probe_error}"
            )
        if exists is None:
            raise
        if not exists:
            raise _missing_namespace(catalog_name, name, namespace) from error
        error.add_note(
            f"catalog '{catalog_name}' has namespace "
            f"'{_display_name(namespace)}', but could not list it"
        )
        raise
    if not listed:
        if not catalog.namespace_exists(namespace):
            raise _missing_namespace(catalog_name, name, namespace)
        _check_dotted_parts(catalog, catalog_name, namespace, statement)
    return listed


def _missing_namespace(
    catalog_name: str, name: str, namespace: tuple[str, ...]
) -> Exception:
    """The error for a listed namespace that does not exist."""
    from pyiceberg.exceptions import NoSuchNamespaceError

    msg = (
        f"schema '{name}' does not exist: catalog '{catalog_name}' has no namespace "
        f"'{_display_name(namespace)}'; catalog identifiers are case-sensitive"
    )
    return NoSuchNamespaceError(msg)


def _check_dotted_parts(
    catalog: pyiceberg.catalog.Catalog,
    catalog_name: str,
    namespace: tuple[str, ...],
    statement: str,
) -> None:
    """An error if a part of `namespace` holds a dot and the split form exists too."""
    split = tuple(part for written in namespace for part in written.split("."))
    # A catalog refuses a namespace with an empty or blank part.
    if split == namespace or not all(part.strip() for part in split):
        return
    display = _display_name(namespace)
    try:
        ambiguous = catalog.namespace_exists(split)
    except Exception as error:
        error.add_note(
            f"checking namespace '{'.'.join(split)}' of catalog '{catalog_name}', as "
            f"namespace '{display}' holds a dot inside a part and lists empty"
        )
        raise
    if ambiguous:
        msg = (
            f"namespace '{display}' of catalog '{catalog_name}' is ambiguous: the "
            f"catalog also has '{'.'.join(split)}', and may not keep a dot inside a "
            f"part; write `{statement} IN {_sql_name([catalog_name, *split])}`"
        )
        raise SQLInterfaceError(msg)


def _listed_children(
    identifiers: Sequence[Sequence[str]],
    parent: tuple[str, ...],
    kind: str,
    catalog_name: str,
) -> list[str]:
    """The names in a listing of `parent`, each checked to be directly in it."""
    names = []
    for identifier in identifiers:
        parts = tuple(identifier)
        if len(parts) != len(parent) + 1 or parts[:-1] != parent:
            where = f"namespace '{_display_name(parent)}'" if parent else "its root"
            # A table's parts before its name are its namespace as the catalog has it.
            if (
                parent
                and len(parts) > 1
                and (kind == "table" or len(parts) == len(parent) + 1)
            ):
                statement = "SHOW TABLES" if kind == "table" else "SHOW SCHEMAS"
                spelled = _sql_name([catalog_name, *parts[:-1]])
                hint = f"write `{statement} IN {spelled}` for the catalog's spelling"
            else:
                hint = "the catalog's `list_namespaces` lists it as the catalog has it"
            msg = (
                f"catalog '{catalog_name}' listed {kind} {_display_name(parts)!r}, "
                f"which is not directly in {where}; {hint}"
            )
            raise SQLInterfaceError(msg)
        names.append(parts[-1])
    return names


def _drop_catalog_namespace(
    catalog: pyiceberg.catalog.Catalog, ddl: dict[str, Any]
) -> str:
    """Drop the catalog namespace of a `DROP SCHEMA`, returning the response."""
    from pyiceberg.exceptions import NamespaceNotEmptyError, NoSuchNamespaceError

    namespace: tuple[str, ...] = tuple(ddl["namespace"])
    name, namespace_name = ddl["name"], _display_name(namespace)
    response = f"DROP SCHEMA {_display_name([ddl['catalog'], *namespace])}"
    missing = (
        f"schema '{name}' does not exist: namespace '{namespace_name}' of catalog "
        f"'{ddl['catalog']}' could not be dropped"
    )
    # some catalogs drop a namespace together with its tables, so it is never dropped
    # without listing them
    try:
        tables = catalog.list_tables(namespace)
    except Exception as error:
        if not _namespace_exists(catalog, namespace):
            if ddl["if_exists"]:
                return response
            msg = f"{missing} ({error}); catalog identifiers are case-sensitive"
            raise NoSuchNamespaceError(msg) from error
        error.add_note(
            f"schema '{name}' was not dropped: its tables could not be listed"
        )
        raise
    # some catalogs drop nothing for a namespace with child namespaces; a listing that
    # fails (PyIceberg's REST client encodes some names twice) is left to the drop
    try:
        children = catalog.list_namespaces(namespace)
    except Exception:
        children = []
    contents = [f"tables {_listed(tables)}"] if tables else []
    if children:
        contents.append(f"child schemas {_listed(children)}")
    if contents:
        msg = (
            f"schema '{name}' is not empty: it has {' and '.join(contents)}; drop them "
            "first (`CASCADE` is not supported)"
        )
        raise NamespaceNotEmptyError(msg)
    try:
        catalog.drop_namespace(namespace)
    except NamespaceNotEmptyError as error:
        msg = (
            f"schema '{name}' is not empty: drop its tables and child schemas first "
            f"(`CASCADE` is not supported) ({error})"
        )
        raise NamespaceNotEmptyError(msg) from error
    except Exception as error:
        # not every catalog raises NoSuchNamespaceError for a missing namespace
        if isinstance(error, NoSuchNamespaceError) or not _namespace_exists(
            catalog, namespace
        ):
            if ddl["if_exists"]:
                return response
            msg = f"{missing} ({error}); catalog identifiers are case-sensitive"
            raise NoSuchNamespaceError(msg) from error
        error.add_note(
            f"schema '{name}' could not be dropped: namespace '{namespace_name}' of "
            f"catalog '{ddl['catalog']}'"
        )
        raise
    return response


def _alter_catalog_table(
    catalog: pyiceberg.catalog.Catalog, ddl: dict[str, Any]
) -> str:
    """Change the catalog table of an `ALTER TABLE`, returning the response."""
    from pyiceberg.exceptions import NoSuchNamespaceError, NoSuchTableError
    from pyiceberg.table.update import AssertDefaultSortOrderId, AssertDefaultSpecId

    from polars.exceptions import (
        ColumnNotFoundError,
        DuplicateError,
        InvalidOperationError,
    )
    from polars.io.iceberg._sink import _create_table_schema
    from polars.schema import Schema

    identifier: tuple[str, ...] = tuple(ddl["identifier"])
    name, op = ddl["name"], ddl["operation"]
    response = f"ALTER TABLE {_display_name([ddl['catalog'], *identifier])}"
    missing = (
        f"table '{name}' does not exist: catalog table "
        f"'{_display_name(identifier)}' could not be altered"
    )
    # checked first, as not every catalog reports a missing table as one on load
    if not _table_exists(catalog, identifier):
        if ddl["if_exists"]:
            return response
        msg = f"{missing}; catalog identifiers are case-sensitive"
        raise NoSuchTableError(msg)
    try:
        table = catalog.load_table(identifier)
    except (NoSuchTableError, NoSuchNamespaceError) as error:
        if ddl["if_exists"]:
            return response
        msg = f"{missing} ({error}); catalog identifiers are case-sensitive"
        raise NoSuchTableError(msg) from error

    kind, column = op["op"], op.get("column")
    if kind in ("set_ref", "drop_ref"):
        from polars.io.iceberg._refs import change_ref

        change_ref(
            table,
            op,
            name,
            note=(
                f"table '{name}' could not be altered: catalog table "
                f"'{_display_name(identifier)}' of catalog '{ddl['catalog']}'"
            ),
        )
        return response
    if kind in ("set_partitioning", "set_sort_order"):
        from polars.io.iceberg._partition_evolution import (
            commit_spec_change,
            spec_change,
        )
        from polars.io.iceberg._sort_order import (
            commit_sort_order_change,
            sort_order_change,
        )

        metadata = table.metadata
        fields = [tuple(f) for f in op["fields"]]
        change: Any
        commit: Callable[..., None]
        if kind == "set_partitioning":
            change, commit = spec_change(metadata, fields, name), commit_spec_change
        else:
            change = sort_order_change(metadata, fields, name)
            commit = commit_sort_order_change
        if change is None:
            return response
        try:
            commit(table, metadata, change)
        except Exception as error:
            error.add_note(
                f"table '{name}' could not be altered: catalog table "
                f"'{_display_name(identifier)}' of catalog '{ddl['catalog']}'"
            )
            raise
        return response
    # top-level columns only: PyIceberg takes a dotted name for a nested field
    columns = {field.name: field for field in table.schema().fields}
    # the names older data files are read by, which a new name must not take over
    aliases = {
        alias: field.field_id
        for field in table.name_mapping() or []
        for alias in field.names
    }

    def check_free(new: str, field_id: int | None = None) -> None:
        if new in columns:
            msg = f"column '{new}' already exists in table '{name}'"
            raise DuplicateError(msg)
        # free if unmapped, or a name of the renamed field itself
        if new in aliases and (field_id is None or aliases[new] != field_id):
            msg = (
                f"column name '{new}' is in use by table '{name}': its name mapping "
                "reads older data files with it"
            )
            raise DuplicateError(msg)

    if kind == "add_column":
        if column in columns and op["if_not_exists"]:
            return response
        check_free(column)
    elif kind != "set_properties" and column not in columns:
        if kind == "drop_column" and op["if_exists"]:
            return response
        msg = f"column '{column}' not found in table '{name}'; column names are case-sensitive"
        raise ColumnNotFoundError(msg)
    if kind == "rename_column":
        check_free(op["new_name"], columns[column].field_id)
    if kind == "drop_column":
        _check_not_partition_source(table, columns[column], name)
        _check_not_sort_source(table, columns[column], name)
    if kind == "drop_column" and len(columns) == 1:
        msg = f"column '{column}' is the only column of table '{name}'"
        raise InvalidOperationError(msg)
    if kind == "drop_not_null" and column in table.schema().identifier_field_names():
        msg = f"column '{column}' of table '{name}' is an identifier field, which stays NOT NULL"
        raise InvalidOperationError(msg)
    field_type: Any = None
    if "dtype" in op:
        schema, _ = _create_table_schema(
            Schema({column: op["dtype"]}), context="ALTER TABLE", with_data=False
        )
        field_type = schema.fields[0].field_type
    if kind == "set_data_type":
        current = columns[column].field_type
        if _same_iceberg_type(current, field_type):
            return response
        # PyIceberg 0.12 also takes changes Iceberg doesn't allow, such as a new scale
        if not _iceberg_promotes(current, field_type):
            msg = (
                f"column '{column}' of table '{name}' cannot change from {current} to "
                f"{field_type}: Iceberg only widens int to long, float to double and "
                "a decimal's precision"
            )
            raise InvalidOperationError(msg)

    try:
        if kind == "set_properties":
            table.transaction().set_properties(op["properties"]).commit_transaction()
        else:
            tx = table.transaction()
            update = tx.update_schema()
            path = (column,)
            if kind == "add_column":
                update.add_column(path, field_type)
            elif kind == "drop_column":
                update.delete_column(path)
            elif kind == "rename_column":
                update.rename_column(path, op["new_name"])
            elif kind == "set_data_type":
                update.update_column(path, field_type=field_type)
            else:
                update.update_column(path, required=False)
            update.commit()
            if kind == "drop_column":
                # the checks above read the partitioning and the sort order
                metadata = table.metadata
                requirements = (
                    AssertDefaultSpecId(default_spec_id=metadata.default_spec_id),  # type: ignore[call-arg]
                    AssertDefaultSortOrderId(
                        default_sort_order_id=metadata.default_sort_order_id  # type: ignore[call-arg]
                    ),
                )
                tx._stage((), requirements)
            tx.commit_transaction()
    except Exception as error:
        error.add_note(
            f"table '{name}' could not be altered: catalog table "
            f"'{_display_name(identifier)}' of catalog '{ddl['catalog']}'"
        )
        raise
    return response


def _check_not_partition_source(
    table: pyiceberg.table.Table, column: Any, name: str
) -> None:
    """Raise if a partition spec of `table`, also an older one, uses `column`."""
    from pyiceberg.schema import Schema

    from polars.exceptions import InvalidOperationError

    # a struct column also takes its nested fields with it
    ids = set(Schema(column).field_ids)
    for spec in table.metadata.partition_specs:
        for field in spec.fields:
            if field.source_id in ids:
                # PyIceberg cannot write manifests of a spec whose source column is gone
                msg = (
                    f"column '{column.name}' of table '{name}' cannot be dropped: "
                    f"partition spec {spec.spec_id} partitions by it (field "
                    f"'{field.name}', {field.transform}), and Iceberg writes through "
                    "PyIceberg fail once a partition spec's column is gone"
                )
                raise InvalidOperationError(msg)


def _check_not_sort_source(
    table: pyiceberg.table.Table, column: Any, name: str
) -> None:
    """Raise if the default sort order of `table` uses `column`; older ones may."""
    from pyiceberg.schema import Schema

    from polars.exceptions import InvalidOperationError

    # a struct column also takes its nested fields with it
    ids = set(Schema(column).field_ids)
    order = table.sort_order()
    if any(field.source_id in ids for field in order.fields):
        msg = (
            f"column '{column.name}' of table '{name}' cannot be dropped: sort order "
            f"{order.order_id} sorts by it; change the sort order first, e.g. with "
            "`ALTER TABLE ... RESET SORTED BY`"
        )
        raise InvalidOperationError(msg)


def _create_catalog_table(
    catalog: pyiceberg.catalog.Catalog,
    ddl: dict[str, Any],
    query_frame: Callable[..., LazyFrame],
    storage_options: StorageOptionsDict | None,
) -> str:
    """
    Create the catalog table of a `CREATE TABLE`, returning the response.

    `query_frame(table)` plans the statement's query, reading `table` (the table to
    replace) as loaded.
    """
    from pyiceberg.exceptions import (
        CommitStateUnknownException,
        NoSuchNamespaceError,
        NoSuchTableError,
        TableAlreadyExistsError,
    )

    from polars.io.iceberg._sink import _create_table_schema
    from polars.io.iceberg._utils import _cast_columns
    from polars.schema import Schema

    identifier: tuple[str, ...] = tuple(ddl["identifier"])
    name, table_name = ddl["name"], _display_name(identifier)
    response = f"CREATE TABLE {_display_name([ddl['catalog'], *identifier])}"
    if ddl["or_replace"]:
        try:
            table = catalog.load_table(identifier)
        except NoSuchTableError:
            pass
        else:
            _replace_catalog_table(table, ddl, query_frame, storage_options)
            return response
    # a query is planned, but not run, when the table exists
    lf = None if ddl["query"] is None else query_frame()
    schema, casts = _create_table_schema(
        Schema(ddl["schema"]) if lf is None else lf.collect_schema(),
        required=ddl["required"],
        context="CREATE TABLE",
        with_data=lf is not None,
    )
    spec = _create_partition_spec(schema, ddl["partition_by"], name)
    # checked first, as some catalogs report other errors before an existing table
    if catalog.table_exists(identifier):
        if ddl["if_not_exists"]:
            return response
        if ddl["or_replace"]:
            raise TableAlreadyExistsError(_created_meanwhile_message(name, table_name))
        msg = (
            f"table '{name}' already exists: catalog table '{table_name}' "
            "could not be created"
        )
        raise TableAlreadyExistsError(msg)
    namespace = identifier[:-1]
    if lf is not None and casts:
        lf = _cast_columns(lf, casts)
    created = None
    try:
        if lf is None:
            catalog.create_table(
                identifier,
                schema=schema,
                location=ddl["location"],
                partition_spec=spec,
                properties=ddl["properties"],
            )
        else:
            created = _create_filled_table(
                catalog, identifier, schema, spec, lf, ddl, storage_options
            )
    except Exception as error:
        if _created_meanwhile(catalog, identifier, error):
            if ddl["if_not_exists"]:
                return response
            if ddl["or_replace"]:
                msg = _created_meanwhile_message(name, table_name)
                raise TableAlreadyExistsError(msg) from error
            msg = (
                f"table '{name}' already exists: catalog table '{table_name}' "
                f"could not be created ({error})"
            )
            raise TableAlreadyExistsError(msg) from error
        if isinstance(error, CommitStateUnknownException):
            error.add_note(
                f"table '{name}' may not have been created: catalog table '{table_name}'"
            )
            raise
        prefix = f"table '{name}' could not be created"
        # not every catalog raises NoSuchNamespaceError for a missing namespace
        if isinstance(error, NoSuchNamespaceError) or not _namespace_exists(
            catalog, namespace
        ):
            msg = (
                f"{prefix}: namespace '{_display_name(namespace)}' does not exist in "
                f"catalog '{ddl['catalog']}' ({error}); catalog identifiers are "
                "case-sensitive"
            )
            raise NoSuchNamespaceError(msg) from error
        error.add_note(f"{prefix}: catalog table '{table_name}'")
        raise
    if created is not None:
        assert lf is not None
        # outside the create's error handling: the table exists, it is ours
        _fill_created_table(catalog, identifier, created, lf, storage_options, name)
    return response


def _created_meanwhile_message(name: str, table_name: str) -> str:
    return (
        f"table '{name}' was created by another writer meanwhile: catalog table "
        f"'{table_name}'; run the statement again to replace it"
    )


def _replace_catalog_table(
    table: pyiceberg.table.Table,
    ddl: dict[str, Any],
    query_frame: Callable[..., LazyFrame],
    storage_options: StorageOptionsDict | None,
) -> None:
    """
    Replace `table` by the table of a `CREATE OR REPLACE TABLE`, in one commit.

    The table keeps its uuid, history and other branches; `main` gets the new table's
    snapshot. A failed query or commit leaves the table unchanged, and deletes the
    written files.
    """
    from pyiceberg.exceptions import (
        CommitFailedException,
        CommitStateUnknownException,
    )

    from polars.io.iceberg._replace import replace_changes
    from polars.io.iceberg._sink import (
        IcebergSinkState,
        _create_table_schema,
        _rejected,
        _replace_table_transaction,
        _ReplaceTable,
        raise_replace_refused,
    )
    from polars.io.iceberg._utils import _cast_columns
    from polars.schema import Schema

    name = ddl["name"]
    unchanged = (
        f"table '{name}' was not replaced: catalog table "
        f"'{_display_name(ddl['identifier'])}'"
    )
    # the query reads the table as loaded: a commit meanwhile fails the replace
    lf = None if ddl["query"] is None else query_frame(table)
    schema, casts = _create_table_schema(
        Schema(ddl["schema"]) if lf is None else lf.collect_schema(),
        required=ddl["required"],
        context="CREATE TABLE",
        with_data=lf is not None,
    )
    updates, requirements = replace_changes(
        table.metadata,
        schema,
        ddl["partition_by"],
        ddl["properties"],
        ddl["location"],
        name,
    )
    replace = _ReplaceTable(table, updates, requirements)
    if lf is None:
        try:
            try:
                _replace_table_transaction(table, replace).commit_transaction()
            except CommitFailedException as error:
                raise_replace_refused(table, error)
        except Exception as error:
            if not _rejected(error):
                msg = f"table '{name}' may have been replaced: catalog table "
                error.add_note(f"{msg}'{_display_name(ddl['identifier'])}'")
                raise
            error.add_note(unchanged)
            raise
        return
    if casts:
        lf = _cast_columns(lf, casts)
    state = IcebergSinkState.new_replace(replace, storage_options=storage_options)
    try:
        state.attach_sink(lf).collect()
    except CommitStateUnknownException as error:
        location, _ = state.written_files_dir()
        error.add_note(
            f"the replace may have landed; data files kept under '{location}'"
        )
        raise
    except Exception as error:
        if (remaining := state.remove_written_files()) is not None:
            error.add_note(f"data files may remain under '{remaining}'")
        error.add_note(unchanged)
        raise


def _create_partition_spec(
    schema: pyiceberg.schema.Schema,
    partition_by: list[tuple[list[str], str]],
    name: str,
) -> pyiceberg.partitioning.PartitionSpec:
    """The partition spec of the new table `name`, checked against its `schema`."""
    from pyiceberg.partitioning import (
        PARTITION_FIELD_ID_START,
        PartitionField,
        PartitionSpec,
    )
    from pyiceberg.schema import index_by_name
    from pyiceberg.transforms import parse_transform

    from polars.io.iceberg._partition_evolution import (
        partition_field_name,
        partition_source,
    )

    names = index_by_name(schema)
    fields: list[PartitionField] = []
    for path, transform_name in partition_by:
        transform = parse_transform(transform_name)
        source = partition_source(schema, path, transform, name)
        field_name = partition_field_name(".".join(path), transform)
        # PyIceberg checks the name against nested fields too (`s.f_day`)
        if names.get(field_name, source.field_id) != source.field_id:
            msg = (
                f"partition field '{field_name}' of table '{name}' would have the "
                "name of a column"
            )
            raise SQLInterfaceError(msg)
        # PyIceberg's create does not check partition names for duplicates
        if any(field.name == field_name for field in fields):
            msg = f"duplicate partition field name '{field_name}' in table '{name}'"
            raise SQLInterfaceError(msg)
        fields.append(
            PartitionField(
                source_id=source.field_id,
                field_id=PARTITION_FIELD_ID_START + len(fields),
                transform=transform,
                name=field_name,
            )
        )
    return PartitionSpec(*fields)


def _create_filled_table(
    catalog: pyiceberg.catalog.Catalog,
    identifier: tuple[str, ...],
    schema: pyiceberg.schema.Schema,
    spec: pyiceberg.partitioning.PartitionSpec,
    lf: LazyFrame,
    ddl: dict[str, Any],
    storage_options: StorageOptionsDict | None,
) -> pyiceberg.table.Table | None:
    """Create a catalog table holding the rows of `lf`, in one commit.

    A failed query or commit leaves no table, and its data files are deleted. If the
    catalog does not stage creates, the table is created empty and returned, to be
    filled by the caller.
    """
    from pyiceberg.exceptions import (
        BadRequestError,
        CommitStateUnknownException,
        NoSuchNamespaceError,
    )

    from polars.io.iceberg._sink import IcebergSinkState

    # a staged create does not check the namespace on every catalog
    if not _namespace_exists(catalog, identifier[:-1]):
        msg = f"Namespace does not exist: {identifier[:-1]}"
        raise NoSuchNamespaceError(msg)
    try:
        transaction = catalog.create_table_transaction(
            identifier,
            schema=schema,
            location=ddl["location"],
            partition_spec=spec,
            properties=ddl["properties"],
        )
    # some REST catalogs reject staged creates (400, or 501 per the spec)
    except (BadRequestError, NotImplementedError):
        return catalog.create_table(
            identifier,
            schema=schema,
            location=ddl["location"],
            partition_spec=spec,
            properties=ddl["properties"],
        )
    state = IcebergSinkState.new_create(transaction, storage_options=storage_options)
    try:
        state.attach_sink(lf).collect()
    except CommitStateUnknownException as error:
        location, _ = state.written_files_dir()
        error.add_note(
            f"the create may have landed; data files kept under '{location}'"
        )
        raise
    except Exception as error:
        if (remaining := state.remove_written_files()) is not None:
            error.add_note(f"data files may remain under '{remaining}'")
        raise
    return None


def _fill_created_table(
    catalog: pyiceberg.catalog.Catalog,
    identifier: tuple[str, ...],
    table: pyiceberg.table.Table,
    lf: LazyFrame,
    storage_options: StorageOptionsDict | None,
    name: str,
) -> None:
    """
    Append the rows of `lf` to the new, empty `table`, dropping it on failure.

    A commit of another writer meanwhile fails the append, and keeps the table.
    """
    from pyiceberg.exceptions import CommitStateUnknownException

    from polars.io.iceberg._delete import _write_rows, _WriteBase

    table_name = _display_name(identifier)
    created_location = table.metadata_location
    base = _WriteBase.of(table, "main")
    try:
        _write_rows(base, lf, "append", storage_options, require_empty_table=True)
    except CommitStateUnknownException as error:
        error.add_note(
            f"table '{name}' was created, its rows may be missing: catalog table "
            f"'{table_name}'"
        )
        raise
    except Exception as error:
        if _drop_if_unchanged(catalog, identifier, created_location):
            error.add_note(
                f"table '{name}' could not be created: catalog table '{table_name}'"
            )
        else:
            error.add_note(
                f"table '{name}' could not be filled: catalog table '{table_name}' "
                "was left in the catalog"
            )
        raise


def _insert_catalog_table(
    catalog: pyiceberg.catalog.Catalog,
    stmt: dict[str, Any],
    query_frame: Callable[[tuple[list[str], pyiceberg.table.Table]], LazyFrame],
    storage_options: StorageOptionsDict | None,
    ref: _CatalogRef | None = None,
) -> str:
    """Write the rows of an `INSERT` to its table or `ref`, returning the response."""
    from pyiceberg.exceptions import CommitStateUnknownException

    from polars.datatypes import Null
    from polars.exceptions import (
        ColumnNotFoundError,
        DuplicateError,
        InvalidOperationError,
        SchemaError,
    )
    from polars.functions import lit, nth
    from polars.io.iceberg._delete import _write_rows
    from polars.io.iceberg.functions import scan_iceberg

    name = stmt["name"]
    statement = "INSERT OVERWRITE" if stmt["overwrite"] else "INSERT INTO"
    missing = (
        f"table '{name}' does not exist: catalog table "
        f"'{_display_name(stmt['identifier'])}' could not be written"
    )
    base, identifier = _write_base(catalog, stmt, ref, missing)
    table, table_name = base.table, _display_name(identifier)
    response = (
        f"{statement} {_display_name([stmt['catalog'], *identifier])}{_on_branch(base)}"
    )

    # Reads of the table see the state the write is based on.
    lf = query_frame(([stmt["catalog"], *identifier], table))
    source = lf.collect_schema()
    target = scan_iceberg(table).collect_schema()
    required = {f.name for f in table.schema().fields if f.required}
    static = _partition_values(table, target, stmt["partition"], name)
    columns = stmt["columns"] or [c for c in target if c not in static]
    if static and not columns:
        # A query without columns has no rows in Polars, so its rows are unknown.
        msg = (
            f"every column of table '{name}' has a `PARTITION` value, so the query "
            "gives no columns; write the rows with DELETE and INSERT INTO instead"
        )
        raise InvalidOperationError(msg)
    for i, column in enumerate(columns):
        if column not in target:
            msg = f"column '{column}' not found in table '{name}'; column names are case-sensitive"
            raise ColumnNotFoundError(msg)
        if column in columns[:i]:
            msg = f"column '{column}' is listed more than once in {statement}"
            raise DuplicateError(msg)
    if len(source) != len(columns):
        msg = (
            f"{statement} writes {len(columns)} columns of table '{name}', but the "
            f"query gives {len(source)}"
        )
        raise SQLInterfaceError(msg)
    if omitted := [
        c for c in target if c in required and c not in columns and c not in static
    ]:
        msg = f"column '{omitted[0]}' of table '{name}' is NOT NULL and has no value"
        raise InvalidOperationError(msg)
    if stmt["overwrite"] == "dynamic" and stmt["columns"]:
        from pyiceberg.transforms import VoidTransform

        # A filled NULL would pick the partition that is replaced.
        schema = table.schema()
        sources = [
            schema.fields[schema.accessor_for_field(f.source_id).position].name
            for f in table.spec().fields
            if not isinstance(f.transform, VoidTransform)
        ]
        if omitted := [c for c in sources if c not in columns]:
            msg = (
                f"column '{omitted[0]}' of table '{name}' is a partition source and "
                "has no value; a dynamic INSERT OVERWRITE needs it, write NULL if meant"
            )
            raise InvalidOperationError(msg)
    # by position: a column name such as "*" is a pattern to `col`
    values = {
        c: (i, dtype)
        for i, (c, dtype) in enumerate(zip(columns, source.values(), strict=True))
    }
    rounded, exprs = [], []
    for column, dtype in target.items():
        if column in static:
            exprs.append(lit(static[column], dtype=dtype).alias(column))
            continue
        if column not in values:
            exprs.append(lit(None, dtype=dtype).alias(column))
            continue
        position, source_dtype = values[column]
        if column in required and source_dtype == Null:
            msg = f"column '{column}' of table '{name}' is NOT NULL"
            raise InvalidOperationError(msg)
        if (expr := _rounded(nth(position), source_dtype, dtype)) is None:
            msg = (
                f"column '{column}' of table '{name}' has type {dtype}, but the query "
                f"gives {source_dtype}; convert it with CAST"
            )
            raise SchemaError(msg)
        rounded.append(expr.alias(column))
        exprs.append(nth(len(rounded) - 1).cast(dtype, strict=True))
    # cast in a step of its own, so that a value that does not fit is reported by column
    rows = lf.select(rounded)
    overwrite_filter = None
    if static and stmt["overwrite"] == "static":
        from pyiceberg.expressions import And, EqualTo, IsNull, Reference

        # Exact values, as a catalog filter: it also covers decimal columns.
        terms: list[pyiceberg.expressions.BooleanExpression] = [
            IsNull(Reference(c))  # type: ignore[call-arg]
            if v is None
            else EqualTo(Reference(c), v)  # type: ignore[call-arg]
            for c, v in static.items()
        ]
        overwrite_filter = terms[0] if len(terms) == 1 else And(*terms)
    try:
        _write_rows(
            base,
            rows.select(exprs),
            "overwrite" if stmt["overwrite"] else "append",
            storage_options,
            overwrite_filter=overwrite_filter,
            partition_overwrite=("dynamic" if stmt["overwrite"] == "dynamic" else None),
        )
    except CommitStateUnknownException as error:
        error.add_note(
            f"rows of table '{name}' may have been written by {statement} (commit "
            f"state unknown): catalog table '{table_name}' of catalog "
            f"'{stmt['catalog']}'"
        )
        raise
    except Exception as error:
        error.add_note(
            f"table '{name}' could not be written by {statement}: catalog table "
            f"'{table_name}' of catalog '{stmt['catalog']}'"
        )
        raise
    return response


_ISO_TIMESTAMP = re.compile(
    r"(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?"
    r"(Z|[+-]\d{2}(?::?\d{2})?)?)?"
)
_ISO_TIME = re.compile(r"(\d{2}):(\d{2})(?::(\d{2})(?:\.(\d{1,9}))?)?")
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def _partition_values(
    table: pyiceberg.table.Table,
    target: Schema,
    entries: list[tuple[str, str | None, str | None]],
    name: str,
) -> dict[str, Any]:
    """The values of the entries of `PARTITION (...)` that have one, by column.

    A column must be the source of an identity field of the table's partition spec. A
    value must be exactly a value of the column's type: nothing is rounded or truncated.
    """
    from pyiceberg.transforms import IdentityTransform

    from polars.datatypes import Datetime, Float32, Float64
    from polars.exceptions import ColumnNotFoundError, InvalidOperationError

    schema = table.schema()
    sources = {
        f.source_id
        for f in table.spec().fields
        if isinstance(f.transform, IdentityTransform)
    }
    identity = {f.name for f in schema.fields if f.field_id in sources}
    required = {f.name for f in schema.fields if f.required}
    values: dict[str, Any] = {}
    for column, kind, text in entries:
        if column not in target:
            msg = f"column '{column}' not found in table '{name}'; column names are case-sensitive"
            if same := [c for c in target if c.lower() == column.lower()]:
                msg += f" (did you mean '{same[0]}'?)"
            raise ColumnNotFoundError(msg)
        dtype = target[column]
        if column not in identity:
            msg = (
                f"column '{column}' of table '{name}' is not the column of an "
                "identity partition field; `PARTITION` takes only those"
            )
            raise InvalidOperationError(msg)
        if dtype in (Float32, Float64) or (
            isinstance(dtype, Datetime) and dtype.time_unit == "ns"
        ):
            msg = f"`PARTITION` does not support column '{column}' of type {dtype}"
            raise InvalidOperationError(msg)
        if kind is None:
            continue
        if kind == "null":
            if column in required:
                msg = f"column '{column}' of table '{name}' is NOT NULL"
                raise InvalidOperationError(msg)
            values[column] = None
            continue
        assert text is not None
        values[column] = _partition_value(kind, text, dtype, column)
    return values


def _partition_value(kind: str, text: str, dtype: PolarsDataType, column: str) -> Any:
    """The value of `column` that a `PARTITION` literal gives, exactly, or an error."""
    from datetime import UTC, datetime, time, timedelta, timezone
    from decimal import Context, InvalidOperation
    from decimal import Decimal as PyDecimal

    from polars.datatypes import (
        Boolean,
        Date,
        Datetime,
        Decimal,
        Int32,
        Int64,
        String,
        Time,
    )
    from polars.exceptions import InvalidOperationError

    def refuse(reason: str) -> NoReturn:
        if kind == "number":
            literal = text
        elif kind == "string":
            literal = f"'{text}'"
        elif kind == "boolean":
            literal = text.upper()
        else:
            literal = f"{kind.upper()} '{text}'"
        msg = f"`PARTITION ({column} = {literal})`: {reason}"
        raise InvalidOperationError(msg)

    if dtype in (Int32, Int64) or isinstance(dtype, Decimal):
        if kind not in ("number", "string") or not _NUMBER.fullmatch(text):
            refuse(f"not a number of type {dtype}")
        # A context of its own: the caller's traps and precision do not apply.
        context = Context(prec=80, traps=[InvalidOperation])
        try:
            number = PyDecimal(text, context=context)
        except InvalidOperation:
            refuse(f"out of the range of {dtype}")
        if dtype in (Int32, Int64):
            bits = 32 if dtype == Int32 else 64
            if number != number.to_integral_value(context=context):
                refuse(f"not an integer, and {dtype} takes integers")
            if not -(2 ** (bits - 1)) <= number < 2 ** (bits - 1):
                refuse(f"out of the range of {dtype}")
            return int(number)
        assert isinstance(dtype, Decimal)
        scale = dtype.scale
        try:
            unit = PyDecimal(1).scaleb(-scale, context=context)
            exact = number.quantize(unit, context=context)
        except InvalidOperation:
            refuse(f"out of the range of {dtype}")
        if exact != number:
            refuse(f"has more than {scale} decimals, which {dtype} would round")
        if len(exact.as_tuple().digits) > (dtype.precision or 38):
            refuse(f"out of the range of {dtype}")
        return exact
    if dtype == String:
        if kind != "string":
            refuse("not a string; write it in quotes")
        return text
    if dtype == Boolean:
        if kind != "boolean":
            refuse("not a boolean; write TRUE or FALSE")
        return text == "true"
    if dtype == Time:
        if kind not in ("string", "time"):
            refuse(f"not a value of type {dtype}")
        if not (match := _ISO_TIME.fullmatch(text)):
            refuse("not an ISO time of day")
        hour, minute, second, fraction = match.groups()
        fraction = fraction or ""
        if fraction[6:].strip("0"):
            refuse("finer than microseconds, which the column would round")
        try:
            return time(
                int(hour),
                int(minute),
                int(second or 0),
                int(fraction[:6].ljust(6, "0")),
            )
        except ValueError:
            refuse("not a valid time of day")
    if dtype != Date and not (isinstance(dtype, Datetime) and dtype.time_unit != "ns"):
        refuse(f"`PARTITION` does not support a column of type {dtype}")
    if kind not in ("string", "date", "timestamp", "timestamptz"):
        refuse(f"not a value of type {dtype}")
    if not (match := _ISO_TIMESTAMP.fullmatch(text)):
        refuse("not an ISO date or timestamp, with a UTC offset such as +02:00 if any")
    day, hour, minute, second, fraction, offset = match.groups()
    if kind == "date" and hour is not None:
        refuse("a date has no time of day")
    fraction = fraction or ""
    if fraction[6:].strip("0"):
        refuse("finer than microseconds, which the column would round")
    try:
        value = datetime.fromisoformat(
            f"{day} {hour or '00'}:{minute or '00'}:{second or '00'}"
            f".{fraction[:6].ljust(6, '0')}"
        )
    except ValueError:
        refuse("not a valid date or timestamp")
    if offset is not None and kind == "timestamp":
        refuse(f"a UTC offset needs TIMESTAMPTZ '{text}'")
    if dtype == Date:
        if kind == "timestamptz" or offset is not None:
            refuse("a timestamp with a time zone is not a date")
        if value.time() != datetime.min.time():
            refuse("a timestamp is a date only at midnight")
        return value.date()
    assert isinstance(dtype, Datetime)
    if dtype.time_zone is None:
        if offset is not None or kind == "timestamptz":
            refuse(
                f"column '{column}' has no time zone; write TIMESTAMP '<timestamp>' "
                "without a UTC offset"
            )
        return value
    if offset is None:
        refuse(
            f"column '{column}' has a time zone; give the UTC offset, as in "
            f"TIMESTAMPTZ '{text}{'' if hour else ' 00:00:00'}+00:00'"
        )
    delta = timedelta()
    if offset != "Z":
        digits = offset[1:].replace(":", "")
        hours, minutes = int(digits[:2]), int(digits[2:] or 0)
        if hours > 23 or minutes > 59:
            refuse("not a valid UTC offset")
        delta = timedelta(hours=hours, minutes=minutes)
        delta = -delta if offset[0] == "-" else delta
    try:
        return value.replace(tzinfo=timezone(delta)).astimezone(UTC)
    except OverflowError:
        refuse("out of the range of timestamps")


def _rounded(expr: Expr, source: PolarsDataType, target: PolarsDataType) -> Expr | None:
    """`expr`, ready to be cast from `source` to the column type `target`, if of a kind.

    Numbers convert among themselves, with a fractional value rounded into an integer
    (half away from zero for decimals, half to even for floats); dates and timestamps
    among themselves; nested types element-wise. A value that does not fit is an error.
    """
    from decimal import Decimal as PyDecimal

    from polars.datatypes import Decimal, Int128
    from polars.functions import lit, when

    if not _assignable(source, target, top=True):
        return None
    if target.is_integer() and isinstance(source, Decimal):
        # half away from zero, by the fraction: `round` keeps the scale, which may leave
        # no room for the integer
        whole = expr.cast(Int128, strict=True)
        fraction = expr - whole
        half = lit(PyDecimal("0.5"))
        adjust = when(fraction >= half).then(1).when(fraction <= -half).then(-1)
        return whole + adjust.otherwise(0)
    if target.is_integer() and source.is_float():
        return expr.round(0)
    return expr


def _assignable(
    source: PolarsDataType, target: PolarsDataType, *, top: bool = False
) -> bool:
    """Whether INSERT converts values of type `source` into a `target` column."""
    from polars.datatypes import (
        Array,
        Categorical,
        Date,
        Datetime,
        Enum,
        Float32,
        Float64,
        List,
        Map,
        Null,
        String,
        Struct,
        UInt128,
    )

    if source in (target, Null):
        return True
    # a value too large for a float would become infinite, unchecked
    if target == Float32 and source in (Float64, UInt128):
        return False
    if source.is_numeric() and target.is_numeric():
        # rounded only at the top level: nested fractions need an explicit CAST
        return top or not (target.is_integer() and not source.is_integer())
    if isinstance(source, (Categorical, Enum)):
        return target == String
    if isinstance(source, (Date, Datetime)) and isinstance(target, (Date, Datetime)):
        return True
    if isinstance(source, (List, Array)) and isinstance(target, List):
        return _assignable(source.inner, target.inner)
    # a map's keys keep their type, except for the time zone
    if isinstance(source, Map) and isinstance(target, Map):
        return _equal_but_time_zones(source.key, target.key) and _assignable(
            source.value, target.value
        )
    if isinstance(source, Struct) and isinstance(target, Struct):
        return [f.name for f in source.fields] == [
            f.name for f in target.fields
        ] and all(
            _assignable(a.dtype, b.dtype)
            for a, b in zip(source.fields, target.fields, strict=True)
        )
    return False


def _equal_but_time_zones(source: PolarsDataType, target: PolarsDataType) -> bool:
    """Whether the types differ at most in the time zones of their timestamps."""
    from polars.datatypes import Array, Datetime, List, Map, Struct

    if isinstance(source, Datetime) and isinstance(target, Datetime):
        return source.time_unit == target.time_unit
    if isinstance(source, List) and isinstance(target, List):
        return _equal_but_time_zones(source.inner, target.inner)
    if isinstance(source, Array) and isinstance(target, Array):
        return source.size == target.size and _equal_but_time_zones(
            source.inner, target.inner
        )
    if isinstance(source, Map) and isinstance(target, Map):
        return _equal_but_time_zones(source.key, target.key) and _equal_but_time_zones(
            source.value, target.value
        )
    if isinstance(source, Struct) and isinstance(target, Struct):
        return len(source.fields) == len(target.fields) and all(
            a.name == b.name and _equal_but_time_zones(a.dtype, b.dtype)
            for a, b in zip(source.fields, target.fields, strict=True)
        )
    return source == target


def _drop_if_unchanged(
    catalog: pyiceberg.catalog.Catalog,
    identifier: tuple[str, ...],
    metadata_location: str,
) -> bool:
    """Drop a table only if no other writer changed it since `metadata_location`.

    A drop refused as a bad request (400) is retried as a purge. Iceberg has no
    conditional drop: a write landing just before the drop is lost.
    """
    from pyiceberg.exceptions import BadRequestError, NoSuchTableError

    def unchanged() -> bool:
        current = catalog.load_table(identifier)
        return (
            current.metadata_location == metadata_location
            and current.current_snapshot() is None
        )

    try:
        if not unchanged():
            return False
        try:
            catalog.drop_table(identifier)
        except BadRequestError:
            # a catalog that drops only with a purge refuses a plain drop
            if not unchanged():
                return False
            catalog.purge_table(identifier)
    except NoSuchTableError:
        return True
    except Exception:
        return False
    return True


def _created_meanwhile(
    catalog: pyiceberg.catalog.Catalog,
    identifier: tuple[str, ...],
    error: Exception,
) -> bool:
    """Whether a create failed because another writer created the table."""
    from pyiceberg.exceptions import CommitFailedException, TableAlreadyExistsError

    if isinstance(error, TableAlreadyExistsError):
        return True
    if not isinstance(error, CommitFailedException):
        return False
    try:
        return bool(catalog.table_exists(identifier))
    except Exception:
        return False


def _namespace_exists(
    catalog: pyiceberg.catalog.Catalog, namespace: Sequence[str]
) -> bool:
    """Whether the catalog has `namespace`; `True` if that can't be checked."""
    try:
        return bool(catalog.namespace_exists(tuple(namespace)))
    except Exception:
        return True


def _table_exists(
    catalog: pyiceberg.catalog.Catalog, identifier: Sequence[str]
) -> bool:
    """Whether the catalog has table `identifier`; `True` if that can't be checked."""
    try:
        return bool(catalog.table_exists(tuple(identifier)))
    except Exception:
        return True


def _same_iceberg_type(a: Any, b: Any) -> bool:
    """Whether two Iceberg types are equal, ignoring field ids and nullability."""
    from pyiceberg.types import ListType, MapType, StructType

    if isinstance(a, StructType) and isinstance(b, StructType):
        return len(a.fields) == len(b.fields) and all(
            fa.name == fb.name and _same_iceberg_type(fa.field_type, fb.field_type)
            for fa, fb in zip(a.fields, b.fields, strict=True)
        )
    if isinstance(a, ListType) and isinstance(b, ListType):
        return _same_iceberg_type(a.element_type, b.element_type)
    if isinstance(a, MapType) and isinstance(b, MapType):
        return _same_iceberg_type(a.key_type, b.key_type) and _same_iceberg_type(
            a.value_type, b.value_type
        )
    return bool(a == b)


def _iceberg_promotes(current: Any, target: Any) -> bool:
    """Whether Iceberg's schema evolution changes type `current` to `target`."""
    from pyiceberg.types import (
        DecimalType,
        DoubleType,
        FloatType,
        IntegerType,
        LongType,
    )

    if isinstance(current, IntegerType):
        return isinstance(target, LongType)
    if isinstance(current, FloatType):
        return isinstance(target, DoubleType)
    return (
        isinstance(current, DecimalType)
        and isinstance(target, DecimalType)
        and target.scale == current.scale
        and target.precision > current.precision
    )


def _display_name(parts: Sequence[str]) -> str:
    """A table name for messages, with parts containing dots quoted."""
    return ".".join(f'"{part}"' if "." in part else part for part in parts)


def _sql_name(parts: Sequence[str]) -> str:
    """A name as SQL writes it, each part quoted unless a plain lowercase identifier."""
    # Keep in step with `sql_name` in crates/polars-sql/src/show.rs.
    return ".".join(
        part
        if re.fullmatch(r"[a-z_][a-z0-9_]*", part) and part not in _PARENT_TYPES
        else '"' + part.replace('"', '""') + '"'
        for part in parts
    )


# Words the parser takes as a parent type right after `SHOW ... IN`.
_PARENT_TYPES = {"account", "database", "schema", "table", "view"}


def _listed(identifiers: Sequence[tuple[str, ...]], limit: int = 3) -> str:
    """The first `limit` identifiers (sorted) for messages, quoted."""
    names = [repr(_display_name(name)) for name in sorted(identifiers)[:limit]]
    return ", ".join(names) + (", ..." if len(identifiers) > limit else "")


def _namespace_parts(namespace: str | Sequence[str] | None) -> list[str] | None:
    """The parts of a namespace given as a dotted string or a sequence of parts."""
    if namespace is None:
        return None
    parts = namespace.split(".") if isinstance(namespace, str) else list(namespace)
    if not parts or not all(parts):
        msg = f"invalid `default_namespace`: {namespace!r}"
        raise ValueError(msg)
    return parts
