from __future__ import annotations

import contextlib
import copy
import json
import os
import threading
import uuid
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias

import polars._reexport as pl
from polars._dependencies import hashlib
from polars._dependencies import pyarrow as pa
from polars._utils.logging import eprint, verbose, verbose_print_sensitive
from polars._utils.various import qualified_type_name
from polars._utils.wrap import wrap_ldf
from polars.datatypes import Int64, UInt32
from polars.exceptions import ComputeError
from polars.io.iceberg._cache import (
    describe_metadata_file_cache,
    get_metadata_file_cache,
    load_static_table,
)
from polars.io.iceberg._catalog_resolver import catalog_from, rest_address
from polars.io.iceberg._planning import (
    _server_side_planning,
    group_equality_deletes,
    manifest_loader,
    plan_files,
    refuse_double_partition_values,
)
from polars.io.iceberg._planning import key_fields as equality_key_fields
from polars.io.iceberg._plugin import (
    _IO_IMPL,
    _MIN_PLUGIN_VERSION,
    _TESTING_FAIL_ENV_VAR,
    PLANNER_ENV_VAR,
    PLUGIN_PACKAGE_NAME,
    LoadedRefusal,
    _data_location,
    _native_storage_options,
    load_catalog_table,
    local_without_dot_dot,
    log_settings,
    open_table,
    plugin_planner_required,
    plugin_plans_schema_ids,
    plugin_scan,
    table_storage,
    use_plugin_planner,
    why_pyiceberg_loads,
)
from polars.io.iceberg._utils import (
    IcebergStatisticsLoader,
    IdentityTransformedPartitionValuesBuilder,
    _new_pyiceberg_scan,
    _normalize_windows_iceberg_file_uri,
    extract_field_initial_default,
    filter_for_pyiceberg_reader,
    filter_for_required_is_null,
    filter_for_scan_schema,
    filter_for_truncate_overflow,
    filter_with_nan_ordering,
    filter_without_fields,
    name_mapping_by_field_id,
    reused_name_fields,
    try_convert_pyarrow_predicate,
)
from polars.io.scan_options.cast_options import ScanCastOptions
from polars.meta.index_type import get_index_type

if TYPE_CHECKING:
    from collections.abc import Iterator
    from uuid import UUID

    import pyiceberg.catalog
    import pyiceberg.schema
    import pyiceberg.table
    import pyiceberg.typedef
    from pyiceberg.table import FileScanTask
    from pyiceberg.table.snapshots import Snapshot

    from polars import Schema
    from polars._plr import PyIcebergCatalogTable, PyIcebergTable
    from polars._typing import RowLineageColumns, StorageOptionsDict
    from polars.io.cloud._utils import NoPickleOption
    from polars.io.cloud.credential_provider._builder import (
        CredentialProviderBuilder,
    )
    from polars.io.iceberg._time_travel import TableVersion
    from polars.lazyframe.frame import LazyFrame

_TABLE_READS: dict[int, set[UUID]] = {}


@contextmanager
def table_reads() -> Iterator[set[UUID]]:
    """The uuids of the Iceberg tables that queries read meanwhile, on any thread."""
    reads: set[UUID] = set()
    _TABLE_READS[id(reads)] = reads
    try:
        yield reads
    finally:
        del _TABLE_READS[id(reads)]


def _record_read(table_uuid: UUID) -> None:
    for reads in list(_TABLE_READS.values()):
        reads.add(table_uuid)


def _record_native_read(table_uuid: str) -> None:
    """As `_record_read`, called from Rust for a table of an attached catalog."""
    if _TABLE_READS:
        _record_read(uuid.UUID(table_uuid))


# Iceberg v3 row lineage columns, with their reserved field IDs.
ROW_ID = "_row_id"
LAST_UPDATED_SEQUENCE_NUMBER = "_last_updated_sequence_number"
_ROW_LINEAGE_FIELDS = ((ROW_ID, 2147483540), (LAST_UPDATED_SEQUENCE_NUMBER, 2147483539))


class IcebergTableSerializer(ABC):
    @staticmethod
    @abstractmethod
    def serialize_table(table: pyiceberg.table.Table) -> SerializedTableState: ...


class IcebergScanTableSerializer(IcebergTableSerializer):
    @staticmethod
    def serialize_table(table: pyiceberg.table.Table) -> SerializedTableState:
        return table.metadata_location


@dataclass(kw_only=True)
class IcebergCatalogTableDescriptor:
    table_identifier: str | pyiceberg.typedef.Identifier
    # Either the catalog properties or the unresolved catalog_name
    catalog_config: IcebergCatalogConfig | str
    # Used for table loads when set; `catalog_config` is the fallback after
    # unpickling, and for descriptors pickled without this field.
    catalog_: NoPickleOption[pyiceberg.catalog.Catalog] | None = None
    # The table's name in SQL, for the error when it does not exist.
    display_name: str | None = None

    def catalog(self) -> pyiceberg.catalog.Catalog:
        """The catalog, constructed from `catalog_config` unless held already."""
        from polars.io.cloud._utils import NoPickleOption

        if self.catalog_ is not None and (catalog := self.catalog_.get()) is not None:
            if verbose():
                eprint("IcebergCatalogTableDescriptor: reuse catalog instance")
            return catalog
        catalog = catalog_from(self.catalog_config)
        # Kept for the next loads, e.g. credential renewals. A catalog name is
        # resolved each time: caching is up to the resolver.
        if not isinstance(self.catalog_config, str):
            self.catalog_ = NoPickleOption(_reusable_catalog(catalog))
        return catalog


# Catalog classes whose instances, and those of their subclasses, can load tables
# from concurrent threads.
_REUSABLE_CATALOG_CLASSES: Final = frozenset(
    (
        "pyiceberg.catalog.glue.GlueCatalog",
        "pyiceberg.catalog.rest.RestCatalog",
        "pyiceberg.catalog.sql.SqlCatalog",
    )
)


def _reusable_catalog(
    catalog: pyiceberg.catalog.Catalog | None,
) -> pyiceberg.catalog.Catalog | None:
    if catalog is None or not any(
        qualified_type_name(cls) in _REUSABLE_CATALOG_CLASSES
        for cls in type(catalog).__mro__
    ):
        return None
    return catalog


SerializedTableState: TypeAlias = str | IcebergCatalogTableDescriptor


def _load_static_table(
    metadata_location: str,
    properties: dict[str, Any],
    metadata_bytes: bytes | None = None,
) -> pyiceberg.table.Table:
    table, stats = load_static_table(
        local_without_dot_dot(metadata_location),
        properties,
        metadata_bytes,
    )

    if verbose():
        eprint(
            "IcebergTableWrap: metadata file cache: "
            f"{stats.describe(get_metadata_file_cache())}"
        )

    return table


_TABLE_CHANGED = (
    "iceberg: the table changed while the query was planned; run the query again"
)


def _with_state(
    tbl: pyiceberg.table.Table, first: PyIcebergCatalogTable
) -> pyiceberg.table.Table:
    """`tbl`, which was loaded later, in the state that `first` has."""
    uuid = first.uuid()
    if uuid is not None and uuid.lower() != str(tbl.metadata.table_uuid):
        raise ComputeError(_TABLE_CHANGED)
    location = first.metadata_location()
    if location is not None and tbl.metadata_location == location:
        return tbl

    from pyiceberg.table.metadata import TableMetadataUtil

    metadata = None
    with contextlib.suppress(Exception):
        metadata = TableMetadataUtil.parse_raw(first.metadata_bytes().decode())
    # Not from the error of the parser, which quotes the metadata.
    if metadata is None:
        msg = "iceberg: PyIceberg cannot read the metadata that the catalog gave"
        raise ComputeError(msg)
    snapshot = metadata.current_snapshot_id
    # Its files may be gone.
    if snapshot not in (None, -1) and tbl.snapshot_by_id(snapshot) is None:
        raise ComputeError(_TABLE_CHANGED)
    # The catalog may use its table elsewhere.
    tbl = copy.copy(tbl)
    tbl.metadata = metadata
    # `None` if the catalog gives none: the plugin then leaves the table to PyIceberg.
    tbl.metadata_location = location  # type: ignore[assignment]
    return tbl


def _load_catalog_table(
    catalog: pyiceberg.catalog.Catalog, descriptor: IcebergCatalogTableDescriptor
) -> pyiceberg.table.Table:
    from pyiceberg.exceptions import NoSuchTableError

    identifier = descriptor.table_identifier
    try:
        return catalog.load_table(identifier)
    except NoSuchTableError as error:
        if descriptor.display_name is None:
            raise
        name = identifier if isinstance(identifier, str) else ".".join(identifier)
        msg = (
            f"relation '{descriptor.display_name}' not found: catalog table '{name}' "
            f"could not be loaded ({error}); catalog identifiers are case-sensitive"
        )
        raise NoSuchTableError(msg) from error


@dataclass(kw_only=True)
class IcebergTableWrap:
    table_: NoPickleOption[pyiceberg.table.Table]
    table_descriptor_: SerializedTableState | None
    serializer: IcebergTableSerializer
    iceberg_storage_properties: StorageOptionsDict | None
    # Scans sharing the wrap resolve concurrently: they load the table once.
    _load_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )
    # Tables the plugin loaded, or why PyIceberg loads them, by version. Not pickled.
    plugin_tables_: dict[
        tuple[int | None, int | None, TableVersion | None],
        PluginTable | NotImplementedError,
    ] = field(default_factory=dict, init=False, repr=False, compare=False)
    # The answer of a catalog with a REST address, for all versions. Not pickled.
    catalog_table_: PyIcebergCatalogTable | None = field(
        default=None, init=False, repr=False, compare=False
    )

    def _plugin_source(self) -> str | PyIcebergCatalogTable:
        """Where the plugin finds the table. Asks a catalog once."""
        descriptor = self.table_descriptor_
        if isinstance(descriptor, str):
            return descriptor
        assert isinstance(descriptor, IcebergCatalogTableDescriptor)
        assert isinstance(descriptor.catalog_config, str)
        if self.catalog_table_ is None:
            name = descriptor.catalog_config
            self.catalog_table_ = load_catalog_table(
                name, rest_address(name), descriptor.table_identifier
            )
        return self.catalog_table_

    def plugin_storage(self) -> dict[str, Any]:
        """Storage arguments for a table that the plugin loaded."""
        return table_storage(self._plugin_source(), self.iceberg_storage_properties)

    def plugin_can_load(self) -> bool:
        """Whether the table is one that the plugin can load. No I/O."""
        descriptor = self.table_descriptor_
        properties = self.iceberg_storage_properties or {}
        if isinstance(descriptor, str):
            return descriptor.endswith(".metadata.json") and not properties.get(
                _IO_IMPL
            )
        name = self.catalog_name()
        # Given options replace some of what the catalog gives: left to PyIceberg.
        if name is None or properties:
            return False
        if self.catalog_table_ is not None:
            return True
        return self.table_.get() is None and rest_address(name) is not None

    def plugin_table(
        self,
        snapshot_id: int | None,
        schema_id: int | None,
        version: TableVersion | None = None,
    ) -> PluginTable | None:
        """
        Load the table with the plugin, once. None if PyIceberg has to load it.

        The snapshot is `snapshot_id` read with schema `schema_id`, or that of a `ref`
        or `timestamp` version.
        """
        key = (snapshot_id, schema_id, version)
        with self._load_lock:
            # A loaded PyIceberg table stays in use.
            if key not in self.plugin_tables_ and self.table_.get() is None:
                source = self._plugin_source()
                try:
                    table = open_table(
                        source,
                        snapshot_id=snapshot_id,
                        schema_id=schema_id,
                        version=version,
                        user_storage_options=self.iceberg_storage_properties,
                    )
                    if table is not None:
                        loaded = PluginTable(table)
                        self.plugin_tables_[key] = loaded
                        pinned = (table.snapshot_id(), table.schema_id(), None)
                        self.plugin_tables_.setdefault(pinned, loaded)
                except NotImplementedError as e:
                    self.plugin_tables_[key] = e
                    if verbose():
                        eprint(f"IcebergTableWrap: load the table with PyIceberg: {e}")
            table_ = self.plugin_tables_.get(key)

        if not isinstance(table_, NotImplementedError):
            return table_
        if plugin_planner_required():
            msg = (
                f"{table_}. Set {PLANNER_ENV_VAR}=pyiceberg-load to load the table with "
                "PyIceberg"
            )
            raise NotImplementedError(msg) from table_
        _require_pyiceberg(table_)
        return None

    def get(self) -> pyiceberg.table.Table:
        """Fetch the PyIceberg Table object."""
        with self._load_lock:
            return self._get()

    def table_uuid(self) -> UUID:
        with self._load_lock:
            if self.catalog_table_ is not None and (
                table_uuid := self.catalog_table_.uuid()
            ):
                return uuid.UUID(table_uuid)
            return self._get().metadata.table_uuid

    def _get(self) -> pyiceberg.table.Table:
        if self.table_.get() is None:
            if verbose():
                descriptor = self.table_descriptor_
                from_ = (
                    "catalog table descriptor: "
                    f"{descriptor.table_identifier = }, "
                    + (
                        f"catalog name {descriptor.catalog_config!r}"
                        if isinstance(descriptor.catalog_config, str)
                        else f"{descriptor.catalog_config.class_ = }"
                    )
                    if isinstance(descriptor, IcebergCatalogTableDescriptor)
                    else f"metadata path: {descriptor}"
                )

                eprint(f"IcebergTableWrap: construct table from {from_}")

            assert self.table_descriptor_ is not None

            if isinstance(self.table_descriptor_, IcebergCatalogTableDescriptor):
                table = _load_catalog_table(
                    self.table_descriptor_.catalog(), self.table_descriptor_
                )
                if self.catalog_table_ is not None:
                    table = _with_state(table, self.catalog_table_)
            else:
                # The path can have another file by now.
                metadata_bytes = next(
                    (
                        t.table.metadata_bytes()
                        if isinstance(t, PluginTable)
                        else t.metadata_bytes
                        for t in self.plugin_tables_.values()
                        if isinstance(t, (PluginTable, LoadedRefusal))
                    ),
                    None,
                )
                table = _load_static_table(
                    self.table_descriptor_,
                    self.iceberg_storage_properties or {},
                    metadata_bytes,
                )

            self.table_.set(table)

        return self.table_.get()  # type: ignore[return-value]

    def catalog_name(self) -> str | None:
        """The catalog's name, if the table is loaded from a catalog by name."""
        descriptor = self.table_descriptor_
        if isinstance(descriptor, IcebergCatalogTableDescriptor) and isinstance(
            descriptor.catalog_config, str
        ):
            return descriptor.catalog_config
        return None

    def arrow_schema(self) -> pa.schema:
        """Fetch the arrow schema of the table."""
        from pyiceberg.io.pyarrow import schema_to_pyarrow

        return schema_to_pyarrow(self.get().schema())

    def __getstate__(self) -> dict[str, Any]:
        descriptor = self.table_descriptor_
        by_name = isinstance(descriptor, IcebergCatalogTableDescriptor) and isinstance(
            descriptor.catalog_config, str
        )

        # A catalog name stays a name: the table loaded here is not pinned, so the
        # process that unpickles this loads it through its own resolver.
        if not by_name and (table := self.table_.get()) is not None:
            self.table_descriptor_ = self.serializer.serialize_table(table)

        assert self.table_descriptor_ is not None

        return {
            k: v
            for k, v in self.__dict__.items()
            if k not in ("_load_lock", "plugin_tables_", "catalog_table_")
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__ = {
            **state,
            "_load_lock": threading.Lock(),
            "plugin_tables_": {},
            "catalog_table_": None,
        }


def _check_row_lineage(format_version: int, names: list[str]) -> None:
    if format_version < 3:
        msg = "row_lineage requires an Iceberg v3 or later table"
        raise ValueError(msg)
    if ROW_ID in names or LAST_UPDATED_SEQUENCE_NUMBER in names:
        msg = "Iceberg table column conflicts with a row lineage column"
        raise ValueError(msg)


def _require_pyiceberg(reason: NotImplementedError | str) -> None:
    try:
        import pyiceberg  # noqa: F401
    except ModuleNotFoundError as e:
        msg = (
            f"{reason}. Reading this table requires PyIceberg (`pip install pyiceberg`)"
        )
        raise ModuleNotFoundError(msg) from e


_SCHEMA_CHANGED = (
    "iceberg: the table schema changed after the scan was created; create a new scan"
)


def _same_fields(a: str, b: str) -> bool:
    """Whether two schemas in JSON read the same fields, with the same IDs."""

    # Writers differ in the spaces of a type, and a scan does not use the comments and
    # the defaults of new rows.
    def normalized(type_: Any) -> Any:
        if isinstance(type_, str):
            return type_.replace(" ", "")
        out = {
            k: normalized(v) if k in ("type", "element", "key", "value") else v
            for k, v in type_.items()
            if k not in ("doc", "write-default")
        }
        if "fields" in out:
            out["fields"] = [normalized(field) for field in out["fields"]]
        return out

    if a == b:
        return True
    fields_a, fields_b = json.loads(a)["fields"], json.loads(b)["fields"]
    return [normalized(f) for f in fields_a] == [normalized(f) for f in fields_b]


@dataclass
class PluginTable:
    """A table loaded by the plugin. It never changes."""

    table: PyIcebergTable
    # Of this load, also when a plan is sent to another process.
    version_key: str = field(default_factory=lambda: f"plugin:{uuid.uuid4().hex}")


@dataclass(kw_only=True)
class IcebergCatalogConfig:
    """
    Configuration for constructing a PyIceberg catalog.

    This is useful for constructing queries from a client that may not have
    access to a catalog server.

    .. warning::
        This functionality is considered **unstable**. It may be changed
        at any point without it being considered a breaking change.
    """

    class_: type[pyiceberg.catalog.Catalog]
    name: str
    properties: dict[str, Any]

    @staticmethod
    def from_catalog(catalog: pyiceberg.catalog.Catalog) -> IcebergCatalogConfig:
        """
        Constructs an IcebergCatalogConfig from an instantiated PyIceberg catalog.

        .. warning::
            This functionality is considered **unstable**. It may be changed
            at any point without it being considered a breaking change.
        """
        return IcebergCatalogConfig(
            class_=type(catalog),
            name=catalog.name,
            properties=catalog.properties,
        )

    @staticmethod
    def _from_api_parameter_or_environment_default(
        catalog: pyiceberg.catalog.Catalog | IcebergCatalogConfig | None,
        *,
        fn_name: Literal["scan_iceberg", "sink_iceberg", "register_catalog"],
    ) -> tuple[IcebergCatalogConfig, pyiceberg.catalog.Catalog | None]:
        """Return the catalog config, and the catalog instance when one is known."""
        import pyiceberg.catalog
        from pyiceberg.catalog.noop import NoopCatalog

        import polars._utils.logging
        from polars._utils.logging import eprint

        instance: pyiceberg.catalog.Catalog | None = None

        if isinstance(catalog, IcebergCatalogConfig):
            catalog_config = catalog
        elif isinstance(catalog, pyiceberg.catalog.Catalog):
            catalog_config = IcebergCatalogConfig.from_catalog(catalog)
            instance = catalog
        elif catalog is not None:
            msg = f"unknown type for `catalog` parameter: {type(catalog)}"
            raise TypeError(msg)
        else:
            if polars._utils.logging.verbose():
                eprint(f"{fn_name}(): calling pyiceberg.catalog.load_catalog()")

            try:
                default_catalog = pyiceberg.catalog.load_catalog()

            except Exception as error:
                static_metadata_hint = (
                    (
                        " "
                        "If you intended to pass a static metadata path, "
                        "ensure it is an absolute path."
                    )
                    if fn_name == "scan_iceberg"
                    else ""
                )

                msg = (
                    f"failed to load catalog for {fn_name}() ({error = }). "
                    "Configure the default PyIceberg catalog, or pass "
                    "a catalog via the 'catalog' parameter, or pass a PyIceberg "
                    "table object instead of the name."
                    f"{static_metadata_hint}"
                )
                raise ComputeError(msg) from error

            catalog_config = IcebergCatalogConfig.from_catalog(default_catalog)
            instance = default_catalog

        if catalog_config.class_ == NoopCatalog:
            msg = f"cannot use NoopCatalog with {fn_name}()"
            raise TypeError(msg)

        return catalog_config, instance


@dataclass(kw_only=True)
class IcebergScanResolver:
    """
    Iceberg scan resolver.

    Defers scan resolution to run during IR resolution.
    """

    table: IcebergTableWrap
    snapshot_id: int | None
    from_snapshot_id_exclusive: int | None
    to_snapshot_id_inclusive: int | None
    reader_override: Literal["native", "pyiceberg"] | None
    use_metadata_statistics: bool
    fast_deletion_count: bool
    use_pyiceberg_filter: bool
    row_lineage: bool = False
    # The table schema of the scan's output schema (without `snapshot_id`). Scans are
    # resolved by column name when collected, so they must not see another schema.
    schema_at_creation: pyiceberg.schema.Schema | None = field(
        default=None, init=False, repr=False
    )
    # The same as JSON: if the plugin loaded the table, or in another process.
    plugin_schema: str | None = field(default=None, init=False, repr=False)
    # The files to read, as planned by the caller: each is read in full.
    file_tasks: list[FileScanTask] | None = field(default=None, repr=False)
    # (file id, position) column names: each row's index in `file_tasks` and its
    # physical position in its file, before deletes.
    file_positions: tuple[str, str] | None = field(default=None, repr=False)
    # A SQL time travel version, resolved to `snapshot_id` where the table loads.
    version: TableVersion | None = field(default=None, repr=False)
    # The ID of the schema `version` reads with, pinned with `snapshot_id` (None: the
    # snapshot's).
    read_schema_id: int | None = field(default=None, repr=False)

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # Another process may read a table of a named catalog without PyIceberg.
        schema = self.schema_at_creation
        if schema is not None and self.table.catalog_name() is not None:
            state["schema_at_creation"] = None
            state["plugin_schema"] = schema.model_dump_json()
        return state

    def _pin_version(self) -> None:
        """Resolve `version` once, so that the schema and the scan read one snapshot."""
        if self.version is not None and self.snapshot_id is None:
            from polars.io.iceberg._time_travel import (
                resolve_version,
                version_schema_id,
            )

            tbl = self.table.get()
            # Set first: a set `snapshot_id` marks the version as pinned.
            self.read_schema_id = version_schema_id(tbl, self.version)
            self.snapshot_id = resolve_version(tbl, self.version)

    def _snapshot_schema(
        self, tbl: pyiceberg.table.Table
    ) -> tuple[Snapshot, pyiceberg.schema.Schema]:
        """The snapshot `snapshot_id` and the schema the scan reads it with."""
        assert self.snapshot_id is not None
        snapshot = tbl.snapshot_by_id(self.snapshot_id)

        if snapshot is None:
            msg = f"iceberg snapshot ID not found: {self.snapshot_id}"
            raise ValueError(msg)

        schema_id = (
            snapshot.schema_id if self.read_schema_id is None else self.read_schema_id
        )

        if schema_id is None:
            msg = (
                f"IcebergScanResolver: requested snapshot {self.snapshot_id} "
                "did not contain a schema ID"
            )
            raise ValueError(msg)
        return snapshot, tbl.schemas()[schema_id]

    #
    # PythonDatasetProvider interface functions
    #

    def _plugin_table(self) -> PluginTable | None:
        """The table as loaded by the plugin, or None if PyIceberg loads it."""
        if verbose():
            log_settings()
        version = self.version if self.snapshot_id is None else None
        reads_current = self.snapshot_id is None and version is None
        table = None
        takes_plugin = self.takes_iceberg_filter()
        if takes_plugin and (reason := why_pyiceberg_loads()) is not None:
            _require_pyiceberg(reason)
        elif takes_plugin:
            if version is not None and version[0] == "snapshot":
                assert isinstance(version[1], int)
                table = self.table.plugin_table(version[1], None)
            else:
                table = self.table.plugin_table(
                    self.snapshot_id, self.read_schema_id, version
                )
        if table is not None and version is not None:
            # Pinned, as by `_pin_version`, also if PyIceberg plans.
            self.read_schema_id = table.table.schema_id()
            self.snapshot_id = table.table.snapshot_id()
        if reads_current:
            self._check_plugin_schema(table)
        return table

    def _check_plugin_schema(self, plugin_table: PluginTable | None) -> None:
        """Check that the schema is still the one the scan was created with."""
        if plugin_table is not None:
            schema = plugin_table.table.current_schema()
            if self.plugin_schema is None:
                self.plugin_schema = schema
            elif schema is None or not _same_fields(self.plugin_schema, schema):
                # Of another process, or of another file at the same path.
                raise ComputeError(_SCHEMA_CHANGED)
        elif self.plugin_schema is not None and self.schema_at_creation is None:
            # Checked when PyIceberg has loaded the table.
            from pyiceberg.schema import Schema

            self.schema_at_creation = Schema.model_validate_json(self.plugin_schema)

    def takes_iceberg_filter(self) -> bool:
        """
        Whether the plugin can load the table, and plan this scan of it. No I/O.

        The filter is then also given as an Iceberg expression.
        """
        reader_override = self.reader_override or os.getenv(
            "POLARS_ICEBERG_READER_OVERRIDE"
        )
        return (
            reader_override in (None, "", "native")
            # A branch or a tag by its kind is resolved by PyIceberg.
            and (
                self.version is None
                or self.snapshot_id is not None
                or self.version[0] in ("snapshot", "ref", "timestamp")
            )
            # Set for a `Table` (pickled as its metadata file) and after a refused load.
            and (self.schema_at_creation is None or bool(self.table.plugin_tables_))
            and self.file_tasks is None
            # Last, as it may ask the REST resolver.
            and self.table.plugin_can_load()
        )

    def schema(self) -> pa.Schema | Schema:
        """Fetch the schema of the table."""
        if (plugin_table := self._plugin_table()) is not None:
            pl_schema = pl.Schema(plugin_table.table.schema())
            if self.row_lineage:
                format_version = plugin_table.table.format_version()
                _check_row_lineage(format_version, pl_schema.names())
                for name, _ in _ROW_LINEAGE_FIELDS:
                    pl_schema[name] = Int64()
            return pl_schema

        from pyiceberg.io.pyarrow import schema_to_pyarrow

        self._pin_version()
        if self.snapshot_id is None:
            if self.schema_at_creation is None:
                self.schema_at_creation = self.table.get().schema()

            schema = self.schema_at_creation
        else:
            schema = self._snapshot_schema(self.table.get())[1]
        arrow_schema = schema_to_pyarrow(schema)
        if self.row_lineage:
            _check_row_lineage(
                self.table.get().metadata.format_version, arrow_schema.names
            )
            for name, field_id in _ROW_LINEAGE_FIELDS:
                metadata = {"PARQUET:field_id": str(field_id)}
                arrow_schema = arrow_schema.append(
                    pa.field(name, pa.int64(), metadata=metadata)
                )
        return self._with_file_positions(arrow_schema)

    def _row_lineage_columns(
        self,
        projection: list[str] | None,
        filter_columns: list[str] | None,
        statistics_columns: list[str] | None,
    ) -> tuple[
        RowLineageColumns | None, list[str] | None, list[str] | None, list[str] | None
    ]:
        """
        The lineage columns to read, and the other columns of the request.

        Returns (lineage, projection, filter_columns, statistics_columns).
        """
        if not self.row_lineage:
            return None, projection, filter_columns, statistics_columns
        # The predicate may read a lineage field absent from the final projection.
        needed = set(projection or ()) | set(filter_columns or ())
        requested: RowLineageColumns = {
            "row_id": projection is None or ROW_ID in needed,
            "last_updated_sequence_number": (
                projection is None or LAST_UPDATED_SEQUENCE_NUMBER in needed
            ),
        }
        lineage = (ROW_ID, LAST_UPDATED_SEQUENCE_NUMBER)

        def table_columns(columns: list[str] | None) -> list[str] | None:
            return None if columns is None else [c for c in columns if c not in lineage]

        return (
            requested,
            table_columns(projection),
            table_columns(filter_columns),
            table_columns(statistics_columns),
        )

    def _file_position_names(self) -> tuple[str, str] | None:
        """The (file id, position) names, after checking that the scan can read them."""
        if self.file_positions is None:
            return None
        if self.file_tasks is None:
            msg = "file ids and positions need the files planned by the caller"
            raise ValueError(msg)
        if self.use_metadata_statistics or self.reader_override != "native":
            msg = "file ids and positions need the native reader without statistics"
            raise ValueError(msg)
        return self.file_positions

    def _with_file_positions(self, arrow_schema: pa.Schema) -> pa.Schema:
        """`arrow_schema` with the file id and position columns, if requested."""
        if (names := self._file_position_names()) is None:
            return arrow_schema
        for name in names:
            if name in arrow_schema.names:
                msg = f"iceberg table column '{name}' conflicts with a computed column"
                raise ValueError(msg)
        index = pa.uint32() if get_index_type() == UInt32 else pa.uint64()
        return arrow_schema.append(pa.field(names[0], pa.uint32())).append(
            pa.field(names[1], index)
        )

    def has_tight_statistics(self) -> bool:
        """Whether aggregates may be answered from the statistics. No I/O."""
        reader_override = self.reader_override or os.getenv(
            "POLARS_ICEBERG_READER_OVERRIDE"
        )
        return self.use_metadata_statistics and reader_override != "pyiceberg"

    def to_dataset_scan(
        self,
        *,
        existing_resolved_version_key: str | None = None,
        limit: int | None = None,
        projection: list[str] | None = None,
        filter_columns: list[str] | None = None,
        statistics_columns: list[str] | None = None,
        pyarrow_predicate: str | None = None,
        iceberg_filter: str | None = None,
    ) -> tuple[LazyFrame, str] | None:
        """Construct a LazyFrame scan."""
        # May load the table with PyIceberg, so only if a statement asks for it.
        if _TABLE_READS:
            _record_read(self.table.table_uuid())
        names = self._file_position_names() or ()
        # Computed by the scan, not read from the table.
        if names:
            projection, filter_columns, statistics_columns = (
                None if c is None else [n for n in c if n not in names]
                for c in (projection, filter_columns, statistics_columns)
            )
        if (
            scan_data := self._to_dataset_scan_impl(
                existing_resolved_version_key=existing_resolved_version_key,
                limit=limit,
                projection=projection,
                filter_columns=filter_columns,
                statistics_columns=statistics_columns,
                pyarrow_predicate=pyarrow_predicate,
                iceberg_filter=iceberg_filter,
            )
        ) is None:
            return None

        if names:
            # The native reader is forced, see `_file_position_names`.
            assert isinstance(scan_data, _NativeIcebergScanData)
            scan_data.file_ids = (names[0], list(range(len(scan_data.sources))))
            scan_data.file_row_position = names[1]

        return scan_data.to_lazyframe(), scan_data.snapshot_id_key

    def _to_dataset_scan_impl(
        self,
        *,
        existing_resolved_version_key: str | None = None,
        limit: int | None = None,
        projection: list[str] | None = None,
        filter_columns: list[str] | None = None,
        statistics_columns: list[str] | None = None,
        pyarrow_predicate: str | None = None,
        iceberg_filter: str | None = None,
    ) -> _NativeIcebergScanData | _PyIcebergScanData | _PluginIcebergScanData | None:
        import polars._utils.logging

        verbose = polars._utils.logging.verbose()

        def log_request(
            pyarrow_predicate: str | None, iceberg_table_filter: object
        ) -> None:
            def redacted(value: object) -> str:
                return "Some(<redacted>)" if value is not None else "None"

            eprint(
                "IcebergScanResolver: to_dataset_scan(): "
                f"snapshot ID: {self.snapshot_id}, "
                f"from snapshot ID exclusive: {self.from_snapshot_id_exclusive}, "
                f"to snapshot ID inclusive: {self.to_snapshot_id_inclusive}, "
                f"limit: {limit}, "
                f"projection: {projection}, "
                f"filter_columns: {filter_columns}, "
                f"statistics_columns: {statistics_columns}, "
                f"pyarrow_predicate: {redacted(pyarrow_predicate)}, "
                f"iceberg_table_filter: {redacted(iceberg_table_filter)}, "
                f"self.use_metadata_statistics: {self.use_metadata_statistics}"
            )

        def log_steps(load: str, plan: str, read: str) -> None:
            if verbose:
                eprint(
                    "IcebergScanResolver: to_dataset_scan(): "
                    f"load: {load}, plan: {plan}, read: {read}"
                )

        # Set if the plugin loads the table but can't plan this scan.
        refused_key = ""
        if (plugin_table := self._plugin_table()) is not None:
            version_key = plugin_table.version_key
            refused_key = f":refused:{version_key}"
            # An unchanged scan that was refused is not planned again.
            if plugin_planner_required() or not (
                existing_resolved_version_key or ""
            ).endswith(refused_key):
                reuse = existing_resolved_version_key == version_key
                if verbose:
                    log_request(None, iceberg_filter)
                    step = (
                        f"early return (snapshot_id_key = {version_key!r})"
                        if reuse
                        else "plan with the polars_iceberg plugin, which loaded the table"
                    )
                    eprint(f"IcebergScanResolver: to_dataset_scan(): {step}")
                if reuse:
                    return None
                lineage, projection, filter_columns, statistics_columns = (
                    self._row_lineage_columns(
                        projection, filter_columns, statistics_columns
                    )
                )
                try:
                    plan = plugin_table.table.scan(
                        from_snapshot_id_exclusive=self.from_snapshot_id_exclusive,
                        to_snapshot_id_inclusive=self.to_snapshot_id_inclusive,
                        limit=limit,
                        projection=projection,
                        filter_columns=filter_columns,
                        statistics_columns=statistics_columns,
                        row_filter=(
                            iceberg_filter
                            if self.use_metadata_statistics
                            and self.use_pyiceberg_filter
                            else None
                        ),
                        use_metadata_statistics=self.use_metadata_statistics,
                        fast_deletion_count=self.fast_deletion_count,
                        row_lineage=lineage,
                        testing_fail=os.getenv(_TESTING_FAIL_ENV_VAR) or None,
                        **self.table.plugin_storage(),
                    )
                    log_steps(load="plugin", plan="plugin", read="native")
                    return _PluginIcebergScanData(
                        lf=wrap_ldf(plan), snapshot_id_key=version_key
                    )
                except NotImplementedError as e:
                    if plugin_planner_required():
                        raise
                    _require_pyiceberg(e)
                    if verbose:
                        eprint(
                            "IcebergScanResolver: to_dataset_scan(): "
                            f"plugin planner unsupported, plan with PyIceberg: {e}"
                        )

        from pyiceberg.io.pyarrow import schema_to_pyarrow

        self._pin_version()
        tbl = self.table.get()
        snapshot_id = self.snapshot_id
        is_incremental = (
            self.from_snapshot_id_exclusive is not None
            or self.to_snapshot_id_inclusive is not None
        )
        schema_id = None

        if snapshot_id is not None:
            snapshot, iceberg_schema = self._snapshot_schema(tbl)
            schema_id = iceberg_schema.schema_id
            # A branch is read with the table's schema, newer than its head's.
            newer_schema = schema_id != snapshot.schema_id
            snapshot_id_key = f"{snapshot.snapshot_id}"
            if newer_schema:
                snapshot_id_key += f":schema:{schema_id}"
        else:
            iceberg_schema = tbl.schema()
            schema_id = tbl.metadata.current_schema_id
            newer_schema = False

            if (
                self.schema_at_creation is not None
                and self.schema_at_creation.as_struct() != iceberg_schema.as_struct()
            ):
                msg = (
                    "iceberg: the table schema changed after the scan was created "
                    f"(schema ID {self.schema_at_creation.schema_id} -> {schema_id}); "
                    "create a new scan"
                )
                raise ComputeError(msg)

            # PyIceberg reads `-1` (no current snapshot) as None.
            current_snapshot_id = tbl.metadata.current_snapshot_id
            if current_snapshot_id is not None and tbl.current_snapshot() is None:
                msg = f"iceberg: current snapshot {current_snapshot_id} not found"
                raise ComputeError(msg)
            resolved_end_snapshot_id = (
                self.to_snapshot_id_inclusive
                if self.to_snapshot_id_inclusive is not None
                else current_snapshot_id
            )
            snapshot_id_key = (
                f"incremental:{self.from_snapshot_id_exclusive}:"
                f"{resolved_end_snapshot_id}:schema:{schema_id}"
                if is_incremental
                else f"{current_snapshot_id or ''}"
            )

        # The name mapping is a table property, which can change without a new
        # snapshot. Data files without field IDs are read with it.
        if (
            name_mapping := tbl.metadata.properties.get("schema.name-mapping.default")
        ) is not None:
            digest = hashlib.sha256(name_mapping.encode()).hexdigest()[:16]
            snapshot_id_key += f":name-mapping:{digest}"

        requested, projection, filter_columns, statistics_columns = (
            self._row_lineage_columns(projection, filter_columns, statistics_columns)
        )

        iceberg_table_filter = None
        # Workaround for reused column names (#30689): their statistics are not used.
        untrusted = (
            reused_name_fields(tbl, iceberg_schema)
            if self.use_metadata_statistics
            and (pyarrow_predicate or filter_columns or statistics_columns)
            else None
        )
        if untrusted is not None:
            untrusted_columns = {field.name for field in untrusted[0].fields}
            if filter_columns is not None:
                filter_columns = [
                    c for c in filter_columns if c not in untrusted_columns
                ]
            if statistics_columns is not None:
                statistics_columns = [
                    c for c in statistics_columns if c not in untrusted_columns
                ]
            snapshot_id_key += ":reused-names"
        snapshot_id_key += refused_key

        if (
            pyarrow_predicate is not None
            and self.use_metadata_statistics
            and self.use_pyiceberg_filter
        ):
            iceberg_table_filter = try_convert_pyarrow_predicate(
                pyarrow_predicate, iceberg_schema, require_table_fields=self.row_lineage
            )
            if iceberg_table_filter is not None and untrusted is not None:
                iceberg_table_filter = filter_without_fields(
                    iceberg_table_filter, iceberg_schema, untrusted[0]
                )

        if verbose:
            log_request(pyarrow_predicate, iceberg_table_filter)

        verbose_print_sensitive(
            lambda: (
                f"IcebergScanResolver: to_dataset_scan(): {pyarrow_predicate = }, {iceberg_table_filter = }"
            )
        )

        if verbose:
            eprint(
                "IcebergScanResolver: to_dataset_scan(): "
                f"tbl.metadata.current_snapshot_id: {tbl.metadata.current_snapshot_id}"
            )

        if (
            existing_resolved_version_key is not None
            and existing_resolved_version_key == snapshot_id_key
        ):
            if verbose:
                eprint(
                    "IcebergScanResolver: to_dataset_scan(): early return "
                    f"({snapshot_id_key = })"
                )

            return None

        if verbose and untrusted is not None:
            schema, reason = untrusted
            eprint(
                "IcebergScanResolver: to_dataset_scan(): not using the file statistics "
                f"of columns {[field.name for field in schema.fields]}, more files may "
                f"be read: {reason}"
            )

        # Take from parameter first then envvar
        reader_override = self.reader_override or os.getenv(
            "POLARS_ICEBERG_READER_OVERRIDE"
        )

        if reader_override and reader_override not in ["native", "pyiceberg"]:
            msg = (
                "iceberg: unknown value for reader_override: "
                f"'{reader_override}', expected one of ('native', 'pyiceberg')"
            )
            raise ValueError(msg)

        plugin_error: Exception | None = None
        # checked first: `use_plugin_planner` warns when the plugin is missing
        if (
            self.file_tasks is None
            and not refused_key
            and reader_override != "pyiceberg"
            and use_plugin_planner()
        ):
            if verbose:
                eprint(
                    "IcebergScanResolver: to_dataset_scan(): "
                    "plan with the polars_iceberg plugin"
                )

            plugin_snapshot_id = self.snapshot_id
            # A branch is read with the table's schema (`iceberg.v2`).
            plugin_schema_id = schema_id if newer_schema else None
            if (
                newer_schema
                and self.snapshot_id == tbl.metadata.current_snapshot_id
                and schema_id == tbl.metadata.current_schema_id
                and not plugin_plans_schema_ids()
            ):
                # `iceberg.v1` plans a branch at the current snapshot as the current
                # state. If the file changes after the scan was created, this reads it.
                plugin_snapshot_id = plugin_schema_id = None
            try:
                lf = plugin_scan(
                    tbl,
                    snapshot_id=plugin_snapshot_id,
                    schema_id=plugin_schema_id,
                    row_lineage=requested,
                    from_snapshot_id_exclusive=self.from_snapshot_id_exclusive,
                    to_snapshot_id_inclusive=self.to_snapshot_id_inclusive,
                    projection=projection,
                    filter_columns=filter_columns,
                    statistics_columns=statistics_columns,
                    iceberg_table_filter=iceberg_table_filter,
                    limit=limit,
                    use_metadata_statistics=self.use_metadata_statistics,
                    fast_deletion_count=self.fast_deletion_count,
                    user_storage_options=self.table.iceberg_storage_properties,
                    catalog_name=self.table.catalog_name(),
                )
            except NotImplementedError as e:
                # A table feature the plugin does not support (e.g. equality deletes),
                # which PyIceberg can plan.
                if plugin_planner_required():
                    raise
                plugin_error = e

                if verbose:
                    eprint(
                        "IcebergScanResolver: to_dataset_scan(): "
                        f"plugin planner unsupported, plan with PyIceberg: {e}"
                    )
            except FileNotFoundError as e:
                # The plugin reads the metadata file, which may have been removed
                # (`write.metadata.previous-versions-max`) since `tbl` was loaded;
                # PyIceberg plans from the loaded metadata.
                if plugin_planner_required() or _metadata_file_exists(tbl):
                    raise
                plugin_error = e

                if verbose:
                    eprint(
                        "IcebergScanResolver: to_dataset_scan(): "
                        f"metadata file not found, plan with PyIceberg: {e}"
                    )
            else:
                log_steps(load="pyiceberg", plan="plugin", read="native")
                return _PluginIcebergScanData(lf=lf, snapshot_id_key=snapshot_id_key)

        if self.row_lineage:
            # TODO: Support row lineage on the PyIceberg planner with PyIceberg 0.13.0,
            # which reads first row IDs (apache/iceberg-python#3972).
            version = _MIN_PLUGIN_VERSION["polars.io_plugin.iceberg.v2"]
            msg = (
                "Iceberg row lineage is not supported by the PyIceberg planner and "
                f"requires the {PLUGIN_PACKAGE_NAME} plugin (`pip install --upgrade "
                f"'{PLUGIN_PACKAGE_NAME}>={version}'`)"
            )
            if plugin_error is not None:
                msg = f"{msg}. The plugin refused this scan: {plugin_error}"
            raise NotImplementedError(msg) from plugin_error

        if iceberg_table_filter is not None and schema_id != (
            tbl.metadata.current_schema_id
        ):
            iceberg_table_filter = filter_for_scan_schema(
                iceberg_table_filter, iceberg_schema, tbl.schema()
            )

        if iceberg_table_filter is not None:
            iceberg_table_filter = filter_for_truncate_overflow(
                iceberg_table_filter, tbl
            )

        if iceberg_table_filter is not None:
            iceberg_table_filter = filter_for_required_is_null(
                iceberg_table_filter, tbl.schema()
            )

        fallback_reason = (
            "forced reader_override='pyiceberg'"
            if reader_override == "pyiceberg"
            else None
        )

        selected_fields = ("*",) if projection is None else tuple(projection)

        projected_iceberg_schema = (
            iceberg_schema
            if selected_fields == ("*",)
            else iceberg_schema.select(*selected_fields)
        )

        initial_defaults = {
            x: value
            for x in projected_iceberg_schema.field_ids
            if (
                value := extract_field_initial_default(
                    projected_iceberg_schema.find_field(x)
                )
            )
            is not None
        }

        sources = []
        source_sizes = []
        missing_field_defaults = IdentityTransformedPartitionValuesBuilder(
            tbl,
            projected_iceberg_schema,
        )
        # Statistics of columns that are not filtered on are best effort.
        best_effort_statistics_columns = [
            c for c in statistics_columns or [] if c not in (filter_columns or [])
        ]
        statistics_loader: IcebergStatisticsLoader | None = (
            IcebergStatisticsLoader(
                tbl,
                iceberg_schema.select(
                    *(filter_columns or []), *best_effort_statistics_columns
                ),
                best_effort_columns=best_effort_statistics_columns,
            )
            if self.use_metadata_statistics
            and (filter_columns is not None or best_effort_statistics_columns)
            else None
        )
        position_delete_files: dict[int, list[tuple[str, bool]]] = {}
        # By source: (data file path, [(delete file path, shared)]).
        position_deletes: dict[int, tuple[str, list[tuple[str, bool]]]] = {}
        deletion_vectors: dict[int, str] = {}
        # Per group: delete file -> data sequence number, and the key fields.
        groups: list[Any] = []
        keys_by_ids: dict[tuple[int, ...], list[Any]] = {}
        equality_group_files: list[dict[str, int]] = []
        equality_group_keys: list[list[Any]] = []
        # Source index -> (data sequence number, group indices).
        equality_files: dict[int, tuple[int, list[int]]] = {}
        # Deleted row counts of the deletion vectors of each Puffin file, by data file.
        puffin_deletion_vectors: dict[str, dict[str, int] | None] = {}
        total_physical_rows: int = 0
        total_deleted_rows: int = 0
        record_counts_known = True
        total_position_delete_files = 0
        total_deletion_vectors = 0
        # The FileIO of the scan that plans the files.
        data_io = tbl.io

        snapshot_scan = _new_pyiceberg_scan(
            tbl,
            snapshot_id=snapshot_id,
            from_snapshot_id_exclusive=self.from_snapshot_id_exclusive,
            to_snapshot_id_inclusive=self.to_snapshot_id_inclusive,
        )
        # A server plans its newest state, unless the request names a snapshot.
        is_empty = False
        if (
            self.table.catalog_table_ is not None
            and snapshot_id is None
            and not is_incremental
            and _server_side_planning(snapshot_scan)
        ):
            snapshot_id = tbl.metadata.current_snapshot_id
            is_empty = snapshot_id is None
            # Still read with the schema of the table.
            newer_schema = True
        # The guard and the planning share one read of the manifest list.
        load_manifests = manifest_loader(snapshot_scan)

        if self.use_metadata_statistics:
            refuse_double_partition_values(
                snapshot_scan,
                iceberg_schema,
                [*(filter_columns or []), *(statistics_columns or [])],
                load_manifests,
            )

        if reader_override != "pyiceberg" and not fallback_reason:
            from pyiceberg.manifest import DataFileContent, FileFormat

            if verbose:
                eprint("IcebergScanResolver: to_dataset_scan(): begin path expansion")

            start_time = perf_counter()

            scan = _new_pyiceberg_scan(
                tbl,
                snapshot_id=snapshot_id,
                from_snapshot_id_exclusive=self.from_snapshot_id_exclusive,
                to_snapshot_id_inclusive=self.to_snapshot_id_inclusive,
                limit=limit,
                selected_fields=selected_fields,
            )

            planned = scan
            if self.file_tasks is not None:
                file_infos = self.file_tasks
            elif is_empty:
                file_infos = []
            elif iceberg_table_filter is not None:
                try:
                    planned = scan.filter(
                        filter_with_nan_ordering(iceberg_table_filter, iceberg_schema)
                    )
                    file_infos = plan_files(planned, load_manifests)
                except TypeError as e:
                    planned = scan
                    # PyIceberg's residual evaluator compares null partition values
                    # (e.g. `x > 1` under an `Or`), and fails. The filter is only
                    # used for pruning, Polars applies the predicate itself.
                    if verbose:
                        eprint(
                            "IcebergScanResolver: to_dataset_scan(): "
                            f"PyIceberg failed to plan with the filter, plan without: {e}"
                        )
                    file_infos = plan_files(scan, load_manifests)
            else:
                file_infos = plan_files(scan, load_manifests)
            # Server-side planning can swap in the plan's credentials.
            data_io = planned.io

            # Equality delete groups: one per (equality field IDs, scope).
            groups, equality_files = group_equality_deletes(file_infos)
            equality_group_files = [g.files for g in groups]

            for g in groups:
                if g.equality_ids not in keys_by_ids:
                    keys_by_ids[g.equality_ids] = equality_key_fields(
                        tbl, iceberg_schema, g.equality_ids
                    )
            equality_group_keys = [keys_by_ids[g.equality_ids] for g in groups]
            if equality_group_keys:
                # Unprojected keys also take their defaults in files that lack them.
                from pyiceberg.schema import Schema
                from pyiceberg.types import NestedField

                projected_ids = projected_iceberg_schema.field_ids
                extra_keys = {
                    f.field_id: f
                    for keys in equality_group_keys
                    for f in keys
                    if f.field_id not in projected_ids
                }
                # Defaults are by field ID. The names only need to be distinct.
                names = {f.name for f in projected_iceberg_schema.fields}

                def unused_name(field_id: int) -> str:
                    name = f"__polars_equality_key_{field_id}"
                    while name in names:
                        name += "_"
                    names.add(name)
                    return name

                defaults_schema = Schema(
                    *projected_iceberg_schema.fields,
                    *(
                        NestedField(
                            field_id=f.field_id,
                            name=unused_name(f.field_id),
                            field_type=f.field_type,
                            required=False,
                            initial_default=f.initial_default,
                        )
                        for f in extra_keys.values()
                    ),
                )
                missing_field_defaults = IdentityTransformedPartitionValuesBuilder(
                    tbl, defaults_schema
                )
                for f in extra_keys.values():
                    if (value := extract_field_initial_default(f)) is not None:
                        initial_defaults[f.field_id] = value

            for i, file_info in enumerate(file_infos):
                if file_info.file.file_format != FileFormat.PARQUET:
                    fallback_reason = (
                        f"non-parquet format: {file_info.file.file_format}"
                    )
                    break

                if file_info.delete_files:
                    position_delete_files[i] = []
                    position_delete_num_rows = 0
                    deletion_vector_num_rows = 0

                    for deletion_file in file_info.delete_files:
                        if deletion_file.content != DataFileContent.POSITION_DELETES:
                            fallback_reason = (
                                "unsupported deletion file type: "
                                f"{deletion_file.content}"
                            )
                            break

                        match deletion_file.file_format:
                            case FileFormat.PARQUET:
                                referenced = _referenced_data_file(deletion_file)

                                if (
                                    referenced is not None
                                    and referenced != file_info.file.file_path
                                ):
                                    # Limited to another data file.
                                    continue

                                # Shared: the reader keeps this data file's rows.
                                shared = referenced is None

                                position_delete_files[i].append(
                                    (
                                        _normalize_windows_iceberg_file_uri(
                                            deletion_file.file_path
                                        ),
                                        shared,
                                    )
                                )

                                if deletion_file.record_count < 0:
                                    record_counts_known = False

                                position_delete_num_rows += deletion_file.record_count

                            case FileFormat.PUFFIN:
                                # PyIceberg associates a deletion vector without
                                # `file_path` bounds (as Iceberg Java writes them)
                                # with every data file of its partition, and does not
                                # read `referenced_data_file`. The Puffin footer
                                # says which data files it holds deletes of.
                                if (
                                    deletion_file.file_path
                                    not in puffin_deletion_vectors
                                ):
                                    puffin_deletion_vectors[deletion_file.file_path] = (
                                        _read_puffin_deletion_vector_counts(
                                            data_io,
                                            deletion_file.file_path,
                                            deletion_file.file_size_in_bytes,
                                        )
                                    )

                                if (
                                    counts := puffin_deletion_vectors[
                                        deletion_file.file_path
                                    ]
                                ) is None:
                                    fallback_reason = (
                                        "unsupported Puffin footer: "
                                        f"{deletion_file.file_path}"
                                    )
                                    break

                                num_rows = counts.get(
                                    _normalize_windows_iceberg_file_uri(
                                        file_info.file.file_path
                                    )
                                )

                                # Read by Polars, which does not accept PyIceberg's
                                # Windows `file://C:/` URIs.
                                deletion_vector_path = (
                                    _normalize_windows_iceberg_file_uri(
                                        deletion_file.file_path
                                    )
                                )

                                if num_rows is None or (
                                    deletion_vectors.get(i) == deletion_vector_path
                                ):
                                    # Not of this data file, or a deletion vector of
                                    # this data file in the same Puffin file.
                                    continue

                                if i in deletion_vectors:
                                    fallback_reason = "multiple deletion vectors associated with one data file"
                                    break

                                deletion_vectors[i] = deletion_vector_path
                                deletion_vector_num_rows += num_rows

                            case x:
                                fallback_reason = (
                                    f"unsupported deletion file format: {x}"
                                )
                                break

                    if i in deletion_vectors:
                        total_deleted_rows += deletion_vector_num_rows
                        total_deletion_vectors += 1
                        del position_delete_files[i]
                    elif not position_delete_files[i]:
                        del position_delete_files[i]
                    else:
                        total_deleted_rows += position_delete_num_rows
                        total_position_delete_files += len(position_delete_files[i])
                        # A shared file's record count includes other data files.
                        if any(shared for _, shared in position_delete_files[i]):
                            record_counts_known = False
                        position_deletes[i] = (
                            file_info.file.file_path,
                            position_delete_files[i],
                        )

                if fallback_reason:
                    break

                missing_field_defaults.push_partition_values(
                    current_index=i,
                    partition_spec_id=file_info.file.spec_id,
                    partition_values=file_info.file.partition,
                )

                if statistics_loader is not None:
                    statistics_loader.push_file_statistics(file_info.file)

                # Some writers use -1 for an unknown record count.
                if file_info.file.record_count < 0:
                    record_counts_known = False

                total_physical_rows += file_info.file.record_count

                sources.append(
                    _normalize_windows_iceberg_file_uri(file_info.file.file_path)
                )
                source_sizes.append(file_info.file.file_size_in_bytes)

            if verbose:
                elapsed = perf_counter() - start_time
                eprint(
                    "IcebergScanResolver: to_dataset_scan(): "
                    f"finish path expansion ({elapsed:.3f}s)"
                )

                eprint(
                    "IcebergScanResolver: to_dataset_scan(): "
                    f"metadata file cache: {describe_metadata_file_cache(scan.io)}"
                )

        if not fallback_reason:
            if verbose:
                eprint(
                    "IcebergScanResolver: to_dataset_scan(): "
                    f"native scan_parquet(): "
                    f"num_sources: {len(sources)}, "
                    f"snapshot ID: {snapshot_id}, "
                    f"schema ID: {schema_id}, "
                    f"num_position_delete_files: {total_position_delete_files}, "
                    f"num_deletion_vectors: {total_deletion_vectors}, "
                    f"num_equality_delete_groups: {len(equality_group_files)}, "
                    f"num_sources_with_equality_deletes: {len(equality_files)}"
                )

            # The arrow schema returned by `schema_to_pyarrow` will contain
            # 'PARQUET:field_id'
            column_mapping = schema_to_pyarrow(iceberg_schema)

            identity_transformed_values = missing_field_defaults.finish()

            min_max_statistics = (
                statistics_loader.finish(len(sources), identity_transformed_values)
                if statistics_loader is not None
                else None
            )

            from polars.io.iceberg._credentials import renewing_credential_provider

            # The table's FileIO properties, as for the plugin's scans
            storage_options = _native_storage_options(
                tbl,
                self.table.iceberg_storage_properties,
                sources[0] if sources else None,
                data_io.properties,
            )
            credential_provider: CredentialProviderBuilder | Literal["auto"] = "auto"
            if data_io.properties != tbl.io.properties:
                # Reloading the table does not renew them.
                storage_options = storage_options or {}
            else:
                # For the data path, which is stable across scans, unlike a data file.
                storage_options, credential_provider = renewing_credential_provider(
                    tbl,
                    storage_options,
                    self.table.iceberg_storage_properties,
                    _data_location(tbl),
                    catalog_name=self.table.catalog_name(),
                )

            mapped_names = name_mapping_by_field_id(tbl)
            key_schemas = {
                ids: _equality_key_schema(keys) for ids, keys in keys_by_ids.items()
            }
            equality_deletes = (
                (
                    [
                        (
                            key_schemas[group.equality_ids],
                            None
                            if mapped_names is None
                            else {
                                f.field_id: mapped_names[f.field_id]
                                for f in keys
                                if f.field_id in mapped_names
                            },
                            list(files.items()),
                        )
                        for group, keys, files in zip(
                            groups,
                            equality_group_keys,
                            equality_group_files,
                            strict=True,
                        )
                    ],
                    equality_files,
                )
                if equality_files
                else None
            )

            log_steps(load="pyiceberg", plan="pyiceberg", read="native")
            return _NativeIcebergScanData(
                sources=sources,
                source_sizes=source_sizes,
                projected_iceberg_schema=projected_iceberg_schema,
                column_mapping=column_mapping,
                name_mapping=mapped_names,
                default_values=(
                    IdentityTransformedPartitionValuesBuilder.fill_absent_with_initial_defaults(
                        identity_transformed_values,
                        missing_field_defaults.present_indices,
                        initial_defaults,
                        len(sources),
                    ),
                    initial_defaults,
                    IdentityTransformedPartitionValuesBuilder.present_masks(
                        missing_field_defaults.present_indices,
                        identity_transformed_values,
                        len(sources),
                    ),
                ),
                position_deletes=position_deletes,
                deletion_vectors=deletion_vectors,
                equality_deletes=equality_deletes,
                min_max_statistics=min_max_statistics,
                statistics_loader=statistics_loader,
                storage_options=storage_options or None,
                credential_provider=credential_provider,
                row_count=(
                    (total_physical_rows, total_deleted_rows)
                    if (
                        self.use_metadata_statistics
                        and record_counts_known
                        and (self.fast_deletion_count or total_deleted_rows == 0)
                        # Rows deleted by equality deletes are known after reading.
                        and not equality_files
                    )
                    else None
                ),
                snapshot_id_key=snapshot_id_key,
            )

        elif reader_override == "native":
            msg = f"iceberg reader_override='native' failed: {fallback_reason}"
            raise ComputeError(msg)

        elif equality_files:
            msg = (
                f"iceberg: cannot read the table with the PyIceberg reader "
                f"({fallback_reason}): it has equality deletes, which that reader "
                "cannot apply"
            )
            raise NotImplementedError(msg)

        if verbose:
            eprint(
                "IcebergScanResolver: to_dataset_scan(): "
                f"fallback to python[pyiceberg] scan: {fallback_reason}"
            )

        import polars.io.iceberg._utils

        func = partial(
            polars.io.iceberg._utils._scan_pyarrow_dataset_impl,
            # The scan is reused while the snapshot is unchanged, but PyIceberg
            # replaces the metadata of `tbl` on e.g. schema updates.
            copy.copy(tbl),
            snapshot_id=snapshot_id,
            from_snapshot_id_exclusive=self.from_snapshot_id_exclusive,
            to_snapshot_id_inclusive=self.to_snapshot_id_inclusive,
            read_schema=iceberg_schema if newer_schema else None,
            n_rows=limit,
            with_columns=projection,
            iceberg_table_filter=(
                filter_for_pyiceberg_reader(iceberg_table_filter, iceberg_schema)
                if iceberg_table_filter is not None
                else None
            ),
        )

        arrow_schema = schema_to_pyarrow(tbl.schema())

        lf = pl.LazyFrame._scan_python_function(
            arrow_schema,
            func,
            pyarrow=True,
            is_pure=True,
        )

        log_steps(load="pyiceberg", plan="pyiceberg", read="pyiceberg")
        return _PyIcebergScanData(lf=lf, snapshot_id_key=snapshot_id_key)


class _ResolvedScanDataBase(ABC):
    @abstractmethod
    def to_lazyframe(self) -> pl.LazyFrame: ...


@dataclass(kw_only=True)
class _NativeIcebergScanData(_ResolvedScanDataBase):
    """Resolved parameters for a native Iceberg scan."""

    sources: list[str]
    source_sizes: list[int]
    projected_iceberg_schema: pyiceberg.schema.Schema
    column_mapping: pa.Schema
    # Field names of the table's name mapping, by field ID.
    name_mapping: dict[int, list[str]] | None
    # (identity-partition values, initial defaults, identity-partition presence)
    default_values: tuple[
        dict[int, pl.Series | str], dict[int, pl.Series], dict[int, pl.Series]
    ]
    position_deletes: dict[int, tuple[str, list[tuple[str, bool]]]]
    deletion_vectors: dict[int, str]
    # See `polars._typing.DeletionFiles`.
    equality_deletes: Any
    min_max_statistics: pl.DataFrame | None
    # This is here for test purposes, as the `min_max_statistics` on this
    # dataclass can contain coalesced values from `default_values`. A test may
    # access the statistics loader directly to inspect the values before
    # coalescing.
    statistics_loader: IcebergStatisticsLoader | None
    storage_options: StorageOptionsDict | None
    # Renews the catalog's vended credentials; "auto" otherwise.
    credential_provider: CredentialProviderBuilder | Literal["auto"]
    # (physical, deleted)
    row_count: tuple[int, int] | None
    snapshot_id_key: str
    # Computed columns, see `IcebergScanResolver.file_positions`.
    file_row_position: str | None = None
    file_ids: tuple[str, list[int]] | None = None

    def to_lazyframe(self) -> pl.LazyFrame:
        from polars.io.parquet.functions import scan_parquet

        return scan_parquet(
            self.sources,
            glob=False,
            cast_options=ScanCastOptions._default_iceberg(),
            missing_columns="insert",
            extra_columns="ignore",
            storage_options=self.storage_options,
            credential_provider=self.credential_provider,  # type: ignore[arg-type]
            _column_mapping=(
                "iceberg-column-mapping",
                self.column_mapping,
                self.name_mapping,
            ),
            _default_values=("iceberg", self.default_values),
            _deletion_files=(
                "iceberg",
                (
                    self.position_deletes,
                    self.deletion_vectors,
                    self.equality_deletes,
                ),
            ),
            _table_statistics=self.min_max_statistics,
            _table_statistics_tight=True,
            _row_count=self.row_count,
            _source_sizes=self.source_sizes,
            _file_row_position=self.file_row_position,
            _file_ids=self.file_ids,
        )


@dataclass(kw_only=True)
class _PyIcebergScanData(_ResolvedScanDataBase):
    """Resolved parameters for reading via PyIceberg."""

    # We're not interested in inspecting anything for the pyiceberg scan, so
    # this class is just a wrapper.
    lf: pl.LazyFrame
    snapshot_id_key: str

    def to_lazyframe(self) -> pl.LazyFrame:
        return self.lf


@dataclass(kw_only=True)
class _PluginIcebergScanData(_ResolvedScanDataBase):
    """Native Iceberg scan planned by the `polars_iceberg` plugin."""

    lf: pl.LazyFrame
    snapshot_id_key: str

    def to_lazyframe(self) -> pl.LazyFrame:
        return self.lf


def _metadata_file_exists(tbl: pyiceberg.table.Table) -> bool:
    try:
        # PyIceberg applies `..` lexically to local paths without a scheme, which
        # across a symlink can name another file.
        if "://" not in tbl.metadata_location:
            return Path(tbl.metadata_location).exists()

        return bool(tbl.io.new_input(tbl.metadata_location).exists())
    except Exception:
        return True


def _read_puffin_deletion_vector_counts(
    io: Any, path: str, file_size: int
) -> dict[str, int] | None:
    """
    Deleted row counts of the deletion vectors of a Puffin file, by data file.

    Only the footer is read. Returns `None` if the footer is not supported.
    """
    import json

    # Footer: magic (4), payload, payload size (4, LE), flags (4), magic (4).
    with io.new_input(path).open() as f:
        f.seek(file_size - 12)
        tail = f.read(12)
        payload_size = int.from_bytes(tail[:4], "little", signed=True)
        # Flag bit 0: compressed footer payload.
        if len(tail) != 12 or tail[8:] != b"PFA1" or payload_size < 0 or tail[4] & 1:
            return None

        f.seek(file_size - 12 - payload_size)
        footer = json.loads(f.read(payload_size))

    try:
        counts: dict[str, int] = {}
        for blob in footer["blobs"]:
            if blob["type"] != "deletion-vector-v1":
                continue
            data_file = _normalize_windows_iceberg_file_uri(
                blob["properties"]["referenced-data-file"]
            )
            if data_file in counts:
                # E.g. a replaced and a live deletion vector of one data file. The
                # delete file entry's `content_offset` selects one, but PyIceberg
                # does not read it, and its reader would pick either.
                msg = (
                    f"iceberg: Puffin file {path} holds several deletion vectors of "
                    f"data file {data_file}, which the PyIceberg planner cannot tell "
                    "apart; plan the scan with the polars_iceberg plugin"
                )
                raise ComputeError(msg)
            counts[data_file] = int(blob["properties"]["cardinality"])
    except (KeyError, TypeError, ValueError):
        return None
    else:
        return counts


# Reserved field ID of `file_path` in position delete files.
_DELETE_FILE_PATH_FIELD_ID = 2147483546


def _referenced_data_file(deletion_file: Any) -> str | None:
    """The data file a position delete file holds deletes of, if it is only one."""
    if (path := getattr(deletion_file, "referenced_data_file", None)) is not None:
        return path

    lower = (deletion_file.lower_bounds or {}).get(_DELETE_FILE_PATH_FIELD_ID)
    upper = (deletion_file.upper_bounds or {}).get(_DELETE_FILE_PATH_FIELD_ID)
    if lower is None or lower != upper:
        return None
    try:
        return lower.decode() if isinstance(lower, bytes) else str(lower)
    except UnicodeDecodeError:
        return None


def _redact_dict_values(obj: Any) -> Any:
    return (
        dict.fromkeys(obj.keys(), "REDACTED")
        if isinstance(obj, dict)
        else f"<{type(obj).__name__} object>"
        if obj is not None
        else "None"
    )


def _convert_iceberg_to_object_store_storage_options(
    iceberg_storage_properties: dict[str, str],
) -> dict[str, str]:
    storage_options = {}

    # Allow-list for HDFS
    # See https://py.iceberg.apache.org/configuration/#hdfs
    HDFS_KEY_PREFIX = "hdfs."

    for k, v in iceberg_storage_properties.items():
        if (
            translated_key := ICEBERG_TO_OBJECT_STORE_CONFIG_KEY_MAP.get(k)
        ) is not None:
            storage_options[translated_key] = _convert_iceberg_property_value(
                translated_key, v
            )
        elif "." not in k or k.startswith(HDFS_KEY_PREFIX):
            # Pass-through non-Iceberg config keys, as they may be native config
            # keys. We identify Iceberg keys by checking for a dot - from
            # observation nearly all Iceberg config keys contain dots, whereas
            # native config keys do not contain them.
            storage_options[k] = v

        # Otherwise, unknown keys are ignored / not passed. This is to avoid
        # interfering with credential provider auto-init, which bails on
        # unknown keys.

    return storage_options


def _convert_iceberg_property_value(object_store_key: str, value: Any) -> Any:
    """Iceberg FileIO property value → object store config value."""
    # PyIceberg timeouts are (fractional) seconds, whereas object store parses
    # durations with a unit.
    if object_store_key in {"connect_timeout", "timeout"}:
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            return value
        return f"{round(seconds * 1000)}ms"
    # PyIceberg also takes booleans, object store parses strings.
    if isinstance(value, bool):
        return "true" if value else "false"

    return value


# https://py.iceberg.apache.org/configuration/#fileio
# This does not contain all keys - some have no object-store equivalent.
ICEBERG_TO_OBJECT_STORE_CONFIG_KEY_MAP: Final[dict[str, str]] = {
    # S3
    "s3.endpoint": "aws_endpoint_url",
    "s3.access-key-id": "aws_access_key_id",
    "s3.secret-access-key": "aws_secret_access_key",
    "s3.session-token": "aws_session_token",
    "s3.region": "aws_region",
    "s3.proxy-uri": "proxy_url",
    "s3.connect-timeout": "connect_timeout",
    "s3.request-timeout": "timeout",
    "s3.force-virtual-addressing": "aws_virtual_hosted_style_request",
    # Azure
    "adls.account-name": "azure_storage_account_name",
    "adls.account-key": "azure_storage_account_key",
    "adls.sas-token": "azure_storage_sas_key",
    "adls.tenant-id": "azure_storage_tenant_id",
    "adls.client-id": "azure_storage_client_id",
    "adls.client-secret": "azure_storage_client_secret",
    "adls.token": "azure_storage_token",
    # Google storage
    "gcs.oauth2.token": "bearer_token",
    # HuggingFace
    "hf.token": "token",
}


def _equality_key_schema(keys: list[Any]) -> Any:
    """The key fields of an equality delete group as an Arrow schema with field IDs."""
    from pyiceberg.io.pyarrow import schema_to_pyarrow
    from pyiceberg.schema import Schema
    from pyiceberg.types import NestedField

    # Named by field ID: a dropped key may share its name with another column.
    return schema_to_pyarrow(
        Schema(
            *(
                NestedField(
                    field_id=f.field_id,
                    name=f"__polars_equality_key_{f.field_id}",
                    field_type=f.field_type,
                    required=False,
                )
                for f in keys
            )
        )
    )
